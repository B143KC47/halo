#!/usr/bin/env python3
"""Dual-account Colab Pro+ (`80GB+` A100/H100) parallel v5 job runners with private HF streaming uploads.

Supports two standalone end-to-end jobs (reusing `smoke_32_multimodal`, `colab_train_eval`, and `hf_jobs_train_eval`):
  1. `base-3seed` (`v5_base_3seed_03`):
     3-seed (`42,43,44`) Base `google/gemma-4-26B-A4B-it` matched-`560` eval (`P0`, `P1`, `P1_think_560`)
     on `T-LESS Real-Val` (180 items, `--closed-loop`) + `General-Check-150` (`vqa_ocr_30`), uploading every
     report JSON incrementally to private HF `BlackCat1337/gemma-trace-v5-private/reports/<run_id>/` and
     optionally mirroring the compact reports archive to Google Drive `reports`.
  2. `arm-r` (`v5_arm_r_true2view_01`):
     Scientific ablation `Arm R` (Real-Only `hb_lm_train_v2_true2view` `450` true-2-view atomic flip rows +
     `concise_replay_400` `400` rows = `850` rows, `0` split `pair_group_id`s, strict 50/50 `P0/P1` prompt
     stratification per `(task_family, mode)` cell), `whitehalo==1.3.0` LM-only LoRA (`r=16`, `q/k/v/o_proj`),
     early private HF adapter backup right after `adapter-check`, streaming PEFT merge + untouched-shard symlink
     deduplication, low-disk sequential `WiSE-FT lambda in {1.00, 0.85, 0.70}` (`1.00` aliases `merged_dir`),
     frozen vision/projector SHA-256 verification on every lambda, and `T-LESS Real-Val` (180, `--closed-loop`) +
     `General-Check-150` eval streamed directly to private HF `BlackCat1337/gemma-trace-v5-private/runs/<run_id>/`.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gc
import hashlib
import importlib
import io
import json
import math
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from PIL import Image, ImageOps

from gemma_trace.train.assemble_v45_dataset import (
    _HF_DATASET_FEATURES,
    _normalize_spatial_mode,
    _p1_system_prompt_for_mode,
    _row_atomic_group_id,
    _row_pair_group_id,
    compute_token_share_report,
)
from gemma_trace.train.colab_train_eval import (
    ALLOWED_LORA_TARGET_MODULES,
    DEFAULT_COLAB_BIN,
    DEFAULT_COLAB_HOME,
    DEFAULT_GDRIVE_ACCOUNT,
    DEFAULT_GPU_FALLBACK_ORDER,
    DEFAULT_MIN_VRAM_GB,
    DEFAULT_PHASH_MAX_HAMMING,
    DEFAULT_WSL_DISTRO,
    EXPECTED_SOFT_TOKENS,
    GDRIVE_FOLDER_REPORTS,
    GEMMA4_SFT_ASSISTANT_MARKER,
    PINNED_MODEL_ID,
    PINNED_REVISION,
    PYTORCH_CU130_INDEX_URL,
    REMOTE_WORKSPACE,
    SFT_CONFIG_RELPATH,
    WHITEHALO_PIN,
    ColabCLIClient,
    _remove_dir_without_following_symlinks,
    build_base_frontier_soft_token_manifest,
    format_lambda_tag,
    open_colab_gpu_session_with_fallback,
    pack_train_workspace_bundle,
    parse_gpu_fallback_order,
    parse_wise_ft_lambdas,
    resolve_sft_model_and_template,
    restore_upstream_adapter_metadata,
    upload_file_to_gdrive,
    validate_trainable_parameter_names,
)
from gemma_trace.train.hf_jobs_train_eval import (
    DEFAULT_ARTIFACT_REPO_TYPE,
    _deduplicate_merged_shards,
    _order_lambdas_low_disk,
    _query_gpu_mem_mb,
    _read_stored_hf_cli_token,
    _run_stage_cmd,
    _safe_extract_tar,
    _stage_compact_upload_dir,
    _stage_hf_or_local_or_gdrive_input,
    redact_hf_text,
    upload_artifacts_to_private_hf_repo,
    validate_private_repo_id,
)
from gemma_trace.train.smoke_32_multimodal import (
    DEFAULT_HF_REPLAY_URI,
    DEFAULT_HF_TLESS_URI,
    DEFAULT_PRIVATE_ARTIFACT_REPO,
    DEFAULT_SMOKE_MIN_DISK_GB,
    _assert_vision_hash_match,
    _build_multimodal_012_preflight_snippet,
    _extract_marked_json,
    _extract_sft_loss_summary,
    _extract_texts,
    _finalize_colab_session_state,
    _read_jsonl,
    _write_json_atomic,
    build_halo_130_bootstrap_snippet,
    resolve_record_image_path,
)

__all__ = [
    "ADAPTER_LINEAGE_FILENAME",
    "DEFAULT_HF_HB_LM_V2_URI",
    "DEFAULT_HF_SYNTH_TRAIN_CF_P4D_URI",
    "DEFAULT_HF_SYNTH_TRAIN_P4D_URI",
    "DEFAULT_HF_SYNTH_VAL_CF_P4D_URI",
    "DEFAULT_HF_SYNTH_VAL_P4D_URI",
    "DEFAULT_HF_VQA_OCR_URI",
    "MANDATORY_SMPO_CHOSEN_SFT_RATIO",
    "SMPO_CONFIG_RELPATH",
    "V5_JOB_MARKER",
    "build_arm_h_hybrid_dataset",
    "build_arm_r_dataset",
    "build_colab_job_bootstrap_script",
    "execute_arm_r_remote",
    "execute_base_3seed_remote",
    "execute_smpo_stage2_remote",
    "launch_v5_job_colab",
    "main",
    "parse_args",
]

DEFAULT_HF_HB_LM_V2_URI = f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/bop/hb_lm_train_v2_true2view.tar.gz"
DEFAULT_HF_HB_KINECT_URI = f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/bop/hb_kinect_occ_bonus.tar.gz"
DEFAULT_HF_HB_LM_V3B_URI = (
    f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/bop/hb_lm_train_v3b_scale_bonus.tar.gz"
)
DEFAULT_HF_VQA_OCR_URI = f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/v5_vqa/vqa_ocr_30.tar.gz"
DEFAULT_HF_SYNTH_TRAIN_P3_URI = f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/synth/v5_train_pilot_p3.tar.gz"
DEFAULT_HF_SYNTH_TRAIN_CF_P3_URI = (
    f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/synth/v5_train_pilot_cf_p3.tar.gz"
)
DEFAULT_HF_SYNTH_TRAIN_P4D_URI = f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/synth/v5_train_p4d.tar.gz"
DEFAULT_HF_SYNTH_TRAIN_CF_P4D_URI = (
    f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/synth/v5_train_cf_p4d.tar.gz"
)
DEFAULT_HF_SYNTH_VAL_P4D_URI = f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/synth/v5_synth_val_p4d.tar.gz"
DEFAULT_HF_SYNTH_VAL_CF_P4D_URI = (
    f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/synth/v5_synth_val_cf_p4d.tar.gz"
)
SMPO_CONFIG_RELPATH = "gemma_trace/configs/pilot_p2_smpo_vlm.yaml"
MANDATORY_SMPO_CHOSEN_SFT_RATIO = 1.0
ARM_S_GENERAL_CHECK_MIN_CORRECT = 148
ARM_S_GENERAL_CHECK_EXPECTED_ITEMS = 150
ARM_S_GENERAL_CHECK_MIN_PCT = round(
    float(ARM_S_GENERAL_CHECK_MIN_CORRECT) / float(ARM_S_GENERAL_CHECK_EXPECTED_ITEMS) * 100.0, 4
)
ARM_S_SYNTH_VAL_MAX_F_PLUS_PCT = 20.0
_NL_TRANSFER_MODES: frozenset[str] = frozenset({"short_answer", "yes_no", "open_abstain"})
_SENTINEL_GROUP_IDS: frozenset[str] = frozenset(
    {"", "none", "null", "na", "n/a", "nan", "undefined", "nil", "unset", "-"}
)
ADAPTER_LINEAGE_FILENAME = "adapter_lineage.json"
_NON_STANDALONE_BASE_MARKERS: tuple[str, ...] = ("_tmp_init_merged", "_tmp_stage1_", "_gemma4_smpo_tmpl")
_SEALED_TEST_RE = re.compile(
    r"(?:(?<![a-z0-9])ycb[_-]?v(?![a-z])|ycbv[_-]?sealed|(?<![a-z0-9])cf[_-]?synth(?:$|[^a-z])|"
    r"freeform[_-]?real[_-]?panel|sealed[_-]?test|robospatial|(?<![a-z0-9])erqa(?![a-z0-9]))",
    re.IGNORECASE,
)
_EVAL_TRAIN_BLOCK_RE = re.compile(
    r"(?:tless[_-]?(?:real[_-]?)?val|general[_-]?check|(?<![a-z0-9])(?:v5[_-]?)?synth[_-]?val|"
    r"(?<![a-z0-9])vqa[_-]?ocr(?![a-z0-9]))",
    re.IGNORECASE,
)
_SUPPORTED_JOBS: tuple[str, ...] = ("base-3seed", "arm-r", "arm-s", "arm-h", "smpo-stage2")
_PROVENANCE_META_KEYS: tuple[str, ...] = (
    "asset_id",
    "asset_ids",
    "asset_family_id",
    "asset_family_ids",
    "hdri_id",
    "hdri_ids",
    "template_id",
    "family_id",
    "scene_id",
    "real_scene_id",
    "bundle_id",
    "pair_group_id",
    "pair_id",
    "pair_partner_id",
    "partner_id",
    "counterpart_id",
    "source",
    "dataset",
    "split",
    "partition",
)
_PROVENANCE_ID_KEYS: frozenset[str] = frozenset(
    {
        "asset_id",
        "asset_ids",
        "asset_family_id",
        "asset_family_ids",
        "hdri_id",
        "hdri_ids",
        "template_id",
        "family_id",
        "scene_id",
        "real_scene_id",
        "bundle_id",
        "pair_group_id",
        "pair_id",
        "pair_partner_id",
        "partner_id",
        "counterpart_id",
    }
)
_WORD_DIGIT_TOK_RE = re.compile(r"[A-Za-z]+|\d|[^\sA-Za-z\d]")
_ALPHA_NUM_WORD_RE = re.compile(r"[a-z0-9]+")
PLACEHOLDER_TEST_ROW_ID = "__halo_unused_placeholder_test_0__"
V5_JOB_MARKER = "__TRACE_V5_COLAB_JOB_JSON__:"


def _clean_opt_id(val: Any) -> str:
    if val is None or isinstance(val, bool):
        return ""
    if isinstance(val, float) and math.isnan(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in _SENTINEL_GROUP_IDS else s


def _first_clean_id(*vals: Any) -> str:
    """Return the first non-sentinel cleaned ID across candidates (never short-circuits on `'none'`/`'null'`)."""
    for v in vals:
        c = _clean_opt_id(v)
        if c:
            return c
    return ""


def _assert_not_sealed_uri_or_path(raw: str | Path, *, role: str, block_eval_val: bool = True) -> None:
    """Fail closed if a training or Synth-Val selection URI/path references any sealed benchmark."""
    raw_str = str(raw or "").strip()
    if not raw_str:
        return
    cands = [raw_str]
    if not raw_str.startswith("hf://"):
        with contextlib.suppress(OSError):
            cands.append(str(Path(raw_str).resolve(strict=False)))
    for c in cands:
        if _SEALED_TEST_RE.search(c):
            raise ValueError(f"Sealed-benchmark firewall BLOCKED {role}: {raw_str!r}")
        if block_eval_val and _EVAL_TRAIN_BLOCK_RE.search(c):
            raise ValueError(f"Eval-in-train firewall BLOCKED {role}: {raw_str!r}")


def _assert_not_sealed_record(row: Mapping[str, Any], *, role: str, block_eval_val: bool = True) -> None:
    """Fail closed if a training row carries sealed or eval-split markers (top-level or nested)."""
    containers: list[Mapping[str, Any]] = [row]
    for nest_k in ("extra", "certificate", "meta", "metadata", "provenance", "provenance_meta"):
        sub = row.get(nest_k)
        if isinstance(sub, Mapping):
            containers.append(sub)
    for mp in containers:
        for k in ("partition", "split", "dataset", "benchmark", "source", "suite", "eval_suite", "corpus", "id"):
            v = mp.get(k)
            if v is None:
                continue
            sv = str(v).strip()
            if not sv:
                continue
            if k in ("partition", "split") and "sealed" in sv.lower():
                raise ValueError(f"Sealed-benchmark firewall BLOCKED {role} record ({k}={sv!r})")
            if _SEALED_TEST_RE.search(sv):
                raise ValueError(f"Sealed-benchmark firewall BLOCKED {role} record ({k}={sv!r})")
            if block_eval_val and k != "id" and _EVAL_TRAIN_BLOCK_RE.search(sv):
                raise ValueError(f"Eval-in-train firewall BLOCKED {role} record ({k}={sv!r})")


def _normalize_general_axis_name(name: str) -> str:
    clean = str(name or "").strip().lower()
    return "knowledge" if clean == "kn" else clean


def _parse_strict_axis_correct_int(val: Any, *, axis: str, max_items: int = 30) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"base_general_axes[{axis!r}] must be an int (not bool/float/str), got {val!r}")
    if val < 0 or val > max_items:
        raise ValueError(f"base_general_axes[{axis!r}]={val} out of range [0, {max_items}]")
    return int(val)


def _extract_axes_correct_counts(axes_map: Mapping[str, Any]) -> dict[str, tuple[int, int]]:
    """Return canonical `{axis: (n_correct, n_items)}` for all 5 required General-Check-150 axes."""
    if not isinstance(axes_map, Mapping):
        raise ValueError(f"Expected axes mapping, got {type(axes_map).__name__}")
    out: dict[str, tuple[int, int]] = {}
    seen_raw_keys: dict[str, str] = {}
    for raw_k, raw_v in axes_map.items():
        raw_ks = str(raw_k)
        ax = _normalize_general_axis_name(raw_ks)
        if ax in seen_raw_keys:
            raise ValueError(
                f"Ambiguous General-Check axes mapping: keys {seen_raw_keys[ax]!r} and {raw_ks!r} "
                f"both normalize to {ax!r}"
            )
        seen_raw_keys[ax] = raw_ks
        if ax not in _REQUIRED_GENERAL_AXES:
            continue
        if isinstance(raw_v, Mapping):
            nc = raw_v.get("n_correct") if "n_correct" in raw_v else raw_v.get("correct")
            nt = raw_v.get("n") if "n" in raw_v else raw_v.get("n_items", raw_v.get("total"))
            if nc is None or nt is None:
                raise ValueError(f"General-Check axis {ax!r} missing required n_correct/n counts: {dict(raw_v)}")
            if isinstance(nc, bool) or isinstance(nt, bool) or not isinstance(nc, int) or not isinstance(nt, int):
                raise ValueError(f"General-Check axis {ax!r} counts must be ints, got n_correct={nc!r}, n={nt!r}")
            if nt <= 0 or nc < 0 or nc > nt:
                raise ValueError(f"General-Check axis {ax!r} invalid counts n_correct={nc}, n={nt}")
            out[ax] = (int(nc), int(nt))
        else:
            nc_int = _parse_strict_axis_correct_int(raw_v, axis=ax, max_items=30)
            out[ax] = (nc_int, 30)
    missing = [ax for ax in _REQUIRED_GENERAL_AXES if ax not in out]
    if missing:
        raise ValueError(f"General-Check axes missing required canonical axes {missing} (got {sorted(out)})")
    return out


def _load_base_general_axes_spec(raw: str | Path | Mapping[str, Any] | None) -> dict[str, int] | None:
    """Load canonical 5-axis Base `n_correct` floor from JSON path, inline JSON, or report dict."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        data: Any = dict(raw)
    else:
        txt = str(raw).strip()
        if not txt:
            return None
        maybe_path = Path(txt)
        if maybe_path.is_file():
            data = json.loads(maybe_path.read_text(encoding="utf-8"))
        elif txt.startswith("{"):
            data = json.loads(txt)
        else:
            raise FileNotFoundError(f"--base-general-axes-json file not found (and not inline JSON): {txt!r}")
    if not isinstance(data, Mapping):
        raise ValueError(f"base_general_axes must decode to a JSON object, got {type(data).__name__}")

    # Accept: (1) base-3seed summary, (2) multi-seed general_check report, (3) single-seed report, (4) flat dict.
    seed_dict: Mapping[str, Any] | None = None
    is_base_summary = False
    if isinstance(data.get("metrics_summary"), Mapping) and isinstance(
        data["metrics_summary"].get("general_check_150"), Mapping
    ):
        seed_dict = data["metrics_summary"]["general_check_150"]
        is_base_summary = True
    elif isinstance(data.get("general_check_150"), Mapping):
        seed_dict = data["general_check_150"]
        is_base_summary = "seeds" in data or "status" in data
    elif isinstance(data.get("per_seed_metrics"), Mapping):
        seed_dict = data["per_seed_metrics"]

    if seed_dict is not None:
        if is_base_summary:
            raw_status = str(data.get("status") or "").strip().lower()
            if raw_status in ("running", "failed", "failed_guardrails", "error"):
                raise ValueError(
                    f"Refusing incomplete/failed base-3seed summary for base_general_axes (status={raw_status!r})"
                )
            exp_seeds = data.get("seeds")
            if isinstance(exp_seeds, Sequence) and not isinstance(exp_seeds, (str, bytes)) and exp_seeds:
                expected_keys = {str(int(s)) for s in exp_seeds}
                present_keys = {str(k) for k, v in seed_dict.items() if isinstance(v, Mapping)}
                missing_seeds = sorted(expected_keys - present_keys)
                if missing_seeds:
                    raise ValueError(
                        f"Incomplete base-3seed summary for base_general_axes: missing seeds {missing_seeds} "
                        f"(present={sorted(present_keys)}, declared={sorted(expected_keys)})"
                    )
        seed_maps = [v for v in seed_dict.values() if isinstance(v, Mapping)]
        if not seed_maps:
            raise ValueError("base_general_axes seed mapping is empty")
        floors: dict[str, int] = dict.fromkeys(_REQUIRED_GENERAL_AXES, -1)
        for sm in seed_maps:
            ax_obj = sm.get("axes") if isinstance(sm.get("axes"), Mapping) else sm.get("per_axis")
            if not isinstance(ax_obj, Mapping):
                raise ValueError(f"Seed entry in base_general_axes missing 'axes' mapping: {sorted(sm)}")
            parsed = _extract_axes_correct_counts(ax_obj)
            for ax, (nc, nt) in parsed.items():
                if nt != 30:
                    raise ValueError(f"Expected 30 items on Base General-Check axis {ax!r}, got {nt}")
                floors[ax] = max(floors[ax], nc)
        return floors

    ax_obj = data.get("axes") if isinstance(data.get("axes"), Mapping) else data.get("per_axis")
    if isinstance(ax_obj, Mapping):
        parsed = _extract_axes_correct_counts(ax_obj)
        for ax, (_nc, nt) in parsed.items():
            if nt != 30:
                raise ValueError(f"Expected 30 items on Base General-Check axis {ax!r}, got {nt}")
        return {ax: parsed[ax][0] for ax in _REQUIRED_GENERAL_AXES}

    parsed_flat = _extract_axes_correct_counts(data)
    return {ax: parsed_flat[ax][0] for ax in _REQUIRED_GENERAL_AXES}


_TEXT_4GRAM_PREVIEW_CAP = 25
_REQUIRED_TEXT_4GRAM_SCOPE_KEYS: tuple[str, ...] = (
    "replay_vs_general_check",
    "train_non_replay_vs_general_check",
    "train_vs_eval",
    "total_shared",
)


def _audit_verify_splits_payload(
    vs_payload: Mapping[str, Any],
    *,
    label: str = "Arm S",
    allow_spatial_vs_gc_4grams: bool = False,
    require_no_unknown_train_domain: bool = False,
) -> dict[str, Any]:
    """Fail closed on hard contamination & un-truncated replay/general-check 4-grams; log benign spatial 4-grams."""
    if not isinstance(vs_payload, Mapping) or "violations" not in vs_payload:
        raise AssertionError("verify_splits.py payload missing required 'violations' mapping")
    violations = vs_payload.get("violations")
    if not isinstance(violations, Mapping):
        raise AssertionError(f"verify_splits.py 'violations' must be a mapping, got {type(violations).__name__}")
    vcounts = vs_payload.get("violation_counts") or {}
    if not isinstance(vcounts, Mapping):
        raise AssertionError(f"verify_splits.py 'violation_counts' must be a mapping, got {type(vcounts).__name__}")
    raw_full_vc = vs_payload.get("full_violation_counts")
    if raw_full_vc is not None and not isinstance(raw_full_vc, Mapping):
        raise AssertionError(
            f"verify_splits.py 'full_violation_counts' must be a mapping, got {type(raw_full_vc).__name__}"
        )
    full_vcounts: Mapping[str, Any] = raw_full_vc or {}
    hard: dict[str, int] = {}
    all_keys = sorted(set(violations.keys()) | set(vcounts.keys()) | set(full_vcounts.keys()))
    diag_spatial_4grams: list[str] = []
    diag_spatial_4gram_count = 0
    diag_spatial_vs_gc_4gram_count = 0
    untruncated_scope_audit = False
    scope_counts_out: dict[str, int] | None = None
    for key in all_keys:
        items = violations.get(key) or []
        if not isinstance(items, list):
            hard[str(key)] = 1
            continue
        cnt = max(len(items), int(vcounts.get(key, 0) or 0), int(full_vcounts.get(key, 0) or 0))
        if key != "text_4gram":
            if cnt > 0:
                hard[str(key)] = cnt
            continue
        raw_t4_tot = vs_payload.get("text_4gram_total_count")
        if raw_t4_tot is not None:
            if isinstance(raw_t4_tot, bool) or not isinstance(raw_t4_tot, int) or raw_t4_tot < 0:
                hard["text_4gram_invalid_total_count"] = 1
                continue
            cnt = max(cnt, raw_t4_tot)
        for it in items:
            if isinstance(it, Mapping):
                sc_s = str(it.get("scope") or "").strip().lower()
                ng = str(it.get("ngram") or "").strip()
                if sc_s == "train_vs_eval" and ng and len(diag_spatial_4grams) < 10:
                    diag_spatial_4grams.append(ng)
        scope_raw = vs_payload.get("text_4gram_per_scope_counts")
        if scope_raw is not None:
            if not isinstance(scope_raw, Mapping) or not all(k in scope_raw for k in _REQUIRED_TEXT_4GRAM_SCOPE_KEYS):
                hard["text_4gram_missing_untruncated_scope_counts"] = max(1, cnt)
                continue
            bad_sc_val = False
            parsed_sc: dict[str, int] = {}
            for sk, sv in scope_raw.items():
                if isinstance(sv, bool) or not isinstance(sv, int) or sv < 0:
                    bad_sc_val = True
                    break
                parsed_sc[str(sk)] = int(sv)
            if bad_sc_val:
                hard["text_4gram_invalid_scope_counts"] = max(1, cnt)
                continue
            scope_counts_out = parsed_sc
            untruncated_scope_audit = True
            n_replay_gc = parsed_sc["replay_vs_general_check"]
            n_non_replay_gc = parsed_sc["train_non_replay_vs_general_check"]
            n_non_replay_all = parsed_sc["train_vs_eval"]
            n_scope_total = parsed_sc["total_shared"]
            if (
                n_replay_gc + n_non_replay_all != n_scope_total
                or n_scope_total < cnt
                or n_non_replay_gc > n_non_replay_all
            ):
                hard["text_4gram_replay_or_general_check"] = max(1, cnt)
                continue
            pair_raw = vs_payload.get("text_4gram_per_pair_counts")
            if pair_raw is not None:
                if not isinstance(pair_raw, Mapping):
                    hard["text_4gram_invalid_pair_counts"] = max(1, cnt)
                    continue
                pair_rep_sum = 0
                pair_tot_sum = 0
                bad_pair = False
                for pinfo in pair_raw.values():
                    if not isinstance(pinfo, Mapping):
                        bad_pair = True
                        break
                    pr = pinfo.get("replay_vs_general_check")
                    pt = pinfo.get("total")
                    if (
                        isinstance(pr, bool)
                        or not isinstance(pr, int)
                        or pr < 0
                        or isinstance(pt, bool)
                        or not isinstance(pt, int)
                        or pt < 0
                    ):
                        bad_pair = True
                        break
                    pair_rep_sum += pr
                    pair_tot_sum += pt
                if bad_pair or pair_rep_sum != n_replay_gc or pair_tot_sum != n_scope_total:
                    hard["text_4gram_replay_or_general_check"] = max(1, pair_rep_sum, n_replay_gc, cnt)
                    continue
            preview_unknown = 0
            preview_replay = 0
            for it in items:
                if not isinstance(it, Mapping):
                    preview_unknown += 1
                    continue
                sc_s = str(it.get("scope") or "").strip().lower()
                if sc_s == "replay_vs_general_check":
                    preview_replay += 1
                elif sc_s != "train_vs_eval":
                    preview_unknown += 1
            if preview_unknown > 0 or preview_replay > n_replay_gc:
                hard["text_4gram_replay_or_general_check"] = max(1, preview_unknown + max(preview_replay, n_replay_gc))
                continue
            diag_spatial_vs_gc_4gram_count = n_non_replay_gc
            hard_hits = n_replay_gc + (0 if allow_spatial_vs_gc_4grams else n_non_replay_gc)
            if hard_hits > 0:
                hard["text_4gram_replay_or_general_check"] = hard_hits
            diag_spatial_4gram_count = max(0, n_scope_total - hard_hits)
            continue

        # Legacy payload without `text_4gram_per_scope_counts`: fail closed whenever truncation is possible!
        if cnt > len(items):
            hard["text_4gram_replay_or_general_check"] = cnt - len(items)
            continue
        if len(items) >= _TEXT_4GRAM_PREVIEW_CAP:
            hard["text_4gram_missing_untruncated_scope_counts"] = len(items)
            continue
        gc_or_replay_hits = 0
        for it in items:
            if not isinstance(it, Mapping):
                gc_or_replay_hits += 1
                continue
            scope = str(it.get("scope") or "").strip().lower()
            pair = str(it.get("pair") or "").strip().lower()
            if scope != "train_vs_eval":
                gc_or_replay_hits += 1
            elif "general_check" in pair:
                diag_spatial_vs_gc_4gram_count += 1
                if not allow_spatial_vs_gc_4grams:
                    gc_or_replay_hits += 1
        if gc_or_replay_hits > 0:
            hard["text_4gram_replay_or_general_check"] = gc_or_replay_hits
        diag_spatial_4gram_count = max(0, cnt - gc_or_replay_hits)
    if hard:
        raise AssertionError(f"{label} verify_splits.py FAILED with hard contamination violations: {hard}")
    parts_raw = vs_payload.get("partitions")
    domain_counts: dict[str, Any] = {}
    if isinstance(parts_raw, Mapping):
        for pname, pinfo in sorted(parts_raw.items()):
            if isinstance(pinfo, Mapping) and isinstance(pinfo.get("domain_image_counts"), Mapping):
                domain_counts[str(pname)] = dict(pinfo["domain_image_counts"])
    if require_no_unknown_train_domain:
        tr_dom = domain_counts.get("train")
        if not isinstance(tr_dom, Mapping):
            raise AssertionError(
                f"{label} verify_splits.py missing partitions.train.domain_image_counts (cannot verify zero 'unknown' domain)"
            )
        unk_cnt = int(tr_dom.get("unknown") or 0)
        if unk_cnt > 0:
            raise AssertionError(
                f"{label} verify_splits.py FAILED: train partition has {unk_cnt} 'unknown'-domain images ({dict(tr_dom)})"
            )
    thresholds_raw = vs_payload.get("thresholds")
    return {
        "passed": True,
        "hard_violations": 0,
        "raw_total_violations": int(vs_payload.get("total_violations", diag_spatial_4gram_count) or 0),
        "raw_full_total_violations": int(
            vs_payload.get("full_total_violations", vs_payload.get("total_violations", diag_spatial_4gram_count)) or 0
        ),
        "untruncated_scope_audit": untruncated_scope_audit,
        "allow_spatial_vs_gc_4grams": bool(allow_spatial_vs_gc_4grams),
        "text_4gram_per_scope_counts": scope_counts_out,
        "diagnostic_spatial_text_4gram_count": diag_spatial_4gram_count,
        "diagnostic_spatial_vs_general_check_text_4gram_count": diag_spatial_vs_gc_4gram_count,
        "diagnostic_spatial_text_4gram_samples": diag_spatial_4grams,
        "diagnostic_synth_studio_lowfreq_count": int(vs_payload.get("diagnostic_synth_studio_lowfreq_count") or 0),
        "synth_secondary_check": (
            bool(thresholds_raw.get("synth_secondary_check"))
            if isinstance(thresholds_raw, Mapping) and "synth_secondary_check" in thresholds_raw
            else None
        ),
        "domain_image_counts": domain_counts,
        "pairs_checked_count": vs_payload.get("pairs_checked_count"),
    }


def _validate_assemble_phash_max_hamming(raw: Any) -> int:
    """Validate `--assemble-phash-max-hamming` in `[-1, 64]` (rejecting bools/non-ints)."""
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"assemble_phash_max_hamming must be an int in [-1, 64], got {raw!r}")
    if raw < -1 or raw > 64:
        raise ValueError(f"assemble_phash_max_hamming must be in [-1, 64], got {raw}")
    return int(raw)


def _audit_arm_s_verify_splits_payload(vs_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Backward-compatible wrapper around `_audit_verify_splits_payload` for Arm S."""
    return _audit_verify_splits_payload(vs_payload, label="Arm S")


def _select_arm_s_wise_ft_lambda(
    sweep: Mapping[str, Mapping[str, Any]],
    *,
    primary_prof: str,
    prim_lam: float,
    prim_key: str | None,
    base_general_acc_pct: float | None = None,
    base_general_axes: str | Path | Mapping[str, Any] | None = None,
    require_all_seeds_general: bool = False,
    allow_below_default_floor: bool = False,
) -> tuple[str | None, str, dict[str, dict[str, Any]], bool]:
    """Select WiSE-FT lambda strictly on Synth-Val (+ optional Synth-Val-CF) + General-Check-150 & F+ guardrails."""
    if not sweep:
        return None, "no_candidates", {}, False
    if base_general_acc_pct is not None:
        req_pct = float(base_general_acc_pct)
        min_gc = req_pct if allow_below_default_floor else max(ARM_S_GENERAL_CHECK_MIN_PCT, req_pct)
        derived_c = max(
            0,
            min(
                ARM_S_GENERAL_CHECK_EXPECTED_ITEMS,
                math.ceil(min_gc / 100.0 * ARM_S_GENERAL_CHECK_EXPECTED_ITEMS - 1.0e-3),
            ),
        )
        min_correct = derived_c if allow_below_default_floor else max(ARM_S_GENERAL_CHECK_MIN_CORRECT, derived_c)
    else:
        min_gc = ARM_S_GENERAL_CHECK_MIN_PCT
        min_correct = ARM_S_GENERAL_CHECK_MIN_CORRECT
    norm_base_axes = _load_base_general_axes_spec(base_general_axes) if base_general_axes is not None else None
    guardrails: dict[str, dict[str, Any]] = {}
    scores: dict[str, tuple[int, int, int, float, float, float, float]] = {}
    has_any_valid_macro = False
    for lk, entry in sweep.items():
        sv_m = ((entry.get("synth_val") or {}).get(primary_prof) or {}).get("metrics") or {}
        ps = sv_m.get("per_seed") or {}
        macros = [
            float(m["t2_t3_scene_macro_pct"])
            for m in ps.values()
            if isinstance(m, Mapping) and m.get("t2_t3_scene_macro_pct") is not None
        ]
        accs = [
            float(m["item_accuracy"])
            for m in ps.values()
            if isinstance(m, Mapping) and m.get("item_accuracy") is not None
        ]
        f_pluses = [
            float(m["F_plus_pct"] if m.get("F_plus_pct") is not None else m["FAR_pct"])
            for m in ps.values()
            if isinstance(m, Mapping) and (m.get("F_plus_pct") is not None or m.get("FAR_pct") is not None)
        ]
        macro_mean = (sum(macros) / len(macros)) if macros else None
        acc_mean = (sum(accs) / len(accs)) if accs else None
        f_plus_mean = (sum(f_pluses) / len(f_pluses)) if f_pluses else None

        # Optional Synth-Val-CF tie-breaker / diagnostic metric (still strictly non-sealed Synth-Val!)
        sv_cf_m = ((entry.get("synth_val_cf") or {}).get(primary_prof) or {}).get("metrics") or {}
        sv_cf_ps = sv_cf_m.get("per_seed") or {}
        cf_scores = [
            float(m["cf_bundle_acc_pct"] if m.get("cf_bundle_acc_pct") is not None else m["t2_t3_scene_macro_pct"])
            for m in sv_cf_ps.values()
            if isinstance(m, Mapping)
            and (m.get("cf_bundle_acc_pct") is not None or m.get("t2_t3_scene_macro_pct") is not None)
        ]
        cf_mean = (sum(cf_scores) / len(cf_scores)) if cf_scores else None

        raw_gc = entry.get("general_check_mean_accuracy_pct")
        gc_mean = float(raw_gc) if raw_gc is not None else None
        gc_by_seed = (
            entry.get("general_check_by_seed") if isinstance(entry.get("general_check_by_seed"), Mapping) else {}
        )
        per_seed_totals: dict[str, dict[str, int]] = {}
        total_correct_ok = True
        zero_drop_ok = True
        per_axis_min_delta: dict[str, int] = {}
        worst_axis_delta: int | None = None

        if gc_by_seed:
            for sk, s_entry in sorted(gc_by_seed.items()):
                sm = (s_entry.get("metrics") if isinstance(s_entry, Mapping) else None) or {}
                nc = sm.get("n_correct") if sm.get("n_correct") is not None else sm.get("total_correct")
                nt = sm.get("n_items") if sm.get("n_items") is not None else sm.get("total_items")
                if nc is None or nt is None:
                    if require_all_seeds_general or norm_base_axes is not None:
                        total_correct_ok = False
                else:
                    nc_i, nt_i = int(nc), int(nt)
                    per_seed_totals[str(sk)] = {"n_correct": nc_i, "n_items": nt_i}
                    if nt_i != ARM_S_GENERAL_CHECK_EXPECTED_ITEMS or nc_i < min_correct:
                        total_correct_ok = False
                if norm_base_axes is not None:
                    ax_raw = sm.get("axes") if isinstance(sm.get("axes"), Mapping) else sm.get("per_axis")
                    try:
                        parsed_ax = _extract_axes_correct_counts(ax_raw or {})
                    except ValueError:
                        zero_drop_ok = False
                        continue
                    for ax, base_nc in norm_base_axes.items():
                        ft_nc, ft_nt = parsed_ax[ax]
                        if ft_nt != 30:
                            zero_drop_ok = False
                        delta = ft_nc - base_nc
                        prev = per_axis_min_delta.get(ax)
                        per_axis_min_delta[ax] = delta if prev is None else min(prev, delta)
                        worst_axis_delta = delta if worst_axis_delta is None else min(worst_axis_delta, delta)
                        if delta < 0:
                            zero_drop_ok = False
        elif require_all_seeds_general or norm_base_axes is not None:
            total_correct_ok = False
            zero_drop_ok = norm_base_axes is None

        mean_floor_ok = gc_mean is not None and gc_mean + 1.0e-6 >= min_gc
        gen_ok = bool(mean_floor_ok and total_correct_ok and zero_drop_ok)
        f_plus_ok = f_plus_mean is not None and f_plus_mean <= ARM_S_SYNTH_VAL_MAX_F_PLUS_PCT + 1.0e-6
        if macro_mean is not None:
            has_any_valid_macro = True
        guardrails[lk] = {
            "general_check_mean_pct": gc_mean,
            "general_check_min_required_pct": min_gc,
            "general_check_min_correct": min_correct,
            "general_check_expected_items": ARM_S_GENERAL_CHECK_EXPECTED_ITEMS,
            "general_total_correct_ok": total_correct_ok,
            "general_per_seed_totals": per_seed_totals,
            "general_zero_drop_enforced": norm_base_axes is not None,
            "general_zero_drop_ok": zero_drop_ok,
            "general_per_axis_min_delta_items": per_axis_min_delta,
            "general_worst_axis_delta_items": worst_axis_delta,
            "general_guardrail_ok": gen_ok,
            "synth_val_f_plus_mean_pct": f_plus_mean,
            "synth_val_f_plus_max_pct": ARM_S_SYNTH_VAL_MAX_F_PLUS_PCT,
            "synth_f_plus_ok": f_plus_ok,
            "all_guardrails_ok": bool(gen_ok and f_plus_ok),
            "synth_val_t2_t3_scene_macro_pct": macro_mean,
            "synth_val_cf_score_pct": cf_mean,
            "synth_val_item_accuracy_pct": acc_mean,
        }
        scores[lk] = (
            int(gen_ok and f_plus_ok),
            int(gen_ok),
            int(f_plus_ok),
            macro_mean if macro_mean is not None else -1.0,
            cf_mean if cf_mean is not None else -1.0,
            acc_mean if acc_mean is not None else -1.0,
            -abs(float(lk) - prim_lam),
        )
    if not has_any_valid_macro:
        fallback = prim_key or next(iter(sweep))
        return fallback, "fallback_preregistered_missing_synth_val_macro", guardrails, False
    best_lk = max(sweep, key=lambda k: scores[k])
    meets = bool(guardrails[best_lk]["all_guardrails_ok"])
    basis = (
        "synth_val_guardrailed_t2_t3_scene_macro_pct"
        if meets
        else "synth_val_unqualified_fallback_t2_t3_scene_macro_pct"
    )
    return best_lk, basis, guardrails, meets


def _validate_placeholder_test_sft_config(cfg: Mapping[str, Any]) -> None:
    """Fail closed if an SFT config re-splits/evaluates placeholder `test` split or uses removed `warmup_ratio`."""
    if not isinstance(cfg, Mapping):
        raise ValueError(f"Expected mapping SFT config, got {type(cfg).__name__}")
    if "warmup_ratio" in cfg:
        raise ValueError(
            "Refusing SFT config containing removed key 'warmup_ratio' "
            "(Transformers 5.24+ / Halo 1.3.0 removed warmup_ratio; use fractional warmup_steps in [0, 1))."
        )
    if cfg.get("test_size") is not None:
        raise ValueError(
            f"Refusing SFT config with test_size={cfg.get('test_size')!r} on Arm R placeholder test split: "
            "Halo would concatenate train+test and repartition the synthetic placeholder row into training!"
        )
    for strat_key in ("eval_strategy", "evaluation_strategy"):
        if strat_key in cfg and cfg[strat_key] is not None:
            val = str(cfg[strat_key]).strip().lower()
            if val not in ("no", "none", ""):
                raise ValueError(
                    f"Refusing SFT config with {strat_key}={cfg[strat_key]!r} on Arm R placeholder test split "
                    "(must be 'no'; real eval runs on T-LESS-180)."
                )
    for bool_key in (
        "do_eval",
        "eval_on_start",
        "generate_eval_examples",
        "load_best_model_at_end",
        "gates_mtp_acceptance",
    ):
        if bool(cfg.get(bool_key, False)):
            raise ValueError(
                f"Refusing SFT config with {bool_key}=True on Arm R placeholder test split "
                "(evaluation on placeholder row is forbidden; real eval runs on T-LESS-180)."
            )


def _assert_standalone_base_adapter(adapter_dir: Path, *, consumer: str) -> dict[str, Any] | None:
    """Refuse non-standalone continuation/SMPO adapters when a caller expects a delta on pinned `model_560`."""
    lin_path = adapter_dir / ADAPTER_LINEAGE_FILENAME
    lineage: dict[str, Any] | None = None
    if lin_path.is_file():
        raw_lin = json.loads(lin_path.read_text(encoding="utf-8"))
        if not isinstance(raw_lin, Mapping):
            raise ValueError(f"{consumer} refuses malformed {ADAPTER_LINEAGE_FILENAME} in {adapter_dir}")
        lineage = dict(raw_lin)
        if lineage.get("standalone_on_pinned_base") is not True:
            raise ValueError(
                f"{consumer} refuses non-standalone adapter in {adapter_dir}: "
                f"standalone_on_pinned_base={lineage.get('standalone_on_pinned_base')!r}, "
                f"requires_base_type={lineage.get('requires_base_type')!r}, "
                f"source_run_id={lineage.get('source_run_id')!r}, "
                f"parent_uri={lineage.get('init_adapter_uri') or lineage.get('stage1_adapter_uri') or lineage.get('stage1_model_uri')!r}. "
                "Merge onto its exact parent model first (or pass --stage1-model-uri for SMPO)."
            )
    acfg_path = adapter_dir / "adapter_config.json"
    if acfg_path.is_file():
        acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
        if isinstance(acfg, Mapping):
            base_ref = str(acfg.get("base_model_name_or_path") or "").strip()
            hit = next((m for m in _NON_STANDALONE_BASE_MARKERS if m in base_ref), None)
            if hit is not None:
                raise ValueError(
                    f"{consumer} refuses adapter in {adapter_dir} whose adapter_config.json "
                    f"base_model_name_or_path={base_ref!r} points at temporary non-pinned merged/SMPO base ({hit!r})."
                )
    return lineage


def _preserve_latest_trainer_state(run_out_dir: Path, final_adapter: Path) -> Path | None:
    """Copy the newest `checkpoint-*/trainer_state.json` into `final_adapter` before pruning checkpoints."""
    dst = final_adapter / "trainer_state.json"
    if dst.is_file():
        return dst
    ckpts: list[tuple[int, Path]] = []
    for ck in run_out_dir.glob("checkpoint-*"):
        if not ck.is_dir():
            continue
        tail = ck.name.split("-")[-1]
        if tail.isdigit():
            ckpts.append((int(tail), ck))
    for _step, ck in sorted(ckpts, key=lambda pair: pair[0], reverse=True):
        cand = ck / "trainer_state.json"
        if cand.is_file():
            shutil.copy2(cand, dst)
            return dst
    return None


def _assert_no_symlinks_under(target_dir: Path, forbidden_root: Path, *, label: str = "merged_dir") -> None:
    """Fail closed if any symlink in `target_dir` is dangling or resolves inside `forbidden_root`."""
    if not target_dir.exists():
        return
    forb = forbidden_root.resolve()
    bad: list[str] = []
    for item in sorted(target_dir.rglob("*")):
        if not item.is_symlink():
            continue
        try:
            resolved = item.resolve(strict=True)
        except OSError:
            bad.append(f"{item.name}->DANGLING({os.readlink(item)!r})")
            continue
        if resolved == forb or resolved.is_relative_to(forb):
            bad.append(f"{item.name}->{resolved}")
    if bad:
        raise RuntimeError(
            f"Refusing to delete {forb}: {label} has {len(bad)} dangling/dependent symlink(s): {bad[:8]}"
        )


def _hb(tag: str, msg: str) -> None:
    sys.stdout.write(f"[{tag}] {msg}\n")
    sys.stdout.flush()


def _resolve_sft_cmd(ws: Path, resolved_cfg: Path) -> list[str]:
    halo_bin = shutil.which("halo")
    local_sft = ws / "scripts" / "training" / "sft.py"
    if halo_bin and local_sft.is_file():
        return [halo_bin, "launch", "sft", str(resolved_cfg), "-n", "1", "--root", str(ws)]
    if local_sft.is_file():
        return [sys.executable, str(local_sft), str(resolved_cfg)]
    if halo_bin:
        return [halo_bin, "launch", "sft", str(resolved_cfg), "-n", "1"]
    raise RuntimeError("Neither `halo` CLI nor bundled `scripts/training/sft.py` found")


def _resolve_smpo_cmd(ws: Path, resolved_cfg: Path) -> list[str]:
    halo_bin = shutil.which("halo")
    local_smpo = ws / "scripts" / "training" / "preference" / "smpo.py"
    if halo_bin and local_smpo.is_file():
        return [halo_bin, "launch", "preference/smpo", str(resolved_cfg), "-n", "1", "--root", str(ws)]
    if local_smpo.is_file():
        return [sys.executable, str(local_smpo), str(resolved_cfg)]
    if halo_bin:
        return [halo_bin, "launch", "preference/smpo", str(resolved_cfg), "-n", "1"]
    raise RuntimeError("Neither `halo` CLI nor bundled `scripts/training/preference/smpo.py` found")


def _validate_lora_and_optim_hparams(
    *,
    lora_r: Any,
    lora_alpha: Any,
    lora_dropout: Any,
    warmup_ratio: Any,
    weight_decay: Any,
    learning_rate: Any,
) -> None:
    if isinstance(lora_r, bool) or not isinstance(lora_r, int) or lora_r < 1:
        raise ValueError(f"lora_r must be an integer >= 1 (not bool/float), got {lora_r!r}")
    if isinstance(lora_alpha, bool) or not isinstance(lora_alpha, int) or lora_alpha < 1:
        raise ValueError(f"lora_alpha must be an integer >= 1 (not bool/float), got {lora_alpha!r}")
    for nm, val, lo, hi, hi_inc, allow_none in (
        ("lora_dropout", lora_dropout, 0.0, 1.0, False, False),
        ("warmup_ratio", warmup_ratio, 0.0, 1.0, False, True),
        ("weight_decay", weight_decay, 0.0, 1.0, True, True),
    ):
        if val is None and allow_none:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"{nm} must be finite float, got {val!r}")
        fv = float(val)
        if fv < lo or (fv > hi if hi_inc else fv >= hi):
            raise ValueError(f"{nm}={fv} out of valid range [{lo}, {hi}{']' if hi_inc else ')'}")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(float(learning_rate))
        or float(learning_rate) <= 0.0
    ):
        raise ValueError(f"learning_rate must be finite float > 0, got {learning_rate!r}")


SMPO_B2_MARKER = "<|turn>model\n<|channel>thought\n<channel|>"
SMPO_TURN_CLOSE_TOKEN = "<turn|>"
SMPO_GEMMA4_FORBIDDEN_COMPLETION_IDS = frozenset({100, 101, 105})


def _parse_optional_smpo_clip_arg(
    raw: Any,
    *,
    flag_name: str,
    kind: str,
) -> tuple[bool, float | None]:
    """Parse opt-in SMPO clip override (`''`/omitted -> unset, `'none'`/`'null'` -> `None`, else validated float)."""
    if raw is None:
        return False, None
    if isinstance(raw, bool):
        raise ValueError(f"{flag_name} cannot be a boolean, got {raw!r}")
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return False, None
        if stripped.lower() in ("none", "null"):
            return True, None
        try:
            val = float(stripped)
        except ValueError as exc:
            raise ValueError(f"{flag_name} expects 'none' or a float, got {raw!r}") from exc
    elif isinstance(raw, (int, float)):
        val = float(raw)
    else:
        raise ValueError(f"{flag_name} expects 'none' or a float, got {raw!r}")
    if not math.isfinite(val):
        raise ValueError(f"{flag_name} must be finite, got {raw!r}")
    if kind == "min_log_prob":
        if val >= 0.0:
            raise ValueError(f"{flag_name} must be < 0.0 (log probabilities are <= 0), got {val!r}")
    elif kind == "lower_clip_percentile":
        if not (0.0 < val <= 0.5):
            raise ValueError(f"{flag_name} must be in (0.0, 0.5], got {val!r}")
    else:
        raise ValueError(f"Unknown SMPO clip arg kind={kind!r}")
    return True, val


def _extract_answer_only_smpo_texts(
    prompt_base: str,
    chosen_suffix: str,
    rejected_suffix: str,
    *,
    full_chosen: str,
    full_rejected: str,
    marker: str = SMPO_B2_MARKER,
    turn_close: str = SMPO_TURN_CLOSE_TOKEN,
    row_index: int = 0,
) -> tuple[str, str, str]:
    """Move `(B2)` header into `prompt_text` and strip ONLY the single trailing newline after `<turn|>`."""
    if not chosen_suffix.startswith(marker) or not rejected_suffix.startswith(marker):
        raise AssertionError(f"Row {row_index}: completion suffix missing exact (B2) marker {marker!r}")
    prompt_text = prompt_base + marker
    if not prompt_text.endswith(marker):
        raise AssertionError(f"Row {row_index}: prompt_text failed to end with (B2) marker")
    if not full_chosen.startswith(prompt_text) or not full_rejected.startswith(prompt_text):
        raise AssertionError(f"Row {row_index}: full rendered completion does not start with (B2) prompt_text")
    sides: list[str] = []
    for side_name, suf in (("chosen", chosen_suffix), ("rejected", rejected_suffix)):
        body = suf[len(marker) :]
        if body.endswith(f"{turn_close}\n"):
            body = body[:-1]
        if not body.endswith(turn_close):
            raise AssertionError(
                f"Row {row_index}: {side_name} answer suffix does not end with {turn_close!r}: {body!r}"
            )
        if len(body) <= len(turn_close):
            raise AssertionError(f"Row {row_index}: {side_name} answer body before {turn_close!r} is empty")
        sides.append(body)
    return prompt_text, sides[0], sides[1]


def _validate_answer_only_smpo_token_ids(
    chosen_ids: Sequence[int],
    rejected_ids: Sequence[int],
    *,
    turn_close_id: int,
    max_completion_length: int,
    forbidden_ids: frozenset[int] | set[int] = SMPO_GEMMA4_FORBIDDEN_COMPLETION_IDS,
    row_index: int = 0,
) -> None:
    """Fail-closed invariants on pretokenized answer-only `chosen_input_ids`/`rejected_input_ids`."""
    c_list = [int(x) for x in chosen_ids]
    r_list = [int(x) for x in rejected_ids]
    if len(c_list) < 2 or len(r_list) < 2:
        raise AssertionError(f"Row {row_index}: answer-only ids must have len >= 2 (got {len(c_list)}, {len(r_list)})")
    if c_list == r_list:
        raise AssertionError(f"Row {row_index}: chosen_input_ids == rejected_input_ids ({c_list!r})")
    if c_list[-1] != int(turn_close_id) or r_list[-1] != int(turn_close_id):
        raise AssertionError(
            f"Row {row_index}: completions must end with turn_close_id={turn_close_id} "
            f"(got {c_list[-1]}, {r_list[-1]})"
        )
    if len(c_list) > int(max_completion_length) or len(r_list) > int(max_completion_length):
        raise AssertionError(
            f"Row {row_index}: completion exceeds max_completion_length={max_completion_length} "
            f"(got {len(c_list)}, {len(r_list)})"
        )
    bad_c = sorted(set(c_list).intersection(forbidden_ids))
    bad_r = sorted(set(r_list).intersection(forbidden_ids))
    if bad_c or bad_r:
        raise AssertionError(
            f"Row {row_index}: forbidden header/channel token ids leaked into completion (chosen={bad_c}, rejected={bad_r})"
        )


def _validate_smpo_config(cfg: Mapping[str, Any]) -> None:
    """Fail-closed contract guard for Halo 1.3.0 native VLM-SMPO Stage-2 training."""
    if not isinstance(cfg, Mapping):
        raise ValueError(f"Expected mapping SMPO config, got {type(cfg).__name__}")
    if "warmup_ratio" in cfg:
        raise ValueError(
            "VLM-SMPO forbids removed key 'warmup_ratio' "
            "(Transformers 5.24+ / Halo 1.3.0 removed warmup_ratio; use fractional warmup_steps in [0, 1))."
        )
    if "overwrite_output_dir" in cfg:
        raise ValueError(
            "VLM-SMPO forbids removed/deprecated key 'overwrite_output_dir' "
            "(Transformers 5.24+ / Halo 1.3.0 rejects undeclared keys; run directories are created fresh)."
        )
    raw_ratio = cfg.get("chosen_sft_ratio")
    if (
        isinstance(raw_ratio, bool)
        or not isinstance(raw_ratio, (int, float))
        or not math.isfinite(float(raw_ratio))
        or not math.isclose(float(raw_ratio), MANDATORY_SMPO_CHOSEN_SFT_RATIO, abs_tol=1.0e-12)
    ):
        raise ValueError(
            f"VLM-SMPO requires chosen_sft_ratio == 1.0 (halo/trainers/preference/smpo.py:285 adds "
            f"(1 - ratio) * rejected_sft_loss!), got {raw_ratio!r}"
        )
    if cfg.get("resume_from_checkpoint") not in (None, "", False):
        raise ValueError(
            f"Refusing SMPO config with resume_from_checkpoint={cfg.get('resume_from_checkpoint')!r}: "
            "Stage-2 SMPO MUST load a merged Stage-1 checkpoint + fresh LoRA adapter."
        )
    if bool(cfg.get("padding_free", False)):
        raise ValueError("VLM-SMPO requires padding_free=False (VLM collator rejects padding_free).")
    if int(cfg.get("dataloader_num_workers", -1)) != 0:
        raise ValueError(
            f"Colab VLM-SMPO requires dataloader_num_workers=0, got {cfg.get('dataloader_num_workers')!r}"
        )
    for strat_key in ("eval_strategy", "evaluation_strategy"):
        if strat_key in cfg and cfg[strat_key] is not None:
            sv = str(cfg[strat_key]).strip().lower()
            if sv not in ("no", "none", ""):
                raise ValueError(f"VLM-SMPO requires {strat_key}='no', got {cfg[strat_key]!r}")
    for forbidden_bool in ("do_eval", "eval_on_start", "generate_eval_examples", "load_best_model_at_end"):
        if bool(cfg.get(forbidden_bool, False)):
            raise ValueError(f"VLM-SMPO forbids {forbidden_bool}=True")
    for forbidden_sft_key in ("images_field", "conversation_field", "assistant_message_template", "packing"):
        if cfg.get(forbidden_sft_key) is not None:
            raise ValueError(
                f"VLM-SMPO config must omit SFT-only key {forbidden_sft_key!r} (auto-reads images/prompt/chosen/rejected)"
            )
    if not bool(cfg.get("use_peft", False)):
        raise ValueError("VLM-SMPO Stage-2 requires fresh LoRA (use_peft=True).")
    mods = tuple(str(m) for m in (cfg.get("lora_target_modules") or ()))
    if set(mods) != set(ALLOWED_LORA_TARGET_MODULES) or len(mods) != len(ALLOWED_LORA_TARGET_MODULES):
        raise ValueError(
            f"VLM-SMPO lora_target_modules must be exactly {list(ALLOWED_LORA_TARGET_MODULES)}, got {list(mods)}"
        )
    beta = cfg.get("beta")
    if (
        isinstance(beta, bool)
        or not isinstance(beta, (int, float))
        or not math.isfinite(float(beta))
        or float(beta) <= 0.0
    ):
        raise ValueError(f"VLM-SMPO beta must be finite > 0, got {beta!r}")
    loss_type = str(cfg.get("loss_type") or "")
    if loss_type not in ("smooth_lower_bound", "sigmoid", "hinge", "ipo"):
        raise ValueError(f"Unsupported VLM-SMPO loss_type={loss_type!r}")
    t_margin = cfg.get("target_margin")
    if (
        isinstance(t_margin, bool)
        or not isinstance(t_margin, (int, float))
        or not math.isfinite(float(t_margin))
        or float(t_margin) < 0.0
    ):
        raise ValueError(f"VLM-SMPO target_margin must be finite >= 0, got {t_margin!r}")
    if bool(cfg.get("use_margin_schedule", True)):
        i_margin = cfg.get("initial_margin")
        if (
            isinstance(i_margin, bool)
            or not isinstance(i_margin, (int, float))
            or not math.isfinite(float(i_margin))
            or float(i_margin) < 0.0
            or float(i_margin) >= float(t_margin)
        ):
            raise ValueError(
                f"VLM-SMPO use_margin_schedule=True requires 0 <= initial_margin ({i_margin!r}) < target_margin ({t_margin!r})"
            )
    ml = int(cfg.get("max_length") or 0)
    mpl = int(cfg.get("max_prompt_length") or 0)
    mcl = int(cfg.get("max_completion_length") or 0)
    if ml <= 0 or mpl <= 0 or mcl <= 0 or (mpl + mcl > ml):
        raise ValueError(
            f"Invalid VLM-SMPO length budget: max_prompt_length ({mpl}) + max_completion_length ({mcl}) "
            f"must be <= max_length ({ml}) and all positive"
        )
    if "min_log_prob" in cfg and cfg["min_log_prob"] is not None:
        mlp = cfg["min_log_prob"]
        if (
            isinstance(mlp, bool)
            or not isinstance(mlp, (int, float))
            or not math.isfinite(float(mlp))
            or float(mlp) >= 0.0
        ):
            raise ValueError(f"VLM-SMPO min_log_prob must be None or finite float < 0.0, got {mlp!r}")
    if "lower_clip_percentile" in cfg and cfg["lower_clip_percentile"] is not None:
        lcp = cfg["lower_clip_percentile"]
        if (
            isinstance(lcp, bool)
            or not isinstance(lcp, (int, float))
            or not math.isfinite(float(lcp))
            or not (0.0 < float(lcp) <= 0.5)
        ):
            raise ValueError(f"VLM-SMPO lower_clip_percentile must be None or finite float in (0, 0.5], got {lcp!r}")
    if cfg.get("test_size") is not None:
        raise ValueError(f"VLM-SMPO forbids test_size={cfg.get('test_size')!r} re-splitting")


def _build_resolved_sft_config(
    base_cfg: Mapping[str, Any],
    *,
    spec: Mapping[str, Any],
    model_dir: Path,
    marker_override: str | None,
    dataset_dir: Path,
    output_dir: Path,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    learning_rate: float,
    warmup_ratio: float | None,
    weight_decay: float | None,
    seed: int,
    lora_target_modules: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build and validate the resolved Halo 1.3.0 SFT YAML dict (fractional `warmup_steps`, never `warmup_ratio`)."""
    if not isinstance(base_cfg, Mapping):
        raise ValueError(f"Expected mapping base SFT YAML, got {type(base_cfg).__name__}")
    cfg = dict(base_cfg)
    _validate_placeholder_test_sft_config(cfg)
    cfg.pop("warmup_ratio", None)
    cfg["model_name_or_path"] = model_dir.as_posix()
    if marker_override is not None:
        cfg["assistant_message_template"] = marker_override
    cfg["dataset"] = [dataset_dir.as_posix()]
    cfg["output_dir"] = output_dir.as_posix()
    cfg["per_device_train_batch_size"] = int(spec.get("per_device_train_batch_size", 1))
    cfg["gradient_accumulation_steps"] = int(spec.get("gradient_accumulation_steps", 16))
    cfg["num_train_epochs"] = float(spec.get("num_train_epochs", 2.0))
    save_steps = int(spec.get("save_steps", 0) or 0)
    save_total_limit = int(spec.get("save_total_limit", 2) or 2)
    if spec.get("max_steps") is not None and int(spec["max_steps"]) > 0:
        max_st = int(spec["max_steps"])
        cfg["max_steps"] = max_st
        cfg["save_strategy"] = "steps"
        if 0 < save_steps < max_st:
            cfg["save_steps"] = save_steps
            cfg["save_total_limit"] = max(2, save_total_limit)
        else:
            cfg["save_steps"] = max_st
    elif save_steps > 0:
        cfg["save_strategy"] = "steps"
        cfg["save_steps"] = save_steps
        cfg["save_total_limit"] = max(2, save_total_limit)
    else:
        cfg["save_strategy"] = "epoch"
    cfg["save_only_model"] = True
    cfg["max_length"] = int(spec.get("max_length", 3072))
    cfg["learning_rate"] = float(learning_rate)
    if warmup_ratio is not None:
        cfg["warmup_steps"] = float(warmup_ratio)
    if weight_decay is not None:
        cfg["weight_decay"] = float(weight_decay)
    cfg["lora_r"] = lora_r
    cfg["lora_alpha"] = lora_alpha
    cfg["lora_dropout"] = float(lora_dropout)
    if lora_target_modules is not None:
        cfg["lora_target_modules"] = (
            lora_target_modules if isinstance(lora_target_modules, str) else list(lora_target_modules)
        )
    elif base_cfg.get("lora_target_modules"):
        raw_tm = base_cfg["lora_target_modules"]
        cfg["lora_target_modules"] = raw_tm if isinstance(raw_tm, str) else list(raw_tm)
    else:
        cfg["lora_target_modules"] = list(ALLOWED_LORA_TARGET_MODULES)
    cfg["dataloader_num_workers"] = 0
    cfg["logging_steps"] = 2
    cfg["logging_first_step"] = True
    cfg["report_to"] = "none"
    cfg["seed"] = int(seed)
    _validate_placeholder_test_sft_config(cfg)
    return cfg


def _build_resolved_smpo_config(
    base_cfg: Mapping[str, Any],
    *,
    spec: Mapping[str, Any],
    model_dir: Path,
    dataset_dir: Path,
    output_dir: Path,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    learning_rate: float,
    warmup_ratio: float | None,
    weight_decay: float | None,
    max_length: int,
    max_prompt_length: int,
    max_completion_length: int,
    seed: int,
    lora_target_modules: str | Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build and validate the resolved Halo 1.3.0 VLM-SMPO YAML dict (fractional `warmup_steps`, never `warmup_ratio`)."""
    if not isinstance(base_cfg, Mapping):
        raise ValueError(f"Expected mapping base SMPO YAML, got {type(base_cfg).__name__}")
    cfg = dict(base_cfg)
    cfg.pop("resume_from_checkpoint", None)
    cfg.pop("max_steps", None)
    cfg.pop("warmup_ratio", None)
    cfg.pop("warmup_steps", None)
    cfg.pop("overwrite_output_dir", None)
    for sft_only in ("images_field", "conversation_field", "assistant_message_template", "packing"):
        cfg.pop(sft_only, None)
    cfg["model_name_or_path"] = model_dir.as_posix()
    cfg["attn_implementation"] = "sdpa"
    cfg["moe_balancing"] = "none"
    cfg["expert_parallel_size"] = 1
    cfg["fp32_experts"] = False
    cfg["dataset"] = [dataset_dir.as_posix()]
    cfg["pad_token"] = "<pad>"
    cfg["beta"] = float(spec.get("smpo_beta", 1.0))
    cfg["loss_type"] = str(spec.get("smpo_loss_type", "smooth_lower_bound"))
    use_sched = bool(spec.get("use_margin_schedule", True))
    cfg["use_margin_schedule"] = use_sched
    if use_sched:
        cfg["initial_margin"] = float(spec.get("smpo_initial_margin", 0.15))
    else:
        cfg.pop("initial_margin", None)
    cfg["target_margin"] = float(spec.get("smpo_target_margin", 0.35))
    cfg["chosen_sft_ratio"] = MANDATORY_SMPO_CHOSEN_SFT_RATIO
    if "smpo_min_log_prob" in spec:
        raw_mlp = spec["smpo_min_log_prob"]
        cfg["min_log_prob"] = None if raw_mlp is None else float(raw_mlp)
    if "smpo_lower_clip_percentile" in spec:
        raw_lcp = spec["smpo_lower_clip_percentile"]
        cfg["lower_clip_percentile"] = None if raw_lcp is None else float(raw_lcp)
    cfg["padding_free"] = False
    cfg["max_length"] = int(max_length)
    cfg["max_prompt_length"] = int(max_prompt_length)
    cfg["max_completion_length"] = int(max_completion_length)
    cfg["per_device_train_batch_size"] = int(spec.get("per_device_train_batch_size", 1))
    cfg["gradient_accumulation_steps"] = int(spec.get("gradient_accumulation_steps", 16))
    cfg["num_train_epochs"] = float(spec.get("num_train_epochs", 1.0))
    save_steps = int(spec.get("save_steps", 40) or 0)
    save_total_limit = int(spec.get("save_total_limit", 2) or 2)
    if spec.get("max_steps") is not None and int(spec["max_steps"]) > 0:
        max_st = int(spec["max_steps"])
        cfg["max_steps"] = max_st
        cfg["save_strategy"] = "steps"
        cfg["save_steps"] = save_steps if 0 < save_steps < max_st else max_st
        cfg["save_total_limit"] = max(2, save_total_limit)
    elif save_steps > 0:
        cfg["save_strategy"] = "steps"
        cfg["save_steps"] = save_steps
        cfg["save_total_limit"] = max(2, save_total_limit)
    else:
        cfg["save_strategy"] = "epoch"
    cfg["save_only_model"] = True
    cfg["learning_rate"] = float(learning_rate)
    cfg["lr_scheduler_type"] = "cosine"
    cfg["warmup_steps"] = float(0.05 if warmup_ratio is None else warmup_ratio)
    if weight_decay is not None:
        cfg["weight_decay"] = float(weight_decay)
    cfg["gradient_checkpointing"] = True
    cfg["bf16"] = True
    cfg["use_peft"] = True
    cfg["lora_r"] = lora_r
    cfg["lora_alpha"] = lora_alpha
    cfg["lora_dropout"] = float(lora_dropout)
    if lora_target_modules is not None:
        cfg["lora_target_modules"] = (
            lora_target_modules if isinstance(lora_target_modules, str) else list(lora_target_modules)
        )
    elif base_cfg.get("lora_target_modules"):
        raw_tm = base_cfg["lora_target_modules"]
        cfg["lora_target_modules"] = raw_tm if isinstance(raw_tm, str) else list(raw_tm)
    else:
        cfg["lora_target_modules"] = list(ALLOWED_LORA_TARGET_MODULES)
    cfg["output_dir"] = output_dir.as_posix()
    cfg["eval_strategy"] = "no"
    cfg["generate_eval_examples"] = False
    cfg["logging_steps"] = 1
    cfg["logging_first_step"] = True
    cfg["report_to"] = "none"
    cfg["remove_unused_columns"] = False
    cfg["dataloader_num_workers"] = 0
    cfg["seed"] = int(seed)
    cfg["data_seed"] = int(seed)
    _validate_smpo_config(cfg)
    return cfg


def _validate_smpo_pair_summary(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of `build_smpo_pairs.py` output manifest (`65ef65f9`)."""
    if not isinstance(summary, Mapping):
        raise AssertionError(f"smpo_summary.json must be a mapping, got {type(summary).__name__}")
    if bool(summary.get("dry_run", False)):
        raise AssertionError("smpo_summary.json unexpectedly has dry_run=True")
    if bool(summary.get("include_margin", False)):
        raise AssertionError("SMPO dataset must have include_margin=False for Halo 1.3.0 VLM_SMPO_FEATURES parity")
    cols = list(summary.get("dataset_columns") or [])
    if "margin" in cols or set(cols) != {"images", "prompt", "chosen", "rejected"}:
        raise AssertionError(f"Unexpected SMPO dataset_columns={cols!r}; expected images/prompt/chosen/rejected")
    if not bool(summary.get("roundtrip_row0_verified", False)):
        raise AssertionError("smpo_summary.json failed roundtrip_row0_verified check")
    sc = summary.get("split_counts")
    if not isinstance(sc, Mapping) or int(sc.get("train") or 0) <= 0:
        raise AssertionError(f"smpo_summary.json missing non-empty train split: {sc!r}")
    if "test" in sc and bool(summary.get("test_is_placeholder", False)):
        raise AssertionError("SMPO dataset must be train-only (no duplicated placeholder test split)")
    pa = summary.get("privilege_free_audit")
    if not isinstance(pa, Mapping) or pa.get("verified") is not True:
        raise AssertionError(f"SMPO privilege_free_audit failed: {pa!r}")
    if pa.get("all_hidden_chosen_are_abstentions") is not True:
        raise AssertionError(f"SMPO privilege_free_audit hidden abstention check failed: {pa!r}")
    return {
        "train_pairs": int(sc["train"]),
        "split_keys": sorted(sc.keys()),
        "dataset_columns": cols,
        "include_margin": False,
        "roundtrip_row0_verified": True,
        "privilege_free_audit": dict(pa),
        "abstention_balance": dict(summary.get("abstention_balance") or {}),
        "view_counts": dict(summary.get("view_counts") or {}),
        "delta_len_tokens": dict(summary.get("delta_len_tokens") or {}),
        "counts_by_pair_type": dict(summary.get("counts_by_pair_type") or {}),
    }


def _build_tless_eval_cmd(
    *,
    model_dir: Path,
    tless_jsonl: Path,
    out_json: Path,
    prompt_profile: str,
    expected_soft_tokens: int,
    seeds: Sequence[int],
    do_sample: bool = False,
) -> list[str]:
    """Shared `eval_trace.py` command builder guaranteeing identical seed/sampling/budget parity for Base & Arm R."""
    seeds_csv = ",".join(str(int(s)) for s in seeds)
    if not seeds_csv:
        raise ValueError("seeds must be non-empty for T-LESS evaluation")
    cmd = [
        sys.executable,
        "gemma_trace/eval/eval_trace.py",
        "--model",
        str(model_dir),
        "--processor",
        str(model_dir),
        "--expected-soft-tokens",
        str(int(expected_soft_tokens)),
        "--prompt-profile",
        str(prompt_profile),
        "--seeds",
        seeds_csv,
        "--eval-jsonl",
        str(tless_jsonl),
        "--closed-loop",
        "--output-json",
        str(out_json),
    ]
    if do_sample:
        cmd.append("--do-sample")
    return cmd


def _load_frozen_eval_ids(jsonl_path: Path) -> set[str]:
    ids: set[str] = set()
    for row in _read_jsonl(jsonl_path):
        rid = str(row.get("id") or "").strip()
        if rid:
            ids.add(rid)
    return ids


_VALID_BASE_TLESS_PROFILES: frozenset[str] = frozenset({"P0", "P1", "P1_think_560"})


def _collect_hf_secrets() -> list[str]:
    """Gather active HF tokens (env + stored CLI cache) solely for secret redaction in logs/warnings."""
    out: list[str] = []
    for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        v = (os.environ.get(k) or "").strip()
        if v and v not in out:
            out.append(v)
    with contextlib.suppress(Exception):
        stored = (_read_stored_hf_cli_token() or "").strip()
        if stored and stored not in out:
            out.append(stored)
    return out


def _validate_skip_profiles(raw_profiles: Sequence[str]) -> set[str]:
    cleaned = {str(p).strip() for p in raw_profiles if str(p).strip()}
    unknown = sorted(cleaned - _VALID_BASE_TLESS_PROFILES)
    if unknown:
        raise ValueError(
            f"Unknown --skip-profiles label(s) {unknown}; valid labels: {sorted(_VALID_BASE_TLESS_PROFILES)}"
        )
    return cleaned


def _verify_resume_prepare_560_manifest(
    *,
    repo_id: str,
    repo_type: str,
    path_in_repo: str,
    work_root: Path,
    expected_model_id: str,
    expected_revision: str,
    expected_soft_tokens: int,
) -> tuple[bool, str]:
    """Verify remote `01_prepare_560.json` matches pinned model/revision/soft-token budget before resuming."""
    probe_path = work_root / "_resume_probe_01_prepare_560.json"
    probe_path.unlink(missing_ok=True)
    ok_dl, dl_err = _try_download_existing_hf_report(
        repo_id=repo_id,
        repo_type=repo_type,
        path_in_repo=path_in_repo,
        filename="01_prepare_560.json",
        dst_path=probe_path,
    )
    if not ok_dl:
        return False, f"remote 01_prepare_560.json unavailable ({dl_err or 'missing'})"
    try:
        m = json.loads(probe_path.read_text(encoding="utf-8"))
        if not isinstance(m, Mapping):
            return False, "remote 01_prepare_560.json is not a JSON object"
        src_model = str(m.get("source_model_id") or "")
        pin_rev = str(m.get("pinned_revision") or "")
        res_rev = str(m.get("resolved_snapshot_commit") or "")
        max_soft = m.get("max_soft_tokens")
        exp_img = m.get("expanded_image_tokens")
        if src_model != expected_model_id:
            return False, f"model_id mismatch: remote={src_model!r} vs expected={expected_model_id!r}"
        if pin_rev != expected_revision or (res_rev and res_rev != expected_revision):
            return (
                False,
                f"revision mismatch: pinned={pin_rev!r} resolved={res_rev!r} vs expected={expected_revision!r}",
            )
        if max_soft is None or int(max_soft) != int(expected_soft_tokens):
            return False, f"max_soft_tokens mismatch: remote={max_soft!r} vs expected={expected_soft_tokens}"
        if exp_img is not None and int(exp_img) != int(expected_soft_tokens):
            return False, f"expanded_image_tokens mismatch: remote={exp_img!r} vs expected={expected_soft_tokens}"
        return True, "matched"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
    finally:
        probe_path.unlink(missing_ok=True)


def _extract_tless_metrics(
    eval_obj: Mapping[str, Any],
    *,
    expected_seeds: Sequence[int] | None = None,
    expected_item_ids: set[str] | None = None,
    strict_seed_set: bool = False,
    expected_prompt_profile: str | None = None,
    expected_soft_tokens: int | None = None,
    expected_do_sample: bool | None = None,
    require_per_seed_records: bool = False,
) -> dict[str, Any]:
    per_seed = eval_obj.get("per_seed_metrics")
    if not isinstance(per_seed, Mapping) or not per_seed:
        raise ValueError("T-LESS eval report missing non-empty `per_seed_metrics`")
    exp_keys: set[str] | None = None
    if expected_seeds is not None:
        exp_keys = {str(int(s)) for s in expected_seeds}
        got_keys = {str(k) for k in per_seed}
        missing_seeds = sorted(exp_keys - got_keys)
        if missing_seeds:
            raise ValueError(f"T-LESS eval report missing expected seeds {missing_seeds} (got {sorted(got_keys)})")
        if strict_seed_set and got_keys != exp_keys:
            extra_seeds = sorted(got_keys - exp_keys)
            raise ValueError(
                f"T-LESS eval report has unexpected extra seeds {extra_seeds} (expected {sorted(exp_keys)})"
            )
    if expected_prompt_profile is not None:
        got_prof = str(eval_obj.get("prompt_profile") or "").strip()
        if got_prof != expected_prompt_profile:
            raise ValueError(
                f"T-LESS eval prompt_profile mismatch: got {got_prof!r}, expected {expected_prompt_profile!r}"
            )
    if expected_soft_tokens is not None:
        got_exp = eval_obj.get("expected_soft_tokens")
        got_proc = eval_obj.get("processor_max_soft_tokens")
        if got_exp is None or got_proc is None:
            raise ValueError(
                f"T-LESS eval missing soft-token metadata: expected_soft_tokens={got_exp!r}, "
                f"processor_max_soft_tokens={got_proc!r}"
            )
        if int(got_exp) != int(expected_soft_tokens) or int(got_proc) != int(expected_soft_tokens):
            raise ValueError(
                f"T-LESS eval soft-token mismatch: expected_soft_tokens={got_exp!r}, "
                f"processor_max_soft_tokens={got_proc!r}, required={expected_soft_tokens}"
            )
    if expected_do_sample is not None:
        got_sample = eval_obj.get("do_sample")
        if not isinstance(got_sample, bool) or got_sample is not bool(expected_do_sample):
            raise ValueError(
                f"T-LESS eval do_sample mismatch: got {got_sample!r}, expected {bool(expected_do_sample)!r}"
            )
    if expected_item_ids:
        if require_per_seed_records:
            for sk in sorted(per_seed):
                m_entry = per_seed[sk] if isinstance(per_seed[sk], Mapping) else {}
                raw_n = m_entry.get("n_items")
                if raw_n is None or int(raw_n) != len(expected_item_ids):
                    raise ValueError(
                        f"T-LESS eval seed {sk} n_items mismatch: got {raw_n!r} vs frozen {len(expected_item_ids)}"
                    )
        per_seed_recs = eval_obj.get("per_seed_records")
        if isinstance(per_seed_recs, Mapping) and per_seed_recs:
            rec_keys = {str(k) for k in per_seed_recs}
            if require_per_seed_records and exp_keys is not None and rec_keys != exp_keys:
                raise ValueError(
                    f"T-LESS eval per_seed_records keys {sorted(rec_keys)} != expected seeds {sorted(exp_keys)}"
                )
            for sk, recs in sorted(per_seed_recs.items()):
                if not isinstance(recs, list) or not recs:
                    raise ValueError(f"Malformed or empty per_seed_records for seed {sk!r}")
                if require_per_seed_records and len(recs) != len(expected_item_ids):
                    raise ValueError(
                        f"T-LESS eval seed {sk} record count {len(recs)} != frozen {len(expected_item_ids)}"
                    )
                got_ids = {str(r.get("id") or "").strip() for r in recs if isinstance(r, Mapping) and r.get("id")}
                if got_ids != expected_item_ids:
                    raise ValueError(
                        f"T-LESS eval seed {sk} item ID mismatch: got {len(got_ids)} vs frozen {len(expected_item_ids)}"
                    )
        elif require_per_seed_records:
            raise ValueError("T-LESS eval report missing non-empty `per_seed_records` required for resume")
    out_seeds: dict[str, Any] = {}
    for sk in sorted(per_seed):
        m = per_seed[sk] if isinstance(per_seed[sk], Mapping) else {}
        out_seeds[str(sk)] = {
            "n_items": m.get("n_items"),
            "item_accuracy": m.get("item_accuracy"),
            "t2_t3_scene_macro_pct": m.get("t2_t3_scene_macro_pct"),
            "cf_bundle_acc_pct": m.get("cf_bundle_acc_pct"),
            "U_plus_pct": m.get("U_plus_pct"),
            "F_plus_pct": m.get("F_plus_pct"),
            "invalid_output_rate_pct": m.get("invalid_output_rate_pct"),
        }
    return {
        "prompt_profile": eval_obj.get("prompt_profile"),
        "expected_soft_tokens": eval_obj.get("expected_soft_tokens"),
        "processor_max_soft_tokens": eval_obj.get("processor_max_soft_tokens"),
        "closed_loop_executed_episodes": eval_obj.get("closed_loop_executed_episodes"),
        "aggregate_metrics": eval_obj.get("aggregate_metrics"),
        "per_seed": out_seeds,
    }


_REQUIRED_GENERAL_AXES: tuple[str, ...] = ("if", "knowledge", "math", "tool_calls", "vqa_ocr")


def _extract_general_metrics(
    gen_obj: Mapping[str, Any],
    *,
    require_all_axes: bool = True,
    expected_seed: int | None = None,
    expected_n_items: int | None = None,
    expected_soft_tokens: int | None = None,
    expected_do_sample: bool | None = None,
    expect_base_no_adapter: bool = False,
) -> dict[str, Any]:
    """Extract canonical `general_check.py` metrics (`n_items`, `n_correct`, `axes`), failing closed if missing."""
    axes_raw = gen_obj.get("axes")
    if not isinstance(axes_raw, Mapping) or not axes_raw:
        axes_raw = gen_obj.get("per_axis") if isinstance(gen_obj.get("per_axis"), Mapping) else None
    if not isinstance(axes_raw, Mapping) or not axes_raw:
        raise ValueError(f"General-Check report missing canonical `axes` mapping (keys={sorted(gen_obj)})")
    seen_norm_axes: dict[str, str] = {}
    for raw_k in axes_raw:
        raw_ks = str(raw_k)
        nk = _normalize_general_axis_name(raw_ks)
        if nk in seen_norm_axes:
            raise ValueError(
                f"General-Check report contains colliding axes {seen_norm_axes[nk]!r} and {raw_ks!r} "
                f"(both normalize to {nk!r})"
            )
        seen_norm_axes[nk] = raw_ks
    if require_all_axes:
        missing_ax = [ax for ax in _REQUIRED_GENERAL_AXES if ax not in seen_norm_axes]
        if missing_ax:
            raise ValueError(f"General-Check report missing required axes {missing_ax} (got {sorted(axes_raw)})")
    n_items = gen_obj.get("n_items")
    if n_items is None:
        n_items = gen_obj.get("total_items")
    n_correct = gen_obj.get("n_correct")
    if n_correct is None:
        n_correct = gen_obj.get("total_correct")
    mean_acc = gen_obj.get("mean_accuracy_pct")
    if n_items is None or n_correct is None or mean_acc is None:
        raise ValueError(
            f"General-Check report missing required counts: n_items={n_items!r}, "
            f"n_correct={n_correct!r}, mean_accuracy_pct={mean_acc!r}"
        )
    if expected_seed is not None:
        got_seed = gen_obj.get("seed")
        if got_seed is None or int(got_seed) != int(expected_seed):
            raise ValueError(f"General-Check seed mismatch: got {got_seed!r}, expected {expected_seed}")
    if expected_n_items is not None and int(n_items) != int(expected_n_items):
        raise ValueError(f"General-Check n_items mismatch: got {int(n_items)}, expected {int(expected_n_items)}")
    if expected_soft_tokens is not None:
        for st_key in ("expected_soft_tokens", "processor_max_soft_tokens", "max_soft_tokens", "soft_tokens"):
            if st_key in gen_obj and gen_obj[st_key] is not None and int(gen_obj[st_key]) != int(expected_soft_tokens):
                raise ValueError(
                    f"General-Check {st_key} mismatch: got {gen_obj[st_key]!r}, expected {expected_soft_tokens}"
                )
    if expected_do_sample is not None:
        if "do_sample" in gen_obj and gen_obj["do_sample"] is not None:
            if not isinstance(gen_obj["do_sample"], bool) or gen_obj["do_sample"] is not bool(expected_do_sample):
                raise ValueError(
                    f"General-Check do_sample mismatch: got {gen_obj['do_sample']!r}, "
                    f"expected {bool(expected_do_sample)!r}"
                )
        elif expected_do_sample:
            raise ValueError("General-Check report missing do_sample=True metadata")
    if expect_base_no_adapter and gen_obj.get("adapter") is not None:
        raise ValueError(f"General-Check base report unexpectedly references adapter={gen_obj.get('adapter')!r}")
    return {
        "seed": gen_obj.get("seed"),
        "n_items": int(n_items),
        "n_correct": int(n_correct),
        "total_items": int(n_items),
        "total_correct": int(n_correct),
        "mean_accuracy_pct": float(mean_acc),
        "axes": dict(axes_raw),
        "per_axis": dict(axes_raw),
    }


def _try_download_existing_hf_report(
    *,
    repo_id: str,
    repo_type: str,
    path_in_repo: str,
    filename: str,
    dst_path: Path,
) -> tuple[bool, str | None]:
    """Best-effort download of an already-checkpointed report JSON from private HF for `--resume-from-hf`."""
    if not repo_id:
        return False, "empty_repo_id"
    remote_file = f"{path_in_repo.strip('/')}/reports/{filename}"
    try:
        hub_mod = importlib.import_module("huggingface_hub")
        tok = os.environ.get("HF_TOKEN") or _read_stored_hf_cli_token() or None
        cached = hub_mod.hf_hub_download(
            repo_id=repo_id,
            filename=remote_file,
            repo_type=repo_type,
            token=tok,
        )
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached, dst_path)
        return True, None
    except Exception as exc:
        return False, type(exc).__name__


def _parse_named_uris(raw: str) -> list[tuple[str, str]]:
    """Parse comma-separated `name=uri` pairs (e.g. `synth_val_p3=hf://.../v5_synth_val_p3.tar.gz`)."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for part in str(raw or "").split(","):
        item = part.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected name=uri in --synth-val-uris, got {item!r}")
        name, uri = item.split("=", 1)
        clean_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("_")
        clean_uri = uri.strip()
        if not clean_name or not clean_uri:
            raise ValueError(f"Invalid empty name or uri in --synth-val-uris entry {item!r}")
        if clean_name in seen:
            raise ValueError(f"Duplicate benchmark name {clean_name!r} in --synth-val-uris")
        seen.add(clean_name)
        out.append((clean_name, clean_uri))
    return out


class _PeriodicAdapterUploader:
    """Background daemon uploading completed `checkpoint-N` LoRA adapters (~46 MB) to private HF during SFT."""

    _CKPT_RE = re.compile(r"^checkpoint-(\d+)$")

    def __init__(
        self,
        *,
        sft_out: Path,
        work_root: Path,
        model_560: Path,
        repo_id: str,
        repo_type: str,
        repo_prefix: str,
        run_id: str,
        poll_sec: float = 20.0,
        stable_sec: float = 1.5,
        hb_tag: str = "arm-r-ckpt",
        lineage_payload: Mapping[str, Any] | None = None,
        upload_fn: Any = upload_artifacts_to_private_hf_repo,
    ) -> None:
        self.sft_out = Path(sft_out)
        self.work_root = Path(work_root)
        self.model_560 = Path(model_560)
        raw_repo = str(repo_id or "").strip()
        self.repo_id = validate_private_repo_id(raw_repo) if raw_repo else ""
        self.repo_type = str(repo_type)
        self.repo_prefix = str(repo_prefix).strip("/")
        self.run_id = str(run_id)
        self.poll_sec = max(0.05, float(poll_sec))
        self.stable_sec = max(0.0, float(stable_sec))
        self.hb_tag = str(hb_tag or "arm-r-ckpt")
        self.lineage_payload: dict[str, Any] | None = dict(lineage_payload) if lineage_payload is not None else None
        self._upload_fn = upload_fn
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._inflight: set[str] = set()
        self._thread: threading.Thread | None = None
        self.uploaded: dict[str, dict[str, Any]] = {}
        self.warnings: list[str] = []

    def start(self) -> None:
        if not self.repo_id or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name=f"ckpt-up-{self.run_id}", daemon=True)
        self._thread.start()

    def scan_once(self) -> list[str]:
        """Scan `sft_out` for any newly completed `checkpoint-N` and upload it safely (never raises)."""
        if not self.repo_id or not self.sft_out.is_dir():
            return []
        newly_uploaded: list[str] = []
        candidates: list[tuple[int, Path]] = []
        with contextlib.suppress(OSError):
            for entry in self.sft_out.iterdir():
                m = self._CKPT_RE.match(entry.name)
                if m and entry.is_dir():
                    candidates.append((int(m.group(1)), entry))
        for step_num, ckpt_dir in sorted(candidates):
            cname = ckpt_dir.name
            with self._lock:
                if cname in self.uploaded or cname in self._inflight:
                    continue
                self._inflight.add(cname)
            stage_parent: Path | None = None
            try:
                weights = ckpt_dir / "adapter_model.safetensors"
                acfg = ckpt_dir / "adapter_config.json"
                tstate = ckpt_dir / "trainer_state.json"
                try:
                    if not (weights.is_file() and acfg.is_file() and tstate.is_file()):
                        continue
                    sz1 = weights.stat().st_size
                    if sz1 <= 0 or acfg.stat().st_size <= 0 or tstate.stat().st_size <= 0:
                        continue
                    if self.stable_sec > 0:
                        time.sleep(self.stable_sec)
                    if not weights.is_file() or weights.stat().st_size != sz1:
                        continue
                except OSError:
                    continue
                self.work_root.mkdir(parents=True, exist_ok=True)
                stage_parent = Path(tempfile.mkdtemp(prefix=f"_tmp_periodic_{cname}_", dir=str(self.work_root)))
                stage_root = stage_parent / cname
                shutil.copytree(ckpt_dir, stage_root)
                st_weights = stage_root / "adapter_model.safetensors"
                st_acfg = stage_root / "adapter_config.json"
                st_tstate = stage_root / "trainer_state.json"
                if not st_acfg.is_file() or st_acfg.stat().st_size <= 0:
                    raise RuntimeError("staged adapter_config.json missing or empty")
                if not st_weights.is_file() or st_weights.stat().st_size != sz1:
                    raise RuntimeError("staged adapter_model.safetensors size changed during copy")
                ts_parsed = json.loads(st_tstate.read_text(encoding="utf-8"))
                if not isinstance(ts_parsed, Mapping):
                    raise RuntimeError("staged trainer_state.json is not a JSON object")
                restore_upstream_adapter_metadata(stage_root, self.model_560)
                if self.lineage_payload is not None:
                    _write_json_atomic(stage_root / ADAPTER_LINEAGE_FILENAME, self.lineage_payload)
                remote_path = f"{self.repo_prefix}/ckpts/{cname}"
                res = self._upload_fn(
                    stage_root,
                    repo_id=self.repo_id,
                    path_in_repo=remote_path,
                    repo_type=self.repo_type,
                    commit_message=f"{self.run_id}: periodic LoRA checkpoint backup ({cname})",
                )
                with self._lock:
                    self.uploaded[cname] = {
                        "step": step_num,
                        "path_in_repo": remote_path,
                        "adapter_bytes": sz1,
                        "upload": res,
                    }
                newly_uploaded.append(cname)
                _hb(
                    self.hb_tag,
                    f"backed up {cname} ({round(sz1 / (1024**2), 2)} MB) -> {self.repo_id}/{remote_path}",
                )
            except Exception as exc:
                msg = redact_hf_text(f"{cname}: {type(exc).__name__}: {exc}", _collect_hf_secrets() or None)
                with self._lock:
                    self.warnings.append(msg)
                _hb(self.hb_tag, f"WARN periodic upload skipped ({msg})")
            finally:
                with self._lock:
                    self._inflight.discard(cname)
                if stage_parent is not None:
                    shutil.rmtree(stage_parent, ignore_errors=True)
        return newly_uploaded

    def _run(self) -> None:
        while not self._stop.is_set():
            self.scan_once()
            self._stop.wait(self.poll_sec)

    def stop(self, *, join_timeout_sec: float = 120.0) -> dict[str, Any]:
        self._stop.set()
        still_alive = False
        if self._thread is not None:
            self._thread.join(timeout=max(0.0, float(join_timeout_sec)))
            still_alive = self._thread.is_alive()
            if still_alive:
                w = (
                    f"periodic uploader thread still active after {join_timeout_sec:.1f}s join; "
                    "skipping main-thread final scan_once to avoid concurrent race"
                )
                with self._lock:
                    self.warnings.append(w)
                _hb("arm-r-ckpt", f"WARN {w}")
            else:
                self._thread = None
        if not still_alive:
            self.scan_once()
        with self._lock:
            return {
                "uploaded_checkpoints": [
                    self.uploaded[k] for k in sorted(self.uploaded, key=lambda n: self.uploaded[n]["step"])
                ],
                "warnings": list(self.warnings),
            }


def _upload_reports_checkpoint(
    reports_dir: Path,
    logs_dir: Path,
    *,
    work_root: Path,
    repo_id: str,
    repo_type: str,
    path_in_repo: str,
    commit_message: str,
    include_logs: bool = True,
) -> dict[str, Any] | None:
    if not repo_id:
        return None
    stage = work_root / "_tmp_ckpt_upload"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)
    try:
        if reports_dir.is_dir():
            shutil.copytree(reports_dir, stage / "reports")
        if include_logs and logs_dir.is_dir():
            shutil.copytree(logs_dir, stage / "logs")
        return upload_artifacts_to_private_hf_repo(
            stage,
            repo_id=repo_id,
            path_in_repo=path_in_repo,
            repo_type=repo_type,
            commit_message=commit_message,
        )
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _prepare_model_560_stage(
    spec: Mapping[str, Any],
    *,
    ws: Path,
    reports_dir: Path,
    logs_dir: Path,
    child_env: Mapping[str, str],
) -> tuple[Path, dict[str, Any]]:
    model_560 = Path(str(spec.get("model_560_dir") or "/tmp/gemma-4-26B-A4B-it-560"))
    expected_soft = int(spec.get("expected_soft_tokens", EXPECTED_SOFT_TOKENS))
    prep_json = reports_dir / "01_prepare_560.json"
    st = _run_stage_cmd(
        [
            sys.executable,
            "gemma_trace/scripts/prepare_model_560.py",
            "--model-id",
            str(spec.get("model_id") or PINNED_MODEL_ID),
            "--revision",
            str(spec.get("revision") or PINNED_REVISION),
            "--output-dir",
            str(model_560),
            "--max-soft-tokens",
            str(expected_soft),
            "--output-json",
            str(prep_json),
        ],
        logs_dir / "01_prepare_560.log",
        cwd=str(ws),
        env=child_env,
    )
    st["manifest"] = json.loads(prep_json.read_text(encoding="utf-8"))
    return model_560, st


def _gpu_needs_disable_flex_sliding() -> bool:
    """Return True on SM120+ GPUs (e.g. Colab G4 / RTX PRO 6000) whose 101 KiB SRAM < Halo's 147 KiB SM100 flex tile."""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0:
            return False
        for raw_line in proc.stdout.splitlines():
            tok = raw_line.strip().split(",")[0].strip()
            if not tok:
                continue
            major = int(tok.split(".", 1)[0])
            if major >= 12:
                return True
    except Exception:
        return False
    return False


def _init_child_env(spec: Mapping[str, Any], ws: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ws) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HALO_IN_CONTAINER"] = "1"
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"
    if "HALO_FLEX_SLIDING" not in env and _gpu_needs_disable_flex_sliding():
        env["HALO_FLEX_SLIDING"] = "0"
    raw_hf_home = str(spec.get("hf_home") or "").strip()
    if raw_hf_home:
        hf_home = Path(raw_hf_home)
        hf_home.mkdir(parents=True, exist_ok=True)
        (hf_home / "datasets").mkdir(parents=True, exist_ok=True)
        env["HF_HOME"] = str(hf_home)
        env["HF_DATASETS_CACHE"] = str(hf_home / "datasets")
    return env


def _load_pil_rgb_list(refs: Sequence[Any], base_dir: Path) -> tuple[list[Any], list[str]]:
    pil_image_mod = importlib.import_module("PIL.Image")
    pil_ops_mod = importlib.import_module("PIL.ImageOps")
    imgs: list[Any] = []
    paths: list[str] = []
    for ref in refs:
        rp = resolve_record_image_path(ref, base_dir)
        if not rp.is_file():
            raise FileNotFoundError(f"Missing image {ref!r} -> {rp} under {base_dir}")
        with pil_image_mod.open(rp) as opened:
            imgs.append(pil_ops_mod.exif_transpose(opened).convert("RGB"))
        paths.append(str(rp.resolve()))
    return imgs, paths


def _build_chat_messages(
    num_images: int,
    user_text: str,
    assistant_text: str,
    *,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    msgs: list[dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        msgs.append({"role": "system", "content": [{"type": "text", "text": system_prompt.strip()}]})
    u_content: list[dict[str, Any]] = [{"type": "image"} for _ in range(num_images)]
    u_content.append({"type": "text", "text": user_text})
    msgs.append({"role": "user", "content": u_content})
    msgs.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
    return msgs


def _assign_50_50_profiles_atomic_pairs(
    rows: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> dict[str, dict[str, int]]:
    """Assign optimal exact 50/50 `P0`/`P1` prompt profile inside each cell via DP subset-sum over whole atomic groups.

    Fixes both:
      - `#261`: `T1` atomic pairs (`open_abstain` hidden + `yes_no` visible) share one `nl_abstain_pair` cell,
        identical `P0`/`P1` profile, and identical `P1_SYSTEM_PROMPT_NL`.
      - `#290`: Exact subset-sum DP avoids greedy `3 P0 / 1 P1` skew on mixed sizes (e.g. 1 pair + 2 singletons -> exact `2/2`!).
    """
    pg_indices: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        pg = str(r.get("pair_group_id") or "").strip() or f"__solo_{r['id']}_{idx}"
        pg_indices[pg].append(idx)

    cells: dict[tuple[str, str], list[tuple[str, list[int]]]] = defaultdict(list)
    for pg, idxs in sorted(pg_indices.items()):
        tfs = sorted({str(rows[i]["task_family"]) for i in idxs})
        modes = sorted({str(rows[i]["mode"]) for i in idxs})
        mode_bucket = "nl_abstain_pair" if set(modes) == {"open_abstain", "yes_no"} else "+".join(modes)
        cells[("+".join(tfs), mode_bucket)].append((pg, idxs))

    cell_stats: dict[str, dict[str, int]] = {}
    for cell_key in sorted(cells):
        groups = sorted(cells[cell_key], key=lambda kv: kv[0])
        h = hashlib.sha256(f"{seed}|{cell_key[0]}|{cell_key[1]}".encode()).digest()
        rng = random.Random(int.from_bytes(h[:8], "big"))
        rng.shuffle(groups)
        weights = [len(idxs) for _pg, idxs in groups]
        total_w = sum(weights)
        target_p0 = total_w // 2
        dp_cap = min(total_w, target_p0 + max(weights, default=0))
        p0_group_idxs: set[int] = set()
        if len(weights) * max(1, dp_cap) <= 250_000:
            # Exact 0/1 subset-sum DP over atomic group weights (choosing sum closest to total_w / 2).
            dp: dict[int, tuple[int, int] | None] = {0: None}
            for g_idx, w in enumerate(weights):
                additions: list[tuple[int, int]] = []
                for s in dp:
                    ns = s + w
                    if ns <= dp_cap and ns not in dp:
                        additions.append((ns, s))
                for ns, prev_s in additions:
                    dp[ns] = (prev_s, g_idx)
            best_sum = min(dp, key=lambda s: (abs(2 * s - total_w), abs(s - target_p0), s))
            cur = best_sum
            while cur != 0:
                step = dp[cur]
                if step is None:
                    break
                prev_s, g_idx = step
                p0_group_idxs.add(g_idx)
                cur = prev_s
        else:
            # Linearithmic largest-first balanced assignment for huge full-scale cells (keeps |P0 - P1| minimal).
            run_p0 = 0
            run_p1 = 0
            for g_idx in sorted(range(len(weights)), key=lambda i: (-weights[i], i)):
                if run_p0 <= run_p1:
                    p0_group_idxs.add(g_idx)
                    run_p0 += weights[g_idx]
                else:
                    run_p1 += weights[g_idx]
        p0_cnt = 0
        p1_cnt = 0
        for g_idx, (_pg, idxs) in enumerate(groups):
            prof = "P0" if g_idx in p0_group_idxs else "P1"
            for i in idxs:
                rows[i]["prompt_profile"] = prof
            if prof == "P0":
                p0_cnt += len(idxs)
            else:
                p1_cnt += len(idxs)
        cell_stats[f"{cell_key[0]}|{cell_key[1]}"] = {"P0": p0_cnt, "P1": p1_cnt}
    return cell_stats


def build_arm_r_dataset(
    *,
    real_v2_jsonl: Path,
    replay_jsonl: Path,
    output_dir: Path,
    extra_real_jsonls: Sequence[Path] = (),
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble `Arm R` (`hb_lm_train_v2_true2view` 450 real rows + optional bonus real + `concise_replay_400`)."""
    ds_mod = importlib.import_module("datasets")
    real_sources = [real_v2_jsonl, *list(extra_real_jsonls)]
    raw_real_pairs: list[tuple[Path, dict[str, Any]]] = []
    for rp in real_sources:
        loaded = _read_jsonl(rp)
        if not loaded:
            raise ValueError(f"Empty real JSONL: {rp}")
        raw_real_pairs.extend((rp.parent, row) for row in loaded)
    raw_replay = _read_jsonl(replay_jsonl)
    if not raw_replay:
        raise ValueError(f"Empty replay_jsonl: {replay_jsonl}")

    real_rows: list[dict[str, Any]] = []
    pair_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_real_ids: set[str] = set()
    for idx, (base_dir, r) in enumerate(raw_real_pairs):
        row_id = str(r.get("id") or f"real_v2_{idx:04d}").strip()
        if row_id == PLACEHOLDER_TEST_ROW_ID:
            raise ValueError(f"Real row id {row_id!r} collides with reserved placeholder test sentinel ID")
        if row_id in seen_real_ids:
            raise ValueError(f"Duplicate real row id in Arm R intake: {row_id!r}")
        seen_real_ids.add(row_id)
        raw_tf = str(r.get("task_family") or "").strip().upper()
        if raw_tf not in ("T1", "T2", "T3"):
            raise ValueError(f"Arm R row {row_id!r} missing/invalid required task_family={r.get('task_family')!r}")
        raw_imgs = r.get("images")
        if raw_imgs is None and r.get("image"):
            raw_imgs = [r["image"]]
        refs = [x for x in (raw_imgs or []) if x is not None and str(x).strip()]
        pil_imgs, img_paths = _load_pil_rgb_list(refs, base_dir)
        u_txt, a_txt = _extract_texts(r)
        mode = _normalize_spatial_mode(r.get("mode") or r.get("format") or "mcq_bare", a_txt) or "mcq_bare"
        pg = str(r.get("pair_group_id") or r.get("pair_id") or "").strip()
        partner_id = str(r.get("pair_partner_id") or r.get("partner_id") or r.get("counterpart_id") or "").strip()
        row_rec = {
            "id": row_id,
            "source_pool": "real_hb_lm_v2",
            "task_family": raw_tf,
            "mode": mode,
            "pair_group_id": pg,
            "partner_id": partner_id,
            "scene_id": str(r.get("scene_id") or r.get("real_scene_id") or ""),
            "num_images": len(pil_imgs),
            "pil_images": pil_imgs,
            "image_paths": img_paths,
            "user_text": u_txt,
            "assistant_text": a_txt,
        }
        if pg:
            pair_members[pg].append(row_rec)
        real_rows.append(row_rec)

    # Strict atomic pair intake validation (#289/#290): every non-empty pair_group_id MUST have exact cardinality == 2
    # and reciprocal partner IDs whenever partner fields are present!
    bad_card = {pg: len(ms) for pg, ms in pair_members.items() if len(ms) != 2}
    if bad_card:
        raise ValueError(
            f"Invalid pair_group_id cardinality in Arm R (expected exact 2 per pair): {dict(list(bad_card.items())[:10])}"
        )
    for pg, (m0, m1) in sorted(pair_members.items()):
        p0, p1 = m0["partner_id"], m1["partner_id"]
        if (p0 or p1) and not (p0 == m1["id"] and p1 == m0["id"]):
            raise ValueError(
                f"Non-reciprocal partner IDs for pair_group_id={pg!r}: {m0['id']}->{p0!r} vs {m1['id']}->{p1!r}"
            )

    profile_cells = _assign_50_50_profiles_atomic_pairs(real_rows, seed=seed)
    # Assert every pair_group_id maps to ONE identical prompt_profile and system prompt (zero shortcut!).
    pg_profiles: dict[str, set[str]] = defaultdict(set)
    for r in real_rows:
        if r["pair_group_id"]:
            pg_profiles[r["pair_group_id"]].add(str(r["prompt_profile"]))
    bad_pg_prof = [pg for pg, ps in pg_profiles.items() if len(ps) > 1]
    if bad_pg_prof:
        raise AssertionError(f"pair_group_id split across P0/P1 profiles: {bad_pg_prof[:10]}")

    for r in real_rows:
        sys_p = _p1_system_prompt_for_mode(r["mode"]) if r["prompt_profile"] == "P1" else None
        r["messages"] = _build_chat_messages(
            r["num_images"],
            r["user_text"],
            r["assistant_text"],
            system_prompt=sys_p,
        )

    replay_rows: list[dict[str, Any]] = []
    seen_replay_ids: set[str] = set()
    for idx, r in enumerate(raw_replay):
        raw_imgs = r.get("images")
        if raw_imgs is None and r.get("image"):
            raw_imgs = [r["image"]]
        refs = [x for x in (raw_imgs or []) if x is not None and str(x).strip()]
        pil_imgs, img_paths = _load_pil_rgb_list(refs, replay_jsonl.parent)
        # Preserve inline system messages (e.g. Gemma 4 native tool declarations!) when present.
        sys_txt: str | None = None
        msgs = r.get("messages")
        if isinstance(msgs, list):
            sm = next((m for m in msgs if isinstance(m, Mapping) and m.get("role") == "system"), None)
            if sm is not None:
                sc = sm.get("content", "")
                sys_txt = (
                    "\n".join(str(p.get("text", "")) for p in sc if isinstance(p, Mapping) and p.get("type") == "text")
                    if isinstance(sc, list)
                    else str(sc)
                ).strip() or None
        u_txt, a_txt = _extract_texts(r)
        rep_id = str(r.get("id") or f"replay_{idx:04d}").strip()
        if rep_id == PLACEHOLDER_TEST_ROW_ID:
            raise ValueError(f"Replay row id {rep_id!r} collides with reserved placeholder test sentinel ID")
        if rep_id in seen_replay_ids or rep_id in seen_real_ids:
            raise ValueError(f"Duplicate or colliding replay row id in Arm R intake: {rep_id!r}")
        seen_replay_ids.add(rep_id)
        replay_rows.append(
            {
                "id": rep_id,
                "source_pool": "concise_replay",
                "task_family": "replay",
                "mode": str(r.get("slice") or r.get("mode") or "replay"),
                "pair_group_id": "",
                "scene_id": "",
                "prompt_profile": "replay",
                "num_images": len(pil_imgs),
                "pil_images": pil_imgs,
                "image_paths": img_paths,
                "messages": _build_chat_messages(len(pil_imgs), u_txt, a_txt, system_prompt=sys_txt),
            }
        )

    all_train = real_rows + replay_rows
    rng = random.Random(seed)
    rng.shuffle(all_train)

    by_n_imgs = {0: 0, 1: 0, 2: 0}
    for r in all_train:
        n_im = int(r["num_images"])
        by_n_imgs[n_im] = by_n_imgs.get(n_im, 0) + 1
    if any(by_n_imgs.get(k, 0) <= 0 for k in (0, 1, 2)):
        raise ValueError(f"Arm R dataset must include 0, 1, and 2-image rows; got {by_n_imgs}")

    # Post-shuffle atomic pair integrity check + ZERO train->test overlap (#290) + Halo 1.3.0 non-empty split check!
    # Halo `load_datasets` (`halo/data/sources/loading.py:331-336`) raises `ValueError("No test data after schema
    # normalization")` when `len(ds["test"]) == 0`, AND `datasets` `_estimate_nbytes()` raises `ZeroDivisionError` on
    # 0-row Image splits when `num_shards is None`. Export 1 explicit synthetic text-only placeholder row (zero train
    # row copies, zero eval/sealed items, `eval_strategy="no"`) with explicit `num_shards` + exact `train_hf.features`!
    train_pg_counts: dict[str, int] = defaultdict(int)
    for r in all_train:
        if r["pair_group_id"]:
            train_pg_counts[r["pair_group_id"]] += 1
    bad_train_pgs = [pg for pg, cnt in train_pg_counts.items() if cnt != 2]
    if bad_train_pgs or set(train_pg_counts) != set(pair_members):
        raise AssertionError(f"Split or dropped pair_group_ids in Arm R train split: {bad_train_pgs[:10]}")

    def _to_hf(items: list[dict[str, Any]]) -> Any:
        payload = []
        for r in items:
            n_imgs = len(r["pil_images"])
            n_ph = sum(1 for m in r["messages"] for p in m["content"] if p.get("type") == "image")
            if n_imgs != n_ph:
                raise AssertionError(f"Placeholder mismatch on {r['id']}: {n_imgs} != {n_ph}")
            payload.append(
                {
                    "id": r["id"],
                    "source_pool": r["source_pool"],
                    "task_family": r["task_family"],
                    "mode": r["mode"],
                    "prompt_profile": r["prompt_profile"],
                    "pair_group_id": r["pair_group_id"],
                    "num_images": n_imgs,
                    "images": r["pil_images"],
                    "messages": r["messages"],
                }
            )
        ds = ds_mod.Dataset.from_list(payload)
        return ds.cast_column("images", ds_mod.Sequence(ds_mod.Image()))

    output_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = output_dir / "hf_dataset"
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    train_hf = _to_hf(all_train)
    placeholder_test_hf = ds_mod.Dataset.from_list(
        [
            {
                "id": PLACEHOLDER_TEST_ROW_ID,
                "source_pool": "halo_placeholder_eval_disabled",
                "task_family": "placeholder",
                "mode": "placeholder",
                "prompt_profile": "placeholder",
                "pair_group_id": "",
                "num_images": 0,
                "images": [],
                "messages": _build_chat_messages(
                    0,
                    "Placeholder row for Halo schema check (eval_strategy=no; real eval runs on T-LESS-180).",
                    "ok",
                ),
            }
        ],
        features=train_hf.features,
    )
    overlap_ids = sorted(set(train_hf["id"]) & set(placeholder_test_hf["id"]))
    if overlap_ids:
        raise AssertionError(f"Non-zero train/test ID overlap in Arm R splits: {overlap_ids[:10]}")
    train_shards = max(1, (len(all_train) + 399) // 400)
    ds_mod.DatasetDict({"train": train_hf, "test": placeholder_test_hf}).save_to_disk(
        str(hf_dir),
        num_shards={"train": train_shards, "test": 1},
    )

    by_task: dict[str, int] = defaultdict(int)
    by_mode: dict[str, int] = defaultdict(int)
    by_prof: dict[str, int] = defaultdict(int)
    for r in real_rows:
        by_task[r["task_family"]] += 1
        by_mode[r["mode"]] += 1
        by_prof[r["prompt_profile"]] += 1

    manifest = {
        "schema_version": "trace-v5-arm-r-dataset-v1",
        "seed": int(seed),
        "hf_dataset_dir": str(hf_dir),
        "real_rows": len(real_rows),
        "replay_rows": len(replay_rows),
        "train_total": len(train_hf),
        "test_total": len(placeholder_test_hf),
        "test_real_rows": 0,
        "test_placeholder_rows": len(placeholder_test_hf),
        "is_placeholder_test": True,
        "train_test_id_overlap": len(overlap_ids),
        "train_rows_by_num_images": {str(k): v for k, v in sorted(by_n_imgs.items())},
        "real_by_task_family": dict(sorted(by_task.items())),
        "real_by_mode": dict(sorted(by_mode.items())),
        "real_by_prompt_profile": dict(sorted(by_prof.items())),
        "prompt_profile_cells": profile_cells,
        "distinct_pair_group_ids": len(pair_members),
        "pair_group_id_cardinality_verified": 2,
        "pair_group_id_splits": 0,
    }
    (output_dir / "arm_r_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _file_sha256(path: Path, cache: dict[str, str] | None = None) -> str:
    key = str(path)
    if cache is not None and key in cache:
        return cache[key]
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    digest = h.hexdigest()
    if cache is not None:
        cache[key] = digest
    return digest


def _probe_and_encode_image_path(
    path: Path,
    *,
    png_cache: dict[str, bool],
    stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Lazily encode an image path for HF `Image()`, passing verified upright RGB PNG bytes straight through."""
    key = str(path)
    if not path.is_file():
        raise FileNotFoundError(f"Training image file not found: {path}")
    can_pt = png_cache.get(key)
    if can_pt is None:
        can_pt = False
        with Image.open(path) as probe:
            fmt = str(probe.format or "").upper()
            mode = str(probe.mode or "")
            is_anim = bool(getattr(probe, "is_animated", False))
            has_trns = "transparency" in (probe.info or {})
            # Full decode check catches truncated / CRC-corrupt IDAT and loads post-IDAT eXIf metadata.
            probe.load()
            orient = int(probe.getexif().get(274, 1) or 1)
            can_pt = (
                path.suffix.lower() == ".png"
                and fmt == "PNG"
                and mode == "RGB"
                and not is_anim
                and not has_trns
                and orient == 1
            )
        png_cache[key] = can_pt
    if can_pt:
        if stats is not None:
            stats["png_passthrough"] = stats.get("png_passthrough", 0) + 1
        return {"bytes": path.read_bytes(), "path": path.name}
    with Image.open(path) as img:
        icc_prof = (img.info or {}).get("icc_profile")
        upright = ImageOps.exif_transpose(img).convert("RGB")
        buf = io.BytesIO()
        save_kw: dict[str, Any] = {}
        if isinstance(icc_prof, (bytes, bytearray)) and icc_prof:
            save_kw["icc_profile"] = bytes(icc_prof)
        upright.save(buf, format="PNG", **save_kw)
    if stats is not None:
        stats["reencoded_png"] = stats.get("reencoded_png", 0) + 1
    return {"bytes": buf.getvalue(), "path": path.with_suffix(".png").name}


def _count_text_tokens(text: str, tokenizer: Any | None) -> int:
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text).ids)
    # Conservative 1.25x digit-splitting heuristic when tokenizer.json is omitted.
    return max(1, math.ceil(len(_WORD_DIGIT_TOK_RE.findall(text)) * 1.25))


def _load_eval_holdout_index(
    eval_jsonls: Sequence[Path],
    *,
    sha_cache: dict[str, str],
) -> tuple[set[str], set[str], set[str]]:
    """Index `family_id`, `scene_id`/`real_scene_id`, and exact image file SHA-256 across eval JSONLs."""
    fams: set[str] = set()
    scenes: set[str] = set()
    shas: set[str] = set()
    for ep in eval_jsonls:
        if not ep:
            continue
        if not ep.is_file():
            raise FileNotFoundError(f"Eval holdout JSONL not found: {ep}")
        for row in _read_jsonl(ep):
            for fk in ("family_id",):
                v = _clean_opt_id(row.get(fk))
                if v:
                    fams.add(v)
            for sk in ("scene_id", "real_scene_id"):
                v = _clean_opt_id(row.get(sk))
                if v:
                    scenes.add(v)
            prov = row.get("provenance_meta")
            if isinstance(prov, Mapping):
                vf = _clean_opt_id(prov.get("family_id"))
                if vf:
                    fams.add(vf)
                for sk in ("scene_id", "real_scene_id"):
                    vs = _clean_opt_id(prov.get(sk))
                    if vs:
                        scenes.add(vs)
            raw_imgs = row.get("images")
            if raw_imgs is None and row.get("image"):
                raw_imgs = [row["image"]]
            for ref in raw_imgs or ():
                if ref is None or not str(ref).strip():
                    continue
                ip = resolve_record_image_path(str(ref), ep.parent)
                if not ip.is_file():
                    raise FileNotFoundError(
                        f"Eval holdout image referenced by {ep} row {row.get('id')!r} not found: {ref!r} -> {ip}"
                    )
                shas.add(_file_sha256(ip, sha_cache))
    return fams, scenes, shas


def _extract_record_texts(row: Mapping[str, Any]) -> tuple[str, str]:
    """Extract `(user_text, assistant_text)` supporting `messages`, `answer*`, AND `p4d` `gold_text`/`gold_answer`."""
    try:
        return _extract_texts(row)
    except ValueError:
        u_txt = str(row.get("question") or row.get("prompt") or row.get("prompt_text") or "").strip()
        a_txt = str(
            row.get("gold_text")
            or row.get("gold_answer")
            or row.get("target_text")
            or row.get("answer")
            or row.get("answer_text")
            or row.get("completion")
            or ""
        ).strip()
        if not u_txt or not a_txt:
            raise ValueError(f"Row {row.get('id')!r} missing user/assistant text") from None
        return u_txt, a_txt


def _sanitize_prov_value(key: str, val: Any) -> Any:
    if val is None or val == "" or val == []:
        return None
    if key in _PROVENANCE_ID_KEYS:
        if isinstance(val, list):
            cleaned_list = [c for item in val if (c := _clean_opt_id(item))]
            return cleaned_list or None
        c = _clean_opt_id(val)
        return c or None
    return val


def _extract_provenance_meta(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Extract & sentinel-sanitize provenance metadata across nested dicts (`certificate`..`provenance_meta`) & top-level."""
    meta: dict[str, Any] = {}
    for nest_k in ("certificate", "metadata", "meta", "provenance", "provenance_meta"):
        nested = raw.get(nest_k)
        if not isinstance(nested, Mapping):
            continue
        for k, v in nested.items():
            ks = str(k)
            if nest_k != "provenance_meta" and ks not in _PROVENANCE_META_KEYS:
                continue
            sv = _sanitize_prov_value(ks, v)
            if sv is not None:
                meta[ks] = sv
    for k in _PROVENANCE_META_KEYS:
        sv = _sanitize_prov_value(k, raw.get(k))
        if sv is not None:
            meta[k] = sv
    return meta


def _assert_no_channel_close_in_messages(msgs: Sequence[Mapping[str, Any]], *, row_id: str) -> None:
    for m in msgs:
        if str(m.get("role") or "") == "assistant":
            continue
        c = m.get("content")
        if isinstance(c, str):
            if GEMMA4_SFT_ASSISTANT_MARKER in c:
                raise ValueError(
                    f"Row {row_id!r} contains forbidden {GEMMA4_SFT_ASSISTANT_MARKER!r} in non-assistant text"
                )
        elif isinstance(c, list):
            for p in c:
                if isinstance(p, Mapping) and GEMMA4_SFT_ASSISTANT_MARKER in str(p.get("text") or ""):
                    raise ValueError(
                        f"Row {row_id!r} contains forbidden {GEMMA4_SFT_ASSISTANT_MARKER!r} in non-assistant text"
                    )


def _sample_atomic_units_capped(
    rows: list[dict[str, Any]],
    *,
    target: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Sample up to `target` rows without EVER splitting a `bundle_id` or `pair_group_id` atomic group."""
    if target <= 0 or len(rows) <= target:
        return list(rows)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, r in enumerate(rows):
        key = str(r.get("atomic_group_id") or "") or f"__solo_{r['id']}_{idx}"
        grouped[key].append(r)
    units = [grouped[k] for k in sorted(grouped)]
    rng = random.Random(seed)
    rng.shuffle(units)
    chosen: list[dict[str, Any]] = []
    for u in units:
        if len(chosen) + len(u) <= target:
            chosen.extend(u)
    return chosen


def _stage_dir_or_tar_artifact(
    key: str,
    *,
    uri: str,
    dst_dir: Path,
    logs_dir: Path,
    env: Mapping[str, str],
    required_filename: str,
    require_private_hf: bool = True,
) -> Path:
    """Stage a local/HF directory or `.tar*` archive and locate the unique dir holding `required_filename`."""
    raw = str(uri or "").strip()
    if not raw:
        raise ValueError(f"Empty URI for {key}")
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_root: Path
    if raw.startswith("hf://"):
        raw_tail = raw[len("hf://") :].lstrip("/")
        tail = raw_tail.rstrip("/")
        parts = tail.split("/")
        if len(parts) < 2:
            raise ValueError(f"Malformed hf:// URI for {key}: {raw!r}")
        if parts[0] in ("datasets", "models", "spaces"):
            rtype = parts[0].rstrip("s")
            if len(parts) < 3:
                raise ValueError(f"Malformed hf://{parts[0]}/ URI for {key}: {raw!r}")
            repo_id = f"{parts[1]}/{parts[2]}"
            subpath = "/".join(parts[3:])
        else:
            rtype = "dataset"
            repo_id = f"{parts[0]}/{parts[1]}"
            subpath = "/".join(parts[2:])
        if require_private_hf:
            validate_private_repo_id(repo_id)
        lower_sub = subpath.lower()
        if subpath and lower_sub.endswith((".tar.gz", ".tgz", ".tar")):
            hub_mod = importlib.import_module("huggingface_hub")
            tok = env.get("HF_TOKEN") or os.environ.get("HF_TOKEN") or _read_stored_hf_cli_token() or None
            dl_root = dst_dir.parent / f"_hf_{key}_tar"
            dl_root.mkdir(parents=True, exist_ok=True)
            try:
                dl_path = Path(
                    hub_mod.hf_hub_download(
                        repo_id=repo_id,
                        filename=subpath,
                        repo_type=rtype,
                        local_dir=str(dl_root),
                        token=tok,
                    )
                )
                _safe_extract_tar(dl_path, dst_dir)
            finally:
                shutil.rmtree(dl_root, ignore_errors=True)
            src_root = dst_dir
        else:
            staged = _stage_hf_or_local_or_gdrive_input(
                key,
                source=raw,
                gdrive_id="",
                dst_dir=dst_dir,
                logs_dir=logs_dir,
                env=env,
                expect_dir=True,
            )
            if staged is None:
                raise FileNotFoundError(f"Failed staging {key} from {raw!r}")
            src_root = staged
    else:
        local_p = Path(raw)
        if not local_p.exists():
            raise FileNotFoundError(f"Local artifact for {key} does not exist: {local_p}")
        if local_p.is_dir():
            src_root = local_p
        elif tarfile.is_tarfile(str(local_p)):
            _safe_extract_tar(local_p, dst_dir)
            src_root = dst_dir
        else:
            raise ValueError(f"Expected directory or tar archive for {key}, got {local_p}")

    if (src_root / required_filename).is_file():
        return src_root
    hits = sorted({p.parent for p in src_root.rglob(required_filename) if p.is_file()})
    if not hits:
        raise FileNotFoundError(f"Staged {key} under {src_root} does not contain required file {required_filename!r}")
    if len(hits) > 1:
        raise ValueError(
            f"Ambiguous staged {key}: multiple dirs contain {required_filename!r}: {[str(h) for h in hits]}"
        )
    return hits[0]


def build_arm_h_hybrid_dataset(
    *,
    spatial_jsonls: Sequence[Path],
    real_jsonls: Sequence[Path],
    replay_jsonl: Path,
    output_dir: Path,
    eval_dedup_jsonls: Sequence[Path] = (),
    tokenizer_json: Path | None = None,
    allow_nl_modes: bool = True,
    train_size: int = 0,
    replay_ratio: float = 0.20,
    replay_repeat: int = 1,
    max_length: int = 3072,
    soft_tokens_per_image: int = EXPECTED_SOFT_TOKENS,
    min_spatial_token_share: float = 0.50,
    max_replay_token_share: float = 0.35,
    writer_batch_size: int = 32,
    max_shard_size: str = "256MB",
    seed: int = 42,
    default_system_prompt: str | None = None,
) -> dict[str, Any]:
    """Stream memory-mapped hybrid `Arm H` HF `DatasetDict` (synth `p4d` + multi-format real BOP + concise replay).

    Preserves full atomic `bundle_id` / `pair_group_id` groups, enforces zero sealed/eval leakage and exact 50/50
    `P0`/`P1` stratification per `(domain, task_family, mode)` cell, streams lazy upright RGB PNG bytes (no 2 GiB
    PyArrow overflow or decoded PIL RAM bloat), and exports `train_records.jsonl` with full domain + 7-ID provenance
    for `verify_splits.py` (`25a7398c`).
    """
    if not spatial_jsonls:
        raise ValueError("build_arm_h_hybrid_dataset requires at least one synthetic spatial JSONL")
    if not real_jsonls:
        raise ValueError("build_arm_h_hybrid_dataset requires at least one real BOP JSONL")
    if isinstance(replay_repeat, bool) or not (1 <= int(replay_repeat) <= 4):
        raise ValueError(f"replay_repeat must be an int in [1, 4], got {replay_repeat!r}")
    if train_size < 0:
        raise ValueError(f"train_size must be >= 0 (0=all rows), got {train_size}")
    if not (0.0 <= float(replay_ratio) < 0.5):
        raise ValueError(f"replay_ratio must be in [0.0, 0.5), got {replay_ratio}")

    for sp in spatial_jsonls:
        _assert_not_sealed_uri_or_path(sp, role="arm-h spatial_jsonl", block_eval_val=True)
    for rp in real_jsonls:
        _assert_not_sealed_uri_or_path(rp, role="arm-h real_jsonl", block_eval_val=True)
    _assert_not_sealed_uri_or_path(replay_jsonl, role="arm-h replay_jsonl", block_eval_val=True)

    tokenizer: Any | None = None
    if tokenizer_json is not None and Path(tokenizer_json).is_file():
        tok_mod = importlib.import_module("tokenizers")
        tokenizer = tok_mod.Tokenizer.from_file(str(tokenizer_json))

    sha_cache: dict[str, str] = {}
    eval_fams, eval_scenes, eval_shas = _load_eval_holdout_index(eval_dedup_jsonls, sha_cache=sha_cache)
    img_tok_each = int(soft_tokens_per_image) + 6

    seen_ids: set[str] = set()
    uf_parent: dict[str, str] = {}

    def _uf_find(node: str) -> str:
        cur = node
        while uf_parent.setdefault(cur, cur) != cur:
            uf_parent[cur] = uf_parent[uf_parent[cur]]
            cur = uf_parent[cur]
        return cur

    def _uf_union(a: str, b: str) -> None:
        ra, rb = _uf_find(a), _uf_find(b)
        if ra == rb:
            return
        # Deterministic lexicographically smallest canonical root across runs.
        if ra < rb:
            uf_parent[rb] = ra
        else:
            uf_parent[ra] = rb

    all_bundle_counts: dict[str, int] = defaultdict(int)
    all_pair_counts: dict[str, int] = defaultdict(int)
    raw_row_group_nodes: list[str] = []
    tainted_nodes: set[str] = set()
    skip_counts: dict[str, int] = defaultdict(int)

    def _intake_spatial(paths: Sequence[Path], *, domain: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        pair_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p_idx, jp in enumerate(paths):
            loaded = _read_jsonl(jp)
            if not loaded:
                raise ValueError(f"Empty {domain} JSONL: {jp}")
            for r_idx, raw in enumerate(loaded):
                _assert_not_sealed_record(raw, role=f"arm-h {domain}")
                rid = _clean_opt_id(raw.get("id")) or f"{domain}_{p_idx}_{r_idx:05d}"
                if rid == PLACEHOLDER_TEST_ROW_ID:
                    raise ValueError(f"{domain} row id collides with reserved placeholder sentinel: {rid!r}")
                if rid in seen_ids:
                    raise ValueError(f"Duplicate row id in Arm H {domain} intake: {rid!r}")
                seen_ids.add(rid)
                raw_tf = str(raw.get("task_family") or "").strip().upper()
                if raw_tf not in ("T1", "T2", "T3"):
                    raise ValueError(f"Arm H {domain} row {rid!r} invalid task_family={raw.get('task_family')!r}")
                u_txt, a_txt = _extract_record_texts(raw)
                if not u_txt or not a_txt:
                    raise ValueError(f"Arm H {domain} row {rid!r} has empty user or assistant text")
                mode = _normalize_spatial_mode(raw.get("mode") or raw.get("format") or "mcq_bare", a_txt) or "mcq_bare"
                prov_meta = _extract_provenance_meta(raw)
                group_probe: dict[str, Any] = {
                    "pair_group_id": _first_clean_id(raw.get("pair_group_id"), raw.get("pair_id")) or None,
                    "bundle_id": _clean_opt_id(raw.get("bundle_id")) or None,
                    "provenance_meta": {
                        "pair_group_id": _first_clean_id(prov_meta.get("pair_group_id"), prov_meta.get("pair_id"))
                        or None,
                        "bundle_id": _clean_opt_id(prov_meta.get("bundle_id")) or None,
                    },
                }
                pg = _clean_opt_id(_row_pair_group_id(group_probe))
                bnd = _first_clean_id(raw.get("bundle_id"), prov_meta.get("bundle_id"))
                raw_ag = _row_atomic_group_id(group_probe) or ""
                # Union-find over domain-namespaced (pair_group_id, bundle_id) so multi-pair bundles stay unified!
                pg_node = f"{domain}:pg:{pg}" if pg else ""
                bnd_node = f"{domain}:bundle:{bnd}" if bnd else ""
                if pg_node:
                    _uf_find(pg_node)
                    all_pair_counts[pg_node] += 1
                if bnd_node:
                    _uf_find(bnd_node)
                    all_bundle_counts[bnd_node] += 1
                if pg_node and bnd_node:
                    _uf_union(pg_node, bnd_node)
                row_node = pg_node or bnd_node or (f"{domain}:{raw_ag}" if raw_ag else "")
                if row_node:
                    _uf_find(row_node)
                    raw_row_group_nodes.append(row_node)
                partner_id = _first_clean_id(
                    raw.get("pair_partner_id"),
                    raw.get("partner_id"),
                    raw.get("counterpart_id"),
                    prov_meta.get("pair_partner_id"),
                    prov_meta.get("partner_id"),
                    prov_meta.get("counterpart_id"),
                )
                fam_id = _first_clean_id(raw.get("family_id"), prov_meta.get("family_id")) or rid
                scene_id = _first_clean_id(
                    raw.get("scene_id"),
                    raw.get("real_scene_id"),
                    prov_meta.get("scene_id"),
                    prov_meta.get("real_scene_id"),
                )
                real_scene_id = _first_clean_id(raw.get("real_scene_id"), prov_meta.get("real_scene_id"))

                raw_imgs = raw.get("images")
                if raw_imgs is None and raw.get("image"):
                    raw_imgs = [raw["image"]]
                refs = [str(x).strip() for x in (raw_imgs or ()) if x is not None and str(x).strip()]
                img_paths = [resolve_record_image_path(ref, jp.parent) for ref in refs]
                for ip in img_paths:
                    _assert_not_sealed_uri_or_path(ip, role=f"arm-h {domain} image", block_eval_val=False)
                img_shas = [_file_sha256(ip, sha_cache) for ip in img_paths]

                if pg:
                    pair_members[pg].append({"id": rid, "partner_id": partner_id})

                if not allow_nl_modes and mode in _NL_TRANSFER_MODES:
                    skip_counts[f"{domain}_nl_mode_filtered"] += 1
                    if row_node:
                        tainted_nodes.add(row_node)
                    continue
                if (
                    fam_id in eval_fams
                    or (scene_id and scene_id in eval_scenes)
                    or (real_scene_id and real_scene_id in eval_scenes)
                ):
                    skip_counts[f"{domain}_eval_id_overlap"] += 1
                    if row_node:
                        tainted_nodes.add(row_node)
                    continue
                if any(s in eval_shas for s in img_shas):
                    skip_counts[f"{domain}_eval_sha256_overlap"] += 1
                    if row_node:
                        tainted_nodes.add(row_node)
                    continue

                p1_sys = _p1_system_prompt_for_mode(mode) or ""
                comp_toks = _count_text_tokens(a_txt, tokenizer)
                # Budget conservatively against P1 (the longer prompt profile) so profile swap never overflows max_length.
                exp_toks = (
                    len(img_paths) * img_tok_each
                    + _count_text_tokens(p1_sys, tokenizer)
                    + _count_text_tokens(u_txt, tokenizer)
                    + comp_toks
                    + 24
                )
                if exp_toks > int(max_length):
                    skip_counts[f"{domain}_over_length"] += 1
                    if row_node:
                        tainted_nodes.add(row_node)
                    continue

                out.append(
                    {
                        "id": rid,
                        "family_id": fam_id,
                        "scene_id": scene_id or fam_id,
                        "real_scene_id": real_scene_id,
                        "task_family": raw_tf,
                        "sub_bucket": str(raw.get("sub_bucket") or raw.get("bucket") or mode),
                        "mode": mode,
                        "domain": domain,
                        "slot_stratum": f"{raw_tf}_{mode}_{domain}",
                        "replay_slice": "",
                        "pair_group_id": pg,
                        "bundle_id": bnd,
                        "atomic_group_id": row_node,
                        "image_paths": img_paths,
                        "image_sha256": img_shas,
                        "num_images": len(img_paths),
                        "user_text": u_txt,
                        "assistant_text": a_txt,
                        "completion_tokens": int(comp_toks),
                        "expanded_tokens": int(exp_toks),
                        "provenance_meta": prov_meta,
                    }
                )
        if pair_members:
            bad_card = {pg: len(ms) for pg, ms in pair_members.items() if len(ms) != 2}
            if bad_card:
                raise ValueError(
                    f"Invalid {domain} pair_group_id cardinality in Arm H (expected 2): "
                    f"{dict(list(bad_card.items())[:10])}"
                )
            for pg, (m0, m1) in sorted(pair_members.items()):
                p0, p1 = m0["partner_id"], m1["partner_id"]
                if (p0 or p1) and not (p0 == m1["id"] and p1 == m0["id"]):
                    raise ValueError(
                        f"Non-reciprocal {domain} partner IDs for pair_group_id={pg!r}: "
                        f"{m0['id']}->{p0!r} vs {m1['id']}->{p1!r}"
                    )
        return out

    synth_rows_raw = _intake_spatial(spatial_jsonls, domain="synthetic")
    real_rows_raw = _intake_spatial(real_jsonls, domain="real")

    # Resolve final union-find connected-component roots after all rows have been ingested.
    all_group_counts: dict[str, int] = defaultdict(int)
    for rn in raw_row_group_nodes:
        all_group_counts[_uf_find(rn)] += 1
    tainted_groups = {_uf_find(tn) for tn in tainted_nodes}

    def _drop_tainted(rows: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for r in rows:
            raw_rn = r["atomic_group_id"]
            ag = _uf_find(raw_rn) if raw_rn else ""
            r["atomic_group_id"] = ag
            if ag and ag in tainted_groups:
                skip_counts[f"{tag}_tainted_atomic_group"] += 1
                continue
            kept.append(r)
        return kept

    synth_rows = _drop_tainted(synth_rows_raw, "synthetic")
    real_rows = _drop_tainted(real_rows_raw, "real")
    if not synth_rows:
        raise ValueError("No certified synthetic spatial rows survived filtering in Arm H")
    if not real_rows:
        raise ValueError("No certified real BOP rows survived filtering in Arm H")

    raw_replay = _read_jsonl(replay_jsonl)
    if not raw_replay:
        raise ValueError(f"Empty replay_jsonl: {replay_jsonl}")
    replay_base: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_replay):
        _assert_not_sealed_record(raw, role="arm-h replay")
        base_rid = _clean_opt_id(raw.get("id")) or f"replay_{idx:04d}"
        if base_rid == PLACEHOLDER_TEST_ROW_ID or base_rid in seen_ids:
            raise ValueError(f"Duplicate or reserved replay row id in Arm H: {base_rid!r}")
        seen_ids.add(base_rid)
        raw_imgs = raw.get("images")
        if raw_imgs is None and raw.get("image"):
            raw_imgs = [raw["image"]]
        refs = [str(x).strip() for x in (raw_imgs or ()) if x is not None and str(x).strip()]
        img_paths = [resolve_record_image_path(ref, replay_jsonl.parent) for ref in refs]
        for ip in img_paths:
            _assert_not_sealed_uri_or_path(ip, role="arm-h replay image", block_eval_val=True)
        img_shas = [_file_sha256(ip, sha_cache) for ip in img_paths]
        if any(s in eval_shas for s in img_shas):
            skip_counts["replay_eval_sha256_overlap"] += 1
            continue
        sys_txt: str | None = None
        msgs_raw = raw.get("messages")
        if isinstance(msgs_raw, list):
            sm = next((m for m in msgs_raw if isinstance(m, Mapping) and m.get("role") == "system"), None)
            if sm is not None:
                sc = sm.get("content", "")
                sys_txt = (
                    "\n".join(str(p.get("text", "")) for p in sc if isinstance(p, Mapping) and p.get("type") == "text")
                    if isinstance(sc, list)
                    else str(sc)
                ).strip() or None
        u_txt, a_txt = _extract_record_texts(raw)
        comp_toks = _count_text_tokens(a_txt, tokenizer)
        exp_toks = (
            len(img_paths) * img_tok_each
            + _count_text_tokens(sys_txt or "", tokenizer)
            + _count_text_tokens(u_txt, tokenizer)
            + comp_toks
            + 24
        )
        if exp_toks > int(max_length):
            skip_counts["replay_over_length"] += 1
            continue
        rslice = str(raw.get("slice") or raw.get("replay_slice") or raw.get("mode") or "replay").strip()
        replay_base.append(
            {
                "id": base_rid,
                "family_id": f"replay_{base_rid}",
                "scene_id": f"replay_{base_rid}",
                "real_scene_id": "",
                "task_family": "replay",
                "sub_bucket": rslice,
                "mode": rslice,
                "domain": "replay",
                "slot_stratum": "replay",
                "replay_slice": rslice,
                "pair_group_id": "",
                "bundle_id": "",
                "atomic_group_id": "",
                "prompt_profile": "replay",
                "system_prompt": sys_txt,
                "image_paths": img_paths,
                "image_sha256": img_shas,
                "num_images": len(img_paths),
                "user_text": u_txt,
                "assistant_text": a_txt,
                "completion_tokens": int(comp_toks),
                "expanded_tokens": int(exp_toks),
                "provenance_meta": {"source": str(raw.get("source") or "concise_replay"), "domain": "replay"},
            }
        )
    if not replay_base:
        raise ValueError("No concise replay rows survived filtering in Arm H")

    replay_rows: list[dict[str, Any]] = []
    for rep_k in range(int(replay_repeat)):
        for r in replay_base:
            rc = dict(r)
            if rep_k > 0:
                rc["id"] = f"{r['id']}__rep{rep_k + 1}"
            replay_rows.append(rc)

    # Optional atomic capping when explicit train_size > 0 is passed.
    if int(train_size) > 0:
        total_avail = len(synth_rows) + len(real_rows) + len(replay_rows)
        if int(train_size) < total_avail:
            tgt_rep = min(len(replay_rows), round(int(train_size) * float(replay_ratio)))
            if tgt_rep < len(replay_rows):
                rng_r = random.Random(seed + 13)
                rep_pool = list(replay_rows)
                rng_r.shuffle(rep_pool)
                picked_rep = rep_pool[:tgt_rep]
                # Preserve at least one 0-image text-only replay row when subsampling (keeps 0/1/2 preflight valid).
                if tgt_rep >= 1 and not any(r["num_images"] == 0 for r in picked_rep):
                    zero_cand = next((r for r in rep_pool[tgt_rep:] if r["num_images"] == 0), None)
                    if zero_cand is not None:
                        picked_rep[-1] = zero_cand
                replay_rows = picked_rep
            tgt_sp = max(2, int(train_size) - len(replay_rows))
            sp_avail = len(synth_rows) + len(real_rows)
            if tgt_sp < sp_avail:
                tgt_real = max(1, min(len(real_rows), round(tgt_sp * len(real_rows) / sp_avail)))
                tgt_synth = max(1, min(len(synth_rows), tgt_sp - tgt_real))
                real_rows = _sample_atomic_units_capped(real_rows, target=tgt_real, seed=seed + 29)
                synth_rows = _sample_atomic_units_capped(synth_rows, target=tgt_synth, seed=seed + 31)
                if not synth_rows:
                    raise ValueError(
                        f"train_size={train_size} capped synthetic target to {tgt_synth}, leaving 0 synthetic rows "
                        "after respecting atomic bundle_id/pair_group_id boundaries; increase --train-size."
                    )
                if not real_rows:
                    raise ValueError(
                        f"train_size={train_size} capped real target to {tgt_real}, leaving 0 real rows "
                        "after respecting atomic bundle_id/pair_group_id boundaries; increase --train-size."
                    )

    # Assign exact 50/50 P0/P1 prompt profiles independently per domain using full atomic_group_id (bundle or pair).
    def _assign_domain_profiles(rows: list[dict[str, Any]], d_seed: int) -> dict[str, dict[str, int]]:
        saved_pg = [r["pair_group_id"] for r in rows]
        for r in rows:
            r["pair_group_id"] = r["atomic_group_id"]
        try:
            cells = _assign_50_50_profiles_atomic_pairs(rows, seed=d_seed)
        finally:
            for r, orig in zip(rows, saved_pg, strict=True):
                r["pair_group_id"] = orig
        return cells

    synth_prof_cells = _assign_domain_profiles(synth_rows, seed)
    real_prof_cells = _assign_domain_profiles(real_rows, seed + 1)

    # Hard post-selection atomic group integrity + zero profile split assertions on component, bundle_id, AND pair_group_id!
    spatial_all = [*synth_rows, *real_rows]
    ag_counts: dict[str, int] = defaultdict(int)
    ag_profs: dict[str, set[str]] = defaultdict(set)
    bnd_counts: dict[str, int] = defaultdict(int)
    bnd_profs: dict[str, set[str]] = defaultdict(set)
    pg_counts: dict[str, int] = defaultdict(int)
    pg_profs: dict[str, set[str]] = defaultdict(set)
    for r in spatial_all:
        dom = r["domain"]
        prof = str(r["prompt_profile"])
        ag = r["atomic_group_id"]
        if ag:
            ag_counts[ag] += 1
            ag_profs[ag].add(prof)
        if r["bundle_id"]:
            bk = f"{dom}:bundle:{r['bundle_id']}"
            bnd_counts[bk] += 1
            bnd_profs[bk].add(prof)
        if r["pair_group_id"]:
            pk = f"{dom}:pg:{r['pair_group_id']}"
            pg_counts[pk] += 1
            pg_profs[pk].add(prof)
    bad_ag_card = [ag for ag, c in ag_counts.items() if c != all_group_counts.get(ag, c)]
    atomic_group_splits = len(bad_ag_card)
    if atomic_group_splits > 0:
        raise AssertionError(f"Incomplete atomic connected-component group in Arm H train: {bad_ag_card[:10]}")
    bad_ag_prof = [ag for ag, ps in ag_profs.items() if len(ps) > 1]
    atomic_group_profile_splits = len(bad_ag_prof)
    if atomic_group_profile_splits > 0:
        raise AssertionError(f"Atomic connected-component group split across P0/P1: {bad_ag_prof[:10]}")
    bad_bnd_card = [bk for bk, c in bnd_counts.items() if c != all_bundle_counts.get(bk, c)]
    bundle_group_splits = len(bad_bnd_card)
    if bundle_group_splits > 0:
        raise AssertionError(f"Incomplete bundle_id group in Arm H train: {bad_bnd_card[:10]}")
    bad_bnd_prof = [bk for bk, ps in bnd_profs.items() if len(ps) > 1]
    bundle_group_profile_splits = len(bad_bnd_prof)
    if bundle_group_profile_splits > 0:
        raise AssertionError(f"bundle_id group split across P0/P1: {bad_bnd_prof[:10]}")
    bad_pg_card = [pk for pk, c in pg_counts.items() if c != all_pair_counts.get(pk, c)]
    pair_group_splits = len(bad_pg_card)
    if pair_group_splits > 0:
        raise AssertionError(f"Incomplete pair_group_id group in Arm H train: {bad_pg_card[:10]}")
    bad_pg_prof = [pk for pk, ps in pg_profs.items() if len(ps) > 1]
    pair_group_profile_splits = len(bad_pg_prof)
    if pair_group_profile_splits > 0:
        raise AssertionError(f"pair_group_id group split across P0/P1: {bad_pg_prof[:10]}")

    default_sys_clean = str(default_system_prompt or "").strip() or None
    for r in spatial_all:
        sys_p = _p1_system_prompt_for_mode(r["mode"]) if r["prompt_profile"] == "P1" else default_sys_clean
        msgs = _build_chat_messages(r["num_images"], r["user_text"], r["assistant_text"], system_prompt=sys_p)
        _assert_no_channel_close_in_messages(msgs, row_id=r["id"])
        r["messages"] = [
            {
                "role": m["role"],
                "content": [{"type": p["type"], "text": p.get("text")} for p in m["content"]],
            }
            for m in msgs
        ]
    for r in replay_rows:
        rep_sys = r.get("system_prompt") or default_sys_clean
        msgs = _build_chat_messages(
            r["num_images"], r["user_text"], r["assistant_text"], system_prompt=rep_sys
        )
        _assert_no_channel_close_in_messages(msgs, row_id=r["id"])
        r["messages"] = [
            {
                "role": m["role"],
                "content": [{"type": p["type"], "text": p.get("text")} for p in m["content"]],
            }
            for m in msgs
        ]

    all_train = [*spatial_all, *replay_rows]
    rng_shuf = random.Random(seed + 99)
    rng_shuf.shuffle(all_train)

    by_n_imgs: dict[int, int] = defaultdict(int)
    for r in all_train:
        by_n_imgs[int(r["num_images"])] += 1
    if any(by_n_imgs.get(k, 0) <= 0 for k in (0, 1, 2)):
        raise ValueError(f"Arm H dataset must include 0, 1, and 2-image rows; got {dict(sorted(by_n_imgs.items()))}")

    token_share_report = compute_token_share_report(
        all_train,
        min_spatial_token_share=float(min_spatial_token_share),
        max_replay_token_share=float(max_replay_token_share),
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = output_dir / "hf_dataset"
    tmp_cache = output_dir / "_tmp_hf_gen_cache"
    tmp_stage = output_dir / "_tmp_hf_stage"
    shutil.rmtree(tmp_cache, ignore_errors=True)
    shutil.rmtree(tmp_stage, ignore_errors=True)

    fp_hash = hashlib.sha256(f"arm_h|{seed}|{len(all_train)}".encode())
    for r in all_train:
        fp_hash.update(f"|{r['id']}:{r['prompt_profile']}:{','.join(r['image_sha256'])}".encode())
    train_fp = fp_hash.hexdigest()[:24]

    ds_mod = importlib.import_module("datasets")
    png_cache: dict[str, bool] = {}
    img_stats: dict[str, int] = {"png_passthrough": 0, "reencoded_png": 0}

    def _gen_train() -> Any:
        for r in all_train:
            n_imgs = len(r["image_paths"])
            n_ph = sum(1 for m in r["messages"] for p in m["content"] if p.get("type") == "image")
            if n_imgs != n_ph:
                raise AssertionError(f"Image placeholder mismatch on {r['id']}: {n_imgs} != {n_ph}")
            yield {
                "id": r["id"],
                "family_id": r["family_id"],
                "scene_id": r["scene_id"],
                "task_family": r["task_family"],
                "sub_bucket": r["sub_bucket"],
                "mode": r["mode"],
                "domain": r["domain"],
                "slot_stratum": r["slot_stratum"],
                "replay_slice": r["replay_slice"],
                "prompt_profile": r["prompt_profile"],
                "completion_tokens": int(r["completion_tokens"]),
                "expanded_tokens": int(r["expanded_tokens"]),
                "images": [
                    _probe_and_encode_image_path(ip, png_cache=png_cache, stats=img_stats) for ip in r["image_paths"]
                ],
                "messages": r["messages"],
            }

    placeholder_row = {
        "id": PLACEHOLDER_TEST_ROW_ID,
        "family_id": PLACEHOLDER_TEST_ROW_ID,
        "scene_id": PLACEHOLDER_TEST_ROW_ID,
        "task_family": "replay",
        "sub_bucket": "placeholder",
        "mode": "placeholder",
        "domain": "replay",
        "slot_stratum": "placeholder",
        "replay_slice": "placeholder",
        "prompt_profile": "placeholder",
        "completion_tokens": 1,
        "expanded_tokens": 8,
        "images": [],
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Respond with ok."}]},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        ],
    }

    ds_dict: Any = None
    train_hf: Any = None
    test_hf: Any = None
    try:
        train_hf = ds_mod.Dataset.from_generator(
            _gen_train,
            features=_HF_DATASET_FEATURES,
            cache_dir=str(tmp_cache),
            keep_in_memory=False,
            writer_batch_size=max(1, int(writer_batch_size)),
            fingerprint=train_fp,
        )
        test_hf = ds_mod.Dataset.from_list([placeholder_row], features=_HF_DATASET_FEATURES)
        ds_dict = ds_mod.DatasetDict({"train": train_hf, "test": test_hf})
        ds_dict.save_to_disk(str(tmp_stage), max_shard_size=str(max_shard_size))
    except Exception:
        train_hf = None
        test_hf = None
        ds_dict = None
        gc.collect()
        shutil.rmtree(tmp_stage, ignore_errors=True)
        raise
    finally:
        train_hf = None
        test_hf = None
        ds_dict = None
        gc.collect()
        shutil.rmtree(tmp_cache, ignore_errors=True)

    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    os.replace(tmp_stage, hf_dir)

    # Export train_records.jsonl preserving explicit domain + all 7 provenance IDs for verify_splits.py (25a7398c).
    train_rec_jsonl = output_dir / "train_records.jsonl"
    with train_rec_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for r in all_train:
            rec: dict[str, Any] = {
                "id": r["id"],
                "family_id": r["family_id"],
                "scene_id": r["scene_id"],
                "task_family": r["task_family"],
                "mode": r["mode"],
                "domain": r["domain"],
                "prompt_profile": r["prompt_profile"],
                "images": [str(ip.resolve()) for ip in r["image_paths"]],
                "question": r["user_text"],
                "gold_text": r["assistant_text"],
                "provenance_meta": r["provenance_meta"],
            }
            if r["real_scene_id"]:
                rec["real_scene_id"] = r["real_scene_id"]
            if r["pair_group_id"]:
                rec["pair_group_id"] = r["pair_group_id"]
            if r["bundle_id"]:
                rec["bundle_id"] = r["bundle_id"]
            for pk, pv in r["provenance_meta"].items():
                rec.setdefault(pk, pv)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_dom: dict[str, int] = defaultdict(int)
    by_tf: dict[str, int] = defaultdict(int)
    by_mode: dict[str, int] = defaultdict(int)
    by_prof: dict[str, int] = defaultdict(int)
    for r in all_train:
        by_dom[r["domain"]] += 1
        if r["domain"] != "replay":
            by_tf[r["task_family"]] += 1
            by_mode[r["mode"]] += 1
            by_prof[r["prompt_profile"]] += 1

    comparison_design = (
        "full_corpus_hybrid_nl"
        if (int(train_size) == 0 and allow_nl_modes)
        else ("full_corpus_hybrid_fc" if int(train_size) == 0 else "capped_hybrid_proportional")
    )
    manifest: dict[str, Any] = {
        "schema_version": "trace-v5-arm-h-hybrid-v1",
        "arm": "H",
        "comparison_design": comparison_design,
        "t1_t2_t3_ratios_applied": False,
        "seed": int(seed),
        "allow_nl_modes": bool(allow_nl_modes),
        "replay_repeat": int(replay_repeat),
        "max_length": int(max_length),
        "soft_tokens_per_image": int(soft_tokens_per_image),
        "tokenizer_used": str(tokenizer_json) if tokenizer is not None else "word_digit_conservative_x1.25",
        "hf_dataset_dir": str(hf_dir),
        "train_records_jsonl": str(train_rec_jsonl),
        "fingerprint": train_fp,
        "split_counts": {
            "train_total": len(all_train),
            "train_spatial": len(spatial_all),
            "train_synthetic": len(synth_rows),
            "train_real": len(real_rows),
            "train_replay": len(replay_rows),
            "train_replay_unique": len(replay_base),
            "train_replay_row_share": round(len(replay_rows) / len(all_train), 6) if all_train else 0.0,
            "train_by_domain": dict(sorted(by_dom.items())),
            "train_by_task_family": dict(sorted(by_tf.items())),
            "train_by_mode": dict(sorted(by_mode.items())),
            "train_rows_by_num_images": {str(k): v for k, v in sorted(by_n_imgs.items())},
            "train_spatial_prompt_profiles": {
                "P0": by_prof.get("P0", 0),
                "P1": by_prof.get("P1", 0),
                "P1_share": round(by_prof.get("P1", 0) / len(spatial_all), 6) if spatial_all else 0.0,
                "atomic_group_profile_splits": atomic_group_profile_splits,
            },
            "test_placeholder_rows": 1,
            "is_placeholder_test": True,
        },
        "prompt_profile_cells": {"synthetic": synth_prof_cells, "real": real_prof_cells},
        "disjointness_verified": {
            "atomic_groups_count": len(ag_counts),
            "atomic_group_splits": atomic_group_splits,
            "atomic_group_profile_splits": atomic_group_profile_splits,
            "bundle_groups_count": len(bnd_counts),
            "bundle_group_splits": bundle_group_splits,
            "bundle_group_profile_splits": bundle_group_profile_splits,
            "pair_groups_count": len(pg_counts),
            "pair_group_splits": pair_group_splits,
            "pair_group_profile_splits": pair_group_profile_splits,
            "eval_family_id_overlap": 0,
            "eval_scene_id_overlap": 0,
            "eval_image_sha256_overlap": 0,
        },
        "skipped_counts": dict(sorted(skip_counts.items())),
        "image_encoding_stats": img_stats,
        "supervised_token_shares": token_share_report,
    }
    _write_json_atomic(output_dir / "arm_h_manifest.json", manifest)
    return manifest


def _build_smpo_answer_only_pretokenize_snippet() -> str:
    """Return self-contained Python snippet building native Halo 1.3.0 answer-only `VLM_SMPO_FEATURES` Arrow dataset."""
    return (
        "import hashlib, json, shutil, sys\n"
        "from functools import partial\n"
        "from pathlib import Path\n"
        "from datasets import DatasetDict, Sequence, load_from_disk\n"
        "from datasets import Image as ImageFeature\n"
        "from transformers import AutoProcessor\n"
        "from halo.data.pipeline.preferences import VLM_SMPO_FEATURES\n"
        "from halo.data.pipeline.prompt_completion import render_prompt_completions, tokenize_completions_jointly\n"
        "from halo.data.vlm_render import render_vlm_text\n"
        "from gemma_trace.train.run_v5_colab_jobs import (\n"
        "    SMPO_B2_MARKER,\n"
        "    SMPO_GEMMA4_FORBIDDEN_COMPLETION_IDS,\n"
        "    SMPO_TURN_CLOSE_TOKEN,\n"
        "    _extract_answer_only_smpo_texts,\n"
        "    _validate_answer_only_smpo_token_ids,\n"
        ")\n"
        "tmpl_dir = Path(sys.argv[1])\n"
        "raw_ds_dir = Path(sys.argv[2])\n"
        "out_ds_dir = Path(sys.argv[3])\n"
        "out_json = Path(sys.argv[4])\n"
        "max_comp_len = int(sys.argv[5])\n"
        "def _strip_nulls(msgs):\n"
        "    cleaned = []\n"
        "    for msg in msgs:\n"
        "        c = msg.get('content')\n"
        "        if isinstance(c, list):\n"
        "            parts = [\n"
        "                {'type': 'image'} if p.get('type') == 'image' else {k: v for k, v in p.items() if v is not None}\n"
        "                for p in c\n"
        "            ]\n"
        "            cleaned.append({'role': msg['role'], 'content': parts})\n"
        "        else:\n"
        "            cleaned.append({'role': msg['role'], 'content': c})\n"
        "    return cleaned\n"
        "def _img_sha_list(items):\n"
        "    out = []\n"
        "    for it in items or []:\n"
        "        raw_b = it.get('bytes') if isinstance(it, dict) else None\n"
        "        out.append(hashlib.sha256(raw_b).hexdigest() if isinstance(raw_b, (bytes, bytearray)) else str(it))\n"
        "    return out\n"
        "proc_t = AutoProcessor.from_pretrained(str(tmpl_dir))\n"
        "tok_t = getattr(proc_t, 'tokenizer', proc_t)\n"
        "render_fn = partial(render_vlm_text, proc_t)\n"
        "turn_close_id = int(tok_t.convert_tokens_to_ids(SMPO_TURN_CLOSE_TOKEN))\n"
        "assert turn_close_id == 106, f'Expected Gemma-4 <turn|> token id 106, got {turn_close_id}'\n"
        "forbidden_ids = set(SMPO_GEMMA4_FORBIDDEN_COMPLETION_IDS)\n"
        "for tok_str in ('<|channel>', '<channel|>', '<|turn>'):\n"
        "    tid = tok_t.convert_tokens_to_ids(tok_str)\n"
        "    if isinstance(tid, int) and tid >= 0:\n"
        "        forbidden_ids.add(tid)\n"
        "eos_ids = {turn_close_id}\n"
        "if getattr(tok_t, 'eos_token_id', None) is not None:\n"
        "    eos_ids.add(int(tok_t.eos_token_id))\n"
        "ds_raw = load_from_disk(str(raw_ds_dir))\n"
        "assert isinstance(ds_raw, DatasetDict) and 'train' in ds_raw and len(ds_raw['train']) > 0\n"
        "tr_raw = ds_raw['train']\n"
        "tr_nod = tr_raw.cast_column('images', Sequence(ImageFeature(decode=False)))\n"
        "row0_img_shas = _img_sha_list(tr_nod[0]['images'])\n"
        "prompt_texts, prompt_overlaps, chosen_ids_all, rejected_ids_all = [], [], [], []\n"
        "for i in range(len(tr_nod)):\n"
        "    row = tr_nod[i]\n"
        "    p_clean = _strip_nulls(row['prompt'])\n"
        "    c_clean = _strip_nulls(row['chosen'])\n"
        "    r_clean = _strip_nulls(row['rejected'])\n"
        "    ptxt_base, (c_suf, r_suf) = render_prompt_completions(render_fn, p_clean, [('chosen', c_clean), ('rejected', r_clean)])\n"
        "    full_c = render_fn(p_clean + c_clean)\n"
        "    full_r = render_fn(p_clean + r_clean)\n"
        "    prompt_text, c_ans, r_ans = _extract_answer_only_smpo_texts(\n"
        "        ptxt_base, c_suf, r_suf, full_chosen=full_c, full_rejected=full_r, row_index=i\n"
        "    )\n"
        "    (c_ids, r_ids), overlap = tokenize_completions_jointly(\n"
        "        prompt_text, (c_ans, r_ans), tok_t, max_completion_length=max_comp_len, eos_token_ids=frozenset(eos_ids)\n"
        "    )\n"
        "    _validate_answer_only_smpo_token_ids(\n"
        "        c_ids, r_ids, turn_close_id=turn_close_id, max_completion_length=max_comp_len,\n"
        "        forbidden_ids=forbidden_ids, row_index=i,\n"
        "    )\n"
        "    prompt_texts.append(prompt_text)\n"
        "    prompt_overlaps.append(int(overlap))\n"
        "    chosen_ids_all.append([int(x) for x in c_ids])\n"
        "    rejected_ids_all.append([int(x) for x in r_ids])\n"
        "prep = tr_nod.remove_columns(['prompt', 'chosen', 'rejected'])\n"
        "prep = prep.add_column('prompt_text', prompt_texts)\n"
        "prep = prep.add_column('prompt_overlap', prompt_overlaps)\n"
        "prep = prep.add_column('chosen_input_ids', chosen_ids_all)\n"
        "prep = prep.add_column('rejected_input_ids', rejected_ids_all)\n"
        "prep = prep.select_columns(list(VLM_SMPO_FEATURES.keys()))\n"
        "prep = prep.cast(VLM_SMPO_FEATURES)\n"
        "tmp_stage = out_ds_dir.parent / ('.' + out_ds_dir.name + '.tmp_stage')\n"
        "if tmp_stage.exists():\n"
        "    shutil.rmtree(tmp_stage)\n"
        "DatasetDict({'train': prep}).save_to_disk(str(tmp_stage), max_shard_size='1GB')\n"
        "if out_ds_dir.exists():\n"
        "    shutil.rmtree(out_ds_dir)\n"
        "tmp_stage.rename(out_ds_dir)\n"
        "reloaded = load_from_disk(str(out_ds_dir))['train']\n"
        "assert list(reloaded.column_names) == list(VLM_SMPO_FEATURES.keys()), reloaded.column_names\n"
        "reloaded_row0_shas = _img_sha_list(reloaded.cast_column('images', Sequence(ImageFeature(decode=False)))[0]['images'])\n"
        "assert reloaded_row0_shas == row0_img_shas, f'PNG bytes altered on row 0: {row0_img_shas} != {reloaded_row0_shas}'\n"
        "c_lens = [len(x) for x in chosen_ids_all]\n"
        "r_lens = [len(x) for x in rejected_ids_all]\n"
        "summary = {\n"
        "    'answer_only_pretokenized': True,\n"
        "    'rows': len(reloaded),\n"
        "    'columns': list(reloaded.column_names),\n"
        "    'turn_close_id': turn_close_id,\n"
        "    'forbidden_completion_ids': sorted(forbidden_ids),\n"
        "    'chosen_len_min': min(c_lens),\n"
        "    'chosen_len_max': max(c_lens),\n"
        "    'chosen_len_mean': round(sum(c_lens) / len(c_lens), 4),\n"
        "    'rejected_len_min': min(r_lens),\n"
        "    'rejected_len_max': max(r_lens),\n"
        "    'rejected_len_mean': round(sum(r_lens) / len(r_lens), 4),\n"
        "    'max_prompt_overlap': max(prompt_overlaps),\n"
        "    'nonzero_overlap_rows': sum(1 for x in prompt_overlaps if x != 0),\n"
        "    'png_bytes_preserved_row0': True,\n"
        "    'sample_row0_chosen_ids': chosen_ids_all[0],\n"
        "    'sample_row0_rejected_ids': rejected_ids_all[0],\n"
        "}\n"
        "out_json.write_text(json.dumps(summary, indent=2) + '\\n', encoding='utf-8')\n"
    )


def _build_smpo_b2_preflight_snippet() -> str:
    """Return self-contained Python snippet verifying `(B2)` VLM-SMPO prefix invariance & ALL-row length budget."""
    return (
        "import json, math, sys\n"
        "from functools import partial\n"
        "from pathlib import Path\n"
        "import yaml\n"
        "from datasets import DatasetDict, load_from_disk\n"
        "from transformers import AutoProcessor\n"
        "from halo.configs.parallelism_arguments import ParallelismArguments\n"
        "from halo.configs.parser import HaloArgumentParser\n"
        "from halo.configs.preference import SMPOConfig, SMPOScriptArguments\n"
        "from halo.configs.script_arguments import ModelArguments\n"
        "from halo.data.pipeline.prompt_completion import render_prompt_completions\n"
        "from halo.data.vlm_render import render_vlm_text\n"
        "from gemma_trace.train.build_smpo_pairs import verify_row_prefix_invariance, verify_vlm_row_schema\n"
        "tmpl_dir = Path(sys.argv[1])\n"
        "ds_dir = Path(sys.argv[2])\n"
        "cfg_path = Path(sys.argv[3])\n"
        "out_json = Path(sys.argv[4])\n"
        "upstream_dir = Path(sys.argv[5])\n"
        "pretok_dir = Path(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6].strip() else None\n"
        "cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))\n"
        "assert 'warmup_ratio' not in cfg, 'Removed key warmup_ratio forbidden in SMPO config'\n"
        "assert 'overwrite_output_dir' not in cfg, 'Removed key overwrite_output_dir forbidden in SMPO config'\n"
        "_, parsed_smpo_cfg, _, _ = HaloArgumentParser((SMPOScriptArguments, SMPOConfig, ModelArguments, ParallelismArguments)).parse_yaml_file(str(cfg_path), allow_extra_keys=False)\n"
        "if 'min_log_prob' in cfg:\n"
        "    if cfg['min_log_prob'] is None:\n"
        "        assert parsed_smpo_cfg.min_log_prob is None, f'Expected parsed min_log_prob=None, got {parsed_smpo_cfg.min_log_prob!r}'\n"
        "    else:\n"
        "        assert parsed_smpo_cfg.min_log_prob is not None and math.isclose(float(parsed_smpo_cfg.min_log_prob), float(cfg['min_log_prob']), abs_tol=1e-9)\n"
        "if 'lower_clip_percentile' in cfg:\n"
        "    if cfg['lower_clip_percentile'] is None:\n"
        "        assert parsed_smpo_cfg.lower_clip_percentile is None, f'Expected parsed lower_clip_percentile=None, got {parsed_smpo_cfg.lower_clip_percentile!r}'\n"
        "    else:\n"
        "        assert parsed_smpo_cfg.lower_clip_percentile is not None and math.isclose(float(parsed_smpo_cfg.lower_clip_percentile), float(cfg['lower_clip_percentile']), abs_tol=1e-9)\n"
        "ratio = cfg.get('chosen_sft_ratio')\n"
        "assert not isinstance(ratio, bool) and math.isclose(float(ratio), 1.0, abs_tol=1e-12), f'Bad ratio: {ratio!r}'\n"
        "assert cfg.get('padding_free') is False, 'padding_free must be False'\n"
        "assert int(cfg.get('dataloader_num_workers', -1)) == 0, 'dataloader_num_workers must be 0'\n"
        "assert cfg.get('resume_from_checkpoint') is None, 'resume_from_checkpoint forbidden in SMPO stage-2'\n"
        "pc_t = json.loads((tmpl_dir / 'processor_config.json').read_text(encoding='utf-8'))\n"
        "pc_u = json.loads((upstream_dir / 'processor_config.json').read_text(encoding='utf-8'))\n"
        "soft_t = pc_t.get('image_processor', pc_t).get('max_soft_tokens')\n"
        "soft_u = pc_u.get('image_processor', pc_u).get('max_soft_tokens')\n"
        "assert soft_t == 560 and soft_u == 560, f'Expected 560 soft tokens, got tmpl={soft_t}, up={soft_u}'\n"
        "j_t = (tmpl_dir / 'chat_template.jinja').read_text(encoding='utf-8')\n"
        "j_u = (upstream_dir / 'chat_template.jinja').read_text(encoding='utf-8')\n"
        "assert j_t != j_u, 'SMPO B2 template mirror must patch chat_template.jinja'\n"
        "assert 'not continue_same_model_turn' in j_t, 'Missing B2 empty-thought guard in template mirror'\n"
        "ds = load_from_disk(str(ds_dir))\n"
        "assert isinstance(ds, DatasetDict) and 'train' in ds and len(ds['train']) > 0\n"
        "tr = ds['train']\n"
        "assert 'margin' not in tr.column_names, f'Unexpected margin col: {tr.column_names}'\n"
        "assert set(tr.column_names) == {'images', 'prompt', 'chosen', 'rejected'}, tr.column_names\n"
        "def _strip_nulls(msgs):\n"
        "    cleaned = []\n"
        "    for msg in msgs:\n"
        "        c = msg.get('content')\n"
        "        if isinstance(c, list):\n"
        "            parts = [\n"
        "                {'type': 'image'} if p.get('type') == 'image' else {k: v for k, v in p.items() if v is not None}\n"
        "                for p in c\n"
        "            ]\n"
        "            cleaned.append({'role': msg['role'], 'content': parts})\n"
        "        else:\n"
        "            cleaned.append({'role': msg['role'], 'content': c})\n"
        "    return cleaned\n"
        "def _tok_len(tok, txt):\n"
        "    ids = tok(txt, add_special_tokens=False)['input_ids']\n"
        "    return len(ids[0]) if (ids and isinstance(ids[0], list)) else len(ids)\n"
        "def _enc_len_and_img(enc, img_id):\n"
        "    ids = enc['input_ids']\n"
        "    if hasattr(ids, 'shape'):\n"
        "        plen = int(ids.shape[-1])\n"
        "        im_cnt = int((ids == img_id).sum().item()) if img_id is not None else -1\n"
        "        return plen, im_cnt\n"
        "    flat = ids[0] if (ids and isinstance(ids[0], list)) else list(ids)\n"
        "    im_cnt = sum(1 for x in flat if x == img_id) if img_id is not None else -1\n"
        "    return len(flat), im_cnt\n"
        "proc_t = AutoProcessor.from_pretrained(str(tmpl_dir))\n"
        "proc_u = AutoProcessor.from_pretrained(str(upstream_dir))\n"
        "tok_t = getattr(proc_t, 'tokenizer', proc_t)\n"
        "img_id = getattr(tok_t, 'image_token_id', None)\n"
        "render_fn = partial(render_vlm_text, proc_t)\n"
        "marker = '<|turn>model\\n<|channel>thought\\n<channel|>'\n"
        "max_prompt_len = int(cfg['max_prompt_length'])\n"
        "max_comp_len = int(cfg['max_completion_length'])\n"
        "max_len = int(cfg['max_length'])\n"
        "probe_txt_only = render_fn([{'role': 'user', 'content': [{'type': 'text', 'text': 'hi'}]}])\n"
        "probe_txt_enc_len, _ = _enc_len_and_img(proc_t(text=probe_txt_only, images=None, return_tensors='pt'), img_id)\n"
        "txt_overhead = probe_txt_enc_len - _tok_len(tok_t, probe_txt_only)\n"
        "probe_1img_txt = render_fn([{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': 'hi'}]}])\n"
        "probe_1img_raw_len = _tok_len(tok_t, probe_1img_txt)\n"
        "img_delta_cache = {}\n"
        "force_exact_all = len(tr) <= 32\n"
        "ch_hits = 0\n"
        "seen_n = set()\n"
        "checks = []\n"
        "exact_checked_rows = 0\n"
        "max_obs_prompt = 0\n"
        "max_obs_comp = 0\n"
        "max_obs_total = 0\n"
        "est_vs_exact_max_diff = 0\n"
        "for i in range(len(tr)):\n"
        "    row = tr[i]\n"
        "    if i == 0:\n"
        "        verify_vlm_row_schema(row, require_margin=False)\n"
        "    imgs = row['images'] or []\n"
        "    n_im = len(imgs)\n"
        "    n_ph = sum(1 for m in row['prompt'] for p in (m.get('content') or []) if isinstance(p, dict) and p.get('type') == 'image')\n"
        "    assert n_im == n_ph, f'Row {i}: n_images={n_im} != n_placeholders={n_ph}'\n"
        "    for col in ('prompt', 'chosen', 'rejected'):\n"
        "        for m in row[col]:\n"
        "            c = m.get('content')\n"
        "            txt = c if isinstance(c, str) else ''.join(str(p.get('text') or '') for p in (c or []) if isinstance(p, dict))\n"
        "            if '<channel|>' in txt:\n"
        "                ch_hits += 1\n"
        "    ptxt, (c_suf, r_suf) = verify_row_prefix_invariance(row, render_fn)\n"
        "    assert c_suf.startswith(marker) and r_suf.startswith(marker), f'Row {i} missing B2 marker in completion suffix'\n"
        "    c_len = _tok_len(tok_t, c_suf)\n"
        "    r_len = _tok_len(tok_t, r_suf)\n"
        "    max_obs_comp = max(max_obs_comp, c_len, r_len)\n"
        "    img_delta_sum = 0\n"
        "    for im in imgs:\n"
        "        sz = (int(im.width), int(im.height))\n"
        "        if sz not in img_delta_cache:\n"
        "            e1_len, e1_im = _enc_len_and_img(proc_t(text=probe_1img_txt, images=[im], return_tensors='pt'), img_id)\n"
        "            if img_id is not None:\n"
        "                assert e1_im <= 560, f'Image size {sz} expanded to {e1_im} > 560 soft tokens'\n"
        "            img_delta_cache[sz] = e1_len - probe_1img_raw_len - txt_overhead\n"
        "        img_delta_sum += img_delta_cache[sz]\n"
        "    est_plen = _tok_len(tok_t, ptxt) + txt_overhead + img_delta_sum\n"
        "    is_sample = n_im not in seen_n and len(checks) < 4\n"
        "    need_exact = force_exact_all or is_sample or (est_plen > max_prompt_len - 64) or (est_plen + max(c_len, r_len) > max_len - 64)\n"
        "    if need_exact:\n"
        "        enc = proc_t(text=ptxt, images=imgs if imgs else None, return_tensors='pt')\n"
        "        plen, im_cnt = _enc_len_and_img(enc, img_id)\n"
        "        exact_checked_rows += 1\n"
        "        diff = abs(plen - est_plen)\n"
        "        est_vs_exact_max_diff = max(est_vs_exact_max_diff, diff)\n"
        "        if diff > 32:\n"
        "            force_exact_all = True\n"
        "        if img_id is not None:\n"
        "            assert im_cnt <= 560 * n_im, f'Row {i} image tokens {im_cnt} > {560 * n_im}'\n"
        "    else:\n"
        "        plen, im_cnt = est_plen, -1\n"
        "    assert plen <= max_prompt_len, f'Row {i} prompt len {plen} > max_prompt_length {max_prompt_len}'\n"
        "    assert c_len <= max_comp_len, f'Row {i} chosen len {c_len} > max_completion_length {max_comp_len}'\n"
        "    assert r_len <= max_comp_len, f'Row {i} rejected len {r_len} > max_completion_length {max_comp_len}'\n"
        "    eff_total = plen + max(c_len, r_len)\n"
        "    assert eff_total <= max_len, f'Row {i} total len {eff_total} > max_length {max_len}'\n"
        "    max_obs_prompt = max(max_obs_prompt, plen)\n"
        "    max_obs_total = max(max_obs_total, eff_total)\n"
        "    if is_sample:\n"
        "        seen_n.add(n_im)\n"
        "        p_clean = _strip_nulls(row['prompt'])\n"
        "        c_clean = _strip_nulls(row['chosen'])\n"
        "        r_clean = _strip_nulls(row['rejected'])\n"
        "        ptxt2, (c_suf2, r_suf2) = render_prompt_completions(render_fn, p_clean, [('chosen', c_clean), ('rejected', r_clean)])\n"
        "        assert ptxt2 == ptxt and c_suf2 == c_suf and r_suf2 == r_suf, f'Row {i} render_prompt_completions mismatch'\n"
        "        up_gen = proc_u.apply_chat_template(p_clean, tokenize=False, add_generation_prompt=True, enable_thinking=False)\n"
        "        assert ptxt2 + marker == up_gen, f'Row {i} B2 prefix != upstream inference generation prompt'\n"
        "        checks.append({'row': i, 'n_images': n_im, 'prompt_tokens': plen, 'image_tokens': im_cnt, 'chosen_tokens': c_len, 'rejected_tokens': r_len, 'upstream_prefix_match': True})\n"
        "assert ch_hits == 0, f'Found {ch_hits} <channel|> hits inside SMPO text turns'\n"
        "ans_only_report = None\n"
        "if pretok_dir is not None:\n"
        "    from datasets import Sequence as _Seq\n"
        "    from datasets import Image as _Img\n"
        "    from halo.data.collators.smpo import DataCollatorForVLMSMPO, concatenate_pairs\n"
        "    from halo.data.pipeline.preferences import VLM_SMPO_FEATURES\n"
        "    from gemma_trace.train.run_v5_colab_jobs import SMPO_GEMMA4_FORBIDDEN_COMPLETION_IDS, _validate_answer_only_smpo_token_ids\n"
        "    p_ds = load_from_disk(str(pretok_dir))\n"
        "    assert isinstance(p_ds, DatasetDict) and 'train' in p_ds\n"
        "    p_tr = p_ds['train']\n"
        "    assert list(p_tr.column_names) == list(VLM_SMPO_FEATURES.keys()), p_tr.column_names\n"
        "    assert len(p_tr) == len(tr), f'pretok rows {len(p_tr)} != raw rows {len(tr)}'\n"
        "    turn_close_id = int(tok_t.convert_tokens_to_ids('<turn|>'))\n"
        "    assert turn_close_id == 106, f'Expected <turn|>==106, got {turn_close_id}'\n"
        "    ch_close_id = int(tok_t.convert_tokens_to_ids('<channel|>'))\n"
        "    forb_ids = set(SMPO_GEMMA4_FORBIDDEN_COMPLETION_IDS)\n"
        "    for ts in ('<|channel>', '<channel|>', '<|turn>'):\n"
        "        tid = tok_t.convert_tokens_to_ids(ts)\n"
        "        if isinstance(tid, int) and tid >= 0:\n"
        "            forb_ids.add(tid)\n"
        "    p_nod = p_tr.cast_column('images', _Seq(_Img(decode=False)))\n"
        "    for pi in range(len(p_nod)):\n"
        "        prow = p_nod[pi]\n"
        "        assert prow['prompt_text'].endswith(marker), f'Row {pi}: pretok prompt_text missing B2 marker suffix'\n"
        "        _validate_answer_only_smpo_token_ids(\n"
        "            prow['chosen_input_ids'], prow['rejected_input_ids'],\n"
        "            turn_close_id=turn_close_id, max_completion_length=max_comp_len,\n"
        "            forbidden_ids=forb_ids, row_index=pi,\n"
        "        )\n"
        "    pad_id = tok_t.pad_token_id if tok_t.pad_token_id is not None else tok_t.eos_token_id\n"
        "    coll = DataCollatorForVLMSMPO(pad_token_id=int(pad_id), processor=proc_t, max_prompt_length=max_prompt_len)\n"
        "    sample_indices = [int(c['row']) for c in checks] or [0]\n"
        "    coll_checks = []\n"
        "    for sidx in sample_indices:\n"
        "        ex = p_tr[sidx]\n"
        "        batch = coll([ex])\n"
        "        cat = concatenate_pairs(batch, int(pad_id))\n"
        "        assert int(cat['input_ids'].shape[1]) <= max_len, f'Row {sidx}: collated len > {max_len}'\n"
        "        for side_i, side_key in ((0, 'chosen_input_ids'), (1, 'rejected_input_ids')):\n"
        "            lbl_row = cat['labels'][side_i]\n"
        "            ids_row = cat['input_ids'][side_i]\n"
        "            nz = (lbl_row != -100).nonzero(as_tuple=False).squeeze(-1)\n"
        "            sup_ids = lbl_row[nz].tolist()\n"
        "            exp_ids = [int(x) for x in ex[side_key]]\n"
        "            assert sup_ids == exp_ids, f'Row {sidx} {side_key}: labels {sup_ids} != expected {exp_ids}'\n"
        "            assert sup_ids[-1] == turn_close_id, f'Row {sidx} {side_key}: last label != {turn_close_id}'\n"
        "            first_pos = int(nz[0].item())\n"
        "            prev_tok = int(ids_row[first_pos - 1].item()) if first_pos > 0 else -1\n"
        "            if int(ex['prompt_overlap']) == 0:\n"
        "                assert prev_tok == ch_close_id, f'Row {sidx} {side_key}: prev_tok={prev_tok} != <channel|>({ch_close_id})'\n"
        "        coll_checks.append({'row': sidx, 'seq_len': int(cat['input_ids'].shape[1]), 'chosen_sup_len': len(ex['chosen_input_ids']), 'rejected_sup_len': len(ex['rejected_input_ids']), 'first_chosen_tok': int(ex['chosen_input_ids'][0]), 'last_chosen_tok': int(ex['chosen_input_ids'][-1]), 'prompt_overlap': int(ex['prompt_overlap'])})\n"
        "    ans_only_report = {'verified': True, 'rows': len(p_tr), 'turn_close_id': turn_close_id, 'channel_close_id': ch_close_id, 'collator_label_checks': coll_checks}\n"
        "res = {\n"
        "    'preflight_passed': True,\n"
        "    'train_pairs': len(tr),\n"
        "    'all_rows_checked': len(tr),\n"
        "    'exact_checked_rows': exact_checked_rows,\n"
        "    'max_observed_prompt_tokens': max_obs_prompt,\n"
        "    'max_observed_completion_tokens': max_obs_comp,\n"
        "    'max_observed_total_tokens': max_obs_total,\n"
        "    'est_vs_exact_max_diff': est_vs_exact_max_diff,\n"
        "    'columns': list(tr.column_names),\n"
        "    'channel_close_hits': ch_hits,\n"
        "    'chosen_sft_ratio': float(ratio),\n"
        "    'parsed_min_log_prob': parsed_smpo_cfg.min_log_prob,\n"
        "    'parsed_lower_clip_percentile': parsed_smpo_cfg.lower_clip_percentile,\n"
        "    'answer_only_pretokenize': ans_only_report,\n"
        "    'sample_checks': checks,\n"
        "}\n"
        "out_json.write_text(json.dumps(res, indent=2) + '\\n', encoding='utf-8')\n"
    )


def _extract_smpo_metrics_summary(final_adapter: Path, smpo_log: Path) -> dict[str, Any]:
    base = _extract_sft_loss_summary(final_adapter, smpo_log)
    ts_path = final_adapter / "trainer_state.json"
    if ts_path.is_file():
        with contextlib.suppress(Exception):
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            lh = [x for x in (ts.get("log_history") or []) if isinstance(x, Mapping)]
            margins = [float(x["rewards/margins"]) for x in lh if x.get("rewards/margins") is not None]
            accs = [float(x["rewards/accuracies"]) for x in lh if x.get("rewards/accuracies") is not None]
            csft = [float(x["sft_loss/chosen"]) for x in lh if x.get("sft_loss/chosen") is not None]
            if margins:
                base["first_reward_margin"] = round(margins[0], 6)
                base["last_reward_margin"] = round(margins[-1], 6)
            if accs:
                base["first_reward_accuracy"] = round(accs[0], 6)
                base["last_reward_accuracy"] = round(accs[-1], 6)
            if csft:
                base["first_chosen_sft_loss"] = round(csft[0], 6)
                base["last_chosen_sft_loss"] = round(csft[-1], 6)
    return base


def _row_prompt_words(row: Mapping[str, Any]) -> list[str]:
    texts: list[str] = []
    for k in ("question", "prompt", "prompt_text", "user_text"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            texts.append(v)
    if not texts and isinstance(row.get("messages"), list):
        for m in row["messages"]:
            if isinstance(m, Mapping) and str(m.get("role") or "") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    texts.append(c)
                elif isinstance(c, list):
                    texts.extend(
                        str(p.get("text") or "") for p in c if isinstance(p, Mapping) and p.get("type") == "text"
                    )
    return _ALPHA_NUM_WORD_RE.findall(" ".join(texts).lower())


def _assert_no_gc_exact_or_8gram_overlap(
    train_paths: Sequence[Path],
    gc_export_jsonl: Path,
    *,
    label: str,
) -> dict[str, int]:
    """Zero-tolerance exact-question (>=3 words) & 8-gram overlap guard vs General-Check-150 for NL train runs."""
    gc_exact: dict[str, str] = {}
    gc_8grams: dict[tuple[str, ...], str] = {}
    for row in _read_jsonl(gc_export_jsonl):
        gid = str(row.get("id") or "")
        words = _row_prompt_words(row)
        if len(words) >= 3:
            gc_exact[" ".join(words)] = gid
        if len(words) >= 8:
            for idx in range(len(words) - 7):
                gc_8grams.setdefault(tuple(words[idx : idx + 8]), gid)
    exact_hits: list[str] = []
    ngram8_hits: list[str] = []
    checked = 0
    for tp in train_paths:
        for row in _read_jsonl(tp):
            checked += 1
            tid = str(row.get("id") or "")
            words = _row_prompt_words(row)
            if len(words) >= 3:
                joined = " ".join(words)
                if joined in gc_exact and len(exact_hits) < 10:
                    exact_hits.append(f"{tid}<->{gc_exact[joined]}:{joined[:80]}")
            if len(words) >= 8:
                for idx in range(len(words) - 7):
                    ng = tuple(words[idx : idx + 8])
                    if ng in gc_8grams:
                        if len(ngram8_hits) < 10:
                            ngram8_hits.append(f"{tid}<->{gc_8grams[ng]}:{' '.join(ng)}")
                        break
    if exact_hits or ngram8_hits:
        raise AssertionError(
            f"{label} General-Check-150 verbatim/8-gram contamination FAILED: "
            f"exact_hits={len(exact_hits)} {exact_hits[:3]}, ngram8_hits={len(ngram8_hits)} {ngram8_hits[:3]}"
        )
    return {
        "train_rows_checked": checked,
        "gc_exact_keys": len(gc_exact),
        "gc_8gram_keys": len(gc_8grams),
        "exact_hits": 0,
        "ngram8_hits": 0,
    }


def _run_verify_splits_stage(
    *,
    ws: Path,
    train_paths: Sequence[Path],
    synth_val_paths: Sequence[Path],
    tless_jsonl: Path,
    gc_export_jsonl: Path,
    reports_dir: Path,
    logs_dir: Path,
    child_env: Mapping[str, str],
    label: str,
    allow_spatial_vs_gc_4grams: bool = False,
    require_no_unknown_train_domain: bool = False,
) -> dict[str, Any]:
    """Run domain-tagged `verify_splits.py` (`25a7398c` + `#424`) fail-closed and return audited summary dict."""
    vs_json = reports_dir / "00b_verify_splits.json"
    vs_log = logs_dir / "00b_verify_splits.log"
    cmd = [sys.executable, "gemma_trace/scripts/verify_splits.py"]
    for tp in train_paths:
        cmd.extend(["--train", str(tp)])
    for svp in synth_val_paths:
        cmd.extend(["--synth-val", str(svp)])
    cmd.extend(
        [
            "--real-val",
            str(tless_jsonl),
            "--general-check",
            str(gc_export_jsonl),
            "--phash-max-hamming",
            str(DEFAULT_PHASH_MAX_HAMMING),
            "--output-json",
            str(vs_json),
        ]
    )
    vs_t0 = time.perf_counter()
    vs_proc = subprocess.run(cmd, cwd=str(ws), env=dict(child_env), capture_output=True, text=True, check=False)
    vs_log.write_text((vs_proc.stdout or "") + "\n" + (vs_proc.stderr or ""), encoding="utf-8")
    if vs_proc.returncode not in (0, 1) or not vs_json.is_file():
        raise RuntimeError(
            f"verify_splits.py crashed (rc={vs_proc.returncode}); see {vs_log.name}: "
            f"{(vs_proc.stderr or vs_proc.stdout or '')[-400:]}"
        )
    vs_payload = json.loads(vs_json.read_text(encoding="utf-8"))
    vs_audit = _audit_verify_splits_payload(
        vs_payload,
        label=label,
        allow_spatial_vs_gc_4grams=allow_spatial_vs_gc_4grams,
        require_no_unknown_train_domain=require_no_unknown_train_domain,
    )
    if allow_spatial_vs_gc_4grams:
        vs_audit["gc_exact_and_8gram_guard"] = _assert_no_gc_exact_or_8gram_overlap(
            train_paths, gc_export_jsonl, label=label
        )
    return {
        "returncode": int(vs_proc.returncode),
        "seconds": round(time.perf_counter() - vs_t0, 2),
        "log_file": vs_log.name,
        "report": vs_audit,
    }


def _stage_merge_adapter_wrapper(adapter_dir: Path, base_dir: Path, *, parent_dir: Path, tag: str) -> Path:
    """Create lightweight temp adapter dir with `base_model_name_or_path` pinned explicitly to `base_dir.resolve()`."""
    acfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not acfg_path.is_file():
        raise FileNotFoundError(f"Adapter missing adapter_config.json: {adapter_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Adapter missing adapter_model.safetensors: {adapter_dir}")
    acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
    if not isinstance(acfg, dict):
        raise ValueError(f"Malformed adapter_config.json (expected object) in {adapter_dir}")
    parent_dir.mkdir(parents=True, exist_ok=True)
    wrapper = Path(tempfile.mkdtemp(prefix=f"_tmp_merge_adapter_{tag}_", dir=str(parent_dir)))
    try:
        acfg_patched = {**acfg, "base_model_name_or_path": base_dir.resolve().as_posix()}
        (wrapper / "adapter_config.json").write_text(
            json.dumps(acfg_patched, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for item in sorted(adapter_dir.iterdir()):
            if item.name == "adapter_config.json" or not item.is_file():
                continue
            dst = wrapper / item.name
            src_resolved = item.resolve()
            try:
                os.symlink(src_resolved, dst)
            except OSError:
                try:
                    os.link(src_resolved, dst)
                except OSError:
                    shutil.copy2(src_resolved, dst)
    except Exception:
        _remove_dir_without_following_symlinks(wrapper)
        raise
    return wrapper


def _merge_adapter_with_vision_check(
    *,
    ws: Path,
    adapter_dir: Path,
    base_dir: Path,
    vision_ref_dir: Path,
    output_dir: Path,
    reports_dir: Path,
    logs_dir: Path,
    child_env: Mapping[str, str],
    tag: str,
) -> tuple[dict[str, Any], dict[str, Any], str, dict[str, Any]]:
    """Streaming PEFT merge against explicit `base_dir` + metadata copy + frozen vision SHA-256 + symlink dedup."""
    if output_dir.exists():
        shutil.rmtree(output_dir)
    wrapper_dir = _stage_merge_adapter_wrapper(adapter_dir, base_dir, parent_dir=output_dir.parent, tag=tag)
    try:
        merge_st = _run_stage_cmd(
            [
                sys.executable,
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(wrapper_dir),
                "--output_dir",
                str(output_dir),
                "--streaming",
            ],
            logs_dir / f"{tag}_streaming_merge.log",
            cwd=str(ws),
            env=child_env,
        )
    finally:
        _remove_dir_without_following_symlinks(wrapper_dir)
    for pf in base_dir.iterdir():
        if pf.is_file() and pf.suffix in {".json", ".model", ".jinja"} and not pf.name.endswith(".index.json"):
            dst = output_dir / pf.name
            if not dst.exists():
                shutil.copy2(pf, dst)
    vh_json = reports_dir / f"{tag}_vision_hash.json"
    vh_st = _run_stage_cmd(
        [
            sys.executable,
            "gemma_trace/scripts/verify_pilot_artifacts.py",
            "vision-hash",
            "--base-dir",
            str(vision_ref_dir),
            "--merged-dir",
            str(output_dir),
            "--output-json",
            str(vh_json),
        ],
        logs_dir / f"{tag}_vision_hash.log",
        cwd=str(ws),
        env=child_env,
    )
    vh_obj = json.loads(vh_json.read_text(encoding="utf-8"))
    vh_ref = {
        "base_manifest_sha256": str(vh_obj.get("base_manifest_sha256") or ""),
        "vision_frozen_verified": vh_obj.get("vision_frozen_verified"),
        "matched": vh_obj.get("matched"),
    }
    sha = _assert_vision_hash_match(vh_ref, vh_obj, tag)
    vh_st["result"] = vh_obj
    dedup = _deduplicate_merged_shards(vision_ref_dir, output_dir)
    return merge_st, vh_st, sha, dedup


def _run_wise_ft_sweep_and_select(
    *,
    spec: Mapping[str, Any],
    report: dict[str, Any],
    save_fn: Any,
    ws: Path,
    work_root: Path,
    reports_dir: Path,
    logs_dir: Path,
    child_env: Mapping[str, str],
    anchor_dir: Path,
    vision_ref_dir: Path,
    merged_dir: Path,
    merged_sha: str,
    vh_base_obj: Mapping[str, Any],
    tless_jsonl: Path,
    vqa_ocr_jsonl: Path,
    synth_val_jsonl: Path | None,
    synth_val_cf_jsonl: Path | None,
    lambdas: Sequence[float],
    eval_profiles: Sequence[str],
    expected_soft: int,
    seed: int,
    arm_label: str,
    hb_tag: str,
    repo_id: str,
    repo_type: str,
    repo_prefix: str,
    run_id: str,
    require_all_seeds_general: bool,
) -> None:
    """Shared low-disk sequential WiSE-FT sweep + strict `synth_val_only` guardrailed selection."""
    eval_seeds = [int(s) for s in (spec.get("seeds") or [seed])]
    eval_do_sample = bool(spec.get("do_sample", False))
    frozen_tless_ids = _load_frozen_eval_ids(tless_jsonl)
    frozen_sv_ids = _load_frozen_eval_ids(synth_val_jsonl) if synth_val_jsonl is not None else set()
    frozen_sv_cf_ids = _load_frozen_eval_ids(synth_val_cf_jsonl) if synth_val_cf_jsonl is not None else set()
    sv_seeds = [int(s) for s in (spec.get("synth_val_seeds") or [seed])]
    sv_seeds_csv = ",".join(str(s) for s in sv_seeds)

    report["eval_seeds"] = eval_seeds
    report["eval_do_sample"] = eval_do_sample
    report["selection_policy"] = str(spec.get("select_on") or "synth_val_only")
    report["preregistered_primary_lambda"] = float(spec.get("primary_lambda", 0.85))
    report["tless_real_val_diagnostic_only"] = report["selection_policy"] == "synth_val_only"

    for lam in lambdas:
        ltag = format_lambda_tag(lam)
        is_unit = math.isclose(float(lam), 1.0, abs_tol=1.0e-9)
        cand_dir = merged_dir if is_unit else (work_root / f"tmp_wise_{ltag}")
        entry: dict[str, Any] = {"lambda": float(lam), "tag": ltag, "aliased_merged": is_unit, "tless": {}}
        try:
            if not is_unit:
                if cand_dir.exists():
                    shutil.rmtree(cand_dir)
                _hb(
                    hb_tag,
                    f"building WiSE-FT lambda={lam} "
                    f"(free_disk={round(shutil.disk_usage(work_root).free / (1024**3), 2)}GB)...",
                )
                wm_json = reports_dir / f"07_wise_ft_{ltag}_manifest.json"
                wm_st = _run_stage_cmd(
                    [
                        sys.executable,
                        "gemma_trace/train/wise_ft_merge.py",
                        "--base-dir",
                        str(anchor_dir),
                        "--merged-dir",
                        str(merged_dir),
                        "--output-dir",
                        str(cand_dir),
                        "--lambda",
                        str(lam),
                        "--output-json",
                        str(wm_json),
                    ],
                    logs_dir / f"07_wise_ft_{ltag}.log",
                    cwd=str(ws),
                    env=child_env,
                )
                if wm_json.is_file():
                    wm_st["manifest"] = json.loads(wm_json.read_text(encoding="utf-8"))
                entry["wise_ft_merge"] = wm_st

                vh_j = reports_dir / f"07b_vision_hash_{ltag}.json"
                _run_stage_cmd(
                    [
                        sys.executable,
                        "gemma_trace/scripts/verify_pilot_artifacts.py",
                        "vision-hash",
                        "--base-dir",
                        str(vision_ref_dir),
                        "--merged-dir",
                        str(cand_dir),
                        "--output-json",
                        str(vh_j),
                    ],
                    logs_dir / f"07b_vision_hash_{ltag}.log",
                    cwd=str(ws),
                    env=child_env,
                )
                vh_o = json.loads(vh_j.read_text(encoding="utf-8"))
                entry["vision_sha256"] = _assert_vision_hash_match(vh_base_obj, vh_o, f"wise_{ltag}")
            else:
                entry["vision_sha256"] = merged_sha

            for sv_key, sv_path, sv_ids, sv_label in (
                ("synth_val", synth_val_jsonl, frozen_sv_ids, "Synth-Val"),
                ("synth_val_cf", synth_val_cf_jsonl, frozen_sv_cf_ids, "Synth-Val-CF"),
            ):
                if sv_path is None:
                    continue
                entry[sv_key] = {}
                for prof in eval_profiles:
                    _hb(hb_tag, f"evaluating lambda={lam} on {sv_label} (seeds={sv_seeds}, profile={prof})...")
                    sv_j = reports_dir / f"10_eval_arm_{arm_label}_{ltag}_{prof}_{sv_key}.json"
                    sv_cmd = [
                        sys.executable,
                        "gemma_trace/eval/eval_trace.py",
                        "--model",
                        str(cand_dir),
                        "--processor",
                        str(cand_dir),
                        "--expected-soft-tokens",
                        str(expected_soft),
                        "--prompt-profile",
                        prof,
                        "--eval-jsonl",
                        str(sv_path),
                        "--seeds",
                        sv_seeds_csv,
                        "--output-json",
                        str(sv_j),
                    ]
                    if eval_do_sample:
                        sv_cmd.append("--do-sample")
                    sv_st = _run_stage_cmd(
                        sv_cmd,
                        logs_dir / f"10_eval_arm_{arm_label}_{ltag}_{prof}_{sv_key}.log",
                        cwd=str(ws),
                        env=child_env,
                    )
                    sv_obj = json.loads(sv_j.read_text(encoding="utf-8"))
                    entry[sv_key][prof] = {
                        "stage": sv_st,
                        "metrics": _extract_tless_metrics(sv_obj, expected_seeds=sv_seeds, expected_item_ids=sv_ids),
                    }
                    _hb(hb_tag, f"lambda={lam} {prof} {sv_label}: {entry[sv_key][prof]['metrics']['per_seed']}")

            for prof in eval_profiles:
                _hb(
                    hb_tag,
                    f"evaluating lambda={lam} on T-LESS-180 (--closed-loop, seeds={eval_seeds}, profile={prof})...",
                )
                tl_j = reports_dir / f"10_eval_arm_{arm_label}_{ltag}_{prof}_real_val.json"
                tl_cmd = _build_tless_eval_cmd(
                    model_dir=cand_dir,
                    tless_jsonl=tless_jsonl,
                    out_json=tl_j,
                    prompt_profile=prof,
                    expected_soft_tokens=expected_soft,
                    seeds=eval_seeds,
                    do_sample=eval_do_sample,
                )
                tl_st = _run_stage_cmd(
                    tl_cmd,
                    logs_dir / f"10_eval_arm_{arm_label}_{ltag}_{prof}_real_val.log",
                    cwd=str(ws),
                    env=child_env,
                )
                tl_obj = json.loads(tl_j.read_text(encoding="utf-8"))
                entry["tless"][prof] = {
                    "stage": tl_st,
                    "metrics": _extract_tless_metrics(
                        tl_obj, expected_seeds=eval_seeds, expected_item_ids=frozen_tless_ids
                    ),
                }
                _hb(hb_tag, f"lambda={lam} {prof} T-LESS: {entry['tless'][prof]['metrics']['per_seed']}")

            gc_by_seed: dict[str, Any] = {}
            gc_means: list[float] = []
            for gs in eval_seeds:
                _hb(hb_tag, f"evaluating lambda={lam} on General-Check-150 (seed={gs})...")
                gc_j = reports_dir / f"10_eval_arm_{arm_label}_{ltag}_general_check_s{gs}.json"
                gc_cmd = [
                    sys.executable,
                    "gemma_trace/eval/general_check.py",
                    "--model",
                    str(cand_dir),
                    "--processor",
                    str(cand_dir),
                    "--expected-soft-tokens",
                    str(expected_soft),
                    "--vqa-ocr-jsonl",
                    str(vqa_ocr_jsonl),
                    "--seed",
                    str(gs),
                    "--output-json",
                    str(gc_j),
                ]
                if eval_do_sample:
                    gc_cmd.append("--do-sample")
                gc_st = _run_stage_cmd(
                    gc_cmd,
                    logs_dir / f"10_eval_arm_{arm_label}_{ltag}_general_check_s{gs}.log",
                    cwd=str(ws),
                    env=child_env,
                )
                gc_obj = json.loads(gc_j.read_text(encoding="utf-8"))
                gc_met = _extract_general_metrics(gc_obj)
                gc_by_seed[str(gs)] = {"stage": gc_st, "metrics": gc_met}
                gc_means.append(float(gc_met["mean_accuracy_pct"]))
                if gs == eval_seeds[0]:
                    shutil.copy2(gc_j, reports_dir / f"10_eval_arm_{arm_label}_{ltag}_general_check.json")
                _hb(
                    hb_tag,
                    f"lambda={lam} General-Check-150 s={gs}: {gc_met['n_correct']}/{gc_met['n_items']} "
                    f"({gc_met['mean_accuracy_pct']}%)",
                )
            entry["general_check_by_seed"] = gc_by_seed
            entry["general_check"] = gc_by_seed[str(eval_seeds[0])]
            entry["general_check_mean_accuracy_pct"] = round(sum(gc_means) / len(gc_means), 4)

            report["wise_ft_sweep"][str(lam)] = entry
            save_fn()
            _upload_reports_checkpoint(
                reports_dir,
                logs_dir,
                work_root=work_root,
                repo_id=repo_id,
                repo_type=repo_type,
                path_in_repo=repo_prefix,
                commit_message=f"{run_id}: checkpoint WiSE-FT lambda={lam} reports",
            )
        finally:
            if not is_unit and cand_dir.exists():
                shutil.rmtree(cand_dir)

    prim_lam = float(spec.get("primary_lambda", 0.85))
    prim_key = next((k for k in report["wise_ft_sweep"] if math.isclose(float(k), prim_lam, abs_tol=1.0e-9)), None)
    primary_prof = eval_profiles[0] if eval_profiles else "P1"
    raw_base_gc = spec.get("base_general_check_accuracy_pct")
    raw_base_axes = spec.get("base_general_axes")

    if (
        synth_val_jsonl is not None
        and report["selection_policy"] == "synth_val_only"
        and report["wise_ft_sweep"]
        and all(isinstance(v.get("synth_val"), Mapping) for v in report["wise_ft_sweep"].values())
    ):
        sel_lk, sel_basis, gr_map, meets_gr = _select_arm_s_wise_ft_lambda(
            report["wise_ft_sweep"],
            primary_prof=primary_prof,
            prim_lam=prim_lam,
            prim_key=prim_key,
            base_general_acc_pct=float(raw_base_gc) if raw_base_gc is not None else None,
            base_general_axes=raw_base_axes,
            require_all_seeds_general=require_all_seeds_general,
            allow_below_default_floor=bool(spec.get("allow_below_default_general_floor", False)),
        )
        report["selected_wise_ft_lambda"] = sel_lk
        report["selected_wise_ft_basis"] = sel_basis
        report["selected_wise_ft_meets_guardrails"] = meets_gr
        report["wise_ft_guardrails"] = gr_map
        report["guardrail_status"] = "qualified" if meets_gr else "unqualified_fallback"
        guardrail_warnings: list[str] = []
        if not meets_gr:
            miss_parts = [
                f"lam={k}(gen_ok={v.get('general_guardrail_ok')},f_plus_ok={v.get('synth_f_plus_ok')},"
                f"gc_mean={v.get('general_check_mean_pct')},worst_ax_delta={v.get('general_worst_axis_delta_items')})"
                for k, v in sorted(gr_map.items())
            ]
            warn_msg = f"No WiSE-FT lambda met all guardrails (fallback selected={sel_lk!r}): " + "; ".join(miss_parts)
            guardrail_warnings.append(warn_msg)
            _hb(hb_tag, f"WARNING GUARDRAIL MISS: {warn_msg}")
        report["guardrail_warnings"] = guardrail_warnings
    else:
        report["selected_wise_ft_lambda"] = prim_key or (next(iter(report["wise_ft_sweep"]), None))
        report["selected_wise_ft_basis"] = "preregistered_primary_lambda"
        report["guardrail_status"] = "not_evaluated"
        report["guardrail_warnings"] = []

    def _diag_tless_score(lk: str) -> float:
        pm = ((report["wise_ft_sweep"][lk].get("tless") or {}).get(primary_prof) or {}).get("metrics") or {}
        ps = pm.get("per_seed") or {}
        vals = [
            float(m["t2_t3_scene_macro_pct"])
            for m in ps.values()
            if isinstance(m, Mapping) and m.get("t2_t3_scene_macro_pct") is not None
        ]
        return sum(vals) / len(vals) if vals else -1.0

    if report["wise_ft_sweep"]:
        report["diagnostic_real_val_best_lambda"] = max(report["wise_ft_sweep"], key=_diag_tless_score)


def execute_base_3seed_remote(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Run 3-seed (`42,43,44`) Base matched-`560` eval (`P0`, `P1`, `P1_think_560`) on T-LESS-180 + General-Check-150."""
    t0 = time.perf_counter()
    ws = Path(str(spec.get("workspace_dir") or REMOTE_WORKSPACE))
    run_id = str(spec["run_id"])
    work_root = Path(str(spec.get("work_root") or "/content/v5_base_3seed")) / run_id
    data_root = work_root / "data"
    reports_dir = work_root / "reports"
    logs_dir = work_root / "logs"
    for d in (work_root, data_root, reports_dir, logs_dir):
        d.mkdir(parents=True, exist_ok=True)

    child_env = _init_child_env(spec, ws)
    raw_repo = str(spec.get("artifact_repo_id") or "").strip()
    repo_id = validate_private_repo_id(raw_repo) if raw_repo else ""
    repo_type = str(spec.get("artifact_repo_type") or DEFAULT_ARTIFACT_REPO_TYPE)
    repo_prefix = str(spec.get("path_in_repo") or f"reports/{run_id}").strip("/")
    seeds = [int(s) for s in (spec.get("seeds") or [42, 43, 44])]
    seeds_csv = ",".join(str(s) for s in seeds)
    expected_soft = int(spec.get("expected_soft_tokens", EXPECTED_SOFT_TOKENS))
    do_sample = bool(spec.get("do_sample", False))

    report: dict[str, Any] = {
        "schema_version": "trace-v5-base-3seed-matched560-v1",
        "job": "base-3seed",
        "run_id": run_id,
        "pinned_model_id": str(spec.get("model_id") or PINNED_MODEL_ID),
        "pinned_revision": str(spec.get("revision") or PINNED_REVISION),
        "expected_soft_tokens": expected_soft,
        "seeds": seeds,
        "do_sample": do_sample,
        "base_frontier_token_budgets": build_base_frontier_soft_token_manifest(
            expected_soft_tokens=expected_soft, include_p1_think_matched_560=True
        ),
        "artifact_repo_id": repo_id,
        "path_in_repo": repo_prefix,
        "status": "running",
        "stages": {},
        "metrics_summary": {"tless_real_val": {}, "general_check_150": {}},
    }
    summary_path = reports_dir / "summary.json"

    def _save() -> None:
        summary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    try:
        gpu_snap = _query_gpu_mem_mb()
        if gpu_snap is None:
            raise RuntimeError("nvidia-smi detected no GPU in base-3seed session")
        vram_gb = round(gpu_snap[1] / 1024.0, 2)
        free_gb = round(shutil.disk_usage(work_root).free / (1024**3), 2)
        report["hardware"] = {"gpu_total_vram_gb": vram_gb, "work_disk_free_gb_start": free_gb}
        _hb("base3s", f"run_id={run_id} vram={vram_gb}GB free_disk={free_gb}GB seeds={seeds_csv}")
        if vram_gb < float(spec.get("min_vram_gb", DEFAULT_MIN_VRAM_GB)):
            raise RuntimeError(f"GPU VRAM {vram_gb} GB < min {spec.get('min_vram_gb', DEFAULT_MIN_VRAM_GB)}")
        _save()

        # Stage T-LESS-180 & vqa_ocr_30
        _hb("base3s", "staging tless_real_val and vqa_ocr_30 from private HF...")
        inputs_cfg = spec["inputs"]
        tless_jsonl = _stage_hf_or_local_or_gdrive_input(
            "tless_val",
            source=str(inputs_cfg.get("tless_val") or DEFAULT_HF_TLESS_URI),
            gdrive_id="",
            dst_dir=data_root / "tless_val",
            logs_dir=logs_dir,
            env=child_env,
            expect_dir=False,
            preferred_names=("tless_real_val.jsonl", "records.jsonl"),
        )
        vqa_ocr_jsonl = _stage_hf_or_local_or_gdrive_input(
            "vqa_ocr",
            source=str(inputs_cfg.get("vqa_ocr") or DEFAULT_HF_VQA_OCR_URI),
            gdrive_id="",
            dst_dir=data_root / "vqa_ocr",
            logs_dir=logs_dir,
            env=child_env,
            expect_dir=False,
            preferred_names=("vqa_ocr.jsonl", "vqa_ocr_manifest.jsonl", "records.jsonl"),
        )
        if tless_jsonl is None or vqa_ocr_jsonl is None:
            raise FileNotFoundError(f"Failed staging inputs: tless={tless_jsonl}, vqa_ocr={vqa_ocr_jsonl}")
        report["staged_inputs"] = {"tless_val": str(tless_jsonl), "vqa_ocr": str(vqa_ocr_jsonl)}
        _save()

        # Prepare pinned 560-soft-token model
        _hb("base3s", "preparing pinned 560-soft-token Gemma 4 26B snapshot...")
        model_560, prep_st = _prepare_model_560_stage(
            spec, ws=ws, reports_dir=reports_dir, logs_dir=logs_dir, child_env=child_env
        )
        report["stages"]["prepare_560"] = prep_st
        _hb("base3s", f"prepare_560 ok ({prep_st['seconds']}s)")
        _save()

        frozen_tless_ids = _load_frozen_eval_ids(tless_jsonl)
        resume_requested = bool(spec.get("resume_from_hf", False))
        skip_profiles = _validate_skip_profiles(spec.get("skip_profiles") or [])
        resume_from_hf = False
        if resume_requested and repo_id:
            ok_prep, prep_reason = _verify_resume_prepare_560_manifest(
                repo_id=repo_id,
                repo_type=repo_type,
                path_in_repo=repo_prefix,
                work_root=work_root,
                expected_model_id=str(spec.get("model_id") or PINNED_MODEL_ID),
                expected_revision=str(spec.get("revision") or PINNED_REVISION),
                expected_soft_tokens=expected_soft,
            )
            report["hf_resume_check"] = {"requested": True, "verified": ok_prep, "reason": prep_reason}
            resume_from_hf = ok_prep
            if not ok_prep:
                _hb("base3s", f"WARN disabling --resume-from-hf: {prep_reason}")
            else:
                _hb("base3s", "verified remote 01_prepare_560.json matches pinned model/revision/soft-tokens")
            _save()
        actually_skipped: list[str] = []
        # Run matched-560 T-LESS-180 3-seed eval for P0, P1, P1_think_560 using shared command builder
        for label, cli_profile in (("P0", "P0"), ("P1", "P1"), ("P1_think_560", "P1_think")):
            out_json = reports_dir / f"09_eval_base_{label}_real_val_3seed.json"
            reused = False
            if resume_from_hf and repo_id:
                ok_dl, dl_err = _try_download_existing_hf_report(
                    repo_id=repo_id,
                    repo_type=repo_type,
                    path_in_repo=repo_prefix,
                    filename=out_json.name,
                    dst_path=out_json,
                )
                if ok_dl:
                    try:
                        ev_obj = json.loads(out_json.read_text(encoding="utf-8"))
                        met = _extract_tless_metrics(
                            ev_obj,
                            expected_seeds=seeds,
                            expected_item_ids=frozen_tless_ids,
                            strict_seed_set=True,
                            expected_prompt_profile=cli_profile,
                            expected_soft_tokens=expected_soft,
                            expected_do_sample=do_sample,
                            require_per_seed_records=True,
                        )
                        report["stages"][f"eval_tless_{label}"] = {
                            "reused_from_hf": True,
                            "returncode": 0,
                            "seconds": 0.0,
                        }
                        report["metrics_summary"]["tless_real_val"][label] = met
                        shutil.copy2(out_json, reports_dir / f"09_eval_base_{label}_real_val.json")
                        _hb("base3s", f"resumed verified {label} from private HF ({met['per_seed']})")
                        _save()
                        reused = True
                    except Exception as exc:
                        _hb(
                            "base3s",
                            f"HF resume validation failed for {label} ({type(exc).__name__}: {exc}); re-running eval.",
                        )
                        out_json.unlink(missing_ok=True)
                else:
                    _hb("base3s", f"HF resume miss for {label} ({dl_err}); running eval.")
            if reused:
                continue
            if label in skip_profiles:
                actually_skipped.append(label)
                report["stages"][f"eval_tless_{label}"] = {"skipped": True, "returncode": 0, "seconds": 0.0}
                _hb("base3s", f"skipping T-LESS profile {label} (--skip-profiles).")
                _save()
                continue
            _hb(
                "base3s",
                f"evaluating T-LESS-180 (--closed-loop, seeds={seeds_csv}, profile={label} @ {expected_soft})...",
            )
            cmd = _build_tless_eval_cmd(
                model_dir=model_560,
                tless_jsonl=tless_jsonl,
                out_json=out_json,
                prompt_profile=cli_profile,
                expected_soft_tokens=expected_soft,
                seeds=seeds,
                do_sample=do_sample,
            )
            st = _run_stage_cmd(cmd, logs_dir / f"09_eval_base_{label}_real_val.log", cwd=str(ws), env=child_env)
            report["stages"][f"eval_tless_{label}"] = st
            ev_obj = json.loads(out_json.read_text(encoding="utf-8"))
            report["metrics_summary"]["tless_real_val"][label] = _extract_tless_metrics(
                ev_obj, expected_seeds=seeds, expected_item_ids=frozen_tless_ids
            )
            # Also save canonical alias name (`09_eval_base_<label>_real_val.json`) for reuse compatibility.
            shutil.copy2(out_json, reports_dir / f"09_eval_base_{label}_real_val.json")
            _hb(
                "base3s",
                f"finished {label} ({st['seconds']}s): {report['metrics_summary']['tless_real_val'][label]['per_seed']}",
            )
            _save()
            _upload_reports_checkpoint(
                reports_dir,
                logs_dir,
                work_root=work_root,
                repo_id=repo_id,
                repo_type=repo_type,
                path_in_repo=repo_prefix,
                commit_message=f"{run_id}: checkpoint T-LESS 3-seed {label}",
            )

        # General-Check-150 across all requested seeds (`42, 43, 44`), checkpointing every seed to private HF
        for s in seeds:
            gc_json = reports_dir / f"09_eval_base_general_check_s{s}.json"
            reused_gc = False
            if resume_from_hf and repo_id:
                ok_dl, dl_err = _try_download_existing_hf_report(
                    repo_id=repo_id,
                    repo_type=repo_type,
                    path_in_repo=repo_prefix,
                    filename=gc_json.name,
                    dst_path=gc_json,
                )
                if ok_dl:
                    try:
                        gc_obj = json.loads(gc_json.read_text(encoding="utf-8"))
                        report["metrics_summary"]["general_check_150"][str(s)] = _extract_general_metrics(
                            gc_obj,
                            expected_seed=s,
                            expected_n_items=150,
                            expected_soft_tokens=expected_soft,
                            expected_do_sample=do_sample,
                            expect_base_no_adapter=True,
                        )
                        report["stages"][f"eval_general_s{s}"] = {
                            "reused_from_hf": True,
                            "returncode": 0,
                            "seconds": 0.0,
                        }
                        if s == seeds[0]:
                            shutil.copy2(gc_json, reports_dir / "09_eval_base_general_check.json")
                        _hb("base3s", f"resumed verified General-Check-150 s={s} from private HF")
                        _save()
                        reused_gc = True
                    except Exception as exc:
                        _hb(
                            "base3s",
                            f"HF resume validation failed for General-Check s={s} "
                            f"({type(exc).__name__}: {exc}); re-running.",
                        )
                        gc_json.unlink(missing_ok=True)
                else:
                    _hb("base3s", f"HF resume miss for General-Check s={s} ({dl_err}); running eval.")
            if reused_gc:
                continue
            _hb("base3s", f"evaluating General-Check-150 (seed={s} @ {expected_soft})...")
            gc_cmd = [
                sys.executable,
                "gemma_trace/eval/general_check.py",
                "--model",
                str(model_560),
                "--processor",
                str(model_560),
                "--expected-soft-tokens",
                str(expected_soft),
                "--vqa-ocr-jsonl",
                str(vqa_ocr_jsonl),
                "--seed",
                str(s),
                "--output-json",
                str(gc_json),
            ]
            st = _run_stage_cmd(gc_cmd, logs_dir / f"09_eval_base_general_check_s{s}.log", cwd=str(ws), env=child_env)
            report["stages"][f"eval_general_s{s}"] = st
            gc_obj = json.loads(gc_json.read_text(encoding="utf-8"))
            report["metrics_summary"]["general_check_150"][str(s)] = _extract_general_metrics(gc_obj)
            if s == seeds[0]:
                shutil.copy2(gc_json, reports_dir / "09_eval_base_general_check.json")
            _hb(
                "base3s",
                f"finished General-Check-150 s={s} ({st['seconds']}s): mean={gc_obj.get('mean_accuracy_pct')}%",
            )
            _save()
            _upload_reports_checkpoint(
                reports_dir,
                logs_dir,
                work_root=work_root,
                repo_id=repo_id,
                repo_type=repo_type,
                path_in_repo=repo_prefix,
                commit_message=f"{run_id}: checkpoint General-Check-150 seed={s}",
            )

        # Optional Synth-Val base reference evaluations (e.g. `v5_synth_val_p3`, `v5_synth_val_cf_p3`)
        synth_val_specs = spec.get("synth_val_uris") or []
        if synth_val_specs:
            sv_prof = str(spec.get("synth_val_profile") or "P1").strip()
            sv_seeds = [int(x) for x in (spec.get("synth_val_seeds") or [42])]
            sv_seeds_csv = ",".join(str(x) for x in sv_seeds)
            report["metrics_summary"]["synth_val"] = {}
            for sv_name, sv_uri in synth_val_specs:
                sv_jsonl = _stage_hf_or_local_or_gdrive_input(
                    f"sv_{sv_name}",
                    source=str(sv_uri),
                    gdrive_id="",
                    dst_dir=data_root / f"sv_{sv_name}",
                    logs_dir=logs_dir,
                    env=child_env,
                    expect_dir=False,
                    preferred_names=("records.jsonl", "synth_val.jsonl"),
                )
                if sv_jsonl is None:
                    raise FileNotFoundError(f"Failed staging synth-val benchmark {sv_name}: {sv_uri}")
                sv_ids = _load_frozen_eval_ids(sv_jsonl)
                sv_out = reports_dir / f"09_eval_base_{sv_prof}_{sv_name}.json"
                reused_sv = False
                if resume_from_hf and repo_id:
                    ok_dl, dl_err = _try_download_existing_hf_report(
                        repo_id=repo_id,
                        repo_type=repo_type,
                        path_in_repo=repo_prefix,
                        filename=sv_out.name,
                        dst_path=sv_out,
                    )
                    if ok_dl:
                        try:
                            sv_obj = json.loads(sv_out.read_text(encoding="utf-8"))
                            report["metrics_summary"]["synth_val"][sv_name] = _extract_tless_metrics(
                                sv_obj,
                                expected_seeds=sv_seeds,
                                expected_item_ids=sv_ids,
                                strict_seed_set=True,
                                expected_prompt_profile=sv_prof,
                                expected_soft_tokens=expected_soft,
                                expected_do_sample=do_sample,
                                require_per_seed_records=True,
                            )
                            report["stages"][f"eval_sv_{sv_name}_{sv_prof}"] = {
                                "reused_from_hf": True,
                                "returncode": 0,
                                "seconds": 0.0,
                            }
                            _hb("base3s", f"resumed verified {sv_name} ({sv_prof}) from private HF")
                            _save()
                            reused_sv = True
                        except Exception as exc:
                            _hb(
                                "base3s",
                                f"HF resume validation failed for {sv_name} ({sv_prof}) "
                                f"({type(exc).__name__}: {exc}); re-running.",
                            )
                            sv_out.unlink(missing_ok=True)
                    else:
                        _hb("base3s", f"HF resume miss for {sv_name} ({sv_prof}) ({dl_err}); running eval.")
                if not reused_sv:
                    _hb(
                        "base3s", f"evaluating {sv_name} (n={len(sv_ids)}, profile={sv_prof}, seeds={sv_seeds_csv})..."
                    )
                    sv_cmd = _build_tless_eval_cmd(
                        model_dir=model_560,
                        tless_jsonl=sv_jsonl,
                        out_json=sv_out,
                        prompt_profile=sv_prof,
                        expected_soft_tokens=expected_soft,
                        seeds=sv_seeds,
                        do_sample=do_sample,
                    )
                    sv_st = _run_stage_cmd(
                        sv_cmd, logs_dir / f"09_eval_base_{sv_prof}_{sv_name}.log", cwd=str(ws), env=child_env
                    )
                    report["stages"][f"eval_sv_{sv_name}_{sv_prof}"] = sv_st
                    sv_obj = json.loads(sv_out.read_text(encoding="utf-8"))
                    report["metrics_summary"]["synth_val"][sv_name] = _extract_tless_metrics(
                        sv_obj,
                        expected_seeds=sv_seeds,
                        expected_item_ids=sv_ids,
                        strict_seed_set=True,
                        expected_prompt_profile=sv_prof,
                        expected_soft_tokens=expected_soft,
                        expected_do_sample=do_sample,
                    )
                    _hb(
                        "base3s",
                        f"finished {sv_name} ({sv_st['seconds']}s): "
                        f"{report['metrics_summary']['synth_val'][sv_name]['per_seed']}",
                    )
                    _save()
                    _upload_reports_checkpoint(
                        reports_dir,
                        logs_dir,
                        work_root=work_root,
                        repo_id=repo_id,
                        repo_type=repo_type,
                        path_in_repo=repo_prefix,
                        commit_message=f"{run_id}: checkpoint {sv_name} {sv_prof}",
                    )
                shutil.rmtree(data_root / f"sv_{sv_name}", ignore_errors=True)

        report["skipped_profiles"] = sorted(actually_skipped)
        report["status"] = "partial" if actually_skipped else "passed"
        report["total_wall_sec"] = round(time.perf_counter() - t0, 2)
        report["work_disk_free_gb_end"] = round(shutil.disk_usage(work_root).free / (1024**3), 2)
        _save()

        if repo_id:
            _hb("base3s", f"uploading final reports to private HF {repo_id}/{repo_prefix}...")
            report["stages"]["private_hf_upload"] = _upload_reports_checkpoint(
                reports_dir,
                logs_dir,
                work_root=work_root,
                repo_id=repo_id,
                repo_type=repo_type,
                path_in_repo=repo_prefix,
                commit_message=f"{run_id}: final 3-seed matched-560 base reports",
            )
            _save()

        # Also create compact reports tar for optional host download -> Drive mirror.
        rep_tar = Path(str(spec.get("remote_reports_tar") or f"/content/{run_id}_reports.tar.gz"))
        with tarfile.open(rep_tar, "w:gz") as tf:
            for fp in sorted(reports_dir.rglob("*")):
                if fp.is_file():
                    tf.add(fp, arcname=f"{run_id}/reports/{fp.relative_to(reports_dir).as_posix()}")
        report["remote_reports_tar"] = str(rep_tar)
        report["remote_reports_tar_bytes"] = rep_tar.stat().st_size
        _save()

        sys.stdout.write(V5_JOB_MARKER + json.dumps(report, sort_keys=True) + "\n")
        sys.stdout.flush()
        return report
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = redact_hf_text(f"{type(exc).__name__}: {exc}")
        report["total_wall_sec"] = round(time.perf_counter() - t0, 2)
        _save()
        with contextlib.suppress(Exception):
            _upload_reports_checkpoint(
                reports_dir,
                logs_dir,
                work_root=work_root,
                repo_id=repo_id,
                repo_type=repo_type,
                path_in_repo=f"{repo_prefix}/failed_diagnostics",
                commit_message=f"{run_id}: failure diagnostics",
            )
        raise


def execute_arm_r_remote(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Train scientific ablation `Arm R` (real), `Arm S` (pure synth), or `Arm H` (full hybrid p4d + real) + WiSE-FT."""
    t0 = time.perf_counter()
    ws = Path(str(spec.get("workspace_dir") or REMOTE_WORKSPACE))
    job_name = str(spec.get("job") or "arm-r").strip().lower()
    if job_name not in ("arm-r", "arm-s", "arm-h"):
        raise ValueError(f"Unsupported SFT arm job={job_name!r}; expected arm-r, arm-s, or arm-h")
    is_arm_s = job_name == "arm-s"
    is_arm_h = job_name == "arm-h"
    arm_label = "H" if is_arm_h else ("S" if is_arm_s else "R")
    hb_tag = job_name
    selection_policy = str(spec.get("select_on") or "synth_val_only").strip()
    if (is_arm_s or is_arm_h) and selection_policy != "synth_val_only":
        raise ValueError(
            f"{job_name} MUST use select_on='synth_val_only' (anti-cherry-picking firewall), got {selection_policy!r}"
        )
    lora_r = spec.get("lora_r", 16)
    lora_alpha = spec.get("lora_alpha", 32)
    lora_dropout = spec.get("lora_dropout", 0.05)
    raw_wr = spec.get("warmup_ratio")
    raw_wd = spec.get("weight_decay")
    learning_rate = spec.get("learning_rate", 2.0e-5)
    _validate_lora_and_optim_hparams(
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        warmup_ratio=raw_wr,
        weight_decay=raw_wd,
        learning_rate=learning_rate,
    )
    warmup_ratio: float | None = float(raw_wr) if raw_wr is not None else None
    weight_decay: float | None = float(raw_wd) if raw_wd is not None else None
    lora_dropout_f = float(lora_dropout)
    learning_rate_f = float(learning_rate)
    init_adapter_uri = str(spec.get("init_adapter_uri") or "").strip()
    init_adapter_eval_only = bool(spec.get("init_adapter_eval_only", False))
    init_adapter_lambda = float(spec.get("init_adapter_lambda", 1.0))
    if init_adapter_eval_only and not init_adapter_uri:
        raise ValueError("init_adapter_eval_only=True requires non-empty init_adapter_uri")
    if not math.isfinite(init_adapter_lambda) or not (0.0 < init_adapter_lambda <= 1.0):
        raise ValueError(f"init_adapter_lambda must be in (0, 1], got {init_adapter_lambda!r}")
    if init_adapter_eval_only and not math.isclose(init_adapter_lambda, 1.0, abs_tol=1.0e-9):
        raise ValueError(
            f"init_adapter_lambda={init_adapter_lambda!r} cannot be combined with init_adapter_eval_only=True "
            "(use lambdas for eval-only WiSE-FT sweep)"
        )
    if spec.get("base_general_axes") is not None:
        _load_base_general_axes_spec(spec["base_general_axes"])

    run_id = str(spec["run_id"])
    default_work = "/content/v5_arm_h" if is_arm_h else ("/content/v5_arm_s" if is_arm_s else "/content/v5_arm_r")
    work_root = Path(str(spec.get("work_root") or default_work)) / run_id
    data_root = work_root / "data"
    reports_dir = work_root / "reports"
    logs_dir = work_root / "logs"
    ckpt_root = work_root / "checkpoints"
    for d in (work_root, data_root, reports_dir, logs_dir, ckpt_root):
        d.mkdir(parents=True, exist_ok=True)

    child_env = _init_child_env(spec, ws)
    raw_repo = str(spec.get("artifact_repo_id") or "").strip()
    repo_id = validate_private_repo_id(raw_repo) if raw_repo else ""
    repo_type = str(spec.get("artifact_repo_type") or DEFAULT_ARTIFACT_REPO_TYPE)
    repo_prefix = str(spec.get("path_in_repo") or f"runs/{run_id}").strip("/")
    expected_soft = int(spec.get("expected_soft_tokens", EXPECTED_SOFT_TOKENS))
    seed = int(spec.get("seed", 42))
    lambdas = _order_lambdas_low_disk(spec.get("lambdas") or [0.7, 0.85, 1.0])
    eval_profiles = tuple(spec.get("eval_profiles") or ["P1"])

    schema_ver = (
        "trace-v5-arm-h-hybrid-v1"
        if is_arm_h
        else ("trace-v5-arm-s-pilot-v1" if is_arm_s else "trace-v5-arm-r-true2view-v1")
    )
    report: dict[str, Any] = {
        "schema_version": schema_ver,
        "job": job_name,
        "arm": arm_label,
        "run_id": run_id,
        "pinned_model_id": str(spec.get("model_id") or PINNED_MODEL_ID),
        "pinned_revision": str(spec.get("revision") or PINNED_REVISION),
        "expected_soft_tokens": expected_soft,
        "lora_hparams": {
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout_f,
            "lora_target_modules": list(ALLOWED_LORA_TARGET_MODULES),
            "warmup_steps_ratio": warmup_ratio,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "learning_rate": learning_rate_f,
        },
        "init_adapter_uri": init_adapter_uri or None,
        "init_adapter_eval_only": init_adapter_eval_only,
        "init_adapter_lambda": init_adapter_lambda if (init_adapter_uri and not init_adapter_eval_only) else None,
        "warm_started_from_init_adapter": bool(init_adapter_uri and not init_adapter_eval_only),
        "lambdas_ordered": list(lambdas),
        "eval_profiles": list(eval_profiles),
        "artifact_repo_id": repo_id,
        "path_in_repo": repo_prefix,
        "status": "running",
        "stages": {},
        "wise_ft_sweep": {},
    }
    summary_path = reports_dir / "summary.json"

    def _save() -> None:
        summary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    sft_tmpl_dir = work_root / "_gemma4_sft_tmpl"
    init_merged_dir = work_root / "_tmp_init_merged"
    init_merged_full = work_root / "_tmp_init_merged_full"
    merged_dir = work_root / "tmp_merged"
    try:
        gpu_snap = _query_gpu_mem_mb()
        if gpu_snap is None:
            raise RuntimeError(f"nvidia-smi detected no GPU in {hb_tag} session")
        vram_gb = round(gpu_snap[1] / 1024.0, 2)
        free_gb = round(shutil.disk_usage(work_root).free / (1024**3), 2)
        min_disk = float(spec.get("min_disk_gb", DEFAULT_SMOKE_MIN_DISK_GB))
        report["hardware"] = {
            "gpu_total_vram_gb": vram_gb,
            "work_disk_free_gb_start": free_gb,
            "min_disk_gb": min_disk,
        }
        _hb(hb_tag, f"run_id={run_id} vram={vram_gb}GB free_disk={free_gb}GB lambdas={lambdas}")
        if vram_gb < float(spec.get("min_vram_gb", DEFAULT_MIN_VRAM_GB)):
            raise RuntimeError(f"GPU VRAM {vram_gb} GB < min {spec.get('min_vram_gb', DEFAULT_MIN_VRAM_GB)}")
        if free_gb < min_disk:
            raise RuntimeError(f"Free disk {free_gb} GB < min {min_disk} GB")
        _save()

        # 1. Stage shared evaluation inputs (+ sealed-benchmark check on Synth-Val URIs!)
        inputs_cfg = spec["inputs"]
        tless_jsonl = _stage_hf_or_local_or_gdrive_input(
            "tless_val",
            source=str(inputs_cfg.get("tless_val") or DEFAULT_HF_TLESS_URI),
            gdrive_id="",
            dst_dir=data_root / "tless_val",
            logs_dir=logs_dir,
            env=child_env,
            expect_dir=False,
            preferred_names=("tless_real_val.jsonl", "records.jsonl"),
        )
        vqa_ocr_jsonl = _stage_hf_or_local_or_gdrive_input(
            "vqa_ocr",
            source=str(inputs_cfg.get("vqa_ocr") or DEFAULT_HF_VQA_OCR_URI),
            gdrive_id="",
            dst_dir=data_root / "vqa_ocr",
            logs_dir=logs_dir,
            env=child_env,
            expect_dir=False,
            preferred_names=("vqa_ocr.jsonl", "vqa_ocr_manifest.jsonl", "records.jsonl"),
        )
        if not (tless_jsonl and vqa_ocr_jsonl):
            raise FileNotFoundError(f"Required eval inputs (tless_val / vqa_ocr) failed to stage for {job_name}")

        synth_val_jsonl: Path | None = None
        synth_val_cf_jsonl: Path | None = None
        sv_uri = str(
            inputs_cfg.get("synth_val") or (DEFAULT_HF_SYNTH_VAL_P4D_URI if (is_arm_s or is_arm_h) else "")
        ).strip()
        if sv_uri:
            _assert_not_sealed_uri_or_path(sv_uri, role=f"{job_name} synth_val", block_eval_val=False)
            synth_val_jsonl = _stage_hf_or_local_or_gdrive_input(
                "synth_val",
                source=sv_uri,
                gdrive_id="",
                dst_dir=data_root / "synth_val",
                logs_dir=logs_dir,
                env=child_env,
                expect_dir=False,
                preferred_names=("records.jsonl",),
            )
            if synth_val_jsonl is None:
                raise FileNotFoundError(f"Failed staging synth_val: {sv_uri}")
        sv_cf_uri = str(inputs_cfg.get("synth_val_cf") or "").strip()
        if sv_cf_uri:
            _assert_not_sealed_uri_or_path(sv_cf_uri, role=f"{job_name} synth_val_cf", block_eval_val=False)
            synth_val_cf_jsonl = _stage_hf_or_local_or_gdrive_input(
                "synth_val_cf",
                source=sv_cf_uri,
                gdrive_id="",
                dst_dir=data_root / "synth_val_cf",
                logs_dir=logs_dir,
                env=child_env,
                expect_dir=False,
                preferred_names=("records.jsonl",),
            )
            if synth_val_cf_jsonl is None:
                raise FileNotFoundError(f"Failed staging synth_val_cf: {sv_cf_uri}")

        model_560: Path | None = None
        hf_dataset_dir: Path | None = None

        if init_adapter_eval_only:
            _hb(hb_tag, "init-adapter-eval-only: preparing pinned 560-soft-token Gemma 4 26B snapshot...")
            model_560, prep_st = _prepare_model_560_stage(
                spec, ws=ws, reports_dir=reports_dir, logs_dir=logs_dir, child_env=child_env
            )
            report["stages"]["prepare_560"] = prep_st
            _save()
            staged_init = _stage_dir_or_tar_artifact(
                "init_adapter",
                uri=init_adapter_uri,
                dst_dir=work_root / "_staged_init_adapter",
                logs_dir=logs_dir,
                env=child_env,
                required_filename="adapter_model.safetensors",
            )
            final_adapter = ckpt_root / "init_adapter_eval"
            if final_adapter.exists():
                shutil.rmtree(final_adapter)
            shutil.copytree(staged_init, final_adapter)
            _assert_standalone_base_adapter(final_adapter, consumer=f"{job_name} --init-adapter-eval-only")
            init_sha = _file_sha256(final_adapter / "adapter_model.safetensors")
            report["init_adapter_sha256"] = init_sha
            init_cfg = json.loads((final_adapter / "adapter_config.json").read_text(encoding="utf-8"))
            eval_rank = int(init_cfg.get("r") or lora_r)
            report["lora_hparams"]["lora_r"] = eval_rank
            if init_cfg.get("lora_alpha") is not None:
                report["lora_hparams"]["lora_alpha"] = int(init_cfg["lora_alpha"])
            report["stages"]["restore_upstream_adapter_metadata"] = restore_upstream_adapter_metadata(
                final_adapter, model_560
            )
            st_mod = importlib.import_module("safetensors")
            with st_mod.safe_open(
                str(final_adapter / "adapter_model.safetensors"), framework="pt", device="cpu"
            ) as sf:
                saved_keys = list(sf.keys())
            report["stages"]["post_sft_lm_only_guard"] = validate_trainable_parameter_names(saved_keys)
            ac_json = reports_dir / "05_adapter_check.json"
            ac_st = _run_stage_cmd(
                [
                    sys.executable,
                    "gemma_trace/scripts/verify_pilot_artifacts.py",
                    "adapter-check",
                    "--adapter-dir",
                    str(final_adapter),
                    "--base-dir",
                    str(model_560),
                    "--expected-soft-tokens",
                    str(expected_soft),
                    "--expected-rank",
                    str(eval_rank),
                    "--require-trained",
                    "--output-json",
                    str(ac_json),
                ],
                logs_dir / "05_adapter_check.log",
                cwd=str(ws),
                env=child_env,
            )
            ac_st["result"] = json.loads(ac_json.read_text(encoding="utf-8"))
            report["stages"]["adapter_check"] = ac_st
            train_base_dir = model_560
        else:
            replay_uri = str(inputs_cfg.get("replay") or DEFAULT_HF_REPLAY_URI)
            _assert_not_sealed_uri_or_path(replay_uri, role=f"{job_name} replay", block_eval_val=True)
            replay_jsonl = _stage_hf_or_local_or_gdrive_input(
                "replay",
                source=replay_uri,
                gdrive_id="",
                dst_dir=data_root / "replay",
                logs_dir=logs_dir,
                env=child_env,
                expect_dir=False,
                preferred_names=("concise_replay_400.jsonl", "concise_replay.jsonl"),
            )
            if replay_jsonl is None:
                raise FileNotFoundError(f"Failed staging replay input: {replay_uri}")

            if is_arm_s or is_arm_h:
                spatial_uris = [str(u).strip() for u in (inputs_cfg.get("spatial_train_uris") or []) if str(u).strip()]
                if not spatial_uris:
                    raise ValueError(f"{job_name} requires non-empty inputs.spatial_train_uris")
                for su in spatial_uris:
                    _assert_not_sealed_uri_or_path(su, role=f"{job_name} spatial_train", block_eval_val=True)
                _hb(
                    hb_tag,
                    f"stage 1/8: staging {len(spatial_uris)} synth train archive(s), eval splits & replay...",
                )
                spatial_jsonls: list[Path] = []
                for s_idx, s_uri in enumerate(spatial_uris):
                    sp = _stage_hf_or_local_or_gdrive_input(
                        f"spatial_{s_idx}",
                        source=s_uri,
                        gdrive_id="",
                        dst_dir=data_root / f"spatial_{s_idx}",
                        logs_dir=logs_dir,
                        env=child_env,
                        expect_dir=False,
                        preferred_names=("records.jsonl",),
                    )
                    if sp is None:
                        raise FileNotFoundError(f"Failed staging Arm {arm_label} spatial input: {s_uri}")
                    spatial_jsonls.append(sp)

                real_jsonls: list[Path] = []
                if is_arm_h:
                    rv2_uri = str(inputs_cfg.get("real_v2") or "").strip()
                    real_uri_list: list[str] = []
                    if rv2_uri:
                        real_uri_list.append(rv2_uri)
                    for eu in inputs_cfg.get("extra_real_uris") or ():
                        eus = str(eu or "").strip()
                        if eus and eus not in real_uri_list:
                            real_uri_list.append(eus)
                    if not real_uri_list:
                        raise ValueError("arm-h requires at least one real BOP URI (real_v2 or extra_real_uris)")
                    for r_idx, ru in enumerate(real_uri_list):
                        _assert_not_sealed_uri_or_path(ru, role="arm-h real_train", block_eval_val=True)
                        rp = _stage_hf_or_local_or_gdrive_input(
                            f"real_{r_idx}",
                            source=ru,
                            gdrive_id="",
                            dst_dir=data_root / f"real_{r_idx}",
                            logs_dir=logs_dir,
                            env=child_env,
                            expect_dir=False,
                            preferred_names=("records.jsonl",),
                        )
                        if rp is None:
                            raise FileNotFoundError(f"Failed staging Arm H real BOP input: {ru}")
                        real_jsonls.append(rp)

                if synth_val_jsonl is None:
                    raise FileNotFoundError(f"{job_name} requires clean synth_val input")

                _hb(
                    hb_tag,
                    "stage 1b/8: preparing pinned 560-soft-token Gemma 4 26B snapshot (for exact tokenizer.json)...",
                )
                model_560, prep_st = _prepare_model_560_stage(
                    spec, ws=ws, reports_dir=reports_dir, logs_dir=logs_dir, child_env=child_env
                )
                report["stages"]["prepare_560"] = prep_st
                _hb(hb_tag, f"prepare_560 ok ({prep_st['seconds']}s)")

                gc_export_jsonl = data_root / "general_check_150_canonical.jsonl"
                report["stages"]["export_general_check"] = _run_stage_cmd(
                    [
                        sys.executable,
                        "gemma_trace/eval/general_check.py",
                        "--export-jsonl",
                        str(gc_export_jsonl),
                        "--vqa-ocr-jsonl",
                        str(vqa_ocr_jsonl),
                    ],
                    logs_dir / "00a_export_general_check.log",
                    cwd=str(ws),
                    env=child_env,
                )

                tok_json = model_560 / "tokenizer.json"
                eval_dedup_list: list[Path] = [tless_jsonl, vqa_ocr_jsonl, gc_export_jsonl]
                if synth_val_cf_jsonl is not None:
                    eval_dedup_list.append(synth_val_cf_jsonl)
                sv_list: list[Path] = [synth_val_jsonl]
                if synth_val_cf_jsonl is not None:
                    sv_list.append(synth_val_cf_jsonl)

                if is_arm_h and not bool(spec.get("strict_v5_slot_quotas", False)):
                    arm_h_pack = work_root / "arm_h_pack"
                    asm_t0 = time.perf_counter()
                    _hb(
                        hb_tag,
                        f"stage 2/8: streaming hybrid Arm H dataset (allow_nl_modes={bool(spec.get('allow_nl_modes', True))}, "
                        f"train_size={int(spec.get('train_size', 0))}, replay_repeat={int(spec.get('replay_repeat', 1))})...",
                    )
                    ds_manifest = build_arm_h_hybrid_dataset(
                        spatial_jsonls=spatial_jsonls,
                        real_jsonls=real_jsonls,
                        replay_jsonl=replay_jsonl,
                        output_dir=arm_h_pack,
                        eval_dedup_jsonls=[synth_val_jsonl, *eval_dedup_list],
                        tokenizer_json=tok_json if tok_json.is_file() else None,
                        allow_nl_modes=bool(spec.get("allow_nl_modes", True)),
                        train_size=int(spec.get("train_size", 0)),
                        replay_ratio=float(spec.get("replay_ratio", 0.20)),
                        replay_repeat=int(spec.get("replay_repeat", 1)),
                        max_length=int(spec.get("max_length", 3072)),
                        soft_tokens_per_image=expected_soft,
                        seed=seed,
                    )
                    shutil.copy2(arm_h_pack / "arm_h_manifest.json", reports_dir / "00_arm_h_manifest.json")
                    report["stages"]["assemble_arm_h_dataset"] = {
                        "returncode": 0,
                        "seconds": round(time.perf_counter() - asm_t0, 2),
                        "manifest": ds_manifest,
                    }
                    hf_dataset_dir = Path(ds_manifest["hf_dataset_dir"])
                    train_rec_jsonl = Path(ds_manifest["train_records_jsonl"])
                    sc = ds_manifest.get("split_counts") or {}
                    _hb(
                        hb_tag,
                        f"assembled total={sc.get('train_total')} (synth={sc.get('train_synthetic')}, "
                        f"real={sc.get('train_real')}, replay={sc.get('train_replay')}, "
                        f"png_pt={ds_manifest.get('image_encoding_stats', {}).get('png_passthrough')})",
                    )
                else:
                    train_size = int(spec.get("train_size", 2000) or 2000)
                    replay_ratio = float(spec.get("replay_ratio", 0.20))
                    raw_asm_ph = spec.get("assemble_phash_max_hamming")
                    assemble_phash = _validate_assemble_phash_max_hamming(
                        DEFAULT_PHASH_MAX_HAMMING if raw_asm_ph is None else raw_asm_ph
                    )
                    pack_dir = work_root / f"arm_{arm_label.lower()}_pack"
                    man_json = reports_dir / f"00_arm_{arm_label.lower()}_manifest.json"
                    asm_cmd = [sys.executable, "gemma_trace/train/assemble_v45_dataset.py"]
                    for sp in spatial_jsonls:
                        asm_cmd.extend(["--spatial-jsonl", str(sp)])
                    if is_arm_h:
                        asm_cmd.extend(["--arm", "H"])
                        for rp in real_jsonls:
                            asm_cmd.extend(["--real-anchor-jsonl", str(rp)])
                    elif bool(spec.get("strict_v5_slot_quotas", False)):
                        asm_cmd.extend(["--arm", "S"])
                    if bool(spec.get("allow_nl_modes", is_arm_h)):
                        asm_cmd.append("--allow-nl-modes")
                    if tok_json.is_file():
                        asm_cmd.extend(["--tokenizer-json", str(tok_json)])
                    asm_cmd.extend(["--synth-val-jsonl", str(synth_val_jsonl), "--replay-jsonl", str(replay_jsonl)])
                    for ed in eval_dedup_list:
                        asm_cmd.extend(["--eval-dedup-jsonl", str(ed)])
                    asm_cmd.extend(
                        [
                            "--train-size",
                            str(train_size),
                            "--replay-ratio",
                            str(replay_ratio),
                            "--t1-ratio",
                            str(float(spec.get("t1_ratio", 0.40))),
                            "--t2-ratio",
                            str(float(spec.get("t2_ratio", 0.25))),
                            "--t3-ratio",
                            str(float(spec.get("t3_ratio", 0.35))),
                            "--phash-max-hamming",
                            str(assemble_phash),
                            "--max-length",
                            str(int(spec.get("max_length", 3072))),
                            "--soft-tokens-per-image",
                            str(expected_soft),
                            "--seed",
                            str(seed),
                            "--output-dir",
                            str(pack_dir),
                            "--output-json",
                            str(man_json),
                        ]
                    )
                    _hb(
                        hb_tag,
                        f"stage 2/8: assembling Arm {arm_label} dataset (train_size={train_size}, atomic CF bundles)...",
                    )
                    asm_st = _run_stage_cmd(
                        asm_cmd, logs_dir / f"00_assemble_arm_{arm_label.lower()}.log", cwd=str(ws), env=child_env
                    )
                    ds_manifest = json.loads(man_json.read_text(encoding="utf-8"))
                    asm_st["manifest"] = ds_manifest
                    report["stages"][f"assemble_arm_{arm_label.lower()}_dataset"] = asm_st
                    hf_dataset_dir = Path(ds_manifest["hf_dataset_dir"])
                    train_rec_jsonl = Path(ds_manifest["train_records_jsonl"])
                    sc = ds_manifest.get("split_counts") or {}
                    _hb(
                        hb_tag,
                        f"assembled total={sc.get('train_total')} (spatial={sc.get('train_spatial')}, "
                        f"replay={sc.get('train_replay')}, dev={sc.get('synth_dev_300_total')})",
                    )

                vs_stage = _run_verify_splits_stage(
                    ws=ws,
                    train_paths=[train_rec_jsonl],
                    synth_val_paths=sv_list,
                    tless_jsonl=tless_jsonl,
                    gc_export_jsonl=gc_export_jsonl,
                    reports_dir=reports_dir,
                    logs_dir=logs_dir,
                    child_env=child_env,
                    label=f"Arm {arm_label}",
                    allow_spatial_vs_gc_4grams=bool(spec.get("allow_nl_modes", is_arm_h)),
                    require_no_unknown_train_domain=bool(is_arm_h and not spec.get("strict_v5_slot_quotas", False)),
                )
                report["stages"]["verify_splits"] = vs_stage
                vs_rep = vs_stage["report"]
                if not (is_arm_h and not bool(spec.get("strict_v5_slot_quotas", False))):
                    raw_asm_ph_chk = spec.get("assemble_phash_max_hamming")
                    eff_asm_ph = _validate_assemble_phash_max_hamming(
                        DEFAULT_PHASH_MAX_HAMMING if raw_asm_ph_chk is None else raw_asm_ph_chk
                    )
                    if eff_asm_ph < 0 and (
                        vs_rep.get("passed") is not True
                        or vs_rep.get("hard_violations") != 0
                        or vs_rep.get("synth_secondary_check") is not True
                    ):
                        raise AssertionError(
                            f"Arm {arm_label} with assemble_phash_max_hamming={eff_asm_ph} requires fail-closed "
                            f"verify_splits.py pass with hard_violations=0 and synth_secondary_check=True; "
                            f"got passed={vs_rep.get('passed')!r}, hard={vs_rep.get('hard_violations')!r}, "
                            f"synth_secondary_check={vs_rep.get('synth_secondary_check')!r}"
                        )
                _hb(
                    hb_tag,
                    f"verify_splits PASS (hard=0, diag_4grams={vs_rep['diagnostic_spatial_text_4gram_count']}, "
                    f"diag_synth_lowfreq={vs_rep['diagnostic_synth_studio_lowfreq_count']})",
                )
            else:
                _hb(
                    hb_tag,
                    "stage 1/8: staging hb_lm_train_v2_true2view, concise_replay_400, tless_real_val, vqa_ocr_30...",
                )
                real_v2_jsonl = _stage_hf_or_local_or_gdrive_input(
                    "real_v2",
                    source=str(inputs_cfg.get("real_v2") or DEFAULT_HF_HB_LM_V2_URI),
                    gdrive_id="",
                    dst_dir=data_root / "real_v2",
                    logs_dir=logs_dir,
                    env=child_env,
                    expect_dir=False,
                    preferred_names=("records.jsonl",),
                )
                if real_v2_jsonl is None:
                    raise FileNotFoundError("One or more required Arm R inputs failed to stage")

                extra_real_jsonls: list[Path] = []
                for e_idx, e_uri in enumerate(inputs_cfg.get("extra_real_uris") or []):
                    eu = str(e_uri or "").strip()
                    if not eu:
                        continue
                    ep = _stage_hf_or_local_or_gdrive_input(
                        f"real_extra_{e_idx}",
                        source=eu,
                        gdrive_id="",
                        dst_dir=data_root / f"real_extra_{e_idx}",
                        logs_dir=logs_dir,
                        env=child_env,
                        expect_dir=False,
                        preferred_names=("records.jsonl",),
                    )
                    if ep is None:
                        raise FileNotFoundError(f"Failed staging extra real input: {eu}")
                    extra_real_jsonls.append(ep)

                _hb(hb_tag, "stage 2/8: building Arm R HF DatasetDict (50/50 P0/P1 atomic flip pairs)...")
                ds_manifest = build_arm_r_dataset(
                    real_v2_jsonl=real_v2_jsonl,
                    replay_jsonl=replay_jsonl,
                    extra_real_jsonls=extra_real_jsonls,
                    output_dir=work_root / "arm_r_pack",
                    seed=seed,
                )
                report["stages"]["build_arm_r_dataset"] = ds_manifest
                hf_dataset_dir = Path(ds_manifest["hf_dataset_dir"])
                shutil.copy2(work_root / "arm_r_pack" / "arm_r_manifest.json", reports_dir / "00_arm_r_manifest.json")
                _hb(
                    hb_tag,
                    f"packed total={ds_manifest['train_total']} (real={ds_manifest['real_rows']}, "
                    f"replay={ds_manifest['replay_rows']}) hist={ds_manifest['train_rows_by_num_images']} "
                    f"pairs={ds_manifest['distinct_pair_group_ids']} splits=0",
                )
            _save()

            # 3. Prepare pinned 560-token Gemma 4 26B snapshot (Arm S/H already prepared pre-assembly)
            if model_560 is None:
                _hb(hb_tag, "stage 3/8: preparing pinned 560-soft-token Gemma 4 26B snapshot...")
                model_560, prep_st = _prepare_model_560_stage(
                    spec, ws=ws, reports_dir=reports_dir, logs_dir=logs_dir, child_env=child_env
                )
                report["stages"]["prepare_560"] = prep_st
                _hb(hb_tag, f"prepare_560 ok ({prep_st['seconds']}s)")
                _save()

            # 3b. Optional warm-start merge from saved private-HF LoRA adapter (WiSE-FT still anchored to model_560!)
            train_base_dir = model_560
            adapter_lineage_payload: dict[str, Any] = {
                "schema_version": "trace-v5-adapter-lineage-v1",
                "standalone_on_pinned_base": True,
                "requires_base_type": "pinned_base_560",
                "source_run_id": run_id,
                "source_job": job_name,
                "pinned_model_id": report["pinned_model_id"],
                "pinned_revision": report["pinned_revision"],
                "expected_soft_tokens": expected_soft,
            }
            if init_adapter_uri:
                _hb(
                    hb_tag,
                    f"stage 3b/8: staging & merging warm-start --init-adapter-uri (lambda={init_adapter_lambda})...",
                )
                staged_init = _stage_dir_or_tar_artifact(
                    "init_adapter",
                    uri=init_adapter_uri,
                    dst_dir=work_root / "_staged_init_adapter",
                    logs_dir=logs_dir,
                    env=child_env,
                    required_filename="adapter_model.safetensors",
                )
                init_copy = work_root / "_init_adapter_work"
                if init_copy.exists():
                    shutil.rmtree(init_copy)
                shutil.copytree(staged_init, init_copy)
                _assert_standalone_base_adapter(init_copy, consumer=f"{job_name} --init-adapter-uri")
                report["init_adapter_sha256"] = _file_sha256(init_copy / "adapter_model.safetensors")
                st_mod = importlib.import_module("safetensors")
                with st_mod.safe_open(
                    str(init_copy / "adapter_model.safetensors"), framework="pt", device="cpu"
                ) as sf:
                    report["stages"]["init_adapter_lm_only_guard"] = validate_trainable_parameter_names(
                        list(sf.keys())
                    )
                report["stages"]["init_adapter_restore_meta"] = restore_upstream_adapter_metadata(init_copy, model_560)
                init_cfg = json.loads((init_copy / "adapter_config.json").read_text(encoding="utf-8"))
                init_ac_json = reports_dir / "01b_init_adapter_check.json"
                _run_stage_cmd(
                    [
                        sys.executable,
                        "gemma_trace/scripts/verify_pilot_artifacts.py",
                        "adapter-check",
                        "--adapter-dir",
                        str(init_copy),
                        "--base-dir",
                        str(model_560),
                        "--expected-soft-tokens",
                        str(expected_soft),
                        "--expected-rank",
                        str(int(init_cfg.get("r") or lora_r)),
                        "--require-trained",
                        "--output-json",
                        str(init_ac_json),
                    ],
                    logs_dir / "01b_init_adapter_check.log",
                    cwd=str(ws),
                    env=child_env,
                )
                m_st, vh_st, _isha, dedup_st = _merge_adapter_with_vision_check(
                    ws=ws,
                    adapter_dir=init_copy,
                    base_dir=model_560,
                    vision_ref_dir=model_560,
                    output_dir=init_merged_full,
                    reports_dir=reports_dir,
                    logs_dir=logs_dir,
                    child_env=child_env,
                    tag="01c_init",
                )
                report["stages"]["init_adapter_merge"] = {"merge": m_st, "vision_hash": vh_st, "dedup": dedup_st}
                if math.isclose(init_adapter_lambda, 1.0, abs_tol=1.0e-9):
                    train_base_dir = init_merged_full
                else:
                    if init_merged_dir.exists():
                        shutil.rmtree(init_merged_dir)
                    iw_json = reports_dir / "01d_init_wise_ft.json"
                    report["stages"]["init_adapter_wise_ft"] = _run_stage_cmd(
                        [
                            sys.executable,
                            "gemma_trace/train/wise_ft_merge.py",
                            "--base-dir",
                            str(model_560),
                            "--merged-dir",
                            str(init_merged_full),
                            "--output-dir",
                            str(init_merged_dir),
                            "--lambda",
                            str(init_adapter_lambda),
                            "--output-json",
                            str(iw_json),
                        ],
                        logs_dir / "01d_init_wise_ft.log",
                        cwd=str(ws),
                        env=child_env,
                    )
                    shutil.rmtree(init_merged_full, ignore_errors=True)
                    _deduplicate_merged_shards(model_560, init_merged_dir)
                    train_base_dir = init_merged_dir
                shutil.rmtree(init_copy, ignore_errors=True)
                adapter_lineage_payload = {
                    "schema_version": "trace-v5-adapter-lineage-v1",
                    "standalone_on_pinned_base": False,
                    "requires_base_type": "merged_init_adapter",
                    "source_run_id": run_id,
                    "source_job": job_name,
                    "warm_started_from_init_adapter": True,
                    "init_adapter_uri": init_adapter_uri,
                    "init_adapter_sha256": report["init_adapter_sha256"],
                    "init_adapter_lambda": init_adapter_lambda,
                    "wise_ft_anchor": "pinned_base_560",
                    "wise_ft_compounding_formula": (
                        "W_lambda = W_0 + (lambda * init_adapter_lambda) * Delta_init + lambda * Delta_cont"
                    ),
                    "note": (
                        "NOT standalone on pinned base model_560: this LoRA adapter is the continuation delta "
                        "relative to W_init = W_0 + init_adapter_lambda * Delta_init. WiSE-FT sweep anchored at "
                        "model_560 scales the init component by (lambda * init_adapter_lambda)."
                    ),
                    "pinned_model_id": report["pinned_model_id"],
                    "pinned_revision": report["pinned_revision"],
                    "expected_soft_tokens": expected_soft,
                }
                _write_json_atomic(reports_dir / "stage_lineage.json", adapter_lineage_payload)
                _save()

            # 4. Write resolved SFT YAML + fail-closed placeholder-split guard + run 0/1/2 preflight
            base_cfg_path = ws / str(spec.get("sft_config_relpath") or SFT_CONFIG_RELPATH)
            if not base_cfg_path.is_file():
                raise FileNotFoundError(f"Base SFT config not found: {base_cfg_path}")
            base_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
            sft_out = ckpt_root / "sft_adapter"
            sft_model_dir, sft_marker_override, sft_tmpl_info = resolve_sft_model_and_template(
                train_base_dir, sft_tmpl_dir, model_id=str(spec.get("model_id") or PINNED_MODEL_ID)
            )
            if sft_tmpl_info is not None:
                report["stages"]["prepare_gemma4_sft_template"] = sft_tmpl_info
                _hb(
                    hb_tag,
                    f"using inference-aligned Gemma 4 SFT template ({sft_marker_override!r}) -> {sft_model_dir}",
                )
            assert hf_dataset_dir is not None
            cfg = _build_resolved_sft_config(
                base_cfg,
                spec=spec,
                model_dir=sft_model_dir,
                marker_override=sft_marker_override,
                dataset_dir=hf_dataset_dir,
                output_dir=sft_out,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout_f,
                learning_rate=learning_rate_f,
                warmup_ratio=warmup_ratio,
                weight_decay=weight_decay,
                seed=seed,
            )
            resolved_cfg = reports_dir / f"02_resolved_arm_{arm_label.lower()}_sft.yaml"
            resolved_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

            _hb(hb_tag, "stage 4/8: running Halo 1.3.0 preflight (560/1120 + LM-only LoRA + 0/1/2 collation)...")
            preflight_json = reports_dir / "03_container_preflight.json"
            pf_st = _run_stage_cmd(
                [
                    sys.executable,
                    "-c",
                    _build_multimodal_012_preflight_snippet(),
                    str(sft_model_dir),
                    str(hf_dataset_dir),
                    str(resolved_cfg),
                    str(preflight_json),
                    str(train_base_dir),
                ],
                logs_dir / "03_preflight.log",
                cwd=str(ws),
                env=child_env,
            )
            pf_st["result"] = json.loads(preflight_json.read_text(encoding="utf-8"))
            report["stages"]["preflight"] = pf_st
            _hb(hb_tag, f"preflight passed ({pf_st['seconds']}s)")
            _save()

            # 5. Train LoRA SFT
            _hb(
                hb_tag,
                f"stage 5/8: training Arm {arm_label} LoRA SFT (epochs={cfg['num_train_epochs']}, "
                f"bs={cfg['per_device_train_batch_size']}x{cfg['gradient_accumulation_steps']}, "
                f"lr={learning_rate_f}, r={lora_r}, alpha={lora_alpha})...",
            )
            sft_log = logs_dir / "04_sft_train.log"
            ckpt_uploader = _PeriodicAdapterUploader(
                sft_out=sft_out,
                work_root=work_root,
                model_560=train_base_dir,
                repo_id=repo_id,
                repo_type=repo_type,
                repo_prefix=repo_prefix,
                run_id=run_id,
                hb_tag=f"{hb_tag}-ckpt",
                lineage_payload=adapter_lineage_payload,
                poll_sec=float(spec.get("periodic_upload_poll_sec", 20.0)),
            )
            ckpt_uploader.start()
            try:
                sft_st = _run_stage_cmd(_resolve_sft_cmd(ws, resolved_cfg), sft_log, cwd=str(ws), env=child_env)
            finally:
                report["periodic_ckpt_uploads"] = ckpt_uploader.stop()
            report["stages"]["sft_train"] = sft_st
            if (sft_out / "adapter_model.safetensors").exists():
                final_adapter = sft_out
            else:
                ckpts = sorted(sft_out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
                if not ckpts:
                    raise FileNotFoundError(f"No adapter_model.safetensors found in {sft_out}")
                final_adapter = ckpts[-1]
            _preserve_latest_trainer_state(sft_out, final_adapter)
            for ck in sorted(sft_out.glob("checkpoint-*")):
                if ck.resolve() != final_adapter.resolve() and ck.is_dir():
                    shutil.rmtree(ck)
            report["stages"]["restore_upstream_adapter_metadata"] = restore_upstream_adapter_metadata(
                final_adapter, train_base_dir
            )
            _write_json_atomic(final_adapter / ADAPTER_LINEAGE_FILENAME, adapter_lineage_payload)
            if sft_tmpl_info is not None:
                _remove_dir_without_following_symlinks(sft_tmpl_dir)
            report["sft_loss_summary"] = _extract_sft_loss_summary(final_adapter, sft_log)
            _hb(
                hb_tag,
                f"SFT done ({sft_st['seconds']}s, peak_vram_mb={sft_st.get('peak_vram_mb')}, "
                f"loss={report['sft_loss_summary'].get('first_loss')}->{report['sft_loss_summary'].get('last_loss')})",
            )

            # 6. Post-SFT LM-only guard + adapter-check + EARLY PRIVATE HF ADAPTER BACKUP
            _hb(hb_tag, "stage 6/8: adapter-check + early private HF adapter backup...")
            st_mod = importlib.import_module("safetensors")
            with st_mod.safe_open(
                str(final_adapter / "adapter_model.safetensors"), framework="pt", device="cpu"
            ) as sf:
                saved_keys = list(sf.keys())
            report["stages"]["post_sft_lm_only_guard"] = validate_trainable_parameter_names(saved_keys)
            ac_json = reports_dir / "05_adapter_check.json"
            ac_st = _run_stage_cmd(
                [
                    sys.executable,
                    "gemma_trace/scripts/verify_pilot_artifacts.py",
                    "adapter-check",
                    "--adapter-dir",
                    str(final_adapter),
                    "--base-dir",
                    str(train_base_dir),
                    "--expected-soft-tokens",
                    str(expected_soft),
                    "--expected-rank",
                    str(lora_r),
                    "--require-trained",
                    "--output-json",
                    str(ac_json),
                ],
                logs_dir / "05_adapter_check.log",
                cwd=str(ws),
                env=child_env,
            )
            ac_st["result"] = json.loads(ac_json.read_text(encoding="utf-8"))
            report["stages"]["adapter_check"] = ac_st
            _save()

            if repo_id:
                early_stage = _stage_compact_upload_dir(
                    work_root / "_early_adapter_stage",
                    final_adapter=final_adapter,
                    reports_dir=reports_dir,
                    logs_dir=logs_dir,
                )
                try:
                    report["stages"]["early_adapter_hf_upload"] = upload_artifacts_to_private_hf_repo(
                        early_stage,
                        repo_id=repo_id,
                        path_in_repo=repo_prefix,
                        repo_type=repo_type,
                        commit_message=f"{run_id}: early backup of trained Arm {arm_label} LoRA adapter",
                    )
                finally:
                    shutil.rmtree(early_stage, ignore_errors=True)
                _hb(hb_tag, f"early adapter uploaded to private HF {repo_id}/{repo_prefix}")

            # Reclaim full training dataset & pack directories before merge & WiSE-FT sweep
            shutil.rmtree(hf_dataset_dir, ignore_errors=True)
            for pk_name in ("arm_r_pack", "arm_s_pack", "arm_h_pack"):
                shutil.rmtree(work_root / pk_name, ignore_errors=True)
            shutil.rmtree(data_root / "real_v2", ignore_errors=True)
            shutil.rmtree(data_root / "replay", ignore_errors=True)
            for pattern in ("real_extra_*", "real_*", "spatial_*"):
                for d_item in data_root.glob(pattern):
                    shutil.rmtree(d_item, ignore_errors=True)

        # 7. Streaming PEFT merge + vision-hash vs original pinned base model_560 + shard symlink dedup
        assert model_560 is not None
        _hb(
            hb_tag,
            f"stage 7/8: streaming PEFT merge (free_disk={round(shutil.disk_usage(work_root).free / (1024**3), 2)}GB)...",
        )
        merge_st, vh_st, merged_sha, dedup_st = _merge_adapter_with_vision_check(
            ws=ws,
            adapter_dir=final_adapter,
            base_dir=train_base_dir,
            vision_ref_dir=model_560,
            output_dir=merged_dir,
            reports_dir=reports_dir,
            logs_dir=logs_dir,
            child_env=child_env,
            tag="06",
        )
        vh_merged_obj = vh_st["result"]
        vh_base_obj = {
            "base_manifest_sha256": str(vh_merged_obj.get("base_manifest_sha256") or ""),
            "vision_frozen_verified": vh_merged_obj.get("vision_frozen_verified"),
            "matched": vh_merged_obj.get("matched"),
        }
        report["stages"]["streaming_merge"] = merge_st
        report["stages"]["vision_hash_merged"] = vh_st
        report["stages"]["deduplicate_merged_shards"] = dedup_st
        if train_base_dir != model_560:
            _assert_no_symlinks_under(merged_dir, train_base_dir, label="merged_dir")
            shutil.rmtree(train_base_dir, ignore_errors=True)
        _save()

        # 8. Low-disk sequential WiSE-FT sweep (anchored to pinned base model_560!)
        _run_wise_ft_sweep_and_select(
            spec=spec,
            report=report,
            save_fn=_save,
            ws=ws,
            work_root=work_root,
            reports_dir=reports_dir,
            logs_dir=logs_dir,
            child_env=child_env,
            anchor_dir=model_560,
            vision_ref_dir=model_560,
            merged_dir=merged_dir,
            merged_sha=merged_sha,
            vh_base_obj=vh_base_obj,
            tless_jsonl=tless_jsonl,
            vqa_ocr_jsonl=vqa_ocr_jsonl,
            synth_val_jsonl=synth_val_jsonl,
            synth_val_cf_jsonl=synth_val_cf_jsonl,
            lambdas=lambdas,
            eval_profiles=eval_profiles,
            expected_soft=expected_soft,
            seed=seed,
            arm_label=arm_label,
            hb_tag=hb_tag,
            repo_id=repo_id,
            repo_type=repo_type,
            repo_prefix=repo_prefix,
            run_id=run_id,
            require_all_seeds_general=is_arm_h,
        )

        if merged_dir.exists():
            shutil.rmtree(merged_dir)

        guardrail_miss = (
            bool(spec.get("fail_on_guardrail_miss", False))
            and report.get("guardrail_status") == "unqualified_fallback"
        )
        report["status"] = "failed_guardrails" if guardrail_miss else "passed"
        report["total_wall_sec"] = round(time.perf_counter() - t0, 2)
        report["work_disk_free_gb_end"] = round(shutil.disk_usage(work_root).free / (1024**3), 2)
        _save()

        if repo_id:
            _hb(hb_tag, f"uploading final adapter + reports to private HF {repo_id}/{repo_prefix}...")
            final_stage = _stage_compact_upload_dir(
                work_root / "_final_upload_stage",
                final_adapter=final_adapter,
                reports_dir=reports_dir,
                logs_dir=logs_dir,
            )
            try:
                report["stages"]["private_hf_upload"] = upload_artifacts_to_private_hf_repo(
                    final_stage,
                    repo_id=repo_id,
                    path_in_repo=repo_prefix,
                    repo_type=repo_type,
                    commit_message=f"{run_id}: final Arm {arm_label} LoRA adapter + WiSE-FT sweep reports",
                )
            finally:
                shutil.rmtree(final_stage, ignore_errors=True)
            _save()

        if guardrail_miss:
            raise RuntimeError(
                f"{run_id}: --fail-on-guardrail-miss triggered (artifacts uploaded): "
                f"{'; '.join(report.get('guardrail_warnings') or ['no lambda met guardrails'])}"
            )

        sys.stdout.write(V5_JOB_MARKER + json.dumps(report, sort_keys=True) + "\n")
        sys.stdout.flush()
        return report
    except Exception as exc:
        if report.get("status") != "failed_guardrails":
            report["status"] = "failed"
        report["error"] = redact_hf_text(f"{type(exc).__name__}: {exc}")
        report["total_wall_sec"] = round(time.perf_counter() - t0, 2)
        _save()
        with contextlib.suppress(Exception):
            _upload_reports_checkpoint(
                reports_dir,
                logs_dir,
                work_root=work_root,
                repo_id=repo_id,
                repo_type=repo_type,
                path_in_repo=f"{repo_prefix}/failed_diagnostics",
                commit_message=f"{run_id}: failure diagnostics",
            )
        raise
    finally:
        with contextlib.suppress(Exception):
            _remove_dir_without_following_symlinks(sft_tmpl_dir)
        for td in (init_merged_dir, init_merged_full, merged_dir):
            if td.exists():
                shutil.rmtree(td, ignore_errors=True)


def execute_smpo_stage2_remote(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Run controlled Stage-2 Halo 1.3.0 native counterfactual `VLM-SMPO` ablation + `(B2)` + `WiSE-FT` sweep."""
    t0 = time.perf_counter()
    ws = Path(str(spec.get("workspace_dir") or REMOTE_WORKSPACE))
    hb_tag = "smpo-stage2"
    arm_label = "SMPO"
    selection_policy = str(spec.get("select_on") or "synth_val_only").strip()
    if selection_policy != "synth_val_only":
        raise ValueError(
            f"smpo-stage2 MUST use select_on='synth_val_only' (anti-cherry-picking firewall), got {selection_policy!r}"
        )
    chosen_sft_ratio = spec.get("chosen_sft_ratio", MANDATORY_SMPO_CHOSEN_SFT_RATIO)
    if (
        isinstance(chosen_sft_ratio, bool)
        or not isinstance(chosen_sft_ratio, (int, float))
        or not math.isclose(float(chosen_sft_ratio), MANDATORY_SMPO_CHOSEN_SFT_RATIO, abs_tol=1.0e-12)
    ):
        raise ValueError(f"smpo-stage2 hard-requires chosen_sft_ratio == 1.0, got {chosen_sft_ratio!r}")
    stage1_model_uri = str(spec.get("stage1_model_uri") or "").strip()
    stage1_adapter_uri = str(spec.get("stage1_adapter_uri") or "").strip()
    stage1_init_adapter_uri = str(spec.get("stage1_init_adapter_uri") or "").strip()
    raw_stage1_init_lambda = spec.get("stage1_init_lambda")
    stage1_init_lambda = 1.0 if raw_stage1_init_lambda is None else float(raw_stage1_init_lambda)
    stage1_anchor = str(spec.get("stage1_anchor") or "base").strip().lower()
    if bool(stage1_model_uri) == bool(stage1_adapter_uri):
        raise ValueError("smpo-stage2 requires EXACTLY ONE of stage1_model_uri or stage1_adapter_uri")
    if stage1_init_adapter_uri and not stage1_adapter_uri:
        raise ValueError("stage1_init_adapter_uri requires stage1_adapter_uri (cannot combine with stage1_model_uri)")
    if not math.isfinite(stage1_init_lambda) or not (0.0 < stage1_init_lambda <= 1.0):
        raise ValueError(f"stage1_init_lambda must be in (0, 1], got {stage1_init_lambda!r}")
    if stage1_anchor not in ("base", "init"):
        raise ValueError(f"stage1_anchor must be 'base' or 'init', got {stage1_anchor!r}")
    raw_stage1_lambda = spec.get("stage1_lambda")
    stage1_lambda = 0.85 if raw_stage1_lambda is None else float(raw_stage1_lambda)
    if not math.isfinite(stage1_lambda) or not (0.0 < stage1_lambda <= 1.0):
        raise ValueError(f"stage1_lambda must be in (0, 1], got {stage1_lambda!r}")

    lora_r = spec.get("lora_r", 16)
    lora_alpha = spec.get("lora_alpha", 32)
    lora_dropout = spec.get("lora_dropout", 0.05)
    raw_wr = spec.get("warmup_ratio")
    raw_wd = spec.get("weight_decay")
    learning_rate = spec.get("learning_rate", 5.0e-6)
    _validate_lora_and_optim_hparams(
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        warmup_ratio=raw_wr,
        weight_decay=raw_wd,
        learning_rate=learning_rate,
    )
    warmup_ratio: float | None = float(raw_wr) if raw_wr is not None else None
    weight_decay: float | None = float(raw_wd) if raw_wd is not None else None
    lora_dropout_f = float(lora_dropout)
    learning_rate_f = float(learning_rate)
    if spec.get("base_general_axes") is not None:
        _load_base_general_axes_spec(spec["base_general_axes"])

    run_id = str(spec["run_id"])
    work_root = Path(str(spec.get("work_root") or "/content/v5_smpo_stage2")) / run_id
    data_root = work_root / "data"
    reports_dir = work_root / "reports"
    logs_dir = work_root / "logs"
    ckpt_root = work_root / "checkpoints"
    for d in (work_root, data_root, reports_dir, logs_dir, ckpt_root):
        d.mkdir(parents=True, exist_ok=True)

    child_env = _init_child_env(spec, ws)
    raw_repo = str(spec.get("artifact_repo_id") or "").strip()
    repo_id = validate_private_repo_id(raw_repo) if raw_repo else ""
    repo_type = str(spec.get("artifact_repo_type") or DEFAULT_ARTIFACT_REPO_TYPE)
    repo_prefix = str(spec.get("path_in_repo") or f"runs/{run_id}").strip("/")
    expected_soft = int(spec.get("expected_soft_tokens", EXPECTED_SOFT_TOKENS))
    seed = int(spec.get("seed", 42))
    lambdas = _order_lambdas_low_disk(spec.get("lambdas") or [0.5, 0.75, 1.0])
    eval_profiles = tuple(spec.get("eval_profiles") or ["P1"])

    report: dict[str, Any] = {
        "schema_version": "trace-v5-smpo-stage2-v1",
        "job": "smpo-stage2",
        "arm": arm_label,
        "run_id": run_id,
        "pinned_model_id": str(spec.get("model_id") or PINNED_MODEL_ID),
        "pinned_revision": str(spec.get("revision") or PINNED_REVISION),
        "expected_soft_tokens": expected_soft,
        "stage1_model_uri": stage1_model_uri or None,
        "stage1_adapter_uri": stage1_adapter_uri or None,
        "stage1_init_adapter_uri": stage1_init_adapter_uri or None,
        "stage1_init_lambda": stage1_init_lambda if stage1_init_adapter_uri else None,
        "stage1_anchor": stage1_anchor if stage1_init_adapter_uri else None,
        "stage1_lambda": stage1_lambda if stage1_adapter_uri else None,
        "chosen_sft_ratio": MANDATORY_SMPO_CHOSEN_SFT_RATIO,
        "lambdas_ordered": list(lambdas),
        "eval_profiles": list(eval_profiles),
        "artifact_repo_id": repo_id,
        "path_in_repo": repo_prefix,
        "status": "running",
        "stages": {},
        "wise_ft_sweep": {},
    }
    summary_path = reports_dir / "summary.json"

    def _save() -> None:
        summary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    smpo_tmpl_dir = work_root / "_gemma4_smpo_tmpl"
    stage1_full_dir = work_root / "_tmp_stage1_merged_full"
    stage1_owned_dir = work_root / "_tmp_stage1_model"
    merged_dir = work_root / "tmp_merged"
    created_stage1_dir = False
    try:
        gpu_snap = _query_gpu_mem_mb()
        if gpu_snap is None:
            raise RuntimeError("nvidia-smi detected no GPU in smpo-stage2 session")
        vram_gb = round(gpu_snap[1] / 1024.0, 2)
        free_gb = round(shutil.disk_usage(work_root).free / (1024**3), 2)
        min_disk = float(spec.get("min_disk_gb", DEFAULT_SMOKE_MIN_DISK_GB))
        report["hardware"] = {
            "gpu_total_vram_gb": vram_gb,
            "work_disk_free_gb_start": free_gb,
            "min_disk_gb": min_disk,
        }
        _hb(hb_tag, f"run_id={run_id} vram={vram_gb}GB free_disk={free_gb}GB lambdas={lambdas}")
        if vram_gb < float(spec.get("min_vram_gb", DEFAULT_MIN_VRAM_GB)):
            raise RuntimeError(f"GPU VRAM {vram_gb} GB < min {spec.get('min_vram_gb', DEFAULT_MIN_VRAM_GB)}")
        if free_gb < min_disk:
            raise RuntimeError(f"Free disk {free_gb} GB < min {min_disk} GB")
        _save()

        # 1. Validate & stage eval splits + preference source inputs
        inputs_cfg = spec["inputs"]
        spatial_uris = [str(u).strip() for u in (inputs_cfg.get("spatial_train_uris") or []) if str(u).strip()]
        real_uris: list[str] = []
        rv2 = str(inputs_cfg.get("real_v2") or "").strip()
        if rv2:
            real_uris.append(rv2)
        for eu in inputs_cfg.get("extra_real_uris") or ():
            eus = str(eu or "").strip()
            if eus and eus not in real_uris:
                real_uris.append(eus)
        if not spatial_uris and not real_uris:
            raise ValueError("smpo-stage2 requires at least one synthetic or real training input URI")
        for su in spatial_uris:
            _assert_not_sealed_uri_or_path(su, role="smpo-stage2 spatial_train", block_eval_val=True)
        for ru in real_uris:
            _assert_not_sealed_uri_or_path(ru, role="smpo-stage2 real_train", block_eval_val=True)

        sv_uri = str(inputs_cfg.get("synth_val") or DEFAULT_HF_SYNTH_VAL_P4D_URI).strip()
        _assert_not_sealed_uri_or_path(sv_uri, role="smpo-stage2 synth_val", block_eval_val=False)
        sv_cf_uri = str(inputs_cfg.get("synth_val_cf") or "").strip()
        if sv_cf_uri:
            _assert_not_sealed_uri_or_path(sv_cf_uri, role="smpo-stage2 synth_val_cf", block_eval_val=False)

        _hb(hb_tag, f"stage 1/9: staging {len(spatial_uris)} synth + {len(real_uris)} real + eval archives...")
        spatial_jsonls: list[Path] = []
        for idx, su in enumerate(spatial_uris):
            sp = _stage_hf_or_local_or_gdrive_input(
                f"smpo_spatial_{idx}",
                source=su,
                gdrive_id="",
                dst_dir=data_root / f"spatial_{idx}",
                logs_dir=logs_dir,
                env=child_env,
                expect_dir=False,
                preferred_names=("records.jsonl",),
            )
            if sp is None:
                raise FileNotFoundError(f"Failed staging SMPO synth input: {su}")
            spatial_jsonls.append(sp)
        real_jsonls: list[Path] = []
        for idx, ru in enumerate(real_uris):
            rp = _stage_hf_or_local_or_gdrive_input(
                f"smpo_real_{idx}",
                source=ru,
                gdrive_id="",
                dst_dir=data_root / f"real_{idx}",
                logs_dir=logs_dir,
                env=child_env,
                expect_dir=False,
                preferred_names=("records.jsonl",),
            )
            if rp is None:
                raise FileNotFoundError(f"Failed staging SMPO real input: {ru}")
            real_jsonls.append(rp)

        synth_val_jsonl = _stage_hf_or_local_or_gdrive_input(
            "synth_val",
            source=sv_uri,
            gdrive_id="",
            dst_dir=data_root / "synth_val",
            logs_dir=logs_dir,
            env=child_env,
            expect_dir=False,
            preferred_names=("records.jsonl",),
        )
        synth_val_cf_jsonl: Path | None = None
        if sv_cf_uri:
            synth_val_cf_jsonl = _stage_hf_or_local_or_gdrive_input(
                "synth_val_cf",
                source=sv_cf_uri,
                gdrive_id="",
                dst_dir=data_root / "synth_val_cf",
                logs_dir=logs_dir,
                env=child_env,
                expect_dir=False,
                preferred_names=("records.jsonl",),
            )
            if synth_val_cf_jsonl is None:
                raise FileNotFoundError(f"Failed staging synth_val_cf: {sv_cf_uri}")
        tless_jsonl = _stage_hf_or_local_or_gdrive_input(
            "tless_val",
            source=str(inputs_cfg.get("tless_val") or DEFAULT_HF_TLESS_URI),
            gdrive_id="",
            dst_dir=data_root / "tless_val",
            logs_dir=logs_dir,
            env=child_env,
            expect_dir=False,
            preferred_names=("tless_real_val.jsonl", "records.jsonl"),
        )
        vqa_ocr_jsonl = _stage_hf_or_local_or_gdrive_input(
            "vqa_ocr",
            source=str(inputs_cfg.get("vqa_ocr") or DEFAULT_HF_VQA_OCR_URI),
            gdrive_id="",
            dst_dir=data_root / "vqa_ocr",
            logs_dir=logs_dir,
            env=child_env,
            expect_dir=False,
            preferred_names=("vqa_ocr.jsonl", "vqa_ocr_manifest.jsonl", "records.jsonl"),
        )
        if not (synth_val_jsonl and tless_jsonl and vqa_ocr_jsonl):
            raise FileNotFoundError("One or more required SMPO eval inputs failed to stage")

        # 2. Materialize merged Stage-1 560-soft-token checkpoint (NEVER resume_from_checkpoint!)
        model_560: Path | None = None
        stage1_adapter_sha: str | None = None
        if stage1_adapter_uri:
            _hb(
                hb_tag, f"stage 2/9: preparing base 560 snapshot & merging Stage-1 adapter (lambda={stage1_lambda})..."
            )
            model_560, prep_st = _prepare_model_560_stage(
                spec, ws=ws, reports_dir=reports_dir, logs_dir=logs_dir, child_env=child_env
            )
            report["stages"]["prepare_560"] = prep_st
            staged_s1 = _stage_dir_or_tar_artifact(
                "stage1_adapter",
                uri=stage1_adapter_uri,
                dst_dir=work_root / "_staged_stage1_adapter",
                logs_dir=logs_dir,
                env=child_env,
                required_filename="adapter_model.safetensors",
            )
            s1_copy = work_root / "_stage1_adapter_work"
            if s1_copy.exists():
                shutil.rmtree(s1_copy)
            shutil.copytree(staged_s1, s1_copy)
            stage1_merge_base = model_560
            stage1_wise_anchor = model_560
            stage1_init_owned_dir = work_root / "_tmp_stage1_init_merged"
            stage1_init_full_dir = work_root / "_tmp_stage1_init_full"
            if stage1_init_adapter_uri:
                _hb(
                    hb_tag,
                    f"stage 2a/9: materializing warm-start Stage-1 init base "
                    f"(init_lambda={stage1_init_lambda}, anchor={stage1_anchor})...",
                )
                staged_s1_init = _stage_dir_or_tar_artifact(
                    "stage1_init_adapter",
                    uri=stage1_init_adapter_uri,
                    dst_dir=work_root / "_staged_stage1_init_adapter",
                    logs_dir=logs_dir,
                    env=child_env,
                    required_filename="adapter_model.safetensors",
                )
                s1_init_copy = work_root / "_stage1_init_adapter_work"
                if s1_init_copy.exists():
                    shutil.rmtree(s1_init_copy)
                shutil.copytree(staged_s1_init, s1_init_copy)
                _assert_standalone_base_adapter(s1_init_copy, consumer="smpo-stage2 --stage1-init-adapter-uri")
                init_sha_actual = _file_sha256(s1_init_copy / "adapter_model.safetensors")
                report["stage1_init_adapter_sha256"] = init_sha_actual
                lineage_file = s1_copy / "stage_lineage.json"
                if lineage_file.is_file():
                    lin_obj = json.loads(lineage_file.read_text(encoding="utf-8"))
                    expected_init_sha = str(lin_obj.get("init_adapter_sha256") or "").strip()
                    if expected_init_sha and expected_init_sha != init_sha_actual:
                        raise ValueError(
                            f"Stage-1 warm-start lineage mismatch: stage_lineage.json expects "
                            f"init_adapter_sha256={expected_init_sha}, got {init_sha_actual}"
                        )
                st_mod_i = importlib.import_module("safetensors")
                with st_mod_i.safe_open(
                    str(s1_init_copy / "adapter_model.safetensors"), framework="pt", device="cpu"
                ) as sf_i:
                    report["stages"]["stage1_init_adapter_lm_only_guard"] = validate_trainable_parameter_names(
                        list(sf_i.keys())
                    )
                report["stages"]["stage1_init_adapter_restore_meta"] = restore_upstream_adapter_metadata(
                    s1_init_copy, model_560
                )
                si_m, si_vh, _si_sha, si_dedup = _merge_adapter_with_vision_check(
                    ws=ws,
                    adapter_dir=s1_init_copy,
                    base_dir=model_560,
                    vision_ref_dir=model_560,
                    output_dir=stage1_init_full_dir,
                    reports_dir=reports_dir,
                    logs_dir=logs_dir,
                    child_env=child_env,
                    tag="01a_stage1_init",
                )
                report["stages"]["stage1_init_streaming_merge"] = {
                    "merge": si_m,
                    "vision_hash": si_vh,
                    "dedup": si_dedup,
                }
                if math.isclose(stage1_init_lambda, 1.0, abs_tol=1.0e-9):
                    stage1_merge_base = stage1_init_full_dir
                else:
                    if stage1_init_owned_dir.exists():
                        shutil.rmtree(stage1_init_owned_dir)
                    siw_json = reports_dir / "01a_stage1_init_wise_ft.json"
                    report["stages"]["stage1_init_wise_ft"] = _run_stage_cmd(
                        [
                            sys.executable,
                            "gemma_trace/train/wise_ft_merge.py",
                            "--base-dir",
                            str(model_560),
                            "--merged-dir",
                            str(stage1_init_full_dir),
                            "--output-dir",
                            str(stage1_init_owned_dir),
                            "--lambda",
                            str(stage1_init_lambda),
                            "--output-json",
                            str(siw_json),
                        ],
                        logs_dir / "01a_stage1_init_wise_ft.log",
                        cwd=str(ws),
                        env=child_env,
                    )
                    shutil.rmtree(stage1_init_full_dir, ignore_errors=True)
                    _deduplicate_merged_shards(model_560, stage1_init_owned_dir)
                    stage1_merge_base = stage1_init_owned_dir
                shutil.rmtree(s1_init_copy, ignore_errors=True)
                stage1_wise_anchor = stage1_merge_base if stage1_anchor == "init" else model_560
            else:
                _assert_standalone_base_adapter(s1_copy, consumer="smpo-stage2 --stage1-adapter-uri")
            stage1_adapter_sha = _file_sha256(s1_copy / "adapter_model.safetensors")
            report["stage1_adapter_sha256"] = stage1_adapter_sha
            st_mod = importlib.import_module("safetensors")
            with st_mod.safe_open(str(s1_copy / "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
                report["stages"]["stage1_adapter_lm_only_guard"] = validate_trainable_parameter_names(list(sf.keys()))
            report["stages"]["stage1_adapter_restore_meta"] = restore_upstream_adapter_metadata(
                s1_copy, stage1_merge_base
            )
            s1_acfg = json.loads((s1_copy / "adapter_config.json").read_text(encoding="utf-8"))
            s1_ac_json = reports_dir / "01b_stage1_adapter_check.json"
            _run_stage_cmd(
                [
                    sys.executable,
                    "gemma_trace/scripts/verify_pilot_artifacts.py",
                    "adapter-check",
                    "--adapter-dir",
                    str(s1_copy),
                    "--base-dir",
                    str(stage1_merge_base),
                    "--expected-soft-tokens",
                    str(expected_soft),
                    "--expected-rank",
                    str(int(s1_acfg.get("r") or 16)),
                    "--require-trained",
                    "--output-json",
                    str(s1_ac_json),
                ],
                logs_dir / "01b_stage1_adapter_check.log",
                cwd=str(ws),
                env=child_env,
            )
            s1_m, s1_vh, _s1_sha, s1_dedup = _merge_adapter_with_vision_check(
                ws=ws,
                adapter_dir=s1_copy,
                base_dir=stage1_merge_base,
                vision_ref_dir=model_560,
                output_dir=stage1_full_dir,
                reports_dir=reports_dir,
                logs_dir=logs_dir,
                child_env=child_env,
                tag="01c_stage1",
            )
            report["stages"]["stage1_streaming_merge"] = {"merge": s1_m, "vision_hash": s1_vh, "dedup": s1_dedup}
            if math.isclose(stage1_lambda, 1.0, abs_tol=1.0e-9):
                stage1_model_dir = stage1_full_dir
            else:
                if stage1_owned_dir.exists():
                    shutil.rmtree(stage1_owned_dir)
                s1w_json = reports_dir / "01d_stage1_wise_ft.json"
                report["stages"]["stage1_wise_ft"] = _run_stage_cmd(
                    [
                        sys.executable,
                        "gemma_trace/train/wise_ft_merge.py",
                        "--base-dir",
                        str(stage1_wise_anchor),
                        "--merged-dir",
                        str(stage1_full_dir),
                        "--output-dir",
                        str(stage1_owned_dir),
                        "--lambda",
                        str(stage1_lambda),
                        "--output-json",
                        str(s1w_json),
                    ],
                    logs_dir / "01d_stage1_wise_ft.log",
                    cwd=str(ws),
                    env=child_env,
                )
                s1w_vh_j = reports_dir / "01e_stage1_wise_vision_hash.json"
                _run_stage_cmd(
                    [
                        sys.executable,
                        "gemma_trace/scripts/verify_pilot_artifacts.py",
                        "vision-hash",
                        "--base-dir",
                        str(model_560),
                        "--merged-dir",
                        str(stage1_owned_dir),
                        "--output-json",
                        str(s1w_vh_j),
                    ],
                    logs_dir / "01e_stage1_wise_vision_hash.log",
                    cwd=str(ws),
                    env=child_env,
                )
                s1w_vh_o = json.loads(s1w_vh_j.read_text(encoding="utf-8"))
                _assert_vision_hash_match(s1_vh["result"], s1w_vh_o, "stage1_wise_ft")
                shutil.rmtree(stage1_full_dir, ignore_errors=True)
                _deduplicate_merged_shards(model_560, stage1_owned_dir)
                stage1_model_dir = stage1_owned_dir
            if stage1_merge_base != model_560:
                shutil.rmtree(stage1_merge_base, ignore_errors=True)
            created_stage1_dir = True
            shutil.rmtree(s1_copy, ignore_errors=True)
            vision_ref_dir = model_560
        else:
            _hb(hb_tag, "stage 2/9: staging pre-merged Stage-1 560-soft-token model checkpoint...")
            stage1_model_dir = _stage_dir_or_tar_artifact(
                "stage1_model",
                uri=stage1_model_uri,
                dst_dir=stage1_owned_dir,
                logs_dir=logs_dir,
                env=child_env,
                required_filename="config.json",
            )
            created_stage1_dir = stage1_model_dir.resolve().is_relative_to(work_root.resolve())
            pc_path = stage1_model_dir / "processor_config.json"
            if not pc_path.is_file():
                raise FileNotFoundError(f"Stage-1 model missing processor_config.json: {stage1_model_dir}")
            pc = json.loads(pc_path.read_text(encoding="utf-8"))
            got_soft = (pc.get("image_processor") if isinstance(pc.get("image_processor"), Mapping) else pc).get(
                "max_soft_tokens"
            )
            if int(got_soft or 0) != expected_soft:
                raise ValueError(f"Stage-1 model max_soft_tokens={got_soft!r} != expected {expected_soft}")
            # Anchor vision-hash verification against the original pinned base model_560 (never circular!).
            model_560, prep_st = _prepare_model_560_stage(
                spec, ws=ws, reports_dir=reports_dir, logs_dir=logs_dir, child_env=child_env
            )
            report["stages"]["prepare_560"] = prep_st
            s1_vh_j = reports_dir / "01c_stage1_premerged_vision_hash.json"
            s1_vh_st = _run_stage_cmd(
                [
                    sys.executable,
                    "gemma_trace/scripts/verify_pilot_artifacts.py",
                    "vision-hash",
                    "--base-dir",
                    str(model_560),
                    "--merged-dir",
                    str(stage1_model_dir),
                    "--output-json",
                    str(s1_vh_j),
                ],
                logs_dir / "01c_stage1_premerged_vision_hash.log",
                cwd=str(ws),
                env=child_env,
            )
            s1_vh_obj = json.loads(s1_vh_j.read_text(encoding="utf-8"))
            _assert_vision_hash_match(
                {
                    "base_manifest_sha256": str(s1_vh_obj.get("base_manifest_sha256") or ""),
                    "vision_frozen_verified": s1_vh_obj.get("vision_frozen_verified"),
                    "matched": s1_vh_obj.get("matched"),
                },
                s1_vh_obj,
                "stage1_premerged_vs_pinned_base",
            )
            s1_vh_st["result"] = s1_vh_obj
            report["stages"]["stage1_premerged_vision_hash"] = s1_vh_st
            if created_stage1_dir:
                report["stages"]["stage1_premerged_shard_dedup"] = _deduplicate_merged_shards(
                    model_560, stage1_model_dir
                )
            vision_ref_dir = model_560

        smpo_adapter_lineage: dict[str, Any] = {
            "schema_version": "trace-v5-adapter-lineage-v1",
            "standalone_on_pinned_base": False,
            "requires_base_type": "stage1_merged_model",
            "source_run_id": run_id,
            "source_job": "smpo-stage2",
            "run_id": run_id,
            "job": "smpo-stage2",
            "stage1_model_uri": stage1_model_uri or None,
            "stage1_adapter_uri": stage1_adapter_uri or None,
            "stage1_adapter_sha256": stage1_adapter_sha,
            "stage1_lambda": stage1_lambda if stage1_adapter_uri else None,
            "chosen_sft_ratio": MANDATORY_SMPO_CHOSEN_SFT_RATIO,
            "wise_ft_anchor": "stage1_merged_model",
            "wise_ft_formula": "W_lambda = W_stage1 + lambda * Delta_smpo",
            "note": (
                "NOT standalone on pinned base model_560: this Stage-2 VLM-SMPO LoRA adapter is a delta on top of "
                "the merged Stage-1 model checkpoint."
            ),
            "pinned_model_id": report["pinned_model_id"],
            "pinned_revision": report["pinned_revision"],
            "expected_soft_tokens": expected_soft,
        }
        _write_json_atomic(reports_dir / "stage_lineage.json", smpo_adapter_lineage)
        _save()

        # 3. Export canonical General-Check-150 JSONL + run domain-tagged split firewall (`25a7398c`)
        gc_export_jsonl = data_root / "general_check_150_canonical.jsonl"
        report["stages"]["export_general_check"] = _run_stage_cmd(
            [
                sys.executable,
                "gemma_trace/eval/general_check.py",
                "--export-jsonl",
                str(gc_export_jsonl),
                "--vqa-ocr-jsonl",
                str(vqa_ocr_jsonl),
            ],
            logs_dir / "00a_export_general_check.log",
            cwd=str(ws),
            env=child_env,
        )
        sv_list = [synth_val_jsonl] + ([synth_val_cf_jsonl] if synth_val_cf_jsonl is not None else [])
        vs_stage = _run_verify_splits_stage(
            ws=ws,
            train_paths=[*spatial_jsonls, *real_jsonls],
            synth_val_paths=sv_list,
            tless_jsonl=tless_jsonl,
            gc_export_jsonl=gc_export_jsonl,
            reports_dir=reports_dir,
            logs_dir=logs_dir,
            child_env=child_env,
            label="SMPO-Stage2",
            allow_spatial_vs_gc_4grams=bool(spec.get("allow_nl_modes", True)),
        )
        report["stages"]["verify_splits"] = vs_stage
        _hb(
            hb_tag,
            f"verify_splits PASS (hard=0, diag_4grams={vs_stage['report']['diagnostic_spatial_text_4gram_count']}, "
            f"diag_synth_lowfreq={vs_stage['report']['diagnostic_synth_studio_lowfreq_count']})",
        )

        # 4. Build privilege-free, train-only, margin-omitted Halo 1.3.0 VLM-SMPO pairs (`65ef65f9`)
        smpo_pack = work_root / "smpo_pack"
        max_prompt_length = int(spec.get("max_prompt_length", 3072))
        max_completion_length = int(spec.get("max_completion_length", 1024))
        max_length = int(spec.get("max_length", 4096))
        pair_cmd = [sys.executable, "-m", "gemma_trace.train.build_smpo_pairs"]
        if spatial_jsonls:
            pair_cmd.append("--inputs")
            pair_cmd.extend(str(p) for p in spatial_jsonls)
        if real_jsonls:
            pair_cmd.append("--real-inputs")
            pair_cmd.extend(str(p) for p in real_jsonls)
        pair_cmd.extend(
            [
                "--output-dir",
                str(smpo_pack),
                "--prompt-profile",
                str(spec.get("smpo_prompt_profile", "P1")),
                "--p1-ratio",
                str(float(spec.get("smpo_p1_ratio", 0.5))),
                "--seed",
                str(seed),
                "--val-ratio",
                "0.0",
                "--max-pairs-per-record",
                str(int(spec.get("max_pairs_per_record", 3))),
                "--max-prompt-length",
                str(max_prompt_length),
                "--max-completion-length",
                str(max_completion_length),
                "--soft-tokens-per-image",
                str(expected_soft),
                "--max-nl-delta-tokens",
                str(int(spec.get("max_nl_delta_tokens", 4))),
            ]
        )
        if spec.get("max_pairs") is not None and int(spec["max_pairs"]) > 0:
            pair_cmd.extend(["--max-pairs", str(int(spec["max_pairs"]))])
        if spec.get("target_two_view_ratio") is not None:
            pair_cmd.extend(["--target-two-view-ratio", str(float(spec["target_two_view_ratio"]))])
        if not bool(spec.get("allow_nl_modes", True)):
            pair_cmd.append("--no-nl-modes")
        if bool(spec.get("include_t3_false_abstention", False)):
            pair_cmd.append("--include-t3-false-abstention")
        if bool(spec.get("include_open_abstain", False)):
            pair_cmd.append("--include-open-abstain")
        afa_repeat = int(spec.get("absent_false_abstention_repeat", 1))
        if afa_repeat > 1:
            pair_cmd.extend(["--absent-false-abstention-repeat", str(afa_repeat)])
        tok_json = stage1_model_dir / "tokenizer.json"
        if not tok_json.is_file() and model_560 is not None:
            tok_json = model_560 / "tokenizer.json"
        if tok_json.is_file():
            pair_cmd.extend(["--tokenizer-json", str(tok_json)])

        _hb(hb_tag, "stage 3/9: building privilege-free Halo 1.3.0 VLM-SMPO counterfactual pairs...")
        pair_st = _run_stage_cmd(pair_cmd, logs_dir / "00c_build_smpo_pairs.log", cwd=str(ws), env=child_env)
        smpo_sum_path = smpo_pack / "smpo_summary.json"
        if not smpo_sum_path.is_file():
            raise FileNotFoundError(f"build_smpo_pairs did not emit {smpo_sum_path}")
        raw_smpo_sum = json.loads(smpo_sum_path.read_text(encoding="utf-8"))
        validated_pairs = _validate_smpo_pair_summary(raw_smpo_sum)
        shutil.copy2(smpo_sum_path, reports_dir / "00c_smpo_pairs_summary.json")
        pair_st["audit"] = validated_pairs
        report["stages"]["build_smpo_pairs"] = pair_st
        hf_dataset_dir = Path(raw_smpo_sum["hf_dataset_dir"])
        _hb(
            hb_tag,
            f"SMPO pairs verified: train={validated_pairs['train_pairs']} "
            f"cols={validated_pairs['dataset_columns']} "
            f"priv_free={validated_pairs['privilege_free_audit']['verified']} "
            f"abstain={validated_pairs['abstention_balance']}",
        )
        _save()

        # 5. Wrap Stage-1 merged model via (B2) empty-thought template mirror + write validated SMPO YAML
        base_smpo_cfg_path = ws / str(spec.get("smpo_config_relpath") or SMPO_CONFIG_RELPATH)
        if not base_smpo_cfg_path.is_file():
            raise FileNotFoundError(f"Base SMPO config not found: {base_smpo_cfg_path}")
        base_smpo_cfg = yaml.safe_load(base_smpo_cfg_path.read_text(encoding="utf-8"))
        if not isinstance(base_smpo_cfg, dict):
            raise ValueError(f"Expected mapping YAML in {base_smpo_cfg_path}")

        smpo_model_dir, _marker, smpo_tmpl_info = resolve_sft_model_and_template(
            stage1_model_dir, smpo_tmpl_dir, model_id=str(spec.get("model_id") or PINNED_MODEL_ID)
        )
        if smpo_tmpl_info is None:
            raise RuntimeError("smpo-stage2 requires (B2) Gemma 4 empty-thought template mirror")
        report["stages"]["prepare_gemma4_smpo_template"] = smpo_tmpl_info

        pretok_ans_only = bool(spec.get("smpo_pretokenize_answer_only", False))
        train_dataset_dir = hf_dataset_dir
        pretok_dir_arg = ""
        if pretok_ans_only:
            pretok_ds_dir = smpo_pack / "hf_dataset_ansonly"
            pretok_json = reports_dir / "00d_smpo_pretokenize_ansonly.json"
            _hb(
                hb_tag,
                "stage 3b/9: pretokenizing answer-only VLM_SMPO_FEATURES (zero header/trailing-newline leak)...",
            )
            pretok_st = _run_stage_cmd(
                [
                    sys.executable,
                    "-c",
                    _build_smpo_answer_only_pretokenize_snippet(),
                    str(smpo_model_dir),
                    str(hf_dataset_dir),
                    str(pretok_ds_dir),
                    str(pretok_json),
                    str(max_completion_length),
                ],
                logs_dir / "00d_smpo_pretokenize_ansonly.log",
                cwd=str(ws),
                env=child_env,
            )
            pretok_st["result"] = json.loads(pretok_json.read_text(encoding="utf-8"))
            report["stages"]["pretokenize_answer_only"] = pretok_st
            train_dataset_dir = pretok_ds_dir
            pretok_dir_arg = str(pretok_ds_dir)
            _hb(
                hb_tag,
                f"answer-only VLM_SMPO_FEATURES verified ({pretok_st['seconds']}s): "
                f"rows={pretok_st['result']['rows']} "
                f"chosen_len=[{pretok_st['result']['chosen_len_min']}..{pretok_st['result']['chosen_len_max']}] "
                f"mean={pretok_st['result']['chosen_len_mean']} "
                f"max_overlap={pretok_st['result']['max_prompt_overlap']}",
            )
            _save()

        smpo_out = ckpt_root / "smpo_adapter"
        if smpo_out.exists():
            shutil.rmtree(smpo_out)
        cfg = _build_resolved_smpo_config(
            base_smpo_cfg,
            spec=spec,
            model_dir=smpo_model_dir,
            dataset_dir=train_dataset_dir,
            output_dir=smpo_out,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout_f,
            learning_rate=learning_rate_f,
            warmup_ratio=warmup_ratio,
            weight_decay=weight_decay,
            max_length=max_length,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            seed=seed,
        )
        resolved_cfg = reports_dir / "02_resolved_smpo_stage2.yaml"
        resolved_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        # 6. Run (B2) VLM-SMPO preflight (prefix invariance + 560 soft tokens + zero <channel|> hygiene)
        _hb(hb_tag, "stage 4/9: running (B2) VLM-SMPO preflight (prefix invariance + 560 soft tokens)...")
        pf_json = reports_dir / "03_smpo_preflight.json"
        pf_cmd = [
            sys.executable,
            "-c",
            _build_smpo_b2_preflight_snippet(),
            str(smpo_model_dir),
            str(hf_dataset_dir),
            str(resolved_cfg),
            str(pf_json),
            str(stage1_model_dir),
        ]
        if pretok_dir_arg:
            pf_cmd.append(pretok_dir_arg)
        pf_st = _run_stage_cmd(
            pf_cmd,
            logs_dir / "03_smpo_preflight.log",
            cwd=str(ws),
            env=child_env,
        )
        pf_st["result"] = json.loads(pf_json.read_text(encoding="utf-8"))
        report["stages"]["preflight"] = pf_st
        if pretok_ans_only and hf_dataset_dir != train_dataset_dir and hf_dataset_dir.exists():
            shutil.rmtree(hf_dataset_dir, ignore_errors=True)
        _hb(hb_tag, f"SMPO preflight passed ({pf_st['seconds']}s)")
        _save()

        # 7. Train Stage-2 VLM-SMPO with periodic private-HF adapter backups
        _hb(
            hb_tag,
            f"stage 5/9: training Stage-2 VLM-SMPO (chosen_sft_ratio=1.0, beta={cfg['beta']}, "
            f"margin={cfg.get('initial_margin')}->{cfg['target_margin']}, lr={learning_rate_f}, r={lora_r})...",
        )
        smpo_log = logs_dir / "04_smpo_train.log"
        ckpt_uploader = _PeriodicAdapterUploader(
            sft_out=smpo_out,
            work_root=work_root,
            model_560=stage1_model_dir,
            repo_id=repo_id,
            repo_type=repo_type,
            repo_prefix=repo_prefix,
            run_id=run_id,
            hb_tag="smpo-ckpt",
            lineage_payload=smpo_adapter_lineage,
            poll_sec=float(spec.get("periodic_upload_poll_sec", 20.0)),
        )
        ckpt_uploader.start()
        try:
            smpo_st = _run_stage_cmd(_resolve_smpo_cmd(ws, resolved_cfg), smpo_log, cwd=str(ws), env=child_env)
        finally:
            report["periodic_ckpt_uploads"] = ckpt_uploader.stop()
        report["stages"]["smpo_train"] = smpo_st
        if (smpo_out / "adapter_model.safetensors").exists():
            final_adapter = smpo_out
        else:
            ckpts = sorted(smpo_out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
            if not ckpts:
                raise FileNotFoundError(f"No adapter_model.safetensors found in {smpo_out}")
            final_adapter = ckpts[-1]
        _preserve_latest_trainer_state(smpo_out, final_adapter)
        for ck in sorted(smpo_out.glob("checkpoint-*")):
            if ck.resolve() != final_adapter.resolve() and ck.is_dir():
                shutil.rmtree(ck)
        report["stages"]["restore_upstream_adapter_metadata"] = restore_upstream_adapter_metadata(
            final_adapter, stage1_model_dir
        )
        _write_json_atomic(final_adapter / ADAPTER_LINEAGE_FILENAME, smpo_adapter_lineage)
        _remove_dir_without_following_symlinks(smpo_tmpl_dir)
        report["smpo_loss_summary"] = _extract_smpo_metrics_summary(final_adapter, smpo_log)
        _hb(
            hb_tag,
            f"SMPO done ({smpo_st['seconds']}s, peak_vram_mb={smpo_st.get('peak_vram_mb')}, "
            f"loss={report['smpo_loss_summary'].get('first_loss')}->{report['smpo_loss_summary'].get('last_loss')}, "
            f"margin={report['smpo_loss_summary'].get('last_reward_margin')})",
        )

        # 8. Post-SMPO LM-only guard + adapter-check + early private HF adapter backup
        _hb(hb_tag, "stage 6/9: adapter-check + early private HF adapter backup...")
        st_mod = importlib.import_module("safetensors")
        with st_mod.safe_open(str(final_adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
            saved_keys = list(sf.keys())
        report["stages"]["post_smpo_lm_only_guard"] = validate_trainable_parameter_names(saved_keys)
        ac_json = reports_dir / "05_adapter_check.json"
        ac_st = _run_stage_cmd(
            [
                sys.executable,
                "gemma_trace/scripts/verify_pilot_artifacts.py",
                "adapter-check",
                "--adapter-dir",
                str(final_adapter),
                "--base-dir",
                str(stage1_model_dir),
                "--expected-soft-tokens",
                str(expected_soft),
                "--expected-rank",
                str(lora_r),
                "--require-trained",
                "--output-json",
                str(ac_json),
            ],
            logs_dir / "05_adapter_check.log",
            cwd=str(ws),
            env=child_env,
        )
        ac_st["result"] = json.loads(ac_json.read_text(encoding="utf-8"))
        report["stages"]["adapter_check"] = ac_st
        _save()

        if repo_id:
            early_stage = _stage_compact_upload_dir(
                work_root / "_early_adapter_stage",
                final_adapter=final_adapter,
                reports_dir=reports_dir,
                logs_dir=logs_dir,
            )
            try:
                report["stages"]["early_adapter_hf_upload"] = upload_artifacts_to_private_hf_repo(
                    early_stage,
                    repo_id=repo_id,
                    path_in_repo=repo_prefix,
                    repo_type=repo_type,
                    commit_message=f"{run_id}: early backup of trained Stage-2 VLM-SMPO LoRA adapter",
                )
            finally:
                shutil.rmtree(early_stage, ignore_errors=True)
            _hb(hb_tag, f"early SMPO adapter uploaded to private HF {repo_id}/{repo_prefix}")

        shutil.rmtree(smpo_pack, ignore_errors=True)
        for pattern in ("spatial_*", "real_*"):
            for d_item in data_root.glob(pattern):
                shutil.rmtree(d_item, ignore_errors=True)

        # 9. Streaming PEFT merge onto Stage-1 model + vision-hash vs base/Stage-1 + sequential WiSE-FT sweep
        _hb(
            hb_tag,
            f"stage 7/9: streaming PEFT merge onto Stage-1 checkpoint "
            f"(free_disk={round(shutil.disk_usage(work_root).free / (1024**3), 2)}GB)...",
        )
        merge_st, vh_st, merged_sha, dedup_st = _merge_adapter_with_vision_check(
            ws=ws,
            adapter_dir=final_adapter,
            base_dir=stage1_model_dir,
            vision_ref_dir=vision_ref_dir,
            output_dir=merged_dir,
            reports_dir=reports_dir,
            logs_dir=logs_dir,
            child_env=child_env,
            tag="06_smpo",
        )
        vh_merged_obj = vh_st["result"]
        vh_base_obj = {
            "base_manifest_sha256": str(vh_merged_obj.get("base_manifest_sha256") or ""),
            "vision_frozen_verified": vh_merged_obj.get("vision_frozen_verified"),
            "matched": vh_merged_obj.get("matched"),
        }
        report["stages"]["streaming_merge"] = merge_st
        report["stages"]["vision_hash_merged"] = vh_st
        report["stages"]["deduplicate_merged_shards"] = dedup_st
        _save()

        _hb(hb_tag, "stage 8/9: WiSE-FT sweep relative to Stage-1 checkpoint (strict select_on='synth_val_only')...")
        _run_wise_ft_sweep_and_select(
            spec=spec,
            report=report,
            save_fn=_save,
            ws=ws,
            work_root=work_root,
            reports_dir=reports_dir,
            logs_dir=logs_dir,
            child_env=child_env,
            anchor_dir=stage1_model_dir,
            vision_ref_dir=vision_ref_dir,
            merged_dir=merged_dir,
            merged_sha=merged_sha,
            vh_base_obj=vh_base_obj,
            tless_jsonl=tless_jsonl,
            vqa_ocr_jsonl=vqa_ocr_jsonl,
            synth_val_jsonl=synth_val_jsonl,
            synth_val_cf_jsonl=synth_val_cf_jsonl,
            lambdas=lambdas,
            eval_profiles=eval_profiles,
            expected_soft=expected_soft,
            seed=seed,
            arm_label=arm_label,
            hb_tag=hb_tag,
            repo_id=repo_id,
            repo_type=repo_type,
            repo_prefix=repo_prefix,
            run_id=run_id,
            require_all_seeds_general=True,
        )

        if merged_dir.exists():
            shutil.rmtree(merged_dir)

        guardrail_miss = (
            bool(spec.get("fail_on_guardrail_miss", False))
            and report.get("guardrail_status") == "unqualified_fallback"
        )
        report["status"] = "failed_guardrails" if guardrail_miss else "passed"
        report["total_wall_sec"] = round(time.perf_counter() - t0, 2)
        report["work_disk_free_gb_end"] = round(shutil.disk_usage(work_root).free / (1024**3), 2)
        _save()

        if repo_id:
            _hb(hb_tag, f"stage 9/9: uploading final SMPO adapter + reports to private HF {repo_id}/{repo_prefix}...")
            final_stage = _stage_compact_upload_dir(
                work_root / "_final_upload_stage",
                final_adapter=final_adapter,
                reports_dir=reports_dir,
                logs_dir=logs_dir,
            )
            try:
                report["stages"]["private_hf_upload"] = upload_artifacts_to_private_hf_repo(
                    final_stage,
                    repo_id=repo_id,
                    path_in_repo=repo_prefix,
                    repo_type=repo_type,
                    commit_message=f"{run_id}: final Stage-2 VLM-SMPO LoRA adapter + WiSE-FT sweep reports",
                )
            finally:
                shutil.rmtree(final_stage, ignore_errors=True)
            _save()

        if guardrail_miss:
            raise RuntimeError(
                f"{run_id}: --fail-on-guardrail-miss triggered (artifacts uploaded): "
                f"{'; '.join(report.get('guardrail_warnings') or ['no lambda met guardrails'])}"
            )

        sys.stdout.write(V5_JOB_MARKER + json.dumps(report, sort_keys=True) + "\n")
        sys.stdout.flush()
        return report
    except Exception as exc:
        if report.get("status") != "failed_guardrails":
            report["status"] = "failed"
        report["error"] = redact_hf_text(f"{type(exc).__name__}: {exc}")
        report["total_wall_sec"] = round(time.perf_counter() - t0, 2)
        _save()
        with contextlib.suppress(Exception):
            _upload_reports_checkpoint(
                reports_dir,
                logs_dir,
                work_root=work_root,
                repo_id=repo_id,
                repo_type=repo_type,
                path_in_repo=f"{repo_prefix}/failed_diagnostics",
                commit_message=f"{run_id}: failure diagnostics",
            )
        raise
    finally:
        with contextlib.suppress(Exception):
            _remove_dir_without_following_symlinks(smpo_tmpl_dir)
        for td in (merged_dir, stage1_full_dir):
            if td.exists():
                shutil.rmtree(td, ignore_errors=True)
        if created_stage1_dir and stage1_owned_dir.exists():
            shutil.rmtree(stage1_owned_dir, ignore_errors=True)


def build_colab_job_bootstrap_script(
    spec: Mapping[str, Any],
    *,
    job: str,
    whitehalo_spec: str = WHITEHALO_PIN,
    pytorch_index_url: str = PYTORCH_CU130_INDEX_URL,
    skip_pip_bootstrap: bool = False,
) -> str:
    """Build self-contained remote Colab Python bootstrap for `base-3seed`, `arm-r`, `arm-s`, `arm-h`, or `smpo-stage2`."""
    if job not in _SUPPORTED_JOBS:
        raise ValueError(f"Unsupported job={job!r}; expected one of {_SUPPORTED_JOBS}")
    fn_name = (
        "execute_base_3seed_remote"
        if job == "base-3seed"
        else ("execute_smpo_stage2_remote" if job == "smpo-stage2" else "execute_arm_r_remote")
    )
    spec_b64 = base64.urlsafe_b64encode(json.dumps(dict(spec), sort_keys=True).encode("utf-8")).decode("ascii")
    ws_dir = str(spec.get("workspace_dir") or REMOTE_WORKSPACE)
    return (
        "import base64, importlib, json, os, shutil, subprocess, sys, tarfile\n"
        "from pathlib import Path\n"
        "def _hb(m):\n"
        f"    sys.stdout.write(f'[{job}-boot] {{m}}\\n'); sys.stdout.flush()\n"
        f"WS = Path({ws_dir!r})\n"
        "BUNDLE = Path('/content/gemma_trace_bundle.tar.gz')\n"
        "_hb('extracting workspace bundle...')\n"
        "if WS.exists():\n"
        "    shutil.rmtree(WS)\n"
        "WS.mkdir(parents=True, exist_ok=True)\n"
        "with tarfile.open(BUNDLE, 'r:gz') as tf:\n"
        "    for m in tf.getmembers():\n"
        "        dest = (WS / m.name).resolve()\n"
        "        if not str(dest).startswith(str(WS.resolve())):\n"
        "            raise RuntimeError(f'Unsafe tar member: {m.name}')\n"
        "    tf.extractall(WS)\n"
        "for mn in [k for k in list(sys.modules) if k in ('gemma_trace', 'halo') or k.startswith(('gemma_trace.', 'halo.'))]:\n"
        "    sys.modules.pop(mn, None)\n"
        + build_halo_130_bootstrap_snippet(
            whitehalo_spec=whitehalo_spec,
            pytorch_index_url=pytorch_index_url,
            log_path="/tmp/v5_job_pip.log",
            skip_pip_bootstrap=skip_pip_bootstrap,
        )
        + "sys.path.insert(0, str(WS))\n"
        "os.chdir(str(WS))\n"
        f"spec = json.loads(base64.urlsafe_b64decode({spec_b64!r}).decode('utf-8'))\n"
        "mod = importlib.import_module('gemma_trace.train.run_v5_colab_jobs')\n"
        f"mod.{fn_name}(spec)\n"
    )


def launch_v5_job_colab(args: argparse.Namespace, *, repo_root: Path) -> dict[str, Any]:
    """Launch `base-3seed` or `arm-r` on a dedicated Colab 80GB+ VM with strictly scoped teardown."""
    job = str(args.job)
    gpu_order = parse_gpu_fallback_order(args.gpu_order)
    repo_id = validate_private_repo_id(str(args.artifact_repo_id))
    prefix_map = {
        "base-3seed": "base3s_a2",
        "arm-r": "armr_a2",
        "arm-s": "arms_a2",
        "arm-h": "armh_a2",
        "smpo-stage2": "smpo_a2",
    }
    run_id_map = {
        "base-3seed": "v5_base_3seed_03",
        "arm-r": "v5_arm_r_true2view_01",
        "arm-s": "v5_pilot2k_arm_s_p3_01",
        "arm-h": "v5_full_arm_h_p4d_01",
        "smpo-stage2": "v5_smpo_stage2_p4d_01",
    }
    default_prefix = prefix_map[job]
    run_id = str(args.run_id or "").strip() or run_id_map[job]
    session_name = str(args.session_name or "").strip() or f"{default_prefix}_{secrets.token_hex(3)}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,48}", session_name):
        raise ValueError(f"Invalid --session-name {session_name!r}")

    out_dir = Path(args.output_dir) if str(args.output_dir or "").strip() else (repo_root / "out" / f"step_c_{run_id}")
    remote_reports_tar = f"/content/{run_id}_reports.tar.gz"

    if job == "base-3seed":
        seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
        path_in_repo = str(args.path_in_repo or f"reports/{run_id}").strip("/")
        spec: dict[str, Any] = {
            "job": "base-3seed",
            "run_id": run_id,
            "workspace_dir": REMOTE_WORKSPACE,
            "work_root": "/content/v5_base_3seed",
            "hf_home": "/content/hf_cache",
            "model_560_dir": "/tmp/gemma-4-26B-A4B-it-560",
            "model_id": PINNED_MODEL_ID,
            "revision": PINNED_REVISION,
            "expected_soft_tokens": EXPECTED_SOFT_TOKENS,
            "seeds": seeds,
            "do_sample": bool(args.do_sample),
            "resume_from_hf": bool(getattr(args, "resume_from_hf", False)),
            "skip_profiles": sorted(_validate_skip_profiles(str(getattr(args, "skip_profiles", "") or "").split(","))),
            "synth_val_uris": _parse_named_uris(str(getattr(args, "synth_val_uris", "") or "")),
            "synth_val_profile": str(getattr(args, "synth_val_profile", "P1") or "P1").strip(),
            "synth_val_seeds": [
                int(x.strip()) for x in str(getattr(args, "synth_val_seeds", "42") or "42").split(",") if x.strip()
            ],
            "min_vram_gb": float(args.min_vram_gb),
            "artifact_repo_id": repo_id,
            "artifact_repo_type": DEFAULT_ARTIFACT_REPO_TYPE,
            "path_in_repo": path_in_repo,
            "remote_reports_tar": remote_reports_tar,
            "inputs": {
                "tless_val": str(args.tless_uri or DEFAULT_HF_TLESS_URI),
                "vqa_ocr": str(args.vqa_ocr_uri or DEFAULT_HF_VQA_OCR_URI),
            },
        }
    elif job in ("arm-s", "arm-h"):
        sel_on = str(getattr(args, "select_on", "synth_val_only")).strip()
        if sel_on != "synth_val_only":
            raise ValueError(f"--job {job} requires --select-on synth_val_only, got {sel_on!r}")
        lora_r = getattr(args, "lora_r", 16)
        lora_alpha = getattr(args, "lora_alpha", 32)
        raw_ld = getattr(args, "lora_dropout", 0.05)
        raw_wr = getattr(args, "warmup_ratio", None)
        raw_wd = getattr(args, "weight_decay", None)
        raw_lr = args.learning_rate
        _validate_lora_and_optim_hparams(
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=raw_ld,
            warmup_ratio=raw_wr,
            weight_decay=raw_wd,
            learning_rate=raw_lr,
        )
        lora_dropout = float(raw_ld)
        warmup_ratio = float(raw_wr) if raw_wr is not None else None
        weight_decay = float(raw_wd) if raw_wd is not None else None
        learning_rate = float(raw_lr)
        init_adapter_uri = str(getattr(args, "init_adapter_uri", "") or "").strip()
        init_adapter_eval_only = bool(getattr(args, "init_adapter_eval_only", False))
        init_adapter_lambda = float(getattr(args, "init_adapter_lambda", 1.0))
        if init_adapter_eval_only and not init_adapter_uri:
            raise ValueError("--init-adapter-eval-only requires --init-adapter-uri")
        if not math.isfinite(init_adapter_lambda) or not (0.0 < init_adapter_lambda <= 1.0):
            raise ValueError(f"--init-adapter-lambda must be in (0, 1], got {init_adapter_lambda!r}")
        if init_adapter_eval_only and not math.isclose(init_adapter_lambda, 1.0, abs_tol=1.0e-9):
            raise ValueError(
                f"--init-adapter-lambda={init_adapter_lambda!r} cannot be combined with --init-adapter-eval-only "
                "(use --lambdas for eval-only WiSE-FT sweep)"
            )
        prim_lam_sft = float(args.primary_lambda if getattr(args, "primary_lambda", None) is not None else 0.85)
        lambdas = list(parse_wise_ft_lambdas(args.lambdas, primary=prim_lam_sft))
        eval_profiles = [p.strip() for p in str(args.eval_profiles).split(",") if p.strip()]
        path_in_repo = str(args.path_in_repo or f"runs/{run_id}").strip("/")
        raw_spatial = str(getattr(args, "spatial_train_uris", "") or "").strip()
        default_spatial = (
            [DEFAULT_HF_SYNTH_TRAIN_P4D_URI, DEFAULT_HF_SYNTH_TRAIN_CF_P4D_URI]
            if job == "arm-h"
            else [DEFAULT_HF_SYNTH_TRAIN_P3_URI, DEFAULT_HF_SYNTH_TRAIN_CF_P3_URI]
        )
        spatial_uris = [u.strip() for u in raw_spatial.split(",") if u.strip()] if raw_spatial else default_spatial
        for su in spatial_uris:
            _assert_not_sealed_uri_or_path(su, role=f"{job} --spatial-train-uris", block_eval_val=True)
        sv_uri = str(getattr(args, "synth_val_uri", "") or DEFAULT_HF_SYNTH_VAL_P4D_URI).strip()
        _assert_not_sealed_uri_or_path(sv_uri, role=f"{job} --synth-val-uri", block_eval_val=False)
        sv_cf_uri = str(getattr(args, "synth_val_cf_uri", "") or "").strip()
        if sv_cf_uri:
            _assert_not_sealed_uri_or_path(sv_cf_uri, role=f"{job} --synth-val-cf-uri", block_eval_val=False)
        raw_sv_seeds = str(getattr(args, "synth_val_seeds", "") or "").strip()
        if not raw_sv_seeds:
            raw_sv_seeds = str(args.seeds) if bool(args.do_sample) else "42"
        raw_base_gc = getattr(args, "base_general_acc", None)
        base_general_axes = _load_base_general_axes_spec(getattr(args, "base_general_axes_json", None))
        replay_uri = str(args.replay_uri or DEFAULT_HF_REPLAY_URI)
        _assert_not_sealed_uri_or_path(replay_uri, role=f"{job} --replay-uri", block_eval_val=True)
        inputs_map: dict[str, Any] = {
            "spatial_train_uris": spatial_uris,
            "synth_val": sv_uri,
            "synth_val_cf": sv_cf_uri or None,
            "replay": replay_uri,
            "tless_val": str(args.tless_uri or DEFAULT_HF_TLESS_URI),
            "vqa_ocr": str(args.vqa_ocr_uri or DEFAULT_HF_VQA_OCR_URI),
        }
        if job == "arm-h":
            extra_uris = [u.strip() for u in str(args.extra_real_uris or "").split(",") if u.strip()]
            if bool(getattr(args, "include_kinect", False)) and DEFAULT_HF_HB_KINECT_URI not in extra_uris:
                extra_uris.append(DEFAULT_HF_HB_KINECT_URI)
            if bool(getattr(args, "include_v3b", False)) and DEFAULT_HF_HB_LM_V3B_URI not in extra_uris:
                extra_uris.append(DEFAULT_HF_HB_LM_V3B_URI)
            rv2_uri = str(args.real_v2_uri or DEFAULT_HF_HB_LM_V2_URI).strip()
            for ru in [rv2_uri, *extra_uris]:
                _assert_not_sealed_uri_or_path(ru, role="arm-h real URI", block_eval_val=True)
            inputs_map["real_v2"] = rv2_uri
            inputs_map["extra_real_uris"] = extra_uris
        spec = {
            "job": job,
            "run_id": run_id,
            "workspace_dir": REMOTE_WORKSPACE,
            "work_root": "/content/v5_arm_h" if job == "arm-h" else "/content/v5_arm_s",
            "hf_home": "/content/hf_cache",
            "model_560_dir": "/tmp/gemma-4-26B-A4B-it-560",
            "model_id": PINNED_MODEL_ID,
            "revision": PINNED_REVISION,
            "expected_soft_tokens": EXPECTED_SOFT_TOKENS,
            "sft_config_relpath": SFT_CONFIG_RELPATH,
            "train_size": int(args.train_size),
            "replay_ratio": float(getattr(args, "replay_ratio", 0.20)),
            "replay_repeat": int(getattr(args, "replay_repeat", 1)),
            "t1_ratio": float(getattr(args, "t1_ratio", 0.40)),
            "t2_ratio": float(getattr(args, "t2_ratio", 0.25)),
            "t3_ratio": float(getattr(args, "t3_ratio", 0.35)),
            "strict_v5_slot_quotas": bool(getattr(args, "strict_v5_slot_quotas", False)),
            "assemble_phash_max_hamming": _validate_assemble_phash_max_hamming(
                DEFAULT_PHASH_MAX_HAMMING
                if getattr(args, "assemble_phash_max_hamming", None) is None
                else args.assemble_phash_max_hamming
            ),
            "allow_nl_modes": bool(args.allow_nl_modes),
            "per_device_train_batch_size": int(args.per_device_train_batch_size),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "num_train_epochs": float(args.num_train_epochs),
            "max_steps": int(args.max_steps) if args.max_steps else None,
            "save_steps": int(getattr(args, "save_steps", 40)),
            "save_total_limit": int(getattr(args, "save_total_limit", 2)),
            "periodic_upload_poll_sec": float(getattr(args, "periodic_upload_poll_sec", 20.0)),
            "learning_rate": learning_rate,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "init_adapter_uri": init_adapter_uri or None,
            "init_adapter_lambda": init_adapter_lambda,
            "init_adapter_eval_only": init_adapter_eval_only,
            "max_length": int(args.max_length),
            "lambdas": lambdas,
            "primary_lambda": float(getattr(args, "primary_lambda", 0.85)),
            "select_on": sel_on,
            "base_general_check_accuracy_pct": float(raw_base_gc) if raw_base_gc is not None else None,
            "base_general_axes": base_general_axes,
            "allow_below_default_general_floor": bool(getattr(args, "allow_below_default_general_floor", False)),
            "fail_on_guardrail_miss": bool(getattr(args, "fail_on_guardrail_miss", False)),
            "eval_profiles": eval_profiles,
            "seeds": [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()],
            "synth_val_seeds": [int(x.strip()) for x in raw_sv_seeds.split(",") if x.strip()],
            "do_sample": bool(args.do_sample),
            "min_vram_gb": float(args.min_vram_gb),
            "min_disk_gb": float(args.min_disk_gb),
            "seed": int(args.seed),
            "artifact_repo_id": repo_id,
            "artifact_repo_type": DEFAULT_ARTIFACT_REPO_TYPE,
            "path_in_repo": path_in_repo,
            "inputs": inputs_map,
        }
    elif job == "smpo-stage2":
        sel_on = str(getattr(args, "select_on", "synth_val_only")).strip()
        if sel_on != "synth_val_only":
            raise ValueError(f"--job smpo-stage2 requires --select-on synth_val_only, got {sel_on!r}")
        stage1_model_uri = str(getattr(args, "stage1_model_uri", "") or "").strip()
        stage1_adapter_uri = str(getattr(args, "stage1_adapter_uri", "") or "").strip()
        stage1_init_adapter_uri = str(getattr(args, "stage1_init_adapter_uri", "") or "").strip()
        stage1_init_lambda = float(getattr(args, "stage1_init_lambda", 1.0))
        stage1_anchor = str(getattr(args, "stage1_anchor", "base") or "base").strip().lower()
        if bool(stage1_model_uri) == bool(stage1_adapter_uri):
            raise ValueError("--job smpo-stage2 requires EXACTLY ONE of --stage1-model-uri or --stage1-adapter-uri")
        if stage1_init_adapter_uri and not stage1_adapter_uri:
            raise ValueError("--stage1-init-adapter-uri requires --stage1-adapter-uri")
        if not math.isfinite(stage1_init_lambda) or not (0.0 < stage1_init_lambda <= 1.0):
            raise ValueError(f"--stage1-init-lambda must be in (0, 1], got {stage1_init_lambda!r}")
        if stage1_anchor not in ("base", "init"):
            raise ValueError(f"--stage1-anchor must be 'base' or 'init', got {stage1_anchor!r}")
        stage1_lambda = float(getattr(args, "stage1_lambda", 0.85))
        if not math.isfinite(stage1_lambda) or not (0.0 < stage1_lambda <= 1.0):
            raise ValueError(f"--stage1-lambda must be in (0, 1], got {stage1_lambda!r}")
        raw_sft_ratio = getattr(args, "smpo_chosen_sft_ratio", MANDATORY_SMPO_CHOSEN_SFT_RATIO)
        if (
            isinstance(raw_sft_ratio, bool)
            or not isinstance(raw_sft_ratio, (int, float))
            or not math.isfinite(float(raw_sft_ratio))
            or not math.isclose(float(raw_sft_ratio), MANDATORY_SMPO_CHOSEN_SFT_RATIO, abs_tol=1.0e-12)
        ):
            raise ValueError(
                f"--job smpo-stage2 hard-requires chosen_sft_ratio == 1.0 (got {raw_sft_ratio!r}; "
                "halo/trainers/preference/smpo.py:285 adds (1 - ratio) * rejected_sft_loss!)"
            )
        lora_r = getattr(args, "lora_r", 16)
        lora_alpha = getattr(args, "lora_alpha", 32)
        raw_ld = getattr(args, "lora_dropout", 0.05)
        raw_wr = getattr(args, "warmup_ratio", None)
        raw_wd = getattr(args, "weight_decay", None)
        raw_lr = args.learning_rate
        _validate_lora_and_optim_hparams(
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=raw_ld,
            warmup_ratio=raw_wr,
            weight_decay=raw_wd,
            learning_rate=raw_lr,
        )
        lora_dropout = float(raw_ld)
        warmup_ratio = float(raw_wr) if raw_wr is not None else None
        weight_decay = float(raw_wd) if raw_wd is not None else None
        learning_rate = float(raw_lr)
        max_length = int(args.max_length)
        max_prompt_length = int(getattr(args, "max_prompt_length", 3072))
        max_completion_length = int(getattr(args, "max_completion_length", 1024))
        use_margin_schedule = bool(getattr(args, "use_margin_schedule", True))
        host_smpo_yaml = repo_root / SMPO_CONFIG_RELPATH
        if not host_smpo_yaml.is_file():
            raise FileNotFoundError(f"Base SMPO config not found on host: {host_smpo_yaml}")
        host_base_smpo = yaml.safe_load(host_smpo_yaml.read_text(encoding="utf-8"))
        has_mlp, smpo_min_log_prob = _parse_optional_smpo_clip_arg(
            getattr(args, "smpo_min_log_prob", ""),
            flag_name="--smpo-min-log-prob",
            kind="min_log_prob",
        )
        has_lcp, smpo_lower_clip_pct = _parse_optional_smpo_clip_arg(
            getattr(args, "smpo_lower_clip_percentile", ""),
            flag_name="--smpo-lower-clip-percentile",
            kind="lower_clip_percentile",
        )
        afa_repeat_raw = getattr(args, "absent_false_abstention_repeat", 1)
        if isinstance(afa_repeat_raw, bool) or not isinstance(afa_repeat_raw, int) or afa_repeat_raw < 1:
            raise ValueError(f"--absent-false-abstention-repeat must be an int >= 1, got {afa_repeat_raw!r}")
        dry_spec: dict[str, Any] = {
            "smpo_beta": float(getattr(args, "smpo_beta", 1.0)),
            "smpo_loss_type": str(getattr(args, "smpo_loss_type", "smooth_lower_bound")),
            "use_margin_schedule": use_margin_schedule,
            "smpo_initial_margin": float(getattr(args, "smpo_initial_margin", 0.15)),
            "smpo_target_margin": float(getattr(args, "smpo_target_margin", 0.35)),
            "per_device_train_batch_size": int(args.per_device_train_batch_size),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "num_train_epochs": float(args.num_train_epochs),
            "max_steps": int(args.max_steps) if args.max_steps else None,
            "save_steps": int(getattr(args, "save_steps", 40)),
            "save_total_limit": int(getattr(args, "save_total_limit", 2)),
        }
        if has_mlp:
            dry_spec["smpo_min_log_prob"] = smpo_min_log_prob
        if has_lcp:
            dry_spec["smpo_lower_clip_percentile"] = smpo_lower_clip_pct
        _build_resolved_smpo_config(
            host_base_smpo,
            spec=dry_spec,
            model_dir=Path("/tmp/_dryrun_smpo_model"),
            dataset_dir=Path("/tmp/_dryrun_smpo_ds"),
            output_dir=Path("/tmp/_dryrun_smpo_out"),
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            learning_rate=learning_rate,
            warmup_ratio=warmup_ratio,
            weight_decay=weight_decay,
            max_length=max_length,
            max_prompt_length=max_prompt_length,
            max_completion_length=max_completion_length,
            seed=int(args.seed),
        )
        raw_spatial = str(getattr(args, "spatial_train_uris", "") or "").strip()
        spatial_uris = (
            [u.strip() for u in raw_spatial.split(",") if u.strip()]
            if raw_spatial
            else [DEFAULT_HF_SYNTH_TRAIN_P4D_URI, DEFAULT_HF_SYNTH_TRAIN_CF_P4D_URI]
        )
        for su in spatial_uris:
            _assert_not_sealed_uri_or_path(su, role="smpo-stage2 --spatial-train-uris", block_eval_val=True)
        no_real = bool(getattr(args, "no_real_inputs", False))
        rv2_uri = "" if no_real else str(args.real_v2_uri or DEFAULT_HF_HB_LM_V2_URI).strip()
        extra_uris: list[str] = []
        if not no_real:
            extra_uris = [u.strip() for u in str(args.extra_real_uris or "").split(",") if u.strip()]
            if bool(getattr(args, "include_kinect", False)) and DEFAULT_HF_HB_KINECT_URI not in extra_uris:
                extra_uris.append(DEFAULT_HF_HB_KINECT_URI)
            if bool(getattr(args, "include_v3b", False)) and DEFAULT_HF_HB_LM_V3B_URI not in extra_uris:
                extra_uris.append(DEFAULT_HF_HB_LM_V3B_URI)
            for ru in [rv2_uri, *extra_uris]:
                if ru:
                    _assert_not_sealed_uri_or_path(ru, role="smpo-stage2 real URI", block_eval_val=True)
        sv_uri = str(getattr(args, "synth_val_uri", "") or DEFAULT_HF_SYNTH_VAL_P4D_URI).strip()
        _assert_not_sealed_uri_or_path(sv_uri, role="smpo-stage2 --synth-val-uri", block_eval_val=False)
        sv_cf_uri = str(getattr(args, "synth_val_cf_uri", "") or "").strip()
        if sv_cf_uri:
            _assert_not_sealed_uri_or_path(sv_cf_uri, role="smpo-stage2 --synth-val-cf-uri", block_eval_val=False)
        raw_sv_seeds = str(getattr(args, "synth_val_seeds", "") or "").strip()
        if not raw_sv_seeds:
            raw_sv_seeds = str(args.seeds) if bool(args.do_sample) else "42"
        raw_base_gc = getattr(args, "base_general_acc", None)
        base_general_axes = _load_base_general_axes_spec(getattr(args, "base_general_axes_json", None))
        prim_lam_smpo = float(args.primary_lambda if getattr(args, "primary_lambda", None) is not None else 0.75)
        lambdas = list(parse_wise_ft_lambdas(args.lambdas, primary=prim_lam_smpo))
        eval_profiles = [p.strip() for p in str(args.eval_profiles).split(",") if p.strip()]
        path_in_repo = str(args.path_in_repo or f"runs/{run_id}").strip("/")
        raw_t2v = getattr(args, "target_two_view_ratio", 0.40)
        if raw_t2v is not None and not (0.0 < float(raw_t2v) < 1.0):
            raise ValueError(f"--target-two-view-ratio must be in (0, 1), got {raw_t2v!r}")
        spec = {
            "job": "smpo-stage2",
            "run_id": run_id,
            "workspace_dir": REMOTE_WORKSPACE,
            "work_root": "/content/v5_smpo_stage2",
            "hf_home": "/content/hf_cache",
            "model_560_dir": "/tmp/gemma-4-26B-A4B-it-560",
            "model_id": PINNED_MODEL_ID,
            "revision": PINNED_REVISION,
            "expected_soft_tokens": EXPECTED_SOFT_TOKENS,
            "smpo_config_relpath": SMPO_CONFIG_RELPATH,
            "stage1_model_uri": stage1_model_uri or None,
            "stage1_adapter_uri": stage1_adapter_uri or None,
            "stage1_init_adapter_uri": stage1_init_adapter_uri or None,
            "stage1_init_lambda": stage1_init_lambda if stage1_init_adapter_uri else None,
            "stage1_anchor": stage1_anchor if stage1_init_adapter_uri else None,
            "stage1_lambda": stage1_lambda,
            "chosen_sft_ratio": MANDATORY_SMPO_CHOSEN_SFT_RATIO,
            "smpo_beta": float(getattr(args, "smpo_beta", 1.0)),
            "smpo_loss_type": str(getattr(args, "smpo_loss_type", "smooth_lower_bound")),
            "use_margin_schedule": use_margin_schedule,
            "smpo_initial_margin": float(getattr(args, "smpo_initial_margin", 0.15)),
            "smpo_target_margin": float(getattr(args, "smpo_target_margin", 0.35)),
            "smpo_prompt_profile": str(getattr(args, "smpo_prompt_profile", "P1")),
            "smpo_p1_ratio": float(getattr(args, "smpo_p1_ratio", 0.5)),
            "max_pairs": int(args.max_pairs) if getattr(args, "max_pairs", 0) else None,
            "max_pairs_per_record": int(getattr(args, "max_pairs_per_record", 3)),
            "target_two_view_ratio": float(raw_t2v) if raw_t2v is not None else None,
            "allow_nl_modes": bool(args.allow_nl_modes),
            "include_t3_false_abstention": bool(getattr(args, "include_t3_false_abstention", False)),
            "include_open_abstain": bool(getattr(args, "include_open_abstain", False)),
            "absent_false_abstention_repeat": int(afa_repeat_raw),
            "smpo_pretokenize_answer_only": bool(getattr(args, "smpo_pretokenize_answer_only", False)),
            **({"smpo_min_log_prob": smpo_min_log_prob} if has_mlp else {}),
            **({"smpo_lower_clip_percentile": smpo_lower_clip_pct} if has_lcp else {}),
            "max_nl_delta_tokens": int(getattr(args, "max_nl_delta_tokens", 4)),
            "per_device_train_batch_size": int(args.per_device_train_batch_size),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "num_train_epochs": float(args.num_train_epochs),
            "max_steps": int(args.max_steps) if args.max_steps else None,
            "save_steps": int(getattr(args, "save_steps", 40)),
            "save_total_limit": int(getattr(args, "save_total_limit", 2)),
            "periodic_upload_poll_sec": float(getattr(args, "periodic_upload_poll_sec", 20.0)),
            "learning_rate": learning_rate,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "max_length": max_length,
            "max_prompt_length": max_prompt_length,
            "max_completion_length": max_completion_length,
            "lambdas": lambdas,
            "primary_lambda": float(getattr(args, "primary_lambda", 0.85)),
            "select_on": sel_on,
            "base_general_check_accuracy_pct": float(raw_base_gc) if raw_base_gc is not None else None,
            "base_general_axes": base_general_axes,
            "allow_below_default_general_floor": bool(getattr(args, "allow_below_default_general_floor", False)),
            "fail_on_guardrail_miss": bool(getattr(args, "fail_on_guardrail_miss", False)),
            "eval_profiles": eval_profiles,
            "seeds": [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()],
            "synth_val_seeds": [int(x.strip()) for x in raw_sv_seeds.split(",") if x.strip()],
            "do_sample": bool(args.do_sample),
            "min_vram_gb": float(args.min_vram_gb),
            "min_disk_gb": float(args.min_disk_gb),
            "seed": int(args.seed),
            "artifact_repo_id": repo_id,
            "artifact_repo_type": DEFAULT_ARTIFACT_REPO_TYPE,
            "path_in_repo": path_in_repo,
            "inputs": {
                "spatial_train_uris": spatial_uris,
                "real_v2": rv2_uri or None,
                "extra_real_uris": extra_uris,
                "synth_val": sv_uri,
                "synth_val_cf": sv_cf_uri or None,
                "tless_val": str(args.tless_uri or DEFAULT_HF_TLESS_URI),
                "vqa_ocr": str(args.vqa_ocr_uri or DEFAULT_HF_VQA_OCR_URI),
            },
        }
    else:
        prim_lam_r = float(args.primary_lambda if getattr(args, "primary_lambda", None) is not None else 0.85)
        lambdas = list(parse_wise_ft_lambdas(args.lambdas, primary=prim_lam_r))
        eval_profiles = [p.strip() for p in str(args.eval_profiles).split(",") if p.strip()]
        path_in_repo = str(args.path_in_repo or f"runs/{run_id}").strip("/")
        extra_uris = [u.strip() for u in str(args.extra_real_uris or "").split(",") if u.strip()]
        if bool(getattr(args, "include_kinect", False)) and DEFAULT_HF_HB_KINECT_URI not in extra_uris:
            extra_uris.append(DEFAULT_HF_HB_KINECT_URI)
        if bool(getattr(args, "include_v3b", False)) and DEFAULT_HF_HB_LM_V3B_URI not in extra_uris:
            extra_uris.append(DEFAULT_HF_HB_LM_V3B_URI)
        init_adapter_uri = str(getattr(args, "init_adapter_uri", "") or "").strip()
        init_adapter_eval_only = bool(getattr(args, "init_adapter_eval_only", False))
        init_adapter_lambda = float(getattr(args, "init_adapter_lambda", 1.0))
        if init_adapter_eval_only and not init_adapter_uri:
            raise ValueError("--init-adapter-eval-only requires --init-adapter-uri")
        if not math.isfinite(init_adapter_lambda) or not (0.0 < init_adapter_lambda <= 1.0):
            raise ValueError(f"--init-adapter-lambda must be in (0, 1], got {init_adapter_lambda!r}")
        if init_adapter_eval_only and not math.isclose(init_adapter_lambda, 1.0, abs_tol=1.0e-9):
            raise ValueError(
                f"--init-adapter-lambda={init_adapter_lambda!r} cannot be combined with --init-adapter-eval-only "
                "(use --lambdas for eval-only WiSE-FT sweep)"
            )
        lora_r = getattr(args, "lora_r", 16)
        lora_alpha = getattr(args, "lora_alpha", 32)
        raw_ld = getattr(args, "lora_dropout", 0.05)
        raw_wr = getattr(args, "warmup_ratio", None)
        raw_wd = getattr(args, "weight_decay", None)
        raw_lr = args.learning_rate
        _validate_lora_and_optim_hparams(
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=raw_ld,
            warmup_ratio=raw_wr,
            weight_decay=raw_wd,
            learning_rate=raw_lr,
        )
        lora_dropout = float(raw_ld)
        warmup_ratio = float(raw_wr) if raw_wr is not None else None
        weight_decay = float(raw_wd) if raw_wd is not None else None
        learning_rate = float(raw_lr)
        raw_base_gc = getattr(args, "base_general_acc", None)
        base_general_axes = _load_base_general_axes_spec(getattr(args, "base_general_axes_json", None))
        spec = {
            "job": "arm-r",
            "run_id": run_id,
            "workspace_dir": REMOTE_WORKSPACE,
            "work_root": "/content/v5_arm_r",
            "hf_home": "/content/hf_cache",
            "model_560_dir": "/tmp/gemma-4-26B-A4B-it-560",
            "model_id": PINNED_MODEL_ID,
            "revision": PINNED_REVISION,
            "expected_soft_tokens": EXPECTED_SOFT_TOKENS,
            "sft_config_relpath": SFT_CONFIG_RELPATH,
            "per_device_train_batch_size": int(args.per_device_train_batch_size),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "num_train_epochs": float(args.num_train_epochs),
            "max_steps": int(args.max_steps) if args.max_steps else None,
            "save_steps": int(getattr(args, "save_steps", 40)),
            "save_total_limit": int(getattr(args, "save_total_limit", 2)),
            "periodic_upload_poll_sec": float(getattr(args, "periodic_upload_poll_sec", 20.0)),
            "learning_rate": learning_rate,
            "warmup_ratio": warmup_ratio,
            "weight_decay": weight_decay,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "lora_dropout": lora_dropout,
            "init_adapter_uri": init_adapter_uri or None,
            "init_adapter_lambda": init_adapter_lambda,
            "init_adapter_eval_only": init_adapter_eval_only,
            "base_general_check_accuracy_pct": float(raw_base_gc) if raw_base_gc is not None else None,
            "base_general_axes": base_general_axes,
            "allow_below_default_general_floor": bool(getattr(args, "allow_below_default_general_floor", False)),
            "fail_on_guardrail_miss": bool(getattr(args, "fail_on_guardrail_miss", False)),
            "max_length": int(args.max_length),
            "lambdas": lambdas,
            "primary_lambda": float(getattr(args, "primary_lambda", 0.85)),
            "select_on": str(getattr(args, "select_on", "synth_val_only")),
            "eval_profiles": eval_profiles,
            "seeds": [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()],
            "do_sample": bool(args.do_sample),
            "min_vram_gb": float(args.min_vram_gb),
            "min_disk_gb": float(args.min_disk_gb),
            "seed": int(args.seed),
            "include_kinect": bool(getattr(args, "include_kinect", False)),
            "artifact_repo_id": repo_id,
            "artifact_repo_type": DEFAULT_ARTIFACT_REPO_TYPE,
            "path_in_repo": path_in_repo,
            "inputs": {
                "real_v2": str(args.real_v2_uri or DEFAULT_HF_HB_LM_V2_URI),
                "extra_real_uris": extra_uris,
                "replay": str(args.replay_uri or DEFAULT_HF_REPLAY_URI),
                "tless_val": str(args.tless_uri or DEFAULT_HF_TLESS_URI),
                "vqa_ocr": str(args.vqa_ocr_uri or DEFAULT_HF_VQA_OCR_URI),
            },
        }

    remote_py = build_colab_job_bootstrap_script(
        spec,
        job=job,
        whitehalo_spec=str(args.whitehalo_spec),
        pytorch_index_url=str(args.pytorch_index_url),
        skip_pip_bootstrap=bool(args.skip_pip_bootstrap),
    )

    if args.dry_run:
        return {
            "job": job,
            "dry_run": True,
            "run_id": run_id,
            "session_name": session_name,
            "colab_home": str(args.colab_home),
            "gpu_fallback_order": list(gpu_order),
            "high_mem": bool(args.high_mem),
            "artifact_repo_id": repo_id,
            "path_in_repo": path_in_repo,
            "upload_drive": bool(args.upload_drive),
            "spec": spec,
            "bootstrap_lines": len(remote_py.splitlines()),
        }

    hf_tok = str(args.hf_token or "").strip() or _read_stored_hf_cli_token()
    if not hf_tok:
        raise RuntimeError("No authenticated HF token found in stored CLI cache; sign in or pass --hf-token")

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_tar = out_dir / "_tmp_workspace_bundle.tar.gz"
    local_rep_tar = out_dir / f"{run_id}_reports.tar.gz"
    remote_script_local = out_dir / f"{run_id}_remote_{job.replace('-', '_')}.py"
    remote_script_local.write_text(remote_py, encoding="utf-8")
    bundle_meta = pack_train_workspace_bundle(repo_root, bundle_tar)

    client = ColabCLIClient(
        wsl_distro=str(args.wsl_distro),
        colab_home=str(args.colab_home),
        colab_bin=str(args.colab_bin),
        use_wsl=not bool(args.no_wsl),
    )
    exec_env = {"HF_TOKEN": hf_tok}
    reuse_sess = str(args.reuse_session or "").strip()
    _hb(
        job,
        f"allocating ({','.join(gpu_order)}, high_mem={bool(args.high_mem)}, colab_home={args.colab_home}, "
        f"reuse={reuse_sess or 'none'}) prefix={session_name!r}...",
    )
    drive_info: dict[str, Any] | None = None
    alloc_rounds = max(1, int(getattr(args, "alloc_rounds", 1))) if not reuse_sess else 1
    keep_sess = bool(getattr(args, "keep_session", False))
    keep_on_err = bool(getattr(args, "keep_session_on_error", False))
    stop_reused = bool(getattr(args, "stop_reused_on_exit", True))
    active_session_name = ""
    allocated_gpu = ""
    session_obj: Any = None
    should_retain = False
    completed_session = False
    last_err_text = ""
    try:
        last_alloc_exc: Exception | None = None
        for round_idx in range(alloc_rounds):
            round_prefix = session_name if alloc_rounds == 1 else f"{session_name}_r{round_idx + 1}"
            try:
                # Always provision with keep_on_exit=False so rejected undersized (< min_vram_gb) GPUs are stopped immediately!
                with open_colab_gpu_session_with_fallback(
                    client,
                    run_id=run_id,
                    session_prefix=round_prefix,
                    gpu_order=gpu_order,
                    high_mem=bool(args.high_mem),
                    keep_on_exit=False,
                    reuse_existing_session=reuse_sess,
                    reset_reused_kernel=bool(reuse_sess),
                    min_vram_gb=float(args.min_vram_gb),
                    scratch_dir=out_dir,
                    exec_env=exec_env,
                    provision_timeout_sec=float(args.provision_timeout_sec),
                    provision_retries=int(args.provision_retries),
                ) as (sess, allocated_gpu, attempts):
                    # Enable retention ONLY AFTER the session passes the VRAM probe (#332 HIGH).
                    session_obj = sess
                    active_session_name = sess.session_name
                    should_retain = keep_sess or (bool(reuse_sess) and not stop_reused)
                    sess.keep_on_exit = should_retain
                    _hb(job, f"allocated {allocated_gpu} session={sess.session_name}; uploading workspace bundle...")
                    try:
                        sess.upload(bundle_tar, "/content/gemma_trace_bundle.tar.gz", timeout_sec=300.0)
                        _hb(job, f"executing remote {job} (timeout={args.exec_timeout_sec:.0f}s)...")
                        stdout = sess.exec_file(
                            remote_script_local, timeout_sec=float(args.exec_timeout_sec), env=exec_env
                        )
                    except Exception as exc:
                        if keep_sess or keep_on_err:
                            should_retain = True
                            sess.keep_on_exit = True
                        safe_err = redact_hf_text(f"{type(exc).__name__}: {exc}", [hf_tok])
                        last_err_text = safe_err
                        (out_dir / f"{run_id}_remote_error.log").write_text(safe_err + "\n", encoding="utf-8")
                        raise RuntimeError(safe_err) from None
                    clean_out = redact_hf_text(stdout or "", [hf_tok])
                    (out_dir / f"{run_id}_remote.stdout.log").write_text(clean_out, encoding="utf-8")
                    try:
                        remote_summary = _extract_marked_json(clean_out, V5_JOB_MARKER)
                    except Exception as exc:
                        if keep_sess or keep_on_err:
                            should_retain = True
                            sess.keep_on_exit = True
                        last_err_text = redact_hf_text(f"{type(exc).__name__}: {exc}", [hf_tok])
                        raise
                    if job == "base-3seed" and args.upload_drive:
                        with contextlib.suppress(Exception):
                            sess.download(remote_reports_tar, local_rep_tar, timeout_sec=300.0)
                    completed_session = True
                break
            except RuntimeError as exc:
                if "All Colab GPU tiers failed" in str(exc) and round_idx + 1 < alloc_rounds:
                    last_alloc_exc = exc
                    _hb(
                        job,
                        f"alloc round {round_idx + 1}/{alloc_rounds} exhausted ({','.join(gpu_order)}); "
                        "cooling 20s before next alternating 80GB round...",
                    )
                    time.sleep(20.0)
                    continue
                raise
        if not completed_session and last_alloc_exc is not None:
            raise last_alloc_exc
    except BaseException as exc:
        if not last_err_text:
            last_err_text = redact_hf_text(f"{type(exc).__name__}: {exc}", [hf_tok])
        raise
    finally:
        bundle_tar.unlink(missing_ok=True)
        session_state, teardown_warnings, state_path = _finalize_colab_session_state(
            session_name=active_session_name,
            allocated_gpu=allocated_gpu,
            should_retain=should_retain,
            session_obj=session_obj,
            out_dir=out_dir,
            run_id=run_id,
            colab_home=str(args.colab_home),
            completed=completed_session,
            error_text=last_err_text,
            log_fn=lambda msg: _hb(job, msg),
        )

    if job == "base-3seed" and args.upload_drive and local_rep_tar.is_file():
        drive_info = upload_file_to_gdrive(
            local_rep_tar,
            parent_folder_id=str(args.drive_folder_id),
            account=str(args.drive_account),
        )
        local_rep_tar.unlink(missing_ok=True)

    result = {
        "job": job,
        "dry_run": False,
        "status": "passed",
        "run_id": run_id,
        "colab_home": str(args.colab_home),
        "session_name": active_session_name,
        "session_state": session_state,
        "teardown_warnings": teardown_warnings,
        "session_state_path": str(state_path),
        "allocated_gpu": allocated_gpu,
        "gpu_attempts": attempts,
        "workspace_bundle": bundle_meta,
        "drive_upload": drive_info,
        "remote_summary": remote_summary,
    }
    host_summary = out_dir / f"{run_id}_host_summary.json"
    _write_json_atomic(host_summary, result)
    result["host_summary_path"] = str(host_summary)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Parallel dual-account Colab Pro+ v5 runners (`base-3seed`, `arm-r`, `arm-s`, `arm-h`, `smpo-stage2`)."
    )
    parser.add_argument("--job", choices=_SUPPORTED_JOBS, required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--session-name", default="")
    parser.add_argument("--reuse-session", default="")
    parser.add_argument("--stop-reused-on-exit", action="store_true", default=True)
    parser.add_argument("--keep-reused-on-exit", dest="stop_reused_on_exit", action="store_false")
    parser.add_argument(
        "--keep-session",
        action="store_true",
        default=False,
        help="Keep an allocated warm GPU session alive on exit (success OR remote error) for zero-wait `--reuse-session` chaining; failed provisioning still releases cleanly.",
    )
    parser.add_argument(
        "--keep-session-on-error",
        action="store_true",
        default=False,
        help="Keep an allocated GPU session alive ONLY if remote exec fails (allows --reuse-session hot-patch; always stops on success or provision failure).",
    )
    parser.add_argument("--gpu-order", default=",".join(DEFAULT_GPU_FALLBACK_ORDER))
    parser.add_argument("--high-mem", action="store_true", default=True)
    parser.add_argument("--no-high-mem", dest="high_mem", action="store_false")
    parser.add_argument("--min-vram-gb", type=float, default=DEFAULT_MIN_VRAM_GB)
    parser.add_argument("--min-disk-gb", type=float, default=DEFAULT_SMOKE_MIN_DISK_GB)
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument(
        "--resume-from-hf",
        action="store_true",
        default=False,
        help="(base-3seed) Reuse already-uploaded verified report JSONs from private HF path_in_repo/reports/.",
    )
    parser.add_argument(
        "--skip-profiles",
        default="",
        help="(base-3seed) Comma-separated T-LESS profiles to skip (e.g. P0,P1) if not resuming from HF.",
    )
    parser.add_argument(
        "--synth-val-uris",
        default="",
        help="(base-3seed) Optional comma-separated name=uri Synth-Val benchmarks to run after General-Check-150.",
    )
    parser.add_argument("--synth-val-profile", default="P1")
    parser.add_argument(
        "--synth-val-seeds",
        default="",
        help="Comma-separated Synth-Val eval seeds (defaults to --seeds when --do-sample, else 42).",
    )
    parser.add_argument(
        "--base-general-acc",
        type=float,
        default=None,
        help="(arm-s/arm-h/smpo-stage2) Optional Base General-Check-150 mean accuracy %% floor (default 148/150).",
    )
    parser.add_argument(
        "--base-general-axes-json",
        default="",
        help=(
            "(arm-s/arm-h/smpo-stage2) JSON file path or inline JSON object with Base General-Check-150 per-axis "
            "n_correct counts (or raw general_check/base-3seed report JSON) enforcing per-axis delta_items >= 0."
        ),
    )
    parser.add_argument(
        "--allow-below-default-general-floor",
        action="store_true",
        default=False,
        help="Explicitly allow --base-general-acc below the locked 148/150 (98.6667%%) General-Check-150 floor.",
    )
    parser.add_argument(
        "--fail-on-guardrail-miss",
        action="store_true",
        default=False,
        help="Record status='failed_guardrails' before final upload, then raise if no WiSE-FT lambda meets guardrails.",
    )
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--num-train-epochs", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument(
        "--save-steps",
        type=int,
        default=40,
        help="Save & periodically back up ~46MB LoRA checkpoints to private HF every N steps (0=epoch only).",
    )
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--periodic-upload-poll-sec", type=float, default=20.0)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=None,
        help="Optional fractional warmup in [0, 1) written to Halo 1.3.0 `warmup_steps` (default: YAML 0.05).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=None,
        help="Optional weight decay in [0, 1] (omitted from resolved YAML when unset -> Halo/HF default 0.0).",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--init-adapter-uri",
        default="",
        help="(arm-r/arm-s/arm-h) Optional saved private-HF/local LoRA adapter dir/tar for warm-start SFT or eval-only.",
    )
    parser.add_argument(
        "--init-adapter-lambda",
        type=float,
        default=1.0,
        help="(arm-r/arm-s/arm-h) Optional WiSE-FT scaling applied when merging --init-adapter-uri before warm-start.",
    )
    parser.add_argument(
        "--init-adapter-eval-only",
        action="store_true",
        default=False,
        help="Skip SFT and directly merge/sweep/eval the staged --init-adapter-uri checkpoint.",
    )
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--max-prompt-length", type=int, default=3072)
    parser.add_argument("--max-completion-length", type=int, default=1024)
    parser.add_argument(
        "--lambdas",
        default=None,
        help="Comma-separated WiSE-FT lambdas (default: '0.5,0.75,1.0' for smpo-stage2, '0.7,0.85,1.0' otherwise).",
    )
    parser.add_argument(
        "--primary-lambda",
        type=float,
        default=None,
        help="Preregistered primary WiSE-FT lambda (default: 0.75 for smpo-stage2, 0.85 otherwise, else median).",
    )
    parser.add_argument("--select-on", choices=("synth_val_only", "real_val_gate"), default="synth_val_only")
    parser.add_argument("--eval-profiles", default="P1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--real-v2-uri", default=DEFAULT_HF_HB_LM_V2_URI)
    parser.add_argument(
        "--no-real-inputs",
        action="store_true",
        default=False,
        help="(smpo-stage2) Pure-synthetic counterfactual SMPO pairs (omit real BOP inputs).",
    )
    parser.add_argument(
        "--include-kinect",
        action="store_true",
        default=False,
        help="Include #259 hb_kinect_occ_bonus.tar.gz (272 rows: 72 Kinect hidden pairs + 64 T2 pairs).",
    )
    parser.add_argument("--no-include-kinect", dest="include_kinect", action="store_false")
    parser.add_argument(
        "--include-v3b",
        action="store_true",
        default=False,
        help="Include #283 hb_lm_train_v3b_scale_bonus.tar.gz (960 rows, 0/24 sig, 616 HB industrial obj_10..17).",
    )
    parser.add_argument("--no-include-v3b", dest="include_v3b", action="store_false")
    parser.add_argument("--extra-real-uris", default="", help="Optional comma-separated extra real tar/JSONL URIs.")
    parser.add_argument(
        "--spatial-train-uris",
        default="",
        help="(arm-s/arm-h/smpo-stage2) Comma-separated certified synthetic train tar/JSONL URIs.",
    )
    parser.add_argument(
        "--synth-val-uri",
        default=DEFAULT_HF_SYNTH_VAL_P4D_URI,
        help="(arm-s/arm-h/smpo-stage2) Clean Synth-Val tar/JSONL URI for honest select_on='synth_val_only' selection.",
    )
    parser.add_argument(
        "--synth-val-cf-uri",
        default="",
        help="(arm-s/arm-h/smpo-stage2) Optional clean Synth-Val-CF tar/JSONL URI (e.g. v5_synth_val_cf_p4d.tar.gz).",
    )
    parser.add_argument(
        "--train-size",
        type=int,
        default=None,
        help="(arm-s/arm-h) Target assembled train rows (default: 2000 for arm-s, 0=all certified rows for arm-h).",
    )
    parser.add_argument("--replay-ratio", type=float, default=0.20, help="(arm-s/arm-h) Concise replay share.")
    parser.add_argument(
        "--replay-repeat",
        type=int,
        default=1,
        help="(arm-h hybrid) Repeat unique concise replay pool 1..4x (default 1 = exact 400 unique rows).",
    )
    parser.add_argument("--t1-ratio", type=float, default=0.40, help="(arm-s/arm-h) T1 spatial ratio.")
    parser.add_argument("--t2-ratio", type=float, default=0.25, help="(arm-s/arm-h) T2 spatial ratio.")
    parser.add_argument("--t3-ratio", type=float, default=0.35, help="(arm-s/arm-h) T3 spatial ratio.")
    parser.add_argument(
        "--allow-nl-modes",
        dest="allow_nl_modes",
        action="store_true",
        default=None,
        help="Include natural-language transfer modes (default True for arm-h/smpo-stage2, False for arm-s).",
    )
    parser.add_argument("--no-allow-nl-modes", dest="allow_nl_modes", action="store_false")
    parser.add_argument(
        "--strict-v5-slot-quotas",
        action="store_true",
        default=False,
        help="(arm-s/arm-h) Use assemble_v45_dataset.py strict Table 5.1 forced-choice slot quotas (`--arm S|H`).",
    )
    parser.add_argument(
        "--assemble-phash-max-hamming",
        type=int,
        default=DEFAULT_PHASH_MAX_HAMMING,
        help=(
            "(arm-s/arm-h assemble_v45_dataset.py) Raw 8x8 dHash/pHash Hamming threshold during assembly "
            "(default 8; pass -1 on same-room synth tiers like p4d/p4e to skip only raw 8x8 perceptual drop "
            "while keeping exact SHA-256 + family_id/scene_id dedup and fail-closed inline verify_splits.py "
            "with synth_secondary_check=True before step 1)."
        ),
    )
    parser.add_argument(
        "--stage1-model-uri",
        default="",
        help="(smpo-stage2) Pre-merged Stage-1 560-soft-token model dir/tar URI (XOR with --stage1-adapter-uri).",
    )
    parser.add_argument(
        "--stage1-adapter-uri",
        default="",
        help="(smpo-stage2) Private-HF/local Stage-1 LoRA adapter dir/tar URI to merge onto pinned base 560.",
    )
    parser.add_argument(
        "--stage1-init-adapter-uri",
        default="",
        help="(smpo-stage2) Optional standalone warm-start init adapter merged onto base 560 before --stage1-adapter-uri.",
    )
    parser.add_argument(
        "--stage1-init-lambda",
        type=float,
        default=1.0,
        help="(smpo-stage2) WiSE-FT scaling applied to --stage1-init-adapter-uri relative to pinned base 560.",
    )
    parser.add_argument(
        "--stage1-anchor",
        choices=("base", "init"),
        default="base",
        help="(smpo-stage2) WiSE-FT anchor for --stage1-lambda when --stage1-init-adapter-uri is set ('base' matches warm-start lineage).",
    )
    parser.add_argument(
        "--stage1-lambda",
        type=float,
        default=0.85,
        help="(smpo-stage2) WiSE-FT scaling applied to Stage-1 adapter when materializing merged Stage-1 checkpoint.",
    )
    parser.add_argument("--smpo-beta", type=float, default=1.0)
    parser.add_argument(
        "--smpo-loss-type",
        choices=("smooth_lower_bound", "sigmoid", "hinge", "ipo"),
        default="smooth_lower_bound",
    )
    parser.add_argument("--use-margin-schedule", action="store_true", default=True)
    parser.add_argument("--no-margin-schedule", dest="use_margin_schedule", action="store_false")
    parser.add_argument("--smpo-initial-margin", type=float, default=0.15)
    parser.add_argument("--smpo-target-margin", type=float, default=0.35)
    parser.add_argument(
        "--smpo-chosen-sft-ratio",
        type=float,
        default=MANDATORY_SMPO_CHOSEN_SFT_RATIO,
        help="Hard-asserted == 1.0 (any other value is rejected fail-closed!).",
    )
    parser.add_argument("--smpo-prompt-profile", choices=("P1", "P0", "mixed"), default="P1")
    parser.add_argument("--smpo-p1-ratio", type=float, default=0.5)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--max-pairs-per-record", type=int, default=3)
    parser.add_argument("--target-two-view-ratio", type=float, default=0.40)
    parser.add_argument("--include-t3-false-abstention", action="store_true", default=False)
    parser.add_argument("--include-open-abstain", action="store_true", default=False)
    parser.add_argument(
        "--absent-false-abstention-repeat",
        type=int,
        default=1,
        help="(smpo-stage2) Deterministic train-split repeat factor (>= 1) for absent_false_abstention pairs.",
    )
    parser.add_argument(
        "--smpo-min-log-prob",
        type=str,
        default="",
        help="(smpo-stage2) Optional override for Halo SMPOConfig.min_log_prob ('none' -> YAML null, or float < 0).",
    )
    parser.add_argument(
        "--smpo-lower-clip-percentile",
        type=str,
        default="",
        help="(smpo-stage2) Optional override for Halo SMPOConfig.lower_clip_percentile ('none' -> YAML null, or float in (0, 0.5]).",
    )
    parser.add_argument(
        "--smpo-pretokenize-answer-only",
        action="store_true",
        default=False,
        help=(
            "(smpo-stage2) Pre-prepare native Halo 1.3.0 VLM_SMPO_FEATURES with (B2) header in prompt_text and "
            "ONLY answer tokens + <turn|> (106) in chosen/rejected_input_ids (zero header/trailing-newline leak)."
        ),
    )
    parser.add_argument("--max-nl-delta-tokens", type=int, default=4)
    parser.add_argument("--replay-uri", default=DEFAULT_HF_REPLAY_URI)
    parser.add_argument("--tless-uri", default=DEFAULT_HF_TLESS_URI)
    parser.add_argument("--vqa-ocr-uri", default=DEFAULT_HF_VQA_OCR_URI)
    parser.add_argument("--artifact-repo-id", default=DEFAULT_PRIVATE_ARTIFACT_REPO)
    parser.add_argument("--path-in-repo", default="")
    parser.add_argument("--upload-drive", action="store_true")
    parser.add_argument("--drive-folder-id", default=GDRIVE_FOLDER_REPORTS)
    parser.add_argument("--drive-account", default=DEFAULT_GDRIVE_ACCOUNT)
    parser.add_argument("--hf-token", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--whitehalo-spec", default=WHITEHALO_PIN)
    parser.add_argument("--pytorch-index-url", default=PYTORCH_CU130_INDEX_URL)
    parser.add_argument("--skip-pip-bootstrap", action="store_true")
    parser.add_argument("--wsl-distro", default=DEFAULT_WSL_DISTRO)
    parser.add_argument("--colab-home", default=DEFAULT_COLAB_HOME)
    parser.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)
    parser.add_argument("--no-wsl", action="store_true")
    parser.add_argument("--provision-timeout-sec", type=float, default=180.0)
    parser.add_argument("--provision-retries", type=int, default=2)
    parser.add_argument(
        "--alloc-rounds",
        type=int,
        default=1,
        help="Number of alternating rounds over --gpu-order (e.g. A100-hm <-> H100-std) before failing.",
    )
    parser.add_argument("--exec-timeout-sec", type=float, default=14400.0)
    parser.add_argument("--dry-run", action="store_true")
    ns = parser.parse_args(argv)
    if ns.learning_rate is None:
        ns.learning_rate = 5.0e-6 if ns.job == "smpo-stage2" else 2.0e-5
    if ns.num_train_epochs is None:
        ns.num_train_epochs = 1.0 if ns.job == "smpo-stage2" else 2.0
    if ns.max_length is None:
        ns.max_length = 4096 if ns.job == "smpo-stage2" else 3072
    if ns.train_size is None:
        ns.train_size = 0 if ns.job == "arm-h" else 2000
    if ns.allow_nl_modes is None:
        ns.allow_nl_modes = ns.job in ("arm-h", "smpo-stage2")
    if ns.lambdas is None:
        ns.lambdas = "0.5,0.75,1.0" if ns.job == "smpo-stage2" else "0.7,0.85,1.0"
    if ns.primary_lambda is None:
        preferred_lam = 0.75 if ns.job == "smpo-stage2" else 0.85
        try:
            raw_toks = [float(t.strip()) for t in str(ns.lambdas).replace(",", " ").split() if t.strip()]
            parsed_lams = sorted({x for x in raw_toks if math.isfinite(x) and 0.0 < x <= 1.0})
        except ValueError:
            parsed_lams = []
        if parsed_lams and any(math.isclose(x, preferred_lam, abs_tol=1.0e-9) for x in parsed_lams):
            ns.primary_lambda = preferred_lam
        elif parsed_lams:
            ns.primary_lambda = parsed_lams[len(parsed_lams) // 2]
        else:
            ns.primary_lambda = preferred_lam
    return ns


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    res = launch_v5_job_colab(args, repo_root=repo_root)
    sys.stdout.write(json.dumps(res, indent=2, sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
