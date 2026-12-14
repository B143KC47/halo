#!/usr/bin/env python3
"""Standalone fast `--max-steps 32` multimodal (`0/1/2`-image) LoRA SFT + WiSE-FT 0.85 + 20-item T-LESS smoke runner.

Skips redundant Base frontier reruns (`v5_base_frontier_02` is already pre-staged on private HF) and validates the
entire live training -> merge -> WiSE-FT -> eval path end-to-end on 1x 80GB+ GPU (`H100 -> A100 -> G4`):
  1. Packs real `0`-image (text replay), `1`-image (Run 09 / clean_vqa / real), and `2`-image (Run 09 / HB-LM)
     rows into a Halo 1.3.0 VLM `DatasetDict` (asserting strictly non-zero counts for 0, 1, AND 2 images!).
  2. Prepares pinned `560`-soft-token `google/gemma-4-26B-A4B-it` (`4d7ae4984b7db7de8f8457170b3f1a419ee76d52`).
  3. Runs pre-SFT Halo 1.3.0 preflight (`560`/`1120` token probes + LM-only `q/k/v/o_proj` LoRA freeze check).
  4. Runs `halo launch sft` for `--max-steps 32` (`lora_r=16`, `q/k/v/o_proj`).
  5. Verifies post-SFT adapter: strict LM-only `validate_trainable_parameter_names` AND
     `verify_pilot_artifacts.py adapter-check --base-dir ... --expected-rank 16 --require-trained` (`lora_A`+`lora_B`).
  6. Runs streaming PEFT merge + untouched-shard deduplication + `vision-hash`.
  7. Builds `WiSE-FT lambda=0.85` checkpoint and verifies BIT-IDENTICAL frozen vision/projector SHA-256 parity +
     `560`-token `processor_config.json` parity against `model_560`.
  8. Runs 20-item stratified `T-LESS` (`--closed-loop`) + `eval_trace.py` scorer smoke on `WiSE-FT 0.85`.
  9. Purges heavy merged/`WiSE-FT` checkpoints, recursively sanitizes logs/reports, and uploads compact adapter +
     reports directly to **PRIVATE** HF `BlackCat1337/gemma-trace-v5-private` (`private=True`).
"""

from __future__ import annotations

import argparse
import base64
import importlib
import json
import math
import os
import random
import re
import secrets
import shutil
import sys
import tarfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from gemma_trace.train.colab_train_eval import (
    ALLOWED_LORA_TARGET_MODULES,
    DEFAULT_COLAB_BIN,
    DEFAULT_COLAB_HOME,
    DEFAULT_GPU_FALLBACK_ORDER,
    DEFAULT_ISOLATED_CONFIG_SUBDIR,
    DEFAULT_MIN_VRAM_GB,
    DEFAULT_PRIMARY_WISE_FT_LAMBDA,
    DEFAULT_WSL_DISTRO,
    EXPECTED_SOFT_TOKENS,
    PINNED_MODEL_ID,
    PINNED_REVISION,
    PYTORCH_CU130_INDEX_URL,
    REMOTE_WORKSPACE,
    SFT_CONFIG_RELPATH,
    WHITEHALO_PIN,
    ColabCLIClient,
    _remove_dir_without_following_symlinks,
    open_colab_gpu_session_with_fallback,
    pack_train_workspace_bundle,
    parse_gpu_fallback_order,
    resolve_sft_model_and_template,
    restore_upstream_adapter_metadata,
    validate_trainable_parameter_names,
)
from gemma_trace.train.hf_jobs_train_eval import (
    DEFAULT_ARTIFACT_REPO_TYPE,
    DEFAULT_HF_USER,
    _build_preflight_python_snippet,
    _deduplicate_merged_shards,
    _query_gpu_mem_mb,
    _read_stored_hf_cli_token,
    _run_stage_cmd,
    _stage_compact_upload_dir,
    _stage_hf_or_local_or_gdrive_input,
    redact_hf_text,
    upload_artifacts_to_private_hf_repo,
    validate_private_repo_id,
)

__all__ = [
    "DEFAULT_PRIVATE_ARTIFACT_REPO",
    "DEFAULT_SMOKE_GRAD_ACCUM",
    "DEFAULT_SMOKE_LAMBDA",
    "DEFAULT_SMOKE_MAX_STEPS",
    "DEFAULT_SMOKE_MIN_DISK_GB",
    "DEFAULT_SMOKE_PER_DEVICE_BS",
    "DEFAULT_SMOKE_TLESS_ITEMS",
    "SMOKE_32_MARKER",
    "build_colab_smoke_bootstrap_script",
    "build_smoke_run09_tarball",
    "execute_smoke_32_remote",
    "launch_smoke_32_colab",
    "main",
    "pack_multimodal_smoke_dataset",
    "parse_args",
    "resolve_record_image_path",
    "slice_stratified_tless_jsonl",
    "verify_tless_smoke_report",
]

DEFAULT_PRIVATE_ARTIFACT_REPO = f"{DEFAULT_HF_USER}/gemma-trace-v5-private"
DEFAULT_HF_HB_LM_URI = f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/bop/hb_lm_train_anchor.tar.gz"
DEFAULT_HF_REPLAY_URI = (
    f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/v5_vqa/concise_replay_400_clean_v2.tar.gz"
)
DEFAULT_HF_TLESS_URI = f"hf://datasets/{DEFAULT_PRIVATE_ARTIFACT_REPO}/inputs/bop/tless_real_val.tar.gz"
DEFAULT_SMOKE_MAX_STEPS = 32
DEFAULT_SMOKE_PER_DEVICE_BS = 1
DEFAULT_SMOKE_GRAD_ACCUM = 4
DEFAULT_SMOKE_LAMBDA = DEFAULT_PRIMARY_WISE_FT_LAMBDA  # 0.85
DEFAULT_SMOKE_TLESS_ITEMS = 20
DEFAULT_SMOKE_MIN_DISK_GB = 155.0
SMOKE_32_MARKER = "__TRACE_SMOKE_32_JSON__:"


def resolve_record_image_path(raw_ref: Any, base_dir: Path) -> Path:
    """Resolve an image path from standard factory/BOP layouts OR flattened `review_pngs/<fam>__<file>.png`."""
    ref_str = str(raw_ref or "").strip()
    if not ref_str:
        raise FileNotFoundError(f"Empty image reference under {base_dir}")
    p = Path(ref_str)
    if p.is_absolute():
        return p

    norm_parts = [part for part in ref_str.replace("\\", "/").split("/") if part and part != "."]
    candidates: list[Path] = [
        base_dir / p,
        base_dir.parent / p,
        base_dir.parent.parent / p,
    ]
    # Run 09 / Run 10 launch-check bundles flatten `families/<fam_id>/<fname>.png` -> `review_pngs/<fam_id>__<fname>.png`.
    if len(norm_parts) >= 2:
        flat_name = f"{norm_parts[-2]}__{norm_parts[-1]}"
        candidates.extend(
            [
                base_dir / "review_pngs" / flat_name,
                base_dir.parent / "review_pngs" / flat_name,
                base_dir / flat_name,
            ]
        )
    if norm_parts:
        candidates.append(base_dir / "review_pngs" / norm_parts[-1])

    for cand in candidates:
        if cand.is_file():
            return cand
    return base_dir / p


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON at {path}:{line_no}: {exc}") from exc
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _extract_texts(row: Mapping[str, Any]) -> tuple[str, str]:
    msgs = row.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        u_msg = next((m for m in msgs if isinstance(m, Mapping) and m.get("role") == "user"), None)
        a_msg = next((m for m in reversed(msgs) if isinstance(m, Mapping) and m.get("role") == "assistant"), None)
        if u_msg is not None and a_msg is not None:
            uc = u_msg.get("content", "")
            u_txt = (
                "\n".join(str(p.get("text", "")) for p in uc if isinstance(p, Mapping) and p.get("type") == "text")
                if isinstance(uc, list)
                else str(uc)
            ).strip()
            ac = a_msg.get("content", "")
            a_txt = (
                "\n".join(str(p.get("text", "")) for p in ac if isinstance(p, Mapping) and p.get("type") == "text")
                if isinstance(ac, list)
                else str(ac)
            ).strip()
            if u_txt and a_txt:
                return u_txt, a_txt
    u_txt = str(row.get("question") or row.get("prompt") or row.get("prompt_text") or "").strip()
    a_txt = str(row.get("answer") or row.get("answer_text") or row.get("completion") or "").strip()
    if not u_txt or not a_txt:
        raise ValueError(f"Smoke row {row.get('id')!r} missing user/assistant text")
    return u_txt, a_txt


def _build_vlm_messages(num_images: int, user_text: str, assistant_text: str) -> list[dict[str, Any]]:
    user_content: list[dict[str, Any]] = [{"type": "image"} for _ in range(num_images)]
    user_content.append({"type": "text", "text": user_text})
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
    ]


def _load_smoke_pool(
    jsonl_path: Path,
    *,
    source_pool: str,
    max_take: int | None = None,
) -> list[dict[str, Any]]:
    pil_image_mod = importlib.import_module("PIL.Image")
    pil_ops_mod = importlib.import_module("PIL.ImageOps")
    base_dir = jsonl_path.parent
    raw_rows = _read_jsonl(jsonl_path)
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(raw_rows):
        raw_imgs = row.get("images")
        if raw_imgs is None and row.get("image"):
            raw_imgs = [row["image"]]
        refs = [r for r in (raw_imgs or []) if r is not None and str(r).strip()]
        if len(refs) > 2:
            continue
        resolved_paths: list[Path] = []
        missing = False
        for ref in refs:
            rp = resolve_record_image_path(ref, base_dir)
            if not rp.is_file():
                missing = True
                break
            resolved_paths.append(rp)
        if missing:
            continue
        try:
            u_txt, a_txt = _extract_texts(row)
        except ValueError:
            continue
        pil_imgs: list[Any] = []
        bad_img = False
        for rp in resolved_paths:
            try:
                with pil_image_mod.open(rp) as opened:
                    pil_imgs.append(pil_ops_mod.exif_transpose(opened).convert("RGB"))
            except Exception:
                bad_img = True
                break
        if bad_img:
            continue
        n_imgs = len(pil_imgs)
        out.append(
            {
                "id": str(row.get("id") or f"{source_pool}_{idx:04d}"),
                "source_pool": source_pool,
                "task_family": str(row.get("task_family") or ("replay" if source_pool == "replay" else "T1")),
                "mode": str(row.get("mode") or ("replay" if source_pool == "replay" else "inspect")),
                "num_images": n_imgs,
                "image_paths": [str(rp.resolve()) for rp in resolved_paths],
                "pil_images": pil_imgs,
                "messages": _build_vlm_messages(n_imgs, u_txt, a_txt),
            }
        )
        if max_take is not None and len(out) >= max_take:
            break
    return out


def slice_stratified_tless_jsonl(
    tless_jsonl: Path,
    output_jsonl: Path,
    *,
    max_items: int = DEFAULT_SMOKE_TLESS_ITEMS,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically slice `max_items` stratified T-LESS rows rewriting image paths to resolved files."""
    if max_items <= 0:
        raise ValueError(f"max_items must be positive, got {max_items}")
    base_dir = tless_jsonl.parent
    raw_rows = _read_jsonl(tless_jsonl)
    if not raw_rows:
        raise ValueError(f"T-LESS JSONL is empty: {tless_jsonl}")

    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        key = (str(row.get("task_family") or "UNK"), str(row.get("mode") or "UNK"))
        buckets[key].append(row)

    rng = random.Random(seed)
    sorted_keys = sorted(buckets)
    for k in sorted_keys:
        buckets[k].sort(key=lambda r: str(r.get("id") or ""))
        rng.shuffle(buckets[k])

    selected: list[dict[str, Any]] = []
    target = min(int(max_items), len(raw_rows))
    cursor = dict.fromkeys(sorted_keys, 0)
    while len(selected) < target:
        progressed = False
        for k in sorted_keys:
            if len(selected) >= target:
                break
            c_idx = cursor[k]
            if c_idx < len(buckets[k]):
                selected.append(dict(buckets[k][c_idx]))
                cursor[k] = c_idx + 1
                progressed = True
        if not progressed:
            break

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    by_task: dict[str, int] = defaultdict(int)
    by_mode: dict[str, int] = defaultdict(int)
    with output_jsonl.open("w", encoding="utf-8") as fh:
        for row in selected:
            raw_imgs = row.get("images")
            if isinstance(raw_imgs, list):
                resolved_imgs = []
                for ref in raw_imgs:
                    rp = resolve_record_image_path(ref, base_dir)
                    if not rp.is_file():
                        raise FileNotFoundError(f"T-LESS smoke item {row.get('id')!r} missing image {ref!r} -> {rp}")
                    resolved_imgs.append(str(rp.resolve()))
                row["images"] = resolved_imgs
            elif row.get("image"):
                rp = resolve_record_image_path(row["image"], base_dir)
                if not rp.is_file():
                    raise FileNotFoundError(f"T-LESS smoke item {row.get('id')!r} missing image -> {rp}")
                row["image"] = str(rp.resolve())
            raw_views = row.get("view_images")
            if isinstance(raw_views, dict):
                row["view_images"] = {
                    str(vk): str(resolve_record_image_path(vv, base_dir).resolve())
                    for vk, vv in raw_views.items()
                    if vv
                }
            raw_step2 = row.get("step2_outcomes")
            if isinstance(raw_step2, dict):
                fixed_s2: dict[str, Any] = {}
                for ak, ov in raw_step2.items():
                    if isinstance(ov, dict) and ov.get("image"):
                        cp = dict(ov)
                        cp["image"] = str(resolve_record_image_path(ov["image"], base_dir).resolve())
                        fixed_s2[str(ak)] = cp
                    else:
                        fixed_s2[str(ak)] = ov
                row["step2_outcomes"] = fixed_s2
            by_task[str(row.get("task_family") or "UNK")] += 1
            by_mode[str(row.get("mode") or "UNK")] += 1
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "source_jsonl": str(tless_jsonl),
        "output_jsonl": str(output_jsonl),
        "n_items": len(selected),
        "by_task_family": dict(sorted(by_task.items())),
        "by_mode": dict(sorted(by_mode.items())),
    }


def pack_multimodal_smoke_dataset(
    *,
    output_dir: Path,
    synth_jsonl: Path | None = None,
    real_anchor_jsonl: Path | None = None,
    replay_jsonl: Path | None = None,
    tless_jsonl: Path | None = None,
    target_train_rows: int = 128,
    tless_max_items: int = DEFAULT_SMOKE_TLESS_ITEMS,
    seed: int = 42,
) -> dict[str, Any]:
    """Pack a Halo 1.3.0 VLM `DatasetDict` guaranteed to mix real `0`-, `1`-, and `2`-image rows."""
    ds_mod = importlib.import_module("datasets")
    dataset_cls = ds_mod.Dataset
    dataset_dict_cls = ds_mod.DatasetDict
    hf_image_cls = ds_mod.Image
    hf_seq_cls = ds_mod.Sequence

    pools: list[dict[str, Any]] = []
    source_counts_raw: dict[str, int] = {}
    for label, path in (
        ("synth_run09", synth_jsonl),
        ("real_hb_lm", real_anchor_jsonl),
        ("replay", replay_jsonl),
    ):
        if path is None:
            continue
        if not path.is_file():
            raise FileNotFoundError(f"Smoke input JSONL not found for {label}: {path}")
        loaded = _load_smoke_pool(path, source_pool=label)
        source_counts_raw[label] = len(loaded)
        pools.extend(loaded)

    by_n_imgs: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: []}
    for row in pools:
        n_im = int(row["num_images"])
        if n_im in by_n_imgs:
            by_n_imgs[n_im].append(row)

    missing_buckets = [k for k in (0, 1, 2) if not by_n_imgs[k]]
    if missing_buckets:
        raise ValueError(
            f"Multimodal smoke pack requires non-zero 0-, 1-, and 2-image rows; missing counts for {missing_buckets} "
            f"(available: {{0: {len(by_n_imgs[0])}, 1: {len(by_n_imgs[1])}, 2: {len(by_n_imgs[2])}}}, "
            f"raw_pools={source_counts_raw})"
        )

    rng = random.Random(seed)
    for k in (0, 1, 2):
        by_n_imgs[k].sort(key=lambda r: (r["source_pool"], r["id"]))
        rng.shuffle(by_n_imgs[k])

    n_target = max(6, int(target_train_rows))
    # Interleave 0-image, 1-image, and 2-image rows in balanced round-robin so every mini-batch/grad-accum window
    # exercises mixed multimodal collation (`0/1/2` images per sequence)!
    selected_rows: list[dict[str, Any]] = []
    cursors = {0: 0, 1: 0, 2: 0}
    # Balanced ratio: 25% 0-image, 37.5% 1-image, 37.5% 2-image via repeating pattern (0, 1, 2, 1, 2, 0, 1, 2)
    pattern = (0, 1, 2, 1, 2, 0, 1, 2)
    for step_i in range(n_target):
        k = pattern[step_i % len(pattern)]
        bucket = by_n_imgs[k]
        base_row = bucket[cursors[k] % len(bucket)]
        rep_idx = cursors[k] // len(bucket)
        cursors[k] += 1
        row_id = base_row["id"] if rep_idx == 0 else f"{base_row['id']}__rep{rep_idx}"
        selected_rows.append({**base_row, "id": row_id})

    # Tiny 6-row deterministic test split containing 2 rows each of 0, 1, and 2 images.
    test_rows = [
        {**by_n_imgs[k][i % len(by_n_imgs[k])], "id": f"smoke_test_{k}img_{i}"} for k in (0, 1, 2) for i in range(2)
    ]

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
                    "num_images": n_imgs,
                    "images": r["pil_images"],
                    "messages": r["messages"],
                }
            )
        ds = dataset_cls.from_list(payload)
        return ds.cast_column("images", hf_seq_cls(hf_image_cls()))

    output_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = output_dir / "hf_dataset"
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    dataset_dict_cls({"train": _to_hf(selected_rows), "test": _to_hf(test_rows)}).save_to_disk(str(hf_dir))

    rec_jsonl = output_dir / "smoke_train_records.jsonl"
    with rec_jsonl.open("w", encoding="utf-8") as fh:
        for r in selected_rows:
            fh.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "source_pool": r["source_pool"],
                        "task_family": r["task_family"],
                        "mode": r["mode"],
                        "num_images": r["num_images"],
                        "images": r["image_paths"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    hist_train = {str(k): sum(1 for r in selected_rows if r["num_images"] == k) for k in (0, 1, 2)}
    hist_unique = {str(k): len(by_n_imgs[k]) for k in (0, 1, 2)}
    by_pool: dict[str, int] = defaultdict(int)
    for r in selected_rows:
        by_pool[r["source_pool"]] += 1

    tless_info: dict[str, Any] | None = None
    if tless_jsonl is not None:
        if not tless_jsonl.is_file():
            raise FileNotFoundError(f"T-LESS JSONL not found: {tless_jsonl}")
        tless_info = slice_stratified_tless_jsonl(
            tless_jsonl,
            output_dir / f"tless_smoke_{int(tless_max_items)}.jsonl",
            max_items=int(tless_max_items),
            seed=seed,
        )

    manifest = {
        "schema_version": "trace-v5-smoke-32-pack-v1",
        "seed": int(seed),
        "hf_dataset_dir": str(hf_dir),
        "smoke_train_records_jsonl": str(rec_jsonl),
        "train_rows": len(selected_rows),
        "test_rows": len(test_rows),
        "raw_pool_counts": source_counts_raw,
        "unique_rows_by_num_images": hist_unique,
        "train_rows_by_num_images": hist_train,
        "train_rows_by_source_pool": dict(sorted(by_pool.items())),
        "all_012_image_counts_present": all(hist_train[str(k)] > 0 for k in (0, 1, 2)),
        "tless_smoke_slice": tless_info,
    }
    (output_dir / "smoke_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_tless_smoke_report(eval_obj: Mapping[str, Any], *, expected_items: int) -> dict[str, Any]:
    """Validate real `eval_trace.py` JSON output & extract finite scorer metrics for the 20-item T-LESS smoke."""
    per_seed = eval_obj.get("per_seed_metrics")
    if not isinstance(per_seed, Mapping) or not per_seed:
        raise AssertionError("T-LESS smoke report missing non-empty `per_seed_metrics`")
    first_seed = sorted(per_seed)[0]
    metrics = per_seed[first_seed]
    if not isinstance(metrics, Mapping):
        raise AssertionError(f"Malformed metrics block for seed {first_seed!r}")
    n_items = int(metrics.get("n_items") or 0)
    if n_items != int(expected_items):
        raise AssertionError(f"T-LESS smoke expected n_items={expected_items}, got {n_items}")
    acc = float(metrics["item_accuracy"])
    if not math.isfinite(acc) or not (0.0 <= acc <= 100.0):
        raise AssertionError(f"Invalid T-LESS smoke item_accuracy={acc!r}")
    cl_eps = eval_obj.get("closed_loop_executed_episodes")
    if cl_eps is None:
        cl_eps = metrics.get("closed_loop_executed_episodes")
    return {
        "seed": first_seed,
        "n_items": n_items,
        "item_accuracy": acc,
        "t2_t3_scene_macro_pct": metrics.get("t2_t3_scene_macro_pct"),
        "U_plus_pct": metrics.get("U_plus_pct"),
        "F_plus_pct": metrics.get("F_plus_pct"),
        "invalid_output_rate_pct": metrics.get("invalid_output_rate_pct"),
        "closed_loop_executed_episodes": int(cl_eps or 0),
        "scorer_verified": True,
    }


def _assert_vision_hash_match(base_vh: Mapping[str, Any], cand_vh: Mapping[str, Any], label: str) -> str:
    """Assert bit-identical frozen vision/projector SHA-256 manifest between base and merged/WiSE-FT checkpoints."""
    if cand_vh.get("matched") is False or cand_vh.get("vision_frozen_verified") is False:
        raise AssertionError(f"Frozen vision-hash FAILED for {label}: {cand_vh}")
    if base_vh.get("matched") is False or base_vh.get("vision_frozen_verified") is False:
        raise AssertionError(f"Base frozen vision-hash FAILED for {label}: {base_vh}")
    cand_inner_base = str(cand_vh.get("base_manifest_sha256") or "")
    cand_inner_merged = str(cand_vh.get("merged_manifest_sha256") or "")
    if cand_inner_base and cand_inner_merged and cand_inner_base != cand_inner_merged:
        raise AssertionError(
            f"Frozen vision SHA-256 drifted inside {label}: merged={cand_inner_merged} != base={cand_inner_base}"
        )
    if base_vh is cand_vh and not (cand_inner_base and cand_inner_merged):
        raise AssertionError(
            f"Refusing self-comparison for {label}: pass distinct base_vh and cand_vh "
            f"(or a report containing both base_manifest_sha256 and merged_manifest_sha256): {cand_vh}"
        )
    base_sha = str(base_vh.get("base_manifest_sha256") or base_vh.get("manifest_sha256") or "")
    cand_sha = str(cand_vh.get("merged_manifest_sha256") or cand_vh.get("manifest_sha256") or "")
    if not base_sha or not cand_sha:
        raise AssertionError(f"Missing frozen vision SHA-256 field on {label}: base={base_vh!r}, cand={cand_vh!r}")
    if base_sha != cand_sha:
        raise AssertionError(f"Frozen vision SHA-256 mismatch on {label}: {cand_sha} != {base_sha}")
    return cand_sha


def build_smoke_run09_tarball(run09_dir: Path, out_tar: Path) -> dict[str, Any]:
    """Pack compact Run 09/10 `records.jsonl` + `review_pngs/*.png` into a single tarball for fast VM upload."""
    rec_path = run09_dir / "records.jsonl"
    png_dir = run09_dir / "review_pngs"
    if not rec_path.is_file():
        raise FileNotFoundError(f"Missing Run 09 records.jsonl: {rec_path}")
    if not png_dir.is_dir():
        raise FileNotFoundError(f"Missing Run 09 review_pngs dir: {png_dir}")
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    png_files = sorted(p for p in png_dir.glob("*.png") if p.is_file())
    if not png_files:
        raise FileNotFoundError(f"No PNGs found in {png_dir}")
    with tarfile.open(out_tar, mode="w:gz") as tf:
        tf.add(rec_path, arcname="records.jsonl")
        for pf in png_files:
            tf.add(pf, arcname=f"review_pngs/{pf.name}")
    return {
        "tar_path": str(out_tar),
        "bytes": out_tar.stat().st_size,
        "png_count": len(png_files),
        "source_dir": str(run09_dir),
    }


def _heartbeat(msg: str) -> None:
    sys.stdout.write(f"[smoke32] {msg}\n")
    sys.stdout.flush()


def _build_multimodal_012_preflight_snippet() -> str:
    """Extend Halo container preflight with 2-image (`1120` soft tokens), 0/1/2 collation, & decoded label inspect.

    Samples up to 2 rows per image-count bucket (`0, 1, 2`) before calling `prepare_vlm_dataset` so preflight
    finishes in ~10s instead of 15–30 min on 1k–2k image rows (`sft.py` still prepares 100% of rows immediately after).
    """
    base = _build_preflight_python_snippet()
    sample_patch_target = "raw = load_from_disk(ds_dir)\n"
    if sample_patch_target not in base:
        raise RuntimeError(
            f"Expected anchor {sample_patch_target!r} inside _build_preflight_python_snippet() for 0/1/2 sampling"
        )
    sample_patch_repl = (
        "raw_full = load_from_disk(ds_dir)\n"
        "_full_train_len = len(raw_full['train'])\n"
        "_bucket_idxs = {0: [], 1: [], 2: []}\n"
        "_img_col = raw_full['train'].data.column('images')\n"
        "for _i in range(_full_train_len):\n"
        "    _cell = _img_col[_i]\n"
        "    _is_valid = getattr(_cell, 'is_valid', True)\n"
        "    if _cell is None or _is_valid is False:\n"
        "        _ni = 0\n"
        "    else:\n"
        "        _ni = len(_cell)\n"
        "    assert _ni <= 2, f'Unexpected image count {_ni} > 2 at train row {_i}'\n"
        "    if _ni in _bucket_idxs and len(_bucket_idxs[_ni]) < 2:\n"
        "        _bucket_idxs[_ni].append(_i)\n"
        "_sel = sorted(_idx for _vs in _bucket_idxs.values() for _idx in _vs)\n"
        "from datasets import DatasetDict as _DD\n"
        "raw = _DD({'train': raw_full['train'].select(_sel), "
        "'test': raw_full['test'].select(range(min(1, len(raw_full['test']))))})\n"
    )
    base = base.replace(sample_patch_target, sample_patch_repl, 1)
    extra = (
        "probe_txt_2 = processor.apply_chat_template("
        "[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'image'}, {'type': 'text', 'text': 'Probe 2.'}]}], "
        "tokenize=False, add_generation_prompt=True)\n"
        "probe_enc_2 = processor(text=[probe_txt_2], images=[[probe_img, probe_img]], "
        "return_tensors='pt', add_special_tokens=False)\n"
        "probe_tokens_2 = int((probe_enc_2['input_ids'][0] == img_tok_id).sum().item())\n"
        "assert probe_tokens_2 == 1120, f'Expected exact 1120 tokens for 2 images, got {probe_tokens_2}'\n"
        "row_2 = next((r for r in train_ds if len(r['images']) == 2), None)\n"
        "assert row_2 is not None, 'Smoke dataset must contain at least one 2-image row'\n"
        "b_012 = collator([row_2, row_1, row_0])\n"
        "_img_counts_012 = [int((_ids == img_tok_id).sum().item()) for _ids in b_012['input_ids']]\n"
        "_exp_per_img_2 = [int((processor(text=[probe_txt], images=[[im]], return_tensors='pt', "
        "add_special_tokens=False)['input_ids'][0] == img_tok_id).sum().item()) for im in row_2['images']]\n"
        "_exp_per_img_1 = [int((processor(text=[probe_txt], images=[[im]], return_tensors='pt', "
        "add_special_tokens=False)['input_ids'][0] == img_tok_id).sum().item()) for im in row_1['images']]\n"
        "assert len(_exp_per_img_2) == 2 and all(0 < _c <= 560 for _c in _exp_per_img_2), "
        "f'Unexpected per-image token counts for 2-img row (max_soft_tokens=560): {_exp_per_img_2}'\n"
        "assert len(_exp_per_img_1) == 1 and 0 < _exp_per_img_1[0] <= 560, "
        "f'Unexpected per-image token count for 1-img row (max_soft_tokens=560): {_exp_per_img_1}'\n"
        "_exp_counts_012 = [sum(_exp_per_img_2), _exp_per_img_1[0], 0]\n"
        "assert _img_counts_012 == _exp_counts_012, "
        "f'Expected aspect-exact image token counts {_exp_counts_012} (cap [1120, 560, 0]), got {_img_counts_012}'\n"
        "_unmasked_img_012 = [int(((_ids == img_tok_id) & (_lbl != -100)).sum().item()) "
        "for _ids, _lbl in zip(b_012['input_ids'], b_012['labels'])]\n"
        "assert all(_c == 0 for _c in _unmasked_img_012), "
        "f'Unmasked image tokens in 0/1/2-img batch labels: {_unmasked_img_012}'\n"
        "labels_012 = [int((lbl != -100).sum().item()) for lbl in b_012['labels']]\n"
        "assert all(c > 0 for c in labels_012), f'Zero trainable labels in 0/1/2-img batch: {labels_012}'\n"
        "_tok_dec = locals().get('tokenizer') or processor.tokenizer\n"
        "_ch_close_id = _tok_dec.convert_tokens_to_ids('<channel|>')\n"
        "_non_asst_ch_hits = 0\n"
        "_missing_asst_rows = 0\n"
        "_msg_col = raw_full['train'].data.column('messages')\n"
        "for _mi in range(_full_train_len):\n"
        "    _mcell = _msg_col[_mi]\n"
        "    _mlist = _mcell.as_py() if hasattr(_mcell, 'as_py') else _mcell\n"
        "    _has_asst = False\n"
        "    for _msg in (_mlist or []):\n"
        "        _role = str((_msg or {}).get('role') or '')\n"
        "        if _role == 'assistant':\n"
        "            _has_asst = True\n"
        "            continue\n"
        "        _c = (_msg or {}).get('content')\n"
        "        if isinstance(_c, str):\n"
        "            _parts = [_c]\n"
        "        elif isinstance(_c, list):\n"
        "            _parts = [str(_p.get('text') or '') for _p in _c if isinstance(_p, dict) and _p.get('text')]\n"
        "        else:\n"
        "            _parts = []\n"
        "        for _pt in _parts:\n"
        "            if '<channel|>' in _pt or (_ch_close_id is not None and int(_ch_close_id) >= 0 and int(_ch_close_id) in _tok_dec.encode(_pt, add_special_tokens=False)):\n"
        "                _non_asst_ch_hits += 1\n"
        "    if not _has_asst:\n"
        "        _missing_asst_rows += 1\n"
        "assert _non_asst_ch_hits == 0, f'Found {_non_asst_ch_hits} non-assistant message(s) containing <channel|> token!'\n"
        "assert _missing_asst_rows == 0, f'Found {_missing_asst_rows} train row(s) without an assistant turn!'\n"
        "from halo.data.vlm_render import _decode_message_fields\n"
        "def _clean_arrow_msgs(_ml):\n"
        "    _out = []\n"
        "    for _m in (_ml or []):\n"
        "        _md = {k: v for k, v in _decode_message_fields(_m).items() if v is not None}\n"
        "        _mc = _md.get('content')\n"
        "        if isinstance(_mc, list):\n"
        "            _md['content'] = [{k: v for k, v in _p.items() if v is not None} if isinstance(_p, dict) else _p for _p in _mc]\n"
        "        _out.append(_md)\n"
        "    return _out\n"
        "_rows_missing_marker = 0\n"
        "if sft_args.assistant_message_template == '<channel|>':\n"
        "    for _mi in range(_full_train_len):\n"
        "        _mlist = _msg_col[_mi].as_py() if hasattr(_msg_col[_mi], 'as_py') else _msg_col[_mi]\n"
        "        _rtxt = processor.apply_chat_template(_clean_arrow_msgs(_mlist), tokenize=False, add_generation_prompt=False)\n"
        "        if '<channel|>' not in _rtxt:\n"
        "            _rows_missing_marker += 1\n"
        "assert _rows_missing_marker == 0, f'{_rows_missing_marker} train row(s) missing <channel|> after template render!'\n"
        "_decoded_012 = []\n"
        "_b012_prefix_match = []\n"
        "_b012_upstream_prefix_match = []\n"
        "_upstream_dir = sys.argv[5] if len(sys.argv) > 5 else ''\n"
        "_upstream_jinja_p = Path(_upstream_dir) / 'chat_template.jinja' if _upstream_dir else None\n"
        "_upstream_jinja_str = _upstream_jinja_p.read_text(encoding='utf-8') if (_upstream_jinja_p and _upstream_jinja_p.is_file()) else None\n"
        "if sft_args.assistant_message_template == '<channel|>':\n"
        "    assert _upstream_jinja_str is not None, f'Expected upstream chat_template.jinja via argv[5] (got {_upstream_dir!r}) for <channel|> preflight!'\n"
        "_b012_rows = [row_2, row_1, row_0]\n"
        "for _bi in range(len(b_012['labels'])):\n"
        "    _ids = b_012['input_ids'][_bi].tolist()\n"
        "    _lbl = b_012['labels'][_bi].tolist()\n"
        "    _sup = [int(_t) for _t, _l in zip(_ids, _lbl) if int(_l) != -100]\n"
        "    if sft_args.assistant_message_template == '<channel|>' and _ch_close_id is not None and int(_ch_close_id) >= 0:\n"
        "        assert _sup and _sup[0] == int(_ch_close_id), f'Expected first supervised token <channel|> ({_ch_close_id}), got {_sup[:4]}'\n"
        "        assert len(_sup) >= 3, f'Supervised span must hold <channel|> + >=1 answer token + <turn|>, got {_sup}'\n"
        "        _rm = _clean_arrow_msgs(_b012_rows[_bi].get('history') or _b012_rows[_bi].get('messages') or [])\n"
        "        if len(_rm) >= 2 and _rm[-1].get('role') == 'assistant':\n"
        "            _inf_p = processor.apply_chat_template(_rm[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)\n"
        "            _tr_p = processor.apply_chat_template(_rm, tokenize=False, add_generation_prompt=False, enable_thinking=False)\n"
        "            _inf_ids = _tok_dec(_inf_p, add_special_tokens=False)['input_ids']\n"
        "            _tr_ids = _tok_dec(_tr_p, add_special_tokens=False)['input_ids']\n"
        "            _pm = _tr_ids[:len(_inf_ids)] == _inf_ids\n"
        "            assert _pm, f'b_012[{_bi}] train prefix != add_generation_prompt=True enable_thinking=False!'\n"
        "            _b012_prefix_match.append(True)\n"
        "            _n_asst = sum(1 for _m in _rm if _m.get('role') == 'assistant')\n"
        "            if _upstream_jinja_str is not None and _n_asst == 1:\n"
        "                _u_inf_p = processor.apply_chat_template(_rm[:-1], chat_template=_upstream_jinja_str, tokenize=False, add_generation_prompt=True, enable_thinking=False)\n"
        "                _u_inf_ids = _tok_dec(_u_inf_p, add_special_tokens=False)['input_ids']\n"
        "                assert _tr_ids[:len(_u_inf_ids)] == _u_inf_ids, f'b_012[{_bi}] train prefix != UPSTREAM chat_template.jinja inference prompt!'\n"
        "                _b012_upstream_prefix_match.append(True)\n"
        "    _decoded_012.append({'n_tokens': len(_sup), 'token_ids': _sup[:24], "
        "'text': _tok_dec.decode(_sup, skip_special_tokens=False)[:240]})\n"
        "res['train_rows'] = int(locals().get('_full_train_len', res.get('train_rows', len(train_ds))))\n"
        "res['preflight_sampled_rows'] = len(train_ds)\n"
        "res['assistant_message_template'] = sft_args.assistant_message_template\n"
        "res['non_assistant_channel_close_hits'] = _non_asst_ch_hits\n"
        "res['rows_missing_marker'] = _rows_missing_marker\n"
        "res['b012_inference_prefix_match'] = _b012_prefix_match\n"
        "res['b012_upstream_prefix_match'] = _b012_upstream_prefix_match\n"
        "res['probe_1120_tokens'] = probe_tokens_2\n"
        "res['mixed_012_image_tokens'] = _img_counts_012\n"
        "res['mixed_012_batch_labels'] = labels_012\n"
        "res['decoded_supervised_012'] = _decoded_012\n"
        "Path(out_json).write_text(json.dumps(res, indent=2) + chr(10), encoding='utf-8')\n"
    )
    return base + extra


def _extract_sft_loss_summary(adapter_dir: Path, log_path: Path) -> dict[str, Any]:
    """Extract first/last/min/mean loss + accuracy/grad_norm + non-finite counters from trainer_state or log."""
    losses: list[float] = []
    grad_norms: list[float] = []
    token_accs: list[float] = []
    entropies: list[float] = []
    non_finite_loss_count = 0
    non_finite_grad_norm_count = 0
    last_raw_loss_finite: bool | None = None
    unmasked_seen: int | None = None
    ts_path = adapter_dir / "trainer_state.json"
    global_step: int | None = None
    seen_any_loss = False
    if ts_path.is_file():
        try:
            ts = json.loads(ts_path.read_text(encoding="utf-8"))
            if ts.get("global_step") is not None:
                global_step = int(ts["global_step"])
            for entry in ts.get("log_history") or []:
                if not isinstance(entry, Mapping):
                    continue
                if "loss" in entry and entry["loss"] is not None:
                    val = float(entry["loss"])
                    seen_any_loss = True
                    if math.isfinite(val):
                        losses.append(val)
                        last_raw_loss_finite = True
                    else:
                        non_finite_loss_count += 1
                        last_raw_loss_finite = False
                if entry.get("grad_norm") is not None:
                    gn = float(entry["grad_norm"])
                    if math.isfinite(gn):
                        grad_norms.append(gn)
                    else:
                        non_finite_grad_norm_count += 1
                if entry.get("mean_token_accuracy") is not None:
                    ta = float(entry["mean_token_accuracy"])
                    if math.isfinite(ta):
                        token_accs.append(ta)
                if entry.get("entropy") is not None:
                    ent = float(entry["entropy"])
                    if math.isfinite(ent):
                        entropies.append(ent)
                if entry.get("num_unmasked_output_tokens_seen") is not None:
                    uv = float(entry["num_unmasked_output_tokens_seen"])
                    if math.isfinite(uv):
                        unmasked_seen = int(uv)
        except Exception:
            pass
    if not seen_any_loss and log_path.is_file():
        raw = log_path.read_text(encoding="utf-8", errors="replace")
        num_pat = r"['\"]?([+-]?(?:(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|nan|inf|infinity))['\"]?"
        for m in re.finditer(rf"['\"]loss['\"]\s*:\s*{num_pat}", raw, flags=re.IGNORECASE):
            val = float(m.group(1))
            if math.isfinite(val):
                losses.append(val)
                last_raw_loss_finite = True
            else:
                non_finite_loss_count += 1
                last_raw_loss_finite = False
        for m in re.finditer(rf"['\"]grad_norm['\"]\s*:\s*{num_pat}", raw, flags=re.IGNORECASE):
            gn = float(m.group(1))
            if math.isfinite(gn):
                grad_norms.append(gn)
            else:
                non_finite_grad_norm_count += 1
        for m in re.finditer(rf"['\"]mean_token_accuracy['\"]\s*:\s*{num_pat}", raw, flags=re.IGNORECASE):
            ta = float(m.group(1))
            if math.isfinite(ta):
                token_accs.append(ta)
        for m in re.finditer(rf"['\"]entropy['\"]\s*:\s*{num_pat}", raw, flags=re.IGNORECASE):
            ent = float(m.group(1))
            if math.isfinite(ent):
                entropies.append(ent)
        for m in re.finditer(rf"['\"]num_unmasked_output_tokens_seen['\"]\s*:\s*{num_pat}", raw, flags=re.IGNORECASE):
            uv = float(m.group(1))
            if math.isfinite(uv):
                unmasked_seen = int(uv)
    return {
        "global_step": global_step,
        "logged_loss_count": len(losses),
        "non_finite_loss_count": non_finite_loss_count,
        "non_finite_grad_norm_count": non_finite_grad_norm_count,
        "last_raw_loss_finite": last_raw_loss_finite,
        "first_loss": round(losses[0], 5) if losses else None,
        "last_loss": round(losses[-1], 5) if losses else None,
        "min_loss": round(min(losses), 5) if losses else None,
        "mean_loss": round(sum(losses) / len(losses), 5) if losses else None,
        "max_grad_norm": round(max(grad_norms), 4) if grad_norms else None,
        "first_token_acc": round(token_accs[0], 4) if token_accs else None,
        "last_token_acc": round(token_accs[-1], 4) if token_accs else None,
        "first_entropy": round(entropies[0], 4) if entropies else None,
        "last_entropy": round(entropies[-1], 4) if entropies else None,
        "num_unmasked_output_tokens_seen": unmasked_seen,
    }


def _extract_sample_predictions(eval_obj: Mapping[str, Any], *, limit: int = 4) -> list[dict[str, Any]]:
    """Extract compact non-empty decoded prediction previews for smoke sanity checking."""
    recs = eval_obj.get("records")
    if not isinstance(recs, list):
        psr = eval_obj.get("per_seed_records")
        if isinstance(psr, Mapping) and psr:
            first_key = sorted(psr.keys(), key=str)[0]
            recs = psr.get(first_key)
    if not isinstance(recs, list):
        return []
    out: list[dict[str, Any]] = []
    for r in recs[: max(0, int(limit))]:
        if not isinstance(r, Mapping):
            continue
        out.append(
            {
                "id": r.get("id"),
                "task_family": r.get("task_family"),
                "mode": r.get("mode"),
                "gold_answer": r.get("gold_answer") if r.get("gold_answer") is not None else r.get("gold_option"),
                "pred_answer": r.get("pred_answer") if r.get("pred_answer") is not None else r.get("pred_option"),
                "parse_ok": r.get("parse_ok"),
                "item_correct": r.get("item_correct"),
                "raw_reply": str(r.get("raw_reply") or "")[:200],
            }
        )
    return out


def _execute_smoke_32_body(
    spec: Mapping[str, Any],
    *,
    ws: Path,
    work_root: Path,
    data_root: Path,
    reports_dir: Path,
    logs_dir: Path,
    ckpt_root: Path,
    child_env: dict[str, str],
    artifact_repo_id: str,
    artifact_repo_type: str,
    report: dict[str, Any],
    save_summary: Any,
    t_global: float,
) -> dict[str, Any]:
    run_id = str(spec["run_id"])
    max_steps = int(spec.get("max_steps", DEFAULT_SMOKE_MAX_STEPS))
    per_dev_bs = int(spec.get("per_device_train_batch_size", DEFAULT_SMOKE_PER_DEVICE_BS))
    grad_accum = int(spec.get("gradient_accumulation_steps", DEFAULT_SMOKE_GRAD_ACCUM))
    wise_lam = float(spec.get("wise_ft_lambda", DEFAULT_SMOKE_LAMBDA))
    tless_items = int(spec.get("tless_max_items", DEFAULT_SMOKE_TLESS_ITEMS))
    expected_soft_tokens = int(spec.get("expected_soft_tokens", EXPECTED_SOFT_TOKENS))
    seed = int(spec.get("seed", 42))

    # 1. Hardware guard (VRAM & disk)
    gpu_snap = _query_gpu_mem_mb()
    if gpu_snap is None:
        raise RuntimeError("nvidia-smi detected no GPU in smoke_32_multimodal session")
    _, total_vram_mb = gpu_snap
    total_vram_gb = round(total_vram_mb / 1024.0, 2)
    min_vram_gb = float(spec.get("min_vram_gb", DEFAULT_MIN_VRAM_GB))
    min_disk_gb = float(spec.get("min_disk_gb", DEFAULT_SMOKE_MIN_DISK_GB))
    free_gb = round(shutil.disk_usage(work_root).free / (1024**3), 2)
    report["hardware"] = {
        "gpu_total_vram_gb": total_vram_gb,
        "min_vram_gb": min_vram_gb,
        "work_disk_free_gb_start": free_gb,
        "min_disk_gb": min_disk_gb,
    }
    _heartbeat(f"run_id={run_id} hardware: vram={total_vram_gb}GB free_disk={free_gb}GB")
    if total_vram_gb < min_vram_gb:
        raise RuntimeError(f"GPU VRAM {total_vram_gb:.1f} GB < required {min_vram_gb:.1f} GB")
    if free_gb < min_disk_gb:
        raise RuntimeError(f"Free disk {free_gb:.1f} GB < required {min_disk_gb:.1f} GB in {work_root}")
    save_summary()

    # 2. Stage real inputs (Run 09 synthetic, HB/LM real anchor, concise_replay_400, T-LESS-180)
    _heartbeat("stage 2/11: staging private HF & local inputs...")
    inputs_cfg = spec["inputs"]
    staged: dict[str, Path | None] = {}
    for key, pref in (
        ("synth_run09", ("records.jsonl",)),
        ("real_anchor", ("hb_lm_train_anchor.jsonl", "records.jsonl")),
        ("replay_jsonl", ("concise_replay_400.jsonl", "concise_replay.jsonl")),
        ("tless_val", ("tless_real_val.jsonl", "records.jsonl")),
    ):
        staged[key] = _stage_hf_or_local_or_gdrive_input(
            key,
            source=str(inputs_cfg.get(key, "") or ""),
            gdrive_id=str(inputs_cfg.get(f"{key}_gdrive_id", "") or ""),
            dst_dir=data_root / key,
            logs_dir=logs_dir,
            env=child_env,
            expect_dir=False,
            preferred_names=pref,
        )
    if staged["replay_jsonl"] is None:
        raise FileNotFoundError("Smoke runner requires `replay_jsonl` (for 0-image text + 1-image clean_vqa rows)")
    if staged["synth_run09"] is None and staged["real_anchor"] is None:
        raise FileNotFoundError("Smoke runner requires `synth_run09` and/or `real_anchor` for 1/2-image spatial rows")
    if staged["tless_val"] is None:
        raise FileNotFoundError("Smoke runner requires `tless_val` for the 20-item T-LESS scorer smoke")
    report["staged_inputs"] = {k: (str(v) if v is not None else None) for k, v in staged.items()}
    save_summary()

    # 3. Pack real 0/1/2-image multimodal smoke dataset + stratified 20-item T-LESS slice
    _heartbeat("stage 3/11: packing 0/1/2-image multimodal dataset + T-LESS smoke slice...")
    target_train_rows = int(spec.get("target_train_rows") or max(64, max_steps * per_dev_bs * grad_accum))
    pack_dir = work_root / "smoke_pack"
    pack_manifest = pack_multimodal_smoke_dataset(
        output_dir=pack_dir,
        synth_jsonl=staged["synth_run09"],
        real_anchor_jsonl=staged["real_anchor"],
        replay_jsonl=staged["replay_jsonl"],
        tless_jsonl=staged["tless_val"],
        target_train_rows=target_train_rows,
        tless_max_items=tless_items,
        seed=seed,
    )
    report["stages"]["pack_multimodal_smoke"] = pack_manifest
    hf_dataset_dir = Path(pack_manifest["hf_dataset_dir"])
    tless_smoke_jsonl = Path(pack_manifest["tless_smoke_slice"]["output_jsonl"])
    actual_tless_items = int(pack_manifest["tless_smoke_slice"]["n_items"])
    _heartbeat(
        f"packed train={pack_manifest['train_rows']} hist={pack_manifest['train_rows_by_num_images']} "
        f"tless_items={actual_tless_items}"
    )
    save_summary()

    # 4. Prepare pinned 560-token Gemma 4 26B-A4B-it snapshot (SKIP redundant Base frontier eval!)
    _heartbeat("stage 4/11: preparing pinned 560-soft-token Gemma 4 26B snapshot (skipping Base rerun)...")
    model_560 = Path(str(spec.get("model_560_dir") or "/tmp/gemma-4-26B-A4B-it-560"))
    prep_json = reports_dir / "01_prepare_560.json"
    report["stages"]["prepare_560"] = _run_stage_cmd(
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
            str(expected_soft_tokens),
            "--output-json",
            str(prep_json),
        ],
        logs_dir / "01_prepare_560.log",
        cwd=str(ws),
        env=child_env,
    )
    report["stages"]["prepare_560"]["manifest"] = json.loads(prep_json.read_text(encoding="utf-8"))
    _heartbeat(
        f"prepare_560 ok ({report['stages']['prepare_560']['seconds']}s, "
        f"free_disk={round(shutil.disk_usage(work_root).free / (1024**3), 2)}GB)"
    )
    save_summary()

    # 5. Write resolved SFT YAML (`--max-steps 32`, LM-only `q/k/v/o_proj` `r=16`) + run pre-SFT preflight
    base_cfg_path = ws / str(spec.get("sft_config_relpath") or SFT_CONFIG_RELPATH)
    cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    sft_out = ckpt_root / "sft_adapter"
    sft_tmpl_dir = work_root / "_gemma4_sft_tmpl"
    sft_model_dir, sft_marker_override, sft_tmpl_info = resolve_sft_model_and_template(
        model_560, sft_tmpl_dir, model_id=str(spec.get("model_id") or PINNED_MODEL_ID)
    )
    if sft_tmpl_info is not None:
        report["stages"]["prepare_gemma4_sft_template"] = sft_tmpl_info
        _heartbeat(f"using inference-aligned Gemma 4 SFT template ({sft_marker_override!r}) -> {sft_model_dir}")
    cfg["model_name_or_path"] = sft_model_dir.as_posix()
    if sft_marker_override is not None:
        cfg["assistant_message_template"] = sft_marker_override
    cfg["dataset"] = [hf_dataset_dir.as_posix()]
    cfg["output_dir"] = sft_out.as_posix()
    cfg["per_device_train_batch_size"] = per_dev_bs
    cfg["gradient_accumulation_steps"] = grad_accum
    cfg["max_length"] = int(spec.get("max_length", 3072))
    cfg["max_steps"] = max_steps
    cfg["num_train_epochs"] = 10
    cfg["save_strategy"] = "steps"
    cfg["save_steps"] = max_steps
    cfg["save_only_model"] = True
    cfg["dataloader_num_workers"] = 0
    cfg["logging_steps"] = 1
    cfg["seed"] = seed
    cfg["lora_r"] = 16
    cfg["lora_alpha"] = 32
    cfg["lora_target_modules"] = list(ALLOWED_LORA_TARGET_MODULES)
    cfg["report_to"] = "none"
    resolved_cfg = reports_dir / "02_resolved_smoke_32_sft.yaml"
    resolved_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    _heartbeat("stage 5/11: running Halo 1.3.0 preflight (560/1120 tokens + LM-only LoRA + 0/1/2 collation)...")
    preflight_json = reports_dir / "03_container_preflight.json"
    report["stages"]["preflight"] = _run_stage_cmd(
        [
            sys.executable,
            "-c",
            _build_multimodal_012_preflight_snippet(),
            str(sft_model_dir),
            str(hf_dataset_dir),
            str(resolved_cfg),
            str(preflight_json),
            str(model_560),
        ],
        logs_dir / "03_preflight.log",
        cwd=str(ws),
        env=child_env,
    )
    report["stages"]["preflight"]["result"] = json.loads(preflight_json.read_text(encoding="utf-8"))
    _heartbeat(f"preflight passed ({report['stages']['preflight']['seconds']}s)")
    save_summary()

    # 6. Run 32-step multimodal LoRA SFT via Halo 1.3.0 (mirrors colab_train_eval.py CLI resolution)
    halo_bin = shutil.which("halo")
    local_sft_script = ws / "scripts" / "training" / "sft.py"
    if halo_bin and local_sft_script.is_file():
        sft_cmd = [halo_bin, "launch", "sft", str(resolved_cfg), "-n", "1", "--root", str(ws)]
    elif local_sft_script.is_file():
        sft_cmd = [sys.executable, str(local_sft_script), str(resolved_cfg)]
    elif halo_bin:
        sft_cmd = [halo_bin, "launch", "sft", str(resolved_cfg), "-n", "1"]
    else:
        raise RuntimeError("Neither `halo` CLI nor bundled `scripts/training/sft.py` found")

    _heartbeat(f"stage 6/11: running {max_steps}-step multimodal LoRA SFT (bs={per_dev_bs}x{grad_accum})...")
    sft_log_path = logs_dir / "04_sft_train_32.log"
    report["stages"]["sft_train_32"] = _run_stage_cmd(
        sft_cmd,
        sft_log_path,
        cwd=str(ws),
        env=child_env,
    )
    if not (sft_out / "adapter_model.safetensors").exists():
        ckpts = sorted(sft_out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not ckpts:
            raise FileNotFoundError(f"No adapter_model.safetensors found in {sft_out}")
        final_adapter = ckpts[-1]
    else:
        final_adapter = sft_out
    report["stages"]["restore_upstream_adapter_metadata"] = restore_upstream_adapter_metadata(final_adapter, model_560)
    if sft_tmpl_info is not None:
        _remove_dir_without_following_symlinks(sft_tmpl_dir)
    report["sft_loss_summary"] = _extract_sft_loss_summary(final_adapter, sft_log_path)
    _heartbeat(
        f"sft_train_32 finished ({report['stages']['sft_train_32']['seconds']}s, "
        f"peak_vram_mb={report['stages']['sft_train_32'].get('peak_vram_mb')}, "
        f"loss={report['sft_loss_summary'].get('first_loss')}->{report['sft_loss_summary'].get('last_loss')})"
    )

    # 7. Strict post-SFT LM-only `q/k/v/o_proj` LoRA (`r=16`, `lora_A`+`lora_B`) verification
    _heartbeat("stage 7/11: verifying post-SFT LM-only LoRA adapter (r=16, --require-trained)...")
    st_mod = importlib.import_module("safetensors")
    with st_mod.safe_open(str(final_adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
        saved_keys = list(sf.keys())
    report["stages"]["post_sft_lm_only_guard"] = validate_trainable_parameter_names(saved_keys)

    adapter_check_json = reports_dir / "05_adapter_check.json"
    report["stages"]["adapter_check"] = _run_stage_cmd(
        [
            sys.executable,
            "gemma_trace/scripts/verify_pilot_artifacts.py",
            "adapter-check",
            "--adapter-dir",
            str(final_adapter),
            "--base-dir",
            str(model_560),
            "--expected-soft-tokens",
            str(expected_soft_tokens),
            "--expected-rank",
            "16",
            "--require-trained",
            "--output-json",
            str(adapter_check_json),
        ],
        logs_dir / "05_adapter_check.log",
        cwd=str(ws),
        env=child_env,
    )
    report["stages"]["adapter_check"]["result"] = json.loads(adapter_check_json.read_text(encoding="utf-8"))
    # Best-effort early backup of trained LoRA adapter + preflight decoded tokens + SFT loss log BEFORE merge.
    if artifact_repo_id:
        _heartbeat(f"early adapter backup -> private HF {artifact_repo_id}/runs/{run_id}...")
        save_summary()
        early_stage = _stage_compact_upload_dir(
            work_root / "early_adapter_stage",
            final_adapter=final_adapter,
            reports_dir=reports_dir,
            logs_dir=logs_dir,
        )
        try:
            report["stages"]["early_adapter_hf_upload"] = upload_artifacts_to_private_hf_repo(
                early_stage,
                repo_id=artifact_repo_id,
                path_in_repo=f"runs/{run_id}",
                repo_type=artifact_repo_type,
                commit_message=f"Early backup of trained 32-step smoke adapter for {run_id}",
            )
        except Exception as exc:
            _secrets = [
                v
                for v in (
                    os.environ.get("HF_TOKEN") or "",
                    os.environ.get("HUGGING_FACE_HUB_TOKEN") or "",
                    os.environ.get("HUGGINGFACE_HUB_TOKEN") or "",
                    _read_stored_hf_cli_token() or "",
                )
                if v.strip()
            ]
            safe_err = redact_hf_text(f"{type(exc).__name__}: {exc}", _secrets or None)
            report["stages"]["early_adapter_hf_upload"] = {"status": "warning", "error": safe_err}
            _heartbeat(f"WARN early adapter backup skipped ({safe_err}); continuing to merge/eval.")
        finally:
            shutil.rmtree(early_stage, ignore_errors=True)
    # Reclaim staged training dataset files before heavy streaming merge + WiSE-FT shards.
    shutil.rmtree(hf_dataset_dir, ignore_errors=True)
    for k_clean in ("synth_run09", "real_anchor", "replay_jsonl"):
        shutil.rmtree(data_root / k_clean, ignore_errors=True)
    save_summary()

    # 8. Streaming PEFT merge + processor copy + vision-hash + untouched-shard symlink dedup
    _heartbeat(
        f"stage 8/11: streaming PEFT merge (free_disk={round(shutil.disk_usage(work_root).free / (1024**3), 2)}GB)..."
    )
    merged_dir = work_root / "tmp_merged"
    wise_dir = work_root / "tmp_wise_ft_0p85"
    for d in (merged_dir, wise_dir):
        if d.exists():
            shutil.rmtree(d)

    report["stages"]["streaming_merge"] = _run_stage_cmd(
        [
            sys.executable,
            "scripts/after_training/merge_peft_adapters.py",
            "--adapter_dir",
            str(final_adapter),
            "--output_dir",
            str(merged_dir),
            "--streaming",
        ],
        logs_dir / "06_streaming_merge.log",
        cwd=str(ws),
        env=child_env,
    )
    for pf in model_560.iterdir():
        if pf.is_file() and pf.suffix in {".json", ".model", ".jinja"} and not pf.name.endswith(".index.json"):
            dst = merged_dir / pf.name
            if not dst.exists():
                shutil.copy2(pf, dst)

    vh_merged_json = reports_dir / "06b_vision_hash_merged.json"
    report["stages"]["vision_hash_merged"] = _run_stage_cmd(
        [
            sys.executable,
            "gemma_trace/scripts/verify_pilot_artifacts.py",
            "vision-hash",
            "--base-dir",
            str(model_560),
            "--merged-dir",
            str(merged_dir),
            "--output-json",
            str(vh_merged_json),
        ],
        logs_dir / "06b_vision_hash_merged.log",
        cwd=str(ws),
        env=child_env,
    )
    vh_merged_obj = json.loads(vh_merged_json.read_text(encoding="utf-8"))
    vh_base_obj = {
        "base_manifest_sha256": str(vh_merged_obj.get("base_manifest_sha256") or ""),
        "vision_frozen_verified": vh_merged_obj.get("vision_frozen_verified"),
        "matched": vh_merged_obj.get("matched"),
    }
    merged_sha = _assert_vision_hash_match(vh_base_obj, vh_merged_obj, "merged")
    report["stages"]["vision_hash_merged"]["result"] = vh_merged_obj
    report["stages"]["deduplicate_merged_shards"] = _deduplicate_merged_shards(model_560, merged_dir)
    save_summary()

    # 9. WiSE-FT lambda=0.85 exact linear merge + frozen vision/projector SHA-256 parity + 560 processor parity
    _heartbeat(
        f"stage 9/11: building WiSE-FT lambda={wise_lam} "
        f"(free_disk={round(shutil.disk_usage(work_root).free / (1024**3), 2)}GB)..."
    )
    wise_manifest_json = reports_dir / "07_wise_ft_0p85_manifest.json"
    report["stages"]["wise_ft_merge_0p85"] = _run_stage_cmd(
        [
            sys.executable,
            "gemma_trace/train/wise_ft_merge.py",
            "--base-dir",
            str(model_560),
            "--merged-dir",
            str(merged_dir),
            "--output-dir",
            str(wise_dir),
            "--lambda",
            str(wise_lam),
            "--output-json",
            str(wise_manifest_json),
        ],
        logs_dir / "07_wise_ft_0p85.log",
        cwd=str(ws),
        env=child_env,
    )
    if wise_manifest_json.is_file():
        report["stages"]["wise_ft_merge_0p85"]["manifest"] = json.loads(wise_manifest_json.read_text(encoding="utf-8"))

    # Remove merged_dir immediately once WiSE-FT 0.85 is built so disk headroom stays generous!
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    proc_cfg_path = wise_dir / "processor_config.json"
    if proc_cfg_path.is_file():
        pc = json.loads(proc_cfg_path.read_text(encoding="utf-8"))
        p_soft = (pc.get("image_processor") or {}).get("max_soft_tokens")
        p_seq = pc.get("image_seq_length")
        if p_soft != expected_soft_tokens or p_seq != expected_soft_tokens:
            raise AssertionError(
                f"WiSE-FT 0.85 processor_config.json mismatch: max_soft_tokens={p_soft}, image_seq_length={p_seq}"
            )

    vh_wise_json = reports_dir / "07b_vision_hash_wise_ft_0p85.json"
    report["stages"]["vision_hash_wise_ft_0p85"] = _run_stage_cmd(
        [
            sys.executable,
            "gemma_trace/scripts/verify_pilot_artifacts.py",
            "vision-hash",
            "--base-dir",
            str(model_560),
            "--merged-dir",
            str(wise_dir),
            "--output-json",
            str(vh_wise_json),
        ],
        logs_dir / "07b_vision_hash_wise_ft_0p85.log",
        cwd=str(ws),
        env=child_env,
    )
    vh_wise_obj = json.loads(vh_wise_json.read_text(encoding="utf-8"))
    wise_sha = _assert_vision_hash_match(vh_base_obj, vh_wise_obj, f"wise_ft_{wise_lam}")
    report["stages"]["vision_hash_wise_ft_0p85"]["result"] = vh_wise_obj
    report["vision_sha256_parity"] = {
        "matched": True,
        "merged_sha256": merged_sha,
        "wise_ft_0p85_sha256": wise_sha,
    }
    save_summary()

    # 10. 20-item T-LESS (`--closed-loop`) + scorer smoke on WiSE-FT 0.85 (NO redundant Base rerun!)
    _heartbeat(
        f"stage 10/11: evaluating {actual_tless_items}-item T-LESS (--closed-loop, P1) on WiSE-FT {wise_lam}..."
    )
    tless_eval_json = reports_dir / "08_eval_wise_ft_0p85_P1_tless_smoke20.json"
    report["stages"]["eval_tless_smoke_20"] = _run_stage_cmd(
        [
            sys.executable,
            "gemma_trace/eval/eval_trace.py",
            "--model",
            str(wise_dir),
            "--processor",
            str(wise_dir),
            "--expected-soft-tokens",
            str(expected_soft_tokens),
            "--prompt-profile",
            "P1",
            "--eval-jsonl",
            str(tless_smoke_jsonl),
            "--closed-loop",
            "--output-json",
            str(tless_eval_json),
        ],
        logs_dir / "08_eval_tless_smoke_20.log",
        cwd=str(ws),
        env=child_env,
    )
    tless_eval_obj = json.loads(tless_eval_json.read_text(encoding="utf-8"))
    report["tless_smoke_summary"] = verify_tless_smoke_report(tless_eval_obj, expected_items=actual_tless_items)
    report["tless_smoke_sample_predictions"] = _extract_sample_predictions(tless_eval_obj, limit=4)

    # Purge heavy WiSE-FT weights immediately after eval!
    if wise_dir.exists():
        shutil.rmtree(wise_dir)

    report["status"] = "passed"
    report["total_wall_sec"] = round(time.perf_counter() - t_global, 2)
    report["work_disk_free_gb_end"] = round(shutil.disk_usage(work_root).free / (1024**3), 2)
    save_summary()

    # 11. Upload compact sanitized adapter + reports + logs directly to PRIVATE HF repo
    if artifact_repo_id:
        _heartbeat(f"stage 11/11: uploading compact sanitized adapter + reports to private HF {artifact_repo_id}...")
        stage_dir = _stage_compact_upload_dir(
            work_root / "final_upload_stage",
            final_adapter=final_adapter,
            reports_dir=reports_dir,
            logs_dir=logs_dir,
        )
        try:
            report["stages"]["private_hf_upload"] = upload_artifacts_to_private_hf_repo(
                stage_dir,
                repo_id=artifact_repo_id,
                path_in_repo=f"runs/{run_id}",
                repo_type=artifact_repo_type,
                commit_message=f"Upload 32-step multimodal smoke artifacts for {run_id}",
            )
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
        save_summary()

    sys.stdout.write(SMOKE_32_MARKER + json.dumps(report, sort_keys=True) + "\n")
    sys.stdout.flush()
    return report


def execute_smoke_32_remote(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Execute the complete fast 32-step multimodal smoke inside an 80GB+ GPU environment."""
    t_global = time.perf_counter()
    ws = Path(str(spec.get("workspace_dir") or REMOTE_WORKSPACE))
    run_id = str(spec["run_id"])
    work_root = Path(str(spec.get("work_root") or "/content/v5_smoke_32")) / run_id
    data_root = work_root / "data"
    reports_dir = work_root / "reports"
    logs_dir = work_root / "logs"
    ckpt_root = work_root / "checkpoints"
    for d in (work_root, data_root, reports_dir, logs_dir, ckpt_root):
        d.mkdir(parents=True, exist_ok=True)

    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = str(ws) + (os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else "")
    child_env["HALO_IN_CONTAINER"] = "1"
    child_env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    child_env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    child_env["TOKENIZERS_PARALLELISM"] = "false"
    raw_hf_home = str(spec.get("hf_home") or "").strip()
    if raw_hf_home:
        hf_home = Path(raw_hf_home)
        hf_home.mkdir(parents=True, exist_ok=True)
        (hf_home / "datasets").mkdir(parents=True, exist_ok=True)
        child_env["HF_HOME"] = str(hf_home)
        child_env["HF_DATASETS_CACHE"] = str(hf_home / "datasets")

    raw_repo = str(spec.get("artifact_repo_id") or "").strip()
    artifact_repo_id = validate_private_repo_id(raw_repo) if raw_repo else ""
    artifact_repo_type = str(spec.get("artifact_repo_type") or DEFAULT_ARTIFACT_REPO_TYPE)

    report: dict[str, Any] = {
        "schema_version": "trace-v5-smoke-32-v1",
        "run_id": run_id,
        "pinned_model_id": str(spec.get("model_id") or PINNED_MODEL_ID),
        "pinned_revision": str(spec.get("revision") or PINNED_REVISION),
        "max_steps": int(spec.get("max_steps", DEFAULT_SMOKE_MAX_STEPS)),
        "wise_ft_lambda": float(spec.get("wise_ft_lambda", DEFAULT_SMOKE_LAMBDA)),
        "base_eval_skipped": True,
        "base_eval_skip_reason": "fast_smoke_32_reuses_v5_base_frontier_02",
        "artifact_repo_id": artifact_repo_id,
        "artifact_repo_private": True if artifact_repo_id else None,
        "status": "running",
        "stages": {},
    }
    summary_path = reports_dir / "summary.json"

    def _save_summary() -> None:
        summary_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    try:
        return _execute_smoke_32_body(
            spec,
            ws=ws,
            work_root=work_root,
            data_root=data_root,
            reports_dir=reports_dir,
            logs_dir=logs_dir,
            ckpt_root=ckpt_root,
            child_env=child_env,
            artifact_repo_id=artifact_repo_id,
            artifact_repo_type=artifact_repo_type,
            report=report,
            save_summary=_save_summary,
            t_global=t_global,
        )
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = redact_hf_text(f"{type(exc).__name__}: {exc}")
        report["total_wall_sec"] = round(time.perf_counter() - t_global, 2)
        _save_summary()
        if artifact_repo_id:
            diag_dir = work_root / "failed_diag_stage"
            if diag_dir.exists():
                shutil.rmtree(diag_dir)
            diag_dir.mkdir(parents=True, exist_ok=True)
            try:
                if reports_dir.is_dir():
                    shutil.copytree(reports_dir, diag_dir / "reports")
                if logs_dir.is_dir():
                    shutil.copytree(logs_dir, diag_dir / "logs")
                upload_artifacts_to_private_hf_repo(
                    diag_dir,
                    repo_id=artifact_repo_id,
                    path_in_repo=f"runs/{run_id}/failed_diagnostics",
                    repo_type=artifact_repo_type,
                    commit_message=f"Upload failure diagnostics for {run_id}",
                )
            except Exception:
                pass
            finally:
                shutil.rmtree(diag_dir, ignore_errors=True)
        raise


_HALO_130_VERIFY_EXPR = (
    "import torch, torchvision, transformers, trl, peft, datasets, accelerate, safetensors, yaml, "
    "huggingface_hub, ruamel.yaml, backoff, clearml, boto3, s3fs, wandb, bitsandbytes, fla, "
    "liger_kernel, gram_newton_schulz; "
    "assert torch.__version__.startswith('2.11.'), f'bad torch={torch.__version__}'; "
    "assert tuple(int(x) for x in transformers.__version__.split('.')[:2]) >= (5, 24), "
    "f'bad transformers={transformers.__version__}'; "
    "assert getattr(fla, '__version__', '') == '0.6.0', f'bad fla={getattr(fla, \"__version__\", None)}'"
)

_HALO_130_CORE_PKGS: tuple[str, ...] = (
    "torch==2.11.0+cu130",
    "torchvision==0.26.0+cu130",
    "transformers>=5.24.1,<5.25.0",
    "trl>=1.14.2,<1.15.0",
    "peft>=0.22.0,<0.23.0",
    "accelerate>=1.11.0,<1.12.0",
    "datasets>=5.0.1,<6.0.0",
    "tokenizers>=0.23.1,<0.24.0",
    "huggingface-hub>=1.0.0,<2.0.0",
    "bitsandbytes>=0.49.2,<0.50.0",
    "clearml>=2.0.2,<3.0.0",
    "boto3>=1.35.0,<2.0.0",
    "s3fs>=2024.6.0",
    "wandb>=0.25.0,<0.26.0",
    "ruamel.yaml>=0.19.1,<0.20.0",
    "backoff>=2.2.1,<3.0.0",
    "typer>=0.25.1",
    "tabulate>=0.9.0,<0.10.0",
    "multiprocess>=0.70.19,<0.71.0",
    "pyyaml>=6.0",
    "safetensors",
    "pillow",
    "typing_extensions>=4.14",
    "aiohttp>=3.12",
)

_HALO_130_NODEPS_PKGS: tuple[str, ...] = (
    "fla-core==0.6.0",
    "flash-linear-attention==0.6.0",
    "liger-kernel>=0.8.4,<0.9.0",
    "gram-newton-schulz",
    "einops",
    "ninja",
)


def build_halo_130_bootstrap_snippet(
    *,
    whitehalo_spec: str = WHITEHALO_PIN,
    pytorch_index_url: str = PYTORCH_CU130_INDEX_URL,
    log_path: str = "/tmp/halo130_pip.log",
    skip_pip_bootstrap: bool = False,
) -> str:
    """Return remote Python lines installing & post-verifying the exact live-verified Halo 1.3.0 stack.

    Note: PyPI `whitehalo==1.3.0` can exit `0` without pulling `trl`, `clearml`, `ruamel.yaml`, `backoff`, or
    `torch==2.11.0+cu130` (Colab preinstalls `torch 2.14.1` which removed FSDP `disable_if_config_true`), and
    `flash-linear-attention 0.6.1` switched to a namespace package missing `__version__`. We therefore always
    verify the exact `pyproject.toml` / `uv.lock` imports AFTER installing (fast via `uv pip` when present).
    """
    return (
        f"if not {bool(skip_pip_bootstrap)!r}:\n"
        f"    _verify_expr = {_HALO_130_VERIFY_EXPR!r}\n"
        "    chk = subprocess.run([sys.executable, '-c', _verify_expr], capture_output=True, text=True)\n"
        "    if chk.returncode != 0:\n"
        f"        _hb('installing pinned Halo 1.3.0 stack (logging to {log_path})...')\n"
        "        env = dict(os.environ)\n"
        "        env['PIP_DISABLE_PIP_VERSION_CHECK'] = '1'\n"
        "        env['PIP_NO_CACHE_DIR'] = '1'\n"
        f"        pip_log = Path({log_path!r})\n"
        "        uv_bin = shutil.which('uv')\n"
        f"        core_pkgs = {list(_HALO_130_CORE_PKGS)!r}\n"
        f"        nodeps_pkgs = {list(_HALO_130_NODEPS_PKGS)!r}\n"
        f"        idx_url = {pytorch_index_url!r}\n"
        f"        wh_spec = {whitehalo_spec!r}\n"
        "        if uv_bin:\n"
        "            c_core = [uv_bin, 'pip', 'install', '--system', '--no-cache', '--python', sys.executable, "
        "'--extra-index-url', idx_url, '--index-strategy', 'unsafe-best-match', *core_pkgs]\n"
        "            c_nd = [uv_bin, 'pip', 'install', '--system', '--no-cache', '--python', sys.executable, "
        "'--reinstall', '--no-deps', *nodeps_pkgs]\n"
        "            c_wh = [uv_bin, 'pip', 'install', '--system', '--no-cache', '--python', sys.executable, "
        "'--no-deps', wh_spec]\n"
        "        else:\n"
        "            c_core = [sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', "
        "'--extra-index-url', idx_url, *core_pkgs]\n"
        "            c_nd = [sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', "
        "'--force-reinstall', '--no-deps', *nodeps_pkgs]\n"
        "            c_wh = [sys.executable, '-m', 'pip', 'install', '-q', '--no-cache-dir', '--no-deps', wh_spec]\n"
        "        with pip_log.open('w', encoding='utf-8') as lf:\n"
        "            rc1 = subprocess.run(c_core, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode\n"
        "            rc2 = subprocess.run(c_nd, env=env, stdout=lf, stderr=subprocess.STDOUT).returncode if rc1 == 0 else rc1\n"
        "            subprocess.run(c_wh, env=env, stdout=lf, stderr=subprocess.STDOUT)\n"
        "        post = subprocess.run([sys.executable, '-c', _verify_expr], capture_output=True, text=True)\n"
        "        if rc1 != 0 or rc2 != 0 or post.returncode != 0:\n"
        "            raise RuntimeError(\n"
        "                f'Halo 1.3.0 bootstrap failed (rc1={rc1}, rc2={rc2}, post={post.returncode}):\\n'\n"
        "                + (post.stderr or '')[-800:] + '\\n'\n"
        "                + pip_log.read_text(encoding='utf-8', errors='replace')[-2500:]\n"
        "            )\n"
        "        _hb('Halo 1.3.0 pinned stack ready & verified.')\n"
    )


def build_colab_smoke_bootstrap_script(
    spec: Mapping[str, Any],
    *,
    whitehalo_spec: str = WHITEHALO_PIN,
    pytorch_index_url: str = PYTORCH_CU130_INDEX_URL,
    skip_pip_bootstrap: bool = False,
) -> str:
    """Build self-contained remote Colab Python bootstrap installing Halo 1.3.0 and running `execute_smoke_32_remote`."""
    spec_b64 = base64.urlsafe_b64encode(json.dumps(dict(spec), sort_keys=True).encode("utf-8")).decode("ascii")
    ws_dir = str(spec.get("workspace_dir") or REMOTE_WORKSPACE)
    return (
        "import base64, importlib, json, os, shutil, subprocess, sys, tarfile\n"
        "from pathlib import Path\n"
        "def _hb(m):\n"
        "    sys.stdout.write(f'[smoke32-boot] {m}\\n'); sys.stdout.flush()\n"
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
            log_path="/tmp/smoke32_pip.log",
            skip_pip_bootstrap=skip_pip_bootstrap,
        )
        + "sys.path.insert(0, str(WS))\n"
        "os.chdir(str(WS))\n"
        f"spec = json.loads(base64.urlsafe_b64decode({spec_b64!r}).decode('utf-8'))\n"
        "mod = importlib.import_module('gemma_trace.train.smoke_32_multimodal')\n"
        "mod.execute_smoke_32_remote(spec)\n"
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.part")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _finalize_colab_session_state(
    *,
    session_name: str,
    allocated_gpu: str,
    should_retain: bool,
    session_obj: Any,
    out_dir: Path,
    run_id: str,
    colab_home: str,
    completed: bool,
    error_text: str,
    log_fn: Any,
) -> tuple[str, list[str], Path]:
    """Single unified session teardown/retention classification + atomic host persistence (#332/#333)."""
    warnings_list = [str(w) for w in (getattr(session_obj, "teardown_warnings", ()) or ())]
    if not session_name:
        state = "not_allocated"
        log_fn("no Colab GPU session allocated (provider unavailable/refused); temporary local tarballs unlinked.")
    elif should_retain:
        state = "retained"
        log_fn(
            f"KEEPING warm session={session_name} alive (state=retained) for zero-wait chaining/hot-patch via "
            f"`--reuse-session {session_name} --skip-pip-bootstrap` (temporary local tarballs unlinked)."
        )
    elif warnings_list:
        state = "unconfirmed"
        log_fn(
            f"WARNING: scoped teardown of session={session_name} unconfirmed ({len(warnings_list)} warning(s)); "
            "temporary local tarballs unlinked."
        )
    else:
        state = "stopped"
        log_fn(
            f"scoped Colab session teardown complete (session={session_name}, state=stopped); local tarballs unlinked."
        )

    state_payload: dict[str, Any] = {
        "run_id": run_id,
        "colab_home": colab_home,
        "status": "passed" if completed else "failed",
        "session_name": session_name,
        "allocated_gpu": allocated_gpu,
        "session_state": state,
        "retained": state == "retained",
        "teardown_warnings": warnings_list,
    }
    if error_text and not completed:
        state_payload["error"] = error_text
    state_path = out_dir / f"{run_id}_session_state.json"
    _write_json_atomic(state_path, state_payload)
    if not completed:
        _write_json_atomic(out_dir / f"{run_id}_host_summary.json", state_payload)
    return state, warnings_list, state_path


def _extract_marked_json(stdout: str, marker: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        if marker in line:
            tail = line.split(marker, 1)[1].strip()
            obj = json.loads(tail)
            if isinstance(obj, dict):
                return obj
    raise RuntimeError(f"Expected JSON marker {marker!r} missing from remote stdout")


def launch_smoke_32_colab(args: argparse.Namespace, *, repo_root: Path) -> dict[str, Any]:
    """Launch the fast 32-step multimodal smoke on 1x Colab Pro+ 80GB+ VM with strictly scoped teardown."""
    gpu_order = parse_gpu_fallback_order(args.gpu_order)
    artifact_repo_id = validate_private_repo_id(str(args.artifact_repo_id))
    run_id = str(args.run_id or "").strip() or f"v5_smoke32_{time.strftime('%Y%m%d_%H%M%S')}"
    session_name = str(args.session_name or "").strip() or f"train_smoke_{secrets.token_hex(3)}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,48}", session_name):
        raise ValueError(f"Invalid --session-name {session_name!r}")

    out_dir = Path(args.output_dir) if str(args.output_dir or "").strip() else (repo_root / "out" / f"step_c_{run_id}")
    run09_dir = Path(args.run09_dir) if str(args.run09_dir or "").strip() else None
    remote_synth = str(args.synth_uri or "").strip()
    if run09_dir is not None and not remote_synth:
        remote_synth = "/content/run09_smoke.tar.gz"

    spec: dict[str, Any] = {
        "run_id": run_id,
        "workspace_dir": REMOTE_WORKSPACE,
        "work_root": "/content/v5_smoke_32",
        "hf_home": "/content/hf_cache",
        "model_560_dir": "/tmp/gemma-4-26B-A4B-it-560",
        "model_id": PINNED_MODEL_ID,
        "revision": PINNED_REVISION,
        "expected_soft_tokens": EXPECTED_SOFT_TOKENS,
        "sft_config_relpath": SFT_CONFIG_RELPATH,
        "max_steps": int(args.max_steps),
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "target_train_rows": int(args.target_train_rows) if args.target_train_rows else 0,
        "max_length": int(args.max_length),
        "wise_ft_lambda": float(args.wise_ft_lambda),
        "tless_max_items": int(args.tless_max_items),
        "min_vram_gb": float(args.min_vram_gb),
        "min_disk_gb": float(args.min_disk_gb),
        "seed": int(args.seed),
        "artifact_repo_id": artifact_repo_id,
        "artifact_repo_type": DEFAULT_ARTIFACT_REPO_TYPE,
        "inputs": {
            "synth_run09": remote_synth,
            "real_anchor": str(args.real_anchor_uri or DEFAULT_HF_HB_LM_URI),
            "replay_jsonl": str(args.replay_uri or DEFAULT_HF_REPLAY_URI),
            "tless_val": str(args.tless_uri or DEFAULT_HF_TLESS_URI),
        },
    }
    remote_py = build_colab_smoke_bootstrap_script(
        spec,
        whitehalo_spec=str(args.whitehalo_spec),
        pytorch_index_url=str(args.pytorch_index_url),
        skip_pip_bootstrap=bool(args.skip_pip_bootstrap),
    )

    if args.dry_run:
        return {
            "mode": "launch-colab",
            "dry_run": True,
            "run_id": run_id,
            "session_name": session_name,
            "isolated_config_path": f"~/{DEFAULT_ISOLATED_CONFIG_SUBDIR}/colab_cfg_{session_name}.json",
            "gpu_fallback_order": list(gpu_order),
            "base_eval_skipped": True,
            "artifact_repo_id": artifact_repo_id,
            "artifact_repo_private": True,
            "upload_drive": False,
            "run09_dir": str(run09_dir) if run09_dir is not None else None,
            "spec": spec,
            "bootstrap_lines": len(remote_py.splitlines()),
        }

    hf_tok = str(args.hf_token or "").strip() or _read_stored_hf_cli_token()
    if not hf_tok:
        raise RuntimeError(
            "No authenticated HF token found in stored CLI cache; sign in via `hf auth login` or pass --hf-token"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_tar = out_dir / "_tmp_workspace_bundle.tar.gz"
    run09_tar = out_dir / "_tmp_run09_smoke.tar.gz"
    remote_script_local = out_dir / f"{run_id}_remote_smoke32.py"
    remote_script_local.write_text(remote_py, encoding="utf-8")

    bundle_meta = pack_train_workspace_bundle(repo_root, bundle_tar)
    run09_meta: dict[str, Any] | None = None
    if run09_dir is not None and remote_synth == "/content/run09_smoke.tar.gz":
        run09_meta = build_smoke_run09_tarball(run09_dir, run09_tar)

    client = ColabCLIClient(
        wsl_distro=str(args.wsl_distro),
        colab_home=str(args.colab_home),
        colab_bin=str(args.colab_bin),
        use_wsl=not bool(args.no_wsl),
    )
    exec_env = {"HF_TOKEN": hf_tok}
    reuse_sess = str(getattr(args, "reuse_session", "") or "").strip()
    _heartbeat(
        f"allocating Colab GPU ({','.join(gpu_order)}, high_mem={bool(args.high_mem)}, "
        f"colab_home={args.colab_home}, reuse={reuse_sess or 'none'}) with session prefix={session_name!r}..."
    )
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
        # Always provision with keep_on_exit=False so rejected undersized (< min_vram_gb) GPUs are stopped immediately!
        with open_colab_gpu_session_with_fallback(
            client,
            run_id=run_id,
            session_prefix=session_name,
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
            _heartbeat(f"allocated {allocated_gpu} session={sess.session_name}; uploading workspace bundle...")
            try:
                sess.upload(bundle_tar, "/content/gemma_trace_bundle.tar.gz", timeout_sec=300.0)
                if run09_meta is not None:
                    _heartbeat(
                        f"uploading Run 09 smoke tarball ({round(run09_meta['bytes'] / (1024**2), 2)} MB, "
                        f"{run09_meta['png_count']} PNGs) -> /content/run09_smoke.tar.gz..."
                    )
                    sess.upload(run09_tar, "/content/run09_smoke.tar.gz", timeout_sec=900.0)
                _heartbeat(f"executing remote 32-step multimodal smoke (timeout={args.exec_timeout_sec:.0f}s)...")
                stdout = sess.exec_file(remote_script_local, timeout_sec=float(args.exec_timeout_sec), env=exec_env)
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
                remote_summary = _extract_marked_json(clean_out, SMOKE_32_MARKER)
            except Exception as exc:
                if keep_sess or keep_on_err:
                    should_retain = True
                    sess.keep_on_exit = True
                last_err_text = redact_hf_text(f"{type(exc).__name__}: {exc}", [hf_tok])
                raise
            completed_session = True
    except BaseException as exc:
        if not last_err_text:
            last_err_text = redact_hf_text(f"{type(exc).__name__}: {exc}", [hf_tok])
        raise
    finally:
        # Strictly scoped teardown already executed (or skipped via `sess.keep_on_exit`) by `ColabSession.__exit__`.
        for tmp_p in (bundle_tar, run09_tar):
            tmp_p.unlink(missing_ok=True)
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
            log_fn=_heartbeat,
        )

    result = {
        "mode": "launch-colab",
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
        "run09_tar_cleaned": True,
        "remote_summary": remote_summary,
    }
    host_summary = out_dir / f"{run_id}_host_summary.json"
    _write_json_atomic(host_summary, result)
    result["host_summary_path"] = str(host_summary)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone fast --max-steps 32 multimodal (0/1/2-image) LoRA SFT + WiSE-FT 0.85 + T-LESS-20 smoke."
    )
    parser.add_argument("--mode", choices=("build-pack", "run-remote", "launch-colab"), default="launch-colab")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--session-name", default="", help="Unique Colab session name (e.g. train_smoke_<rand>).")
    parser.add_argument("--gpu-order", default=",".join(DEFAULT_GPU_FALLBACK_ORDER))
    parser.add_argument("--max-steps", type=int, default=DEFAULT_SMOKE_MAX_STEPS)
    parser.add_argument("--per-device-train-batch-size", type=int, default=DEFAULT_SMOKE_PER_DEVICE_BS)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=DEFAULT_SMOKE_GRAD_ACCUM)
    parser.add_argument("--target-train-rows", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--wise-ft-lambda", type=float, default=DEFAULT_SMOKE_LAMBDA)
    parser.add_argument("--tless-max-items", type=int, default=DEFAULT_SMOKE_TLESS_ITEMS)
    parser.add_argument("--min-vram-gb", type=float, default=DEFAULT_MIN_VRAM_GB)
    parser.add_argument("--min-disk-gb", type=float, default=DEFAULT_SMOKE_MIN_DISK_GB)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run09-dir", default="out/v5_p16_launch_check_09")
    parser.add_argument("--synth-jsonl", default="")
    parser.add_argument("--real-anchor-jsonl", default="")
    parser.add_argument("--replay-jsonl", default="")
    parser.add_argument("--tless-jsonl", default="")
    parser.add_argument("--synth-uri", default="")
    parser.add_argument("--real-anchor-uri", default=DEFAULT_HF_HB_LM_URI)
    parser.add_argument("--replay-uri", default=DEFAULT_HF_REPLAY_URI)
    parser.add_argument("--tless-uri", default=DEFAULT_HF_TLESS_URI)
    parser.add_argument("--artifact-repo-id", default=DEFAULT_PRIVATE_ARTIFACT_REPO)
    parser.add_argument("--hf-token", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--workspace-dir", default=REMOTE_WORKSPACE)
    parser.add_argument("--work-root", default="/content/v5_smoke_32")
    parser.add_argument("--model-560-dir", default="/tmp/gemma-4-26B-A4B-it-560")
    parser.add_argument("--whitehalo-spec", default=WHITEHALO_PIN)
    parser.add_argument("--pytorch-index-url", default=PYTORCH_CU130_INDEX_URL)
    parser.add_argument("--skip-pip-bootstrap", action="store_true")
    parser.add_argument("--wsl-distro", default=DEFAULT_WSL_DISTRO)
    parser.add_argument("--colab-home", default=DEFAULT_COLAB_HOME)
    parser.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)
    parser.add_argument("--reuse-session", default="")
    parser.add_argument("--stop-reused-on-exit", action="store_true", default=True)
    parser.add_argument("--keep-reused-on-exit", dest="stop_reused_on_exit", action="store_false")
    parser.add_argument(
        "--keep-session",
        action="store_true",
        default=False,
        help="Keep an allocated warm GPU session alive on exit for zero-wait `--reuse-session` chaining; failed provisioning still releases cleanly.",
    )
    parser.add_argument(
        "--keep-session-on-error",
        action="store_true",
        default=False,
        help="Keep an allocated GPU session alive ONLY if remote exec fails (allows `--reuse-session` hot-patch).",
    )
    parser.add_argument("--high-mem", action="store_true", default=True)
    parser.add_argument("--no-high-mem", dest="high_mem", action="store_false")
    parser.add_argument("--provision-timeout-sec", type=float, default=180.0)
    parser.add_argument("--provision-retries", type=int, default=2)
    parser.add_argument("--no-wsl", action="store_true")
    parser.add_argument("--exec-timeout-sec", type=float, default=5400.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    if args.mode == "build-pack":
        out_dir = Path(args.output_dir or (repo_root / "out" / "step_c_smoke_pack"))
        if args.dry_run:
            payload = {
                "mode": "build-pack",
                "dry_run": True,
                "output_dir": str(out_dir),
                "target_train_rows": int(args.target_train_rows)
                or max(
                    64,
                    int(args.max_steps)
                    * int(args.per_device_train_batch_size)
                    * int(args.gradient_accumulation_steps),
                ),
                "tless_max_items": int(args.tless_max_items),
            }
        else:
            payload = pack_multimodal_smoke_dataset(
                output_dir=out_dir,
                synth_jsonl=Path(args.synth_jsonl) if args.synth_jsonl else None,
                real_anchor_jsonl=Path(args.real_anchor_jsonl) if args.real_anchor_jsonl else None,
                replay_jsonl=Path(args.replay_jsonl) if args.replay_jsonl else None,
                tless_jsonl=Path(args.tless_jsonl) if args.tless_jsonl else None,
                target_train_rows=int(args.target_train_rows)
                or max(
                    64,
                    int(args.max_steps)
                    * int(args.per_device_train_batch_size)
                    * int(args.gradient_accumulation_steps),
                ),
                tless_max_items=int(args.tless_max_items),
                seed=int(args.seed),
            )
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return 0

    if args.mode == "run-remote":
        run_id = str(args.run_id or "").strip() or f"v5_smoke32_{time.strftime('%Y%m%d_%H%M%S')}"
        spec = {
            "run_id": run_id,
            "workspace_dir": str(args.workspace_dir),
            "work_root": str(args.work_root),
            "model_560_dir": str(args.model_560_dir),
            "max_steps": int(args.max_steps),
            "per_device_train_batch_size": int(args.per_device_train_batch_size),
            "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
            "target_train_rows": int(args.target_train_rows),
            "max_length": int(args.max_length),
            "wise_ft_lambda": float(args.wise_ft_lambda),
            "tless_max_items": int(args.tless_max_items),
            "min_vram_gb": float(args.min_vram_gb),
            "min_disk_gb": float(args.min_disk_gb),
            "seed": int(args.seed),
            "artifact_repo_id": str(args.artifact_repo_id),
            "inputs": {
                "synth_run09": str(args.synth_jsonl or args.synth_uri),
                "real_anchor": str(args.real_anchor_jsonl or args.real_anchor_uri),
                "replay_jsonl": str(args.replay_jsonl or args.replay_uri),
                "tless_val": str(args.tless_jsonl or args.tless_uri),
            },
        }
        if args.dry_run:
            sys.stdout.write(json.dumps({"mode": "run-remote", "dry_run": True, "spec": spec}, indent=2) + "\n")
            return 0
        execute_smoke_32_remote(spec)
        return 0

    result = launch_smoke_32_colab(args, repo_root=repo_root)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
