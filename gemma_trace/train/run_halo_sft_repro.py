#!/usr/bin/env python3
"""Self-contained single-node Halo 1.3.0 training & standalone bf16 export driver for LucidGemma.

Zero Colab CLI, zero WSL, zero runtime `pip install`, zero private-repo defaults, and zero
HuggingFace credentials by default (`HF_HUB_DISABLE_IMPLICIT_TOKEN=1`, `token=False`).

Runs the LucidGemma post-training recipe with the public privacy-filtered data on a single >=80 GB GPU
(`RTX 6000 PRO` / `H100` / `H200` / `B200`) inside the unmodified public Halo 1.3.0 image:

  1. Prepare pinned 560-soft-token `google/gemma-4-26B-A4B-it@4d7ae498...` base snapshot (`W_0`).
  2. Download & safely extract the 8 pinned public training archives from
     `BlackCat1337/gemma-trace-v5-train` plus the public T-LESS holdout and OCR release notice.
     The public replay has 320 text rows. The training firewall covers the 120 retained General Check items.
  3. Assemble the deterministic hybrid Arm H dataset (`build_arm_h_hybrid_dataset`) and enforce
     fail-closed `verify_splits.py` (`hard_violations == 0`).
  4. Apply Gemma-4 empty-thought chat-template alignment (`<channel|>`) and write the resolved
     Halo 1.3.0 SFT YAML (`report_to: none`, `lora_r=32`, `lora_alpha=64`, `lr=1.5e-5`, `seed=43`).
  5. Train LM-only LoRA (`q/k/v/o_proj`) using unmodified Halo 1.3.0 (`halo launch sft` /
     `scripts/training/sft.py`) and verify frozen vision/projector weights via `adapter-check`.
  6. Export the standalone symlink-free bf16 checkpoint at WiSE-FT `lambda=0.70` anchored to `W_0`
     (`gemma_trace.train.export_merged_model`) with bit-exact frozen vision SHA-256 verification.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import os
import re
import shutil
import sys
import tarfile
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import yaml

from gemma_trace.eval.run_step_d_suite import (
    PUBLIC_EVAL_CHECKSUMS,
    PUBLIC_EVAL_REPO,
    is_omitted_ocr_release,
    parse_checksums_file,
    verify_file_sha256,
)
from gemma_trace.train.colab_train_eval import (
    ALLOWED_LORA_TARGET_MODULES,
    EXPECTED_SOFT_TOKENS,
    GEMMA4_SFT_ASSISTANT_MARKER,
    PINNED_MODEL_ID,
    PINNED_REVISION,
    SFT_CONFIG_RELPATH,
    _remove_dir_without_following_symlinks,
    resolve_sft_model_and_template,
    restore_upstream_adapter_metadata,
    validate_trainable_parameter_names,
)
from gemma_trace.train.export_merged_model import ExportStageSpec, export_merged_model
from gemma_trace.train.hf_jobs_train_eval import _run_stage_cmd
from gemma_trace.train.run_v5_colab_jobs import (
    _build_resolved_sft_config,
    _gpu_needs_disable_flex_sliding,
    _resolve_sft_cmd,
    _run_verify_splits_stage,
    _validate_lora_and_optim_hparams,
    build_arm_h_hybrid_dataset,
)

DEFAULT_TRAIN_REPO = "BlackCat1337/gemma-trace-v5-train"
DEFAULT_TRAIN_REPO_REVISION = "dbc65148ad3eab2e937c198f36daeac37f38a957"
DEFAULT_EVAL_REPO = PUBLIC_EVAL_REPO
DEFAULT_EVAL_REPO_REVISION = "ee789e082a46623f68fba98a250b2ec1cb9d9ae5"

DEFAULT_SPATIAL_TRAIN_FILES: tuple[str, ...] = (
    "inputs/synth/v5_train_p4f_clean.tar.gz",
    "inputs/synth/v5_train_cf_p4f_clean.tar.gz",
)
DEFAULT_REAL_TRAIN_FILES: tuple[str, ...] = (
    "inputs/bop/hb_lm_train_v2_true2view.tar.gz",
    "inputs/bop/hb_kinect_occ_bonus.tar.gz",
    "inputs/bop/hb_lm_train_v3b_scale_bonus.tar.gz",
)
DEFAULT_REPLAY_FILE = "inputs/v5_vqa/concise_replay_400_clean_v2.tar.gz"
DEFAULT_SYNTH_VAL_FILES: tuple[str, ...] = (
    "inputs/synth/v5_synth_val_p4d.tar.gz",
    "inputs/synth/v5_synth_val_cf_p4d.tar.gz",
)
DEFAULT_OPEN_EVAL_TLESS_FILE = "inputs/bop/tless_real_val.tar.gz"
DEFAULT_OPEN_EVAL_VQA_OCR_FILE = "inputs/v5_vqa/vqa_ocr_30.tar.gz"
_SANITIZED_TRAIN_ARCHIVE_SHA256 = {
    "inputs/bop/hb_kinect_occ_bonus.tar.gz": "f2f91c1f00459557b8dff879d134f2566d0ccfc4e15e63420c6b26942a050d73",
    "inputs/bop/hb_lm_train_v2_true2view.tar.gz": "2e4d2f3d3fff4395b81963e9add6584be6f9953a51112426bdcadca1199d0837",
    "inputs/bop/hb_lm_train_v3b_scale_bonus.tar.gz": "818443250827490da02a6551e1d1a08209e237f127271861f48e875b30b7de6a",
    DEFAULT_REPLAY_FILE: "51a238008384dd37c328ebbf95b1178445415deecb3cf05ab9d179505c09107b",
    "inputs/v5_vqa/concise_replay_640_docvqa_plus.tar.gz": "8087a3ea9d2d901731637f39ce42041a49be08842aef8155e914b9ad2ed57c96",
}

_SEALED_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "ycbv_sealed",
    "v5_cf_synth",
    "freeform_real_panel_sealed",
)
_HF_TOKEN_ENV_KEYS: tuple[str, ...] = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HF_OIDC_RESOURCE",
)
_MAX_EXTRACT_BYTES = 8 << 30  # 8 GiB decompression bomb guard
_GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_DRIVE_LETTER_RE = re.compile(r"^[A-Za-z]:")
_ATTR_MISSING = object()


def _assert_not_sealed_filename(path_in_repo: str) -> None:
    low = str(path_in_repo or "").strip().lower()
    for bad in _SEALED_FORBIDDEN_SUBSTRINGS:
        if bad in low:
            raise ValueError(f"Refusing sealed evaluation artifact in training pipeline: {path_in_repo!r}")


def _validate_report_to(raw: str) -> str:
    val = str(raw or "").strip().lower()
    if val != "none":
        raise ValueError(
            f"Clean-checkout Halo reproduction requires --report_to=none (telemetry disabled), got {raw!r}"
        )
    return "none"


def _validate_wise_ft_lambda(raw: float) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise ValueError(f"--wise-ft-lambda must be a finite float in (0, 1], got {raw!r}")
    val = float(raw)
    if not (0.0 < val <= 1.0):
        raise ValueError(f"--wise-ft-lambda must be in (0, 1], got {val!r}")
    return val


@contextlib.contextmanager
def _managed_zero_cred_env(*, allow_hf_token: bool) -> Iterator[dict[str, Any]]:
    """Disable telemetry unconditionally and strip ambient HF credentials unless `--allow-hf-token`."""
    saved: dict[str, str | None] = {}
    managed_keys = (
        "WANDB_MODE",
        "CLEARML_OFFLINE_MODE",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        *_HF_TOKEN_ENV_KEYS,
    )
    for key in managed_keys:
        saved[key] = os.environ.get(key)

    ambient = [k for k in _HF_TOKEN_ENV_KEYS if bool(os.environ.get(k))]
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["CLEARML_OFFLINE_MODE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if not allow_hf_token:
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        for key in _HF_TOKEN_ENV_KEYS:
            os.environ.pop(key, None)

    hf_const = sys.modules.get("huggingface_hub.constants")
    saved_hub_attrs: dict[str, Any] = {}
    if hf_const is not None:
        saved_hub_attrs["HF_HUB_DISABLE_TELEMETRY"] = getattr(hf_const, "HF_HUB_DISABLE_TELEMETRY", _ATTR_MISSING)
        hf_const.HF_HUB_DISABLE_TELEMETRY = True
        saved_hub_attrs["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = getattr(
            hf_const, "HF_HUB_DISABLE_IMPLICIT_TOKEN", _ATTR_MISSING
        )
        hf_const.HF_HUB_DISABLE_IMPLICIT_TOKEN = not allow_hf_token

    info = {
        "implicit_token_disabled": not allow_hf_token,
        "ambient_token_env_keys_detected": sorted(ambient),
        "ambient_token_stripped": (not allow_hf_token) and bool(ambient),
        "telemetry_disabled": True,
    }
    try:
        yield info
    finally:
        if hf_const is not None:
            for attr, prev in saved_hub_attrs.items():
                if prev is _ATTR_MISSING:
                    with contextlib.suppress(AttributeError):
                        delattr(hf_const, attr)
                else:
                    setattr(hf_const, attr, prev)
        for key, prev in saved.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


def _build_child_env(*, repo_root: Path, allow_hf_token: bool) -> dict[str, str]:
    """Construct clean subprocess environment for unmodified Halo 1.3.0 stages."""
    env = dict(os.environ)
    env["WANDB_MODE"] = "disabled"
    env["CLEARML_OFFLINE_MODE"] = "1"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["CUDA_DEVICE_MAX_CONNECTIONS"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if not allow_hf_token:
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        for key in _HF_TOKEN_ENV_KEYS:
            env.pop(key, None)
    if "HALO_FLEX_SLIDING" not in env and _gpu_needs_disable_flex_sliding():
        env["HALO_FLEX_SLIDING"] = "0"
    cur_pp = env.get("PYTHONPATH", "")
    root_str = str(repo_root.resolve())
    parts = [p for p in cur_pp.split(os.pathsep) if p] if cur_pp else []
    if root_str not in parts:
        env["PYTHONPATH"] = os.pathsep.join([root_str, *parts])
    return env


def _safe_extract_tar_archive(
    tar_path: Path,
    dst_dir: Path,
    *,
    max_extract_bytes: int = _MAX_EXTRACT_BYTES,
) -> Path:
    """Safely extract a `.tar.gz` archive rejecting path traversal, links, devices, and bombs."""
    dst_resolved = dst_dir.resolve()
    if dst_resolved.exists():
        shutil.rmtree(dst_resolved)
    dst_resolved.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        for member in members:
            name = member.name.replace("\\", "/")
            if not name or name.startswith("/") or _DRIVE_LETTER_RE.match(name):
                raise ValueError(f"Unsafe absolute archive member {member.name!r} in {tar_path}")
            parts = Path(name).parts
            if any(part == ".." for part in parts):
                raise ValueError(f"Unsafe path traversal member {member.name!r} in {tar_path}")
            if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                raise ValueError(f"Refusing link/special device member {member.name!r} in {tar_path}")
            target = (dst_resolved / name).resolve()
            if target != dst_resolved and dst_resolved not in target.parents:
                raise ValueError(f"Member escapes destination root: {member.name!r}")
            total_bytes += max(0, int(member.size))
            if total_bytes > max_extract_bytes:
                raise ValueError(
                    f"Archive {tar_path} exceeds decompression safety cap ({total_bytes} > {max_extract_bytes} bytes)"
                )
        tf.extractall(dst_resolved, members=members, filter="data")
    return dst_resolved


def _locate_jsonl_in_dir(root_dir: Path, preferred_names: Sequence[str]) -> Path:
    for pref in preferred_names:
        hits = sorted(root_dir.rglob(pref))
        if hits:
            return hits[0]
    any_jsonls = sorted(p for p in root_dir.rglob("*.jsonl") if p.is_file())
    if len(any_jsonls) == 1:
        return any_jsonls[0]
    raise FileNotFoundError(
        f"Could not uniquely resolve JSONL in {root_dir} (preferred={list(preferred_names)}, found={len(any_jsonls)})"
    )


def _download_and_stage_public_archive(
    *,
    repo_id: str,
    revision: str,
    filename: str,
    dst_dir: Path,
    preferred_names: Sequence[str],
    allow_hf_token: bool,
    download_fn: Any | None = None,
) -> Path:
    """Download a pinned public dataset archive (`token=False` by default) and extract its JSONL."""
    public_train = repo_id.casefold() == DEFAULT_TRAIN_REPO.casefold()
    public_eval = repo_id.casefold() == DEFAULT_EVAL_REPO.casefold()
    if (public_train or public_eval) and (
        "\\" in filename or ":" in filename or any(part in {"", ".", ".."} for part in filename.split("/"))
    ):
        raise ValueError("A public dataset archive requires a canonical relative path")
    _assert_not_sealed_filename(filename)
    local_root = Path(repo_id)
    if local_root.is_dir():
        cand = local_root / filename
        if not cand.is_file():
            raise FileNotFoundError(f"Local dataset archive not found: {cand}")
        archive_path = cand
    else:
        if download_fn is None:
            hf_hub = importlib.import_module("huggingface_hub")
            download_fn = hf_hub.hf_hub_download
        archive_path = Path(
            download_fn(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                revision=revision or None,
                token=None if allow_hf_token else False,
            )
        )
    if public_train and filename in _SANITIZED_TRAIN_ARCHIVE_SHA256:
        verify_file_sha256(archive_path, _SANITIZED_TRAIN_ARCHIVE_SHA256[filename])
    if public_eval and filename in (DEFAULT_OPEN_EVAL_TLESS_FILE, DEFAULT_OPEN_EVAL_VQA_OCR_FILE):
        verify_file_sha256(archive_path, parse_checksums_file(PUBLIC_EVAL_CHECKSUMS)[filename])
    if archive_path.suffix == ".jsonl":
        return archive_path
    extracted = _safe_extract_tar_archive(archive_path, dst_dir)
    return _locate_jsonl_in_dir(extracted, preferred_names)


def _resolve_trained_adapter_dir(sft_out: Path) -> Path:
    if (sft_out / "adapter_model.safetensors").is_file():
        return sft_out
    ckpts = sorted(
        (p for p in sft_out.glob("checkpoint-*") if p.is_dir() and (p / "adapter_model.safetensors").is_file()),
        key=lambda p: int(p.name.rsplit("-", 1)[-1]),
    )
    if not ckpts:
        raise FileNotFoundError(f"No trained LoRA adapter_model.safetensors found under {sft_out}")
    return ckpts[-1]


def _parse_csv_paths(raw: str, defaults: Sequence[str]) -> list[str]:
    stripped = str(raw or "").strip()
    if not stripped:
        return list(defaults)
    out = [item.strip() for item in stripped.split(",") if item.strip()]
    if not out:
        raise ValueError("Expected at least one non-empty path")
    return out


def _build_sft_spec_from_args(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "num_train_epochs": float(args.num_train_epochs),
        "max_steps": int(args.max_steps) if int(args.max_steps) > 0 else None,
        "save_steps": int(args.save_steps),
        "save_total_limit": int(args.save_total_limit),
        "max_length": int(args.max_length),
    }


def _prepare_non_gemma_base_snapshot(
    *,
    repo_id: str,
    revision: str,
    output_dir: Path,
    allow_hf_token: bool,
    max_image_pixels: int | None = None,
    max_image_edge: int | None = None,
) -> dict[str, Any]:
    """Download a pinned non-Gemma VLM snapshot (`token=False` by default) and optionally pin uniform image bounds."""
    hf_hub = importlib.import_module("huggingface_hub")
    output_dir.mkdir(parents=True, exist_ok=True)
    hf_hub.snapshot_download(
        repo_id=repo_id,
        revision=revision or None,
        local_dir=str(output_dir),
        token=None if allow_hf_token else False,
    )
    updated_files: list[str] = []
    if max_image_pixels is not None and int(max_image_pixels) > 0:
        cap = int(max_image_pixels)
        for fname in ("preprocessor_config.json", "processor_config.json"):
            p = output_dir / fname
            if not p.is_file():
                continue
            cfg = json.loads(p.read_text(encoding="utf-8"))
            target_blk = cfg.get("image_processor") if isinstance(cfg.get("image_processor"), dict) else cfg
            if isinstance(target_blk, dict):
                sz = target_blk.get("size")
                if isinstance(sz, dict) and "longest_edge" in sz:
                    sz["longest_edge"] = cap
                    target_blk["size"] = sz
                if "max_pixels" in target_blk:
                    target_blk["max_pixels"] = cap
                p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                updated_files.append(fname)
    if max_image_edge is not None and int(max_image_edge) > 0:
        edge = int(max_image_edge)
        for fname in ("processor_config.json", "preprocessor_config.json"):
            p = output_dir / fname
            if not p.is_file():
                continue
            cfg = json.loads(p.read_text(encoding="utf-8"))
            target_blk = cfg.get("image_processor") if isinstance(cfg.get("image_processor"), dict) else cfg
            if isinstance(target_blk, dict):
                sz = target_blk.get("size")
                if isinstance(sz, dict):
                    sz["longest_edge"] = edge
                    target_blk["size"] = sz
                p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                updated_files.append(fname)
    return {
        "model_id": repo_id,
        "revision": revision,
        "output_dir": str(output_dir),
        "updated_processor_files": sorted(set(updated_files)),
        "returncode": 0,
    }


def run_halo_sft_repro(
    args: argparse.Namespace,
    *,
    repo_root: Path | None = None,
    download_fn: Any | None = None,
    stage_runner: Any | None = None,
    assemble_fn: Any | None = None,
    verify_splits_fn: Any | None = None,
    export_fn: Any | None = None,
) -> dict[str, Any]:
    """Execute (or dry-run plan) the complete single-node Halo 1.3.0 SFT + WiSE-FT export pipeline."""
    report_to = _validate_report_to(args.report_to)
    wise_lam = _validate_wise_ft_lambda(args.wise_ft_lambda)
    _validate_lora_and_optim_hparams(
        lora_r=int(args.lora_r),
        lora_alpha=int(args.lora_alpha),
        lora_dropout=float(args.lora_dropout),
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        learning_rate=float(args.learning_rate),
    )
    if int(args.replay_repeat) < 1 or int(args.replay_repeat) > 4:
        raise ValueError(f"--replay-repeat must be in [1, 4], got {args.replay_repeat!r}")

    ws = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    base_cfg_path = Path(args.base_config)
    if not base_cfg_path.is_absolute():
        base_cfg_path = (ws / base_cfg_path).resolve()
    if not base_cfg_path.is_file():
        raise FileNotFoundError(f"Base Halo SFT config not found: {base_cfg_path}")
    base_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))

    output_dir = (ws / args.output_dir).resolve()
    work_dir = Path(args.work_dir) if str(args.work_dir or "").strip() else output_dir.parent / f"_{output_dir.name}_work"
    work_dir = (ws / work_dir).resolve()
    if work_dir.is_relative_to(output_dir):
        raise ValueError("The private work directory must be outside the public export directory")
    if args.output_json and Path(args.output_json).resolve().is_relative_to(output_dir):
        raise ValueError("The private report must be outside the public export directory")

    spatial_files = _parse_csv_paths(args.spatial_train_files, DEFAULT_SPATIAL_TRAIN_FILES)
    real_files = _parse_csv_paths(args.real_train_files, DEFAULT_REAL_TRAIN_FILES)
    synth_val_files = _parse_csv_paths(args.synth_val_files, DEFAULT_SYNTH_VAL_FILES)
    replay_file = str(args.replay_file or DEFAULT_REPLAY_FILE).strip()
    for rel_f in (*spatial_files, *real_files, replay_file, *synth_val_files):
        _assert_not_sealed_filename(rel_f)

    spec = _build_sft_spec_from_args(args)
    is_gemma4 = "gemma-4" in str(args.base_model).lower() or "gemma4" in str(args.base_model).lower()
    default_sys_prompt = str(getattr(args, "default_system_prompt", "") or "").strip() or None
    max_img_pixels = getattr(args, "max_image_pixels", None)
    max_img_edge = getattr(args, "max_image_edge", None)
    eff_soft_tokens_arg = int(args.expected_soft_tokens)
    eff_soft_tokens_export: int | None = eff_soft_tokens_arg if eff_soft_tokens_arg > 0 else None
    eff_lora_targets = base_cfg.get("lora_target_modules") or list(ALLOWED_LORA_TARGET_MODULES)

    allow_hf_token = bool(args.allow_hf_token)
    with _managed_zero_cred_env(allow_hf_token=allow_hf_token) as env_info:
        child_env = _build_child_env(repo_root=ws, allow_hf_token=allow_hf_token)

        base_560_dir = (
            Path(args.base_model_dir).resolve()
            if str(args.base_model_dir or "").strip()
            else (work_dir / ("base_560" if is_gemma4 else "base_snapshot")).resolve()
        )
        sft_tmpl_dir = (work_dir / "_gemma4_sft_tmpl").resolve()
        arm_h_pack = (work_dir / "arm_h_pack").resolve()
        sft_out = (work_dir / "checkpoints" / "sft_adapter").resolve()
        reports_dir = (work_dir / "reports").resolve()
        logs_dir = (work_dir / "logs").resolve()
        resolved_cfg_path = reports_dir / "resolved_halo_sft.yaml"

        dry_marker = GEMMA4_SFT_ASSISTANT_MARKER if is_gemma4 else None
        dry_sft_cfg = _build_resolved_sft_config(
            base_cfg,
            spec=spec,
            model_dir=sft_tmpl_dir if is_gemma4 else base_560_dir,
            marker_override=dry_marker,
            dataset_dir=arm_h_pack / "hf_dataset",
            output_dir=sft_out,
            lora_r=int(args.lora_r),
            lora_alpha=int(args.lora_alpha),
            lora_dropout=float(args.lora_dropout),
            learning_rate=float(args.learning_rate),
            warmup_ratio=args.warmup_ratio,
            weight_decay=args.weight_decay,
            seed=int(args.seed),
        )
        sft_cmd_preview = _resolve_sft_cmd(ws, resolved_cfg_path)

        plan: dict[str, Any] = {
            "schema_version": "lucidgemma-halo-sft-repro-v1",
            "dry_run": bool(args.dry_run),
            "zero_credential_mode": not allow_hf_token,
            "runtime_env": env_info,
            "report_to": report_to,
            "repo_root": str(ws),
            "base_model": str(args.base_model),
            "base_revision": str(args.base_revision),
            "base_revision_pinned_sha40": bool(_GIT_SHA40_RE.match(str(args.base_revision or "").strip())),
            "train_repo": str(args.train_repo),
            "train_repo_revision": str(args.train_repo_revision),
            "eval_repo": str(args.eval_repo),
            "eval_repo_revision": str(args.eval_repo_revision),
            "expected_soft_tokens": eff_soft_tokens_arg,
            "max_image_pixels": max_img_pixels,
            "max_image_edge": max_img_edge,
            "default_system_prompt": default_sys_prompt,
            "inputs": {
                "spatial_train_files": spatial_files,
                "real_train_files": real_files,
                "replay_file": replay_file,
                "synth_val_files": synth_val_files,
                "open_eval_tless_file": DEFAULT_OPEN_EVAL_TLESS_FILE,
                "open_eval_vqa_ocr_file": DEFAULT_OPEN_EVAL_VQA_OCR_FILE,
            },
            "dataset_assembly": {
                "allow_nl_modes": bool(args.allow_nl_modes),
                "train_size": int(args.train_size),
                "replay_repeat": int(args.replay_repeat),
                "max_length": int(args.max_length),
                "seed": int(args.seed),
                "default_system_prompt": default_sys_prompt,
            },
            "halo_sft_config": dry_sft_cfg,
            "halo_sft_command": sft_cmd_preview,
            "wise_ft_export": {
                "lambda": wise_lam,
                "anchor": "base",
                "output_dir": str(output_dir),
                "expected_soft_tokens": eff_soft_tokens_export,
                "lora_target_modules": eff_lora_targets,
            },
        }
        if args.dry_run:
            return plan

        t0 = time.perf_counter()
        data_root = work_dir / "data"
        reports_dir.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        data_root.mkdir(parents=True, exist_ok=True)

        run_cmd = stage_runner if stage_runner is not None else _run_stage_cmd
        do_assemble = assemble_fn if assemble_fn is not None else build_arm_h_hybrid_dataset
        do_verify_splits = verify_splits_fn if verify_splits_fn is not None else _run_verify_splits_stage
        do_export = export_fn if export_fn is not None else export_merged_model
        stages: dict[str, Any] = {}

        # Stage 1: Prepare pinned base snapshot (W_0)
        if str(args.base_model_dir or "").strip():
            if not base_560_dir.is_dir():
                raise FileNotFoundError(f"--base-model-dir not found: {base_560_dir}")
            stages["prepare_560"] = {"reused_local_dir": str(base_560_dir), "returncode": 0}
        elif is_gemma4:
            prep_json = reports_dir / "01_prepare_560.json"
            prep_cmd = [
                sys.executable,
                "-m",
                "gemma_trace.scripts.prepare_model_560",
                "--model-id",
                str(args.base_model),
                "--revision",
                str(args.base_revision),
                "--output-dir",
                str(base_560_dir),
                "--max-soft-tokens",
                str(eff_soft_tokens_arg),
                "--output-json",
                str(prep_json),
            ]
            stages["prepare_560"] = run_cmd(prep_cmd, logs_dir / "01_prepare_560.log", cwd=str(ws), env=child_env)
        else:
            stages["prepare_560"] = _prepare_non_gemma_base_snapshot(
                repo_id=str(args.base_model),
                revision=str(args.base_revision),
                output_dir=base_560_dir,
                allow_hf_token=allow_hf_token,
                max_image_pixels=max_img_pixels,
                max_image_edge=max_img_edge,
            )

        # Stage 2: Download & safely extract pinned public training + open-val firewall inputs
        spatial_jsonls = [
            _download_and_stage_public_archive(
                repo_id=str(args.train_repo),
                revision=str(args.train_repo_revision),
                filename=fn,
                dst_dir=data_root / f"spatial_{idx}",
                preferred_names=("records.jsonl",),
                allow_hf_token=allow_hf_token,
                download_fn=download_fn,
            )
            for idx, fn in enumerate(spatial_files)
        ]
        real_jsonls = [
            _download_and_stage_public_archive(
                repo_id=str(args.train_repo),
                revision=str(args.train_repo_revision),
                filename=fn,
                dst_dir=data_root / f"real_{idx}",
                preferred_names=("records.jsonl",),
                allow_hf_token=allow_hf_token,
                download_fn=download_fn,
            )
            for idx, fn in enumerate(real_files)
        ]
        replay_jsonl = _download_and_stage_public_archive(
            repo_id=str(args.train_repo),
            revision=str(args.train_repo_revision),
            filename=replay_file,
            dst_dir=data_root / "replay",
            preferred_names=("concise_replay_400.jsonl", "concise_replay.jsonl"),
            allow_hf_token=allow_hf_token,
            download_fn=download_fn,
        )
        synth_val_jsonls = [
            _download_and_stage_public_archive(
                repo_id=str(args.train_repo),
                revision=str(args.train_repo_revision),
                filename=fn,
                dst_dir=data_root / f"synth_val_{idx}",
                preferred_names=("records.jsonl",),
                allow_hf_token=allow_hf_token,
                download_fn=download_fn,
            )
            for idx, fn in enumerate(synth_val_files)
        ]

        eval_dedup_jsonls: list[Path] = [*synth_val_jsonls]
        tless_jsonl: Path | None = None
        gc_export_jsonl: Path | None = None
        if not bool(args.skip_eval_firewall):
            tless_jsonl = _download_and_stage_public_archive(
                repo_id=str(args.eval_repo),
                revision=str(args.eval_repo_revision),
                filename=DEFAULT_OPEN_EVAL_TLESS_FILE,
                dst_dir=data_root / "tless_val",
                preferred_names=("records.jsonl",),
                allow_hf_token=allow_hf_token,
                download_fn=download_fn,
            )
            vqa_ocr_jsonl = _download_and_stage_public_archive(
                repo_id=str(args.eval_repo),
                revision=str(args.eval_repo_revision),
                filename=DEFAULT_OPEN_EVAL_VQA_OCR_FILE,
                dst_dir=data_root / "vqa_ocr",
                preferred_names=("vqa_ocr.jsonl", "vqa_ocr_manifest.jsonl", "vqa_ocr_30.jsonl", "records.jsonl"),
                allow_hf_token=allow_hf_token,
                download_fn=download_fn,
            )
            ocr_omitted = is_omitted_ocr_release(vqa_ocr_jsonl)
            if ocr_omitted:
                gc_export_jsonl = data_root / "general_check_120_text.jsonl"
                gc_args = ["--axes", "if,knowledge,math,tool_calls"]
            else:
                gc_export_jsonl = data_root / "general_check_150_canonical.jsonl"
                gc_args = ["--vqa-ocr-jsonl", str(vqa_ocr_jsonl)]
                eval_dedup_jsonls.append(vqa_ocr_jsonl)
            stages["general_check_firewall_scope"] = {"items": 120 if ocr_omitted else 150, "ocr_omitted": ocr_omitted}
            stages["export_general_check"] = run_cmd(
                [
                    sys.executable,
                    "gemma_trace/eval/general_check.py",
                    "--export-jsonl",
                    str(gc_export_jsonl),
                    *gc_args,
                ],
                logs_dir / "02a_export_general_check.log",
                cwd=str(ws),
                env=child_env,
            )
            eval_dedup_jsonls.extend([tless_jsonl, gc_export_jsonl])

        # Stage 3: Assemble hybrid Arm H HF dataset + fail-closed verify_splits firewall
        tok_json = base_560_dir / "tokenizer.json"
        assemble_kw: dict[str, Any] = {
            "spatial_jsonls": spatial_jsonls,
            "real_jsonls": real_jsonls,
            "replay_jsonl": replay_jsonl,
            "output_dir": arm_h_pack,
            "eval_dedup_jsonls": eval_dedup_jsonls,
            "tokenizer_json": tok_json if tok_json.is_file() else None,
            "allow_nl_modes": bool(args.allow_nl_modes),
            "train_size": int(args.train_size),
            "replay_ratio": float(args.replay_ratio),
            "replay_repeat": int(args.replay_repeat),
            "max_length": int(args.max_length),
            "soft_tokens_per_image": eff_soft_tokens_arg if eff_soft_tokens_arg > 0 else EXPECTED_SOFT_TOKENS,
            "seed": int(args.seed),
        }
        if default_sys_prompt is not None:
            assemble_kw["default_system_prompt"] = default_sys_prompt
        ds_manifest = do_assemble(**assemble_kw)
        stages["assemble_dataset"] = ds_manifest
        hf_dataset_dir = Path(ds_manifest["hf_dataset_dir"])
        train_rec_jsonl = Path(ds_manifest["train_records_jsonl"])

        if tless_jsonl is not None and gc_export_jsonl is not None:
            stages["verify_splits"] = do_verify_splits(
                ws=ws,
                train_paths=[train_rec_jsonl],
                synth_val_paths=synth_val_jsonls,
                tless_jsonl=tless_jsonl,
                gc_export_jsonl=gc_export_jsonl,
                reports_dir=reports_dir,
                logs_dir=logs_dir,
                child_env=child_env,
                label="LucidGemma Arm H",
                allow_spatial_vs_gc_4grams=bool(args.allow_nl_modes),
                require_no_unknown_train_domain=True,
            )

        # Stage 4: Gemma-4 SFT empty-thought chat template + resolved Halo 1.3.0 SFT YAML
        sft_model_dir, sft_marker_override, sft_tmpl_info = resolve_sft_model_and_template(
            base_560_dir, sft_tmpl_dir, model_id=str(args.base_model)
        )
        if sft_tmpl_info is not None:
            stages["prepare_gemma4_sft_template"] = sft_tmpl_info
        resolved_cfg = _build_resolved_sft_config(
            base_cfg,
            spec=spec,
            model_dir=sft_model_dir,
            marker_override=sft_marker_override,
            dataset_dir=hf_dataset_dir,
            output_dir=sft_out,
            lora_r=int(args.lora_r),
            lora_alpha=int(args.lora_alpha),
            lora_dropout=float(args.lora_dropout),
            learning_rate=float(args.learning_rate),
            warmup_ratio=args.warmup_ratio,
            weight_decay=args.weight_decay,
            seed=int(args.seed),
        )
        resolved_cfg_path.write_text(yaml.safe_dump(resolved_cfg, sort_keys=False), encoding="utf-8")

        # Stage 5: Train inside unmodified Halo 1.3.0 + LM-only guard + adapter-check
        try:
            sft_cmd = _resolve_sft_cmd(ws, resolved_cfg_path)
            stages["sft_train"] = run_cmd(sft_cmd, logs_dir / "04_sft_train.log", cwd=str(ws), env=child_env)
        finally:
            if sft_tmpl_info is not None and sft_tmpl_dir.exists():
                _remove_dir_without_following_symlinks(sft_tmpl_dir)

        final_adapter = _resolve_trained_adapter_dir(sft_out)
        stages["restore_adapter_metadata"] = restore_upstream_adapter_metadata(final_adapter, base_560_dir)
        st_mod = importlib.import_module("safetensors")
        with st_mod.safe_open(str(final_adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
            stages["post_sft_lm_only_guard"] = validate_trainable_parameter_names(list(sf.keys()))
        ac_json = reports_dir / "05_adapter_check.json"
        stages["adapter_check"] = run_cmd(
            [
                sys.executable,
                "gemma_trace/scripts/verify_pilot_artifacts.py",
                "adapter-check",
                "--adapter-dir",
                str(final_adapter),
                "--base-dir",
                str(base_560_dir),
                "--expected-soft-tokens",
                str(int(args.expected_soft_tokens)),
                "--expected-rank",
                str(int(args.lora_r)),
                "--require-trained",
                "--output-json",
                str(ac_json),
            ],
            logs_dir / "05_adapter_check.log",
            cwd=str(ws),
            env=child_env,
        )

        # Stage 6: Standalone symlink-free bf16 export at WiSE-FT lambda anchored to W_0
        export_kw: dict[str, Any] = {
            "base_dir": base_560_dir,
            "base_model_id": None if str(args.base_model_dir or "").strip() else str(args.base_model),
            "stages": [ExportStageSpec(adapter_dir=final_adapter, lam=wise_lam, anchor="base")],
            "output_dir": output_dir,
            "expected_soft_tokens": eff_soft_tokens_export,
            "work_dir": work_dir,
            "repo_root": ws,
        }
        if not is_gemma4:
            export_kw["require_processor_config"] = False
        export_manifest = do_export(**export_kw)
        stages["export_merged_model"] = export_manifest

        summary = {
            **plan,
            "dry_run": False,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "final_adapter_dir": str(final_adapter),
            "output_model_dir": str(output_dir),
            "stages": stages,
        }
        (reports_dir / "repro_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Single-node, zero-credential Halo 1.3.0 SFT + WiSE-FT bf16 export reproduction driver for LucidGemma."
        )
    )
    parser.add_argument("--base-model", default=PINNED_MODEL_ID)
    parser.add_argument("--base-revision", default=PINNED_REVISION)
    parser.add_argument(
        "--base-model-dir",
        default="",
        help="Optional pre-prepared 560-soft-token local base snapshot directory (skips prepare_model_560).",
    )
    parser.add_argument("--train-repo", default=DEFAULT_TRAIN_REPO)
    parser.add_argument("--train-repo-revision", default=DEFAULT_TRAIN_REPO_REVISION)
    parser.add_argument("--eval-repo", default=DEFAULT_EVAL_REPO)
    parser.add_argument("--eval-repo-revision", default=DEFAULT_EVAL_REPO_REVISION)
    parser.add_argument("--spatial-train-files", default=",".join(DEFAULT_SPATIAL_TRAIN_FILES))
    parser.add_argument("--real-train-files", default=",".join(DEFAULT_REAL_TRAIN_FILES))
    parser.add_argument("--replay-file", default=DEFAULT_REPLAY_FILE)
    parser.add_argument("--synth-val-files", default=",".join(DEFAULT_SYNTH_VAL_FILES))
    parser.add_argument("--base-config", default=SFT_CONFIG_RELPATH)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=1.5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--save-steps", type=int, default=0)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--train-size", type=int, default=0)
    parser.add_argument("--replay-ratio", type=float, default=0.20)
    parser.add_argument("--replay-repeat", type=int, default=2)
    parser.add_argument("--allow-nl-modes", dest="allow_nl_modes", action="store_true", default=True)
    parser.add_argument("--no-allow-nl-modes", dest="allow_nl_modes", action="store_false")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--wise-ft-lambda", type=float, default=0.70)
    parser.add_argument("--expected-soft-tokens", type=int, default=EXPECTED_SOFT_TOKENS)
    parser.add_argument("--max-image-pixels", type=int, default=None)
    parser.add_argument("--max-image-edge", type=int, default=None)
    parser.add_argument(
        "--default-system-prompt",
        default="",
        help="Optional deterministic explicit system message for rows lacking one (required for Ministral-3).",
    )
    parser.add_argument(
        "--report_to",
        "--report-to",
        dest="report_to",
        default="none",
        help="Must remain 'none' to guarantee offline telemetry-free clean-checkout reproduction.",
    )
    parser.add_argument("--output-dir", default="out/gemma-trace-v5-26b-a4b")
    parser.add_argument("--work-dir", default="")
    parser.add_argument("--skip-eval-firewall", action="store_true", default=False)
    parser.add_argument(
        "--allow-hf-token",
        action="store_true",
        default=False,
        help="Opt-in override allowing ambient HF credentials (disabled by default for Clause-5 purity).",
    )
    parser.add_argument("--output-json", default="")
    parser.add_argument("--dry-run", action="store_true", default=False)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    result = run_halo_sft_repro(args)
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
