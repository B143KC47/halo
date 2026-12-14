#!/usr/bin/env python3
"""Colab GPU (H100 / A100 / G4 80-96 GB) Halo 1.3.0 Pilot Training, WiSE-FT & Eval Fallback Runner.

Mirrors `run_pilot_2k_modal.py` on Google Colab Pro+ GPU VMs so Dec 4 Pilot 2k (`Arm S` vs `Arm H`) runs
end-to-end with zero Modal dependency:
  - Reuses `ColabCLIClient`, `ColabSession`, shell-free WSL exec, `HF_TOKEN` timeout redaction,
    `pack_gemma_trace_bundle`, `make_unique_session_name`, `ensure_modal_importable`, and
    `upload_file_to_gdrive` directly from `gemma_trace/factory/colab_render_farm.py`.
  - Enforces automatic GPU fallback (`H100 -> A100 -> G4`) with optional VRAM-floor verification,
    persistent WSL2 isolated CLI configs under `/home/colab/.config/colab-cli/`,
    and guaranteed `colab stop` teardown in `finally:`.
  - Runs fail-closed `verify_splits.py` (0 violations) with exact `general_check.py` parity, pre-SFT &
    post-SFT strict language-model-only LoRA freeze verification, Halo 1.3.0 SFT (`q/k/v/o_proj`),
    early LoRA adapter archiving (with best-effort rescue download on late failure), streaming PEFT merge
    with untouched-shard symlink deduplication, low-disk sequential WiSE-FT sweep (primary `0.85`,
    sweep `0.70,0.85,1.00`), full 3-point Base frontier (`P0`, `P1`, `P1_think` @ 1120 soft tokens),
    canonical `select_best_wise_ft_lambda` selection, and honest paired Arm S vs Arm H `--v5-pilot-gate`
    (plus standalone offline `--mode pilot-gate`).
  - Downloads compact reports + trained LoRA adapter tarball, uploads to Google Drive, and deletes the local
    tarball ONLY AFTER Drive upload succeeds (never inside `finally:`).
"""

from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import hashlib
import importlib
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gemma_trace.factory.colab_render_farm import (
    DEFAULT_COLAB_BIN,
    DEFAULT_COLAB_HOME,
    DEFAULT_GDRIVE_ACCOUNT,
    DEFAULT_WSL_DISTRO,
    GDRIVE_FOLDER_REPORTS,
    REMOTE_WORKSPACE,
    SINGLE_SHAPE_NO_HIGH_MEM_GPUS,
    VALID_GPUS,
    ColabCLIClient,
    ColabSession,
    _extract_json_marker,
    _redact_cli_args,
    build_colab_wsl_command,
    ensure_modal_importable,
    make_unique_session_name,
    pack_gemma_trace_bundle,
    upload_file_to_gdrive,
)

__all__ = [
    "ALLOWED_LM_LORA_PARAM_RE",
    "ALLOWED_LORA_TARGET_MODULES",
    "BASE_FRONTIER_PROFILES",
    "COLAB_PILOT_MARKER",
    "COLAB_PROBE_MARKER",
    "DEFAULT_GPU_FALLBACK_ORDER",
    "DEFAULT_ISOLATED_CONFIG_SUBDIR",
    "DEFAULT_MIN_DISK_GB",
    "DEFAULT_MIN_VRAM_GB",
    "DEFAULT_PHASH_MAX_HAMMING",
    "DEFAULT_PRIMARY_WISE_FT_LAMBDA",
    "DEFAULT_WISE_FT_LAMBDAS",
    "EXPECTED_SOFT_TOKENS",
    "FORBIDDEN_TRAINABLE_PARAM_RE",
    "GEMMA4_EMPTY_THOUGHT_ANCHOR",
    "GEMMA4_EMPTY_THOUGHT_REPLACEMENT",
    "GEMMA4_SFT_ASSISTANT_MARKER",
    "P1_THINK_SOFT_TOKENS",
    "PINNED_MODEL_ID",
    "PINNED_REVISION",
    "PYTORCH_CU130_INDEX_URL",
    "SFT_CONFIG_RELPATH",
    "WHITEHALO_PIN",
    "ColabCLIClient",
    "ColabSession",
    "PilotInputSources",
    "_redact_cli_args",
    "build_base_frontier_soft_token_manifest",
    "build_colab_wsl_command",
    "build_isolated_config_path",
    "build_remote_pilot_arm_script",
    "build_remote_probe_gpu_script",
    "build_standalone_arm_h_candidate",
    "extract_primary_lambda_comparison",
    "format_lambda_tag",
    "is_capacity_or_transient_colab_error",
    "is_qualifying_wise_ft_candidate",
    "open_colab_gpu_session_with_fallback",
    "pack_train_workspace_bundle",
    "parse_args",
    "parse_gpu_fallback_order",
    "parse_wise_ft_lambdas",
    "patch_gemma4_chat_template_for_sft",
    "prepare_gemma4_sft_template_dir",
    "redact_secrets_in_text",
    "reset_colab_session_kernel",
    "resolve_sft_model_and_template",
    "restore_upstream_adapter_metadata",
    "run_pilot_arm_mode",
    "run_pilot_gate_mode",
    "run_probe_gpu_mode",
    "select_best_wise_ft_candidate",
    "select_jsonl_in_dir",
    "validate_staged_jsonl_images",
    "validate_trainable_parameter_names",
    "wrap_standalone_arm_h_gate_report",
]

DEFAULT_GPU_FALLBACK_ORDER: tuple[str, ...] = ("H100", "A100", "G4")
BASE_FRONTIER_PROFILES: tuple[str, ...] = ("P0", "P1", "P1_think")
PINNED_MODEL_ID = "google/gemma-4-26B-A4B-it"
PINNED_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
EXPECTED_SOFT_TOKENS = 560
P1_THINK_SOFT_TOKENS = 1120
DEFAULT_PRIMARY_WISE_FT_LAMBDA = 0.85
DEFAULT_WISE_FT_LAMBDAS: tuple[float, ...] = (0.7, 0.85, 1.0)
ALLOWED_LORA_TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
SFT_CONFIG_RELPATH = "gemma_trace/configs/v45_lean_pilot2k_sft.yaml"
WHITEHALO_PIN = "whitehalo==1.3.0"
PYTORCH_CU130_INDEX_URL = "https://download.pytorch.org/whl/cu130"
DEFAULT_MIN_VRAM_GB = 75.0
DEFAULT_MIN_DISK_GB = 220.0
DEFAULT_PHASH_MAX_HAMMING = 8
GEMMA4_SFT_ASSISTANT_MARKER = "<channel|>"
GEMMA4_EMPTY_THOUGHT_ANCHOR = (
    "    {%- if thinking_text and thinking_gate -%}\n"
    "        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}\n"
    "    {%- endif -%}"
)
GEMMA4_EMPTY_THOUGHT_REPLACEMENT = (
    "    {%- if thinking_text and thinking_gate -%}\n"
    "        {{- '<|channel>thought\\n' + thinking_text + '\\n<channel|>' -}}\n"
    "    {%- elif role == 'model' and not enable_thinking and not continue_same_model_turn -%}\n"
    "        {{- '<|channel>thought\\n<channel|>' -}}\n"
    "    {%- endif -%}"
)
_GEMMA4_INFERENCE_GEN_ANCHOR = (
    "        {%- if not enable_thinking -%}\n"
    "            {{- '<|channel>thought\\n<channel|>' -}}\n"
    "        {%- endif -%}"
)
DEFAULT_REMOTE_WORK_ROOT = "/content/v5_pilot_run"
DEFAULT_REMOTE_MODEL_560 = "/tmp/gemma-4-26B-A4B-it-560"
DEFAULT_ISOLATED_CONFIG_SUBDIR = ".config/colab-cli"
COLAB_PROBE_MARKER = "__COLAB_TRAIN_PROBE_JSON__:"
COLAB_PILOT_MARKER = "__COLAB_TRAIN_PILOT_JSON__:"
COLAB_VRAM_MARKER = "__COLAB_VRAM_GB__:"

# Companion Halo CLI entrypoints bundled alongside `gemma_trace/` and `halo/**/*.py`.
_OPTIONAL_HALO_SCRIPTS: tuple[str, ...] = (
    "scripts/__init__.py",
    "scripts/cli_arguments.py",
    "scripts/training/sft.py",
    "scripts/training/preference/smpo.py",
    "scripts/after_training/merge_peft_adapters.py",
)

# Strict vision/projector/audio/media-wrapper/mtp freeze guard regex.
FORBIDDEN_TRAINABLE_PARAM_RE = re.compile(
    r"(?:^|[._/])("
    r"vision_tower|vision_model|vision_encoder|embed_vision|visual|"
    r"multi_modal_projector|mm_projector|vision_projector|modal_projector|"
    r"audio_tower|audio_encoder|audio_model|embed_audio|"
    r"media_wrapper|image_newline|image_embed|patch_embed|patch_conv|patch_merger|siglip|mtp"
    r")(?:$|[._/])",
    re.IGNORECASE,
)

# Every trainable parameter / saved adapter weight MUST be anchored strictly inside the language-model
# decoder layers (Gemma 4 / Qwen3.5 dense hybrid / Ministral-3 LM-only projections).
_LM_LAYER_PREFIX = r"(?:^|\.)language_model\.(?:model\.)?layers\.\d+\."
ALLOWED_LM_LORA_PARAM_RE = re.compile(
    _LM_LAYER_PREFIX
    + r"(?:self_attn\.(?P<proj>q_proj|k_proj|v_proj|o_proj)"
    r"|linear_attn\.(?P<lin_proj>in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj))"
    r"\.lora_[AB]\.",
    re.IGNORECASE,
)

_LM_MLP_LORA_PARAM_RE = re.compile(
    _LM_LAYER_PREFIX + r"mlp\.(?P<proj>gate_proj|up_proj|down_proj)\.lora_[AB]\.",
    re.IGNORECASE,
)

_SECRET_ENV_KEYS: tuple[str, ...] = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
)

_NON_DATA_JSONL_TOKENS: tuple[str, ...] = ("cert", "manifest", "diag")

_CAPACITY_OR_TRANSIENT_TOKENS: tuple[str, ...] = (
    "503",
    "429",
    "service unavailable",
    "capacity",
    "unavailable",
    "exhausted",
    "no backend",
    "cannot currently connect to a gpu",
    "timed out",
    "timeout",
    "quota",
    "usage limit",
    "too many sessions",
    "failed to allocate",
)


@dataclass(frozen=True)
class PilotInputSources:
    """Dataset, Arm S results & optional Base reuse inputs supplied as local paths/tars or Google Drive file IDs."""

    spatial_train_path: str = ""
    spatial_train_gdrive_id: str = ""
    synth_val_path: str = ""
    synth_val_gdrive_id: str = ""
    real_anchor_path: str = ""
    real_anchor_gdrive_id: str = ""
    real_val_path: str = ""
    real_val_gdrive_id: str = ""
    vqa_ocr_path: str = ""
    vqa_ocr_gdrive_id: str = ""
    clean_vqa_path: str = ""
    clean_vqa_gdrive_id: str = ""
    replay_jsonl_path: str = ""
    replay_jsonl_gdrive_id: str = ""
    general_check_path: str = ""
    general_check_gdrive_id: str = ""
    reuse_base_path: str = ""
    reuse_base_gdrive_id: str = ""
    arm_s_results_path: str = ""
    arm_s_results_gdrive_id: str = ""

    def has_source(self, prefix: str) -> bool:
        """Return True if either local path or Google Drive ID is populated for `prefix`."""
        local_val = str(getattr(self, f"{prefix}_path", "") or "").strip()
        gdrive_val = str(getattr(self, f"{prefix}_gdrive_id", "") or "").strip()
        return bool(local_val or gdrive_val)

    def local_uploads(self) -> list[tuple[str, Path]]:
        """Return `(key, resolved_local_path)` pairs for all configured local paths (validating existence)."""
        keys = (
            "spatial_train",
            "synth_val",
            "real_anchor",
            "real_val",
            "vqa_ocr",
            "clean_vqa",
            "replay_jsonl",
            "general_check",
            "reuse_base",
            "arm_s_results",
        )
        out: list[tuple[str, Path]] = []
        for key in keys:
            raw = str(getattr(self, f"{key}_path", "") or "").strip()
            if not raw:
                continue
            resolved = Path(raw).expanduser().resolve()
            if not resolved.exists():
                raise FileNotFoundError(f"Configured --{key.replace('_', '-')}-path does not exist: {resolved}")
            out.append((key, resolved))
        return out


def parse_gpu_fallback_order(raw: str | Sequence[str]) -> tuple[str, ...]:
    """Parse comma/space-separated GPU fallback order (e.g. `H100,A100,G4`) into a deduplicated tuple."""
    if isinstance(raw, str):
        tokens = [tok.strip().upper() for tok in raw.replace(",", " ").split() if tok.strip()]
    else:
        tokens = [str(tok).strip().upper() for tok in raw if str(tok).strip()]
    if not tokens:
        raise ValueError("GPU fallback order must contain at least one valid GPU tier (e.g. H100,A100,G4)")
    deduped: list[str] = []
    for gpu in tokens:
        if gpu not in VALID_GPUS or not gpu:
            raise ValueError(f"Unsupported GPU tier {gpu!r}; valid Colab GPUs: {[g for g in VALID_GPUS if g]}")
        if gpu not in deduped:
            deduped.append(gpu)
    return tuple(deduped)


def format_lambda_tag(lam: float) -> str:
    """Format WiSE-FT lambda into a collision-free tag (`0.85 -> '0p85'`, `0.851 -> '0p851'`, `1.0 -> '1p0'`)."""
    val = float(lam)
    if not math.isfinite(val):
        raise ValueError(f"WiSE-FT lambda must be finite, got {lam!r}")
    formatted = f"{val:.6f}".rstrip("0").rstrip(".")
    if "." not in formatted:
        formatted += ".0"
    return formatted.replace(".", "p")


def parse_wise_ft_lambdas(
    raw: str | Sequence[float],
    *,
    primary: float = DEFAULT_PRIMARY_WISE_FT_LAMBDA,
) -> tuple[float, ...]:
    """Parse WiSE-FT lambda sweep values in `(0.0, 1.0]`, ensuring `primary` (default `0.85`) is present."""
    if not math.isfinite(primary) or not (0.0 < float(primary) <= 1.0):
        raise ValueError(f"primary WiSE-FT lambda must be in (0.0, 1.0], got {primary!r}")
    if isinstance(raw, str):
        vals = [float(tok.strip()) for tok in raw.replace(",", " ").split() if tok.strip()]
    else:
        vals = [float(v) for v in raw]
    if not vals:
        raise ValueError("lambdas must contain at least one value in (0.0, 1.0]")
    out: list[float] = []
    for val in (*vals, float(primary)):
        if not math.isfinite(val) or not (0.0 < val <= 1.0):
            raise ValueError(f"WiSE-FT lambda must be finite in (0.0, 1.0], got {val!r}")
        if not any(math.isclose(val, existing, abs_tol=1.0e-9) for existing in out):
            out.append(round(val, 6))
    return tuple(sorted(out))


def redact_secrets_in_text(text: str, secrets: Iterable[str]) -> str:
    """Replace any non-trivial secret token values in `text` with `<REDACTED_SECRET>`."""
    out = str(text)
    for secret in secrets:
        tok = str(secret or "").strip()
        if len(tok) >= 6 and tok in out:
            out = out.replace(tok, "<REDACTED_SECRET>")
    return out


def select_jsonl_in_dir(root: Path, preferred_names: tuple[str, ...] = ()) -> Path:
    """Resolve primary records JSONL under `root`, skipping `*cert*`/`*manifest*`/`*diag*` unless preferred."""
    for name in preferred_names:
        hits = sorted(p for p in root.rglob(name) if p.is_file())
        if hits:
            return hits[0]
    all_jsonls = sorted(p for p in root.rglob("*.jsonl") if p.is_file())
    if not all_jsonls:
        raise FileNotFoundError(f"No .jsonl file found under staged directory {root}")
    filtered = [p for p in all_jsonls if not any(tok in p.stem.lower() for tok in _NON_DATA_JSONL_TOKENS)]
    candidates = filtered or all_jsonls
    if len(candidates) == 1:
        return candidates[0]
    candidates.sort(key=lambda p: (0 if "record" in p.stem.lower() else 1, len(p.parts), -p.stat().st_size, p.name))
    return candidates[0]


def validate_trainable_parameter_names(param_names: Iterable[str], *, allow_mlp: bool = False) -> dict[str, Any]:
    """Require LM attention LoRA by default. Only explicit MLP ablations may also adapt gate/up/down projections."""
    cleaned = [str(name).strip() for name in param_names if str(name).strip()]
    if not cleaned:
        raise ValueError("Trainable parameter list is empty; refusing unverified adapter configuration")

    forbidden_hits: list[str] = []
    unexpected_hits: list[str] = []
    projections: set[str] = set()
    for name in cleaned:
        if FORBIDDEN_TRAINABLE_PARAM_RE.search(name):
            forbidden_hits.append(name)
            continue
        match = ALLOWED_LM_LORA_PARAM_RE.search(name)
        if match is None and allow_mlp:
            match = _LM_MLP_LORA_PARAM_RE.search(name)
        if match is None:
            unexpected_hits.append(name)
        else:
            projections.add(match[match.lastgroup].lower())

    if forbidden_hits:
        raise ValueError(
            "Trainable parameter vision-freeze guard FAILED: forbidden vision/projector/audio/media-wrapper "
            f"parameters detected ({len(forbidden_hits)}): {forbidden_hits[:10]}"
        )
    if unexpected_hits:
        raise ValueError(
            "Trainable parameter scope guard FAILED: parameters outside the allowed LM LoRA projections "
            f"({len(unexpected_hits)}): {unexpected_hits[:10]}"
        )
    return {
        "passed": True,
        "trainable_param_count": len(cleaned),
        "forbidden_hits": [],
        "unexpected_hits": [],
        "adapted_projections": sorted(projections),
    }


def _atomic_write_bytes(dst: Path, payload: bytes) -> None:
    """Write `payload` to `dst` atomically via same-directory temp file + `os.replace`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(dst))
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _remove_dir_without_following_symlinks(target: Path) -> None:
    """Remove `target` recursively, unlinking symlinks (files or dirs) without ever traversing into targets."""
    try:
        os.lstat(target)
    except FileNotFoundError:
        return
    if target.is_symlink() or not target.is_dir():
        try:
            os.unlink(target)
        except PermissionError:
            if target.is_symlink() and os.name == "nt":
                os.rmdir(target)
            else:
                raise
        return
    with os.scandir(target) as it:
        entries = list(it)
    for entry in entries:
        epath = Path(entry.path)
        if entry.is_symlink() or not entry.is_dir(follow_symlinks=False):
            try:
                os.unlink(epath)
            except PermissionError:
                if entry.is_symlink() and os.name == "nt":
                    os.rmdir(epath)
                else:
                    raise
        else:
            _remove_dir_without_following_symlinks(epath)
    os.rmdir(target)


def patch_gemma4_chat_template_for_sft(orig_jinja: str) -> str:
    """Patch canonical Gemma 4 `chat_template.jinja` so `enable_thinking=False` model turns emit empty thought tags.

    Matches upstream inference generation prompt (`add_generation_prompt=True, enable_thinking=False`) which ALWAYS
    emits `<|turn>model\\n<|channel>thought\\n<channel|>`, including before `tool_calls`, eliminating the `13.3x`
    train/eval distribution shift while leaving `continue_same_model_turn=True` and `enable_thinking=True` intact.
    """
    n_anchor = orig_jinja.count(GEMMA4_EMPTY_THOUGHT_ANCHOR)
    if n_anchor != 1:
        raise ValueError(
            f"Expected exact 1 occurrence of GEMMA4_EMPTY_THOUGHT_ANCHOR in chat_template.jinja, found {n_anchor}"
        )
    n_gen = orig_jinja.count(_GEMMA4_INFERENCE_GEN_ANCHOR)
    if n_gen != 1:
        raise ValueError(
            f"Expected exact 1 occurrence of _GEMMA4_INFERENCE_GEN_ANCHOR in chat_template.jinja, found {n_gen}"
        )
    patched = orig_jinja.replace(GEMMA4_EMPTY_THOUGHT_ANCHOR, GEMMA4_EMPTY_THOUGHT_REPLACEMENT, 1)
    if patched == orig_jinja:
        raise ValueError("Gemma 4 chat template patch produced an identical template")
    return patched


def prepare_gemma4_sft_template_dir(base_560_dir: Path, dst_dir: Path) -> dict[str, Any]:
    """Create a zero-disk symlinked training-only mirror of `base_560_dir` carrying the patched Gemma 4 template."""
    src = Path(base_560_dir).resolve()
    dst = Path(dst_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Base model snapshot directory not found: {src}")
    dst_res = dst.resolve()
    if dst_res == src or src in dst_res.parents or dst_res in src.parents:
        raise ValueError(
            f"Refusing overlapping Gemma 4 base snapshot and SFT template directories (in-place/parent/child): "
            f"src={src}, dst={dst_res}"
        )
    src_jinja = src / "chat_template.jinja"
    if not src_jinja.is_file():
        raise FileNotFoundError(f"Upstream Gemma 4 chat_template.jinja missing in {src}")

    orig_bytes = src_jinja.read_bytes()
    orig_sha256 = hashlib.sha256(orig_bytes).hexdigest()
    patched_jinja = patch_gemma4_chat_template_for_sft(orig_bytes.decode("utf-8"))
    patched_bytes = patched_jinja.encode("utf-8")

    _remove_dir_without_following_symlinks(dst)
    dst.mkdir(parents=True, exist_ok=True)

    symlinked_entries = 0
    hardlink_fallbacks = 0
    patched_inline_tok_cfg = False
    for entry in sorted(src.iterdir(), key=lambda p: p.name):
        if entry.name == "chat_template.jinja":
            continue
        link_path = dst / entry.name
        if entry.name == "tokenizer_config.json" and entry.is_file():
            tok_cfg = json.loads(entry.read_text(encoding="utf-8"))
            if isinstance(tok_cfg, dict) and isinstance(tok_cfg.get("chat_template"), str):
                tok_cfg = dict(tok_cfg)
                tok_cfg["chat_template"] = patch_gemma4_chat_template_for_sft(tok_cfg["chat_template"])
                _atomic_write_bytes(
                    link_path, (json.dumps(tok_cfg, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
                )
                patched_inline_tok_cfg = True
                continue
        try:
            os.symlink(str(entry), str(link_path), target_is_directory=entry.is_dir())
            symlinked_entries += 1
        except OSError as exc:
            if os.name == "nt" and getattr(exc, "winerror", None) == 1314 and entry.is_file():
                os.link(str(entry), str(link_path))
                hardlink_fallbacks += 1
            else:
                raise

    _atomic_write_bytes(dst / "chat_template.jinja", patched_bytes)

    after_sha256 = hashlib.sha256(src_jinja.read_bytes()).hexdigest()
    if after_sha256 != orig_sha256:
        raise RuntimeError(
            f"Upstream chat_template.jinja SHA-256 mutated unexpectedly: {orig_sha256} -> {after_sha256}"
        )
    return {
        "sft_template_dir": dst.as_posix(),
        "base_model_dir": src.as_posix(),
        "assistant_message_template": GEMMA4_SFT_ASSISTANT_MARKER,
        "upstream_chat_template_sha256": orig_sha256,
        "patched_chat_template_sha256": hashlib.sha256(patched_bytes).hexdigest(),
        "patched_inline_tokenizer_config": patched_inline_tok_cfg,
        "symlinked_entries": symlinked_entries,
        "hardlink_fallbacks": hardlink_fallbacks,
        "upstream_sha256_preserved": True,
    }


def resolve_sft_model_and_template(
    base_560_dir: Path,
    dst_dir: Path,
    *,
    model_id: str = PINNED_MODEL_ID,
) -> tuple[Path, str | None, dict[str, Any] | None]:
    """Resolve SFT model path + assistant marker, failing closed if a Gemma 4 snapshot lacks `chat_template.jinja`."""
    src = Path(base_560_dir)
    src_jinja = src / "chat_template.jinja"
    is_gemma4 = "gemma-4" in str(model_id or "").lower()
    if src_jinja.is_file():
        if is_gemma4 or GEMMA4_EMPTY_THOUGHT_ANCHOR in src_jinja.read_text(encoding="utf-8"):
            info = prepare_gemma4_sft_template_dir(src, dst_dir)
            return Path(dst_dir), GEMMA4_SFT_ASSISTANT_MARKER, info
        return src, None, None
    if is_gemma4 and (src / "config.json").is_file():
        raise FileNotFoundError(
            f"Gemma 4 snapshot at {src} contains config.json but is missing chat_template.jinja; "
            "refusing unaligned SFT fallback"
        )
    return src, None, None


def restore_upstream_adapter_metadata(adapter_dir: Path, base_560_dir: Path) -> dict[str, Any]:
    """Ensure saved LoRA adapter points back to upstream `base_560_dir` and ships unmodified upstream metadata."""
    ad = Path(adapter_dir)
    base = Path(base_560_dir)
    prev_base: str | None = None
    rewrote_base = False
    ac_path = ad / "adapter_config.json"
    if ac_path.is_file():
        ac = json.loads(ac_path.read_text(encoding="utf-8"))
        if isinstance(ac, dict):
            prev_base = None if ac.get("base_model_name_or_path") is None else str(ac.get("base_model_name_or_path"))
            target_base = base.as_posix()
            if prev_base != target_base:
                ac["base_model_name_or_path"] = target_base
                _atomic_write_bytes(ac_path, (json.dumps(ac, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
                rewrote_base = True

    restored_ct_sha: str | None = None
    src_jinja = base / "chat_template.jinja"
    if src_jinja.is_file():
        upstream_bytes = src_jinja.read_bytes()
        upstream_sha = hashlib.sha256(upstream_bytes).hexdigest()
        dst_jinja = ad / "chat_template.jinja"
        _atomic_write_bytes(dst_jinja, upstream_bytes)
        actual_sha = hashlib.sha256(dst_jinja.read_bytes()).hexdigest()
        if actual_sha != upstream_sha:
            raise RuntimeError(f"Restored chat_template.jinja SHA-256 mismatch: {actual_sha} != {upstream_sha}")
        restored_ct_sha = actual_sha

    restored_tok_cfg = False
    src_tok = base / "tokenizer_config.json"
    dst_tok = ad / "tokenizer_config.json"
    if src_tok.is_file() and dst_tok.is_file():
        _atomic_write_bytes(dst_tok, src_tok.read_bytes())
        restored_tok_cfg = True

    copied_proc_cfg = False
    for cfg_name in ("processor_config.json", "preprocessor_config.json"):
        src_proc = base / cfg_name
        dst_proc = ad / cfg_name
        if src_proc.is_file() and not dst_proc.exists():
            _atomic_write_bytes(dst_proc, src_proc.read_bytes())
            copied_proc_cfg = True

    return {
        "adapter_dir": ad.as_posix(),
        "base_model_dir": base.as_posix(),
        "previous_base_model_name_or_path": prev_base,
        "rewrote_base_model_name_or_path": rewrote_base,
        "restored_chat_template_sha256": restored_ct_sha,
        "restored_tokenizer_config": restored_tok_cfg,
        "copied_processor_config": copied_proc_cfg,
    }


def _load_select_best_wise_ft_lambda() -> Callable[[dict[str, dict[str, Any]]], str | None]:
    """Load canonical `select_best_wise_ft_lambda` from `run_pilot_2k_modal` with modal shim fallback."""
    ensure_modal_importable()
    modal_mod = sys.modules.get("modal")
    if modal_mod is not None and not hasattr(modal_mod, "Secret"):

        class _NoopSecret:
            @staticmethod
            def from_name(*_args: Any, **_kwargs: Any) -> object:
                return object()

        modal_mod.Secret = _NoopSecret  # type: ignore[attr-defined]
    mod = importlib.import_module("gemma_trace.train.run_pilot_2k_modal")
    return mod.select_best_wise_ft_lambda


def _mean_seed_metric(
    per_seed_metrics: Mapping[str, Any],
    *keys: str,
    default: float = 0.0,
) -> float:
    """Average the first non-None metric key across seeds from an `eval_trace.py` `per_seed_metrics` block."""
    if not isinstance(per_seed_metrics, Mapping) or not per_seed_metrics:
        return float(default)
    for key in keys:
        vals: list[float] = []
        for metrics in per_seed_metrics.values():
            if isinstance(metrics, Mapping) and metrics.get(key) is not None:
                vals.append(float(metrics[key]))
        if vals:
            return round(sum(vals) / len(vals), 3)
    return float(default)


def build_standalone_arm_h_candidate(
    base_gen_obj: dict[str, Any],
    ft_gen_obj: dict[str, Any],
    sv_obj: dict[str, Any],
    rv_obj: dict[str, Any],
) -> dict[str, Any]:
    """Score a standalone Arm H (awaiting Arm S) checkpoint using real `eval_trace` & `general_check` keys."""
    gc_mod = importlib.import_module("gemma_trace.eval.general_check")
    gen_deltas = gc_mod.compute_general_check_deltas(base_gen_obj, ft_gen_obj)

    sv_seeds = sv_obj.get("per_seed_metrics") or {}
    rv_seeds = rv_obj.get("per_seed_metrics") or {}
    real_macro = _mean_seed_metric(rv_seeds, "t2_t3_scene_macro_pct", "item_accuracy", default=0.0)
    real_cf = _mean_seed_metric(rv_seeds, "cf_bundle_acc_pct", default=0.0)
    synth_acc = _mean_seed_metric(sv_seeds, "t2_t3_scene_macro_pct", "item_accuracy", default=0.0)
    synth_cf = _mean_seed_metric(sv_seeds, "cf_bundle_acc_pct", default=0.0)

    return {
        "pilot_gate_status": "awaiting_arm_s",
        "general_5axis_ok": bool(gen_deltas["passes_general_gate"]),
        "general_mean_drop_pp": float(gen_deltas["mean_drop_pp"]),
        "general_max_axis_drop_pp": float(gen_deltas["max_axis_drop_pp"]),
        "general_check_deltas": gen_deltas,
        "real_macro_pct": real_macro,
        "real_cf_bundle_pct": real_cf,
        "synth_acc_pct": synth_acc,
        "synth_cf_bundle_pct": synth_cf,
    }


def _extract_epistemic_ok(arm_block: Mapping[str, Any]) -> bool:
    """Evaluate strict epistemic guardrail parity (`u_plus_ok`, `f_plus_ok`, `beats_base_convex_frontier`)."""
    if "epistemic_ok" in arm_block:
        return bool(arm_block["epistemic_ok"])
    if any(k in arm_block for k in ("u_plus_ok", "f_plus_ok", "beats_base_convex_frontier")):
        return (
            bool(arm_block.get("u_plus_ok", False))
            and bool(arm_block.get("f_plus_ok", False))
            and bool(arm_block.get("beats_base_convex_frontier", False))
        )
    return bool(arm_block.get("gate2_passed", False))


def wrap_standalone_arm_h_gate_report(gate_obj: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize single-arm `eval_trace.py --v5-pilot-gate` output for standalone Arm H (awaiting Arm S).

    Enforces full guardrail parity with Arm S (U+ <= 0.75 * Base, F+ <= 20%, Base convex-hull dominance,
    Synth-Val headroom, and 5-axis General-Check-150) while NEVER marking `decision` as `ARM_S` or `ARM_H`.
    """
    arm_guard = dict(gate_obj.get("arm_s") or {})
    gate1 = dict(gate_obj.get("gate1_synth_val") or {})
    gate2_ok = bool(arm_guard.get("gate2_passed", False))
    epistemic_ok = _extract_epistemic_ok(arm_guard)
    gen_ok = bool(arm_guard.get("general_5axis_ok", False))
    beats_base_real = bool(arm_guard.get("beats_base_real", False))
    synth_gate_ok = bool(gate1.get("passed_compare_bar", False))
    raw_decision = str(gate_obj.get("decision") or "")
    guardrails_passed = bool(
        gate2_ok and epistemic_ok and gen_ok and beats_base_real and synth_gate_ok and raw_decision == "ARM_S"
    )
    return {
        "schema_version": "v5-pilot-gate-standalone-arm-h",
        "pilot_gate_status": "awaiting_arm_s",
        "standalone_guardrail_mode": True,
        "evaluated_arm": "H",
        "decision": "AWAITING_ARM_S" if guardrails_passed else "NO_QUALIFYING_CANDIDATE",
        "raw_single_arm_gate_decision": raw_decision,
        "guardrails_passed": guardrails_passed,
        "gate2_passed": gate2_ok,
        "epistemic_ok": epistemic_ok,
        "general_5axis_ok": gen_ok,
        "beats_base_real": beats_base_real,
        "synth_gate_ok": synth_gate_ok,
        "real_macro_pct": arm_guard.get("real_t2_t3_scene_macro_pct"),
        "real_cf_bundle_pct": arm_guard.get("real_cf_bundle_acc_pct"),
        "synth_acc_pct": gate1.get("arm_s_pct"),
        "arm_h_guardrails": {
            **arm_guard,
            "arm": "ARM_H",
            "epistemic_ok": epistemic_ok,
            "synth_gate_ok": synth_gate_ok,
        },
        "gate1_synth_val": gate1,
    }


def is_qualifying_wise_ft_candidate(rep: Mapping[str, Any], *, arm: str = "S") -> bool:
    """Return True iff `rep` passes ALL hard guardrails for `arm` (NEVER True on guardrail failure!)."""
    if rep.get("standalone_guardrail_mode") or rep.get("schema_version") == "v5-pilot-gate-standalone-arm-h":
        return bool(rep.get("guardrails_passed", False))

    resolved_arm = str(arm).strip().upper()
    if rep.get("schema_version") == "v5-pilot-gate" or "arm_s" in rep:
        decision = str(rep.get("decision") or "")
        gate1 = rep.get("gate1_synth_val") or {}
        if resolved_arm == "H" and isinstance(rep.get("arm_h"), dict):
            arm_h = rep["arm_h"]
            return bool(
                decision == "ARM_H"
                and arm_h.get("gate2_passed")
                and _extract_epistemic_ok(arm_h)
                and arm_h.get("general_5axis_ok")
                and arm_h.get("beats_base_real")
            )
        arm_s = rep.get("arm_s") or {}
        return bool(
            decision == "ARM_S"
            and arm_s.get("gate2_passed")
            and _extract_epistemic_ok(arm_s)
            and arm_s.get("general_5axis_ok")
            and arm_s.get("beats_base_real")
            and gate1.get("passed_compare_bar", True)
        )

    if rep.get("pilot_gate_status") == "awaiting_arm_s":
        return bool(
            rep.get("gate2_passed", False)
            and rep.get("epistemic_ok", False)
            and rep.get("general_5axis_ok", False)
            and rep.get("beats_base_real", False)
            and rep.get("synth_gate_ok", False)
        )
    return str(rep.get("verdict") or "") == "GO"


def build_base_frontier_soft_token_manifest(
    base_profiles: Sequence[str] = BASE_FRONTIER_PROFILES,
    *,
    expected_soft_tokens: int = EXPECTED_SOFT_TOKENS,
    p1_think_soft_tokens: int = P1_THINK_SOFT_TOKENS,
    include_p1_think_matched_560: bool = True,
) -> dict[str, Any]:
    """Explicitly document matched 560-soft-token baselines vs high-res ceiling (`P1_think` @ 1120)."""
    ft_toks = int(expected_soft_tokens)
    think_toks = int(p1_think_soft_tokens)
    entries: dict[str, dict[str, Any]] = {}
    matched_keys: list[str] = []
    unmatched_keys: list[str] = []

    for prof in base_profiles:
        p = str(prof)
        if p == "P1_think":
            if include_p1_think_matched_560 and think_toks != ft_toks:
                mkey = f"P1_think_{ft_toks}"
                entries[mkey] = {
                    "report_key": mkey,
                    "prompt_profile": "P1_think",
                    "soft_tokens": ft_toks,
                    "override_soft_tokens": False,
                    "matched_to_ft_budget": True,
                    "budget_tier": f"matched_{ft_toks}",
                }
                matched_keys.append(mkey)
            is_matched = think_toks == ft_toks
            entries["P1_think"] = {
                "report_key": "P1_think",
                "prompt_profile": "P1_think",
                "soft_tokens": think_toks,
                "override_soft_tokens": not is_matched,
                "matched_to_ft_budget": is_matched,
                "budget_tier": f"matched_{ft_toks}" if is_matched else f"high_res_ceiling_{think_toks}",
            }
            (matched_keys if is_matched else unmatched_keys).append("P1_think")
        else:
            entries[p] = {
                "report_key": p,
                "prompt_profile": p,
                "soft_tokens": ft_toks,
                "override_soft_tokens": False,
                "matched_to_ft_budget": True,
                "budget_tier": f"matched_{ft_toks}",
            }
            matched_keys.append(p)

    return {
        "ft_soft_tokens": ft_toks,
        "p1_think_ceiling_soft_tokens": think_toks,
        "include_p1_think_matched_560": bool(include_p1_think_matched_560),
        "matched_560_profiles": matched_keys,
        "unmatched_high_res_profiles": unmatched_keys,
        "profiles": entries,
    }


def extract_primary_lambda_comparison(
    sweep_results: Mapping[str, Any],
    *,
    primary_lambda: float = DEFAULT_PRIMARY_WISE_FT_LAMBDA,
) -> dict[str, Any]:
    """Extract explicit matched-profile comparison at the predeclared primary lambda (default 0.85)."""
    matched_key: str | None = None
    for k in sweep_results:
        try:
            if math.isclose(float(k), float(primary_lambda), abs_tol=1.0e-9):
                matched_key = str(k)
                break
        except (TypeError, ValueError):
            continue
    if matched_key is None:
        return {
            "primary_lambda": float(primary_lambda),
            "lambda_key": None,
            "present": False,
            "selected_prompt_profile": None,
            "matched_profiles": {},
        }
    entry = sweep_results[matched_key]
    profiles: dict[str, Any] = {}
    for prof in ("P0", "P1"):
        if f"v5_pilot_gate_{prof}_result" in entry:
            profiles[prof] = entry[f"v5_pilot_gate_{prof}_result"]
        elif f"ft_{prof}" in entry and isinstance(entry[f"ft_{prof}"], dict):
            profiles[prof] = entry[f"ft_{prof}"].get("pilot_gate")
    return {
        "primary_lambda": float(primary_lambda),
        "lambda_key": matched_key,
        "present": True,
        "selected_prompt_profile": entry.get("selected_prompt_profile") or entry.get("selected_ft_prompt_profile"),
        "matched_profiles": profiles,
    }


def validate_staged_jsonl_images(jsonl_paths: Sequence[Path]) -> dict[str, Any]:
    """Verify every image referenced by staged JSONLs opens cleanly with PIL BEFORE spending GPU hours on SFT."""
    pil_image_mod = importlib.import_module("PIL.Image")
    checked_files = 0
    checked_rows = 0
    verified_paths: set[Path] = set()

    def _resolve_img_path(raw_ref: Any, base_dir: Path) -> Path:
        p = Path(str(raw_ref))
        if p.is_absolute():
            return p
        for cand in (base_dir / p, base_dir.parent / p, base_dir.parent.parent / p):
            if cand.is_file():
                return cand
        return base_dir / p

    for jp in jsonl_paths:
        if jp is None or not jp.is_file():
            continue
        checked_files += 1
        base_dir = jp.parent
        with jp.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                row = json.loads(line)
                checked_rows += 1
                refs: list[Any] = []
                raw_imgs = row.get("images")
                if isinstance(raw_imgs, list):
                    refs.extend(raw_imgs)
                elif row.get("image"):
                    refs.append(row["image"])
                raw_views = row.get("view_images")
                if isinstance(raw_views, dict):
                    refs.extend(raw_views.values())
                raw_step2 = row.get("step2_outcomes")
                if isinstance(raw_step2, dict):
                    for out_val in raw_step2.values():
                        if isinstance(out_val, dict) and out_val.get("image"):
                            refs.append(out_val["image"])
                for ref in refs:
                    if not ref:
                        continue
                    resolved = _resolve_img_path(ref, base_dir)
                    if resolved in verified_paths:
                        continue
                    if not resolved.is_file():
                        raise FileNotFoundError(
                            f"Staged JSONL {jp}:{line_no} references missing image {ref!r} (resolved={resolved})"
                        )
                    try:
                        with pil_image_mod.open(resolved) as im:
                            im.verify()
                    except Exception as exc:
                        raise ValueError(
                            f"Staged JSONL {jp}:{line_no} references unreadable image {resolved}: {exc}"
                        ) from exc
                    verified_paths.add(resolved)
    return {
        "files_checked": checked_files,
        "rows_checked": checked_rows,
        "unique_images_verified": len(verified_paths),
    }


def _verify_reused_eval_item_parity(report_json: Path, active_jsonl: Path | None, label: str) -> None:
    """Fail closed when a cached Base eval report's item IDs diverge from the active eval JSONL (#289)."""
    if active_jsonl is None or not active_jsonl.is_file() or not report_json.is_file():
        return
    expected_ids: set[str] = set()
    with active_jsonl.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            row = json.loads(ln)
            rid = str(row.get("id") or "").strip()
            if rid:
                expected_ids.add(rid)
    if not expected_ids:
        return
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    rec_ids: set[str] | None = None
    per_seed_recs = rep.get("per_seed_records")
    if isinstance(per_seed_recs, Mapping) and per_seed_recs:
        first_recs = per_seed_recs[sorted(per_seed_recs)[0]]
        if isinstance(first_recs, list) and first_recs:
            rec_ids = {str(r.get("id") or "").strip() for r in first_recs if isinstance(r, Mapping) and r.get("id")}
    elif isinstance(rep.get("records"), list) and rep["records"]:
        rec_ids = {str(r.get("id") or "").strip() for r in rep["records"] if isinstance(r, Mapping) and r.get("id")}
    if rec_ids is not None and rec_ids != expected_ids:
        only_rep = sorted(rec_ids - expected_ids)[:5]
        only_act = sorted(expected_ids - rec_ids)[:5]
        raise ValueError(
            f"Stale cached Base eval report {report_json.name} ({label}) does not match active {active_jsonl.name}: "
            f"cached_n={len(rec_ids)} vs active_n={len(expected_ids)}, only_cached={only_rep}, only_active={only_act}"
        )


def select_best_wise_ft_candidate(
    gate_reports: dict[str, dict[str, Any]],
    *,
    arm: str = "S",
    select_on: str = "synth_val_only",
) -> str | None:
    """Select winning WiSE-FT candidate key for Arm S or Arm H.

    Default `select_on="synth_val_only"` (#289 HIGH #4 anti-cherry-picking): selects strictly on
    `General-Check-150` 5-axis guardrail + `Synth-Val` compare bar & accuracy (tie-breaking toward pre-registered
    `0.85` / `P1`) — NEVER peeking at `T-LESS-180` / real-val metrics before Clause-1 reporting!
    Pass `select_on="real_val_gate"` explicitly only for diagnostic reporting.
    """
    if not gate_reports:
        return None
    if select_on not in ("synth_val_only", "real_val_gate"):
        raise ValueError(f"Unsupported select_on={select_on!r}; expected 'synth_val_only' or 'real_val_gate'")
    resolved_arm = str(arm).strip().upper()
    if resolved_arm == "S":
        return _load_select_best_wise_ft_lambda()(gate_reports, select_on=select_on)

    if select_on == "synth_val_only":

        def _score_arm_h_synth_only(key: str) -> tuple[int, int, float, int]:
            rep = gate_reports[key]
            pref = int(str(key) in ("0.85", "P1"))
            if rep.get("schema_version") == "v5-pilot-gate" and isinstance(rep.get("arm_h"), dict):
                arm_h = rep["arm_h"]
                gate1 = rep.get("gate1_synth_val") or {}
                gen_ok = int(bool(arm_h.get("general_5axis_ok")))
                synth_ok = int(bool(gate1.get("passed_compare_bar", True)))
                synth_acc = float(gate1.get("arm_h_pct") or 0.0)
                return (gen_ok, synth_ok, synth_acc, pref)
            guard = rep.get("arm_h_guardrails") if isinstance(rep.get("arm_h_guardrails"), dict) else rep
            gen_ok = int(bool(rep.get("general_5axis_ok", guard.get("general_5axis_ok", False))))
            synth_ok = int(
                bool(
                    rep.get(
                        "synth_gate_ok",
                        guard.get(
                            "synth_gate_ok", (rep.get("gate1_synth_val") or {}).get("passed_compare_bar", False)
                        ),
                    )
                )
            )
            raw_synth = rep.get("synth_acc_pct", (rep.get("gate1_synth_val") or {}).get("arm_s_pct"))
            synth_acc = float(raw_synth) if raw_synth is not None else 0.0
            return (gen_ok, synth_ok, synth_acc, pref)

        return max(gate_reports, key=_score_arm_h_synth_only)

    decision_rank = {"ARM_H": 3, "ARM_S": 2, "HOLD": 1, "NEITHER": 0, "HALT": -1}

    def _score_arm_h(key: str) -> tuple[int, int, int, int, int, int, int, float, float, float]:
        rep = gate_reports[key]
        if rep.get("schema_version") == "v5-pilot-gate" and isinstance(rep.get("arm_h"), dict):
            decision = str(rep.get("decision") or "")
            arm_h = rep["arm_h"]
            gate1 = rep.get("gate1_synth_val") or {}
            won_h = int(decision == "ARM_H")
            gate2_ok = int(bool(arm_h.get("gate2_passed")))
            epistemic_ok = int(_extract_epistemic_ok(arm_h))
            gen_ok = int(bool(arm_h.get("general_5axis_ok")))
            beats_real = int(bool(arm_h.get("beats_base_real")))
            synth_ok = int(bool(gate1.get("passed_compare_bar", True)))
            d_rank = decision_rank.get(decision, 0)
            real_acc = (
                float(arm_h["real_t2_t3_scene_macro_pct"])
                if arm_h.get("real_t2_t3_scene_macro_pct") is not None
                else -1.0
            )
            real_cf = (
                float(arm_h["real_cf_bundle_acc_pct"]) if arm_h.get("real_cf_bundle_acc_pct") is not None else 0.0
            )
            synth_acc = float(gate1.get("arm_h_pct") or 0.0)
            return (won_h, gate2_ok, epistemic_ok, gen_ok, beats_real, synth_ok, d_rank, real_acc, real_cf, synth_acc)

        # Standalone Arm H (awaiting Arm S): rank strictly on full guardrails BEFORE real_acc!
        guard = rep.get("arm_h_guardrails") if isinstance(rep.get("arm_h_guardrails"), dict) else rep
        gate2_ok = int(bool(rep.get("gate2_passed", guard.get("gate2_passed", False))))
        epistemic_ok = int(bool(rep.get("epistemic_ok", _extract_epistemic_ok(guard))))
        gen_ok = int(bool(rep.get("general_5axis_ok", guard.get("general_5axis_ok", False))))
        beats_real = int(bool(rep.get("beats_base_real", guard.get("beats_base_real", False))))
        synth_ok = int(
            bool(
                rep.get(
                    "synth_gate_ok",
                    guard.get("synth_gate_ok", (rep.get("gate1_synth_val") or {}).get("passed_compare_bar", False)),
                )
            )
        )
        raw_real = rep.get("real_macro_pct", guard.get("real_t2_t3_scene_macro_pct"))
        real_acc = float(raw_real) if raw_real is not None else -1.0
        raw_cf = rep.get("real_cf_bundle_pct", guard.get("real_cf_bundle_acc_pct"))
        real_cf = float(raw_cf) if raw_cf is not None else 0.0
        raw_synth = rep.get("synth_acc_pct", (rep.get("gate1_synth_val") or {}).get("arm_s_pct"))
        synth_acc = float(raw_synth) if raw_synth is not None else 0.0
        return (0, gate2_ok, epistemic_ok, gen_ok, beats_real, synth_ok, 0, real_acc, real_cf, synth_acc)

    return max(gate_reports, key=_score_arm_h)


def build_isolated_config_path(
    client: ColabCLIClient,
    session_name: str,
    *,
    isolated_config_dir: str = "",
) -> str:
    """Return a persistent isolated Colab CLI config path under existing `/home/colab/.config/colab-cli/`."""
    base = isolated_config_dir.strip().rstrip("/")
    if not base:
        base = f"{client.colab_home.rstrip('/')}/{DEFAULT_ISOLATED_CONFIG_SUBDIR}"
    return f"{base}/colab_cfg_{session_name}.json"


def _default_probe_session_vram_gb(
    sess: ColabSession,
    *,
    scratch_dir: Path,
    exec_env: dict[str, str] | None = None,
) -> float | None:
    """Run a tiny `nvidia-smi` probe on an allocated session to verify GPU VRAM >= `min_vram_gb`."""
    probe_src = (
        "import subprocess, sys\n"
        "p = subprocess.run(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'], "
        "capture_output=True, text=True, check=False)\n"
        "vals = [float(ln.strip()) for ln in p.stdout.splitlines() if ln.strip()]\n"
        "gb = round(max(vals) / 1024.0, 2) if vals else 0.0\n"
        f"sys.stdout.write({COLAB_VRAM_MARKER!r} + str(gb) + chr(10))\n"
        "sys.stdout.flush()\n"
    )
    script_path = _write_temp_script(scratch_dir, f"vram_probe_{sess.session_name}.py", probe_src)
    out = sess.exec_file(script_path, timeout_sec=120.0, env=exec_env)
    for line in reversed(out.splitlines()):
        stripped = line.strip()
        if stripped.startswith(COLAB_VRAM_MARKER):
            return float(stripped[len(COLAB_VRAM_MARKER) :])
    return None


def is_capacity_or_transient_colab_error(exc: BaseException) -> bool:
    """Return True when a Colab provisioning error represents transient capacity/503/timeout unavailability."""
    if isinstance(exc, subprocess.TimeoutExpired):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _CAPACITY_OR_TRANSIENT_TOKENS)


def reset_colab_session_kernel(
    client: ColabCLIClient,
    *,
    config_path: str,
    session_name: str,
    timeout_sec: float = 15.0,
    force: bool = False,
) -> dict[str, Any]:
    """Delete any stale Jupyter kernel on a warm Colab session without stopping/unassigning the GPU VM.

    Safety invariants (Gate 2 `#360`):
      - Sends `X-Colab-Runtime-Proxy-Token` via `add_unredirected_header` so redirects never leak credentials.
      - Inspects `GET /api/kernels/{id}` and skips deleting a `busy` kernel unless `force=True`.
      - Clears `kernel_id`/`session_id`/`running` **ONLY** on terminal HTTP status (`200, 202, 204, 404, 410`) or
        when `kernel_id` was already empty — never clears on `5xx`, auth error, or timeout (prevents orphaning!).
      - Re-reads config JSON under `fcntl.flock` (when POSIX) after network calls and writes atomically via a
        unique `NamedTemporaryFile` preserving original `stat.S_IMODE` (fallback `0o600`) + `fsync` + `os.replace`.
    """
    payload_b64 = base64.urlsafe_b64encode(
        json.dumps(
            {
                "config_path": str(config_path),
                "session_name": str(session_name),
                "timeout": float(timeout_sec),
                "force": bool(force),
            }
        ).encode("utf-8")
    ).decode("ascii")
    helper_py = (
        "import base64, json, os, pathlib, stat, sys, tempfile, urllib.error, urllib.request\n"
        "try:\n"
        "    import fcntl\n"
        "except ImportError:\n"
        "    fcntl = None\n"
        "req_cfg = json.loads(base64.urlsafe_b64decode(sys.argv[1]).decode('utf-8'))\n"
        "p = pathlib.Path(req_cfg['config_path']).expanduser()\n"
        "sname = req_cfg['session_name']\n"
        "tmo = float(req_cfg['timeout'])\n"
        "force = bool(req_cfg.get('force', False))\n"
        "out = {'found': False, 'deleted_kernel': False, 'cleared': False, 'skipped_busy': False, 'http_status': None}\n"
        "def _make_req(u, tok, method='GET'):\n"
        "    r = urllib.request.Request(u, method=method)\n"
        "    r.add_header('X-Colab-Client-Agent', 'vscode')\n"
        "    r.add_unredirected_header('X-Colab-Runtime-Proxy-Token', tok)\n"
        "    return r\n"
        "if p.is_file():\n"
        "    snap = json.loads(p.read_text(encoding='utf-8'))\n"
        "    entry = snap.get(sname) if isinstance(snap, dict) else None\n"
        "    if isinstance(entry, dict):\n"
        "        out['found'] = True\n"
        "        kid = entry.get('kernel_id')\n"
        "        url = str(entry.get('url') or '').rstrip('/')\n"
        "        tok = str(entry.get('token') or '')\n"
        "        should_clear = False\n"
        "        if not kid:\n"
        "            should_clear = True\n"
        "        elif url and tok:\n"
        "            k_url = f'{url}/api/kernels/{kid}'\n"
        "            proceed_delete = True\n"
        "            if not force:\n"
        "                try:\n"
        "                    with urllib.request.urlopen(_make_req(k_url, tok, 'GET'), timeout=tmo) as gr:\n"
        "                        g_status = int(gr.status)\n"
        "                        out['http_status'] = g_status\n"
        "                        g_body = json.loads(gr.read().decode('utf-8', errors='replace') or '{}')\n"
        "                        ex_state = str(g_body.get('execution_state') or '')\n"
        "                        out['execution_state'] = ex_state\n"
        "                        if ex_state == 'busy':\n"
        "                            out['skipped_busy'] = True\n"
        "                            proceed_delete = False\n"
        "                except urllib.error.HTTPError as he:\n"
        "                    code = int(he.code)\n"
        "                    out['http_status'] = code\n"
        "                    if code in (404, 410):\n"
        "                        should_clear = True\n"
        "                        proceed_delete = False\n"
        "                    else:\n"
        "                        out['get_error'] = f'HTTPError:{code}'\n"
        "                        proceed_delete = False\n"
        "                except Exception as exc:\n"
        "                    out['get_error'] = type(exc).__name__\n"
        "                    proceed_delete = False\n"
        "            if proceed_delete:\n"
        "                try:\n"
        "                    with urllib.request.urlopen(_make_req(k_url, tok, 'DELETE'), timeout=tmo) as resp:\n"
        "                        code = int(resp.status)\n"
        "                        out['http_status'] = code\n"
        "                        if code in (200, 202, 204):\n"
        "                            out['deleted_kernel'] = True\n"
        "                            should_clear = True\n"
        "                except urllib.error.HTTPError as he:\n"
        "                    code = int(he.code)\n"
        "                    out['http_status'] = code\n"
        "                    if code in (404, 410):\n"
        "                        should_clear = True\n"
        "                    else:\n"
        "                        out['delete_error'] = f'HTTPError:{code}'\n"
        "                except Exception as exc:\n"
        "                    out['delete_error'] = type(exc).__name__\n"
        "        if should_clear:\n"
        "            lock_path = p.with_suffix(p.suffix + '.lock')\n"
        "            with open(lock_path, 'a+', encoding='utf-8') as lf:\n"
        "                if fcntl is not None:\n"
        "                    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)\n"
        "                try:\n"
        "                    if p.is_file():\n"
        "                        mode = stat.S_IMODE(p.stat().st_mode) or 0o600\n"
        "                        fresh = json.loads(p.read_text(encoding='utf-8'))\n"
        "                        cur = fresh.get(sname) if isinstance(fresh, dict) else None\n"
        "                        if isinstance(cur, dict) and cur.get('kernel_id') == kid:\n"
        "                            cur['kernel_id'] = None\n"
        "                            cur['session_id'] = None\n"
        "                            cur['running'] = None\n"
        "                            fd, tmp_name = tempfile.mkstemp(dir=str(p.parent), prefix=p.name + '.', suffix='.tmp')\n"
        "                            try:\n"
        "                                with os.fdopen(fd, 'w', encoding='utf-8') as tf:\n"
        "                                    tf.write(json.dumps(fresh, indent=2))\n"
        "                                    tf.flush()\n"
        "                                    os.fsync(tf.fileno())\n"
        "                                try:\n"
        "                                    os.chmod(tmp_name, mode)\n"
        "                                except OSError:\n"
        "                                    pass\n"
        "                                os.replace(tmp_name, p)\n"
        "                                out['cleared'] = True\n"
        "                            except Exception:\n"
        "                                if os.path.exists(tmp_name):\n"
        "                                    os.unlink(tmp_name)\n"
        "                                raise\n"
        "                finally:\n"
        "                    if fcntl is not None:\n"
        "                        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)\n"
        "sys.stdout.write(json.dumps(out) + '\\n')\n"
    )
    if client.use_wsl:
        cmd = [
            "wsl",
            "-d",
            client.wsl_distro,
            "--exec",
            "/usr/bin/env",
            f"HOME={client.colab_home}",
            "python3",
            "-c",
            helper_py,
            payload_b64,
        ]
    else:
        cmd = [sys.executable, "-c", helper_py, payload_b64]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(5.0, float(timeout_sec) + 10.0))
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {"found": False, "deleted_kernel": False, "cleared": False, "returncode": proc.returncode}
    except Exception as exc:
        return {"found": False, "deleted_kernel": False, "cleared": False, "error": type(exc).__name__}


@contextlib.contextmanager
def open_colab_gpu_session_with_fallback(
    client: ColabCLIClient,
    *,
    run_id: str,
    session_prefix: str = "gt-train",
    gpu_order: Sequence[str] = DEFAULT_GPU_FALLBACK_ORDER,
    high_mem: bool = True,
    keep_on_exit: bool = False,
    reuse_existing_session: str = "",
    reset_reused_kernel: bool = False,
    isolated_config_dir: str = "",
    min_vram_gb: float | None = None,
    probe_vram_fn: Callable[[ColabSession], float | None] | None = None,
    scratch_dir: Path | None = None,
    exec_env: dict[str, str] | None = None,
    provision_timeout_sec: float = 300.0,
    provision_retries: int = 2,
    provision_backoff_sec: float = 15.0,
) -> Iterator[tuple[ColabSession, str, list[dict[str, Any]]]]:
    """Allocate a Colab GPU session across `gpu_order` (`H100 -> A100 -> G4`) with VRAM guard & `colab stop`."""
    attempts: list[dict[str, Any]] = []
    if reuse_existing_session.strip():
        sess_name = reuse_existing_session.strip()
        cfg_path = build_isolated_config_path(client, sess_name, isolated_config_dir=isolated_config_dir)
        kernel_reset_info: dict[str, Any] | None = None
        if reset_reused_kernel:
            kernel_reset_info = reset_colab_session_kernel(client, config_path=cfg_path, session_name=sess_name)
        sess = ColabSession(
            client,
            session_name=sess_name,
            gpu=parse_gpu_fallback_order(gpu_order)[0],
            high_mem=high_mem,
            config_path=cfg_path,
            reuse_existing=True,
            keep_on_exit=bool(keep_on_exit),
            provision_timeout_sec=provision_timeout_sec,
            provision_retries=1,
            provision_backoff_sec=0.0,
        )
        attempt_rec: dict[str, Any] = {
            "gpu": "reused",
            "session_name": sess_name,
            "status": "reused",
            "config_path": cfg_path,
        }
        if kernel_reset_info is not None:
            attempt_rec["kernel_reset"] = kernel_reset_info
        attempts.append(attempt_rec)
        with sess as active:
            yield active, "reused", attempts
        return

    tiers = parse_gpu_fallback_order(gpu_order)
    last_exc: Exception | None = None
    probe_scratch = scratch_dir or (Path(tempfile.gettempdir()) / "gemma_trace_colab_train")

    for idx, gpu in enumerate(tiers):
        sess_name = make_unique_session_name(session_prefix, run_id, suffix=gpu.lower())
        cfg_path = build_isolated_config_path(client, sess_name, isolated_config_dir=isolated_config_dir)
        # Colab `H100` (80 GB) and `G4` (96 GB) are single-shape accelerators that reject `--high-mem`
        # (`shape=hm`) with HTTP 400 (googlecolab/google-colab-cli#340), whereas `A100` requires
        # `--high-mem` (`shape=hm`) for 80 GB VRAM (without it Colab allocates 40 GB!).
        effective_high_mem = bool(high_mem) and gpu not in SINGLE_SHAPE_NO_HIGH_MEM_GPUS
        sess = ColabSession(
            client,
            session_name=sess_name,
            gpu=gpu,
            high_mem=effective_high_mem,
            config_path=cfg_path,
            reuse_existing=False,
            keep_on_exit=bool(keep_on_exit),
            provision_timeout_sec=provision_timeout_sec,
            provision_retries=provision_retries,
            provision_backoff_sec=provision_backoff_sec,
        )
        try:
            sess.__enter__()
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            last_exc = exc
            attempts.append(
                {
                    "gpu": gpu,
                    "session_name": sess_name,
                    "config_path": cfg_path,
                    "status": "failed",
                    "error": str(exc)[:500],
                }
            )
            if is_capacity_or_transient_colab_error(exc):
                if idx + 1 < len(tiers):
                    sys.stderr.write(
                        f"[colab_train_eval] GPU tier {gpu} unavailable ({type(exc).__name__}); "
                        f"falling back to {tiers[idx + 1]}...\n"
                    )
                    sys.stderr.flush()
                continue
            raise

        # Optional VRAM-floor check right after allocation: stop undersized allocations & fall through cleanly!
        if min_vram_gb is not None:
            try:
                actual_vram_gb = (
                    probe_vram_fn(sess)
                    if probe_vram_fn is not None
                    else _default_probe_session_vram_gb(sess, scratch_dir=probe_scratch, exec_env=exec_env)
                )
            except Exception as exc:
                sess.__exit__(type(exc), exc, exc.__traceback__)
                last_exc = exc
                attempts.append(
                    {
                        "gpu": gpu,
                        "session_name": sess_name,
                        "config_path": cfg_path,
                        "status": "vram_probe_failed",
                        "error": str(exc)[:400],
                    }
                )
                if idx + 1 < len(tiers):
                    continue
                break

            if actual_vram_gb is None or float(actual_vram_gb) < float(min_vram_gb):
                sess.__exit__(None, None, None)
                attempts.append(
                    {
                        "gpu": gpu,
                        "session_name": sess_name,
                        "config_path": cfg_path,
                        "status": "undersized_vram",
                        "vram_gb": actual_vram_gb,
                        "min_vram_gb": float(min_vram_gb),
                    }
                )
                if idx + 1 < len(tiers):
                    sys.stderr.write(
                        f"[colab_train_eval] GPU tier {gpu} returned {actual_vram_gb} GB VRAM "
                        f"(< {min_vram_gb} GB); stopped VM and falling back to {tiers[idx + 1]}...\n"
                    )
                    sys.stderr.flush()
                continue

        attempts.append({"gpu": gpu, "session_name": sess_name, "config_path": cfg_path, "status": "allocated"})
        try:
            yield sess, gpu, attempts
        finally:
            sess.__exit__(None, None, None)
        return

    summary = "; ".join(
        f"{a['gpu']}: {a.get('status')} ({str(a.get('error') or a.get('vram_gb')).replace(chr(10), ' ')[-280:]})"
        for a in attempts
    )
    raise RuntimeError(f"All Colab GPU tiers failed ({', '.join(tiers)}): {summary}") from last_exc


def pack_train_workspace_bundle(repo_root: Path, out_tar_gz: Path) -> dict[str, Any]:
    """Pack `gemma_trace/`, pure-Python `halo/**/*.py`, and Halo SFT/merge entry scripts into one `.tar.gz`."""
    repo_res = repo_root.resolve()
    trace_dir = repo_res / "gemma_trace"
    if not trace_dir.is_dir():
        raise FileNotFoundError(f"Expected gemma_trace/ directory under {repo_res}")

    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gt_bundle_") as tmp_dir:
        base_tar = Path(tmp_dir) / "gemma_trace_only.tar.gz"
        base_meta = pack_gemma_trace_bundle(trace_dir, base_tar)
        bundled_scripts: list[str] = []
        halo_file_count = 0

        with (
            tarfile.open(base_tar, mode="r:gz") as src_tf,
            tarfile.open(out_tar_gz, mode="w:gz", compresslevel=6) as dst_tf,
        ):
            for member in src_tf.getmembers():
                fileobj = src_tf.extractfile(member) if member.isfile() else None
                dst_tf.addfile(member, fileobj)

            halo_dir = repo_res / "halo"
            if halo_dir.is_dir():
                for py_file in sorted(halo_dir.rglob("*.py")):
                    if "__pycache__" in py_file.parts:
                        continue
                    rel = py_file.relative_to(repo_res).as_posix()
                    dst_tf.add(py_file, arcname=rel, recursive=False)
                    halo_file_count += 1

            for rel_script in _OPTIONAL_HALO_SCRIPTS:
                script_path = repo_res / rel_script
                if script_path.is_file():
                    dst_tf.add(script_path, arcname=rel_script, recursive=False)
                    bundled_scripts.append(rel_script)

    return {
        "bundle_path": str(out_tar_gz),
        "gemma_trace_file_count": int(base_meta["file_count"]),
        "halo_file_count": halo_file_count,
        "bundled_halo_scripts": bundled_scripts,
        "total_file_count": int(base_meta["file_count"]) + halo_file_count + len(bundled_scripts),
        "bytes": out_tar_gz.stat().st_size,
    }


def _safe_extract_tar_gz(tar_path: Path, dst_dir: Path) -> list[str]:
    """Safely extract a `.tar.gz` archive rejecting absolute paths and `..` traversal."""
    dst_res = dst_dir.resolve()
    dst_res.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Refusing unsafe tar member path: {member.name!r}")
            target = (dst_res / rel).resolve()
            if dst_res != target and dst_res not in target.parents:
                raise ValueError(f"Tar member escapes destination root: {member.name!r}")
            tf.extract(member, dst_res, filter="data")
            if member.isfile():
                extracted.append(member.name)
    return extracted


def _write_temp_script(scratch_dir: Path, filename: str, script_source: str) -> Path:
    """Validate script syntax via `ast.parse` and write UTF-8 script to `scratch_dir`."""
    ast.parse(script_source, filename=filename)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    dst = scratch_dir / filename
    dst.write_text(script_source, encoding="utf-8")
    return dst


def _resolve_exec_env(hf_token: str = "") -> dict[str, str]:
    """Collect optional non-empty runtime HF token preferring stored OAuth CLI token over stale env `HF_TOKEN`."""
    env: dict[str, str] = {}
    tok = str(hf_token or "").strip()
    if not tok:
        with contextlib.suppress(Exception):
            hf_mod = importlib.import_module("gemma_trace.train.hf_jobs_train_eval")
            tok = str(hf_mod._read_stored_hf_cli_token() or "").strip()
    if not tok:
        tok = str(os.environ.get("HF_TOKEN", "")).strip()
    if tok:
        env["HF_TOKEN"] = tok
    return env


def _sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_remote_probe_gpu_script(
    *,
    min_vram_gb: float = DEFAULT_MIN_VRAM_GB,
    min_disk_gb: float = DEFAULT_MIN_DISK_GB,
    check_halo_install: bool = False,
    whitehalo_spec: str = WHITEHALO_PIN,
    pytorch_index_url: str = PYTORCH_CU130_INDEX_URL,
) -> str:
    """Return an `ast.parse`-clean remote Python probe script inspecting GPU VRAM, CUDA, disk & Halo readiness."""
    cfg = {
        "min_vram_gb": float(min_vram_gb),
        "min_disk_gb": float(min_disk_gb),
        "check_halo_install": bool(check_halo_install),
        "whitehalo_spec": str(whitehalo_spec),
        "pytorch_index_url": str(pytorch_index_url),
        "marker": COLAB_PROBE_MARKER,
    }
    cfg_json = json.dumps(cfg, sort_keys=True)
    return f"""import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

CFG = json.loads({cfg_json!r})


def _pkg_version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


gpu_info = {{"detected": False, "gpus": [], "max_vram_mb": 0, "max_vram_gb": 0.0}}
nvsmi = subprocess.run(
    [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ],
    capture_output=True,
    text=True,
    check=False,
)
if nvsmi.returncode == 0 and nvsmi.stdout.strip():
    gpus = []
    for line in nvsmi.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            tot_mb = int(float(parts[1]))
            free_mb = int(float(parts[2]))
            gpus.append(
                {{
                    "name": parts[0],
                    "memory_total_mb": tot_mb,
                    "memory_total_gb": round(tot_mb / 1024.0, 2),
                    "memory_free_mb": free_mb,
                    "memory_free_gb": round(free_mb / 1024.0, 2),
                    "driver_version": parts[3],
                }}
            )
    if gpus:
        max_mb = max(g["memory_total_mb"] for g in gpus)
        gpu_info = {{
            "detected": True,
            "gpus": gpus,
            "max_vram_mb": max_mb,
            "max_vram_gb": round(max_mb / 1024.0, 2),
        }}

torch_info = {{"installed": False}}
try:
    import torch

    cuda_avail = bool(torch.cuda.is_available())
    torch_info = {{
        "installed": True,
        "version": str(torch.__version__),
        "cuda_version": getattr(torch.version, "cuda", None),
        "cuda_available": cuda_avail,
        "device_count": int(torch.cuda.device_count()) if cuda_avail else 0,
        "device_name": str(torch.cuda.get_device_name(0)) if cuda_avail else None,
        "compute_capability": list(torch.cuda.get_device_capability(0)) if cuda_avail else None,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if cuda_avail else False,
    }}
except Exception as exc:
    torch_info = {{"installed": False, "error": str(exc)[:300]}}

disks = {{}}
for mount in ("/content", "/tmp", "/"):
    if Path(mount).exists():
        du = shutil.disk_usage(mount)
        disks[mount] = {{
            "total_gb": round(du.total / (1024**3), 2),
            "free_gb": round(du.free / (1024**3), 2),
        }}

ram_gb = None
meminfo = Path("/proc/meminfo")
if meminfo.exists():
    for line in meminfo.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemTotal:"):
            ram_gb = round(int(line.split()[1]) / (1024**2), 2)
            break

packages = {{
    pkg: _pkg_version(pkg)
    for pkg in (
        "whitehalo",
        "halo",
        "transformers",
        "peft",
        "trl",
        "datasets",
        "accelerate",
        "safetensors",
        "tokenizers",
        "huggingface_hub",
        "gdown",
    )
}}

halo_dry_run = None
if CFG["check_halo_install"]:
    dr = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--dry-run",
            "--extra-index-url",
            CFG["pytorch_index_url"],
            CFG["whitehalo_spec"],
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    halo_dry_run = {{
        "returncode": int(dr.returncode),
        "ok": dr.returncode == 0,
        "tail": (dr.stdout + "\\n" + dr.stderr).strip()[-1000:],
    }}

content_free_gb = float(disks.get("/content", {{}}).get("free_gb", 0.0))
vram_ok = float(gpu_info["max_vram_gb"]) >= float(CFG["min_vram_gb"])
disk_ok = content_free_gb >= float(CFG["min_disk_gb"])
bf16_ok = bool(torch_info.get("bf16_supported", False))
py_ge_312 = bool(sys.version_info >= (3, 12))
halo_install_ok = (not CFG["check_halo_install"]) or bool((halo_dry_run or {{}}).get("ok", False))

payload = {{
    "schema_version": "colab-train-probe-v1",
    "python_version": platform.python_version(),
    "cpu_count": os.cpu_count(),
    "ram_total_gb": ram_gb,
    "gpu": gpu_info,
    "torch": torch_info,
    "disks": disks,
    "packages": packages,
    "halo_dry_run": halo_dry_run,
    "checks": {{
        "min_vram_gb": float(CFG["min_vram_gb"]),
        "min_disk_gb": float(CFG["min_disk_gb"]),
        "vram_ok": vram_ok,
        "disk_ok": disk_ok,
        "bf16_ok": bf16_ok,
        "py_ge_312": py_ge_312,
        "halo_install_ok": halo_install_ok,
        "ready_for_gemma4_26b": bool(vram_ok and disk_ok and bf16_ok and py_ge_312 and halo_install_ok),
    }},
}}
sys.stdout.write(CFG["marker"] + json.dumps(payload, sort_keys=True) + "\\n")
sys.stdout.flush()
"""


def build_remote_pilot_arm_script(spec: dict[str, Any]) -> str:
    """Return an `ast.parse`-clean remote Colab GPU training, WiSE-FT & eval script.

    Guarantees:
      - Zero `stderr=sys.stderr` (Jupyter `OutStream.fileno()` safe; logs written to real files & secret-redacted).
      - Explicit `sys.modules` eviction of stale `gemma_trace*` and `halo*` modules after workspace unpack.
      - Pre-SFT VRAM (`>= min_vram_gb`) & single-overlay `/content` disk (`>= min_disk_gb`, default 165 GB) check.
      - Exact `verify_splits.py` <-> `general_check.py` parity (canonical export from active `vqa_ocr`).
      - Pre-SFT & post-SFT strict LM-only LoRA freeze guard (`language_model.layers.<idx>.self_attn.{q,k,v,o}_proj`).
      - Early trained LoRA adapter tarball written immediately after `adapter-check` BEFORE WiSE-FT/eval sweep.
      - Untouched safetensors shard symlink deduplication after `streaming_merge` + non-final checkpoint purge.
      - Full 3-point Base frontier (`P0`, `P1`, `P1_think` @ 1120 soft tokens) + honest Arm S vs Arm H gating.
      - Canonical `select_best_wise_ft_lambda` selection exporting `best_arm_{arm}_{synth_val,real_val,general_check}.json`.
    """
    spec_json = json.dumps(spec, sort_keys=True)
    return f"""import hashlib
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

SPEC = json.loads({spec_json!r})

FORBIDDEN_TRAINABLE_PARAM_RE = re.compile(
    r"(?:^|[._/])("
    r"vision_tower|vision_model|vision_encoder|embed_vision|visual|"
    r"multi_modal_projector|mm_projector|vision_projector|modal_projector|"
    r"audio_tower|audio_encoder|audio_model|embed_audio|"
    r"media_wrapper|image_newline|image_embed|patch_embed|siglip"
    r")(?:$|[._/])",
    re.IGNORECASE,
)
ALLOWED_LM_LORA_PARAM_RE = re.compile(
    r"(?:^|\\.)language_model\\.layers\\.\\d+\\.self_attn\\.(?P<proj>q_proj|k_proj|v_proj|o_proj)\\.lora_[AB]\\.",
    re.IGNORECASE,
)
_SECRET_ENV_KEYS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")
_NON_DATA_JSONL_TOKENS = ("cert", "manifest", "diag")


def _active_secrets(env: dict[str, str]) -> list[str]:
    vals: list[str] = []
    for k in _SECRET_ENV_KEYS:
        v = str(env.get(k, "") or os.environ.get(k, "")).strip()
        if len(v) >= 6 and v not in vals:
            vals.append(v)
    return vals


def _redact_text(text: str, env: dict[str, str]) -> str:
    out = str(text)
    for secret in _active_secrets(env):
        if secret in out:
            out = out.replace(secret, "<REDACTED_SECRET>")
    return out


def _sanitize_log_file(log_path: Path, env: dict[str, str]) -> None:
    secrets = _active_secrets(env)
    if not secrets or not log_path.is_file():
        return
    raw = log_path.read_text(encoding="utf-8", errors="replace")
    redacted = _redact_text(raw, env)
    if redacted != raw:
        log_path.write_text(redacted, encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _validate_trainable_names(names: list[str], stage: str) -> dict[str, Any]:
    cleaned = [str(n).strip() for n in names if str(n).strip()]
    if not cleaned:
        raise AssertionError(f"{{stage}}: trainable parameter list is empty")
    forbidden = [n for n in cleaned if FORBIDDEN_TRAINABLE_PARAM_RE.search(n)]
    if forbidden:
        raise AssertionError(
            f"{{stage}}: forbidden vision/projector/audio/media-wrapper trainable params ({{len(forbidden)}}): "
            f"{{forbidden[:10]}}"
        )
    unexpected = [n for n in cleaned if ALLOWED_LM_LORA_PARAM_RE.search(n) is None]
    if unexpected:
        raise AssertionError(
            f"{{stage}}: unexpected non-LM-attention-LoRA trainable params ({{len(unexpected)}}): "
            f"{{unexpected[:10]}}"
        )
    projs = sorted({{ALLOWED_LM_LORA_PARAM_RE.search(n).group("proj").lower() for n in cleaned}})
    return {{
        "passed": True,
        "stage": stage,
        "trainable_param_count": len(cleaned),
        "forbidden_hits": [],
        "unexpected_hits": [],
        "adapted_projections": projs,
    }}


def _safe_extract_tar(tar_path: Path, dst_dir: Path) -> None:
    dst_res = dst_dir.resolve()
    dst_res.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe tar member path: {{member.name!r}}")
            target = (dst_res / rel).resolve()
            if dst_res != target and dst_res not in target.parents:
                raise ValueError(f"Tar member escapes destination: {{member.name!r}}")
            tf.extract(member, dst_res, filter="data")


def _query_gpu_mem_mb():
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first = proc.stdout.strip().splitlines()[0]
    u_s, t_s = [x.strip() for x in first.split(",")[:2]]
    return int(float(u_s)), int(float(t_s))


def _run_stage_cmd(
    cmd: list[str],
    log_path: Path,
    *,
    cwd: str,
    env: dict[str, str],
    allow_failure: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stop_evt = threading.Event()
    peak_used_mb = 0
    total_mb = 0

    def _poll() -> None:
        nonlocal peak_used_mb, total_mb
        while not stop_evt.is_set():
            snap = _query_gpu_mem_mb()
            if snap is not None:
                u, tot = snap
                if u > peak_used_mb:
                    peak_used_mb = u
                if tot > total_mb:
                    total_mb = tot
            stop_evt.wait(1.0)

    mon = threading.Thread(target=_poll, daemon=True)
    mon.start()
    try:
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                check=False,
            )
    finally:
        stop_evt.set()
        mon.join(timeout=2.0)

    _sanitize_log_file(log_path, env)
    dt = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0 and not allow_failure:
        tail = _redact_text(log_path.read_text(encoding="utf-8", errors="replace")[-4000:], env)
        safe_cmd = [_redact_text(str(x), env) for x in cmd[:6]]
        raise RuntimeError(
            f"Stage command failed (rc={{proc.returncode}}, {{dt}}s): {{safe_cmd}}\\n"
            f"Log ({{log_path.name}}) tail:\\n{{tail}}"
        )
    return {{
        "returncode": int(proc.returncode),
        "seconds": dt,
        "peak_vram_mb": peak_used_mb,
        "total_vram_mb": total_mb,
        "peak_vram_pct": round(100.0 * peak_used_mb / total_mb, 2) if total_mb > 0 else None,
        "log_file": log_path.name,
    }}


def _lambda_tag(lam: float) -> str:
    formatted = f"{{float(lam):.6f}}".rstrip("0").rstrip(".")
    if "." not in formatted:
        formatted += ".0"
    return formatted.replace(".", "p")


def _order_lambdas_low_disk(lambdas: list[float]) -> list[float]:
    unique: list[float] = []
    for lam in lambdas:
        fl = float(lam)
        if not any(math.isclose(fl, existing, abs_tol=1.0e-9) for existing in unique):
            unique.append(fl)
    ones = [x for x in unique if math.isclose(x, 1.0, abs_tol=1.0e-9)]
    others = sorted((x for x in unique if not math.isclose(x, 1.0, abs_tol=1.0e-9)), reverse=True)
    return [*ones, *others]


def _find_jsonl_in_dir(root: Path, preferred_names: tuple[str, ...] = ()) -> Path:
    for name in preferred_names:
        hits = sorted(p for p in root.rglob(name) if p.is_file())
        if hits:
            return hits[0]
    all_jsonls = sorted(p for p in root.rglob("*.jsonl") if p.is_file())
    if not all_jsonls:
        raise FileNotFoundError(f"No .jsonl file found under staged directory {{root}}")
    filtered = [p for p in all_jsonls if not any(tok in p.stem.lower() for tok in _NON_DATA_JSONL_TOKENS)]
    candidates = filtered or all_jsonls
    if len(candidates) == 1:
        return candidates[0]
    candidates.sort(key=lambda p: (0 if "record" in p.stem.lower() else 1, len(p.parts), -p.stat().st_size, p.name))
    return candidates[0]


def _stage_input(
    key: str,
    *,
    remote_path: str,
    gdrive_id: str,
    dst_dir: Path,
    logs_dir: Path,
    env: dict[str, str],
    expect_dir: bool = False,
    preferred_names: tuple[str, ...] = (),
) -> Path | None:
    src_file = Path(remote_path) if remote_path else None
    if (src_file is None or not src_file.exists()) and gdrive_id:
        dl_dst = dst_dir.parent / f"_dl_{{key}}"
        dl_dst.parent.mkdir(parents=True, exist_ok=True)
        last_err = ""
        for attempt in range(3):
            log_p = logs_dir / f"00_gdown_{{key}}_try{{attempt}}.log"
            with log_p.open("w", encoding="utf-8") as lf:
                gdown_py = (
                    "import gdown, sys; "
                    "out = gdown.download(id=sys.argv[1], output=sys.argv[2], quiet=False); "
                    "assert out, 'gdown.download returned empty'"
                )
                res = subprocess.run(
                    [sys.executable, "-c", gdown_py, gdrive_id, str(dl_dst)],
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    env=env,
                    check=False,
                )
            _sanitize_log_file(log_p, env)
            if res.returncode == 0 and dl_dst.exists() and dl_dst.stat().st_size > 0:
                src_file = dl_dst
                break
            last_err = _redact_text(log_p.read_text(encoding="utf-8", errors="replace")[-1000:], env)
            time.sleep(5.0 * (attempt + 1))
        if src_file is None or not src_file.exists():
            raise RuntimeError(f"Failed to download {{key}} (gdrive_id={{gdrive_id}}): {{last_err}}")

    if src_file is None or not src_file.exists():
        return None

    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_file.is_dir():
        return src_file if expect_dir else _find_jsonl_in_dir(src_file, preferred_names)

    if tarfile.is_tarfile(str(src_file)):
        _safe_extract_tar(src_file, dst_dir)
        src_file.unlink(missing_ok=True)
        return dst_dir if expect_dir else _find_jsonl_in_dir(dst_dir, preferred_names)

    if expect_dir:
        raise ValueError(f"Expected directory or tar archive for {{key}}, got plain file {{src_file}}")
    target_jsonl = dst_dir / (src_file.name if src_file.suffix == ".jsonl" else f"{{key}}.jsonl")
    shutil.move(str(src_file), str(target_jsonl))
    return target_jsonl


def _deduplicate_merged_shards(model_560: Path, merged_dir: Path) -> dict[str, Any]:
    deduped: list[str] = []
    saved_bytes = 0
    for sf in sorted(merged_dir.glob("*.safetensors")):
        if sf.is_symlink():
            continue
        base_sf = model_560 / sf.name
        if not base_sf.exists():
            continue
        if sf.stat().st_size != base_sf.stat().st_size:
            continue
        if _sha256_file(sf) == _sha256_file(base_sf):
            saved_bytes += sf.stat().st_size
            target = base_sf.resolve()
            sf.unlink()
            os.symlink(target, sf)
            deduped.append(sf.name)
    return {{
        "deduplicated_shards": len(deduped),
        "shard_names": deduped,
        "saved_gb": round(saved_bytes / (1024**3), 2),
    }}


def _archive_adapter_bundle(
    out_tar: Path,
    *,
    run_id: str,
    final_adapter: Path,
    reports_dir: Path,
    logs_dir: Path | None = None,
) -> dict[str, Any]:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar, mode="w:gz", compresslevel=6) as tf:
        if reports_dir.is_dir():
            tf.add(reports_dir, arcname=f"{{run_id}}/reports")
        if logs_dir is not None and logs_dir.is_dir():
            tf.add(logs_dir, arcname=f"{{run_id}}/logs")
        for fname in (
            "adapter_model.safetensors",
            "adapter_config.json",
            "processor_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "trainer_state.json",
        ):
            fp = final_adapter / fname
            if fp.is_file():
                tf.add(fp, arcname=f"{{run_id}}/adapter/{{fname}}", recursive=False)
    return {{"path": str(out_tar), "bytes": out_tar.stat().st_size}}


def _resolve_arm_s_canonical_reports(arm_s_dir: Path) -> dict[str, Path]:
    resolved: dict[str, Path] = {{}}
    for key, fname in (
        ("synth", "best_arm_S_synth_val.json"),
        ("real", "best_arm_S_real_val.json"),
        ("general", "best_arm_S_general_check.json"),
    ):
        hits = sorted(p for p in arm_s_dir.rglob(fname) if p.is_file())
        if not hits:
            raise FileNotFoundError(f"Missing canonical Arm S report {{fname}} inside {{arm_s_dir}}")
        resolved[key] = hits[0]
    return resolved


def _general_check_item_signature(jsonl_path: Path) -> list[tuple[str, str]]:
    sigs: list[tuple[str, str]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sigs.append((str(row.get("id", "")), str(row.get("prompt", "")).strip()))
    return sorted(sigs)


t_global = time.perf_counter()
ws = Path(SPEC["remote_workspace"])
ws.mkdir(parents=True, exist_ok=True)

# 1. Extract fresh workspace bundle and evict stale gemma_trace* & halo* modules from sys.modules
bundle_tar = Path(SPEC["remote_bundle_tar"])
if not bundle_tar.exists():
    raise FileNotFoundError(f"Missing uploaded workspace bundle: {{bundle_tar}}")
for stale_dir in (ws / "gemma_trace", ws / "halo", ws / "scripts"):
    if stale_dir.exists():
        shutil.rmtree(stale_dir)
_safe_extract_tar(bundle_tar, ws)
for mod_name in [
    k
    for k in list(sys.modules)
    if k in ("gemma_trace", "halo") or k.startswith("gemma_trace.") or k.startswith("halo.")
]:
    sys.modules.pop(mod_name, None)
if str(ws) not in sys.path:
    sys.path.insert(0, str(ws))

run_id = str(SPEC["run_id"])
arm = str(SPEC["arm"]).strip().upper()
work_root = Path(SPEC["remote_work_root"]) / run_id
data_root = work_root / "data"
reports_dir = work_root / "reports"
logs_dir = work_root / "logs"
ckpt_root = work_root / "checkpoints"
hf_home = Path("/content/hf_cache")
for d in (work_root, data_root, reports_dir, logs_dir, ckpt_root, hf_home, hf_home / "datasets"):
    d.mkdir(parents=True, exist_ok=True)

child_env = dict(os.environ)
child_env.update(
    {{
        "PYTHONPATH": str(ws) + (os.pathsep + child_env["PYTHONPATH"] if child_env.get("PYTHONPATH") else ""),
        "HALO_IN_CONTAINER": "1",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": str(hf_home),
        "HF_DATASETS_CACHE": str(hf_home / "datasets"),
        "TMPDIR": str(work_root / "tmp"),
        "TOKENIZERS_PARALLELISM": "false",
    }}
)
(work_root / "tmp").mkdir(parents=True, exist_ok=True)

report: dict[str, Any] = {{
    "schema_version": "colab-train-pilot-v2",
    "run_id": run_id,
    "arm": arm,
    "lambdas": list(SPEC["lambdas"]),
    "primary_lambda": float(SPEC["primary_lambda"]),
    "pinned_model_id": SPEC["model_id"],
    "pinned_revision": SPEC["revision"],
    "status": "running",
    "stages": {{}},
}}


def _save_summary() -> None:
    (reports_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")


# 2. Enforce GPU VRAM >= min_vram_gb AND /content single-overlay disk >= min_disk_gb BEFORE starting!
gpu_snap = _query_gpu_mem_mb()
if gpu_snap is None:
    raise RuntimeError("nvidia-smi detected no GPU in Colab training session")
gpu_total_gb = round(gpu_snap[1] / 1024.0, 2)
content_free_gb = round(shutil.disk_usage("/content").free / (1024**3), 2)
report["hardware"] = {{
    "gpu_total_vram_gb": gpu_total_gb,
    "content_free_gb_start": content_free_gb,
    "min_vram_gb": float(SPEC["min_vram_gb"]),
    "min_disk_gb": float(SPEC["min_disk_gb"]),
}}
if gpu_total_gb < float(SPEC["min_vram_gb"]):
    raise RuntimeError(
        f"GPU VRAM {{gpu_total_gb}} GB is below --min-vram-gb={{SPEC['min_vram_gb']}} required for Gemma 4 26B SFT"
    )
if content_free_gb < float(SPEC["min_disk_gb"]):
    raise RuntimeError(
        f"/content free disk {{content_free_gb}} GB is below --min-disk-gb={{SPEC['min_disk_gb']}} "
        "required for single-overlay 26B bf16 + WiSE-FT"
    )

# 3. Bootstrap Halo 1.3.0 with pytorch-cu130 index + graceful fallback against bundled /content/workspace/halo
if not SPEC.get("skip_pip_bootstrap", False):
    pip_primary = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "--upgrade",
        "--no-cache-dir",
        "--extra-index-url",
        str(SPEC["pytorch_index_url"]),
        "gdown>=5.2",
        "pyyaml>=6.0",
        "typing_extensions>=4.14",
        "aiohttp>=3.12",
        str(SPEC["whitehalo_spec"]),
    ]
    boot_res = _run_stage_cmd(
        pip_primary,
        logs_dir / "00_bootstrap_pip.log",
        cwd=str(ws),
        env=child_env,
        allow_failure=(ws / "halo").is_dir(),
    )
    if boot_res["returncode"] != 0 and (ws / "halo").is_dir():
        pip_fallback = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--upgrade",
            "--no-cache-dir",
            "--extra-index-url",
            str(SPEC["pytorch_index_url"]),
            "gdown>=5.2",
            "pyyaml>=6.0",
            "typing_extensions>=4.14",
            "aiohttp>=3.12",
            "transformers>=5.24.1,<5.25.0",
            "trl>=1.14.2,<1.15.0",
            "peft>=0.22.0,<0.23.0",
            "accelerate>=1.11.0,<1.12.0",
            "datasets>=5.0.1,<6.0.0",
            "tokenizers>=0.23.1,<0.24.0",
            "huggingface-hub>=1.0.0,<2.0.0",
            "ruamel-yaml>=0.19.1,<0.20.0",
            "typer>=0.25.1,<0.26.0",
            "safetensors",
        ]
        fb_res = _run_stage_cmd(
            pip_fallback,
            logs_dir / "00_bootstrap_pip_fallback.log",
            cwd=str(ws),
            env=child_env,
        )
        boot_res["fallback_used"] = True
        boot_res["fallback_result"] = fb_res
    else:
        boot_res["fallback_used"] = False
    importlib.import_module("halo")
    report["stages"]["bootstrap_pip"] = boot_res
    _save_summary()

# 4. Stage input datasets from uploaded tars or Google Drive IDs
inputs_cfg = SPEC["inputs"]
if arm == "S" and (
    str(inputs_cfg.get("real_anchor_remote", "") or "").strip()
    or str(inputs_cfg.get("real_anchor_gdrive_id", "") or "").strip()
):
    raise ValueError("Arm S is pure synthetic and forbids real_anchor input")
staged: dict[str, Path | None] = {{}}
for key, expect_dir, pref in (
    ("spatial_train", False, ("records.jsonl", "spatial_train.jsonl")),
    ("synth_val", False, ("synth_val.jsonl", "records.jsonl")),
    ("real_anchor", False, ("hb_lm_train_anchor.jsonl", "records.jsonl")),
    ("real_val", False, ("tless_real_val.jsonl", "records.jsonl")),
    ("vqa_ocr", False, ("vqa_ocr.jsonl", "vqa_ocr_manifest.jsonl")),
    ("clean_vqa", False, ("clean_vqa.jsonl",)),
    ("replay_jsonl", False, ("concise_replay_400.jsonl", "concise_replay.jsonl")),
    ("general_check", False, ("general_check_150.jsonl",)),
    ("reuse_base", True, ()),
    ("arm_s_results", True, ()),
):
    if key == "real_anchor" and arm == "S":
        staged[key] = None
        continue
    staged[key] = _stage_input(
        key,
        remote_path=str(inputs_cfg.get(f"{{key}}_remote", "") or ""),
        gdrive_id=str(inputs_cfg.get(f"{{key}}_gdrive_id", "") or ""),
        dst_dir=data_root / key,
        logs_dir=logs_dir,
        env=child_env,
        expect_dir=expect_dir,
        preferred_names=pref,
    )

if staged["spatial_train"] is None:
    raise FileNotFoundError("spatial_train input could not be staged")
if arm == "S" and staged["real_anchor"] is not None:
    raise ValueError("Arm S is pure synthetic and forbids real_anchor input")
if arm == "H" and staged["real_anchor"] is None:
    raise FileNotFoundError("Arm H requires real_anchor input")
if not SPEC.get("skip_eval", False) and staged["real_val"] is None:
    raise FileNotFoundError(
        "Evaluation enabled (--skip-eval not set) requires staged real_val (T-LESS-180) input"
    )
from gemma_trace.train.colab_train_eval import validate_staged_jsonl_images

report["stages"]["validate_staged_images"] = validate_staged_jsonl_images(
    [
        p
        for k, p in staged.items()
        if p is not None and k in ("spatial_train", "synth_val", "real_anchor", "real_val", "vqa_ocr", "clean_vqa", "replay_jsonl")
    ]
)
report["staged_inputs"] = {{k: (str(v) if v is not None else None) for k, v in staged.items()}}
_save_summary()

# 5. Prepare pinned 560-token Gemma 4 26B snapshot
model_560 = Path(SPEC["remote_model_560"])
prep_json = reports_dir / "01_prepare_560.json"
report["stages"]["prepare_560"] = _run_stage_cmd(
    [
        sys.executable,
        "gemma_trace/scripts/prepare_model_560.py",
        "--model-id",
        str(SPEC["model_id"]),
        "--revision",
        str(SPEC["revision"]),
        "--output-dir",
        str(model_560),
        "--max-soft-tokens",
        str(int(SPEC["expected_soft_tokens"])),
        "--output-json",
        str(prep_json),
    ],
    logs_dir / "01_prepare_560.log",
    cwd=str(ws),
    env=child_env,
)
report["stages"]["prepare_560"]["manifest"] = json.loads(prep_json.read_text(encoding="utf-8"))
_save_summary()

# 6. Guarantee exact Split Audit <-> general_check.py parity by ALWAYS exporting canonical 150 items from active vqa_ocr
vqa_ocr_path = staged["vqa_ocr"]
if vqa_ocr_path is None:
    vqa_ocr_dir = data_root / "general_check_vqa_ocr"
    vqa_ocr_prep_json = reports_dir / "02a_prepare_vqa_ocr.json"
    report["stages"]["prepare_vqa_ocr"] = _run_stage_cmd(
        [
            sys.executable,
            "gemma_trace/eval/general_check.py",
            "--prepare-vqa-ocr-dir",
            str(vqa_ocr_dir),
            "--output-json",
            str(vqa_ocr_prep_json),
        ],
        logs_dir / "02a_prepare_vqa_ocr.log",
        cwd=str(ws),
        env=child_env,
    )
    vqa_ocr_path = _find_jsonl_in_dir(vqa_ocr_dir, ("vqa_ocr.jsonl", "vqa_ocr_manifest.jsonl"))

canonical_gc_jsonl = data_root / "general_check_150_canonical.jsonl"
gc_export_cmd = [
    sys.executable,
    "gemma_trace/eval/general_check.py",
    "--export-jsonl",
    str(canonical_gc_jsonl),
]
if vqa_ocr_path is not None:
    gc_export_cmd.extend(["--vqa-ocr-jsonl", str(vqa_ocr_path)])
report["stages"]["export_general_check"] = _run_stage_cmd(
    gc_export_cmd,
    logs_dir / "02b_export_general_check.log",
    cwd=str(ws),
    env=child_env,
)
if staged["general_check"] is not None:
    staged_sig = _general_check_item_signature(staged["general_check"])
    canon_sig = _general_check_item_signature(canonical_gc_jsonl)
    if staged_sig != canon_sig:
        raise AssertionError(
            "Staged --general-check JSONL does not match items built by general_check.py with active --vqa-ocr-jsonl; "
            "refusing split-audit vs evaluation parity drift"
        )
gc_export_jsonl = canonical_gc_jsonl

replay_jsonl = staged["replay_jsonl"]
if replay_jsonl is None:
    replay_rows = max(5, round(int(SPEC["train_size"]) * float(SPEC["replay_ratio"])))
    if replay_rows % 5 != 0:
        replay_rows = ((replay_rows // 5) + 1) * 5
    replay_jsonl = data_root / "concise_replay.jsonl"
    replay_json = reports_dir / "02c_concise_replay.json"
    rep_cmd = [
        sys.executable,
        "gemma_trace/train/build_concise_replay.py",
        "--output-jsonl",
        str(replay_jsonl),
        "--total-rows",
        str(replay_rows),
        "--seed",
        str(int(SPEC["seed"])),
        "--tokenizer-json",
        str(model_560 / "tokenizer.json"),
        "--general-check-jsonl",
        str(gc_export_jsonl),
        "--output-json",
        str(replay_json),
    ]
    if staged["clean_vqa"] is not None:
        rep_cmd.extend(["--vqa-manifest-jsonl", str(staged["clean_vqa"])])
    else:
        rep_cmd.extend(["--fetch-real-vqa-dir", str(data_root / "replay_vqa")])
    if vqa_ocr_path is not None:
        rep_cmd.extend(["--exclude-vqa-jsonl", str(vqa_ocr_path)])
    report["stages"]["concise_replay"] = _run_stage_cmd(
        rep_cmd,
        logs_dir / "02c_concise_replay.log",
        cwd=str(ws),
        env=child_env,
    )
    report["stages"]["concise_replay"]["summary"] = json.loads(replay_json.read_text(encoding="utf-8"))
_save_summary()

# 7. Assemble Pilot dataset (`assemble_v45_dataset.py`)
arm_data_dir = data_root / f"assembled_arm_{{arm}}"
assemble_json = reports_dir / f"03_assemble_arm_{{arm}}.json"
asm_cmd = [
    sys.executable,
    "gemma_trace/train/assemble_v45_dataset.py",
    "--spatial-jsonl",
    str(staged["spatial_train"]),
    "--replay-jsonl",
    str(replay_jsonl),
    "--output-dir",
    str(arm_data_dir),
    "--tokenizer-json",
    str(model_560 / "tokenizer.json"),
    "--arm",
    arm,
    "--train-size",
    str(int(SPEC["train_size"])),
    "--dev-size",
    str(int(SPEC["dev_size"])),
    "--replay-ratio",
    str(float(SPEC["replay_ratio"])),
    "--t1-ratio",
    str(float(SPEC["t1_ratio"])),
    "--t2-ratio",
    str(float(SPEC["t2_ratio"])),
    "--t3-ratio",
    str(float(SPEC["t3_ratio"])),
    "--max-length",
    str(int(SPEC["max_length"])),
    "--seed",
    str(int(SPEC["seed"])),
    "--output-json",
    str(assemble_json),
]
if arm == "H" and staged["real_anchor"] is not None:
    asm_cmd.extend(["--real-anchor-jsonl", str(staged["real_anchor"])])
if staged["synth_val"] is not None:
    asm_cmd.extend(["--synth-val-jsonl", str(staged["synth_val"])])
if staged["real_val"] is not None:
    asm_cmd.extend(["--eval-dedup-jsonl", str(staged["real_val"])])
report["stages"]["assemble_dataset"] = _run_stage_cmd(
    asm_cmd,
    logs_dir / "03_assemble_dataset.log",
    cwd=str(ws),
    env=child_env,
)
report["stages"]["assemble_dataset"]["summary"] = json.loads(assemble_json.read_text(encoding="utf-8"))
train_records_jsonl = arm_data_dir / "train_records.jsonl"
hf_dataset_dir = arm_data_dir / "hf_dataset"
active_synth_val = staged["synth_val"] if staged["synth_val"] is not None else (arm_data_dir / "synth_dev_300.jsonl")
_save_summary()

# 8. Fail-closed zero-leakage firewall (`verify_splits.py`) BEFORE loading 26B weights
verify_splits_json = reports_dir / "04_verify_splits.json"
vs_cmd = [
    sys.executable,
    "gemma_trace/scripts/verify_splits.py",
    "--train",
    str(train_records_jsonl),
    "--synth-val",
    str(active_synth_val),
    "--general-check",
    str(gc_export_jsonl),
    "--phash-max-hamming",
    "8",
    "--output-json",
    str(verify_splits_json),
]
if staged["real_val"] is not None:
    vs_cmd.extend(["--real-val", str(staged["real_val"])])
report["stages"]["verify_splits"] = _run_stage_cmd(
    vs_cmd,
    logs_dir / "04_verify_splits.log",
    cwd=str(ws),
    env=child_env,
)
vs_payload = json.loads(verify_splits_json.read_text(encoding="utf-8"))
if not vs_payload.get("passed") or int(vs_payload.get("total_violations", -1)) != 0:
    raise AssertionError(
        f"verify_splits.py FAILED with total_violations={{vs_payload.get('total_violations')}}"
    )
report["stages"]["verify_splits"]["report"] = {{
    "passed": True,
    "total_violations": 0,
    "pairs_checked_count": vs_payload.get("pairs_checked_count"),
}}
_save_summary()

# 9. Write resolved Halo 1.3.0 SFT YAML + pre-SFT container preflight & strict LM-only vision-freeze guard
import yaml

from gemma_trace.train.colab_train_eval import (
    _remove_dir_without_following_symlinks,
    resolve_sft_model_and_template,
    restore_upstream_adapter_metadata,
)

base_cfg_path = ws / SPEC["sft_config_relpath"]
sft_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
sft_out_dir = ckpt_root / f"sft_arm_{{arm}}"
sft_tmpl_dir = work_root / "_gemma4_sft_tmpl"
sft_model_dir, sft_marker_override, sft_tmpl_info = resolve_sft_model_and_template(
    model_560, sft_tmpl_dir, model_id=str(SPEC.get("model_id") or "{PINNED_MODEL_ID}")
)
if sft_tmpl_info is not None:
    report["stages"]["prepare_gemma4_sft_template"] = sft_tmpl_info
sft_cfg["model_name_or_path"] = sft_model_dir.as_posix()
if sft_marker_override is not None:
    sft_cfg["assistant_message_template"] = sft_marker_override
sft_cfg["dataset"] = [hf_dataset_dir.as_posix()]
sft_cfg["output_dir"] = sft_out_dir.as_posix()
sft_cfg["per_device_train_batch_size"] = int(SPEC["per_device_train_batch_size"])
sft_cfg["gradient_accumulation_steps"] = int(SPEC["gradient_accumulation_steps"])
sft_cfg["max_length"] = int(SPEC["max_length"])
sft_cfg["bf16"] = True
sft_cfg["gradient_checkpointing"] = True
sft_cfg["use_peft"] = True
sft_cfg["lora_target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj"]
sft_cfg["seed"] = int(SPEC["seed"])
if SPEC.get("max_steps") is not None:
    sft_cfg["max_steps"] = int(SPEC["max_steps"])
resolved_cfg_path = reports_dir / f"resolved_sft_arm_{{arm}}.yaml"
resolved_cfg_path.write_text(yaml.safe_dump(sft_cfg, sort_keys=False), encoding="utf-8")

preflight_json = reports_dir / "05_preflight_and_vision_guard.json"
preflight_py = (
    "import json, sys, torch\\n"
    "from pathlib import Path\\n"
    "from datasets import load_from_disk\\n"
    "from peft import get_peft_model\\n"
    "from PIL import Image\\n"
    "from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, GenerationConfig\\n"
    "from trl import SFTConfig\\n"
    "from halo.configs.parallelism_arguments import ParallelismArguments\\n"
    "from halo.configs.parser import HaloArgumentParser\\n"
    "from halo.configs.script_arguments import ModelArguments\\n"
    "from halo.configs.sft import SFTScriptArguments\\n"
    "from halo.data.collators.vlm import VLMDataCollator\\n"
    "from halo.data.pipeline.vlm_rows import prepare_vlm_dataset\\n"
    "from halo.data.turn_markers import resolve_eos_token_ids\\n"
    "from halo.model_loading.parallel.peft_setup import build_peft_config\\n"
    "from gemma_trace.train.colab_train_eval import validate_trainable_parameter_names\\n"
    "model_dir, ds_dir, cfg_path, out_json = sys.argv[1:5]\\n"
    "parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))\\n"
    "sft_args, sft_cfg, model_args, _ = parser.parse_yaml_file(yaml_file=cfg_path, allow_extra_keys=False)\\n"
    "model_cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)\\n"
    "gen_cfg = GenerationConfig.from_pretrained(model_dir)\\n"
    "processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=False)\\n"
    "tokenizer = processor.tokenizer\\n"
    "eos_ids = resolve_eos_token_ids(tokenizer, model_cfg, gen_cfg)\\n"
    "img_tok_id = tokenizer.convert_tokens_to_ids(getattr(tokenizer, 'image_token', '<|image|>'))\\n"
    "probe_img = Image.new('RGB', (1344, 960), (120, 140, 160))\\n"
    "probe_txt = processor.apply_chat_template("
    "[{{'role': 'user', 'content': [{{'type': 'image'}}, {{'type': 'text', 'text': 'Probe.'}}]}}], "
    "tokenize=False, add_generation_prompt=True)\\n"
    "probe_enc = processor(text=[probe_txt], images=[[probe_img]], return_tensors='pt', add_special_tokens=False)\\n"
    "probe_tokens = int((probe_enc['input_ids'][0] == img_tok_id).sum().item())\\n"
    "assert probe_tokens == 560, f'Expected exact 560 image tokens, got {{probe_tokens}}'\\n"
    "with torch.device('meta'):\\n"
    "    meta_model = AutoModelForImageTextToText.from_config(model_cfg)\\n"
    "    for p in meta_model.parameters():\\n"
    "        p.requires_grad = False\\n"
    "    peft_cfg = build_peft_config(meta_model, model_args)\\n"
    "    wrapped = get_peft_model(meta_model, peft_cfg)\\n"
    "    trainable_names = [n for n, p in wrapped.named_parameters() if p.requires_grad]\\n"
    "guard = validate_trainable_parameter_names(trainable_names)\\n"
    "raw = load_from_disk(ds_dir)\\n"
    "prep = prepare_vlm_dataset(raw, sft_args, processor, tokenizer, max_length=sft_cfg.max_length, "
    "num_proc=1, eos_token_ids=eos_ids)\\n"
    "train_ds = prep['train']\\n"
    "row_0 = next((r for r in train_ds if len(r['images']) == 0), None)\\n"
    "row_1 = next((r for r in train_ds if len(r['images']) == 1), None)\\n"
    "assert row_0 is not None and row_1 is not None, 'Dataset must contain 0-img replay and 1-img spatial rows'\\n"
    "collator = VLMDataCollator(processor=processor, tokenizer=tokenizer, max_length=sft_cfg.max_length, "
    "train_on_completions_only=sft_args.train_on_completions_only, "
    "response_prompt_template=sft_args.assistant_message_template, "
    "model_config=model_cfg, generation_config=gen_cfg)\\n"
    "b_mix = collator([row_1, row_0])\\n"
    "mix_labels = [int((lbl != -100).sum().item()) for lbl in b_mix['labels']]\\n"
    "assert all(c > 0 for c in mix_labels), f'Zero trainable labels in mixed batch: {{mix_labels}}'\\n"
    "_non_asst_ch_hits = 0\\n"
    "_upstream_dir = sys.argv[5] if len(sys.argv) > 5 else ''\\n"
    "_upstream_jinja_p = Path(_upstream_dir) / 'chat_template.jinja' if _upstream_dir else None\\n"
    "_upstream_jinja_str = _upstream_jinja_p.read_text(encoding='utf-8') if (_upstream_jinja_p and _upstream_jinja_p.is_file()) else None\\n"
    "_ch_close_id = tokenizer.convert_tokens_to_ids('<channel|>')\\n"
    "if sft_args.assistant_message_template == '<channel|>' and _ch_close_id is not None and int(_ch_close_id) >= 0:\\n"
    "    assert _upstream_jinja_str is not None, f'Expected upstream chat_template.jinja via argv[5] (got {{_upstream_dir!r}}) for <channel|> preflight!'\\n"
    "    from halo.data.vlm_render import _decode_message_fields\\n"
    "    _mc = raw['train'].data.column('messages')\\n"
    "    for _mi in range(len(raw['train'])):\\n"
    "        _ml = _mc[_mi].as_py() if hasattr(_mc[_mi], 'as_py') else _mc[_mi]\\n"
    "        for _msg in (_ml or []):\\n"
    "            if str((_msg or {{}}).get('role') or '') == 'assistant':\\n"
    "                continue\\n"
    "            _ct = (_msg or {{}}).get('content')\\n"
    "            _pts = [_ct] if isinstance(_ct, str) else ([str(_p.get('text') or '') for _p in _ct if isinstance(_p, dict) and _p.get('text')] if isinstance(_ct, list) else [])\\n"
    "            for _pt in _pts:\\n"
    "                if '<channel|>' in _pt or int(_ch_close_id) in tokenizer.encode(_pt, add_special_tokens=False):\\n"
    "                    _non_asst_ch_hits += 1\\n"
    "    assert _non_asst_ch_hits == 0, f'Found {{_non_asst_ch_hits}} non-assistant message(s) containing <channel|>!'\\n"
    "    for _r_row, _ids, _lbl in zip([row_1, row_0], b_mix['input_ids'], b_mix['labels']):\\n"
    "        _sup = [int(_t) for _t, _l in zip(_ids.tolist(), _lbl.tolist()) if int(_l) != -100]\\n"
    "        assert _sup and _sup[0] == int(_ch_close_id) and len(_sup) >= 3, f'Bad <channel|> supervised span: {{_sup[:6]}}'\\n"
    "        _rm = [{{k: v for k, v in _decode_message_fields(_m).items() if v is not None}} for _m in (_r_row.get('history') or _r_row.get('messages') or [])]\\n"
    "        if len(_rm) >= 2 and _rm[-1].get('role') == 'assistant' and sum(1 for _m in _rm if _m.get('role') == 'assistant') == 1:\\n"
    "            _u_p = processor.apply_chat_template(_rm[:-1], chat_template=_upstream_jinja_str, tokenize=False, add_generation_prompt=True, enable_thinking=False)\\n"
    "            _t_p = processor.apply_chat_template(_rm, tokenize=False, add_generation_prompt=False, enable_thinking=False)\\n"
    "            _u_ids = tokenizer(_u_p, add_special_tokens=False)['input_ids']\\n"
    "            _t_ids = tokenizer(_t_p, add_special_tokens=False)['input_ids']\\n"
    "            assert _t_ids[:len(_u_ids)] == _u_ids, 'b_mix train prefix != UPSTREAM chat_template.jinja inference prompt!'\\n"
    "res = {{'preflight_passed': True, 'probe_560_tokens': probe_tokens, 'train_rows': len(train_ds), "
    "'assistant_message_template': sft_args.assistant_message_template, 'non_assistant_channel_close_hits': _non_asst_ch_hits, "
    "'mixed_batch_labels': mix_labels, 'pre_sft_vision_guard': guard}}\\n"
    "Path(out_json).write_text(json.dumps(res, indent=2) + chr(10), encoding='utf-8')\\n"
)
report["stages"]["preflight"] = _run_stage_cmd(
    [sys.executable, "-c", preflight_py, str(sft_model_dir), str(hf_dataset_dir), str(resolved_cfg_path), str(preflight_json), str(model_560)],
    logs_dir / "05_preflight.log",
    cwd=str(ws),
    env=child_env,
)
report["stages"]["preflight"]["result"] = json.loads(preflight_json.read_text(encoding="utf-8"))
_save_summary()

# 10. Run Halo 1.3.0 SFT (prefers `halo launch sft --root`, falls back to direct `scripts/training/sft.py`)
halo_bin = shutil.which("halo")
local_sft_script = ws / "scripts" / "training" / "sft.py"
if halo_bin and local_sft_script.is_file():
    sft_cmd = [halo_bin, "launch", "sft", str(resolved_cfg_path), "-n", "1", "--root", str(ws)]
elif local_sft_script.is_file():
    sft_cmd = [sys.executable, str(local_sft_script), str(resolved_cfg_path)]
elif halo_bin:
    sft_cmd = [halo_bin, "launch", "sft", str(resolved_cfg_path), "-n", "1"]
else:
    raise RuntimeError("Neither `halo` CLI nor bundled `scripts/training/sft.py` found")

report["stages"]["sft_train"] = _run_stage_cmd(
    sft_cmd,
    logs_dir / "06_sft_train.log",
    cwd=str(ws),
    env=child_env,
)
_save_summary()

# 11. Resolve final adapter, purge non-final checkpoints, verify strict LM-only LoRA guard & adapter-check
if (sft_out_dir / "adapter_model.safetensors").exists():
    final_adapter = sft_out_dir
else:
    ckpts = sorted(sft_out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"No trained adapter_model.safetensors found in {{sft_out_dir}}")
    final_adapter = ckpts[-1]

for ckpt_dir in sorted(sft_out_dir.glob("checkpoint-*")):
    if ckpt_dir.resolve() != final_adapter.resolve() and ckpt_dir.is_dir():
        shutil.rmtree(ckpt_dir)

report["stages"]["restore_upstream_adapter_metadata"] = restore_upstream_adapter_metadata(final_adapter, model_560)
if sft_tmpl_info is not None:
    _remove_dir_without_following_symlinks(sft_tmpl_dir)

from safetensors import safe_open

with safe_open(str(final_adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
    saved_adapter_keys = list(sf.keys())
post_sft_guard = _validate_trainable_names(saved_adapter_keys, "post_sft_adapter_safetensors")
report["stages"]["post_sft_vision_guard"] = post_sft_guard

adapter_check_json = reports_dir / "06b_adapter_check.json"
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
        str(int(SPEC["expected_soft_tokens"])),
        "--expected-rank",
        "16",
        "--require-trained",
        "--output-json",
        str(adapter_check_json),
    ],
    logs_dir / "06b_adapter_check.log",
    cwd=str(ws),
    env=child_env,
)
report["stages"]["adapter_check"]["result"] = json.loads(adapter_check_json.read_text(encoding="utf-8"))
_save_summary()

# 11b. Archive trained LoRA adapter IMMEDIATELY after adapter-check passes (rescue artifact before WiSE-FT/eval!)
early_adapter_tar = Path(SPEC["remote_adapter_tar"])
report["stages"]["early_adapter_archive"] = _archive_adapter_bundle(
    early_adapter_tar,
    run_id=run_id,
    final_adapter=final_adapter,
    reports_dir=reports_dir,
    logs_dir=logs_dir,
)
_save_summary()

# 12. Streaming merge + processor copy + frozen vision-hash + untouched-shard symlink deduplication
merged_dir = work_root / "tmp_merged"
if merged_dir.exists():
    shutil.rmtree(merged_dir)
merge_py = (
    "import sys\\n"
    "from halo.checkpoint.tools.adapter_merge import merge_peft_adapter\\n"
    "merge_peft_adapter(adapter_dir=sys.argv[1], output_dir=sys.argv[2], streaming=True)\\n"
)
report["stages"]["streaming_merge"] = _run_stage_cmd(
    [sys.executable, "-c", merge_py, str(final_adapter), str(merged_dir)],
    logs_dir / "07_streaming_merge.log",
    cwd=str(ws),
    env=child_env,
)
shutil.copy2(model_560 / "processor_config.json", merged_dir / "processor_config.json")

vh_merged_json = reports_dir / "07b_vision_hash_merged.json"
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
    logs_dir / "07b_vision_hash_merged.log",
    cwd=str(ws),
    env=child_env,
)
report["stages"]["vision_hash_merged"]["result"] = json.loads(vh_merged_json.read_text(encoding="utf-8"))
report["stages"]["deduplicate_merged_shards"] = _deduplicate_merged_shards(model_560, merged_dir)
_save_summary()

# 13. Full 3-point Base Frontier (P0, P1, P1_think @ 1120) + explicit matched 560-soft-token baselines
from gemma_trace.train.colab_train_eval import (
    _verify_reused_eval_item_parity,
    build_base_frontier_soft_token_manifest,
)

base_profiles = tuple(SPEC.get("base_profiles") or ("P0", "P1", "P1_think"))
include_p1_think_560 = bool(SPEC.get("include_p1_think_560", True))
base_token_manifest = build_base_frontier_soft_token_manifest(
    base_profiles,
    expected_soft_tokens=int(SPEC["expected_soft_tokens"]),
    p1_think_soft_tokens=int(SPEC.get("p1_think_soft_tokens", 1120)),
    include_p1_think_matched_560=include_p1_think_560,
)
report["base_frontier_token_budgets"] = base_token_manifest
base_gen_json = reports_dir / "09_eval_base_general_check.json"
base_synth_by_prof: dict[str, Path] = {{}}
base_real_by_prof: dict[str, Path] = {{}}
base_matched_560_synth: dict[str, str] = {{}}
base_matched_560_real: dict[str, str] = {{}}
base_high_res_synth: dict[str, str] = {{}}
base_high_res_real: dict[str, str] = {{}}
reuse_base_dir = staged["reuse_base"]
if reuse_base_dir is not None:
    cand_gen = sorted(reuse_base_dir.rglob("09_eval_base_general_check.json"))
    if cand_gen:
        _verify_reused_eval_item_parity(cand_gen[0], gc_export_jsonl, "general_check")
        shutil.copy2(cand_gen[0], base_gen_json)
    for prof in base_profiles:
        cand_rv = sorted(reuse_base_dir.rglob(f"09_eval_base_{{prof}}_real_val.json"))
        if cand_rv:
            if staged["real_val"] is not None:
                _verify_reused_eval_item_parity(cand_rv[0], staged["real_val"], f"real_val_{{prof}}")
            dst_rv = reports_dir / f"09_eval_base_{{prof}}_real_val.json"
            shutil.copy2(cand_rv[0], dst_rv)
            base_real_by_prof[prof] = dst_rv
        cand_sv = sorted(reuse_base_dir.rglob(f"09_eval_base_{{prof}}_synth_val.json")) or sorted(
            reuse_base_dir.rglob(f"09_eval_base_{{prof}}_synthdev300.json")
        )
        if cand_sv and SPEC.get("reuse_base_synth_val", False):
            _verify_reused_eval_item_parity(cand_sv[0], active_synth_val, f"synth_val_{{prof}}")
            dst_sv = reports_dir / f"09_eval_base_{{prof}}_synth_val.json"
            shutil.copy2(cand_sv[0], dst_sv)
            base_synth_by_prof[prof] = dst_sv
    for extra_mkey in base_token_manifest["matched_560_profiles"]:
        if extra_mkey in base_profiles:
            continue
        cand_m_rv = sorted(reuse_base_dir.rglob(f"09_eval_base_{{extra_mkey}}_real_val.json"))
        if cand_m_rv:
            if staged["real_val"] is not None:
                _verify_reused_eval_item_parity(cand_m_rv[0], staged["real_val"], f"real_val_{{extra_mkey}}")
            dst_m_rv = reports_dir / f"09_eval_base_{{extra_mkey}}_real_val.json"
            shutil.copy2(cand_m_rv[0], dst_m_rv)
            base_matched_560_real[extra_mkey] = str(dst_m_rv)
        cand_m_sv = sorted(reuse_base_dir.rglob(f"09_eval_base_{{extra_mkey}}_synth_val.json"))
        if cand_m_sv and SPEC.get("reuse_base_synth_val", False):
            _verify_reused_eval_item_parity(cand_m_sv[0], active_synth_val, f"synth_val_{{extra_mkey}}")
            dst_m_sv = reports_dir / f"09_eval_base_{{extra_mkey}}_synth_val.json"
            shutil.copy2(cand_m_sv[0], dst_m_sv)
            base_matched_560_synth[extra_mkey] = str(dst_m_sv)

if not SPEC.get("skip_eval", False):
    if not base_gen_json.exists():
        gc_base_cmd = [
            sys.executable,
            "gemma_trace/eval/general_check.py",
            "--model",
            str(model_560),
            "--processor",
            str(model_560),
            "--expected-soft-tokens",
            str(int(SPEC["expected_soft_tokens"])),
            "--output-json",
            str(base_gen_json),
        ]
        if vqa_ocr_path is not None:
            gc_base_cmd.extend(["--vqa-ocr-jsonl", str(vqa_ocr_path)])
        report["stages"]["eval_base_general_check"] = _run_stage_cmd(
            gc_base_cmd,
            logs_dir / "09_eval_base_general_check.log",
            cwd=str(ws),
            env=child_env,
        )

    for prof in base_profiles:
        prof_soft_tokens = (
            int(SPEC.get("p1_think_soft_tokens", 1120))
            if prof == "P1_think"
            else int(SPEC["expected_soft_tokens"])
        )
        if prof not in base_synth_by_prof:
            out_sv = reports_dir / f"09_eval_base_{{prof}}_synth_val.json"
            sv_cmd = [
                sys.executable,
                "gemma_trace/eval/eval_trace.py",
                "--model",
                str(model_560),
                "--processor",
                str(model_560),
                "--expected-soft-tokens",
                str(prof_soft_tokens),
                "--prompt-profile",
                prof,
                "--eval-jsonl",
                str(active_synth_val),
                "--output-json",
                str(out_sv),
            ]
            if prof == "P1_think":
                sv_cmd.append("--override-soft-tokens")
            report["stages"][f"eval_base_{{prof}}_synth"] = _run_stage_cmd(
                sv_cmd,
                logs_dir / f"09_eval_base_{{prof}}_synth.log",
                cwd=str(ws),
                env=child_env,
            )
            base_synth_by_prof[prof] = out_sv

        if staged["real_val"] is not None and prof not in base_real_by_prof:
            out_rv = reports_dir / f"09_eval_base_{{prof}}_real_val.json"
            rv_cmd = [
                sys.executable,
                "gemma_trace/eval/eval_trace.py",
                "--model",
                str(model_560),
                "--processor",
                str(model_560),
                "--expected-soft-tokens",
                str(prof_soft_tokens),
                "--prompt-profile",
                prof,
                "--eval-jsonl",
                str(staged["real_val"]),
                "--closed-loop",
                "--output-json",
                str(out_rv),
            ]
            if prof == "P1_think":
                rv_cmd.append("--override-soft-tokens")
            report["stages"][f"eval_base_{{prof}}_real_val"] = _run_stage_cmd(
                rv_cmd,
                logs_dir / f"09_eval_base_{{prof}}_real_val.log",
                cwd=str(ws),
                env=child_env,
            )
            base_real_by_prof[prof] = out_rv
        if prof == "P1_think" and prof_soft_tokens != int(SPEC["expected_soft_tokens"]):
            base_high_res_synth[prof] = str(base_synth_by_prof[prof])
            if prof in base_real_by_prof:
                base_high_res_real[prof] = str(base_real_by_prof[prof])
        else:
            base_matched_560_synth[prof] = str(base_synth_by_prof[prof])
            if prof in base_real_by_prof:
                base_matched_560_real[prof] = str(base_real_by_prof[prof])

    # Evaluate matched 560-soft-token P1_think baseline so FT (560) is ALWAYS compared apples-to-apples!
    for mkey in base_token_manifest["matched_560_profiles"]:
        if mkey in base_profiles:
            continue
        m_cfg = base_token_manifest["profiles"][mkey]
        if mkey not in base_matched_560_synth:
            out_m_sv = reports_dir / f"09_eval_base_{{mkey}}_synth_val.json"
            report["stages"][f"eval_base_{{mkey}}_synth"] = _run_stage_cmd(
                [
                    sys.executable,
                    "gemma_trace/eval/eval_trace.py",
                    "--model",
                    str(model_560),
                    "--processor",
                    str(model_560),
                    "--expected-soft-tokens",
                    str(int(m_cfg["soft_tokens"])),
                    "--prompt-profile",
                    str(m_cfg["prompt_profile"]),
                    "--eval-jsonl",
                    str(active_synth_val),
                    "--output-json",
                    str(out_m_sv),
                ],
                logs_dir / f"09_eval_base_{{mkey}}_synth.log",
                cwd=str(ws),
                env=child_env,
            )
            base_matched_560_synth[mkey] = str(out_m_sv)
        if staged["real_val"] is not None and mkey not in base_matched_560_real:
            out_m_rv = reports_dir / f"09_eval_base_{{mkey}}_real_val.json"
            report["stages"][f"eval_base_{{mkey}}_real_val"] = _run_stage_cmd(
                [
                    sys.executable,
                    "gemma_trace/eval/eval_trace.py",
                    "--model",
                    str(model_560),
                    "--processor",
                    str(model_560),
                    "--expected-soft-tokens",
                    str(int(m_cfg["soft_tokens"])),
                    "--prompt-profile",
                    str(m_cfg["prompt_profile"]),
                    "--eval-jsonl",
                    str(staged["real_val"]),
                    "--closed-loop",
                    "--output-json",
                    str(out_m_rv),
                ],
                logs_dir / f"09_eval_base_{{mkey}}_real_val.log",
                cwd=str(ws),
                env=child_env,
            )
            base_matched_560_real[mkey] = str(out_m_rv)

    report["stages"]["base_frontier_summary"] = {{
        "ft_soft_tokens": int(SPEC["expected_soft_tokens"]),
        "matched_560_baselines": {{"synth": base_matched_560_synth, "real_val": base_matched_560_real}},
        "high_res_ceiling_baselines": {{"synth": base_high_res_synth, "real_val": base_high_res_real}},
    }}
    _save_summary()

# 14. Low-disk sequential WiSE-FT sweep + honest Arm S vs Arm H gating + canonical winner export
from gemma_trace.train.colab_train_eval import (
    extract_primary_lambda_comparison,
    is_qualifying_wise_ft_candidate,
    select_best_wise_ft_candidate,
    wrap_standalone_arm_h_gate_report,
)

arm_s_canon = _resolve_arm_s_canonical_reports(staged["arm_s_results"]) if staged["arm_s_results"] is not None else None
wise_tmp_root = work_root / "tmp_wise_ft"
wise_tmp_root.mkdir(parents=True, exist_ok=True)
ordered_lambdas = _order_lambdas_low_disk([float(x) for x in SPEC["lambdas"]])
sweep_results: dict[str, Any] = {{}}
best_gate_by_lam: dict[str, dict[str, Any]] = {{}}
best_profile_by_lam: dict[str, str] = {{}}
best_paths_by_lam: dict[str, dict[str, Path | None]] = {{}}

for lam in ordered_lambdas:
    tag = _lambda_tag(lam)
    lam_key = str(lam)
    is_one = math.isclose(lam, 1.0, abs_tol=1.0e-9)
    lam_dir = merged_dir if is_one else (wise_tmp_root / f"wise_ft_lam_{{tag}}")
    lam_entry: dict[str, Any] = {{"lambda": lam, "aliased_to_merged_dir": is_one}}

    try:
        if not is_one:
            lam_manifest_json = reports_dir / f"08_wise_ft_lam_{{tag}}.json"
            lam_entry["wise_ft_merge"] = _run_stage_cmd(
                [
                    sys.executable,
                    "gemma_trace/train/wise_ft_merge.py",
                    "--base-dir",
                    str(model_560),
                    "--merged-dir",
                    str(merged_dir),
                    "--output-dir",
                    str(lam_dir),
                    "--lambda",
                    str(lam),
                    "--expected-soft-tokens",
                    str(int(SPEC["expected_soft_tokens"])),
                    "--output-json",
                    str(lam_manifest_json),
                ],
                logs_dir / f"08_wise_ft_lam_{{tag}}.log",
                cwd=str(ws),
                env=child_env,
            )
            lam_vh_json = reports_dir / f"08_wise_ft_vh_{{tag}}.json"
            lam_entry["vision_hash"] = _run_stage_cmd(
                [
                    sys.executable,
                    "gemma_trace/scripts/verify_pilot_artifacts.py",
                    "vision-hash",
                    "--base-dir",
                    str(model_560),
                    "--merged-dir",
                    str(lam_dir),
                    "--output-json",
                    str(lam_vh_json),
                ],
                logs_dir / f"08_wise_ft_vh_{{tag}}.log",
                cwd=str(ws),
                env=child_env,
            )

        if not SPEC.get("skip_eval", False):
            ft_gen_json = reports_dir / f"10_eval_ft_lam_{{tag}}_general_check.json"
            gc_ft_cmd = [
                sys.executable,
                "gemma_trace/eval/general_check.py",
                "--model",
                str(lam_dir),
                "--processor",
                str(lam_dir),
                "--expected-soft-tokens",
                str(int(SPEC["expected_soft_tokens"])),
                "--output-json",
                str(ft_gen_json),
            ]
            if vqa_ocr_path is not None:
                gc_ft_cmd.extend(["--vqa-ocr-jsonl", str(vqa_ocr_path)])
            lam_entry["general_check"] = _run_stage_cmd(
                gc_ft_cmd,
                logs_dir / f"10_eval_ft_lam_{{tag}}_general_check.log",
                cwd=str(ws),
                env=child_env,
            )
            ft_gen_obj = json.loads(ft_gen_json.read_text(encoding="utf-8"))
            base_gen_obj = json.loads(base_gen_json.read_text(encoding="utf-8"))

            prof_candidates: dict[str, dict[str, Any]] = {{}}
            prof_paths: dict[str, dict[str, Path | None]] = {{}}
            for prof in ("P0", "P1"):
                ft_sv_json = reports_dir / f"10_eval_ft_lam_{{tag}}_{{prof}}_synth_val.json"
                lam_entry[f"eval_{{prof}}_synth"] = _run_stage_cmd(
                    [
                        sys.executable,
                        "gemma_trace/eval/eval_trace.py",
                        "--model",
                        str(lam_dir),
                        "--processor",
                        str(lam_dir),
                        "--expected-soft-tokens",
                        str(int(SPEC["expected_soft_tokens"])),
                        "--prompt-profile",
                        prof,
                        "--eval-jsonl",
                        str(active_synth_val),
                        "--output-json",
                        str(ft_sv_json),
                    ],
                    logs_dir / f"10_eval_ft_lam_{{tag}}_{{prof}}_synth.log",
                    cwd=str(ws),
                    env=child_env,
                )
                ft_rv_json = reports_dir / f"10_eval_ft_lam_{{tag}}_{{prof}}_real_val.json"
                lam_entry[f"eval_{{prof}}_real_val"] = _run_stage_cmd(
                    [
                        sys.executable,
                        "gemma_trace/eval/eval_trace.py",
                        "--model",
                        str(lam_dir),
                        "--processor",
                        str(lam_dir),
                        "--expected-soft-tokens",
                        str(int(SPEC["expected_soft_tokens"])),
                        "--prompt-profile",
                        prof,
                        "--eval-jsonl",
                        str(staged["real_val"]),
                        "--closed-loop",
                        "--output-json",
                        str(ft_rv_json),
                    ],
                    logs_dir / f"10_eval_ft_lam_{{tag}}_{{prof}}_real_val.log",
                    cwd=str(ws),
                    env=child_env,
                )

                gate_json = reports_dir / f"11_v5_pilot_gate_lam_{{tag}}_{{prof}}.json"
                if arm == "S":
                    gate_cmd = [
                        sys.executable,
                        "gemma_trace/eval/eval_trace.py",
                        "--v5-pilot-gate",
                        "--base-synth-json",
                        str(base_synth_by_prof.get("P1", next(iter(base_synth_by_prof.values())))),
                        "--base-frontier-synth-json",
                        *[str(base_synth_by_prof[p]) for p in base_profiles if p in base_synth_by_prof],
                        "--base-real-val-json",
                        str(base_real_by_prof.get("P1", next(iter(base_real_by_prof.values())))),
                        "--base-frontier-real-val-json",
                        *[str(base_real_by_prof[p]) for p in base_profiles if p in base_real_by_prof],
                        "--arm-s-synth-json",
                        str(ft_sv_json),
                        "--arm-s-real-val-json",
                        str(ft_rv_json),
                        "--arm-s-general-json",
                        str(ft_gen_json),
                        "--general-base-json",
                        str(base_gen_json),
                        "--output-json",
                        str(gate_json),
                    ]
                    lam_entry[f"v5_pilot_gate_{{prof}}"] = _run_stage_cmd(
                        gate_cmd,
                        logs_dir / f"11_v5_pilot_gate_lam_{{tag}}_{{prof}}.log",
                        cwd=str(ws),
                        env=child_env,
                    )
                    gate_obj = json.loads(gate_json.read_text(encoding="utf-8"))
                    lam_entry[f"v5_pilot_gate_{{prof}}_result"] = gate_obj
                    prof_candidates[prof] = gate_obj
                    prof_paths[prof] = {{"synth": ft_sv_json, "real": ft_rv_json, "general": ft_gen_json, "gate": gate_json}}
                elif arm_s_canon is not None:
                    # Paired Arm S vs Arm H Section 6 Decision Gate (Arm S -> --arm-s-*, Arm H -> --arm-h-*)
                    gate_cmd = [
                        sys.executable,
                        "gemma_trace/eval/eval_trace.py",
                        "--v5-pilot-gate",
                        "--base-synth-json",
                        str(base_synth_by_prof.get("P1", next(iter(base_synth_by_prof.values())))),
                        "--base-frontier-synth-json",
                        *[str(base_synth_by_prof[p]) for p in base_profiles if p in base_synth_by_prof],
                        "--base-real-val-json",
                        str(base_real_by_prof.get("P1", next(iter(base_real_by_prof.values())))),
                        "--base-frontier-real-val-json",
                        *[str(base_real_by_prof[p]) for p in base_profiles if p in base_real_by_prof],
                        "--arm-s-synth-json",
                        str(arm_s_canon["synth"]),
                        "--arm-s-real-val-json",
                        str(arm_s_canon["real"]),
                        "--arm-s-general-json",
                        str(arm_s_canon["general"]),
                        "--arm-h-synth-json",
                        str(ft_sv_json),
                        "--arm-h-real-val-json",
                        str(ft_rv_json),
                        "--arm-h-general-json",
                        str(ft_gen_json),
                        "--general-base-json",
                        str(base_gen_json),
                        "--output-json",
                        str(gate_json),
                    ]
                    lam_entry[f"v5_pilot_gate_{{prof}}"] = _run_stage_cmd(
                        gate_cmd,
                        logs_dir / f"11_v5_pilot_gate_lam_{{tag}}_{{prof}}.log",
                        cwd=str(ws),
                        env=child_env,
                    )
                    gate_obj = json.loads(gate_json.read_text(encoding="utf-8"))
                    lam_entry[f"v5_pilot_gate_{{prof}}_result"] = gate_obj
                    prof_candidates[prof] = gate_obj
                    prof_paths[prof] = {{"synth": ft_sv_json, "real": ft_rv_json, "general": ft_gen_json, "gate": gate_json}}
                else:
                    # Standalone Arm H without Arm S yet: run identical single-arm --v5-pilot-gate guardrails
                    # (U+ <= 0.75*Base, F+ <= 20%, Base convex-hull, Synth-Val headroom, 5-axis General-Check)
                    # and wrap strictly as awaiting_arm_s (NEVER naming ARM_S or ARM_H without paired gate!).
                    gate_cmd = [
                        sys.executable,
                        "gemma_trace/eval/eval_trace.py",
                        "--v5-pilot-gate",
                        "--base-synth-json",
                        str(base_synth_by_prof.get("P1", next(iter(base_synth_by_prof.values())))),
                        "--base-frontier-synth-json",
                        *[str(base_synth_by_prof[p]) for p in base_profiles if p in base_synth_by_prof],
                        "--base-real-val-json",
                        str(base_real_by_prof.get("P1", next(iter(base_real_by_prof.values())))),
                        "--base-frontier-real-val-json",
                        *[str(base_real_by_prof[p]) for p in base_profiles if p in base_real_by_prof],
                        "--arm-s-synth-json",
                        str(ft_sv_json),
                        "--arm-s-real-val-json",
                        str(ft_rv_json),
                        "--arm-s-general-json",
                        str(ft_gen_json),
                        "--general-base-json",
                        str(base_gen_json),
                        "--output-json",
                        str(gate_json),
                    ]
                    lam_entry[f"v5_pilot_gate_{{prof}}"] = _run_stage_cmd(
                        gate_cmd,
                        logs_dir / f"11_v5_pilot_gate_lam_{{tag}}_{{prof}}.log",
                        cwd=str(ws),
                        env=child_env,
                    )
                    raw_gate_obj = json.loads(gate_json.read_text(encoding="utf-8"))
                    cand = wrap_standalone_arm_h_gate_report(raw_gate_obj)
                    gate_json.write_text(json.dumps(cand, indent=2) + "\\n", encoding="utf-8")
                    lam_entry[f"v5_pilot_gate_{{prof}}_result"] = cand
                    prof_candidates[prof] = cand
                    prof_paths[prof] = {{"synth": ft_sv_json, "real": ft_rv_json, "general": ft_gen_json, "gate": gate_json}}

            select_on = str(SPEC.get("select_on") or "synth_val_only")
            prereg_prof = str(SPEC.get("preregistered_profile") or "P1")
            if select_on == "synth_val_only" and prereg_prof in prof_candidates:
                chosen_prof = prereg_prof
            else:
                chosen_prof = select_best_wise_ft_candidate(prof_candidates, arm=arm, select_on=select_on) or "P1"
            diag_prof = select_best_wise_ft_candidate(prof_candidates, arm=arm, select_on="real_val_gate") or chosen_prof
            best_profile_by_lam[lam_key] = chosen_prof
            best_gate_by_lam[lam_key] = prof_candidates[chosen_prof]
            best_paths_by_lam[lam_key] = prof_paths[chosen_prof]
            lam_entry["selection_policy"] = select_on
            lam_entry["selected_prompt_profile"] = chosen_prof
            lam_entry["diagnostic_real_val_best_profile"] = diag_prof
    finally:
        if not is_one and lam_dir.exists():
            shutil.rmtree(lam_dir)

    sweep_results[lam_key] = lam_entry
    _save_summary()

run_final_status = "completed"
if not SPEC.get("skip_eval", False) and best_gate_by_lam:
    select_on = str(SPEC.get("select_on") or "synth_val_only")
    best_lam = select_best_wise_ft_candidate(best_gate_by_lam, arm=arm, select_on=select_on)
    report["selection_policy"] = select_on
    report["preregistered_profile"] = str(SPEC.get("preregistered_profile") or "P1")
    report["tless_real_val_diagnostic_only"] = select_on == "synth_val_only"
    report["diagnostic_real_val_best_lambda"] = select_best_wise_ft_candidate(
        best_gate_by_lam, arm=arm, select_on="real_val_gate"
    )
    if best_lam is not None:
        win_prof = best_profile_by_lam[best_lam]
        win_paths = best_paths_by_lam[best_lam]
        win_gate = best_gate_by_lam[best_lam]
        any_qualifying = any(is_qualifying_wise_ft_candidate(rep, arm=arm) for rep in best_gate_by_lam.values())
        shutil.copy2(win_paths["synth"], reports_dir / f"best_arm_{{arm}}_synth_val.json")
        shutil.copy2(win_paths["real"], reports_dir / f"best_arm_{{arm}}_real_val.json")
        shutil.copy2(win_paths["general"], reports_dir / f"best_arm_{{arm}}_general_check.json")
        if win_paths.get("gate") is not None and win_paths["gate"].exists():
            shutil.copy2(win_paths["gate"], reports_dir / f"best_arm_{{arm}}_v5_pilot_gate.json")
        report["selected_wise_ft_lambda"] = best_lam
        report["selected_wise_ft_prompt_profile"] = win_prof
        report["qualifying_candidate_found"] = any_qualifying
        if arm == "H" and arm_s_canon is None:
            report["pilot_gate_status"] = "awaiting_arm_s"
            report["selected_arm"] = "AWAITING_ARM_S" if any_qualifying else "NO_QUALIFYING_CANDIDATE"
            report["selected_pilot_gate_verdict"] = None
            run_final_status = "completed_awaiting_arm_s" if any_qualifying else "guardrails_failed"
        else:
            verdict = win_gate.get("decision") or win_gate.get("verdict")
            report["pilot_gate_status"] = "paired_arm_s_vs_arm_h" if (arm == "H" and arm_s_canon is not None) else "evaluated_arm_s"
            report["selected_pilot_gate_verdict"] = verdict
            if verdict in ("ARM_S", "ARM_H") and any_qualifying:
                report["selected_arm"] = verdict
                run_final_status = "completed"
            elif arm == "H" and arm_s_canon is not None and verdict == "ARM_S":
                report["selected_arm"] = "ARM_S"
                run_final_status = "completed"
            else:
                report["selected_arm"] = "NO_QUALIFYING_CANDIDATE"
                run_final_status = "guardrails_failed"
else:
    report["pilot_gate_status"] = "skipped_eval"
    report["selected_arm"] = "SKIPPED_EVAL"

# Purge heavy merged weights & temp dirs BEFORE archiving compact adapter + reports!
for heavy_dir in (wise_tmp_root, merged_dir):
    if heavy_dir.exists():
        shutil.rmtree(heavy_dir)

report["stages"]["wise_ft_sweep"] = sweep_results
report["primary_lambda_comparison"] = extract_primary_lambda_comparison(
    sweep_results, primary_lambda=float(SPEC["primary_lambda"])
)
report["status"] = run_final_status
report["total_wall_sec"] = round(time.perf_counter() - t_global, 2)
report["content_free_gb_end"] = round(shutil.disk_usage("/content").free / (1024**3), 2)
_save_summary()

# 15. Archive ONLY compact reports + sanitized logs + trained LoRA adapter (~60-150 MB)
out_tar = Path(SPEC["remote_output_tar"])
tar_meta = _archive_adapter_bundle(
    out_tar,
    run_id=run_id,
    final_adapter=final_adapter,
    reports_dir=reports_dir,
    logs_dir=logs_dir,
)
report["output_tar"] = tar_meta["path"]
report["output_tar_bytes"] = tar_meta["bytes"]
_save_summary()

sys.stdout.write(SPEC["marker"] + json.dumps(report, sort_keys=True) + "\\n")
sys.stdout.flush()
"""


def run_probe_gpu_mode(
    args: argparse.Namespace,
    *,
    client: ColabCLIClient,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Probe Colab GPU tiers (`H100 -> A100 -> G4`) for VRAM, CUDA/PyTorch, disk & Halo readiness."""
    gpu_order = parse_gpu_fallback_order(args.gpu_order)
    probe_script_src = build_remote_probe_gpu_script(
        min_vram_gb=float(args.min_vram_gb),
        min_disk_gb=float(args.min_disk_gb),
        check_halo_install=bool(args.check_halo_install),
        whitehalo_spec=str(args.whitehalo_spec),
        pytorch_index_url=str(args.pytorch_index_url),
    )
    ast.parse(probe_script_src, filename="probe_gpu_remote.py")

    if args.dry_run:
        return {
            "mode": "probe-gpu",
            "dry_run": True,
            "run_id": args.run_id,
            "gpu_fallback_order": list(gpu_order),
            "min_vram_gb": float(args.min_vram_gb),
            "min_disk_gb": float(args.min_disk_gb),
            "check_halo_install": bool(args.check_halo_install),
            "whitehalo_spec": str(args.whitehalo_spec),
            "pytorch_index_url": str(args.pytorch_index_url),
            "script_ast_valid": True,
            "script_lines": len(probe_script_src.splitlines()),
        }

    exec_env = _resolve_exec_env(args.hf_token)
    with open_colab_gpu_session_with_fallback(
        client,
        run_id=args.run_id,
        session_prefix="gt-probe",
        gpu_order=gpu_order,
        high_mem=bool(args.high_mem),
        keep_on_exit=bool(args.keep_session),
        reuse_existing_session=str(args.reuse_session or ""),
        isolated_config_dir=str(args.isolated_config_dir or ""),
        scratch_dir=scratch_dir,
        exec_env=exec_env,
        provision_timeout_sec=float(args.provision_timeout_sec),
        provision_retries=int(args.provision_retries),
        provision_backoff_sec=float(args.provision_backoff_sec),
    ) as (sess, allocated_gpu, attempts):
        local_script = _write_temp_script(scratch_dir, f"probe_gpu_{sess.session_name}.py", probe_script_src)
        stdout = sess.exec_file(local_script, timeout_sec=float(args.timeout_sec), env=exec_env)
        probe_payload = _extract_json_marker(stdout, COLAB_PROBE_MARKER)

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / f"{args.run_id}_probe_gpu.json"
    result = {
        "mode": "probe-gpu",
        "dry_run": False,
        "run_id": args.run_id,
        "allocated_gpu": allocated_gpu,
        "gpu_attempts": attempts,
        "probe": probe_payload,
        "report_path": str(report_path),
    }
    report_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    if args.upload_drive:
        result["drive_upload"] = upload_file_to_gdrive(
            report_path,
            parent_folder_id=str(args.drive_folder_id),
            account=str(args.drive_account),
        )
    return result


def run_pilot_gate_mode(args: argparse.Namespace, *, repo_root: Path) -> dict[str, Any]:
    """Run offline Section 6 paired Arm S vs Arm H `--v5-pilot-gate` locally against full 3-point Base frontier."""
    base_dir_raw = str(args.base_results_dir or "").strip()
    arm_s_dir_raw = str(args.arm_s_results_dir or "").strip()
    arm_h_dir_raw = str(args.arm_h_results_dir or "").strip()
    if not base_dir_raw or not arm_s_dir_raw:
        raise ValueError("--mode pilot-gate requires both --base-results-dir and --arm-s-results-dir")

    base_dir = Path(base_dir_raw).expanduser().resolve()
    arm_s_dir = Path(arm_s_dir_raw).expanduser().resolve()
    arm_h_dir = Path(arm_h_dir_raw).expanduser().resolve() if arm_h_dir_raw else None

    def _find_one(root: Path, *names: str) -> Path:
        for name in names:
            hits = sorted(p for p in root.rglob(name) if p.is_file())
            if hits:
                return hits[0]
        raise FileNotFoundError(f"Missing required report ({' or '.join(names)}) under {root}")

    base_gen = _find_one(base_dir, "09_eval_base_general_check.json")
    base_synth = [
        _find_one(base_dir, f"09_eval_base_{prof}_synth_val.json", f"09_eval_base_{prof}_synthdev300.json")
        for prof in BASE_FRONTIER_PROFILES
    ]
    base_real = [_find_one(base_dir, f"09_eval_base_{prof}_real_val.json") for prof in BASE_FRONTIER_PROFILES]

    arm_s_synth = _find_one(arm_s_dir, "best_arm_S_synth_val.json")
    arm_s_real = _find_one(arm_s_dir, "best_arm_S_real_val.json")
    arm_s_gen = _find_one(arm_s_dir, "best_arm_S_general_check.json")

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"{args.run_id}_v5_pilot_gate.json"

    cmd = [
        sys.executable,
        str(repo_root / "gemma_trace/eval/eval_trace.py"),
        "--v5-pilot-gate",
        "--base-synth-json",
        str(base_synth[1]),
        "--base-frontier-synth-json",
        *[str(p) for p in base_synth],
        "--base-real-val-json",
        str(base_real[1]),
        "--base-frontier-real-val-json",
        *[str(p) for p in base_real],
        "--arm-s-synth-json",
        str(arm_s_synth),
        "--arm-s-real-val-json",
        str(arm_s_real),
        "--arm-s-general-json",
        str(arm_s_gen),
        "--general-base-json",
        str(base_gen),
        "--output-json",
        str(out_json),
    ]
    if arm_h_dir is not None:
        cmd.extend(
            [
                "--arm-h-synth-json",
                str(_find_one(arm_h_dir, "best_arm_H_synth_val.json")),
                "--arm-h-real-val-json",
                str(_find_one(arm_h_dir, "best_arm_H_real_val.json")),
                "--arm-h-general-json",
                str(_find_one(arm_h_dir, "best_arm_H_general_check.json")),
            ]
        )

    if args.dry_run:
        return {
            "mode": "pilot-gate",
            "dry_run": True,
            "run_id": args.run_id,
            "paired_arm_h": arm_h_dir is not None,
            "base_profiles": list(BASE_FRONTIER_PROFILES),
            "command": cmd,
            "output_json": str(out_json),
        }

    proc = subprocess.run(cmd, cwd=str(repo_root), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Offline --mode pilot-gate failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1500:]}\n"
            f"STDERR:\n{proc.stderr[-1500:]}"
        )
    gate_payload = json.loads(out_json.read_text(encoding="utf-8"))
    result: dict[str, Any] = {
        "mode": "pilot-gate",
        "dry_run": False,
        "run_id": args.run_id,
        "paired_arm_h": arm_h_dir is not None,
        "output_json": str(out_json),
        "gate_result": gate_payload,
    }
    if args.upload_drive:
        result["drive_upload"] = upload_file_to_gdrive(
            out_json,
            parent_folder_id=str(args.drive_folder_id),
            account=str(args.drive_account),
        )
    return result


def _build_pilot_inputs_from_args(args: argparse.Namespace) -> PilotInputSources:
    return PilotInputSources(
        spatial_train_path=str(args.spatial_train_path or ""),
        spatial_train_gdrive_id=str(args.spatial_train_gdrive_id or ""),
        synth_val_path=str(args.synth_val_path or ""),
        synth_val_gdrive_id=str(args.synth_val_gdrive_id or ""),
        real_anchor_path=str(args.real_anchor_path or ""),
        real_anchor_gdrive_id=str(args.real_anchor_gdrive_id or ""),
        real_val_path=str(args.real_val_path or ""),
        real_val_gdrive_id=str(args.real_val_gdrive_id or ""),
        vqa_ocr_path=str(args.vqa_ocr_path or ""),
        vqa_ocr_gdrive_id=str(args.vqa_ocr_gdrive_id or ""),
        clean_vqa_path=str(args.clean_vqa_path or ""),
        clean_vqa_gdrive_id=str(args.clean_vqa_gdrive_id or ""),
        replay_jsonl_path=str(args.replay_jsonl_path or ""),
        replay_jsonl_gdrive_id=str(args.replay_jsonl_gdrive_id or ""),
        general_check_path=str(args.general_check_path or ""),
        general_check_gdrive_id=str(args.general_check_gdrive_id or ""),
        reuse_base_path=str(args.reuse_base_path or ""),
        reuse_base_gdrive_id=str(args.reuse_base_gdrive_id or ""),
        arm_s_results_path=str(args.arm_s_results_path or ""),
        arm_s_results_gdrive_id=str(args.arm_s_results_gdrive_id or ""),
    )


def run_pilot_arm_mode(
    args: argparse.Namespace,
    *,
    client: ColabCLIClient,
    repo_root: Path,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Run one complete Pilot Arm (`S` or `H`) on Colab GPU: stage -> train -> WiSE-FT -> eval -> Drive upload."""
    arm = str(args.arm).strip().upper()
    if arm not in ("S", "H"):
        raise ValueError(f"Unsupported --arm {arm!r}; expected 'S' or 'H'")

    gpu_order = parse_gpu_fallback_order(args.gpu_order)
    lambdas = parse_wise_ft_lambdas(args.lambdas, primary=float(args.primary_lambda))
    inputs = _build_pilot_inputs_from_args(args)

    if not inputs.has_source("spatial_train"):
        raise ValueError("--mode pilot-arm requires --spatial-train-path or --spatial-train-gdrive-id")
    if arm == "S" and inputs.has_source("real_anchor"):
        raise ValueError(
            "--arm S is pure synthetic and forbids --real-anchor-path / --real-anchor-gdrive-id "
            "(use --arm H to include real HB/LM anchors)"
        )
    if arm == "H" and not inputs.has_source("real_anchor"):
        raise ValueError("--arm H requires --real-anchor-path or --real-anchor-gdrive-id (certified HB/LM anchor)")
    if not args.skip_eval and not inputs.has_source("real_val"):
        raise ValueError(
            "--mode pilot-arm with evaluation enabled requires --real-val-path or --real-val-gdrive-id "
            "(T-LESS-180); pass --skip-eval only for training-only smoke runs"
        )

    # Validate any configured local paths upfront BEFORE spending GPU compute units.
    local_uploads = inputs.local_uploads()

    remote_inputs: dict[str, str] = {}
    for key in (
        "spatial_train",
        "synth_val",
        "real_anchor",
        "real_val",
        "vqa_ocr",
        "clean_vqa",
        "replay_jsonl",
        "general_check",
        "reuse_base",
        "arm_s_results",
    ):
        remote_inputs[f"{key}_gdrive_id"] = str(getattr(inputs, f"{key}_gdrive_id", "") or "").strip()
        remote_inputs[f"{key}_remote"] = ""
    for key, lpath in local_uploads:
        remote_inputs[f"{key}_remote"] = f"/content/inputs/{key}_{lpath.name}"

    remote_output_tar = f"/content/{args.run_id}_arm_{arm}_artifacts.tar.gz"
    remote_adapter_tar = f"/content/{args.run_id}_arm_{arm}_adapter_early.tar.gz"
    remote_spec: dict[str, Any] = {
        "run_id": args.run_id,
        "arm": arm,
        "model_id": PINNED_MODEL_ID,
        "revision": PINNED_REVISION,
        "expected_soft_tokens": EXPECTED_SOFT_TOKENS,
        "p1_think_soft_tokens": P1_THINK_SOFT_TOKENS,
        "include_p1_think_560": bool(getattr(args, "include_p1_think_560", True)),
        "base_profiles": list(BASE_FRONTIER_PROFILES),
        "sft_config_relpath": SFT_CONFIG_RELPATH,
        "whitehalo_spec": str(args.whitehalo_spec),
        "pytorch_index_url": str(args.pytorch_index_url),
        "remote_workspace": REMOTE_WORKSPACE,
        "remote_bundle_tar": "/content/gemma_trace_bundle.tar.gz",
        "remote_work_root": DEFAULT_REMOTE_WORK_ROOT,
        "remote_model_560": DEFAULT_REMOTE_MODEL_560,
        "remote_output_tar": remote_output_tar,
        "remote_adapter_tar": remote_adapter_tar,
        "min_vram_gb": float(args.min_vram_gb),
        "min_disk_gb": float(args.min_disk_gb),
        "train_size": int(args.train_size),
        "dev_size": int(args.dev_size),
        "replay_ratio": float(args.replay_ratio),
        "t1_ratio": float(args.t1_ratio),
        "t2_ratio": float(args.t2_ratio),
        "t3_ratio": float(args.t3_ratio),
        "seed": int(args.seed),
        "per_device_train_batch_size": int(args.per_device_train_batch_size),
        "gradient_accumulation_steps": int(args.gradient_accumulation_steps),
        "max_length": int(args.max_length),
        "max_steps": int(args.max_steps) if args.max_steps is not None else None,
        "lambdas": list(lambdas),
        "primary_lambda": float(args.primary_lambda),
        "select_on": str(getattr(args, "select_on", "synth_val_only")),
        "preregistered_profile": str(getattr(args, "preregistered_profile", "P1")),
        "skip_eval": bool(args.skip_eval),
        "skip_pip_bootstrap": bool(args.skip_pip_bootstrap),
        "reuse_base_synth_val": bool(args.reuse_base_synth_val),
        "inputs": remote_inputs,
        "marker": COLAB_PILOT_MARKER,
    }
    remote_script_src = build_remote_pilot_arm_script(remote_spec)
    ast.parse(remote_script_src, filename=f"pilot_arm_{arm}_remote.py")

    if args.dry_run:
        return {
            "mode": "pilot-arm",
            "dry_run": True,
            "run_id": args.run_id,
            "arm": arm,
            "gpu_fallback_order": list(gpu_order),
            "base_frontier_profiles": list(BASE_FRONTIER_PROFILES),
            "base_frontier_token_budgets": build_base_frontier_soft_token_manifest(
                BASE_FRONTIER_PROFILES,
                expected_soft_tokens=EXPECTED_SOFT_TOKENS,
                p1_think_soft_tokens=P1_THINK_SOFT_TOKENS,
                include_p1_think_matched_560=bool(getattr(args, "include_p1_think_560", True)),
            ),
            "min_vram_gb": float(args.min_vram_gb),
            "min_disk_gb": float(args.min_disk_gb),
            "lambdas": list(lambdas),
            "primary_lambda": float(args.primary_lambda),
            "select_on": str(getattr(args, "select_on", "synth_val_only")),
            "preregistered_profile": str(getattr(args, "preregistered_profile", "P1")),
            "effective_batch_size": int(args.per_device_train_batch_size) * int(args.gradient_accumulation_steps),
            "paired_arm_h_gate_ready": arm == "H" and inputs.has_source("arm_s_results"),
            "inputs": asdict(inputs),
            "local_upload_count": len(local_uploads),
            "upload_drive": bool(args.upload_drive),
            "cleanup_local_tar": bool(args.cleanup_local_tar),
            "script_ast_valid": True,
            "script_lines": len(remote_script_src.splitlines()),
        }

    exec_env = _resolve_exec_env(args.hf_token)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    local_tar_path = out_dir / f"{args.run_id}_arm_{arm}_artifacts.tar.gz"
    local_early_adapter_tar = out_dir / f"{args.run_id}_arm_{arm}_adapter_early_rescued.tar.gz"

    with open_colab_gpu_session_with_fallback(
        client,
        run_id=args.run_id,
        session_prefix=f"gt-arm{arm.lower()}",
        gpu_order=gpu_order,
        high_mem=bool(args.high_mem),
        keep_on_exit=bool(args.keep_session),
        reuse_existing_session=str(args.reuse_session or ""),
        isolated_config_dir=str(args.isolated_config_dir or ""),
        min_vram_gb=float(args.min_vram_gb),
        scratch_dir=scratch_dir,
        exec_env=exec_env,
        provision_timeout_sec=float(args.provision_timeout_sec),
        provision_retries=int(args.provision_retries),
        provision_backoff_sec=float(args.provision_backoff_sec),
    ) as (sess, allocated_gpu, attempts):
        bundle_local = scratch_dir / f"workspace_{sess.session_name}.tar.gz"
        bundle_meta = pack_train_workspace_bundle(repo_root, bundle_local)
        sess.upload(bundle_local, "/content/gemma_trace_bundle.tar.gz", timeout_sec=300.0)

        for key, lpath in local_uploads:
            sess.upload(lpath, remote_inputs[f"{key}_remote"], timeout_sec=1800.0)

        local_script = _write_temp_script(scratch_dir, f"pilot_arm_{arm}_{sess.session_name}.py", remote_script_src)
        completed_full_download = False
        try:
            stdout = sess.exec_file(local_script, timeout_sec=float(args.timeout_sec), env=exec_env)
            remote_summary = _extract_json_marker(stdout, COLAB_PILOT_MARKER)
            sess.download(remote_output_tar, local_tar_path, timeout_sec=1200.0)
            completed_full_download = True
        finally:
            if not completed_full_download:
                # Best-effort rescue of early trained LoRA adapter tarball BEFORE stopping the Colab VM!
                with contextlib.suppress(Exception):
                    sess.download(remote_adapter_tar, local_early_adapter_tar, timeout_sec=600.0)

    if not local_tar_path.exists():
        raise FileNotFoundError(f"Expected downloaded artifact tarball at {local_tar_path}")

    tar_bytes = local_tar_path.stat().st_size
    tar_sha256 = _sha256_file(local_tar_path)
    extracted_dir = out_dir / f"{args.run_id}_arm_{arm}_extracted"
    extracted_files = _safe_extract_tar_gz(local_tar_path, extracted_dir)

    drive_upload_info: dict[str, Any] | None = None
    local_tar_deleted = False
    if args.upload_drive:
        # Upload BEFORE deleting local_tar_path; if upload raises, local_tar_path stays intact on disk!
        drive_upload_info = upload_file_to_gdrive(
            local_tar_path,
            parent_folder_id=str(args.drive_folder_id),
            account=str(args.drive_account),
        )
        if args.cleanup_local_tar:
            local_tar_path.unlink()
            local_tar_deleted = True

    result = {
        "mode": "pilot-arm",
        "dry_run": False,
        "run_id": args.run_id,
        "arm": arm,
        "allocated_gpu": allocated_gpu,
        "gpu_attempts": attempts,
        "workspace_bundle": bundle_meta,
        "remote_summary": remote_summary,
        "local_tar_path": str(local_tar_path),
        "local_tar_bytes": tar_bytes,
        "local_tar_sha256": tar_sha256,
        "local_tar_deleted_after_upload": local_tar_deleted,
        "extracted_dir": str(extracted_dir),
        "extracted_file_count": len(extracted_files),
        "drive_upload": drive_upload_info,
    }
    host_summary_path = out_dir / f"{args.run_id}_arm_{arm}_host_summary.json"
    host_summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["host_summary_path"] = str(host_summary_path)
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Colab GPU Halo 1.3.0 Pilot Training & Eval fallback runner."""
    parser = argparse.ArgumentParser(
        description="Colab GPU (H100/A100/G4) Halo 1.3.0 Pilot Training, WiSE-FT & Eval Fallback Runner."
    )
    parser.add_argument("--mode", choices=("probe-gpu", "pilot-arm", "pilot-gate"), required=True)
    parser.add_argument("--run-id", default="", help="Unique run identifier (auto-generated if omitted).")
    parser.add_argument(
        "--gpu-order",
        default=",".join(DEFAULT_GPU_FALLBACK_ORDER),
        help="Comma-separated Colab GPU fallback order (default: H100,A100,G4).",
    )
    parser.add_argument("--min-vram-gb", type=float, default=DEFAULT_MIN_VRAM_GB)
    parser.add_argument("--min-disk-gb", type=float, default=DEFAULT_MIN_DISK_GB)
    parser.add_argument("--high-mem", action="store_true", default=True)
    parser.add_argument("--no-high-mem", dest="high_mem", action="store_false")
    parser.add_argument("--check-halo-install", action="store_true", help="Run pip --dry-run check in probe-gpu mode.")
    parser.add_argument("--whitehalo-spec", default=WHITEHALO_PIN)
    parser.add_argument("--pytorch-index-url", default=PYTORCH_CU130_INDEX_URL)
    parser.add_argument("--arm", choices=("S", "H"), default="S", help="Pilot arm: S (Synth-only) or H (Hybrid).")
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--dev-size", type=int, default=300)
    parser.add_argument("--replay-ratio", type=float, default=0.20)
    parser.add_argument("--t1-ratio", type=float, default=0.40)
    parser.add_argument("--t2-ratio", type=float, default=0.25)
    parser.add_argument("--t3-ratio", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-device-train-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=3072)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lambdas", default="0.7,0.85,1.0")
    parser.add_argument("--primary-lambda", type=float, default=DEFAULT_PRIMARY_WISE_FT_LAMBDA)
    parser.add_argument(
        "--select-on",
        choices=("synth_val_only", "real_val_gate"),
        default="synth_val_only",
        help="WiSE-FT selection policy (default: synth_val_only to prevent T-LESS-180 cherry-picking).",
    )
    parser.add_argument(
        "--preregistered-profile",
        choices=("P0", "P1", "auto_synth"),
        default="P1",
        help="Pre-registered prompt profile when --select-on=synth_val_only (default: P1).",
    )
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-pip-bootstrap", action="store_true")
    parser.add_argument("--reuse-base-synth-val", action="store_true")
    p1t560_grp = parser.add_mutually_exclusive_group()
    p1t560_grp.add_argument("--include-p1-think-560", dest="include_p1_think_560", action="store_true")
    p1t560_grp.add_argument("--no-p1-think-560", dest="include_p1_think_560", action="store_false")
    parser.set_defaults(include_p1_think_560=True)

    # Input sources: local path/tarball OR Google Drive file ID
    for prefix in (
        "spatial-train",
        "synth-val",
        "real-anchor",
        "real-val",
        "vqa-ocr",
        "clean-vqa",
        "replay-jsonl",
        "general-check",
        "reuse-base",
        "arm-s-results",
    ):
        parser.add_argument(f"--{prefix}-path", default="")
        parser.add_argument(f"--{prefix}-gdrive-id", default="")

    # Offline --mode pilot-gate directory inputs
    parser.add_argument("--base-results-dir", default="")
    parser.add_argument("--arm-s-results-dir", default="")
    parser.add_argument("--arm-h-results-dir", default="")

    # Colab CLI / WSL / Drive / output flags
    parser.add_argument("--output-dir", default="colab_train_outputs")
    parser.add_argument("--scratch-dir", default="")
    parser.add_argument("--isolated-config-dir", default="")
    parser.add_argument("--upload-drive", action="store_true")
    parser.add_argument("--drive-folder-id", default=GDRIVE_FOLDER_REPORTS)
    parser.add_argument("--drive-account", default=DEFAULT_GDRIVE_ACCOUNT)
    parser.add_argument(
        "--cleanup-local-tar",
        action="store_true",
        help="Delete downloaded local tarball ONLY AFTER --upload-drive succeeds.",
    )
    parser.add_argument("--hf-token", default="", help="Hugging Face token (defaults to HF_TOKEN env var).")
    parser.add_argument("--dry-run", action="store_true", help="Plan and validate locally without calling Colab CLI.")
    parser.add_argument("--keep-session", action="store_true")
    parser.add_argument("--reuse-session", default="")
    parser.add_argument("--timeout-sec", type=float, default=14400.0)
    parser.add_argument("--provision-timeout-sec", type=float, default=300.0)
    parser.add_argument("--provision-retries", type=int, default=2)
    parser.add_argument("--provision-backoff-sec", type=float, default=15.0)
    parser.add_argument("--wsl-distro", default=DEFAULT_WSL_DISTRO)
    parser.add_argument("--colab-home", default=DEFAULT_COLAB_HOME)
    parser.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN)

    args = parser.parse_args(argv)
    if not str(args.run_id).strip():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        args.run_id = f"colab_{args.mode.replace('-', '_')}_{stamp}"
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `gemma_trace/train/colab_train_eval.py`."""
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]
    if args.mode == "pilot-gate":
        res = run_pilot_gate_mode(args, repo_root=repo_root)
        sys.stdout.write(json.dumps(res, indent=2) + "\n")
        sys.stdout.flush()
        return 0

    scratch_dir = (
        Path(args.scratch_dir).expanduser().resolve()
        if str(args.scratch_dir).strip()
        else Path(tempfile.gettempdir()) / "gemma_trace_colab_train"
    )
    client = ColabCLIClient(
        wsl_distro=str(args.wsl_distro),
        colab_home=str(args.colab_home),
        colab_bin=str(args.colab_bin),
    )
    if args.mode == "probe-gpu":
        res = run_probe_gpu_mode(args, client=client, scratch_dir=scratch_dir)
    else:
        res = run_pilot_arm_mode(args, client=client, repo_root=repo_root, scratch_dir=scratch_dir)
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
