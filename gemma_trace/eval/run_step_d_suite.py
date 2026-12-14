#!/usr/bin/env python3
"""Single-load Step-D & Clause-5 clean-checkout evaluation driver for Gemma-TRACE v5.

Zero extra dependencies beyond the public Halo 1.3.0 container image
(stdlib + torch + transformers + PIL + optional datasets / peft / huggingface_hub).

The default historical_7bench protocol retains all historical quality gates.
Use --protocol public_6bench to verify the six released benchmarks at the filtered revision.
--measurement-only and --allow-hf-token withhold public signoff, including on later comparisons.

Evaluates the available competition benchmarks across multiple seeds (default ``42,43,44``)
while loading the 26B VLM weights **ONCE** per arm:
  (a) tless             - T-LESS-180 real validation (`tless_real_val.tar.gz`, 180 items, CC-BY-4.0)
  (b) ycbv              - Sealed YCB-V Real-Test (`ycbv_sealed_cf_real.tar.gz`, 119 items, MIT)
                          [+ auto-runs `closed_loop_next_view.jsonl` if present]
  (c) cf_synth          - Sealed `v5_cf_synth_p4d` (`v5_cf_synth_p4d.tar.gz`, 157 items, CC0-1.0+CC-BY-4.0)
  (d) erqa              - Pinned `FlagEval/ERQA@6bf3932` (400 native MCQs, CC-BY-4.0)
  (e) robospatial_home  - Pinned `chanhee-luke/RoboSpatial-Home@7ef1b43` (228 native VQA, Apache-2.0)
  (f) general_check     - Historical General-Check-150 requires all 30 OCR items. The public release omits this benchmark.
  (g) freeform          - Sealed OCID free-form real-photo panel (`freeform_real_panel_sealed.tar.gz`,
                          236 items / 60 scenes / 118 flip pairs, CC-BY-4.0 + MIT)
      freeform_shuffled - Sattolo scene-deranged shuffled-image control (distinct derangement per seed)

Strict Clause-5 & Sealed-Firewall guarantees:
  - True zero-credential execution by default: sets ``HF_HUB_DISABLE_IMPLICIT_TOKEN=1`` BEFORE
    importing ``eval_trace`` / ``huggingface_hub`` (and patches ``huggingface_hub.constants`` if
    already loaded), strips ambient ``HF_TOKEN`` / ``HUGGING_FACE_HUB_TOKEN`` /
    ``HUGGINGFACE_HUB_TOKEN`` / ``HF_OIDC_RESOURCE`` for the duration of the arm, and passes
    ``token=False`` to ``hf_hub_download``, ``AutoProcessor``, ``AutoModelForImageTextToText``,
    ``PeftModel``, and ``datasets.load_dataset`` (private pre-release repos require explicit
    ``--allow-hf-token``).
  - Fail-closed SHA-256 verification of all local inputs when ``--checksums-file`` is supplied.
  - Safe tarball extraction rejecting path traversal (``..``), absolute paths, drive letters,
    symlinks/hardlinks, special devices, decompression bombs (>8 GiB), and purging stale targets
    when ``.extracted_sha256`` is missing or mismatched.
  - Pre-load soft-token guard resolving from ``PROMPT_PROFILES[prompt_profile]``
    (``560`` for ``P0``/``P1``, ``1120`` for ``P1_think``) BEFORE loading 26B weights.
  - Telemetry disabled unconditionally (``WANDB_MODE=disabled``, ``CLEARML_OFFLINE_MODE=1``,
    ``HF_HUB_DISABLE_TELEMETRY=1``, ``--report_to=none``).
  - **Sealed-output scope**: ``stdout``, ``run_manifest.json``, and ``comparison_verdict.json``
    NEVER include raw prompts, answers, image contents, or model replies. Per-benchmark
    ``{bench}.json`` and ``freeform*.preds.jsonl`` on disk contain per-item records/predictions
    for offline accounting and MUST remain private/unshared for sealed splits.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import random
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

if __package__:
    from . import public_repro
else:
    import public_repro

ALL_BENCHMARKS: tuple[str, ...] = (
    "tless",
    "ycbv",
    "ycbv_closed_loop",
    "cf_synth",
    "erqa",
    "robospatial_home",
    "general_check",
    "freeform",
    "freeform_shuffled",
)

CORE_SEVEN_BENCHMARKS: tuple[str, ...] = (
    "tless",
    "ycbv",
    "cf_synth",
    "erqa",
    "robospatial_home",
    "general_check",
    "freeform",
)

EVAL_TRACE_BENCHMARKS: frozenset[str] = frozenset({"tless", "ycbv", "ycbv_closed_loop", "cf_synth"})
REAL_SPATIAL_BENCHMARKS: frozenset[str] = frozenset({"tless", "ycbv"})
EXTERNAL_BENCHMARKS: frozenset[str] = frozenset({"erqa", "robospatial_home"})

DEFAULT_BASE_MODEL_ID = "google/gemma-4-26B-A4B-it"
DEFAULT_BASE_MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
PUBLIC_EVAL_REPO = "BlackCat1337/gemma-trace-v5-eval"
PUBLIC_EVAL_CHECKSUMS = Path(__file__).with_name("step_d_checksums.sha256")
DEFAULT_SEEDS = "42,43,44"
DEFAULT_MAX_EXTRACT_BYTES = 8 << 30  # 8 GiB decompression bomb guard

CLAUSE1_MIN_MEAN_DELTA_PP = 8.0
CLAUSE1_MAX_U_PLUS_RATIO = 0.75
CLAUSE1_MAX_F_PLUS_PCT = 20.0
CLAUSE1_MAX_T1_VISIBLE_DROP_ITEMS = 1

CLAUSE2_EXT_MIN_EACH_PP = 0.0
CLAUSE2_EXT_MIN_MAX_PP = 2.0

CLAUSE2_GEN_EXPECTED_ITEMS = 150
CLAUSE2_GEN_EXPECTED_PER_AXIS = 30
CLAUSE2_GEN_MIN_TOTAL_CORRECT = 148

BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "tless": {
        "kind": "eval_trace",
        "repo_paths": ("inputs/bop/tless_real_val.tar.gz", "tless_real_val.tar.gz"),
        "extract_subdir": "tless_real_val",
        "jsonl_candidates": ("tless_real_val/records.jsonl", "records.jsonl"),
        "expected_n_items": 180,
        "license": "CC-BY-4.0",
        "sealed": False,
        "primary_metric": "t2_t3_scene_macro_pct",
    },
    "ycbv": {
        "kind": "eval_trace",
        "repo_paths": ("inputs/bop/ycbv_sealed_cf_real.tar.gz", "ycbv_sealed_cf_real.tar.gz"),
        "extract_subdir": "ycbv_sealed_cf_real",
        "jsonl_candidates": ("ycbv_sealed_cf_real/records.jsonl", "records.jsonl"),
        "expected_n_items": 119,
        "license": "MIT",
        "sealed": True,
        "primary_metric": "t2_t3_scene_macro_pct",
    },
    "ycbv_closed_loop": {
        "kind": "eval_trace",
        "repo_paths": ("inputs/bop/ycbv_sealed_cf_real.tar.gz", "ycbv_sealed_cf_real.tar.gz"),
        "extract_subdir": "ycbv_sealed_cf_real",
        "jsonl_candidates": (
            "ycbv_sealed_cf_real/closed_loop_next_view.jsonl",
            "closed_loop_next_view.jsonl",
        ),
        "license": "MIT",
        "sealed": True,
        "optional_when_missing": True,
        "primary_metric": "closed_loop_episode_success_pct",
    },
    "cf_synth": {
        "kind": "eval_trace",
        "repo_paths": ("inputs/synth/v5_cf_synth_p4d.tar.gz", "v5_cf_synth_p4d.tar.gz"),
        "extract_subdir": "v5_cf_synth_p4d",
        "jsonl_candidates": ("v5_cf_synth_p4d/records.jsonl", "records.jsonl"),
        "expected_n_items": 157,
        "license": "CC0-1.0+CC-BY-4.0",
        "sealed": True,
        "primary_metric": "cf_bundle_acc_pct",
    },
    "erqa": {
        "kind": "external_robot",
        "hf_repo": "FlagEval/ERQA",
        "revision": "6bf393250b0981c3f6dd77eb58b6d6879038633f",
        "short_revision": "6bf3932",
        "expected_n_items": 400,
        "license": "CC-BY-4.0",
        "sealed": True,
        "primary_metric": "native_acc_pct",
    },
    "robospatial_home": {
        "kind": "external_robot",
        "hf_repo": "chanhee-luke/RoboSpatial-Home",
        "revision": "7ef1b43b20087ef284e0e9017ef51dd143814c59",
        "short_revision": "7ef1b43",
        "expected_n_items": 228,
        "license": "Apache-2.0",
        "sealed": True,
        "primary_metric": "native_acc_pct",
    },
    "general_check": {
        "kind": "general_check",
        "repo_paths": ("inputs/v5_vqa/vqa_ocr_30.tar.gz", "vqa_ocr_30.tar.gz"),
        "extract_subdir": "vqa_ocr_30",
        "jsonl_candidates": (
            "vqa_ocr_30/vqa_ocr.jsonl",
            "general_check_vqa_ocr/vqa_ocr.jsonl",
            "vqa_ocr.jsonl",
            "vqa_ocr_manifest.jsonl",
        ),
        "expected_n_items": 150,
        "license": "CC0-1.0+MIT",
        "sealed": False,
        "primary_metric": "mean_accuracy_pct",
    },
    "freeform": {
        "kind": "freeform",
        "repo_paths": ("inputs/eval/freeform_real_panel_sealed.tar.gz", "freeform_real_panel_sealed.tar.gz"),
        "extract_subdir": "freeform_real_panel_sealed",
        "jsonl_candidates": ("freeform_real_panel_sealed/freeform_panel.jsonl", "freeform_panel.jsonl"),
        "expected_n_items": 236,
        "license": "CC-BY-4.0+MIT",
        "sealed": True,
        "primary_metric": "scene_macro_acc_pct",
    },
    "freeform_shuffled": {
        "kind": "freeform",
        "repo_paths": ("inputs/eval/freeform_real_panel_sealed.tar.gz", "freeform_real_panel_sealed.tar.gz"),
        "extract_subdir": "freeform_real_panel_sealed",
        "jsonl_candidates": ("freeform_real_panel_sealed/freeform_panel.jsonl", "freeform_panel.jsonl"),
        "expected_n_items": 236,
        "license": "CC-BY-4.0+MIT",
        "sealed": True,
        "primary_metric": "scene_macro_acc_pct",
    },
}

_GIT_SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SHA256SUM_LINE_RE = re.compile(r"^\s*([0-9a-fA-F]{64})\s+\*?(.+?)\s*$")
_HF_TOKEN_ENV_KEYS: tuple[str, ...] = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
    "HF_OIDC_RESOURCE",
)
_ATTR_MISSING = object()


# ---------------------------------------------------------------------------
# Lazy Sibling Imports (zero startup overhead, zero PLC0415)
# ---------------------------------------------------------------------------
def _import_sibling(module_name: str) -> Any:
    try:
        return importlib.import_module(f"gemma_trace.eval.{module_name}")
    except ImportError:
        return importlib.import_module(module_name)


def _normalize_rel_key(raw: str) -> str:
    """Normalize a checksum entry path by collapsing backslashes and leading `./` prefixes."""
    s = str(raw).strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def _clean_opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _env_truthy(val: str | None) -> bool:
    return val is not None and val.strip().lower() in ("1", "true", "yes", "on")


def _resolve_model_revision(model_path: str, explicit_revision: str | None) -> str | None:
    exp = _clean_opt_str(explicit_revision)
    if exp is not None:
        return exp
    if model_path == DEFAULT_BASE_MODEL_ID and not Path(model_path).exists():
        return DEFAULT_BASE_MODEL_REVISION
    return None


def _resolve_processor_revision(
    processor_path: str | None,
    explicit_processor_revision: str | None,
    *,
    model_path: str,
    resolved_model_revision: str | None,
) -> str | None:
    proc_clean = _clean_opt_str(processor_path)
    if proc_clean is None:
        return None
    exp = _clean_opt_str(explicit_processor_revision)
    if exp is not None:
        return exp
    if Path(proc_clean).exists():
        return None
    if proc_clean == model_path and resolved_model_revision is not None:
        return resolved_model_revision
    if proc_clean == DEFAULT_BASE_MODEL_ID:
        return DEFAULT_BASE_MODEL_REVISION
    return None


def _is_pinned_sha40(val: Any) -> bool:
    return isinstance(val, str) and bool(_GIT_SHA40_RE.match(val.strip()))


def _manifest_artifact_is_local(manifest: dict[str, Any], path_key: str, flag_key: str) -> bool:
    raw_flag = manifest.get(flag_key)
    if raw_flag is not None:
        return bool(raw_flag)
    raw_path = _clean_opt_str(manifest.get(path_key))
    if raw_path is None:
        return False
    return Path(raw_path).exists()


def _collect_local_artifacts_used(manifest: dict[str, Any], arm_name: str) -> list[str]:
    """Return list of local filesystem artifact tags (informational Clause-5 metadata)."""
    local_tags: list[str] = []
    if _clean_opt_str(manifest.get("model")) is not None and _manifest_artifact_is_local(
        manifest, "model", "model_is_local"
    ):
        local_tags.append(f"{arm_name}.model")
    if _clean_opt_str(manifest.get("adapter")) is not None and _manifest_artifact_is_local(
        manifest, "adapter", "adapter_is_local"
    ):
        local_tags.append(f"{arm_name}.adapter")
    if _clean_opt_str(manifest.get("processor")) is not None and _manifest_artifact_is_local(
        manifest, "processor", "processor_is_local"
    ):
        local_tags.append(f"{arm_name}.processor")
    return local_tags


def _check_arm_revisions_pinned(manifest: dict[str, Any], arm_name: str) -> list[str]:
    """Return unpinned revision fields for remote model/adapter/processor/eval_repo (empty == pinned)."""
    unpinned: list[str] = []
    if not _manifest_artifact_is_local(manifest, "model", "model_is_local") and not _is_pinned_sha40(
        manifest.get("model_revision")
    ):
        unpinned.append(f"{arm_name}.model_revision")
    if (
        _clean_opt_str(manifest.get("adapter")) is not None
        and not _manifest_artifact_is_local(manifest, "adapter", "adapter_is_local")
        and not _is_pinned_sha40(manifest.get("adapter_revision"))
    ):
        unpinned.append(f"{arm_name}.adapter_revision")
    if (
        _clean_opt_str(manifest.get("processor")) is not None
        and not _manifest_artifact_is_local(manifest, "processor", "processor_is_local")
        and not _is_pinned_sha40(manifest.get("processor_revision"))
    ):
        unpinned.append(f"{arm_name}.processor_revision")
    rep = manifest.get("reproducibility") or {}
    if _clean_opt_str(rep.get("eval_repo")) is not None and not _is_pinned_sha40(rep.get("eval_repo_revision")):
        unpinned.append(f"{arm_name}.eval_repo_revision")
    return unpinned


def validate_adapter_lambda(
    adapter_lambda: float | None,
    *,
    has_adapter: bool,
    flag_name: str = "--adapter-lambda",
) -> float | None:
    """Validate optional WiSE-FT LoRA scaling factor: finite float in (0.0, 1.0], requires an adapter."""
    if adapter_lambda is None:
        return None
    if isinstance(adapter_lambda, bool):
        raise ValueError(f"{flag_name} must be a finite float in (0.0, 1.0], got bool {adapter_lambda!r}.")
    try:
        lam = float(adapter_lambda)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{flag_name} must be a finite float in (0.0, 1.0], got {adapter_lambda!r}.") from exc
    if not math.isfinite(lam) or lam <= 0.0 or lam > 1.0:
        raise ValueError(f"{flag_name} must be a finite float in (0.0, 1.0], got {adapter_lambda!r}.")
    if not has_adapter:
        raise ValueError(f"{flag_name}={lam} requires an adapter to be specified.")
    return lam


def _set_global_seed(seed_val: int) -> None:
    """Seed Python and PyTorch (CPU + all CUDA devices) deterministically at seed-loop entry."""
    random.seed(int(seed_val))
    try:
        torch_mod = importlib.import_module("torch")
        torch_mod.manual_seed(int(seed_val))
        if torch_mod.cuda.is_available():
            torch_mod.cuda.manual_seed_all(int(seed_val))
    except ImportError:
        pass


@contextlib.contextmanager
def _managed_runtime_env(*, allow_hf_token: bool) -> Iterator[dict[str, Any]]:
    """Disable telemetry unconditionally and strip ambient HF tokens when `not allow_hf_token`."""
    saved: dict[str, str | None] = {}
    managed_keys = (
        "WANDB_MODE",
        "CLEARML_OFFLINE_MODE",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        *_HF_TOKEN_ENV_KEYS,
    )
    for k in managed_keys:
        saved[k] = os.environ.get(k)

    ambient_present = [k for k in _HF_TOKEN_ENV_KEYS if bool(os.environ.get(k))]
    os.environ["WANDB_MODE"] = "disabled"
    os.environ["CLEARML_OFFLINE_MODE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if not allow_hf_token:
        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        for k in _HF_TOKEN_ENV_KEYS:
            os.environ.pop(k, None)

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
        "ambient_token_env_keys_detected": sorted(ambient_present),
        "ambient_token_stripped": (not allow_hf_token) and bool(ambient_present),
        "hub_constants_patched": bool(saved_hub_attrs),
        "telemetry_disabled": True,
    }
    try:
        yield info
    finally:
        if hf_const is not None:
            for attr, prev_val in saved_hub_attrs.items():
                if prev_val is _ATTR_MISSING:
                    with contextlib.suppress(AttributeError):
                        delattr(hf_const, attr)
                else:
                    setattr(hf_const, attr, prev_val)
        else:
            loaded_hf_const = sys.modules.get("huggingface_hub.constants")
            if loaded_hf_const is not None:
                loaded_hf_const.HF_HUB_DISABLE_TELEMETRY = _env_truthy(saved.get("HF_HUB_DISABLE_TELEMETRY"))
                loaded_hf_const.HF_HUB_DISABLE_IMPLICIT_TOKEN = _env_truthy(saved.get("HF_HUB_DISABLE_IMPLICIT_TOKEN"))
        for k, prev in saved.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


# ---------------------------------------------------------------------------
# Parsing, Checksums, Safe Extraction, and Anonymous HF Artifact Resolution
# ---------------------------------------------------------------------------
def parse_seeds(seeds_spec: str | list[int] | tuple[int, ...]) -> list[int]:
    """Parse unique comma-separated integer seeds, preserving declaration order."""
    if isinstance(seeds_spec, str):
        parsed = [int(tok.strip()) for tok in seeds_spec.split(",") if tok.strip()]
    else:
        parsed = [int(tok) for tok in seeds_spec]
    if not parsed:
        raise ValueError(f"Invalid empty seeds specification: {seeds_spec!r}")
    if len(parsed) != len(set(parsed)):
        raise ValueError(f"Duplicate seed detected in --seeds: {parsed!r}")
    return parsed


def parse_benchmarks(spec: str, *, include_shuffled: bool = True) -> list[str]:
    """Parse `--benchmarks` ('all', 'core', or comma-separated benchmark names)."""
    raw = spec.strip().lower()
    if raw == "all":
        base = list(ALL_BENCHMARKS)
        if not include_shuffled:
            base = [b for b in base if b != "freeform_shuffled"]
        return base
    if raw == "core":
        base = list(CORE_SEVEN_BENCHMARKS)
        if include_shuffled:
            base.append("freeform_shuffled")
        return base
    chosen = [tok.strip().lower() for tok in spec.split(",") if tok.strip()]
    if not chosen:
        raise ValueError("Empty --benchmarks specification")
    unknown = [b for b in chosen if b not in BENCHMARK_SPECS]
    if unknown:
        raise ValueError(f"Unknown benchmark(s) {unknown!r}; expected subset of {list(ALL_BENCHMARKS)}")
    deduped: list[str] = []
    for b in chosen:
        if b not in deduped:
            deduped.append(b)
    return deduped


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file using streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def parse_checksums_file(path: Path) -> dict[str, str]:
    """Load SHA-256 checksums from either a sha256sum text file or JSON object."""
    if not path.exists():
        raise FileNotFoundError(f"Checksums file not found: {path}")
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Checksums file is empty: {path}")

    entries: dict[str, str] = {}
    if raw.startswith("{"):
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            raise ValueError(f"Expected JSON object in checksums file {path}")
        src = obj.get("files") if isinstance(obj.get("files"), dict) else obj
        for k, v in src.items():
            digest = str(v["sha256"] if isinstance(v, dict) else v).strip().lower()
            if not _SHA256_HEX_RE.match(digest):
                raise ValueError(f"Invalid SHA-256 digest for {k!r} in {path}: {digest!r}")
            entries[_normalize_rel_key(k)] = digest
    else:
        for line_no, line in enumerate(raw.splitlines(), start=1):
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            m = _SHA256SUM_LINE_RE.match(s)
            if not m:
                raise ValueError(f"{path}:{line_no}: malformed sha256sum line")
            digest = m.group(1).lower()
            fname = _normalize_rel_key(m.group(2))
            entries[fname] = digest

    if not entries:
        raise ValueError(f"No checksum entries parsed from {path}")
    return entries


def _lookup_expected_sha256(
    checksums: dict[str, str],
    candidates: tuple[str, ...],
    actual_path: Path,
) -> str | None:
    keys = [*(_normalize_rel_key(c) for c in candidates), _normalize_rel_key(actual_path.name)]
    for k in keys:
        if k in checksums:
            return checksums[k]
    return None


def verify_file_sha256(path: Path, expected_sha256: str) -> str:
    """Verify exact SHA-256 match of `path` (fail-closed)."""
    exp = expected_sha256.strip().lower()
    if not _SHA256_HEX_RE.match(exp):
        raise ValueError(f"Invalid expected SHA-256 digest: {expected_sha256!r}")
    actual = compute_file_sha256(path)
    if actual != exp:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {exp}, got {actual}")
    return actual


def safe_extract_tar_gz(
    tar_path: Path,
    dest_dir: Path,
    *,
    verified_sha256: str | None = None,
    max_total_bytes: int = DEFAULT_MAX_EXTRACT_BYTES,
) -> Path:
    """Safely extract `.tar.gz`, rejecting traversal/links/bombs and purging stale contents on digest change."""
    marker = dest_dir / ".extracted_sha256"
    digest = verified_sha256 or compute_file_sha256(tar_path)
    if marker.is_file() and marker.read_text(encoding="utf-8").strip().lower() == digest:
        return dest_dir

    # Validate EVERY archive member BEFORE modifying/purging dest_dir on disk
    dest_resolved = dest_dir.resolve()
    total_size = 0
    with tarfile.open(tar_path, mode="r:gz") as tf:
        members = tf.getmembers()
        for mem in members:
            raw_name = mem.name
            if not raw_name or raw_name.startswith(("/", "\\")):
                raise ValueError(f"Unsafe absolute archive member in {tar_path.name}: {raw_name!r}")
            norm_parts = Path(raw_name.replace("\\", "/")).parts
            if ".." in norm_parts or any(":" in p for p in norm_parts):
                raise ValueError(f"Unsafe path traversal member in {tar_path.name}: {raw_name!r}")
            if mem.issym() or mem.islnk():
                raise ValueError(f"Refusing symlink/hardlink member in {tar_path.name}: {raw_name!r}")
            if mem.isdev() or mem.isfifo():
                raise ValueError(f"Refusing special device/fifo member in {tar_path.name}: {raw_name!r}")
            if mem.size < 0:
                raise ValueError(f"Invalid negative member size in {tar_path.name}: {raw_name!r}")
            total_size += int(mem.size)
            if total_size > int(max_total_bytes):
                raise ValueError(
                    f"Archive {tar_path.name} exceeds max uncompressed size ({total_size} > {max_total_bytes} bytes)"
                )
            target = (dest_resolved / raw_name).resolve()
            if not target.is_relative_to(dest_resolved):
                raise ValueError(f"Archive member escapes destination in {tar_path.name}: {raw_name!r}")

        # Purge stale files when marker is absent or mismatched (Gate-2 MEDIUM-4)
        if dest_dir.exists():
            shutil.rmtree(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_resolved = dest_dir.resolve()

        written_bytes = 0
        for mem in members:
            if mem.isdir():
                (dest_resolved / mem.name).mkdir(parents=True, exist_ok=True)
            elif mem.isfile():
                out_path = dest_resolved / mem.name
                out_path.parent.mkdir(parents=True, exist_ok=True)
                src_f = tf.extractfile(mem)
                if src_f is None:
                    continue
                with src_f, out_path.open("wb") as dst_f:
                    while True:
                        buf = src_f.read(1 << 20)
                        if not buf:
                            break
                        written_bytes += len(buf)
                        if written_bytes > int(max_total_bytes):
                            raise ValueError(
                                f"Archive {tar_path.name} exceeded max bytes while streaming ({written_bytes})"
                            )
                        dst_f.write(buf)

    marker.write_text(digest + "\n", encoding="utf-8")
    return dest_dir


def _download_hf_dataset_file(
    repo_id: str,
    repo_paths: tuple[str, ...],
    download_dir: Path,
    *,
    revision: str | None = None,
    allow_hf_token: bool = False,
) -> Path:
    """Download a dataset artifact from HF Hub anonymously (`token=False`) unless explicitly opted in."""
    hub_mod = importlib.import_module("huggingface_hub")
    download_dir.mkdir(parents=True, exist_ok=True)
    token_arg: bool | None = None if allow_hf_token else False
    last_err: Exception | None = None
    for rel_path in repo_paths:
        try:
            local = hub_mod.hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=rel_path,
                revision=revision,
                local_dir=str(download_dir),
                token=token_arg,
            )
            return Path(local)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise FileNotFoundError(
        f"Failed to download any of {repo_paths!r} from HF dataset repo {repo_id!r} "
        f"(revision={revision!r}, allow_hf_token={allow_hf_token}): {last_err}"
    )


def _find_extracted_jsonl(base_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        cand = base_dir / rel
        if cand.is_file():
            return cand
    target_names = {Path(c).name for c in candidates}
    matches = sorted(p for p in base_dir.rglob("*.jsonl") if p.name in target_names)
    return matches[0] if matches else None


def is_omitted_ocr_release(index_path: Path) -> bool:
    """Recognize the published OCR withdrawal only when its marker and both empty indexes agree."""
    marker = index_path.with_name("OMISSION.json")
    if not marker.is_file():
        return False
    notice = json.loads(marker.read_text(encoding="utf-8"))
    indexes = (marker.with_name("vqa_ocr.jsonl"), marker.with_name("vqa_ocr_manifest.jsonl"))
    if (
        not isinstance(notice, dict)
        or index_path not in indexes
        or notice.get("component") != "vqa_ocr"
        or notice.get("status") != "omitted"
        or notice.get("scorable") is not False
        or notice.get("original_rows") != 30
        or notice.get("released_rows") != 0
        or not all(path.is_file() and path.stat().st_size == 0 for path in indexes)
    ):
        raise ValueError("Inconsistent OCR omission notice or row indexes")
    return True


def resolve_benchmark_inputs(
    benchmarks: list[str],
    *,
    data_dir: Path | None = None,
    work_dir: Path,
    eval_repo: str | None = None,
    eval_repo_revision: str | None = None,
    checksums: dict[str, str] | None = None,
    require_checksums: bool = False,
    allow_hf_token: bool = False,
    explicit_jsonls: dict[str, Path | None] | None = None,
    allow_offline_unit_test_vqa: bool = False,
    use_synthetic_external_fixtures: bool = False,
) -> dict[str, Any]:
    """Resolve, SHA-256 verify, and safely extract all requested benchmark inputs BEFORE loading weights."""
    overrides = explicit_jsonls or {}
    resolved_jsonls: dict[str, Path | None] = {}
    input_sha256: dict[str, str] = {}
    verified_local_keys: list[str] = []
    unverified_local_keys: list[str] = []
    explicit_used: dict[str, str] = {}
    skipped_optional: list[str] = []
    extracted_cache: dict[str, Path] = {}
    dl_root = data_dir if data_dir is not None else (work_dir / "downloads")

    public_checksums = (
        parse_checksums_file(PUBLIC_EVAL_CHECKSUMS) if str(eval_repo).casefold() == PUBLIC_EVAL_REPO.casefold() else {}
    )
    if public_checksums and checksums is None:
        checksums = public_checksums
    if require_checksums and not checksums:
        raise ValueError("--require-checksums is set, but no --checksums-file was supplied or loaded.")

    for bname in benchmarks:
        spec = BENCHMARK_SPECS[bname]
        explicit_path = overrides.get(bname)
        if explicit_path is None and bname == "freeform_shuffled" and overrides.get("freeform") is not None:
            explicit_path = overrides["freeform"]

        if explicit_path is not None:
            if not explicit_path.is_file():
                raise FileNotFoundError(f"Explicit JSONL for {bname!r} not found: {explicit_path}")
            key_tag = f"{bname}:jsonl:{explicit_path.name}"
            if checksums is not None:
                exp = _lookup_expected_sha256(checksums, (f"{bname}/{explicit_path.name}", key_tag), explicit_path)
                if exp is not None:
                    digest = verify_file_sha256(explicit_path, exp)
                    if key_tag not in verified_local_keys:
                        verified_local_keys.append(key_tag)
                elif require_checksums:
                    raise ValueError(
                        f"Checksums file missing entry for explicit JSONL {explicit_path.name} "
                        f"(checked {[f'{bname}/{explicit_path.name}', key_tag, explicit_path.name]!r}); "
                        "refusing unverified override under --require-checksums."
                    )
                else:
                    digest = compute_file_sha256(explicit_path)
                    if key_tag not in unverified_local_keys:
                        unverified_local_keys.append(key_tag)
            else:
                digest = compute_file_sha256(explicit_path)
                if key_tag not in unverified_local_keys:
                    unverified_local_keys.append(key_tag)
            resolved_jsonls[bname] = explicit_path
            input_sha256[key_tag] = digest
            explicit_used[bname] = str(explicit_path)
            continue

        if bname in EXTERNAL_BENCHMARKS:
            resolved_jsonls[bname] = None
            if use_synthetic_external_fixtures:
                unverified_local_keys.append(f"{bname}:synthetic_fixture")
            continue

        if bname == "general_check" and allow_offline_unit_test_vqa:
            resolved_jsonls[bname] = None
            unverified_local_keys.append("general_check:offline_unit_test_vqa")
            continue

        subdir = str(spec["extract_subdir"])
        candidates = tuple(spec["jsonl_candidates"])
        repo_paths = tuple(spec["repo_paths"])

        # 1. Search local data_dir AND cached work_dir/downloads (Gate-2 LOW-2)
        tar_path: Path | None = None
        search_roots: list[Path] = []
        if data_dir is not None:
            search_roots.append(data_dir)
        if dl_root not in search_roots and dl_root.is_dir():
            search_roots.append(dl_root)
        for root_dir in search_roots:
            for rp in repo_paths:
                cand_tar = root_dir / rp
                if cand_tar.is_file():
                    tar_path = cand_tar
                    break
            if tar_path is not None:
                break

        # Never skip verification via pre-extracted dirs when checksums are supplied or required (Gate-2 HIGH-1/H1)
        if tar_path is None and data_dir is not None and checksums is None and not require_checksums:
            for root_cand in (data_dir / subdir, data_dir):
                found = _find_extracted_jsonl(root_cand, candidates) if root_cand.is_dir() else None
                if found is not None:
                    resolved_jsonls[bname] = found
                    j_key = f"{bname}:extracted_jsonl:{found.name}"
                    input_sha256[j_key] = compute_file_sha256(found)
                    if j_key not in unverified_local_keys:
                        unverified_local_keys.append(j_key)
                    break
            if bname in resolved_jsonls:
                continue

        # 2. Download tarball from eval_repo if missing locally
        if tar_path is None:
            if eval_repo:
                tar_path = _download_hf_dataset_file(
                    eval_repo,
                    repo_paths,
                    dl_root,
                    revision=eval_repo_revision,
                    allow_hf_token=allow_hf_token,
                )
            elif spec.get("optional_when_missing"):
                skipped_optional.append(bname)
                continue
            else:
                raise FileNotFoundError(
                    f"Missing benchmark archive for {bname!r} (checked {repo_paths!r} under {search_roots}); "
                    "pass --data-dir, --eval-repo, or explicit --<bench>-jsonl."
                )

        # 3. Verify SHA-256 + extract once per shared archive subdir
        if subdir not in extracted_cache:
            if checksums is not None:
                expected = _lookup_expected_sha256(checksums, repo_paths, tar_path)
                if expected is None:
                    raise ValueError(
                        f"Checksums file missing entry for {tar_path.name} (checked {list(repo_paths)!r}); "
                        "refusing unverified archive."
                    )
                digest = verify_file_sha256(tar_path, expected)
                if tar_path.name not in verified_local_keys:
                    verified_local_keys.append(tar_path.name)
            else:
                digest = compute_file_sha256(tar_path)
                if tar_path.name not in unverified_local_keys:
                    unverified_local_keys.append(tar_path.name)
            if public_checksums and digest != public_checksums[repo_paths[0]]:
                raise ValueError(f"Archive {tar_path.name} differs from the current public release checksum")
            input_sha256[tar_path.name] = digest
            ext_dir = work_dir / "extracted" / subdir
            safe_extract_tar_gz(tar_path, ext_dir, verified_sha256=digest)
            extracted_cache[subdir] = ext_dir

        found = _find_extracted_jsonl(extracted_cache[subdir], candidates)
        if found is None:
            if spec.get("optional_when_missing"):
                skipped_optional.append(bname)
                continue
            raise FileNotFoundError(
                f"Could not locate any of {candidates!r} after extracting {tar_path.name} into {extracted_cache[subdir]}"
            )
        resolved_jsonls[bname] = found

    omitted: dict[str, str] = {}
    ocr_index = resolved_jsonls.get("general_check")
    if ocr_index is not None and is_omitted_ocr_release(ocr_index):
        reason = "General-Check-150 is unavailable because the public release withdrew all 30 OCR items."
        if all(b == "general_check" or b in skipped_optional for b in benchmarks):
            raise ValueError(reason)
        omitted["general_check"] = reason
        skipped_optional.append("general_check")
        del resolved_jsonls["general_check"]
    active_benches = [b for b in benchmarks if b not in skipped_optional]
    local_active_benches = [b for b in active_benches if not (b in EXTERNAL_BENCHMARKS and overrides.get(b) is None)]
    local_checksums_applicable = len(local_active_benches) > 0
    if local_checksums_applicable:
        all_local_verified = (
            checksums is not None
            and len(verified_local_keys) > 0
            and len(unverified_local_keys) == 0
            and not use_synthetic_external_fixtures
            and not allow_offline_unit_test_vqa
        )
        checksums_status = "verified" if all_local_verified else "unverified"
    elif active_benches:
        all_local_verified = (not use_synthetic_external_fixtures) and len(unverified_local_keys) == 0
        checksums_status = "not_applicable_external_only" if all_local_verified else "unverified_external_fixtures"
    else:
        all_local_verified = False
        checksums_status = "no_active_benchmarks"
    return {
        "resolved_jsonls": resolved_jsonls,
        "input_sha256": input_sha256,
        "skipped_optional": skipped_optional,
        "omitted_benchmarks": omitted,
        "verified_local_inputs": sorted(verified_local_keys),
        "unverified_local_inputs": sorted(unverified_local_keys),
        "explicit_jsonl_overrides": explicit_used,
        "local_checksums_applicable": local_checksums_applicable,
        "checksums_status": checksums_status,
        "all_local_inputs_verified": all_local_verified,
    }


# ---------------------------------------------------------------------------
# Environment / Git Metadata (Secret-Free)
# ---------------------------------------------------------------------------
def _collect_environment_metadata() -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    git_sha: str | None = None
    git_dirty: bool | None = None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            git_sha = proc.stdout.strip() or None
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if st.returncode == 0:
            git_dirty = bool(st.stdout.strip())
    except OSError:
        git_sha = None

    def _pkg_ver(mod_name: str) -> str | None:
        try:
            return getattr(importlib.import_module(mod_name), "__version__", None)
        except ImportError:
            return None

    torch_ver: str | None = None
    cuda_ver: str | None = None
    gpu_name: str | None = None
    gpu_count = 0
    try:
        torch_mod = importlib.import_module("torch")
        torch_ver = getattr(torch_mod, "__version__", None)
        cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)
        if torch_mod.cuda.is_available():
            gpu_count = int(torch_mod.cuda.device_count())
            gpu_name = str(torch_mod.cuda.get_device_name(0))
    except ImportError:
        pass

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch_ver,
        "cuda": cuda_ver,
        "transformers": _pkg_ver("transformers"),
        "peft": _pkg_ver("peft"),
        "datasets": _pkg_ver("datasets"),
        "gpu_count": gpu_count,
        "gpu_name": gpu_name,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
    }


def _mean_std(vals: list[float]) -> dict[str, float] | None:
    if not vals:
        return None
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / max(len(vals) - 1, 1) if len(vals) > 1 else 0.0
    return {"mean": round(mean, 3), "std": round(math.sqrt(var), 3)}


def _release_gpu_memory() -> None:
    gc.collect()
    try:
        torch_mod = importlib.import_module("torch")
        if torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()
    except ImportError:
        pass


def _decoding_mode_label(do_sample: bool) -> str:
    return "stochastic_multiseed" if do_sample else "deterministic_greedy_replay"


# ---------------------------------------------------------------------------
# Single-Load Arm Runner
# ---------------------------------------------------------------------------
def _run_eval_trace_benchmark(
    et: Any,
    model: Any,
    processor: Any,
    *,
    bname: str,
    jsonl_path: Path,
    model_path: str,
    model_revision: str | None,
    adapter_path: str | None,
    adapter_revision: str | None,
    adapter_lambda: float | None,
    processor_path: str | None,
    processor_revision: str | None,
    expected_soft_tokens: int,
    override_soft_tokens: bool,
    prompt_profile: str,
    prompt_mode: str,
    seeds: list[int],
    do_sample: bool,
    max_new_tokens: int | None,
    bootstrap_samples: int,
    output_json: Path,
) -> dict[str, Any]:
    rows = et.load_custom_jsonl(jsonl_path)
    per_seed_metrics: dict[str, dict[str, Any]] = {}
    per_seed_records: dict[str, list[dict[str, Any]]] = {}
    per_seed_closed_loop: dict[str, list[dict[str, Any]]] = {}
    t0 = time.perf_counter()
    for s_val in seeds:
        _set_global_seed(s_val)
        metrics_s, recs_s, cl_s = et.evaluate_dataset_rows(
            model,
            processor,
            rows,
            prompt_profile=prompt_profile,
            prompt_mode=prompt_mode,
            max_new_tokens=max_new_tokens,
            seed=s_val,
            do_sample=do_sample,
            bootstrap_samples=bootstrap_samples,
            disable_closed_loop=False,
        )
        per_seed_metrics[str(s_val)] = metrics_s
        per_seed_records[str(s_val)] = recs_s
        if cl_s:
            per_seed_closed_loop[str(s_val)] = cl_s
    wall_s = round(time.perf_counter() - t0, 3)
    first_key = str(seeds[0])
    payload: dict[str, Any] = {
        "schema_version": "v5-eval-report",
        "benchmark": bname,
        "model": model_path,
        "model_revision": model_revision,
        "adapter": adapter_path,
        "adapter_revision": adapter_revision,
        "adapter_lambda": adapter_lambda,
        "processor": processor_path,
        "processor_revision": processor_revision,
        "expected_soft_tokens": expected_soft_tokens,
        "override_soft_tokens": bool(override_soft_tokens),
        "prompt_profile": prompt_profile,
        "prompt_mode": prompt_mode,
        "eval_jsonl": str(jsonl_path),
        "seed": seeds[0],
        "seeds": list(seeds),
        "do_sample": bool(do_sample),
        "decoding_mode": _decoding_mode_label(do_sample),
        "warm_eval_wall_seconds": wall_s,
        "metrics": per_seed_metrics[first_key],
        "aggregate_metrics": et.aggregate_seed_metrics(per_seed_metrics),
        "per_seed_metrics": per_seed_metrics,
        "records": per_seed_records[first_key],
        "per_seed_records": per_seed_records,
    }
    if per_seed_closed_loop:
        payload["closed_loop_records"] = per_seed_closed_loop.get(first_key, [])
        payload["per_seed_closed_loop_records"] = per_seed_closed_loop
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"wall_seconds": wall_s, "output_json": str(output_json), "n_items": len(rows)}


def _gpu_needs_disable_flex_sliding() -> bool:
    """Return True on SM120+ GPUs (e.g. RTX PRO 6000) whose 101 KiB SRAM < Halo's SM100 flex tile."""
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


def _ensure_sm120_flex_sliding_env() -> bool:
    """Auto-set HALO_FLEX_SLIDING=0 on SM120+ GPUs unless caller explicitly configured it."""
    if "HALO_FLEX_SLIDING" not in os.environ and _gpu_needs_disable_flex_sliding():
        os.environ["HALO_FLEX_SLIDING"] = "0"
        return True
    return False


def run_single_arm(
    *,
    arm_label: str,
    model_path: str,
    model_revision: str | None = None,
    adapter_path: str | None = None,
    adapter_revision: str | None = None,
    adapter_lambda: float | None = None,
    processor_path: str | None = None,
    processor_revision: str | None = None,
    output_dir: Path,
    benchmarks: list[str],
    seeds: list[int],
    expected_soft_tokens: int | None = None,
    override_soft_tokens: bool = False,
    prompt_profile: str = "P1",
    prompt_mode: str = "standard",
    also_run_p0: bool = False,
    do_sample: bool = False,
    bootstrap_samples: int = 10000,
    max_new_tokens: int | None = None,
    external_max_new_tokens: int = 8,
    external_token_envelope: int = 12288,
    external_cache_dir: str | None = None,
    general_max_new_tokens: int = 96,
    general_max_items_per_axis: int | None = None,
    freeform_max_new_tokens: int = 96,
    data_dir: Path | None = None,
    work_dir: Path | None = None,
    eval_repo: str | None = None,
    eval_repo_revision: str | None = None,
    checksums_file: Path | None = None,
    require_checksums: bool = False,
    allow_hf_token: bool = False,
    explicit_jsonls: dict[str, Path | None] | None = None,
    use_synthetic_external_fixtures: bool = False,
    allow_offline_unit_test_vqa: bool = False,
    model_and_processor: tuple[Any, Any] | None = None,
    public_measurement_only: bool | None = None,
) -> dict[str, Any]:
    """Run all requested benchmarks across all `seeds` with a SINGLE 26B model load."""
    _ensure_sm120_flex_sliding_env()
    adapter_path = _clean_opt_str(adapter_path)
    adapter_revision = _clean_opt_str(adapter_revision)
    processor_path = _clean_opt_str(processor_path)
    processor_revision = _clean_opt_str(processor_revision)
    validated_lambda = validate_adapter_lambda(adapter_lambda, has_adapter=adapter_path is not None)
    effective_adapter_lambda: float | None = (
        (1.0 if validated_lambda is None else validated_lambda) if adapter_path is not None else None
    )
    if model_and_processor is not None and validated_lambda is not None and abs(validated_lambda - 1.0) > 1e-12:
        raise ValueError(
            f"Cannot combine pre-loaded model_and_processor with adapter_lambda={validated_lambda}; "
            "load via model_path/adapter_path so linear lora_B scaling is applied cleanly."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = work_dir or (output_dir / "_staging")
    resolved_model_rev = _resolve_model_revision(model_path, model_revision)
    resolved_proc_rev = _resolve_processor_revision(
        processor_path,
        processor_revision,
        model_path=model_path,
        resolved_model_revision=resolved_model_rev,
    )
    token_arg: bool | None = None if allow_hf_token else False

    with _managed_runtime_env(allow_hf_token=allow_hf_token) as env_guard:
        et = _import_sibling("eval_trace")
        if prompt_profile not in et.PROMPT_PROFILES:
            raise ValueError(f"Unknown prompt_profile={prompt_profile!r}; expected {sorted(et.PROMPT_PROFILES)}")
        eff_soft_tokens = (
            int(expected_soft_tokens)
            if expected_soft_tokens is not None
            else int(et.PROMPT_PROFILES[prompt_profile]["recommended_soft_tokens"])
        )

        checksums = parse_checksums_file(checksums_file) if checksums_file is not None else None
        inp = resolve_benchmark_inputs(
            benchmarks,
            data_dir=data_dir,
            work_dir=staging_dir,
            eval_repo=eval_repo,
            eval_repo_revision=eval_repo_revision,
            checksums=checksums,
            require_checksums=require_checksums,
            allow_hf_token=allow_hf_token,
            explicit_jsonls=explicit_jsonls,
            allow_offline_unit_test_vqa=allow_offline_unit_test_vqa,
            use_synthetic_external_fixtures=use_synthetic_external_fixtures,
        )
        resolved_jsonls: dict[str, Path | None] = inp["resolved_jsonls"]
        skipped_optional: list[str] = inp["skipped_optional"]
        active_benchmarks = [b for b in benchmarks if b not in skipped_optional]
        if not active_benchmarks:
            raise ValueError("No active benchmarks remaining after resolving inputs.")

        t_load0 = time.perf_counter()
        owns_model = model_and_processor is None
        model: Any = None
        processor: Any = None
        scaled_lora_b_tensors = 0
        if model_and_processor is not None:
            model, processor = model_and_processor
            model_load_count = 0
        else:
            extra_load_kw: dict[str, Any] = {}
            if resolved_proc_rev is not None:
                extra_load_kw["processor_revision"] = resolved_proc_rev
            if validated_lambda is not None:
                extra_load_kw["adapter_lambda"] = validated_lambda
            model, processor = et.load_model_and_processor(
                model_path,
                adapter_path,
                processor_path=processor_path,
                expected_soft_tokens=eff_soft_tokens,
                override_soft_tokens=override_soft_tokens,
                revision=resolved_model_rev,
                adapter_revision=adapter_revision,
                token=token_arg,
                **extra_load_kw,
            )
            scaled_lora_b_tensors = int(getattr(model, "_gemma_trace_scaled_lora_b_tensors", 0))
            model_load_count = 1
        model_load_seconds = round(time.perf_counter() - t_load0, 3)

        t_all0 = time.perf_counter()
        wall_by_bench: dict[str, float] = {}
        outputs_by_bench: dict[str, str] = {}
        output_sha256: dict[str, str] = {}
        extra_outputs: dict[str, Any] = {}
        external_official_flags: dict[str, bool] = {}

        try:
            for bname in active_benchmarks:
                out_json = output_dir / f"{bname}.json"
                if bname in EVAL_TRACE_BENCHMARKS:
                    jpath = resolved_jsonls[bname]
                    assert jpath is not None
                    info = _run_eval_trace_benchmark(
                        et,
                        model,
                        processor,
                        bname=bname,
                        jsonl_path=jpath,
                        model_path=model_path,
                        model_revision=resolved_model_rev,
                        adapter_path=adapter_path,
                        adapter_revision=adapter_revision,
                        adapter_lambda=effective_adapter_lambda,
                        processor_path=processor_path,
                        processor_revision=resolved_proc_rev,
                        expected_soft_tokens=eff_soft_tokens,
                        override_soft_tokens=override_soft_tokens,
                        prompt_profile=prompt_profile,
                        prompt_mode=prompt_mode,
                        seeds=seeds,
                        do_sample=do_sample,
                        max_new_tokens=max_new_tokens,
                        bootstrap_samples=bootstrap_samples,
                        output_json=out_json,
                    )
                    wall_by_bench[bname] = info["wall_seconds"]
                    outputs_by_bench[bname] = out_json.name
                    output_sha256[out_json.name] = compute_file_sha256(out_json)

                    if also_run_p0 and prompt_profile != "P0":
                        p0_json = output_dir / f"{bname}_p0.json"
                        p0_info = _run_eval_trace_benchmark(
                            et,
                            model,
                            processor,
                            bname=f"{bname}_p0",
                            jsonl_path=jpath,
                            model_path=model_path,
                            model_revision=resolved_model_rev,
                            adapter_path=adapter_path,
                            adapter_revision=adapter_revision,
                            adapter_lambda=effective_adapter_lambda,
                            processor_path=processor_path,
                            processor_revision=resolved_proc_rev,
                            expected_soft_tokens=eff_soft_tokens,
                            override_soft_tokens=override_soft_tokens,
                            prompt_profile="P0",
                            prompt_mode=prompt_mode,
                            seeds=seeds,
                            do_sample=do_sample,
                            max_new_tokens=max_new_tokens,
                            bootstrap_samples=bootstrap_samples,
                            output_json=p0_json,
                        )
                        extra_outputs[f"{bname}_p0"] = p0_json.name
                        wall_by_bench[f"{bname}_p0"] = p0_info["wall_seconds"]
                        output_sha256[p0_json.name] = compute_file_sha256(p0_json)

                elif bname in EXTERNAL_BENCHMARKS:
                    ext = _import_sibling("external_robot_eval")
                    t0 = time.perf_counter()
                    fx_path = (explicit_jsonls or {}).get(bname)
                    _set_global_seed(seeds[0])
                    ext_payload = ext.run_external_suite_cli_flow(
                        suite=bname,
                        model_path=model_path,
                        adapter_path=adapter_path,
                        processor_path=processor_path,
                        processor_revision=resolved_proc_rev,
                        expected_soft_tokens=eff_soft_tokens,
                        override_soft_tokens=override_soft_tokens,
                        fixture_jsonl=fx_path,
                        use_synthetic_fixtures=use_synthetic_external_fixtures and fx_path is None,
                        synthetic_fixture_dir=staging_dir / "synthetic_external_fixtures",
                        seed=seeds[0],
                        seeds=seeds,
                        do_sample=do_sample,
                        cache_dir=external_cache_dir,
                        revision=resolved_model_rev,
                        adapter_revision=adapter_revision,
                        adapter_lambda=effective_adapter_lambda,
                        token=token_arg,
                        max_new_tokens=external_max_new_tokens,
                        token_envelope=external_token_envelope,
                        bootstrap_samples=bootstrap_samples,
                        model_and_processor=(model, processor),
                        emit_stdout=False,
                        output_json=out_json,
                    )
                    external_official_flags[bname] = bool(ext_payload.get("is_official_pinned_eval"))
                    wall_by_bench[bname] = round(time.perf_counter() - t0, 3)
                    outputs_by_bench[bname] = out_json.name
                    output_sha256[out_json.name] = compute_file_sha256(out_json)

                elif bname == "general_check":
                    gc_mod = _import_sibling("general_check")
                    t0 = time.perf_counter()
                    vqa_jsonl = resolved_jsonls.get("general_check")
                    items = gc_mod.build_general_check_benchmark(
                        axes=gc_mod.GENERAL_AXES,
                        max_items_per_axis=general_max_items_per_axis,
                        vqa_ocr_jsonl=vqa_jsonl,
                        allow_offline_unit_test_vqa=allow_offline_unit_test_vqa and vqa_jsonl is None,
                        offline_vqa_dir=staging_dir / "offline_vqa_ocr",
                    )
                    per_seed_metrics: dict[str, dict[str, Any]] = {}
                    per_seed_records: dict[str, list[dict[str, Any]]] = {}
                    for s_val in seeds:
                        _set_global_seed(s_val)
                        sm, recs = gc_mod.run_general_check(
                            model,
                            processor,
                            items,
                            max_new_tokens=general_max_new_tokens,
                            seed=s_val,
                            do_sample=do_sample,
                        )
                        per_seed_metrics[str(s_val)] = sm
                        per_seed_records[str(s_val)] = recs
                    first_key = str(seeds[0])
                    gc_payload = {
                        "schema_version": "v5-general-check-5axis",
                        "model": model_path,
                        "model_revision": resolved_model_rev,
                        "adapter": adapter_path,
                        "adapter_revision": adapter_revision,
                        "adapter_lambda": effective_adapter_lambda,
                        "processor": processor_path,
                        "processor_revision": resolved_proc_rev,
                        "expected_soft_tokens": eff_soft_tokens,
                        "override_soft_tokens": bool(override_soft_tokens),
                        "vqa_ocr_jsonl": str(vqa_jsonl) if vqa_jsonl else None,
                        "allow_offline_unit_test_vqa": bool(allow_offline_unit_test_vqa and vqa_jsonl is None),
                        "seed": seeds[0],
                        "seeds": list(seeds),
                        "do_sample": bool(do_sample),
                        "decoding_mode": _decoding_mode_label(do_sample),
                        **per_seed_metrics[first_key],
                        "aggregate_metrics": gc_mod._aggregate_general_seed_summaries(per_seed_metrics),
                        "per_seed_metrics": per_seed_metrics,
                        "records": per_seed_records[first_key],
                        "per_seed_records": per_seed_records,
                    }
                    out_json.write_text(json.dumps(gc_payload, indent=2) + "\n", encoding="utf-8")
                    wall_by_bench[bname] = round(time.perf_counter() - t0, 3)
                    outputs_by_bench[bname] = out_json.name
                    output_sha256[out_json.name] = compute_file_sha256(out_json)

                elif bname in ("freeform", "freeform_shuffled"):
                    ff_mod = _import_sibling("freeform_real_eval")
                    is_shuf = bname == "freeform_shuffled"
                    p_jsonl = resolved_jsonls[bname]
                    assert p_jsonl is not None
                    panel_rows = ff_mod.load_freeform_panel_jsonl(p_jsonl, check_images_exist=True)
                    t0 = time.perf_counter()
                    per_seed_metrics_ff: dict[str, dict[str, Any]] = {}
                    per_seed_records_ff: dict[str, list[dict[str, Any]]] = {}
                    per_seed_preds: dict[str, str] = {}
                    per_seed_wall: dict[str, float] = {}
                    for s_val in seeds:
                        _set_global_seed(s_val)
                        raw_preds, scored, w_s = ff_mod.run_vlm_on_freeform_panel(
                            panel_rows,
                            model_path=model_path,
                            adapter_path=adapter_path,
                            processor_path=processor_path,
                            expected_soft_tokens=eff_soft_tokens,
                            override_soft_tokens=override_soft_tokens,
                            base_dir=p_jsonl.parent,
                            shuffled_control=is_shuf,
                            seed=s_val,
                            do_sample=do_sample,
                            max_new_tokens=freeform_max_new_tokens,
                            model_and_processor=(model, processor),
                        )
                        preds_path = output_dir / f"{bname}_s{s_val}.preds.jsonl"
                        preds_path.write_text(
                            "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_preds) + "\n",
                            encoding="utf-8",
                        )
                        per_seed_preds[str(s_val)] = preds_path.name
                        output_sha256[preds_path.name] = compute_file_sha256(preds_path)
                        per_seed_wall[str(s_val)] = w_s
                        per_seed_metrics_ff[str(s_val)] = ff_mod.summarize_scored_freeform_records(
                            scored, bootstrap_samples=bootstrap_samples, bootstrap_seed=s_val
                        )
                        per_seed_records_ff[str(s_val)] = scored
                    wall_s = round(time.perf_counter() - t0, 3)
                    first_key = str(seeds[0])
                    ff_payload = {
                        "schema_version": "v5-freeform-eval-run",
                        "model": model_path,
                        "model_revision": resolved_model_rev,
                        "adapter": adapter_path,
                        "adapter_revision": adapter_revision,
                        "adapter_lambda": effective_adapter_lambda,
                        "processor": processor_path,
                        "processor_revision": resolved_proc_rev,
                        "panel_jsonl": str(p_jsonl),
                        "shuffled_control": is_shuf,
                        "seed": seeds[0],
                        "seeds": list(seeds),
                        "do_sample": bool(do_sample),
                        "decoding_mode": _decoding_mode_label(do_sample),
                        "warm_eval_wall_seconds": wall_s,
                        "per_seed_wall_seconds": per_seed_wall,
                        "per_seed_preds_jsonl": per_seed_preds,
                        "summary": per_seed_metrics_ff[first_key],
                        "aggregate_metrics": ff_mod._aggregate_freeform_seed_summaries(per_seed_metrics_ff),
                        "per_seed_metrics": per_seed_metrics_ff,
                        "records": per_seed_records_ff[first_key],
                        "per_seed_records": per_seed_records_ff,
                    }
                    out_json.write_text(json.dumps(ff_payload, indent=2) + "\n", encoding="utf-8")
                    wall_by_bench[bname] = wall_s
                    outputs_by_bench[bname] = out_json.name
                    output_sha256[out_json.name] = compute_file_sha256(out_json)
        finally:
            if owns_model:
                del model, processor
                _release_gpu_memory()

        total_wall = round(time.perf_counter() - t_all0, 3)
        decoding_mode = _decoding_mode_label(do_sample)
        manifest: dict[str, Any] = {
            "schema_version": "v5-step-d-run-manifest",
            "arm_label": arm_label,
            "model": model_path,
            "model_revision": resolved_model_rev,
            "model_is_local": Path(model_path).exists(),
            "adapter": adapter_path,
            "adapter_revision": adapter_revision,
            "adapter_is_local": Path(adapter_path).exists() if adapter_path else None,
            "adapter_lambda": effective_adapter_lambda,
            "adapter_scaling_applied": bool(
                adapter_path and effective_adapter_lambda is not None and abs(effective_adapter_lambda - 1.0) > 1e-12
            ),
            "scaled_lora_b_tensors": scaled_lora_b_tensors,
            "processor": processor_path,
            "processor_revision": resolved_proc_rev,
            "processor_is_local": Path(processor_path).exists() if processor_path else None,
            "protocol": {
                "expected_soft_tokens": int(eff_soft_tokens),
                "override_soft_tokens": bool(override_soft_tokens),
                "prompt_profile": prompt_profile,
                "prompt_mode": prompt_mode,
                "processor": processor_path,
                "processor_revision": resolved_proc_rev,
                "seeds": list(seeds),
                "do_sample": bool(do_sample),
                "decoding_mode": decoding_mode,
                "bootstrap_samples": int(bootstrap_samples),
                "max_new_tokens": int(max_new_tokens) if max_new_tokens is not None else None,
                "external_max_new_tokens": int(external_max_new_tokens),
                "external_token_envelope": int(external_token_envelope),
                "general_max_new_tokens": int(general_max_new_tokens),
                "general_max_items_per_axis": (
                    int(general_max_items_per_axis) if general_max_items_per_axis is not None else None
                ),
                "freeform_max_new_tokens": int(freeform_max_new_tokens),
            },
            "reproducibility": {
                "eval_repo": eval_repo,
                "eval_repo_revision": eval_repo_revision,
                "checksums_file_supplied": checksums is not None,
                "local_checksums_applicable": bool(inp["local_checksums_applicable"]),
                "checksums_status": inp["checksums_status"],
                "checksums_verified": bool(inp["local_checksums_applicable"] and inp["all_local_inputs_verified"]),
                "verified_local_inputs": inp["verified_local_inputs"],
                "unverified_local_inputs": inp["unverified_local_inputs"],
                "used_hf_token": bool(allow_hf_token),
                "implicit_token_disabled": bool(env_guard["implicit_token_disabled"]),
                "hub_constants_patched": bool(env_guard["hub_constants_patched"]),
                "ambient_token_env_keys_detected": env_guard["ambient_token_env_keys_detected"],
                "ambient_token_stripped": bool(env_guard["ambient_token_stripped"]),
                "telemetry_disabled": bool(env_guard["telemetry_disabled"]),
                "report_to": "none",
                "model_load_count": model_load_count,
                "injected_model_used": not owns_model,
                "decoding_mode": decoding_mode,
                "decoding_note": (
                    "Greedy argmax repeats are deterministic replays (std=0.0 expected except shuffled control "
                    "derangements and bootstrap RNG); pass --do-sample for stochastic multi-seed variance."
                    if not do_sample
                    else "Stochastic Gemma 4 sampling (temperature=1.0, top_p=0.95, top_k=64) across distinct seeds."
                ),
            },
            "fixtures_and_overrides": {
                "use_synthetic_external_fixtures": bool(use_synthetic_external_fixtures),
                "allow_offline_unit_test_vqa": bool(allow_offline_unit_test_vqa),
                "explicit_jsonl_overrides": inp["explicit_jsonl_overrides"],
                "external_is_official_pinned_eval": external_official_flags,
            },
            "resolved_inputs": {k: (str(v) if v is not None else None) for k, v in resolved_jsonls.items()},
            "benchmarks_requested": list(benchmarks),
            "benchmarks_executed": active_benchmarks,
            "benchmarks_skipped_optional": skipped_optional,
            "omitted_benchmarks": inp["omitted_benchmarks"],
            "outputs_by_benchmark": outputs_by_bench,
            "extra_outputs": extra_outputs if extra_outputs else None,
            "input_sha256": inp["input_sha256"],
            "output_sha256": output_sha256,
            "sealed_outputs_warning": (
                "Per-benchmark *.json and freeform*.preds.jsonl contain per-item records/replies and must remain "
                "private for sealed benchmarks; run_manifest.json and comparison_verdict.json are sealed-safe."
            ),
            "model_load_seconds": model_load_seconds,
            "wall_seconds_by_benchmark": wall_by_bench,
            "total_eval_wall_seconds": total_wall,
            "environment": _collect_environment_metadata(),
        }
        if public_measurement_only is not None:
            manifest["reproducibility"]["public_measurement_only"] = public_measurement_only
        manifest_path = output_dir / "run_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest


# ---------------------------------------------------------------------------
# Paired Offline Comparison & Fail-Closed Clause 1 / 2 / 3 / 5 Verdict Gate
# ---------------------------------------------------------------------------
def _load_per_seed_records(
    path: Path, *, suite_key: str | None = None
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    top_meta: dict[str, Any] = {
        "data_source": data.get("data_source"),
        "is_official_pinned_eval": data.get("is_official_pinned_eval"),
        "seed": data.get("seed", 42),
        "panel_jsonl": data.get("panel_jsonl"),
        "per_seed_metrics": data.get("per_seed_metrics"),
        "per_seed_closed_loop_records": data.get("per_seed_closed_loop_records"),
        "allow_offline_unit_test_vqa": data.get("allow_offline_unit_test_vqa"),
    }
    if suite_key is not None and isinstance(data.get("suites"), dict):
        if suite_key not in data["suites"]:
            raise ValueError(f"Suite {suite_key!r} missing in {path} (found {sorted(data['suites'])})")
        sub = data["suites"][suite_key]
        s_metrics = sub.get("metrics") or {}
        top_meta["data_source"] = s_metrics.get("data_source", top_meta["data_source"])
        top_meta["is_official_pinned_eval"] = s_metrics.get(
            "is_official_pinned_eval", top_meta["is_official_pinned_eval"]
        )
        top_meta["per_seed_metrics"] = sub.get("per_seed_metrics")
        data = sub
    psr = data.get("per_seed_records")
    if isinstance(psr, dict) and psr:
        return {str(k): list(v) for k, v in psr.items()}, top_meta
    recs = data.get("records")
    if isinstance(recs, list):
        return {str(top_meta["seed"]): list(recs)}, top_meta
    raise ValueError(f"Unrecognized eval report schema in {path}")


def _sort_seed_keys(keys: set[str] | list[str]) -> list[str]:
    return sorted(keys, key=lambda x: (0, int(x)) if str(x).isdigit() else (1, str(x)))


def _task_family_scene_macro(et: Any, recs: list[dict[str, Any]], family: str) -> float | None:
    """Exact single-family scene-macro accuracy matching `eval_trace._metric_t2_t3_scene_macro`."""
    tf = family.upper()
    t_recs = [r for r in recs if str(r.get("task_family", "")).upper() == tf]
    if not t_recs:
        return None
    by_scene: dict[str, list[float]] = defaultdict(list)
    for r in t_recs:
        sr = r if (r.get("closed_loop_projected") or "item_score" in r) else et._score_single_record(r)
        by_scene[et._cluster_key(sr)].append(et._item_score_val(sr))
    scene_accs = [100.0 * sum(vals) / len(vals) for vals in by_scene.values()]
    return round(sum(scene_accs) / len(scene_accs), 3)


def _is_canonical_t1_visible_row(rec: dict[str, Any]) -> bool:
    """Return True strictly for visible (not `hidden`, not `absent`) T1 rows."""
    if str(rec.get("task_family", "")).upper() != "T1":
        return False
    mode = str(rec.get("mode") or "").strip().lower()
    gold_ev = rec.get("gold_evidence")
    if mode == "inspect" or (gold_ev is not None and str(gold_ev).strip() != ""):
        return str(gold_ev or "").strip().lower() == "visible"
    return not bool(rec.get("is_unanswerable"))


def _t1_visible_hits(et: Any, recs: list[dict[str, Any]]) -> tuple[int, int]:
    """Return `(hits, n_t1_visible)` using canonical `item_correct` (no `>= 0.5` cutoff)."""
    hits = 0
    total = 0
    for r in recs:
        if not _is_canonical_t1_visible_row(r):
            continue
        sr = r if (r.get("closed_loop_projected") or "item_correct" in r) else et._score_single_record(r)
        total += 1
        if bool(sr.get("item_correct")) and not bool(sr.get("missing_prediction")):
            hits += 1
    return hits, total


def _closed_loop_success_pct(
    cl_records: list[dict[str, Any]] | None,
    stored_metrics: dict[str, Any] | None,
) -> float | None:
    if cl_records:
        hits = sum(1 for e in cl_records if bool(e.get("episode_success")))
        return round(100.0 * hits / len(cl_records), 3)
    if stored_metrics and stored_metrics.get("closed_loop_episode_success_pct") is not None:
        return float(stored_metrics["closed_loop_episode_success_pct"])
    return None


def _backfill_freeform_consensus_records(
    cons_recs: list[dict[str, Any]],
    ref_recs: list[dict[str, Any]],
    panel_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Backfill `real_scene_id`, `flip_pair_id`, `flip_side` when consensus was built without `--panel-jsonl`."""
    ref_by_id = {str(r["id"]): r for r in ref_recs}
    if panel_rows is not None:
        for pr in panel_rows:
            ref_by_id[str(pr["id"])] = pr
    out: list[dict[str, Any]] = []
    for raw in cons_recs:
        rec = dict(raw)
        iid = str(rec["id"])
        ref = ref_by_id.get(iid)
        if ref is not None:
            ref_scene = ref.get("real_scene_id")
            cur_scene = rec.get("real_scene_id")
            if ref_scene and (not cur_scene or (str(cur_scene) == iid and str(ref_scene) != iid)):
                rec["real_scene_id"] = str(ref_scene)
            if rec.get("flip_pair_id") is None and ref.get("flip_pair_id") is not None:
                rec["flip_pair_id"] = ref["flip_pair_id"]
            if rec.get("flip_side") is None and ref.get("flip_side") is not None:
                rec["flip_side"] = ref["flip_side"]
            if rec.get("expected_type") is None and ref.get("expected_type") is not None:
                rec["expected_type"] = ref["expected_type"]
        out.append(rec)
    return out


def _load_blinded_shuffled_records(
    path: Path, *, main: dict[str, Any] | None = None, expected_seed: int | None = None
) -> list[dict[str, Any]]:
    ff = _import_sibling("freeform_real_eval")
    obj = ff.load_blinded_consensus(path, arm_scope="shuffled", expected_seed=expected_seed, main=main)
    return obj["shuffled_consensus_records"]


def _evaluate_freeform_pair_from_records(
    ff_mod: Any,
    base_recs: list[dict[str, Any]],
    ft_recs: list[dict[str, Any]],
    shuf_recs: list[dict[str, Any]] | None,
    *,
    panel_rows: list[dict[str, Any]] | None = None,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    if panel_rows is not None and shuf_recs is not None:
        gate = ff_mod.evaluate_freeform_panel_gate(
            panel_rows,
            base_recs,
            ft_recs,
            shuf_recs,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed,
        )
        gate["used_canonical_panel_gate"] = True
        return gate

    # Fallback (only when panel JSONL is unavailable on disk): exact seed offsets (+4, +5) & -1e-9 tolerance
    b_ids = {str(r["id"]) for r in base_recs}
    f_ids = {str(r["id"]) for r in ft_recs}
    if len(b_ids) != len(base_recs) or len(f_ids) != len(ft_recs) or b_ids != f_ids:
        raise ValueError(f"Free-form ID mismatch or duplicates: base={len(base_recs)}, ft={len(ft_recs)}")
    n_items = len(ft_recs)
    n_scenes = len({str(r["real_scene_id"]) for r in ft_recs})
    scene_boot = ff_mod.paired_scene_bootstrap_delta(
        base_recs,
        ft_recs,
        ff_mod.compute_scene_macro_acc,
        n_boot=bootstrap_samples,
        seed=bootstrap_seed,
    )
    b_flip = ff_mod.compute_flip_pair_metrics(base_recs)
    f_flip = ff_mod.compute_flip_pair_metrics(ft_recs)
    n_flip_pairs = int(f_flip["n_flip_pairs"])
    flip_boot = (
        ff_mod.paired_scene_bootstrap_delta(
            b_flip["pair_records"],
            f_flip["pair_records"],
            ff_mod.compute_item_acc,
            n_boot=bootstrap_samples,
            seed=bootstrap_seed + 4,
        )
        if n_flip_pairs > 0
        else None
    )
    vs_shuf_boot = None
    flip_vs_shuf_boot = None
    if shuf_recs is not None:
        s_ids = {str(r["id"]) for r in shuf_recs}
        if len(s_ids) != len(shuf_recs) or s_ids != f_ids:
            raise ValueError(f"Free-form shuffled ID mismatch: ft={len(ft_recs)}, shuf={len(shuf_recs)}")
        vs_shuf_boot = ff_mod.paired_scene_bootstrap_delta(
            shuf_recs,
            ft_recs,
            ff_mod.compute_scene_macro_acc,
            n_boot=bootstrap_samples,
            seed=bootstrap_seed + 2,
        )
        s_flip = ff_mod.compute_flip_pair_metrics(shuf_recs)
        if s_flip["n_flip_pairs"] > 0:
            flip_vs_shuf_boot = ff_mod.paired_scene_bootstrap_delta(
                s_flip["pair_records"],
                f_flip["pair_records"],
                ff_mod.compute_item_acc,
                n_boot=bootstrap_samples,
                seed=bootstrap_seed + 5,
            )

    th = ff_mod.CLAUSE3_GATE_THRESHOLDS
    checks = {
        "min_items_ge_100": n_items >= int(th["min_items"]),
        "min_scenes_ge_25": n_scenes >= int(th["min_scenes"]),
        "delta_pp_ge_8": (
            scene_boot["point"] is not None and float(scene_boot["point"]) >= float(th["min_delta_pp"]) - 1e-9
        ),
        "ci95_low_gt_0": (
            scene_boot["ci_low"] is not None and float(scene_boot["ci_low"]) > float(th["min_ci95_low_pp"])
        ),
        "flip_delta_pp_ge_5": (
            n_flip_pairs > 0
            and flip_boot is not None
            and flip_boot["point"] is not None
            and float(flip_boot["point"]) >= float(th["min_flip_delta_pp"]) - 1e-9
        ),
        "vs_shuffled_delta_pp_ge_10": (
            vs_shuf_boot is not None
            and vs_shuf_boot["point"] is not None
            and float(vs_shuf_boot["point"]) >= float(th["min_vs_shuffled_delta_pp"]) - 1e-9
        ),
        "flip_vs_shuffled_delta_pp_ge_10": (
            n_flip_pairs > 0
            and flip_vs_shuf_boot is not None
            and flip_vs_shuf_boot["point"] is not None
            and float(flip_vs_shuf_boot["point"]) >= float(th["min_flip_vs_shuffled_delta_pp"]) - 1e-9
        ),
    }
    passed = all(checks.values())
    return {
        "schema_version": "v5-freeform-clause3-gate",
        "used_canonical_panel_gate": False,
        "n_items": n_items,
        "n_scenes": n_scenes,
        "n_flip_pairs": n_flip_pairs,
        "paired_bootstrap_95ci": {
            "delta_scene_macro_pp": scene_boot,
            "flip_pair_both_correct_pp": flip_boot,
            "vs_shuffled_scene_macro_pp": vs_shuf_boot,
            "flip_pair_vs_shuffled_pp": flip_vs_shuf_boot,
        },
        "checks": checks,
        "failed_checks": [k for k, ok in checks.items() if not ok],
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
    }


def _check_protocol_parity(
    base_manifest: dict[str, Any], final_manifest: dict[str, Any]
) -> tuple[list[str], list[str]]:
    """Return `(protocol_diffs, input_sha256_diffs)` covering ALL generation budgets, caps, processor, & hashes."""
    bp = base_manifest.get("protocol") or {}
    fp = final_manifest.get("protocol") or {}
    keys = (
        "expected_soft_tokens",
        "override_soft_tokens",
        "prompt_profile",
        "prompt_mode",
        "processor",
        "processor_revision",
        "seeds",
        "do_sample",
        "bootstrap_samples",
        "max_new_tokens",
        "external_max_new_tokens",
        "external_token_envelope",
        "general_max_new_tokens",
        "general_max_items_per_axis",
        "freeform_max_new_tokens",
    )
    diffs: list[str] = []
    for k in keys:
        if bp.get(k) != fp.get(k):
            diffs.append(f"{k}: base={bp.get(k)!r} != final={fp.get(k)!r}")
    if base_manifest.get("processor") != final_manifest.get("processor"):
        msg = f"top_processor: base={base_manifest.get('processor')!r} != final={final_manifest.get('processor')!r}"
        if not any(d.startswith("processor:") for d in diffs):
            diffs.append(msg)

    b_hashes = base_manifest.get("input_sha256") or {}
    f_hashes = final_manifest.get("input_sha256") or {}
    hash_diffs: list[str] = []
    for hk in sorted(set(b_hashes) & set(f_hashes)):
        if str(b_hashes[hk]).lower() != str(f_hashes[hk]).lower():
            hash_diffs.append(f"input_sha256[{hk}]: base={b_hashes[hk]} != final={f_hashes[hk]}")
    return diffs, hash_diffs


def _validate_blinded_seed_map(
    mapping: dict[str, Path] | None,
    seed_keys: list[str],
    *,
    label: str,
) -> dict[str, Path]:
    if not mapping:
        return {}
    norm = {str(k).strip(): Path(v) for k, v in mapping.items()}
    if set(norm.keys()) != set(seed_keys):
        raise ValueError(
            f"{label} must cover 100% of seeds {seed_keys!r} (got {sorted(norm.keys())!r}); "
            "refusing partial blinded coverage."
        )
    resolved_seen: dict[Path, str] = {}
    for sk in seed_keys:
        p = norm[sk]
        if not p.is_file():
            raise FileNotFoundError(f"{label} file for seed {sk!r} not found: {p}")
        rp = p.resolve()
        if rp in resolved_seen:
            raise ValueError(
                f"{label} reuses identical file {p.name!r} across seeds {resolved_seen[rp]!r} and {sk!r}; "
                "each seed requires its own distinct blinded grading file."
            )
        resolved_seen[rp] = sk
    return norm


def _resolve_freeform_panel_path(
    explicit_panel_jsonl: Path | None,
    base_manifest: dict[str, Any],
    final_manifest: dict[str, Any],
    final_ff_meta: dict[str, Any],
) -> Path | None:
    if explicit_panel_jsonl is not None:
        if not explicit_panel_jsonl.is_file():
            raise FileNotFoundError(f"Explicit --freeform-jsonl not found: {explicit_panel_jsonl}")
        return explicit_panel_jsonl
    for cand_raw in (
        (final_manifest.get("resolved_inputs") or {}).get("freeform"),
        (base_manifest.get("resolved_inputs") or {}).get("freeform"),
        final_ff_meta.get("panel_jsonl"),
    ):
        if cand_raw:
            cand = Path(str(cand_raw))
            if cand.is_file():
                return cand
    return None


def _extract_freeform_gate_deltas(gate: dict[str, Any]) -> tuple[float | None, ...]:
    pb = gate.get("paired_bootstrap_95ci") or {}
    sb = pb.get("delta_scene_macro_pp") or {}
    fb = pb.get("flip_pair_both_correct_pp") or {}
    vs = pb.get("vs_shuffled_scene_macro_pp") or {}
    fvs = pb.get("flip_pair_vs_shuffled_pp") or {}
    return (
        float(sb["base"]) if sb.get("base") is not None else None,
        float(sb["ft"]) if sb.get("ft") is not None else None,
        float(sb["point"]) if sb.get("point") is not None else None,
        float(fb["point"]) if fb.get("point") is not None else None,
        float(vs["point"]) if vs.get("point") is not None else None,
        float(fvs["point"]) if fvs.get("point") is not None else None,
    )


def compare_step_d_dirs(
    base_dir: Path,
    final_dir: Path,
    *,
    output_json: Path | None = None,
    bootstrap_samples: int = 10000,
    allow_protocol_mismatch: bool = False,
    freeform_panel_jsonl: Path | None = None,
    blinded_consensus_by_seed: dict[str, Path] | None = None,
    blinded_shuffled_by_seed: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Compare matched Base vs Final Step-D directories across all seeds with fail-closed Clause 1/2/3/5 gates."""
    b_man_path = base_dir / "run_manifest.json"
    f_man_path = final_dir / "run_manifest.json"
    if not b_man_path.is_file() or not f_man_path.is_file():
        raise FileNotFoundError(
            f"Both --compare-base-dir and --compare-final-dir must contain run_manifest.json "
            f"(base={b_man_path.exists()}, final={f_man_path.exists()})"
        )
    b_man = json.loads(b_man_path.read_text(encoding="utf-8"))
    f_man = json.loads(f_man_path.read_text(encoding="utf-8"))

    protocol_diffs, input_hash_diffs = _check_protocol_parity(b_man, f_man)
    all_parity_diffs = [*protocol_diffs, *input_hash_diffs]
    if all_parity_diffs and not allow_protocol_mismatch:
        raise ValueError("Refusing unmatched Base vs Final comparison: " + "; ".join(all_parity_diffs))

    et = _import_sibling("eval_trace")
    ext = _import_sibling("external_robot_eval")
    gc_mod = _import_sibling("general_check")
    ff_mod = _import_sibling("freeform_real_eval")

    b_outs = b_man.get("outputs_by_benchmark") or {}
    f_outs = f_man.get("outputs_by_benchmark") or {}
    shared_benches = [b for b in ALL_BENCHMARKS if b != "freeform_shuffled" and b in b_outs and b in f_outs]
    if not shared_benches:
        raise ValueError(f"No shared benchmark outputs between {base_dir} and {final_dir}")

    bench_results: dict[str, Any] = {}
    submission_points: list[dict[str, Any]] = []
    skipped_empty_optional: list[str] = []

    for bname in shared_benches:
        b_path = base_dir / b_outs[bname]
        f_path = final_dir / f_outs[bname]
        spec = BENCHMARK_SPECS[bname]
        kind = spec["kind"]
        expected_n = spec.get("expected_n_items")

        if kind == "eval_trace":
            b_by_seed, b_meta = _load_per_seed_records(b_path)
            f_by_seed, f_meta = _load_per_seed_records(f_path)
            if set(b_by_seed) != set(f_by_seed):
                raise ValueError(f"Seed mismatch on {bname}: base={sorted(b_by_seed)}, final={sorted(f_by_seed)}")
            s_keys = _sort_seed_keys(b_by_seed.keys())
            if bname == "ycbv_closed_loop":
                has_any_cl = any(
                    len(b_by_seed[sk]) > 0
                    or len(f_by_seed[sk]) > 0
                    or bool((b_meta.get("per_seed_closed_loop_records") or {}).get(sk))
                    or bool((f_meta.get("per_seed_closed_loop_records") or {}).get(sk))
                    for sk in s_keys
                )
                if not has_any_cl:
                    skipped_empty_optional.append(bname)
                    continue
            # Fixed primary metric — NEVER reassigned per seed or fallen back to item_accuracy!
            primary_metric = str(spec["primary_metric"])

            # Optional Base P0 frontier diagnostic when --also-run-p0 was used
            b_p0_path = base_dir / f"{bname}_p0.json"
            b_p0_by_seed = _load_per_seed_records(b_p0_path)[0] if b_p0_path.is_file() else None

            per_seed: dict[str, Any] = {}
            base_prim_vals: list[float] = []
            ft_prim_vals: list[float] = []
            delta_prim_vals: list[float] = []
            ci_low_vals: list[float] = []
            ci_adm_flags: list[bool] = []
            t2_deltas: list[float] = []
            t3_deltas: list[float] = []
            u_plus_ok_flags: list[bool] = []
            f_plus_ok_flags: list[bool] = []
            t1_deltas: list[int] = []
            count_ok_flags: list[bool] = []

            for sk in s_keys:
                s_int = int(sk) if sk.isdigit() else 42
                brecs, frecs = b_by_seed[sk], f_by_seed[sk]
                if expected_n is not None:
                    count_ok_flags.append(len(brecs) == int(expected_n) and len(frecs) == int(expected_n))
                paired = et.compute_paired_comparison(
                    brecs,
                    frecs,
                    bootstrap_samples=bootstrap_samples,
                    bootstrap_seed=s_int,
                )
                bm = et.compute_v45_metrics(brecs, bootstrap_samples=0)
                fm = et.compute_v45_metrics(frecs, bootstrap_samples=0)
                p_boot = paired.get("paired_bootstrap_95ci") or {}

                cf_boot = None
                if bname == "cf_synth":
                    has_cf_b = any(r.get("bundle_type") and r.get("bundle_id") for r in brecs)
                    has_cf_f = any(r.get("bundle_type") and r.get("bundle_id") for r in frecs)
                    if not (has_cf_b and has_cf_f):
                        raise ValueError(
                            f"Benchmark 'cf_synth' seed {sk!r} is missing TRACE-CF-Bench bundle_type/bundle_id "
                            "metadata; refusing silent fallback to item_accuracy."
                        )
                    cf_boot = et.compute_paired_synth_cf_bootstrap(
                        brecs,
                        frecs,
                        bootstrap_samples=bootstrap_samples,
                        bootstrap_seed=s_int + 17,
                    )
                    if cf_boot.get("base") is None or cf_boot.get("ft") is None or cf_boot.get("point") is None:
                        raise ValueError(
                            f"Benchmark 'cf_synth' seed {sk!r} produced null cf_bundle_acc_pct; refusing fallback."
                        )
                    base_val = float(cf_boot["base"])
                    ft_val = float(cf_boot["ft"])
                    delta_val = float(cf_boot["point"])
                    ci_adm_flags.append(bool(cf_boot.get("ci_admissible")))
                    if cf_boot.get("ci_low") is not None:
                        ci_low_vals.append(float(cf_boot["ci_low"]))
                elif bname in REAL_SPATIAL_BENCHMARKS:
                    t23_boot = p_boot.get("delta_t2_t3_scene_macro_pp") or {}
                    bv_raw = bm.get("t2_t3_scene_macro_pct")
                    fv_raw = fm.get("t2_t3_scene_macro_pct")
                    pt_raw = t23_boot.get("point")
                    if bv_raw is None or fv_raw is None or pt_raw is None:
                        raise ValueError(
                            f"Benchmark {bname!r} seed {sk!r} missing required primary metric 't2_t3_scene_macro_pct' "
                            "(requires both T2 and T3 rows); refusing silent fallback to item_accuracy."
                        )
                    base_val = float(bv_raw)
                    ft_val = float(fv_raw)
                    delta_val = float(pt_raw)
                    ci_adm_flags.append(bool(t23_boot.get("ci_admissible")))
                    if t23_boot.get("ci_low") is not None:
                        ci_low_vals.append(float(t23_boot["ci_low"]))
                elif bname == "ycbv_closed_loop":
                    b_cl = (b_meta.get("per_seed_closed_loop_records") or {}).get(sk)
                    f_cl = (f_meta.get("per_seed_closed_loop_records") or {}).get(sk)
                    b_sm = (b_meta.get("per_seed_metrics") or {}).get(sk)
                    f_sm = (f_meta.get("per_seed_metrics") or {}).get(sk)
                    bv_cl = _closed_loop_success_pct(b_cl, b_sm)
                    fv_cl = _closed_loop_success_pct(f_cl, f_sm)
                    if bv_cl is None or fv_cl is None:
                        raise ValueError(
                            f"Benchmark 'ycbv_closed_loop' seed {sk!r} missing required "
                            "'closed_loop_episode_success_pct'; refusing silent fallback."
                        )
                    base_val = float(bv_cl)
                    ft_val = float(fv_cl)
                    delta_val = round(ft_val - base_val, 3)
                else:
                    raise ValueError(f"Unsupported eval_trace benchmark {bname!r}")

                base_prim_vals.append(base_val)
                ft_prim_vals.append(ft_val)
                delta_prim_vals.append(delta_val)

                seed_entry: dict[str, Any] = {
                    "n_items": len(frecs),
                    "primary_metric": primary_metric,
                    "base_primary_pct": base_val,
                    "final_primary_pct": ft_val,
                    "delta_primary_pp": delta_val,
                    "base_item_accuracy_pct": bm.get("item_accuracy"),
                    "final_item_accuracy_pct": fm.get("item_accuracy"),
                    "paired": paired,
                    "paired_cf_bundle_acc_pp": cf_boot,
                }

                if bname in REAL_SPATIAL_BENCHMARKS:
                    b_t2 = _task_family_scene_macro(et, brecs, "T2")
                    f_t2 = _task_family_scene_macro(et, frecs, "T2")
                    b_t3 = _task_family_scene_macro(et, brecs, "T3")
                    f_t3 = _task_family_scene_macro(et, frecs, "T3")
                    d_t2 = round(f_t2 - b_t2, 3) if (b_t2 is not None and f_t2 is not None) else None
                    d_t3 = round(f_t3 - b_t3, 3) if (b_t3 is not None and f_t3 is not None) else None
                    if d_t2 is not None:
                        t2_deltas.append(d_t2)
                    if d_t3 is not None:
                        t3_deltas.append(d_t3)

                    b_u = bm.get("U_plus_pct")
                    f_u = fm.get("U_plus_pct")
                    b_f = bm.get("F_plus_pct")
                    f_f = fm.get("F_plus_pct")
                    b_uar_n = bm.get("n_uar_eligible")
                    f_uar_n = fm.get("n_uar_eligible")
                    u_not_applicable = (
                        b_u is None
                        and f_u is None
                        and b_uar_n == 0
                        and f_uar_n == 0
                        and not isinstance(b_uar_n, bool)
                        and not isinstance(f_uar_n, bool)
                    )
                    u_ok = u_not_applicable or (
                        b_u is not None
                        and f_u is not None
                        and (
                            (float(f_u) <= CLAUSE1_MAX_U_PLUS_RATIO * float(b_u) + 1e-9)
                            if float(b_u) > 0.0
                            else (float(f_u) <= 1e-9)
                        )
                    )
                    f_ok = f_f is not None and float(f_f) <= CLAUSE1_MAX_F_PLUS_PCT + 1e-9
                    u_plus_ok_flags.append(u_ok)
                    f_plus_ok_flags.append(f_ok)

                    b_t1_h, b_t1_n = _t1_visible_hits(et, brecs)
                    f_t1_h, f_t1_n = _t1_visible_hits(et, frecs)
                    t1_delta = f_t1_h - b_t1_h
                    t1_deltas.append(t1_delta)

                    p0_diag = None
                    if b_p0_by_seed is not None and sk in b_p0_by_seed:
                        p0_m = et.compute_v45_metrics(b_p0_by_seed[sk], bootstrap_samples=0)
                        p0_u, p0_f = p0_m.get("U_plus_pct"), p0_m.get("F_plus_pct")
                        p0_diag = {
                            "base_p0_t2_t3_scene_macro_pct": p0_m.get("t2_t3_scene_macro_pct"),
                            "base_p0_U_plus_pct": p0_u,
                            "base_p0_F_plus_pct": p0_f,
                            "dominates_p0_and_p1_uf": (
                                None
                                if any(v is None for v in (p0_u, p0_f, b_u, b_f, f_u, f_f))
                                else (
                                    float(f_u) <= min(float(p0_u), float(b_u)) + 1e-9
                                    and float(f_f) <= min(float(p0_f), float(b_f)) + 1e-9
                                )
                            ),
                        }

                    seed_entry.update(
                        {
                            "t2_scene_macro": {"base": b_t2, "ft": f_t2, "delta_pp": d_t2},
                            "t3_scene_macro": {"base": b_t3, "ft": f_t3, "delta_pp": d_t3},
                            "U_plus_pct": {
                                "base": b_u,
                                "ft": f_u,
                                "n_uar_eligible": {"base": b_uar_n, "ft": f_uar_n},
                                "not_applicable": u_not_applicable,
                                "passes_le_0_75x_base": u_ok,
                            },
                            "F_plus_pct": {"base": b_f, "ft": f_f, "passes_le_20_pct": f_ok},
                            "t1_visible": {
                                "base_hits": b_t1_h,
                                "base_n": b_t1_n,
                                "ft_hits": f_t1_h,
                                "ft_n": f_t1_n,
                                "delta_items": t1_delta,
                                "passes_drop_le_1": t1_delta >= -CLAUSE1_MAX_T1_VISIBLE_DROP_ITEMS,
                            },
                            "p0_frontier_diagnostic": p0_diag,
                        }
                    )

                per_seed[sk] = seed_entry

            if len(delta_prim_vals) != len(s_keys):
                raise ValueError(
                    f"Incomplete per-seed primary values on {bname}: got {len(delta_prim_vals)} != {len(s_keys)}"
                )
            b_ms = _mean_std(base_prim_vals)
            f_ms = _mean_std(ft_prim_vals)
            d_ms = _mean_std(delta_prim_vals)
            assert b_ms is not None and f_ms is not None and d_ms is not None

            all_pos = len(delta_prim_vals) == len(s_keys) and all(x > 0.0 for x in delta_prim_vals)
            expected_count_ok = (len(count_ok_flags) == len(s_keys) and all(count_ok_flags)) if expected_n else True

            b_checks: dict[str, bool] = {}
            if bname in REAL_SPATIAL_BENCHMARKS:
                b_checks = {
                    "mean_delta_ge_8_pp": d_ms["mean"] >= CLAUSE1_MIN_MEAN_DELTA_PP - 1e-9,
                    "all_seeds_positive_delta": all_pos,
                    "all_seeds_ci_admissible": len(ci_adm_flags) == len(s_keys) and all(ci_adm_flags),
                    "all_seeds_ci95_low_gt_0": (
                        len(ci_low_vals) == len(s_keys)
                        and len(ci_adm_flags) == len(s_keys)
                        and all(ci_adm_flags)
                        and all(c > 0.0 for c in ci_low_vals)
                    ),
                    "t2_non_regression_all_seeds": len(t2_deltas) == len(s_keys)
                    and all(x >= -1e-9 for x in t2_deltas),
                    "t3_non_regression_all_seeds": len(t3_deltas) == len(s_keys)
                    and all(x >= -1e-9 for x in t3_deltas),
                    "u_plus_le_0_75x_base_all_seeds": len(u_plus_ok_flags) == len(s_keys) and all(u_plus_ok_flags),
                    "f_plus_le_20_pct_all_seeds": len(f_plus_ok_flags) == len(s_keys) and all(f_plus_ok_flags),
                    "t1_visible_drop_le_1_all_seeds": (
                        len(t1_deltas) == len(s_keys)
                        and all(d >= -CLAUSE1_MAX_T1_VISIBLE_DROP_ITEMS for d in t1_deltas)
                    ),
                    "expected_n_items_match": expected_count_ok,
                }
            elif bname == "cf_synth":
                b_checks = {
                    "all_seeds_positive_delta": all_pos,
                    "all_seeds_ci_admissible": len(ci_adm_flags) == len(s_keys) and all(ci_adm_flags),
                    "all_seeds_ci95_low_gt_0": (
                        len(ci_low_vals) == len(s_keys)
                        and len(ci_adm_flags) == len(s_keys)
                        and all(ci_adm_flags)
                        and all(c > 0.0 for c in ci_low_vals)
                    ),
                    "expected_n_items_match": expected_count_ok,
                }

            bench_results[bname] = {
                "kind": kind,
                "sealed": bool(spec["sealed"]),
                "expected_n_items": expected_n,
                "expected_n_items_match": expected_count_ok,
                "seeds": s_keys,
                "primary_metric": primary_metric,
                "base_mean_std": b_ms,
                "final_mean_std": f_ms,
                "delta_mean_std_pp": d_ms,
                "all_seeds_positive_delta": all_pos,
                "min_t1_visible_delta_items": min(t1_deltas) if t1_deltas else None,
                "t2_delta_mean_std_pp": _mean_std(t2_deltas),
                "t3_delta_mean_std_pp": _mean_std(t3_deltas),
                "checks": b_checks if b_checks else None,
                "failed_checks": [k for k, ok in b_checks.items() if not ok] if b_checks else [],
                "passed": all(b_checks.values()) if b_checks else all_pos,
                "per_seed": per_seed,
            }
            submission_points.append(
                {
                    "label": f"{bname} ({primary_metric}, {len(s_keys)} seeds)",
                    "baseline": b_ms["mean"],
                    "value": f_ms["mean"],
                }
            )

        elif kind == "external_robot":
            b_by_seed, b_meta = _load_per_seed_records(b_path, suite_key=bname)
            f_by_seed, f_meta = _load_per_seed_records(f_path, suite_key=bname)
            if set(b_by_seed) != set(f_by_seed):
                raise ValueError(f"Seed mismatch on {bname}: base={sorted(b_by_seed)}, final={sorted(f_by_seed)}")
            s_keys = _sort_seed_keys(b_by_seed.keys())
            per_seed_ext: dict[str, Any] = {}
            b_vals: list[float] = []
            f_vals: list[float] = []
            d_vals: list[float] = []
            count_ok_flags = []
            for sk in s_keys:
                s_int = int(sk) if sk.isdigit() else 42
                brecs, frecs = b_by_seed[sk], f_by_seed[sk]
                if expected_n is not None:
                    count_ok_flags.append(len(brecs) == int(expected_n) and len(frecs) == int(expected_n))
                comp = ext.compute_external_paired_comparison(
                    brecs,
                    frecs,
                    suite=bname,
                    bootstrap_samples=bootstrap_samples,
                    bootstrap_seed=s_int,
                    base_meta=b_meta,
                    ft_meta=f_meta,
                )
                per_seed_ext[sk] = comp
                ext_scope = comp.get("overall") if isinstance(comp.get("overall"), dict) else comp
                nb = (ext_scope.get("paired_bootstrap_95ci") or {}).get("delta_native_acc_pp") or {}
                if nb.get("base") is None or nb.get("ft") is None or nb.get("point") is None:
                    raise ValueError(f"External suite {bname!r} seed {sk!r} missing delta_native_acc_pp.")
                b_vals.append(float(nb["base"]))
                f_vals.append(float(nb["ft"]))
                d_vals.append(float(nb["point"]))
            b_ms, f_ms, d_ms = _mean_std(b_vals), _mean_std(f_vals), _mean_std(d_vals)
            assert b_ms is not None and f_ms is not None and d_ms is not None
            is_official = bool(b_meta.get("is_official_pinned_eval")) and bool(f_meta.get("is_official_pinned_eval"))
            expected_count_ok = len(count_ok_flags) == len(s_keys) and all(count_ok_flags)
            bench_results[bname] = {
                "kind": kind,
                "sealed": bool(spec["sealed"]),
                "expected_n_items": expected_n,
                "expected_n_items_match": expected_count_ok,
                "is_official_pinned_eval": is_official,
                "base_data_source": b_meta.get("data_source"),
                "final_data_source": f_meta.get("data_source"),
                "seeds": s_keys,
                "primary_metric": "native_acc_pct",
                "base_mean_std": b_ms,
                "final_mean_std": f_ms,
                "delta_mean_std_pp": d_ms,
                "all_seeds_non_negative_delta": len(d_vals) == len(s_keys) and all(x >= -1e-9 for x in d_vals),
                "per_seed": per_seed_ext,
            }
            submission_points.append(
                {
                    "label": f"{bname} (native_acc_pct, {len(s_keys)} seeds)",
                    "baseline": b_ms["mean"],
                    "value": f_ms["mean"],
                }
            )

        elif kind == "general_check":
            b_by_seed, b_meta = _load_per_seed_records(b_path)
            f_by_seed, f_meta = _load_per_seed_records(f_path)
            if set(b_by_seed) != set(f_by_seed):
                raise ValueError(
                    f"Seed mismatch on general_check: base={sorted(b_by_seed)}, final={sorted(f_by_seed)}"
                )
            s_keys = _sort_seed_keys(b_by_seed.keys())
            per_seed_gc: dict[str, Any] = {}
            b_vals, f_vals, d_vals = [], [], []
            ft_totals: list[int] = []
            base_totals: list[int] = []
            size_150_ok_flags: list[bool] = []
            for sk in s_keys:
                brecs, frecs = b_by_seed[sk], f_by_seed[sk]
                delta_z = gc_mod.compute_general_check_deltas(
                    {"records": brecs},
                    {"records": frecs},
                    axes=gc_mod.GENERAL_AXES,
                    zero_drop=True,
                )
                matched = delta_z.get("matched_counts_by_axis") or {}
                n_ok = (
                    len(brecs) == CLAUSE2_GEN_EXPECTED_ITEMS
                    and len(frecs) == CLAUSE2_GEN_EXPECTED_ITEMS
                    and len(matched) == len(gc_mod.GENERAL_AXES)
                    and all(int(matched.get(ax, 0)) == CLAUSE2_GEN_EXPECTED_PER_AXIS for ax in gc_mod.GENERAL_AXES)
                )
                ft_tot = sum(int(delta_z["per_axis"][ax]["ft_correct"]) for ax in gc_mod.GENERAL_AXES)
                b_tot = sum(int(delta_z["per_axis"][ax]["base_correct"]) for ax in gc_mod.GENERAL_AXES)
                delta_z["n_items"] = len(frecs)
                delta_z["base_total_correct"] = b_tot
                delta_z["ft_total_correct"] = ft_tot
                delta_z["passes_n_150_30_per_axis"] = n_ok
                delta_z["passes_ft_ge_148"] = ft_tot >= CLAUSE2_GEN_MIN_TOTAL_CORRECT
                delta_z["passes_pilot_tolerance"] = (
                    delta_z["mean_drop_pp"] <= gc_mod.MAX_MEAN_DROP_PP
                    and delta_z["max_axis_drop_pp"] <= gc_mod.MAX_AXIS_DROP_PP
                )
                per_seed_gc[sk] = delta_z
                b_vals.append(float(delta_z["mean_base_pct"]))
                f_vals.append(float(delta_z["mean_ft_pct"]))
                d_vals.append(float(delta_z["mean_delta_pp"]))
                ft_totals.append(ft_tot)
                base_totals.append(b_tot)
                size_150_ok_flags.append(n_ok)
            b_ms, f_ms, d_ms = _mean_std(b_vals), _mean_std(f_vals), _mean_std(d_vals)
            assert b_ms is not None and f_ms is not None and d_ms is not None
            b_fix = b_man.get("fixtures_and_overrides") or {}
            f_fix = f_man.get("fixtures_and_overrides") or {}
            official_real_vqa = not (
                bool(b_fix.get("allow_offline_unit_test_vqa"))
                or bool(f_fix.get("allow_offline_unit_test_vqa"))
                or bool(b_meta.get("allow_offline_unit_test_vqa"))
                or bool(f_meta.get("allow_offline_unit_test_vqa"))
            )
            gc_checks = {
                "n_items_eq_150_and_30_per_axis": len(size_150_ok_flags) == len(s_keys) and all(size_150_ok_flags),
                "ft_total_correct_ge_148_all_seeds": (
                    len(ft_totals) == len(s_keys) and all(t >= CLAUSE2_GEN_MIN_TOTAL_CORRECT for t in ft_totals)
                ),
                "all_seeds_pass_zero_drop": all(bool(per_seed_gc[sk]["passes_zero_drop"]) for sk in s_keys),
                "official_real_vqa_ocr": official_real_vqa,
            }
            all_pilot = all(bool(per_seed_gc[sk]["passes_pilot_tolerance"]) for sk in s_keys)
            bench_results[bname] = {
                "kind": kind,
                "sealed": False,
                "expected_n_items": CLAUSE2_GEN_EXPECTED_ITEMS,
                "expected_n_items_match": gc_checks["n_items_eq_150_and_30_per_axis"],
                "seeds": s_keys,
                "primary_metric": "mean_accuracy_pct",
                "base_mean_std": b_ms,
                "final_mean_std": f_ms,
                "delta_mean_std_pp": d_ms,
                "min_base_total_correct": min(base_totals),
                "min_ft_total_correct": min(ft_totals),
                "all_seeds_pass_zero_drop": gc_checks["all_seeds_pass_zero_drop"],
                "all_seeds_pass_pilot_tolerance": all_pilot,
                "worst_axis_drop_pp": max(float(per_seed_gc[sk]["max_axis_drop_pp"]) for sk in s_keys),
                "checks": gc_checks,
                "failed_checks": [k for k, ok in gc_checks.items() if not ok],
                "passed": all(gc_checks.values()),
                "per_seed": per_seed_gc,
            }
            submission_points.append(
                {
                    "label": f"general_check (5-axis mean_accuracy_pct, {len(s_keys)} seeds)",
                    "baseline": b_ms["mean"],
                    "value": f_ms["mean"],
                }
            )

        elif kind == "freeform":
            b_by_seed, _ = _load_per_seed_records(b_path)
            f_by_seed, f_meta = _load_per_seed_records(f_path)
            if set(b_by_seed) != set(f_by_seed):
                raise ValueError(f"Seed mismatch on freeform: base={sorted(b_by_seed)}, final={sorted(f_by_seed)}")
            s_keys = _sort_seed_keys(b_by_seed.keys())

            validated_cons = _validate_blinded_seed_map(
                blinded_consensus_by_seed, s_keys, label="blinded_consensus_by_seed"
            )
            validated_shuf_cons = _validate_blinded_seed_map(
                blinded_shuffled_by_seed, s_keys, label="blinded_shuffled_by_seed"
            )
            if validated_shuf_cons and not validated_cons:
                raise ValueError("Blinded shuffled control requires blinded main consensus")
            if any(main.samefile(shuf) for main in validated_cons.values() for shuf in validated_shuf_cons.values()):
                raise ValueError("Main and shuffled consensus require distinct files")
            resolved_panel_path = _resolve_freeform_panel_path(freeform_panel_jsonl, b_man, f_man, f_meta)
            panel_rows = (
                ff_mod.load_freeform_panel_jsonl(resolved_panel_path, check_images_exist=False)
                if resolved_panel_path is not None
                else None
            )

            shuf_by_seed: dict[str, list[dict[str, Any]]] | None = None
            if "freeform_shuffled" in f_outs:
                shuf_by_seed, _ = _load_per_seed_records(final_dir / f_outs["freeform_shuffled"])

            per_seed_auto: dict[str, Any] = {}
            per_seed_blinded: dict[str, Any] = {}
            count_ok_flags = []
            auto_b, auto_f, auto_d, auto_fp, auto_vs, auto_fvs = [], [], [], [], [], []
            bld_b, bld_f, bld_d, bld_fp, bld_vs, bld_fvs = [], [], [], [], [], []

            for sk in s_keys:
                s_int = int(sk) if sk.isdigit() else 42
                brecs = b_by_seed[sk]
                frecs = f_by_seed[sk]
                srecs = shuf_by_seed.get(sk) if shuf_by_seed is not None else None
                if expected_n is not None:
                    count_ok_flags.append(len(brecs) == int(expected_n) and len(frecs) == int(expected_n))

                gate_auto = _evaluate_freeform_pair_from_records(
                    ff_mod,
                    brecs,
                    frecs,
                    srecs,
                    panel_rows=panel_rows,
                    bootstrap_samples=bootstrap_samples,
                    bootstrap_seed=s_int,
                )
                per_seed_auto[sk] = gate_auto
                gb, gf, gd, gfp, gvs, gfvs = _extract_freeform_gate_deltas(gate_auto)
                if gb is not None and gf is not None and gd is not None:
                    auto_b.append(gb)
                    auto_f.append(gf)
                    auto_d.append(gd)
                if gfp is not None:
                    auto_fp.append(gfp)
                if gvs is not None:
                    auto_vs.append(gvs)
                if gfvs is not None:
                    auto_fvs.append(gfvs)

                if validated_cons:
                    cons = ff_mod.load_blinded_consensus(
                        validated_cons[sk], arm_scope="main", expected_seed=s_int
                    )
                    c_base = _backfill_freeform_consensus_records(
                        list(cons["base_consensus_records"]), brecs, panel_rows=panel_rows
                    )
                    c_ft = _backfill_freeform_consensus_records(
                        list(cons["ft_consensus_records"]), frecs, panel_rows=panel_rows
                    )
                    c_shuf = (
                        _backfill_freeform_consensus_records(
                            _load_blinded_shuffled_records(validated_shuf_cons[sk], main=cons, expected_seed=s_int),
                            srecs if srecs is not None else frecs,
                            panel_rows=panel_rows,
                        )
                        if validated_shuf_cons
                        else srecs
                    )
                    gate_bld = _evaluate_freeform_pair_from_records(
                        ff_mod,
                        c_base,
                        c_ft,
                        c_shuf,
                        panel_rows=panel_rows,
                        bootstrap_samples=bootstrap_samples,
                        bootstrap_seed=s_int,
                    )
                    per_seed_blinded[sk] = gate_bld
                    bb, bf, bd, bfp, bvs, bfvs = _extract_freeform_gate_deltas(gate_bld)
                    if bb is not None and bf is not None and bd is not None:
                        bld_b.append(bb)
                        bld_f.append(bf)
                        bld_d.append(bd)
                    if bfp is not None:
                        bld_fp.append(bfp)
                    if bvs is not None:
                        bld_vs.append(bvs)
                    if bfvs is not None:
                        bld_fvs.append(bfvs)

            uses_blinded_all = bool(validated_cons) and len(per_seed_blinded) == len(s_keys)
            shuffled_uses_blinded = bool(validated_shuf_cons) and len(validated_shuf_cons) == len(s_keys)
            if uses_blinded_all and shuffled_uses_blinded:
                scorer_parity = "matched_blinded"
            elif uses_blinded_all:
                scorer_parity = "mixed_blinded_vs_auto_shuffled"
            else:
                scorer_parity = "matched_automated"

            auto_pass = len(per_seed_auto) == len(s_keys) and all(
                bool(g.get("passed", g.get("verdict") == "PASS")) for g in per_seed_auto.values()
            )
            blinded_pass = scorer_parity == "matched_blinded" and all(
                bool(g.get("passed", g.get("verdict") == "PASS")) for g in per_seed_blinded.values()
            )
            expected_count_ok = len(count_ok_flags) == len(s_keys) and all(count_ok_flags)
            active_gates = per_seed_blinded if uses_blinded_all else per_seed_auto
            used_canonical = all(bool(g.get("used_canonical_panel_gate")) for g in active_gates.values())

            b_ms = _mean_std(bld_b if uses_blinded_all else auto_b)
            f_ms = _mean_std(bld_f if uses_blinded_all else auto_f)
            d_ms = _mean_std(bld_d if uses_blinded_all else auto_d)
            if len(bld_d if uses_blinded_all else auto_d) != len(s_keys):
                raise ValueError(f"Incomplete per-seed freeform scene_macro deltas for seeds {s_keys!r}")

            ff_checks = {
                "has_shuffled_control": shuf_by_seed is not None or shuffled_uses_blinded,
                "used_canonical_panel_gate": used_canonical,
                "expected_n_items_match": expected_count_ok,
                "uses_blinded_consensus_all_seeds": uses_blinded_all,
                "blinded_all_seeds_pass": blinded_pass,
            }
            bench_results[bname] = {
                "kind": kind,
                "sealed": True,
                "expected_n_items": expected_n,
                "expected_n_items_match": expected_count_ok,
                "resolved_panel_jsonl": str(resolved_panel_path) if resolved_panel_path is not None else None,
                "used_canonical_panel_gate": used_canonical,
                "seeds": s_keys,
                "primary_metric": "scene_macro_acc_pct",
                "uses_blinded_consensus": uses_blinded_all,
                "shuffled_uses_blinded_consensus": shuffled_uses_blinded,
                "scorer_parity": scorer_parity,
                "has_shuffled_control": shuf_by_seed is not None or shuffled_uses_blinded,
                "base_mean_std": b_ms,
                "final_mean_std": f_ms,
                "delta_mean_std_pp": d_ms,
                "flip_pair_delta_mean_std_pp": _mean_std(bld_fp if uses_blinded_all else auto_fp),
                "vs_shuffled_delta_mean_std_pp": _mean_std(bld_vs if uses_blinded_all else auto_vs),
                "flip_vs_shuffled_delta_mean_std_pp": _mean_std(bld_fvs if uses_blinded_all else auto_fvs),
                "automated_pass": auto_pass,
                "blinded_pass": blinded_pass,
                "all_seeds_pass_clause3": all(ff_checks.values()),
                "checks": ff_checks,
                "failed_checks": [k for k, ok in ff_checks.items() if not ok],
                "passed": all(ff_checks.values()),
                "per_seed": active_gates,
                "per_seed_automated": per_seed_auto,
                "per_seed_blinded": per_seed_blinded if uses_blinded_all else None,
            }
            if b_ms and f_ms:
                submission_points.append(
                    {
                        "label": f"freeform (scene_macro_acc_pct, {len(s_keys)} seeds)",
                        "baseline": b_ms["mean"],
                        "value": f_ms["mean"],
                    }
                )

    # -----------------------------------------------------------------------
    # Fail-Closed Clause 1 / 2 / 3 / 5 Verdicts + Top-Level `overall_pass`
    # -----------------------------------------------------------------------
    tless_res = bench_results.get("tless")
    ycbv_res = bench_results.get("ycbv")
    cfs_res = bench_results.get("cf_synth")
    c1_core_present = all(x is not None for x in (tless_res, ycbv_res, cfs_res))
    c1_checks = {
        "all_core_present": c1_core_present,
        "tless_pass": bool(tless_res and tless_res.get("passed")),
        "ycbv_pass": bool(ycbv_res and ycbv_res.get("passed")),
        "cf_synth_pass": bool(cfs_res and cfs_res.get("passed")),
    }
    clause_1 = {
        "benchmarks_present": [b for b in ("tless", "ycbv", "cf_synth") if b in bench_results],
        "all_core_present": c1_core_present,
        "tless_checks": (tless_res or {}).get("checks"),
        "ycbv_checks": (ycbv_res or {}).get("checks"),
        "cf_synth_checks": (cfs_res or {}).get("checks"),
        "checks": c1_checks,
        "failed_checks": [k for k, ok in c1_checks.items() if not ok],
        "passed": all(c1_checks.values()),
    }

    gc_res = bench_results.get("general_check")
    clause_2_general = {
        "present": gc_res is not None,
        "all_seeds_pass_zero_drop": bool(gc_res and gc_res.get("all_seeds_pass_zero_drop")),
        "min_ft_total_correct": (gc_res or {}).get("min_ft_total_correct"),
        "worst_axis_drop_pp": (gc_res or {}).get("worst_axis_drop_pp"),
        "checks": (gc_res or {}).get("checks") or {"present": False},
        "failed_checks": (gc_res or {}).get("failed_checks") if gc_res is not None else ["present"],
        "passed": bool(gc_res and gc_res.get("passed")),
    }

    erqa_res = bench_results.get("erqa")
    home_res = bench_results.get("robospatial_home")
    erqa_d = ((erqa_res or {}).get("delta_mean_std_pp") or {}).get("mean")
    home_d = ((home_res or {}).get("delta_mean_std_pp") or {}).get("mean")
    c2_ext_checks = {
        "all_present": erqa_res is not None and home_res is not None,
        "erqa_mean_ge_0": erqa_d is not None and float(erqa_d) >= CLAUSE2_EXT_MIN_EACH_PP - 1e-9,
        "robospatial_home_mean_ge_0": home_d is not None and float(home_d) >= CLAUSE2_EXT_MIN_EACH_PP - 1e-9,
        "max_mean_ge_2_pp": (
            erqa_d is not None
            and home_d is not None
            and max(float(erqa_d), float(home_d)) >= CLAUSE2_EXT_MIN_MAX_PP - 1e-9
        ),
        "all_seeds_non_negative": (
            bool(erqa_res and erqa_res.get("all_seeds_non_negative_delta"))
            and bool(home_res and home_res.get("all_seeds_non_negative_delta"))
        ),
        "is_official_pinned_eval": (
            bool(erqa_res and erqa_res.get("is_official_pinned_eval"))
            and bool(home_res and home_res.get("is_official_pinned_eval"))
        ),
        "expected_n_items_match": (
            bool(erqa_res and erqa_res.get("expected_n_items_match"))
            and bool(home_res and home_res.get("expected_n_items_match"))
        ),
    }
    clause_2_external = {
        "benchmarks_present": [b for b in ("erqa", "robospatial_home") if b in bench_results],
        "all_present": c2_ext_checks["all_present"],
        "erqa_delta_pp": (erqa_res or {}).get("delta_mean_std_pp"),
        "robospatial_home_delta_pp": (home_res or {}).get("delta_mean_std_pp"),
        "checks": c2_ext_checks,
        "failed_checks": [k for k, ok in c2_ext_checks.items() if not ok],
        "passed": all(c2_ext_checks.values()),
    }

    ff_res = bench_results.get("freeform")
    clause_3_freeform = {
        "present": ff_res is not None,
        "uses_blinded_consensus": bool(ff_res and ff_res.get("uses_blinded_consensus")),
        "shuffled_uses_blinded_consensus": bool(ff_res and ff_res.get("shuffled_uses_blinded_consensus")),
        "scorer_parity": (ff_res or {}).get("scorer_parity"),
        "has_shuffled_control": bool(ff_res and ff_res.get("has_shuffled_control")),
        "used_canonical_panel_gate": bool(ff_res and ff_res.get("used_canonical_panel_gate")),
        "automated_pass": bool(ff_res and ff_res.get("automated_pass")),
        "blinded_pass": bool(ff_res and ff_res.get("blinded_pass")),
        "checks": (ff_res or {}).get("checks") or {"present": False},
        "failed_checks": (ff_res or {}).get("failed_checks") if ff_res is not None else ["present"],
        "passed": bool(ff_res and ff_res.get("passed")),
    }

    b_rep = b_man.get("reproducibility") or {}
    f_rep = f_man.get("reproducibility") or {}
    b_fix = b_man.get("fixtures_and_overrides") or {}
    f_fix = f_man.get("fixtures_and_overrides") or {}
    b_proto = b_man.get("protocol") or {}
    b_seeds = list(b_proto.get("seeds") or [])
    do_sample_flag = bool(b_proto.get("do_sample"))
    no_test_fixtures = not any(
        bool(x)
        for x in (
            b_fix.get("use_synthetic_external_fixtures"),
            f_fix.get("use_synthetic_external_fixtures"),
            b_fix.get("allow_offline_unit_test_vqa"),
            f_fix.get("allow_offline_unit_test_vqa"),
        )
    )
    anon_ok = (
        not bool(b_rep.get("used_hf_token"))
        and not bool(f_rep.get("used_hf_token"))
        and bool(b_rep.get("implicit_token_disabled"))
        and bool(f_rep.get("implicit_token_disabled"))
    )
    single_load_ok = int(b_rep.get("model_load_count", 99)) <= 1 and int(f_rep.get("model_load_count", 99)) <= 1
    unpinned_revisions = _check_arm_revisions_pinned(b_man, "base") + _check_arm_revisions_pinned(f_man, "final")
    local_artifacts_used = _collect_local_artifacts_used(b_man, "base") + _collect_local_artifacts_used(f_man, "final")
    revisions_pinned = len(unpinned_revisions) == 0
    checksums_ok = (
        bool(b_rep.get("checksums_verified"))
        and bool(f_rep.get("checksums_verified"))
        and bool(b_rep.get("local_checksums_applicable", True))
        and bool(f_rep.get("local_checksums_applicable", True))
    )
    c5_checks = {
        "all_7_core_benchmarks_present": all(b in bench_results for b in CORE_SEVEN_BENCHMARKS),
        "repeats_ge_3": len(b_seeds) >= 3,
        "protocol_parity_ok": len(protocol_diffs) == 0,
        "input_sha256_parity_ok": len(input_hash_diffs) == 0,
        "single_load_per_arm": single_load_ok,
        "anonymous_zero_credentials": anon_ok,
        "revisions_pinned": revisions_pinned,
        "checksums_verified": checksums_ok,
        "no_test_fixtures_used": no_test_fixtures,
        "report_to_none": b_rep.get("report_to") == "none" and f_rep.get("report_to") == "none",
    }
    clause_5 = {
        **c5_checks,
        "n_seeds": len(b_seeds),
        "do_sample": do_sample_flag,
        "decoding_mode": _decoding_mode_label(do_sample_flag),
        "model_revisions_pinned": revisions_pinned,
        "unpinned_revisions": unpinned_revisions,
        "local_artifacts_used": local_artifacts_used,
        "base_model_revision": b_man.get("model_revision"),
        "final_model_revision": f_man.get("model_revision"),
        "base_adapter_revision": b_man.get("adapter_revision"),
        "final_adapter_revision": f_man.get("adapter_revision"),
        "base_adapter_lambda": b_man.get("adapter_lambda"),
        "final_adapter_lambda": f_man.get("adapter_lambda"),
        "base_eval_repo_revision": b_rep.get("eval_repo_revision"),
        "final_eval_repo_revision": f_rep.get("eval_repo_revision"),
        "ambient_token_stripped_base": bool(b_rep.get("ambient_token_stripped")),
        "ambient_token_stripped_final": bool(f_rep.get("ambient_token_stripped")),
        "protocol_diffs": protocol_diffs,
        "input_sha256_diffs": input_hash_diffs,
        "checks": c5_checks,
        "failed_checks": [k for k, ok in c5_checks.items() if not ok],
        "passed": all(c5_checks.values()),
    }

    clause_verdicts = {
        "clause_1_spatial_and_cf": clause_1,
        "clause_2_general_zero_drop": clause_2_general,
        "clause_2_external_companion": clause_2_external,
        "clause_3_freeform_panel": clause_3_freeform,
        "clause_5_reproducibility": clause_5,
    }
    failed_clauses = [cname for cname, cobj in clause_verdicts.items() if not bool(cobj.get("passed"))]
    overall_pass = len(failed_clauses) == 0

    report: dict[str, Any] = {
        "schema_version": "v5-step-d-paired-verdict",
        "overall_pass": overall_pass,
        "verdict": "PASS" if overall_pass else "FAIL",
        "failed_clauses": failed_clauses,
        "base_dir": str(base_dir),
        "final_dir": str(final_dir),
        "benchmarks_skipped_empty_optional": skipped_empty_optional,
        "base_model": b_man.get("model"),
        "base_model_revision": b_man.get("model_revision"),
        "base_adapter": b_man.get("adapter"),
        "base_adapter_revision": b_man.get("adapter_revision"),
        "base_adapter_lambda": b_man.get("adapter_lambda"),
        "final_model": f_man.get("model"),
        "final_model_revision": f_man.get("model_revision"),
        "final_adapter": f_man.get("adapter"),
        "final_adapter_revision": f_man.get("adapter_revision"),
        "final_adapter_lambda": f_man.get("adapter_lambda"),
        "decoding_mode": _decoding_mode_label(do_sample_flag),
        "protocol": f_man.get("protocol"),
        "protocol_diffs": protocol_diffs,
        "input_sha256_diffs": input_hash_diffs,
        "benchmarks_compared": shared_benches,
        "benchmarks": bench_results,
        "clause_verdicts": clause_verdicts,
        "submission_yaml_points": submission_points,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def format_verdict_table(report: dict[str, Any]) -> str:
    """Format a compact, sealed-safe ASCII summary printing EVERY clause (1, 2, 3, 5) and `overall_pass`."""
    lines = [
        "=== Gemma-TRACE v5 Step-D Paired Verdict (Sealed-Safe Summary) ===",
        (
            f"Base : {report.get('base_model')} (rev={report.get('base_model_revision')}, "
            f"adapter={report.get('base_adapter')}, lambda={report.get('base_adapter_lambda')})"
        ),
        (
            f"Final: {report.get('final_model')} (rev={report.get('final_model_revision')}, "
            f"adapter={report.get('final_adapter')}, lambda={report.get('final_adapter_lambda')})"
        ),
        f"Mode : {report.get('decoding_mode')}",
        f"{'Benchmark':<18} {'Metric':<30} {'Base (mean±std)':>17} {'Final (mean±std)':>17} {'Delta pp':>14} {'Seeds':>5}",
        "-" * 106,
    ]
    for bname, res in (report.get("benchmarks") or {}).items():
        bm = res.get("base_mean_std")
        fm = res.get("final_mean_std")
        dm = res.get("delta_mean_std_pp")
        b_str = f"{bm['mean']:.2f}±{bm['std']:.2f}" if bm else "N/A"
        f_str = f"{fm['mean']:.2f}±{fm['std']:.2f}" if fm else "N/A"
        d_str = f"{dm['mean']:+.2f}±{dm['std']:.2f}" if dm else "N/A"
        lines.append(
            f"{bname:<18} {str(res.get('primary_metric', '')):<30} "
            f"{b_str:>17} {f_str:>17} {d_str:>14} {len(res.get('seeds') or []):>5}"
        )
    cv = report.get("clause_verdicts") or {}
    c1 = cv.get("clause_1_spatial_and_cf") or {}
    c2g = cv.get("clause_2_general_zero_drop") or {}
    c2e = cv.get("clause_2_external_companion") or {}
    c3 = cv.get("clause_3_freeform_panel") or {}
    c5 = cv.get("clause_5_reproducibility") or {}
    lines.append("-" * 106)
    lines.append(f"Clause-1 Spatial/CF : pass={c1.get('passed')} failed={c1.get('failed_checks')}")
    lines.append(
        f"Clause-2 General    : pass={c2g.get('passed')} zero_drop={c2g.get('all_seeds_pass_zero_drop')} "
        f"min_total={c2g.get('min_ft_total_correct')}/150 worst_drop={c2g.get('worst_axis_drop_pp')} pp"
    )
    lines.append(
        f"Clause-2 External   : pass={c2e.get('passed')} erqa={c2e.get('erqa_delta_pp')} "
        f"home={c2e.get('robospatial_home_delta_pp')} failed={c2e.get('failed_checks')}"
    )
    lines.append(
        f"Clause-3 Free-Form  : pass={c3.get('passed')} blinded_pass={c3.get('blinded_pass')} "
        f"auto_pass={c3.get('automated_pass')} blinded={c3.get('uses_blinded_consensus')} "
        f"scorer={c3.get('scorer_parity')}"
    )
    lines.append(
        f"Clause-5 Repro      : pass={c5.get('passed')} 7/7={c5.get('all_7_core_benchmarks_present')} "
        f"seeds={c5.get('n_seeds')} anon={c5.get('anonymous_zero_credentials')} "
        f"sha_ok={c5.get('checksums_verified')} rev_pin={c5.get('revisions_pinned', c5.get('model_revisions_pinned'))}"
    )
    lines.append(
        f"OVERALL_PASS        : {report.get('verdict')} (overall_pass={report.get('overall_pass')}, "
        f"failed_clauses={report.get('failed_clauses')})"
    )
    return "\n".join(lines) + "\n"


def _parse_blinded_seed_map(
    specs: list[str] | None,
    single_json: Path | None,
    seeds: list[str],
    *,
    flag_name: str,
) -> dict[str, Path]:
    out: dict[str, Path] = {}
    if single_json is not None:
        if len(seeds) > 1:
            raise ValueError(
                f"Refusing single --blinded-consensus-json across {len(seeds)} seeds ({seeds!r}); "
                f"pass distinct {flag_name} SEED=PATH entries for every seed."
            )
        out[seeds[0]] = single_json
    for item in specs or []:
        if "=" not in item:
            raise ValueError(f"Expected SEED=PATH for {flag_name}, got {item!r}")
        sk, raw_p = item.split("=", 1)
        sk_s = sk.strip()
        if sk_s in out:
            raise ValueError(f"Duplicate seed {sk_s!r} in {flag_name}")
        out[sk_s] = Path(raw_p.strip())
    if out:
        return _validate_blinded_seed_map(out, seeds, label=flag_name)
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Step-D historical verdicts and privacy-filtered public reproduction."
    )
    parser.add_argument(
        "--protocol",
        choices=[public_repro.HISTORICAL, public_repro.PROTOCOL],
        default=public_repro.HISTORICAL,
        help="Historical checks are the default. Public signoff verifies live anonymous access, including in compare.",
    )
    parser.add_argument(
        "--measurement-only",
        action="store_true",
        help="Run the public subset with owner-staged artifacts. No anonymous signoff. --allow-hf-token implies this.",
    )
    parser.add_argument(
        "--mode",
        choices=["eval", "both", "compare"],
        default=None,
        help="Execution mode: 'eval' (1 arm), 'both' (Base + Final + verdict), or 'compare' (offline dirs).",
    )
    parser.add_argument("--arm-label", default="model", help="Label recorded in run_manifest.json for --mode eval.")
    parser.add_argument("--model", default=None, help="Model HF ID or local path (for --mode eval).")
    parser.add_argument(
        "--model-revision",
        default=None,
        help=f"Pinned HF commit SHA for --model (auto-pins {DEFAULT_BASE_MODEL_REVISION[:8]} for default base).",
    )
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter HF ID or local path (--mode eval).")
    parser.add_argument("--adapter-revision", default=None, help="Optional pinned HF commit SHA for --adapter.")
    parser.add_argument(
        "--adapter-lambda",
        type=float,
        default=None,
        help="Optional WiSE-FT linear LoRA scale in (0.0, 1.0] (scales lora_B only; requires --adapter).",
    )
    parser.add_argument("--processor", default=None, help="Optional explicit processor path.")
    parser.add_argument(
        "--processor-revision",
        default=None,
        help="Optional pinned HF commit SHA for --processor (defaults to model revision when same repo).",
    )
    parser.add_argument("--base-model", default=None, help="Base model ID/path (for --mode both).")
    parser.add_argument(
        "--base-revision",
        default=None,
        help=f"Pinned HF revision for --base-model (defaults to {DEFAULT_BASE_MODEL_REVISION} for Gemma-4 26B).",
    )
    parser.add_argument("--base-adapter", default=None, help="Optional base adapter (for --mode both).")
    parser.add_argument("--base-adapter-revision", default=None, help="Optional pinned revision for --base-adapter.")
    parser.add_argument(
        "--base-adapter-lambda",
        type=float,
        default=None,
        help="Optional WiSE-FT linear LoRA scale in (0.0, 1.0] for --base-adapter (scales lora_B only).",
    )
    parser.add_argument("--base-processor", default=None, help="Optional base processor path (for --mode both).")
    parser.add_argument(
        "--base-processor-revision",
        default=None,
        help="Optional pinned HF revision for --base-processor.",
    )
    parser.add_argument("--final-model", default=None, help="Final model ID/path (for --mode both).")
    parser.add_argument("--final-revision", default=None, help="Pinned HF revision for --final-model.")
    parser.add_argument("--final-adapter", default=None, help="Optional Final PEFT adapter (for --mode both).")
    parser.add_argument("--final-adapter-revision", default=None, help="Pinned HF revision for --final-adapter.")
    parser.add_argument(
        "--final-adapter-lambda",
        type=float,
        default=None,
        help="Optional WiSE-FT linear LoRA scale in (0.0, 1.0] for --final-adapter (scales lora_B only).",
    )
    parser.add_argument("--final-processor", default=None, help="Optional Final processor path (for --mode both).")
    parser.add_argument(
        "--final-processor-revision",
        default=None,
        help="Optional pinned HF revision for --final-processor.",
    )

    parser.add_argument(
        "--benchmarks",
        default="all",
        help="Benchmarks to run: 'all', 'core', or comma-separated subset of " + ",".join(ALL_BENCHMARKS),
    )
    parser.add_argument(
        "--skip-shuffled-control", action="store_true", help="Skip freeform_shuffled in --benchmarks all."
    )
    parser.add_argument("--seeds", default=DEFAULT_SEEDS, help="Comma-separated seeds (default: '42,43,44').")
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable Gemma 4 default sampling (temperature=1.0, top_p=0.95, top_k=64); default is greedy replay.",
    )
    parser.add_argument(
        "--expected-soft-tokens",
        type=int,
        default=None,
        help="Vision token budget check (default: auto from prompt profile: 560 for P0/P1, 1120 for P1_think).",
    )
    parser.add_argument(
        "--override-soft-tokens",
        action="store_true",
        help="Update processor soft-token attributes in-memory to --expected-soft-tokens before verification.",
    )
    parser.add_argument("--prompt-profile", choices=["P0", "P1", "P1_think"], default="P1")
    parser.add_argument("--prompt-mode", choices=["standard", "train_aligned"], default="standard")
    parser.add_argument(
        "--also-run-p0",
        action="store_true",
        help="Also run P0 profile inside the same model load on eval_trace benchmarks (for Base frontier).",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--external-max-new-tokens", type=int, default=8)
    parser.add_argument("--external-token-envelope", type=int, default=12288)
    parser.add_argument("--external-cache-dir", default=None)
    parser.add_argument("--general-max-new-tokens", type=int, default=96)
    parser.add_argument("--general-max-items-per-axis", type=int, default=None)
    parser.add_argument("--freeform-max-new-tokens", type=int, default=96)

    # Data sources & integrity verification
    parser.add_argument(
        "--data-dir", type=Path, default=None, help="Directory holding eval tarballs or extracted folders."
    )
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional staging dir for downloads/extractions.")
    parser.add_argument("--eval-repo", default=None, help="Public HF dataset repo ID holding the eval tarballs.")
    parser.add_argument("--eval-repo-revision", default=None, help="Pinned HF dataset commit SHA.")
    parser.add_argument("--checksums-file", type=Path, default=None, help="sha256sum text or JSON checksums file.")
    parser.add_argument("--require-checksums", action="store_true", help="Fail closed unless every input is verified.")
    parser.add_argument(
        "--allow-hf-token",
        action="store_true",
        help="Internal pre-release ONLY: allow cached HF token for private repos (default: strict anonymous).",
    )

    # Explicit per-benchmark JSONL overrides & offline unit-test hooks
    parser.add_argument("--tless-jsonl", type=Path, default=None)
    parser.add_argument("--ycbv-jsonl", type=Path, default=None)
    parser.add_argument("--ycbv-closed-loop-jsonl", type=Path, default=None)
    parser.add_argument("--cf-synth-jsonl", type=Path, default=None)
    parser.add_argument("--erqa-fixture-jsonl", type=Path, default=None)
    parser.add_argument("--home-fixture-jsonl", type=Path, default=None)
    parser.add_argument("--vqa-ocr-jsonl", type=Path, default=None)
    parser.add_argument("--freeform-jsonl", type=Path, default=None)
    parser.add_argument("--synthetic-external-fixtures", action="store_true")
    parser.add_argument("--allow-offline-unit-test-vqa", action="store_true")

    # Offline paired comparison mode
    parser.add_argument("--compare-base-dir", type=Path, default=None)
    parser.add_argument("--compare-final-dir", type=Path, default=None)
    parser.add_argument("--allow-protocol-mismatch", action="store_true")
    parser.add_argument(
        "--blinded-consensus-json",
        type=Path,
        default=None,
        help="Single-seed ONLY blinded consensus JSON (rejected when len(seeds) > 1).",
    )
    parser.add_argument(
        "--blinded-consensus-seed",
        action="append",
        default=None,
        help="Repeatable SEED=PATH map for distinct per-seed blinded consensus JSONs (required for 100%% of seeds).",
    )
    parser.add_argument(
        "--blinded-shuffled-seed",
        action="append",
        default=None,
        help="Repeatable SEED=PATH map to dedicated shuffled_consensus_records JSON files for a blinded pass.",
    )

    parser.add_argument("--report_to", "--report-to", dest="report_to", default="none", choices=["none"])
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def _execute(
    args: argparse.Namespace, mode: str, audit: public_repro.PublicAudit | None = None
) -> dict[str, Any] | None:
    if mode == "compare":
        if args.compare_base_dir is None or args.compare_final_dir is None:
            raise ValueError("Compare mode requires both --compare-base-dir and --compare-final-dir.")
        b_man = json.loads((args.compare_base_dir / "run_manifest.json").read_text(encoding="utf-8"))
        if audit:
            f_man = json.loads((args.compare_final_dir / "run_manifest.json").read_text(encoding="utf-8"))
            public_repro.require(not any(_check_protocol_parity(b_man, f_man)), "paired_protocol_mismatch")
            audit.record_arm("base", args.compare_base_dir, b_man, write=False)
            audit.record_arm("final", args.compare_final_dir, f_man, write=False)
            return audit.paired_receipt(
                _import_sibling("eval_trace").compute_paired_comparison, args.bootstrap_samples
            )
        seed_strs = [str(s) for s in ((b_man.get("protocol") or {}).get("seeds") or parse_seeds(args.seeds))]
        cons_map = _parse_blinded_seed_map(
            args.blinded_consensus_seed, args.blinded_consensus_json, seed_strs, flag_name="--blinded-consensus-seed"
        )
        shuf_cons_map = _parse_blinded_seed_map(
            args.blinded_shuffled_seed, None, seed_strs, flag_name="--blinded-shuffled-seed"
        )
        out_json = args.output_json or (
            (args.output_dir / "comparison_verdict.json") if args.output_dir is not None else None
        )
        report = compare_step_d_dirs(
            args.compare_base_dir,
            args.compare_final_dir,
            output_json=out_json,
            bootstrap_samples=args.bootstrap_samples,
            allow_protocol_mismatch=args.allow_protocol_mismatch,
            freeform_panel_jsonl=args.freeform_jsonl,
            blinded_consensus_by_seed=cons_map if cons_map else None,
            blinded_shuffled_by_seed=shuf_cons_map if shuf_cons_map else None,
        )
        sys.stdout.write(format_verdict_table(report))
        return

    if args.output_dir is None:
        raise ValueError(f"--mode {mode} requires --output-dir.")

    seed_list = parse_seeds(args.seeds)
    explicit_jsonls: dict[str, Path | None] = {
        "tless": args.tless_jsonl,
        "ycbv": args.ycbv_jsonl,
        "ycbv_closed_loop": args.ycbv_closed_loop_jsonl,
        "cf_synth": args.cf_synth_jsonl,
        "erqa": args.erqa_fixture_jsonl,
        "robospatial_home": args.home_fixture_jsonl,
        "general_check": args.vqa_ocr_jsonl,
        "freeform": args.freeform_jsonl,
    }
    if audit:
        public_repro.require(
            args.eval_repo == PUBLIC_EVAL_REPO and args.eval_repo_revision == public_repro.EVAL_REVISION,
            "incorrect_eval_release",
        )
        public_repro.require(seed_list == list(public_repro.SEEDS), "incorrect_seeds")
        if args.benchmarks in ("all", "core"):
            args.benchmarks = ",".join(public_repro.BENCHMARKS)
        public_repro.require(
            sorted(parse_benchmarks(args.benchmarks)) == sorted(public_repro.BENCHMARKS),
            "incomplete_benchmark_coverage",
        )
        public_repro.require(
            not any(explicit_jsonls.values())
            and not args.synthetic_external_fixtures
            and not args.allow_offline_unit_test_vqa,
            "unofficial_benchmark_inputs",
        )
        args.require_checksums = True
        args.checksums_file = args.checksums_file or PUBLIC_EVAL_CHECKSUMS
    common_kwargs: dict[str, Any] = {
        "seeds": seed_list,
        "expected_soft_tokens": args.expected_soft_tokens,
        "override_soft_tokens": args.override_soft_tokens,
        "prompt_profile": args.prompt_profile,
        "prompt_mode": args.prompt_mode,
        "do_sample": args.do_sample,
        "bootstrap_samples": args.bootstrap_samples,
        "max_new_tokens": args.max_new_tokens,
        "external_max_new_tokens": args.external_max_new_tokens,
        "external_token_envelope": args.external_token_envelope,
        "external_cache_dir": args.external_cache_dir,
        "general_max_new_tokens": args.general_max_new_tokens,
        "general_max_items_per_axis": args.general_max_items_per_axis,
        "freeform_max_new_tokens": args.freeform_max_new_tokens,
        "data_dir": args.data_dir,
        "work_dir": args.work_dir or (args.output_dir / "_staging"),
        "eval_repo": args.eval_repo,
        "eval_repo_revision": args.eval_repo_revision,
        "checksums_file": args.checksums_file,
        "require_checksums": args.require_checksums,
        "allow_hf_token": args.allow_hf_token,
        "explicit_jsonls": explicit_jsonls,
        "use_synthetic_external_fixtures": args.synthetic_external_fixtures,
        "allow_offline_unit_test_vqa": args.allow_offline_unit_test_vqa,
    }

    if audit:
        common_kwargs["public_measurement_only"] = audit.measurement_only
    if mode == "eval":
        if not args.model:
            raise ValueError("--mode eval requires --model.")
        adapter_clean = _clean_opt_str(args.adapter)
        validate_adapter_lambda(
            args.adapter_lambda, has_adapter=adapter_clean is not None, flag_name="--adapter-lambda"
        )
        benches = parse_benchmarks(args.benchmarks, include_shuffled=not args.skip_shuffled_control)
        if audit:
            revision = _resolve_model_revision(args.model, args.model_revision)
            processor_revision = _resolve_processor_revision(
                args.processor, args.processor_revision, model_path=args.model, resolved_model_revision=revision
            )
            audit.preflight(
                args.model, revision, adapter_clean, args.adapter_revision, args.processor, processor_revision
            )
            audit.started = True
        manifest = run_single_arm(
            arm_label=args.arm_label,
            model_path=args.model,
            model_revision=args.model_revision,
            adapter_path=adapter_clean,
            adapter_revision=args.adapter_revision,
            adapter_lambda=args.adapter_lambda,
            processor_path=args.processor,
            processor_revision=args.processor_revision,
            output_dir=args.output_dir,
            benchmarks=benches,
            also_run_p0=args.also_run_p0,
            **common_kwargs,
        )
        if audit:
            return audit.record_arm("model", args.output_dir, manifest, write=True)
        sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
        return

    # --mode both: single clean-checkout command scoring Base -> Final -> paired verdict
    base_adapter_clean = _clean_opt_str(args.base_adapter)
    final_adapter_clean = _clean_opt_str(args.final_adapter)
    if not args.base_model or not (args.final_model or final_adapter_clean is not None):
        raise ValueError("--mode both requires --base-model and (--final-model or --final-adapter).")
    if args.adapter_lambda is not None:
        raise ValueError(
            "In --mode both, pass --base-adapter-lambda or --final-adapter-lambda instead of --adapter-lambda."
        )
    validate_adapter_lambda(
        args.base_adapter_lambda, has_adapter=base_adapter_clean is not None, flag_name="--base-adapter-lambda"
    )
    validate_adapter_lambda(
        args.final_adapter_lambda, has_adapter=final_adapter_clean is not None, flag_name="--final-adapter-lambda"
    )
    final_model = args.final_model or args.base_model
    final_rev = args.final_revision if args.final_model else (args.final_revision or args.base_revision)
    resolved_base_rev = _resolve_model_revision(args.base_model, args.base_revision)
    resolved_final_rev = _resolve_model_revision(final_model, final_rev)

    shared_proc = _clean_opt_str(args.processor)
    shared_proc_rev = _clean_opt_str(args.processor_revision)
    base_proc_explicit = _clean_opt_str(args.base_processor)
    final_proc_explicit = _clean_opt_str(args.final_processor)
    base_proc = base_proc_explicit or shared_proc
    final_proc = final_proc_explicit or shared_proc
    base_proc_rev_in = _clean_opt_str(args.base_processor_revision) or shared_proc_rev
    final_proc_rev_in = _clean_opt_str(args.final_processor_revision) or shared_proc_rev
    if (
        shared_proc is not None
        and shared_proc == args.base_model
        and not Path(shared_proc).exists()
        and resolved_base_rev is not None
    ):
        if base_proc_explicit is None and base_proc_rev_in is None:
            base_proc_rev_in = resolved_base_rev
        if final_proc_explicit is None and final_proc_rev_in is None:
            final_proc_rev_in = resolved_base_rev

    resolved_base_proc_rev = _resolve_processor_revision(
        base_proc, base_proc_rev_in, model_path=args.base_model, resolved_model_revision=resolved_base_rev
    )
    resolved_final_proc_rev = _resolve_processor_revision(
        final_proc, final_proc_rev_in, model_path=final_model, resolved_model_revision=resolved_final_rev
    )
    if (base_proc, resolved_base_proc_rev) != (
        final_proc,
        resolved_final_proc_rev,
    ) and not args.allow_protocol_mismatch:
        raise ValueError(
            "Refusing --mode both with mismatched processor/revision across arms: "
            f"base=({base_proc!r}, {resolved_base_proc_rev!r}) != "
            f"final=({final_proc!r}, {resolved_final_proc_rev!r}). "
            "Pass --allow-protocol-mismatch to override."
        )

    base_benches = parse_benchmarks(args.benchmarks, include_shuffled=False)
    final_benches = parse_benchmarks(args.benchmarks, include_shuffled=not args.skip_shuffled_control)
    base_dir = args.output_dir / "base"
    final_dir = args.output_dir / "final"

    if audit:
        # Check both models before spending GPU time on the first arm.
        audit.preflight(
            final_model,
            resolved_final_rev,
            final_adapter_clean,
            args.final_adapter_revision,
            final_proc,
            resolved_final_proc_rev,
        )
        audit.preflight(
            args.base_model,
            resolved_base_rev,
            base_adapter_clean,
            args.base_adapter_revision,
            base_proc,
            resolved_base_proc_rev,
        )
        audit.started = True
    base_manifest = run_single_arm(
        arm_label="base",
        model_path=args.base_model,
        model_revision=args.base_revision,
        adapter_path=base_adapter_clean,
        adapter_revision=args.base_adapter_revision,
        adapter_lambda=args.base_adapter_lambda,
        processor_path=base_proc,
        processor_revision=resolved_base_proc_rev,
        output_dir=base_dir,
        benchmarks=base_benches,
        also_run_p0=args.also_run_p0,
        **common_kwargs,
    )
    if audit:
        audit.record_arm("base", base_dir, base_manifest, write=True)
    final_manifest = run_single_arm(
        arm_label="final",
        model_path=final_model,
        model_revision=final_rev,
        adapter_path=final_adapter_clean,
        adapter_revision=args.final_adapter_revision,
        adapter_lambda=args.final_adapter_lambda,
        processor_path=final_proc,
        processor_revision=resolved_final_proc_rev,
        output_dir=final_dir,
        benchmarks=final_benches,
        also_run_p0=False,
        **common_kwargs,
    )

    if audit:
        public_repro.require(
            not any(_check_protocol_parity(base_manifest, final_manifest)), "paired_protocol_mismatch"
        )
        audit.record_arm("final", final_dir, final_manifest, write=True)
        return audit.paired_receipt(_import_sibling("eval_trace").compute_paired_comparison, args.bootstrap_samples)
    out_json = args.output_json or (args.output_dir / "comparison_verdict.json")
    seed_strs = [str(s) for s in seed_list]
    cons_map = _parse_blinded_seed_map(
        args.blinded_consensus_seed, args.blinded_consensus_json, seed_strs, flag_name="--blinded-consensus-seed"
    )
    shuf_cons_map = _parse_blinded_seed_map(
        args.blinded_shuffled_seed, None, seed_strs, flag_name="--blinded-shuffled-seed"
    )
    report = compare_step_d_dirs(
        base_dir,
        final_dir,
        output_json=out_json,
        bootstrap_samples=args.bootstrap_samples,
        allow_protocol_mismatch=args.allow_protocol_mismatch,
        freeform_panel_jsonl=args.freeform_jsonl,
        blinded_consensus_by_seed=cons_map if cons_map else None,
        blinded_shuffled_by_seed=shuf_cons_map if shuf_cons_map else None,
    )
    sys.stdout.write(format_verdict_table(report))


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    mode = args.mode
    if mode is None:
        if args.compare_base_dir is not None and args.compare_final_dir is not None:
            mode = "compare"
        elif args.base_model is not None and (args.final_model is not None or args.final_adapter is not None):
            mode = "both"
        else:
            mode = "eval"
    if args.protocol == public_repro.HISTORICAL:
        if args.measurement_only:
            raise ValueError("--measurement-only applies only to --protocol public_6bench.")
        _execute(args, mode)
        return

    root = Path(__file__).resolve().parents[2]
    for destination in (args.output_dir, args.output_json, args.work_dir):
        if destination and destination.resolve().is_relative_to(root):
            raise ValueError("Public evaluation output and staging must be outside the repository.")
    receipt = args.output_json
    if receipt is None and args.output_dir is not None:
        receipt = args.output_dir / (public_repro.ARM_RECEIPT if mode == "eval" else public_repro.PAIRED_RECEIPT)
    audit = public_repro.PublicAudit(
        BENCHMARK_SPECS,
        PUBLIC_EVAL_REPO,
        parse_checksums_file(PUBLIC_EVAL_CHECKSUMS),
        args.measurement_only or args.allow_hf_token,
    )
    # Hub errors can include access tokens or signed CDN redirects. Emit only fixed error labels.
    previous = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with open(os.devnull, "w") as sink, contextlib.redirect_stderr(sink), contextlib.redirect_stdout(sink):
            report = _execute(args, mode, audit)
        if report is None:
            raise public_repro.VerificationError("missing_public_receipt")
    except public_repro.VerificationError as exc:
        report = audit.receipt(str(exc))
    except Exception as exc:
        report = audit.receipt(f"execution_error_{type(exc).__name__}")
    finally:
        logging.disable(previous)
    if receipt is not None:
        public_repro.write_receipt(receipt, report)
    sys.stdout.write(
        f"PUBLIC_6BENCH_REPRO: {report['public_6bench_repro']}\n"
        f"historical_7bench_protocol: {report['historical_7bench_protocol']}\n"
        f"measurement_status: {report['measurement_status']}\n"
    )
    if report["failure"]:
        sys.stdout.write(f"failure: {report['failure']}\n")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
