#!/usr/bin/env python3
"""Hugging Face Jobs (`h200` / `rtx-pro-6000` / `a100-large`) Halo 1.3.0 Pilot Training, WiSE-FT & Eval Runner.

Runs the exact verified Gemma-TRACE v5 Pilot 2k (`Arm S` vs `Arm H`) pipeline natively inside
`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (or `:hopper-1.3.0` on Hopper/Ampere) via `hf jobs run`:
  - Explicitly strips any inherited read-only `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HUGGINGFACE_HUB_TOKEN`
    env vars when invoking `hf jobs` so stored `oauth-BlackCat1337` (or explicit `--hf-jobs-token`) is used
    cleanly, while redacting all token values in CLI args, logs, and error messages.
  - Supports `--flavor rtx-pro-6000|h200|a100-large`, `--mode smoke-probe`, `--mode pilot-arm --arm S|H`,
    `--mode pilot-gate` (offline zero-GPU), and `--dry-run`.
  - Runs the complete verified pipeline inside Halo 1.3.0:
      `prepare_model_560.py` -> exact `general_check.py` <-> `verify_splits.py` parity ->
      `assemble_v45_dataset.py` -> fail-closed `verify_splits.py` (0 violations) ->
      pre-SFT & post-SFT strict language-model-only LoRA freeze guard -> Halo 1.3.0 SFT ->
      `verify_pilot_artifacts.py adapter-check` -> early PRIVATE HF backup -> streaming PEFT merge +
      `vision-hash` + shard deduplication -> 3-point Base frontier (`P0`, `P1`, `P1_think` @ 1120 tokens) ->
      low-disk sequential `wise_ft_merge.py` (`0.70/0.85/1.00`, primary `0.85`) + `select_best_wise_ft_lambda` ->
      `Synth-Val` + `T-LESS-180 --closed-loop` + `General-Check-150` -> honest Arm S vs Arm H `--v5-pilot-gate`.
  - Enforces **PRIVATE-ONLY** Hugging Face Hub artifact uploads (`private=True`, refusing any public target repo!).
"""

from __future__ import annotations

import argparse
import base64
import configparser
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from gemma_trace.train.colab_train_eval import (
    ALLOWED_LORA_TARGET_MODULES,
    BASE_FRONTIER_PROFILES,
    DEFAULT_MIN_DISK_GB,
    DEFAULT_MIN_VRAM_GB,
    DEFAULT_PHASH_MAX_HAMMING,
    DEFAULT_PRIMARY_WISE_FT_LAMBDA,
    EXPECTED_SOFT_TOKENS,
    P1_THINK_SOFT_TOKENS,
    PINNED_MODEL_ID,
    PINNED_REVISION,
    SFT_CONFIG_RELPATH,
    _remove_dir_without_following_symlinks,
    _verify_reused_eval_item_parity,
    build_base_frontier_soft_token_manifest,
    extract_primary_lambda_comparison,
    format_lambda_tag,
    is_qualifying_wise_ft_candidate,
    parse_wise_ft_lambdas,
    redact_secrets_in_text,
    resolve_sft_model_and_template,
    restore_upstream_adapter_metadata,
    run_pilot_gate_mode,
    select_best_wise_ft_candidate,
    select_jsonl_in_dir,
    validate_staged_jsonl_images,
    validate_trainable_parameter_names,
    wrap_standalone_arm_h_gate_report,
)

__all__ = [
    "APPROVED_HALO_IMAGE_RE",
    "DEFAULT_ARTIFACT_REPO_TYPE",
    "DEFAULT_FLAVOR",
    "DEFAULT_HALO_BLACKWELL_IMAGE",
    "DEFAULT_HALO_HOPPER_IMAGE",
    "DEFAULT_HF_USER",
    "DEFAULT_JOB_TIMEOUT",
    "FLAVOR_SPECS",
    "HF_JOBS_PILOT_MARKER",
    "HF_JOBS_PROBE_MARKER",
    "HFJobsInputSources",
    "build_hf_jobs_run_cmd",
    "build_hf_jobs_subprocess_env",
    "build_remote_bootstrap_shell",
    "decode_spec_b64",
    "encode_spec_b64",
    "execute_remote_pilot_arm",
    "execute_remote_smoke_probe",
    "extract_volume_hf_targets",
    "main",
    "parse_args",
    "parse_duration_to_seconds",
    "redact_hf_cli_args",
    "redact_hf_text",
    "resolve_flavor_image",
    "run_hf_jobs_submit",
    "scan_and_sanitize_outgoing_dir",
    "select_best_work_root",
    "upload_artifacts_to_private_hf_repo",
    "validate_private_repo_id",
    "verify_private_hf_bucket",
]

DEFAULT_HF_USER = "BlackCat1337"
DEFAULT_FLAVOR = "rtx-pro-6000"
DEFAULT_JOB_TIMEOUT = "8h"
DEFAULT_HALO_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
DEFAULT_HALO_HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
APPROVED_HALO_IMAGE_RE = re.compile(
    r"^public\.ecr\.aws/whitecircle/halo:(?:blackwell|hopper)-1\.3\.0(?:@sha256:[0-9a-f]{64})?$"
)
DEFAULT_ARTIFACT_REPO_TYPE = "dataset"
DEFAULT_OUTPUT_MOUNT = "/outputs"
DEFAULT_WORK_ROOT = "/tmp/v5_pilot_run"
DEFAULT_MODEL_560_DIR = "/tmp/gemma-4-26B-A4B-it-560"
HF_JOBS_PROBE_MARKER = "__HF_JOBS_PROBE_JSON__:"
HF_JOBS_PILOT_MARKER = "__HF_JOBS_PILOT_JSON__:"

FLAVOR_SPECS: dict[str, dict[str, Any]] = {
    "rtx-pro-6000": {
        "gpu": "1x RTX PRO 6000 Blackwell",
        "vram_gb": 96,
        "disk_gb": 475,
        "usd_per_hr": 2.75,
        "default_image": DEFAULT_HALO_BLACKWELL_IMAGE,
        "default_per_device_batch_size": 1,
        "default_grad_accum": 16,
    },
    "h200": {
        "gpu": "1x NVIDIA H200",
        "vram_gb": 141,
        "disk_gb": 3000,
        "usd_per_hr": 5.00,
        "default_image": DEFAULT_HALO_HOPPER_IMAGE,
        "default_per_device_batch_size": 2,
        "default_grad_accum": 8,
    },
    "a100-large": {
        "gpu": "1x NVIDIA A100 80GB",
        "vram_gb": 80,
        "disk_gb": 1000,
        "usd_per_hr": 2.50,
        "default_image": DEFAULT_HALO_BLACKWELL_IMAGE,
        "default_per_device_batch_size": 1,
        "default_grad_accum": 16,
    },
}

_HF_TOKEN_ENV_KEYS: tuple[str, ...] = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACE_HUB_TOKEN",
)
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_HF_TOKEN_VALUE_RE = re.compile(
    r"(?<![A-Za-z0-9_.])hf_(?:oauth_[A-Za-z0-9._~+/-]{8,}|[A-Za-z0-9]{16,}|[A-Z0-9_]{14,})\b"
)
_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{10,}", re.IGNORECASE)
_SECRET_ASSIGN_RE = re.compile(
    r"\b(HF_TOKEN|HUGGING_FACE_HUB_TOKEN|HUGGINGFACE_HUB_TOKEN)\s*=\s*(?!<REDACTED(?:_SECRET)?>)([^\s\"'`,;]+)"
)
_BINARY_UPLOAD_SUFFIXES: frozenset[str] = frozenset(
    {
        ".safetensors",
        ".png",
        ".jpg",
        ".jpeg",
        ".webp",
        ".gz",
        ".tar",
        ".tgz",
        ".zip",
        ".pt",
        ".bin",
        ".arrow",
        ".parquet",
    }
)


@dataclass(frozen=True)
class HFJobsInputSources:
    """Dataset, Arm S results & optional Base reuse inputs via container paths, private HF URIs, or Drive IDs."""

    spatial_train: str = ""
    spatial_train_gdrive_id: str = ""
    synth_val: str = ""
    synth_val_gdrive_id: str = ""
    real_anchor: str = ""
    real_anchor_gdrive_id: str = ""
    real_val: str = ""
    real_val_gdrive_id: str = ""
    vqa_ocr: str = ""
    vqa_ocr_gdrive_id: str = ""
    clean_vqa: str = ""
    clean_vqa_gdrive_id: str = ""
    replay_jsonl: str = ""
    replay_jsonl_gdrive_id: str = ""
    general_check: str = ""
    general_check_gdrive_id: str = ""
    reuse_base: str = ""
    reuse_base_gdrive_id: str = ""
    arm_s_results: str = ""
    arm_s_results_gdrive_id: str = ""

    def has_source(self, key: str) -> bool:
        """Return True if either path/URI or Google Drive ID is populated for `key`."""
        direct = str(getattr(self, key, "") or "").strip()
        gdrive = str(getattr(self, f"{key}_gdrive_id", "") or "").strip()
        return bool(direct or gdrive)


def resolve_flavor_image(flavor: str, image_override: str = "") -> str:
    """Resolve & allowlist-validate the pinned Halo 1.3.0 ECR Docker image for an HF Jobs GPU flavor."""
    key = str(flavor).strip()
    if key not in FLAVOR_SPECS:
        raise ValueError(f"Unsupported HF Jobs --flavor {flavor!r}; expected one of {sorted(FLAVOR_SPECS)}")
    chosen = str(image_override or "").strip() or str(FLAVOR_SPECS[key]["default_image"])
    if not APPROVED_HALO_IMAGE_RE.fullmatch(chosen):
        raise ValueError(
            f"Untrusted --image {chosen!r}; only official White Circle Halo 1.3.0 ECR images matching "
            f"{APPROVED_HALO_IMAGE_RE.pattern!r} are permitted when HF_TOKEN is mounted"
        )
    return chosen


def validate_private_repo_id(repo_id: str) -> str:
    """Validate a Hugging Face `owner/repo` identifier for private artifact uploads."""
    cleaned = str(repo_id or "").strip()
    if not cleaned or not _REPO_ID_RE.match(cleaned):
        raise ValueError(f"Invalid HF private repo_id {repo_id!r}; expected 'owner/repo-name'")
    return cleaned


def build_hf_jobs_subprocess_env(
    base_env: Mapping[str, str] | None = None,
    *,
    hf_jobs_token: str = "",
) -> dict[str, str]:
    """Return subprocess env for `hf jobs` stripping any inherited read-only `HF_TOKEN` env vars.

    When `hf_jobs_token` is empty, ALL `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HUGGINGFACE_HUB_TOKEN`
    keys are removed so `hf jobs` uses the stored `hf auth login` OAuth token (e.g. `oauth-BlackCat1337`).
    When `hf_jobs_token` is explicitly supplied, ONLY `HF_TOKEN` is set to that explicit token.
    """
    env = dict(os.environ if base_env is None else base_env)
    for key in _HF_TOKEN_ENV_KEYS:
        env.pop(key, None)
    explicit = str(hf_jobs_token or "").strip()
    if explicit:
        env["HF_TOKEN"] = explicit
    return env


def redact_hf_text(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact explicit secret tokens plus any `hf_...`, `Bearer ...`, or `HF_TOKEN=...` credentials."""
    out = redact_secrets_in_text(str(text), extra_secrets)
    out = _SECRET_ASSIGN_RE.sub(r"\1=<REDACTED_SECRET>", out)
    out = _HF_TOKEN_VALUE_RE.sub("<REDACTED_SECRET>", out)
    return _BEARER_TOKEN_RE.sub(r"\1<REDACTED_SECRET>", out)


def extract_volume_hf_targets(volumes: Sequence[str]) -> list[tuple[str, str]]:
    """Parse repeatable `--volume` specs and extract every HF bucket or Hub repo target for privacy checks.

    Returns a list of `(kind, target_id)` tuples where `kind` is `"bucket"`, `"dataset"`, `"model"`, or `"space"`.
    Fails closed on malformed `hf://...` or `buckets/...` volume mounts.
    """
    targets: list[tuple[str, str]] = []
    for raw_vol in volumes:
        vol = str(raw_vol or "").strip()
        if not vol:
            continue
        if vol.startswith("hf://"):
            tail = vol[len("hf://") :]
            # Strip trailing `:<container_mount>(:ro|:rw)?`
            src_part = tail.split(":", 1)[0].strip("/")
            parts = [p for p in src_part.split("/") if p]
            if len(parts) >= 3 and parts[0] in ("buckets", "datasets", "models", "spaces"):
                kind = parts[0].rstrip("s")
                repo_name = parts[2].split("@", 1)[0]
                target_id = validate_private_repo_id(f"{parts[1]}/{repo_name}")
                targets.append((kind, target_id))
            elif len(parts) >= 2 and parts[0] not in ("buckets", "datasets", "models", "spaces"):
                # Match `huggingface_hub.cli.jobs.parse_volumes` implicit model syntax (`hf://owner/model:/mnt`).
                repo_name = parts[1].split("@", 1)[0]
                target_id = validate_private_repo_id(f"{parts[0]}/{repo_name}")
                targets.append(("model", target_id))
            else:
                raise ValueError(
                    f"Malformed or unsupported HF volume mount {vol!r}; expected "
                    "'hf://buckets/<owner>/<bucket>:<mount>' or 'hf://datasets/<owner>/<repo>:<mount>'"
                )
        elif vol.startswith(("buckets/", "datasets/", "models/", "spaces/")):
            src_part = vol.split(":", 1)[0].strip("/")
            parts = [p for p in src_part.split("/") if p]
            if len(parts) < 3:
                raise ValueError(f"Malformed HF volume mount {vol!r}; expected '{parts[0]}/<owner>/<name>:<mount>'")
            kind = parts[0].rstrip("s")
            repo_name = parts[2].split("@", 1)[0]
            target_id = validate_private_repo_id(f"{parts[1]}/{repo_name}")
            targets.append((kind, target_id))
    return targets


def scan_and_sanitize_outgoing_dir(
    local_dir: Path,
    *,
    extra_secrets: Sequence[str] = (),
) -> dict[str, Any]:
    """Recursively sanitize and verify zero `hf_...` / `Bearer` / `HF_TOKEN=` secrets in all outgoing text files."""
    files_scanned = 0
    files_redacted = 0
    for fp in sorted(p for p in local_dir.rglob("*") if p.is_file()):
        if fp.suffix.lower() in _BINARY_UPLOAD_SUFFIXES:
            continue
        raw_bytes = fp.read_bytes()
        if b"\x00" in raw_bytes[:4096]:
            continue
        files_scanned += 1
        text = raw_bytes.decode("utf-8", errors="replace")
        cleaned = redact_hf_text(text, extra_secrets)
        if cleaned != text:
            fp.write_text(cleaned, encoding="utf-8")
            files_redacted += 1
        # Fail-closed post-redaction audit: assert ZERO surviving credential patterns!
        if (
            _HF_TOKEN_VALUE_RE.search(cleaned)
            or _BEARER_TOKEN_RE.search(cleaned)
            or _SECRET_ASSIGN_RE.search(cleaned)
            or any(sec and len(sec) >= 6 and sec in cleaned for sec in extra_secrets)
        ):
            raise RuntimeError(
                f"Outgoing secret scan FAILED: residual credential pattern survived sanitization in {fp.name}"
            )
    return {"files_scanned": files_scanned, "files_redacted": files_redacted}


def select_best_work_root(
    configured_work_root: str = DEFAULT_WORK_ROOT,
    *,
    default_work_root: str = DEFAULT_WORK_ROOT,
) -> tuple[Path, dict[str, float]]:
    """Inspect `/tmp` and `/workspace` free space and auto-select `/workspace/.pilot_tmp` when roomier."""
    mount_free_gb: dict[str, float] = {}
    for mount in ("/tmp", "/workspace"):
        if Path(mount).exists():
            with contextlib.suppress(OSError):
                mount_free_gb[mount] = round(shutil.disk_usage(mount).free / (1024**3), 2)

    cfg = str(configured_work_root or default_work_root).strip()
    if cfg == default_work_root and "/workspace" in mount_free_gb:
        tmp_free = mount_free_gb.get("/tmp", -1.0)
        ws_free = mount_free_gb["/workspace"]
        if ws_free > tmp_free:
            return Path("/workspace/.pilot_tmp/v5_pilot_run"), mount_free_gb
    return Path(cfg), mount_free_gb


def redact_hf_cli_args(args: Sequence[str], extra_secrets: Sequence[str] = ()) -> list[str]:
    """Redact any `--token`, `--secrets KEY=VAL`, `-e KEY=VAL` token args, and explicit secret values."""
    out: list[str] = []
    redact_next_mode = ""
    for arg in args:
        s = str(arg)
        if redact_next_mode == "token":
            out.append("<REDACTED>")
            redact_next_mode = ""
            continue
        if redact_next_mode == "kv":
            if "=" in s:
                k, _ = s.split("=", 1)
                out.append(f"{k}=<REDACTED>")
            else:
                out.append(s)
            redact_next_mode = ""
            continue

        if s == "--token":
            out.append(s)
            redact_next_mode = "token"
        elif s.startswith("--token="):
            out.append("--token=<REDACTED>")
        elif s in ("--secrets", "-s"):
            out.append(s)
            redact_next_mode = "kv"
        elif s.startswith("--secrets="):
            rest = s[len("--secrets=") :]
            if "=" in rest:
                k, _ = rest.split("=", 1)
                out.append(f"--secrets={k}=<REDACTED>")
            else:
                out.append(s)
        elif any(s.startswith(f"{k}=") for k in _HF_TOKEN_ENV_KEYS):
            k, _ = s.split("=", 1)
            out.append(f"{k}=<REDACTED>")
        else:
            out.append(redact_hf_text(s, extra_secrets))
    return out


def parse_duration_to_seconds(raw: str) -> float:
    """Parse an HF Jobs `--timeout` duration string (e.g. `4h`, `90m`, `3600s`, `1d`, `300`) into seconds."""
    text = str(raw or "").strip().lower()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhd]?)", text)
    if m is None:
        raise ValueError(f"Unsupported HF Jobs duration string: {raw!r}")
    val = float(m.group(1))
    unit = m.group(2) or "s"
    mult = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0}[unit]
    if val <= 0:
        raise ValueError(f"HF Jobs duration must be positive, got {raw!r}")
    return val * mult


def _read_stored_hf_cli_token(hf_cache_dir: Path | None = None) -> str:
    """Read & refresh stored HF CLI token (honoring `HF_HOME`/`HF_TOKEN_PATH`, never stale env `HF_TOKEN`)."""
    tok_path_env = str(os.environ.get("HF_TOKEN_PATH", "") or "").strip() if hf_cache_dir is None else ""
    hf_home_env = str(os.environ.get("HF_HOME", "") or "").strip() if hf_cache_dir is None else ""
    if hf_cache_dir is None and not tok_path_env and not hf_home_env:
        saved: dict[str, str] = {}
        try:
            for key in _HF_TOKEN_ENV_KEYS:
                if key in os.environ:
                    saved[key] = os.environ.pop(key)
            try:
                hub_mod = importlib.import_module("huggingface_hub")
                refreshed = str(hub_mod.get_token() or "").strip()
                if refreshed:
                    return refreshed
            except Exception:
                pass
        finally:
            os.environ.update(saved)

    if hf_cache_dir is None:
        if tok_path_env:
            tp = Path(tok_path_env).expanduser()
            if tp.is_file():
                tok = tp.read_text(encoding="utf-8").strip()
                if tok:
                    return tok
        cache_root = Path(hf_home_env).expanduser() if hf_home_env else (Path.home() / ".cache" / "huggingface")
    else:
        cache_root = hf_cache_dir
    token_file = cache_root / "token"
    if token_file.is_file():
        tok = token_file.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    stored_file = cache_root / "stored_tokens"
    if stored_file.is_file():
        raw_ini = stored_file.read_text(encoding="utf-8")
        parser = configparser.ConfigParser()
        try:
            parser.read_string(raw_ini)
        except configparser.Error:
            with contextlib.suppress(configparser.Error):
                parser.read_string("[DEFAULT]\n" + raw_ini)
        for sec in (*parser.sections(), "DEFAULT"):
            items = parser.items(sec) if sec != "DEFAULT" else parser.defaults().items()
            for _k, val in items:
                cleaned = str(val or "").strip()
                if cleaned:
                    return cleaned
    return ""


def verify_private_hf_bucket(bucket_id: str, *, hf_api: Any) -> dict[str, Any]:
    """Ensure an HF Storage Bucket exists as strictly PRIVATE (`private=True`), failing closed if public."""
    clean_id = validate_private_repo_id(bucket_id)
    hf_api.create_bucket(clean_id, private=True, exist_ok=True)
    info = hf_api.bucket_info(clean_id)
    if getattr(info, "private", None) is not True:
        raise RuntimeError(f"Refusing to use PUBLIC Hugging Face bucket {clean_id!r}; bucket MUST have private=True!")
    return {"bucket_id": clean_id, "private": True}


def encode_spec_b64(spec: Mapping[str, Any]) -> str:
    """Compact-JSON + URL-safe base64 encode a remote job spec for safe short CLI handoff."""
    raw = json.dumps(dict(spec), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii")


def decode_spec_b64(spec_b64: str) -> dict[str, Any]:
    """Decode a URL-safe base64 JSON job spec back into a dictionary."""
    raw = base64.urlsafe_b64decode(str(spec_b64).encode("ascii")).decode("utf-8")
    obj = json.loads(raw)
    if not isinstance(obj, dict):
        raise ValueError("Decoded HF Jobs spec must be a JSON object")
    return obj


def build_remote_bootstrap_shell(*, internal_mode: str, spec_b64: str) -> str:
    """Build compact shell bootstrap copying mounted `/trace_mount` and invoking this module cleanly."""
    if internal_mode not in ("smoke-probe", "pilot-arm"):
        raise ValueError(f"Unsupported internal_mode={internal_mode!r}")
    return (
        "set -euo pipefail\n"
        "rm -rf /workspace/gemma_trace && cp -r /trace_mount /workspace/gemma_trace\n"
        "export PYTHONPATH=/workspace:${PYTHONPATH:-}\n"
        f"python -m gemma_trace.train.hf_jobs_train_eval --internal-exec-mode {internal_mode} "
        f"--internal-spec-b64 {spec_b64}\n"
    )


def build_hf_jobs_run_cmd(
    *,
    flavor: str,
    image: str,
    job_name: str,
    timeout: str,
    remote_shell: str,
    dry_run: bool = False,
    detach: bool = True,
    namespace: str = "",
    bucket_user: str = "",
    bucket_name: str = "",
    output_mount: str = DEFAULT_OUTPUT_MOUNT,
    extra_volumes: Sequence[str] = (),
    secrets_file: Path | None = None,
    pass_env_secret_name: bool = False,
    hf_home: str = "",
) -> list[str]:
    """Build shell-free `hf jobs run` argv mounting `./gemma_trace:/trace_mount:ro` and optional bucket."""
    resolved_flavor = str(flavor).strip()
    if resolved_flavor not in FLAVOR_SPECS:
        raise ValueError(f"Unsupported HF Jobs --flavor {flavor!r}; expected one of {sorted(FLAVOR_SPECS)}")
    if not APPROVED_HALO_IMAGE_RE.fullmatch(str(image or "").strip()):
        raise ValueError(
            f"Untrusted Docker image {image!r}; only official White Circle Halo 1.3.0 ECR images are permitted"
        )

    cmd: list[str] = ["hf", "jobs", "run"]
    if dry_run:
        cmd.append("--dry-run")
    elif detach:
        cmd.append("--detach")
    cmd.extend(["--name", job_name, "--flavor", resolved_flavor, "--timeout", timeout])

    if str(namespace or "").strip():
        cmd.extend(["--namespace", str(namespace).strip()])

    if secrets_file is not None:
        cmd.extend(["--secrets-file", str(secrets_file)])
    elif pass_env_secret_name:
        cmd.extend(["--secrets", "HF_TOKEN"])

    resolved_hf_home = str(hf_home or "").strip() or (
        f"{output_mount.rstrip('/')}/hf" if (bucket_user and bucket_name) else "/tmp/hf_cache"
    )
    cmd.extend(
        [
            "-e",
            "HALO_IN_CONTAINER=1",
            "-e",
            "CUDA_DEVICE_MAX_CONNECTIONS=1",
            "-e",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "-e",
            "TOKENIZERS_PARALLELISM=false",
            "-e",
            f"HF_HOME={resolved_hf_home}",
            "-e",
            f"HF_DATASETS_CACHE={resolved_hf_home}/datasets",
            "-v",
            "./gemma_trace:/trace_mount:ro",
        ]
    )
    if str(bucket_user or "").strip() and str(bucket_name or "").strip():
        cmd.extend(["-v", f"hf://buckets/{bucket_user.strip()}/{bucket_name.strip()}:{output_mount}"])
    for vol in extra_volumes:
        if str(vol).strip():
            cmd.extend(["-v", str(vol).strip()])

    cmd.extend([image, "--", "bash", "-lc", remote_shell])
    return cmd


def _sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_extract_tar(tar_path: Path, dst_dir: Path) -> None:
    """Safely extract a tar archive rejecting absolute paths and `..` traversal."""
    dst_res = dst_dir.resolve()
    dst_res.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
            target = (dst_res / rel).resolve()
            if dst_res != target and dst_res not in target.parents:
                raise ValueError(f"Tar member escapes destination: {member.name!r}")
            tf.extract(member, dst_res, filter="data")


def _active_env_secrets(env: Mapping[str, str]) -> list[str]:
    vals: list[str] = []
    for key in _HF_TOKEN_ENV_KEYS:
        val = str(env.get(key, "") or os.environ.get(key, "")).strip()
        if len(val) >= 6 and val not in vals:
            vals.append(val)
    return vals


def _sanitize_log_file(log_path: Path, env: Mapping[str, str]) -> None:
    if not log_path.is_file():
        return
    raw = log_path.read_text(encoding="utf-8", errors="replace")
    redacted = redact_hf_text(raw, _active_env_secrets(env))
    if redacted != raw:
        log_path.write_text(redacted, encoding="utf-8")


def _query_gpu_mem_mb() -> tuple[int, int] | None:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first = proc.stdout.strip().splitlines()[0]
    used_s, total_s = [x.strip() for x in first.split(",")[:2]]
    return int(float(used_s)), int(float(total_s))


def _run_stage_cmd(
    cmd: Sequence[str],
    log_path: Path,
    *,
    cwd: str,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Run a container stage command with peak VRAM polling and secret-redacted log files."""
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
                used, tot = snap
                if used > peak_used_mb:
                    peak_used_mb = used
                if tot > total_mb:
                    total_mb = tot
            stop_evt.wait(1.0)

    mon = threading.Thread(target=_poll, daemon=True)
    mon.start()
    try:
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.run(
                list(cmd),
                cwd=cwd,
                env=dict(env),
                stdout=log_f,
                stderr=subprocess.STDOUT,
                check=False,
            )
    finally:
        stop_evt.set()
        mon.join(timeout=2.0)

    _sanitize_log_file(log_path, env)
    dt = round(time.perf_counter() - t0, 2)
    secrets = _active_env_secrets(env)
    if proc.returncode != 0:
        tail = redact_secrets_in_text(log_path.read_text(encoding="utf-8", errors="replace")[-4000:], secrets)
        safe_cmd = redact_hf_cli_args(cmd[:6], secrets)
        raise RuntimeError(
            f"Stage command failed (rc={proc.returncode}, {dt}s): {safe_cmd}\nLog ({log_path.name}) tail:\n{tail}"
        )
    return {
        "returncode": int(proc.returncode),
        "seconds": dt,
        "peak_vram_mb": peak_used_mb,
        "total_vram_mb": total_mb,
        "peak_vram_pct": round(100.0 * peak_used_mb / total_mb, 2) if total_mb > 0 else None,
        "log_file": log_path.name,
    }


def upload_artifacts_to_private_hf_repo(
    local_dir: Path,
    *,
    repo_id: str,
    path_in_repo: str,
    repo_type: str = DEFAULT_ARTIFACT_REPO_TYPE,
    commit_message: str = "Upload private Gemma-TRACE v5 pilot artifacts",
    hf_api: Any | None = None,
) -> dict[str, Any]:
    """Create/verify a strictly PRIVATE HF Hub repo (`private=True`) and upload `local_dir`."""
    validated_repo = validate_private_repo_id(repo_id)
    if repo_type not in ("dataset", "model"):
        raise ValueError(f"Unsupported repo_type={repo_type!r}; expected 'dataset' or 'model'")
    if not local_dir.exists() or not local_dir.is_dir():
        raise FileNotFoundError(f"Artifact directory not found: {local_dir}")

    if hf_api is None:
        hub_mod = __import__("huggingface_hub", fromlist=["HfApi"])
        hf_api = hub_mod.HfApi()

    # Create strictly private repo (NEVER public!).
    hf_api.create_repo(repo_id=validated_repo, repo_type=repo_type, private=True, exist_ok=True)

    # Fail-closed privacy assertion BEFORE uploading a single byte!
    info = hf_api.repo_info(repo_id=validated_repo, repo_type=repo_type)
    if getattr(info, "private", None) is not True:
        raise RuntimeError(
            f"Refusing to upload pilot artifacts to PUBLIC Hugging Face repo {validated_repo!r} "
            f"(repo_type={repo_type!r}); repo MUST be private=True!"
        )

    # Recursively sanitize & verify zero secrets in ALL outgoing text/JSON/log files BEFORE upload!
    extra_secs = list(_active_env_secrets(os.environ))
    api_tok = getattr(hf_api, "token", None)
    if isinstance(api_tok, str) and api_tok.strip():
        extra_secs.append(api_tok.strip())
    scan_stats = scan_and_sanitize_outgoing_dir(local_dir, extra_secrets=extra_secs)

    clean_prefix = str(path_in_repo).strip("/")
    hf_api.upload_folder(
        folder_path=str(local_dir),
        repo_id=validated_repo,
        repo_type=repo_type,
        path_in_repo=clean_prefix,
        commit_message=commit_message,
    )
    uploaded_files = sorted(p.relative_to(local_dir).as_posix() for p in local_dir.rglob("*") if p.is_file())
    total_bytes = sum(p.stat().st_size for p in local_dir.rglob("*") if p.is_file())
    return {
        "repo_id": validated_repo,
        "repo_type": repo_type,
        "private": True,
        "path_in_repo": clean_prefix,
        "file_count": len(uploaded_files),
        "total_bytes": total_bytes,
        "secret_scan": scan_stats,
    }


def _deduplicate_merged_shards(model_560: Path, merged_dir: Path) -> dict[str, Any]:
    """Replace untouched safetensors shards in `merged_dir` with symlinks to `model_560`."""
    deduped: list[str] = []
    saved_bytes = 0
    for sf in sorted(merged_dir.glob("*.safetensors")):
        if sf.is_symlink():
            continue
        base_sf = model_560 / sf.name
        if not base_sf.exists() or sf.stat().st_size != base_sf.stat().st_size:
            continue
        if _sha256_file(sf) == _sha256_file(base_sf):
            saved_bytes += sf.stat().st_size
            target = base_sf.resolve()
            sf.unlink()
            os.symlink(target, sf)
            deduped.append(sf.name)
    return {
        "deduplicated_shards": len(deduped),
        "shard_names": deduped,
        "saved_gb": round(saved_bytes / (1024**3), 2),
    }


def _order_lambdas_low_disk(lambdas: Sequence[float]) -> list[float]:
    unique: list[float] = []
    for lam in lambdas:
        fl = float(lam)
        if not any(math.isclose(fl, existing, abs_tol=1.0e-9) for existing in unique):
            unique.append(fl)
    ones = [x for x in unique if math.isclose(x, 1.0, abs_tol=1.0e-9)]
    others = sorted((x for x in unique if not math.isclose(x, 1.0, abs_tol=1.0e-9)), reverse=True)
    return [*ones, *others]


def _stage_hf_or_local_or_gdrive_input(
    key: str,
    *,
    source: str,
    gdrive_id: str,
    dst_dir: Path,
    logs_dir: Path,
    env: Mapping[str, str],
    expect_dir: bool = False,
    preferred_names: tuple[str, ...] = (),
) -> Path | None:
    """Stage an input artifact from a container path, private `hf://` URI, or Google Drive file ID."""
    src_str = str(source or "").strip()
    gd_str = str(gdrive_id or "").strip()
    src_path: Path | None = None
    downloaded_temp_root: Path | None = None

    if src_str.startswith("hf://"):
        # Parse `hf://datasets/<owner>/<repo>/<optional_subpath>` or `hf://<owner>/<repo>/<subpath>`
        raw_tail = src_str[len("hf://") :].lstrip("/")
        is_dir_hint = raw_tail.endswith("/")
        tail = raw_tail.rstrip("/")
        parts = tail.split("/")
        if len(parts) < 2:
            raise ValueError(f"Malformed hf:// source URI for {key}: {src_str!r}")
        if parts[0] in ("datasets", "models", "spaces"):
            rtype = parts[0].rstrip("s")
            if len(parts) < 3:
                raise ValueError(f"Malformed hf://{parts[0]}/... URI for {key}: {src_str!r}")
            repo_id = f"{parts[1]}/{parts[2]}"
            subpath = "/".join(parts[3:])
        else:
            rtype = "dataset"
            repo_id = f"{parts[0]}/{parts[1]}"
            subpath = "/".join(parts[2:])
        hub_mod = __import__("huggingface_hub", fromlist=["hf_hub_download", "snapshot_download"])
        dst_dir.mkdir(parents=True, exist_ok=True)
        if subpath and not is_dir_hint and not expect_dir:
            hf_dl_root = dst_dir.parent / f"_hf_{key}"
            dl_path = Path(
                hub_mod.hf_hub_download(
                    repo_id=repo_id,
                    filename=subpath,
                    repo_type=rtype,
                    local_dir=str(hf_dl_root),
                )
            )
            src_path = dl_path
            downloaded_temp_root = hf_dl_root
        else:
            allow_pat = [f"{subpath}/**"] if subpath else None
            snap_dir = Path(
                hub_mod.snapshot_download(
                    repo_id=repo_id,
                    repo_type=rtype,
                    allow_patterns=allow_pat,
                    local_dir=str(dst_dir),
                )
            )
            src_path = snap_dir / subpath if subpath else snap_dir
    elif src_str:
        src_path = Path(src_str)
        if not src_path.exists():
            raise FileNotFoundError(f"Staged input path for {key} does not exist: {src_path}")
    elif gd_str:
        dl_dst = dst_dir.parent / f"_dl_{key}"
        dl_dst.parent.mkdir(parents=True, exist_ok=True)
        logs_dir.mkdir(parents=True, exist_ok=True)
        if subprocess.run([sys.executable, "-c", "import gdown"], capture_output=True, check=False).returncode != 0:
            _run_stage_cmd(
                [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "gdown>=5.2"],
                logs_dir / f"00_pip_gdown_{key}.log",
                cwd="/workspace",
                env=env,
            )
        last_err = ""
        gdown_py = (
            "import gdown, sys; "
            "out = gdown.download(id=sys.argv[1], output=sys.argv[2], quiet=False); "
            "assert out, 'gdown.download returned empty'"
        )
        for attempt in range(3):
            log_p = logs_dir / f"00_gdown_{key}_try{attempt}.log"
            with log_p.open("w", encoding="utf-8") as lf:
                res = subprocess.run(
                    [sys.executable, "-c", gdown_py, gd_str, str(dl_dst)],
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    env=dict(env),
                    check=False,
                )
            _sanitize_log_file(log_p, env)
            if res.returncode == 0 and dl_dst.exists() and dl_dst.stat().st_size > 0:
                src_path = dl_dst
                downloaded_temp_root = dl_dst
                break
            last_err = redact_hf_text(
                log_p.read_text(encoding="utf-8", errors="replace")[-1000:], _active_env_secrets(env)
            )
            time.sleep(5.0 * (attempt + 1))
        if src_path is None or not src_path.exists():
            raise RuntimeError(f"Failed to download {key} (gdrive_id={gd_str}): {last_err}")

    if src_path is None:
        return None

    dst_dir.mkdir(parents=True, exist_ok=True)
    if src_path.is_dir():
        return src_path if expect_dir else select_jsonl_in_dir(src_path, preferred_names)

    if tarfile.is_tarfile(str(src_path)):
        _safe_extract_tar(src_path, dst_dir)
        # Immediately unlink/delete downloaded `_hf_<key>` or `_dl_<key>` tarballs after safe extraction!
        if downloaded_temp_root is not None:
            src_path.unlink(missing_ok=True)
            if downloaded_temp_root.is_dir():
                shutil.rmtree(downloaded_temp_root, ignore_errors=True)
            else:
                downloaded_temp_root.unlink(missing_ok=True)
        elif src_path.parent == dst_dir.parent:
            src_path.unlink(missing_ok=True)
        return dst_dir if expect_dir else select_jsonl_in_dir(dst_dir, preferred_names)

    if expect_dir:
        raise ValueError(f"Expected directory or tar archive for {key}, got plain file {src_path}")
    return src_path


def _verify_consistent_report_source(paths: Mapping[str, Path], label: str) -> None:
    """Assert reused report JSONs come from a single coherent parent directory & `run_id` (no mixed runs!)."""
    items = [(k, p) for k, p in paths.items() if p is not None]
    if len(items) <= 1:
        return
    parents = {p.resolve().parent for _, p in items}
    if len(parents) > 1:
        raise ValueError(
            f"Mixed source directories detected for {label}: {sorted(str(x) for x in parents)}; "
            "all paired reports must come from one single run directory"
        )
    run_ids: set[str] = set()
    for _, p in items:
        with contextlib.suppress(Exception):
            data = json.loads(p.read_text(encoding="utf-8"))
            rid = str(data.get("run_id") or "").strip()
            if rid:
                run_ids.add(rid)
    if len(run_ids) > 1:
        raise ValueError(f"Mixed run_ids detected across {label}: {sorted(run_ids)}")


def _resolve_arm_s_canonical_reports(arm_s_dir: Path) -> dict[str, Path]:
    resolved: dict[str, Path] = {}
    for key, fname in (
        ("synth", "best_arm_S_synth_val.json"),
        ("real", "best_arm_S_real_val.json"),
        ("general", "best_arm_S_general_check.json"),
    ):
        hits = sorted(p for p in arm_s_dir.rglob(fname) if p.is_file())
        if not hits:
            raise FileNotFoundError(f"Missing canonical Arm S report {fname} inside {arm_s_dir}")
        if len(hits) > 1:
            raise ValueError(
                f"Ambiguous multiple {fname} files under {arm_s_dir}: {[str(h) for h in hits[:4]]}; "
                "point --arm-s-results at a single Arm S run directory"
            )
        resolved[key] = hits[0]
    _verify_consistent_report_source(resolved, "arm_s_canonical_reports")
    return resolved


def _general_check_item_signature(jsonl_path: Path) -> list[tuple[str, str]]:
    sigs: list[tuple[str, str]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        sigs.append((str(row.get("id", "")), str(row.get("prompt", "")).strip()))
    return sorted(sigs)


def _stage_compact_upload_dir(
    staging_dir: Path,
    *,
    final_adapter: Path,
    reports_dir: Path,
    logs_dir: Path,
) -> Path:
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    if reports_dir.is_dir():
        shutil.copytree(reports_dir, staging_dir / "reports")
    if logs_dir.is_dir():
        shutil.copytree(logs_dir, staging_dir / "logs")
    adapter_dst = staging_dir / "adapter"
    adapter_dst.mkdir(parents=True, exist_ok=True)
    for fname in (
        "adapter_model.safetensors",
        "adapter_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "trainer_state.json",
        "adapter_lineage.json",
    ):
        fp = final_adapter / fname
        if fp.is_file():
            shutil.copy2(fp, adapter_dst / fname)
    return staging_dir


def execute_remote_smoke_probe(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Execute inside Halo 1.3.0 HF Job container to verify GPU VRAM, CUDA/bf16, disk & Halo readiness."""

    def _pkg_ver(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None

    gpu_info: dict[str, Any] = {"detected": False, "gpus": [], "max_vram_mb": 0, "max_vram_gb": 0.0}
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
        gpus: list[dict[str, Any]] = []
        for line in nvsmi.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                tot_mb = int(float(parts[1]))
                free_mb = int(float(parts[2]))
                gpus.append(
                    {
                        "name": parts[0],
                        "memory_total_mb": tot_mb,
                        "memory_total_gb": round(tot_mb / 1024.0, 2),
                        "memory_free_mb": free_mb,
                        "memory_free_gb": round(free_mb / 1024.0, 2),
                        "driver_version": parts[3],
                    }
                )
        if gpus:
            max_mb = max(g["memory_total_mb"] for g in gpus)
            gpu_info = {
                "detected": True,
                "gpus": gpus,
                "max_vram_mb": max_mb,
                "max_vram_gb": round(max_mb / 1024.0, 2),
            }

    torch_info: dict[str, Any] = {"installed": False}
    cuda_kernel_ok = False
    cuda_kernel_error: str | None = None
    try:
        torch_mod = importlib.import_module("torch")
        cuda_avail = bool(torch_mod.cuda.is_available())
        torch_info = {
            "installed": True,
            "version": str(torch_mod.__version__),
            "cuda_version": getattr(torch_mod.version, "cuda", None),
            "cuda_available": cuda_avail,
            "device_count": int(torch_mod.cuda.device_count()) if cuda_avail else 0,
            "device_name": str(torch_mod.cuda.get_device_name(0)) if cuda_avail else None,
            "compute_capability": list(torch_mod.cuda.get_device_capability(0)) if cuda_avail else None,
            "bf16_supported": bool(torch_mod.cuda.is_bf16_supported()) if cuda_avail else False,
        }
        if cuda_avail:
            # Execute a real bf16 matmul + GQA SDPA forward/backward step on cuda:0 + import halo!
            f_mod = importlib.import_module("torch.nn.functional")
            a = torch_mod.randn((64, 64), device="cuda:0", dtype=torch_mod.bfloat16, requires_grad=True)
            b = torch_mod.randn((64, 64), device="cuda:0", dtype=torch_mod.bfloat16)
            mm_loss = (a @ b).float().mean()
            q = torch_mod.randn((1, 8, 32, 64), device="cuda:0", dtype=torch_mod.bfloat16, requires_grad=True)
            k = torch_mod.randn((1, 2, 32, 64), device="cuda:0", dtype=torch_mod.bfloat16, requires_grad=True)
            v = torch_mod.randn((1, 2, 32, 64), device="cuda:0", dtype=torch_mod.bfloat16, requires_grad=True)
            attn_out = f_mod.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            (mm_loss + attn_out.float().mean()).backward()
            torch_mod.cuda.synchronize()
            importlib.import_module("halo")
            cuda_kernel_ok = True
    except Exception as exc:
        if not torch_info.get("installed"):
            torch_info = {"installed": False, "error": str(exc)[:300]}
        cuda_kernel_error = str(exc)[:400]

    gated_model_access_ok = False
    gated_model_error: str | None = None
    try:
        hub_mod = importlib.import_module("huggingface_hub")
        api = hub_mod.HfApi()
        api.model_info(PINNED_MODEL_ID, revision=PINNED_REVISION)
        gated_model_access_ok = True
    except Exception as exc:
        gated_model_error = redact_hf_text(str(exc)[:400])

    disks: dict[str, dict[str, float]] = {}
    for mount in ("/tmp", "/workspace", str(spec.get("output_mount") or DEFAULT_OUTPUT_MOUNT), "/"):
        if Path(mount).exists():
            with contextlib.suppress(OSError):
                du = shutil.disk_usage(mount)
                disks[mount] = {
                    "total_gb": round(du.total / (1024**3), 2),
                    "free_gb": round(du.free / (1024**3), 2),
                }

    packages = {
        pkg: _pkg_ver(pkg)
        for pkg in ("halo", "whitehalo", "transformers", "peft", "trl", "datasets", "accelerate", "safetensors")
    }
    halo_cli = shutil.which("halo")
    min_vram_gb = float(spec.get("min_vram_gb", DEFAULT_MIN_VRAM_GB))
    min_disk_gb = float(spec.get("min_disk_gb", DEFAULT_MIN_DISK_GB))
    tmp_free_gb = float(disks.get("/tmp", {}).get("free_gb", 0.0))
    workspace_free_gb = float(disks.get("/workspace", {}).get("free_gb", 0.0))
    best_work_mount = "/workspace" if workspace_free_gb > tmp_free_gb else "/tmp"
    best_work_free_gb = max(tmp_free_gb, workspace_free_gb)
    vram_ok = float(gpu_info["max_vram_gb"]) >= min_vram_gb
    disk_ok = best_work_free_gb >= min_disk_gb
    bf16_ok = bool(torch_info.get("bf16_supported", False))
    halo_ok = bool(halo_cli) and Path("/workspace/gemma_trace/configs/v45_lean_pilot2k_sft.yaml").is_file()

    payload: dict[str, Any] = {
        "schema_version": "hf-jobs-smoke-probe-v2",
        "run_id": str(spec.get("run_id", "")),
        "flavor": str(spec.get("flavor", "")),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu_info,
        "torch": torch_info,
        "disks": disks,
        "best_work_mount": best_work_mount,
        "best_work_free_gb": best_work_free_gb,
        "packages": packages,
        "halo_cli": halo_cli,
        "hf_token_present": bool(os.environ.get("HF_TOKEN")),
        "cuda_kernel_error": cuda_kernel_error,
        "gated_model_error": gated_model_error,
        "checks": {
            "min_vram_gb": min_vram_gb,
            "min_disk_gb": min_disk_gb,
            "tmp_free_gb": tmp_free_gb,
            "workspace_free_gb": workspace_free_gb,
            "vram_ok": vram_ok,
            "disk_ok": disk_ok,
            "bf16_ok": bf16_ok,
            "halo_ok": halo_ok,
            "cuda_kernel_ok": cuda_kernel_ok,
            "gated_model_access_ok": gated_model_access_ok,
            "ready_for_gemma4_26b": bool(
                vram_ok and disk_ok and bf16_ok and halo_ok and cuda_kernel_ok and gated_model_access_ok
            ),
        },
    }

    artifact_repo = str(spec.get("artifact_repo_id", "") or "").strip()
    if artifact_repo:
        probe_dir = Path("/tmp/hf_jobs_probe_upload")
        probe_dir.mkdir(parents=True, exist_ok=True)
        (probe_dir / "smoke_probe.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        payload["private_repo_upload"] = upload_artifacts_to_private_hf_repo(
            probe_dir,
            repo_id=artifact_repo,
            path_in_repo=f"probes/{payload['run_id']}",
            repo_type=str(spec.get("artifact_repo_type", DEFAULT_ARTIFACT_REPO_TYPE)),
            commit_message=f"Upload private HF Jobs smoke probe {payload['run_id']}",
        )

    sys.stdout.write(HF_JOBS_PROBE_MARKER + json.dumps(payload, sort_keys=True) + "\n")
    sys.stdout.flush()
    return payload


def _build_preflight_python_snippet() -> str:
    """Return nested container preflight + pre-SFT strict LM-only LoRA freeze guard Python snippet."""
    return (
        "import json, sys, torch\n"
        "from pathlib import Path\n"
        "from datasets import load_from_disk\n"
        "from peft import get_peft_model\n"
        "from PIL import Image\n"
        "from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor, GenerationConfig\n"
        "from trl import SFTConfig\n"
        "from halo.configs.parallelism_arguments import ParallelismArguments\n"
        "from halo.configs.parser import HaloArgumentParser\n"
        "from halo.configs.script_arguments import ModelArguments\n"
        "from halo.configs.sft import SFTScriptArguments\n"
        "from halo.data.collators.vlm import VLMDataCollator\n"
        "from halo.data.pipeline.vlm_rows import prepare_vlm_dataset\n"
        "from halo.data.turn_markers import resolve_eos_token_ids\n"
        "from halo.model_loading.parallel.peft_setup import build_peft_config\n"
        "from gemma_trace.train.colab_train_eval import validate_trainable_parameter_names\n"
        "model_dir, ds_dir, cfg_path, out_json = sys.argv[1:5]\n"
        "parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))\n"
        "sft_args, sft_cfg, model_args, _ = parser.parse_yaml_file(yaml_file=cfg_path, allow_extra_keys=False)\n"
        "model_cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)\n"
        "gen_cfg = GenerationConfig.from_pretrained(model_dir)\n"
        "processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=False)\n"
        "tokenizer = processor.tokenizer\n"
        "eos_ids = resolve_eos_token_ids(tokenizer, model_cfg, gen_cfg)\n"
        "img_tok_id = tokenizer.convert_tokens_to_ids(getattr(tokenizer, 'image_token', '<|image|>'))\n"
        "probe_img = Image.new('RGB', (1344, 960), (120, 140, 160))\n"
        "probe_txt = processor.apply_chat_template("
        "[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': 'Probe.'}]}], "
        "tokenize=False, add_generation_prompt=True)\n"
        "probe_enc = processor(text=[probe_txt], images=[[probe_img]], return_tensors='pt', add_special_tokens=False)\n"
        "probe_tokens = int((probe_enc['input_ids'][0] == img_tok_id).sum().item())\n"
        "assert probe_tokens == 560, f'Expected exact 560 image tokens, got {probe_tokens}'\n"
        "with torch.device('meta'):\n"
        "    meta_model = AutoModelForImageTextToText.from_config(model_cfg)\n"
        "    for p in meta_model.parameters():\n"
        "        p.requires_grad = False\n"
        "    peft_cfg = build_peft_config(meta_model, model_args)\n"
        "    wrapped = get_peft_model(meta_model, peft_cfg)\n"
        "    trainable_names = [n for n, p in wrapped.named_parameters() if p.requires_grad]\n"
        "guard = validate_trainable_parameter_names(trainable_names)\n"
        "raw = load_from_disk(ds_dir)\n"
        "prep = prepare_vlm_dataset(raw, sft_args, processor, tokenizer, max_length=sft_cfg.max_length, "
        "num_proc=1, eos_token_ids=eos_ids)\n"
        "train_ds = prep['train']\n"
        "row_0 = next((r for r in train_ds if len(r['images']) == 0), None)\n"
        "row_1 = next((r for r in train_ds if len(r['images']) == 1), None)\n"
        "assert row_0 is not None and row_1 is not None, 'Dataset must contain 0-img replay and 1-img spatial rows'\n"
        "collator = VLMDataCollator(processor=processor, tokenizer=tokenizer, max_length=sft_cfg.max_length, "
        "train_on_completions_only=sft_args.train_on_completions_only, "
        "response_prompt_template=sft_args.assistant_message_template, "
        "model_config=model_cfg, generation_config=gen_cfg)\n"
        "b_mix = collator([row_1, row_0])\n"
        "mix_labels = [int((lbl != -100).sum().item()) for lbl in b_mix['labels']]\n"
        "assert all(c > 0 for c in mix_labels), f'Zero trainable labels in mixed batch: {mix_labels}'\n"
        "_non_asst_ch_hits = 0\n"
        "_upstream_dir = sys.argv[5] if len(sys.argv) > 5 else ''\n"
        "_upstream_jinja_p = Path(_upstream_dir) / 'chat_template.jinja' if _upstream_dir else None\n"
        "_upstream_jinja_str = _upstream_jinja_p.read_text(encoding='utf-8') if (_upstream_jinja_p and _upstream_jinja_p.is_file()) else None\n"
        "_ch_close_id = tokenizer.convert_tokens_to_ids('<channel|>')\n"
        "if sft_args.assistant_message_template == '<channel|>' and _ch_close_id is not None and int(_ch_close_id) >= 0:\n"
        "    assert _upstream_jinja_str is not None, f'Expected upstream chat_template.jinja via argv[5] (got {_upstream_dir!r}) for <channel|> preflight!'\n"
        "    from halo.data.vlm_render import _decode_message_fields\n"
        "    _mc = raw['train'].data.column('messages')\n"
        "    for _mi in range(len(raw['train'])):\n"
        "        _ml = _mc[_mi].as_py() if hasattr(_mc[_mi], 'as_py') else _mc[_mi]\n"
        "        for _msg in (_ml or []):\n"
        "            if str((_msg or {}).get('role') or '') == 'assistant':\n"
        "                continue\n"
        "            _ct = (_msg or {}).get('content')\n"
        "            _pts = [_ct] if isinstance(_ct, str) else ([str(_p.get('text') or '') for _p in _ct if isinstance(_p, dict) and _p.get('text')] if isinstance(_ct, list) else [])\n"
        "            for _pt in _pts:\n"
        "                if '<channel|>' in _pt or int(_ch_close_id) in tokenizer.encode(_pt, add_special_tokens=False):\n"
        "                    _non_asst_ch_hits += 1\n"
        "    assert _non_asst_ch_hits == 0, f'Found {_non_asst_ch_hits} non-assistant message(s) containing <channel|>!'\n"
        "    for _r_row, _ids, _lbl in zip([row_1, row_0], b_mix['input_ids'], b_mix['labels']):\n"
        "        _sup = [int(_t) for _t, _l in zip(_ids.tolist(), _lbl.tolist()) if int(_l) != -100]\n"
        "        assert _sup and _sup[0] == int(_ch_close_id) and len(_sup) >= 3, f'Bad <channel|> supervised span: {_sup[:6]}'\n"
        "        _rm = [{k: v for k, v in _decode_message_fields(_m).items() if v is not None} for _m in (_r_row.get('history') or _r_row.get('messages') or [])]\n"
        "        if len(_rm) >= 2 and _rm[-1].get('role') == 'assistant' and sum(1 for _m in _rm if _m.get('role') == 'assistant') == 1:\n"
        "            _u_p = processor.apply_chat_template(_rm[:-1], chat_template=_upstream_jinja_str, tokenize=False, add_generation_prompt=True, enable_thinking=False)\n"
        "            _t_p = processor.apply_chat_template(_rm, tokenize=False, add_generation_prompt=False, enable_thinking=False)\n"
        "            _u_ids = tokenizer(_u_p, add_special_tokens=False)['input_ids']\n"
        "            _t_ids = tokenizer(_t_p, add_special_tokens=False)['input_ids']\n"
        "            assert _t_ids[:len(_u_ids)] == _u_ids, 'b_mix train prefix != UPSTREAM chat_template.jinja inference prompt!'\n"
        "res = {'preflight_passed': True, 'probe_560_tokens': probe_tokens, 'train_rows': len(train_ds), "
        "'assistant_message_template': sft_args.assistant_message_template, "
        "'non_assistant_channel_close_hits': _non_asst_ch_hits, "
        "'mixed_batch_labels': mix_labels, 'pre_sft_vision_guard': guard}\n"
        "Path(out_json).write_text(json.dumps(res, indent=2) + chr(10), encoding='utf-8')\n"
    )


def execute_remote_pilot_arm(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Execute one complete Pilot Arm (`S` or `H`) inside Halo 1.3.0, uploading diagnostics on failure."""
    t_global = time.perf_counter()
    ws = Path("/workspace")
    run_id = str(spec["run_id"])
    arm = str(spec["arm"]).strip().upper()
    if arm not in ("S", "H"):
        raise ValueError(f"Unsupported arm={arm!r}; expected 'S' or 'H'")

    configured_root = str(spec.get("work_root") or DEFAULT_WORK_ROOT)
    selected_base_root, mount_free_gb = select_best_work_root(configured_root)
    work_root = selected_base_root / run_id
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
    if selected_base_root.as_posix().startswith("/workspace/.pilot_tmp"):
        ws_hf_home = Path("/workspace/.pilot_tmp/hf_cache")
        ws_hf_home.mkdir(parents=True, exist_ok=True)
        (ws_hf_home / "datasets").mkdir(parents=True, exist_ok=True)
        child_env["HF_HOME"] = str(ws_hf_home)
        child_env["HF_DATASETS_CACHE"] = str(ws_hf_home / "datasets")
        child_env["TMPDIR"] = str(work_root / "tmp")
        (work_root / "tmp").mkdir(parents=True, exist_ok=True)

    artifact_repo_id = validate_private_repo_id(str(spec["artifact_repo_id"]))
    artifact_repo_type = str(spec.get("artifact_repo_type") or DEFAULT_ARTIFACT_REPO_TYPE)

    report: dict[str, Any] = {
        "schema_version": "hf-jobs-train-pilot-v1",
        "run_id": run_id,
        "flavor": str(spec.get("flavor", "")),
        "arm": arm,
        "lambdas": list(spec["lambdas"]),
        "primary_lambda": float(spec["primary_lambda"]),
        "pinned_model_id": str(spec["model_id"]),
        "pinned_revision": str(spec["revision"]),
        "artifact_repo_id": artifact_repo_id,
        "artifact_repo_private": True,
        "work_root_selected": str(work_root),
        "mount_free_gb_probe": mount_free_gb,
        "status": "running",
        "stages": {},
    }

    def _save_summary() -> None:
        (reports_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    try:
        return _execute_remote_pilot_arm_body(
            spec=spec,
            t_global=t_global,
            ws=ws,
            run_id=run_id,
            arm=arm,
            work_root=work_root,
            data_root=data_root,
            reports_dir=reports_dir,
            logs_dir=logs_dir,
            ckpt_root=ckpt_root,
            child_env=child_env,
            artifact_repo_id=artifact_repo_id,
            artifact_repo_type=artifact_repo_type,
            report=report,
            _save_summary=_save_summary,
        )
    except Exception as exc:
        secrets = _active_env_secrets(child_env)
        report["status"] = "failed"
        report["error"] = redact_hf_text(f"{type(exc).__name__}: {exc}", secrets)
        report["total_wall_sec"] = round(time.perf_counter() - t_global, 2)
        _save_summary()
        for log_file in logs_dir.glob("*.log"):
            _sanitize_log_file(log_file, child_env)
        diag_stage = work_root / "failed_diagnostics_stage"
        with contextlib.suppress(Exception):
            if diag_stage.exists():
                shutil.rmtree(diag_stage)
            diag_stage.mkdir(parents=True, exist_ok=True)
            if reports_dir.is_dir():
                shutil.copytree(reports_dir, diag_stage / "reports")
            if logs_dir.is_dir():
                shutil.copytree(logs_dir, diag_stage / "logs")
            upload_artifacts_to_private_hf_repo(
                diag_stage,
                repo_id=artifact_repo_id,
                path_in_repo=f"runs/{run_id}_arm_{arm}/failed_diagnostics",
                repo_type=artifact_repo_type,
                commit_message=f"Upload private failed diagnostics for {run_id} (Arm {arm})",
            )
            shutil.rmtree(diag_stage, ignore_errors=True)
        raise


def _execute_remote_pilot_arm_body(
    *,
    spec: Mapping[str, Any],
    t_global: float,
    ws: Path,
    run_id: str,
    arm: str,
    work_root: Path,
    data_root: Path,
    reports_dir: Path,
    logs_dir: Path,
    ckpt_root: Path,
    child_env: dict[str, str],
    artifact_repo_id: str,
    artifact_repo_type: str,
    report: dict[str, Any],
    _save_summary: Any,
) -> dict[str, Any]:

    # 1. Pre-flight GPU VRAM & work disk guard
    gpu_snap = _query_gpu_mem_mb()
    if gpu_snap is None:
        raise RuntimeError("nvidia-smi detected no GPU in HF Jobs container")
    gpu_total_gb = round(gpu_snap[1] / 1024.0, 2)
    disk_free_gb = round(shutil.disk_usage(work_root).free / (1024**3), 2)
    min_vram_gb = float(spec.get("min_vram_gb", DEFAULT_MIN_VRAM_GB))
    min_disk_gb = float(spec.get("min_disk_gb", DEFAULT_MIN_DISK_GB))
    report["hardware"] = {
        "gpu_total_vram_gb": gpu_total_gb,
        "work_disk_free_gb_start": disk_free_gb,
        "min_vram_gb": min_vram_gb,
        "min_disk_gb": min_disk_gb,
    }
    if gpu_total_gb < min_vram_gb:
        raise RuntimeError(f"GPU VRAM {gpu_total_gb} GB is below min_vram_gb={min_vram_gb}")
    if disk_free_gb < min_disk_gb:
        raise RuntimeError(f"Work disk free {disk_free_gb} GB is below min_disk_gb={min_disk_gb}")

    # 2. Stage inputs from container/bucket paths, private hf:// URIs, or Drive IDs
    inputs_cfg = spec["inputs"]
    if arm == "S" and (
        str(inputs_cfg.get("real_anchor", "") or "").strip()
        or str(inputs_cfg.get("real_anchor_gdrive_id", "") or "").strip()
    ):
        raise ValueError("Arm S is pure synthetic and forbids real_anchor input")
    staged: dict[str, Path | None] = {}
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
        staged[key] = _stage_hf_or_local_or_gdrive_input(
            key,
            source=str(inputs_cfg.get(key, "") or ""),
            gdrive_id=str(inputs_cfg.get(f"{key}_gdrive_id", "") or ""),
            dst_dir=data_root / key,
            logs_dir=logs_dir,
            env=child_env,
            expect_dir=expect_dir,
            preferred_names=pref,
        )

    if staged["spatial_train"] is None:
        raise FileNotFoundError("spatial_train input could not be staged")
    if arm == "H" and staged["real_anchor"] is None:
        raise FileNotFoundError("Arm H requires real_anchor input")
    if not spec.get("skip_eval", False) and staged["real_val"] is None:
        raise FileNotFoundError("Evaluation enabled (--skip-eval not set) requires real_val (T-LESS-180) input")
    report["stages"]["validate_staged_images"] = validate_staged_jsonl_images(
        [
            p
            for k, p in staged.items()
            if p is not None
            and k in ("spatial_train", "synth_val", "real_anchor", "real_val", "vqa_ocr", "clean_vqa", "replay_jsonl")
        ]
    )
    report["staged_inputs"] = {k: (str(v) if v is not None else None) for k, v in staged.items()}
    _save_summary()

    # 3. Prepare pinned 560-token Gemma 4 26B snapshot
    configured_model_560 = str(spec.get("model_560_dir") or DEFAULT_MODEL_560_DIR)
    if configured_model_560 == DEFAULT_MODEL_560_DIR and work_root.as_posix().startswith("/workspace/.pilot_tmp"):
        model_560 = Path("/workspace/.pilot_tmp/gemma-4-26B-A4B-it-560")
    else:
        model_560 = Path(configured_model_560)
    prep_json = reports_dir / "01_prepare_560.json"
    report["stages"]["prepare_560"] = _run_stage_cmd(
        [
            sys.executable,
            "gemma_trace/scripts/prepare_model_560.py",
            "--model-id",
            str(spec["model_id"]),
            "--revision",
            str(spec["revision"]),
            "--output-dir",
            str(model_560),
            "--max-soft-tokens",
            str(int(spec["expected_soft_tokens"])),
            "--output-json",
            str(prep_json),
        ],
        logs_dir / "01_prepare_560.log",
        cwd=str(ws),
        env=child_env,
    )
    report["stages"]["prepare_560"]["manifest"] = json.loads(prep_json.read_text(encoding="utf-8"))
    _save_summary()

    # 4. Exact Split Audit <-> general_check.py parity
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
        vqa_ocr_path = select_jsonl_in_dir(vqa_ocr_dir, ("vqa_ocr.jsonl", "vqa_ocr_manifest.jsonl"))

    canonical_gc_jsonl = data_root / "general_check_150_canonical.jsonl"
    gc_export_cmd = [sys.executable, "gemma_trace/eval/general_check.py", "--export-jsonl", str(canonical_gc_jsonl)]
    if vqa_ocr_path is not None:
        gc_export_cmd.extend(["--vqa-ocr-jsonl", str(vqa_ocr_path)])
    report["stages"]["export_general_check"] = _run_stage_cmd(
        gc_export_cmd,
        logs_dir / "02b_export_general_check.log",
        cwd=str(ws),
        env=child_env,
    )
    if staged["general_check"] is not None and (
        _general_check_item_signature(staged["general_check"]) != _general_check_item_signature(canonical_gc_jsonl)
    ):
        raise AssertionError(
            "Staged --general-check JSONL does not match items built by general_check.py with active --vqa-ocr-jsonl"
        )
    gc_export_jsonl = canonical_gc_jsonl

    replay_jsonl = staged["replay_jsonl"]
    if replay_jsonl is None:
        replay_rows = max(5, round(int(spec["train_size"]) * float(spec["replay_ratio"])))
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
            str(int(spec["seed"])),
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

    # 5. Assemble Pilot dataset (`assemble_v45_dataset.py`)
    arm_data_dir = data_root / f"assembled_arm_{arm}"
    assemble_json = reports_dir / f"03_assemble_arm_{arm}.json"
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
        str(int(spec["train_size"])),
        "--dev-size",
        str(int(spec["dev_size"])),
        "--replay-ratio",
        str(float(spec["replay_ratio"])),
        "--t1-ratio",
        str(float(spec["t1_ratio"])),
        "--t2-ratio",
        str(float(spec["t2_ratio"])),
        "--t3-ratio",
        str(float(spec["t3_ratio"])),
        "--max-length",
        str(int(spec["max_length"])),
        "--seed",
        str(int(spec["seed"])),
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
    active_synth_val = (
        staged["synth_val"] if staged["synth_val"] is not None else (arm_data_dir / "synth_dev_300.jsonl")
    )
    _save_summary()

    # 6. Fail-closed zero-leakage firewall (`verify_splits.py`) BEFORE loading 26B weights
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
        str(DEFAULT_PHASH_MAX_HAMMING),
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
        raise AssertionError(f"verify_splits.py FAILED with total_violations={vs_payload.get('total_violations')}")
    report["stages"]["verify_splits"]["report"] = {
        "passed": True,
        "total_violations": 0,
        "pairs_checked_count": vs_payload.get("pairs_checked_count"),
    }
    _save_summary()

    # 7. Resolve Halo 1.3.0 SFT YAML + preflight + strict LM-only LoRA freeze guard
    base_cfg_path = ws / str(spec.get("sft_config_relpath") or SFT_CONFIG_RELPATH)
    sft_cfg = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
    sft_out_dir = ckpt_root / f"sft_arm_{arm}"
    sft_tmpl_dir = work_root / "_gemma4_sft_tmpl"
    sft_model_dir, sft_marker_override, sft_tmpl_info = resolve_sft_model_and_template(
        model_560, sft_tmpl_dir, model_id=str(spec.get("model_id") or PINNED_MODEL_ID)
    )
    if sft_tmpl_info is not None:
        report["stages"]["prepare_gemma4_sft_template"] = sft_tmpl_info
    sft_cfg["model_name_or_path"] = sft_model_dir.as_posix()
    if sft_marker_override is not None:
        sft_cfg["assistant_message_template"] = sft_marker_override
    sft_cfg["dataset"] = [hf_dataset_dir.as_posix()]
    sft_cfg["output_dir"] = sft_out_dir.as_posix()
    sft_cfg["attn_implementation"] = "sdpa"
    sft_cfg["moe_balancing"] = "none"
    sft_cfg["expert_parallel_size"] = 1
    sft_cfg["per_device_train_batch_size"] = int(spec["per_device_train_batch_size"])
    sft_cfg["gradient_accumulation_steps"] = int(spec["gradient_accumulation_steps"])
    sft_cfg["max_length"] = int(spec["max_length"])
    sft_cfg["bf16"] = True
    sft_cfg["gradient_checkpointing"] = True
    sft_cfg["use_peft"] = True
    sft_cfg["lora_target_modules"] = list(ALLOWED_LORA_TARGET_MODULES)
    sft_cfg["seed"] = int(spec["seed"])
    if spec.get("max_steps") is not None:
        sft_cfg["max_steps"] = int(spec["max_steps"])
    resolved_cfg_path = reports_dir / f"resolved_sft_arm_{arm}.yaml"
    resolved_cfg_path.write_text(yaml.safe_dump(sft_cfg, sort_keys=False), encoding="utf-8")

    preflight_json = reports_dir / "05_preflight_and_vision_guard.json"
    report["stages"]["preflight"] = _run_stage_cmd(
        [
            sys.executable,
            "-c",
            _build_preflight_python_snippet(),
            str(sft_model_dir),
            str(hf_dataset_dir),
            str(resolved_cfg_path),
            str(preflight_json),
            str(model_560),
        ],
        logs_dir / "05_preflight.log",
        cwd=str(ws),
        env=child_env,
    )
    report["stages"]["preflight"]["result"] = json.loads(preflight_json.read_text(encoding="utf-8"))
    _save_summary()

    # 8. Launch Halo 1.3.0 SFT (`halo launch sft <resolved_yaml> -n 1`)
    report["stages"]["sft_train"] = _run_stage_cmd(
        ["halo", "launch", "sft", str(resolved_cfg_path), "-n", "1"],
        logs_dir / "06_sft_train.log",
        cwd=str(ws),
        env=child_env,
    )
    _save_summary()

    # 9. Resolve final adapter, purge non-final checkpoints, post-SFT LM-only guard, adapter-check
    if (sft_out_dir / "adapter_model.safetensors").exists():
        final_adapter = sft_out_dir
    else:
        ckpts = sorted(sft_out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        if not ckpts:
            raise FileNotFoundError(f"No trained adapter_model.safetensors found in {sft_out_dir}")
        final_adapter = ckpts[-1]

    for ckpt_dir in sorted(sft_out_dir.glob("checkpoint-*")):
        if ckpt_dir.resolve() != final_adapter.resolve() and ckpt_dir.is_dir():
            shutil.rmtree(ckpt_dir)

    report["stages"]["restore_upstream_adapter_metadata"] = restore_upstream_adapter_metadata(final_adapter, model_560)
    if sft_tmpl_info is not None:
        _remove_dir_without_following_symlinks(sft_tmpl_dir)

    st_mod = __import__("safetensors", fromlist=["safe_open"])
    with st_mod.safe_open(str(final_adapter / "adapter_model.safetensors"), framework="pt", device="cpu") as sf:
        saved_adapter_keys = list(sf.keys())
    report["stages"]["post_sft_vision_guard"] = validate_trainable_parameter_names(saved_adapter_keys)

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
            str(int(spec["expected_soft_tokens"])),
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

    # 9b. Early PRIVATE HF upload of trained LoRA adapter BEFORE WiSE-FT/eval sweep!
    early_stage_dir = _stage_compact_upload_dir(
        work_root / "early_upload_stage",
        final_adapter=final_adapter,
        reports_dir=reports_dir,
        logs_dir=logs_dir,
    )
    report["stages"]["early_private_upload"] = upload_artifacts_to_private_hf_repo(
        early_stage_dir,
        repo_id=artifact_repo_id,
        path_in_repo=f"runs/{run_id}_arm_{arm}/early_adapter",
        repo_type=artifact_repo_type,
        commit_message=f"Early private LoRA adapter backup for {run_id} (Arm {arm})",
    )
    shutil.rmtree(early_stage_dir, ignore_errors=True)
    _save_summary()

    # 10. Streaming PEFT merge + processor copy + frozen vision-hash + untouched-shard deduplication
    merged_dir = work_root / "tmp_merged"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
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

    # 11. Full 3-point Base Frontier (`P0`, `P1`, `P1_think` @ 1120) + matched 560-soft-token baselines
    base_profiles = tuple(spec.get("base_profiles") or BASE_FRONTIER_PROFILES)
    include_p1_think_560 = bool(spec.get("include_p1_think_560", True))
    base_token_manifest = build_base_frontier_soft_token_manifest(
        base_profiles,
        expected_soft_tokens=int(spec["expected_soft_tokens"]),
        p1_think_soft_tokens=int(spec.get("p1_think_soft_tokens", P1_THINK_SOFT_TOKENS)),
        include_p1_think_matched_560=include_p1_think_560,
    )
    report["base_frontier_token_budgets"] = base_token_manifest
    base_matched_560_synth: dict[str, str] = {}
    base_matched_560_real: dict[str, str] = {}
    base_high_res_synth: dict[str, str] = {}
    base_high_res_real: dict[str, str] = {}
    base_gen_json = reports_dir / "09_eval_base_general_check.json"
    base_synth_by_prof: dict[str, Path] = {}
    base_real_by_prof: dict[str, Path] = {}
    reuse_base_dir = staged["reuse_base"]
    if reuse_base_dir is not None:
        reused_sources: dict[str, Path] = {}
        cand_gen = sorted(reuse_base_dir.rglob("09_eval_base_general_check.json"))
        if len(cand_gen) > 1:
            raise ValueError(f"Ambiguous multiple Base general_check JSONs under {reuse_base_dir}")
        if cand_gen:
            reused_sources["general_check"] = cand_gen[0]
        for prof in base_profiles:
            cand_rv = sorted(reuse_base_dir.rglob(f"09_eval_base_{prof}_real_val.json"))
            if len(cand_rv) > 1:
                raise ValueError(f"Ambiguous multiple Base {prof} real_val JSONs under {reuse_base_dir}")
            if cand_rv:
                reused_sources[f"real_{prof}"] = cand_rv[0]
            cand_sv = sorted(reuse_base_dir.rglob(f"09_eval_base_{prof}_synth_val.json")) or sorted(
                reuse_base_dir.rglob(f"09_eval_base_{prof}_synthdev300.json")
            )
            if len(cand_sv) > 1:
                raise ValueError(f"Ambiguous multiple Base {prof} synth_val JSONs under {reuse_base_dir}")
            if cand_sv and spec.get("reuse_base_synth_val", False):
                reused_sources[f"synth_{prof}"] = cand_sv[0]
        _verify_consistent_report_source(reused_sources, "reused_base_frontier")
        if "general_check" in reused_sources:
            _verify_reused_eval_item_parity(reused_sources["general_check"], gc_export_jsonl, "general_check")
            shutil.copy2(reused_sources["general_check"], base_gen_json)
        for prof in base_profiles:
            if f"real_{prof}" in reused_sources:
                if staged["real_val"] is not None:
                    _verify_reused_eval_item_parity(
                        reused_sources[f"real_{prof}"], staged["real_val"], f"real_val_{prof}"
                    )
                dst_rv = reports_dir / f"09_eval_base_{prof}_real_val.json"
                shutil.copy2(reused_sources[f"real_{prof}"], dst_rv)
                base_real_by_prof[prof] = dst_rv
            if f"synth_{prof}" in reused_sources:
                _verify_reused_eval_item_parity(reused_sources[f"synth_{prof}"], active_synth_val, f"synth_val_{prof}")
                dst_sv = reports_dir / f"09_eval_base_{prof}_synth_val.json"
                shutil.copy2(reused_sources[f"synth_{prof}"], dst_sv)
                base_synth_by_prof[prof] = dst_sv

    def _checkpoint_reports(stage_tag: str) -> dict[str, Any]:
        ckpt_stage = work_root / f"ckpt_upload_{stage_tag}"
        if ckpt_stage.exists():
            shutil.rmtree(ckpt_stage)
        ckpt_stage.mkdir(parents=True, exist_ok=True)
        try:
            _save_summary()
            if reports_dir.is_dir():
                shutil.copytree(reports_dir, ckpt_stage / "reports")
            return upload_artifacts_to_private_hf_repo(
                ckpt_stage,
                repo_id=artifact_repo_id,
                path_in_repo=f"runs/{run_id}_arm_{arm}/checkpoints/{stage_tag}",
                repo_type=artifact_repo_type,
                commit_message=f"Checkpoint {stage_tag} for {run_id} (Arm {arm})",
            )
        finally:
            shutil.rmtree(ckpt_stage, ignore_errors=True)

    if not spec.get("skip_eval", False):
        if not base_gen_json.exists():
            gc_base_cmd = [
                sys.executable,
                "gemma_trace/eval/general_check.py",
                "--model",
                str(model_560),
                "--processor",
                str(model_560),
                "--expected-soft-tokens",
                str(int(spec["expected_soft_tokens"])),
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
                int(spec.get("p1_think_soft_tokens", P1_THINK_SOFT_TOKENS))
                if prof == "P1_think"
                else int(spec["expected_soft_tokens"])
            )
            if prof not in base_synth_by_prof:
                out_sv = reports_dir / f"09_eval_base_{prof}_synth_val.json"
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
                report["stages"][f"eval_base_{prof}_synth"] = _run_stage_cmd(
                    sv_cmd,
                    logs_dir / f"09_eval_base_{prof}_synth.log",
                    cwd=str(ws),
                    env=child_env,
                )
                base_synth_by_prof[prof] = out_sv

            if staged["real_val"] is not None and prof not in base_real_by_prof:
                out_rv = reports_dir / f"09_eval_base_{prof}_real_val.json"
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
                report["stages"][f"eval_base_{prof}_real_val"] = _run_stage_cmd(
                    rv_cmd,
                    logs_dir / f"09_eval_base_{prof}_real_val.log",
                    cwd=str(ws),
                    env=child_env,
                )
                base_real_by_prof[prof] = out_rv
            if prof == "P1_think" and prof_soft_tokens != int(spec["expected_soft_tokens"]):
                base_high_res_synth[prof] = str(base_synth_by_prof[prof])
                if prof in base_real_by_prof:
                    base_high_res_real[prof] = str(base_real_by_prof[prof])
            else:
                base_matched_560_synth[prof] = str(base_synth_by_prof[prof])
                if prof in base_real_by_prof:
                    base_matched_560_real[prof] = str(base_real_by_prof[prof])

        for mkey in base_token_manifest["matched_560_profiles"]:
            if mkey in base_profiles:
                continue
            m_cfg = base_token_manifest["profiles"][mkey]
            out_m_sv = reports_dir / f"09_eval_base_{mkey}_synth_val.json"
            if not out_m_sv.exists():
                report["stages"][f"eval_base_{mkey}_synth"] = _run_stage_cmd(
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
                    logs_dir / f"09_eval_base_{mkey}_synth.log",
                    cwd=str(ws),
                    env=child_env,
                )
            base_matched_560_synth[mkey] = str(out_m_sv)
            if staged["real_val"] is not None:
                out_m_rv = reports_dir / f"09_eval_base_{mkey}_real_val.json"
                if not out_m_rv.exists():
                    report["stages"][f"eval_base_{mkey}_real_val"] = _run_stage_cmd(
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
                        logs_dir / f"09_eval_base_{mkey}_real_val.log",
                        cwd=str(ws),
                        env=child_env,
                    )
                base_matched_560_real[mkey] = str(out_m_rv)

        report["stages"]["base_frontier_summary"] = {
            "ft_soft_tokens": int(spec["expected_soft_tokens"]),
            "matched_560_baselines": {"synth": base_matched_560_synth, "real_val": base_matched_560_real},
            "high_res_ceiling_baselines": {"synth": base_high_res_synth, "real_val": base_high_res_real},
        }
        report["stages"]["checkpoint_after_base_eval"] = _checkpoint_reports("after_base_eval")
        _save_summary()

    # 12. Low-disk sequential WiSE-FT sweep + honest Arm S vs Arm H gating + canonical winner export
    arm_s_canon = (
        _resolve_arm_s_canonical_reports(staged["arm_s_results"]) if staged["arm_s_results"] is not None else None
    )
    wise_tmp_root = work_root / "tmp_wise_ft"
    wise_tmp_root.mkdir(parents=True, exist_ok=True)
    ordered_lambdas = _order_lambdas_low_disk([float(x) for x in spec["lambdas"]])
    sweep_results: dict[str, Any] = {}
    best_gate_by_lam: dict[str, dict[str, Any]] = {}
    best_profile_by_lam: dict[str, str] = {}
    best_paths_by_lam: dict[str, dict[str, Path | None]] = {}

    for lam in ordered_lambdas:
        tag = format_lambda_tag(lam)
        lam_key = str(lam)
        is_one = math.isclose(lam, 1.0, abs_tol=1.0e-9)
        lam_dir = merged_dir if is_one else (wise_tmp_root / f"wise_ft_lam_{tag}")
        lam_entry: dict[str, Any] = {"lambda": lam, "aliased_to_merged_dir": is_one}

        try:
            if not is_one:
                lam_manifest_json = reports_dir / f"08_wise_ft_lam_{tag}.json"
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
                        str(int(spec["expected_soft_tokens"])),
                        "--output-json",
                        str(lam_manifest_json),
                    ],
                    logs_dir / f"08_wise_ft_lam_{tag}.log",
                    cwd=str(ws),
                    env=child_env,
                )
                lam_vh_json = reports_dir / f"08_wise_ft_vh_{tag}.json"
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
                    logs_dir / f"08_wise_ft_vh_{tag}.log",
                    cwd=str(ws),
                    env=child_env,
                )

            if not spec.get("skip_eval", False):
                ft_gen_json = reports_dir / f"10_eval_ft_lam_{tag}_general_check.json"
                gc_ft_cmd = [
                    sys.executable,
                    "gemma_trace/eval/general_check.py",
                    "--model",
                    str(lam_dir),
                    "--processor",
                    str(lam_dir),
                    "--expected-soft-tokens",
                    str(int(spec["expected_soft_tokens"])),
                    "--output-json",
                    str(ft_gen_json),
                ]
                if vqa_ocr_path is not None:
                    gc_ft_cmd.extend(["--vqa-ocr-jsonl", str(vqa_ocr_path)])
                lam_entry["general_check"] = _run_stage_cmd(
                    gc_ft_cmd,
                    logs_dir / f"10_eval_ft_lam_{tag}_general_check.log",
                    cwd=str(ws),
                    env=child_env,
                )

                prof_candidates: dict[str, dict[str, Any]] = {}
                prof_paths: dict[str, dict[str, Path | None]] = {}
                for prof in ("P0", "P1"):
                    ft_sv_json = reports_dir / f"10_eval_ft_lam_{tag}_{prof}_synth_val.json"
                    lam_entry[f"eval_{prof}_synth"] = _run_stage_cmd(
                        [
                            sys.executable,
                            "gemma_trace/eval/eval_trace.py",
                            "--model",
                            str(lam_dir),
                            "--processor",
                            str(lam_dir),
                            "--expected-soft-tokens",
                            str(int(spec["expected_soft_tokens"])),
                            "--prompt-profile",
                            prof,
                            "--eval-jsonl",
                            str(active_synth_val),
                            "--output-json",
                            str(ft_sv_json),
                        ],
                        logs_dir / f"10_eval_ft_lam_{tag}_{prof}_synth.log",
                        cwd=str(ws),
                        env=child_env,
                    )
                    ft_rv_json = reports_dir / f"10_eval_ft_lam_{tag}_{prof}_real_val.json"
                    lam_entry[f"eval_{prof}_real_val"] = _run_stage_cmd(
                        [
                            sys.executable,
                            "gemma_trace/eval/eval_trace.py",
                            "--model",
                            str(lam_dir),
                            "--processor",
                            str(lam_dir),
                            "--expected-soft-tokens",
                            str(int(spec["expected_soft_tokens"])),
                            "--prompt-profile",
                            prof,
                            "--eval-jsonl",
                            str(staged["real_val"]),
                            "--closed-loop",
                            "--output-json",
                            str(ft_rv_json),
                        ],
                        logs_dir / f"10_eval_ft_lam_{tag}_{prof}_real_val.log",
                        cwd=str(ws),
                        env=child_env,
                    )

                    gate_json = reports_dir / f"11_v5_pilot_gate_lam_{tag}_{prof}.json"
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
                        lam_entry[f"v5_pilot_gate_{prof}"] = _run_stage_cmd(
                            gate_cmd,
                            logs_dir / f"11_v5_pilot_gate_lam_{tag}_{prof}.log",
                            cwd=str(ws),
                            env=child_env,
                        )
                        gate_obj = json.loads(gate_json.read_text(encoding="utf-8"))
                        lam_entry[f"v5_pilot_gate_{prof}_result"] = gate_obj
                        prof_candidates[prof] = gate_obj
                        prof_paths[prof] = {
                            "synth": ft_sv_json,
                            "real": ft_rv_json,
                            "general": ft_gen_json,
                            "gate": gate_json,
                        }
                    elif arm_s_canon is not None:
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
                        lam_entry[f"v5_pilot_gate_{prof}"] = _run_stage_cmd(
                            gate_cmd,
                            logs_dir / f"11_v5_pilot_gate_lam_{tag}_{prof}.log",
                            cwd=str(ws),
                            env=child_env,
                        )
                        gate_obj = json.loads(gate_json.read_text(encoding="utf-8"))
                        lam_entry[f"v5_pilot_gate_{prof}_result"] = gate_obj
                        prof_candidates[prof] = gate_obj
                        prof_paths[prof] = {
                            "synth": ft_sv_json,
                            "real": ft_rv_json,
                            "general": ft_gen_json,
                            "gate": gate_json,
                        }
                    else:
                        # Standalone Arm H (no Arm S yet): run identical single-arm --v5-pilot-gate guardrails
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
                        lam_entry[f"v5_pilot_gate_{prof}"] = _run_stage_cmd(
                            gate_cmd,
                            logs_dir / f"11_v5_pilot_gate_lam_{tag}_{prof}.log",
                            cwd=str(ws),
                            env=child_env,
                        )
                        raw_gate_obj = json.loads(gate_json.read_text(encoding="utf-8"))
                        cand = wrap_standalone_arm_h_gate_report(raw_gate_obj)
                        gate_json.write_text(json.dumps(cand, indent=2) + "\n", encoding="utf-8")
                        lam_entry[f"v5_pilot_gate_{prof}_result"] = cand
                        prof_candidates[prof] = cand
                        prof_paths[prof] = {
                            "synth": ft_sv_json,
                            "real": ft_rv_json,
                            "general": ft_gen_json,
                            "gate": gate_json,
                        }

                select_on = str(spec.get("select_on") or "synth_val_only")
                prereg_prof = str(spec.get("preregistered_profile") or "P1")
                if select_on == "synth_val_only" and prereg_prof in prof_candidates:
                    chosen_prof = prereg_prof
                else:
                    chosen_prof = select_best_wise_ft_candidate(prof_candidates, arm=arm, select_on=select_on) or "P1"
                diag_prof = (
                    select_best_wise_ft_candidate(prof_candidates, arm=arm, select_on="real_val_gate") or chosen_prof
                )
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
        report["stages"]["wise_ft_sweep"] = sweep_results
        if not spec.get("skip_eval", False):
            lam_entry["checkpoint_upload"] = _checkpoint_reports(f"after_wise_ft_lam_{tag}")
        _save_summary()

    run_final_status = "completed"
    if not spec.get("skip_eval", False) and best_gate_by_lam:
        select_on = str(spec.get("select_on") or "synth_val_only")
        best_lam = select_best_wise_ft_candidate(best_gate_by_lam, arm=arm, select_on=select_on)
        diag_real_best_lam = select_best_wise_ft_candidate(best_gate_by_lam, arm=arm, select_on="real_val_gate")
        report["selection_policy"] = select_on
        report["preregistered_profile"] = str(spec.get("preregistered_profile") or "P1")
        report["tless_real_val_diagnostic_only"] = select_on == "synth_val_only"
        report["diagnostic_real_val_best_lambda"] = diag_real_best_lam
        if best_lam is not None:
            win_prof = best_profile_by_lam[best_lam]
            win_paths = best_paths_by_lam[best_lam]
            win_gate = best_gate_by_lam[best_lam]
            any_qualifying = any(is_qualifying_wise_ft_candidate(rep, arm=arm) for rep in best_gate_by_lam.values())
            if win_paths["synth"] is not None:
                shutil.copy2(win_paths["synth"], reports_dir / f"best_arm_{arm}_synth_val.json")
            if win_paths["real"] is not None:
                shutil.copy2(win_paths["real"], reports_dir / f"best_arm_{arm}_real_val.json")
            if win_paths["general"] is not None:
                shutil.copy2(win_paths["general"], reports_dir / f"best_arm_{arm}_general_check.json")
            if win_paths.get("gate") is not None and win_paths["gate"].exists():
                shutil.copy2(win_paths["gate"], reports_dir / f"best_arm_{arm}_v5_pilot_gate.json")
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
                report["pilot_gate_status"] = (
                    "paired_arm_s_vs_arm_h" if (arm == "H" and arm_s_canon is not None) else "evaluated_arm_s"
                )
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

    for heavy_dir in (wise_tmp_root, merged_dir):
        if heavy_dir.exists():
            shutil.rmtree(heavy_dir)

    report["stages"]["wise_ft_sweep"] = sweep_results
    report["primary_lambda_comparison"] = extract_primary_lambda_comparison(
        sweep_results, primary_lambda=float(spec["primary_lambda"])
    )
    report["status"] = run_final_status
    report["total_wall_sec"] = round(time.perf_counter() - t_global, 2)
    report["work_disk_free_gb_end"] = round(shutil.disk_usage(work_root).free / (1024**3), 2)
    _save_summary()

    # 13. Final upload of compact reports + sanitized logs + trained LoRA adapter to PRIVATE HF repo!
    final_stage_dir = _stage_compact_upload_dir(
        work_root / "final_upload_stage",
        final_adapter=final_adapter,
        reports_dir=reports_dir,
        logs_dir=logs_dir,
    )
    report["stages"]["final_private_upload"] = upload_artifacts_to_private_hf_repo(
        final_stage_dir,
        repo_id=artifact_repo_id,
        path_in_repo=f"runs/{run_id}_arm_{arm}",
        repo_type=artifact_repo_type,
        commit_message=f"Final private pilot artifacts for {run_id} (Arm {arm})",
    )
    shutil.rmtree(final_stage_dir, ignore_errors=True)
    _save_summary()

    sys.stdout.write(HF_JOBS_PILOT_MARKER + json.dumps(report, sort_keys=True) + "\n")
    sys.stdout.flush()
    return report


def _build_inputs_from_args(args: argparse.Namespace) -> HFJobsInputSources:
    return HFJobsInputSources(
        spatial_train=str(args.spatial_train or ""),
        spatial_train_gdrive_id=str(args.spatial_train_gdrive_id or ""),
        synth_val=str(args.synth_val or ""),
        synth_val_gdrive_id=str(args.synth_val_gdrive_id or ""),
        real_anchor=str(args.real_anchor or ""),
        real_anchor_gdrive_id=str(args.real_anchor_gdrive_id or ""),
        real_val=str(args.real_val or ""),
        real_val_gdrive_id=str(args.real_val_gdrive_id or ""),
        vqa_ocr=str(args.vqa_ocr or ""),
        vqa_ocr_gdrive_id=str(args.vqa_ocr_gdrive_id or ""),
        clean_vqa=str(args.clean_vqa or ""),
        clean_vqa_gdrive_id=str(args.clean_vqa_gdrive_id or ""),
        replay_jsonl=str(args.replay_jsonl or ""),
        replay_jsonl_gdrive_id=str(args.replay_jsonl_gdrive_id or ""),
        general_check=str(args.general_check or ""),
        general_check_gdrive_id=str(args.general_check_gdrive_id or ""),
        reuse_base=str(args.reuse_base or ""),
        reuse_base_gdrive_id=str(args.reuse_base_gdrive_id or ""),
        arm_s_results=str(args.arm_s_results or ""),
        arm_s_results_gdrive_id=str(args.arm_s_results_gdrive_id or ""),
    )


def run_hf_jobs_submit(
    args: argparse.Namespace,
    *,
    repo_root: Path,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate spec, strip inherited read-only `HF_TOKEN`, and submit (or dry-run) an HF Job."""
    flavor = str(args.flavor).strip()
    image = resolve_flavor_image(flavor, str(args.image or ""))
    flavor_info = FLAVOR_SPECS[flavor]
    artifact_repo_id = validate_private_repo_id(str(args.artifact_repo_id))
    extra_volume_targets = extract_volume_hf_targets(tuple(args.volume or ()))

    if args.mode == "smoke-probe":
        remote_spec: dict[str, Any] = {
            "run_id": args.run_id,
            "flavor": flavor,
            "min_vram_gb": float(args.min_vram_gb),
            "min_disk_gb": float(args.min_disk_gb),
            "output_mount": str(args.output_mount),
            "artifact_repo_id": artifact_repo_id if args.upload_probe_to_repo else "",
            "artifact_repo_type": str(args.artifact_repo_type),
        }
        internal_mode = "smoke-probe"
        job_name = f"gt-v5-probe-{flavor}-{args.run_id[-12:]}"
    else:
        arm = str(args.arm).strip().upper()
        if arm not in ("S", "H"):
            raise ValueError(f"Unsupported --arm {arm!r}; expected 'S' or 'H'")
        lambdas = parse_wise_ft_lambdas(args.lambdas, primary=float(args.primary_lambda))
        inputs = _build_inputs_from_args(args)
        if not inputs.has_source("spatial_train"):
            raise ValueError("--mode pilot-arm requires --spatial-train or --spatial-train-gdrive-id")
        if arm == "S" and inputs.has_source("real_anchor"):
            raise ValueError(
                "--arm S is pure synthetic and forbids --real-anchor / --real-anchor-gdrive-id "
                "(use --arm H to include real HB/LM anchors)"
            )
        if arm == "H" and not inputs.has_source("real_anchor"):
            raise ValueError("--arm H requires --real-anchor or --real-anchor-gdrive-id (certified HB/LM anchor)")
        if not args.skip_eval and not inputs.has_source("real_val"):
            raise ValueError(
                "--mode pilot-arm with evaluation enabled requires --real-val or --real-val-gdrive-id "
                "(T-LESS-180); pass --skip-eval only for training-only smoke runs"
            )

        per_dev_bs = (
            int(args.per_device_train_batch_size)
            if args.per_device_train_batch_size is not None
            else int(flavor_info["default_per_device_batch_size"])
        )
        grad_accum = (
            int(args.gradient_accumulation_steps)
            if args.gradient_accumulation_steps is not None
            else int(flavor_info["default_grad_accum"])
        )
        remote_spec = {
            "run_id": args.run_id,
            "flavor": flavor,
            "arm": arm,
            "model_id": PINNED_MODEL_ID,
            "revision": PINNED_REVISION,
            "expected_soft_tokens": EXPECTED_SOFT_TOKENS,
            "p1_think_soft_tokens": P1_THINK_SOFT_TOKENS,
            "include_p1_think_560": bool(getattr(args, "include_p1_think_560", True)),
            "base_profiles": list(BASE_FRONTIER_PROFILES),
            "sft_config_relpath": SFT_CONFIG_RELPATH,
            "work_root": DEFAULT_WORK_ROOT,
            "model_560_dir": DEFAULT_MODEL_560_DIR,
            "min_vram_gb": float(args.min_vram_gb),
            "min_disk_gb": float(args.min_disk_gb),
            "train_size": int(args.train_size),
            "dev_size": int(args.dev_size),
            "replay_ratio": float(args.replay_ratio),
            "t1_ratio": float(args.t1_ratio),
            "t2_ratio": float(args.t2_ratio),
            "t3_ratio": float(args.t3_ratio),
            "seed": int(args.seed),
            "per_device_train_batch_size": per_dev_bs,
            "gradient_accumulation_steps": grad_accum,
            "max_length": int(args.max_length),
            "max_steps": int(args.max_steps) if args.max_steps is not None else None,
            "lambdas": list(lambdas),
            "primary_lambda": float(args.primary_lambda),
            "select_on": str(getattr(args, "select_on", "synth_val_only")),
            "preregistered_profile": str(getattr(args, "preregistered_profile", "P1")),
            "skip_eval": bool(args.skip_eval),
            "reuse_base_synth_val": bool(args.reuse_base_synth_val),
            "artifact_repo_id": artifact_repo_id,
            "artifact_repo_type": str(args.artifact_repo_type),
            "inputs": asdict(inputs),
        }
        internal_mode = "pilot-arm"
        job_name = f"gt-v5-arm{arm.lower()}-{flavor}-{args.run_id[-12:]}"

    spec_b64 = encode_spec_b64(remote_spec)
    remote_shell = build_remote_bootstrap_shell(internal_mode=internal_mode, spec_b64=spec_b64)
    explicit_tok = str(args.hf_jobs_token or "").strip()
    sub_env = build_hf_jobs_subprocess_env(base_env, hf_jobs_token=explicit_tok)
    secrets_to_redact = [explicit_tok] if explicit_tok else []

    if args.dry_run:
        preview_cmd = build_hf_jobs_run_cmd(
            flavor=flavor,
            image=image,
            job_name=job_name,
            timeout=str(args.timeout),
            remote_shell=remote_shell,
            dry_run=True,
            detach=False,
            namespace=str(args.namespace or ""),
            bucket_user=str(args.user or "") if str(args.bucket or "").strip() else "",
            bucket_name=str(args.bucket or ""),
            output_mount=str(args.output_mount),
            extra_volumes=tuple(args.volume or ()),
            pass_env_secret_name=bool(explicit_tok),
            secrets_file=None if explicit_tok else Path("<ephemeral_secrets_file>"),
        )
        return {
            "mode": args.mode,
            "dry_run": True,
            "run_id": args.run_id,
            "flavor": flavor,
            "flavor_spec": flavor_info,
            "image": image,
            "job_name": job_name,
            "artifact_repo_id": artifact_repo_id,
            "artifact_repo_type": str(args.artifact_repo_type),
            "artifact_repo_private": True,
            "inherited_hf_token_stripped": not bool(explicit_tok),
            "auth_mode": "explicit_hf_jobs_token" if explicit_tok else "stored_hf_oauth",
            "command_chars": len(" ".join(preview_cmd)),
            "command_preview": redact_hf_cli_args(preview_cmd, secrets_to_redact),
            "remote_spec": remote_spec,
        }

    # Resolve container token strictly from explicit --hf-jobs-token or stored HF CLI cache (NEVER read-only env!).
    container_tok = explicit_tok or _read_stored_hf_cli_token()
    if not container_tok:
        raise RuntimeError(
            "No authenticated HF Jobs token found (run `hf auth login` or pass --hf-jobs-token); "
            "refusing to launch an unauthenticated paid GPU job that will 401 on gated Gemma 4"
        )
    if container_tok not in secrets_to_redact:
        secrets_to_redact.append(container_tok)

    # Verify private bucket/repo privacy on `{ns}/jobs-artifacts`, optional `--bucket`, AND EVERY `--volume` mount!
    hub_mod = importlib.import_module("huggingface_hub")
    hf_api = hub_mod.HfApi(token=container_tok)
    bucket_ns = str(args.namespace or "").strip() or str(args.user or "").strip() or DEFAULT_HF_USER
    verified_buckets: list[dict[str, Any]] = [
        verify_private_hf_bucket(f"{bucket_ns}/jobs-artifacts", hf_api=hf_api),
    ]
    seen_buckets: set[str] = {f"{bucket_ns}/jobs-artifacts"}
    if str(args.bucket or "").strip():
        bucket_owner = str(args.user or "").strip() or bucket_ns
        b_id = f"{bucket_owner}/{str(args.bucket).strip()}"
        if b_id not in seen_buckets:
            verified_buckets.append(verify_private_hf_bucket(b_id, hf_api=hf_api))
            seen_buckets.add(b_id)
    for vol_kind, vol_target_id in extra_volume_targets:
        if vol_kind == "bucket":
            if vol_target_id not in seen_buckets:
                verified_buckets.append(verify_private_hf_bucket(vol_target_id, hf_api=hf_api))
                seen_buckets.add(vol_target_id)
        else:
            info = hf_api.repo_info(repo_id=vol_target_id, repo_type=vol_kind)
            if getattr(info, "private", None) is not True:
                raise RuntimeError(
                    f"Refusing to mount PUBLIC Hugging Face {vol_kind} {vol_target_id!r} via --volume; "
                    "repo MUST have private=True!"
                )

    effective_submit_timeout = float(args.submit_timeout_sec)
    if not args.detach:
        effective_submit_timeout = max(effective_submit_timeout, parse_duration_to_seconds(str(args.timeout)) + 300.0)

    tmp_secrets_path: Path | None = None
    try:
        fd, raw_path = tempfile.mkstemp(prefix="hf_jobs_sec_", suffix=".env")
        tmp_secrets_path = Path(raw_path)
        with os.fdopen(fd, "w", encoding="utf-8") as sf:
            sf.write(f"HF_TOKEN={container_tok}\n")
        with contextlib.suppress(OSError):
            os.chmod(tmp_secrets_path, 0o600)

        cmd = build_hf_jobs_run_cmd(
            flavor=flavor,
            image=image,
            job_name=job_name,
            timeout=str(args.timeout),
            remote_shell=remote_shell,
            dry_run=False,
            detach=bool(args.detach),
            namespace=str(args.namespace or ""),
            bucket_user=str(args.user or "") if str(args.bucket or "").strip() else "",
            bucket_name=str(args.bucket or ""),
            output_mount=str(args.output_mount),
            extra_volumes=tuple(args.volume or ()),
            secrets_file=tmp_secrets_path,
        )
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=effective_submit_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise subprocess.TimeoutExpired(
                cmd=redact_hf_cli_args(cmd, secrets_to_redact),
                timeout=exc.timeout,
                output=redact_hf_text(str(exc.output or ""), secrets_to_redact),
                stderr=redact_hf_text(str(exc.stderr or ""), secrets_to_redact),
            ) from None

        stdout_clean = redact_hf_text(proc.stdout or "", secrets_to_redact)
        stderr_clean = redact_hf_text(proc.stderr or "", secrets_to_redact)
        if proc.returncode != 0:
            raise RuntimeError(
                f"hf jobs run exited {proc.returncode} for args {redact_hf_cli_args(cmd[:14], secrets_to_redact)}:\n"
                f"STDOUT:\n{stdout_clean[-2000:]}\nSTDERR:\n{stderr_clean[-2000:]}"
            )
        return {
            "mode": args.mode,
            "dry_run": False,
            "run_id": args.run_id,
            "flavor": flavor,
            "image": image,
            "job_name": job_name,
            "artifact_repo_id": artifact_repo_id,
            "artifact_repo_private": True,
            "verified_private_buckets": verified_buckets,
            "stdout": stdout_clean.strip(),
            "stderr": stderr_clean.strip(),
        }
    finally:
        if tmp_secrets_path is not None:
            tmp_secrets_path.unlink(missing_ok=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the HF Jobs Halo 1.3.0 Pilot Training & Eval runner."""
    parser = argparse.ArgumentParser(
        description="HF Jobs (rtx-pro-6000 / h200 / a100-large) Halo 1.3.0 Pilot Training, WiSE-FT & Eval Runner."
    )
    parser.add_argument("--mode", choices=("smoke-probe", "pilot-arm", "pilot-gate"), default="pilot-arm")
    parser.add_argument("--internal-exec-mode", choices=("smoke-probe", "pilot-arm"), default=None)
    parser.add_argument("--internal-spec-b64", default="")
    parser.add_argument("--run-id", default="", help="Unique run identifier (auto-generated if omitted).")
    parser.add_argument("--flavor", choices=tuple(FLAVOR_SPECS), default=DEFAULT_FLAVOR)
    parser.add_argument("--image", default="", help="Optional Docker image override (defaults by flavor).")
    parser.add_argument("--user", default=DEFAULT_HF_USER, help="HF username owning optional Storage Bucket.")
    parser.add_argument("--bucket", default="", help="Optional private HF bucket name mounted at --output-mount.")
    parser.add_argument("--output-mount", default=DEFAULT_OUTPUT_MOUNT)
    parser.add_argument("--namespace", default="", help="Optional HF org namespace for compute billing.")
    parser.add_argument("--timeout", default=DEFAULT_JOB_TIMEOUT)
    parser.add_argument("--detach", action="store_true", default=True)
    parser.add_argument("--no-detach", dest="detach", action="store_false")
    parser.add_argument("--volume", action="append", default=[], help="Additional repeatable `-v` volume mounts.")
    parser.add_argument(
        "--artifact-repo-id",
        default=f"{DEFAULT_HF_USER}/gemma-trace-v5-pilot-artifacts",
        help="Target PRIVATE HF Hub repo ID (`owner/repo`; NEVER public!).",
    )
    parser.add_argument("--artifact-repo-type", choices=("dataset", "model"), default=DEFAULT_ARTIFACT_REPO_TYPE)
    parser.add_argument("--upload-probe-to-repo", action="store_true")
    parser.add_argument(
        "--hf-jobs-token",
        default="",
        help="Optional explicit HF token with job.write+repo.write (omitting strips env HF_TOKEN to use stored OAuth).",
    )
    parser.add_argument("--min-vram-gb", type=float, default=DEFAULT_MIN_VRAM_GB)
    parser.add_argument("--min-disk-gb", type=float, default=DEFAULT_MIN_DISK_GB)
    parser.add_argument("--arm", choices=("S", "H"), default="S", help="Pilot arm: S (Synth-only) or H (Hybrid).")
    parser.add_argument("--train-size", type=int, default=2000)
    parser.add_argument("--dev-size", type=int, default=300)
    parser.add_argument("--replay-ratio", type=float, default=0.20)
    parser.add_argument("--t1-ratio", type=float, default=0.40)
    parser.add_argument("--t2-ratio", type=float, default=0.25)
    parser.add_argument("--t3-ratio", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-device-train-batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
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
    parser.add_argument("--reuse-base-synth-val", action="store_true")
    p1t560_grp = parser.add_mutually_exclusive_group()
    p1t560_grp.add_argument("--include-p1-think-560", dest="include_p1_think_560", action="store_true")
    p1t560_grp.add_argument("--no-p1-think-560", dest="include_p1_think_560", action="store_false")
    parser.set_defaults(include_p1_think_560=True)

    # Input sources: container/bucket paths, private `hf://` URIs, or Google Drive IDs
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
        parser.add_argument(f"--{prefix}", default="")
        parser.add_argument(f"--{prefix}-gdrive-id", default="")

    # Offline --mode pilot-gate inputs (reusing run_pilot_gate_mode)
    parser.add_argument("--base-results-dir", default="")
    parser.add_argument("--arm-s-results-dir", default="")
    parser.add_argument("--arm-h-results-dir", default="")
    parser.add_argument("--output-dir", default="hf_jobs_outputs")
    parser.add_argument("--upload-drive", action="store_true")
    parser.add_argument("--drive-folder-id", default="")
    parser.add_argument("--drive-account", default="")

    parser.add_argument(
        "--dry-run", action="store_true", help="Plan & validate locally without submitting any HF Job."
    )
    parser.add_argument("--submit-timeout-sec", type=float, default=120.0)

    args = parser.parse_args(argv)
    if not str(args.run_id).strip():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        args.run_id = f"hf_{args.flavor.replace('-', '')}_{args.mode.replace('-', '_')}_{stamp}"
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `gemma_trace/train/hf_jobs_train_eval.py`."""
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parents[2]

    if args.internal_exec_mode is not None:
        spec = decode_spec_b64(args.internal_spec_b64)
        if args.internal_exec_mode == "smoke-probe":
            probe = execute_remote_smoke_probe(spec)
            return 0 if bool((probe.get("checks") or {}).get("ready_for_gemma4_26b")) else 1
        execute_remote_pilot_arm(spec)
        return 0

    if args.mode == "pilot-gate":
        res = run_pilot_gate_mode(args, repo_root=repo_root)
    else:
        res = run_hf_jobs_submit(args, repo_root=repo_root)
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
