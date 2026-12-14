#!/usr/bin/env python3
"""Google Colab CLI GPU render & asset-ingestion farm for TRACE-Factory v5.

Zero-Modal-dependency runner that orchestrates headless Blender 4.2.3 LTS Cycles CUDA
workers on Google Colab GPU VMs via the `colab` CLI (invoked through WSL `Ubuntu-Colab`
on Windows or natively on Linux).

Key safety & engineering invariants:
  - NEVER runs interactive `colab repl`, `colab console`, `colab auth`, or `colab drivemount`.
  - NEVER prints OAuth credentials or `token.json`.
  - Isolates every worker/session with its own `--config <scratch_sessions.json>` file.
  - ALWAYS passes explicit `--timeout <sec>` on `colab exec` / `colab run` (CLI default is 30s).
  - ALWAYS tears down allocated Colab VMs inside `finally:` (`colab stop -s <name>`) unless
    `--keep-session` is explicitly requested, preventing idle compute-unit burn.
  - Reuses the exact `modal_asset_ingest.py` and `modal_render_farm.py` planning, gate,
    and aggregation contracts via a clean in-memory noop `modal` shim inside Colab VMs.
  - Keeps heavy datasets off local Windows disk: downloads ONLY compact JSON reports,
    manifests, curated review PNGs, or temporary shard archives that can be uploaded
    straight to Google Drive (via `GEMMA_TRACE_GDRIVE_ACCOUNT` / default account) and purged locally.

Usage examples (from halo-private root):
  python gemma_trace/factory/colab_render_farm.py --mode ingest-assets --run-id v5_p0_assets
  python gemma_trace/factory/colab_render_farm.py --mode launch-check --gpu L4 --run-id v5_p0_lc_01 --upload-drive
  python gemma_trace/factory/colab_render_farm.py --mode render-shards --gpu L4 --num-families 128 --num-workers 2 --partition val --bundle-mode cf_bundles --run-id v5_synth_val_03 --upload-drive
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import types
import uuid
from collections import Counter
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageDraw

# Default WSL / Colab CLI settings matching the configured Ubuntu-Colab environment.
DEFAULT_WSL_DISTRO = "Ubuntu-Colab"
DEFAULT_COLAB_HOME = "/home/colab"
DEFAULT_COLAB_BIN = "/home/colab/.venv-colab-cli/bin/colab"

# Blender 4.2.3 LTS headless CUDA settings (identical to modal_render_farm.py).
BLENDER_VERSION = "4.2.3"
BLENDER_TARBALL_URL = f"https://download.blender.org/release/Blender4.2/blender-{BLENDER_VERSION}-linux-x64.tar.xz"
BLENDER_DIR = f"/opt/blender-{BLENDER_VERSION}-linux-x64"
BLENDER_BIN = f"{BLENDER_DIR}/blender"
CYCLES_BACKEND = "CUDA"

# Remote Colab VM workspace directories (ephemeral 235 GB /content NVMe disk).
REMOTE_WORKSPACE = "/content/workspace"
REMOTE_ASSET_ROOT = "/content/assets/v5"
REMOTE_FACTORY_ROOT = "/content/factory"

# Canonical fixed seed for v5 asset train/val/sealed_test partitioning (NEVER couple to render seed!).
ASSET_PARTITION_SEED = 42

# Google Drive & Private HF backup defaults (override via `GEMMA_TRACE_GDRIVE_ACCOUNT` / `--gdrive-account`).
DEFAULT_GDRIVE_ACCOUNT = os.environ.get("GEMMA_TRACE_GDRIVE_ACCOUNT", "")
GDRIVE_FOLDER_REPORTS = "1tyOq4L_Lv_wRAYhG6qZ7CTMng45wKjta"
GDRIVE_FOLDER_CONTACT_SHEETS = "1xIEANuJgWzAAWesg5QPwI8UTa_PobkN9"
GDRIVE_FOLDER_EVAL_BENCHMARKS = "15F26rKgyOB8zvl5f1xbMBb2nq1az4Oi1"
GDRIVE_FOLDER_PILOT_DATASETS = "1c3ZjJHccg8pAulgdxE_IB-Zpf-siNRXk"
DEFAULT_PRIVATE_HF_REPO = "BlackCat1337/gemma-trace-v5-private"
_HF_TOKEN_ENV_KEYS: tuple[str, ...] = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")

VALID_MODES: tuple[str, ...] = ("ingest-assets", "launch-check", "render-shards")
VALID_GPUS: tuple[str, ...] = ("", "T4", "L4", "G4", "H100", "A100")
# Single-shape Colab accelerators reject `--high-mem` (`shape=hm`) with HTTP 400 (googlecolab/google-colab-cli#340).
SINGLE_SHAPE_NO_HIGH_MEM_GPUS: frozenset[str] = frozenset({"L4", "G4", "H100"})
VALID_PARTITIONS: tuple[str, ...] = ("train", "val", "sealed_test")
VALID_BUNDLE_MODES: tuple[str, ...] = ("standard", "cf_bundles")

# Excluded directories/globs when packing local `gemma_trace/` for fast Colab upload (<500 KB).
_BUNDLE_EXCLUDE_DIR_NAMES: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".git",
        ".serena",
        "runs",
        "artifacts",
    }
)
_BUNDLE_EXCLUDE_SUFFIXES: frozenset[str] = frozenset({".pyc", ".pyo", ".pyd", ".so", ".tar", ".gz", ".zip"})

_DRIVE_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\(ID:\s*([A-Za-z0-9_-]{15,})\)"),
    re.compile(r'"id"\s*:\s*"([A-Za-z0-9_-]{15,})"'),
    re.compile(r"\bID:\s*([A-Za-z0-9_-]{15,})\b"),
    re.compile(r"\bid=([A-Za-z0-9_-]{15,})\b"),
)


def make_noop_modal_module() -> types.ModuleType:
    """Create a minimal in-memory noop `modal` stub so factory modules import cleanly without modal installed."""
    mod = types.ModuleType("modal")

    class _NoopImage:
        def __getattr__(self, _name: str) -> Any:
            def _chain(*_args: Any, **_kwargs: Any) -> _NoopImage:
                return self

            return _chain

    class _NoopVolume:
        @staticmethod
        def from_name(*_args: Any, **_kwargs: Any) -> _NoopVolume:
            return _NoopVolume()

        def reload(self) -> None:
            return None

        def commit(self) -> None:
            return None

    class _NoopApp:
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            pass

        def cls(self, *_args: Any, **_kwargs: Any) -> Any:
            return lambda obj: obj

        def function(self, *_args: Any, **_kwargs: Any) -> Any:
            return lambda obj: obj

        def local_entrypoint(self, *_args: Any, **_kwargs: Any) -> Any:
            return lambda obj: obj

    class _ImageFactory:
        @staticmethod
        def from_registry(*_args: Any, **_kwargs: Any) -> _NoopImage:
            return _NoopImage()

        @staticmethod
        def debian_slim(*_args: Any, **_kwargs: Any) -> _NoopImage:
            return _NoopImage()

    mod.App = _NoopApp  # type: ignore[attr-defined]
    mod.Image = _ImageFactory  # type: ignore[attr-defined]
    mod.Volume = _NoopVolume  # type: ignore[attr-defined]
    mod.is_local = lambda: False  # type: ignore[attr-defined]
    mod.enter = lambda *_a, **_kw: lambda fn: fn  # type: ignore[attr-defined]
    mod.exit = lambda *_a, **_kw: lambda fn: fn  # type: ignore[attr-defined]
    mod.method = lambda *_a, **_kw: lambda fn: fn  # type: ignore[attr-defined]
    return mod


def ensure_modal_importable() -> None:
    """Install the noop `modal` shim if real `modal` is absent (for Colab VMs or pure-CPU environments)."""
    if "modal" in sys.modules:
        return
    if importlib.util.find_spec("modal") is None:
        sys.modules["modal"] = make_noop_modal_module()


def windows_to_wsl_path(path: str | Path) -> str:
    """Convert a Windows path (`C:\\foo\\bar`) into its WSL mount path (`/mnt/c/foo/bar`)."""
    raw = str(path).strip()
    if not raw:
        raise ValueError("Path must be non-empty")
    if raw.startswith("/"):
        return raw
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", raw)
    if match:
        drive = match.group(1).lower()
        rest = match.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    # Resolve relative Windows paths cleanly against CWD
    resolved = str(Path(raw).resolve())
    match_res = re.match(r"^([A-Za-z]):[\\/](.*)$", resolved)
    if match_res:
        drive = match_res.group(1).lower()
        rest = match_res.group(2).replace("\\", "/")
        return f"/mnt/{drive}/{rest}"
    return resolved.replace("\\", "/")


def build_colab_wsl_command(
    colab_args: Sequence[str],
    *,
    config_path: str | None = None,
    use_wsl: bool | None = None,
    wsl_distro: str = DEFAULT_WSL_DISTRO,
    colab_home: str = DEFAULT_COLAB_HOME,
    colab_bin: str = DEFAULT_COLAB_BIN,
) -> list[str]:
    """Build a shell-free argv list invoking `colab` via `wsl --exec` (Windows) or natively (Linux).

    Uses `wsl -d <distro> --exec /usr/bin/env HOME=<home> <colab_bin> ...` with zero shell layer,
    preserving `$`, `"`, backticks, and spaces byte-for-byte.
    """
    resolved_wsl = (sys.platform == "win32") if use_wsl is None else use_wsl
    full_args: list[str] = []
    if config_path:
        full_args.extend(["--config", str(config_path)])
    full_args.extend(str(a) for a in colab_args)

    if not resolved_wsl:
        return [colab_bin, *full_args]

    return ["wsl", "-d", wsl_distro, "--exec", "/usr/bin/env", f"HOME={colab_home}", colab_bin, *full_args]


def make_unique_session_name(
    prefix: str,
    run_id: str,
    *,
    suffix: str = "",
    nonce: str | None = None,
) -> str:
    """Build a collision-free Colab session name with a 6-hex `run_id` hash and 6-hex random nonce."""
    raw_slug = re.sub(r"[^a-z0-9-]+", "-", run_id.lower()).strip("-") or "run"
    digest = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:6]
    clean_nonce = re.sub(r"[^a-z0-9]+", "", (nonce or "").lower())[:6]
    rand_nonce = clean_nonce or uuid.uuid4().hex[:6]
    tail_parts = [digest, rand_nonce]
    if suffix:
        tail_parts.append(suffix)
    fixed_len = len(prefix) + 1 + sum(len(part) + 1 for part in tail_parts)
    slug_budget = max(3, min(12, 32 - fixed_len))
    clean_slug = raw_slug[:slug_budget].rstrip("-") or "run"
    return "-".join([prefix, clean_slug, *tail_parts])


def compute_shard_plan_digest(shard_spec: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 digest over a shard's canonical rendering plan fields."""
    raw_output_mode = shard_spec.get("output_mode")
    norm_output_mode = (str(raw_output_mode).strip() or None) if raw_output_mode is not None else None
    canonical = {
        "run_id": str(shard_spec.get("run_id", "")),
        "shard_index": int(shard_spec["shard_index"]),
        "seed": int(shard_spec.get("seed", 42)),
        "partition": str(shard_spec.get("partition", "train")),
        "bundle_mode": str(shard_spec.get("bundle_mode", "standard")),
        "output_mode": norm_output_mode,
        "cpu_proxy": bool(shard_spec.get("cpu_proxy", False)),
        "allow_procedural_fallback": bool(shard_spec.get("allow_procedural_fallback", False)),
        "family_indices": [int(x) for x in shard_spec["family_indices"]],
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via a unique sibling `.tmp` file and `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _is_session_already_exists_error(message: str) -> bool:
    """Return True when `colab new` failed because a session with the same name already exists."""
    return "already exists" in message.lower()


def _count_nonempty_lines(path: Path) -> int:
    """Count non-empty stripped lines in a UTF-8 JSONL file."""
    return sum(1 for raw in path.read_text(encoding="utf-8").splitlines() if raw.strip())


def make_isolated_config_path(client: ColabCLIClient, session_name: str) -> str:
    """Return a persistent isolated `--config` path inside existing `~/.config/colab-cli/` (never volatile `/tmp/`)."""
    base_dir = f"{client.colab_home.rstrip('/')}/.config/colab-cli"
    return f"{base_dir}/colab_cfg_{session_name}.json"


def _redact_cli_args(colab_args: Sequence[str]) -> list[str]:
    """Redact `--env KEY=VALUE` and sensitive token args before formatting error/timeout messages."""
    out: list[str] = []
    redact_next = False
    for arg in colab_args:
        s = str(arg)
        if redact_next:
            key = s.split("=", 1)[0]
            out.append(f"{key}=<REDACTED>")
            redact_next = False
        elif s == "--env":
            out.append(s)
            redact_next = True
        elif s.startswith("--env="):
            key = s[len("--env=") :].split("=", 1)[0]
            out.append(f"--env={key}=<REDACTED>")
        elif any(
            s.startswith(prefix) for prefix in ("HF_TOKEN=", "HUGGING_FACE_HUB_TOKEN=", "HUGGINGFACE_HUB_TOKEN=")
        ):
            key = s.split("=", 1)[0]
            out.append(f"{key}=<REDACTED>")
        else:
            out.append(s)
    return out


def _filter_colab_update_chatter(text: str) -> str:
    """Strip benign Colab CLI version-check banners from captured stdout/stderr."""
    cleaned: list[str] = []
    for line in text.splitlines():
        if (
            "A new version of Colab CLI is available" in line
            or "Run 'colab update' to update" in line
            or "enable_update_check" in line
            or "Failed to start the systemd user session" in line
            or "Could not read the OAuth token from the OS keyring" in line
            or "Could not save the OAuth token to the OS keyring" in line
        ):
            continue
        cleaned.append(line)
    return "\n".join(cleaned).strip()


class ColabCLIClient:
    """Thin, safe, non-interactive wrapper around the `colab` CLI."""

    def __init__(
        self,
        *,
        use_wsl: bool | None = None,
        wsl_distro: str = DEFAULT_WSL_DISTRO,
        colab_home: str = DEFAULT_COLAB_HOME,
        colab_bin: str = DEFAULT_COLAB_BIN,
    ) -> None:
        self.use_wsl = (sys.platform == "win32") if use_wsl is None else use_wsl
        self.wsl_distro = wsl_distro
        self.colab_home = colab_home
        self.colab_bin = colab_bin

    def run_cmd(
        self,
        colab_args: Sequence[str],
        *,
        config_path: str | None = None,
        timeout_sec: float | None = None,
        check: bool = True,
        stream_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        cmd = build_colab_wsl_command(
            colab_args,
            config_path=config_path,
            use_wsl=self.use_wsl,
            wsl_distro=self.wsl_distro,
            colab_home=self.colab_home,
            colab_bin=self.colab_bin,
        )
        if stream_output:
            try:
                res = subprocess.run(cmd, text=True, timeout=timeout_sec)
            except subprocess.TimeoutExpired as exc:
                raise subprocess.TimeoutExpired(
                    cmd=_redact_cli_args(cmd),
                    timeout=exc.timeout,
                    output=exc.output,
                    stderr=exc.stderr,
                ) from None
            if check and res.returncode != 0:
                raise RuntimeError(f"Colab CLI exited {res.returncode}: {' '.join(_redact_cli_args(colab_args))}")
            return res

        try:
            res = subprocess.run(cmd, text=True, capture_output=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired as exc:
            raise subprocess.TimeoutExpired(
                cmd=_redact_cli_args(cmd),
                timeout=exc.timeout,
                output=exc.output,
                stderr=exc.stderr,
            ) from None
        if check and res.returncode != 0:
            out_tail = _filter_colab_update_chatter(res.stdout)[-2000:]
            err_tail = _filter_colab_update_chatter(res.stderr)[-2000:]
            raise RuntimeError(
                f"Colab CLI exited {res.returncode} for args {_redact_cli_args(colab_args)}:\n"
                f"STDOUT:\n{out_tail}\nSTDERR:\n{err_tail}"
            )
        return res

    def to_cli_path(self, local_path: str | Path) -> str:
        return windows_to_wsl_path(local_path) if self.use_wsl else str(Path(local_path).resolve())

    def usage(self) -> str:
        res = self.run_cmd(["usage"], timeout_sec=60, check=False)
        return _filter_colab_update_chatter(res.stdout or res.stderr)

    def sessions(self, *, config_path: str | None = None) -> str:
        res = self.run_cmd(["sessions"], config_path=config_path, timeout_sec=60, check=False)
        return _filter_colab_update_chatter(res.stdout or res.stderr)


class ColabSession:
    """Context-managed Colab VM session with isolated `--config`, 503 retry, and guaranteed `colab stop` teardown."""

    def __init__(
        self,
        client: ColabCLIClient,
        *,
        session_name: str,
        gpu: str = "L4",
        high_mem: bool = False,
        config_path: str,
        reuse_existing: bool = False,
        keep_on_exit: bool = False,
        provision_timeout_sec: float = 300.0,
        provision_retries: int = 3,
        provision_backoff_sec: float = 20.0,
    ) -> None:
        if gpu not in VALID_GPUS:
            raise ValueError(f"Invalid --gpu {gpu!r}; expected one of {VALID_GPUS}")
        self.client = client
        self.session_name = session_name
        self.gpu = gpu
        self.high_mem = high_mem
        self.config_path = config_path
        self.reuse_existing = reuse_existing
        self.keep_on_exit = keep_on_exit
        self.provision_timeout_sec = provision_timeout_sec
        self.provision_retries = max(1, int(provision_retries))
        self.provision_backoff_sec = max(0.0, float(provision_backoff_sec))
        self._active = False
        self._created_by_self = False
        self._endpoint: str | None = None
        self.teardown_warnings: list[str] = []

    def _emit_teardown_warning(self, message: str) -> None:
        self.teardown_warnings.append(message)
        sys.stderr.write(f"[colab_render_farm] WARNING: {message}\n")
        sys.stderr.flush()

    def _capture_scoped_endpoint(self) -> str | None:
        """Read ONLY this session's endpoint from its isolated `--config` JSON (never lists other VMs)."""
        ep = read_isolated_session_endpoint(self.client, self.config_path, self.session_name)
        if ep:
            self._endpoint = ep
        return self._endpoint

    def _stop_and_scoped_unassign(self) -> bool:
        """Stop this session cleanly; fall back to unassigning ONLY `self._endpoint` if `colab stop` fails."""
        self._capture_scoped_endpoint()
        stop_ok = False
        stop_detail = ""
        try:
            res = self.client.run_cmd(
                ["stop", "-s", self.session_name],
                config_path=self.config_path,
                timeout_sec=120,
                check=False,
            )
            stop_ok = res.returncode == 0
            if not stop_ok:
                err_tail = _filter_colab_update_chatter((res.stderr or "") + "\n" + (res.stdout or ""))[-300:]
                stop_detail = f"rc={res.returncode}" + (f" ({err_tail})" if err_tail else "")
        except Exception as exc:
            stop_detail = f"{type(exc).__name__}: {exc}"

        if stop_ok:
            return True

        if self._endpoint:
            unassign_ok = False
            unassign_detail = ""
            try:
                unassign_ok = bool(unassign_scoped_endpoint(self.client, self._endpoint))
                if not unassign_ok:
                    unassign_detail = "returned False"
            except Exception as u_exc:
                unassign_detail = f"{type(u_exc).__name__}: {u_exc}"
            if unassign_ok:
                self._emit_teardown_warning(
                    f"colab stop failed for session={self.session_name!r} ({stop_detail}); "
                    f"recovered via scoped unassign of endpoint={self._endpoint!r}."
                )
                return True
            self._emit_teardown_warning(
                f"unconfirmed teardown for session={self.session_name!r} endpoint={self._endpoint!r}: "
                f"stop failed ({stop_detail}); scoped unassign failed ({unassign_detail})."
            )
            return False

        detail_low = stop_detail.lower()
        missing_session = "not found" in detail_low or "does not exist" in detail_low
        if self._created_by_self or (stop_detail and not missing_session):
            self._emit_teardown_warning(
                f"unconfirmed teardown for session={self.session_name!r} (no endpoint captured): "
                f"stop failed ({stop_detail})."
            )
        return False

    def _best_effort_stop(self, *, provisioning_failed: bool = False) -> None:
        if self.reuse_existing:
            return
        if not provisioning_failed and (self.keep_on_exit or not self._created_by_self):
            return
        self._stop_and_scoped_unassign()

    def __enter__(self) -> ColabSession:
        self._active = False
        self._created_by_self = False
        if not self.reuse_existing:
            args = ["new", "-s", self.session_name]
            if self.gpu:
                args.extend(["--gpu", self.gpu])
            if self.high_mem and self.gpu not in SINGLE_SHAPE_NO_HIGH_MEM_GPUS:
                args.append("--high-mem")
            collision_abort = False
            attempt_cleaned = False
            try:
                last_exc: Exception | None = None
                for attempt in range(self.provision_retries):
                    attempt_cleaned = False
                    try:
                        self.client.run_cmd(args, config_path=self.config_path, timeout_sec=self.provision_timeout_sec)
                        self._created_by_self = True
                        self._capture_scoped_endpoint()
                        last_exc = None
                        break
                    except (RuntimeError, subprocess.TimeoutExpired) as exc:
                        last_exc = exc
                        msg = str(exc)
                        if _is_session_already_exists_error(msg):
                            # NEVER stop or unassign a pre-existing session — it may belong to a sibling agent!
                            collision_abort = True
                            self._created_by_self = False
                            self._active = False
                            raise
                        # Release ONLY this session's partially allocated VM before retrying or failing,
                        # even when `--keep-session` was requested (failed provisioning must never leak!).
                        self._best_effort_stop(provisioning_failed=True)
                        attempt_cleaned = True
                        transient = (
                            isinstance(exc, subprocess.TimeoutExpired)
                            or "Service Unavailable" in msg
                            or "503" in msg
                            or "429" in msg
                            or "timed out" in msg.lower()
                        )
                        if transient and attempt + 1 < self.provision_retries:
                            time.sleep(self.provision_backoff_sec * (attempt + 1))
                            continue
                        raise
                if last_exc is not None:
                    raise last_exc
            except BaseException:
                self._active = False
                if not collision_abort and not attempt_cleaned:
                    self._best_effort_stop(provisioning_failed=True)
                self._created_by_self = False
                raise
        else:
            self._capture_scoped_endpoint()
        self._active = True
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if not self._active or self.keep_on_exit or (not self.reuse_existing and not self._created_by_self):
            self._active = False
            return
        try:
            self._stop_and_scoped_unassign()
        finally:
            self._active = False

    def upload(self, local_path: str | Path, remote_path: str, *, timeout_sec: float = 600.0) -> None:
        cli_src = self.client.to_cli_path(local_path)
        self.client.run_cmd(
            ["upload", "-s", self.session_name, cli_src, remote_path],
            config_path=self.config_path,
            timeout_sec=timeout_sec,
        )

    def download(self, remote_path: str, local_path: str | Path, *, timeout_sec: float = 900.0) -> None:
        dst = Path(local_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f".{dst.name}.{uuid.uuid4().hex[:8]}.part")
        cli_tmp_dst = self.client.to_cli_path(tmp_dst)
        try:
            self.client.run_cmd(
                ["download", "-s", self.session_name, remote_path, cli_tmp_dst],
                config_path=self.config_path,
                timeout_sec=timeout_sec,
            )
            if not tmp_dst.is_file():
                raise RuntimeError(
                    f"Colab download reported success but temporary file is missing: {tmp_dst} (remote={remote_path!r})"
                )
            os.replace(tmp_dst, dst)
        except BaseException:
            if tmp_dst.is_dir():
                shutil.rmtree(tmp_dst, ignore_errors=True)
            else:
                with contextlib.suppress(OSError):
                    tmp_dst.unlink(missing_ok=True)
            raise

    def exec_file(
        self,
        local_script: str | Path,
        *,
        timeout_sec: float = 3600.0,
        env: dict[str, str] | None = None,
    ) -> str:
        cli_script = self.client.to_cli_path(local_script)
        args = ["exec", "-s", self.session_name, "-f", cli_script, "--timeout", str(float(timeout_sec))]
        for k, v in (env or {}).items():
            args.extend(["--env", f"{k}={v}"])
        res = self.client.run_cmd(
            args,
            config_path=self.config_path,
            timeout_sec=timeout_sec + 180.0,
        )
        out = _filter_colab_update_chatter(res.stdout)
        err = _filter_colab_update_chatter(res.stderr)
        if "Traceback (most recent call last):" in err:
            raise RuntimeError(
                f"Remote exception during colab exec ({self.session_name}):\n"
                f"STDOUT:\n{out[-1500:]}\nSTDERR:\n{err[-2500:]}"
            )
        return out if not err else f"{out}\n[colab_exec_stderr]\n{err}".strip()


def pack_gemma_trace_bundle(trace_dir: Path, out_tar_gz: Path) -> dict[str, Any]:
    """Pack `gemma_trace/` source files into a compact `.tar.gz` (excluding caches/heavy outputs)."""
    trace_res = trace_dir.resolve()
    if not (trace_res / "factory").is_dir():
        raise FileNotFoundError(f"Expected gemma_trace/factory directory under {trace_res}")
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)

    file_count = 0
    with tarfile.open(out_tar_gz, mode="w:gz", compresslevel=6) as tf:
        for root, dirnames, filenames in os.walk(trace_res):
            dirnames[:] = sorted(d for d in dirnames if d not in _BUNDLE_EXCLUDE_DIR_NAMES)
            for fname in sorted(filenames):
                fpath = Path(root) / fname
                if fpath.suffix.lower() in _BUNDLE_EXCLUDE_SUFFIXES:
                    continue
                rel = fpath.relative_to(trace_res.parent).as_posix()
                tf.add(fpath, arcname=rel, recursive=False)
                file_count += 1

    return {
        "bundle_path": str(out_tar_gz),
        "file_count": file_count,
        "bytes": out_tar_gz.stat().st_size,
    }


def _extract_json_marker(stdout: str, marker: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        if stripped.startswith(marker):
            return json.loads(stripped[len(marker) :])
    raise RuntimeError(f"Missing {marker!r} JSON marker in Colab stdout.\nTail:\n{stdout[-2000:]}")


def parse_gdrive_file_id(output: str) -> str | None:
    """Extract the Google Drive file ID from `gdrive mutate upload` stdout/stderr."""
    for pat in _DRIVE_ID_PATTERNS:
        m = pat.search(output)
        if m:
            return m.group(1)
    return None


def upload_file_to_gdrive(
    local_path: Path,
    *,
    parent_folder_id: str,
    account: str = DEFAULT_GDRIVE_ACCOUNT,
    max_retries: int = 5,
    initial_backoff_sec: float = 5.0,
) -> dict[str, Any]:
    """Upload a compact file to Google Drive via resolved `gdrive` binary (`gdrive.CMD` on Windows) with 403 retry."""
    if not local_path.exists():
        raise FileNotFoundError(f"Cannot upload missing file: {local_path}")
    env = dict(os.environ)
    if account:
        env["AGY_ACCOUNT"] = account
    gdrive_bin = shutil.which("gdrive") or "gdrive"
    cmd = [gdrive_bin, "mutate", "upload", str(local_path), "--parent", parent_folder_id]

    last_err = ""
    for attempt in range(max_retries):
        res = subprocess.run(cmd, env=env, text=True, capture_output=True)
        combined = f"{res.stdout}\n{res.stderr}".strip()
        if res.returncode == 0:
            drive_id = parse_gdrive_file_id(combined)
            if not drive_id:
                raise RuntimeError(f"Drive upload of {local_path.name} returned no file ID; retaining the local file")
            return {
                "file": local_path.name,
                "parent": parent_folder_id,
                "drive_id": drive_id,
                "bytes": local_path.stat().st_size,
                "raw": combined[:300],
            }
        last_err = combined
        is_transient = (
            "RATE_LIMIT_EXCEEDED" in combined
            or "rateLimitExceeded" in combined
            or "403" in combined
            or "502" in combined
            or "503" in combined
            or "EOF" in combined
            or "timeout" in combined.lower()
        )
        if is_transient and attempt + 1 < max_retries:
            time.sleep(initial_backoff_sec * (2**attempt))
            continue
        break
    raise RuntimeError(f"gdrive upload failed for {local_path.name} -> {parent_folder_id}: {last_err[-1000:]}")


def _extract_endpoint_from_config_json(raw_text: str, session_name: str) -> str | None:
    """Extract the Colab VM endpoint strictly matching `session_name` from an isolated config JSON."""
    if not raw_text.strip():
        return None
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    entry = data.get(session_name)
    if isinstance(entry, dict) and isinstance(entry.get("endpoint"), str) and entry["endpoint"].strip():
        return entry["endpoint"].strip()
    sessions = data.get("sessions")
    if isinstance(sessions, dict):
        s_entry = sessions.get(session_name)
        if isinstance(s_entry, dict) and isinstance(s_entry.get("endpoint"), str) and s_entry["endpoint"].strip():
            return s_entry["endpoint"].strip()
    return None


def read_isolated_session_endpoint(client: ColabCLIClient, config_path: str, session_name: str) -> str | None:
    """Read ONLY `session_name`'s endpoint from `config_path` (safe under multi-agent concurrency)."""
    if not config_path.strip() or not session_name.strip():
        return None
    if not client.use_wsl:
        p = Path(config_path)
        if not p.is_file():
            return None
        return _extract_endpoint_from_config_json(p.read_text(encoding="utf-8", errors="replace"), session_name)
    cmd = [
        "wsl",
        "-d",
        client.wsl_distro,
        "--exec",
        "/usr/bin/env",
        f"HOME={client.colab_home}",
        "/bin/cat",
        config_path,
    ]
    res = subprocess.run(cmd, text=True, capture_output=True, timeout=30, check=False)
    if res.returncode != 0:
        return None
    return _extract_endpoint_from_config_json(res.stdout, session_name)


def unassign_scoped_endpoint(client: ColabCLIClient, endpoint: str) -> bool:
    """Unassign ONLY the single caller-owned Colab endpoint (NEVER lists or stops other agents' VMs)."""
    ep = endpoint.strip()
    if not ep:
        return False
    py_bin = str(PurePosixPath(client.colab_bin).with_name("python"))
    snippet = "import sys; from colab_cli.common import State; State().client.unassign(sys.argv[1])"
    if client.use_wsl:
        cmd = [
            "wsl",
            "-d",
            client.wsl_distro,
            "--exec",
            "/usr/bin/env",
            f"HOME={client.colab_home}",
            py_bin,
            "-c",
            snippet,
            ep,
        ]
    else:
        cmd = [py_bin, "-c", snippet, ep]
    res = subprocess.run(cmd, text=True, capture_output=True, timeout=60, check=False)
    if res.returncode != 0:
        err_tail = _filter_colab_update_chatter((res.stderr or "") + "\n" + (res.stdout or ""))[-300:]
        sys.stderr.write(
            f"[colab_render_farm] WARNING: scoped unassign failed for endpoint={ep!r} "
            f"(rc={res.returncode}" + (f", detail={err_tail!r}" if err_tail else "") + ").\n"
        )
        sys.stderr.flush()
    return res.returncode == 0


def parse_hf_dataset_uri(uri: str) -> tuple[str, str]:
    """Parse `hf://datasets/<owner>/<repo>/<path/in/repo>` into `(repo_id, path_in_repo)`."""
    raw = uri.strip()
    prefix = "hf://datasets/"
    if not raw.startswith(prefix):
        raise ValueError(f"Expected URI starting with {prefix!r}, got {uri!r}")
    rest = raw[len(prefix) :].lstrip("/")
    parts = rest.split("/", 2)
    if len(parts) < 3 or not all(parts):
        raise ValueError(f"Invalid HF dataset file URI (expected owner/repo/file): {uri!r}")
    return f"{parts[0]}/{parts[1]}", parts[2]


def resolve_stored_hf_token(*, explicit_token: str = "", prefer_stored: bool = False) -> str:
    """Resolve an HF token without logging secrets; optionally mask env vars to use stored OAuth token."""
    if explicit_token.strip():
        return explicit_token.strip()
    if not prefer_stored:
        env_tok = os.environ.get("HF_TOKEN", "").strip()
        if env_tok:
            return env_tok
    saved = {k: os.environ.pop(k, None) for k in _HF_TOKEN_ENV_KEYS}
    try:
        try:
            from huggingface_hub import get_token  # noqa: PLC0415

            tok = (get_token() or "").strip()
            if tok:
                return tok
        except Exception:
            pass
        tok_file = Path.home() / ".cache" / "huggingface" / "token"
        if tok_file.is_file():
            tok = tok_file.read_text(encoding="utf-8", errors="replace").strip()
            if tok:
                return tok
    finally:
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v
    return os.environ.get("HF_TOKEN", "").strip()


def upload_file_to_private_hf(
    local_path: Path,
    *,
    repo_id: str,
    path_in_repo: str,
    token: str = "",
) -> dict[str, Any]:
    """Upload `local_path` to a STRICTLY PRIVATE HF dataset repo (fails closed if repo is public!)."""
    if not local_path.is_file():
        raise FileNotFoundError(f"Cannot upload missing file to private HF: {local_path}")
    resolved_tok = resolve_stored_hf_token(explicit_token=token, prefer_stored=True)
    if not resolved_tok:
        raise RuntimeError("No Hugging Face token resolved for private HF upload.")
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi(token=resolved_tok)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if getattr(info, "private", None) is not True:
        raise RuntimeError(f"REFUSED upload: HF dataset repo {repo_id!r} is NOT private (private={info.private!r})!")
    with local_path.open("rb") as fh:
        sha256 = hashlib.file_digest(fh, "sha256").hexdigest()
    clean_rel = path_in_repo.lstrip("/")
    commit_info = api.upload_file(
        path_or_fileobj=str(local_path),
        path_in_repo=clean_rel,
        repo_id=repo_id,
        repo_type="dataset",
    )
    return {
        "file": local_path.name,
        "repo_id": repo_id,
        "path_in_repo": clean_rel,
        "uri": f"hf://datasets/{repo_id}/{clean_rel}",
        "private_verified": True,
        "bytes": local_path.stat().st_size,
        "sha256": sha256,
        "commit_url": str(getattr(commit_info, "commit_url", "") or ""),
    }


def _build_remote_bootstrap_script(
    *,
    install_blender: bool,
    remote_bundle_tar: str = "/content/gemma_trace_bundle.tar.gz",
    remote_workspace: str = REMOTE_WORKSPACE,
    remote_assets_tar: str = "",
    assets_gdrive_id: str = "",
    assets_hf_uri: str = "",
    remote_asset_root: str = REMOTE_ASSET_ROOT,
) -> str:
    """Return a remote Python script that unpacks `gemma_trace/`, optional assets tar (local/HF/Drive), deps & Blender."""
    hf_repo_id, hf_path_in_repo = parse_hf_dataset_uri(assets_hf_uri) if assets_hf_uri.strip() else ("", "")
    return f"""
import json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path

t0 = time.perf_counter()
timings = {{}}
ws = Path({remote_workspace!r})
ws.mkdir(parents=True, exist_ok=True)
bundle = Path({remote_bundle_tar!r})
if bundle.exists():
    target_pkg = ws / "gemma_trace"
    if target_pkg.exists():
        shutil.rmtree(target_pkg)
    with tarfile.open(bundle, "r:gz") as tf:
        tf.extractall(ws)
    for mod_name in [k for k in list(sys.modules) if k == "gemma_trace" or k.startswith("gemma_trace.")]:
        sys.modules.pop(mod_name, None)
    timings["extract_workspace_sec"] = round(time.perf_counter() - t0, 2)

# Ensure core host Python deps for asset ingestion / HF hydration / factory helpers
t_pip = time.perf_counter()
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "huggingface-hub>=0.28,<2.0", "numpy>=1.26", "pillow>=10.4", "tokenizers>=0.20"],
    check=True,
)
timings["host_pip_sec"] = round(time.perf_counter() - t_pip, 2)

# Optional pre-built assets tarball (uploaded locally, fetched from private HF dataset repo, or Google Drive)
asset_root = Path({remote_asset_root!r})
remote_assets_tar = {remote_assets_tar!r}
assets_gdrive_id = {assets_gdrive_id!r}
assets_hf_repo = {hf_repo_id!r}
assets_hf_file = {hf_path_in_repo!r}
if not (asset_root / "asset_manifest_v5.json").exists():
    tar_src = Path(remote_assets_tar) if remote_assets_tar else None
    if (tar_src is None or not tar_src.exists()) and assets_hf_repo and assets_hf_file:
        t_hf = time.perf_counter()
        from huggingface_hub import hf_hub_download
        dl_path = hf_hub_download(
            repo_id=assets_hf_repo,
            filename=assets_hf_file,
            repo_type="dataset",
            token=os.environ.get("HF_TOKEN") or None,
            local_dir="/tmp/hf_assets_dl",
        )
        tar_src = Path(dl_path)
        timings["assets_hf_download_sec"] = round(time.perf_counter() - t_hf, 2)
    if (tar_src is None or not tar_src.exists()) and assets_gdrive_id:
        t_gd = time.perf_counter()
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "gdown>=5.2"], check=True)
        import gdown
        tar_src = Path("/content/assets_v5_gdrive.tar.gz")
        gdown.download(id=assets_gdrive_id, output=str(tar_src), quiet=False)
        timings["assets_gdrive_download_sec"] = round(time.perf_counter() - t_gd, 2)
    if tar_src is not None and tar_src.exists():
        t_ua = time.perf_counter()
        asset_root.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_src, "r:gz") as tf:
            tf.extractall(asset_root.parent)
        rebased_manifest = asset_root / "asset_manifest_v5.json"
        if rebased_manifest.exists():
            mdata = json.loads(rebased_manifest.read_text(encoding="utf-8"))
            if mdata.get("asset_root") != str(asset_root):
                mdata["asset_root"] = str(asset_root)
                rebased_manifest.write_text(json.dumps(mdata, indent=2) + "\\n", encoding="utf-8")
        if str(tar_src).startswith("/tmp/hf_assets_dl"):
            tar_src.unlink(missing_ok=True)
        timings["extract_assets_sec"] = round(time.perf_counter() - t_ua, 2)

install_blender = {bool(install_blender)!r}
blender_bin = Path({BLENDER_BIN!r})
blender_dir = Path({BLENDER_DIR!r})
missing_apt = []
if install_blender:
    apt_pkgs = [
        "libxi6", "libxxf86vm1", "libxfixes3", "libxrender1",
        "libgl1", "libgomp1", "libsm6", "libxkbcommon0", "xz-utils",
    ]
    for pkg in apt_pkgs:
        chk = subprocess.run(["dpkg", "-s", pkg], capture_output=True)
        if chk.returncode != 0:
            missing_apt.append(pkg)
    if missing_apt:
        t_apt = time.perf_counter()
        subprocess.run(
            ["bash", "-lc", f"apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq {{' '.join(missing_apt)}}"],
            check=True,
        )
        timings["apt_install_sec"] = round(time.perf_counter() - t_apt, 2)
    else:
        timings["apt_install_sec"] = 0.0

    if not blender_bin.exists():
        tar_path = Path("/tmp/blender.tar.xz")
        t_dl = time.perf_counter()
        subprocess.run(["curl", "-fsSL", {BLENDER_TARBALL_URL!r}, "-o", str(tar_path)], check=True)
        timings["blender_download_sec"] = round(time.perf_counter() - t_dl, 2)
        t_ex = time.perf_counter()
        subprocess.run(["tar", "-xf", str(tar_path), "-C", "/opt"], check=True)
        tar_path.unlink(missing_ok=True)
        timings["blender_extract_sec"] = round(time.perf_counter() - t_ex, 2)
    else:
        timings["blender_download_sec"] = 0.0
        timings["blender_extract_sec"] = 0.0

    b_py = blender_dir / "4.2" / "python" / "bin" / "python3.11"
    t_bp = time.perf_counter()
    chk_pil = subprocess.run([str(b_py), "-c", "import PIL"], capture_output=True)
    if chk_pil.returncode != 0:
        subprocess.run([str(b_py), "-m", "pip", "install", "-q", "--no-cache-dir", "pillow>=10.4"], check=True)
    timings["blender_pillow_sec"] = round(time.perf_counter() - t_bp, 2)

out = {{
    "status": "ready",
    "workspace": str(ws),
    "blender_installed": blender_bin.exists(),
    "missing_apt": missing_apt,
    "timings": timings,
    "total_sec": round(time.perf_counter() - t0, 2),
}}
print("COLAB_BOOTSTRAP_JSON:" + json.dumps(out))
"""


def _build_remote_ingest_script(
    *,
    seed: int = ASSET_PARTITION_SEED,
    remote_asset_root: str = REMOTE_ASSET_ROOT,
    pack_assets_tar: bool = False,
    remote_tar_path: str = "/content/assets_v5.tar.gz",
    remote_workspace: str = REMOTE_WORKSPACE,
    upload_hf_repo: str = "",
    hf_tar_path_in_repo: str = "",
    hf_manifest_path_in_repo: str = "",
) -> str:
    """Return a remote Python script running `modal_asset_ingest.run_v5_asset_ingestion` with fixed canonical seed."""
    del seed  # Asset partitioning is strictly locked to ASSET_PARTITION_SEED to prevent cross-run split drift.
    return f"""
import hashlib, json, os, sys, tarfile, time
from pathlib import Path

ws = {remote_workspace!r}
if ws not in sys.path:
    sys.path.insert(0, ws)
for _m in [k for k in list(sys.modules) if k == "gemma_trace" or k.startswith("gemma_trace.")]:
    sys.modules.pop(_m, None)
os.environ["PYTHONPATH"] = ws
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["HALO_V5_ASSET_ROOT"] = {remote_asset_root!r}

from gemma_trace.factory.colab_render_farm import ensure_modal_importable
ensure_modal_importable()
from gemma_trace.factory.modal_asset_ingest import run_v5_asset_ingestion

t0 = time.perf_counter()
asset_root = Path({remote_asset_root!r})
summary = run_v5_asset_ingestion(asset_root=asset_root, seed={ASSET_PARTITION_SEED})
summary_path = asset_root / "ingest_summary.json"
summary_path.write_text(json.dumps(summary, indent=2) + "\\n", encoding="utf-8")
manifest_path = asset_root / "asset_manifest_v5.json"

tar_info = None
if {bool(pack_assets_tar)!r}:
    t_tar = time.perf_counter()
    tar_path = Path({remote_tar_path!r})
    with tarfile.open(tar_path, "w:gz", compresslevel=4) as tf:
        tf.add(asset_root, arcname="v5")
    with tar_path.open("rb") as fh:
        tar_sha = hashlib.file_digest(fh, "sha256").hexdigest()
    tar_info = {{
        "remote_tar": str(tar_path),
        "bytes": tar_path.stat().st_size,
        "sha256": tar_sha,
        "pack_sec": round(time.perf_counter() - t_tar, 2),
    }}

hf_uploads = []
upload_hf_repo = {upload_hf_repo.strip()!r}
if upload_hf_repo:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN missing inside Colab VM for --upload-hf-repo")
    from huggingface_hub import HfApi
    api = HfApi(token=tok)
    api.create_repo(repo_id=upload_hf_repo, repo_type="dataset", private=True, exist_ok=True)
    rinfo = api.repo_info(repo_id=upload_hf_repo, repo_type="dataset")
    if getattr(rinfo, "private", None) is not True:
        raise RuntimeError(f"REFUSED upload: HF dataset repo {{upload_hf_repo!r}} is NOT private!")
    hf_m_rel = {hf_manifest_path_in_repo.strip().lstrip("/")!r}
    if hf_m_rel and manifest_path.is_file():
        c_m = api.upload_file(path_or_fileobj=str(manifest_path), path_in_repo=hf_m_rel, repo_id=upload_hf_repo, repo_type="dataset")
        with manifest_path.open("rb") as fh:
            m_sha = hashlib.file_digest(fh, "sha256").hexdigest()
        hf_uploads.append({{"file": manifest_path.name, "repo_id": upload_hf_repo, "path_in_repo": hf_m_rel, "uri": f"hf://datasets/{{upload_hf_repo}}/{{hf_m_rel}}", "bytes": manifest_path.stat().st_size, "sha256": m_sha, "private_verified": True, "commit_url": str(getattr(c_m, "commit_url", "") or "")}})
    hf_t_rel = {hf_tar_path_in_repo.strip().lstrip("/")!r}
    if hf_t_rel and tar_info is not None:
        t_up = time.perf_counter()
        c_t = api.upload_file(path_or_fileobj=tar_info["remote_tar"], path_in_repo=hf_t_rel, repo_id=upload_hf_repo, repo_type="dataset")
        hf_uploads.append({{"file": Path(tar_info["remote_tar"]).name, "repo_id": upload_hf_repo, "path_in_repo": hf_t_rel, "uri": f"hf://datasets/{{upload_hf_repo}}/{{hf_t_rel}}", "bytes": tar_info["bytes"], "sha256": tar_info["sha256"], "upload_sec": round(time.perf_counter() - t_up, 2), "private_verified": True, "commit_url": str(getattr(c_t, "commit_url", "") or "")}})

payload = {{
    "status": summary.get("status", "passed"),
    "manifest_path": str(manifest_path),
    "summary_path": str(summary_path),
    "summary": summary,
    "tar_info": tar_info,
    "hf_uploads": hf_uploads,
    "total_sec": round(time.perf_counter() - t0, 2),
}}
print("COLAB_INGEST_JSON:" + json.dumps(payload))
"""


def _index_gallery_views(directory: Path) -> dict[str, Path]:
    """Index archived family/view names and coalesce byte-identical upload copies."""
    views: dict[str, Path] = {}
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not path.is_file():
            continue
        relative_stem = path.relative_to(directory).with_suffix("").as_posix()
        match = re.search(r"(?:^|_)(fam_(?:[A-Za-z0-9]+_)*[0-9]+__.+)$", relative_stem.replace("/", "__"))
        key = match[1] if match else relative_stem
        previous = views.get(key)
        if previous is not None and path.read_bytes() != previous.read_bytes():
            raise ValueError(f"Conflicting review images for {key}: {previous} and {path}")
        if previous is None or path.stem == key:
            views[key] = path
    return views


def build_old_vs_new_gallery(
    old_dir: Path,
    new_dir: Path,
    out_png: Path,
    *,
    thumb_width: int = 672,
    max_pairs: int = 6,
) -> dict[str, Any] | None:
    """Compare the same archived family and view across runs, omitting unmatched observations."""
    if not old_dir.is_dir() or not new_dir.is_dir():
        return None
    old_views = _index_gallery_views(old_dir)
    new_views = _index_gallery_views(new_dir)
    shared_views = sorted(old_views.keys() & new_views.keys())[: max(0, max_pairs)]
    if not shared_views:
        return None

    label_h = 28
    pad = 10
    rows: list[tuple[Image.Image, Image.Image, str, str]] = []
    for key in shared_views:
        with Image.open(old_views[key]) as old_image, Image.open(new_views[key]) as new_image:
            im_o = old_image.convert("RGB")
            im_n = new_image.convert("RGB")
        h_o = max(1, int(round(im_o.height * (thumb_width / float(im_o.width)))))
        h_n = max(1, int(round(im_n.height * (thumb_width / float(im_n.width)))))
        row_h = max(h_o, h_n)
        rows.append(
            (
                im_o.resize((thumb_width, row_h), Image.Resampling.LANCZOS),
                im_n.resize((thumb_width, row_h), Image.Resampling.LANCZOS),
                f"OLD: {key}",
                f"NEW: {key}",
            )
        )

    canvas_w = pad * 3 + thumb_width * 2
    canvas_h = pad + sum(im_o.height + label_h + pad for im_o, _, _, _ in rows)
    canvas = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    y = pad
    for im_o, im_n, lbl_o, lbl_n in rows:
        draw.text((pad, y + 6), lbl_o[:75], fill=(235, 235, 240))
        draw.text((pad * 2 + thumb_width, y + 6), lbl_n[:75], fill=(160, 240, 180))
        y += label_h
        canvas.paste(im_o, (pad, y))
        canvas.paste(im_n, (pad * 2 + thumb_width, y))
        y += im_o.height + pad

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG", compress_level=6)
    return {"gallery_png": str(out_png), "n_pairs": len(rows), "bytes": out_png.stat().st_size}


def select_launch_check_review_pngs(
    output_root: Path,
    *,
    max_pngs: int = 16,
) -> list[tuple[Path, str]]:
    """Select record-referenced views in rounds across families, followed by available failure diff maps."""
    selected: list[tuple[Path, str]] = []
    seen_src: set[Path] = set()

    def _add(path: Path, arc_name: str) -> None:
        if len(selected) >= max_pngs:
            return
        res = path.resolve()
        if res in seen_src or not path.exists():
            return
        seen_src.add(res)
        selected.append((path, arc_name))

    families_root = (output_root / "families").resolve()
    family_views: dict[str, set[Path]] = {}
    records_file = output_root / "records.jsonl"
    if records_file.is_file():
        for line in records_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            for image_path in record["images"]:
                path = (output_root / image_path).resolve()
                rel = path.relative_to(families_root)
                if rel.parts[0] != record["family_id"] or path.suffix != ".png" or not path.is_file():
                    raise ValueError(f"Missing or misplaced launch-check review image: {image_path}")
                family_views.setdefault(record["family_id"], set()).add(path)
    ranked = sorted((index, p) for views in family_views.values() for index, p in enumerate(sorted(views)))
    for _, path in ranked:
        rel_name = path.relative_to(families_root).as_posix().replace("/", "__")
        _add(path, f"review_pngs/{rel_name}")

    # Also capture any retained failure diff maps under output_root (e.g. Bundle D Layer-O failure diffs)
    for diff_p in sorted(output_root.rglob("*diff*.png")):
        rel = diff_p.relative_to(output_root).as_posix().replace("/", "__")
        _add(diff_p, f"failure_diffs/{rel}")

    return selected


def _build_remote_launch_check_script(
    *,
    run_id: str,
    seed: int,
    partition: str,
    allow_procedural_fallback: bool,
    cpu_proxy: bool,
    remote_asset_root: str = REMOTE_ASSET_ROOT,
    remote_factory_root: str = REMOTE_FACTORY_ROOT,
    remote_workspace: str = REMOTE_WORKSPACE,
    remote_bundle_out: str = "/content/launch_check_artifacts.tar.gz",
    max_review_pngs: int = 16,
) -> str:
    """Return a remote Python script running Gate 2 + 14-case launch-check + Gate 4 controls on Colab GPU."""
    return f"""
import contextlib, json, os, subprocess, sys, tarfile, time
from collections import Counter
from pathlib import Path

ws = {remote_workspace!r}
if ws not in sys.path:
    sys.path.insert(0, ws)
for _m in [k for k in list(sys.modules) if k == "gemma_trace" or k.startswith("gemma_trace.")]:
    sys.modules.pop(_m, None)
os.environ["PYTHONPATH"] = ws
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["CYCLES_COMPUTE_DEVICE_TYPE"] = {CYCLES_BACKEND!r}
os.environ["HALO_V5_ASSET_ROOT"] = {remote_asset_root!r}
os.environ["HALO_FACTORY_ROOT"] = {remote_factory_root!r}
os.environ["OMP_NUM_THREADS"] = "4"

from gemma_trace.factory.colab_render_farm import ensure_modal_importable, select_launch_check_review_pngs
ensure_modal_importable()
from gemma_trace.factory.modal_asset_ingest import run_v5_asset_ingestion
from gemma_trace.factory.modal_render_farm import (
    aggregate_family_outputs,
    build_blender_worker_command,
    build_launch_check_plan,
    evaluate_launch_check_gates,
    read_prefixed_json_line,
)

t_all = time.perf_counter()
asset_root = Path({remote_asset_root!r})
manifest_path = asset_root / "asset_manifest_v5.json"
ingest_elapsed = 0.0
if not {bool(allow_procedural_fallback)!r} and not manifest_path.exists():
    t_ing = time.perf_counter()
    run_v5_asset_ingestion(asset_root=asset_root, seed={ASSET_PARTITION_SEED})
    ingest_elapsed = round(time.perf_counter() - t_ing, 2)

launch_spec = build_launch_check_plan(
    run_id={run_id!r},
    seed={int(seed)},
    partition={partition!r},
    asset_manifest=str(manifest_path),
    output_base={remote_factory_root!r},
    cpu_proxy={bool(cpu_proxy)!r},
    allow_procedural_fallback={bool(allow_procedural_fallback)!r},
)
output_root = Path(launch_spec["output_root"])
(output_root / "families").mkdir(parents=True, exist_ok=True)

worker_cmd = build_blender_worker_command(
    blender_bin={BLENDER_BIN!r},
    worker_script=f"{{ws}}/gemma_trace/factory/blender_scene.py",
)

proc = None
stderr_log_path = output_root / "blender_worker_stderr.log"
stderr_fh = stderr_log_path.open("a+", encoding="utf-8")

def _read_stderr_tail() -> str:
    try:
        stderr_fh.flush()
        return stderr_log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
    except OSError:
        return ""

def _start_worker():
    global proc
    proc = subprocess.Popen(
        worker_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr_fh,
        text=True,
        bufsize=1,
        cwd=ws,
    )
    try:
        ready = read_prefixed_json_line(proc.stdout, context="Colab Blender worker startup")
    except Exception as exc:
        raise RuntimeError(f"{{exc}}\\nBLENDER_STDERR_TAIL:\\n{{_read_stderr_tail()}}") from exc
    if ready.get("event") != "worker_ready":
        raise RuntimeError(f"Unexpected Blender worker handshake: {{ready}}")

def _send(payload, context):
    global proc
    if proc is None or proc.poll() is not None:
        _start_worker()
    proc.stdin.write(json.dumps(payload) + "\\n")
    proc.stdin.flush()
    try:
        return read_prefixed_json_line(proc.stdout, context=context)
    except Exception as exc:
        raise RuntimeError(f"{{exc}}\\nBLENDER_STDERR_TAIL:\\n{{_read_stderr_tail()}}") from exc

try:
    _start_worker()
    print("[launch-check] running Gate 2 geometry regression checks...", flush=True)
    t_g2 = time.perf_counter()
    gate2_res = _send(
        {{"cmd": "gate2_geometry_check", "asset_manifest": str(manifest_path)}},
        context="Gate 2 geometry regression check",
    )
    gate2_elapsed = round(time.perf_counter() - t_g2, 2)
    print(f"[launch-check] Gate 2 done in {{gate2_elapsed}}s (passed={{gate2_res.get('passed')}})", flush=True)

    t_batch = time.perf_counter()
    case_reports = []
    enabled_cuda_devices = set()
    drop_reason_counts = Counter()
    total_mask_passes = 0
    total_beauty_passes = 0
    total_mask_sec = 0.0
    total_beauty_sec = 0.0
    color_mgmt_sample = {{}}

    all_cases = [*launch_spec.get("standard_cases", []), *launch_spec.get("bundle_cases", [])]
    n_cases = len(all_cases)
    for case_idx, case in enumerate(all_cases):
        print(f"[launch-check] case {{case_idx + 1}}/{{n_cases}}: {{case['case_name']}} ...", flush=True)
        t_case = time.perf_counter()
        payload = {{
            "family_index": int(case["family_index"]),
            "seed": int(launch_spec["seed"]),
            "output_root": str(output_root),
            "cpu_proxy": bool(launch_spec["cpu_proxy"]),
            "allow_procedural_fallback": bool(launch_spec["allow_procedural_fallback"]),
            "diagnose_t1_rejections": True,
            "partition": str(launch_spec["partition"]),
            "asset_manifest": str(manifest_path),
            "output_mode": case.get("output_mode", "inspect"),
        }}
        for opt_key in (
            "task_family", "sub_bucket", "environment",
            "force_opaque_enclosure", "force_hidden_archetype", "bundle_type",
        ):
            if opt_key in case and case[opt_key] is not None:
                payload[opt_key] = case[opt_key]
        resp = _send(payload, context=f"Launch-check case {{case['case_name']}}")
        case_elapsed = round(time.perf_counter() - t_case, 2)
        cinfo = resp.get("cuda_info") or {{}}
        for dev in cinfo.get("enabled_cuda_devices", []):
            enabled_cuda_devices.add(str(dev))
        ptim = cinfo.get("pass_timings") or {{}}
        total_mask_passes += int(ptim.get("mask_passes", 0))
        total_beauty_passes += int(ptim.get("beauty_passes", 0))
        total_mask_sec += float(ptim.get("mask_sec", 0.0))
        total_beauty_sec += float(ptim.get("beauty_sec", 0.0))
        if not color_mgmt_sample and cinfo.get("view_transform"):
            color_mgmt_sample = {{
                "display_device": cinfo.get("display_device"),
                "view_transform": cinfo.get("view_transform"),
                "look": cinfo.get("look"),
                "gamma": cinfo.get("gamma"),
                "exposure_ev": cinfo.get("exposure_ev"),
                "sample_clamp_indirect": cinfo.get("sample_clamp_indirect"),
                "dof_use_dof": cinfo.get("dof_use_dof"),
            }}
        d_reason = resp.get("drop_reason")
        if d_reason:
            drop_reason_counts[str(d_reason)] += 1
        print(
            f"[launch-check] case {{case_idx + 1}}/{{n_cases}} done: {{case['case_name']}} "
            f"accepted={{int(resp.get('n_records', 0)) > 0}} sec={{case_elapsed}} drop={{d_reason}}",
            flush=True,
        )
        case_reports.append({{
            "case_name": case["case_name"],
            "family_id": resp.get("family_id"),
            "bundle_type": resp.get("bundle_type"),
            "n_records": int(resp.get("n_records", 0)),
            "accepted": int(resp.get("n_records", 0)) > 0,
            "drop_reason": d_reason,
            "diagnostics_dir": resp.get("diagnostics_dir"),
            "rejected_t1_pairs": resp.get("rejected_t1_pairs", []),
            "elapsed_sec": case_elapsed,
            "pass_timings": ptim,
            "physics": cinfo.get("physics"),
            "exposure_ev": cinfo.get("exposure_ev"),
        }})
    batch_elapsed = round(time.perf_counter() - t_batch, 2)

    print("[launch-check] running Gate 4 repeatability & leak controls...", flush=True)
    t_ctrl = time.perf_counter()
    controls_res = _send(
        {{
            "cmd": "gate4_launch_controls",
            "output_root": str(output_root),
            "asset_manifest": str(manifest_path),
            "seed": int(launch_spec["seed"]),
        }},
        context="Gate 4 repeatability and leak negative controls",
    )
    controls_elapsed = round(time.perf_counter() - t_ctrl, 2)
    print(f"[launch-check] Gate 4 controls done in {{controls_elapsed}}s (passed={{controls_res.get('passed')}})", flush=True)
finally:
    if proc is not None:
        try:
            with contextlib.suppress(BrokenPipeError, OSError, subprocess.TimeoutExpired):
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({{"cmd": "shutdown"}}) + "\\n")
                    proc.stdin.flush()
                    proc.wait(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
    stderr_fh.close()

manifest = aggregate_family_outputs(output_root)
if enabled_cuda_devices:
    manifest["enabled_cuda_devices"] = sorted(set(manifest.get("enabled_cuda_devices", [])) | enabled_cuda_devices)
    (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n", encoding="utf-8")

bundle_a_archetypes = set()
bundle_c_archetypes = set()
sealed_tiers = set()
wide_low_divider_next_view = ""
certs_file = output_root / "certificates.jsonl"
if certs_file.exists():
    for raw_c in certs_file.read_text(encoding="utf-8").splitlines():
        if not raw_c.strip():
            continue
        cobj = json.loads(raw_c)
        rel_t = str(cobj.get("relation_type", ""))
        obs_s = cobj.get("observability_stats") or {{}}
        if rel_t.startswith("bundle_A_") and obs_s.get("archetype"):
            bundle_a_archetypes.add(str(obs_s["archetype"]))
        elif rel_t.startswith("bundle_C_") and obs_s.get("archetype"):
            bundle_c_archetypes.add(str(obs_s["archetype"]))
        if str(cobj.get("family_id", "")).endswith("_01000"):
            sealed_tiers.add(str(cobj.get("observability_tier", "")))
        if str(cobj.get("family_id", "")).endswith("_01003") and (cobj.get("next_action") or cobj.get("next_view")):
            wide_low_divider_next_view = str(cobj.get("next_action") or cobj.get("next_view"))

open_desk_cases = [c for c in case_reports if c["case_name"].startswith("open_desk_")]
open_desk_accepted = sum(1 for c in open_desk_cases if c["accepted"])
open_desk_yield = round(open_desk_accepted / float(len(open_desk_cases)), 4) if open_desk_cases else 0.0
sealed_cases = [c for c in case_reports if c["case_name"] == "sealed_opaque_enclosure"]
sealed_ok = bool(sealed_cases and sealed_cases[0]["accepted"])
sliver_cases = [c for c in case_reports if c["case_name"] == "near_threshold_sliver"]
sliver_ok = bool(sliver_cases and sliver_cases[0]["accepted"])
bundle_cases_rep = [c for c in case_reports if c.get("bundle_type")]
accepted_bundle_types = sorted({{str(c["bundle_type"]) for c in bundle_cases_rep if c["accepted"]}})
expected_bundle_counts = {{}}
bundle_accepted_counts = {{}}
for _bc in bundle_cases_rep:
    _bt = str(_bc["bundle_type"])
    expected_bundle_counts[_bt] = expected_bundle_counts.get(_bt, 0) + 1
    if _bc["accepted"]:
        bundle_accepted_counts[_bt] = bundle_accepted_counts.get(_bt, 0) + 1
n_accepted_families = sum(1 for c in case_reports if c["accepted"])
l4_sec_per_accepted = round(batch_elapsed / float(n_accepted_families), 2) if n_accepted_families > 0 else None

gate_failures = evaluate_launch_check_gates(
    gate2_res=gate2_res,
    controls_res=controls_res,
    sealed_ok=sealed_ok,
    open_desk_accepted=open_desk_accepted,
    open_desk_attempted=len(open_desk_cases),
    sliver_ok=sliver_ok,
    accepted_bundle_types=accepted_bundle_types,
    bundle_a_archetypes=bundle_a_archetypes,
    bundle_c_archetypes=bundle_c_archetypes,
    n_attempted_cases=len(case_reports),
    n_accepted_cases=n_accepted_families,
    sealed_tiers=sealed_tiers,
    wide_low_divider_next_view=wide_low_divider_next_view,
    bundle_accepted_counts=bundle_accepted_counts,
    expected_bundle_counts=expected_bundle_counts,
)

report = {{
    "run_id": launch_spec["run_id"],
    "backend": "colab",
    "passed": len(gate_failures) == 0,
    "gate_failures": gate_failures,
    "compute_device": {CYCLES_BACKEND!r},
    "enabled_cuda_devices": sorted(enabled_cuda_devices),
    "color_management": color_mgmt_sample,
    "asset_ingest_elapsed_sec": ingest_elapsed,
    "gate2_geometry": {{"elapsed_sec": gate2_elapsed, **gate2_res}},
    "gate4_controls": {{"elapsed_sec": controls_elapsed, **controls_res}},
    "gate4_batch": {{
        "n_attempted_families": len(case_reports),
        "n_accepted_families": n_accepted_families,
        "open_desk_o_approx_yield": open_desk_yield,
        "open_desk_accepted": open_desk_accepted,
        "open_desk_attempted": len(open_desk_cases),
        "sealed_enclosure_accepted": sealed_ok,
        "sealed_enclosure_tiers": sorted(sealed_tiers),
        "near_threshold_sliver_accepted": sliver_ok,
        "accepted_bundle_types": accepted_bundle_types,
        "bundle_a_archetypes": sorted(bundle_a_archetypes),
        "bundle_c_archetypes": sorted(bundle_c_archetypes),
        "batch_elapsed_sec": batch_elapsed,
        "l4_sec_per_accepted_family": l4_sec_per_accepted,
        "pass_timings": {{
            "mask_passes": total_mask_passes,
            "beauty_passes": total_beauty_passes,
            "mask_sec": round(total_mask_sec, 3),
            "beauty_sec": round(total_beauty_sec, 3),
        }},
        "drop_reason_counts": dict(sorted(drop_reason_counts.items())),
        "cases": case_reports,
    }},
    "manifest": manifest,
    "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
}}
report_path = output_root / "launch_check_report.json"
report_path.write_text(json.dumps(report, indent=2) + "\\n", encoding="utf-8")

# Pack reports, manifests, bounded review PNGs and Bundle D failure diagnostics.
review_pngs = select_launch_check_review_pngs(output_root, max_pngs={int(max_review_pngs)})
bundle_out = Path({remote_bundle_out!r})
added_arcnames = set()
with tarfile.open(bundle_out, "w:gz", compresslevel=6) as tf:
    for fname in ("launch_check_report.json", "manifest.json", "records.jsonl", "certificates.jsonl"):
        p = output_root / fname
        if p.exists():
            tf.add(p, arcname=fname)
            added_arcnames.add(fname)
    if manifest_path.exists():
        tf.add(manifest_path, arcname="asset_manifest_v5.json")
        added_arcnames.add("asset_manifest_v5.json")
    for src_p, arc_name in review_pngs:
        if arc_name not in added_arcnames:
            tf.add(src_p, arcname=arc_name)
            added_arcnames.add(arc_name)
    for diag_dir in sorted(p for p in output_root.rglob("bundle_d_failure_diag") if p.is_dir()):
        for diag_file in sorted(f for f in diag_dir.rglob("*") if f.is_file()):
            rel_diag = diag_file.relative_to(output_root).as_posix()
            arc_diag = f"bundle_d_failure_diag/{{rel_diag}}"
            if arc_diag not in added_arcnames:
                tf.add(diag_file, arcname=arc_diag)
                added_arcnames.add(arc_diag)

summary = {{
    "run_id": launch_spec["run_id"],
    "passed": report["passed"],
    "gate_failures": gate_failures,
    "n_accepted_families": n_accepted_families,
    "n_attempted_families": len(case_reports),
    "enabled_cuda_devices": sorted(enabled_cuda_devices),
    "l4_sec_per_accepted_family": l4_sec_per_accepted,
    "review_png_count": len(review_pngs),
    "bundle_bytes": bundle_out.stat().st_size,
    "total_elapsed_sec": report["total_elapsed_sec"],
}}
print("COLAB_LAUNCH_CHECK_JSON:" + json.dumps(summary))
"""


def _build_remote_render_shard_script(
    shard_spec: dict[str, Any],
    *,
    remote_asset_root: str = REMOTE_ASSET_ROOT,
    remote_workspace: str = REMOTE_WORKSPACE,
    remote_shard_tar: str,
    upload_hf_repo: str = "",
    hf_tar_path_in_repo: str = "",
) -> str:
    """Return a remote Python script executing one isolated-attempt shard on a Colab GPU worker."""
    spec_json = json.dumps(shard_spec)
    return f"""
import contextlib, hashlib, json, os, shutil, subprocess, sys, tarfile, time, uuid
from collections import Counter
from pathlib import Path

ws = {remote_workspace!r}
if ws not in sys.path:
    sys.path.insert(0, ws)
for _m in [k for k in list(sys.modules) if k == "gemma_trace" or k.startswith("gemma_trace.")]:
    sys.modules.pop(_m, None)
os.environ["PYTHONPATH"] = ws
os.environ["HF_HOME"] = "/tmp/hf_cache"
os.environ["CYCLES_COMPUTE_DEVICE_TYPE"] = {CYCLES_BACKEND!r}
os.environ["HALO_V5_ASSET_ROOT"] = {remote_asset_root!r}
os.environ["OMP_NUM_THREADS"] = "4"

from gemma_trace.factory.colab_render_farm import ensure_modal_importable
ensure_modal_importable()
from gemma_trace.factory.modal_asset_ingest import run_v5_asset_ingestion
from gemma_trace.factory.modal_render_farm import (
    build_blender_worker_command,
    make_shard_attempt_dir,
    publish_attempt_families,
    read_prefixed_json_line,
    schedule_cf_bundle_type,
    write_json_atomic,
)

shard_spec = json.loads({spec_json!r})
t0 = time.perf_counter()

asset_root = Path({remote_asset_root!r})
manifest_path = asset_root / "asset_manifest_v5.json"
ingest_elapsed = 0.0
if not bool(shard_spec.get("allow_procedural_fallback", False)) and not manifest_path.exists():
    t_ing = time.perf_counter()
    run_v5_asset_ingestion(asset_root=asset_root, seed={ASSET_PARTITION_SEED})
    ingest_elapsed = round(time.perf_counter() - t_ing, 2)

output_root = Path(shard_spec["output_root"])
s_idx = int(shard_spec["shard_index"])
(output_root / "families").mkdir(parents=True, exist_ok=True)
(output_root / "shards").mkdir(parents=True, exist_ok=True)
attempt_id, attempt_root = make_shard_attempt_dir(
    output_root,
    s_idx,
    str(shard_spec.get("attempt_id") or "").strip() or uuid.uuid4().hex[:10],
)

worker_cmd = build_blender_worker_command(
    blender_bin={BLENDER_BIN!r},
    worker_script=f"{{ws}}/gemma_trace/factory/blender_scene.py",
)

proc = None
stderr_log_path = output_root / "shards" / f"shard_{{s_idx:03d}}_{{attempt_id}}_blender_stderr.log"
stderr_fh = stderr_log_path.open("a+", encoding="utf-8")

def _read_stderr_tail() -> str:
    try:
        stderr_fh.flush()
        return stderr_log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
    except OSError:
        return ""

def _start_worker():
    global proc
    proc = subprocess.Popen(
        worker_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr_fh,
        text=True,
        bufsize=1,
        cwd=ws,
    )
    try:
        ready = read_prefixed_json_line(proc.stdout, context="Colab Blender shard worker startup")
    except Exception as exc:
        raise RuntimeError(f"{{exc}}\\nBLENDER_STDERR_TAIL:\\n{{_read_stderr_tail()}}") from exc
    if ready.get("event") != "worker_ready":
        raise RuntimeError(f"Unexpected Blender worker handshake: {{ready}}")

bundle_mode = str(shard_spec.get("bundle_mode", "standard"))
partition = str(shard_spec.get("partition", "train"))
output_mode = shard_spec.get("output_mode")
allow_procedural_fallback = bool(shard_spec.get("allow_procedural_fallback", False))
fam_indices = [int(x) for x in shard_spec["family_indices"]]

results = []
enabled_cuda_devices = set()
drop_reason_counts = Counter()
family_telemetry = []
total_mask_passes = 0
total_beauty_passes = 0
total_mask_sec = 0.0
total_beauty_sec = 0.0

try:
    _start_worker()
    n_fams = len(fam_indices)
    for pos, fam_idx in enumerate(fam_indices):
        if proc is None or proc.poll() is not None:
            _start_worker()
        print(f"[render-shard {{s_idx:03d}} attempt={{attempt_id}}] family {{pos + 1}}/{{n_fams}} (idx={{fam_idx}}) ...", flush=True)
        t_fam = time.perf_counter()
        payload = {{
            "family_index": int(fam_idx),
            "seed": int(shard_spec["seed"]),
            "output_root": str(attempt_root),
            "cpu_proxy": bool(shard_spec.get("cpu_proxy", False)),
            "allow_procedural_fallback": allow_procedural_fallback,
            "partition": partition,
            "asset_manifest": str(manifest_path),
            "output_mode": output_mode,
        }}
        if bundle_mode == "cf_bundles":
            btype, _ord_idx = schedule_cf_bundle_type(int(fam_idx))
            payload["bundle_type"] = btype
        try:
            proc.stdin.write(json.dumps(payload) + "\\n")
            proc.stdin.flush()
            resp = read_prefixed_json_line(proc.stdout, context=f"Colab shard family_index={{fam_idx}}")
        except Exception as exc:
            raise RuntimeError(f"{{exc}}\\nBLENDER_STDERR_TAIL:\\n{{_read_stderr_tail()}}") from exc
        results.append(resp)
        print(
            f"[render-shard {{s_idx:03d}} attempt={{attempt_id}}] family {{pos + 1}}/{{n_fams}} done "
            f"n_records={{int(resp.get('n_records', 0))}} sec={{round(time.perf_counter() - t_fam, 2)}} "
            f"drop={{resp.get('drop_reason')}}",
            flush=True,
        )

        cinfo = resp.get("cuda_info") or {{}}
        for dev in cinfo.get("enabled_cuda_devices", []):
            enabled_cuda_devices.add(str(dev))
        mask_info = cinfo.get("mask_pass") or {{}}
        for dev in mask_info.get("enabled_cuda_devices", []):
            enabled_cuda_devices.add(str(dev))
        ptim = cinfo.get("pass_timings") or {{}}
        total_mask_passes += int(ptim.get("mask_passes", 0))
        total_beauty_passes += int(ptim.get("beauty_passes", 0))
        total_mask_sec += float(ptim.get("mask_sec", 0.0))
        total_beauty_sec += float(ptim.get("beauty_sec", 0.0))
        d_reason = resp.get("drop_reason")
        if d_reason:
            drop_reason_counts[str(d_reason)] += 1
        family_telemetry.append({{
            "family_index": int(fam_idx),
            "family_id": resp.get("family_id"),
            "scene_id": resp.get("scene_id"),
            "bundle_type": resp.get("bundle_type"),
            "hdri_id": resp.get("hdri_id"),
            "n_records": int(resp.get("n_records", 0)),
            "drop_reason": d_reason,
            "pass_timings": ptim,
        }})
finally:
    if proc is not None:
        try:
            with contextlib.suppress(BrokenPipeError, OSError, subprocess.TimeoutExpired):
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(json.dumps({{"cmd": "shutdown"}}) + "\\n")
                    proc.stdin.flush()
                    proc.wait(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
    stderr_fh.close()

# Promote ONLY this shard's current-attempt certified families atomically into a clean shard-scoped tree
certified_fids = sorted({{str(r["family_id"]) for r in results if int(r.get("n_records", 0)) > 0 and r.get("family_id")}})
stale_fids = {{str(r["family_id"]) for r in results if r.get("family_id")}}
prior_shard_json = output_root / "shards" / f"shard_{{s_idx:03d}}.json"
if prior_shard_json.is_file():
    try:
        prior_meta = json.loads(prior_shard_json.read_text(encoding="utf-8"))
        for _key in ("published_families", "families"):
            for _fid in prior_meta.get(_key) or []:
                if _fid:
                    stale_fids.add(str(_fid))
    except Exception:
        pass
shard_stage = output_root / f"_stage_shard_{{s_idx:03d}}_{{attempt_id}}"
if shard_stage.exists():
    shutil.rmtree(shard_stage)
(shard_stage / "families").mkdir(parents=True, exist_ok=True)
(shard_stage / "shards").mkdir(parents=True, exist_ok=True)
published_families = publish_attempt_families(
    attempt_root,
    shard_stage,
    certified_family_ids=certified_fids,
)
shutil.rmtree(attempt_root, ignore_errors=True)

elapsed_sec = round(time.perf_counter() - t0, 2)
n_certified = sum(1 for r in results if int(r.get("n_records", 0)) > 0)
shard_idx = s_idx
shard_report = {{
    "status": "ok",
    "run_id": shard_spec["run_id"],
    "backend": "colab",
    "shard_index": shard_idx,
    "attempt_id": attempt_id,
    "expected_family_indices": fam_indices,
    "published_families": published_families,
    "partition": partition,
    "bundle_mode": bundle_mode,
    "asset_manifest": str(manifest_path),
    "asset_ingest_elapsed_sec": ingest_elapsed,
    "compute_device": {CYCLES_BACKEND!r},
    "enabled_cuda_devices": sorted(enabled_cuda_devices),
    "n_families": len(results),
    "n_certified_families": n_certified,
    "n_dropped_families": len(results) - n_certified,
    "drop_reason_counts": dict(sorted(drop_reason_counts.items())),
    "elapsed_sec": elapsed_sec,
    "l4_sec_per_accepted_family": round(elapsed_sec / float(n_certified), 2) if n_certified > 0 else None,
    "pass_timings": {{
        "mask_passes": total_mask_passes,
        "beauty_passes": total_beauty_passes,
        "mask_sec": round(total_mask_sec, 3),
        "beauty_sec": round(total_beauty_sec, 3),
    }},
    "families": [r.get("family_id") for r in results],
    "family_telemetry": family_telemetry,
}}
shard_json = output_root / "shards" / f"shard_{{shard_idx:03d}}.json"
write_json_atomic(shard_json, shard_report)

# Also emit compact per-shard JSONL exports strictly from this shard's published families
rec_lines = []
cert_lines = []
for fam_dir in sorted(p for p in (shard_stage / "families").iterdir() if p.is_dir()):
    rfile = fam_dir / "record.jsonl"
    cfile = fam_dir / "certificates.jsonl"
    cfile_single = fam_dir / "certificate.json"
    if not rfile.exists() or (not cfile.exists() and not cfile_single.exists()):
        continue
    for ln in rfile.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec_lines.append(ln.strip())
    if cfile.exists():
        for ln in cfile.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                cert_lines.append(ln.strip())
    else:
        cert_lines.append(json.dumps(json.loads(cfile_single.read_text(encoding="utf-8")), ensure_ascii=False))

rec_out = output_root / "shards" / f"shard_{{shard_idx:03d}}_records.jsonl"
cert_out = output_root / "shards" / f"shard_{{shard_idx:03d}}_certificates.jsonl"
rec_out.write_text("\\n".join(rec_lines) + ("\\n" if rec_lines else ""), encoding="utf-8")
cert_out.write_text("\\n".join(cert_lines) + ("\\n" if cert_lines else ""), encoding="utf-8")
shutil.copy2(shard_json, shard_stage / "shards" / shard_json.name)
shutil.copy2(rec_out, shard_stage / "shards" / rec_out.name)
shutil.copy2(cert_out, shard_stage / "shards" / cert_out.name)

tar_out = Path({remote_shard_tar!r})
with tarfile.open(tar_out, "w:gz", compresslevel=4) as tf:
    tf.add(shard_stage / "families", arcname="families")
    tf.add(shard_stage / "shards", arcname="shards")
with tar_out.open("rb") as fh:
    tar_sha256 = hashlib.file_digest(fh, "sha256").hexdigest()
tar_bytes = tar_out.stat().st_size
publish_attempt_families(
    shard_stage,
    output_root,
    certified_family_ids=certified_fids,
    stale_family_ids=stale_fids,
)
shutil.rmtree(shard_stage, ignore_errors=True)

hf_tar_upload = None
upload_hf_repo = {upload_hf_repo.strip()!r}
hf_tar_rel = {hf_tar_path_in_repo.strip().lstrip("/")!r}
if upload_hf_repo and hf_tar_rel:
    tok = os.environ.get("HF_TOKEN", "").strip()
    if not tok:
        raise RuntimeError("HF_TOKEN missing inside Colab VM for --upload-hf-repo")
    from huggingface_hub import HfApi
    api = HfApi(token=tok)
    api.create_repo(repo_id=upload_hf_repo, repo_type="dataset", private=True, exist_ok=True)
    rinfo = api.repo_info(repo_id=upload_hf_repo, repo_type="dataset")
    if getattr(rinfo, "private", None) is not True:
        raise RuntimeError(f"REFUSED upload: HF dataset repo {{upload_hf_repo!r}} is NOT private!")
    print(f"[render-shard {{shard_idx:03d}}] uploading {{tar_bytes}} bytes directly to private hf://datasets/{{upload_hf_repo}}/{{hf_tar_rel}} ...", flush=True)
    t_up = time.perf_counter()
    c_info = api.upload_file(
        path_or_fileobj=str(tar_out),
        path_in_repo=hf_tar_rel,
        repo_id=upload_hf_repo,
        repo_type="dataset",
    )
    hf_tar_upload = {{
        "file": tar_out.name,
        "repo_id": upload_hf_repo,
        "path_in_repo": hf_tar_rel,
        "uri": f"hf://datasets/{{upload_hf_repo}}/{{hf_tar_rel}}",
        "bytes": tar_bytes,
        "sha256": tar_sha256,
        "upload_sec": round(time.perf_counter() - t_up, 2),
        "private_verified": True,
        "commit_url": str(getattr(c_info, "commit_url", "") or ""),
    }}
    print(f"[render-shard {{shard_idx:03d}}] private HF upload complete in {{hf_tar_upload['upload_sec']}}s!", flush=True)

out_meta = {{
    **shard_report,
    "shard_tar": str(tar_out),
    "shard_tar_bytes": tar_bytes,
    "shard_tar_sha256": tar_sha256,
    "hf_tar_upload": hf_tar_upload,
    "n_records": len(rec_lines),
    "n_certificates": len(cert_lines),
}}
print("COLAB_SHARD_JSON:" + json.dumps(out_meta))
"""


def consolidate_colab_shards(
    local_run_dir: Path,
    *,
    expected_shards: int | Sequence[int] | None = None,
    expected_plan: Sequence[dict[str, Any]] | None = None,
    expected_hf_repo: str | None = None,
    expected_hf_prefix: str | None = None,
    require_all_shards_ok: bool = False,
) -> dict[str, Any]:
    """Consolidate per-shard JSONL metadata + shard reports into `records.jsonl`, `certificates.jsonl`, `manifest.json`.

    Works purely from compact `shards/shard_*{.json,_records.jsonl,_certificates.jsonl}` files so heavy
    rendered PNGs never need to be unpacked onto local Windows disk. Fails closed on duplicate sample IDs,
    failed shard receipts, missing expected shards, plan-digest / `family_indices` / HF target mismatches
    (when `expected_plan` is supplied), or (when `require_all_shards_ok=True`) non-ok shard status,
    record/certificate count mismatch, or zero records paired with zero certificates.
    """
    shards_dir = local_run_dir / "shards"
    if not shards_dir.is_dir():
        raise FileNotFoundError(f"Missing shards directory under {local_run_dir}")

    record_lines: list[str] = []
    cert_lines: list[str] = []
    seen_families: set[str] = set()
    seen_ids: set[str] = set()

    task_counts: Counter[str] = Counter()
    sub_bucket_counts: Counter[str] = Counter()
    env_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    stratum_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    evidence_counts: Counter[str] = Counter()
    next_action_counts: Counter[str] = Counter()
    bundle_type_counts: Counter[str] = Counter()
    partition_counts: Counter[str] = Counter()
    directed_anchor_counts: Counter[str] = Counter()
    drop_reasons: Counter[str] = Counter()
    seen_hdris: set[str] = set()
    cuda_devices: set[str] = set()
    reported_shards: dict[int, dict[str, Any]] = {}
    failed_shards: list[str] = []

    for sp in sorted(shards_dir.glob("shard_[0-9][0-9][0-9]*.json")):
        if sp.name.endswith("_done.json"):
            continue
        sdata = json.loads(sp.read_text(encoding="utf-8"))
        st = str(sdata.get("status", "")).strip().lower()
        err = str(sdata.get("error", "") or "").strip()
        if st == "failed" or err or "_failed_" in sp.name:
            failed_shards.append(f"{sp.name}:{err or st or 'failed'}")
            continue
        if re.fullmatch(r"shard_[0-9]{3}\.json", sp.name):
            s_idx = int(sdata.get("shard_index", int(sp.stem.split("_")[1])))
            reported_shards[s_idx] = sdata
        for dev in sdata.get("enabled_cuda_devices", []):
            cuda_devices.add(str(dev))
        for reason, cnt in (sdata.get("drop_reason_counts") or {}).items():
            drop_reasons[str(reason)] += int(cnt)

    if failed_shards:
        raise ValueError(f"Fail-closed consolidation blocked by failed shard(s): {failed_shards}")

    plan_by_idx: dict[int, dict[str, Any]] | None = None
    if expected_plan is not None:
        plan_by_idx = {}
        for sh_spec in expected_plan:
            p_idx = int(sh_spec["shard_index"])
            if p_idx in plan_by_idx:
                raise ValueError(f"Duplicate shard_index={p_idx} in expected_plan")
            plan_by_idx[p_idx] = sh_spec

    resolved_exp_indices: list[int] | None = None
    if expected_shards is not None:
        resolved_exp_indices = (
            list(range(int(expected_shards)))
            if isinstance(expected_shards, int)
            else sorted({int(i) for i in expected_shards})
        )
    if plan_by_idx is not None:
        plan_indices = sorted(plan_by_idx.keys())
        if resolved_exp_indices is not None and resolved_exp_indices != plan_indices:
            raise ValueError(
                f"Fail-closed consolidation expected_shards={resolved_exp_indices} != "
                f"expected_plan indices={plan_indices}"
            )
        resolved_exp_indices = plan_indices

    if resolved_exp_indices is not None:
        missing_idxs = [i for i in resolved_exp_indices if i not in reported_shards]
        if missing_idxs:
            raise ValueError(f"Fail-closed consolidation missing expected shard(s): {missing_idxs}")
        if plan_by_idx is not None:
            norm_hf_repo = expected_hf_repo.strip() if expected_hf_repo is not None else None
            norm_hf_prefix = (expected_hf_prefix or "").strip().strip("/") if norm_hf_repo else ""
            for i in resolved_exp_indices:
                sh_spec = plan_by_idx[i]
                planned_fams = [int(x) for x in sh_spec["family_indices"]]
                plan_digest = compute_shard_plan_digest(sh_spec)
                done_path = shards_dir / f"shard_{i:03d}_done.json"
                if not done_path.is_file():
                    raise ValueError(f"Fail-closed consolidation missing completion marker: {done_path.name}")
                try:
                    done_data = json.loads(done_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Fail-closed consolidation unreadable completion marker {done_path.name}: {exc}"
                    ) from exc
                done_fams = done_data.get("family_indices")
                done_digest = str(done_data.get("plan_digest") or "").strip()
                if (
                    not isinstance(done_fams, list)
                    or [int(x) for x in done_fams] != planned_fams
                    or done_digest != plan_digest
                ):
                    raise ValueError(
                        f"Fail-closed consolidation plan mismatch for shard_{i:03d}: "
                        f"marker digest={done_digest!r} families={done_fams!r} != "
                        f"planned digest={plan_digest!r} families={planned_fams!r}"
                    )
                sj_exp_fams = reported_shards[i].get("expected_family_indices")
                if sj_exp_fams is not None and [int(x) for x in sj_exp_fams] != planned_fams:
                    raise ValueError(
                        f"Fail-closed consolidation shard_{i:03d}.json expected_family_indices="
                        f"{sj_exp_fams!r} != planned {planned_fams!r}"
                    )
                if norm_hf_repo is not None:
                    done_repo = str(done_data.get("upload_hf_repo") or "").strip()
                    done_prefix = str(done_data.get("hf_path_prefix") or "").strip().strip("/")
                    if done_repo != norm_hf_repo or done_prefix != norm_hf_prefix:
                        raise ValueError(
                            f"Fail-closed consolidation HF target mismatch for shard_{i:03d}: "
                            f"marker ({done_repo!r}, {done_prefix!r}) != "
                            f"expected ({norm_hf_repo!r}, {norm_hf_prefix!r})"
                        )
                    if norm_hf_repo:
                        hf_rec = done_data.get("hf_tar_upload")
                        run_id_s = str(sh_spec.get("run_id") or "")
                        exp_tar_path = f"{norm_hf_prefix}/shards/{run_id_s}_shard_{i:03d}.tar.gz" if run_id_s else ""
                        rec_path_in_repo = (
                            str(hf_rec.get("path_in_repo") or "").strip().lstrip("/")
                            if isinstance(hf_rec, dict)
                            else ""
                        )
                        path_matches = (
                            rec_path_in_repo == exp_tar_path
                            if exp_tar_path
                            else rec_path_in_repo.startswith(f"{norm_hf_prefix}/")
                        )
                        if not (
                            isinstance(hf_rec, dict)
                            and bool(hf_rec.get("private_verified"))
                            and str(hf_rec.get("repo_id") or "").strip() == norm_hf_repo
                            and path_matches
                        ):
                            raise ValueError(
                                f"Fail-closed consolidation missing/mismatched verified private HF receipt "
                                f"for shard_{i:03d} (expected repo={norm_hf_repo!r}, path={exp_tar_path or norm_hf_prefix!r})"
                            )
        if require_all_shards_ok:
            bad = [
                f"shard_{i:03d}:status={reported_shards[i].get('status')!r}"
                for i in resolved_exp_indices
                if str(reported_shards[i].get("status", "")).strip().lower() != "ok"
            ]
            if bad:
                raise ValueError(f"Fail-closed consolidation detected non-ok shard(s): {bad}")
            for i in resolved_exp_indices:
                sd = reported_shards[i]
                exp_fams = sd.get("expected_family_indices")
                if exp_fams is not None and int(sd.get("n_families", -1)) != len(exp_fams):
                    raise ValueError(
                        f"Fail-closed consolidation incomplete shard_{i:03d}: "
                        f"n_families={sd.get('n_families')} != {len(exp_fams)}"
                    )
        shard_idx_iter = resolved_exp_indices
    else:
        shard_idx_iter = sorted(reported_shards.keys())
        if require_all_shards_ok:
            bad = [
                f"shard_{i:03d}:status={reported_shards[i].get('status')!r}"
                for i in shard_idx_iter
                if str(reported_shards[i].get("status", "")).strip().lower() != "ok"
            ]
            if bad:
                raise ValueError(f"Fail-closed consolidation detected non-ok shard(s): {bad}")

    rec_files = (
        [shards_dir / f"shard_{i:03d}_records.jsonl" for i in shard_idx_iter]
        if resolved_exp_indices is not None
        else sorted(shards_dir.glob("shard_[0-9][0-9][0-9]_records.jsonl"))
    )
    for rp in rec_files:
        if not rp.exists():
            raise ValueError(f"Fail-closed consolidation missing records file: {rp.name}")
        for raw in rp.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec_id = str(rec["id"])
            if rec_id in seen_ids:
                raise ValueError(f"Duplicate sample id across shards: {rec_id}")
            seen_ids.add(rec_id)
            if rec.get("family_id"):
                seen_families.add(str(rec["family_id"]))
            tf_s = str(rec["task_family"])
            md_s = str(rec["mode"])
            task_counts[tf_s] += 1
            sub_bucket_counts[str(rec.get("sub_bucket", ""))] += 1
            env_counts[str(rec["environment"])] += 1
            mode_counts[md_s] += 1
            if md_s == "mcq_bare":
                stratum_counts[f"{tf_s}_mcq_bare_abst_{rec.get('include_abstention_option')}"] += 1
            else:
                stratum_counts[f"{tf_s}_inspect"] += 1
            tier_counts[str(rec["observability_tier"])] += 1
            evidence_counts[str(rec["evidence"])] += 1
            next_action_counts[str(rec.get("next_action", "none"))] += 1
            if rec.get("bundle_type"):
                bundle_type_counts[str(rec["bundle_type"])] += 1
            partition_counts[str(rec.get("partition", "train"))] += 1
            if rec.get("is_directed_anchor"):
                directed_anchor_counts["directed_anchor"] += 1
            elif tf_s == "T3":
                directed_anchor_counts["intrinsic_front"] += 1
            if rec.get("hdri_id"):
                seen_hdris.add(str(rec["hdri_id"]))
            record_lines.append(line)

    cert_files = (
        [shards_dir / f"shard_{i:03d}_certificates.jsonl" for i in shard_idx_iter]
        if resolved_exp_indices is not None
        else sorted(shards_dir.glob("shard_[0-9][0-9][0-9]_certificates.jsonl"))
    )
    for cp in cert_files:
        if not cp.exists():
            raise ValueError(f"Fail-closed consolidation missing certificates file: {cp.name}")
        for raw_c in cp.read_text(encoding="utf-8").splitlines():
            c_line = raw_c.strip()
            if c_line:
                cert_lines.append(c_line)

    if require_all_shards_ok and len(record_lines) != len(cert_lines):
        raise ValueError(
            f"Fail-closed consolidation record/certificate count mismatch: "
            f"n_records={len(record_lines)} != n_certificates={len(cert_lines)}"
        )
    if require_all_shards_ok and len(record_lines) == 0 and len(cert_lines) == 0:
        raise ValueError(
            "Fail-closed consolidation produced zero records and zero certificates "
            "(all families dropped or empty shard outputs)"
        )

    records_path = local_run_dir / "records.jsonl"
    certs_path = local_run_dir / "certificates.jsonl"
    _write_text_atomic(records_path, "\n".join(record_lines) + ("\n" if record_lines else ""))
    _write_text_atomic(certs_path, "\n".join(cert_lines) + ("\n" if cert_lines else ""))

    manifest: dict[str, Any] = {
        "schema_version": "v5.0",
        "backend": "colab",
        "compute_device": CYCLES_BACKEND,
        "enabled_cuda_devices": sorted(cuda_devices),
        "output_root": str(local_run_dir),
        "n_shards_reported": len(reported_shards),
        "failed_shards": [],
        "n_families": len(seen_families),
        "n_records": len(record_lines),
        "n_certificates": len(cert_lines),
        "unique_hdri_count": len(seen_hdris),
        "partition_counts": dict(sorted(partition_counts.items())),
        "bundle_type_counts": dict(sorted(bundle_type_counts.items())),
        "task_family_counts": dict(sorted(task_counts.items())),
        "sub_bucket_counts": dict(sorted(sub_bucket_counts.items())),
        "environment_counts": dict(sorted(env_counts.items())),
        "mode_counts": dict(sorted(mode_counts.items())),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "observability_tier_counts": dict(sorted(tier_counts.items())),
        "evidence_counts": dict(sorted(evidence_counts.items())),
        "next_action_counts": dict(sorted(next_action_counts.items())),
        "t3_anchor_mode_counts": dict(sorted(directed_anchor_counts.items())),
        "drop_reason_counts": dict(sorted(drop_reasons.items())),
        "records_jsonl": str(records_path),
        "certificates_jsonl": str(certs_path),
    }
    _write_text_atomic(local_run_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def _safe_extract_tar_gz(tar_path: Path, dest_dir: Path) -> list[Path]:
    """Safely extract a `.tar.gz` archive into `dest_dir`, rejecting path traversal entries."""
    dest_res = dest_dir.resolve()
    dest_res.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            rel = PurePosixPath(member.name.lstrip("/"))
            if ".." in rel.parts:
                raise ValueError(f"Unsafe tar member path: {member.name}")
            target = (dest_res / Path(*rel.parts)).resolve()
            target.relative_to(dest_res)
            target.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            with src_fh, target.open("wb") as out_fh:
                shutil.copyfileobj(src_fh, out_fh)
            extracted.append(target)
    return extracted


def _write_temp_script(scratch_dir: Path, name: str, content: str) -> Path:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    p = scratch_dir / name
    p.write_text(content, encoding="utf-8", newline="\n")
    return p


def _resolve_exec_env(args: argparse.Namespace) -> dict[str, str]:
    """Collect optional non-empty runtime env vars (e.g. HF_TOKEN) for Colab exec without logging secrets."""
    env: dict[str, str] = {}
    need_private_hf = bool(
        str(getattr(args, "upload_hf_repo", "") or "").strip() or str(getattr(args, "assets_hf_uri", "") or "").strip()
    )
    hf_tok = resolve_stored_hf_token(
        explicit_token=str(getattr(args, "hf_token", "") or ""),
        prefer_stored=need_private_hf,
    )
    if hf_tok:
        env["HF_TOKEN"] = hf_tok
    return env


def _sync_and_bootstrap_session(
    session: ColabSession,
    *,
    trace_dir: Path,
    scratch_dir: Path,
    install_blender: bool,
    cleanup_local_tar: bool = False,
    assets_tar: str = "",
    assets_gdrive_id: str = "",
    assets_hf_uri: str = "",
    exec_env: dict[str, str] | None = None,
    timeout_sec: float = 900.0,
) -> dict[str, Any]:
    """Pack and upload `gemma_trace/` (+ optional local assets tar), then bootstrap pip deps & Blender 4.2.3 LTS."""
    scratch_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=scratch_dir, prefix=f"gemma_trace_{session.session_name}_", suffix=".tar.gz", delete=False
    ) as source_file:
        bundle_local = Path(source_file.name)
    bundle_meta = pack_gemma_trace_bundle(trace_dir, bundle_local)
    with bundle_local.open("rb") as bundle_stream:
        bundle_meta["sha256"] = hashlib.file_digest(bundle_stream, "sha256").hexdigest()
    session.upload(bundle_local, "/content/gemma_trace_bundle.tar.gz", timeout_sec=300.0)
    if cleanup_local_tar:
        bundle_local.unlink()
    bundle_meta["local_retained"] = not cleanup_local_tar
    remote_assets_tar = ""
    if assets_tar.strip():
        local_tar = Path(assets_tar).resolve()
        if not local_tar.exists():
            raise FileNotFoundError(f"--assets-tar not found: {local_tar}")
        remote_assets_tar = "/content/assets_v5_uploaded.tar.gz"
        session.upload(local_tar, remote_assets_tar, timeout_sec=1200.0)
    boot_script = _write_temp_script(
        scratch_dir,
        f"bootstrap_{session.session_name}.py",
        _build_remote_bootstrap_script(
            install_blender=install_blender,
            remote_assets_tar=remote_assets_tar,
            assets_gdrive_id=assets_gdrive_id.strip(),
            assets_hf_uri=assets_hf_uri.strip(),
        ),
    )
    stdout = session.exec_file(boot_script, timeout_sec=timeout_sec, env=exec_env)
    boot_info = _extract_json_marker(stdout, "COLAB_BOOTSTRAP_JSON:")
    return {"bundle": bundle_meta, "bootstrap": boot_info}


def run_ingest_assets_mode(
    args: argparse.Namespace,
    *,
    client: ColabCLIClient,
    trace_dir: Path,
    local_out_dir: Path,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Execute `--mode ingest-assets` on a Colab VM with guaranteed teardown."""
    local_out_dir.mkdir(parents=True, exist_ok=True)
    session_name = args.session_name or make_unique_session_name("ingest", args.run_id)
    cfg_path = make_isolated_config_path(client, session_name)
    exec_env = _resolve_exec_env(args)

    with ColabSession(
        client,
        session_name=session_name,
        gpu=args.gpu,
        high_mem=args.high_mem,
        config_path=cfg_path,
        reuse_existing=bool(args.reuse_session),
        keep_on_exit=bool(args.keep_session),
        provision_retries=int(getattr(args, "provision_retries", 3)),
        provision_backoff_sec=float(getattr(args, "provision_backoff_sec", 20.0)),
    ) as sess:
        boot = _sync_and_bootstrap_session(
            sess,
            trace_dir=trace_dir,
            scratch_dir=scratch_dir,
            install_blender=False,
            cleanup_local_tar=args.cleanup_local_tar,
            exec_env=exec_env,
        )
        upload_hf_repo = str(getattr(args, "upload_hf_repo", "") or "").strip()
        hf_prefix = str(getattr(args, "hf_path_prefix", "") or "inputs/assets").strip().strip("/")
        hf_tar_rel = f"{hf_prefix}/{args.run_id}.tar.gz" if (upload_hf_repo and args.pack_assets_tar) else ""
        hf_man_rel = f"{hf_prefix}/{args.run_id}_manifest.json" if upload_hf_repo else ""
        ingest_script = _write_temp_script(
            scratch_dir,
            f"ingest_{session_name}.py",
            _build_remote_ingest_script(
                seed=args.seed,
                pack_assets_tar=bool(args.pack_assets_tar),
                upload_hf_repo=upload_hf_repo,
                hf_tar_path_in_repo=hf_tar_rel,
                hf_manifest_path_in_repo=hf_man_rel,
            ),
        )
        stdout = sess.exec_file(ingest_script, timeout_sec=float(args.timeout_sec), env=exec_env)
        ingest_res = _extract_json_marker(stdout, "COLAB_INGEST_JSON:")

        manifest_local = local_out_dir / "asset_manifest_v5.json"
        summary_local = local_out_dir / "ingest_summary.json"
        sess.download(ingest_res["manifest_path"], manifest_local)
        sess.download(ingest_res["summary_path"], summary_local)

        drive_uploads: list[dict[str, Any]] = []
        if args.upload_drive:
            drive_uploads.append(
                upload_file_to_gdrive(
                    manifest_local,
                    parent_folder_id=args.gdrive_reports_parent,
                    account=args.gdrive_account,
                )
            )
            if args.pack_assets_tar and ingest_res.get("tar_info"):
                tar_local = local_out_dir / f"{args.run_id}_assets_v5.tar.gz"
                sess.download(ingest_res["tar_info"]["remote_tar"], tar_local, timeout_sec=1200.0)
                drive_uploads.append(
                    upload_file_to_gdrive(
                        tar_local,
                        parent_folder_id=args.gdrive_assets_parent,
                        account=args.gdrive_account,
                    )
                )
                # Delete local temp tarball ONLY AFTER Drive upload succeeds (never in finally!).
                if args.cleanup_local_tar and tar_local.exists():
                    tar_local.unlink()

    return {
        "mode": "ingest-assets",
        "run_id": args.run_id,
        "session_name": session_name,
        "kept_session": bool(args.keep_session),
        "bootstrap": boot,
        "ingest": ingest_res,
        "local_manifest": str(manifest_local),
        "drive_uploads": drive_uploads,
    }


def run_launch_check_mode(
    args: argparse.Namespace,
    *,
    client: ColabCLIClient,
    trace_dir: Path,
    local_out_dir: Path,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Execute `--mode launch-check` (Gate 2 + 14-case 64-SPP Cycles CUDA batch + Gate 4 controls) on Colab GPU."""
    local_out_dir.mkdir(parents=True, exist_ok=True)
    session_name = args.session_name or make_unique_session_name("lc", args.run_id)
    cfg_path = make_isolated_config_path(client, session_name)
    exec_env = _resolve_exec_env(args)

    with ColabSession(
        client,
        session_name=session_name,
        gpu=args.gpu,
        high_mem=args.high_mem,
        config_path=cfg_path,
        reuse_existing=bool(args.reuse_session),
        keep_on_exit=bool(args.keep_session),
        provision_retries=int(getattr(args, "provision_retries", 3)),
        provision_backoff_sec=float(getattr(args, "provision_backoff_sec", 20.0)),
    ) as sess:
        boot = _sync_and_bootstrap_session(
            sess,
            trace_dir=trace_dir,
            scratch_dir=scratch_dir,
            install_blender=True,
            cleanup_local_tar=args.cleanup_local_tar,
            assets_tar=str(getattr(args, "assets_tar", "")),
            assets_gdrive_id=str(getattr(args, "assets_gdrive_id", "")),
            assets_hf_uri=str(getattr(args, "assets_hf_uri", "")),
            exec_env=exec_env,
        )
        lc_script = _write_temp_script(
            scratch_dir,
            f"launch_check_{session_name}.py",
            _build_remote_launch_check_script(
                run_id=args.run_id,
                seed=args.seed,
                partition=args.partition,
                allow_procedural_fallback=bool(args.allow_procedural_fallback),
                cpu_proxy=bool(args.cpu_proxy),
                max_review_pngs=int(args.max_review_pngs),
            ),
        )
        stdout = sess.exec_file(lc_script, timeout_sec=float(args.timeout_sec), env=exec_env)
        lc_summary = _extract_json_marker(stdout, "COLAB_LAUNCH_CHECK_JSON:")

        bundle_local = local_out_dir / f"{args.run_id}_launch_check_artifacts.tar.gz"
        sess.download("/content/launch_check_artifacts.tar.gz", bundle_local, timeout_sec=600.0)

    extracted = _safe_extract_tar_gz(bundle_local, local_out_dir)

    gallery_info: dict[str, Any] | None = None
    if getattr(args, "compare_gallery_dir", "").strip():
        gallery_path = local_out_dir / f"{args.run_id}_old_vs_new_gallery.png"
        gallery_info = build_old_vs_new_gallery(
            Path(args.compare_gallery_dir),
            local_out_dir / "review_pngs",
            gallery_path,
        )

    drive_uploads: list[dict[str, Any]] = []
    if args.upload_drive:
        report_src = local_out_dir / "launch_check_report.json"
        if report_src.exists():
            named_report = local_out_dir / f"{args.run_id}_report.json"
            shutil.copy2(report_src, named_report)
            drive_uploads.append(
                upload_file_to_gdrive(
                    named_report,
                    parent_folder_id=args.gdrive_reports_parent,
                    account=args.gdrive_account,
                )
            )
        if gallery_info is not None:
            drive_uploads.append(
                upload_file_to_gdrive(
                    Path(gallery_info["gallery_png"]),
                    parent_folder_id=args.gdrive_contact_sheets_parent,
                    account=args.gdrive_account,
                )
            )
        review_dir = local_out_dir / "review_pngs"
        if review_dir.is_dir():
            for png in sorted(review_dir.glob("*.png")):
                prefixed = review_dir / f"{args.run_id}_{png.name}"
                if not png.name.startswith(f"{args.run_id}_"):
                    shutil.copy2(png, prefixed)
                    upload_src = prefixed
                else:
                    upload_src = png
                drive_uploads.append(
                    upload_file_to_gdrive(
                        upload_src,
                        parent_folder_id=args.gdrive_contact_sheets_parent,
                        account=args.gdrive_account,
                    )
                )

    # Unlink local launch-check tar ONLY AFTER extraction AND any requested Drive uploads succeed!
    if args.cleanup_local_tar and bundle_local.exists():
        bundle_local.unlink()

    return {
        "mode": "launch-check",
        "run_id": args.run_id,
        "gpu": args.gpu,
        "passed": bool(lc_summary.get("passed", False)),
        "bootstrap": boot,
        "launch_check_summary": lc_summary,
        "gallery": gallery_info,
        "extracted_files": [str(p) for p in extracted],
        "local_report": str(local_out_dir / "launch_check_report.json"),
        "drive_uploads": drive_uploads,
    }


def _run_single_colab_shard(
    shard_spec: dict[str, Any],
    *,
    args: argparse.Namespace,
    client: ColabCLIClient,
    trace_dir: Path,
    local_out_dir: Path,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Run one family-disjoint shard inside its own isolated Colab GPU session with guaranteed teardown."""
    shard_idx = int(shard_spec["shard_index"])
    shards_dir = local_out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_json_local = shards_dir / f"shard_{shard_idx:03d}.json"
    records_local = shards_dir / f"shard_{shard_idx:03d}_records.jsonl"
    certs_local = shards_dir / f"shard_{shard_idx:03d}_certificates.jsonl"
    tar_local = shards_dir / f"{args.run_id}_shard_{shard_idx:03d}.tar.gz"
    done_marker = shards_dir / f"shard_{shard_idx:03d}_done.json"

    upload_hf_repo = str(getattr(args, "upload_hf_repo", "") or "").strip()
    hf_prefix = str(getattr(args, "hf_path_prefix", "") or f"outputs/step_b/{args.run_id}").strip().strip("/")
    expected_hf_prefix = hf_prefix if upload_hf_repo else ""
    hf_tar_rel = f"{hf_prefix}/shards/{args.run_id}_shard_{shard_idx:03d}.tar.gz" if upload_hf_repo else ""
    planned_fams = [int(x) for x in shard_spec["family_indices"]]
    plan_digest = compute_shard_plan_digest(shard_spec)

    if args.resume and done_marker.exists():
        try:
            done_data = json.loads(done_marker.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Fail-closed resume blocked for shard_{shard_idx:03d}: unreadable {done_marker.name}: {exc}"
            ) from exc
        done_fams = done_data.get("family_indices")
        done_digest = str(done_data.get("plan_digest") or "").strip()
        if (
            not isinstance(done_fams, list)
            or [int(x) for x in done_fams] != planned_fams
            or done_digest != plan_digest
        ):
            raise ValueError(
                f"Fail-closed resume blocked for shard_{shard_idx:03d}: done marker plan mismatch "
                f"(marker digest={done_digest!r} families={done_fams!r} != "
                f"planned digest={plan_digest!r} families={planned_fams!r})"
            )
        done_hf_repo = str(done_data.get("upload_hf_repo") or "").strip()
        done_hf_prefix = str(done_data.get("hf_path_prefix") or "").strip().strip("/")
        if done_hf_repo != upload_hf_repo or done_hf_prefix != expected_hf_prefix:
            raise ValueError(
                f"Fail-closed resume blocked for shard_{shard_idx:03d}: HF upload target mismatch "
                f"(marker ({done_hf_repo!r}, {done_hf_prefix!r}) != "
                f"requested ({upload_hf_repo!r}, {expected_hf_prefix!r}))"
            )
        if upload_hf_repo:
            hf_rec = done_data.get("hf_tar_upload")
            if not (
                isinstance(hf_rec, dict)
                and bool(hf_rec.get("private_verified"))
                and str(hf_rec.get("repo_id") or "").strip() == upload_hf_repo
                and str(hf_rec.get("path_in_repo") or "").strip().lstrip("/") == hf_tar_rel
            ):
                raise ValueError(
                    f"Fail-closed resume blocked for shard_{shard_idx:03d}: "
                    f"missing/mismatched verified private HF receipt for ({upload_hf_repo!r}, {hf_tar_rel!r})"
                )
        if bool(args.upload_drive):
            drive_rec = done_data.get("drive_tar_upload")
            if not (isinstance(drive_rec, dict) and str(drive_rec.get("drive_id") or "").strip()):
                raise ValueError(f"Fail-closed resume blocked for shard_{shard_idx:03d}: missing Drive upload receipt")
        required_local = [shard_json_local, records_local, certs_local]
        if bool(args.download_shard_tars) and not bool(args.upload_drive) and not upload_hf_repo:
            required_local.append(tar_local)
        if all(p.exists() for p in required_local):
            shard_json_data = json.loads(shard_json_local.read_text(encoding="utf-8"))
            sj_exp_fams = shard_json_data.get("expected_family_indices")
            if sj_exp_fams is not None and [int(x) for x in sj_exp_fams] != planned_fams:
                raise ValueError(
                    f"Fail-closed resume blocked for shard_{shard_idx:03d}: "
                    f"shard JSON expected_family_indices={sj_exp_fams!r} != planned {planned_fams!r}"
                )
            for stale_fail in shards_dir.glob(f"shard_{shard_idx:03d}_failed_*.json"):
                stale_fail.unlink(missing_ok=True)
            resumed_n_records = _count_nonempty_lines(records_local)
            resumed_n_certs = _count_nonempty_lines(certs_local)
            return {
                "shard_index": shard_idx,
                "resumed": True,
                **shard_json_data,
                "n_records": int(shard_json_data.get("n_records", resumed_n_records)),
                "n_certificates": int(shard_json_data.get("n_certificates", resumed_n_certs)),
                "plan_digest": plan_digest,
                "family_indices": planned_fams,
                "drive_tar_upload": done_data.get("drive_tar_upload"),
                "hf_tar_upload": done_data.get("hf_tar_upload"),
            }

    attempt_id = str(shard_spec.get("attempt_id") or "").strip() or uuid.uuid4().hex[:8]
    shard_spec_run = {**shard_spec, "attempt_id": attempt_id}
    raw_order = str(getattr(args, "gpu_fallback_order", "") or "").strip()
    gpu_tiers = [g.strip() for g in raw_order.split(",") if g.strip()] if raw_order else [args.gpu]
    for tier in gpu_tiers:
        if tier not in VALID_GPUS:
            raise ValueError(f"Invalid GPU tier {tier!r} in --gpu-fallback-order; expected one of {VALID_GPUS}")

    explicit_prefix = str(getattr(args, "session_name", "") or "").strip()
    remote_tar = f"/content/{args.run_id}_shard_{shard_idx:03d}.tar.gz"
    exec_env = _resolve_exec_env(args)
    if shard_idx > 0 and float(getattr(args, "stagger_sec", 0.0)) > 0.0:
        time.sleep(float(args.stagger_sec) * min(shard_idx, int(getattr(args, "num_workers", shard_idx))))

    last_prov_exc: Exception | None = None
    allocated_gpu = gpu_tiers[0]
    shard_meta: dict[str, Any] | None = None
    drive_tar_upload: dict[str, Any] | None = None
    hf_tar_upload: dict[str, Any] | None = None

    for tier_idx, gpu_tier in enumerate(gpu_tiers):
        allocated_gpu = gpu_tier
        suffix = f"w{shard_idx:02d}" if not explicit_prefix else f"s{shard_idx:02d}-{attempt_id[:4]}"
        session_name = (
            make_unique_session_name("stepb", f"{explicit_prefix}_{args.run_id}_{attempt_id[:4]}", suffix=suffix)
            if explicit_prefix
            else make_unique_session_name("sh", args.run_id, suffix=f"w{shard_idx:02d}")
        )
        cfg_path = make_isolated_config_path(client, f"{session_name}_{int(time.time())}_{attempt_id[:4]}")
        sess_obj = ColabSession(
            client,
            session_name=session_name,
            gpu=gpu_tier,
            high_mem=args.high_mem,
            config_path=cfg_path,
            reuse_existing=False,
            keep_on_exit=bool(getattr(args, "keep_session", False)),
            provision_retries=int(getattr(args, "provision_retries", 3)),
            provision_backoff_sec=float(getattr(args, "provision_backoff_sec", 20.0)),
        )
        try:
            sess_obj.__enter__()
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            last_prov_exc = exc
            msg = str(exc)
            can_fallback = tier_idx + 1 < len(gpu_tiers) and (
                isinstance(exc, subprocess.TimeoutExpired)
                or "Service Unavailable" in msg
                or "503" in msg
                or "429" in msg
                or "Backend rejected accelerator" in msg
                or "timed out" in msg.lower()
            )
            if can_fallback:
                continue
            raise

        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            _sync_and_bootstrap_session(
                sess_obj,
                trace_dir=trace_dir,
                scratch_dir=scratch_dir,
                install_blender=True,
                cleanup_local_tar=args.cleanup_local_tar,
                assets_tar=str(getattr(args, "assets_tar", "")),
                assets_gdrive_id=str(getattr(args, "assets_gdrive_id", "")),
                assets_hf_uri=str(getattr(args, "assets_hf_uri", "")),
                exec_env=exec_env,
            )
            shard_script = _write_temp_script(
                scratch_dir,
                f"render_shard_{session_name}_{attempt_id}.py",
                _build_remote_render_shard_script(
                    shard_spec_run,
                    remote_shard_tar=remote_tar,
                    upload_hf_repo=upload_hf_repo,
                    hf_tar_path_in_repo=hf_tar_rel,
                ),
            )
            stdout = sess_obj.exec_file(shard_script, timeout_sec=float(args.timeout_sec), env=exec_env)
            shard_meta = _extract_json_marker(stdout, "COLAB_SHARD_JSON:")
            hf_tar_upload = shard_meta.get("hf_tar_upload")
            if upload_hf_repo and not (isinstance(hf_tar_upload, dict) and hf_tar_upload.get("private_verified")):
                raise RuntimeError(
                    f"Shard {shard_idx:03d} did not return a verified private HF upload receipt for {upload_hf_repo!r}"
                )

            # Download compact shard JSON + JSONL metadata directly first
            remote_out_root = str(shard_spec_run["output_root"]).rstrip("/")
            sess_obj.download(f"{remote_out_root}/shards/shard_{shard_idx:03d}.json", shard_json_local)
            sess_obj.download(f"{remote_out_root}/shards/shard_{shard_idx:03d}_records.jsonl", records_local)
            sess_obj.download(f"{remote_out_root}/shards/shard_{shard_idx:03d}_certificates.jsonl", certs_local)

            if args.download_shard_tars or args.upload_drive:
                sess_obj.download(remote_tar, tar_local, timeout_sec=1200.0)
                if args.upload_drive:
                    drive_tar_upload = upload_file_to_gdrive(
                        tar_local,
                        parent_folder_id=args.gdrive_shards_parent,
                        account=args.gdrive_account,
                    )
                    # Delete local temp shard tarball ONLY AFTER Drive upload succeeds (never in finally!).
                    if args.cleanup_local_tar and tar_local.exists():
                        tar_local.unlink()
            last_prov_exc = None
            break
        except BaseException:
            exc_info = sys.exc_info()
            raise
        finally:
            sess_obj.__exit__(*exc_info)

    if shard_meta is None:
        assert last_prov_exc is not None
        raise last_prov_exc

    for stale_fail in shards_dir.glob(f"shard_{shard_idx:03d}_failed_*.json"):
        stale_fail.unlink(missing_ok=True)

    # Write atomic completion marker ONLY AFTER metadata, tar download, and remote uploads all succeeded!
    done_payload = {
        "status": "ok",
        "run_id": args.run_id,
        "shard_index": shard_idx,
        "attempt_id": attempt_id,
        "family_indices": planned_fams,
        "plan_digest": plan_digest,
        "upload_hf_repo": upload_hf_repo,
        "hf_path_prefix": expected_hf_prefix,
        "hf_tar_path_in_repo": hf_tar_rel,
        "allocated_gpu": allocated_gpu,
        "completed_at_epoch": round(time.time(), 3),
        "shard_tar_sha256": shard_meta.get("shard_tar_sha256"),
        "shard_tar_bytes": shard_meta.get("shard_tar_bytes"),
        "drive_tar_upload": drive_tar_upload,
        "hf_tar_upload": hf_tar_upload,
        "kept_local_tar": tar_local.exists(),
    }
    _write_text_atomic(done_marker, json.dumps(done_payload, indent=2) + "\n")

    return {
        **shard_meta,
        "plan_digest": plan_digest,
        "family_indices": planned_fams,
        "allocated_gpu": allocated_gpu,
        "resumed": False,
        "drive_tar_upload": drive_tar_upload,
        "hf_tar_upload": hf_tar_upload,
    }


def _load_modal_render_farm() -> Any:
    ensure_modal_importable()
    return importlib.import_module("gemma_trace.factory.modal_render_farm")


def run_render_shards_mode(
    args: argparse.Namespace,
    *,
    client: ColabCLIClient,
    trace_dir: Path,
    local_out_dir: Path,
    scratch_dir: Path,
) -> dict[str, Any]:
    """Execute `--mode render-shards` across K parallel isolated Colab GPU workers (fail-closed)."""
    mrf = _load_modal_render_farm()

    local_out_dir.mkdir(parents=True, exist_ok=True)
    max_fps = int(getattr(args, "max_families_per_shard", 0) or 0)
    shards = mrf.plan_family_shards(
        num_families=int(args.num_families),
        num_workers=int(args.num_workers),
        run_id=args.run_id,
        seed=int(args.seed),
        start_family_index=int(getattr(args, "start_family_index", 0) or 0),
        max_families_per_shard=max_fps if max_fps > 0 else None,
        cpu_proxy=bool(args.cpu_proxy),
        output_base=REMOTE_FACTORY_ROOT,
        partition=args.partition,
        asset_manifest=f"{REMOTE_ASSET_ROOT}/asset_manifest_v5.json",
        bundle_mode=args.bundle_mode,
        output_mode=args.output_mode.strip() or None,
        allow_procedural_fallback=bool(args.allow_procedural_fallback),
    )

    raw_sel = str(getattr(args, "shard_indices", "") or "").strip()
    if raw_sel:
        wanted = {int(tok.strip()) for tok in raw_sel.split(",") if tok.strip()}
        selected_shards = [sh for sh in shards if int(sh["shard_index"]) in wanted]
        if not selected_shards:
            raise ValueError(f"--shard-indices {raw_sel!r} matched 0 of {len(shards)} planned shards")
    else:
        selected_shards = shards

    max_workers = max(1, min(int(args.num_workers), len(selected_shards)))
    shard_results: list[dict[str, Any]] = []
    failed_shards: list[dict[str, Any]] = []
    shards_dir = local_out_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        fut_to_shard = {
            pool.submit(
                _run_single_colab_shard,
                shard,
                args=args,
                client=client,
                trace_dir=trace_dir,
                local_out_dir=local_out_dir,
                scratch_dir=scratch_dir,
            ): shard
            for shard in selected_shards
        }
        for fut in concurrent.futures.as_completed(fut_to_shard):
            sh = fut_to_shard[fut]
            s_idx = int(sh["shard_index"])
            try:
                shard_results.append(fut.result())
            except Exception as exc:
                err_msg = f"{type(exc).__name__}: {exc}"
                failed_shards.append({"shard_index": s_idx, "error": err_msg})
                fail_receipt = {
                    "status": "failed",
                    "run_id": args.run_id,
                    "shard_index": s_idx,
                    "expected_family_indices": sh["family_indices"],
                    "error": err_msg,
                    "failed_at_epoch": round(time.time(), 3),
                }
                _write_text_atomic(
                    shards_dir / f"shard_{s_idx:03d}_failed_{int(time.time())}.json",
                    json.dumps(fail_receipt, indent=2) + "\n",
                )

    shard_results.sort(key=lambda r: int(r["shard_index"]))
    failed_shards.sort(key=lambda r: int(r["shard_index"]))

    if failed_shards:
        return {
            "mode": "render-shards",
            "run_id": args.run_id,
            "passed": False,
            "gpu": args.gpu,
            "num_workers": max_workers,
            "total_planned_shards": len(shards),
            "selected_shard_indices": [int(sh["shard_index"]) for sh in selected_shards],
            "failed_shards": failed_shards,
            "shards": shard_results,
            "manifest": None,
            "drive_uploads": [],
            "hf_uploads": [],
        }

    is_partial_subset = len(selected_shards) < len(shards)
    manifest: dict[str, Any] | None = None
    drive_uploads: list[dict[str, Any]] = []
    hf_uploads: list[dict[str, Any]] = []
    upload_hf_repo = str(getattr(args, "upload_hf_repo", "") or "").strip()
    hf_prefix = str(getattr(args, "hf_path_prefix", "") or f"outputs/step_b/{args.run_id}").strip().strip("/")
    expected_hf_prefix = hf_prefix if upload_hf_repo else ""
    if not is_partial_subset or all(
        (shards_dir / f"shard_{int(sh['shard_index']):03d}_done.json").exists() for sh in shards
    ):
        manifest = consolidate_colab_shards(
            local_out_dir,
            expected_shards=[int(sh["shard_index"]) for sh in shards],
            expected_plan=shards,
            expected_hf_repo=upload_hf_repo,
            expected_hf_prefix=expected_hf_prefix,
            require_all_shards_ok=True,
        )
        if args.upload_drive:
            named_manifest = local_out_dir / f"{args.run_id}_manifest.json"
            shutil.copy2(local_out_dir / "manifest.json", named_manifest)
            drive_uploads.append(
                upload_file_to_gdrive(
                    named_manifest,
                    parent_folder_id=args.gdrive_shards_parent,
                    account=args.gdrive_account,
                )
            )
        if upload_hf_repo:
            tok = str(getattr(args, "hf_token", "") or "")
            for fname in ("manifest.json", "records.jsonl", "certificates.jsonl"):
                fpath = local_out_dir / fname
                if fpath.is_file():
                    hf_uploads.append(
                        upload_file_to_private_hf(
                            fpath,
                            repo_id=upload_hf_repo,
                            path_in_repo=f"{hf_prefix}/{fname}",
                            token=tok,
                        )
                    )

    failure_reason: str | None = None
    if manifest is not None:
        m_rec = int(manifest.get("n_records", 0))
        m_cert = int(manifest.get("n_certificates", 0))
        if m_rec == 0 and m_cert == 0:
            passed = False
            failure_reason = "zero_records_and_certificates"
        elif m_rec != m_cert:
            passed = False
            failure_reason = f"record_certificate_mismatch:{m_rec}!={m_cert}"
        elif manifest.get("failed_shards"):
            passed = False
            failure_reason = "failed_shards_present"
        else:
            passed = m_rec > 0
    else:
        total_rec = 0
        total_cert = 0
        for s_res in shard_results:
            s_i = int(s_res["shard_index"])
            rp = shards_dir / f"shard_{s_i:03d}_records.jsonl"
            cp = shards_dir / f"shard_{s_i:03d}_certificates.jsonl"
            total_rec += _count_nonempty_lines(rp) if rp.is_file() else int(s_res.get("n_records", 0))
            total_cert += _count_nonempty_lines(cp) if cp.is_file() else int(s_res.get("n_certificates", 0))
        if total_rec == 0 and total_cert == 0:
            passed = False
            failure_reason = "zero_records_and_certificates"
        elif total_rec != total_cert:
            passed = False
            failure_reason = f"record_certificate_mismatch:{total_rec}!={total_cert}"
        else:
            passed = total_rec > 0

    return {
        "mode": "render-shards",
        "run_id": args.run_id,
        "passed": passed,
        "failure_reason": failure_reason,
        "partial_subset": is_partial_subset and manifest is None,
        "gpu": args.gpu,
        "num_workers": max_workers,
        "total_planned_shards": len(shards),
        "selected_shard_indices": [int(sh["shard_index"]) for sh in selected_shards],
        "failed_shards": [],
        "shards": shard_results,
        "manifest": manifest,
        "drive_uploads": drive_uploads,
        "hf_uploads": hf_uploads,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Google Colab CLI GPU render & asset-ingestion farm for TRACE-Factory v5."
    )
    parser.add_argument("--mode", required=True, choices=VALID_MODES, help="Execution mode.")
    parser.add_argument("--run-id", default="", help="Run identifier (auto-generated if omitted).")
    parser.add_argument(
        "--gpu",
        default=None,
        choices=VALID_GPUS,
        help="Colab GPU accelerator (default: ''/CPU for ingest-assets, 'L4' for launch-check/render-shards).",
    )
    parser.add_argument("--high-mem", action="store_true", help="Request Colab high-RAM shape where supported.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic factory RNG seed.")
    parser.add_argument("--partition", default="val", choices=VALID_PARTITIONS, help="Asset/scene partition.")
    parser.add_argument(
        "--bundle-mode", default="standard", choices=VALID_BUNDLE_MODES, help="Standard or CF bundles."
    )
    parser.add_argument("--output-mode", default="", help="Optional forced output mode ('inspect' or 'mcq_bare').")
    parser.add_argument("--num-families", type=int, default=128, help="Number of families for --mode render-shards.")
    parser.add_argument(
        "--start-family-index",
        type=int,
        default=0,
        help="Global starting family_index for --mode render-shards (preserves deterministic scene IDs).",
    )
    parser.add_argument(
        "--max-families-per-shard",
        type=int,
        default=0,
        help="Optional cap on families per shard to produce balanced micro-batches (0 = num_workers shards).",
    )
    parser.add_argument(
        "--shard-indices",
        default="",
        help="Optional comma-separated subset of shard indices to execute (e.g. '0,1,2').",
    )
    parser.add_argument("--num-workers", type=int, default=2, help="Parallel Colab GPU workers for render-shards.")
    parser.add_argument(
        "--gpu-fallback-order",
        default="",
        help="Optional comma-separated per-shard Colab GPU fallback order (e.g. 'A100,L4,T4').",
    )
    parser.add_argument("--cpu-proxy", action="store_true", help="Use fast CPU proxy mode instead of 64-SPP Cycles.")
    parser.add_argument(
        "--allow-procedural-fallback",
        action="store_true",
        help="Allow procedural fallback assets (CPU/debug only).",
    )
    parser.add_argument("--timeout-sec", type=float, default=3600.0, help="Per-exec timeout in seconds.")
    parser.add_argument("--max-review-pngs", type=int, default=16, help="Max curated review PNGs in launch-check.")
    parser.add_argument(
        "--compare-gallery-dir",
        default="",
        help="Optional directory of baseline/old PNGs to pair into an old-vs-new side-by-side contact gallery.",
    )
    parser.add_argument(
        "--stagger-sec",
        type=float,
        default=15.0,
        help="Seconds to stagger parallel worker startup in --mode render-shards (reduces 503 contention).",
    )
    parser.add_argument(
        "--provision-retries",
        type=int,
        default=3,
        help="Retry attempts on transient Colab 503 Service Unavailable during VM provisioning.",
    )
    parser.add_argument(
        "--provision-backoff-sec",
        type=float,
        default=20.0,
        help="Linear backoff base seconds between Colab provisioning retries.",
    )
    parser.add_argument("--session-name", default="", help="Optional explicit Colab session name.")
    parser.add_argument("--reuse-session", action="store_true", help="Attach to existing --session-name.")
    parser.add_argument("--keep-session", action="store_true", help="Keep Colab VM alive after completion.")
    parser.add_argument("--resume", action="store_true", help="Skip already completed shards in --mode render-shards.")
    parser.add_argument(
        "--assets-tar",
        default="",
        help="Optional local pre-built assets_v5.tar.gz uploaded to Colab VM to skip repeated asset downloads.",
    )
    parser.add_argument(
        "--assets-gdrive-id",
        default="",
        help="Optional Google Drive file ID of pre-built assets_v5.tar.gz fetched inside Colab VM via gdown.",
    )
    parser.add_argument(
        "--assets-hf-uri",
        default="",
        help="Optional private HF dataset URI (hf://datasets/owner/repo/path.tar.gz) fetched directly inside Colab VM.",
    )
    parser.add_argument(
        "--upload-hf-repo",
        default="",
        help="Optional STRICTLY PRIVATE HF dataset repo (e.g. BlackCat1337/gemma-trace-v5-private) for direct in-VM uploads.",
    )
    parser.add_argument(
        "--hf-path-prefix",
        default="",
        help="Path prefix inside --upload-hf-repo (defaults to 'inputs/assets' or 'outputs/step_b/<run_id>').",
    )
    parser.add_argument(
        "--hf-token",
        default="",
        help="Optional Hugging Face token forwarded to Colab exec via --env HF_TOKEN (falls back to $HF_TOKEN).",
    )
    parser.add_argument(
        "--pack-assets-tar",
        action="store_true",
        help="In ingest-assets mode, also pack /content/assets/v5 into a tarball for Drive backup.",
    )
    parser.add_argument(
        "--download-shard-tars",
        action="store_true",
        help="Download rendered shard tarballs locally even when --upload-drive is False.",
    )
    parser.add_argument(
        "--cleanup-local-tar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Remove generated source tarballs after Colab upload and output tarballs after extraction/Drive upload "
            "(default: True)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Local scratch output directory for compact JSON reports/manifests/review PNGs.",
    )
    parser.add_argument("--upload-drive", action="store_true", help="Upload compact outputs/shards to Google Drive.")
    parser.add_argument("--gdrive-account", default=DEFAULT_GDRIVE_ACCOUNT, help="Google Drive account name.")
    parser.add_argument("--gdrive-reports-parent", default=GDRIVE_FOLDER_REPORTS, help="Drive folder ID for reports.")
    parser.add_argument(
        "--gdrive-contact-sheets-parent",
        default=GDRIVE_FOLDER_CONTACT_SHEETS,
        help="Drive folder ID for review PNGs/contact sheets.",
    )
    parser.add_argument(
        "--gdrive-shards-parent",
        default="",
        help="Drive folder ID for shard tarballs & manifests (defaults to eval_benchmarks for val, pilot_datasets for train).",
    )
    parser.add_argument(
        "--gdrive-assets-parent",
        default=GDRIVE_FOLDER_PILOT_DATASETS,
        help="Drive folder ID for optional packed asset archive.",
    )
    parser.add_argument("--wsl-distro", default=DEFAULT_WSL_DISTRO, help="WSL distro containing Colab CLI.")
    parser.add_argument("--colab-home", default=DEFAULT_COLAB_HOME, help="HOME dir inside WSL for Colab CLI.")
    parser.add_argument("--colab-bin", default=DEFAULT_COLAB_BIN, help="Path to colab CLI binary.")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved execution plan without allocating VMs.")
    args = parser.parse_args(argv)

    if args.gpu is None:
        args.gpu = "" if args.mode == "ingest-assets" else "L4"
    if not args.run_id.strip():
        args.run_id = time.strftime(f"colab_{args.mode.replace('-', '_')}_%Y%m%d_%H%M%S")
    if not args.gdrive_shards_parent.strip():
        args.gdrive_shards_parent = (
            GDRIVE_FOLDER_EVAL_BENCHMARKS if args.partition == "val" else GDRIVE_FOLDER_PILOT_DATASETS
        )
    if (
        args.mode == "render-shards"
        and not args.dry_run
        and not (args.upload_drive or args.upload_hf_repo.strip() or args.download_shard_tars or args.keep_session)
    ):
        parser.error(
            "--mode render-shards requires at least one of --upload-drive, --upload-hf-repo, "
            "--download-shard-tars, or --keep-session so rendered shard PNGs are not stranded and deleted on colab stop."
        )
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    trace_dir = Path(__file__).resolve().parents[1]
    repo_root = str(trace_dir.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    scratch_root = (
        Path(args.output_dir).resolve()
        if args.output_dir.strip()
        else Path(tempfile.gettempdir()) / "gemma_trace_colab" / args.run_id
    )
    scratch_scripts = scratch_root / "_colab_scripts"
    client = ColabCLIClient(
        wsl_distro=args.wsl_distro,
        colab_home=args.colab_home,
        colab_bin=args.colab_bin,
    )

    if args.dry_run:
        mrf = _load_modal_render_farm()

        plan_payload: dict[str, Any] = {
            "dry_run": True,
            "mode": args.mode,
            "run_id": args.run_id,
            "gpu": args.gpu or "CPU",
            "partition": args.partition,
            "output_dir": str(scratch_root),
            "sample_colab_cmd": build_colab_wsl_command(
                ["sessions"],
                config_path=make_isolated_config_path(client, args.run_id),
                use_wsl=client.use_wsl,
                wsl_distro=args.wsl_distro,
                colab_home=args.colab_home,
                colab_bin=args.colab_bin,
            ),
        }
        if args.mode == "launch-check":
            plan_payload["launch_check_plan"] = mrf.build_launch_check_plan(
                run_id=args.run_id,
                seed=args.seed,
                partition=args.partition,
                asset_manifest=f"{REMOTE_ASSET_ROOT}/asset_manifest_v5.json",
                output_base=REMOTE_FACTORY_ROOT,
                cpu_proxy=args.cpu_proxy,
                allow_procedural_fallback=args.allow_procedural_fallback,
            )
        elif args.mode == "render-shards":
            plan_payload["shards"] = mrf.plan_family_shards(
                num_families=args.num_families,
                num_workers=args.num_workers,
                run_id=args.run_id,
                seed=args.seed,
                start_family_index=args.start_family_index,
                max_families_per_shard=args.max_families_per_shard if args.max_families_per_shard > 0 else None,
                cpu_proxy=args.cpu_proxy,
                output_base=REMOTE_FACTORY_ROOT,
                partition=args.partition,
                asset_manifest=f"{REMOTE_ASSET_ROOT}/asset_manifest_v5.json",
                bundle_mode=args.bundle_mode,
                output_mode=args.output_mode.strip() or None,
                allow_procedural_fallback=args.allow_procedural_fallback,
            )
        sys.stdout.write(json.dumps(plan_payload, indent=2) + "\n")
        return 0

    if args.mode == "ingest-assets":
        res = run_ingest_assets_mode(
            args,
            client=client,
            trace_dir=trace_dir,
            local_out_dir=scratch_root,
            scratch_dir=scratch_scripts,
        )
    elif args.mode == "launch-check":
        res = run_launch_check_mode(
            args,
            client=client,
            trace_dir=trace_dir,
            local_out_dir=scratch_root,
            scratch_dir=scratch_scripts,
        )
    else:
        res = run_render_shards_mode(
            args,
            client=client,
            trace_dir=trace_dir,
            local_out_dir=scratch_root,
            scratch_dir=scratch_scripts,
        )

    sys.stdout.write(json.dumps(res, indent=2) + "\n")
    if args.mode == "launch-check" and not bool(res.get("launch_check_summary", {}).get("passed", False)):
        return 1
    if args.mode == "render-shards" and not bool(res.get("passed", True)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
