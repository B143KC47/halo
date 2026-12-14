#!/usr/bin/env python3
"""Standalone multi-stage streaming bf16 release exporter for Gemma-TRACE v5.

Materializes a single self-contained, symlink-free bf16 checkpoint from pinned
560-soft-token base `W_0` plus an ordered chain of LoRA adapters and WiSE-FT lambdas:

    --stage <adapter_dir>:<lambda>:<anchor>

where:
  - `adapter_dir`: directory containing `adapter_config.json` & `adapter_model.safetensors`
  - `lambda`: float in (0.0, 1.0]
  - `anchor`: `prev` (interpolate against the preceding stage output `W_{i-1}`) or
              `base` (interpolate against original pinned base `W_0`, matching compounded
              warm-start WiSE-FT: `W = W_0 + lam * (W_merged - W_0)`)

Guarantees:
  1. Streaming shard-by-shard merge via `scripts/after_training/merge_peft_adapters.py --streaming`
     and `gemma_trace.train.wise_ft_merge.wise_ft_interpolate` (never loads full 26B in RAM).
  2. Fails closed if any adapter touches frozen vision/projector weights.
  3. Always copies & verifies `processor_config.json` (`max_soft_tokens == image_seq_length == 560`).
  4. Asserts ZERO symlinks in `output_dir` (safe for direct HuggingFace Hub upload).
  5. Verifies bit-exact frozen vision manifest SHA-256 against `base_dir` (`W_0`).
  6. Deletes every intermediate stage directory immediately to bound peak disk usage.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from safetensors import safe_open

from gemma_trace.scripts.sanitize_trajectories import scan_text_for_secrets
from gemma_trace.train.smoke_32_multimodal import validate_trainable_parameter_names
from gemma_trace.train.wise_ft_merge import (
    _atomic_write_text_0644,
    _reject_overlapping_paths,
    hash_frozen_vision_tensors,
    wise_ft_interpolate,
)

DEFAULT_EXPECTED_SOFT_TOKENS = 560
VALID_ANCHORS: frozenset[str] = frozenset({"prev", "base"})


# These are the public upstream revisions used by the three competition tracks.
# A local or unrecognized source has no public provenance to put in the release.
PUBLIC_BASE_REVISIONS = {
    "google/gemma-4-26B-A4B-it": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
    "Qwen/Qwen3.5-9B": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
    "mistralai/Ministral-3-14B-Instruct-2512-BF16": "e4cc03482199411cf0051723b3303e2c6a93c8b6",
}
# Upstream cards can contain attributed contacts and paths in their published examples.
# Recognize the exact audited Git blobs, never a mutable URL or a caller-supplied filename.
PUBLIC_README_BLOBS = {
    "google/gemma-4-26B-A4B-it": "742346e1fe57997c831b9065f4c54a9416021526",
    "Qwen/Qwen3.5-9B": "0f3972cb2c995a86bde9ac92440da530fe2b2c68",
    "mistralai/Ministral-3-14B-Instruct-2512-BF16": "0e649b036aa85470c040f430cd0c615c56b11e1a",
}
# The pinned Qwen card and the same card after Halo 1.3.0 adds its Hub tag.
# Replace only the audited filesystem example. The result must pass the ordinary checks.
QWEN_EXAMPLE_CARD_SHA256 = frozenset({
    "c5f5a8c2dddab69cfbf05279235aa5fddb137939a06539c4c7637aa900fef6d0",
    "c9be60ff5a2e2ec3d9c2701abac69b9041c2f21fd420b8fd3d130da8c58c57bc",
})
PRIVATE_CONFIG_KEYS = {
    "token", "authtoken", "accesstoken", "apitoken", "hftoken", "apikey", "clientsecret", "secret", "secretkey",
    "password", "passwd", "privatekey", "workdir", "cachedir", "localpath", "gitremote", "privateorigin",
    "assessmentnotes", "gradingnotes", "gradernotes", "sealedgrades",
}
PRIVATE_REFERENCE = re.compile(
    r"(?:\b[a-z]:[\\/]|\bfile://|(?<![\w/])/(?:home|Users|content|workspace|mnt|tmp|root|scratch|kaggle|vol)/"
    r"|(?:https?://|git@)(?:github\.com|huggingface\.co)[/:](?:datasets/|spaces/)?[\w.-]+/[\w.-]*private"
    r"|(?:hf://(?:datasets/|spaces/|models/)?|(?<![\w/]))[\w.-]+/[\w.-]+[-_]private(?:\b|_)"
    r"|\bssh://[^/\s]+/|\b[\w.-]+@[\w.-]+:[\w./-]+)", re.IGNORECASE
)
TOKEN_VOCABULARY = {"added_tokens_decoder", "added_tokens", "additional_special_tokens", "extra_special_tokens"}

LOCAL_BASE = "${BASE_MODEL_DIR}"
PREVIOUS_STAGE = "${PREVIOUS_STAGE_DIR}"
MODEL_FILES = {
    ".gitattributes", "LICENSE", "LICENSE.txt", "README.md", "SYSTEM_PROMPT.txt", "added_tokens.json",
    "chat_template.jinja", "config.json", "generation_config.json", "merges.txt", "model.safetensors.index.json",
    "original_adapter_config/adapter_config.json", "params.json", "preprocessor_config.json", "processor_config.json",
    "special_tokens_map.json", "tekken.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json",
    "trace_processor_manifest.json", "video_preprocessor_config.json", "vocab.json", "wise_ft_manifest.json",
    "export_manifest.json",
}
MODEL_SHARD = re.compile(r"model(?:(?:\.safetensors)?-\d{5}-of-\d{5})?\.safetensors\Z")


@dataclass(frozen=True)
class ExportStageSpec:
    """One adapter merge + optional WiSE-FT interpolation stage."""

    adapter_dir: Path
    lam: float
    anchor: str = "prev"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_stage_spec(raw: str) -> ExportStageSpec:
    """Parse `<adapter_dir>:<lambda>:<anchor>` using `rsplit(':', 2)` (safe for Windows drive letters)."""
    text = str(raw or "").strip()
    parts = text.rsplit(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid --stage {raw!r}; expected '<adapter_dir>:<lambda>:<prev|base>'")
    raw_dir, raw_lam, raw_anchor = parts[0].strip(), parts[1].strip(), parts[2].strip().lower()
    if not raw_dir:
        raise ValueError(f"Empty adapter_dir in --stage {raw!r}")
    try:
        lam = float(raw_lam)
    except ValueError as exc:
        raise ValueError(f"Invalid lambda {raw_lam!r} in --stage {raw!r}") from exc
    if not math.isfinite(lam) or not (0.0 < lam <= 1.0):
        raise ValueError(f"Stage lambda must be in (0, 1], got {lam!r} in --stage {raw!r}")
    if raw_anchor not in VALID_ANCHORS:
        raise ValueError(f"Stage anchor must be one of {sorted(VALID_ANCHORS)}, got {raw_anchor!r} in --stage {raw!r}")
    return ExportStageSpec(adapter_dir=Path(raw_dir), lam=lam, anchor=raw_anchor)


def _restore_and_verify_processor(
    base_dir: Path,
    target_dir: Path,
    *,
    expected_soft_tokens: int | None,
    require_processor_config: bool,
) -> tuple[str | None, int | None]:
    """Copy missing aux config/tokenizer files from `base_dir`, always restore processor configs, and verify."""
    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or entry.name == "wise_ft_manifest.json":
            continue
        if entry.name.endswith(".safetensors") or entry.name == "model.safetensors.index.json":
            continue
        dst = target_dir / entry.name
        if entry.is_file() and (
            entry.name in ("processor_config.json", "preprocessor_config.json") or not dst.exists()
        ):
            shutil.copy2(entry, dst)
        elif entry.is_dir() and not dst.exists():
            shutil.copytree(entry, dst)
    eff_soft = int(expected_soft_tokens) if (expected_soft_tokens is not None and int(expected_soft_tokens) > 0) else None
    out_proc = target_dir / "processor_config.json"
    if not out_proc.exists():
        if require_processor_config and eff_soft is not None:
            raise FileNotFoundError(f"Required processor_config.json missing from {base_dir} and {target_dir}")
        out_pre = target_dir / "preprocessor_config.json"
        return (_sha256_file(out_pre) if out_pre.exists() else None), None
    cfg = json.loads(out_proc.read_text(encoding="utf-8"))
    proc_tokens = cfg.get("image_processor", {}).get("max_soft_tokens")
    top_seq_len = cfg.get("image_seq_length")
    if eff_soft is not None and (proc_tokens != eff_soft or top_seq_len != eff_soft):
        raise AssertionError(
            f"processor_config.json mismatch in {out_proc}: max_soft_tokens={proc_tokens}, "
            f"image_seq_length={top_seq_len}, expected {eff_soft}"
        )
    return _sha256_file(out_proc), int(proc_tokens) if proc_tokens is not None else None


def _assert_zero_symlinks(root_dir: Path) -> int:
    """Fail closed if any symlink exists anywhere under `root_dir`; return regular file count."""
    file_count = 0
    for cur_root, dirs, files in os.walk(str(root_dir), followlinks=False):
        cur = Path(cur_root)
        for name in (*dirs, *files):
            p = cur / name
            if p.is_symlink():
                raise ValueError(f"Refusing symlink in standalone release export directory: {p}")
            if p.is_file():
                file_count += 1
    return file_count


def _public_base(base_dir: Path, model_id: str | None) -> str:
    receipt = base_dir / "trace_processor_manifest.json"
    if model_id is None and receipt.is_file():
        model_id = json.loads(receipt.read_text(encoding="utf-8")).get("source_model_id")
    return model_id if isinstance(model_id, str) and model_id in PUBLIC_BASE_REVISIONS else LOCAL_BASE


def _check_public_text(value: str, *, upstream_card: bool = False, license_text: bool = False) -> None:
    findings = scan_text_for_secrets(value, raise_on_finding=False)
    allowed = {"email_address"} if upstream_card or license_text else set()
    if upstream_card:
        allowed.add("local_home_path")
    if any(finding["rule"] not in allowed for finding in findings) or (
        not upstream_card and PRIVATE_REFERENCE.search(value)
    ):
        raise ValueError("Private metadata in standalone model files")


def _public_config_values(data: dict | list, public_base: str, *, skip: set[str]) -> bool:
    """Normalize private model IDs and reject private diagnostic fields or embedded disclosures."""
    changed = False
    items = data.items() if isinstance(data, dict) else enumerate(data)
    for key, value in items:
        if key in skip:
            continue
        if isinstance(key, str):
            _check_public_text(key)
        if re.sub(r"[^a-z0-9]", "", str(key).lower()) in PRIVATE_CONFIG_KEYS and value:
            raise ValueError("Private metadata in standalone model files")
        if isinstance(value, (dict, list)):
            changed |= _public_config_values(value, public_base, skip=skip)
        elif isinstance(value, str) and value:
            if key in {"_name_or_path", "name_or_path", "base_model_name_or_path"} and value != public_base:
                data[key] = public_base
                changed = True
            else:
                _check_public_text(value)
    return changed


def _prepare_public_files(root: Path, public_base: str, adapter_base: str, wise_anchor: str | None) -> None:
    # Halo also emits this resume/training diagnostic in the internal adapter.
    # Only discard the scratch copy. Its original is still available to the trainer.
    (root / "training_provenance.json").unlink(missing_ok=True)
    receipts = {"trace_processor_manifest.json", "wise_ft_manifest.json"}
    processor = next((root / f for f in ("processor_config.json", "preprocessor_config.json") if (root / f).is_file()), None)
    for path in sorted(root.rglob("*"), key=lambda item: item.name in receipts):
        name = path.relative_to(root).as_posix()
        if path.is_dir():
            if name != "original_adapter_config":
                raise ValueError("Unexpected directory outside standalone model files")
            continue
        if name not in MODEL_FILES and not MODEL_SHARD.fullmatch(name):
            raise ValueError("Unexpected artifact outside standalone model files")
        if name == "trace_processor_manifest.json":
            raw = json.loads(path.read_text(encoding="utf-8"))
            data = {
                key: raw[key] for key in (
                    "max_soft_tokens", "symlinked_entries", "copied_entries", "image_token_id",
                    "expanded_image_tokens", "total_prompt_tokens",
                ) if isinstance(raw.get(key), int)
            }
            if processor is not None and "processor_config_sha256" in raw:
                data["processor_config_sha256"] = _sha256_file(processor)
            verified_rev = PUBLIC_BASE_REVISIONS.get(public_base) if raw.get("source_model_id") == public_base else None
            for key in ("pinned_revision", "resolved_snapshot_commit"):
                data[key] = verified_rev if raw.get(key) == verified_rev else None
            data.update(source_model_id=public_base, cached_snapshot_dir=public_base, output_dir=".")
        elif name == "wise_ft_manifest.json":
            if wise_anchor is None:
                path.unlink()
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
            numeric_fields = (
                "lambda", "sharded", "total_tensors", "changed_tensor_count", "unchanged_tensor_count",
                "frozen_vision_tensor_count", "full_delta_l2_norm", "scaled_delta_l2_norm", "observed_delta_norm_ratio",
                "vision_frozen_verified", "max_soft_tokens",
            )
            data = {key: raw[key] for key in numeric_fields if key in raw and (
                raw[key] is None or isinstance(raw[key], (float, int))
            )}
            if processor is not None and "processor_config_sha256" in raw:
                data["processor_config_sha256"] = _sha256_file(processor)
            for key in ("base_vision_manifest_sha256", "output_vision_manifest_sha256"):
                digest = raw.get(key)
                if isinstance(digest, str) and re.fullmatch("[a-f0-9]{64}", digest):
                    data[key] = digest
            data.update(base_dir=wise_anchor, merged_dir="${MERGED_MODEL_DIR}", output_dir=".")
            data["formula"] = "W_lambda = W_0 + lambda * (W_merged - W_0)"
        elif name in {"vocab.json", "added_tokens.json"}:
            vocab = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(vocab, dict) or not all(isinstance(rank, int) for rank in vocab.values()):
                raise ValueError("Unexpected vocabulary structure in standalone model files")
            continue
        elif name.endswith("config.json") or name in {
            "params.json", "tokenizer.json", "tekken.json", "model.safetensors.index.json", "special_tokens_map.json",
        }:
            data = json.loads(path.read_text(encoding="utf-8"))
            skip = TOKEN_VOCABULARY if name in {"tokenizer_config.json", "special_tokens_map.json"} else set()
            if name in {"tokenizer.json", "tekken.json"}:
                skip = TOKEN_VOCABULARY | {"vocab", "merges", "special_tokens"}
            if name == "model.safetensors.index.json":
                shards = data.get("weight_map")
                if not isinstance(shards, dict) or not all(
                    isinstance(shard, str) and MODEL_SHARD.fullmatch(shard) for shard in shards.values()
                ):
                    raise ValueError("Unexpected shard location in standalone model files")
                skip = {"weight_map"}
            source = adapter_base if name == "original_adapter_config/adapter_config.json" else public_base
            changed = _public_config_values(data, source, skip=skip)
            if (
                name == "original_adapter_config/adapter_config.json" and data.get("revision") is not None
                and data["revision"] != PUBLIC_BASE_REVISIONS.get(source)
            ):
                data["revision"] = None
                changed = True
            if not changed:
                continue
        elif name in {"README.md", "LICENSE", "LICENSE.txt", "SYSTEM_PROMPT.txt", "chat_template.jinja", ".gitattributes"}:
            content = path.read_bytes()
            upstream_card = False
            if name == "README.md":
                git_text = content.replace(b"\r\n", b"\n")
                if public_base == "Qwen/Qwen3.5-9B" and hashlib.sha256(git_text).hexdigest() in QWEN_EXAMPLE_CARD_SHA256:
                    safe, count = re.subn(
                        r'("@modelcontextprotocol/server-filesystem", ")[^"\r\n]+(")',
                        r'\g<1>./shared\2',
                        git_text.decode("utf-8"),
                    )
                    if count != 1:
                        raise ValueError("Unexpected filesystem example in pinned card")
                    _check_public_text(safe)
                    _atomic_write_text_0644(path, safe)
                    continue
                git_blob = hashlib.sha1(b"blob " + str(len(git_text)).encode() + b"\0" + git_text, usedforsecurity=False)
                upstream_card = git_blob.hexdigest() == PUBLIC_README_BLOBS.get(public_base)
            _check_public_text(content.decode("utf-8"), upstream_card=upstream_card, license_text=name.startswith("LICENSE"))
            continue
        else:
            continue
        _atomic_write_text_0644(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _install_release(candidate: Path, output_dir: Path) -> None:
    """Finish any cross-filesystem copy before replacing the current release."""
    swap = Path(tempfile.mkdtemp(prefix="_release_swap_", dir=output_dir.parent))
    ready, previous = swap / "ready", swap / "previous"
    try:
        shutil.move(str(candidate), str(ready))
        if output_dir.exists():
            output_dir.rename(previous)
        try:
            ready.rename(output_dir)
        except OSError:
            if previous.exists():
                previous.rename(output_dir)
            raise
        if previous.is_dir():
            shutil.rmtree(previous, ignore_errors=True)
    finally:
        # If a concurrent filesystem change also prevents rollback, retain the original.
        if not previous.exists():
            shutil.rmtree(swap, ignore_errors=True)


def _stage_adapter_wrapper(adapter_dir: Path, base_dir: Path, *, work_dir: Path, stage_idx: int) -> Path:
    """Create temp adapter wrapper pinning `base_model_name_or_path` to `base_dir.resolve()`."""
    acfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not acfg_path.is_file():
        raise FileNotFoundError(f"Stage {stage_idx} missing adapter_config.json: {adapter_dir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Stage {stage_idx} missing adapter_model.safetensors: {adapter_dir}")
    acfg = json.loads(acfg_path.read_text(encoding="utf-8"))
    if not isinstance(acfg, dict):
        raise ValueError(f"Malformed adapter_config.json in {adapter_dir}")
    wrapper = Path(tempfile.mkdtemp(prefix=f"_export_wrap_s{stage_idx}_", dir=str(work_dir)))
    try:
        patched = {**acfg, "base_model_name_or_path": base_dir.resolve().as_posix()}
        (wrapper / "adapter_config.json").write_text(
            json.dumps(patched, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        for item in sorted(adapter_dir.iterdir()):
            if item.name == "adapter_config.json" or not item.is_file():
                continue
            dst = wrapper / item.name
            try:
                os.link(item.resolve(), dst)
            except OSError:
                shutil.copy2(item.resolve(), dst)
    except BaseException:
        shutil.rmtree(wrapper, ignore_errors=True)
        raise
    return wrapper


def _default_streaming_merge(adapter_wrapper: Path, output_dir: Path, *, repo_root: Path) -> None:
    merge_script = repo_root / "scripts" / "after_training" / "merge_peft_adapters.py"
    if not merge_script.is_file():
        raise FileNotFoundError(f"Halo merge script not found: {merge_script}")
    cmd = [
        sys.executable,
        str(merge_script),
        "--adapter_dir",
        str(adapter_wrapper),
        "--output_dir",
        str(output_dir),
        "--streaming",
    ]
    env = dict(os.environ)
    root_str = str(repo_root.resolve())
    cur_pp = env.get("PYTHONPATH", "")
    pp_parts = [p for p in cur_pp.split(os.pathsep) if p] if cur_pp else []
    if root_str not in pp_parts:
        env["PYTHONPATH"] = os.pathsep.join([root_str, *pp_parts])
    res = subprocess.run(cmd, cwd=str(repo_root), env=env, text=True, capture_output=True)
    if res.returncode != 0:
        tail = ((res.stdout or "") + "\n" + (res.stderr or "")).strip()[-1200:]
        raise RuntimeError(f"Streaming PEFT merge failed (rc={res.returncode}): {tail}")


def export_merged_model(
    *,
    base_dir: Path,
    stages: Sequence[ExportStageSpec],
    base_model_id: str | None = None,
    output_dir: Path,
    expected_soft_tokens: int | None = DEFAULT_EXPECTED_SOFT_TOKENS,
    require_processor_config: bool = True,
    work_dir: Path | None = None,
    repo_root: Path | None = None,
    merge_fn: Callable[[Path, Path], None] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Chain streaming PEFT merges + exact WiSE-FT interpolation into a standalone symlink-free directory."""
    if not stages:
        raise ValueError("At least one --stage must be provided")
    base_dir = base_dir.resolve()
    output_dir = output_dir.resolve()
    if not base_dir.is_dir():
        raise FileNotFoundError(f"Base model directory not found: {base_dir}")
    _reject_overlapping_paths(base_dir, output_dir, "base")

    public_base = _public_base(base_dir, base_model_id)
    resolved_repo_root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    stage_records: list[dict[str, Any]] = []
    for idx, st in enumerate(stages, 1):
        adir = st.adapter_dir.resolve()
        _reject_overlapping_paths(adir, output_dir, f"stage_{idx}_adapter")
        acfg_p = adir / "adapter_config.json"
        w_p = adir / "adapter_model.safetensors"
        if not acfg_p.is_file() or not w_p.is_file():
            raise FileNotFoundError(f"Stage {idx} adapter missing config or weights: {adir}")
        with safe_open(str(w_p), framework="pt", device="cpu") as sf:
            lm_guard = validate_trainable_parameter_names(list(sf.keys()))
        stage_records.append(
            {
                "stage_index": idx,
                "adapter_dir": "${ADAPTER_DIR}",
                "adapter_sha256": None,
                "lambda": float(st.lam),
                "anchor": st.anchor,
                "lm_only_guard": lm_guard,
            }
        )

    if dry_run:
        return {
            "schema_version": "gemma-trace-standalone-bf16-export-v1",
            "dry_run": True,
            "base_dir": public_base,
            "output_dir": ".",
            "expected_soft_tokens": expected_soft_tokens,
            "stages": stage_records,
        }

    base_vh = hash_frozen_vision_tensors(base_dir)
    runner = (
        merge_fn
        if merge_fn is not None
        else (lambda wrap, dst: _default_streaming_merge(wrap, dst, repo_root=resolved_repo_root))
    )

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    scratch_parent = work_dir.resolve() if work_dir is not None else output_dir.parent
    if scratch_parent.is_relative_to(output_dir):
        raise ValueError("Export scratch must be outside the release directory")
    scratch_parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="_tmp_export_merged_", dir=str(scratch_parent)))

    current_base = base_dir
    try:
        for idx, (st, rec) in enumerate(zip(stages, stage_records, strict=True), 1):
            wrapper = _stage_adapter_wrapper(st.adapter_dir.resolve(), current_base, work_dir=tmp_root, stage_idx=idx)
            merged_full = tmp_root / f"stage_{idx}_merged_full"
            try:
                runner(wrapper, merged_full)
            finally:
                shutil.rmtree(wrapper, ignore_errors=True)

            anchor_dir = base_dir if st.anchor == "base" else current_base
            public_anchor = public_base if anchor_dir == base_dir else PREVIOUS_STAGE
            if math.isclose(st.lam, 1.0, abs_tol=1.0e-9):
                # Enforce processor_config + base aux files even when lambda==1.0 skips WiSE-FT.
                proc_sha, proc_tokens = _restore_and_verify_processor(
                    base_dir,
                    merged_full,
                    expected_soft_tokens=expected_soft_tokens,
                    require_processor_config=require_processor_config,
                )
                stage_out = merged_full
                rec["wise_ft_applied"] = False
                rec["processor_config_sha256"] = proc_sha
                rec["processor_max_soft_tokens"] = proc_tokens
            else:
                stage_out = tmp_root / f"stage_{idx}_wise"
                wise_rep = wise_ft_interpolate(
                    anchor_dir,
                    merged_full,
                    stage_out,
                    st.lam,
                    expected_soft_tokens=expected_soft_tokens,
                    require_processor_config=require_processor_config,
                    verify_vision_hash=True,
                )
                shutil.rmtree(merged_full, ignore_errors=True)
                rec["wise_ft_applied"] = True
                rec["wise_ft_anchor_dir"] = public_anchor
                rec["wise_ft_effective_ratio"] = wise_rep.get("observed_delta_norm_ratio")
                rec["processor_config_sha256"] = wise_rep.get("processor_config_sha256")
                rec["processor_max_soft_tokens"] = wise_rep.get("max_soft_tokens")

            if current_base != base_dir:
                shutil.rmtree(current_base, ignore_errors=True)
            current_base = stage_out

        # Final fail-closed release checks: processor_config 560, zero symlinks, exact vision hash vs W_0.
        final_proc_sha, final_proc_tokens = _restore_and_verify_processor(
            base_dir,
            current_base,
            expected_soft_tokens=expected_soft_tokens,
            require_processor_config=require_processor_config,
        )
        _assert_zero_symlinks(current_base)
        adapter_base = public_base if len(stages) == 1 else PREVIOUS_STAGE
        wise_anchor = public_anchor if stage_records[-1]["wise_ft_applied"] else None
        _prepare_public_files(current_base, public_base, adapter_base, wise_anchor)
        for config_name in ("processor_config.json", "preprocessor_config.json"):
            processor_file = current_base / config_name
            if final_proc_sha and processor_file.is_file():
                final_proc_sha = _sha256_file(processor_file)
                break
        # A stage digest for an internal, pre-redaction processor is not a public verification target.
        for record in stage_records:
            if record.get("processor_config_sha256") != final_proc_sha:
                record["processor_config_sha256"] = None
        regular_files = _assert_zero_symlinks(current_base)
        out_vh = hash_frozen_vision_tensors(current_base)
        if out_vh["manifest_sha256"] != base_vh["manifest_sha256"]:
            raise AssertionError(
                f"Frozen vision manifest drifted after multi-stage export: "
                f"base={base_vh['manifest_sha256']} != output={out_vh['manifest_sha256']}"
            )

        manifest = {
            "schema_version": "gemma-trace-standalone-bf16-export-v1",
            "dry_run": False,
            "base_dir": public_base,
            "output_dir": ".",
            "expected_soft_tokens": expected_soft_tokens,
            "processor_max_soft_tokens": final_proc_tokens,
            "processor_config_sha256": final_proc_sha,
            "base_vision_manifest_sha256": base_vh["manifest_sha256"],
            "output_vision_manifest_sha256": out_vh["manifest_sha256"],
            "vision_frozen_verified": True,
            "symlink_count": 0,
            "regular_file_count": regular_files,
            "stages": stage_records,
        }
        _atomic_write_text_0644(
            current_base / "export_manifest.json",
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        )
        _install_release(current_base, output_dir)
        return manifest
    finally:
        with contextlib.suppress(OSError):
            shutil.rmtree(tmp_root, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Materialize a standalone symlink-free bf16 Gemma-TRACE release model from chained LoRA stages."
    )
    parser.add_argument("--base-dir", required=True, help="Pinned 560-soft-token base model directory (W_0).")
    parser.add_argument("--base-model-id", help="Public upstream model ID for release metadata.")
    parser.add_argument("--output-dir", required=True, help="Destination directory for standalone bf16 release.")
    parser.add_argument(
        "--stage",
        action="append",
        required=True,
        help="Repeatable stage '<adapter_dir>:<lambda>:<prev|base>' applied in order.",
    )
    parser.add_argument("--expected-soft-tokens", type=int, default=DEFAULT_EXPECTED_SOFT_TOKENS)
    parser.add_argument("--allow-missing-processor-config", action="store_true")
    parser.add_argument("--work-dir", default="", help="Optional parent scratch dir for intermediate stages.")
    parser.add_argument("--output-json", default="", help="Optional path to copy export_manifest.json.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    stages = [parse_stage_spec(raw) for raw in args.stage]
    eff_soft = int(args.expected_soft_tokens) if int(args.expected_soft_tokens) > 0 else None
    require_proc = (not bool(args.allow_missing_processor_config)) and (eff_soft is not None)
    manifest = export_merged_model(
        base_dir=Path(args.base_dir),
        base_model_id=args.base_model_id,
        stages=stages,
        output_dir=Path(args.output_dir),
        expected_soft_tokens=eff_soft,
        require_processor_config=require_proc,
        work_dir=Path(args.work_dir) if args.work_dir else None,
        dry_run=bool(args.dry_run),
    )
    if args.output_json:
        out_j = Path(args.output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
