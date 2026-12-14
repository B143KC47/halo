#!/usr/bin/env python3
"""Exact shard-by-shard streaming WiSE-FT weight-space interpolation for Gemma-TRACE v4.5-Lean.

Computes exact linear weight interpolation directly between base checkpoint W_0 and merged checkpoint W_merged:
    W_lambda = W_0 + lambda * (W_merged - W_0)
for lambda in {0.6, 0.8, 1.0} (NEVER double-scaling LoRA A and B by lambda^2!).

Guarantees:
  1. Low-RAM shard-by-shard streaming (never instantiates the full 26B model in memory).
  2. Unchanged tensors and frozen vision_tower/embed_vision/multi_modal_projector tensors are copied
     bit-for-bit untouched (zero float rounding noise), with fail-closed drift detection.
  3. Preserves and verifies 560-token processor_config.json across every interpolated checkpoint.
  4. Writes wise_ft_manifest.json proving linear delta scaling ratio ~= lambda and exact vision SHA-256 parity.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

DEFAULT_LAMBDAS: tuple[float, ...] = (0.6, 0.8, 1.0)
FROZEN_VISION_SUBSTRINGS: tuple[str, ...] = (
    "vision_tower",
    "embed_vision",
    "multi_modal_projector",
    "model.visual.",
    "visual.blocks",
    "visual.merger",
    "visual.patch_embed",
    "visual.pos_embed",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reject_overlapping_paths(src_dir: Path, dst_dir: Path, label: str) -> None:
    src_res = src_dir.resolve()
    dst_res = dst_dir.resolve()
    if src_res == dst_res or src_res in dst_res.parents or dst_res in src_res.parents:
        raise ValueError(f"Refusing overlapping {label} and output directories: src={src_res}, dst={dst_res}")


def _atomic_write_text_0644(dst: Path, text: str) -> None:
    """Write UTF-8 text atomically via temp file + fsync + 0o644 chmod (POSIX) + os.replace."""
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())
        if os.name != "nt":
            os.chmod(str(tmp_path), 0o644)
        os.replace(str(tmp_path), str(dst))
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _load_weight_map(model_dir: Path) -> tuple[dict[str, str], bool]:
    """Return ({tensor_key: shard_filename}, is_sharded) for a safetensors checkpoint directory."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Malformed or empty weight_map in {index_path}")
        return {str(k): str(v) for k, v in weight_map.items()}, True

    single = model_dir / "model.safetensors"
    if not single.exists():
        raise FileNotFoundError(f"No model.safetensors or model.safetensors.index.json in {model_dir}")
    with safe_open(str(single), framework="pt", device="cpu") as f:
        return dict.fromkeys(list(f.keys()), "model.safetensors"), False


def _is_frozen_vision_key(key: str) -> bool:
    return any(tok in key for tok in FROZEN_VISION_SUBSTRINGS)


def hash_frozen_vision_tensors(model_dir: Path) -> dict[str, Any]:
    """Compute a shard-layout-independent manifest of (shape, dtype, sha256) for every vision/projector tensor."""
    weight_map, _ = _load_weight_map(model_dir)
    shard_to_keys: dict[str, list[str]] = {}
    for k, shard in weight_map.items():
        if _is_frozen_vision_key(k):
            shard_to_keys.setdefault(shard, []).append(k)

    tensor_entries: dict[str, dict[str, Any]] = {}
    for shard in sorted(shard_to_keys):
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for k in sorted(shard_to_keys[shard]):
                t = f.get_tensor(k)
                raw_bytes = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                tensor_entries[k] = {
                    "shape": list(t.shape),
                    "dtype": str(t.dtype),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                }
    if not tensor_entries:
        raise AssertionError(
            f"No vision_tower/embed_vision/multi_modal_projector/visual tensors found in {model_dir}"
        )

    canonical = json.dumps(tensor_entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "model_dir": str(model_dir),
        "vision_tensor_count": len(tensor_entries),
        "manifest_sha256": hashlib.sha256(canonical).hexdigest(),
        "tensors": tensor_entries,
    }


def _copy_aux_and_verify_processor(
    base_dir: Path,
    merged_dir: Path,
    output_dir: Path,
    *,
    expected_soft_tokens: int | None,
    require_processor_config: bool,
) -> tuple[str | None, int | None]:
    """Copy auxiliary config/tokenizer files and enforce preserved 560-token processor_config.json."""
    for src_dir in (base_dir, merged_dir):
        for entry in sorted(src_dir.iterdir(), key=lambda p: p.name):
            if entry.name.startswith(".") or entry.name == "wise_ft_manifest.json":
                continue
            if entry.name.endswith(".safetensors") or entry.name == "model.safetensors.index.json":
                continue
            dst = output_dir / entry.name
            if entry.is_file():
                shutil.copy2(entry, dst)
            elif entry.is_dir():
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(entry, dst)

    # Always prefer base_dir's verified processor / preprocessor configs when present.
    for fname in ("processor_config.json", "preprocessor_config.json"):
        src_cfg = base_dir / fname
        if src_cfg.exists():
            shutil.copy2(src_cfg, output_dir / fname)

    eff_soft_tokens = int(expected_soft_tokens) if (expected_soft_tokens is not None and int(expected_soft_tokens) > 0) else None
    out_proc = output_dir / "processor_config.json"
    if not out_proc.exists():
        if require_processor_config and eff_soft_tokens is not None:
            raise FileNotFoundError(f"Required processor_config.json missing from {base_dir} and {merged_dir}")
        out_pre = output_dir / "preprocessor_config.json"
        return (_sha256_file(out_pre) if out_pre.exists() else None), None

    cfg = json.loads(out_proc.read_text(encoding="utf-8"))
    proc_tokens = cfg.get("image_processor", {}).get("max_soft_tokens")
    top_seq_len = cfg.get("image_seq_length")
    if eff_soft_tokens is not None and (
        proc_tokens != eff_soft_tokens or top_seq_len != eff_soft_tokens
    ):
        raise AssertionError(
            f"processor_config.json mismatch in {out_proc}: max_soft_tokens={proc_tokens}, "
            f"image_seq_length={top_seq_len}, expected {eff_soft_tokens}"
        )
    return _sha256_file(out_proc), int(proc_tokens) if proc_tokens is not None else None


def lambda_tag(lam: float) -> str:
    """Format lambda cleanly for directory names (e.g. 0.6 -> '0p6', 1.0 -> '1p0')."""
    formatted = f"{lam:.2f}".rstrip("0")
    if formatted.endswith("."):
        formatted += "0"
    return formatted.replace(".", "p")


def _format_lambda_dir_name(lam: float) -> str:
    return f"wise_ft_lam_{lambda_tag(lam)}"


def wise_ft_interpolate(
    base_dir: Path,
    merged_dir: Path,
    output_dir: Path,
    lam: float,
    *,
    expected_soft_tokens: int | None = 560,
    require_processor_config: bool = True,
    verify_vision_hash: bool = True,
) -> dict[str, Any]:
    """Stream W_lambda = W_0 + lam * (W_merged - W_0) shard-by-shard without loading the full model."""
    if not math.isfinite(lam) or lam < 0.0 or lam > 1.0:
        raise ValueError(f"WiSE-FT lambda must be finite in [0.0, 1.0], got {lam!r}")

    _reject_overlapping_paths(base_dir, output_dir, "base_dir")
    _reject_overlapping_paths(merged_dir, output_dir, "merged_dir")

    base_map, _ = _load_weight_map(base_dir)
    merged_map, merged_sharded = _load_weight_map(merged_dir)

    base_keys = set(base_map)
    merged_keys = set(merged_map)
    if base_keys != merged_keys:
        only_base = sorted(base_keys - merged_keys)[:5]
        only_merged = sorted(merged_keys - base_keys)[:5]
        raise ValueError(
            f"Key set mismatch between base_dir and merged_dir: only_base={only_base}, only_merged={only_merged}"
        )

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Group keys by merged_dir shard order for low-RAM streaming output.
    merged_shard_to_keys: dict[str, list[str]] = {}
    for k, shard in merged_map.items():
        merged_shard_to_keys.setdefault(shard, []).append(k)

    changed_count = 0
    unchanged_count = 0
    frozen_vision_count = 0
    full_delta_l2_sq = 0.0
    scaled_delta_l2_sq = 0.0
    total_size_bytes = 0
    out_weight_map: dict[str, str] = {}

    try:
        for merged_shard in sorted(merged_shard_to_keys):
            shard_keys = sorted(merged_shard_to_keys[merged_shard])
            base_groups: dict[str, list[str]] = {}
            for k in shard_keys:
                base_groups.setdefault(base_map[k], []).append(k)

            out_tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(merged_dir / merged_shard), framework="pt", device="cpu") as f_merged:
                shard_meta = f_merged.metadata() or {}
                for base_shard in sorted(base_groups):
                    with safe_open(str(base_dir / base_shard), framework="pt", device="cpu") as f_base:
                        for k in base_groups[base_shard]:
                            w0 = f_base.get_tensor(k)
                            w1 = f_merged.get_tensor(k)
                            if w0.shape != w1.shape or w0.dtype != w1.dtype:
                                raise AssertionError(
                                    f"Tensor metadata mismatch on {k}: base=({tuple(w0.shape)}, {w0.dtype}) "
                                    f"vs merged=({tuple(w1.shape)}, {w1.dtype})"
                                )
                            is_vision = _is_frozen_vision_key(k)
                            if is_vision:
                                frozen_vision_count += 1
                                if not torch.equal(w0, w1):
                                    raise AssertionError(f"Frozen vision/projector tensor drifted before WiSE-FT: {k}")
                                out_t = w0
                                unchanged_count += 1
                            elif torch.equal(w0, w1):
                                out_t = w0
                                unchanged_count += 1
                            else:
                                changed_count += 1
                                w0_f = w0.float()
                                delta_f = w1.float() - w0_f
                                full_delta_l2_sq += float(delta_f.pow(2).sum().item())
                                if lam == 0.0:
                                    out_t = w0
                                elif lam == 1.0:
                                    out_t = w1
                                else:
                                    # Exact linear scaling: W_lambda = W_0 + lam * (W_merged - W_0).
                                    out_t = (w0_f + float(lam) * delta_f).to(w0.dtype)
                                if not torch.isfinite(out_t).all():
                                    raise AssertionError(f"Non-finite interpolated tensor produced for {k}")
                                scaled_delta_l2_sq += float((out_t.float() - w0_f).pow(2).sum().item())

                            out_tensors[k] = out_t.contiguous()
                            out_weight_map[k] = merged_shard
                            total_size_bytes += out_t.numel() * out_t.element_size()

            final_shard = output_dir / merged_shard
            fd_tmp, tmp_name = tempfile.mkstemp(prefix=f".{merged_shard}.", suffix=".tmp", dir=str(output_dir))
            os.close(fd_tmp)
            tmp_shard = Path(tmp_name)
            expected_shard_keys = set(out_tensors.keys())
            try:
                save_file(out_tensors, str(tmp_shard), metadata=shard_meta or None)
                with tmp_shard.open("r+b") as fh_sync:
                    os.fsync(fh_sync.fileno())
                if os.name != "nt":
                    os.chmod(str(tmp_shard), 0o644)
                os.replace(str(tmp_shard), str(final_shard))
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp_shard.unlink()
                with contextlib.suppress(OSError):
                    final_shard.unlink()
                raise
            del out_tensors
            # Fail-closed post-save header & key-set verification so truncated/zero-header shards never reach eval.
            if not final_shard.is_file() or final_shard.stat().st_size <= 8:
                with contextlib.suppress(OSError):
                    final_shard.unlink()
                raise OSError(f"WiSE-FT shard empty or missing after atomic save: {final_shard}")
            try:
                with safe_open(str(final_shard), framework="pt", device="cpu") as f_chk:
                    written_keys = set(f_chk.keys())
            except BaseException:
                with contextlib.suppress(OSError):
                    final_shard.unlink()
                raise
            if written_keys != expected_shard_keys:
                with contextlib.suppress(OSError):
                    final_shard.unlink()
                raise AssertionError(
                    f"WiSE-FT shard key-set mismatch after save ({final_shard.name}): "
                    f"missing={sorted(expected_shard_keys - written_keys)[:5]}, "
                    f"extra={sorted(written_keys - expected_shard_keys)[:5]}"
                )

        if merged_sharded:
            index_payload = {
                "metadata": {"total_size": total_size_bytes},
                "weight_map": dict(sorted(out_weight_map.items())),
            }
            _atomic_write_text_0644(
                output_dir / "model.safetensors.index.json",
                json.dumps(index_payload, indent=2) + "\n",
            )

        proc_sha, proc_tokens = _copy_aux_and_verify_processor(
            base_dir,
            merged_dir,
            output_dir,
            expected_soft_tokens=expected_soft_tokens,
            require_processor_config=require_processor_config,
        )

        base_vision_sha = None
        output_vision_sha = None
        if verify_vision_hash:
            base_vh = hash_frozen_vision_tensors(base_dir)
            out_vh = hash_frozen_vision_tensors(output_dir)
            base_vision_sha = base_vh["manifest_sha256"]
            output_vision_sha = out_vh["manifest_sha256"]
            if base_vision_sha != output_vision_sha:
                raise AssertionError(
                    f"Frozen vision manifest drifted during WiSE-FT (lam={lam}): "
                    f"base={base_vision_sha} vs out={output_vision_sha}"
                )

        full_norm = full_delta_l2_sq**0.5
        scaled_norm = scaled_delta_l2_sq**0.5
        norm_ratio = round(scaled_norm / full_norm, 6) if full_norm > 0.0 else None

        manifest: dict[str, Any] = {
            "lambda": float(lam),
            "formula": "W_lambda = W_0 + lambda * (W_merged - W_0)",
            "base_dir": str(base_dir),
            "merged_dir": str(merged_dir),
            "output_dir": str(output_dir),
            "sharded": merged_sharded,
            "total_tensors": changed_count + unchanged_count,
            "changed_tensor_count": changed_count,
            "unchanged_tensor_count": unchanged_count,
            "frozen_vision_tensor_count": frozen_vision_count,
            "full_delta_l2_norm": round(full_norm, 6),
            "scaled_delta_l2_norm": round(scaled_norm, 6),
            "observed_delta_norm_ratio": norm_ratio,
            "base_vision_manifest_sha256": base_vision_sha,
            "output_vision_manifest_sha256": output_vision_sha,
            "vision_frozen_verified": bool(verify_vision_hash and base_vision_sha == output_vision_sha),
            "processor_config_sha256": proc_sha,
            "max_soft_tokens": proc_tokens,
        }
        _atomic_write_text_0644(output_dir / "wise_ft_manifest.json", json.dumps(manifest, indent=2) + "\n")
        return manifest
    except BaseException:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise


def build_wise_ft_sweep(
    base_dir: Path,
    merged_dir: Path,
    output_root: Path,
    lambdas: tuple[float, ...] = DEFAULT_LAMBDAS,
    *,
    expected_soft_tokens: int | None = 560,
    require_processor_config: bool = True,
    verify_vision_hash: bool = True,
) -> dict[str, Any]:
    """Build a multi-lambda WiSE-FT checkpoint sweep (default lambda in {0.6, 0.8, 1.0})."""
    if not lambdas:
        raise ValueError("lambdas must be non-empty")
    output_root.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, Any]] = {}
    for lam in lambdas:
        dir_name = _format_lambda_dir_name(float(lam))
        out_dir = output_root / dir_name
        results[str(lam)] = wise_ft_interpolate(
            base_dir=base_dir,
            merged_dir=merged_dir,
            output_dir=out_dir,
            lam=float(lam),
            expected_soft_tokens=expected_soft_tokens,
            require_processor_config=require_processor_config,
            verify_vision_hash=verify_vision_hash,
        )
    return {
        "base_dir": str(base_dir),
        "merged_dir": str(merged_dir),
        "output_root": str(output_root),
        "lambdas": [float(x) for x in lambdas],
        "checkpoints": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Streaming linear WiSE-FT interpolation between base and merged model."
    )
    parser.add_argument("--base-dir", required=True, type=Path)
    parser.add_argument("--merged-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=None, help="Single checkpoint output directory.")
    parser.add_argument("--lambda", dest="lam", type=float, default=None, help="Single lambda in [0, 1].")
    parser.add_argument(
        "--output-root", type=Path, default=None, help="Root dir for multi-lambda sweep (wise_ft_lam_*)."
    )
    parser.add_argument(
        "--lambdas",
        nargs="+",
        type=float,
        default=list(DEFAULT_LAMBDAS),
        help="List of lambda values for sweep mode (default: 0.6 0.8 1.0).",
    )
    parser.add_argument("--expected-soft-tokens", type=int, default=560)
    parser.add_argument("--allow-missing-processor-config", action="store_true")
    parser.add_argument("--skip-vision-hash", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    require_proc = not args.allow_missing_processor_config
    verify_vh = not args.skip_vision_hash
    eff_soft = int(args.expected_soft_tokens) if int(args.expected_soft_tokens) > 0 else None
    if eff_soft is None:
        require_proc = False

    if args.output_dir is not None or args.lam is not None:
        if args.output_dir is None or args.lam is None:
            parser.error("--output-dir and --lambda must be provided together for single-checkpoint mode")
        result: dict[str, Any] = wise_ft_interpolate(
            base_dir=args.base_dir,
            merged_dir=args.merged_dir,
            output_dir=args.output_dir,
            lam=args.lam,
            expected_soft_tokens=eff_soft,
            require_processor_config=require_proc,
            verify_vision_hash=verify_vh,
        )
    elif args.output_root is not None:
        result = build_wise_ft_sweep(
            base_dir=args.base_dir,
            merged_dir=args.merged_dir,
            output_root=args.output_root,
            lambdas=tuple(args.lambdas),
            expected_soft_tokens=eff_soft,
            require_processor_config=require_proc,
            verify_vision_hash=verify_vh,
        )
    else:
        parser.error("Provide either (--output-dir and --lambda) or --output-root")

    rendered = json.dumps(result, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
