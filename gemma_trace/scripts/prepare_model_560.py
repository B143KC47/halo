#!/usr/bin/env python3
"""Create a local snapshot of google/gemma-4-26B-A4B-it with max_soft_tokens baked to 560.

Halo 1.3.0 strictly rejects undeclared YAML keys, and Gemma4ImageProcessor sizes vision tokens
via processor_config.json (max_soft_tokens + image_seq_length) rather than min_pixels/max_pixels.
This script pins the exact verified Hub revision, symlinks weight shards from the HF cache into a
clean target directory (0 extra disk), patches processor_config.json, and verifies that the loaded
AutoProcessor expands a 560-token probe image to exactly 560 <|image|> tokens.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoProcessor

TARGET_SOFT_TOKENS = 560
SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)
EXACT_PROBE_SIZE_BY_TOKENS: dict[int, tuple[int, int]] = {
    70: (480, 336),
    140: (672, 480),
    280: (960, 672),
    560: (1344, 960),
    1120: (1920, 1344),
}
DEFAULT_MODEL_ID = "google/gemma-4-26B-A4B-it"
DEFAULT_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reject_overlapping_paths(src_dir: Path, dst_dir: Path) -> None:
    src_res = src_dir.resolve()
    dst_res = dst_dir.resolve()
    if src_res == dst_res or src_res in dst_res.parents or dst_res in src_res.parents:
        raise ValueError(
            f"Refusing overlapping snapshot source and destination: src={src_res}, dst={dst_res}. "
            "Pass a dedicated output directory outside the Hugging Face cache snapshot."
        )


def patch_processor_config(src_path: Path, dst_path: Path, max_soft_tokens: int) -> str:
    if int(max_soft_tokens) not in SUPPORTED_SOFT_TOKENS:
        raise ValueError(f"max_soft_tokens must be one of {SUPPORTED_SOFT_TOKENS}, got {max_soft_tokens}")
    cfg = json.loads(src_path.read_text(encoding="utf-8"))
    if "image_processor" not in cfg or not isinstance(cfg["image_processor"], dict):
        raise ValueError(f"{src_path} missing image_processor block")
    cfg["image_processor"]["max_soft_tokens"] = int(max_soft_tokens)
    cfg["image_processor"]["image_seq_length"] = int(max_soft_tokens)
    cfg["image_seq_length"] = int(max_soft_tokens)
    rendered = json.dumps(cfg, indent=2, sort_keys=True) + "\n"
    dst_path.write_text(rendered, encoding="utf-8")
    return sha256_file(dst_path)


def verify_vision_token_count(model_dir: Path, expected_tokens: int) -> dict[str, int]:
    if int(expected_tokens) not in EXACT_PROBE_SIZE_BY_TOKENS:
        raise ValueError(f"expected_tokens must be one of {SUPPORTED_SOFT_TOKENS}, got {expected_tokens}")
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=False)
    probe_w, probe_h = EXACT_PROBE_SIZE_BY_TOKENS[int(expected_tokens)]
    img = Image.new("RGB", (probe_w, probe_h), (120, 140, 160))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Which object is closer?"},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    encoded = processor(text=[text], images=[[img]], return_tensors="pt", add_special_tokens=False)
    tokenizer = processor.tokenizer
    image_token_id = tokenizer.convert_tokens_to_ids(getattr(tokenizer, "image_token", "<|image|>"))
    actual = int((encoded["input_ids"][0] == image_token_id).sum().item())
    if actual != expected_tokens:
        raise AssertionError(
            f"Expected {expected_tokens} expanded <|image|> tokens after patching processor_config.json, got {actual}"
        )
    return {
        "image_token_id": int(image_token_id),
        "expanded_image_tokens": actual,
        "total_prompt_tokens": int(encoded["input_ids"].shape[-1]),
    }


def build_snapshot(
    model_id: str,
    output_dir: Path,
    max_soft_tokens: int = TARGET_SOFT_TOKENS,
    revision: str = DEFAULT_REVISION,
    processor_only: bool = False,
) -> dict[str, object]:
    if int(max_soft_tokens) not in SUPPORTED_SOFT_TOKENS:
        raise ValueError(f"max_soft_tokens must be one of {SUPPORTED_SOFT_TOKENS}, got {max_soft_tokens}")
    allow_patterns = ["*.json", "*.jinja", "*.txt", "*.model"] if processor_only else None
    cached_dir = Path(
        snapshot_download(
            repo_id=model_id,
            revision=revision,
            allow_patterns=allow_patterns,
        )
    )
    _reject_overlapping_paths(cached_dir, output_dir)

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    symlinked = 0
    copied = 0
    for entry in sorted(cached_dir.iterdir(), key=lambda p: p.name):
        if entry.name.startswith(".") or entry.name == "processor_config.json":
            continue
        dst = output_dir / entry.name
        if entry.is_file():
            try:
                os.symlink(entry.resolve(), dst)
                symlinked += 1
            except OSError:
                shutil.copy2(entry, dst)
                copied += 1
        elif entry.is_dir():
            try:
                os.symlink(entry.resolve(), dst, target_is_directory=True)
                symlinked += 1
            except OSError:
                shutil.copytree(entry, dst)
                copied += 1

    src_proc = cached_dir / "processor_config.json"
    if not src_proc.exists():
        raise FileNotFoundError(f"Expected processor_config.json in {cached_dir}")
    dst_proc = output_dir / "processor_config.json"
    proc_sha = patch_processor_config(src_proc, dst_proc, max_soft_tokens)

    stats = verify_vision_token_count(output_dir, max_soft_tokens)
    manifest = {
        "source_model_id": model_id,
        "pinned_revision": revision,
        "resolved_snapshot_commit": cached_dir.name,
        "cached_snapshot_dir": str(cached_dir),
        "output_dir": str(output_dir),
        "max_soft_tokens": int(max_soft_tokens),
        "processor_config_sha256": proc_sha,
        "symlinked_entries": symlinked,
        "copied_entries": copied,
        **stats,
    }
    (output_dir / "trace_processor_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare local Gemma 4 snapshot with 560 soft vision tokens.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-soft-tokens", type=int, default=TARGET_SOFT_TOKENS)
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save manifest JSON.")
    parser.add_argument(
        "--processor-only",
        action="store_true",
        help="Fetch only processor/tokenizer JSONs (skip safetensors weights) for fast local verification.",
    )
    args = parser.parse_args()
    manifest = build_snapshot(
        model_id=args.model_id,
        output_dir=args.output_dir,
        max_soft_tokens=args.max_soft_tokens,
        revision=args.revision,
        processor_only=args.processor_only,
    )
    rendered = json.dumps(manifest, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
