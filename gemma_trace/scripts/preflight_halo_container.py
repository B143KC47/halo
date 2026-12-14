#!/usr/bin/env python3
"""Fast (~15s) pinned-image preflight before launching paid GPU training on Modal/HF Jobs.

Validates directly against Halo 1.3.0's real parsers and collators BEFORE loading 26B weights:
  1. Parses pilot_p0_sft_1img.yaml, pilot_p1_sft_mixed.yaml, pilot_p2_smpo_vlm.yaml via Halo's own parsers.
  2. Reloads saved datasets via Halo's dataset loader, runs VLMDataCollator on a P1 mixed [image, text] batch
     and a [1-img, 2-img] batch, asserting exact 560/1120 image token counts and valid completion labels.
  3. Runs tokenize_vlm_preference_row + DataCollatorForVLMSMPO on a 2-image P2 pair, asserting ΔL == 0 on
     rendered chosen/rejected completion token IDs and exact 1120 expanded image tokens.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from datasets import load_from_disk
from PIL import Image
from transformers import AutoConfig, AutoProcessor, GenerationConfig

try:
    from trl import SFTConfig

    from halo.configs.parallelism_arguments import ParallelismArguments
    from halo.configs.parser import HaloArgumentParser
    from halo.configs.preference import SMPOConfig, SMPOScriptArguments
    from halo.configs.script_arguments import ModelArguments
    from halo.configs.sft import SFTScriptArguments
    from halo.data.collators.smpo import DataCollatorForVLMSMPO
    from halo.data.collators.vlm import VLMDataCollator
    from halo.data.pipeline.preferences import tokenize_vlm_preference_row
    from halo.data.pipeline.vlm_rows import prepare_vlm_dataset
    from halo.data.turn_markers import resolve_eos_token_ids
except ImportError:
    SFTConfig = None  # type: ignore[assignment,misc]
    ParallelismArguments = None  # type: ignore[assignment,misc]
    HaloArgumentParser = None  # type: ignore[assignment,misc]
    SMPOConfig = None  # type: ignore[assignment,misc]
    SMPOScriptArguments = None  # type: ignore[assignment,misc]
    ModelArguments = None  # type: ignore[assignment,misc]
    SFTScriptArguments = None  # type: ignore[assignment,misc]
    DataCollatorForVLMSMPO = None  # type: ignore[assignment,misc]
    VLMDataCollator = None  # type: ignore[assignment,misc]
    tokenize_vlm_preference_row = None  # type: ignore[assignment]
    prepare_vlm_dataset = None  # type: ignore[assignment]
    resolve_eos_token_ids = None  # type: ignore[assignment]

PROBE_EXACT_1344X960: tuple[int, int] = (1344, 960)
EXPECTED_SINGLE_SOFT_TOKENS = 560
EXPECTED_DOUBLE_SOFT_TOKENS = 1120


def probe_processor_soft_tokens(
    processor: Any,
    tokenizer: Any,
    *,
    expected_single: int = EXPECTED_SINGLE_SOFT_TOKENS,
    expected_double: int = EXPECTED_DOUBLE_SOFT_TOKENS,
) -> dict[str, int]:
    """Probe exact expanded <|image|> soft tokens on 1-image [1344x960] (560) and 2-image [1344x960, 1344x960] (1120)."""
    image_token_id = tokenizer.convert_tokens_to_ids(getattr(tokenizer, "image_token", "<|image|>"))

    img_a = Image.new("RGB", PROBE_EXACT_1344X960, (120, 140, 160))
    img_b = Image.new("RGB", PROBE_EXACT_1344X960, (160, 140, 120))

    msg_1 = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Probe single."}]}]
    prompt_1 = processor.apply_chat_template(msg_1, tokenize=False, add_generation_prompt=True)
    enc_1 = processor(text=[prompt_1], images=[[img_a]], return_tensors="pt", add_special_tokens=False)
    actual_1 = int((enc_1["input_ids"][0] == image_token_id).sum().item())
    if actual_1 != expected_single:
        raise AssertionError(
            f"1-image [1344x960] processor probe expected exact {expected_single} soft tokens, got {actual_1}"
        )

    msg_2 = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "image"}, {"type": "text", "text": "Probe pair."}],
        }
    ]
    prompt_2 = processor.apply_chat_template(msg_2, tokenize=False, add_generation_prompt=True)
    enc_2 = processor(text=[prompt_2], images=[[img_a, img_b]], return_tensors="pt", add_special_tokens=False)
    actual_2 = int((enc_2["input_ids"][0] == image_token_id).sum().item())
    if actual_2 != expected_double:
        raise AssertionError(
            f"2-image [1344x960, 1344x960] processor probe expected exact {expected_double} soft tokens, got {actual_2}"
        )

    return {
        "probe_single_1344x960_tokens": actual_1,
        "probe_double_1344x960_tokens": actual_2,
    }


def _parse_yaml(yaml_path: Path, dataclasses_tuple: tuple[type, ...]) -> tuple:
    if HaloArgumentParser is None:
        raise ImportError("whitehalo + trl are required to run full Halo container preflight")
    parser = HaloArgumentParser(dataclasses_tuple)
    return parser.parse_yaml_file(yaml_file=str(yaml_path), allow_extra_keys=False)


def run_preflight(model_dir: Path, data_root: Path, config_dir: Path) -> dict[str, object]:
    p0_args, p0_cfg, _, _ = _parse_yaml(
        config_dir / "pilot_p0_sft_1img.yaml",
        (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments),
    )
    p1_args, p1_cfg, _, _ = _parse_yaml(
        config_dir / "pilot_p1_sft_mixed.yaml",
        (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments),
    )
    _, p2_cfg, _, _ = _parse_yaml(
        config_dir / "pilot_p2_smpo_vlm.yaml",
        (SMPOScriptArguments, SMPOConfig, ModelArguments, ParallelismArguments),
    )
    p2_cfg.resolve_length_budget()

    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=False)
    tokenizer = processor.tokenizer
    probe_stats = probe_processor_soft_tokens(processor, tokenizer)
    model_config = AutoConfig.from_pretrained(str(model_dir), trust_remote_code=False)
    generation_config = GenerationConfig.from_pretrained(str(model_dir))
    eos_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    image_token_id = tokenizer.convert_tokens_to_ids(getattr(tokenizer, "image_token", "<|image|>"))

    # 1. P1 mixed VLM dataset + VLMDataCollator on [1-img, 0-img] and [1-img, 2-img]
    p1_raw = load_from_disk(str(data_root / "p1_sft_mixed"))
    p1_prepared = prepare_vlm_dataset(
        p1_raw,
        p1_args,
        processor,
        tokenizer,
        max_length=p1_cfg.max_length,
        num_proc=1,
        eos_token_ids=eos_ids,
    )
    train_p1 = p1_prepared["train"]
    row_0img = next(r for r in train_p1 if len(r["images"]) == 0)
    row_1img = next(r for r in train_p1 if len(r["images"]) == 1)
    row_2img = next(r for r in train_p1 if len(r["images"]) == 2)

    collator_sft = VLMDataCollator(
        processor=processor,
        tokenizer=tokenizer,
        max_length=p1_cfg.max_length,
        train_on_completions_only=p1_args.train_on_completions_only,
        response_prompt_template=p1_args.assistant_message_template,
        model_config=model_config,
        generation_config=generation_config,
    )
    b_mix = collator_sft([row_1img, row_0img])
    mix_img_counts = [int((r == image_token_id).sum().item()) for r in b_mix["input_ids"]]
    if mix_img_counts != [560, 0]:
        raise AssertionError(f"P1 [1img, 0img] collation expected [560, 0], got {mix_img_counts}")
    if int((b_mix["labels"] != -100).sum().item()) <= 0:
        raise AssertionError("P1 [1img, 0img] produced zero trainable completion labels!")

    b_multi = collator_sft([row_1img, row_2img])
    multi_img_counts = [int((r == image_token_id).sum().item()) for r in b_multi["input_ids"]]
    if multi_img_counts != [560, 1120]:
        raise AssertionError(f"P1 [1img, 2img] collation expected [560, 1120], got {multi_img_counts}")

    # 2. P2 VLM SMPO tokenize + DataCollatorForVLMSMPO on ALL rows (exact rendered ΔL == 0!)
    p2_raw = load_from_disk(str(data_root / "p2_smpo_vlm"))
    rendered_lens: dict[str, set[int]] = {}
    two_view_tok = None
    for row in p2_raw["train"]:
        tok_row = tokenize_vlm_preference_row(
            row,
            processor,
            max_prompt_length=p2_cfg.max_prompt_length,
            max_completion_length=p2_cfg.max_completion_length,
            truncation_mode=p2_cfg.truncation_mode,
            eos_token_ids=eos_ids,
        )
        c_len = len(tok_row["chosen_input_ids"])
        r_len = len(tok_row["rejected_input_ids"])
        if c_len != r_len:
            raise AssertionError(
                f"Halo rendered SMPO ΔL != 0 on {row.get('scene_id')}: chosen={c_len} vs rejected={r_len}"
            )
        rendered_lens.setdefault(row["mode"], set()).add(c_len)
        if len(row["images"]) == 2 and two_view_tok is None:
            two_view_tok = tok_row

    assert two_view_tok is not None
    collator_smpo = DataCollatorForVLMSMPO(
        pad_token_id=tokenizer.pad_token_id,
        processor=processor,
        max_prompt_length=p2_cfg.max_prompt_length,
    )
    b_smpo = collator_smpo([two_view_tok])
    smpo_img_count = int((b_smpo["prompt_input_ids"][0] == image_token_id).sum().item())
    if smpo_img_count != 1120:
        raise AssertionError(f"P2 2-view SMPO prompt expected 1120 image tokens, got {smpo_img_count}")

    return {
        "preflight_passed": True,
        "parsed_configs": ["pilot_p0_sft_1img.yaml", "pilot_p1_sft_mixed.yaml", "pilot_p2_smpo_vlm.yaml"],
        "eos_token_ids": sorted(eos_ids),
        "p0_assistant_template": p0_args.assistant_message_template,
        **probe_stats,
        "p1_mixed_batch_image_tokens": mix_img_counts,
        "p1_multi_batch_image_tokens": multi_img_counts,
        "p2_two_view_prompt_image_tokens": smpo_img_count,
        "p2_rendered_completion_lengths": {k: sorted(v) for k, v in rendered_lens.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run fast Halo 1.3.0 container preflight before GPU training.")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--config-dir", default=Path("gemma_trace/configs"), type=Path)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    res = run_preflight(args.model_dir, args.data_root, args.config_dir)
    rendered = json.dumps(res, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
