#!/usr/bin/env python3
"""Generate deterministic Day-1 Pilot P0/P1/P2 mechanical smoke-test VLM datasets for Gemma-TRACE.

NOTE: These tiny 2D synthetic fixtures exist strictly to verify Halo 1.3.0 VLM SFT/SMPO collation,
560-token image expansion, language-only LoRA gradients, and ΔL == 0 tokenizer parity on B200/H200.
They are NOT spatial capability benchmarks (real certified 3D Cycles renders start on Day 2).

Covers:
  - p0_sft_1img:   1-image Mode A (structured single-token enum) + Mode B (bare & Answer: choice)
  - p1_sft_mixed:  1-image + 2-image [View A, View B] + text-only & literal-text tool-syntax replay
  - p2_smpo_vlm:   60% 1-image + 40% 2-image preference pairs with strict ΔL == 0 tokenizer parity

All images pass through PIL.ImageOps.exif_transpose and use 48-aligned dimensions (672x480).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict, Sequence
from datasets import Image as HFImage
from PIL import Image, ImageDraw, ImageOps
from tokenizers import Tokenizer

FRAMES = ("subject", "camera", "world")
EVIDENCES = ("clear", "blocked")
OPTIONS = ("A", "B", "C", "D")


def render_synthetic_card(
    seed: int,
    left_color: tuple[int, int, int],
    right_color: tuple[int, int, int],
    *,
    swap_shapes: bool = False,
) -> Image.Image:
    """Create a 672x480 (divisible by 48 -> exact 560 soft tokens) mechanical smoke image with no text watermark."""
    rng = random.Random(seed)
    bg = (rng.randint(210, 242), rng.randint(210, 242), rng.randint(210, 242))
    img = Image.new("RGB", (672, 480), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 300, 672, 480], fill=(185, 175, 160))
    left_box = [96, 180, 240, 340]
    right_box = [420, 170, 570, 340]
    if swap_shapes:
        draw.ellipse(left_box, fill=left_color, outline=(30, 30, 30), width=3)
        draw.rectangle(right_box, fill=right_color, outline=(30, 30, 30), width=3)
    else:
        draw.rectangle(left_box, fill=left_color, outline=(30, 30, 30), width=3)
        draw.ellipse(right_box, fill=right_color, outline=(30, 30, 30), width=3)
    return ImageOps.exif_transpose(img).convert("RGB")


def format_mode_a(frame: str, evidence: str, opt: str) -> str:
    if frame not in FRAMES or evidence not in EVIDENCES or opt not in OPTIONS:
        raise ValueError(f"Invalid Mode A tuple: {(frame, evidence, opt)}")
    return f"Frame: {frame} | Evidence: {evidence}\nAnswer: ({opt})"


def format_mode_b(opt: str, bare: bool) -> str:
    if opt not in OPTIONS:
        raise ValueError(f"Invalid option: {opt}")
    return f"({opt})" if bare else f"Answer: ({opt})"


def verify_tokenizer_parity(tokenizer_json: Path) -> dict[str, int]:
    tk = Tokenizer.from_file(str(tokenizer_json))
    mode_a_lens = {
        len(tk.encode(format_mode_a(fr, ev, op), add_special_tokens=False).ids)
        for fr in FRAMES
        for ev in EVIDENCES
        for op in OPTIONS
    }
    bare_lens = {len(tk.encode(format_mode_b(op, bare=True), add_special_tokens=False).ids) for op in OPTIONS}
    ans_lens = {len(tk.encode(format_mode_b(op, bare=False), add_special_tokens=False).ids) for op in OPTIONS}
    if len(mode_a_lens) != 1 or len(bare_lens) != 1 or len(ans_lens) != 1:
        raise AssertionError(
            f"Tokenizer parity broken (ΔL != 0): mode_a={mode_a_lens}, bare={bare_lens}, ans={ans_lens}"
        )
    return {
        "mode_a_tokens": next(iter(mode_a_lens)),
        "mode_b_bare_tokens": next(iter(bare_lens)),
        "mode_b_ans_tokens": next(iter(ans_lens)),
    }


def _sft_row(images: list[Image.Image], user_text: str, assistant_text: str, scene_id: str, mode: str) -> dict:
    content = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": user_text})
    return {
        "images": images,
        "messages": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": assistant_text}]},
        ],
        "scene_id": scene_id,
        "mode": mode,
    }


def _cast_sft_dataset(rows: list[dict]) -> Dataset:
    ds = Dataset.from_list(rows)
    return ds.cast_column("images", Sequence(HFImage()))


def _randomized_choice_prompt(rng: random.Random, correct_text: str, distractors: list[str]) -> tuple[str, str, str]:
    """Permute 4 options uniformly and return (rendered_choices, gold_letter, wrong_letter)."""
    candidates = [(correct_text, True)] + [(d, False) for d in distractors]
    rng.shuffle(candidates)
    rendered = "  ".join(f"({opt}) {txt}" for opt, (txt, _) in zip(OPTIONS, candidates, strict=True))
    gold = next(opt for opt, (_, ok) in zip(OPTIONS, candidates, strict=True) if ok)
    wrong = next(opt for opt, (_, ok) in zip(OPTIONS, candidates, strict=True) if not ok)
    return rendered, gold, wrong


def build_p0_sft_1img(n_train: int = 32, n_test: int = 8, seed: int = 42) -> DatasetDict:
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"train": [], "test": []}
    total = n_train + n_test
    for idx in range(total):
        split = "train" if idx < n_train else "test"
        scene_id = f"p0_scene_{idx:04d}"
        red_left = (idx % 2) == 0
        img = render_synthetic_card(
            seed + idx,
            left_color=(200, 60, 60) if red_left else (60, 120, 210),
            right_color=(60, 120, 210) if red_left else (200, 60, 60),
            swap_shapes=not red_left,
        )
        frame = FRAMES[idx % len(FRAMES)]
        evidence = "clear"
        correct_txt = "Red square" if red_left else "Blue circle"
        distractors = ["Blue circle" if red_left else "Red square", "Cannot be determined", "Neither"]
        choices_str, gold, _ = _randomized_choice_prompt(rng, correct_txt, distractors)
        if idx % 10 < 6:
            prompt = (
                f"In this smoke-test image ({frame} frame), which object is on the left side? "
                "Respond strictly as `Frame: <subject|camera|world> | Evidence: <clear|blocked>\\nAnswer: (<X>)`.\n"
                f"{choices_str}"
            )
            ans = format_mode_a(frame, evidence, gold)
            mode = "mode_a"
        else:
            bare = idx % 2 == 0
            fmt = (
                "Reply with only the option letter in parentheses, e.g. (A)." if bare else "Reply as `Answer: (<X>)`."
            )
            prompt = (
                f"In this smoke-test image ({frame} frame), which object is on the left side? {fmt}\n{choices_str}"
            )
            ans = format_mode_b(gold, bare=bare)
            mode = "mode_b_bare" if bare else "mode_b_ans"
        splits[split].append(_sft_row([img], prompt, ans, scene_id, mode))
    return DatasetDict({k: _cast_sft_dataset(v) for k, v in splits.items()})


def build_p1_sft_mixed(n_train: int = 40, n_test: int = 8, seed: int = 1042) -> DatasetDict:
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"train": [], "test": []}
    total = n_train + n_test
    for idx in range(total):
        split = "train" if idx < n_train else "test"
        scene_id = f"p1_scene_{idx:04d}"
        bucket = idx % 5
        if bucket in (0, 1):
            red_left = rng.choice([True, False])
            img = render_synthetic_card(
                seed + idx,
                (210, 70, 50) if red_left else (50, 150, 90),
                (50, 150, 90) if red_left else (210, 70, 50),
                swap_shapes=not red_left,
            )
            frame = rng.choice(FRAMES)
            correct_txt = "Yes" if red_left else "No"
            choices_str, gold, _ = _randomized_choice_prompt(
                rng, correct_txt, ["No" if red_left else "Yes", "Cannot be determined", "Both"]
            )
            prompt = (
                f"In this smoke-test image ({frame} frame), is the red square on the left of the green circle? "
                "Format: `Frame: <subject|camera|world> | Evidence: <clear|blocked>\\nAnswer: (<X>)`.\n"
                f"{choices_str}"
            )
            ans = format_mode_a(frame, "clear", gold)
            splits[split].append(_sft_row([img], prompt, ans, scene_id, "spatial_1img"))
        elif bucket in (2, 3):
            red_left_a = rng.choice([True, False])
            img_a = render_synthetic_card(
                seed + idx * 2,
                (210, 70, 50) if red_left_a else (50, 110, 210),
                (50, 110, 210) if red_left_a else (210, 70, 50),
                swap_shapes=not red_left_a,
            )
            img_b = render_synthetic_card(
                seed + idx * 2 + 1,
                (50, 110, 210) if red_left_a else (210, 70, 50),
                (210, 70, 50) if red_left_a else (50, 110, 210),
                swap_shapes=red_left_a,
            )
            correct_txt = "Red square" if red_left_a else "Blue circle"
            choices_str, gold, _ = _randomized_choice_prompt(
                rng, correct_txt, ["Blue circle" if red_left_a else "Red square", "Cannot be determined", "Neither"]
            )
            prompt = (
                "Image 1 is View A and Image 2 is View B taken from the opposite side. "
                "Which object is on the left in View A? "
                "Format: `Frame: <subject|camera|world> | Evidence: <clear|blocked>\\nAnswer: (<X>)`.\n"
                f"{choices_str}"
            )
            ans = format_mode_a("camera", "clear", gold)
            splits[split].append(_sft_row([img_a, img_b], prompt, ans, scene_id, "spatial_2img"))
        else:
            # Text-only general & literal-text tool-syntax replay (images: [], NO tools_field!)
            if idx % 2 == 0:
                a, b = rng.randint(12, 95), rng.randint(7, 45)
                prompt = f"Compute {a} * {b} + {a - b}. Give only the integer."
                ans = str(a * b + (a - b))
                splits[split].append(_sft_row([], prompt, ans, scene_id, "replay_text_math"))
            else:
                city = rng.choice(["Tokyo", "Zurich", "Boston", "Seoul"])
                prompt = (
                    "Available tool (literal text replay):\n"
                    'declaration:get_weather{description:<|"|>Look up weather.<|"|>,parameters:{properties:{city:{type:<|"|>STRING<|"|>}},required:[<|"|>city<|"|>],type:<|"|>OBJECT<|"|>}}\n'
                    f"Write the call syntax to check the weather in {city}."
                )
                ans = f'<|tool_call>call:get_weather{{city:<|"|>{city}<|"|>}}<tool_call|>'
                splits[split].append(_sft_row([], prompt, ans, scene_id, "replay_literal_tool_text"))
    return DatasetDict({k: _cast_sft_dataset(v) for k, v in splits.items()})


def build_p2_smpo_vlm(n_train: int = 32, n_test: int = 8, seed: int = 2042) -> DatasetDict:
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"train": [], "test": []}
    total = n_train + n_test
    for idx in range(total):
        split = "train" if idx < n_train else "test"
        scene_id = f"p2_scene_{idx:04d}"
        two_view = (idx % 5) in (3, 4)  # 60% 1-view, 40% 2-view
        red_left = rng.choice([True, False])
        if two_view:
            imgs = [
                render_synthetic_card(
                    seed + idx * 2,
                    (200, 60, 60) if red_left else (60, 120, 210),
                    (60, 120, 210) if red_left else (200, 60, 60),
                    swap_shapes=not red_left,
                ),
                render_synthetic_card(
                    seed + idx * 2 + 1,
                    (60, 120, 210) if red_left else (200, 60, 60),
                    (200, 60, 60) if red_left else (60, 120, 210),
                    swap_shapes=red_left,
                ),
            ]
        else:
            imgs = [
                render_synthetic_card(
                    seed + idx,
                    (200, 60, 60) if red_left else (60, 120, 210),
                    (60, 120, 210) if red_left else (200, 60, 60),
                    swap_shapes=not red_left,
                )
            ]

        correct_txt = "Red square" if red_left else "Blue circle"
        choices_str, chosen_opt, rejected_opt = _randomized_choice_prompt(
            rng, correct_txt, ["Blue circle" if red_left else "Red square", "Cannot be determined", "Neither"]
        )
        frame = FRAMES[idx % len(FRAMES)]
        evidence = "clear"

        use_mode_a = idx % 2 == 0
        if use_mode_a:
            user_text = (
                f"In this smoke-test image ({frame} frame), which object is on the left in View A? "
                "Format: `Frame: <subject|camera|world> | Evidence: <clear|blocked>\\nAnswer: (<X>)`.\n"
                f"{choices_str}"
            )
            chosen_txt = format_mode_a(frame, evidence, chosen_opt)
            rejected_txt = format_mode_a(frame, evidence, rejected_opt)
            mode = "mode_a"
        else:
            bare = idx % 4 == 1
            fmt = "Reply with only (<X>)." if bare else "Reply as `Answer: (<X>)`."
            user_text = f"In this smoke-test image ({frame} frame), which object is on the left in View A? {fmt}\n{choices_str}"
            chosen_txt = format_mode_b(chosen_opt, bare=bare)
            rejected_txt = format_mode_b(rejected_opt, bare=bare)
            mode = "mode_b_bare" if bare else "mode_b_ans"

        content = [{"type": "image"} for _ in imgs]
        content.append({"type": "text", "text": user_text})
        splits[split].append(
            {
                "images": imgs,
                "prompt": [{"role": "user", "content": content}],
                "chosen": [{"role": "assistant", "content": [{"type": "text", "text": chosen_txt}]}],
                "rejected": [{"role": "assistant", "content": [{"type": "text", "text": rejected_txt}]}],
                "scene_id": scene_id,
                "mode": mode,
            }
        )
    return DatasetDict({k: Dataset.from_list(v).cast_column("images", Sequence(HFImage())) for k, v in splits.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description="Build deterministic Day-1 Pilot P0/P1/P2 smoke VLM datasets.")
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--tokenizer-json", type=Path, default=None, help="Optional Gemma 4 tokenizer.json to verify ΔL == 0."
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save summary JSON.")
    args = parser.parse_args()

    summary: dict[str, object] = {"fixture_kind": "mechanical_smoke_only"}
    if args.tokenizer_json is not None:
        summary["tokenizer_parity"] = verify_tokenizer_parity(args.tokenizer_json)

    args.output_root.mkdir(parents=True, exist_ok=True)
    builders = {
        "p0_sft_1img": build_p0_sft_1img,
        "p1_sft_mixed": build_p1_sft_mixed,
        "p2_smpo_vlm": build_p2_smpo_vlm,
    }
    for name, fn in builders.items():
        dd = fn()
        train_ids = set(dd["train"]["scene_id"])
        test_ids = set(dd["test"]["scene_id"])
        assert not (train_ids & test_ids), f"Scene overlap in {name}: {train_ids & test_ids}"
        out_dir = args.output_root / name
        dd.save_to_disk(str(out_dir))
        summary[name] = {"train": len(dd["train"]), "test": len(dd["test"]), "path": str(out_dir)}

    rendered = json.dumps(summary, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
