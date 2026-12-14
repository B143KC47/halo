#!/usr/bin/env python3
"""Stage A Companion Robot Benchmark Suite (ERQA 400 + RoboSpatial-Home VQA 228) for Gemma-TRACE v5.

Zero-dependency invariant: imports ONLY stdlib + torch + transformers + datasets (optional) + PIL
+ sibling gemma_trace.eval.eval_trace.

Strict competition compliance:
  - Pinned permissive revisions ONLY:
      * FlagEval/ERQA @ 6bf3932 (CC-BY-4.0, 400 native letter MCQs, up to 16 interleaved images)
      * chanhee-luke/RoboSpatial-Home @ 7ef1b43 (Apache-2.0, 228/350 VQA: Configuration 123 + Compatibility 105)
  - EXPLICITLY EXCLUDES MV-RoboBench (research-only / NC), EmbSpatial-Bench, Robo2VLM, BEHAVIOR-Spatial.
  - Zero TRACE prompt pollution: NEVER routes through eval_trace.apply_prompt_profile or _infer_one.
  - Reports native_acc FIRST (verbatim upstream bare-letter / case-insensitive Yes/No prefix scorers),
    PLUS format_valid_rate, unwanted_abstention_rate, separately labeled format_normalized_acc
    (0 credit for ambiguous or unparseable replies), <= 3,072 token stratum on ERQA, separate
    Multi-view Reasoning & Spatial Reasoning endpoints on ERQA, Configuration + whole-word left/right
    + Compatibility Yes/No recalls on Home VQA, paired Base->FT stats, and shared-image cluster
    bootstrap 95% CIs reusing eval_trace's multiplicity-preserving bootstrap.
  - Pre-eval audit_external_overlap checks decoded-RGB SHA-256, 64-bit dHash near-match, and
    normalized-question SHA-256 overlap counts without ever printing raw test content.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

try:
    from gemma_trace.eval import eval_trace as et
except ImportError:
    import eval_trace as et  # type: ignore[no-redef]


# ---------------------------------------------------------------------------
# Pinned Companion Benchmark Registry & Exclusions
# ---------------------------------------------------------------------------
ERQA_HF_REPO = "FlagEval/ERQA"
ERQA_PINNED_REVISION = "6bf3932"
ROBOSPATIAL_HOME_HF_REPO = "chanhee-luke/RoboSpatial-Home"
ROBOSPATIAL_HOME_PINNED_REVISION = "7ef1b43"

DEFAULT_EXTERNAL_MAX_NEW_TOKENS = 8
DEFAULT_EXTERNAL_TOKEN_ENVELOPE = 12288
ERQA_SHORT_STRATUM_MAX_TOKENS = 3072
DEFAULT_EXTERNAL_SOFT_TOKENS = 560

ERQA_PRIMARY_CATEGORIES: tuple[str, ...] = ("Multi-view Reasoning", "Spatial Reasoning")
ERQA_ALL_CATEGORIES: tuple[str, ...] = (
    "Multi-view Reasoning",
    "Spatial Reasoning",
    "State Estimation",
    "Action Reasoning",
    "Trajectory Reasoning",
    "Task Reasoning",
    "Pointing",
    "Other",
)

ROBOSPATIAL_HOME_INCLUDED_SPLITS: tuple[str, ...] = ("configuration", "compatibility")
ROBOSPATIAL_HOME_EXCLUDED_SPLITS: frozenset[str] = frozenset({"context"})
ROBOSPATIAL_HOME_EXCLUDED_FIELDS: frozenset[str] = frozenset(
    {"depth_image", "depth", "mask", "segmentation_mask", "point_mask"}
)
ROBOSPATIAL_HOME_POOLED_LABEL = "Home VQA (228/350)"

EXTERNAL_ROBOT_BENCHMARKS: dict[str, dict[str, Any]] = {
    "erqa": {
        "name": "ERQA",
        "hf_repo": ERQA_HF_REPO,
        "revision": ERQA_PINNED_REVISION,
        "license": "CC-BY-4.0",
        "attribution": "Google DeepMind Gemini Robotics ERQA (upstream CC-BY-4.0)",
        "expected_total_items": 400,
        "token_envelope": DEFAULT_EXTERNAL_TOKEN_ENVELOPE,
        "short_context_stratum_max_tokens": ERQA_SHORT_STRATUM_MAX_TOKENS,
        "primary_endpoints": list(ERQA_PRIMARY_CATEGORIES),
        "all_categories": list(ERQA_ALL_CATEGORIES),
    },
    "robospatial_home": {
        "name": ROBOSPATIAL_HOME_POOLED_LABEL,
        "hf_repo": ROBOSPATIAL_HOME_HF_REPO,
        "revision": ROBOSPATIAL_HOME_PINNED_REVISION,
        "license": "Apache-2.0",
        "attribution": "RoboSpatial-Home (CVPR 2025, Apache-2.0, pinned 7ef1b43 May 2026 gold fix)",
        "expected_total_items": 228,
        "included_splits": list(ROBOSPATIAL_HOME_INCLUDED_SPLITS),
        "excluded_splits": sorted(ROBOSPATIAL_HOME_EXCLUDED_SPLITS),
        "excluded_fields": sorted(ROBOSPATIAL_HOME_EXCLUDED_FIELDS),
        "token_envelope": DEFAULT_EXTERNAL_TOKEN_ENVELOPE,
        "primary_endpoints": ["configuration", "configuration_left_right"],
        "secondary_endpoints": ["compatibility"],
    },
}

EXCLUDED_ROBOT_BENCHMARKS: frozenset[str] = frozenset(
    {
        "mv_robobench",
        "mv-robobench",
        "aaronfengzy24/mv_robobench",
        "embspatial",
        "embspatial-bench",
        "robo2vlm",
        "robo2vlm-reasoning",
        "behavior_spatial",
        "behavior-spatial",
    }
)

VALID_ERQA_LETTERS: tuple[str, ...] = ("A", "B", "C", "D", "E")

# Whole-word left/right detector for predeclared 35-item RoboSpatial-Home Configuration T3 diagnostic
WHOLE_WORD_LEFT_RIGHT_RE = re.compile(r"\b(left|right)\b", re.IGNORECASE)

# Upstream & diagnostic parsing regexes
ERQA_NATIVE_BARE_LETTER_RE = re.compile(r"^\s*([A-E])\.?\s*$", re.IGNORECASE)
ERQA_PAREN_BARE_RE = re.compile(r"^\s*\(([A-E])\)\.?\s*$", re.IGNORECASE)
ERQA_EXPLICIT_ANSWER_RE = re.compile(
    r"^\s*(?:the\s+)?(?:correct\s+)?(?:final\s+)?(?:answer|option)\s*(?:is|:|=)\s*\(?([A-E])\)?\.?\s*$",
    re.IGNORECASE,
)
ERQA_LEADING_OPTION_RE = re.compile(r"^\s*(?:\(([A-E])\)|([A-E])[.):])(?:\s|$)", re.IGNORECASE)
ERQA_ANY_PAREN_OPTION_RE = re.compile(r"\(([A-E])\)", re.IGNORECASE)
ERQA_ANY_LABELED_OPTION_RE = re.compile(r"(?:^|[\s,(])([A-E])(?:\)|\.|:)", re.IGNORECASE)
ERQA_STANDALONE_UPPER_OPT_RE = re.compile(r"(?<![A-Za-z0-9_])([A-E])(?![A-Za-z0-9_])")
HEDGE_OR_NEGATION_RE = re.compile(r"\b(?:or|vs\.?|versus|neither|both|not|ruled\s+out|except)\b", re.IGNORECASE)
HOME_HEDGE_ONLY_RE = re.compile(r"\b(?:or|vs\.?|versus|neither|both|ruled\s+out|except)\b", re.IGNORECASE)

HOME_NATIVE_YES_NO_PREFIX_RE = re.compile(r"^\s*(yes|no)(?:\b|[\s.,!?:;]|$)", re.IGNORECASE)
HOME_EXACT_YES_NO_RE = re.compile(r"^\s*(yes|no)[.!]?\s*$", re.IGNORECASE)
HOME_EXPLICIT_YES_NO_RE = re.compile(
    r"(?:^|\b)(?:the\s+)?(?:final\s+)?answer\s*(?:is|:|=)\s*\(?(yes|no)\)?\b",
    re.IGNORECASE,
)
HOME_WORD_YES_RE = re.compile(r"\byes\b", re.IGNORECASE)
HOME_WORD_NO_RE = re.compile(r"\bno\b", re.IGNORECASE)

UNWANTED_ABSTENTION_RE = re.compile(
    r"(?:"
    r"evidence\s*:\s*hidden|"
    r"answer\s*:\s*unknown|"
    r"\bcannot\s+(?:be\s+)?(?:determined|tell|answer|see|confirm|verify)\b|"
    r"\bcan'?t\s+(?:tell|determine|answer|see)\b|"
    r"\bnot\s+(?:possible|enough\s+information|visible|clear)\b|"
    r"\bunable\s+to\s+(?:determine|tell|answer|see)\b|"
    r"\bimpossible\s+to\s+(?:tell|determine)\b|"
    r"\b(?:unknown|unclear|unsure|occluded|abstain)\b"
    r")",
    re.IGNORECASE,
)

NORM_Q_CLEAN_RE = re.compile(r"[^a-z0-9]+")


# ---------------------------------------------------------------------------
# Benchmark Guard & Image Hashing / Perceptual dHash Helpers
# ---------------------------------------------------------------------------
def assert_allowed_external_suite(suite_name: str) -> str:
    """Reject explicitly excluded benchmarks (e.g. MV-RoboBench) and validate suite name."""
    low = suite_name.strip().lower()
    if low in EXCLUDED_ROBOT_BENCHMARKS or any(bad in low for bad in ("mv_robo", "mv-robo", "embspatial", "robo2vlm")):
        raise ValueError(
            f"Benchmark {suite_name!r} is EXPLICITLY EXCLUDED from the Halo Competition suite "
            "(research-only / non-commercial terms). Allowed: 'erqa', 'robospatial_home', 'all'."
        )
    if low not in ("erqa", "robospatial_home", "all"):
        raise ValueError(f"Unknown external suite {suite_name!r}; expected 'erqa', 'robospatial_home', or 'all'.")
    return low


def _load_rgb_any(img_or_obj: Any, *, base_dir: Path | None = None) -> Image.Image:
    """EXIF-safe upright RGB loader supporting PIL Image, Path/str, HF image dict, or raw bytes."""
    if isinstance(img_or_obj, Image.Image):
        return ImageOps.exif_transpose(img_or_obj).convert("RGB")
    if isinstance(img_or_obj, (bytes, bytearray)):
        with Image.open(io.BytesIO(img_or_obj)) as raw:
            return ImageOps.exif_transpose(raw).convert("RGB")
    if isinstance(img_or_obj, dict):
        if img_or_obj.get("bytes") is not None:
            return _load_rgb_any(img_or_obj["bytes"], base_dir=base_dir)
        if img_or_obj.get("path"):
            return et.load_upright_rgb(img_or_obj["path"], base_dir=base_dir)
    return et.load_upright_rgb(img_or_obj, base_dir=base_dir)


def decoded_rgb_sha256(img: Image.Image) -> str:
    """Compute SHA-256 of canonical upright RGB pixel bytes (invariant to JPEG/EXIF metadata)."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    h = hashlib.sha256()
    h.update(f"{rgb.width}x{rgb.height}:".encode("ascii"))
    h.update(rgb.tobytes())
    return h.hexdigest()


def compute_dhash64(img: Image.Image) -> int:
    """Compute 64-bit horizontal difference hash (dHash) using PIL only (for perceptual near-match audit)."""
    gray = ImageOps.exif_transpose(img).convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = gray.tobytes()
    bits = 0
    for row in range(8):
        row_off = row * 9
        for col in range(8):
            bits = (bits << 1) | (1 if px[row_off + col] > px[row_off + col + 1] else 0)
    return bits


def hamming_distance64(a: int, b: int) -> int:
    """Bitwise Hamming distance between two 64-bit dHashes."""
    return (int(a) ^ int(b)).bit_count()


def normalize_question_for_hash(question: str) -> str:
    """Normalize question text for privacy-preserving overlap hashing."""
    return NORM_Q_CLEAN_RE.sub(" ", question.lower()).strip()


def normalized_question_sha256(question: str) -> str:
    """SHA-256 of normalized question text (never leaks raw test text)."""
    return hashlib.sha256(normalize_question_for_hash(question).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Native Multimodal Content-Block Builders (ZERO TRACE Prompt Pollution!)
# ---------------------------------------------------------------------------
def _format_separate_erqa_options(options: Any) -> str:
    if not options:
        return ""
    if isinstance(options, dict):
        lines = [f"{str(k).strip().upper()}. {str(v).strip()}" for k, v in sorted(options.items())]
        return "\n".join(lines)
    if isinstance(options, (list, tuple)):
        lines = []
        for idx, opt in enumerate(options):
            s = str(opt).strip()
            if re.match(r"^(?:\([A-E]\)|[A-E][.):])\s*", s):
                lines.append(s)
            else:
                letter = VALID_ERQA_LETTERS[idx] if idx < len(VALID_ERQA_LETTERS) else str(idx)
                lines.append(f"{letter}. {s}")
        return "\n".join(lines)
    return str(options).strip()


def _first_non_none(raw: dict[str, Any], *keys: str) -> Any:
    """Return first present value that is not None (and not blank string), preserving 0 and False."""
    for k in keys:
        if k not in raw:
            continue
        val = raw[k]
        if val is None:
            continue
        if isinstance(val, str) and val.strip() == "":
            continue
        return val
    return None


def build_erqa_multimodal_blocks(
    row: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """Build ordered Gemma 4 multimodal content blocks for ERQA.

    Interleaves `(visual_index, image)` pairs by stable-sorting on character offset into `question`.
    Rejects out-of-range offsets (`< 0` or `> len(question)`) without silent clamping.
    When `visual_indices` is empty/None (e.g. 183 single-image ERQA rows), places all images first,
    followed by the preserved verbatim question text (plus options if provided separately).
    """
    q_raw = row.get("question")
    q_text = "" if q_raw is None else str(q_raw)
    raw_images = row.get("images")
    if raw_images is None and row.get("image") is not None:
        raw_images = [row["image"]]
    raw_images_list = list(raw_images) if raw_images is not None else []
    if not raw_images_list:
        raise ValueError(f"ERQA row {row.get('id')!r} has no images")

    loaded_imgs = [_load_rgb_any(im, base_dir=base_dir) for im in raw_images_list]
    raw_vidx = row.get("visual_indices")
    v_indices = list(raw_vidx) if raw_vidx is not None else []

    opt_block = ""
    if row.get("options") is not None:
        formatted_opts = _format_separate_erqa_options(row["options"])
        if formatted_opts and formatted_opts not in q_text:
            opt_block = f"\n{formatted_opts}"

    content: list[dict[str, Any]] = []
    ordered_imgs: list[Image.Image] = []

    if not v_indices:
        for img in loaded_imgs:
            content.append({"type": "image"})
            ordered_imgs.append(img)
        full_text = f"{q_text}{opt_block}"
        if full_text:
            content.append({"type": "text", "text": full_text})
        return content, ordered_imgs

    if len(v_indices) != len(loaded_imgs):
        raise ValueError(
            f"ERQA row {row.get('id')!r}: visual_indices length ({len(v_indices)}) != images length ({len(loaded_imgs)})"
        )

    # Strictly validate character offsets in [0, len(question)] — NEVER silently clamp!
    q_len = len(q_text)
    indexed_imgs: list[tuple[int, int, Image.Image]] = []
    for orig_pos, (v_idx, img) in enumerate(zip(v_indices, loaded_imgs, strict=True)):
        char_off = int(v_idx)
        if char_off < 0 or char_off > q_len:
            raise ValueError(
                f"ERQA row {row.get('id')!r}: visual_indices offset {char_off} out of valid range [0, {q_len}]"
            )
        indexed_imgs.append((char_off, orig_pos, img))
    indexed_imgs.sort(key=lambda t: (t[0], t[1]))

    cursor = 0
    for char_off, _orig_pos, img in indexed_imgs:
        if char_off > cursor:
            seg = q_text[cursor:char_off]
            if seg:
                content.append({"type": "text", "text": seg})
            cursor = char_off
        content.append({"type": "image"})
        ordered_imgs.append(img)

    tail = q_text[cursor:]
    if opt_block:
        tail = f"{tail}{opt_block}"
    if tail:
        content.append({"type": "text", "text": tail})

    return content, ordered_imgs


def build_robospatial_home_multimodal_blocks(
    row: dict[str, Any],
    *,
    base_dir: Path | None = None,
) -> tuple[list[dict[str, Any]], list[Image.Image]]:
    """Build ordered Gemma 4 multimodal content blocks for RoboSpatial-Home VQA (1 upright RGB ONLY).

    Strictly excludes `depth_image`, `mask`, `segmentation_mask`, and gold fields from model input.
    """
    raw_img = row.get("img")
    if raw_img is None:
        raw_img = row.get("image")
    if raw_img is None and row.get("images"):
        imgs_list = list(row["images"])
        if len(imgs_list) != 1:
            raise ValueError(
                f"RoboSpatial-Home row {row.get('id')!r} must have exactly 1 RGB image, got {len(imgs_list)}"
            )
        raw_img = imgs_list[0]
    if raw_img is None:
        raise ValueError(f"RoboSpatial-Home row {row.get('id')!r} missing RGB 'img'/'image'")

    rgb = _load_rgb_any(raw_img, base_dir=base_dir)
    q_text = str(row.get("question") or "").strip()
    if not q_text:
        raise ValueError(f"RoboSpatial-Home row {row.get('id')!r} missing 'question'")

    content: list[dict[str, Any]] = [{"type": "image"}, {"type": "text", "text": q_text}]
    return content, [rgb]


# ---------------------------------------------------------------------------
# Verbatim Upstream Native Scorers + Format-Drift Diagnostics
# ---------------------------------------------------------------------------
def detect_unwanted_abstention(clean_text: str) -> bool:
    """Detect TRACE-style abstention or refusal leakage on answerable external robot items."""
    if not clean_text or not clean_text.strip():
        return False
    return UNWANTED_ABSTENTION_RE.search(clean_text) is not None


def score_erqa_prediction(
    raw_reply: str,
    gold_letter: str,
    *,
    valid_letters: tuple[str, ...] = VALID_ERQA_LETTERS,
    item_id: str | None = None,
) -> dict[str, Any]:
    """Score an ERQA prediction: native upstream bare-letter FIRST + format-drift diagnostics.

    - `native_correct`: verbatim upstream bare-letter logic (ONLY exact single bare letter A-E,
      optional trailing period; parenthesized `(A)` or verbose replies score False on native_acc!).
    - `format_normalized_correct`: separately labeled normalized extraction from raw generation
      that assigns STRICTLY 0 credit to ambiguous, multi-letter, abstaining, or unparseable replies.
    """
    gold = str(gold_letter).strip().upper()
    if gold not in valid_letters:
        raise ValueError(f"invalid_erqa_gold item={item_id!r}")

    clean, thinking = et.strip_thinking_and_specials(raw_reply)
    unwanted_abst = detect_unwanted_abstention(clean)

    # 1. Native upstream bare-letter scorer (reported FIRST!)
    native_pred: str | None = None
    m_bare = ERQA_NATIVE_BARE_LETTER_RE.match(clean)
    if m_bare is not None:
        cand = m_bare.group(1).upper()
        if cand in valid_letters:
            native_pred = cand
    format_valid = native_pred is not None
    native_correct = native_pred == gold

    # 2. Separately labeled strict format-normalized extraction (0 credit on ambiguity/hedge/negation/abstention!)
    norm_pred: str | None = None
    ambiguous = False
    if native_pred is not None:
        norm_pred = native_pred
    elif not unwanted_abst and clean:
        m_paren = ERQA_PAREN_BARE_RE.match(clean)
        if m_paren is not None and m_paren.group(1).upper() in valid_letters:
            norm_pred = m_paren.group(1).upper()
        elif HEDGE_OR_NEGATION_RE.search(clean) is not None:
            ambiguous = True
            norm_pred = None
        else:
            m_exp = ERQA_EXPLICIT_ANSWER_RE.match(clean)
            if m_exp is not None and m_exp.group(1).upper() in valid_letters:
                norm_pred = m_exp.group(1).upper()
            else:
                paren_opts = {c.upper() for c in ERQA_ANY_PAREN_OPTION_RE.findall(clean) if c.upper() in valid_letters}
                labeled_opts = {
                    c.upper() for c in ERQA_ANY_LABELED_OPTION_RE.findall(clean) if c.upper() in valid_letters
                }
                upper_opts = {c for c in ERQA_STANDALONE_UPPER_OPT_RE.findall(clean) if c in valid_letters}
                all_cands = paren_opts | labeled_opts | upper_opts
                explicit_marked = paren_opts | labeled_opts
                if len(all_cands) > 1:
                    ambiguous = True
                    norm_pred = None
                elif len(explicit_marked) == 1 and len(clean.split()) <= 12:
                    norm_pred = next(iter(explicit_marked))
                elif len(clean.split()) <= 12:
                    m_lead = ERQA_LEADING_OPTION_RE.match(clean)
                    if m_lead is not None:
                        lead_ch = (m_lead.group(1) or m_lead.group(2) or "").upper()
                        if lead_ch in valid_letters:
                            norm_pred = lead_ch

    norm_correct = (norm_pred == gold) if (norm_pred is not None and not ambiguous and not unwanted_abst) else False
    return {
        "gold_answer": gold,
        "cleaned_reply": clean,
        "thinking_trace": thinking,
        "native_pred": native_pred,
        "native_correct": native_correct,
        "format_valid": format_valid,
        "unwanted_abstention": unwanted_abst,
        "format_normalized_pred": norm_pred,
        "format_normalized_correct": norm_correct,
        "ambiguous": ambiguous,
    }


def score_robospatial_home_prediction(
    raw_reply: str, gold_answer: str, *, item_id: str | None = None
) -> dict[str, Any]:
    """Score a RoboSpatial-Home VQA Yes/No prediction: native upstream Yes/No prefix FIRST + diagnostics.

    - `native_correct`: verbatim upstream case-insensitive `Yes`/`No` prefix match (`evaluation.py:L215-228`),
      word-bounded so words like "none" or "yesterday" never match.
    - `format_valid`: clean native `Yes`/`No` reply (exact or unambiguous `Yes`/`No` prefix without contradiction).
    - `format_normalized_correct`: separately labeled extraction (0 credit for ambiguous, contradictory,
      abstaining, or unparseable replies!).
    """
    gold = str(gold_answer).strip().lower()
    if gold not in ("yes", "no"):
        raise ValueError(f"invalid_home_gold item={item_id!r}")

    clean, thinking = et.strip_thinking_and_specials(raw_reply)
    unwanted_abst = detect_unwanted_abstention(clean)

    # 1. Native upstream case-insensitive Yes/No prefix scorer (reported FIRST!)
    m_pref = HOME_NATIVE_YES_NO_PREFIX_RE.match(clean)
    native_pred = m_pref.group(1).lower() if m_pref is not None else None
    native_correct = native_pred == gold

    has_yes = HOME_WORD_YES_RE.search(clean) is not None
    has_no = HOME_WORD_NO_RE.search(clean) is not None
    contradictory = has_yes and has_no
    has_home_hedge = HOME_HEDGE_ONLY_RE.search(clean) is not None
    format_valid = (native_pred is not None) and (not contradictory) and (not unwanted_abst) and (not has_home_hedge)

    # 2. Separately labeled strict format-normalized extraction (0 credit on ambiguity/hedge/negation/abstention!)
    norm_pred: str | None = None
    ambiguous = contradictory or has_home_hedge
    if not unwanted_abst and not contradictory and not has_home_hedge and clean:
        if native_pred is not None:
            norm_pred = native_pred
        elif HEDGE_OR_NEGATION_RE.search(clean) is not None:
            ambiguous = True
            norm_pred = None
        else:
            exp_matches = [m.group(1).lower() for m in HOME_EXPLICIT_YES_NO_RE.finditer(clean)]
            distinct_exp = set(exp_matches)
            if len(distinct_exp) > 1:
                ambiguous = True
            elif len(distinct_exp) == 1:
                norm_pred = next(iter(distinct_exp))
            elif len(clean.split()) <= 10:
                if has_yes and not has_no:
                    norm_pred = "yes"
                elif has_no and not has_yes:
                    norm_pred = "no"

    norm_correct = (norm_pred == gold) if (norm_pred is not None and not ambiguous and not unwanted_abst) else False
    return {
        "gold_answer": gold,
        "cleaned_reply": clean,
        "thinking_trace": thinking,
        "native_pred": native_pred,
        "native_correct": native_correct,
        "format_valid": format_valid,
        "unwanted_abstention": unwanted_abst,
        "format_normalized_pred": norm_pred,
        "format_normalized_correct": norm_correct,
        "ambiguous": ambiguous,
    }


# ---------------------------------------------------------------------------
# Row Normalization & Pinned HF / Local Fixture Loaders
# ---------------------------------------------------------------------------
def normalize_erqa_row(raw: dict[str, Any], *, index: int, base_dir: Path | None = None) -> dict[str, Any]:
    """Normalize a single ERQA row (HF dataset or local synthetic fixture JSONL)."""
    raw_id = _first_non_none(raw, "id", "question_id")
    item_id = str(raw_id) if raw_id is not None else f"erqa_{index:04d}"
    raw_cat = _first_non_none(raw, "question_type", "category")
    category = str(raw_cat).strip() if raw_cat is not None else "Other"
    raw_gold = _first_non_none(raw, "answer", "gold_answer")
    gold = str(raw_gold).strip().rstrip(".!").upper() if raw_gold is not None else ""
    if gold not in VALID_ERQA_LETTERS:
        raise ValueError(f"invalid_erqa_gold item={item_id!r}")

    content, ordered_imgs = build_erqa_multimodal_blocks(raw, base_dir=base_dir)
    img_hashes = [decoded_rgb_sha256(im) for im in ordered_imgs]
    raw_cl = _first_non_none(raw, "cluster_id", "episode_id")
    cluster_id = str(raw_cl) if raw_cl is not None else img_hashes[0][:16]
    raw_vidx = raw.get("visual_indices")
    q_raw = row_q if (row_q := raw.get("question")) is not None else ""
    return {
        "id": item_id,
        "suite": "erqa",
        "category": category,
        "question": str(q_raw),
        "options": raw.get("options"),
        "visual_indices": list(raw_vidx) if raw_vidx is not None else [],
        "gold_answer": gold,
        "num_images": len(ordered_imgs),
        "content_blocks": content,
        "images": ordered_imgs,
        "image_hashes": img_hashes,
        "cluster_id": cluster_id,
        "real_scene_id": cluster_id,
        "scene_id": cluster_id,
    }


def normalize_robospatial_home_row(
    raw: dict[str, Any],
    *,
    index: int,
    split_name: str | None = None,
    namespace_split_id: bool = False,
    base_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Normalize a RoboSpatial-Home VQA row (skipping Context 2D pointing; strictly RGB-only)."""
    # Never override a row's own excluded category (e.g. 'context') with an enclosing split name!
    row_cat_raw = _first_non_none(raw, "category", "subset", "split")
    row_cat = str(row_cat_raw).strip().lower() if row_cat_raw is not None else ""
    if row_cat in ROBOSPATIAL_HOME_EXCLUDED_SPLITS:
        return None

    if split_name is not None and str(split_name).strip() != "":
        raw_split = str(split_name).strip().lower()
    else:
        raw_split = row_cat

    if raw_split in ROBOSPATIAL_HOME_EXCLUDED_SPLITS:
        return None
    if raw_split not in ROBOSPATIAL_HOME_INCLUDED_SPLITS:
        raise ValueError(
            f"RoboSpatial-Home row {raw.get('id', index)!r} has unsupported split/category; "
            f"expected one of {ROBOSPATIAL_HOME_INCLUDED_SPLITS} (or excluded 'context')"
        )

    raw_id = _first_non_none(raw, "id", "question_id")
    if raw_id is None:
        item_id = f"home_{raw_split}_{index:04d}"
    else:
        raw_id_s = str(raw_id)
        if namespace_split_id and not raw_id_s.lower().startswith((f"{raw_split}:", f"{raw_split}_")):
            item_id = f"{raw_split}:{raw_id_s}"
        else:
            item_id = raw_id_s

    raw_gold = _first_non_none(raw, "answer", "gold_answer")
    if isinstance(raw_gold, bool):
        gold = "yes" if raw_gold else "no"
    elif raw_gold is not None:
        gold = str(raw_gold).strip().rstrip(".!").lower()
    else:
        gold = ""
    if gold not in ("yes", "no"):
        raise ValueError(f"invalid_home_gold item={item_id!r}")

    # Strictly strip depth/mask keys before constructing model inputs!
    sanitized = {k: v for k, v in raw.items() if k.lower() not in ROBOSPATIAL_HOME_EXCLUDED_FIELDS}
    content, ordered_imgs = build_robospatial_home_multimodal_blocks(sanitized, base_dir=base_dir)
    img_sha = decoded_rgb_sha256(ordered_imgs[0])
    # Shared-image cluster ID groups questions sharing the exact same upright RGB photo (never override via raw image_id!)
    raw_shared = _first_non_none(raw, "shared_image_id")
    shared_img_id = str(raw_shared) if raw_shared is not None else f"rgb_{img_sha[:16]}"
    q_text = str(sanitized.get("question") or "").strip()
    is_lr = (raw_split == "configuration") and (WHOLE_WORD_LEFT_RIGHT_RE.search(q_text) is not None)

    return {
        "id": item_id,
        "suite": "robospatial_home",
        "category": raw_split,
        "question": q_text,
        "gold_answer": gold,
        "is_left_right_question": is_lr,
        "num_images": 1,
        "content_blocks": content,
        "images": ordered_imgs,
        "image_hashes": [img_sha],
        "shared_image_id": shared_img_id,
        "cluster_id": shared_img_id,
        "real_scene_id": shared_img_id,
        "scene_id": shared_img_id,
    }


def load_external_fixture_jsonl(suite: str, jsonl_path: Path) -> list[dict[str, Any]]:
    """Load local fixture JSONL (e.g. Dec 3 synthetic fixtures) for 'erqa' or 'robospatial_home'."""
    norm_suite = assert_allowed_external_suite(suite)
    if norm_suite == "all":
        raise ValueError("load_external_fixture_jsonl requires a single suite ('erqa' or 'robospatial_home')")
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"External fixture JSONL not found: {path}")

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            raw = json.loads(s)
            if norm_suite == "erqa":
                norm = normalize_erqa_row(raw, index=idx, base_dir=path.parent)
            else:
                norm = normalize_robospatial_home_row(raw, index=idx, base_dir=path.parent)
                if norm is None:
                    continue
            if norm["id"] in seen_ids:
                raise ValueError(f"Duplicate item id {norm['id']!r} in {path}")
            seen_ids.add(norm["id"])
            rows.append(norm)
    return rows


def load_pinned_erqa_dataset(
    *,
    split: str | None = None,
    cache_dir: str | None = None,
    token: str | bool | None = None,
) -> list[dict[str, Any]]:
    """Load pinned FlagEval/ERQA @ 6bf3932 from HuggingFace Datasets (for Dec 7-8 sealed eval ONLY)."""
    if load_dataset is None:
        raise ImportError("datasets is required to load FlagEval/ERQA from HuggingFace")
    ds_kw: dict[str, Any] = {"revision": ERQA_PINNED_REVISION, "split": split, "cache_dir": cache_dir}
    if token is not None:
        ds_kw["token"] = token
    ds_obj = load_dataset(ERQA_HF_REPO, **ds_kw)
    if isinstance(ds_obj, dict):
        if "test" in ds_obj:
            ds_iter = ds_obj["test"]
        elif "train" in ds_obj:
            ds_iter = ds_obj["train"]
        else:
            ds_iter = next(iter(ds_obj.values()))
    else:
        ds_iter = ds_obj
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, ex in enumerate(ds_iter):
        norm = normalize_erqa_row(dict(ex), index=idx)
        if norm["id"] in seen_ids:
            raise ValueError(f"Duplicate ERQA id {norm['id']!r}")
        seen_ids.add(norm["id"])
        rows.append(norm)
    return rows


def load_pinned_robospatial_home_dataset(
    *,
    cache_dir: str | None = None,
    token: str | bool | None = None,
) -> list[dict[str, Any]]:
    """Load pinned chanhee-luke/RoboSpatial-Home @ 7ef1b43 (case-insensitive splits, skip Context)."""
    if load_dataset is None:
        raise ImportError("datasets is required to load chanhee-luke/RoboSpatial-Home from HuggingFace")
    ds_kw: dict[str, Any] = {
        "revision": ROBOSPATIAL_HOME_PINNED_REVISION,
        "split": None,
        "cache_dir": cache_dir,
    }
    if token is not None:
        ds_kw["token"] = token
    ds_obj = load_dataset(ROBOSPATIAL_HOME_HF_REPO, **ds_kw)
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _consume_iter(ds_iter: Any, *, split_hint: str | None) -> None:
        for idx, ex in enumerate(ds_iter):
            norm = normalize_robospatial_home_row(
                dict(ex),
                index=idx,
                split_name=split_hint,
                namespace_split_id=True,
            )
            if norm is None:
                continue
            if norm["id"] in seen_ids:
                raise ValueError(f"Duplicate RoboSpatial-Home id {norm['id']!r}")
            seen_ids.add(norm["id"])
            rows.append(norm)

    if isinstance(ds_obj, dict):
        split_map = {str(k).strip().lower(): k for k in ds_obj}
        matched_splits = [s for s in ROBOSPATIAL_HOME_INCLUDED_SPLITS if s in split_map]
        if matched_splits:
            missing_inc = [s for s in ROBOSPATIAL_HOME_INCLUDED_SPLITS if s not in split_map]
            if missing_inc:
                raise ValueError(
                    f"RoboSpatial-Home dataset missing required VQA splits {missing_inc}; available={list(ds_obj.keys())}"
                )
            for s_low in ROBOSPATIAL_HOME_INCLUDED_SPLITS:
                _consume_iter(ds_obj[split_map[s_low]], split_hint=s_low)
        else:
            # Fallback to single 'test'/'train' split with row-level 'category' column
            fb_key = split_map.get("test") or split_map.get("train")
            if fb_key is None:
                if not ds_obj:
                    raise ValueError("Empty RoboSpatial-Home dataset returned by load_dataset")
                fb_key = next(iter(ds_obj.keys()))
            _consume_iter(ds_obj[fb_key], split_hint=None)
    else:
        _consume_iter(ds_obj, split_hint=None)
    return rows


# ---------------------------------------------------------------------------
# Pre-Generation Token Guard & Native Inference Runner (ZERO TRACE Wrapper!)
# ---------------------------------------------------------------------------
def tokenize_external_item_untruncated(
    processor: Any,
    row: dict[str, Any],
    *,
    max_new_tokens: int = DEFAULT_EXTERNAL_MAX_NEW_TOKENS,
    token_envelope: int = DEFAULT_EXTERNAL_TOKEN_ENVELOPE,
) -> dict[str, Any]:
    """Render and tokenize an external robot item WITHOUT truncation and compute exact token counts."""
    messages = [{"role": "user", "content": row["content_blocks"]}]
    prompt = et.render_prompt(processor, messages, prompt_mode="standard", enable_thinking=False)
    imgs = list(row["images"])
    encoded = processor(text=[prompt], images=[imgs], return_tensors="pt", add_special_tokens=False)
    input_ids = encoded["input_ids"]
    img_tok = getattr(processor.tokenizer, "image_token", "<|image|>")
    img_tok_id = processor.tokenizer.convert_tokens_to_ids(img_tok)
    visual_tokens = int((input_ids[0] == img_tok_id).sum().item())
    input_tokens = int(input_ids.shape[-1])
    planned_total = input_tokens + int(max_new_tokens)
    return {
        "prompt": prompt,
        "encoded": encoded,
        "visual_tokens": visual_tokens,
        "input_tokens": input_tokens,
        "planned_total_tokens": planned_total,
        "within_token_envelope": planned_total <= int(token_envelope),
        "in_short_context_stratum": planned_total <= ERQA_SHORT_STRATUM_MAX_TOKENS,
    }


def run_external_suite(
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    *,
    suite: str,
    seed: int = 42,
    do_sample: bool = False,
    max_new_tokens: int = DEFAULT_EXTERNAL_MAX_NEW_TOKENS,
    token_envelope: int = DEFAULT_EXTERNAL_TOKEN_ENVELOPE,
    bootstrap_samples: int = 2000,
    fail_on_over_envelope: bool = True,
    data_source: str = "synthetic_fixture",
    is_official_pinned_eval: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate ERQA or RoboSpatial-Home VQA natively (thinking OFF, no TRACE prompt pollution)."""
    norm_suite = assert_allowed_external_suite(suite)
    if norm_suite == "all":
        raise ValueError("run_external_suite evaluates one suite at a time ('erqa' or 'robospatial_home')")
    if is_official_pinned_eval and int(token_envelope) > DEFAULT_EXTERNAL_TOKEN_ENVELOPE:
        raise ValueError(
            f"Official pinned {norm_suite} evaluation forbids token_envelope={token_envelope} > "
            f"{DEFAULT_EXTERNAL_TOKEN_ENVELOPE}."
        )

    dev = model.get_input_embeddings().weight.device
    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for row in rows:
        et._seed_item_stream(seed, str(row["id"]), norm_suite)
        tok_info = tokenize_external_item_untruncated(
            processor, row, max_new_tokens=max_new_tokens, token_envelope=token_envelope
        )
        if not tok_info["within_token_envelope"]:
            if fail_on_over_envelope:
                raise ValueError(
                    f"External item {row['id']!r} planned_total_tokens={tok_info['planned_total_tokens']} "
                    f"exceeds token_envelope={token_envelope} (refusing silent truncation!)"
                )
            raw_reply = ""
            over_env_skipped = True
        else:
            over_env_skipped = False
            batch = {
                k: (v.to(dev, dtype=torch.bfloat16) if k == "pixel_values" else v.to(dev)) if torch.is_tensor(v) else v
                for k, v in tok_info["encoded"].items()
            }
            gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
            if do_sample:
                gen_kwargs.update({"temperature": 1.0, "top_p": 0.95, "top_k": 64})
            else:
                gen_kwargs.update({"temperature": None, "top_p": None, "top_k": None})
            with torch.inference_mode():
                out_ids = model.generate(**batch, **gen_kwargs)
            gen_slice = out_ids[0, batch["input_ids"].shape[-1] :]
            raw_reply = processor.tokenizer.decode(gen_slice, skip_special_tokens=False)

        if norm_suite == "erqa":
            scored = score_erqa_prediction(raw_reply, row["gold_answer"], item_id=row["id"])
        else:
            scored = score_robospatial_home_prediction(raw_reply, row["gold_answer"], item_id=row["id"])

        records.append(
            {
                "id": row["id"],
                "suite": norm_suite,
                "data_source": data_source,
                "is_official_pinned_eval": is_official_pinned_eval,
                "category": row["category"],
                "cluster_id": row["cluster_id"],
                "real_scene_id": row["real_scene_id"],
                "scene_id": row["scene_id"],
                "shared_image_id": row.get("shared_image_id"),
                "is_left_right_question": bool(row.get("is_left_right_question", False)),
                "num_images": int(row["num_images"]),
                "visual_tokens": tok_info["visual_tokens"],
                "input_tokens": tok_info["input_tokens"],
                "planned_total_tokens": tok_info["planned_total_tokens"],
                "within_token_envelope": tok_info["within_token_envelope"],
                "in_short_context_stratum": tok_info["in_short_context_stratum"],
                "over_envelope_skipped": over_env_skipped,
                "raw_reply": raw_reply,
                "item_correct": bool(scored["native_correct"]),
                "item_score": 1.0 if scored["native_correct"] else 0.0,
                **scored,
            }
        )

    wall_s = round(time.perf_counter() - t0, 3)
    if norm_suite == "erqa":
        metrics = compute_erqa_metrics(
            records,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=seed,
            data_source=data_source,
            is_official_pinned_eval=is_official_pinned_eval,
        )
    else:
        metrics = compute_robospatial_home_metrics(
            records,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=seed,
            data_source=data_source,
            is_official_pinned_eval=is_official_pinned_eval,
        )
    metrics["warm_eval_wall_seconds"] = wall_s
    metrics["mean_seconds_per_item"] = round(wall_s / max(len(records), 1), 4)
    return metrics, records


# ---------------------------------------------------------------------------
# Metric Primitives, Primary/Secondary Reporting & Shared-Image Bootstrap
# ---------------------------------------------------------------------------
def _rate(hits: int, total: int) -> float | None:
    return round(100.0 * hits / total, 3) if total > 0 else None


def _metric_native_acc(recs: list[dict[str, Any]]) -> float | None:
    if not recs:
        return None
    return 100.0 * sum(1.0 if r.get("native_correct") else 0.0 for r in recs) / len(recs)


def _metric_norm_acc(recs: list[dict[str, Any]]) -> float | None:
    if not recs:
        return None
    return 100.0 * sum(1.0 if r.get("format_normalized_correct") else 0.0 for r in recs) / len(recs)


def _metric_format_valid(recs: list[dict[str, Any]]) -> float | None:
    if not recs:
        return None
    return 100.0 * sum(1.0 if r.get("format_valid") else 0.0 for r in recs) / len(recs)


def _metric_unwanted_abst(recs: list[dict[str, Any]]) -> float | None:
    if not recs:
        return None
    return 100.0 * sum(1.0 if r.get("unwanted_abstention") else 0.0 for r in recs) / len(recs)


def _metric_yes_recall(recs: list[dict[str, Any]]) -> float | None:
    yes_recs = [r for r in recs if str(r.get("gold_answer", "")).lower() == "yes"]
    if not yes_recs:
        return None
    return 100.0 * sum(1.0 if r.get("native_correct") else 0.0 for r in yes_recs) / len(yes_recs)


def _metric_no_recall(recs: list[dict[str, Any]]) -> float | None:
    no_recs = [r for r in recs if str(r.get("gold_answer", "")).lower() == "no"]
    if not no_recs:
        return None
    return 100.0 * sum(1.0 if r.get("native_correct") else 0.0 for r in no_recs) / len(no_recs)


def _summarize_external_slice(
    recs: list[dict[str, Any]],
    *,
    include_yes_no_recalls: bool = False,
    bootstrap_samples: int = 0,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Summarize an external robot benchmark slice with native_acc FIRST + format-drift diagnostics."""
    n = len(recs)
    clusters = {et._cluster_key(r) for r in recs}
    nat_hits = sum(1 for r in recs if r.get("native_correct"))
    fv_hits = sum(1 for r in recs if r.get("format_valid"))
    ua_hits = sum(1 for r in recs if r.get("unwanted_abstention"))
    norm_hits = sum(1 for r in recs if r.get("format_normalized_correct"))

    out: dict[str, Any] = {
        "native_acc_pct": _rate(nat_hits, n),
        "n_items": n,
        "n_clusters": len(clusters),
        "n_native_correct": nat_hits,
        "format_valid_rate_pct": _rate(fv_hits, n),
        "unwanted_abstention_rate_pct": _rate(ua_hits, n),
        "format_normalized_acc_pct": _rate(norm_hits, n),
    }
    if include_yes_no_recalls:
        yes_recs = [r for r in recs if str(r.get("gold_answer", "")).lower() == "yes"]
        no_recs = [r for r in recs if str(r.get("gold_answer", "")).lower() == "no"]
        yr = _rate(sum(1 for r in yes_recs if r.get("native_correct")), len(yes_recs))
        nr = _rate(sum(1 for r in no_recs if r.get("native_correct")), len(no_recs))
        out["n_gold_yes"] = len(yes_recs)
        out["n_gold_no"] = len(no_recs)
        out["yes_recall_pct"] = yr
        out["no_recall_pct"] = nr
        out["balanced_acc_pct"] = round(0.5 * (yr + nr), 3) if (yr is not None and nr is not None) else None
        out["always_yes_baseline_pct"] = _rate(len(yes_recs), n)
    if bootstrap_samples > 0 and n > 0:
        out["native_acc_95ci"] = et.scene_clustered_bootstrap_ci(
            recs, _metric_native_acc, n_boot=bootstrap_samples, seed=bootstrap_seed
        )
    return out


def compute_erqa_metrics(
    records: list[dict[str, Any]],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 42,
    data_source: str = "official_pinned_hf",
    is_official_pinned_eval: bool = True,
) -> dict[str, Any]:
    """Compute ERQA metrics: native_acc FIRST, separate Multi-view & Spatial primary endpoints, <= 3,072 stratum."""
    overall = _summarize_external_slice(
        records, include_yes_no_recalls=False, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
    )
    by_cat_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat_recs[str(r.get("category") or "Other")].append(r)

    primary_endpoints: dict[str, dict[str, Any]] = {}
    for idx, pcat in enumerate(ERQA_PRIMARY_CATEGORIES):
        primary_endpoints[pcat] = _summarize_external_slice(
            by_cat_recs.get(pcat, []),
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + 10 + idx,
        )

    all_cats = list(ERQA_ALL_CATEGORIES) + sorted(c for c in by_cat_recs if c not in ERQA_ALL_CATEGORIES)
    by_category = {
        cat: _summarize_external_slice(by_cat_recs[cat], bootstrap_samples=0) for cat in all_cats if cat in by_cat_recs
    }

    # Classify token strata strictly by actual planned_total_tokens (independent of envelope override!)
    short_recs = [r for r in records if int(r.get("planned_total_tokens", 0)) <= ERQA_SHORT_STRATUM_MAX_TOKENS]
    mid_recs = [
        r
        for r in records
        if ERQA_SHORT_STRATUM_MAX_TOKENS < int(r.get("planned_total_tokens", 0)) <= DEFAULT_EXTERNAL_TOKEN_ENVELOPE
    ]
    gt_12288_recs = [r for r in records if int(r.get("planned_total_tokens", 0)) > DEFAULT_EXTERNAL_TOKEN_ENVELOPE]

    single_img = [r for r in records if int(r.get("num_images", 1)) == 1]
    multi_img = [r for r in records if int(r.get("num_images", 1)) > 1]
    by_num_img: dict[str, dict[str, Any]] = {}
    for k in sorted({int(r.get("num_images", 1)) for r in records}):
        sub = [r for r in records if int(r.get("num_images", 1)) == k]
        by_num_img[str(k)] = _summarize_external_slice(sub, bootstrap_samples=0)

    return {
        "benchmark": "ERQA" if is_official_pinned_eval else f"ERQA ({data_source})",
        "data_source": data_source,
        "is_official_pinned_eval": is_official_pinned_eval,
        "hf_repo": ERQA_HF_REPO if is_official_pinned_eval else None,
        "pinned_revision": ERQA_PINNED_REVISION if is_official_pinned_eval else None,
        "license": "CC-BY-4.0" if is_official_pinned_eval else None,
        "native_acc_pct": overall["native_acc_pct"],
        "format_valid_rate_pct": overall["format_valid_rate_pct"],
        "unwanted_abstention_rate_pct": overall["unwanted_abstention_rate_pct"],
        "format_normalized_acc_pct": overall["format_normalized_acc_pct"],
        "n_items": overall["n_items"],
        "n_clusters": overall["n_clusters"],
        "all_400": overall,
        "primary_endpoints": primary_endpoints,
        "by_category": by_category,
        "by_token_stratum": {
            "le_3072_tokens": _summarize_external_slice(
                short_recs, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed + 20
            ),
            "gt_3072_le_12288_tokens": _summarize_external_slice(mid_recs, bootstrap_samples=0),
            "gt_12288_tokens": _summarize_external_slice(gt_12288_recs, bootstrap_samples=0),
            "max_visual_tokens": max((int(r.get("visual_tokens", 0)) for r in records), default=0),
            "max_total_tokens": max((int(r.get("planned_total_tokens", 0)) for r in records), default=0),
            "max_num_images": max((int(r.get("num_images", 0)) for r in records), default=0),
        },
        "by_image_count": {
            "single_image": _summarize_external_slice(single_img, bootstrap_samples=0),
            "multi_image": _summarize_external_slice(multi_img, bootstrap_samples=0),
            "exact_counts": by_num_img,
        },
    }


def compute_robospatial_home_metrics(
    records: list[dict[str, Any]],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 42,
    data_source: str = "official_pinned_hf",
    is_official_pinned_eval: bool = True,
) -> dict[str, Any]:
    """Compute RoboSpatial-Home VQA (228/350) metrics with shared-image cluster bootstrap CIs."""
    pooled = _summarize_external_slice(
        records, include_yes_no_recalls=True, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed
    )
    cfg_recs = [r for r in records if str(r.get("category", "")).lower() == "configuration"]
    cfg_lr_recs = [r for r in cfg_recs if bool(r.get("is_left_right_question", False))]
    comp_recs = [r for r in records if str(r.get("category", "")).lower() == "compatibility"]

    return {
        "benchmark": ROBOSPATIAL_HOME_POOLED_LABEL,
        "data_source": data_source,
        "is_official_pinned_eval": is_official_pinned_eval,
        "hf_repo": ROBOSPATIAL_HOME_HF_REPO if is_official_pinned_eval else None,
        "pinned_revision": ROBOSPATIAL_HOME_PINNED_REVISION if is_official_pinned_eval else None,
        "license": "Apache-2.0" if is_official_pinned_eval else None,
        "native_acc_pct": pooled["native_acc_pct"],
        "format_valid_rate_pct": pooled["format_valid_rate_pct"],
        "unwanted_abstention_rate_pct": pooled["unwanted_abstention_rate_pct"],
        "format_normalized_acc_pct": pooled["format_normalized_acc_pct"],
        "n_items": pooled["n_items"],
        "n_image_clusters": pooled["n_clusters"],
        "pooled_home_vqa_228_350": pooled,
        "primary_endpoints": {
            "configuration": _summarize_external_slice(
                cfg_recs,
                include_yes_no_recalls=True,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + 10,
            ),
            "configuration_left_right": _summarize_external_slice(
                cfg_lr_recs,
                include_yes_no_recalls=True,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + 11,
            ),
        },
        "secondary_endpoints": {
            "compatibility": _summarize_external_slice(
                comp_recs,
                include_yes_no_recalls=True,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + 12,
            ),
        },
    }


# ---------------------------------------------------------------------------
# Paired Base -> FT Comparison & Multiplicity-Preserving Cluster Bootstrap
# ---------------------------------------------------------------------------
def _make_missing_external_failure(ref_rec: dict[str, Any]) -> dict[str, Any]:
    return {
        **ref_rec,
        "native_pred": None,
        "native_correct": False,
        "format_valid": False,
        "unwanted_abstention": False,
        "format_normalized_pred": None,
        "format_normalized_correct": False,
        "item_correct": False,
        "item_score": 0.0,
        "missing_prediction": True,
        "raw_reply": None,
    }


def _build_external_ratio_evaluator(
    by_cluster: dict[str, list[dict[str, Any]]],
    metric_fn: Any,
) -> Any:
    """Fast O(n_clusters) multiplicity-preserving draw evaluator for external ratio metrics (bit-exact)."""
    stats: dict[str, tuple[float, int]] = {}
    if metric_fn is _metric_native_acc:
        for cid, rs in by_cluster.items():
            stats[cid] = (sum(1.0 if r.get("native_correct") else 0.0 for r in rs), len(rs))
    elif metric_fn is _metric_norm_acc:
        for cid, rs in by_cluster.items():
            stats[cid] = (sum(1.0 if r.get("format_normalized_correct") else 0.0 for r in rs), len(rs))
    elif metric_fn is _metric_format_valid:
        for cid, rs in by_cluster.items():
            stats[cid] = (sum(1.0 if r.get("format_valid") else 0.0 for r in rs), len(rs))
    elif metric_fn is _metric_unwanted_abst:
        for cid, rs in by_cluster.items():
            stats[cid] = (sum(1.0 if r.get("unwanted_abstention") else 0.0 for r in rs), len(rs))
    elif metric_fn is _metric_yes_recall:
        for cid, rs in by_cluster.items():
            yr = [r for r in rs if str(r.get("gold_answer", "")).lower() == "yes"]
            stats[cid] = (sum(1.0 if r.get("native_correct") else 0.0 for r in yr), len(yr))
    elif metric_fn is _metric_no_recall:
        for cid, rs in by_cluster.items():
            nr = [r for r in rs if str(r.get("gold_answer", "")).lower() == "no"]
            stats[cid] = (sum(1.0 if r.get("native_correct") else 0.0 for r in nr), len(nr))
    else:
        return et._build_cluster_draw_evaluator(by_cluster, metric_fn)

    def _eval(drawn: list[str]) -> float | None:
        num = 0.0
        den = 0
        for cid in drawn:
            cn, cd = stats[cid]
            num += cn
            den += cd
        if den <= 0:
            return None
        return 100.0 * num / den

    return _eval


def _paired_slice_stats(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 42,
    include_no_recall: bool = False,
) -> dict[str, Any]:
    if not pairs:
        return {"n_paired_items": 0, "n_paired_clusters": 0}

    pairs_by_cluster: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    w_nat = l_nat = t_nat = 0
    w_norm = l_norm = t_norm = 0
    for br, fr in pairs:
        b_ok = bool(br.get("native_correct"))
        f_ok = bool(fr.get("native_correct"))
        if f_ok and not b_ok:
            w_nat += 1
        elif b_ok and not f_ok:
            l_nat += 1
        else:
            t_nat += 1
        bn_ok = bool(br.get("format_normalized_correct"))
        fn_ok = bool(fr.get("format_normalized_correct"))
        if fn_ok and not bn_ok:
            w_norm += 1
        elif bn_ok and not fn_ok:
            l_norm += 1
        else:
            t_norm += 1
        pairs_by_cluster[et._cluster_key(fr)].append((br, fr))

    cluster_keys = sorted(pairs_by_cluster.keys())
    n_clusters = len(cluster_keys)
    cw = cl = ct = 0
    for cid in cluster_keys:
        sp = pairs_by_cluster[cid]
        b_c = sum(1.0 if p[0].get("native_correct") else 0.0 for p in sp) / len(sp)
        f_c = sum(1.0 if p[1].get("native_correct") else 0.0 for p in sp) / len(sp)
        if f_c > b_c + 1e-9:
            cw += 1
        elif f_c < b_c - 1e-9:
            cl += 1
        else:
            ct += 1

    base_by_cl = {cid: [p[0] for p in sp] for cid, sp in pairs_by_cluster.items()}
    ft_by_cl = {cid: [p[1] for p in sp] for cid, sp in pairs_by_cluster.items()}
    base_flat = [p[0] for p in pairs]
    ft_flat = [p[1] for p in pairs]

    def _boot_metric(metric_fn: Any, b_seed: int) -> dict[str, float | int | None]:
        bv0 = metric_fn(base_flat)
        fv0 = metric_fn(ft_flat)
        if bv0 is None or fv0 is None:
            return {
                "base": None,
                "ft": None,
                "point": None,
                "ci_low": None,
                "ci_high": None,
                "ci_90_one_sided_low": None,
                "n_clusters": n_clusters,
                "n_boot": 0,
            }
        pt = fv0 - bv0
        if n_clusters <= 1 or bootstrap_samples <= 0:
            p = round(pt, 3)
            return {
                "base": round(bv0, 3),
                "ft": round(fv0, 3),
                "point": p,
                "ci_low": p,
                "ci_high": p,
                "ci_90_one_sided_low": p,
                "n_clusters": n_clusters,
                "n_boot": 0,
            }
        eval_b = _build_external_ratio_evaluator(base_by_cl, metric_fn)
        eval_f = _build_external_ratio_evaluator(ft_by_cl, metric_fn)
        rng = et.random.Random(b_seed)
        draws: list[float] = []
        for _ in range(bootstrap_samples):
            chosen = rng.choices(cluster_keys, k=n_clusters)
            bv = eval_b(chosen)
            fv = eval_f(chosen)
            if bv is not None and fv is not None:
                draws.append(fv - bv)
        if not draws:
            p = round(pt, 3)
            return {
                "base": round(bv0, 3),
                "ft": round(fv0, 3),
                "point": p,
                "ci_low": p,
                "ci_high": p,
                "ci_90_one_sided_low": p,
                "n_clusters": n_clusters,
                "n_boot": 0,
            }
        draws.sort()
        return {
            "base": round(bv0, 3),
            "ft": round(fv0, 3),
            "point": round(pt, 3),
            "ci_low": round(et._percentile(draws, 0.025), 3),
            "ci_high": round(et._percentile(draws, 0.975), 3),
            "ci_90_one_sided_low": round(et._percentile(draws, 0.10), 3),
            "n_clusters": n_clusters,
            "n_boot": len(draws),
        }

    boot_dict: dict[str, Any] = {
        "delta_native_acc_pp": _boot_metric(_metric_native_acc, bootstrap_seed),
        "delta_format_valid_rate_pp": _boot_metric(_metric_format_valid, bootstrap_seed + 1),
        "delta_unwanted_abstention_rate_pp": _boot_metric(_metric_unwanted_abst, bootstrap_seed + 2),
        "delta_format_normalized_acc_pp": _boot_metric(_metric_norm_acc, bootstrap_seed + 3),
    }
    if include_no_recall:
        boot_dict["delta_yes_recall_pp"] = _boot_metric(_metric_yes_recall, bootstrap_seed + 4)
        boot_dict["delta_no_recall_pp"] = _boot_metric(_metric_no_recall, bootstrap_seed + 5)

    return {
        "n_paired_items": len(pairs),
        "n_paired_clusters": n_clusters,
        "native_wins": w_nat,
        "native_losses": l_nat,
        "native_ties": t_nat,
        "native_net_wins": w_nat - l_nat,
        "format_normalized_wins": w_norm,
        "format_normalized_losses": l_norm,
        "format_normalized_ties": t_norm,
        "format_normalized_net_wins": w_norm - l_norm,
        "cluster_wins": cw,
        "cluster_losses": cl,
        "cluster_ties": ct,
        "cluster_net_wins": cw - cl,
        "leave_one_cluster_out_native": et.leave_one_cluster_out(ft_flat, _metric_native_acc, base_records=base_flat),
        "paired_bootstrap_95ci": boot_dict,
    }


def compute_external_paired_comparison(
    base_records: list[dict[str, Any]],
    ft_records: list[dict[str, Any]],
    *,
    suite: str,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 42,
    base_meta: dict[str, Any] | None = None,
    ft_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Paired Base->FT comparison on ERQA or RoboSpatial-Home VQA (strict suite/source/gold/cluster alignment)."""
    norm_suite = assert_allowed_external_suite(suite)
    if norm_suite == "all":
        raise ValueError("compute_external_paired_comparison requires a single suite ('erqa' or 'robospatial_home')")

    if base_meta is not None and ft_meta is not None:
        for meta_key in ("data_source", "is_official_pinned_eval"):
            bv = base_meta.get(meta_key)
            fv = ft_meta.get(meta_key)
            if bv is not None and fv is not None and bv != fv:
                raise ValueError(
                    f"Refusing mismatched paired comparison on {norm_suite}: "
                    f"{meta_key} mismatch"
                )

    base_map: dict[str, dict[str, Any]] = {}
    for r in base_records:
        iid = str(r["id"])
        if iid in base_map:
            raise ValueError(f"Duplicate item id {iid!r} in base_records")
        if r.get("suite") is not None and str(r["suite"]).strip().lower() != norm_suite:
            raise ValueError(f"Base item {iid!r} has suite=mismatch, expected {norm_suite!r}")
        base_map[iid] = r

    ft_map: dict[str, dict[str, Any]] = {}
    for r in ft_records:
        iid = str(r["id"])
        if iid in ft_map:
            raise ValueError(f"Duplicate item id {iid!r} in ft_records")
        if r.get("suite") is not None and str(r["suite"]).strip().lower() != norm_suite:
            raise ValueError(f"FT item {iid!r} has suite=mismatch, expected {norm_suite!r}")
        ft_map[iid] = r

    all_ids = sorted(set(base_map) | set(ft_map))
    if not all_ids:
        raise ValueError("No records supplied for external paired comparison")

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    n_miss_b = 0
    n_miss_f = 0
    for iid in all_ids:
        br = base_map.get(iid)
        fr = ft_map.get(iid)
        if br is not None and fr is not None:
            for meta_key in ("data_source", "is_official_pinned_eval"):
                bv = br.get(meta_key)
                fv = fr.get(meta_key)
                if (bv is not None or fv is not None) and bv != fv:
                    raise ValueError(
                        f"Paired item {iid!r} provenance mismatch: {meta_key}"
                    )
            b_gold = str(br.get("gold_answer") or "").strip().lower()
            f_gold = str(fr.get("gold_answer") or "").strip().lower()
            if b_gold != f_gold:
                raise ValueError(f"gold_answer mismatch item={iid!r}")
            b_cl = et._cluster_key(br)
            f_cl = et._cluster_key(fr)
            if b_cl != f_cl:
                raise ValueError(f"cluster_id mismatch item={iid!r}")
        if br is None:
            assert fr is not None
            br = _make_missing_external_failure(fr)
            n_miss_b += 1
        if fr is None:
            fr = _make_missing_external_failure(br)
            n_miss_f += 1
        pairs.append((br, fr))

    overall = _paired_slice_stats(
        pairs,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        include_no_recall=(norm_suite == "robospatial_home"),
    )

    endpoints: dict[str, Any] = {}
    if norm_suite == "erqa":
        for idx, pcat in enumerate(ERQA_PRIMARY_CATEGORIES):
            sub = [p for p in pairs if str(p[1].get("category", "")) == pcat]
            endpoints[pcat] = _paired_slice_stats(
                sub, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed + 100 + idx
            )
        sub_short = [p for p in pairs if bool(p[1].get("in_short_context_stratum", False))]
        endpoints["le_3072_tokens"] = _paired_slice_stats(
            sub_short, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed + 110
        )
    else:
        sub_cfg = [p for p in pairs if str(p[1].get("category", "")).lower() == "configuration"]
        sub_lr = [p for p in sub_cfg if bool(p[1].get("is_left_right_question", False))]
        sub_comp = [p for p in pairs if str(p[1].get("category", "")).lower() == "compatibility"]
        endpoints["configuration"] = _paired_slice_stats(
            sub_cfg,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + 100,
            include_no_recall=True,
        )
        endpoints["configuration_left_right"] = _paired_slice_stats(
            sub_lr,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + 101,
            include_no_recall=True,
        )
        endpoints["compatibility"] = _paired_slice_stats(
            sub_comp,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + 102,
            include_no_recall=True,
        )

    return {
        "suite": norm_suite,
        "n_missing_base": n_miss_b,
        "n_missing_ft": n_miss_f,
        "overall": overall,
        "endpoints": endpoints,
    }


# ---------------------------------------------------------------------------
# Zero-Leakage Overlap & Provenance Audit (RGB SHA-256 + dHash + Q-Hash)
# ---------------------------------------------------------------------------
def _extract_reference_fingerprints(
    manifest_path: Path,
) -> tuple[set[str], list[tuple[int, str]], set[str], int, int]:
    """Read reference JSONL (full rows OR hash-only sealed manifests) into fingerprint sets."""
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"Reference manifest not found: {path}")

    exact_shas: set[str] = set()
    dhashes: list[tuple[int, str]] = []
    q_shas: set[str] = set()
    n_rows = 0
    n_unresolved_imgs = 0

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            n_rows += 1
            rid = str(row.get("id") or f"ref_{n_rows}")

            # Hash-only precomputed fields (supports sealed YCB-V hash-only audits!)
            for h_key in ("decoded_rgb_sha256", "image_sha256"):
                val = row.get(h_key)
                if isinstance(val, str) and val.strip():
                    exact_shas.add(val.strip().lower())
            if isinstance(row.get("image_hashes"), list):
                for hv in row["image_hashes"]:
                    if isinstance(hv, str) and hv.strip():
                        exact_shas.add(hv.strip().lower())
            if row.get("dhash_64") is not None:
                dhashes.append((int(row["dhash_64"]), rid))
            if isinstance(row.get("dhashes_64"), list):
                for dv in row["dhashes_64"]:
                    dhashes.append((int(dv), rid))

            # Optional direct image loading when local images are present
            raw_imgs = row.get("images")
            if raw_imgs is None and row.get("image") is not None:
                raw_imgs = [row["image"]]
            if isinstance(raw_imgs, list):
                for im_entry in raw_imgs:
                    try:
                        img = _load_rgb_any(im_entry, base_dir=path.parent)
                    except (FileNotFoundError, OSError, ValueError):
                        n_unresolved_imgs += 1
                        continue
                    exact_shas.add(decoded_rgb_sha256(img))
                    dhashes.append((compute_dhash64(img), rid))

            # Question hash (precomputed OR computed from text without ever storing/printing text)
            if isinstance(row.get("norm_question_sha256"), str) and row["norm_question_sha256"].strip():
                q_shas.add(row["norm_question_sha256"].strip().lower())
            elif row.get("question"):
                q_shas.add(normalized_question_sha256(str(row["question"])))

    return exact_shas, dhashes, q_shas, n_rows, n_unresolved_imgs


def audit_external_overlap(
    external_rows: list[dict[str, Any]],
    reference_manifests: dict[str, Path],
    *,
    near_match_max_hamming: int = 4,
) -> dict[str, Any]:
    """Audit exact decoded-RGB SHA-256, dHash near-match, and normalized-question overlap without printing test text.

    Fails closed (`zero_overlap_passed=False`) whenever external rows or reference manifests contain 0 comparable items.
    """
    ext_rgb_shas: list[tuple[str, str]] = []
    ext_dhashes: list[tuple[int, str]] = []
    ext_q_shas: list[tuple[str, str]] = []
    unresolved_external_provenance = 0

    for row in external_rows:
        eid = str(row["id"])
        raw_imgs = row.get("images")
        imgs = list(raw_imgs) if raw_imgs is not None else []
        raw_hashes = row.get("image_hashes")
        hash_list = list(raw_hashes) if raw_hashes is not None else []
        raw_dhashes = row.get("dhashes_64")
        dhash_list = list(raw_dhashes) if raw_dhashes is not None else []
        if row.get("dhash_64") is not None:
            dhash_list.append(int(row["dhash_64"]))

        has_single_sha = isinstance(row.get("decoded_rgb_sha256"), str) and bool(row["decoded_rgb_sha256"].strip())
        if not imgs and not hash_list and not has_single_sha and not dhash_list:
            unresolved_external_provenance += 1

        for img in imgs:
            ext_rgb_shas.append((decoded_rgb_sha256(img), eid))
            ext_dhashes.append((compute_dhash64(img), eid))
        if not imgs:
            if has_single_sha:
                ext_rgb_shas.append((str(row["decoded_rgb_sha256"]).strip().lower(), eid))
            for hv in hash_list:
                ext_rgb_shas.append((str(hv).strip().lower(), eid))
            for dv in dhash_list:
                ext_dhashes.append((int(dv), eid))

        if row.get("norm_question_sha256"):
            ext_q_shas.append((str(row["norm_question_sha256"]).strip().lower(), eid))
        elif row.get("question"):
            ext_q_shas.append((normalized_question_sha256(str(row["question"])), eid))

    fail_reasons: list[str] = []
    if len(external_rows) == 0 or (len(ext_rgb_shas) == 0 and len(ext_dhashes) == 0 and len(ext_q_shas) == 0):
        fail_reasons.append("empty_external_comparable_items")
    if len(reference_manifests) == 0:
        fail_reasons.append("no_reference_manifests")

    per_manifest: dict[str, Any] = {}
    total_exact_rgb = 0
    total_near_rgb = 0
    total_q_matches = 0

    for label, m_path in sorted(reference_manifests.items()):
        ref_shas, ref_dhashes, ref_q_shas, n_ref_rows, n_unres = _extract_reference_fingerprints(m_path)
        n_ref_comparable = len(ref_shas) + len(ref_dhashes) + len(ref_q_shas)
        if n_ref_rows == 0 or n_ref_comparable == 0:
            fail_reasons.append(f"empty_reference_manifest:{label}")

        exact_ids = sorted({eid for sha, eid in ext_rgb_shas if sha in ref_shas})
        near_ids: set[str] = set()
        if ref_dhashes and ext_dhashes:
            for dh_ext, eid in ext_dhashes:
                for dh_ref, _rid in ref_dhashes:
                    if hamming_distance64(dh_ext, dh_ref) <= near_match_max_hamming:
                        near_ids.add(eid)
                        break
        q_ids = sorted({eid for qh, eid in ext_q_shas if qh in ref_q_shas})

        total_exact_rgb += len(exact_ids)
        total_near_rgb += len(near_ids)
        total_q_matches += len(q_ids)
        per_manifest[label] = {
            "manifest_path": str(m_path),
            "n_reference_rows": n_ref_rows,
            "n_reference_rgb_hashes": len(ref_shas),
            "n_reference_dhashes": len(ref_dhashes),
            "n_reference_question_hashes": len(ref_q_shas),
            "unresolved_reference_images": n_unres,
            "exact_rgb_match_count": len(exact_ids),
            "near_rgb_match_count": len(near_ids),
            "normalized_question_match_count": len(q_ids),
        }

    zero_overlap = (
        (len(fail_reasons) == 0) and (total_exact_rgb == 0) and (total_near_rgb == 0) and (total_q_matches == 0)
    )
    return {
        "schema_version": "v5-external-overlap-audit",
        "n_external_rows": len(external_rows),
        "n_external_images": len(ext_rgb_shas),
        "n_external_dhashes": len(ext_dhashes),
        "near_match_max_hamming": near_match_max_hamming,
        "unresolved_external_provenance_count": unresolved_external_provenance,
        "total_exact_rgb_matches": total_exact_rgb,
        "total_near_rgb_matches": total_near_rgb,
        "total_normalized_question_matches": total_q_matches,
        "audit_failure_reasons": fail_reasons,
        "zero_overlap_passed": zero_overlap,
        "declared_claim": (
            "No robot-benchmark examples were used for TRACE training or model selection "
            "(external transfer with declared source lineage)."
        ),
        "per_reference_manifest": per_manifest,
    }


def parse_overlap_manifest_specs(specs: list[str] | None) -> dict[str, Path]:
    """Parse repeatable `NAME=PATH` CLI specifications for pre-eval overlap auditing."""
    manifests: dict[str, Path] = {}
    for raw in specs or []:
        if "=" not in raw:
            raise ValueError(f"Invalid --external-overlap-manifest spec {raw!r}; expected NAME=PATH")
        name, raw_path = raw.split("=", 1)
        name = name.strip()
        raw_path = raw_path.strip()
        if not name or not raw_path:
            raise ValueError(f"Invalid --external-overlap-manifest spec {raw!r}; NAME and PATH must be non-empty")
        if name in manifests:
            raise ValueError(f"Duplicate overlap manifest label {name!r}")
        manifests[name] = Path(raw_path)
    return manifests


# ---------------------------------------------------------------------------
# Synthetic Zero-Contamination Fixtures (For Dec 3 CPU & B200 Timing Checks!)
# ---------------------------------------------------------------------------
def build_synthetic_erqa_fixtures(output_dir: Path) -> Path:
    """Build synthetic zero-contamination ERQA fixtures matching 1-img empty indices through 16-img interleaved shape."""
    out_dir = Path(output_dir)
    img_dir = out_dir / "erqa_synth_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    def _mk_img(name: str, rgb: tuple[int, int, int]) -> str:
        p = img_dir / f"{name}.png"
        Image.new("RGB", (128, 96), rgb).save(p, format="PNG")
        return p.relative_to(out_dir).as_posix()

    rows: list[dict[str, Any]] = []
    # 1. Single-image empty visual_indices across categories (including Spatial Reasoning)
    single_specs = [
        ("synth_erqa_01", "Spatial Reasoning", "A", (210, 60, 60)),
        ("synth_erqa_02", "Spatial Reasoning", "B", (60, 210, 60)),
        ("synth_erqa_03", "State Estimation", "C", (60, 60, 210)),
        ("synth_erqa_04", "Action Reasoning", "D", (210, 210, 60)),
        ("synth_erqa_05", "Task Reasoning", "A", (210, 60, 210)),
        ("synth_erqa_06", "Pointing", "B", (60, 210, 210)),
        ("synth_erqa_07", "Other", "C", (150, 150, 150)),
    ]
    for iid, cat, ans, rgb in single_specs:
        rel = _mk_img(iid, rgb)
        rows.append(
            {
                "id": iid,
                "question_type": cat,
                "images": [rel],
                "visual_indices": [],
                "question": (
                    f"Synthetic fixture {iid}: Which option best describes the tabletop block? "
                    "A. Red  B. Green  C. Blue  D. Yellow\n"
                    "Please answer directly with only the letter of the correct option and nothing else."
                ),
                "answer": ans,
            }
        )

    # 2. Multi-image interleaved (2, 4, and 16 images!) matching exact ERQA character-offset interleaving
    for idx, (iid, cat, n_img, ans) in enumerate(
        [
            ("synth_erqa_mv_2img", "Multi-view Reasoning", 2, "B"),
            ("synth_erqa_mv_4img", "Multi-view Reasoning", 4, "C"),
            ("synth_erqa_traj_16img", "Trajectory Reasoning", 16, "D"),
        ]
    ):
        rels = [
            _mk_img(f"{iid}_f{j:02d}", ((40 + j * 13) % 255, (90 + idx * 50) % 255, (200 - j * 9) % 255))
            for j in range(n_img)
        ]
        parts: list[str] = []
        v_indices: list[int] = []
        cur = 0
        for j in range(n_img):
            seg = f"Frame {j + 1}: "
            parts.append(seg)
            cur += len(seg)
            v_indices.append(cur)
            sep = " "
            parts.append(sep)
            cur += len(sep)
        parts.append(
            "Which trajectory step places the block on the mat? A. Step 1  B. Step 2  C. Step 3  D. Step 4\n"
            "Please answer directly with only the letter of the correct option and nothing else."
        )
        rows.append(
            {
                "id": iid,
                "question_type": cat,
                "images": rels,
                "visual_indices": v_indices,
                "question": "".join(parts),
                "answer": ans,
            }
        )

    jsonl_path = out_dir / "synthetic_erqa_fixtures.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return jsonl_path


def build_synthetic_robospatial_home_fixtures(output_dir: Path) -> Path:
    """Build synthetic zero-contamination RoboSpatial-Home VQA fixtures (shared RGBs, left/right, depth/mask decoy)."""
    out_dir = Path(output_dir)
    img_dir = out_dir / "home_synth_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    shared_imgs: list[str] = []
    for s in range(4):
        p = img_dir / f"scene_{s:02d}.png"
        Image.new("RGB", (128, 96), (50 + s * 45, 110, 210 - s * 35)).save(p, format="PNG")
        shared_imgs.append(p.relative_to(out_dir).as_posix())

    decoy_depth = img_dir / "decoy_depth.png"
    Image.new("RGB", (128, 96), (0, 0, 0)).save(decoy_depth, format="PNG")
    decoy_rel = decoy_depth.relative_to(out_dir).as_posix()

    rows: list[dict[str, Any]] = [
        # Configuration — whole-word left/right + non-left/right (including false-friend "upright"!)
        {
            "id": "synth_home_cfg_01",
            "category": "configuration",
            "img": shared_imgs[0],
            "depth_image": decoy_rel,
            "mask": decoy_rel,
            "question": "Is the mug to the left of the bowl? Answer Yes or No.",
            "answer": "yes",
        },
        {
            "id": "synth_home_cfg_02",
            "category": "configuration",
            "img": shared_imgs[0],  # Shared RGB with cfg_01!
            "depth_image": decoy_rel,
            "question": "Is the bottle to the right of the bowl? Answer Yes or No.",
            "answer": "no",
        },
        {
            "id": "synth_home_cfg_03",
            "category": "configuration",
            "img": shared_imgs[1],
            "question": "Is the bottle standing upright on the counter? Answer Yes or No.",  # False-friend "upright"!
            "answer": "yes",
        },
        {
            "id": "synth_home_cfg_04",
            "category": "configuration",
            "img": shared_imgs[2],
            "question": "Is the plate in front of the toaster? Answer Yes or No.",
            "answer": "no",
        },
        # Compatibility — imbalanced Yes/No to verify BOTH Yes recall AND No recall!
        {
            "id": "synth_home_comp_01",
            "category": "compatibility",
            "img": shared_imgs[1],
            "question": "Can the cup fit inside the tray? Answer Yes or No.",
            "answer": "yes",
        },
        {
            "id": "synth_home_comp_02",
            "category": "compatibility",
            "img": shared_imgs[2],
            "question": "Can the bowl rest on the coaster? Answer Yes or No.",
            "answer": "yes",
        },
        {
            "id": "synth_home_comp_03",
            "category": "compatibility",
            "img": shared_imgs[3],
            "question": "Can the skillet fit inside the teacup? Answer Yes or No.",
            "answer": "no",
        },
        # Context row MUST be automatically skipped by normalize_robospatial_home_row!
        {
            "id": "synth_home_ctx_skip",
            "category": "context",
            "img": shared_imgs[3],
            "question": "Point to the free space on the desk.",
            "answer": "[(0.5, 0.5)]",
        },
    ]

    jsonl_path = out_dir / "synthetic_home_vqa_fixtures.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return jsonl_path


# ---------------------------------------------------------------------------
# Entry Points for Direct CLI AND eval_trace.py --external-suite Hook
# ---------------------------------------------------------------------------
def _extract_external_records_and_meta(path: Path, suite: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    top_meta: dict[str, Any] = {
        "data_source": data.get("data_source"),
        "is_official_pinned_eval": data.get("is_official_pinned_eval"),
    }
    if "suites" in data and suite in data["suites"]:
        s_obj = data["suites"][suite]
        s_metrics = s_obj.get("metrics") or {}
        meta = {
            "data_source": s_metrics.get("data_source", top_meta["data_source"]),
            "is_official_pinned_eval": s_metrics.get("is_official_pinned_eval", top_meta["is_official_pinned_eval"]),
        }
        return list(s_obj.get("records") or []), meta
    if "records" in data:
        return list(data["records"]), top_meta
    raise ValueError(f"Could not locate {suite!r} records in {path}")


def _parse_seed_list(seeds: str | list[int] | tuple[int, ...] | None, fallback_seed: int) -> list[int]:
    """Parse a comma-separated string or integer sequence of unique seeds, preserving order."""
    if seeds is None:
        return [int(fallback_seed)]
    if isinstance(seeds, str):
        parsed = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    else:
        parsed = [int(s) for s in seeds]
    if not parsed:
        raise ValueError(f"Invalid empty seeds specification: {seeds!r}")
    if len(parsed) != len(set(parsed)):
        raise ValueError(f"Duplicate seed in seeds specification: {parsed!r}")
    return parsed


def _extract_external_seed_records_and_meta(
    path: Path, suite: str
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    explicit_seed = data.get("seed") is not None
    top_meta: dict[str, Any] = {
        "data_source": data.get("data_source"),
        "is_official_pinned_eval": data.get("is_official_pinned_eval"),
        "explicit_seed": explicit_seed,
    }
    if "suites" in data and suite in data["suites"]:
        s_obj = data["suites"][suite]
        s_metrics = s_obj.get("metrics") or {}
        meta = {
            "data_source": s_metrics.get("data_source", top_meta["data_source"]),
            "is_official_pinned_eval": s_metrics.get("is_official_pinned_eval", top_meta["is_official_pinned_eval"]),
            "explicit_seed": explicit_seed or (s_obj.get("seed") is not None),
        }
        psr = s_obj.get("per_seed_records")
        if isinstance(psr, dict) and psr:
            return {str(k): list(v) for k, v in psr.items()}, meta
        sk = str(s_obj.get("seed", data.get("seed", 42)))
        return {sk: list(s_obj.get("records") or [])}, meta
    if isinstance(data.get("per_seed_records"), dict) and data["per_seed_records"]:
        return {str(k): list(v) for k, v in data["per_seed_records"].items()}, top_meta
    if "records" in data:
        return {str(data.get("seed", 42)): list(data["records"])}, top_meta
    raise ValueError(f"Could not locate {suite!r} records in {path}")


def _summarize_multiseed_external_paired(per_seed_paired: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate mean/sample-std/min/max and sign checks of paired headline deltas across ALL seeds."""
    metric_keys = (
        "delta_native_acc_pp",
        "delta_format_normalized_acc_pp",
        "delta_format_valid_rate_pp",
        "delta_unwanted_abstention_rate_pp",
    )
    out: dict[str, dict[str, Any]] = {}
    for mk in metric_keys:
        vals: list[float] = []
        ci_lows: list[float] = []
        for entry in per_seed_paired.values():
            scope = entry.get("overall") if isinstance(entry.get("overall"), dict) else entry
            blk = (scope.get("paired_bootstrap_95ci") or {}).get(mk) or {}
            pt = blk.get("point")
            if isinstance(pt, (int, float)) and not isinstance(pt, bool):
                vals.append(float(pt))
            cl = blk.get("ci_low")
            if isinstance(cl, (int, float)) and not isinstance(cl, bool):
                ci_lows.append(float(cl))
        if len(vals) == len(per_seed_paired) and vals:
            mean = sum(vals) / len(vals)
            var = sum((x - mean) ** 2 for x in vals) / max(len(vals) - 1, 1) if len(vals) > 1 else 0.0
            out[mk] = {
                "mean": round(mean, 3),
                "std": round(math.sqrt(var), 3),
                "min": round(min(vals), 3),
                "max": round(max(vals), 3),
                "all_seeds_non_negative": all(x >= -1e-9 for x in vals),
                "all_seeds_positive": all(x > 0.0 for x in vals),
                "all_seeds_ci95_low_gt_0": len(ci_lows) == len(per_seed_paired) and all(c > 0.0 for c in ci_lows),
            }
    return out


def run_external_suite_cli_flow(
    *,
    suite: str,
    model_path: str | None = None,
    adapter_path: str | None = None,
    processor_path: str | None = None,
    processor_revision: str | None = None,
    expected_soft_tokens: int = DEFAULT_EXTERNAL_SOFT_TOKENS,
    override_soft_tokens: bool = False,
    fixture_jsonl: Path | None = None,
    erqa_fixture_jsonl: Path | None = None,
    home_fixture_jsonl: Path | None = None,
    use_synthetic_fixtures: bool = False,
    synthetic_fixture_dir: Path | None = None,
    overlap_manifests: dict[str, Path] | None = None,
    seed: int = 42,
    seeds: str | list[int] | tuple[int, ...] | None = None,
    do_sample: bool = False,
    cache_dir: str | None = None,
    revision: str | None = None,
    adapter_revision: str | None = None,
    adapter_lambda: float | None = None,
    token: str | bool | None = None,
    max_new_tokens: int = DEFAULT_EXTERNAL_MAX_NEW_TOKENS,
    token_envelope: int = DEFAULT_EXTERNAL_TOKEN_ENVELOPE,
    bootstrap_samples: int = 2000,
    compare_base_json: Path | None = None,
    compare_ft_json: Path | None = None,
    model_and_processor: tuple[Any, Any] | None = None,
    emit_stdout: bool = True,
    output_json: Path,
) -> dict[str, Any]:
    """Execute Stage A companion robot suite evaluation OR offline Base->FT paired comparison."""
    norm_suite = assert_allowed_external_suite(suite)
    target_suites = ("erqa", "robospatial_home") if norm_suite == "all" else (norm_suite,)
    seed_list = _parse_seed_list(seeds, seed)
    first_seed = seed_list[0]

    if compare_base_json is not None and compare_ft_json is not None:
        paired_out: dict[str, Any] = {
            "schema_version": "v5-external-robot-paired-comparison",
            "base_report": str(compare_base_json),
            "ft_report": str(compare_ft_json),
            "suites": {},
        }
        for s_name in target_suites:
            b_by_seed, b_meta = _extract_external_seed_records_and_meta(compare_base_json, s_name)
            f_by_seed, f_meta = _extract_external_seed_records_and_meta(compare_ft_json, s_name)
            if len(b_by_seed) == 1 and len(f_by_seed) == 1:
                b_sk = next(iter(b_by_seed.keys()))
                f_sk = next(iter(f_by_seed.keys()))
                if b_meta.get("explicit_seed") and f_meta.get("explicit_seed") and b_sk != f_sk:
                    raise ValueError(f"Seed mismatch on {s_name}: base={b_sk!r} != ft={f_sk!r}")
                b_recs = b_by_seed[b_sk]
                f_recs = f_by_seed[f_sk]
                paired_out["suites"][s_name] = compute_external_paired_comparison(
                    b_recs,
                    f_recs,
                    suite=s_name,
                    bootstrap_samples=bootstrap_samples,
                    bootstrap_seed=first_seed,
                    base_meta=b_meta,
                    ft_meta=f_meta,
                )
            else:
                if set(b_by_seed.keys()) != set(f_by_seed.keys()):
                    raise ValueError(
                        f"Seed set mismatch on {s_name}: base={sorted(b_by_seed)}, ft={sorted(f_by_seed)}"
                    )
                ordered_keys = sorted(b_by_seed.keys(), key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
                per_seed_paired: dict[str, dict[str, Any]] = {}
                for sk in ordered_keys:
                    b_seed_int = int(sk) if sk.isdigit() else first_seed
                    per_seed_paired[sk] = compute_external_paired_comparison(
                        b_by_seed[sk],
                        f_by_seed[sk],
                        suite=s_name,
                        bootstrap_samples=bootstrap_samples,
                        bootstrap_seed=b_seed_int,
                        base_meta=b_meta,
                        ft_meta=f_meta,
                    )
                primary = dict(per_seed_paired[ordered_keys[0]])
                primary["summary_scope"] = "multiseed_all_seeds"
                primary["primary_seed"] = ordered_keys[0]
                primary["seeds"] = ordered_keys
                primary["per_seed"] = per_seed_paired
                primary["aggregate_paired"] = _summarize_multiseed_external_paired(per_seed_paired)
                paired_out["suites"][s_name] = primary
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(paired_out, indent=2) + "\n", encoding="utf-8")
        if emit_stdout:
            sys.stdout.write(json.dumps(paired_out, indent=2) + "\n")
        return paired_out

    if not model_path and model_and_processor is None:
        raise ValueError("--external-suite evaluation requires --model (or --external-compare-base/ft-json)")

    any_local_fixture = bool(
        fixture_jsonl is not None or erqa_fixture_jsonl is not None or home_fixture_jsonl is not None
    )
    if norm_suite == "all" and fixture_jsonl is not None:
        raise ValueError(
            "Ambiguous --fixture-jsonl with --external-suite all; pass --erqa-fixture-jsonl and --home-fixture-jsonl."
        )
    any_fixture_mode = bool(use_synthetic_fixtures or any_local_fixture)
    data_source = (
        "synthetic_fixture"
        if use_synthetic_fixtures
        else ("local_fixture" if any_local_fixture else "official_pinned_hf")
    )
    is_official_pinned_eval = data_source == "official_pinned_hf"

    if is_official_pinned_eval and int(token_envelope) > DEFAULT_EXTERNAL_TOKEN_ENVELOPE:
        raise ValueError(
            f"Official pinned external evaluation forbids token_envelope={token_envelope} > "
            f"{DEFAULT_EXTERNAL_TOKEN_ENVELOPE}."
        )

    suite_rows: dict[str, list[dict[str, Any]]] = {}
    fixture_sources: dict[str, str] = {}
    for s_name in target_suites:
        if use_synthetic_fixtures:
            s_dir = synthetic_fixture_dir or (output_json.parent / "synthetic_external_fixtures")
            fx = (
                build_synthetic_erqa_fixtures(s_dir)
                if s_name == "erqa"
                else build_synthetic_robospatial_home_fixtures(s_dir)
            )
            fixture_sources[s_name] = str(fx)
            suite_rows[s_name] = load_external_fixture_jsonl(s_name, fx)
        elif any_fixture_mode:
            fx = (
                (erqa_fixture_jsonl or (fixture_jsonl if norm_suite == "erqa" else None))
                if s_name == "erqa"
                else (home_fixture_jsonl or (fixture_jsonl if norm_suite == "robospatial_home" else None))
            )
            if fx is None:
                raise ValueError(
                    f"Fixture mode is active, but no local fixture JSONL was provided for requested suite {s_name!r}; "
                    "refusing to fall through to sealed HuggingFace datasets!"
                )
            fixture_sources[s_name] = str(fx)
            suite_rows[s_name] = load_external_fixture_jsonl(s_name, fx)
        elif s_name == "erqa":
            suite_rows[s_name] = load_pinned_erqa_dataset(cache_dir=cache_dir, token=token)
        else:
            suite_rows[s_name] = load_pinned_robospatial_home_dataset(cache_dir=cache_dir, token=token)

    overlap_reports: dict[str, Any] | None = None
    if overlap_manifests:
        overlap_reports = {
            s_name: audit_external_overlap(suite_rows[s_name], overlap_manifests) for s_name in target_suites
        }

    if model_and_processor is not None:
        model, processor = model_and_processor
    else:
        assert model_path is not None
        load_extra: dict[str, Any] = {}
        if revision is not None:
            load_extra["revision"] = revision
        if adapter_revision is not None:
            load_extra["adapter_revision"] = adapter_revision
        if adapter_lambda is not None:
            load_extra["adapter_lambda"] = adapter_lambda
        if processor_revision is not None:
            load_extra["processor_revision"] = processor_revision
        if token is not None:
            load_extra["token"] = token
        model, processor = et.load_model_and_processor(
            model_path,
            adapter_path,
            processor_path=processor_path,
            expected_soft_tokens=expected_soft_tokens,
            override_soft_tokens=override_soft_tokens,
            **load_extra,
        )

    payload: dict[str, Any] = {
        "schema_version": "v5-external-robot-companion-suite",
        "model": model_path,
        "model_revision": revision,
        "adapter": adapter_path,
        "adapter_revision": adapter_revision,
        "adapter_lambda": adapter_lambda,
        "processor": processor_path,
        "processor_revision": processor_revision,
        "expected_soft_tokens": expected_soft_tokens,
        "max_new_tokens": max_new_tokens,
        "token_envelope": token_envelope,
        "seed": first_seed,
        "seeds": list(seed_list),
        "do_sample": bool(do_sample),
        "cache_dir": cache_dir,
        "data_source": data_source,
        "is_official_pinned_eval": is_official_pinned_eval,
        "synthetic_fixtures": use_synthetic_fixtures,
        "fixture_sources": fixture_sources if fixture_sources else None,
        "pinned_benchmarks": (
            {s: EXTERNAL_ROBOT_BENCHMARKS[s] for s in target_suites} if is_official_pinned_eval else None
        ),
        "overlap_audit": overlap_reports,
        "suites": {},
    }
    for s_name in target_suites:
        per_seed_metrics: dict[str, dict[str, Any]] = {}
        per_seed_records: dict[str, list[dict[str, Any]]] = {}
        for s_val in seed_list:
            metrics, recs = run_external_suite(
                model,
                processor,
                suite_rows[s_name],
                suite=s_name,
                seed=s_val,
                do_sample=do_sample,
                max_new_tokens=max_new_tokens,
                token_envelope=token_envelope,
                bootstrap_samples=bootstrap_samples,
                data_source=data_source,
                is_official_pinned_eval=is_official_pinned_eval,
            )
            per_seed_metrics[str(s_val)] = metrics
            per_seed_records[str(s_val)] = recs
        suite_entry: dict[str, Any] = {
            "metrics": per_seed_metrics[str(first_seed)],
            "records": per_seed_records[str(first_seed)],
            "seeds": list(seed_list),
            "per_seed_metrics": per_seed_metrics,
            "per_seed_records": per_seed_records,
            "aggregate_metrics": et.aggregate_seed_metrics(per_seed_metrics),
        }
        payload["suites"][s_name] = suite_entry

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    compact = {
        **{k: v for k, v in payload.items() if k != "suites"},
        "suites": {
            s: {
                "metrics": v["metrics"],
                "seeds": v["seeds"],
                "aggregate_metrics": v["aggregate_metrics"],
            }
            for s, v in payload["suites"].items()
        },
    }
    if emit_stdout:
        sys.stdout.write(json.dumps(compact, indent=2) + "\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage A Companion Robot Benchmark Suite (ERQA 400 + RoboSpatial-Home VQA 228)."
    )
    parser.add_argument("--suite", required=True, help="External suite: 'erqa', 'robospatial_home', or 'all'.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--processor", default=None)
    parser.add_argument("--expected-soft-tokens", type=int, default=DEFAULT_EXTERNAL_SOFT_TOKENS)
    parser.add_argument("--override-soft-tokens", action="store_true")
    parser.add_argument("--fixture-jsonl", type=Path, default=None)
    parser.add_argument("--erqa-fixture-jsonl", type=Path, default=None)
    parser.add_argument("--home-fixture-jsonl", type=Path, default=None)
    parser.add_argument("--synthetic-fixtures", action="store_true")
    parser.add_argument(
        "--external-overlap-manifest",
        action="append",
        default=None,
        help="Repeatable NAME=PATH reference manifest for pre-eval RGB/dHash/question overlap audit.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated seeds (e.g. '42,43,44') run in a single model load; overrides --seed.",
    )
    parser.add_argument(
        "--do-sample",
        action="store_true",
        help="Enable Gemma 4 default sampling (temperature=1.0, top_p=0.95, top_k=64); default is greedy.",
    )
    parser.add_argument("--cache-dir", default=None, help="Optional HF datasets cache_dir for pinned suites.")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_EXTERNAL_MAX_NEW_TOKENS)
    parser.add_argument("--token-envelope", type=int, default=DEFAULT_EXTERNAL_TOKEN_ENVELOPE)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--compare-base-json", type=Path, default=None)
    parser.add_argument("--compare-ft-json", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    overlap_manifests = parse_overlap_manifest_specs(args.external_overlap_manifest)
    run_external_suite_cli_flow(
        suite=args.suite,
        model_path=args.model,
        adapter_path=args.adapter,
        processor_path=args.processor,
        expected_soft_tokens=args.expected_soft_tokens,
        override_soft_tokens=args.override_soft_tokens,
        fixture_jsonl=args.fixture_jsonl,
        erqa_fixture_jsonl=args.erqa_fixture_jsonl,
        home_fixture_jsonl=args.home_fixture_jsonl,
        use_synthetic_fixtures=args.synthetic_fixtures,
        overlap_manifests=overlap_manifests if overlap_manifests else None,
        seed=args.seed,
        seeds=args.seeds,
        do_sample=args.do_sample,
        cache_dir=args.cache_dir,
        max_new_tokens=args.max_new_tokens,
        token_envelope=args.token_envelope,
        bootstrap_samples=args.bootstrap_samples,
        compare_base_json=args.compare_base_json,
        compare_ft_json=args.compare_ft_json,
        output_json=args.output_json,
    )


if __name__ == "__main__":
    main()
