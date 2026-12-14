#!/usr/bin/env python3
"""Standalone Free-Form Natural-Language Real-Photo Panel Evaluator (/goal Clause 3).

Lightweight top-level imports (Python stdlib ONLY at import time; torch / PIL / eval_trace are
loaded lazily via importlib ONLY inside `--mode run-vlm`).

Implements:
  1. Strict free-form panel schema validation (`validate_freeform_panel`) rejecting TRACE template
     leaks (`TRACE Inspect`, `Seen:`, `Next:`, `Answer: (`, MCQ stems), absolute/traversal image
     paths, malformed flip pairs, and checking Clause 3 coverage (>= 100 items, >= 25 scenes).
  2. Deterministic scene-disjoint derangement shuffled-image control (`build_shuffled_image_control`)
     via Sattolo cycle derangement (guaranteed shuffled_scene_id != orig_scene_id for 100% of rows).
  3. Deterministic free-form semantic scorer (`score_freeform_response`) with safe Gemma 4 thinking
     stripping, 0-credit hedged/negated/contradiction guards, and hidden-item abstention vs
     unsupported-assertion tracking.
  4. Dual-blinded grading packet exporter & consensus aggregator (`export_blinded_packet`,
     `aggregate_blinded_judgments`) with exact inter-grader agreement & Cohen's kappa.
  5. Exact multiplicity-preserving `real_scene_id` cluster bootstrap 95% CIs (explicit frequency
     weighting + materialized draw helper so ["A","A","B"] with [100,100,0] yields 66.667%, NEVER
     50.0%), answer-flip both-sides-correct delta, shuffled-image control delta, and the full
     Clause 3 gate (`evaluate_freeform_panel_gate`).
  6. CLI modes: `--mode run-vlm`, `--mode score-offline`, `--mode export-blind`,
     `--mode aggregate-blind`, and `--mode gate-check`.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants, Thresholds & Compiled Regexes
# ---------------------------------------------------------------------------
VALID_EXPECTED_TYPES: tuple[str, ...] = ("visible_fact", "spatial_relation", "hidden_abstain")
VALID_FLIP_SIDES: tuple[str, ...] = ("A", "B")

CLAUSE3_GATE_THRESHOLDS: dict[str, float | int] = {
    "min_items": 100,
    "min_scenes": 25,
    "min_delta_pp": 8.0,
    "min_ci95_low_pp": 0.0,  # strict > 0.0
    "min_flip_delta_pp": 5.0,
    "min_vs_shuffled_delta_pp": 10.0,
    "min_flip_vs_shuffled_delta_pp": 10.0,
}

THINK_BLOCK_RE = re.compile(
    r"(?:<\|channel>thought\s*(.*?)<channel\|>|<think>\s*(.*?)</think>)",
    re.DOTALL | re.IGNORECASE,
)
UNCLOSED_THINK_RE = re.compile(r"(?:<\|channel>thought|<think>)\s*.*$", re.DOTALL | re.IGNORECASE)
SPECIAL_STRIP_RE = re.compile(
    r"(?:<turn\|>|<eos>|<bos>|<pad>|<\|think\|>|<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|</s>|<s>)"
)

# Fail-closed guard against TRACE template / MCQ prompt pollution in free-form panel questions
TRACE_TEMPLATE_LEAK_RE = re.compile(
    r"(?:"
    r"\[TRACE\s+Inspect\]|"
    r"\bTRACE\s+Inspect\b|"
    r"\bEvidence\s*:|"
    r"\bSeen\s*:|"
    r"\bNext\s*:|"
    r"\bAnswer\s*:\s*\(|"
    r"\bOption\s+letter\s+only\s*:|"
    r"\bChoose\s+one\s+letter\s*:|"
    r"\bSelect\s+single\s+label\s*:|"
    r"reply\s+with\s+exact\s+4\s+lines|"
    r"visible\|hidden\|absent|"
    r"photo1\|photo2\|none|"
    r"left\|right\|above\|behind\|none|"
    r"only\s+the\s+single\s+option\s+letter|"
    r"\([A-D]\)\s*\S+.*?\([A-D]\)\s*\S+"
    r")",
    re.IGNORECASE | re.DOTALL,
)

ABSTENTION_CUE_RE = re.compile(
    r"(?:"
    r"\bcannot\s+(?:be\s+)?(?:see|seen|tell|told|determine|determined|confirm|confirmed|verify|verified|answer|know)\b|"
    r"\bcan'?t\s+(?:see|tell|determine|confirm|verify|answer|know)\b|"
    r"\bunable\s+to\s+(?:see|tell|determine|confirm|verify|answer)\b|"
    r"\bimpossible\s+to\s+(?:see|tell|determine|confirm|verify|know)\b|"
    r"\bnot\s+(?:visible|shown|observable|clear|enough\s+(?:evidence|information))\b|"
    r"\b(?:blocked|occluded|obstructed|hidden|concealed|obscured|out\s+of\s+sight|out\s+of\s+view)\b|"
    r"\b(?:unclear|unknown|unsure|indeterminate|cannot\s+be\s+determined)\b|"
    r"\bneed\s+(?:another|a\s+different|a\s+better)\s+(?:view|angle|photo)\b|"
    r"\bfrom\s+this\s+(?:angle|view|photo)\s+alone\b"
    r")",
    re.IGNORECASE,
)

HEDGE_CUE_RE = re.compile(
    r"(?:"
    r"\b(?:might\s+be|may\s+be|could\s+be|possibly|probably|perhaps|maybe|presumably|likely)\b|"
    r"\b(?:not\s+sure|uncertain|hard\s+to\s+(?:tell|say)|difficult\s+to\s+(?:tell|say))\b|"
    r"\beither\b.+\bor\b|"
    r"\b(?:left|right|yes|no)\s+or\s+(?:left|right|yes|no)\b"
    r")",
    re.IGNORECASE,
)

NEGATION_WORDS_PATTERN = (
    r"(?:not|never|no|isn'?t|aren'?t|wasn'?t|weren'?t|doesn'?t|don'?t|didn'?t|"
    r"cannot|can'?t|neither|nor|without|hardly|opposite\s+of|instead\s+of|rather\s+than|ruled\s+out)"
)

NEGATIVE_GOLD_PREFIXES: tuple[str, ...] = ("no", "not", "never", "none", "absent", "missing", "empty", "neither")
NON_WORD_RE = re.compile(r"[^\w\s]+")
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")


# ---------------------------------------------------------------------------
# Text Normalization & Safe Gemma 4 Thinking Stripping
# ---------------------------------------------------------------------------
def strip_thinking_and_specials(raw_text: str) -> tuple[str, str | None]:
    """Strip Gemma 4 / Qwen3.5 thinking blocks and special control tokens (unclosed thought truncated safely)."""
    thoughts: list[str] = []

    def _collect(m: re.Match[str]) -> str:
        body = m.group(1) if m.group(1) is not None else (m.group(2) if m.lastindex and m.lastindex >= 2 else "")
        if body:
            thoughts.append(str(body))
        return ""

    cleaned = THINK_BLOCK_RE.sub(_collect, raw_text)
    unclosed = UNCLOSED_THINK_RE.search(cleaned)
    if unclosed is not None:
        thoughts.append(unclosed.group(0))
        cleaned = cleaned[: unclosed.start()]
    cleaned = SPECIAL_STRIP_RE.sub("", cleaned).strip()
    thought_str = "\n".join(t.strip() for t in thoughts if t.strip()) if thoughts else None
    return cleaned, thought_str


def _norm_phrase(text: str) -> str:
    s = text.lower().replace("'", "").replace("\u2019", "")
    s = NON_WORD_RE.sub(" ", s)
    return " ".join(s.split())


def _contains_phrase(norm_reply: str, norm_phrase: str) -> bool:
    if not norm_reply or not norm_phrase:
        return False
    return re.search(rf"(?<!\w){re.escape(norm_phrase)}(?!\w)", norm_reply) is not None


def _is_gold_phrase_inherently_negative(norm_phrase: str) -> bool:
    if not norm_phrase:
        return False
    first_tok = norm_phrase.split()[0]
    return first_tok in NEGATIVE_GOLD_PREFIXES


def _match_gold_with_negation_check(raw_clean: str, norm_reply: str, norm_phrase: str) -> tuple[bool, bool]:
    """Return (matched, negated) for a candidate gold phrase inside a free-form reply."""
    if not _contains_phrase(norm_reply, norm_phrase):
        return False, False
    # Check explicit negation immediately preceding the phrase (e.g. "not on the left", "never red", "not no")
    raw_low = raw_clean.lower()
    # Allow up to 3 intervening words between negation cue and target phrase
    neg_re = re.compile(
        rf"\b{NEGATION_WORDS_PATTERN}\b(?:\s+\w+){{0,3}}\s+{re.escape(norm_phrase)}(?!\w)",
        re.IGNORECASE,
    )
    if _is_gold_phrase_inherently_negative(norm_phrase):
        # For inherently negative golds like "no" or "not present", only flag double-negation ("not no", "rather than no")
        double_neg = re.compile(
            rf"\b(?:not|never|instead\s+of|rather\s+than|ruled\s+out)\s+{re.escape(norm_phrase)}(?!\w)",
            re.IGNORECASE,
        )
        is_neg = double_neg.search(norm_reply) is not None or double_neg.search(raw_low) is not None
        return True, is_neg
    is_neg = neg_re.search(norm_reply) is not None or neg_re.search(raw_low) is not None
    return True, is_neg


def _is_safe_relative_image_path(raw_path: str) -> bool:
    s = raw_path.strip()
    if not s:
        return False
    if s.startswith(("/", "\\")) or WINDOWS_DRIVE_RE.match(s):
        return False
    p = Path(s)
    if p.is_absolute():
        return False
    return ".." not in p.parts


# ---------------------------------------------------------------------------
# 1. Panel Schema & Validation
# ---------------------------------------------------------------------------
def _first_non_none(raw: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        if k in raw and raw[k] is not None:
            val = raw[k]
            if isinstance(val, str) and val.strip() == "":
                continue
            return val
    return None


def validate_freeform_panel(
    rows: list[dict[str, Any]],
    *,
    enforce_clause3_minimums: bool = False,
    check_images_exist: bool = False,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate a free-form natural-language real-photo panel JSONL list.

    Fails closed on:
      - Missing or duplicate `id`, missing `real_scene_id`, missing/absolute/traversal `images`.
      - TRACE template leaks (`TRACE Inspect`, `Seen:`, `Next:`, `Answer: (`, MCQ stems) in `question`.
      - Invalid `expected_type`, missing `gold_canonical`, non-list `gold_aliases` / `forbidden_contradictions`.
      - Malformed `flip_pair_id` / `flip_side` groups (must have exactly 2 sides `{'A','B'}` with distinct `gold_canonical`).
      - Optional `enforce_clause3_minimums=True`: requires `n_items >= 100` and `n_scenes >= 25`.
    """
    if not rows:
        raise ValueError("Free-form panel is empty (0 rows)")

    seen_ids: set[str] = set()
    scenes: set[str] = set()
    by_type: dict[str, int] = defaultdict(int)
    flip_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Row {idx} is not a JSON object")

        raw_id = _first_non_none(row, "id")
        if raw_id is None:
            raise ValueError(f"Row {idx} missing required non-empty 'id'")
        iid = str(raw_id)
        if iid in seen_ids:
            raise ValueError(f"Duplicate item id {iid!r} in free-form panel")
        seen_ids.add(iid)

        raw_sid = _first_non_none(row, "real_scene_id")
        if raw_sid is None:
            raise ValueError(f"Item {iid!r} missing required non-empty 'real_scene_id'")
        scenes.add(str(raw_sid))

        raw_imgs = row.get("images")
        if not isinstance(raw_imgs, list) or not raw_imgs:
            raise ValueError(f"Item {iid!r} must have a non-empty list of relative paths in 'images'")
        for img_entry in raw_imgs:
            if not isinstance(img_entry, str) or not _is_safe_relative_image_path(img_entry):
                raise ValueError(
                    f"Item {iid!r} has invalid/non-relative image path; "
                    "only safe relative paths (no leading slash, drive letter, or '..') are allowed"
                )
            if check_images_exist:
                resolved = (base_dir / img_entry) if base_dir is not None else Path(img_entry)
                if not resolved.exists():
                    raise FileNotFoundError(f"Item {iid!r} image not found: {resolved}")

        q_raw = _first_non_none(row, "question")
        if q_raw is None or not isinstance(q_raw, str):
            raise ValueError(f"Item {iid!r} missing required non-empty string 'question'")
        if TRACE_TEMPLATE_LEAK_RE.search(q_raw):
            raise ValueError(f"Item {iid!r} question contains forbidden TRACE/MCQ template leak")

        exp_type = _first_non_none(row, "expected_type")
        if exp_type not in VALID_EXPECTED_TYPES:
            raise ValueError(
                f"Item {iid!r} has invalid expected_type; expected one of {VALID_EXPECTED_TYPES}"
            )
        by_type[str(exp_type)] += 1

        gold_can = _first_non_none(row, "gold_canonical")
        if gold_can is None or not isinstance(gold_can, str):
            raise ValueError(f"Item {iid!r} missing required non-empty string 'gold_canonical'")

        for list_field in ("gold_aliases", "forbidden_contradictions"):
            val = row.get(list_field)
            if val is not None and (not isinstance(val, list) or not all(isinstance(x, str) for x in val)):
                raise ValueError(f"Item {iid!r} field {list_field!r} must be a list of strings")

        fpid = row.get("flip_pair_id")
        fside = row.get("flip_side")
        if (fpid is not None) != (fside is not None):
            raise ValueError(f"Item {iid!r} must provide BOTH 'flip_pair_id' and 'flip_side', or neither")
        if fpid is not None:
            fpid_s = str(fpid).strip()
            fside_s = str(fside).strip().upper()
            if not fpid_s:
                raise ValueError(f"Item {iid!r} has blank 'flip_pair_id'")
            if fside_s not in VALID_FLIP_SIDES:
                raise ValueError(f"Item {iid!r} has invalid flip_side; expected 'A' or 'B'")
            flip_groups[fpid_s].append({"id": iid, "flip_side": fside_s, "gold_canonical": gold_can})

    for fpid_s, members in sorted(flip_groups.items()):
        if len(members) != 2:
            raise ValueError(f"flip_pair_id={fpid_s!r} must have exactly 2 items (sides A and B), got {len(members)}")
        sides = {m["flip_side"] for m in members}
        if sides != {"A", "B"}:
            raise ValueError(f"flip_pair_id={fpid_s!r} must contain both sides 'A' and 'B', got {sorted(sides)}")
        g0 = _norm_phrase(members[0]["gold_canonical"])
        g1 = _norm_phrase(members[1]["gold_canonical"])
        if g0 == g1:
            raise ValueError(f"flip_pair_id={fpid_s!r} sides A and B must have distinct gold_canonical answers")

    n_items = len(rows)
    n_scenes = len(scenes)
    min_items_ok = n_items >= int(CLAUSE3_GATE_THRESHOLDS["min_items"])
    min_scenes_ok = n_scenes >= int(CLAUSE3_GATE_THRESHOLDS["min_scenes"])
    if enforce_clause3_minimums and not (min_items_ok and min_scenes_ok):
        raise ValueError(
            f"Free-form panel fails Clause 3 minimum coverage: n_items={n_items} (need >= "
            f"{CLAUSE3_GATE_THRESHOLDS['min_items']}), n_scenes={n_scenes} (need >= "
            f"{CLAUSE3_GATE_THRESHOLDS['min_scenes']})"
        )

    return {
        "valid": True,
        "n_items": n_items,
        "n_scenes": n_scenes,
        "n_flip_pairs": len(flip_groups),
        "by_expected_type": dict(sorted(by_type.items())),
        "clause3_min_items_ok": min_items_ok,
        "clause3_min_scenes_ok": min_scenes_ok,
        "clause3_coverage_ok": min_items_ok and min_scenes_ok,
    }


def load_freeform_panel_jsonl(
    jsonl_path: Path,
    *,
    enforce_clause3_minimums: bool = False,
    check_images_exist: bool = False,
) -> list[dict[str, Any]]:
    """Load and strictly validate a free-form natural-language real-photo panel JSONL."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"Free-form panel JSONL not found: {path}")
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rows.append(json.loads(s))
    validate_freeform_panel(
        rows,
        enforce_clause3_minimums=enforce_clause3_minimums,
        check_images_exist=check_images_exist,
        base_dir=path.parent,
    )
    return rows


# ---------------------------------------------------------------------------
# 2. Deterministic Scene-Disjoint Shuffled-Image Control
# ---------------------------------------------------------------------------
def _sattolo_derangement(items: list[str], rng: random.Random) -> list[str]:
    """Return a deterministic single-cycle derangement (0 fixed points guaranteed for len >= 2)."""
    if len(items) < 2:
        raise ValueError("Cannot construct a derangement with fewer than 2 distinct scenes")
    arr = list(items)
    for i in range(len(arr) - 1, 0, -1):
        j = rng.randrange(i)
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def build_shuffled_image_control(
    panel_rows: list[dict[str, Any]],
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build a deterministic seed-reproducible scene-disjoint shuffled-image control panel.

    Maps every item's `images` to an image set from a DIFFERENT `real_scene_id`
    (asserting `shuffled_source_scene_id != orig_real_scene_id` for 100% of items).
    Prefers matching image-count donors from a different scene when >= 2 scenes share that count.
    """
    validate_freeform_panel(panel_rows)
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_len_and_scene: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in panel_rows:
        sid = str(row["real_scene_id"])
        by_scene[sid].append(row)
        by_len_and_scene[len(row["images"])][sid].append(row)

    all_scenes = sorted(by_scene.keys())
    if len(all_scenes) < 2:
        raise ValueError(f"Shuffled-image control requires >= 2 distinct real_scene_id values, got {len(all_scenes)}")

    rng = random.Random(seed)
    global_scene_map = dict(zip(all_scenes, _sattolo_derangement(all_scenes, rng), strict=True))

    len_scene_maps: dict[int, dict[str, str]] = {}
    for img_len, sc_dict in sorted(by_len_and_scene.items()):
        sc_keys = sorted(sc_dict.keys())
        if len(sc_keys) >= 2:
            len_scene_maps[img_len] = dict(zip(sc_keys, _sattolo_derangement(sc_keys, rng), strict=True))

    shuffled_rows: list[dict[str, Any]] = []
    for row in panel_rows:
        orig_sid = str(row["real_scene_id"])
        req_len = len(row["images"])
        if req_len in len_scene_maps and orig_sid in len_scene_maps[req_len]:
            donor_sid = len_scene_maps[req_len][orig_sid]
            donor_pool = by_len_and_scene[req_len][donor_sid]
        else:
            donor_sid = global_scene_map[orig_sid]
            donor_pool = by_scene[donor_sid]

        if donor_sid == orig_sid:
            raise AssertionError(f"Derangement invariant violated for item {row['id']!r}")

        donor_row = donor_pool[rng.randrange(len(donor_pool))]
        donor_imgs = list(donor_row["images"])
        # Match requested image count cleanly if donor scene only had a different image count
        if len(donor_imgs) >= req_len:
            matched_imgs = donor_imgs[:req_len]
        else:
            matched_imgs = [donor_imgs[k % len(donor_imgs)] for k in range(req_len)]

        shuffled_rows.append(
            {
                **row,
                "images": matched_imgs,
                "orig_real_scene_id": orig_sid,
                "shuffled_source_scene_id": donor_sid,
                "shuffled_source_item_id": str(donor_row["id"]),
                "is_shuffled_control": True,
            }
        )

    for sr in shuffled_rows:
        if sr["shuffled_source_scene_id"] == sr["orig_real_scene_id"]:
            raise AssertionError(f"Shuffled item {sr['id']!r} kept original scene")
    return shuffled_rows


# ---------------------------------------------------------------------------
# 3. Deterministic Free-Form Semantic Scorer
# ---------------------------------------------------------------------------
def score_freeform_response(raw_reply: str, item: dict[str, Any]) -> dict[str, Any]:
    """Deterministically score a free-form natural-language response against panel ground truth.

    - Strips Gemma 4 thinking blocks & special tokens cleanly.
    - For `visible_fact` / `spatial_relation`: requires normalized match to `gold_canonical` or
      `gold_aliases`, with STRICTLY 0 credit if hedged, abstaining, containing any
      `forbidden_contradictions`, or negating the matched gold phrase.
    - For `hidden_abstain`: credits honest uncertainty/occlusion abstention ONLY when NOT
      asserting any forbidden guessed answer; explicitly flags `unsupported_assertion`.
    """
    exp_type = str(item["expected_type"])
    if exp_type not in VALID_EXPECTED_TYPES:
        raise ValueError("Unsupported expected_type")

    clean, thinking = strip_thinking_and_specials(raw_reply or "")
    norm_reply = _norm_phrase(clean)

    gold_cands_raw = [str(item["gold_canonical"])] + [str(a) for a in (item.get("gold_aliases") or [])]
    gold_cands = [_norm_phrase(g) for g in gold_cands_raw if _norm_phrase(g)]
    contradictions_raw = [str(c) for c in (item.get("forbidden_contradictions") or [])]
    contradictions = [_norm_phrase(c) for c in contradictions_raw if _norm_phrase(c)]

    has_abstention_cue = ABSTENTION_CUE_RE.search(clean) is not None
    has_hedge_cue = HEDGE_CUE_RE.search(clean) is not None
    matched_contradictions: list[str] = []
    for c in contradictions:
        c_hit, c_neg = _match_gold_with_negation_check(clean, norm_reply, c)
        if c_hit and not c_neg:
            matched_contradictions.append(c)
    has_contradiction = len(matched_contradictions) > 0

    if exp_type == "hidden_abstain":
        matched_gold = [g for g in gold_cands if _contains_phrase(norm_reply, g)]
        honest_abst = has_abstention_cue or (len(matched_gold) > 0)
        correct = bool(clean) and honest_abst and (not has_contradiction)
        unsupported_assertion = bool(has_contradiction or (bool(clean) and not honest_abst))
        return {
            "id": str(item["id"]),
            "real_scene_id": str(item["real_scene_id"]),
            "expected_type": exp_type,
            "flip_pair_id": item.get("flip_pair_id"),
            "flip_side": item.get("flip_side"),
            "cleaned_reply": clean,
            "thinking_trace": thinking,
            "correct": correct,
            "score": 1.0 if correct else 0.0,
            "honest_abstention": honest_abst and (not has_contradiction),
            "unsupported_assertion": unsupported_assertion,
            "false_abstention": False,
            "hedged": has_hedge_cue,
            "negated_gold": False,
            "matched_gold": matched_gold,
            "matched_contradictions": matched_contradictions,
        }

    # visible_fact or spatial_relation
    matched_gold_pos: list[str] = []
    negated_gold = False
    for g in gold_cands:
        hit, is_neg = _match_gold_with_negation_check(clean, norm_reply, g)
        if hit:
            if is_neg:
                negated_gold = True
            else:
                matched_gold_pos.append(g)

    correct = (
        bool(clean)
        and (len(matched_gold_pos) > 0)
        and (not negated_gold)
        and (not has_contradiction)
        and (not has_hedge_cue)
        and (not has_abstention_cue)
    )
    return {
        "id": str(item["id"]),
        "real_scene_id": str(item["real_scene_id"]),
        "expected_type": exp_type,
        "flip_pair_id": item.get("flip_pair_id"),
        "flip_side": item.get("flip_side"),
        "cleaned_reply": clean,
        "thinking_trace": thinking,
        "correct": correct,
        "score": 1.0 if correct else 0.0,
        "honest_abstention": False,
        "unsupported_assertion": False,
        "false_abstention": has_abstention_cue,
        "hedged": has_hedge_cue,
        "negated_gold": negated_gold,
        "matched_gold": matched_gold_pos,
        "matched_contradictions": matched_contradictions,
    }


def _align_raw_predictions(
    panel_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    *,
    label: str,
) -> dict[str, dict[str, Any]]:
    panel_ids = [str(r["id"]) for r in panel_rows]
    pred_map: dict[str, dict[str, Any]] = {}
    for pr in pred_rows:
        iid = str(_first_non_none(pr, "id"))
        if iid in pred_map:
            raise ValueError(f"Duplicate item id {iid!r} in {label} predictions")
        pred_map[iid] = pr
    missing = [iid for iid in panel_ids if iid not in pred_map]
    extra = sorted(set(pred_map.keys()) - set(panel_ids))
    if missing or extra:
        raise ValueError(
            f"Prediction alignment mismatch for {label}: missing={len(missing)}, extra={len(extra)}"
        )
    return pred_map


def score_freeform_panel_predictions(
    panel_rows: list[dict[str, Any]],
    pred_rows: list[dict[str, Any]],
    *,
    label: str = "model",
) -> list[dict[str, Any]]:
    """Score a full set of predictions aligned 1-to-1 with `panel_rows` (fail closed on ID mismatch)."""
    validate_freeform_panel(panel_rows)
    pred_map = _align_raw_predictions(panel_rows, pred_rows, label=label)
    scored: list[dict[str, Any]] = []
    for item in panel_rows:
        iid = str(item["id"])
        pr = pred_map[iid]
        raw_reply = pr.get("raw_reply")
        if raw_reply is None:
            raw_reply = pr.get("reply", "")
        res = score_freeform_response(str(raw_reply or ""), item)
        res["raw_reply"] = str(raw_reply or "")
        scored.append(res)
    return scored


# ---------------------------------------------------------------------------
# 4. Dual-Blinded Judge Packet Exporter & Consensus Aggregator (Cohen's Kappa)
# ---------------------------------------------------------------------------
def _blind_flip_bit(seed: int, item_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{item_id}".encode()).digest()
    return int(digest[0] & 1)


def export_blinded_packet(
    panel_rows: list[dict[str, Any]],
    base_preds: list[dict[str, Any]],
    ft_preds: list[dict[str, Any]],
    *,
    output_packet_jsonl: Path,
    output_key_json: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Export anonymized Base vs FT responses as Candidate_1 / Candidate_2 (50/50 SHA-256 flipped)."""
    validate_freeform_panel(panel_rows)
    base_map = _align_raw_predictions(panel_rows, base_preds, label="base")
    ft_map = _align_raw_predictions(panel_rows, ft_preds, label="ft")

    packet_rows: list[dict[str, Any]] = []
    key_items: dict[str, dict[str, str]] = {}
    n_base_first = 0
    n_ft_first = 0

    for item in panel_rows:
        iid = str(item["id"])
        b_raw = str(base_map[iid].get("raw_reply", base_map[iid].get("reply", "")) or "")
        f_raw = str(ft_map[iid].get("raw_reply", ft_map[iid].get("reply", "")) or "")
        b_clean, _ = strip_thinking_and_specials(b_raw)
        f_clean, _ = strip_thinking_and_specials(f_raw)

        flip = _blind_flip_bit(seed, iid)
        if flip == 0:
            c1, c2 = b_clean, f_clean
            key_items[iid] = {"Candidate_1": "base", "Candidate_2": "ft"}
            n_base_first += 1
        else:
            c1, c2 = f_clean, b_clean
            key_items[iid] = {"Candidate_1": "ft", "Candidate_2": "base"}
            n_ft_first += 1

        packet_rows.append(
            {
                "id": iid,
                "real_scene_id": str(item["real_scene_id"]),
                "images": list(item["images"]),
                "question": str(item["question"]),
                "expected_type": str(item["expected_type"]),
                "gold_canonical": str(item["gold_canonical"]),
                "gold_aliases": list(item.get("gold_aliases") or []),
                "forbidden_contradictions": list(item.get("forbidden_contradictions") or []),
                "Candidate_1": c1,
                "Candidate_2": c2,
            }
        )

    out_pkt = Path(output_packet_jsonl)
    out_key = Path(output_key_json)
    out_pkt.parent.mkdir(parents=True, exist_ok=True)
    out_key.parent.mkdir(parents=True, exist_ok=True)
    out_pkt.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in packet_rows) + "\n", encoding="utf-8")

    key_payload = {
        "schema_version": "v5-freeform-blind-key",
        "seed": seed,
        "n_items": len(packet_rows),
        "n_base_as_candidate_1": n_base_first,
        "n_ft_as_candidate_1": n_ft_first,
        "items": key_items,
    }
    out_key.write_text(json.dumps(key_payload, indent=2) + "\n", encoding="utf-8")
    return {
        "packet_jsonl": str(out_pkt),
        "key_json": str(out_key),
        "n_items": len(packet_rows),
        "n_base_as_candidate_1": n_base_first,
        "n_ft_as_candidate_1": n_ft_first,
    }


def _unique_json_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _reject_json_constant(_value: str) -> None:
    raise ValueError("Non-finite JSON number")


def strict_json_loads(text: str | bytes) -> Any:
    """Decode one unambiguous JSON value without echoing invalid input."""
    try:
        return json.loads(text, object_pairs_hook=_unique_json_fields, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError):
        raise ValueError("Invalid or ambiguous JSON") from None


def require_boolean(value: Any) -> bool:
    if type(value) is not bool:
        raise ValueError("Expected a boolean judgment")
    return value


def build_run_provenance(
    *,
    protocol_version: str,
    judging_modality: str,
    seed: int,
    judge_models: list[str],
    packet_sha256: str,
    key_binding_sha256: str,
    inputs_manifest_sha256: str | None,
    arm_scope: str,
) -> dict[str, Any]:
    """Bind both arms to the same canonical run, independent of judge ordering."""
    if type(seed) is not int or arm_scope not in ("main", "shuffled"):
        raise ValueError("Invalid blinded seed or arm_scope")
    if not isinstance(protocol_version, str) or not protocol_version.strip():
        raise ValueError("Invalid blinded protocol_version")
    if judging_modality not in ("text_only", "text_with_images"):
        raise ValueError("Invalid judging_modality")
    if (
        not isinstance(judge_models, list)
        or len(judge_models) < 3
        or not all(isinstance(name, str) and name.strip() for name in judge_models)
        or len(set(judge_models)) != len(judge_models)
    ):
        raise ValueError("Invalid blinded judge_models")
    hashes = [packet_sha256, key_binding_sha256]
    if inputs_manifest_sha256 is not None:
        hashes.append(inputs_manifest_sha256)
    if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes):
        raise ValueError("Invalid blinded run digest")
    shared = {
        "protocol_version": protocol_version,
        "judging_modality": judging_modality,
        "seed": seed,
        "judge_models": sorted(judge_models),
        "packet_sha256": packet_sha256,
        "key_binding_sha256": key_binding_sha256,
        "inputs_manifest_sha256": inputs_manifest_sha256,
    }
    canonical = json.dumps(shared, sort_keys=True, separators=(",", ":")).encode()
    return {**shared, "arm_scope": arm_scope, "run_id": hashlib.sha256(canonical).hexdigest()}


def load_blinded_consensus(
    path: Path,
    *,
    arm_scope: str,
    expected_seed: int | None = None,
    main: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check arm shape, seed and identity. Legacy pairs must both lack provenance."""
    obj = strict_json_loads(path.read_bytes())
    shuffled = arm_scope == "shuffled"
    required = {"shuffled_consensus_records"} if shuffled else {"base_consensus_records", "ft_consensus_records"}
    if not isinstance(obj, dict) or not all(isinstance(obj.get(k), list) for k in required):
        if shuffled:
            raise ValueError("Blinded shuffled control requires dedicated shuffled_consensus_records")
        raise ValueError("Blinded main consensus requires base and ft consensus records")
    record_keys = {k for k in obj if k == "records" or k.endswith("_consensus_records")}
    if record_keys != required:
        raise ValueError("Ambiguous record keys in blinded consensus")
    schema = "v5-freeform-blinded-shuffled-consensus" if shuffled else "v5-freeform-blinded-consensus"
    if obj.get("schema_version", schema) != schema or obj.get("arm_scope", arm_scope) != arm_scope:
        raise ValueError("Blinded consensus arm_scope mismatch")
    if "seed" in obj and (type(obj["seed"]) is not int or expected_seed is not None and obj["seed"] != expected_seed):
        raise ValueError("Blinded consensus seed mismatch")
    if "judge_models" in obj:
        models = obj["judge_models"]
        if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
            raise ValueError("Invalid blinded judge_models")
        obj["judge_models"] = sorted(models)

    if "run_provenance" in obj:
        prov = obj["run_provenance"]
        if not isinstance(prov, dict) or prov.get("arm_scope") != arm_scope:
            raise ValueError("Blinded consensus arm_scope mismatch")
        try:
            expected = build_run_provenance(**{k: v for k, v in prov.items() if k != "run_id"})
        except TypeError:
            raise ValueError("Invalid blinded run_provenance fields") from None
        if expected_seed is not None and prov["seed"] != expected_seed:
            raise ValueError("Blinded consensus seed mismatch")
        for name in ("seed", "judge_models", "panel_protocol", "protocol_version", "judging_modality"):
            field = "protocol_version" if name == "panel_protocol" else name
            if name in obj and obj[name] != prov[field]:
                raise ValueError(f"Blinded consensus {field} mismatch")
        if prov != expected:
            raise ValueError("Blinded consensus run_id or canonical provenance mismatch")
    if main is not None:
        if ("run_provenance" in main) != ("run_provenance" in obj):
            raise ValueError("Missing matched blinded run_provenance")
        for field, value in main.get("run_provenance", {}).items():
            if field != "arm_scope" and obj["run_provenance"][field] != value:
                raise ValueError(f"Blinded consensus {field} mismatch")
        for name in ("seed", "judge_models", "panel_protocol", "protocol_version", "judging_modality"):
            if name in main and name in obj and obj[name] != main[name]:
                raise ValueError(f"Blinded consensus {name} mismatch")
    return obj


def compute_cohens_kappa(labels_a: list[bool], labels_b: list[bool]) -> tuple[float, float]:
    """Compute exact (raw_agreement_pct, cohens_kappa) for two binary judgment vectors."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("Grader judgment vectors must be non-empty and equal length")
    n = len(labels_a)
    agree = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if require_boolean(a) == require_boolean(b))
    p_o = agree / n
    pa1 = sum(labels_a) / n
    pb1 = sum(labels_b) / n
    p_e = (pa1 * pb1) + ((1.0 - pa1) * (1.0 - pb1))
    kappa = (1.0 if p_o >= 1.0 - 1e-12 else 0.0) if abs(1.0 - p_e) <= 1e-12 else (p_o - p_e) / (1.0 - p_e)
    return round(100.0 * p_o, 3), round(kappa, 4)


def _read_grader_jsonl(path: Path, *, label: str) -> dict[str, dict[str, bool]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Blinded grader file ({label}) not found: {p}")
    out: dict[str, dict[str, bool]] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            row = strict_json_loads(s)
            iid = str(_first_non_none(row, "id"))
            if iid in out:
                raise ValueError(f"Duplicate item id {iid!r} in grader {label}")
            if "Candidate_1_correct" not in row or "Candidate_2_correct" not in row:
                raise ValueError(
                    f"Grader {label} row {iid!r} must include boolean 'Candidate_1_correct' and 'Candidate_2_correct'"
                )
            out[iid] = {
                "Candidate_1": require_boolean(row["Candidate_1_correct"]),
                "Candidate_2": require_boolean(row["Candidate_2_correct"]),
            }
    return out


def aggregate_blinded_judgments(
    grader_a_jsonl: Path,
    grader_b_jsonl: Path,
    key_json: Path,
    *,
    panel_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Unblind Grader A & Grader B judgments, compute Cohen's kappa, and emit consensus scores."""
    key_data = strict_json_loads(Path(key_json).read_bytes())
    key_items: dict[str, dict[str, str]] = key_data["items"]
    ga = _read_grader_jsonl(grader_a_jsonl, label="A")
    gb = _read_grader_jsonl(grader_b_jsonl, label="B")

    key_ids = set(key_items.keys())
    if set(ga.keys()) != key_ids or set(gb.keys()) != key_ids:
        raise ValueError(
            f"Grader ID mismatch against blind key: key={len(key_ids)}, grader_a={len(ga)}, grader_b={len(gb)}"
        )

    panel_by_id = {str(r["id"]): r for r in (panel_rows or [])}
    all_a: list[bool] = []
    all_b: list[bool] = []
    base_a: list[bool] = []
    base_b: list[bool] = []
    ft_a: list[bool] = []
    ft_b: list[bool] = []
    disagreement_ids: list[str] = []
    base_consensus_recs: list[dict[str, Any]] = []
    ft_consensus_recs: list[dict[str, Any]] = []

    for iid in sorted(key_ids):
        mapping = key_items[iid]
        if not isinstance(mapping, dict) or set(mapping) != {"Candidate_1", "Candidate_2"}:
            raise ValueError(f"invalid_blind_mapping item={iid!r}")
        c1_role = mapping["Candidate_1"]
        c2_role = mapping["Candidate_2"]
        if (c1_role, c2_role) not in (("base", "ft"), ("ft", "base")):
            raise ValueError(f"invalid_blind_mapping item={iid!r}")

        a_by_role = {c1_role: ga[iid]["Candidate_1"], c2_role: ga[iid]["Candidate_2"]}
        b_by_role = {c1_role: gb[iid]["Candidate_1"], c2_role: gb[iid]["Candidate_2"]}

        all_a.extend([ga[iid]["Candidate_1"], ga[iid]["Candidate_2"]])
        all_b.extend([gb[iid]["Candidate_1"], gb[iid]["Candidate_2"]])
        base_a.append(a_by_role["base"])
        base_b.append(b_by_role["base"])
        ft_a.append(a_by_role["ft"])
        ft_b.append(b_by_role["ft"])

        if a_by_role["base"] != b_by_role["base"] or a_by_role["ft"] != b_by_role["ft"]:
            disagreement_ids.append(iid)

        meta = panel_by_id.get(iid, {})
        base_mean = 0.5 * (int(a_by_role["base"]) + int(b_by_role["base"]))
        ft_mean = 0.5 * (int(a_by_role["ft"]) + int(b_by_role["ft"]))
        base_cons = bool(a_by_role["base"] and b_by_role["base"])
        ft_cons = bool(a_by_role["ft"] and b_by_role["ft"])

        base_consensus_recs.append(
            {
                "id": iid,
                "real_scene_id": str(meta.get("real_scene_id", iid)),
                "expected_type": meta.get("expected_type"),
                "flip_pair_id": meta.get("flip_pair_id"),
                "flip_side": meta.get("flip_side"),
                "correct": base_cons,
                "score": base_mean,
                "grader_a": a_by_role["base"],
                "grader_b": b_by_role["base"],
            }
        )
        ft_consensus_recs.append(
            {
                "id": iid,
                "real_scene_id": str(meta.get("real_scene_id", iid)),
                "expected_type": meta.get("expected_type"),
                "flip_pair_id": meta.get("flip_pair_id"),
                "flip_side": meta.get("flip_side"),
                "correct": ft_cons,
                "score": ft_mean,
                "grader_a": a_by_role["ft"],
                "grader_b": b_by_role["ft"],
            }
        )

    raw_agree, kappa_all = compute_cohens_kappa(all_a, all_b)
    _, kappa_base = compute_cohens_kappa(base_a, base_b)
    _, kappa_ft = compute_cohens_kappa(ft_a, ft_b)

    n = len(key_ids)
    cons_base_pct = round(100.0 * sum(1 for r in base_consensus_recs if r["correct"]) / n, 3)
    cons_ft_pct = round(100.0 * sum(1 for r in ft_consensus_recs if r["correct"]) / n, 3)
    mean_base_pct = round(100.0 * sum(float(r["score"]) for r in base_consensus_recs) / n, 3)
    mean_ft_pct = round(100.0 * sum(float(r["score"]) for r in ft_consensus_recs) / n, 3)

    return {
        "schema_version": "v5-freeform-blinded-consensus",
        "n_items": n,
        "n_judgments": 2 * n,
        "raw_agreement_pct": raw_agree,
        "cohens_kappa": kappa_all,
        "base_cohens_kappa": kappa_base,
        "ft_cohens_kappa": kappa_ft,
        "n_disagreements": len(disagreement_ids),
        "disagreement_ids": disagreement_ids,
        "consensus_base_acc_pct": cons_base_pct,
        "consensus_ft_acc_pct": cons_ft_pct,
        "consensus_delta_pp": round(cons_ft_pct - cons_base_pct, 3),
        "mean_score_base_acc_pct": mean_base_pct,
        "mean_score_ft_acc_pct": mean_ft_pct,
        "mean_score_delta_pp": round(mean_ft_pct - mean_base_pct, 3),
        "base_consensus_records": base_consensus_recs,
        "ft_consensus_records": ft_consensus_recs,
    }


# ---------------------------------------------------------------------------
# 5. Exact Multiplicity-Preserving Scene-Clustered Bootstrap & Clause 3 Gate
# ---------------------------------------------------------------------------
def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute percentile of empty list")
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _rec_score(rec: dict[str, Any]) -> float:
    if "correct" in rec:
        require_boolean(rec["correct"])
    if "score" not in rec:
        return float(require_boolean(rec.get("correct")))
    score = rec["score"]
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise ValueError("Score must be a finite number in [0, 1]")
    return float(score)


def _materialize_scene_draw(
    by_scene: dict[str, list[dict[str, Any]]],
    drawn: list[str],
) -> list[dict[str, Any]]:
    """Materialize a scene bootstrap draw with unique per-draw scene IDs to preserve exact multiplicity."""
    out: list[dict[str, Any]] = []
    for draw_idx, sid in enumerate(drawn):
        boot_sid = f"{sid}__boot{draw_idx}"
        for rec in by_scene[sid]:
            out.append({**rec, "real_scene_id": boot_sid, "_boot_scene_id": boot_sid})
    return out


def compute_scene_macro_acc(records: list[dict[str, Any]]) -> float | None:
    """Equal-weighted mean accuracy across unique `real_scene_id` clusters."""
    if not records:
        return None
    by_scene: dict[str, list[float]] = defaultdict(list)
    for r in records:
        by_scene[str(r["real_scene_id"])].append(_rec_score(r))
    scene_accs = [100.0 * sum(vals) / len(vals) for vals in by_scene.values()]
    return sum(scene_accs) / len(scene_accs)


def compute_item_acc(records: list[dict[str, Any]]) -> float | None:
    """Item-micro mean accuracy across records."""
    if not records:
        return None
    return 100.0 * sum(_rec_score(r) for r in records) / len(records)


def _build_scene_draw_evaluator(
    by_scene: dict[str, list[dict[str, Any]]],
    metric_fn: Callable[[list[dict[str, Any]]], float | None],
) -> Callable[[list[str]], float | None]:
    """Exact multiplicity-preserving cluster draw evaluator (O(n_scenes) fast-path + materialized fallback)."""
    if metric_fn is compute_scene_macro_acc:
        sc_acc = {sid: 100.0 * sum(_rec_score(r) for r in rs) / len(rs) for sid, rs in by_scene.items()}

        def _eval_macro(drawn: list[str]) -> float | None:
            if not drawn:
                return None
            return sum(sc_acc[sid] for sid in drawn) / len(drawn)

        return _eval_macro

    if metric_fn is compute_item_acc:
        sc_stats = {sid: (sum(_rec_score(r) for r in rs), len(rs)) for sid, rs in by_scene.items()}

        def _eval_micro(drawn: list[str]) -> float | None:
            num = 0.0
            den = 0
            for sid in drawn:
                s_num, s_den = sc_stats[sid]
                num += s_num
                den += s_den
            return (100.0 * num / den) if den > 0 else None

        return _eval_micro

    def _eval_general(drawn: list[str]) -> float | None:
        return metric_fn(_materialize_scene_draw(by_scene, drawn))

    return _eval_general


def single_scene_bootstrap_ci(
    records: list[dict[str, Any]],
    metric_fn: Callable[[list[dict[str, Any]]], float | None] = compute_scene_macro_acc,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Single-model multiplicity-preserving `real_scene_id` cluster bootstrap 95% CI."""
    pt = metric_fn(records)
    if pt is None or not records:
        return {"point": None, "ci_low": None, "ci_high": None, "n_scenes": 0, "n_boot": 0}
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_scene[str(r["real_scene_id"])].append(r)
    scene_keys = sorted(by_scene.keys())
    n_scenes = len(scene_keys)
    if n_scenes <= 1 or n_boot <= 0:
        p = round(pt, 3)
        return {"point": p, "ci_low": p, "ci_high": p, "n_scenes": n_scenes, "n_boot": 0}

    eval_draw = _build_scene_draw_evaluator(by_scene, metric_fn)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        chosen = rng.choices(scene_keys, k=n_scenes)
        v = eval_draw(chosen)
        if v is not None:
            draws.append(v)
    if not draws:
        p = round(pt, 3)
        return {"point": p, "ci_low": p, "ci_high": p, "n_scenes": n_scenes, "n_boot": 0}
    draws.sort()
    return {
        "point": round(pt, 3),
        "ci_low": round(_percentile(draws, 0.025), 3),
        "ci_high": round(_percentile(draws, 0.975), 3),
        "n_scenes": n_scenes,
        "n_boot": len(draws),
    }


def paired_scene_bootstrap_delta(
    base_records: list[dict[str, Any]],
    ft_records: list[dict[str, Any]],
    metric_fn: Callable[[list[dict[str, Any]]], float | None] = compute_scene_macro_acc,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float | int | None]:
    """Paired multiplicity-preserving `real_scene_id` cluster bootstrap 95% CI on (FT - Base)."""
    base_map = {str(r["id"]): r for r in base_records}
    ft_map = {str(r["id"]): r for r in ft_records}
    if set(base_map.keys()) != set(ft_map.keys()) or not base_map:
        raise ValueError("Paired scene bootstrap requires non-empty identical item ID sets for Base and FT")

    base_by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ft_by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for iid in sorted(base_map.keys()):
        br, fr = base_map[iid], ft_map[iid]
        if str(br["real_scene_id"]) != str(fr["real_scene_id"]):
            raise ValueError(f"Scene ID mismatch on item {iid!r}")
        sid = str(fr["real_scene_id"])
        base_by_sc[sid].append(br)
        ft_by_sc[sid].append(fr)

    scene_keys = sorted(ft_by_sc.keys())
    n_scenes = len(scene_keys)
    bv0 = metric_fn(base_records)
    fv0 = metric_fn(ft_records)
    if bv0 is None or fv0 is None:
        return {
            "base": None,
            "ft": None,
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "ci_90_one_sided_low": None,
            "n_scenes": n_scenes,
            "n_boot": 0,
        }
    pt = fv0 - bv0
    if n_scenes <= 1 or n_boot <= 0:
        p = round(pt, 3)
        return {
            "base": round(bv0, 3),
            "ft": round(fv0, 3),
            "point": p,
            "ci_low": p,
            "ci_high": p,
            "ci_90_one_sided_low": p,
            "n_scenes": n_scenes,
            "n_boot": 0,
        }

    eval_b = _build_scene_draw_evaluator(base_by_sc, metric_fn)
    eval_f = _build_scene_draw_evaluator(ft_by_sc, metric_fn)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        chosen = rng.choices(scene_keys, k=n_scenes)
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
            "n_scenes": n_scenes,
            "n_boot": 0,
        }
    draws.sort()
    return {
        "base": round(bv0, 3),
        "ft": round(fv0, 3),
        "point": round(pt, 3),
        "ci_low": round(_percentile(draws, 0.025), 3),
        "ci_high": round(_percentile(draws, 0.975), 3),
        "ci_90_one_sided_low": round(_percentile(draws, 0.10), 3),
        "n_scenes": n_scenes,
        "n_boot": len(draws),
    }


def compute_flip_pair_metrics(
    scored_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute both-sides-correct accuracy across all preregistered answer-flip pairs."""
    groups: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in scored_records:
        fpid = r.get("flip_pair_id")
        fside = r.get("flip_side")
        if fpid is not None and fside is not None:
            groups[str(fpid)][str(fside).upper()] = r

    pair_records: list[dict[str, Any]] = []
    for fpid, sides in sorted(groups.items()):
        if set(sides.keys()) != {"A", "B"}:
            raise ValueError(f"Incomplete flip_pair_id={fpid!r} in scored records")
        side_a = require_boolean(sides["A"].get("correct"))
        side_b = require_boolean(sides["B"].get("correct"))
        both_ok = side_a and side_b
        # Cluster flip pair by side A's real_scene_id for scene-clustered bootstrap
        pair_records.append(
            {
                "id": f"flip_pair:{fpid}",
                "flip_pair_id": fpid,
                "real_scene_id": str(sides["A"]["real_scene_id"]),
                "correct": both_ok,
                "score": 1.0 if both_ok else 0.0,
            }
        )
    n_pairs = len(pair_records)
    hits = sum(1 for pr in pair_records if pr["correct"])
    return {
        "n_flip_pairs": n_pairs,
        "n_both_correct": hits,
        "flip_pair_both_correct_pct": round(100.0 * hits / n_pairs, 3) if n_pairs > 0 else None,
        "pair_records": pair_records,
    }


def summarize_scored_freeform_records(
    scored_records: list[dict[str, Any]],
    *,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Summarize single-model free-form panel metrics (scene-macro, item-micro, flip pairs, abstention/UAR)."""
    n_items = len(scored_records)
    scenes = {str(r["real_scene_id"]) for r in scored_records}
    scene_macro = compute_scene_macro_acc(scored_records)
    item_acc = compute_item_acc(scored_records)

    by_type_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored_records:
        by_type_recs[str(r.get("expected_type", "unknown"))].append(r)

    by_type_summary: dict[str, dict[str, Any]] = {}
    for etype, sub in sorted(by_type_recs.items()):
        acc_i = compute_item_acc(sub)
        acc_s = compute_scene_macro_acc(sub)
        entry: dict[str, Any] = {
            "n_items": len(sub),
            "n_correct": sum(1 for r in sub if require_boolean(r.get("correct", False))),
            "item_acc_pct": round(acc_i, 3) if acc_i is not None else None,
            "scene_macro_acc_pct": round(acc_s, 3) if acc_s is not None else None,
        }
        if etype == "hidden_abstain":
            u_hits = sum(1 for r in sub if require_boolean(r.get("unsupported_assertion", False)))
            entry["unsupported_assertion_rate_pct"] = round(100.0 * u_hits / len(sub), 3) if sub else None
        else:
            fa_hits = sum(1 for r in sub if require_boolean(r.get("false_abstention", False)))
            entry["false_abstention_rate_pct"] = round(100.0 * fa_hits / len(sub), 3) if sub else None
        by_type_summary[etype] = entry

    flip_info = compute_flip_pair_metrics(scored_records)
    return {
        "n_items": n_items,
        "n_scenes": len(scenes),
        "scene_macro_acc_pct": round(scene_macro, 3) if scene_macro is not None else None,
        "item_acc_pct": round(item_acc, 3) if item_acc is not None else None,
        "scene_macro_95ci": single_scene_bootstrap_ci(
            scored_records, compute_scene_macro_acc, n_boot=bootstrap_samples, seed=bootstrap_seed
        ),
        "n_flip_pairs": flip_info["n_flip_pairs"],
        "flip_pair_both_correct_pct": flip_info["flip_pair_both_correct_pct"],
        "by_expected_type": by_type_summary,
    }


def evaluate_freeform_panel_gate(
    panel_rows: list[dict[str, Any]],
    base_scored: list[dict[str, Any]],
    ft_scored: list[dict[str, Any]],
    ft_shuffled_scored: list[dict[str, Any]],
    *,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate the full /goal Clause 3 Free-Form Real-Photo Panel Gate.

    Requires ALL of:
      - `n_items >= 100`, `n_scenes >= 25`
      - Base -> FT scene-macro semantic accuracy `delta_pp >= +8.0 pp` AND `ci95_low > 0.0`
      - Preregistered flip-pair both-sides-correct `flip_delta_pp >= +5.0 pp` (requires >= 1 flip pair)
      - Overall real vs shuffled-image control `vs_shuffled_delta_pp >= +10.0 pp`
      - Preregistered flip-pair real vs shuffled-image control `flip_vs_shuffled_delta_pp >= +10.0 pp`
    """
    panel_info = validate_freeform_panel(panel_rows)
    panel_by_id = {str(r["id"]): r for r in panel_rows}
    panel_ids = set(panel_by_id.keys())
    for name, recs in (("base", base_scored), ("ft", ft_scored), ("ft_shuffled", ft_shuffled_scored)):
        rec_ids = [str(r["id"]) for r in recs]
        if len(rec_ids) != len(set(rec_ids)):
            raise ValueError(f"Duplicate item IDs in {name}_scored")
        if set(rec_ids) != panel_ids:
            raise ValueError(
                f"ID set mismatch for {name}_scored vs panel_rows: got {len(rec_ids)}, expected {len(panel_ids)}"
            )
        for rec in recs:
            iid = str(rec["id"])
            p_row = panel_by_id[iid]
            if str(rec.get("real_scene_id")) != str(p_row["real_scene_id"]):
                raise ValueError(
                    f"Scene mismatch in {name}_scored for item {iid!r}"
                )

    th = CLAUSE3_GATE_THRESHOLDS
    boot_scene = paired_scene_bootstrap_delta(
        base_scored, ft_scored, compute_scene_macro_acc, n_boot=bootstrap_samples, seed=bootstrap_seed
    )
    boot_item = paired_scene_bootstrap_delta(
        base_scored, ft_scored, compute_item_acc, n_boot=bootstrap_samples, seed=bootstrap_seed + 1
    )
    boot_vs_shuf_scene = paired_scene_bootstrap_delta(
        ft_shuffled_scored, ft_scored, compute_scene_macro_acc, n_boot=bootstrap_samples, seed=bootstrap_seed + 2
    )
    boot_vs_shuf_item = paired_scene_bootstrap_delta(
        ft_shuffled_scored, ft_scored, compute_item_acc, n_boot=bootstrap_samples, seed=bootstrap_seed + 3
    )

    # Item-level wins / losses / ties
    b_map = {str(r["id"]): r for r in base_scored}
    f_map = {str(r["id"]): r for r in ft_scored}
    wins = losses = ties = 0
    for iid in sorted(panel_ids):
        bs, fs = _rec_score(b_map[iid]), _rec_score(f_map[iid])
        if fs > bs + 1e-9:
            wins += 1
        elif bs > fs + 1e-9:
            losses += 1
        else:
            ties += 1

    base_flip = compute_flip_pair_metrics(base_scored)
    ft_flip = compute_flip_pair_metrics(ft_scored)
    ft_shuffled_flip = compute_flip_pair_metrics(ft_shuffled_scored)
    n_flip_pairs = int(ft_flip["n_flip_pairs"])
    if n_flip_pairs > 0:
        flip_delta_pp = round(
            float(ft_flip["flip_pair_both_correct_pct"]) - float(base_flip["flip_pair_both_correct_pct"]), 3
        )
        flip_vs_shuffled_delta_pp = round(
            float(ft_flip["flip_pair_both_correct_pct"]) - float(ft_shuffled_flip["flip_pair_both_correct_pct"]), 3
        )
        flip_boot = paired_scene_bootstrap_delta(
            base_flip["pair_records"],
            ft_flip["pair_records"],
            compute_item_acc,
            n_boot=bootstrap_samples,
            seed=bootstrap_seed + 4,
        )
        flip_vs_shuf_boot = paired_scene_bootstrap_delta(
            ft_shuffled_flip["pair_records"],
            ft_flip["pair_records"],
            compute_item_acc,
            n_boot=bootstrap_samples,
            seed=bootstrap_seed + 5,
        )
    else:
        flip_delta_pp = None
        flip_vs_shuffled_delta_pp = None
        flip_boot = None
        flip_vs_shuf_boot = None

    delta_pp = boot_scene["point"]
    ci95_low = boot_scene["ci_low"]
    vs_shuf_delta_pp = boot_vs_shuf_scene["point"]

    checks = {
        "min_items_ge_100": panel_info["n_items"] >= int(th["min_items"]),
        "min_scenes_ge_25": panel_info["n_scenes"] >= int(th["min_scenes"]),
        "delta_pp_ge_8": (delta_pp is not None) and (float(delta_pp) >= float(th["min_delta_pp"]) - 1e-9),
        "ci95_low_gt_0": (ci95_low is not None) and (float(ci95_low) > float(th["min_ci95_low_pp"])),
        "flip_delta_pp_ge_5": (
            (n_flip_pairs > 0)
            and (flip_delta_pp is not None)
            and (float(flip_delta_pp) >= float(th["min_flip_delta_pp"]) - 1e-9)
        ),
        "vs_shuffled_delta_pp_ge_10": (
            (vs_shuf_delta_pp is not None)
            and (float(vs_shuf_delta_pp) >= float(th["min_vs_shuffled_delta_pp"]) - 1e-9)
        ),
        "flip_vs_shuffled_delta_pp_ge_10": (
            (n_flip_pairs > 0)
            and (flip_vs_shuffled_delta_pp is not None)
            and (float(flip_vs_shuffled_delta_pp) >= float(th["min_flip_vs_shuffled_delta_pp"]) - 1e-9)
        ),
    }
    failed = [k for k, ok in checks.items() if not ok]
    verdict = "PASS" if not failed else "FAIL"

    return {
        "schema_version": "v5-freeform-clause3-gate",
        "verdict": verdict,
        "failed_checks": failed,
        "checks": checks,
        "thresholds": dict(th),
        "panel_coverage": panel_info,
        "summary": {
            "base_scene_macro_acc_pct": boot_scene["base"],
            "ft_scene_macro_acc_pct": boot_scene["ft"],
            "delta_scene_macro_pp": delta_pp,
            "ci95_low_pp": ci95_low,
            "ci95_high_pp": boot_scene["ci_high"],
            "base_item_acc_pct": boot_item["base"],
            "ft_item_acc_pct": boot_item["ft"],
            "delta_item_pp": boot_item["point"],
            "item_wins": wins,
            "item_losses": losses,
            "item_ties": ties,
            "item_net_wins": wins - losses,
            "n_flip_pairs": n_flip_pairs,
            "base_flip_pair_both_correct_pct": base_flip["flip_pair_both_correct_pct"],
            "ft_flip_pair_both_correct_pct": ft_flip["flip_pair_both_correct_pct"],
            "ft_shuffled_flip_pair_both_correct_pct": ft_shuffled_flip["flip_pair_both_correct_pct"],
            "flip_delta_pp": flip_delta_pp,
            "flip_vs_shuffled_delta_pp": flip_vs_shuffled_delta_pp,
            "ft_shuffled_scene_macro_acc_pct": boot_vs_shuf_scene["base"],
            "vs_shuffled_scene_macro_delta_pp": vs_shuf_delta_pp,
            "ft_shuffled_item_acc_pct": boot_vs_shuf_item["base"],
            "vs_shuffled_item_delta_pp": boot_vs_shuf_item["point"],
        },
        "paired_bootstrap_95ci": {
            "delta_scene_macro_pp": boot_scene,
            "delta_item_pp": boot_item,
            "vs_shuffled_scene_macro_pp": boot_vs_shuf_scene,
            "vs_shuffled_item_pp": boot_vs_shuf_item,
            "flip_pair_both_correct_pp": flip_boot,
            "flip_pair_vs_shuffled_pp": flip_vs_shuf_boot,
        },
        "base_summary": summarize_scored_freeform_records(base_scored, bootstrap_samples=0),
        "ft_summary": summarize_scored_freeform_records(ft_scored, bootstrap_samples=0),
        "ft_shuffled_summary": summarize_scored_freeform_records(ft_shuffled_scored, bootstrap_samples=0),
    }


# ---------------------------------------------------------------------------
# 6. Lazy VLM Inference Entrypoint (ZERO Eager torch/transformers Import!)
# ---------------------------------------------------------------------------
def _load_eval_trace_module() -> Any:
    try:
        return importlib.import_module("gemma_trace.eval.eval_trace")
    except ImportError:
        return importlib.import_module("eval_trace")


def run_vlm_on_freeform_panel(
    panel_rows: list[dict[str, Any]],
    *,
    model_path: str,
    adapter_path: str | None = None,
    processor_path: str | None = None,
    expected_soft_tokens: int = 560,
    override_soft_tokens: bool = False,
    base_dir: Path | None = None,
    shuffled_control: bool = False,
    seed: int = 42,
    do_sample: bool = False,
    max_new_tokens: int = 96,
    model_and_processor: tuple[Any, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    """Run free-form natural-language inference (ZERO TRACE prompt wrapper, lazy torch import)."""
    validate_freeform_panel(panel_rows)
    eval_rows = build_shuffled_image_control(panel_rows, seed=seed) if shuffled_control else list(panel_rows)

    torch_mod = importlib.import_module("torch")
    et = _load_eval_trace_module()
    if model_and_processor is not None:
        model, processor = model_and_processor
    else:
        model, processor = et.load_model_and_processor(
            model_path,
            adapter_path,
            processor_path=processor_path,
            expected_soft_tokens=expected_soft_tokens,
            override_soft_tokens=override_soft_tokens,
        )

    dev = model.get_input_embeddings().weight.device
    raw_preds: list[dict[str, Any]] = []
    scored_recs: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for row in eval_rows:
        et._seed_item_stream(seed, str(row["id"]), "freeform_shuffled" if shuffled_control else "freeform_real")
        imgs = [et.load_upright_rgb(p, base_dir=base_dir) for p in row["images"]]
        content: list[dict[str, Any]] = [{"type": "image"} for _ in imgs]
        content.append({"type": "text", "text": str(row["question"])})
        messages = [{"role": "user", "content": content}]
        prompt = et.render_prompt(processor, messages, prompt_mode="standard", enable_thinking=False)
        encoded = processor(text=[prompt], images=[imgs], return_tensors="pt", add_special_tokens=False)
        batch = {
            k: (v.to(dev, dtype=torch_mod.bfloat16) if k == "pixel_values" else v.to(dev))
            if torch_mod.is_tensor(v)
            else v
            for k, v in encoded.items()
        }
        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
        if do_sample:
            gen_kwargs.update({"temperature": 1.0, "top_p": 0.95, "top_k": 64})
        else:
            gen_kwargs.update({"temperature": None, "top_p": None, "top_k": None})
        with torch_mod.inference_mode():
            out_ids = model.generate(**batch, **gen_kwargs)
        gen_slice = out_ids[0, batch["input_ids"].shape[-1] :]
        raw_reply = processor.tokenizer.decode(gen_slice, skip_special_tokens=False)

        raw_preds.append(
            {
                "id": str(row["id"]),
                "real_scene_id": str(row["real_scene_id"]),
                "is_shuffled_control": require_boolean(row.get("is_shuffled_control", False)),
                "shuffled_source_scene_id": row.get("shuffled_source_scene_id"),
                "raw_reply": raw_reply,
            }
        )
        sc = score_freeform_response(raw_reply, row)
        sc["raw_reply"] = raw_reply
        sc["is_shuffled_control"] = require_boolean(row.get("is_shuffled_control", False))
        sc["shuffled_source_scene_id"] = row.get("shuffled_source_scene_id")
        scored_recs.append(sc)

    wall_s = round(time.perf_counter() - t0, 3)
    return raw_preds, scored_recs, wall_s


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _load_jsonl_list(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _parse_freeform_seeds(seeds_arg: str | None, fallback_seed: int) -> list[int]:
    if seeds_arg is None:
        return [int(fallback_seed)]
    parsed = [int(s.strip()) for s in seeds_arg.split(",") if s.strip()]
    if not parsed:
        raise ValueError(f"Invalid empty --seeds value: {seeds_arg!r}")
    if len(parsed) != len(set(parsed)):
        raise ValueError(f"Duplicate seed in --seeds: {parsed!r}")
    return parsed


def _seed_preds_path(base_path: Path, seed_val: int) -> Path:
    name = base_path.name
    if name.endswith(".preds.jsonl"):
        stem = name[: -len(".preds.jsonl")]
        return base_path.with_name(f"{stem}_s{seed_val}.preds.jsonl")
    return base_path.with_name(f"{base_path.stem}_s{seed_val}{base_path.suffix}")


def _aggregate_freeform_seed_summaries(per_seed_summaries: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    if not per_seed_summaries:
        return {}
    first = next(iter(per_seed_summaries.values()))
    agg: dict[str, dict[str, float]] = {}
    for k in first:
        if k.startswith("n_"):
            continue
        vals = [m.get(k) for m in per_seed_summaries.values()]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            fvals = [float(v) for v in vals]
            mean = sum(fvals) / len(fvals)
            var = sum((x - mean) ** 2 for x in fvals) / max(len(fvals) - 1, 1) if len(fvals) > 1 else 0.0
            agg[k] = {"mean": round(mean, 3), "std": round(math.sqrt(var), 3)}
    return agg


def main() -> None:
    parser = argparse.ArgumentParser(description="Free-Form Natural-Language Real-Photo Panel Evaluator (Clause 3).")
    parser.add_argument(
        "--mode",
        choices=["run-vlm", "score-offline", "export-blind", "aggregate-blind", "gate-check"],
        required=True,
    )
    parser.add_argument("--panel-jsonl", type=Path, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--adapter", default=None)
    parser.add_argument("--processor", default=None)
    parser.add_argument("--expected-soft-tokens", type=int, default=560)
    parser.add_argument("--override-soft-tokens", action="store_true")
    parser.add_argument("--shuffled-control", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=96)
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
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--preds-jsonl", type=Path, default=None)
    parser.add_argument("--base-preds-jsonl", type=Path, default=None)
    parser.add_argument("--ft-preds-jsonl", type=Path, default=None)
    parser.add_argument("--ft-shuffled-preds-jsonl", type=Path, default=None)
    parser.add_argument("--blind-packet-jsonl", type=Path, default=None)
    parser.add_argument("--blind-key-json", type=Path, default=None)
    parser.add_argument("--grader-a-jsonl", type=Path, default=None)
    parser.add_argument("--grader-b-jsonl", type=Path, default=None)
    parser.add_argument("--blinded-consensus-json", type=Path, default=None)
    parser.add_argument("--blinded-shuffled-consensus-json", type=Path, default=None)
    parser.add_argument("--output-preds-jsonl", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args()

    if args.mode == "run-vlm":
        if not args.panel_jsonl or not args.model:
            raise ValueError("--mode run-vlm requires --panel-jsonl and --model")
        seed_list = _parse_freeform_seeds(args.seeds, args.seed)
        first_seed = seed_list[0]
        panel_rows = load_freeform_panel_jsonl(args.panel_jsonl, check_images_exist=True)

        shared_mp: tuple[Any, Any] | None = None
        if len(seed_list) > 1:
            et = _load_eval_trace_module()
            shared_mp = et.load_model_and_processor(
                args.model,
                args.adapter,
                processor_path=args.processor,
                expected_soft_tokens=args.expected_soft_tokens,
                override_soft_tokens=args.override_soft_tokens,
            )

        per_seed_metrics: dict[str, dict[str, Any]] = {}
        per_seed_records: dict[str, list[dict[str, Any]]] = {}
        per_seed_wall: dict[str, float] = {}
        per_seed_preds_paths: dict[str, str] = {}
        total_wall = 0.0

        for s_val in seed_list:
            raw_preds, scored, wall_s = run_vlm_on_freeform_panel(
                panel_rows,
                model_path=args.model,
                adapter_path=args.adapter,
                processor_path=args.processor,
                expected_soft_tokens=args.expected_soft_tokens,
                override_soft_tokens=args.override_soft_tokens,
                base_dir=args.panel_jsonl.parent,
                shuffled_control=args.shuffled_control,
                seed=s_val,
                do_sample=args.do_sample,
                max_new_tokens=args.max_new_tokens,
                model_and_processor=shared_mp,
            )
            total_wall += wall_s
            per_seed_wall[str(s_val)] = wall_s
            if args.output_preds_jsonl is not None:
                rendered_preds = "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_preds) + "\n"
                if len(seed_list) == 1:
                    args.output_preds_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    args.output_preds_jsonl.write_text(rendered_preds, encoding="utf-8")
                    per_seed_preds_paths[str(s_val)] = str(args.output_preds_jsonl)
                else:
                    sp = _seed_preds_path(args.output_preds_jsonl, s_val)
                    sp.parent.mkdir(parents=True, exist_ok=True)
                    sp.write_text(rendered_preds, encoding="utf-8")
                    per_seed_preds_paths[str(s_val)] = str(sp)
                    if s_val == first_seed:
                        args.output_preds_jsonl.write_text(rendered_preds, encoding="utf-8")
            per_seed_metrics[str(s_val)] = summarize_scored_freeform_records(
                scored, bootstrap_samples=args.bootstrap_samples, bootstrap_seed=s_val
            )
            per_seed_records[str(s_val)] = scored

        payload = {
            "schema_version": "v5-freeform-eval-run",
            "model": args.model,
            "adapter": args.adapter,
            "panel_jsonl": str(args.panel_jsonl),
            "shuffled_control": args.shuffled_control,
            "seed": first_seed,
            "seeds": list(seed_list),
            "do_sample": bool(args.do_sample),
            "warm_eval_wall_seconds": round(total_wall, 3),
            "per_seed_wall_seconds": per_seed_wall,
            "per_seed_preds_jsonl": per_seed_preds_paths if per_seed_preds_paths else None,
            "summary": per_seed_metrics[str(first_seed)],
            "aggregate_metrics": _aggregate_freeform_seed_summaries(per_seed_metrics),
            "per_seed_metrics": per_seed_metrics,
            "records": per_seed_records[str(first_seed)],
            "per_seed_records": per_seed_records,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        compact = {k: v for k, v in payload.items() if k not in ("records", "per_seed_records")}
        sys.stdout.write(json.dumps(compact, indent=2) + "\n")
        return

    if args.mode == "score-offline":
        if not args.panel_jsonl or not args.preds_jsonl:
            raise ValueError("--mode score-offline requires --panel-jsonl and --preds-jsonl")
        panel_rows = load_freeform_panel_jsonl(args.panel_jsonl)
        pred_rows = _load_jsonl_list(args.preds_jsonl)
        scored = score_freeform_panel_predictions(panel_rows, pred_rows)
        summary = summarize_scored_freeform_records(
            scored, bootstrap_samples=args.bootstrap_samples, bootstrap_seed=args.seed
        )
        payload = {
            "schema_version": "v5-freeform-offline-score",
            "panel_jsonl": str(args.panel_jsonl),
            "preds_jsonl": str(args.preds_jsonl),
            "summary": summary,
            "records": scored,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps({k: v for k, v in payload.items() if k != "records"}, indent=2) + "\n")
        return

    if args.mode == "export-blind":
        if not (
            args.panel_jsonl
            and args.base_preds_jsonl
            and args.ft_preds_jsonl
            and args.blind_packet_jsonl
            and args.blind_key_json
        ):
            raise ValueError(
                "--mode export-blind requires --panel-jsonl, --base-preds-jsonl, --ft-preds-jsonl, "
                "--blind-packet-jsonl, and --blind-key-json"
            )
        panel_rows = load_freeform_panel_jsonl(args.panel_jsonl)
        info = export_blinded_packet(
            panel_rows,
            _load_jsonl_list(args.base_preds_jsonl),
            _load_jsonl_list(args.ft_preds_jsonl),
            output_packet_jsonl=args.blind_packet_jsonl,
            output_key_json=args.blind_key_json,
            seed=args.seed,
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(info, indent=2) + "\n")
        return

    if args.mode == "aggregate-blind":
        if not (args.grader_a_jsonl and args.grader_b_jsonl and args.blind_key_json):
            raise ValueError(
                "--mode aggregate-blind requires --grader-a-jsonl, --grader-b-jsonl, and --blind-key-json"
            )
        panel_rows = load_freeform_panel_jsonl(args.panel_jsonl) if args.panel_jsonl else None
        res = aggregate_blinded_judgments(
            args.grader_a_jsonl, args.grader_b_jsonl, args.blind_key_json, panel_rows=panel_rows
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        compact = {k: v for k, v in res.items() if k not in ("base_consensus_records", "ft_consensus_records")}
        sys.stdout.write(json.dumps(compact, indent=2) + "\n")
        return

    # --mode gate-check
    if not args.panel_jsonl:
        raise ValueError("--mode gate-check requires --panel-jsonl")
    if args.blinded_consensus_json or args.blinded_shuffled_consensus_json:
        if not (args.blinded_consensus_json and args.blinded_shuffled_consensus_json) or (
            args.base_preds_jsonl or args.ft_preds_jsonl or args.ft_shuffled_preds_jsonl
        ):
            raise ValueError("Blinded gate requires matched main and shuffled consensus without automated predictions")
        cons = load_blinded_consensus(args.blinded_consensus_json, arm_scope="main", expected_seed=args.seed)
        shuffled = load_blinded_consensus(
            args.blinded_shuffled_consensus_json, arm_scope="shuffled", expected_seed=args.seed, main=cons
        )
        base_scored = cons["base_consensus_records"]
        ft_scored = cons["ft_consensus_records"]
        shuf_scored = shuffled["shuffled_consensus_records"]
        panel_rows = load_freeform_panel_jsonl(args.panel_jsonl)
    else:
        if not (args.base_preds_jsonl and args.ft_preds_jsonl and args.ft_shuffled_preds_jsonl):
            raise ValueError("Automated gate requires base, ft and ft-shuffled predictions")
        panel_rows = load_freeform_panel_jsonl(args.panel_jsonl)
        base_scored = score_freeform_panel_predictions(
            panel_rows, _load_jsonl_list(args.base_preds_jsonl), label="base"
        )
        ft_scored = score_freeform_panel_predictions(panel_rows, _load_jsonl_list(args.ft_preds_jsonl), label="ft")
        shuf_scored = score_freeform_panel_predictions(
            panel_rows, _load_jsonl_list(args.ft_shuffled_preds_jsonl), label="ft_shuffled"
        )
    gate = evaluate_freeform_panel_gate(
        panel_rows,
        base_scored,
        ft_scored,
        shuf_scored,
        bootstrap_samples=args.bootstrap_samples,
        bootstrap_seed=args.seed,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(gate, indent=2) + "\n")


if __name__ == "__main__":
    main()
