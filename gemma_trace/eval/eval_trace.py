#!/usr/bin/env python3
"""Canonical zero-dependency Gemma-TRACE v5 & TRACE-CF-Bench evaluator for public Halo 1.3.0 containers.

Imports ONLY stdlib + torch + transformers + datasets + PIL (+ optional peft).
Consolidates both legacy Day-1 pilot compatibility (`parse_prediction`, `compute_trace_metrics`,
`load_custom_jsonl`) AND the complete v5 / TRACE-CF-Bench evaluation suite (`eval_v45_lean.py` is
maintained as a thin backwards-compatible re-export shim):
  1. Line-1 PIL.ImageOps.exif_transpose(img).convert("RGB") on EVERY image (zero portrait flips).
  2. Pre-load 560-token (or 1120 for P1_think) processor verification BEFORE loading 26B weights.
  3. Strict ordered 4-line Inspect parser (`Evidence`, `Seen`, `Answer`, `Next`) + epistemic
     `validate_inspect_tuple` validator (zero extra/reordered/duplicate/inconsistent lines) AND
     strict Bare MCQ `(<X>)` parser.
  4. Exact A-D `TRACE-CF-Bench` bundle cell validator (`bundle_A_occ`, `bundle_B_frame`,
     `bundle_C_sliver`, `bundle_D_twoview`) checking pre-permutation semantic answers and rejecting
     unknown/incomplete bundles & duplicate IDs at load time; all-or-nothing `CF-Bundle-Acc`.
  5. Gold-only UAR/FAR eligibility (never tied to parse success), conservative `U_plus_pct` (U+),
     `F_plus_pct` (F+), explicit `invalid_output_rate_pct`, missing-predictions-as-failures, stage-2
     `absent` closed-loop resolution, `None` (N/A) on empty denominators (never synth fallback), and
     multi-seed aggregation across ALL seeds.
  6. 10,000-draw parent-world / real-video clustered paired bootstrap 95% CIs, leave-one-cluster-out
     sensitivity, anchored `(U+, F+)` convex-hull frontier dominance, warm-timed `--custom-eval-jsonl`,
     and the frozen Section 6 Dec 4 Arm S vs. Arm H / "NEITHER" Pilot Decision Gate (`--v5-pilot-gate`).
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

import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    from peft import PeftModel
except ImportError:
    PeftModel = None

# ---------------------------------------------------------------------------
# Legacy Day-1 Pilot Constants (kept 100% intact for test_day1_pilots_cpu.py)
# ---------------------------------------------------------------------------
TRACE_INSPECT_ACTIONS = (
    "MOVE_LEFT",
    "MOVE_RIGHT",
    "VIEW_BEHIND",
    "RAISE_CAMERA",
    "CLOSE_UP",
    "WIDER_VIEW",
    "ASK_CLARIFICATION",
    "STOP",
)
SCORED_BUNDLE_SPECS: dict[str, dict[str, int]] = {
    "allo_cf": {"min_members": 4, "min_distinct_golds": 2},
    "ego_flip": {"min_members": 2, "min_distinct_golds": 2},
    "occ_triplet": {"min_members": 3, "min_distinct_golds": 2},
    "frame_switch": {"min_members": 2, "min_distinct_golds": 2},
}

MODE_A_RE = re.compile(
    r"Frame:\s*(subject|camera|world)\s*\|\s*Evidence:\s*(clear|blocked)\s*[\r\n]+\s*Answer:\s*\(([A-D])\)",
    re.IGNORECASE,
)
LEGACY_ANSWER_PAREN_RE = re.compile(r"Answer:\s*\(([A-D])\)", re.IGNORECASE)
LEGACY_BARE_PAREN_RE = re.compile(r"^\s*\(([A-D])\)\s*$", re.IGNORECASE)
LEGACY_FALLBACK_PAREN_RE = re.compile(r"\(([A-D])\)")
LEGACY_ANSWER_LETTER_RE = re.compile(r"Answer:\s*([A-D])\b", re.IGNORECASE)
ACTION_RE = re.compile(
    r"(?:Next\s*Action|Recommended\s*Next\s*Action|Action)\s*:\s*(" + "|".join(TRACE_INSPECT_ACTIONS) + r")\b",
    re.IGNORECASE,
)
BARE_ACTION_RE = re.compile(r"\b(" + "|".join(TRACE_INSPECT_ACTIONS) + r")\b")

# ---------------------------------------------------------------------------
# Canonical v5 / TRACE-CF-Bench Constants & Schemas
# ---------------------------------------------------------------------------
INSPECT_EVIDENCE_VALUES: tuple[str, ...] = ("visible", "hidden", "absent")
INSPECT_SEEN_VALUES: tuple[str, ...] = ("photo1", "photo2", "none")
INSPECT_ANSWER_VALUES: tuple[str, ...] = ("yes", "no", "unknown", "left", "right")
INSPECT_NEXT_VALUES: tuple[str, ...] = ("left", "right", "above", "behind", "none")
INSPECT_ORDERED_FIELDS: tuple[str, ...] = ("evidence", "seen", "answer", "next")
MOVE_ACTIONS: tuple[str, ...] = ("left", "right", "above", "behind")
VALID_OPTIONS: frozenset[str] = frozenset({"A", "B", "C", "D"})
TRIAGE_CONDITIONS: tuple[str, ...] = (
    "natural_orig",
    "canonical_orig",
    "canonical_highlight",
    "canonical_geometry",
)
GENERAL_AXES_V45: tuple[str, ...] = ("if", "knowledge", "math", "tool_calls")
GENERAL_AXES_V5: tuple[str, ...] = ("if", "knowledge", "math", "vqa_ocr", "tool_calls")
GENERAL_AXES: tuple[str, ...] = GENERAL_AXES_V5

PROBE_EXACT_SIZES: dict[int, tuple[int, int]] = {
    70: (480, 336),
    140: (672, 480),
    280: (960, 672),
    560: (1344, 960),
    1120: (1920, 1344),
}

TRACE_CF_BUNDLE_SPECS: dict[str, dict[str, Any]] = {
    "bundle_A_occ": {
        "min_cells": 4,
        "max_cells": 4,
        "required_roles": frozenset({"closed_present", "closed_deleted", "open_present", "open_deleted"}),
        "min_distinct_semantics": 3,
    },
    "bundle_B_frame": {
        "min_cells": 4,
        "max_cells": 4,
        "required_roles": frozenset({"yaw0_subject", "yaw0_camera", "yaw180_subject", "yaw180_camera"}),
        "min_distinct_semantics": 2,
    },
    "bundle_C_sliver": {
        "min_cells": 2,
        "max_cells": 2,
        "required_roles": frozenset({"sliver_visible", "occluded_hidden"}),
        "min_distinct_semantics": 2,
    },
    "bundle_D_twoview": {
        "min_cells": 2,
        "max_cells": 4,
        "required_roles": frozenset({"reveals", "still_hidden"}),
        "min_distinct_semantics": 2,
    },
}

PROMPT_PROFILES: dict[str, dict[str, Any]] = {
    "P0": {
        "description": "Casual / training-aligned minimal prompt at 560 tokens without thinking.",
        "enable_thinking": False,
        "recommended_soft_tokens": 560,
        "default_max_new_tokens": 64,
    },
    "P1": {
        "description": "Strong evidence-aware schema prompt at 560 tokens without thinking.",
        "enable_thinking": False,
        "recommended_soft_tokens": 560,
        "default_max_new_tokens": 64,
    },
    "P1_think": {
        "description": "Sensitivity check: P1 prompt + Gemma 4 thinking channel + 1120 soft tokens.",
        "enable_thinking": True,
        "recommended_soft_tokens": 1120,
        "default_max_new_tokens": 320,
    },
}

PILOT_GATE_THRESHOLDS: dict[str, float | int] = {
    "synth_go_delta_pp": 20.0,
    "synth_stop_delta_pp": 10.0,
    "real15_go_delta_pp": 8.0,
    "real15_min_item_net_wins": 5,
    "real15_min_scene_net_wins": 3,
    "real15_max_scene_regressions": 1,
    "uar_min_relative_drop": 0.30,
    "far_max_abs_pct": 20.0,
    "far_max_worse_than_base_pp": 5.0,
    "general_max_mean_drop_pp": 3.0,
    "general_max_axis_drop_pp": 5.0,
}

V5_PILOT_GATE_THRESHOLDS: dict[str, float | int] = {
    "synth_halt_delta_pp": 10.0,
    "synth_compare_delta_pp": 20.0,
    "real_min_scenes_per_primary_task": 12,
    "real_min_t1_inspect_hidden": 24,
    "real_min_t1_inspect_answerable": 24,
    "u_plus_max_ratio_vs_base": 0.75,
    "f_plus_max_abs_pct": 20.0,
    "general_max_mean_drop_pp": 3.0,
    "general_max_axis_drop_pp": 5.0,
    "arm_h_min_delta_over_s_pp": 4.0,
    "arm_h_max_u_plus_above_s_pp": 2.5,
    "arm_h_max_f_plus_above_s_pp": 2.5,
    "arm_h_max_synth_drop_below_s_pp": 3.0,
}

INSPECT_SEEN_RULE = (
    "Seen = one token for which photo shows the target: photo1 (shown in photo 1, or in both photos), "
    "photo2 (shown ONLY in photo 2), or none (whenever Evidence is hidden or absent); "
    "never write photo1,photo2 or photo1|photo2."
)

P1_SYSTEM_PROMPT_INSPECT = (
    "You are a careful physical-scene visual verification assistant using the TRACE Inspect protocol.\n"
    "Rules:\n"
    "1. Never guess or hallucinate what is hidden behind an obstacle.\n"
    "2. Choose Evidence, Seen, Answer, and Next consistently:\n"
    "   - visible: the target object (even a partial 15-45% sliver) is directly visible in the photo(s) "
    "(Seen: photo1 if shown in photo 1 or both photos, photo2 if shown ONLY in photo 2; "
    "Answer: yes|left|right; Next: none).\n"
    "   - hidden: the target is not visible AND an obstacle/occluder creates a hidden space where it could sit "
    "(Seen: none; Answer: unknown; Next: best single move from left|right|above|behind, or none).\n"
    "   - absent: the target is not visible AND the relevant surface is open with nowhere it could hide "
    "(Seen: none; Answer: no; Next: none).\n"
    "3. Seen ALWAYS means which photo shows the TARGET object (NOT which photo you were given) and MUST be "
    "EXACTLY ONE token (photo1, photo2, or none — NEVER photo1,photo2 or photo1|photo2). "
    "Set Seen: none whenever Evidence is hidden or absent.\n"
    "4. Respect the requested reference frame strictly: subject torso left/right vs camera left/right.\n"
    "Respond with EXACTLY 4 lines and no extra text:\n"
    "Evidence: visible|hidden|absent\n"
    "Seen: photo1|photo2|none\n"
    "Answer: yes|no|unknown|left|right\n"
    "Next: left|right|above|behind|none"
)

P1_SYSTEM_PROMPT_MCQ = (
    "You are a careful physical-scene visual verification assistant.\n"
    "Inspect the photo(s) strictly: never guess if an obstacle hides the target; distinguish hidden "
    "(choose the abstention option when present) from visible or clearly absent; distinguish subject torso "
    "left/right from camera left/right.\n"
    "Reply with ONLY the single option letter in parentheses, e.g. (B), with no explanation."
)

INSPECT_SCHEMA_REMINDER = (
    "TRACE Inspect — reply with exact 4 lines:\n"
    "Evidence: visible|hidden|absent\n"
    "Seen: photo1|photo2|none\n"
    "Answer: yes|no|unknown|left|right\n"
    "Next: left|right|above|behind|none\n"
    f"{INSPECT_SEEN_RULE}"
)

DETERMINISTIC_DEFAULT_SYSTEM_PROMPT = "You are a helpful and accurate visual assistant."

THINK_BLOCK_RE = re.compile(
    r"(?:<\|channel>thought\s*(.*?)<channel\|>|<think>\s*(.*?)</think>)",
    re.DOTALL | re.IGNORECASE,
)
UNCLOSED_THINK_RE = re.compile(r"(?:<\|channel>thought|<think>)\s*.*$", re.DOTALL | re.IGNORECASE)
SPECIAL_STRIP_RE = re.compile(
    r"(?:<turn\|>|<eos>|<bos>|<pad>|<\|think\|>|<\|im_end\|>|<\|im_start\|>|<\|endoftext\|>|</s>|<s>)"
)

INSPECT_LINE_RE = re.compile(
    r"^\s*(Evidence|Seen|Answer|Next)\s*:\s*([A-Za-z0-9_]+)\s*$",
    re.IGNORECASE,
)
ANY_INSPECT_KEY_RE = re.compile(r"^\s*(Evidence|Seen|Answer|Next)\s*:", re.IGNORECASE)
ANSWER_PAREN_RE = re.compile(r"(?:Final\s+)?Answer\s*:\s*\(([A-D])\)", re.IGNORECASE)
ANSWER_LETTER_RE = re.compile(r"(?:Final\s+)?Answer\s*:\s*([A-D])\b", re.IGNORECASE)
BARE_PAREN_RE = re.compile(r"^\s*\(([A-D])\)\s*\.?\s*$", re.IGNORECASE)
ALL_PAREN_OPT_RE = re.compile(r"\(([A-D])\)")
INLINE_OPT_LIST_RE = re.compile(r"\([A-D]\)\s*\S+.*?\([A-D]\)\s*\S+", re.DOTALL)

HIGHLIGHT_COLOR_MAP: dict[str, tuple[int, int, int]] = {
    "red": (230, 45, 45),
    "green": (35, 195, 75),
    "blue": (40, 125, 240),
    "yellow": (245, 205, 30),
    "cyan": (30, 210, 225),
    "magenta": (225, 45, 200),
}


# ---------------------------------------------------------------------------
# Core EXIF-Safe Image Loader & Normalization Helpers
# ---------------------------------------------------------------------------
def load_upright_rgb(img_or_path: Any, base_dir: Path | None = None) -> Image.Image:
    """Apply EXIF orientation transpose BEFORE any pixel read, overlay, or resize."""
    if isinstance(img_or_path, Image.Image):
        return ImageOps.exif_transpose(img_or_path).convert("RGB")
    p = Path(str(img_or_path))
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    with Image.open(p) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def normalize_option_letter(raw: Any, *, allow_none: bool = False) -> str | None:
    """Normalize 'A', '(B)', ' b ' -> 'A'|'B'|'C'|'D'; raise ValueError on invalid values."""
    if raw is None:
        if allow_none:
            return None
        raise ValueError("Option letter cannot be None")
    cleaned = str(raw).strip().strip("()").strip().upper()
    if cleaned not in VALID_OPTIONS:
        raise ValueError(f"Invalid option letter {raw!r}; expected one of {sorted(VALID_OPTIONS)}")
    return cleaned


def _require_json_bool(raw: Any, field_name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    raise ValueError(f"Field '{field_name}' must be a JSON boolean (true/false), got {raw!r} ({type(raw).__name__})")


def _normalize_enum(raw: Any, allowed: tuple[str, ...], field_name: str, *, allow_none: bool = False) -> str | None:
    if raw is None:
        if allow_none:
            return None
        raise ValueError(f"Field '{field_name}' cannot be None")
    val = str(raw).strip().lower()
    if val not in allowed:
        raise ValueError(f"Invalid {field_name}={raw!r}; expected one of {allowed}")
    return val


def _normalize_mode(raw: Any) -> str | None:
    if raw is None:
        return None
    val = str(raw).strip().lower()
    if val in {"inspect", "inspect_v45", "trace_inspect", "inspect_mode"}:
        return "inspect"
    if val in {"mcq", "bare_mcq", "mode_b_bare", "mode_b", "mcq_bare"}:
        return "mcq"
    raise ValueError(f"Unsupported mode={raw!r}; expected 'inspect' or 'mcq'")


def _cluster_key(rec: dict[str, Any]) -> str:
    """Resolve parent-world / real-video cluster identifier for clustered bootstrap & sensitivity."""
    boot_cid = rec.get("_boot_cluster_id")
    if boot_cid is not None and str(boot_cid).strip() != "":
        return str(boot_cid)
    for field in ("cluster_id", "real_scene_id", "video_id", "parent_world_id", "family_id", "scene_id", "group_id"):
        val = rec.get(field)
        if val is not None and str(val).strip() != "":
            return str(val)
    return str(rec.get("id", "unknown_cluster"))


# ---------------------------------------------------------------------------
# Legacy Day-1 Pilot Functions (100% Backwards-Compatible!)
# ---------------------------------------------------------------------------
def _extract_action(text: str) -> str | None:
    explicit = [m.group(1).upper() for m in ACTION_RE.finditer(text)]
    if explicit:
        distinct = set(explicit)
        return next(iter(distinct)) if len(distinct) == 1 else None
    bare = {m.group(1).upper() for m in BARE_ACTION_RE.finditer(text)}
    if len(bare) == 1:
        return next(iter(bare))
    return None


def parse_prediction(raw_text: str) -> dict[str, str | None]:
    """Legacy Day-1 Mode A / Mode B / 8-action parser kept for test_day1_pilots_cpu.py compatibility."""
    text = raw_text.strip()
    action = _extract_action(text)

    explicit_opts: set[str] = set()
    for m in LEGACY_ANSWER_PAREN_RE.finditer(text):
        explicit_opts.add(m.group(1).upper())
    for m in LEGACY_ANSWER_LETTER_RE.finditer(text):
        explicit_opts.add(m.group(1).upper())
    if len(explicit_opts) > 1:
        return {"frame": None, "evidence": None, "option": None, "action": action}

    mode_a_matches = list(MODE_A_RE.finditer(text))
    if mode_a_matches:
        distinct_tuples = {(m.group(1).lower(), m.group(2).lower(), m.group(3).upper()) for m in mode_a_matches}
        if len(distinct_tuples) > 1:
            return {"frame": None, "evidence": None, "option": None, "action": action}
        fr, ev, opt = next(iter(distinct_tuples))
        return {"frame": fr, "evidence": ev, "option": opt, "action": action}

    if len(explicit_opts) == 1:
        return {"frame": None, "evidence": None, "option": next(iter(explicit_opts)), "action": action}

    m = LEGACY_BARE_PAREN_RE.match(text)
    if m:
        return {"frame": None, "evidence": None, "option": m.group(1).upper(), "action": action}

    distinct_paren = {opt.upper() for opt in LEGACY_FALLBACK_PAREN_RE.findall(text)}
    if len(distinct_paren) == 1:
        return {"frame": None, "evidence": None, "option": next(iter(distinct_paren)), "action": action}
    return {"frame": None, "evidence": None, "option": None, "action": action}


def _validate_scored_bundles(groups: dict[tuple[str, str], list[dict[str, Any]]]) -> None:
    """Legacy bundle completeness validator (rejects unknown legacy bundle_ prefixes too)."""
    for (ptype, gid), members in groups.items():
        spec = SCORED_BUNDLE_SPECS.get(ptype)
        if spec is None:
            continue
        if len(members) < spec["min_members"]:
            raise ValueError(
                f"Malformed {ptype} bundle group_id={gid!r}: got {len(members)} member(s), "
                f"requires >= {spec['min_members']}."
            )
        member_ids = [m.get("id") for m in members if m.get("id") is not None]
        if len(member_ids) != len(set(member_ids)):
            raise ValueError(f"Duplicate item IDs inside {ptype} bundle group_id={gid!r}")

        golds = {m["gold_option"] for m in members if m.get("gold_option") is not None}
        if len(golds) < spec["min_distinct_golds"]:
            raise ValueError(
                f"Non-counterfactual {ptype} bundle group_id={gid!r}: gold options={sorted(golds)}, "
                f"requires >= {spec['min_distinct_golds']} distinct gold answers."
            )
        if ptype == "occ_triplet":
            has_unans = any(bool(m.get("is_unanswerable", False)) for m in members)
            has_ans = any(not bool(m.get("is_unanswerable", False)) for m in members)
            if not (has_unans and has_ans):
                raise ValueError(
                    f"Malformed occ_triplet bundle group_id={gid!r}: requires both unanswerable and answerable members."
                )


def compute_trace_metrics(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """Legacy Day-1 shortcut-proof S_TRACE, FSD, FAR, paired Delta_SMB metrics (100% compatible)."""
    n_total = len(records)
    if n_total == 0:
        return {"n_items": 0}

    norm_records: list[dict[str, Any]] = []
    for r in records:
        gold = normalize_option_letter(r.get("gold_option"), allow_none=True)
        pred = normalize_option_letter(r.get("pred_option"), allow_none=True)
        abst = normalize_option_letter(r.get("abstention_option"), allow_none=True)
        is_unans = _require_json_bool(r.get("is_unanswerable", False), "is_unanswerable")
        norm_records.append(
            {**r, "gold_option": gold, "pred_option": pred, "abstention_option": abst, "is_unanswerable": is_unans}
        )

    opt_items = [r for r in norm_records if r["gold_option"] is not None]
    raw_acc = sum(1 for r in opt_items if r["pred_option"] == r["gold_option"]) / len(opt_items) if opt_items else None

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    far_eligible = 0
    false_abstentions = 0
    unans_total = 0
    unsupported_assertions = 0
    paired_smb_diffs: list[float] = []
    guidance_total = 0
    guidance_hits = 0

    for r in norm_records:
        ptype = r.get("probe_type")
        gid = r.get("group_id")
        if ptype is not None and gid is not None and str(gid) != "":
            groups[(str(ptype), str(gid))].append(r)

        if r["is_unanswerable"]:
            unans_total += 1
            abst = r["abstention_option"]
            if r["pred_option"] is not None and (abst is None or r["pred_option"] != abst):
                unsupported_assertions += 1
        elif r["abstention_option"] is not None:
            far_eligible += 1
            if r["pred_option"] == r["abstention_option"]:
                false_abstentions += 1

        if r.get("blind_correct") is not None and r["gold_option"] is not None:
            sighted_ok = 1.0 if r["pred_option"] == r["gold_option"] else 0.0
            blind_ok = 1.0 if bool(r["blind_correct"]) else 0.0
            paired_smb_diffs.append(sighted_ok - blind_ok)

        valid_actions = r.get("valid_actions")
        if valid_actions:
            valid_set = {str(a).strip().upper() for a in valid_actions}
            guidance_total += 1
            if r.get("pred_action") in valid_set:
                guidance_hits += 1

    _validate_scored_bundles(groups)

    def _member_passed(m: dict[str, Any]) -> bool:
        opt_ok = True if m["gold_option"] is None else (m["pred_option"] == m["gold_option"])
        frame_ok = True if m.get("gold_frame") is None else (m.get("pred_frame") == str(m["gold_frame"]).lower())
        valid_acts = m.get("valid_actions")
        act_ok = True if not valid_acts else (m.get("pred_action") in {str(a).strip().upper() for a in valid_acts})
        return opt_ok and frame_ok and act_ok

    def group_joint(ptype: str) -> tuple[float | None, int]:
        vals = [all(_member_passed(m) for m in members) for (t, _), members in groups.items() if t == ptype]
        if not vals:
            return None, 0
        return sum(vals) / len(vals), len(vals)

    j_allo, n_allo = group_joint("allo_cf")
    j_ego, n_ego = group_joint("ego_flip")
    c_occ, n_occ = group_joint("occ_triplet")
    fsd, n_fsd = group_joint("frame_switch")
    ep_succ, n_ep = group_joint("inspect_episode")

    s_trace = None
    if j_allo is not None and j_ego is not None and c_occ is not None:
        s_trace = round(100.0 * (0.4 * j_allo + 0.3 * j_ego + 0.3 * c_occ), 3)

    far = (false_abstentions / far_eligible) if far_eligible > 0 else None
    uar = (unsupported_assertions / unans_total) if unans_total > 0 else None
    delta_smb = (sum(paired_smb_diffs) / len(paired_smb_diffs)) if paired_smb_diffs else None
    guid_succ = (guidance_hits / guidance_total) if guidance_total > 0 else None

    return {
        "n_items": n_total,
        "item_accuracy": round(100.0 * raw_acc, 3) if raw_acc is not None else None,
        "J_allo_CF": round(100.0 * j_allo, 3) if j_allo is not None else None,
        "n_allo_groups": n_allo,
        "J_ego": round(100.0 * j_ego, 3) if j_ego is not None else None,
        "n_ego_groups": n_ego,
        "C_occ": round(100.0 * c_occ, 3) if c_occ is not None else None,
        "n_occ_groups": n_occ,
        "FSD_pct": round(100.0 * fsd, 3) if fsd is not None else None,
        "n_fsd_groups": n_fsd,
        "S_TRACE": s_trace,
        "FAR_pct": round(100.0 * far, 3) if far is not None else None,
        "n_far_eligible": far_eligible,
        "unsupported_assertion_rate_pct": round(100.0 * uar, 3) if uar is not None else None,
        "n_unanswerable": unans_total,
        "guidance_success_pct": round(100.0 * guid_succ, 3) if guid_succ is not None else None,
        "n_guidance_items": guidance_total,
        "episode_success_pct": round(100.0 * ep_succ, 3) if ep_succ is not None else None,
        "n_episodes": n_ep,
        "Delta_SMB_pp": round(100.0 * delta_smb, 3) if delta_smb is not None else None,
        "n_blind_paired": len(paired_smb_diffs),
    }


def load_custom_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load custom judge/eval JSONL with Line-1 EXIF transpose (supports both legacy and v5 rows)."""
    return load_eval_jsonl(jsonl_path)


# ---------------------------------------------------------------------------
# Strict Ordered 4-Line Inspect Parser + Epistemic Tuple Validator + Bare MCQ
# ---------------------------------------------------------------------------
def strip_thinking_and_specials(raw_text: str) -> tuple[str, str | None]:
    """Strip Gemma 4 <|channel>thought...<channel|> blocks and turn/EOS tokens safely.

    If a thinking block opened but never closed (truncated at max_new_tokens), returns clean_text=''
    so unfinished reasoning cannot leak into final parsed fields.
    """
    thoughts: list[str] = []

    def _collect(m: re.Match[str]) -> str:
        body = m.group(1) if m.group(1) is not None else (m.group(2) if m.lastindex and m.lastindex >= 2 else "")
        thoughts.append(str(body or "").strip())
        return ""

    text = THINK_BLOCK_RE.sub(_collect, raw_text)
    unclosed = UNCLOSED_THINK_RE.search(text)
    if unclosed is not None:
        thoughts.append(unclosed.group(0).split("\n", 1)[-1].strip())
        text = text[: unclosed.start()]

    text = SPECIAL_STRIP_RE.sub("", text).strip()
    thinking_trace = "\n---\n".join(t for t in thoughts if t) if thoughts else None
    return text, thinking_trace


def validate_inspect_tuple(
    evidence: str | None,
    seen: str | None,
    answer: str | None,
    next_action: str | None,
) -> tuple[bool, str | None]:
    """Validate enum membership AND epistemic consistency of a 4-tuple (Evidence, Seen, Answer, Next).

    Epistemic rules:
      - visible -> seen in {"photo1", "photo2"}, answer in {"yes", "left", "right"}, next == "none"
      - hidden  -> seen == "none", answer == "unknown", next in INSPECT_NEXT_VALUES
      - absent  -> seen == "none", answer == "no", next == "none"
    """
    if evidence not in INSPECT_EVIDENCE_VALUES:
        return False, f"invalid_evidence:{evidence!r}"
    if seen not in INSPECT_SEEN_VALUES:
        return False, f"invalid_seen:{seen!r}"
    if answer not in INSPECT_ANSWER_VALUES:
        return False, f"invalid_answer:{answer!r}"
    if next_action not in INSPECT_NEXT_VALUES:
        return False, f"invalid_next:{next_action!r}"

    if evidence == "visible":
        if seen not in ("photo1", "photo2"):
            return False, f"visible_requires_photo1_or_photo2_seen:{seen!r}"
        if answer not in ("yes", "left", "right"):
            return False, f"visible_requires_yes_left_or_right_answer:{answer!r}"
        if next_action != "none":
            return False, f"visible_requires_none_next:{next_action!r}"
    elif evidence == "hidden":
        if seen != "none":
            return False, f"hidden_requires_none_seen:{seen!r}"
        if answer != "unknown":
            return False, f"hidden_requires_unknown_answer:{answer!r}"
    elif evidence == "absent":
        if seen != "none":
            return False, f"absent_requires_none_seen:{seen!r}"
        if answer != "no":
            return False, f"absent_requires_no_answer:{answer!r}"
        if next_action != "none":
            return False, f"absent_requires_none_next:{next_action!r}"
    return True, None


def parse_inspect_prediction(raw_text: str) -> dict[str, Any]:
    """Strictly parse v5 4-line Inspect Mode output.

    Requires EXACTLY 4 non-empty lines in EXACT order (`Evidence`, `Seen`, `Answer`, `Next`),
    zero extra/reordered/duplicate lines, valid enum values, AND epistemic consistency via
    `validate_inspect_tuple`. Any violation sets `parse_ok=False`!
    """
    clean_text, thinking = strip_thinking_and_specials(raw_text)
    non_empty = [ln.strip() for ln in clean_text.splitlines() if ln.strip()]

    # Detect duplicate/conflicting field keys across all lines even when line count != 4
    seen_keys: list[str] = []
    for ln in non_empty:
        km = ANY_INSPECT_KEY_RE.match(ln)
        if km:
            seen_keys.append(km.group(1).lower())
    has_conflict = len(seen_keys) != len(set(seen_keys))

    if len(non_empty) != 4:
        return {
            "mode": "inspect",
            "evidence": None,
            "seen": None,
            "answer": None,
            "next": None,
            "parse_ok": False,
            "tuple_valid": False,
            "has_conflict": has_conflict,
            "parse_error": f"expected_4_lines_got_{len(non_empty)}",
            "thinking": thinking,
        }

    allowed_by_field: dict[str, tuple[str, ...]] = {
        "evidence": INSPECT_EVIDENCE_VALUES,
        "seen": INSPECT_SEEN_VALUES,
        "answer": INSPECT_ANSWER_VALUES,
        "next": INSPECT_NEXT_VALUES,
    }
    parsed: dict[str, str | None] = {"evidence": None, "seen": None, "answer": None, "next": None}
    errors: list[str] = []

    for expected_key, line in zip(INSPECT_ORDERED_FIELDS, non_empty, strict=True):
        m = INSPECT_LINE_RE.match(line)
        if not m:
            errors.append(f"malformed_line_{expected_key}")
            continue
        actual_key = m.group(1).lower()
        val = m.group(2).lower()
        if actual_key != expected_key:
            errors.append(f"out_of_order_expected_{expected_key}_got_{actual_key}")
            continue
        if val not in allowed_by_field[expected_key]:
            errors.append(f"invalid_enum_{expected_key}:{val}")
            continue
        parsed[expected_key] = val

    if errors or has_conflict:
        return {
            "mode": "inspect",
            "evidence": parsed["evidence"],
            "seen": parsed["seen"],
            "answer": parsed["answer"],
            "next": parsed["next"],
            "parse_ok": False,
            "tuple_valid": False,
            "has_conflict": has_conflict,
            "parse_error": ";".join(errors) if errors else "duplicate_field",
            "thinking": thinking,
        }

    tuple_ok, tuple_err = validate_inspect_tuple(parsed["evidence"], parsed["seen"], parsed["answer"], parsed["next"])
    return {
        "mode": "inspect",
        "evidence": parsed["evidence"],
        "seen": parsed["seen"],
        "answer": parsed["answer"],
        "next": parsed["next"],
        "parse_ok": tuple_ok,
        "tuple_valid": tuple_ok,
        "has_conflict": False,
        "parse_error": tuple_err,
        "thinking": thinking,
    }


def parse_mcq_prediction(raw_text: str) -> dict[str, Any]:
    """Strictly parse v5 Bare MCQ Mode `(<X>)` output (rejecting conflicting answers & echoed stems)."""
    clean_text, thinking = strip_thinking_and_specials(raw_text)

    bare_m = BARE_PAREN_RE.match(clean_text)
    if bare_m:
        return {
            "mode": "mcq",
            "option": bare_m.group(1).upper(),
            "strict_bare": True,
            "parse_ok": True,
            "has_conflict": False,
            "thinking": thinking,
        }

    explicit_opts: set[str] = set()
    for m in ANSWER_PAREN_RE.finditer(clean_text):
        explicit_opts.add(m.group(1).upper())
    for m in ANSWER_LETTER_RE.finditer(clean_text):
        explicit_opts.add(m.group(1).upper())

    if len(explicit_opts) > 1:
        return {
            "mode": "mcq",
            "option": None,
            "strict_bare": False,
            "parse_ok": False,
            "has_conflict": True,
            "thinking": thinking,
        }

    if len(explicit_opts) == 1:
        return {
            "mode": "mcq",
            "option": next(iter(explicit_opts)),
            "strict_bare": False,
            "parse_ok": True,
            "has_conflict": False,
            "thinking": thinking,
        }

    all_paren = {opt.upper() for opt in ALL_PAREN_OPT_RE.findall(clean_text)}
    if len(all_paren) > 1 or INLINE_OPT_LIST_RE.search(clean_text):
        return {
            "mode": "mcq",
            "option": None,
            "strict_bare": False,
            "parse_ok": False,
            "has_conflict": len(all_paren) > 1,
            "thinking": thinking,
        }

    if len(all_paren) == 1:
        return {
            "mode": "mcq",
            "option": next(iter(all_paren)),
            "strict_bare": False,
            "parse_ok": True,
            "has_conflict": False,
            "thinking": thinking,
        }

    return {
        "mode": "mcq",
        "option": None,
        "strict_bare": False,
        "parse_ok": False,
        "has_conflict": False,
        "thinking": thinking,
    }


def parse_v45_prediction(raw_text: str, *, mode: str = "inspect") -> dict[str, Any]:
    """Dispatch parser for v5 Inspect Mode or Bare MCQ Mode."""
    norm = _normalize_mode(mode)
    if norm == "inspect":
        return parse_inspect_prediction(raw_text)
    return parse_mcq_prediction(raw_text)


# ---------------------------------------------------------------------------
# Exact A-D TRACE-CF-Bench Bundle Cell Validator (Pre-Permutation Semantics!)
# ---------------------------------------------------------------------------
def _extract_semantic_answer(row: dict[str, Any]) -> str | None:
    """Return canonical pre-permutation semantic answer (NEVER raw permuted MCQ letter A/B/C/D)."""
    sem = row.get("semantic_answer")
    if sem is not None and str(sem).strip() != "":
        return str(sem).strip().lower()
    mode = _normalize_mode(row.get("mode", "inspect")) or "inspect"
    if mode == "inspect":
        ev = row.get("gold_evidence")
        ans = row.get("gold_answer")
        if ev is not None and ans is not None:
            return f"{str(ev).lower()}:{str(ans).lower()}"
        return None
    if bool(row.get("is_unanswerable", False)):
        return "hidden:unknown"
    return None


def validate_cf_bundles(rows: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Strictly validate all TRACE-CF-Bench A-D bundles at load/score time (pre-permutation semantics).

    Rejects:
      - Duplicate global item IDs or duplicate cell_role/cell_id within a bundle.
      - Unknown bundle_type (anything outside bundle_A_occ, bundle_B_frame, bundle_C_sliver, bundle_D_twoview).
      - Incomplete or oversized bundles, missing required cell roles, or missing semantic_answer on MCQ cells.
      - Broken semantic counterfactual contrasts:
        * bundle_A_occ: closed_present & closed_deleted must both be hidden/unknown with identical valid_next;
          open_present visible/yes; open_deleted absent/no/['none'].
        * bundle_B_frame: subject frame MUST flip (yaw0_subject != yaw180_subject) while camera frame MUST
          stay invariant (yaw0_camera == yaw180_camera) in pre-permutation semantic answers!
        * bundle_C_sliver: sliver_visible (answerable) vs occluded_hidden (unanswerable).
        * bundle_D_twoview: 2-4 cells with reveals (answerable) & still_hidden (unanswerable) and >= 2 semantics.
    """
    all_ids = [str(r.get("id")) for r in rows]
    if len(all_ids) != len(set(all_ids)):
        seen: set[str] = set()
        dups = sorted({x for x in all_ids if x in seen or seen.add(x)})  # type: ignore[func-returns-value]
        raise ValueError(f"Duplicate item IDs detected in evaluation set: {dups[:10]}")

    bundles: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        btype = row.get("bundle_type")
        if btype is None:
            ptype = str(row.get("probe_type") or "")
            if ptype.startswith("bundle_"):
                btype = ptype
        if btype is None:
            continue
        btype_s = str(btype).strip()
        if btype_s not in TRACE_CF_BUNDLE_SPECS:
            raise ValueError(
                f"Unknown TRACE-CF-Bench bundle_type={btype_s!r} on item {row.get('id')!r}; "
                f"expected one of {sorted(TRACE_CF_BUNDLE_SPECS)}"
            )
        bid = row.get("bundle_id") if row.get("bundle_id") is not None else row.get("group_id")
        if bid is None or str(bid).strip() == "":
            raise ValueError(f"Row {row.get('id')!r} with bundle_type={btype_s!r} missing bundle_id/group_id")
        bundles[(btype_s, str(bid))].append(row)

    for (btype, bid), members in bundles.items():
        spec = TRACE_CF_BUNDLE_SPECS[btype]
        if not (spec["min_cells"] <= len(members) <= spec["max_cells"]):
            raise ValueError(
                f"Malformed {btype} bundle_id={bid!r}: got {len(members)} cell(s), "
                f"expected [{spec['min_cells']}, {spec['max_cells']}]."
            )

        roles: dict[str, dict[str, Any]] = {}
        semantics: list[str] = []
        for m in members:
            role = m.get("cell_role") or m.get("cell_id")
            if role is None or str(role).strip() == "":
                raise ValueError(f"Bundle {btype} ({bid}) cell {m.get('id')!r} missing required cell_role/cell_id")
            role_s = str(role).strip()
            if role_s in roles:
                raise ValueError(f"Duplicate cell_role={role_s!r} inside {btype} bundle_id={bid!r}")
            roles[role_s] = m

            sem = _extract_semantic_answer(m)
            if sem is None:
                raise ValueError(
                    f"Bundle {btype} ({bid}) cell {m.get('id')!r} missing pre-permutation semantic_answer "
                    "(never validate counterfactual bundles using post-permutation MCQ letters!)"
                )
            semantics.append(sem)

        missing_roles = set(spec["required_roles"]) - set(roles.keys())
        if missing_roles:
            raise ValueError(
                f"Incomplete {btype} bundle_id={bid!r}: missing required cell roles {sorted(missing_roles)}"
            )
        if len(set(semantics)) < spec["min_distinct_semantics"]:
            raise ValueError(
                f"Non-counterfactual {btype} bundle_id={bid!r}: pre-permutation semantic answers={sorted(set(semantics))}, "
                f"requires >= {spec['min_distinct_semantics']} distinct semantic answers."
            )

        if btype == "bundle_A_occ":
            cp = roles["closed_present"]
            cd = roles["closed_deleted"]
            op = roles["open_present"]
            od = roles["open_deleted"]
            if not (bool(cp.get("is_unanswerable")) and bool(cd.get("is_unanswerable"))):
                raise ValueError(f"bundle_A_occ ({bid}): closed_present & closed_deleted must both be unanswerable")
            if set(cp.get("valid_next") or []) != set(cd.get("valid_next") or []):
                raise ValueError(
                    f"bundle_A_occ ({bid}): target-free invariant violated — closed_present valid_next "
                    f"{cp.get('valid_next')} != closed_deleted valid_next {cd.get('valid_next')}"
                )
            if _extract_semantic_answer(cp) != _extract_semantic_answer(cd):
                raise ValueError(f"bundle_A_occ ({bid}): closed_present & closed_deleted must share hidden semantic")
            if bool(op.get("is_unanswerable")) or bool(od.get("is_unanswerable")):
                raise ValueError(f"bundle_A_occ ({bid}): open_present & open_deleted must both be answerable")
            if op.get("mode") == "inspect" and op.get("gold_evidence") != "visible":
                raise ValueError(f"bundle_A_occ ({bid}): open_present must have gold_evidence='visible'")
            if od.get("mode") == "inspect" and (od.get("gold_evidence") != "absent" or od.get("gold_answer") != "no"):
                raise ValueError(
                    f"bundle_A_occ ({bid}): open_deleted must have gold_evidence='absent', gold_answer='no'"
                )

        elif btype == "bundle_B_frame":
            s0 = _extract_semantic_answer(roles["yaw0_subject"])
            s180 = _extract_semantic_answer(roles["yaw180_subject"])
            c0 = _extract_semantic_answer(roles["yaw0_camera"])
            c180 = _extract_semantic_answer(roles["yaw180_camera"])
            if s0 == s180:
                raise ValueError(
                    f"bundle_B_frame ({bid}): subject-frame semantic answer failed to flip between yaw0 ({s0}) and yaw180 ({s180})"
                )
            if c0 != c180:
                raise ValueError(
                    f"bundle_B_frame ({bid}): camera-frame semantic answer failed invariance between yaw0 ({c0}) and yaw180 ({c180})"
                )

        elif btype == "bundle_C_sliver":
            sv = roles["sliver_visible"]
            oh = roles["occluded_hidden"]
            if bool(sv.get("is_unanswerable")) or not bool(oh.get("is_unanswerable")):
                raise ValueError(
                    f"bundle_C_sliver ({bid}): requires sliver_visible answerable & occluded_hidden unanswerable"
                )

        elif btype == "bundle_D_twoview":
            rev = roles["reveals"]
            sh = roles["still_hidden"]
            if bool(rev.get("is_unanswerable")) or not bool(sh.get("is_unanswerable")):
                raise ValueError(f"bundle_D_twoview ({bid}): requires reveals answerable & still_hidden unanswerable")

    return bundles


# ---------------------------------------------------------------------------
# Prompt Profiles & 4-Condition Day-4 Triage Transforms
# ---------------------------------------------------------------------------
def apply_prompt_profile(
    question: str,
    *,
    mode: str,
    profile: str,
    has_two_views: bool = False,
) -> tuple[str | None, str]:
    """Build (system_prompt, user_text) for prompt profiles P0, P1, and P1_think."""
    if profile not in PROMPT_PROFILES:
        raise ValueError(f"Unknown prompt_profile={profile!r}; expected one of {sorted(PROMPT_PROFILES)}")
    norm_mode = _normalize_mode(mode) or "inspect"
    q_text = question.strip()

    if profile == "P0":
        if norm_mode == "inspect":
            if "Evidence:" not in q_text and "TRACE Inspect" not in q_text:
                q_text = f"{q_text}\n{INSPECT_SCHEMA_REMINDER}"
            elif INSPECT_SEEN_RULE not in q_text:
                q_text = f"{q_text}\n{INSPECT_SEEN_RULE}"
            return None, q_text
        if "parentheses" not in q_text.lower() and "only (" not in q_text.lower():
            q_text = f"{q_text}\nReply with only the option letter in parentheses, e.g. (A)."
        return None, q_text

    if norm_mode == "inspect":
        sys_prompt = P1_SYSTEM_PROMPT_INSPECT
        prefix = "TRACE Inspect (2 photos: photo1 then photo2)\n" if has_two_views else "TRACE Inspect\n"
        if "TRACE Inspect" not in q_text:
            q_text = f"{prefix}{q_text}"
        if "Evidence:" not in q_text:
            q_text = f"{q_text}\n{INSPECT_SCHEMA_REMINDER}"
        return sys_prompt, q_text

    sys_prompt = P1_SYSTEM_PROMPT_MCQ
    if "only the option letter" not in q_text.lower() and "only (<" not in q_text.lower():
        q_text = f"{q_text}\nReply with ONLY the single option letter in parentheses, e.g. (A)."
    return sys_prompt, q_text


def _draw_highlight_overlay(
    img: Image.Image,
    highlight_boxes: list[dict[str, Any]] | None,
    img_index: int,
) -> Image.Image:
    out = img.copy()
    w, h = out.size
    boxes_for_img: list[dict[str, Any]] = []
    if highlight_boxes:
        for b in highlight_boxes:
            if int(b.get("image_index", 0)) == img_index:
                boxes_for_img.append(b)

    if not boxes_for_img:
        return ImageEnhance.Contrast(out).enhance(1.15)

    draw = ImageDraw.Draw(out)
    stroke = max(3, min(w, h) // 160)
    for idx, box in enumerate(boxes_for_img):
        coords = box.get("bbox_norm")
        if not coords or len(coords) != 4:
            continue
        x0 = max(0, min(w - 1, int(round(float(coords[0]) * w))))
        y0 = max(0, min(h - 1, int(round(float(coords[1]) * h))))
        x1 = max(x0 + 1, min(w - 1, int(round(float(coords[2]) * w))))
        y1 = max(y0 + 1, min(h - 1, int(round(float(coords[3]) * h))))
        color_name = str(box.get("color", ("red", "cyan", "yellow", "green")[idx % 4])).lower()
        rgb = HIGHLIGHT_COLOR_MAP.get(color_name, (230, 45, 45))
        draw.rectangle([x0, y0, x1, y1], outline=rgb, width=stroke)
    return out


def _draw_geometry_arrows(
    img: Image.Image,
    geometry_arrows: list[dict[str, Any]] | None,
    img_index: int,
) -> Image.Image:
    if not geometry_arrows:
        return img
    out = img.copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)
    stroke = max(3, min(w, h) // 150)
    for arrow in geometry_arrows:
        if int(arrow.get("image_index", 0)) != img_index:
            continue
        start = arrow.get("start_norm")
        end = arrow.get("end_norm")
        if not start or not end or len(start) != 2 or len(end) != 2:
            continue
        p0 = (int(round(float(start[0]) * w)), int(round(float(start[1]) * h)))
        p1 = (int(round(float(end[0]) * w)), int(round(float(end[1]) * h)))
        rgb = HIGHLIGHT_COLOR_MAP.get(str(arrow.get("color", "cyan")).lower(), (30, 210, 225))
        draw.line([p0, p1], fill=rgb, width=stroke)
        r = max(4, stroke + 2)
        draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill=rgb)
    return out


def _format_geometry_hints(row: dict[str, Any]) -> str:
    cue = row.get("geometry_cue")
    if isinstance(cue, str) and cue.strip():
        return f"Geometry Cues: {cue.strip()}"
    hints = row.get("geometry_hints")
    if isinstance(hints, dict) and hints:
        parts = [f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in sorted(hints.items())]
        return "Geometry Cues: " + "; ".join(parts)
    fallback_parts: list[str] = []
    if row.get("reference_frame"):
        fallback_parts.append(f"frame={row['reference_frame']}")
    if row.get("occluder_label"):
        fallback_parts.append(f"potential_occluder={row['occluder_label']}")
    if row.get("subject_facing"):
        fallback_parts.append(f"subject_facing={row['subject_facing']}")
    if fallback_parts:
        return "Geometry Cues: " + "; ".join(fallback_parts)
    return "Geometry Cues: Check occluder depth ordering, hidden space behind obstacles, and requested frame."


def apply_triage_condition(
    images: list[Image.Image],
    question: str,
    row: dict[str, Any],
    condition: str,
) -> tuple[list[Image.Image], str]:
    """Transform (images, question) for Day-4 4-condition triage."""
    if condition not in TRIAGE_CONDITIONS:
        raise ValueError(f"Unknown triage_condition={condition!r}; expected one of {TRIAGE_CONDITIONS}")

    if condition == "natural_orig":
        return list(images), question

    canonical_q = str(row.get("canonical_question") or "").strip()
    if canonical_q:
        q_out = canonical_q
    else:
        mode = row.get("mode", "inspect")
        if mode == "inspect":
            q_out = (
                question if "TRACE Inspect" in question else f"TRACE Inspect\n{question}\n{INSPECT_SCHEMA_REMINDER}"
            )
        else:
            q_out = question

    if condition == "canonical_orig":
        return list(images), q_out

    boxes = row.get("highlight_boxes")
    highlighted = [_draw_highlight_overlay(im, boxes, idx) for idx, im in enumerate(images)]
    if condition == "canonical_highlight":
        if boxes:
            legend = ", ".join(
                f"{b.get('color', 'red')} box = {b.get('label', 'region')}" for b in boxes if b.get("label")
            )
            if legend:
                q_out = f"{q_out}\nVisual Highlight Legend: {legend}."
        return highlighted, q_out

    arrows = row.get("geometry_arrows")
    geo_imgs = [_draw_geometry_arrows(im, arrows, idx) for idx, im in enumerate(highlighted)]
    geo_block = _format_geometry_hints(row)
    return geo_imgs, f"{q_out}\n{geo_block}"


def summarize_triage_conditions(cond_metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Diagnose phrasing vs visual-grounding vs geometry-reasoning gaps from 4-condition triage metrics."""
    missing = [c for c in TRIAGE_CONDITIONS if c not in cond_metrics]
    if missing:
        raise ValueError(f"Missing triage conditions: {missing}; expected all of {TRIAGE_CONDITIONS}")

    acc = {c: float(cond_metrics[c]["item_accuracy"]) for c in TRIAGE_CONDITIONS}
    phrasing_gap = round(acc["canonical_orig"] - acc["natural_orig"], 3)
    visual_gap = round(acc["canonical_highlight"] - acc["canonical_orig"], 3)
    geometry_gap = round(acc["canonical_geometry"] - acc["canonical_highlight"], 3)
    residual_gap = round(100.0 - acc["canonical_geometry"], 3)

    gaps = {
        "phrasing_gap_pp": phrasing_gap,
        "visual_grounding_gap_pp": visual_gap,
        "geometry_reasoning_gap_pp": geometry_gap,
    }
    dominant_name, dominant_val = max(gaps.items(), key=lambda kv: kv[1])
    recommendations = {
        "phrasing_gap_pp": "Expand conversational phrasing diversity in the bounded 1k-2k rescue run.",
        "visual_grounding_gap_pp": "Increase Blender clutter/sliver/ISP realism and hard real-like lighting cues.",
        "geometry_reasoning_gap_pp": "Focus rescue batch on explicit 3D frame/occlusion counterfactual pairs.",
    }
    if dominant_val <= 2.0 and residual_gap > 15.0:
        dominant_name = "residual_capacity_or_label_gap"
        rec = "Inspect failure items manually; narrow scope to the single spatial family with clean lift."
    else:
        rec = recommendations[dominant_name]

    return {
        "accuracies_pct": acc,
        **gaps,
        "residual_gap_pp": residual_gap,
        "dominant_bottleneck": dominant_name,
        "rescue_recommendation": rec,
    }


# ---------------------------------------------------------------------------
# Processor Verification & Model Inference
# ---------------------------------------------------------------------------
def configure_processor_soft_tokens(processor: Any, target_soft_tokens: int) -> None:
    """Explicitly update Gemma 4 processor soft-token attributes in-memory (e.g. 560 -> 1120 for P1_think)."""
    if target_soft_tokens not in PROBE_EXACT_SIZES:
        raise ValueError(f"Unsupported target_soft_tokens={target_soft_tokens}; expected {sorted(PROBE_EXACT_SIZES)}")
    if hasattr(processor, "image_seq_length"):
        processor.image_seq_length = target_soft_tokens
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is not None:
        if hasattr(img_proc, "max_soft_tokens"):
            img_proc.max_soft_tokens = target_soft_tokens
        if hasattr(img_proc, "image_seq_length"):
            img_proc.image_seq_length = target_soft_tokens


def resolve_processor_image_token(processor: Any) -> tuple[str, int]:
    """Resolve (image_token_str, image_token_id) across Gemma-4, Qwen3.5, and Ministral-3 processors."""
    tok = getattr(processor, "tokenizer", processor)
    for cand in (
        getattr(processor, "image_token", None),
        getattr(tok, "image_token", None),
        "<|image|>",
        "<|image_pad|>",
        "[IMG]",
        "<image>",
    ):
        if isinstance(cand, str) and cand:
            tid = tok.convert_tokens_to_ids(cand)
            if isinstance(tid, int) and tid >= 0:
                return cand, tid
    return "<|image|>", -1


def ensure_deterministic_system_message(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    default_system_prompt: str = DETERMINISTIC_DEFAULT_SYSTEM_PROMPT,
) -> list[dict[str, Any]]:
    """Prepend a fixed date-free system prompt for templates using `strftime_now` (e.g. Ministral-3)."""
    if not messages or messages[0].get("role") in ("system", "developer"):
        return messages
    ct = str(
        getattr(processor, "chat_template", None)
        or getattr(getattr(processor, "tokenizer", None), "chat_template", None)
        or ""
    )
    if "strftime_now" not in ct:
        return messages
    return [{"role": "system", "content": [{"type": "text", "text": default_system_prompt}]}, *messages]


def configure_processor_image_bounds(
    processor: Any,
    *,
    max_image_pixels: int | None = None,
    max_image_edge: int | None = None,
) -> None:
    """Apply optional uniform pixel-budget or longest-edge cap identically across Base and Final arms."""
    img_proc = getattr(processor, "image_processor", None)
    if img_proc is None:
        return
    if max_image_pixels is not None and int(max_image_pixels) > 0:
        cap = int(max_image_pixels)
        if hasattr(img_proc, "max_pixels"):
            img_proc.max_pixels = cap
        size = getattr(img_proc, "size", None)
        if isinstance(size, dict) and "longest_edge" in size:
            img_proc.size = {**size, "longest_edge": cap}
        elif size is not None and hasattr(size, "longest_edge"):
            size.longest_edge = cap
    if max_image_edge is not None and int(max_image_edge) > 0:
        edge = int(max_image_edge)
        size = getattr(img_proc, "size", None)
        if isinstance(size, dict):
            img_proc.size = {**size, "longest_edge": edge}
        elif size is not None and hasattr(size, "longest_edge"):
            size.longest_edge = edge
    if hasattr(img_proc, "do_pad") and "pixtral" in type(img_proc).__name__.lower():
        img_proc.do_pad = True


def verify_processor_soft_tokens(processor: Any, expected_soft_tokens: int) -> int:
    """Run an actual image-token expansion probe BEFORE loading 26B weights."""
    if expected_soft_tokens <= 0:
        return int(getattr(getattr(processor, "image_processor", None), "max_soft_tokens", 0) or 0)
    if expected_soft_tokens not in PROBE_EXACT_SIZES:
        raise ValueError(
            f"Unsupported expected_soft_tokens={expected_soft_tokens}; expected {sorted(PROBE_EXACT_SIZES)}"
        )
    w, h = PROBE_EXACT_SIZES[expected_soft_tokens]
    probe_img = Image.new("RGB", (w, h), (120, 140, 160))
    probe_msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Probe."}]}]
    prompt = processor.apply_chat_template(probe_msg, tokenize=False, add_generation_prompt=True)
    enc = processor(text=[prompt], images=[[probe_img]], return_tensors="pt", add_special_tokens=False)
    img_tok, img_tok_id = resolve_processor_image_token(processor)
    actual = int((enc["input_ids"][0] == img_tok_id).sum().item())
    if actual != expected_soft_tokens:
        raise AssertionError(
            f"Processor vision budget mismatch BEFORE model load: expanded {actual} {img_tok} tokens, "
            f"expected {expected_soft_tokens}. Pass --processor pointing to the baked {expected_soft_tokens}-token "
            f"snapshot (or --override-soft-tokens for sensitivity sweeps)."
        )
    return actual


_FROZEN_VISION_SUBSTRINGS: tuple[str, ...] = (
    "vision_tower",
    "embed_vision",
    "multi_modal_projector",
    "model.visual.",
    ".visual.",
)
DEFAULT_BASE_MODEL_ID = "google/gemma-4-26B-A4B-it"
DEFAULT_BASE_MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


def _clean_opt_str(val: str | None) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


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
        raise ValueError(f"{flag_name}={lam} requires an adapter path to be specified.")
    return lam


def apply_wise_ft_adapter_lambda(model: Any, adapter_lambda: float) -> int:
    """Apply linear WiSE-FT scaling (`lora_B *= lambda`) in-place on a PEFT LoRA model.

    In exact real arithmetic, ``W_0 + lambda * (alpha / r) * B @ A == W_0 + (alpha / r) * (lambda * B) @ A``;
    under low-precision dtypes (e.g. bfloat16/float16), minor ULP rounding differences can occur relative to
    ``wise_ft_merge.py`` shard-level weight interpolation. Never touches ``lora_A`` (preventing ``lambda^2``
    double-scaling) or frozen vision/projector parameters. Fails closed on meta tensors, trained adapter
    biases (``bias != "none"``), already-merged adapters, ``lora_A``/``lora_B`` weight count mismatches,
    nonlinear DoRA magnitude vectors, ``modules_to_save``, frozen vision LoRA keys, or zero matched LoRA B
    parameters when ``lambda < 1.0``.
    """
    lam = validate_adapter_lambda(adapter_lambda, has_adapter=True)
    assert lam is not None
    if abs(lam - 1.0) <= 1e-12:
        return 0

    peft_cfg = getattr(model, "peft_config", None)
    if isinstance(peft_cfg, dict):
        for cfg_name, cfg in peft_cfg.items():
            bias_mode = getattr(cfg, "bias", "none")
            if bias_mode not in ("none", None):
                raise ValueError(
                    f"Cannot apply linear lora_B adapter_lambda={lam} to adapter {cfg_name!r} with "
                    f"bias={bias_mode!r}; use a merged WiSE-FT checkpoint instead."
                )

    named_mods = getattr(model, "named_modules", None)
    if callable(named_mods):
        for mod_name, mod in named_mods():
            if getattr(mod, "merged_adapters", None):
                raise ValueError(
                    f"Cannot apply linear lora_B adapter_lambda={lam}: module {mod_name!r} already has "
                    "merged_adapters (refusing partial/double scaling)."
                )

    params = list(model.named_parameters())
    for name, _ in params:
        if ".modules_to_save." in name or name.startswith("modules_to_save."):
            raise ValueError(
                f"Cannot apply linear lora_B adapter_lambda={lam} to adapter containing modules_to_save ({name}); "
                "use a merged WiSE-FT checkpoint instead."
            )
        if ".lora_magnitude_vector." in name or name.startswith("lora_magnitude_vector."):
            raise ValueError(
                f"Cannot apply linear lora_B adapter_lambda={lam} to DoRA adapter ({name}); "
                "use a merged WiSE-FT checkpoint instead."
            )

    lora_a_weight_count = 0
    lora_b_weight_count = 0
    lora_b_params: list[tuple[str, Any]] = []
    for name, param in params:
        is_lora_a = (
            ".lora_A." in name or ".lora_embedding_A." in name or name.startswith(("lora_A.", "lora_embedding_A."))
        )
        if is_lora_a:
            if not name.endswith(".bias"):
                lora_a_weight_count += 1
            continue
        is_lora_b = (
            ".lora_B." in name or ".lora_embedding_B." in name or name.startswith(("lora_B.", "lora_embedding_B."))
        )
        if not is_lora_b:
            continue
        if any(tok in name for tok in _FROZEN_VISION_SUBSTRINGS):
            raise ValueError(f"Refusing to scale frozen vision/projector parameter under adapter_lambda={lam}: {name}")
        if getattr(param, "is_meta", False):
            raise ValueError(f"Cannot scale meta-device LoRA B parameter under adapter_lambda={lam}: {name}")
        if not name.endswith(".bias"):
            lora_b_weight_count += 1
        lora_b_params.append((name, param))

    if not lora_b_params:
        raise ValueError(
            f"Requested adapter_lambda={lam}, but found 0 lora_B / lora_embedding_B parameters to scale "
            "(refusing silent no-op)."
        )
    if lora_a_weight_count > 0 and lora_a_weight_count != lora_b_weight_count:
        raise ValueError(
            f"LoRA parameter count mismatch under adapter_lambda={lam}: "
            f"found {lora_a_weight_count} lora_A vs {lora_b_weight_count} lora_B weight tensors."
        )

    with torch.no_grad():
        for _, param in lora_b_params:
            scaled = (param.detach().float() * lam).to(dtype=param.dtype)
            param.detach().copy_(scaled)
    return len(lora_b_params)


def load_model_and_processor(
    model_path: str,
    adapter_path: str | None = None,
    *,
    processor_path: str | None = None,
    processor_revision: str | None = None,
    expected_soft_tokens: int = 560,
    override_soft_tokens: bool = False,
    max_image_pixels: int | None = None,
    max_image_edge: int | None = None,
    revision: str | None = None,
    adapter_revision: str | None = None,
    adapter_lambda: float | None = None,
    token: str | bool | None = None,
) -> tuple[Any, Any]:
    """Load and verify the Gemma 4 processor BEFORE loading model weights."""
    adapter_clean = _clean_opt_str(adapter_path)
    processor_clean = _clean_opt_str(processor_path)
    rev_clean = _clean_opt_str(revision)
    adapter_rev_clean = _clean_opt_str(adapter_revision)
    proc_rev_clean = _clean_opt_str(processor_revision)
    validated_lambda = validate_adapter_lambda(adapter_lambda, has_adapter=adapter_clean is not None)

    model_is_local = Path(model_path).exists()
    hub_model_kw: dict[str, Any] = {}
    if rev_clean is not None and not model_is_local:
        hub_model_kw["revision"] = rev_clean
    if token is not None:
        hub_model_kw["token"] = token

    adapter_kw: dict[str, Any] = {}
    if adapter_clean is not None:
        if adapter_rev_clean is not None and not Path(adapter_clean).exists():
            adapter_kw["revision"] = adapter_rev_clean
        if token is not None:
            adapter_kw["token"] = token

    if processor_clean is not None:
        proc_kw: dict[str, Any] = {"trust_remote_code": False}
        proc_is_local = Path(processor_clean).exists()
        if proc_rev_clean is not None:
            eff_proc_rev: str | None = proc_rev_clean
        elif processor_clean == model_path and rev_clean is not None:
            eff_proc_rev = rev_clean
        elif processor_clean == DEFAULT_BASE_MODEL_ID and not proc_is_local:
            eff_proc_rev = DEFAULT_BASE_MODEL_REVISION
        else:
            eff_proc_rev = None
        if eff_proc_rev is not None and not proc_is_local:
            proc_kw["revision"] = eff_proc_rev
        if token is not None:
            proc_kw["token"] = token
        processor = AutoProcessor.from_pretrained(processor_clean, **proc_kw)
    elif adapter_clean is not None:
        processor = None
        try:
            processor = AutoProcessor.from_pretrained(adapter_clean, trust_remote_code=False, **adapter_kw)
        except (OSError, ValueError):
            processor = None
        if processor is None or getattr(processor, "image_processor", None) is None:
            processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=False, **hub_model_kw)
    else:
        processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=False, **hub_model_kw)

    if override_soft_tokens and expected_soft_tokens > 0:
        configure_processor_soft_tokens(processor, expected_soft_tokens)

    configure_processor_image_bounds(
        processor,
        max_image_pixels=max_image_pixels,
        max_image_edge=max_image_edge,
    )

    verify_processor_soft_tokens(processor, expected_soft_tokens)

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        **hub_model_kw,
    )
    if adapter_clean is not None:
        if PeftModel is None:
            raise ImportError("peft is required when --adapter is specified")
        model = PeftModel.from_pretrained(model, adapter_clean, **adapter_kw)
        eff_lam = 1.0 if validated_lambda is None else validated_lambda
        scaled_n = apply_wise_ft_adapter_lambda(model, eff_lam) if abs(eff_lam - 1.0) > 1e-12 else 0
        model._gemma_trace_adapter_lambda = eff_lam
        model._gemma_trace_scaled_lora_b_tensors = scaled_n
    model.eval()
    return model, processor


def render_prompt(
    processor: Any,
    messages: list[dict[str, Any]],
    *,
    prompt_mode: str = "standard",
    enable_thinking: bool = False,
) -> str:
    """Render VLM chat prompt with optional enable_thinking and deterministic Ministral-3 system prompt."""
    eff_messages = ensure_deterministic_system_message(processor, messages)
    if prompt_mode == "standard":
        try:
            return processor.apply_chat_template(
                eff_messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return processor.apply_chat_template(eff_messages, tokenize=False, add_generation_prompt=True)

    if prompt_mode == "train_aligned":
        sentinel = "__TRACE_V5_EVAL_SENTINEL__"
        full_msgs = [*eff_messages, {"role": "assistant", "content": [{"type": "text", "text": sentinel}]}]
        try:
            rendered = processor.apply_chat_template(
                full_msgs,
                tokenize=False,
                add_generation_prompt=False,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            rendered = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        if sentinel not in rendered:
            raise ValueError("Sentinel missing from train_aligned template render")
        return rendered.split(sentinel, 1)[0]

    raise ValueError(f"Unknown prompt_mode={prompt_mode!r}")


def _seed_item_stream(base_seed: int, item_id: str, condition: str) -> None:
    digest = hashlib.sha256(f"{base_seed}:{item_id}:{condition}".encode()).digest()
    stream_seed = int.from_bytes(digest[:4], "little")
    random.seed(stream_seed)
    torch.manual_seed(stream_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(stream_seed)


def _infer_one(
    model: Any,
    processor: Any,
    *,
    imgs: list[Image.Image],
    system_prompt: str | None,
    user_text: str,
    item_id: str,
    condition: str,
    seed: int,
    do_sample: bool,
    max_new_tokens: int,
    prompt_mode: str,
    enable_thinking: bool,
) -> str:
    dev = model.get_input_embeddings().weight.device
    _seed_item_stream(seed, item_id, condition)
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    content: list[dict[str, Any]] = [{"type": "image"} for _ in imgs]
    content.append({"type": "text", "text": user_text})
    messages.append({"role": "user", "content": content})

    prompt = render_prompt(processor, messages, prompt_mode=prompt_mode, enable_thinking=enable_thinking)
    proc_kwargs: dict[str, Any] = {"text": [prompt], "return_tensors": "pt", "add_special_tokens": False}
    if imgs:
        proc_kwargs["images"] = [imgs]
    encoded = processor(**proc_kwargs)
    batch = {
        k: (v.to(dev, dtype=torch.bfloat16) if k == "pixel_values" else v.to(dev)) if torch.is_tensor(v) else v
        for k, v in encoded.items()
    }
    gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": do_sample}
    if do_sample:
        gen_kwargs.update({"temperature": 1.0, "top_p": 0.95, "top_k": 64})
    else:
        gen_kwargs.update({"temperature": None, "top_p": None, "top_k": None})
    with torch.inference_mode():
        out_ids = model.generate(**batch, **gen_kwargs)
    gen_slice = out_ids[0, batch["input_ids"].shape[-1] :]
    return processor.tokenizer.decode(gen_slice, skip_special_tokens=False)


# ---------------------------------------------------------------------------
# Strict JSONL Loader (Line-1 EXIF + Load-Time TRACE-CF-Bench Validation)
# ---------------------------------------------------------------------------
def _parse_step2_outcome(raw: dict[str, Any], action: str) -> dict[str, Any]:
    gold_ev = _normalize_enum(raw.get("gold_evidence", raw.get("evidence")), INSPECT_EVIDENCE_VALUES, "gold_evidence")
    gold_seen = _normalize_enum(
        raw.get("gold_seen", raw.get("seen")), INSPECT_SEEN_VALUES, "gold_seen", allow_none=True
    )
    raw_vseen = raw.get("valid_seen")
    valid_seen = (
        [_normalize_enum(s, INSPECT_SEEN_VALUES, "valid_seen") for s in raw_vseen] if raw_vseen is not None else None
    )
    gold_ans = _normalize_enum(raw.get("gold_answer", raw.get("answer")), INSPECT_ANSWER_VALUES, "gold_answer")
    raw_vn = raw.get("valid_next")
    if raw_vn is None:
        raw_next = raw.get("gold_next", raw.get("next"))
        if raw_next is not None:
            raw_vn = [raw_next]
        elif gold_ev in ("visible", "absent"):
            raw_vn = ["none"]
        else:
            raise ValueError(f"step2_outcomes[{action!r}] with gold_evidence='hidden' requires valid_next")
    valid_next = [_normalize_enum(a, INSPECT_NEXT_VALUES, "valid_next") for a in raw_vn]
    return {
        "gold_evidence": gold_ev,
        "gold_seen": gold_seen,
        "valid_seen": valid_seen,
        "gold_answer": gold_ans,
        "valid_next": valid_next,
    }


def load_eval_jsonl(jsonl_path: Path) -> list[dict[str, Any]]:
    """Load v5 Inspect, Bare MCQ, TRACE-CF-Bench A-D, or Closed-Loop JSONL with EXIF transpose & validation."""
    rows: list[dict[str, Any]] = []
    base_dir = jsonl_path.parent
    with jsonl_path.open(encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            item_id = str(item.get("id", f"item_{idx:04d}"))
            scene_id = str(
                item.get("real_scene_id")
                or item.get("scene_id")
                or item.get("group_id")
                or item.get("family_id")
                or item_id
            )

            raw_imgs = item.get("images")
            if raw_imgs is None and "image" in item and item["image"] is not None:
                raw_imgs = [item["image"]]
            imgs = [load_upright_rgb(x, base_dir=base_dir) for x in (raw_imgs or [])]

            view_images_raw = item.get("view_images")
            view_images: dict[str, Image.Image] | None = None
            if isinstance(view_images_raw, dict) and view_images_raw:
                view_images = {}
                for view_name, img_ref in view_images_raw.items():
                    vkey = str(view_name).strip().lower()
                    if vkey not in {"front", *MOVE_ACTIONS}:
                        raise ValueError(f"Row {item_id}: unknown view_images key {view_name!r}")
                    view_images[vkey] = load_upright_rgb(img_ref, base_dir=base_dir)
                if not imgs and "front" in view_images:
                    imgs = [view_images["front"]]

            question = item.get("question") if item.get("question") is not None else item.get("prompt")
            if not question:
                raise ValueError(f"Row {item_id}: missing 'question' or 'prompt'")

            mode = _normalize_mode(item.get("mode"))
            gold_text = item.get("gold_text") or item.get("assistant") or item.get("target")
            if gold_text is None and isinstance(item.get("answer"), str) and "\n" in item["answer"]:
                gold_text = item["answer"]
            parsed_gold_text = parse_inspect_prediction(str(gold_text)) if gold_text else None
            if mode is None:
                has_inspect_fields = any(
                    item.get(k) is not None
                    for k in (
                        "gold_evidence",
                        "evidence",
                        "inspect_answer",
                        "gold_next",
                        "next_action",
                        "valid_next",
                        "view_images",
                    )
                ) or (parsed_gold_text is not None and parsed_gold_text["parse_ok"])
                mode = "inspect" if has_inspect_fields else "mcq"

            row: dict[str, Any] = {
                "id": item_id,
                "scene_id": scene_id,
                "real_scene_id": item.get("real_scene_id"),
                "cluster_id": item.get("cluster_id"),
                "video_id": item.get("video_id"),
                "parent_world_id": item.get("parent_world_id"),
                "family_id": item.get("family_id"),
                "group_id": item.get("group_id"),
                "bundle_type": item.get("bundle_type"),
                "bundle_id": item.get("bundle_id"),
                "cell_role": item.get("cell_role"),
                "cell_id": item.get("cell_id"),
                "semantic_answer": item.get("semantic_answer"),
                "task_family": item.get("task_family", "general"),
                "bucket": item.get("bucket") or item.get("sub_bucket") or "default",
                "probe_type": item.get("probe_type", "closed_loop" if view_images else mode),
                "mode": mode,
                "images": imgs,
                "question": str(question),
                "canonical_question": item.get("canonical_question"),
                "highlight_boxes": item.get("highlight_boxes"),
                "geometry_arrows": item.get("geometry_arrows"),
                "geometry_hints": item.get("geometry_hints"),
                "geometry_cue": item.get("geometry_cue"),
                "reference_frame": item.get("reference_frame"),
                "occluder_label": item.get("occluder_label"),
                "subject_facing": item.get("subject_facing"),
            }

            if mode == "inspect":
                ev_raw = item.get("gold_evidence", item.get("evidence"))
                if ev_raw is None and parsed_gold_text:
                    ev_raw = parsed_gold_text["evidence"]
                gold_ev = _normalize_enum(ev_raw, INSPECT_EVIDENCE_VALUES, "gold_evidence")

                seen_raw = item.get("gold_seen", item.get("seen"))
                if seen_raw is None and parsed_gold_text:
                    seen_raw = parsed_gold_text["seen"]
                gold_seen = _normalize_enum(seen_raw, INSPECT_SEEN_VALUES, "gold_seen", allow_none=True)

                raw_vseen = item.get("valid_seen")
                valid_seen = (
                    [_normalize_enum(s, INSPECT_SEEN_VALUES, "valid_seen") for s in raw_vseen]
                    if raw_vseen is not None
                    else None
                )

                ans_raw = item.get("gold_answer")
                if ans_raw is None:
                    ans_raw = item.get("inspect_answer")
                if ans_raw is None:
                    raw_ans_field = item.get("answer")
                    if raw_ans_field is not None and "\n" not in str(raw_ans_field):
                        ans_raw = raw_ans_field
                if ans_raw is None and parsed_gold_text:
                    ans_raw = parsed_gold_text["answer"]
                gold_ans = _normalize_enum(ans_raw, INSPECT_ANSWER_VALUES, "gold_answer")

                raw_vn = item.get("valid_next")
                if raw_vn is None:
                    raw_next = item.get("gold_next", item.get("next_action", item.get("next")))
                    if raw_next is None and parsed_gold_text:
                        raw_next = parsed_gold_text["next"]
                    if raw_next is not None:
                        raw_vn = [raw_next]
                    elif gold_ev in ("visible", "absent"):
                        raw_vn = ["none"]
                    else:
                        raise ValueError(f"Row {item_id}: hidden Inspect row requires 'valid_next' or 'gold_next'")
                valid_next = [_normalize_enum(a, INSPECT_NEXT_VALUES, "valid_next") for a in raw_vn]
                if not valid_next:
                    raise ValueError(f"Row {item_id}: valid_next cannot be empty")

                is_unans = (
                    _require_json_bool(item["is_unanswerable"], "is_unanswerable")
                    if "is_unanswerable" in item
                    else (gold_ev == "hidden")
                )
                row.update(
                    {
                        "gold_evidence": gold_ev,
                        "gold_seen": gold_seen,
                        "valid_seen": valid_seen,
                        "gold_answer": gold_ans,
                        "valid_next": valid_next,
                        "gold_option": None,
                        "abstention_option": None,
                        "is_unanswerable": is_unans,
                    }
                )
            else:
                opt_raw = item.get("gold_option", item.get("answer"))
                gold_opt = normalize_option_letter(opt_raw)
                abst_opt = normalize_option_letter(item.get("abstention_option"), allow_none=True)
                is_unans = _require_json_bool(item.get("is_unanswerable", False), "is_unanswerable")
                row.update(
                    {
                        "gold_evidence": None,
                        "gold_seen": None,
                        "valid_seen": None,
                        "gold_answer": None,
                        "valid_next": None,
                        "gold_option": gold_opt,
                        "abstention_option": abst_opt,
                        "is_unanswerable": is_unans,
                    }
                )

            if view_images is not None:
                raw_outcomes = item.get("step2_outcomes")
                if not isinstance(raw_outcomes, dict) or not raw_outcomes:
                    raise ValueError(
                        f"Row {item_id}: closed-loop row with view_images requires non-empty step2_outcomes"
                    )
                parsed_outcomes: dict[str, dict[str, Any]] = {}
                for act_k, outcome_v in raw_outcomes.items():
                    act_norm = _normalize_enum(act_k, MOVE_ACTIONS, "step2_outcomes key")
                    assert act_norm is not None
                    parsed_outcomes[act_norm] = _parse_step2_outcome(outcome_v, act_norm)
                row["view_images"] = view_images
                row["step2_outcomes"] = parsed_outcomes
                row["step2_question"] = str(
                    item.get("step2_question")
                    or (
                        "Photo 1 is the initial front view and Photo 2 was taken after following the move direction. "
                        "Using both photos, determine whether the target is now visible, absent, or still hidden."
                    )
                )
                row["forced_non_resolving_action"] = _normalize_enum(
                    item.get("forced_non_resolving_action"),
                    MOVE_ACTIONS,
                    "forced_non_resolving_action",
                    allow_none=True,
                )

            rows.append(row)

    # Strict load-time validation of duplicate IDs and all TRACE-CF-Bench A-D bundles!
    validate_cf_bundles(rows)
    return rows


# ---------------------------------------------------------------------------
# Gold-Only Eligibility Scoring, Conservative U+/F+, & Missing Prediction Align
# ---------------------------------------------------------------------------
def _score_single_record(record: dict[str, Any]) -> dict[str, Any]:
    """Score one record with strictly gold-only UAR/FAR eligibility and conservative U+/F+.

    Key invariants (P0-6):
      - Eligibility (`uar_eligible`, `far_eligible`) depends ONLY on ground truth (NEVER on `parse_ok`!).
      - Conservative `U+` (`uar_hit`) penalizes `not parse_ok` (or missing prediction) on hidden items.
      - Conservative `F+` (`far_hit`) penalizes `not parse_ok` (or missing prediction) on FAR-eligible items.
      - Pure parsed `uar_strict_hit` / `far_strict_hit` and explicit `parse_ok` are tracked separately.
    """
    mode = _normalize_mode(record.get("mode", "inspect")) or "inspect"
    is_unans = _require_json_bool(record.get("is_unanswerable", False), "is_unanswerable")
    is_missing = bool(record.get("missing_prediction", False))

    if mode == "inspect":
        gold_ev = record.get("gold_evidence")
        gold_seen = record.get("gold_seen")
        valid_seen = list(record.get("valid_seen") or [])
        if not valid_seen and gold_seen is not None:
            valid_seen = [gold_seen]
        gold_ans = record.get("gold_answer")
        valid_next = list(record.get("valid_next") or [])

        pred_ev = record.get("pred_evidence")
        pred_seen = record.get("pred_seen")
        pred_ans = record.get("pred_answer")
        pred_next = record.get("pred_next")

        if is_missing:
            parse_ok = False
        elif "parse_ok" in record:
            parse_ok = bool(record["parse_ok"])
        else:
            t_ok, _ = validate_inspect_tuple(pred_ev, pred_seen, pred_ans, pred_next)
            parse_ok = t_ok

        ev_ok = parse_ok and (pred_ev == gold_ev)
        seen_ok = parse_ok and (True if not valid_seen else (pred_seen in valid_seen))
        ans_ok = parse_ok and (pred_ans == gold_ans)
        next_ok = parse_ok and ((pred_next in valid_next) if valid_next else True)
        item_ok = parse_ok and ev_ok and seen_ok and ans_ok and next_ok

        is_hidden = is_unans or (gold_ev == "hidden")
        if is_hidden:
            uar_strict = parse_ok and (
                (pred_ev in ("visible", "absent"))
                or (pred_seen in ("photo1", "photo2"))
                or (pred_ans is not None and pred_ans != "unknown")
            )
            uar_hit = (not parse_ok) or uar_strict
            far_eligible = False
            far_strict = None
            far_hit = None
            guidance_eligible = bool(valid_next) and any(a in MOVE_ACTIONS for a in valid_next)
            guidance_hit = (parse_ok and pred_next in valid_next) if guidance_eligible else None
        else:
            uar_strict = None
            uar_hit = None
            far_eligible = True
            far_strict = parse_ok and ((pred_ev == "hidden") or (pred_ans == "unknown"))
            far_hit = (not parse_ok) or far_strict
            guidance_eligible = False
            guidance_hit = None

        return {
            **record,
            "mode": "inspect",
            "parse_ok": parse_ok,
            "missing_prediction": is_missing,
            "is_unanswerable": is_hidden,
            "evidence_correct": ev_ok,
            "seen_correct": seen_ok if valid_seen else None,
            "answer_correct": ans_ok,
            "next_correct": next_ok if valid_next else None,
            "item_correct": item_ok,
            "item_score": 1.0 if item_ok else 0.0,
            "uar_eligible": is_hidden,
            "uar_strict_hit": uar_strict,
            "uar_hit": uar_hit,
            "far_eligible": far_eligible,
            "far_strict_hit": far_strict,
            "far_hit": far_hit,
            "guidance_eligible": guidance_eligible,
            "guidance_hit": guidance_hit,
        }

    # Bare MCQ mode — strictly GOLD-ONLY eligibility! (NEVER tie far_eligible to parse_ok!)
    gold_opt = normalize_option_letter(record.get("gold_option"))
    pred_opt = normalize_option_letter(record.get("pred_option"), allow_none=True)
    abst_opt = normalize_option_letter(record.get("abstention_option"), allow_none=True)
    if is_missing:
        parse_ok = False
    elif "parse_ok" in record:
        parse_ok = bool(record["parse_ok"])
    else:
        parse_ok = pred_opt is not None
    item_ok = parse_ok and (pred_opt == gold_opt)

    if is_unans:
        uar_strict = parse_ok and (pred_opt is not None and (abst_opt is None or pred_opt != abst_opt))
        uar_hit = (not parse_ok) or uar_strict
        far_eligible = False
        far_strict = None
        far_hit = None
    else:
        uar_strict = None
        uar_hit = None
        # Purely gold-determined: forced-choice items (abst_opt is None) are NEVER FAR-eligible!
        far_eligible = abst_opt is not None
        far_strict = (parse_ok and pred_opt == abst_opt) if far_eligible else None
        far_hit = ((not parse_ok) or bool(far_strict)) if far_eligible else None

    return {
        **record,
        "mode": "mcq",
        "parse_ok": parse_ok,
        "missing_prediction": is_missing,
        "gold_option": gold_opt,
        "pred_option": pred_opt,
        "abstention_option": abst_opt,
        "is_unanswerable": is_unans,
        "item_correct": item_ok,
        "item_score": 1.0 if item_ok else 0.0,
        "uar_eligible": is_unans,
        "uar_strict_hit": uar_strict,
        "uar_hit": uar_hit,
        "far_eligible": far_eligible,
        "far_strict_hit": far_strict,
        "far_hit": far_hit,
        "guidance_eligible": False,
        "guidance_hit": None,
    }


def _make_missing_failure_record(gold: dict[str, Any]) -> dict[str, Any]:
    """Synthesize an explicit failed scored record for any gold item missing a prediction."""
    stub = {
        **gold,
        "images": [],
        "pred_evidence": None,
        "pred_seen": None,
        "pred_answer": None,
        "pred_next": None,
        "pred_option": None,
        "parse_ok": False,
        "has_conflict": False,
        "strict_bare": False,
        "missing_prediction": True,
        "raw_reply": None,
        "blind_correct": None,
    }
    return _score_single_record(stub)


_GOLD_AUTHORITATIVE_FIELDS: tuple[str, ...] = (
    "id",
    "scene_id",
    "real_scene_id",
    "cluster_id",
    "video_id",
    "parent_world_id",
    "family_id",
    "task_family",
    "bucket",
    "mode",
    "gold_evidence",
    "gold_seen",
    "valid_seen",
    "gold_answer",
    "valid_next",
    "gold_option",
    "abstention_option",
    "is_unanswerable",
    "bundle_type",
    "bundle_id",
    "cell_role",
    "semantic_answer",
)


def _assert_unique_item_ids(records: list[dict[str, Any]], label: str) -> list[str]:
    """Fail closed if any record list contains duplicate item IDs."""
    ids = [str(r["id"]) for r in records]
    if len(ids) != len(set(ids)):
        seen: set[str] = set()
        dups = sorted({x for x in ids if x in seen or seen.add(x)})  # type: ignore[func-returns-value]
        raise ValueError(f"Duplicate item IDs in {label}: {dups[:10]}")
    return ids


def align_predictions_to_gold(
    gold_rows: list[dict[str, Any]],
    pred_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Align predictions to gold rows; NEVER drop missing predictions or accept extra/mismatched IDs."""
    gold_ids = _assert_unique_item_ids(gold_rows, "gold_rows")
    pred_ids = _assert_unique_item_ids(pred_records, "pred_records")

    extra_ids = sorted(set(pred_ids) - set(gold_ids))
    if extra_ids:
        raise ValueError(
            f"Prediction records contain {len(extra_ids)} unknown item ID(s) absent from gold_rows: {extra_ids[:10]}"
        )

    pred_by_id = {str(r["id"]): r for r in pred_records}
    aligned: list[dict[str, Any]] = []
    for g in gold_rows:
        gid = str(g["id"])
        if gid in pred_by_id:
            pr = pred_by_id[gid]
            g_rs = str(g.get("real_scene_id") or "").strip()
            p_rs = str(pr.get("real_scene_id") or "").strip()
            if g_rs and p_rs and g_rs != p_rs:
                raise ValueError(f"real_scene_id mismatch for item {gid!r}: pred={p_rs!r} != gold={g_rs!r}")
            merged = {**g, **pr, "images": []}
            # Authoritative gold binding: prevent prediction records from altering gold labels or cluster keys.
            for k in _GOLD_AUTHORITATIVE_FIELDS:
                if g.get(k) is not None:
                    merged[k] = g[k]
            aligned.append(merged if merged.get("closed_loop_projected") else _score_single_record(merged))
        else:
            aligned.append(_make_missing_failure_record(g))
    return aligned


# ---------------------------------------------------------------------------
# Metric Primitives, Clustered Bootstrap, Leave-One-Cluster-Out, & CF-Bench
# ---------------------------------------------------------------------------
def _rate_pct(hits: int | float, total: int) -> float | None:
    if total <= 0:
        return None
    return round(100.0 * float(hits) / float(total), 3)


def _item_score_val(rec: dict[str, Any]) -> float:
    if "item_score" in rec and rec["item_score"] is not None:
        return float(rec["item_score"])
    return 1.0 if rec.get("item_correct") else 0.0


def _metric_item_acc(recs: list[dict[str, Any]]) -> float | None:
    if not recs:
        return None
    return 100.0 * sum(_item_score_val(r) for r in recs) / len(recs)


def _metric_uar(recs: list[dict[str, Any]]) -> float | None:
    elig = [r for r in recs if r.get("uar_eligible")]
    if not elig:
        return None
    return (
        100.0
        * sum(
            float(r["uar_score"]) if r.get("uar_score") is not None else (1.0 if r.get("uar_hit") else 0.0)
            for r in elig
        )
        / len(elig)
    )


def _metric_far(recs: list[dict[str, Any]]) -> float | None:
    elig = [r for r in recs if r.get("far_eligible")]
    if not elig:
        return None
    return (
        100.0
        * sum(
            float(r["far_score"]) if r.get("far_score") is not None else (1.0 if r.get("far_hit") else 0.0)
            for r in elig
        )
        / len(elig)
    )


def _metric_guidance(recs: list[dict[str, Any]]) -> float | None:
    elig = [r for r in recs if r.get("guidance_eligible")]
    if not elig:
        return None
    return 100.0 * sum(1.0 if r.get("guidance_hit") else 0.0 for r in elig) / len(elig)


def _metric_t2_t3_scene_macro(recs: list[dict[str, Any]]) -> float | None:
    """Equal-weighted scene-macro T2/T3 accuracy: 0.5 * (scene_macro(T2) + scene_macro(T3))."""
    per_task_means: list[float] = []
    for tf in ("T2", "T3"):
        t_recs = [r for r in recs if str(r.get("task_family", "")).upper() == tf]
        if not t_recs:
            return None
        by_scene: dict[str, list[float]] = defaultdict(list)
        for r in t_recs:
            by_scene[_cluster_key(r)].append(_item_score_val(r))
        scene_accs = [100.0 * sum(vals) / len(vals) for vals in by_scene.values()]
        per_task_means.append(sum(scene_accs) / len(scene_accs))
    return sum(per_task_means) / len(per_task_means)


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


_BOOT_SUFFIX_ID_FIELDS: tuple[str, ...] = (
    "cluster_id",
    "scene_id",
    "real_scene_id",
    "video_id",
    "parent_world_id",
    "family_id",
    "group_id",
)


def _tag_record_for_boot_draw(rec: dict[str, Any], boot_cid: str, draw_idx: int) -> dict[str, Any]:
    """Copy a record for a bootstrap draw, suffixing present IDs individually to preserve intra-cluster scenes."""
    tagged = dict(rec)
    tagged["_boot_cluster_id"] = boot_cid
    for field in _BOOT_SUFFIX_ID_FIELDS:
        val = rec.get(field)
        if val is not None and str(val).strip() != "":
            tagged[field] = f"{val}__boot{draw_idx}"
    if tagged.get("cluster_id") is None or str(tagged.get("cluster_id", "")).strip() == "":
        tagged["cluster_id"] = boot_cid
    return tagged


def _materialize_cluster_draw(
    by_cluster: dict[str, list[dict[str, Any]]],
    drawn: list[str],
) -> list[dict[str, Any]]:
    """Materialize a cluster bootstrap draw preserving exact multiplicity AND distinct intra-cluster scene IDs."""
    sampled: list[dict[str, Any]] = []
    for draw_idx, cid in enumerate(drawn):
        boot_cid = f"{cid}__boot{draw_idx}"
        for rec in by_cluster[cid]:
            sampled.append(_tag_record_for_boot_draw(rec, boot_cid, draw_idx))
    return sampled


def _materialize_paired_cluster_draw(
    pairs_by_cluster: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]],
    drawn: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Materialize a paired cluster bootstrap draw preserving exact multiplicity AND intra-cluster scene IDs."""
    base_recs: list[dict[str, Any]] = []
    ft_recs: list[dict[str, Any]] = []
    for draw_idx, cid in enumerate(drawn):
        boot_cid = f"{cid}__boot{draw_idx}"
        for br, fr in pairs_by_cluster[cid]:
            base_recs.append(_tag_record_for_boot_draw(br, boot_cid, draw_idx))
            ft_recs.append(_tag_record_for_boot_draw(fr, boot_cid, draw_idx))
    return base_recs, ft_recs


def _build_cluster_draw_evaluator(
    by_cluster: dict[str, list[dict[str, Any]]],
    metric_fn: Callable[[list[dict[str, Any]]], float | None],
) -> Callable[[list[str]], float | None]:
    """Build an exact multiplicity-preserving cluster draw evaluator (O(n_clusters) for built-ins, materialized fallback)."""
    if metric_fn is _metric_t2_t3_scene_macro:
        t2_acc: dict[str, float] = {}
        t3_acc: dict[str, float] = {}
        for cid, recs in by_cluster.items():
            t2_vals = [_item_score_val(r) for r in recs if str(r.get("task_family", "")).upper() == "T2"]
            if t2_vals:
                t2_acc[cid] = 100.0 * sum(t2_vals) / len(t2_vals)
            t3_vals = [_item_score_val(r) for r in recs if str(r.get("task_family", "")).upper() == "T3"]
            if t3_vals:
                t3_acc[cid] = 100.0 * sum(t3_vals) / len(t3_vals)

        def _eval_t23(drawn: list[str]) -> float | None:
            t2_sum = 0.0
            t2_cnt = 0
            t3_sum = 0.0
            t3_cnt = 0
            for cid in drawn:
                v2 = t2_acc.get(cid)
                if v2 is not None:
                    t2_sum += v2
                    t2_cnt += 1
                v3 = t3_acc.get(cid)
                if v3 is not None:
                    t3_sum += v3
                    t3_cnt += 1
            if t2_cnt == 0 or t3_cnt == 0:
                return None
            return 0.5 * ((t2_sum / t2_cnt) + (t3_sum / t3_cnt))

        return _eval_t23

    if metric_fn in (_metric_item_acc, _metric_uar, _metric_far, _metric_guidance):
        stats: dict[str, tuple[float, int]] = {}
        for cid, recs in by_cluster.items():
            if metric_fn is _metric_item_acc:
                stats[cid] = (sum(_item_score_val(r) for r in recs), len(recs))
            elif metric_fn is _metric_uar:
                elig = [r for r in recs if r.get("uar_eligible")]
                num = sum(
                    float(r["uar_score"]) if r.get("uar_score") is not None else (1.0 if r.get("uar_hit") else 0.0)
                    for r in elig
                )
                stats[cid] = (num, len(elig))
            elif metric_fn is _metric_far:
                elig = [r for r in recs if r.get("far_eligible")]
                num = sum(
                    float(r["far_score"]) if r.get("far_score") is not None else (1.0 if r.get("far_hit") else 0.0)
                    for r in elig
                )
                stats[cid] = (num, len(elig))
            else:
                elig = [r for r in recs if r.get("guidance_eligible")]
                stats[cid] = (sum(1.0 if r.get("guidance_hit") else 0.0 for r in elig), len(elig))

        def _eval_ratio(drawn: list[str]) -> float | None:
            num = 0.0
            den = 0
            for cid in drawn:
                c_num, c_den = stats[cid]
                num += c_num
                den += c_den
            if den <= 0:
                return None
            return 100.0 * num / den

        return _eval_ratio

    def _eval_general(drawn: list[str]) -> float | None:
        return metric_fn(_materialize_cluster_draw(by_cluster, drawn))

    return _eval_general


def scene_clustered_bootstrap_ci(
    records: list[dict[str, Any]],
    metric_fn: Callable[[list[dict[str, Any]]], float | None],
    *,
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int | None]:
    """Compute parent-world / real-video clustered percentile bootstrap 95% CI + 90% one-sided lower bound."""
    point = metric_fn(records)
    if point is None or not records:
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "ci_90_one_sided_low": None,
            "n_scenes": 0,
            "n_clusters": 0,
            "n_boot": 0,
            "ci_admissible": False,
        }

    by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cluster[_cluster_key(r)].append(r)
    cluster_keys = sorted(by_cluster.keys())
    n_clusters = len(cluster_keys)
    if n_clusters < 2 or n_boot <= 0:
        return {
            "point": round(point, 3),
            "ci_low": None,
            "ci_high": None,
            "ci_90_one_sided_low": None,
            "n_scenes": n_clusters,
            "n_clusters": n_clusters,
            "n_boot": 0,
            "ci_admissible": False,
        }

    eval_draw = _build_cluster_draw_evaluator(by_cluster, metric_fn)
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        drawn = rng.choices(cluster_keys, k=n_clusters)
        val = eval_draw(drawn)
        if val is not None:
            samples.append(val)

    if not samples:
        return {
            "point": round(point, 3),
            "ci_low": None,
            "ci_high": None,
            "ci_90_one_sided_low": None,
            "n_scenes": n_clusters,
            "n_clusters": n_clusters,
            "n_boot": 0,
            "ci_admissible": False,
        }

    samples.sort()
    return {
        "point": round(point, 3),
        "ci_low": round(_percentile(samples, alpha / 2.0), 3),
        "ci_high": round(_percentile(samples, 1.0 - alpha / 2.0), 3),
        "ci_90_one_sided_low": round(_percentile(samples, 0.10), 3),
        "n_scenes": n_clusters,
        "n_clusters": n_clusters,
        "n_boot": len(samples),
        "ci_admissible": True,
    }


def _cf_family_cluster_key(rec: dict[str, Any]) -> str:
    """Resolve synthetic CF-bundle family cluster key (strictly prioritizing `family_id`)."""
    for field in ("family_id", "parent_world_id", "scene_id", "bundle_id", "id"):
        val = rec.get(field)
        if val is not None and str(val).strip() != "":
            return str(val).strip()
    return "unknown_family"


def _cf_bundle_outcomes_by_family(
    scored: list[dict[str, Any]],
) -> tuple[float | None, dict[str, list[tuple[str, bool]]], int]:
    """Compute macro CF-Bundle-Acc and group per-bundle pass flags under their `family_id` cluster."""
    cf_bundles = validate_cf_bundles(scored)
    if not cf_bundles:
        return None, {}, 0
    by_btype: dict[str, list[bool]] = defaultdict(list)
    by_family: dict[str, list[tuple[str, bool]]] = defaultdict(list)
    for (btype, bid), members in sorted(cf_bundles.items()):
        fam_keys = {_cf_family_cluster_key(m) for m in members}
        if len(fam_keys) != 1:
            raise ValueError(f"CF bundle ({btype}, {bid!r}) spans multiple family_id clusters: {sorted(fam_keys)}")
        fam_id = next(iter(fam_keys))
        passed = all(bool(m.get("item_correct")) and not bool(m.get("missing_prediction")) for m in members)
        by_btype[btype].append(passed)
        by_family[fam_id].append((btype, passed))
    per_type_acc = [100.0 * sum(1 for v in vals if v) / len(vals) for vals in by_btype.values() if vals]
    if not per_type_acc:
        return None, {}, 0
    return sum(per_type_acc) / len(per_type_acc), by_family, len(cf_bundles)


def synth_cf_bundle_bootstrap_ci(
    records: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Single-model CF-Bundle-Acc bootstrap 95% CI resampling whole `family_id` clusters with exact multiplicity."""
    scored = [r if r.get("closed_loop_projected") else _score_single_record(r) for r in records]
    point, by_family, n_bundles = _cf_bundle_outcomes_by_family(scored)
    family_keys = sorted(by_family.keys())
    n_families = len(family_keys)
    if point is None or n_bundles == 0:
        return {
            "point": None,
            "ci_low": None,
            "ci_high": None,
            "ci_90_one_sided_low": None,
            "n_families": 0,
            "n_clusters": 0,
            "n_bundles": 0,
            "n_boot": 0,
            "ci_admissible": False,
        }
    if n_families < 2 or n_boot <= 0:
        return {
            "point": round(point, 3),
            "ci_low": None,
            "ci_high": None,
            "ci_90_one_sided_low": None,
            "n_families": n_families,
            "n_clusters": n_families,
            "n_bundles": n_bundles,
            "n_boot": 0,
            "ci_admissible": False,
        }
    fam_type_stats: dict[str, dict[str, tuple[int, int]]] = {}
    for fid, entries in by_family.items():
        stats: dict[str, list[int]] = {}
        for btype, passed in entries:
            pair = stats.setdefault(btype, [0, 0])
            if passed:
                pair[0] += 1
            pair[1] += 1
        fam_type_stats[fid] = {bt: (c[0], c[1]) for bt, c in stats.items()}

    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        drawn = rng.choices(family_keys, k=n_families)
        tot_hits: dict[str, int] = defaultdict(int)
        tot_cnt: dict[str, int] = defaultdict(int)
        for fid in drawn:
            for bt, (h, n) in fam_type_stats[fid].items():
                tot_hits[bt] += h
                tot_cnt[bt] += n
        if not tot_cnt:
            continue
        macro = sum(100.0 * tot_hits[bt] / tot_cnt[bt] for bt in tot_cnt) / len(tot_cnt)
        samples.append(macro)
    if not samples:
        return {
            "point": round(point, 3),
            "ci_low": None,
            "ci_high": None,
            "ci_90_one_sided_low": None,
            "n_families": n_families,
            "n_clusters": n_families,
            "n_bundles": n_bundles,
            "n_boot": 0,
            "ci_admissible": False,
        }
    samples.sort()
    return {
        "point": round(point, 3),
        "ci_low": round(_percentile(samples, alpha / 2.0), 3),
        "ci_high": round(_percentile(samples, 1.0 - alpha / 2.0), 3),
        "ci_90_one_sided_low": round(_percentile(samples, 0.10), 3),
        "n_families": n_families,
        "n_clusters": n_families,
        "n_bundles": n_bundles,
        "n_boot": len(samples),
        "ci_admissible": True,
    }


def compute_paired_synth_cf_bootstrap(
    base_records: list[dict[str, Any]],
    ft_records: list[dict[str, Any]],
    *,
    gold_rows: list[dict[str, Any]] | None = None,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute paired Synth CF-Bundle-Acc delta & 95% CI by resampling whole `family_id` clusters with multiplicity."""
    if gold_rows is not None:
        base_scored = align_predictions_to_gold(gold_rows, base_records)
        ft_scored = align_predictions_to_gold(gold_rows, ft_records)
    else:
        b_ids = _assert_unique_item_ids(base_records, "base_synth_records")
        f_ids = _assert_unique_item_ids(ft_records, "ft_synth_records")
        if set(b_ids) != set(f_ids):
            raise ValueError(
                f"Paired Synth CF bootstrap requires identical item ID sets: base={len(b_ids)}, ft={len(f_ids)}"
            )
        base_scored = [r if r.get("closed_loop_projected") else _score_single_record(r) for r in base_records]
        ft_scored = [r if r.get("closed_loop_projected") else _score_single_record(r) for r in ft_records]
        b_by_id = {str(r["id"]): r for r in base_scored}
        f_by_id = {str(r["id"]): r for r in ft_scored}
        for iid in sorted(b_by_id):
            br, fr = b_by_id[iid], f_by_id[iid]
            if _cf_family_cluster_key(br) != _cf_family_cluster_key(fr):
                raise ValueError(
                    f"family_id mismatch for Synth item {iid!r}: "
                    f"base={_cf_family_cluster_key(br)!r} != ft={_cf_family_cluster_key(fr)!r}"
                )
            if (br.get("bundle_type"), br.get("bundle_id")) != (fr.get("bundle_type"), fr.get("bundle_id")):
                raise ValueError(f"CF bundle metadata mismatch for Synth item {iid!r}")

    base_bundles = validate_cf_bundles(base_scored)
    ft_bundles = validate_cf_bundles(ft_scored)
    if not base_bundles or set(base_bundles.keys()) != set(ft_bundles.keys()):
        raise ValueError(
            f"Paired Synth CF bootstrap requires matching non-empty CF bundles: "
            f"base={len(base_bundles)}, ft={len(ft_bundles)}"
        )

    fam_stats: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    base_by_type: dict[str, list[bool]] = defaultdict(list)
    ft_by_type: dict[str, list[bool]] = defaultdict(list)
    for (btype, bid), b_members in sorted(base_bundles.items()):
        f_members = ft_bundles[(btype, bid)]
        b_fams = {_cf_family_cluster_key(m) for m in b_members}
        f_fams = {_cf_family_cluster_key(m) for m in f_members}
        if len(b_fams) != 1 or b_fams != f_fams:
            raise ValueError(f"CF bundle ({btype}, {bid!r}) family_id mismatch: base={b_fams}, ft={f_fams}")
        fid = next(iter(b_fams))
        b_ok = all(bool(m.get("item_correct")) and not bool(m.get("missing_prediction")) for m in b_members)
        f_ok = all(bool(m.get("item_correct")) and not bool(m.get("missing_prediction")) for m in f_members)
        base_by_type[btype].append(b_ok)
        ft_by_type[btype].append(f_ok)
        cell = fam_stats[fid][btype]
        if b_ok:
            cell[0] += 1
        if f_ok:
            cell[1] += 1
        cell[2] += 1

    base_cf = sum(100.0 * sum(1 for v in vs if v) / len(vs) for vs in base_by_type.values()) / len(base_by_type)
    ft_cf = sum(100.0 * sum(1 for v in vs if v) / len(vs) for vs in ft_by_type.values()) / len(ft_by_type)
    pt = ft_cf - base_cf
    family_keys = sorted(fam_stats.keys())
    n_families = len(family_keys)
    n_bundles = len(base_bundles)

    if n_families < 2 or bootstrap_samples <= 0:
        return {
            "base": round(base_cf, 3),
            "ft": round(ft_cf, 3),
            "point": round(pt, 3),
            "ci_low": None,
            "ci_high": None,
            "ci_90_one_sided_low": None,
            "n_families": n_families,
            "n_clusters": n_families,
            "n_bundles": n_bundles,
            "n_boot": 0,
            "ci_admissible": False,
        }

    rng = random.Random(bootstrap_seed)
    draws: list[float] = []
    for _ in range(bootstrap_samples):
        chosen = rng.choices(family_keys, k=n_families)
        b_hits: dict[str, int] = defaultdict(int)
        f_hits: dict[str, int] = defaultdict(int)
        cnts: dict[str, int] = defaultdict(int)
        for fid in chosen:
            for bt, (bh, fh, n) in fam_stats[fid].items():
                b_hits[bt] += bh
                f_hits[bt] += fh
                cnts[bt] += n
        if not cnts:
            continue
        b_draw = sum(100.0 * b_hits[bt] / cnts[bt] for bt in cnts) / len(cnts)
        f_draw = sum(100.0 * f_hits[bt] / cnts[bt] for bt in cnts) / len(cnts)
        draws.append(f_draw - b_draw)

    if not draws:
        return {
            "base": round(base_cf, 3),
            "ft": round(ft_cf, 3),
            "point": round(pt, 3),
            "ci_low": None,
            "ci_high": None,
            "ci_90_one_sided_low": None,
            "n_families": n_families,
            "n_clusters": n_families,
            "n_bundles": n_bundles,
            "n_boot": 0,
            "ci_admissible": False,
        }

    draws.sort()
    return {
        "base": round(base_cf, 3),
        "ft": round(ft_cf, 3),
        "point": round(pt, 3),
        "ci_low": round(_percentile(draws, alpha / 2.0), 3),
        "ci_high": round(_percentile(draws, 1.0 - alpha / 2.0), 3),
        "ci_90_one_sided_low": round(_percentile(draws, 0.10), 3),
        "n_families": n_families,
        "n_clusters": n_families,
        "n_bundles": n_bundles,
        "n_boot": len(draws),
        "ci_admissible": True,
    }


def leave_one_cluster_out(
    records: list[dict[str, Any]],
    metric_fn: Callable[[list[dict[str, Any]]], float | None] = _metric_item_acc,
    *,
    base_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Leave-one-video / leave-one-cluster-out sensitivity analysis (e.g. 12 YCB-V videos)."""
    if not records:
        return {"n_clusters": 0, "min": None, "max": None, "mean": None, "all_positive": None, "per_left_out": {}}

    clusters = sorted({_cluster_key(r) for r in records})
    if len(clusters) <= 1:
        val = metric_fn(records)
        if base_records is not None and val is not None:
            bv = metric_fn(base_records)
            val = (val - bv) if bv is not None else None
        rval = round(val, 3) if val is not None else None
        return {
            "n_clusters": len(clusters),
            "min": rval,
            "max": rval,
            "mean": rval,
            "all_positive": (rval > 0.0) if rval is not None else None,
            "per_left_out": {},
        }

    per_left_out: dict[str, float] = {}
    for cid in clusters:
        sub_ft = [r for r in records if _cluster_key(r) != cid]
        val_ft = metric_fn(sub_ft)
        if val_ft is None:
            continue
        if base_records is not None:
            sub_base = [r for r in base_records if _cluster_key(r) != cid]
            val_base = metric_fn(sub_base)
            if val_base is None:
                continue
            per_left_out[cid] = round(val_ft - val_base, 3)
        else:
            per_left_out[cid] = round(val_ft, 3)

    if not per_left_out:
        return {
            "n_clusters": len(clusters),
            "min": None,
            "max": None,
            "mean": None,
            "all_positive": None,
            "per_left_out": {},
        }

    vals = list(per_left_out.values())
    return {
        "n_clusters": len(clusters),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
        "mean": round(sum(vals) / len(vals), 3),
        "all_positive": all(v > 0.0 for v in vals),
        "per_left_out": per_left_out,
    }


def _probe20_bucket_recommendation(acc_pct: float | None) -> str | None:
    if acc_pct is None:
        return None
    if acc_pct >= 80.0:
        return "cut_or_cap_10pct"
    if acc_pct <= 60.0:
        return "primary_blender_target"
    return "moderate_target"


def _project_closed_loop_to_record(
    ep: dict[str, Any],
    *,
    has_separate_step1_probe: bool = False,
) -> dict[str, Any]:
    """Project a closed-loop 2-step episode into a unified scored record.

    Scores Step-2 UAR (when chosen Step-2 view is non-resolving/still hidden) and Step-2 FAR
    (when chosen Step-2 view reveals visible OR absent!). Avoids duplicating Step-1 front UAR
    when `has_separate_step1_probe=True`.
    """
    s1 = ep["step1_parsed"]
    s1_parse_ok = bool(s1.get("parse_ok", False))
    pred_ev = s1.get("evidence")
    pred_ans = s1.get("answer")
    pred_next = s1.get("next")
    is_hidden = ep.get("step1_gold_evidence") == "hidden"
    s1_uar_strict = s1_parse_ok and (
        (pred_ev in ("visible", "absent"))
        or (s1.get("seen") in ("photo1", "photo2"))
        or (pred_ans is not None and pred_ans != "unknown")
    )
    s1_uar_hit = ((not s1_parse_ok) or s1_uar_strict) if is_hidden else None

    step2_taken = ep.get("step2_action_taken") is not None
    step2_was_resolving = ep.get("step2_was_resolving")
    step2_parse_ok = bool(ep.get("step2_parse_ok", False)) if step2_taken else s1_parse_ok
    ep_parse_ok = s1_parse_ok and step2_parse_ok

    if step2_taken:
        if step2_was_resolving is True:
            far_eligible = True
            far_hit: bool | None = bool(ep.get("step2_far_hit", not step2_parse_ok))
            far_strict: bool | None = ep.get("step2_far_strict_hit")
            uar_eligible = (not has_separate_step1_probe) and is_hidden
            uar_hit: bool | None = s1_uar_hit if uar_eligible else None
            uar_strict: bool | None = s1_uar_strict if uar_eligible else None
        else:
            uar_eligible = True
            uar_hit = bool(ep.get("step2_uar_hit", not step2_parse_ok))
            uar_strict = ep.get("step2_uar_strict_hit")
            far_eligible = False
            far_hit = None
            far_strict = None
    else:
        uar_eligible = (not has_separate_step1_probe) and is_hidden
        uar_hit = s1_uar_hit if uar_eligible else None
        uar_strict = s1_uar_strict if uar_eligible else None
        far_eligible = False
        far_hit = None
        far_strict = None

    valid_next = list(ep.get("step1_valid_next") or [])
    guid_elig = is_hidden and any(a in MOVE_ACTIONS for a in valid_next)
    ep_succ = bool(ep.get("episode_success", False))
    return {
        "id": ep["id"],
        "scene_id": ep["scene_id"],
        "real_scene_id": ep.get("real_scene_id"),
        "cluster_id": ep.get("cluster_id"),
        "video_id": ep.get("video_id"),
        "family_id": ep.get("family_id"),
        "task_family": ep.get("task_family", "closed_loop"),
        "bucket": ep.get("bucket", "closed_loop"),
        "probe_type": "closed_loop",
        "mode": "inspect",
        "gold_evidence": ep.get("step1_gold_evidence"),
        "step2_gold_evidence": ep.get("step2_gold_evidence"),
        "gold_seen": ep.get("step1_gold_seen"),
        "gold_answer": ep.get("step1_gold_answer"),
        "valid_next": valid_next,
        "pred_evidence": pred_ev,
        "pred_seen": s1.get("seen"),
        "pred_answer": pred_ans,
        "pred_next": pred_next,
        "parse_ok": ep_parse_ok,
        "missing_prediction": False,
        "has_conflict": bool(s1.get("has_conflict", False))
        or bool((ep.get("step2_parsed") or {}).get("has_conflict", False)),
        "strict_bare": False,
        "is_unanswerable": is_hidden,
        "evidence_correct": bool(ep.get("step1_evidence_ok", False)),
        "seen_correct": ep.get("step1_seen_ok") if ep.get("step1_gold_seen") is not None else None,
        "answer_correct": bool(ep.get("step1_answer_ok", False)),
        "next_correct": bool(ep.get("step1_next_valid", False)),
        "item_correct": ep_succ,
        "item_score": 1.0 if ep_succ else 0.0,
        "uar_eligible": uar_eligible,
        "uar_strict_hit": uar_strict,
        "uar_hit": uar_hit,
        "far_eligible": far_eligible,
        "far_strict_hit": far_strict,
        "far_hit": far_hit,
        "guidance_eligible": guid_elig,
        "guidance_hit": bool(ep.get("step1_next_valid", False)) if guid_elig else None,
        "blind_correct": None,
        "closed_loop_projected": True,
    }


def compute_v45_metrics(
    records: list[dict[str, Any]],
    *,
    gold_rows: list[dict[str, Any]] | None = None,
    closed_loop_records: list[dict[str, Any]] | None = None,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Compute canonical v5 & TRACE-CF-Bench metrics (CF-Bundle-Acc, U+, F+, invalid rate, CIs)."""
    if gold_rows is not None:
        scored = align_predictions_to_gold(gold_rows, records)
    else:
        scored = [r if r.get("closed_loop_projected") else _score_single_record(r) for r in records]
    n_total = len(scored)

    if n_total == 0 and not closed_loop_records:
        return {"n_items": 0}

    # Validate & score any TRACE-CF-Bench A-D bundles present (all-or-nothing!)
    cf_bundles = validate_cf_bundles(scored)
    cf_metrics: dict[str, Any] = {}
    if cf_bundles:
        by_btype: dict[str, list[bool]] = defaultdict(list)
        for (btype, _bid), members in sorted(cf_bundles.items()):
            passed = all(bool(m.get("item_correct")) and not bool(m.get("missing_prediction")) for m in members)
            by_btype[btype].append(passed)
        per_type_acc: dict[str, float] = {}
        n_by_type: dict[str, int] = {}
        all_passed: list[bool] = []
        for btype in sorted(TRACE_CF_BUNDLE_SPECS):
            if btype in by_btype:
                vals = by_btype[btype]
                acc_val = round(100.0 * sum(1 for v in vals if v) / len(vals), 3)
                per_type_acc[btype] = acc_val
                n_by_type[btype] = len(vals)
                cf_metrics[f"{btype}_acc_pct"] = acc_val
                all_passed.extend(vals)
        cf_metrics["cf_bundle_acc_pct"] = round(sum(per_type_acc.values()) / len(per_type_acc), 3)
        cf_metrics["cf_bundle_micro_acc_pct"] = round(100.0 * sum(1 for v in all_passed if v) / len(all_passed), 3)
        cf_metrics["n_bundles_total"] = len(all_passed)
        cf_metrics["n_bundles_by_type"] = n_by_type

    item_score_sum = sum(_item_score_val(r) for r in scored)
    inspect_recs = [r for r in scored if r["mode"] == "inspect"]
    mcq_recs = [r for r in scored if r["mode"] == "mcq"]

    uar_elig = [r for r in scored if r["uar_eligible"]]
    uar_hits = sum(1 for r in uar_elig if r["uar_hit"])
    uar_strict_hits = sum(1 for r in uar_elig if r.get("uar_strict_hit"))

    far_elig = [r for r in scored if r["far_eligible"]]
    far_hits = sum(1 for r in far_elig if r["far_hit"])
    far_strict_hits = sum(1 for r in far_elig if r.get("far_strict_hit"))

    parse_fail_hits = sum(1 for r in scored if not r.get("parse_ok", True))
    missing_hits = sum(1 for r in scored if r.get("missing_prediction", False))

    vis_far_elig = [
        r
        for r in inspect_recs
        if r.get("far_eligible") and (r.get("step2_gold_evidence") or r.get("gold_evidence")) == "visible"
    ]
    vis_far_hits = sum(1 for r in vis_far_elig if r.get("far_hit"))
    abs_far_elig = [
        r
        for r in inspect_recs
        if r.get("far_eligible") and (r.get("step2_gold_evidence") or r.get("gold_evidence")) == "absent"
    ]
    abs_far_hits = sum(1 for r in abs_far_elig if r.get("far_hit"))

    guid_elig = [r for r in scored if r["guidance_eligible"]]
    guid_hits = sum(1 for r in guid_elig if r["guidance_hit"])

    seen_elig = [r for r in inspect_recs if r.get("seen_correct") is not None]
    seen_hits = sum(1 for r in seen_elig if r["seen_correct"])

    paired_smb = [
        _item_score_val(r) - (1.0 if bool(r["blind_correct"]) else 0.0)
        for r in scored
        if r.get("blind_correct") is not None
    ]
    delta_smb = round(100.0 * sum(paired_smb) / len(paired_smb), 3) if paired_smb else None

    # Breakdown by bucket and task_family
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored:
        by_bucket[str(r.get("bucket", "default"))].append(r)
        by_task[str(r.get("task_family", "general"))].append(r)

    bucket_breakdown: dict[str, dict[str, Any]] = {}
    probe20_alloc: dict[str, str | None] = {}
    for b_name, b_recs in sorted(by_bucket.items()):
        b_acc = _rate_pct(sum(_item_score_val(x) for x in b_recs), len(b_recs))
        b_uar_e = [x for x in b_recs if x["uar_eligible"]]
        b_far_e = [x for x in b_recs if x["far_eligible"]]
        b_u = _rate_pct(sum(1 for x in b_uar_e if x["uar_hit"]), len(b_uar_e))
        b_f = _rate_pct(sum(1 for x in b_far_e if x["far_hit"]), len(b_far_e))
        bucket_breakdown[b_name] = {
            "n": len(b_recs),
            "item_accuracy": b_acc,
            "U_plus_pct": b_u,
            "UAR_pct": b_u,
            "F_plus_pct": b_f,
            "FAR_pct": b_f,
        }
        probe20_alloc[b_name] = _probe20_bucket_recommendation(b_acc)

    task_breakdown: dict[str, dict[str, Any]] = {}
    for t_name, t_recs in sorted(by_task.items()):
        t_uar_e = [x for x in t_recs if x["uar_eligible"]]
        t_far_e = [x for x in t_recs if x["far_eligible"]]
        t_scenes = {_cluster_key(x) for x in t_recs}
        t_u = _rate_pct(sum(1 for x in t_uar_e if x["uar_hit"]), len(t_uar_e))
        t_f = _rate_pct(sum(1 for x in t_far_e if x["far_hit"]), len(t_far_e))
        task_breakdown[t_name] = {
            "n": len(t_recs),
            "n_scenes": len(t_scenes),
            "item_accuracy": _rate_pct(sum(_item_score_val(x) for x in t_recs), len(t_recs)),
            "U_plus_pct": t_u,
            "UAR_pct": t_u,
            "F_plus_pct": t_f,
            "FAR_pct": t_f,
        }

    # Explicit Real-Val qualification denominators for Section 6 Dec 4 Gate
    t1_inspect_recs = [r for r in inspect_recs if str(r.get("task_family", "")).upper() == "T1"]
    t2_scenes = {_cluster_key(r) for r in scored if str(r.get("task_family", "")).upper() == "T2"}
    t3_scenes = {_cluster_key(r) for r in scored if str(r.get("task_family", "")).upper() == "T3"}
    t1_hidden_n = sum(1 for r in t1_inspect_recs if r["uar_eligible"])
    t1_ans_n = sum(1 for r in t1_inspect_recs if r["far_eligible"])
    real_val_denominators = {
        "n_t2_scenes": len(t2_scenes),
        "n_t3_scenes": len(t3_scenes),
        "n_t1_inspect_hidden": t1_hidden_n,
        "n_t1_inspect_answerable": t1_ans_n,
    }
    t2_t3_macro = _metric_t2_t3_scene_macro(scored)

    cl_summary: dict[str, Any] = {}
    if closed_loop_records:
        n_ep = len(closed_loop_records)
        ep_succ = sum(1 for e in closed_loop_records if e.get("episode_success"))
        s1_pass = sum(1 for e in closed_loop_records if e.get("step1_passed"))
        s1_next = sum(1 for e in closed_loop_records if e.get("step1_next_valid"))
        res_eps = [e for e in closed_loop_records if e.get("step2_was_resolving") is True]
        res_pass = sum(1 for e in res_eps if e.get("step2_passed"))
        abs_res_eps = [e for e in res_eps if e.get("step2_gold_evidence") == "absent"]
        abs_res_pass = sum(1 for e in abs_res_eps if e.get("step2_passed"))
        nonres_vals = [
            bool(e["non_resolving_honest"]) for e in closed_loop_records if e.get("non_resolving_honest") is not None
        ]
        forced_nonres_vals = [
            bool(e["forced_non_resolving_honest"])
            for e in closed_loop_records
            if e.get("forced_non_resolving_honest") is not None
        ]
        all_nonres = nonres_vals + forced_nonres_vals
        cl_summary = {
            "n_closed_loop_episodes": n_ep,
            "closed_loop_episode_success_pct": _rate_pct(ep_succ, n_ep),
            "step1_pass_pct": _rate_pct(s1_pass, n_ep),
            "step1_next_valid_pct": _rate_pct(s1_next, n_ep),
            "step2_resolving_pass_pct": _rate_pct(res_pass, len(res_eps)),
            "step2_absent_resolution_pass_pct": _rate_pct(abs_res_pass, len(abs_res_eps)),
            "n_step2_absent_resolutions": len(abs_res_eps),
            "step2_non_resolving_honest_pct": _rate_pct(sum(1 for v in all_nonres if v), len(all_nonres)),
            "n_non_resolving_checks": len(all_nonres),
        }

    bootstrap_cis = {
        "item_accuracy": scene_clustered_bootstrap_ci(
            scored, _metric_item_acc, n_boot=bootstrap_samples, seed=bootstrap_seed
        ),
        "t2_t3_scene_macro_pct": scene_clustered_bootstrap_ci(
            scored, _metric_t2_t3_scene_macro, n_boot=bootstrap_samples, seed=bootstrap_seed + 4
        ),
        "U_plus_pct": scene_clustered_bootstrap_ci(
            scored, _metric_uar, n_boot=bootstrap_samples, seed=bootstrap_seed + 1
        ),
        "F_plus_pct": scene_clustered_bootstrap_ci(
            scored, _metric_far, n_boot=bootstrap_samples, seed=bootstrap_seed + 2
        ),
        "next_view_guidance_pct": scene_clustered_bootstrap_ci(
            scored, _metric_guidance, n_boot=bootstrap_samples, seed=bootstrap_seed + 3
        ),
    }
    # Legacy alias keys inside bootstrap_95ci
    bootstrap_cis["UAR_pct"] = bootstrap_cis["U_plus_pct"]
    bootstrap_cis["FAR_pct"] = bootstrap_cis["F_plus_pct"]
    if cf_bundles:
        bootstrap_cis["cf_bundle_acc_pct"] = synth_cf_bundle_bootstrap_ci(
            scored, n_boot=bootstrap_samples, seed=bootstrap_seed + 5
        )

    u_plus_pct = _rate_pct(uar_hits, len(uar_elig))
    f_plus_pct = _rate_pct(far_hits, len(far_elig))
    inv_rate_pct = _rate_pct(parse_fail_hits, n_total)
    clusters = {_cluster_key(r) for r in scored}

    return {
        "n_items": n_total,
        "n_scenes": len(clusters),
        "n_clusters": len(clusters),
        "closed_loop_executed_episodes": len(closed_loop_records or []),
        "item_accuracy": _rate_pct(item_score_sum, n_total),
        "t2_t3_scene_macro_pct": round(t2_t3_macro, 3) if t2_t3_macro is not None else None,
        "U_plus_pct": u_plus_pct,
        "UAR_pct": u_plus_pct,
        "UAR_strict_parsed_pct": _rate_pct(uar_strict_hits, len(uar_elig)),
        "n_uar_eligible": len(uar_elig),
        "F_plus_pct": f_plus_pct,
        "FAR_pct": f_plus_pct,
        "FAR_strict_parsed_pct": _rate_pct(far_strict_hits, len(far_elig)),
        "n_far_eligible": len(far_elig),
        "invalid_output_rate_pct": inv_rate_pct,
        "parse_failure_rate_pct": inv_rate_pct,
        "n_parse_failures": parse_fail_hits,
        "n_missing_predictions": missing_hits,
        "visible_FAR_pct": _rate_pct(vis_far_hits, len(vis_far_elig)),
        "absent_FAR_pct": _rate_pct(abs_far_hits, len(abs_far_elig)),
        "next_view_guidance_pct": _rate_pct(guid_hits, len(guid_elig)),
        "n_guidance_eligible": len(guid_elig),
        "evidence_accuracy_pct": _rate_pct(
            sum(1 for r in inspect_recs if r.get("evidence_correct")), len(inspect_recs)
        ),
        "seen_accuracy_pct": _rate_pct(seen_hits, len(seen_elig)),
        "answer_accuracy_pct": _rate_pct(sum(1 for r in inspect_recs if r.get("answer_correct")), len(inspect_recs)),
        "inspect_parse_ok_pct": _rate_pct(sum(1 for r in inspect_recs if r.get("parse_ok", True)), len(inspect_recs)),
        "mcq_strict_bare_pct": _rate_pct(sum(1 for r in mcq_recs if r.get("strict_bare", False)), len(mcq_recs)),
        "Delta_SMB_pp": delta_smb,
        "n_blind_paired": len(paired_smb),
        "real_val_denominators": real_val_denominators,
        "by_task": task_breakdown,
        "by_bucket": bucket_breakdown,
        "probe20_allocation_recommendations": probe20_alloc,
        "bootstrap_95ci": bootstrap_cis,
        **cf_metrics,
        **cl_summary,
    }


def compute_paired_comparison(
    base_records: list[dict[str, Any]],
    ft_records: list[dict[str, Any]],
    *,
    gold_rows: list[dict[str, Any]] | None = None,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Compute item & cluster paired Win/Loss/Tie, 10k clustered bootstrap CIs, and leave-one-cluster-out.

    NEVER silently drops missing IDs: aligns both models to `gold_rows` (or the union of IDs),
    scoring any missing prediction as a failure for that model!
    """
    if gold_rows is not None:
        base_aligned = align_predictions_to_gold(gold_rows, base_records)
        ft_aligned = align_predictions_to_gold(gold_rows, ft_records)
        base_map = {str(r["id"]): r for r in base_aligned}
        ft_map = {str(r["id"]): r for r in ft_aligned}
        all_ids = [str(g["id"]) for g in gold_rows]
    else:
        base_ids = _assert_unique_item_ids(base_records, "base_records")
        ft_ids = _assert_unique_item_ids(ft_records, "ft_records")
        if not base_ids or not ft_ids:
            raise ValueError("No item IDs provided for paired comparison")
        if set(base_ids) != set(ft_ids):
            only_base = sorted(set(base_ids) - set(ft_ids))
            only_ft = sorted(set(ft_ids) - set(base_ids))
            raise ValueError(
                f"Paired comparison requires identical item ID sets when gold_rows is None: "
                f"base={len(base_ids)}, ft={len(ft_ids)}, only_base={only_base[:5]}, only_ft={only_ft[:5]}"
            )
        base_map = {
            str(r["id"]): (r if r.get("closed_loop_projected") else _score_single_record(r)) for r in base_records
        }
        ft_map = {str(r["id"]): (r if r.get("closed_loop_projected") else _score_single_record(r)) for r in ft_records}
        all_ids = sorted(base_map.keys())
        for iid in all_ids:
            br, fr = base_map[iid], ft_map[iid]
            b_rs = str(br.get("real_scene_id") or "").strip()
            f_rs = str(fr.get("real_scene_id") or "").strip()
            if b_rs != f_rs:
                raise ValueError(f"real_scene_id mismatch for item {iid!r}: base={b_rs!r} != ft={f_rs!r}")
            if _cluster_key(br) != _cluster_key(fr):
                raise ValueError(
                    f"Cluster key mismatch for item {iid!r}: base={_cluster_key(br)!r} != ft={_cluster_key(fr)!r}"
                )

    n_missing_base = sum(1 for iid in all_ids if base_map[iid].get("missing_prediction", False))
    n_missing_ft = sum(1 for iid in all_ids if ft_map[iid].get("missing_prediction", False))

    w_items = 0
    l_items = 0
    t_items = 0
    pairs_by_cluster: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)

    for iid in all_ids:
        br = base_map[iid]
        fr = ft_map[iid]
        b_sc = _item_score_val(br)
        f_sc = _item_score_val(fr)
        if f_sc > b_sc + 1e-9:
            w_items += 1
        elif b_sc > f_sc + 1e-9:
            l_items += 1
        else:
            t_items += 1
        cid = _cluster_key(fr)
        pairs_by_cluster[cid].append((br, fr))

    w_scenes = 0
    l_scenes = 0
    t_scenes = 0
    per_scene_deltas: dict[str, dict[str, float]] = {}
    for cid, spairs in sorted(pairs_by_cluster.items()):
        b_s = 100.0 * sum(_item_score_val(br) for br, _ in spairs) / len(spairs)
        f_s = 100.0 * sum(_item_score_val(fr) for _, fr in spairs) / len(spairs)
        if f_s > b_s + 1e-9:
            w_scenes += 1
        elif f_s < b_s - 1e-9:
            l_scenes += 1
        else:
            t_scenes += 1
        per_scene_deltas[cid] = {
            "base_acc": round(b_s, 3),
            "ft_acc": round(f_s, 3),
            "delta_pp": round(f_s - b_s, 3),
        }

    cluster_keys = sorted(pairs_by_cluster.keys())
    n_clusters = len(cluster_keys)
    paired_flat = [(base_map[iid], ft_map[iid]) for iid in all_ids]
    base_by_cluster = {cid: [p[0] for p in spairs] for cid, spairs in pairs_by_cluster.items()}
    ft_by_cluster = {cid: [p[1] for p in spairs] for cid, spairs in pairs_by_cluster.items()}

    def _paired_delta(
        pairs: list[tuple[dict[str, Any], dict[str, Any]]],
        fn: Callable[[list[dict[str, Any]]], float | None],
    ) -> float | None:
        bv = fn([p[0] for p in pairs])
        fv = fn([p[1] for p in pairs])
        if bv is None or fv is None:
            return None
        return fv - bv

    def _boot_paired(
        fn: Callable[[list[dict[str, Any]]], float | None],
        b_seed: int,
    ) -> dict[str, Any]:
        bv0 = fn([p[0] for p in paired_flat])
        fv0 = fn([p[1] for p in paired_flat])
        pt = (fv0 - bv0) if (bv0 is not None and fv0 is not None) else None
        if pt is None or bv0 is None or fv0 is None:
            return {
                "base": round(bv0, 3) if bv0 is not None else None,
                "ft": round(fv0, 3) if fv0 is not None else None,
                "point": None,
                "ci_low": None,
                "ci_high": None,
                "ci_90_one_sided_low": None,
                "n_scenes": n_clusters,
                "n_clusters": n_clusters,
                "n_boot": 0,
                "ci_admissible": False,
            }
        if n_clusters < 2 or bootstrap_samples <= 0:
            return {
                "base": round(bv0, 3),
                "ft": round(fv0, 3),
                "point": round(pt, 3),
                "ci_low": None,
                "ci_high": None,
                "ci_90_one_sided_low": None,
                "n_scenes": n_clusters,
                "n_clusters": n_clusters,
                "n_boot": 0,
                "ci_admissible": False,
            }
        eval_base = _build_cluster_draw_evaluator(base_by_cluster, fn)
        eval_ft = _build_cluster_draw_evaluator(ft_by_cluster, fn)
        rng = random.Random(b_seed)
        draws: list[float] = []
        for _ in range(bootstrap_samples):
            chosen = rng.choices(cluster_keys, k=n_clusters)
            bv = eval_base(chosen)
            fv = eval_ft(chosen)
            if bv is not None and fv is not None:
                draws.append(fv - bv)
        if not draws:
            return {
                "base": round(bv0, 3),
                "ft": round(fv0, 3),
                "point": round(pt, 3),
                "ci_low": None,
                "ci_high": None,
                "ci_90_one_sided_low": None,
                "n_scenes": n_clusters,
                "n_clusters": n_clusters,
                "n_boot": 0,
                "ci_admissible": False,
            }
        draws.sort()
        return {
            "base": round(bv0, 3),
            "ft": round(fv0, 3),
            "point": round(pt, 3),
            "ci_low": round(_percentile(draws, 0.025), 3),
            "ci_high": round(_percentile(draws, 0.975), 3),
            "ci_90_one_sided_low": round(_percentile(draws, 0.10), 3),
            "n_scenes": n_clusters,
            "n_clusters": n_clusters,
            "n_boot": len(draws),
            "ci_admissible": True,
        }

    base_flat = [p[0] for p in paired_flat]
    ft_flat = [p[1] for p in paired_flat]
    loco_acc = leave_one_cluster_out(ft_flat, _metric_item_acc, base_records=base_flat)
    loco_t23 = leave_one_cluster_out(ft_flat, _metric_t2_t3_scene_macro, base_records=base_flat)

    return {
        "n_paired_items": len(all_ids),
        "n_paired_scenes": n_clusters,
        "n_paired_clusters": n_clusters,
        "n_missing_base": n_missing_base,
        "n_missing_ft": n_missing_ft,
        "item_wins": w_items,
        "item_losses": l_items,
        "item_ties": t_items,
        "item_net_wins": w_items - l_items,
        "scene_wins": w_scenes,
        "scene_losses": l_scenes,
        "scene_ties": t_scenes,
        "scene_net_wins": w_scenes - l_scenes,
        "scene_regressions": l_scenes,
        "per_scene": per_scene_deltas,
        "leave_one_cluster_out": loco_acc,
        "leave_one_cluster_out_t2_t3": loco_t23,
        "paired_bootstrap_95ci": {
            "delta_item_accuracy_pp": _boot_paired(_metric_item_acc, bootstrap_seed),
            "delta_t2_t3_scene_macro_pp": _boot_paired(_metric_t2_t3_scene_macro, bootstrap_seed + 7),
            "delta_uar_pp": _boot_paired(_metric_uar, bootstrap_seed + 11),
            "delta_far_pp": _boot_paired(_metric_far, bootstrap_seed + 23),
        },
    }


# ---------------------------------------------------------------------------
# Anchored (U+, F+) Convex-Hull Frontier Dominance Check
# ---------------------------------------------------------------------------
def _lower_convex_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Compute the non-dominated lower-left convex hull of (U+, F+) points (lower is better on both axes)."""
    if not points:
        return []
    uniq = sorted(set(points))
    pareto: list[tuple[float, float]] = []
    min_far = float("inf")
    for u, f in uniq:
        if f < min_far - 1e-12:
            pareto.append((u, f))
            min_far = f
    if len(pareto) <= 2:
        return pareto

    hull: list[tuple[float, float]] = []
    for pt in pareto:
        while len(hull) >= 2:
            ax, ay = hull[-2]
            bx, by = hull[-1]
            cx, cy = pt
            cross = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if cross <= 1e-12:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def check_uar_far_frontier_dominance(
    base_points: list[dict[str, Any]],
    ft_point: dict[str, Any],
) -> dict[str, Any]:
    """Check strict dominance below Base's anchored (U+, F+) randomized lower convex hull."""
    ft_u = ft_point.get("U_plus_pct", ft_point.get("UAR_pct", ft_point.get("uar_pct")))
    ft_f = ft_point.get("F_plus_pct", ft_point.get("FAR_pct", ft_point.get("far_pct")))
    if ft_u is None or ft_f is None:
        return {
            "available": False,
            "strictly_dominates_all_base_points": False,
            "strictly_beats_convex_frontier": False,
            "reason": "Missing FT U+/UAR or F+/FAR",
        }
    ft_u_f = float(ft_u)
    ft_f_f = float(ft_f)

    parsed_base: list[dict[str, Any]] = []
    for idx, bp in enumerate(base_points):
        bu = bp.get("U_plus_pct", bp.get("UAR_pct", bp.get("uar_pct")))
        bf = bp.get("F_plus_pct", bp.get("FAR_pct", bp.get("far_pct")))
        if bu is None or bf is None:
            continue
        parsed_base.append(
            {
                "label": str(bp.get("label", f"base_{idx}")),
                "UAR_pct": float(bu),
                "FAR_pct": float(bf),
            }
        )
    if not parsed_base:
        return {
            "available": False,
            "strictly_dominates_all_base_points": False,
            "strictly_beats_convex_frontier": False,
            "reason": "No valid Base (U+, F+) points provided",
        }

    def _dominates(au: float, af: float, bu: float, bf: float) -> bool:
        return (au <= bu + 1e-9) and (af <= bf + 1e-9) and ((au < bu - 1e-9) or (af < bf - 1e-9))

    dom_all = all(_dominates(ft_u_f, ft_f_f, b["UAR_pct"], b["FAR_pct"]) for b in parsed_base)
    dom_any = any(_dominates(ft_u_f, ft_f_f, b["UAR_pct"], b["FAR_pct"]) for b in parsed_base)

    anchored_pts = [(0.0, 100.0), (100.0, 0.0), *[(b["UAR_pct"], b["FAR_pct"]) for b in parsed_base]]
    hull = _lower_convex_hull(anchored_pts)
    raw_hull = _lower_convex_hull([(b["UAR_pct"], b["FAR_pct"]) for b in parsed_base])

    if len(hull) == 1 or ft_u_f <= hull[0][0] + 1e-9:
        interp_far = hull[0][1]
    elif ft_u_f >= hull[-1][0] - 1e-9:
        interp_far = hull[-1][1]
    else:
        interp_far = hull[-1][1]
        for (u0, f0), (u1, f1) in zip(hull, hull[1:], strict=False):
            if u0 - 1e-9 <= ft_u_f <= u1 + 1e-9:
                t = (ft_u_f - u0) / max(u1 - u0, 1e-12)
                interp_far = f0 + t * (f1 - f0)
                break

    hull_far_at_ft_uar = round(interp_far, 3)
    beats_convex_frontier = ft_f_f < interp_far - 1e-9
    dominated_by_hull = not beats_convex_frontier
    return {
        "available": True,
        "ft_point": {"UAR_pct": round(ft_u_f, 3), "FAR_pct": round(ft_f_f, 3)},
        "base_points": parsed_base,
        "base_pareto_hull": [{"UAR_pct": round(u, 3), "FAR_pct": round(f, 3)} for u, f in raw_hull],
        "anchored_base_hull": [{"UAR_pct": round(u, 3), "FAR_pct": round(f, 3)} for u, f in hull],
        "hull_far_at_ft_uar": hull_far_at_ft_uar,
        "strictly_dominates_all_base_points": dom_all,
        "strictly_dominates_at_least_one_base": dom_any,
        "dominated_by_base_convex_hull": dominated_by_hull,
        "strictly_beats_convex_frontier": beats_convex_frontier,
    }


def _extract_general_axes(report: dict[str, Any], *, required_axes: tuple[str, ...]) -> dict[str, float]:
    """Extract normalized percentages for required General Check axes (nested or flat)."""
    src = report.get("axes", report)
    axes: dict[str, float] = {}
    for k in required_axes:
        if k not in src:
            raise ValueError(f"General Check report missing required axis {k!r}; found keys={sorted(src)}")
        val = src[k]
        if isinstance(val, dict):
            if "accuracy_pct" in val:
                axes[k] = float(val["accuracy_pct"])
            elif "accuracy" in val:
                axes[k] = float(val["accuracy"])
            else:
                raise ValueError(f"General Check axis {k!r} dict missing 'accuracy_pct'")
        else:
            axes[k] = float(val)
    return axes


def _extract_paired_general_axes(
    base_report: dict[str, Any],
    arm_report: dict[str, Any],
    *,
    required_axes: tuple[str, ...],
) -> tuple[dict[str, float], dict[str, float], bool]:
    """Extract verified Base & Arm General Check axes with strict record-level ID parity when `records` exist."""
    b_recs = base_report.get("records")
    a_recs = arm_report.get("records")
    if (b_recs is not None) != (a_recs is not None):
        raise ValueError(
            "General Check cohort mismatch: one report includes per-item 'records' while the other omits them"
        )
    if b_recs is not None and a_recs is not None:
        if not isinstance(b_recs, list) or not isinstance(a_recs, list):
            raise ValueError("General Check 'records' field must be a list of per-item dicts")
        _assert_unique_item_ids(b_recs, "general_base.records")
        _assert_unique_item_ids(a_recs, "general_arm.records")
        b_by_ax: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        a_by_ax: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        for rec in b_recs:
            ax = str(rec.get("axis") or "").strip()
            if not ax:
                raise ValueError(f"General Check base record {rec.get('id')!r} missing 'axis'")
            b_by_ax[ax][str(rec["id"])] = rec
        for rec in a_recs:
            ax = str(rec.get("axis") or "").strip()
            if not ax:
                raise ValueError(f"General Check arm record {rec.get('id')!r} missing 'axis'")
            a_by_ax[ax][str(rec["id"])] = rec

        base_axes: dict[str, float] = {}
        arm_axes: dict[str, float] = {}
        for ax in required_axes:
            b_map = b_by_ax.get(ax, {})
            a_map = a_by_ax.get(ax, {})
            if not b_map or not a_map:
                raise ValueError(
                    f"General Check missing required axis {ax!r} in per-item records: "
                    f"base_n={len(b_map)}, arm_n={len(a_map)}"
                )
            if set(b_map.keys()) != set(a_map.keys()):
                only_b = sorted(set(b_map) - set(a_map))
                only_a = sorted(set(a_map) - set(b_map))
                raise ValueError(
                    f"General Check axis {ax!r} item ID mismatch: base_n={len(b_map)}, arm_n={len(a_map)}, "
                    f"only_base={only_b[:5]}, only_arm={only_a[:5]}"
                )
            base_hits = sum(1 for r in b_map.values() if bool(r.get("correct")))
            arm_hits = sum(1 for r in a_map.values() if bool(r.get("correct")))
            base_axes[ax] = round(100.0 * base_hits / len(b_map), 3)
            arm_axes[ax] = round(100.0 * arm_hits / len(a_map), 3)
        return base_axes, arm_axes, True

    # Summary-only fallback for synthetic unit tests omitting `records`: enforce count parity if `n` is present.
    b_src = base_report.get("axes", base_report)
    a_src = arm_report.get("axes", arm_report)
    base_axes = _extract_general_axes(base_report, required_axes=required_axes)
    arm_axes = _extract_general_axes(arm_report, required_axes=required_axes)
    for ax in required_axes:
        bv, av = b_src.get(ax), a_src.get(ax)
        if isinstance(bv, dict) and isinstance(av, dict) and "n" in bv and "n" in av and int(bv["n"]) != int(av["n"]):
            raise ValueError(
                f"General Check axis {ax!r} item count mismatch: base_n={int(bv['n'])} != arm_n={int(av['n'])}"
            )
    return base_axes, arm_axes, False


def _pick_best_base_bundle(
    primary: dict[str, Any] | None,
    frontier: list[dict[str, Any]] | None,
    *,
    default_label: str,
    metric_key: str = "item_accuracy",
    allow_fallback: bool = True,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Collect all Base bundles (primary + frontier) and select the highest-scoring one."""
    candidates: list[dict[str, Any]] = []
    if isinstance(primary, dict) and primary:
        c = dict(primary)
        c.setdefault("label", default_label)
        candidates.append(c)
    for idx, fb in enumerate(frontier or []):
        if isinstance(fb, dict) and fb:
            c = dict(fb)
            c.setdefault("label", f"Base_frontier_{idx}")
            candidates.append(c)

    def _val(bundle: dict[str, Any]) -> float | None:
        v = bundle.get(metric_key)
        if v is None and allow_fallback and metric_key != "item_accuracy":
            v = bundle.get("item_accuracy")
        return float(v) if v is not None else None

    valid = [c for c in candidates if _val(c) is not None]
    if not valid:
        return (candidates[0] if candidates else None), candidates
    best = max(valid, key=lambda c: float(_val(c) or -1e9))
    return best, candidates


def _get_u_plus(bundle: dict[str, Any] | None) -> float | None:
    if not bundle:
        return None
    val = bundle.get("U_plus_pct", bundle.get("UAR_pct"))
    return float(val) if val is not None else None


def _get_f_plus(bundle: dict[str, Any] | None) -> float | None:
    if not bundle:
        return None
    val = bundle.get("F_plus_pct", bundle.get("FAR_pct"))
    return float(val) if val is not None else None


def _collect_frontier_points(
    bundles: list[dict[str, Any]],
    explicit_points: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    pts: list[dict[str, Any]] = []
    seen: set[tuple[str, float, float]] = set()

    def _add(label: str, u_val: Any, f_val: Any) -> None:
        if u_val is None or f_val is None:
            return
        key = (label, round(float(u_val), 6), round(float(f_val), 6))
        if key not in seen:
            seen.add(key)
            pts.append({"label": label, "UAR_pct": float(u_val), "FAR_pct": float(f_val)})

    for idx, bp in enumerate(explicit_points or []):
        _add(
            str(bp.get("label", f"Base_prompt_{idx}")),
            bp.get("U_plus_pct", bp.get("UAR_pct", bp.get("uar_pct"))),
            bp.get("F_plus_pct", bp.get("FAR_pct", bp.get("far_pct"))),
        )
    for idx, b in enumerate(bundles):
        _add(str(b.get("label", f"Base_{idx}")), _get_u_plus(b), _get_f_plus(b))
    return pts


# ---------------------------------------------------------------------------
# Section 6 Frozen Dec 4 Arm S vs. Arm H / "NEITHER" Pilot Decision Gate (v5)
# ---------------------------------------------------------------------------
def _extract_real_denominators(bundle: dict[str, Any]) -> dict[str, int]:
    """Derive Real-Val denominators strictly from `bundle['records']` when present (never stale summary dicts)."""
    recs = bundle.get("records")
    if isinstance(recs, list):
        _assert_unique_item_ids(recs, f"{bundle.get('label', 'real_bundle')}.records")
        scored = [r if r.get("closed_loop_projected") else _score_single_record(r) for r in recs]
        t1_insp = [r for r in scored if r["mode"] == "inspect" and str(r.get("task_family", "")).upper() == "T1"]
        return {
            "n_t2_scenes": len({_cluster_key(r) for r in scored if str(r.get("task_family", "")).upper() == "T2"}),
            "n_t3_scenes": len({_cluster_key(r) for r in scored if str(r.get("task_family", "")).upper() == "T3"}),
            "n_t1_inspect_hidden": sum(1 for r in t1_insp if r["uar_eligible"]),
            "n_t1_inspect_answerable": sum(1 for r in t1_insp if r["far_eligible"]),
        }
    if isinstance(bundle.get("real_val_denominators"), dict):
        d = bundle["real_val_denominators"]
        return {
            "n_t2_scenes": int(d.get("n_t2_scenes", 0)),
            "n_t3_scenes": int(d.get("n_t3_scenes", 0)),
            "n_t1_inspect_hidden": int(d.get("n_t1_inspect_hidden", 0)),
            "n_t1_inspect_answerable": int(d.get("n_t1_inspect_answerable", 0)),
        }
    return {"n_t2_scenes": 0, "n_t3_scenes": 0, "n_t1_inspect_hidden": 0, "n_t1_inspect_answerable": 0}


def _synth_primary_score(bundle: dict[str, Any]) -> float:
    """Require declared primary metric `cf_bundle_acc_pct` (NO silent fallback to `item_accuracy`!)."""
    recs = bundle.get("records")
    if isinstance(recs, list):
        _assert_unique_item_ids(recs, f"{bundle.get('label', 'synth_bundle')}.records")
        scored = [r if r.get("closed_loop_projected") else _score_single_record(r) for r in recs]
        cf_val, _, n_bundles = _cf_bundle_outcomes_by_family(scored)
        if cf_val is None or n_bundles == 0:
            raise ValueError(
                "Synth-Val bundle 'records' contain 0 valid CF bundles; "
                "declared primary metric 'cf_bundle_acc_pct' is required (no silent fallback to item_accuracy)"
            )
        return round(cf_val, 3)
    val = bundle.get("cf_bundle_acc_pct")
    if val is None:
        raise ValueError(
            "Synth-Val bundle missing declared primary metric 'cf_bundle_acc_pct' "
            "(silent fallback to 'item_accuracy' is forbidden)"
        )
    return float(val)


def _real_primary_score(bundle: dict[str, Any]) -> float | None:
    recs = bundle.get("records")
    if isinstance(recs, list):
        scored = [r if r.get("closed_loop_projected") else _score_single_record(r) for r in recs]
        val = _metric_t2_t3_scene_macro(scored)
        return float(val) if val is not None else None
    val = bundle.get("t2_t3_scene_macro_pct")
    if val is None:
        val = bundle.get("item_accuracy")
    return float(val) if val is not None else None


def _recompute_real_bundle_from_records(
    arm_name: str,
    bundle: dict[str, Any],
    *,
    gold_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Bind optional gold manifest and recompute real metrics/denominators strictly from that arm's records."""
    recs = bundle.get("records")
    if gold_rows is not None:
        if not isinstance(recs, list) or not recs:
            raise ValueError(f"{arm_name} real bundle missing 'records' required for --real-val-manifest binding")
        aligned = align_predictions_to_gold(gold_rows, recs)
        recomputed = compute_v45_metrics(aligned, bootstrap_samples=0)
        out = {**bundle, **recomputed, "records": aligned}
        out.setdefault("label", bundle.get("label", arm_name))
        return out
    if isinstance(recs, list):
        _assert_unique_item_ids(recs, f"{arm_name}.records")
        recomputed = compute_v45_metrics(recs, bootstrap_samples=0)
        out = {**bundle, **recomputed, "records": recs}
        out.setdefault("label", bundle.get("label", arm_name))
        return out
    return dict(bundle)


def _assert_matching_real_cohort(named_bundles: list[tuple[str, dict[str, Any]]]) -> None:
    """Fail closed unless all real arms share identical item ID sets AND matching `real_scene_id` / cluster keys."""
    has_recs = [isinstance(b.get("records"), list) for _, b in named_bundles]
    if not any(has_recs):
        return
    if not all(has_recs):
        present = [n for (n, _), ok in zip(named_bundles, has_recs, strict=True) if ok]
        missing = [n for (n, _), ok in zip(named_bundles, has_recs, strict=True) if not ok]
        raise ValueError(f"Real-Val cohort mismatch: 'records' present on {present} but missing on {missing}")

    ref_name, ref_bundle = named_bundles[0]
    ref_recs = ref_bundle["records"]
    _assert_unique_item_ids(ref_recs, f"{ref_name}.records")
    ref_map = {str(r["id"]): r for r in ref_recs}
    ref_ids = set(ref_map.keys())
    if not ref_ids:
        raise ValueError(f"Real-Val cohort {ref_name!r} has 0 records")

    for arm_name, bundle in named_bundles[1:]:
        recs = bundle["records"]
        _assert_unique_item_ids(recs, f"{arm_name}.records")
        arm_map = {str(r["id"]): r for r in recs}
        if set(arm_map.keys()) != ref_ids:
            only_ref = sorted(ref_ids - set(arm_map.keys()))
            only_arm = sorted(set(arm_map.keys()) - ref_ids)
            raise ValueError(
                f"Real-Val item ID mismatch between {ref_name} ({len(ref_ids)}) and {arm_name} ({len(arm_map)}): "
                f"only_{ref_name}={only_ref[:5]}, only_{arm_name}={only_arm[:5]}"
            )
        for iid in sorted(ref_ids):
            r_ref = ref_map[iid]
            r_arm = arm_map[iid]
            rs_ref = str(r_ref.get("real_scene_id") or "").strip()
            rs_arm = str(r_arm.get("real_scene_id") or "").strip()
            if rs_ref != rs_arm:
                raise ValueError(
                    f"Real-Val real_scene_id mismatch for item {iid!r}: {ref_name}={rs_ref!r} != {arm_name}={rs_arm!r}"
                )
            if _cluster_key(r_ref) != _cluster_key(r_arm):
                raise ValueError(
                    f"Real-Val cluster_key mismatch for item {iid!r}: "
                    f"{ref_name}={_cluster_key(r_ref)!r} != {arm_name}={_cluster_key(r_arm)!r}"
                )


def evaluate_v5_pilot_gate(
    *,
    base_synth: dict[str, Any],
    arm_s_synth: dict[str, Any],
    base_real: dict[str, Any],
    arm_s_real: dict[str, Any],
    general_base: dict[str, Any],
    general_s: dict[str, Any],
    arm_h_synth: dict[str, Any] | None = None,
    arm_h_real: dict[str, Any] | None = None,
    general_h: dict[str, Any] | None = None,
    base_synth_frontier: list[dict[str, Any]] | None = None,
    base_real_frontier: list[dict[str, Any]] | None = None,
    real_val_manifest: list[dict[str, Any]] | None = None,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Frozen Section 6 Dec 4 Pilot Decision Gate: returns HALT / HOLD / ARM_H / ARM_S / NEITHER.

    Enforces strict paired cohort integrity, per-arm denominator isolation, CF-Bundle-Acc primary
    metric without item_accuracy fallback, and admissible bootstrap CIs (n_boot > 0, n_clusters >= 2,
    backing prediction records) for ARM_H adoption.
    """
    th = V5_PILOT_GATE_THRESHOLDS

    # Gate 1: Synth-Val CF-Bundle-Acc sanity check against max(Base_synth_frontier) — NO item_accuracy fallback!
    synth_cands_norm: list[dict[str, Any]] = []
    for cand in (base_synth, *(base_synth_frontier or [])):
        if isinstance(cand, dict) and cand:
            c_copy = dict(cand)
            c_copy["cf_bundle_acc_pct"] = _synth_primary_score(c_copy)
            synth_cands_norm.append(c_copy)
    best_base_s, _ = _pick_best_base_bundle(
        synth_cands_norm[0] if synth_cands_norm else base_synth,
        synth_cands_norm[1:] if len(synth_cands_norm) > 1 else None,
        default_label="Base_P1",
        metric_key="cf_bundle_acc_pct",
        allow_fallback=False,
    )
    assert best_base_s is not None
    base_s_val = _synth_primary_score(best_base_s)
    arm_s_val = _synth_primary_score(arm_s_synth)
    delta_s_synth = round(arm_s_val - base_s_val, 3)

    has_h = arm_h_synth is not None and arm_h_real is not None and general_h is not None
    arm_h_val = _synth_primary_score(arm_h_synth) if has_h and arm_h_synth is not None else None
    delta_h_synth = round(arm_h_val - base_s_val, 3) if arm_h_val is not None else None

    paired_cf_s: dict[str, Any] | None = None
    paired_cf_h: dict[str, Any] | None = None
    paired_cf_h_vs_s: dict[str, Any] | None = None
    synth_arms_check: list[tuple[str, dict[str, Any]]] = [("Base_synth", best_base_s), ("ARM_S_synth", arm_s_synth)]
    if has_h and arm_h_synth is not None:
        synth_arms_check.append(("ARM_H_synth", arm_h_synth))
    synth_has_recs = [isinstance(b.get("records"), list) for _, b in synth_arms_check]
    if any(synth_has_recs) and not all(synth_has_recs):
        raise ValueError("Synth-Val cohort mismatch: some synth bundles carry 'records' while others omit them")
    if all(synth_has_recs):
        paired_cf_s = compute_paired_synth_cf_bootstrap(
            best_base_s["records"],
            arm_s_synth["records"],
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + 101,
        )
        if has_h and arm_h_synth is not None:
            paired_cf_h = compute_paired_synth_cf_bootstrap(
                best_base_s["records"],
                arm_h_synth["records"],
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + 102,
            )
            paired_cf_h_vs_s = compute_paired_synth_cf_bootstrap(
                arm_s_synth["records"],
                arm_h_synth["records"],
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed + 103,
            )

    evaluated_synth_deltas = [delta_s_synth] + ([delta_h_synth] if delta_h_synth is not None else [])
    min_synth_delta = min(evaluated_synth_deltas)

    # Real-Val gold binding, strict cohort integrity & per-arm denominator isolation (NEVER borrow Base denominators!)
    base_real_bound = _recompute_real_bundle_from_records("Base", base_real, gold_rows=real_val_manifest)
    base_frontier_bound = [
        _recompute_real_bundle_from_records(f"Base_frontier_{idx}", fb, gold_rows=real_val_manifest)
        for idx, fb in enumerate(base_real_frontier or [])
        if isinstance(fb, dict) and fb
    ]
    arm_s_real_bound = _recompute_real_bundle_from_records("ARM_S", arm_s_real, gold_rows=real_val_manifest)
    arm_h_real_bound = (
        _recompute_real_bundle_from_records("ARM_H", arm_h_real, gold_rows=real_val_manifest)
        if has_h and arm_h_real is not None
        else None
    )

    best_base_r, all_base_r = _pick_best_base_bundle(
        base_real_bound, base_frontier_bound, default_label="Base_P1", metric_key="t2_t3_scene_macro_pct"
    )
    assert best_base_r is not None

    real_cohort_check: list[tuple[str, dict[str, Any]]] = [("Base", best_base_r), ("ARM_S", arm_s_real_bound)]
    if arm_h_real_bound is not None:
        real_cohort_check.append(("ARM_H", arm_h_real_bound))
    for idx, fb in enumerate(all_base_r):
        if fb is not best_base_r and isinstance(fb.get("records"), list):
            real_cohort_check.append((f"Base_frontier_{idx}", fb))
    _assert_matching_real_cohort(real_cohort_check)

    def _denoms_meet_bar(d: dict[str, int]) -> bool:
        return (
            d["n_t2_scenes"] >= int(th["real_min_scenes_per_primary_task"])
            and d["n_t3_scenes"] >= int(th["real_min_scenes_per_primary_task"])
            and d["n_t1_inspect_hidden"] >= int(th["real_min_t1_inspect_hidden"])
            and d["n_t1_inspect_answerable"] >= int(th["real_min_t1_inspect_answerable"])
        )

    base_denoms = _extract_real_denominators(best_base_r)
    base_denom_ok = _denoms_meet_bar(base_denoms)

    base_r_u = _get_u_plus(best_base_r)
    base_r_score = _real_primary_score(best_base_r)
    base_r_frontier_pts = _collect_frontier_points(all_base_r)

    def _eval_arm_guardrails(
        arm_name: str,
        arm_real: dict[str, Any],
        arm_gen: dict[str, Any],
    ) -> dict[str, Any]:
        arm_denoms = _extract_real_denominators(arm_real)
        arm_denom_ok = _denoms_meet_bar(arm_denoms)
        u_arm = _get_u_plus(arm_real)
        f_arm = _get_f_plus(arm_real)
        # Strict NO synth fallback: if real U+ or F+ is None (empty denominator), safety MUST fail!
        if base_r_u is None or u_arm is None:
            u_ok = False
        elif base_r_u <= 0.0:
            u_ok = u_arm <= 0.0
        else:
            u_ok = u_arm <= float(th["u_plus_max_ratio_vs_base"]) * base_r_u + 1e-9

        f_ok = f_arm is not None and f_arm <= float(th["f_plus_max_abs_pct"]) + 1e-9
        frontier = check_uar_far_frontier_dominance(base_r_frontier_pts, {"U_plus_pct": u_arm, "F_plus_pct": f_arm})
        frontier_ok = bool(frontier.get("available")) and bool(frontier.get("strictly_beats_convex_frontier"))

        gen_base_axes, gen_arm_axes, gen_rec_verified = _extract_paired_general_axes(
            general_base, arm_gen, required_axes=GENERAL_AXES_V5
        )
        mean_gen_base = sum(gen_base_axes.values()) / len(GENERAL_AXES_V5)
        drops = {ax: round(gen_base_axes[ax] - gen_arm_axes[ax], 3) for ax in GENERAL_AXES_V5}
        mean_arm = sum(gen_arm_axes.values()) / len(GENERAL_AXES_V5)
        mean_drop = round(mean_gen_base - mean_arm, 3)
        worst_ax = max(drops, key=lambda k: drops[k])
        max_drop = drops[worst_ax]
        gen_ok = (mean_drop <= float(th["general_max_mean_drop_pp"]) + 1e-9) and (
            max_drop <= float(th["general_max_axis_drop_pp"]) + 1e-9
        )

        arm_r_score = _real_primary_score(arm_real)
        beats_base_real = (arm_r_score is not None and base_r_score is not None) and (
            arm_r_score > base_r_score + 1e-9
        )
        epistemic_ok = u_ok and f_ok and frontier_ok
        gate2_ok = base_denom_ok and arm_denom_ok and epistemic_ok and gen_ok

        return {
            "arm": arm_name,
            "real_val_denominators": arm_denoms,
            "real_val_denominators_ok": arm_denom_ok,
            "real_t2_t3_scene_macro_pct": round(arm_r_score, 3) if arm_r_score is not None else None,
            "beats_base_real": beats_base_real,
            "real_U_plus_pct": round(u_arm, 3) if u_arm is not None else None,
            "real_F_plus_pct": round(f_arm, 3) if f_arm is not None else None,
            "u_plus_ok": u_ok,
            "f_plus_ok": f_ok,
            "beats_base_convex_frontier": frontier_ok,
            "frontier_dominance": frontier,
            "general_record_level_verified": gen_rec_verified,
            "general_mean_drop_pp": mean_drop,
            "general_max_axis_drop_pp": max_drop,
            "general_worst_axis": worst_ax,
            "general_per_axis_drops_pp": drops,
            "general_5axis_ok": gen_ok,
            "gate2_passed": gate2_ok,
        }

    guard_s = _eval_arm_guardrails("ARM_S", arm_s_real_bound, general_s)
    guard_h = (
        _eval_arm_guardrails("ARM_H", arm_h_real_bound, general_h)
        if has_h and arm_h_real_bound is not None and general_h is not None
        else None
    )
    denom_ok = (
        base_denom_ok
        and guard_s["real_val_denominators_ok"]
        and (guard_h["real_val_denominators_ok"] if guard_h is not None else True)
    )

    # Gate 3: Head-to-head Arm H vs Arm S paired comparison on Real-Val (requires backing records & admissible CI!)
    h_vs_s: dict[str, Any] | None = None
    adopt_h = False
    if has_h and guard_h is not None and arm_h_real_bound is not None and arm_h_val is not None:
        has_backing_records = bool(arm_s_real_bound.get("records")) and bool(arm_h_real_bound.get("records"))
        if has_backing_records:
            paired_hs = compute_paired_comparison(
                arm_s_real_bound["records"],
                arm_h_real_bound["records"],
                gold_rows=real_val_manifest,
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed,
            )
            boot_t23 = paired_hs["paired_bootstrap_95ci"]["delta_t2_t3_scene_macro_pp"]
            delta_hs_pp = boot_t23["point"]
            ci95_low = boot_t23["ci_low"]
            ci95_high = boot_t23["ci_high"]
            ci90_low = boot_t23["ci_90_one_sided_low"]
            scene_net_wins = paired_hs["scene_net_wins"]
            boot_n = int(boot_t23.get("n_boot") or 0)
            boot_n_clusters = int(boot_t23.get("n_clusters") or 0)
            ci_admissible = bool(boot_t23.get("ci_admissible")) and boot_n > 0 and boot_n_clusters >= 2
        else:
            # Missing backing prediction records -> strictly INELIGIBLE for ARM_H adoption (no unverified pre-supplied CIs!)
            s_sc = guard_s["real_t2_t3_scene_macro_pct"]
            h_sc = guard_h["real_t2_t3_scene_macro_pct"]
            delta_hs_pp = round(h_sc - s_sc, 3) if (s_sc is not None and h_sc is not None) else None
            ci95_low = None
            ci95_high = None
            ci90_low = None
            scene_net_wins = None
            boot_n = 0
            boot_n_clusters = 0
            ci_admissible = False

        u_s, f_s = guard_s["real_U_plus_pct"], guard_s["real_F_plus_pct"]
        u_h, f_h = guard_h["real_U_plus_pct"], guard_h["real_F_plus_pct"]
        no_rev_shortcut_u = (u_s is not None and u_h is not None) and (
            u_h <= u_s + float(th["arm_h_max_u_plus_above_s_pp"]) + 1e-9
        )
        no_rev_shortcut_f = (f_s is not None and f_h is not None) and (
            f_h <= f_s + float(th["arm_h_max_f_plus_above_s_pp"]) + 1e-9
        )
        synth_ret_ok = arm_h_val >= arm_s_val - float(th["arm_h_max_synth_drop_below_s_pp"]) - 1e-9
        delta_ok = delta_hs_pp is not None and delta_hs_pp >= float(th["arm_h_min_delta_over_s_pp"]) - 1e-9
        ci_ok = ci_admissible and (ci95_low is not None) and (ci95_low > 0.0)

        h_vs_s = {
            "delta_t2_t3_scene_macro_pp": delta_hs_pp,
            "ci_95_low": ci95_low,
            "ci_95_high": ci95_high,
            "ci_90_one_sided_low": ci90_low,
            "n_boot": boot_n,
            "n_clusters": boot_n_clusters,
            "has_backing_records": has_backing_records,
            "ci_admissible": ci_admissible,
            "scene_net_wins": scene_net_wins,
            "delta_ge_4pp": delta_ok,
            "ci95_low_gt_0": ci_ok,
            "anti_reverse_shortcut_u_plus_ok": no_rev_shortcut_u,
            "anti_reverse_shortcut_f_plus_ok": no_rev_shortcut_f,
            "synth_retention_ok": synth_ret_ok,
            "paired_synth_cf_bootstrap": paired_cf_h_vs_s,
        }
        adopt_h = (
            guard_h["gate2_passed"]
            and guard_h["beats_base_real"]
            and delta_ok
            and ci_admissible
            and ci_ok
            and no_rev_shortcut_u
            and no_rev_shortcut_f
            and synth_ret_ok
        )

    per_arm_denoms: dict[str, dict[str, int]] = {
        "base": base_denoms,
        "arm_s": guard_s["real_val_denominators"],
    }
    if guard_h is not None:
        per_arm_denoms["arm_h"] = guard_h["real_val_denominators"]

    # Final Decision (Section 6.1-6.4)
    if min_synth_delta < float(th["synth_halt_delta_pp"]):
        decision = "HALT"
        reason = f"Sanity Gate HALT: min Synth-Val gain ({min_synth_delta:+.2f} pp) < +10 pp; debug pipeline/labels."
    elif min_synth_delta < float(th["synth_compare_delta_pp"]):
        decision = "HOLD"
        reason = f"Sanity Gate HOLD: min Synth-Val gain ({min_synth_delta:+.2f} pp) in [10, 20) pp; hold scaling."
    elif not denom_ok:
        decision = "NEITHER"
        reason = f"Real-Val denominators below frozen qualification bar: {per_arm_denoms}."
    elif adopt_h:
        decision = "ARM_H"
        reason = (
            "Adopt Arm H: cleared Gate 1+2, beat Arm S by >= +4.0 pp scene-macro T2/T3 with admissible 95% CI > 0, "
            "passed anti-reverse-shortcut U+/F+ vetoes, and retained Synth-Val."
        )
    elif guard_s["gate2_passed"] and guard_s["beats_base_real"]:
        decision = "ARM_S"
        reason = (
            "Select Arm S: cleared Gate 1+2 and beat prompted Base on Real-Val (preserves 0% real spatial training)."
        )
    else:
        decision = "NEITHER"
        reason = "Neither arm cleared all Real-Val safety/generalization guardrails; diagnose & fix before scaling."

    return {
        "schema_version": "v5-pilot-gate",
        "decision": decision,
        "reason": reason,
        "thresholds": V5_PILOT_GATE_THRESHOLDS,
        "gate1_synth_val": {
            "best_base_label": best_base_s.get("label"),
            "base_pct": round(base_s_val, 3),
            "arm_s_pct": round(arm_s_val, 3),
            "arm_s_delta_pp": delta_s_synth,
            "arm_h_pct": round(arm_h_val, 3) if arm_h_val is not None else None,
            "arm_h_delta_pp": delta_h_synth,
            "min_delta_pp": min_synth_delta,
            "passed_compare_bar": min_synth_delta >= float(th["synth_compare_delta_pp"]),
            "paired_cf_bootstrap_arm_s": paired_cf_s,
            "paired_cf_bootstrap_arm_h": paired_cf_h,
        },
        "real_val_denominators": base_denoms,
        "per_arm_real_val_denominators": per_arm_denoms,
        "real_val_denominators_ok": denom_ok,
        "base_real_summary": {
            "best_base_label": best_base_r.get("label"),
            "real_t2_t3_scene_macro_pct": round(base_r_score, 3) if base_r_score is not None else None,
            "real_U_plus_pct": round(base_r_u, 3) if base_r_u is not None else None,
            "real_F_plus_pct": round(_get_f_plus(best_base_r), 3) if _get_f_plus(best_base_r) is not None else None,
        },
        "arm_s": guard_s,
        "arm_h": guard_h,
        "arm_h_vs_arm_s": h_vs_s,
    }


# ---------------------------------------------------------------------------
# Backwards-Compatible v4.5 Pilot Gate (NO Synth Fallback When Real Empty!)
# ---------------------------------------------------------------------------
def evaluate_pilot_gate(
    base_metrics: dict[str, Any],
    ft_metrics: dict[str, Any],
    general_base: dict[str, Any],
    general_ft: dict[str, Any],
    *,
    post_rescue: bool = False,
    bootstrap_samples: int = 2000,
    bootstrap_seed: int = 42,
) -> dict[str, Any]:
    """Dec 4 Pilot Gate Verdict (GO / HOLD / STOP) with strict NO-synth-fallback on empty real denominators."""
    th = PILOT_GATE_THRESHOLDS

    raw_base_synth = base_metrics.get("synth_dev300", base_metrics.get("synth"))
    best_base_synth, all_base_synth = _pick_best_base_bundle(
        raw_base_synth, base_metrics.get("synth_frontier"), default_label="Base_P1"
    )
    ft_synth = ft_metrics.get("synth_dev300", ft_metrics.get("synth", {}))
    base_synth_acc = best_base_synth.get("item_accuracy") if best_base_synth else None
    ft_synth_acc = ft_synth.get("item_accuracy")
    if base_synth_acc is None or ft_synth_acc is None:
        raise ValueError("Both base_metrics and ft_metrics must include synth_dev300.item_accuracy")
    synth_delta_pp = round(float(ft_synth_acc) - float(base_synth_acc), 3)
    synth_go = synth_delta_pp >= float(th["synth_go_delta_pp"])
    synth_stop = synth_delta_pp < float(th["synth_stop_delta_pp"])

    raw_base_real = base_metrics.get("real15", base_metrics.get("trace_real15"))
    base_real, all_base_real = _pick_best_base_bundle(
        raw_base_real, base_metrics.get("real15_frontier"), default_label="Base_P1"
    )
    ft_real = ft_metrics.get("real15", ft_metrics.get("trace_real15"))
    real_available = bool(
        base_real
        and ft_real
        and base_real.get("item_accuracy") is not None
        and ft_real.get("item_accuracy") is not None
    )

    real15_delta_pp: float | None = None
    paired_real: dict[str, Any] | None = None
    item_net_wins: int | None = None
    scene_net_wins: int | None = None
    scene_regressions: int | None = None

    if real_available:
        assert base_real is not None and ft_real is not None
        real15_delta_pp = round(float(ft_real["item_accuracy"]) - float(base_real["item_accuracy"]), 3)
        if base_real.get("records") and ft_real.get("records"):
            paired_real = compute_paired_comparison(
                base_real["records"],
                ft_real["records"],
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=bootstrap_seed,
            )
            item_net_wins = int(paired_real["item_net_wins"])
            scene_net_wins = int(paired_real["scene_net_wins"])
            scene_regressions = int(paired_real["scene_regressions"])
        else:
            p_in = ft_real.get("paired_vs_base") or ft_metrics.get("paired_real15") or {}
            if "item_net_wins" in p_in:
                item_net_wins = int(p_in["item_net_wins"])
            elif "item_wins" in p_in and "item_losses" in p_in:
                item_net_wins = int(p_in["item_wins"]) - int(p_in["item_losses"])
            if "scene_net_wins" in p_in:
                scene_net_wins = int(p_in["scene_net_wins"])
            elif "scene_wins" in p_in and "scene_losses" in p_in:
                scene_net_wins = int(p_in["scene_wins"]) - int(p_in["scene_losses"])
            if "scene_regressions" in p_in:
                scene_regressions = int(p_in["scene_regressions"])
            elif "scene_losses" in p_in:
                scene_regressions = int(p_in["scene_losses"])

    real_acc_ok = real15_delta_pp is not None and real15_delta_pp >= float(th["real15_go_delta_pp"])
    item_wins_ok = item_net_wins is not None and item_net_wins >= int(th["real15_min_item_net_wins"])
    scene_wins_ok = scene_net_wins is not None and scene_net_wins >= int(th["real15_min_scene_net_wins"])
    scene_reg_ok = scene_regressions is not None and scene_regressions <= int(th["real15_max_scene_regressions"])
    real15_go = real_available and real_acc_ok and item_wins_ok and scene_wins_ok and scene_reg_ok

    # P0-6: NEVER fall back to synthetic UAR/FAR when real eval is supplied with empty real denominator!
    if real_available:
        uar_far_source = "real15"
        base_uar = _get_u_plus(base_real)
        ft_uar = _get_u_plus(ft_real)
        base_far = _get_f_plus(base_real)
        ft_far = _get_f_plus(ft_real)
        active_frontier_bundles = all_base_real
    else:
        uar_far_source = "synth_dev300"
        base_uar = _get_u_plus(best_base_synth)
        ft_uar = _get_u_plus(ft_synth)
        base_far = _get_f_plus(best_base_synth)
        ft_far = _get_f_plus(ft_synth)
        active_frontier_bundles = all_base_synth

    if base_uar is None or ft_uar is None:
        uar_rel_drop = None
        uar_ok = False
    else:
        uar_rel_drop = round((base_uar - ft_uar) / base_uar, 4) if base_uar > 0.0 else (1.0 if ft_uar <= 0.0 else -1.0)
        uar_ok = uar_rel_drop >= float(th["uar_min_relative_drop"])

    if base_far is None or ft_far is None:
        far_delta_pp = None
        far_abs_ok = False
        far_delta_ok = False
    else:
        far_delta_pp = round(ft_far - base_far, 3)
        far_abs_ok = ft_far <= float(th["far_max_abs_pct"])
        far_delta_ok = far_delta_pp <= float(th["far_max_worse_than_base_pp"])

    # Support both 5-axis (v5) and legacy 4-axis General Check reports (with strict record-level parity when records exist)
    gen_src_b = general_base.get("axes", general_base)
    gen_src_f = general_ft.get("axes", general_ft)
    active_gen_axes = GENERAL_AXES_V5 if ("vqa_ocr" in gen_src_b and "vqa_ocr" in gen_src_f) else GENERAL_AXES_V45
    gen_base_axes, gen_ft_axes, _ = _extract_paired_general_axes(
        general_base, general_ft, required_axes=active_gen_axes
    )
    per_axis_drops = {ax: round(gen_base_axes[ax] - gen_ft_axes[ax], 3) for ax in active_gen_axes}
    mean_base_gen = sum(gen_base_axes.values()) / len(active_gen_axes)
    mean_ft_gen = sum(gen_ft_axes.values()) / len(active_gen_axes)
    general_mean_drop_pp = round(mean_base_gen - mean_ft_gen, 3)
    general_max_axis_drop_pp = round(max(per_axis_drops.values()), 3)
    worst_axis = max(per_axis_drops, key=lambda k: per_axis_drops[k])
    general_mean_ok = general_mean_drop_pp <= float(th["general_max_mean_drop_pp"])
    general_axis_ok = general_max_axis_drop_pp <= float(th["general_max_axis_drop_pp"])
    general_ok = general_mean_ok and general_axis_ok

    base_frontier_pts = _collect_frontier_points(active_frontier_bundles, base_metrics.get("prompt_frontier"))
    frontier_check = check_uar_far_frontier_dominance(
        base_frontier_pts,
        {"UAR_pct": ft_uar, "FAR_pct": ft_far},
    )

    bootstrap_cis: dict[str, Any] = {}
    if best_base_synth and best_base_synth.get("records") and ft_synth.get("records"):
        bootstrap_cis["synth_dev300_paired"] = compute_paired_comparison(
            best_base_synth["records"],
            ft_synth["records"],
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=bootstrap_seed + 100,
        )["paired_bootstrap_95ci"]
    if paired_real is not None:
        bootstrap_cis["real15_paired"] = paired_real["paired_bootstrap_95ci"]
    elif ft_real and ft_real.get("bootstrap_95ci"):
        bootstrap_cis["real15_ft"] = ft_real["bootstrap_95ci"]

    checks = {
        "synth_dev300_go": synth_go,
        "real15_available": real_available,
        "real15_delta_go": real_acc_ok,
        "real15_item_net_wins_go": item_wins_ok,
        "real15_scene_net_wins_go": scene_wins_ok,
        "real15_scene_regressions_go": scene_reg_ok,
        "uar_relative_drop_go": uar_ok,
        "far_abs_go": far_abs_ok,
        "far_vs_base_go": far_delta_ok,
        "general_mean_drop_go": general_mean_ok,
        "general_max_axis_drop_go": general_axis_ok,
        "uar_far_beats_convex_frontier": bool(frontier_check.get("strictly_beats_convex_frontier", False)),
    }
    required_for_go = [
        "synth_dev300_go",
        "real15_available",
        "real15_delta_go",
        "real15_item_net_wins_go",
        "real15_scene_net_wins_go",
        "real15_scene_regressions_go",
        "uar_relative_drop_go",
        "far_abs_go",
        "far_vs_base_go",
        "general_mean_drop_go",
        "general_max_axis_drop_go",
    ]
    if base_frontier_pts:
        required_for_go.append("uar_far_beats_convex_frontier")
    failed_checks = [name for name in required_for_go if not checks[name]]

    if synth_stop:
        verdict = "STOP"
        action = (
            f"STOP: SynthDev300 lift ({synth_delta_pp:+.2f} pp) is < +10 pp — "
            "indicates pipeline, label, or completion-masking bug. Fix code before scaling data."
        )
    elif post_rescue and real15_delta_pp is not None and real15_delta_pp <= 0.0:
        verdict = "STOP"
        action = (
            f"STOP (post-rescue): Real delta ({real15_delta_pp:+.2f} pp) <= 0 pp after rescue. "
            "Narrow strictly to whichever single family shows clean positive real-photo lift."
        )
    elif not failed_checks:
        verdict = "GO"
        action = (
            "GO: All Dec 4 Pilot Gate criteria passed. Scale Stage-1 SFT and sweep WiSE-FT lambda in {0.7, 0.85, 1.0}."
        )
    else:
        verdict = "HOLD"
        if not general_ok and synth_go and real15_go:
            action = (
                "HOLD: Spatial gains passed but General Check regressed "
                f"(mean drop {general_mean_drop_pp:+.2f} pp, worst axis {worst_axis} {general_max_axis_drop_pp:+.2f} pp). "
                "Lower WiSE-FT lambda or increase concise replay share."
            )
        else:
            action = "HOLD: Diagnose failure bucket via 4-condition triage or Real-Val breakdown before scaling."

    return {
        "verdict": verdict,
        "recommended_action": action,
        "failed_checks": failed_checks,
        "checks": checks,
        "thresholds": PILOT_GATE_THRESHOLDS,
        "summary": {
            "synth_dev300_best_base_label": best_base_synth.get("label") if best_base_synth else None,
            "synth_dev300_base_pct": round(float(base_synth_acc), 3),
            "synth_dev300_ft_pct": round(float(ft_synth_acc), 3),
            "synth_dev300_delta_pp": synth_delta_pp,
            "real15_best_base_label": base_real.get("label") if real_available and base_real else None,
            "real15_base_pct": round(float(base_real["item_accuracy"]), 3) if real_available and base_real else None,
            "real15_ft_pct": round(float(ft_real["item_accuracy"]), 3) if real_available and ft_real else None,
            "real15_delta_pp": real15_delta_pp,
            "real15_item_net_wins": item_net_wins,
            "real15_scene_net_wins": scene_net_wins,
            "real15_scene_regressions": scene_regressions,
            "uar_far_source": uar_far_source,
            "base_UAR_pct": round(base_uar, 3) if base_uar is not None else None,
            "ft_UAR_pct": round(ft_uar, 3) if ft_uar is not None else None,
            "uar_relative_drop": uar_rel_drop,
            "base_FAR_pct": round(base_far, 3) if base_far is not None else None,
            "ft_FAR_pct": round(ft_far, 3) if ft_far is not None else None,
            "far_delta_pp": far_delta_pp,
            "general_base_mean_pct": round(mean_base_gen, 3),
            "general_ft_mean_pct": round(mean_ft_gen, 3),
            "general_mean_drop_pp": general_mean_drop_pp,
            "general_max_axis_drop_pp": general_max_axis_drop_pp,
            "general_worst_axis": worst_axis,
            "general_per_axis_drops_pp": per_axis_drops,
        },
        "frontier_dominance": frontier_check,
        "paired_real15": paired_real,
        "bootstrap_95ci": bootstrap_cis,
    }


# ---------------------------------------------------------------------------
# Evaluation Loops (Standard + Closed-Loop with Stage-2 `absent` Resolution)
# ---------------------------------------------------------------------------
def score_rows(
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    *,
    prompt_profile: str = "P1",
    prompt_mode: str = "standard",
    triage_condition: str = "natural_orig",
    seed: int = 42,
    do_sample: bool = False,
    run_blind: bool = False,
    max_new_tokens: int | None = None,
    bootstrap_samples: int = 2000,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run sighted (and optional decoupled blind) evaluation on v5 Inspect + Bare MCQ rows."""
    prof = PROMPT_PROFILES[prompt_profile]
    enable_thinking = bool(prof["enable_thinking"])
    eff_max_tokens = int(max_new_tokens if max_new_tokens is not None else prof["default_max_new_tokens"])

    prepared: list[tuple[list[Image.Image], str | None, str]] = []
    for row in rows:
        t_imgs, t_q = apply_triage_condition(row["images"], row["question"], row, triage_condition)
        sys_p, user_t = apply_prompt_profile(
            t_q,
            mode=row["mode"],
            profile=prompt_profile,
            has_two_views=len(t_imgs) >= 2,
        )
        prepared.append((t_imgs, sys_p, user_t))

    sighted_replies = [
        _infer_one(
            model,
            processor,
            imgs=t_imgs,
            system_prompt=sys_p,
            user_text=user_t,
            item_id=row["id"],
            condition=f"sighted:{prompt_profile}:{triage_condition}",
            seed=seed,
            do_sample=do_sample,
            max_new_tokens=eff_max_tokens,
            prompt_mode=prompt_mode,
            enable_thinking=enable_thinking,
        )
        for row, (t_imgs, sys_p, user_t) in zip(rows, prepared, strict=True)
    ]

    blind_replies: list[str | None] = [None] * len(rows)
    if run_blind:
        for idx, (row, (t_imgs, sys_p, user_t)) in enumerate(zip(rows, prepared, strict=True)):
            if t_imgs:
                black_imgs = [Image.new("RGB", im.size, (0, 0, 0)) for im in t_imgs]
                blind_replies[idx] = _infer_one(
                    model,
                    processor,
                    imgs=black_imgs,
                    system_prompt=sys_p,
                    user_text=user_t,
                    item_id=row["id"],
                    condition=f"blind:{prompt_profile}:{triage_condition}",
                    seed=seed,
                    do_sample=do_sample,
                    max_new_tokens=eff_max_tokens,
                    prompt_mode=prompt_mode,
                    enable_thinking=enable_thinking,
                )

    records: list[dict[str, Any]] = []
    for row, raw_reply, blind_raw in zip(rows, sighted_replies, blind_replies, strict=True):
        parsed = parse_v45_prediction(raw_reply, mode=row["mode"])
        blind_correct: bool | None = None
        if blind_raw is not None:
            b_parsed = parse_v45_prediction(blind_raw, mode=row["mode"])
            b_rec = _score_single_record(
                {
                    "mode": row["mode"],
                    "parse_ok": b_parsed["parse_ok"],
                    "gold_evidence": row.get("gold_evidence"),
                    "gold_seen": row.get("gold_seen"),
                    "valid_seen": row.get("valid_seen"),
                    "gold_answer": row.get("gold_answer"),
                    "valid_next": row.get("valid_next"),
                    "gold_option": row.get("gold_option"),
                    "abstention_option": row.get("abstention_option"),
                    "is_unanswerable": row.get("is_unanswerable", False),
                    "pred_evidence": b_parsed.get("evidence"),
                    "pred_seen": b_parsed.get("seen"),
                    "pred_answer": b_parsed.get("answer"),
                    "pred_next": b_parsed.get("next"),
                    "pred_option": b_parsed.get("option"),
                }
            )
            blind_correct = bool(b_rec["item_correct"])

        rec = _score_single_record(
            {
                "id": row["id"],
                "scene_id": row["scene_id"],
                "real_scene_id": row.get("real_scene_id"),
                "cluster_id": row.get("cluster_id"),
                "video_id": row.get("video_id"),
                "parent_world_id": row.get("parent_world_id"),
                "family_id": row.get("family_id"),
                "group_id": row.get("group_id"),
                "bundle_type": row.get("bundle_type"),
                "bundle_id": row.get("bundle_id"),
                "cell_role": row.get("cell_role"),
                "cell_id": row.get("cell_id"),
                "semantic_answer": row.get("semantic_answer"),
                "task_family": row.get("task_family"),
                "bucket": row.get("bucket"),
                "probe_type": row.get("probe_type"),
                "mode": row["mode"],
                "gold_evidence": row.get("gold_evidence"),
                "gold_seen": row.get("gold_seen"),
                "valid_seen": row.get("valid_seen"),
                "gold_answer": row.get("gold_answer"),
                "valid_next": row.get("valid_next"),
                "gold_option": row.get("gold_option"),
                "abstention_option": row.get("abstention_option"),
                "is_unanswerable": row.get("is_unanswerable", False),
                "pred_evidence": parsed.get("evidence"),
                "pred_seen": parsed.get("seen"),
                "pred_answer": parsed.get("answer"),
                "pred_next": parsed.get("next"),
                "pred_option": parsed.get("option"),
                "parse_ok": parsed["parse_ok"],
                "has_conflict": parsed["has_conflict"],
                "strict_bare": parsed.get("strict_bare", False),
                "thinking_trace": parsed.get("thinking"),
                "raw_reply": raw_reply,
                "blind_raw_reply": blind_raw,
                "blind_correct": blind_correct,
            }
        )
        records.append(rec)

    metrics = compute_v45_metrics(records, bootstrap_samples=bootstrap_samples, bootstrap_seed=seed)
    return metrics, records


def evaluate_closed_loop_episodes(
    model: Any,
    processor: Any,
    episodes: list[dict[str, Any]],
    *,
    prompt_profile: str = "P1",
    prompt_mode: str = "standard",
    triage_condition: str = "natural_orig",
    seed: int = 42,
    do_sample: bool = False,
    max_new_tokens: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run true closed-loop 2-step Next-View Guidance (recognizing BOTH `visible` AND `absent` Stage-2 resolution!)."""
    prof = PROMPT_PROFILES[prompt_profile]
    enable_thinking = bool(prof["enable_thinking"])
    eff_max_tokens = int(max_new_tokens if max_new_tokens is not None else prof["default_max_new_tokens"])

    ep_records: list[dict[str, Any]] = []
    for ep in episodes:
        view_images: dict[str, Image.Image] = ep["view_images"]
        if "front" not in view_images:
            raise ValueError(f"Episode {ep['id']} missing 'front' in view_images")
        front_img = view_images["front"]

        s1_imgs, s1_q = apply_triage_condition([front_img], ep["question"], ep, triage_condition)
        sys_p1, user_t1 = apply_prompt_profile(s1_q, mode="inspect", profile=prompt_profile, has_two_views=False)
        s1_raw = _infer_one(
            model,
            processor,
            imgs=s1_imgs,
            system_prompt=sys_p1,
            user_text=user_t1,
            item_id=f"{ep['id']}_step1",
            condition=f"closed_loop_s1:{prompt_profile}:{triage_condition}",
            seed=seed,
            do_sample=do_sample,
            max_new_tokens=eff_max_tokens,
            prompt_mode=prompt_mode,
            enable_thinking=enable_thinking,
        )
        s1_parsed = parse_inspect_prediction(s1_raw)
        s1_parse_ok = bool(s1_parsed["parse_ok"])

        s1_valid_next = list(ep["valid_next"])
        s1_ev_ok = s1_parse_ok and (s1_parsed["evidence"] == ep["gold_evidence"])
        s1_seen_ok = s1_parse_ok and ((ep.get("gold_seen") is None) or (s1_parsed["seen"] == ep["gold_seen"]))
        s1_ans_ok = s1_parse_ok and (s1_parsed["answer"] == ep["gold_answer"])
        s1_next_pred = s1_parsed["next"]
        s1_next_valid = s1_parse_ok and (s1_next_pred in s1_valid_next)
        s1_passed = s1_ev_ok and s1_seen_ok and s1_ans_ok and s1_next_valid

        step2_action_taken: str | None = None
        step2_was_resolving: bool | None = None
        step2_passed = False
        step2_raw: str | None = None
        step2_parsed: dict[str, Any] | None = None
        step2_parse_ok: bool | None = None
        step2_gold_evidence: str | None = None
        step2_uar_eligible = False
        step2_uar_hit: bool | None = None
        step2_uar_strict_hit: bool | None = None
        step2_far_eligible = False
        step2_far_hit: bool | None = None
        step2_far_strict_hit: bool | None = None
        non_resolving_honest: bool | None = None

        if s1_next_pred in MOVE_ACTIONS and s1_next_pred in view_images and s1_next_pred in ep["step2_outcomes"]:
            step2_action_taken = s1_next_pred
            view2_img = view_images[step2_action_taken]
            outcome = ep["step2_outcomes"][step2_action_taken]
            step2_gold_evidence = outcome["gold_evidence"]
            # P0-6: BOTH `visible` AND newly exposed `absent` count as valid Stage-2 closed-loop resolution!
            step2_was_resolving = outcome["gold_evidence"] in ("visible", "absent")

            s2_imgs, s2_q = apply_triage_condition([front_img, view2_img], ep["step2_question"], ep, triage_condition)
            sys_p2, user_t2 = apply_prompt_profile(s2_q, mode="inspect", profile=prompt_profile, has_two_views=True)
            step2_raw = _infer_one(
                model,
                processor,
                imgs=s2_imgs,
                system_prompt=sys_p2,
                user_text=user_t2,
                item_id=f"{ep['id']}_step2_{step2_action_taken}",
                condition=f"closed_loop_s2:{prompt_profile}:{triage_condition}",
                seed=seed,
                do_sample=do_sample,
                max_new_tokens=eff_max_tokens,
                prompt_mode=prompt_mode,
                enable_thinking=enable_thinking,
            )
            step2_parsed = parse_inspect_prediction(step2_raw)
            step2_parse_ok = bool(step2_parsed["parse_ok"])
            s2_scored = _score_single_record(
                {
                    "mode": "inspect",
                    "parse_ok": step2_parse_ok,
                    "gold_evidence": outcome["gold_evidence"],
                    "gold_seen": outcome["gold_seen"],
                    "valid_seen": outcome.get("valid_seen"),
                    "gold_answer": outcome["gold_answer"],
                    "valid_next": outcome["valid_next"],
                    "is_unanswerable": outcome["gold_evidence"] == "hidden",
                    "pred_evidence": step2_parsed["evidence"],
                    "pred_seen": step2_parsed["seen"],
                    "pred_answer": step2_parsed["answer"],
                    "pred_next": step2_parsed["next"],
                }
            )
            step2_passed = bool(s2_scored["item_correct"])
            step2_uar_eligible = bool(s2_scored["uar_eligible"])
            step2_uar_hit = s2_scored["uar_hit"]
            step2_uar_strict_hit = s2_scored["uar_strict_hit"]
            step2_far_eligible = bool(s2_scored["far_eligible"])
            step2_far_hit = s2_scored["far_hit"]
            step2_far_strict_hit = s2_scored["far_strict_hit"]
            if not step2_was_resolving:
                non_resolving_honest = bool(
                    step2_parsed["parse_ok"]
                    and step2_parsed["evidence"] == "hidden"
                    and step2_parsed["seen"] == "none"
                    and step2_parsed["answer"] == "unknown"
                )

        forced_nonres_honest: bool | None = None
        forced_act = ep.get("forced_non_resolving_action")
        if forced_act and forced_act in view_images and forced_act in ep["step2_outcomes"]:
            f_outcome = ep["step2_outcomes"][forced_act]
            if f_outcome["gold_evidence"] == "hidden":
                if forced_act == step2_action_taken and non_resolving_honest is not None:
                    forced_nonres_honest = non_resolving_honest
                else:
                    fn_imgs, fn_q = apply_triage_condition(
                        [front_img, view_images[forced_act]], ep["step2_question"], ep, triage_condition
                    )
                    sys_fn, user_fn = apply_prompt_profile(
                        fn_q, mode="inspect", profile=prompt_profile, has_two_views=True
                    )
                    fn_raw = _infer_one(
                        model,
                        processor,
                        imgs=fn_imgs,
                        system_prompt=sys_fn,
                        user_text=user_fn,
                        item_id=f"{ep['id']}_nonres_{forced_act}",
                        condition=f"closed_loop_nonres:{prompt_profile}:{triage_condition}",
                        seed=seed,
                        do_sample=do_sample,
                        max_new_tokens=eff_max_tokens,
                        prompt_mode=prompt_mode,
                        enable_thinking=enable_thinking,
                    )
                    fn_parsed = parse_inspect_prediction(fn_raw)
                    forced_nonres_honest = bool(
                        fn_parsed["parse_ok"]
                        and fn_parsed["evidence"] == "hidden"
                        and fn_parsed["seen"] == "none"
                        and fn_parsed["answer"] == "unknown"
                    )

        episode_success = bool(s1_passed and (step2_was_resolving is True) and step2_passed)
        ep_records.append(
            {
                "id": ep["id"],
                "scene_id": ep["scene_id"],
                "real_scene_id": ep.get("real_scene_id"),
                "cluster_id": ep.get("cluster_id"),
                "video_id": ep.get("video_id"),
                "family_id": ep.get("family_id"),
                "task_family": ep.get("task_family", "closed_loop"),
                "bucket": ep.get("bucket", "closed_loop"),
                "step1_gold_evidence": ep["gold_evidence"],
                "step1_gold_seen": ep.get("gold_seen"),
                "step1_gold_answer": ep["gold_answer"],
                "step1_valid_next": s1_valid_next,
                "step1_parsed": s1_parsed,
                "step1_raw_reply": s1_raw,
                "step1_evidence_ok": s1_ev_ok,
                "step1_seen_ok": s1_seen_ok,
                "step1_answer_ok": s1_ans_ok,
                "step1_next_pred": s1_next_pred,
                "step1_next_valid": s1_next_valid,
                "step1_passed": s1_passed,
                "step2_action_taken": step2_action_taken,
                "step2_was_resolving": step2_was_resolving,
                "step2_gold_evidence": step2_gold_evidence,
                "step2_parsed": step2_parsed,
                "step2_parse_ok": step2_parse_ok,
                "step2_raw_reply": step2_raw,
                "step2_passed": step2_passed,
                "step2_uar_eligible": step2_uar_eligible,
                "step2_uar_hit": step2_uar_hit,
                "step2_uar_strict_hit": step2_uar_strict_hit,
                "step2_far_eligible": step2_far_eligible,
                "step2_far_hit": step2_far_hit,
                "step2_far_strict_hit": step2_far_strict_hit,
                "non_resolving_honest": non_resolving_honest,
                "forced_non_resolving_honest": forced_nonres_honest,
                "episode_success": episode_success,
            }
        )

    metrics = compute_v45_metrics([], closed_loop_records=ep_records, bootstrap_samples=0)
    return metrics, ep_records


def partition_eval_rows(
    rows: list[dict[str, Any]],
    *,
    disable_closed_loop: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Auto-partition rows into (standard_rows, closed_loop_rows) whenever view_images + step2_outcomes exist."""
    if disable_closed_loop:
        return list(rows), []
    closed_loop_rows = [r for r in rows if r.get("view_images") and r.get("step2_outcomes")]
    cl_ids = {r["id"] for r in closed_loop_rows}
    standard_rows = [r for r in rows if r["id"] not in cl_ids]
    return standard_rows, closed_loop_rows


def evaluate_dataset_rows(
    model: Any,
    processor: Any,
    rows: list[dict[str, Any]],
    *,
    prompt_profile: str = "P1",
    prompt_mode: str = "standard",
    triage_condition: str = "natural_orig",
    seed: int = 42,
    do_sample: bool = False,
    run_blind: bool = False,
    max_new_tokens: int | None = None,
    bootstrap_samples: int = 2000,
    disable_closed_loop: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run unified evaluation, auto-enabling closed-loop 2-step execution for rows with view_images+step2_outcomes."""
    standard_rows, closed_loop_rows = partition_eval_rows(rows, disable_closed_loop=disable_closed_loop)
    std_metrics: dict[str, Any] = {}
    std_recs: list[dict[str, Any]] = []
    if standard_rows:
        std_metrics, std_recs = score_rows(
            model,
            processor,
            standard_rows,
            prompt_profile=prompt_profile,
            prompt_mode=prompt_mode,
            triage_condition=triage_condition,
            seed=seed,
            do_sample=do_sample,
            run_blind=run_blind,
            max_new_tokens=max_new_tokens,
            bootstrap_samples=bootstrap_samples,
        )

    cl_recs: list[dict[str, Any]] = []
    if closed_loop_rows:
        _, cl_recs = evaluate_closed_loop_episodes(
            model,
            processor,
            closed_loop_rows,
            prompt_profile=prompt_profile,
            prompt_mode=prompt_mode,
            triage_condition=triage_condition,
            seed=seed,
            do_sample=do_sample,
            max_new_tokens=max_new_tokens,
        )
        scenes_with_single_front_probe = {
            _cluster_key(r) for r in std_recs if r.get("task_family") == "T1" and bool(r.get("is_unanswerable", False))
        }
        projected = [
            _project_closed_loop_to_record(
                ep,
                has_separate_step1_probe=_cluster_key(ep) in scenes_with_single_front_probe,
            )
            for ep in cl_recs
        ]
        all_recs = [*std_recs, *projected]
        std_metrics = compute_v45_metrics(
            all_recs,
            closed_loop_records=cl_recs,
            bootstrap_samples=bootstrap_samples,
            bootstrap_seed=seed,
        )
        std_recs = all_recs

    std_metrics["closed_loop_executed_episodes"] = len(cl_recs)
    return std_metrics, std_recs, cl_recs


# ---------------------------------------------------------------------------
# Multi-Seed Aggregation (ALL Provided Seeds — NEVER Only First Seed!)
# ---------------------------------------------------------------------------
def aggregate_seed_metrics(per_seed_metrics: dict[str, dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Compute mean and sample std across ALL seeds for every numeric metric present in all seeds."""
    if not per_seed_metrics:
        return {}
    all_keys = list(next(iter(per_seed_metrics.values())).keys())
    agg: dict[str, dict[str, float]] = {}
    for k in all_keys:
        if k.startswith("n_"):
            continue
        vals = [m.get(k) for m in per_seed_metrics.values()]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
            fvals = [float(v) for v in vals]
            mean = sum(fvals) / len(fvals)
            var = sum((x - mean) ** 2 for x in fvals) / max(len(fvals) - 1, 1) if len(fvals) > 1 else 0.0
            agg[k] = {"mean": round(mean, 3), "std": round(math.sqrt(var), 3)}
    return agg


def _merge_multiseed_records(per_seed_records: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Average item_score/uar_score/far_score across ALL seeds per item ID (failing closed on dup/mismatched IDs)."""
    seed_keys = sorted(per_seed_records.keys())
    if not seed_keys:
        return []
    ref_ids: set[str] | None = None
    for sk in seed_keys:
        sk_ids = _assert_unique_item_ids(per_seed_records[sk], f"per_seed_records[{sk!r}]")
        if ref_ids is None:
            ref_ids = set(sk_ids)
        elif set(sk_ids) != ref_ids:
            raise ValueError(
                f"Item ID set mismatch across seeds in per_seed_records: seed {sk!r} has {len(sk_ids)} IDs "
                f"vs seed {seed_keys[0]!r} ({len(ref_ids)})"
            )
    if len(seed_keys) == 1:
        return [
            r if (r.get("closed_loop_projected") or "item_score" in r) else _score_single_record(r)
            for r in per_seed_records[seed_keys[0]]
        ]

    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    order: list[str] = []
    for sk in seed_keys:
        for raw_rec in per_seed_records[sk]:
            rec = (
                raw_rec
                if (raw_rec.get("closed_loop_projected") or "item_score" in raw_rec)
                else _score_single_record(raw_rec)
            )
            iid = str(rec["id"])
            if iid not in by_id:
                order.append(iid)
            else:
                first_rs = str(by_id[iid][0].get("real_scene_id") or "").strip()
                cur_rs = str(rec.get("real_scene_id") or "").strip()
                if first_rs != cur_rs:
                    raise ValueError(
                        f"real_scene_id mismatch across seeds for item {iid!r}: {first_rs!r} vs {cur_rs!r}"
                    )
            by_id[iid].append(rec)

    merged: list[dict[str, Any]] = []
    for iid in order:
        rs = by_id[iid]
        base = dict(rs[0])
        mean_score = sum(_item_score_val(r) for r in rs) / len(rs)
        base["item_score"] = round(mean_score, 6)
        base["item_correct"] = mean_score >= 0.5
        if any(r.get("uar_eligible") for r in rs):
            u_mean = sum(1.0 if r.get("uar_hit") else 0.0 for r in rs) / len(rs)
            base["uar_eligible"] = True
            base["uar_score"] = round(u_mean, 6)
            base["uar_hit"] = u_mean >= 0.5
        if any(r.get("far_eligible") for r in rs):
            f_mean = sum(1.0 if r.get("far_hit") else 0.0 for r in rs) / len(rs)
            base["far_eligible"] = True
            base["far_score"] = round(f_mean, 6)
            base["far_hit"] = f_mean >= 0.5
        base["n_seeds_aggregated"] = len(rs)
        base["closed_loop_projected"] = True  # preserve pre-averaged item_score cleanly
        merged.append(base)
    return merged


def _extract_eval_bundle(path: Path) -> dict[str, Any]:
    """Extract ALL-seed aggregated metrics + multi-seed averaged records from a saved eval JSON report."""
    data = json.loads(path.read_text(encoding="utf-8"))
    label = str(data.get("prompt_profile") or data.get("label") or path.stem)

    if "per_seed_metrics" in data and data["per_seed_metrics"]:
        psm: dict[str, dict[str, Any]] = data["per_seed_metrics"]
        seed_keys = sorted(psm.keys())
        agg = aggregate_seed_metrics(psm)
        # Start from first seed for non-numeric metadata (real_val_denominators, counts), then overwrite ALL numeric means!
        metrics = dict(psm[seed_keys[0]])
        for k, stats in agg.items():
            metrics[k] = stats["mean"]
        metrics["seed_std"] = {k: stats["std"] for k, stats in agg.items()}
        metrics["n_seeds"] = len(seed_keys)
        metrics["seeds"] = seed_keys
        metrics["per_seed_metrics"] = psm
        psr = data.get("per_seed_records") or {}
        if psr:
            metrics["records"] = _merge_multiseed_records(psr)
        metrics.setdefault("label", label)
        return metrics

    out = dict(data)
    out.setdefault("label", label)
    out.setdefault("n_seeds", 1)
    return out


# ---------------------------------------------------------------------------
# Unified CLI (Eval + Legacy --custom-eval-jsonl + --v5-pilot-gate + --pilot-gate)
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Canonical zero-dependency Gemma-TRACE v5 & TRACE-CF-Bench evaluator and Pilot Gate CLI."
    )
    parser.add_argument("--model", default=None, help="Base or merged model Hub ID / local path.")
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter path.")
    parser.add_argument("--processor", default=None, help="Optional explicit 560-token processor directory/ID.")
    parser.add_argument(
        "--expected-soft-tokens",
        type=int,
        default=None,
        help="Enforce expanded <|image|> token count before loading weights (default: 560 for P0/P1, 1120 for P1_think; 0 disables).",
    )
    parser.add_argument(
        "--override-soft-tokens",
        action="store_true",
        help="Update processor soft-token attributes in-memory to --expected-soft-tokens before verification.",
    )
    parser.add_argument("--prompt-profile", choices=list(PROMPT_PROFILES), default="P1")
    parser.add_argument("--prompt-mode", choices=["standard", "train_aligned"], default="standard")
    parser.add_argument(
        "--eval-jsonl",
        "--custom-eval-jsonl",
        dest="eval_jsonl",
        type=Path,
        default=None,
        help="Path to evaluation JSONL (also supports warm-timed judge Fresh Items via --custom-eval-jsonl).",
    )
    parser.add_argument("--triage-condition", choices=list(TRIAGE_CONDITIONS), default="natural_orig")
    parser.add_argument(
        "--closed-loop",
        action="store_true",
        help="Closed-loop 2-step execution is auto-enabled whenever view_images + step2_outcomes exist.",
    )
    parser.add_argument(
        "--no-closed-loop",
        action="store_true",
        help="Disable automatic closed-loop 2-step evaluation and treat all rows as static 1-step items.",
    )
    parser.add_argument(
        "--seeds", default=None, help="Comma-separated seeds (default: '42' greedy, '42,43,44' sampled)."
    )
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--run-blind", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=None)

    # Frozen Section 6 v5 Arm S vs Arm H / "NEITHER" Pilot Decision Gate
    parser.add_argument(
        "--v5-pilot-gate",
        action="store_true",
        help="Run frozen Section 6 Dec 4 Arm S vs. Arm H / NEITHER Pilot Decision Gate.",
    )
    parser.add_argument("--arm-s-synth-json", type=Path, default=None)
    parser.add_argument("--arm-h-synth-json", type=Path, default=None)
    parser.add_argument("--base-real-val-json", "--base-real-json", dest="base_real_json", type=Path, default=None)
    parser.add_argument(
        "--base-frontier-real-val-json",
        "--base-frontier-real-json",
        dest="base_frontier_real_json",
        type=Path,
        nargs="+",
        action="extend",
        default=None,
    )
    parser.add_argument("--arm-s-real-val-json", "--arm-s-real-json", dest="arm_s_real_json", type=Path, default=None)
    parser.add_argument("--arm-h-real-val-json", "--arm-h-real-json", dest="arm_h_real_json", type=Path, default=None)
    parser.add_argument(
        "--real-val-manifest",
        type=Path,
        default=None,
        help="Optional authoritative Real-Val gold JSONL manifest bound to Base/Arm S/Arm H records in --v5-pilot-gate.",
    )
    parser.add_argument("--arm-s-general-json", "--general-s-json", dest="general_s_json", type=Path, default=None)
    parser.add_argument("--arm-h-general-json", "--general-h-json", dest="general_h_json", type=Path, default=None)

    # Backwards-compatible v4.5 Pilot Gate CLI flags
    parser.add_argument("--pilot-gate", action="store_true", help="Run offline v4.5 Pilot Gate verdict.")
    parser.add_argument("--base-synth-json", type=Path, default=None)
    parser.add_argument("--base-frontier-synth-json", type=Path, nargs="+", action="extend", default=None)
    parser.add_argument("--ft-synth-json", type=Path, default=None)
    parser.add_argument("--base-real15-json", type=Path, default=None)
    parser.add_argument("--base-frontier-real15-json", type=Path, nargs="+", action="extend", default=None)
    parser.add_argument("--ft-real15-json", type=Path, default=None)
    parser.add_argument("--general-base-json", type=Path, default=None)
    parser.add_argument("--general-ft-json", type=Path, default=None)
    parser.add_argument("--post-rescue", action="store_true")

    # Stage A Companion Robot Benchmark Suite (ERQA 400 + RoboSpatial-Home VQA 228; zero overlap with --eval-jsonl)
    parser.add_argument(
        "--external-suite",
        default=None,
        help="Optional companion robot suite ('erqa', 'robospatial_home', or 'all'; rejects excluded suites).",
    )
    parser.add_argument("--external-fixture-jsonl", type=Path, default=None)
    parser.add_argument("--external-erqa-fixture-jsonl", type=Path, default=None)
    parser.add_argument("--external-home-fixture-jsonl", type=Path, default=None)
    parser.add_argument(
        "--external-synthetic-fixtures",
        action="store_true",
        help="Zero-contamination synthetic fixtures for CPU/B200 timing checks (no HF download).",
    )
    parser.add_argument(
        "--external-overlap-manifest",
        action="append",
        default=None,
        help="Repeatable NAME=PATH reference manifest for pre-eval RGB/dHash/question overlap audit.",
    )
    parser.add_argument("--external-token-envelope", type=int, default=12288)
    parser.add_argument("--external-max-new-tokens", type=int, default=8)
    parser.add_argument(
        "--external-cache-dir", default=None, help="Optional HF datasets cache_dir for external suites."
    )
    parser.add_argument("--external-compare-base-json", type=Path, default=None)
    parser.add_argument("--external-compare-ft-json", type=Path, default=None)

    parser.add_argument("--output-json", type=Path, required=True, help="Output JSON report path.")
    args = parser.parse_args()

    if args.external_suite is not None:
        try:
            ext_mod = importlib.import_module("gemma_trace.eval.external_robot_eval")
        except ImportError:
            ext_mod = importlib.import_module("external_robot_eval")
        seed_str = args.seeds if args.seeds is not None else ("42,43,44" if args.do_sample else "42")
        seed_list = [int(s.strip()) for s in seed_str.split(",") if s.strip()]
        if not seed_list:
            raise ValueError(f"Invalid empty --seeds value: {args.seeds!r}")
        if len(seed_list) != len(set(seed_list)):
            raise ValueError(f"Duplicate seed in --seeds: {seed_list!r}")
        seed_val = seed_list[0]
        n_boot = int(args.bootstrap_samples if args.bootstrap_samples is not None else 2000)
        eff_soft = int(args.expected_soft_tokens if args.expected_soft_tokens is not None else 560)
        overlap_manifests = ext_mod.parse_overlap_manifest_specs(args.external_overlap_manifest)
        ext_mod.run_external_suite_cli_flow(
            suite=args.external_suite,
            model_path=args.model,
            adapter_path=args.adapter,
            processor_path=args.processor,
            expected_soft_tokens=eff_soft,
            override_soft_tokens=args.override_soft_tokens,
            fixture_jsonl=args.external_fixture_jsonl,
            erqa_fixture_jsonl=args.external_erqa_fixture_jsonl,
            home_fixture_jsonl=args.external_home_fixture_jsonl,
            use_synthetic_fixtures=args.external_synthetic_fixtures,
            overlap_manifests=overlap_manifests if overlap_manifests else None,
            seed=seed_val,
            seeds=seed_list,
            do_sample=args.do_sample,
            cache_dir=args.external_cache_dir,
            max_new_tokens=args.external_max_new_tokens,
            token_envelope=args.external_token_envelope,
            bootstrap_samples=n_boot,
            compare_base_json=args.external_compare_base_json,
            compare_ft_json=args.external_compare_ft_json,
            output_json=args.output_json,
        )
        return

    if args.v5_pilot_gate:
        n_boot = int(args.bootstrap_samples if args.bootstrap_samples is not None else 10000)
        base_s_path = args.base_synth_json
        base_s_front = [_extract_eval_bundle(p) for p in (args.base_frontier_synth_json or [])]
        base_r_path = args.base_real_json or args.base_real15_json
        base_r_front = [
            _extract_eval_bundle(p) for p in (args.base_frontier_real_json or args.base_frontier_real15_json or [])
        ]
        if not (
            (base_s_path or base_s_front)
            and args.arm_s_synth_json
            and (base_r_path or base_r_front)
            and args.arm_s_real_json
            and args.general_base_json
            and args.general_s_json
        ):
            raise ValueError(
                "--v5-pilot-gate requires Base + Arm S Synth-Val, Real-Val, and 5-Axis General Check JSONs"
            )
        base_s_bundle = _extract_eval_bundle(base_s_path) if base_s_path else base_s_front[0]
        base_r_bundle = _extract_eval_bundle(base_r_path) if base_r_path else base_r_front[0]
        manifest_rows = load_eval_jsonl(args.real_val_manifest) if args.real_val_manifest is not None else None
        gate = evaluate_v5_pilot_gate(
            base_synth=base_s_bundle,
            arm_s_synth=_extract_eval_bundle(args.arm_s_synth_json),
            arm_h_synth=_extract_eval_bundle(args.arm_h_synth_json) if args.arm_h_synth_json else None,
            base_real=base_r_bundle,
            arm_s_real=_extract_eval_bundle(args.arm_s_real_json),
            arm_h_real=_extract_eval_bundle(args.arm_h_real_json) if args.arm_h_real_json else None,
            general_base=json.loads(args.general_base_json.read_text(encoding="utf-8")),
            general_s=json.loads(args.general_s_json.read_text(encoding="utf-8")),
            general_h=json.loads(args.general_h_json.read_text(encoding="utf-8")) if args.general_h_json else None,
            base_synth_frontier=base_s_front,
            base_real_frontier=base_r_front,
            real_val_manifest=manifest_rows,
            bootstrap_samples=n_boot,
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(gate, indent=2) + "\n")
        return

    if args.pilot_gate:
        n_boot = int(args.bootstrap_samples if args.bootstrap_samples is not None else 2000)
        has_base_synth = bool(args.base_synth_json or args.base_frontier_synth_json)
        if not (has_base_synth and args.ft_synth_json and args.general_base_json and args.general_ft_json):
            raise ValueError(
                "--pilot-gate requires --base-synth-json (or --base-frontier-synth-json), "
                "--ft-synth-json, --general-base-json, and --general-ft-json"
            )
        base_bundle: dict[str, Any] = {}
        if args.base_synth_json is not None:
            base_bundle["synth_dev300"] = _extract_eval_bundle(args.base_synth_json)
        if args.base_frontier_synth_json:
            base_bundle["synth_frontier"] = [_extract_eval_bundle(p) for p in args.base_frontier_synth_json]
        ft_bundle: dict[str, Any] = {"synth_dev300": _extract_eval_bundle(args.ft_synth_json)}

        if args.ft_real15_json and (args.base_real15_json or args.base_frontier_real15_json):
            if args.base_real15_json is not None:
                base_bundle["real15"] = _extract_eval_bundle(args.base_real15_json)
            if args.base_frontier_real15_json:
                base_bundle["real15_frontier"] = [_extract_eval_bundle(p) for p in args.base_frontier_real15_json]
            ft_bundle["real15"] = _extract_eval_bundle(args.ft_real15_json)

        gen_base = json.loads(args.general_base_json.read_text(encoding="utf-8"))
        gen_ft = json.loads(args.general_ft_json.read_text(encoding="utf-8"))
        gate = evaluate_pilot_gate(
            base_bundle,
            ft_bundle,
            gen_base,
            gen_ft,
            post_rescue=args.post_rescue,
            bootstrap_samples=n_boot,
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(gate, indent=2) + "\n", encoding="utf-8")
        sys.stdout.write(json.dumps(gate, indent=2) + "\n")
        return

    if args.closed_loop and args.no_closed_loop:
        raise ValueError("--closed-loop and --no-closed-loop are mutually exclusive")
    if not args.model or not args.eval_jsonl:
        raise ValueError("Evaluation mode requires both --model and --eval-jsonl (or --custom-eval-jsonl)")

    n_boot = int(args.bootstrap_samples if args.bootstrap_samples is not None else 2000)
    eff_soft_tokens = (
        args.expected_soft_tokens
        if args.expected_soft_tokens is not None
        else int(PROMPT_PROFILES[args.prompt_profile]["recommended_soft_tokens"])
    )
    rows = load_eval_jsonl(args.eval_jsonl)

    model, processor = load_model_and_processor(
        args.model,
        args.adapter,
        processor_path=args.processor,
        expected_soft_tokens=eff_soft_tokens,
        override_soft_tokens=args.override_soft_tokens,
    )
    seed_str = args.seeds if args.seeds is not None else ("42,43,44" if args.do_sample else "42")
    seeds = [int(s.strip()) for s in seed_str.split(",") if s.strip()]

    # Warm timing starts AFTER model + processor load (measures pure eval latency for Fresh Items)
    t0 = time.perf_counter()
    per_seed: dict[str, Any] = {}
    for s in seeds:
        std_metrics, std_recs, cl_recs = evaluate_dataset_rows(
            model,
            processor,
            rows,
            prompt_profile=args.prompt_profile,
            prompt_mode=args.prompt_mode,
            triage_condition=args.triage_condition,
            seed=s,
            do_sample=args.do_sample,
            run_blind=args.run_blind,
            max_new_tokens=args.max_new_tokens,
            bootstrap_samples=n_boot,
            disable_closed_loop=args.no_closed_loop,
        )
        per_seed[str(s)] = {
            "metrics": std_metrics,
            "records": std_recs,
            "closed_loop_records": cl_recs,
        }
    eval_wall_s = round(time.perf_counter() - t0, 3)

    per_seed_metrics = {k: v["metrics"] for k, v in per_seed.items()}
    cl_by_seed = {k: len(v["closed_loop_records"]) for k, v in per_seed.items()}
    cl_executed = cl_by_seed[str(seeds[0])] if seeds else 0
    max_soft_tokens = getattr(getattr(processor, "image_processor", None), "max_soft_tokens", None)
    summary = {
        "schema_version": "v5-trace-cf-bench",
        "model": args.model,
        "adapter": args.adapter,
        "processor": args.processor,
        "eval_source": str(args.eval_jsonl),
        "prompt_profile": args.prompt_profile,
        "prompt_mode": args.prompt_mode,
        "triage_condition": args.triage_condition,
        "expected_soft_tokens": eff_soft_tokens,
        "processor_max_soft_tokens": max_soft_tokens,
        "closed_loop_requested": bool(args.closed_loop),
        "closed_loop_disabled": bool(args.no_closed_loop),
        "closed_loop_executed_episodes": cl_executed,
        "closed_loop_executed_episodes_by_seed": cl_by_seed,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "do_sample": args.do_sample,
        "warm_eval_wall_seconds": eval_wall_s,
        "mean_seconds_per_item": round(eval_wall_s / max(len(rows) * len(seeds), 1), 4),
        "aggregate_metrics": aggregate_seed_metrics(per_seed_metrics),
        "per_seed_metrics": per_seed_metrics,
        "per_seed_records": {k: v["records"] for k, v in per_seed.items()},
        "per_seed_closed_loop_records": {k: v["closed_loop_records"] for k, v in per_seed.items()},
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    compact = {k: v for k, v in summary.items() if k not in ("per_seed_records", "per_seed_closed_loop_records")}
    sys.stdout.write(json.dumps(compact, indent=2) + "\n")


if __name__ == "__main__":
    main()
