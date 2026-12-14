#!/usr/bin/env python3
"""Stratified, `scene_id`-Grouped Nuisance & Question-Only Shortcut Auditor for Gemma-TRACE v5.

Checks whether a pure-nuisance + question-only classifier (both an L2-regularized linear
model AND a bagged CART Gini decision-tree ensemble, pure NumPy with zero sklearn dependency)
can predict either `semantic_answer` or `abstention` above a permutation baseline within each
`(task, intent, format, num_images)` stratum using strictly `scene_id`-grouped K-fold CV.

Gate contract:
  For every evaluable `(stratum, target, model_kind)` cell, the conservative 95% scene-clustered
  bootstrap upper bound (`ub95_pp`, 97.5th percentile of paired excess accuracy over the matched
  within-stratum permutation baseline) MUST satisfy `ub95_pp <= +5.0 pp`.

Strict anti-leakage hygiene inside CV:
  - Numeric standardizers, categorical vocabularies, TF-IDF unigram/bigram vocabularies/IDFs,
    and tree quantile bins are ALL fit strictly inside each training fold.
  - Answer, evidence, observability/visibility stats, and counterfactual intervention keys are
    explicitly excluded from feature extraction.
  - Zero `scene_id` (group) overlap across train/validation folds is asserted on every fold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from PIL import Image, ImageOps
except ImportError:  # pragma: no cover - PIL is optional unless --include-image-stats is used
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]

SCHEMA_VERSION = "1.1"
DEFAULT_MAX_UB95_PP = 5.0
DEFAULT_N_FOLDS = 5
DEFAULT_N_PERMUTATIONS = 60
DEFAULT_N_BOOT = 400
DEFAULT_N_TREES = 13
DEFAULT_TREE_MAX_DEPTH = 4
DEFAULT_TREE_MIN_LEAF = 3
DEFAULT_MIN_SAMPLES = 20
DEFAULT_MIN_GROUPS = 5
DEFAULT_SEED = 42
DEFAULT_CROSSTAB_ALPHA = 0.01
DEFAULT_CROSSTAB_MAX_V = 0.30
DEFAULT_CROSSTAB_MAX_R = 0.30
CROSSTAB_CATEGORICAL_FACTORS: tuple[str, ...] = (
    "template_id",
    "prompt_profile",
    "mode",
    "obj_a_eq_left_in_f2",
)
_OBJ_A_LEFT_KEYS: tuple[str, ...] = (
    "obj_a_eq_left_in_f2",
    "obj_a_is_left_in_f2",
    "obj_a_left_in_f2",
    "mention_order_left_first",
    "obj_a_matches_left_in_f2",
)
_LUMA_KEYS: tuple[str, ...] = (
    "mean_luma",
    "img_luma_mean",
    "visible_mean_luma_u8",
)

_TOKEN_RE = re.compile(r"[a-z0-9']+")
_INSPECT_ANSWER_LINE_RE = re.compile(r"(?im)^\s*Answer\s*:\s*([A-Za-z0-9_ -]+?)\s*$")
_INSPECT_NEXT_LINE_RE = re.compile(r"(?im)^\s*Next\s*:\s*([A-Za-z0-9_ -]+?)\s*$")
_MCQ_OPTION_RE = re.compile(r"(?m)^\s*\(([A-E])\)\s*(.+?)\s*$")
_TRACE_BOILERPLATE_RE = re.compile(
    r"(?is)\n?\s*\[TRACE Inspect\][\s\S]*$"
    r"|\n?\s*TRACE Inspect\s*:[\s\S]*$"
    r"|\n?\s*Reply with ONLY[\s\S]*$"
)
_ABSTAIN_ANSWERS: frozenset[str] = frozenset(
    {
        "unknown",
        "cannot tell",
        "can't tell",
        "cant tell",
        "cannot determine",
        "cannot be determined",
        "unable to tell",
        "cannot confirm",
        "cannot see",
        "can't see",
        "not visible",
        "not shown",
        "not observable",
        "hidden",
        "unanswerable",
        "abstain",
    }
)

# Strictly disallowed keys so labels / ground-truth visibility never contaminate nuisance features.
FORBIDDEN_FEATURE_KEYS: frozenset[str] = frozenset(
    {
        "answer",
        "gold_answer",
        "gold_canonical",
        "gold_aliases",
        "acceptable_answers",
        "forbidden_contradictions",
        "expected_type",
        "semantic_answer",
        "inspect_answer",
        "gold_option",
        "gold_evidence",
        "gold_seen",
        "gold_next",
        "evidence",
        "seen",
        "next_action",
        "valid_seen",
        "valid_next",
        "is_unanswerable",
        "label",
        "sub_bucket",
        "probe_type",
        "cell_role",
        "flip_side",
        "pair_role",
        "pair_partner_id",
        "obj_a_eq_left_in_f2",
        "obj_a_is_left_in_f2",
        "obj_a_left_in_f2",
        "mention_order_left_first",
        "obj_a_matches_left_in_f2",
        "intervention",
        "observability_tier",
        "observability_stats",
        "visibility_stats",
        "occluder_id",
        "is_opaque_enclosure",
    }
)


@dataclass(frozen=True)
class PreparedRecord:
    """Normalized record stripped of answer fields for nuisance + question-text feature building."""

    record_id: str
    stratum: tuple[str, str, str, int]
    group_id: str
    pair_id: str | None
    semantic_answer: str | None
    abstention: int | None
    next_action: str | None
    numeric: dict[str, float]
    categorical: dict[str, str]
    multi_categorical: tuple[str, ...]
    question_text: str
    crosstab_factors: dict[str, str]
    crosstab_mean_luma: float | None


@dataclass(frozen=True)
class FoldDesign:
    """Fold-scoped feature matrices fit strictly on training rows (zero val leakage)."""

    val_indices: np.ndarray
    x_train: np.ndarray
    x_val: np.ndarray
    x_train_bins: np.ndarray
    x_val_bins: np.ndarray
    feature_names: tuple[str, ...]
    nuisance_dim: int


def _safe_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return None


def _extract_num_images(rec: dict[str, Any]) -> int:
    images = rec.get("images")
    if isinstance(images, list):
        return len(images)
    explicit = rec.get("num_images")
    if isinstance(explicit, int) and not isinstance(explicit, bool) and explicit >= 0:
        return explicit
    messages = rec.get("messages")
    if isinstance(messages, list):
        img_count = 0
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, list):
                img_count += sum(
                    1
                    for part in content
                    if isinstance(part, dict) and (part.get("type") == "image" or "image" in part)
                )
        return img_count
    return 0


def _extract_raw_question(rec: dict[str, Any]) -> str:
    q = rec.get("question")
    if isinstance(q, str) and q.strip():
        return q
    prompt = rec.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    messages = rec.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _strip_trace_boilerplate(text: str) -> str:
    return _TRACE_BOILERPLATE_RE.sub("", text).strip()


def _is_freeform_panel_record(rec: dict[str, Any]) -> bool:
    return any(
        rec.get(k) is not None and str(rec.get(k)).strip() != ""
        for k in ("gold_canonical", "flip_kind", "expected_type")
    )


def _normalize_task(rec: dict[str, Any]) -> str:
    raw = rec.get("task_family") or rec.get("task")
    if raw is not None and str(raw).strip():
        text = str(raw).strip()
        if re.fullmatch(r"[tT]\d+", text):
            return text.upper()
        return text.lower()
    if _is_freeform_panel_record(rec):
        return "freeform"
    return "unknown"


def _normalize_format(rec: dict[str, Any]) -> str:
    raw = rec.get("format") or rec.get("output_mode") or rec.get("mode")
    if raw is not None and str(raw).strip():
        fmt = str(raw).strip().lower()
    elif _is_freeform_panel_record(rec):
        fmt = "freeform_nl"
    else:
        fmt = "unknown"
    if fmt == "mcq" and rec.get("include_abstention_option") is True:
        return "mcq_abstention"
    if fmt == "mcq" and rec.get("include_abstention_option") is False:
        return "mcq_bare"
    return fmt


_NON_LEAKING_T2_QUESTION_INTENTS: dict[str, str] = {
    "photo1_anchor_swap_flip": "twoview_anchor_swap_lr",
    "cross_view_side_consistency": "twoview_side_consistency",
    "single_obj_horizontal_consistency": "twoview_side_consistency",
    "multi_obj_reconcile": "twoview_reconcile_lr",
    "single_obj_view2_side": "twoview_reconcile_lr",
}


def _infer_answer_domain_intent(rec: dict[str, Any]) -> str:
    """Infer question answer-domain from test-time-observable options/question text (never labels)."""
    opts = rec.get("options")
    opt_tokens: set[str] = set()
    if isinstance(opts, dict):
        opt_tokens = {str(v).strip().lower() for v in opts.values() if v is not None}
    elif isinstance(opts, list):
        opt_tokens = {str(v).strip().lower() for v in opts if v is not None}
    if {"same", "flipped"} & opt_tokens or any("same side" in t or "switch" in t for t in opt_tokens):
        return "side_consistency"
    if {"left", "right"}.issubset(opt_tokens):
        return "left_right"
    q_low = _strip_trace_boilerplate(_extract_raw_question(rec)).lower()
    if "same or flipped" in q_low or "same side or" in q_low or "flipped" in q_low or "switch sides" in q_low:
        return "side_consistency"
    if "left or right" in q_low or "left or to the right" in q_low:
        return "left_right"
    return ""


def _normalize_intent(rec: dict[str, Any], task: str) -> str:
    """Derive test-time-observable intent strictly without using answer/visibility fields."""
    explicit = rec.get("question_intent") or rec.get("intent")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip().lower()
    ref_frame = str(rec.get("reference_frame") or "").strip().lower()
    is_directed = bool(rec.get("is_directed_anchor"))
    inc_abs = rec.get("include_abstention_option")
    suffix = ""
    if inc_abs is True:
        suffix = "_abstain"
    elif inc_abs is False:
        suffix = "_fc"
    flip_kind = rec.get("flip_kind")
    if isinstance(flip_kind, str) and flip_kind.strip():
        return f"{flip_kind.strip().lower()}{suffix}"
    if task == "T1":
        return f"presence{suffix}"
    if task == "T2":
        sub = str(rec.get("sub_bucket") or "").strip().lower()
        if sub in _NON_LEAKING_T2_QUESTION_INTENTS:
            return f"{_NON_LEAKING_T2_QUESTION_INTENTS[sub]}{suffix}"
        dom = _infer_answer_domain_intent(rec)
        if dom:
            return f"twoview_{dom}{suffix}"
        return f"twoview{suffix}"
    if task == "T3":
        base = f"frame_{ref_frame}" if ref_frame else "spatial"
        if is_directed:
            base = f"{base}_directed"
        return f"{base}{suffix}"
    return f"frame_{ref_frame}{suffix}" if ref_frame else f"general{suffix}"


def _extract_group_id(rec: dict[str, Any], idx: int, group_key: str) -> str:
    if group_key == "family_id":
        order = ("family_id", "parent_world_id", "group_id", "scene_id", "real_scene_id", "id")
    elif group_key == "real_scene_id":
        order = ("real_scene_id", "scene_id", "parent_world_id", "family_id", "group_id", "id")
    else:
        order = ("scene_id", "real_scene_id", "parent_world_id", "family_id", "group_id", "id")
    for k in order:
        val = rec.get(k)
        if val is not None and str(val).strip():
            return str(val).strip()
    return f"row_{idx}"


def _extract_pair_id(rec: dict[str, Any]) -> str | None:
    for key in ("flip_pair_id", "pair_group_id", "pair_id"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return None


def _extract_semantic_answer(rec: dict[str, Any]) -> str | None:
    for key in ("semantic_answer", "gold_answer", "gold_canonical", "inspect_answer", "label", "gold_option"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            return str(val).strip().lower()
    raw_ans = rec.get("answer")
    if isinstance(raw_ans, str) and raw_ans.strip():
        match = _INSPECT_ANSWER_LINE_RE.search(raw_ans)
        if match:
            return match.group(1).strip().lower()
        return raw_ans.strip().lower()
    return None


def _extract_abstention(rec: dict[str, Any], semantic_answer: str | None) -> int | None:
    is_unans = rec.get("is_unanswerable")
    if isinstance(is_unans, bool):
        return 1 if is_unans else 0
    evidence = rec.get("evidence") or rec.get("gold_evidence")
    if isinstance(evidence, str) and evidence.strip():
        ev = evidence.strip().lower()
        if ev == "hidden":
            return 1
        if ev in {"visible", "absent"}:
            return 0
    gold_opt = rec.get("gold_option")
    abs_opt = rec.get("abstention_option")
    if gold_opt is not None and abs_opt is not None and str(abs_opt).strip():
        return 1 if str(gold_opt).strip().upper() == str(abs_opt).strip().upper() else 0
    exp_type = rec.get("expected_type")
    if isinstance(exp_type, str) and exp_type.strip():
        et = exp_type.strip().lower()
        if et == "hidden_abstain":
            return 1
        if et in {"visible_fact", "spatial_relation"}:
            return 0
    if semantic_answer is not None:
        return 1 if semantic_answer in _ABSTAIN_ANSWERS else 0
    return None


def _extract_next_action(rec: dict[str, Any]) -> str | None:
    """Extract canonical next-view action label (`gold_next` / `next_action` / `Next:` line)."""
    for key in ("gold_next", "next_action"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            return str(val).strip().lower()
    raw_ans = rec.get("answer")
    if isinstance(raw_ans, str) and raw_ans.strip():
        match = _INSPECT_NEXT_LINE_RE.search(raw_ans)
        if match:
            return match.group(1).strip().lower()
    return None


def _extract_obj_a_eq_left_in_f2(
    rec: dict[str, Any],
    cert: dict[str, Any],
    cert_extra: dict[str, Any],
    custom_nuis: dict[str, Any],
) -> str | None:
    containers = (rec, cert, cert_extra, custom_nuis)
    for box in containers:
        for key in _OBJ_A_LEFT_KEYS:
            if key not in box or box[key] is None:
                continue
            val = box[key]
            if isinstance(val, bool):
                return "true" if val else "false"
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val in (0, 1):
                return "true" if int(val) == 1 else "false"
            txt = str(val).strip().lower()
            if txt in {"true", "1", "yes"}:
                return "true"
            if txt in {"false", "0", "no"}:
                return "false"
            if txt:
                return txt
    for box in containers:
        left_oid = box.get("left_in_f2_oid")
        obj_a_oid = box.get("obj_a_oid") if box.get("obj_a_oid") is not None else box.get("first_mentioned_oid")
        if left_oid is not None and obj_a_oid is not None:
            return "true" if str(obj_a_oid).strip() == str(left_oid).strip() else "false"
        left_name = box.get("left_in_f2_name")
        obj_a_name = box.get("obj_a_name")
        if isinstance(left_name, str) and isinstance(obj_a_name, str) and left_name.strip() and obj_a_name.strip():
            return "true" if obj_a_name.strip().lower() == left_name.strip().lower() else "false"
    return None


def _extract_crosstab_mean_luma(
    numeric: dict[str, float],
    rec: dict[str, Any],
    cert: dict[str, Any],
    cert_extra: dict[str, Any],
    custom_nuis: dict[str, Any],
) -> float | None:
    if "img_luma_mean" in numeric:
        return numeric["img_luma_mean"]
    for box in (rec, cert, cert_extra, custom_nuis):
        for key in _LUMA_KEYS:
            val = _safe_float(box.get(key))
            if val is not None:
                return val
    return None


def _read_single_image_stats(
    path: Path,
    *,
    include_image_stats: bool,
    cache: dict[Path, dict[str, float] | None] | None,
) -> dict[str, float] | None:
    """Return cached per-image byte/dimension/luma/edge stats, opening each unique file at most once."""
    cached = cache.get(path) if cache is not None and path in cache else None
    if cache is not None and path in cache:
        if cached is None:
            return None
        if not include_image_stats or "luma_mean" in cached or Image is None or ImageOps is None:
            return cached
    if not path.is_file():
        if cache is not None:
            cache[path] = None
        return None
    stats: dict[str, float] = dict(cached) if cached is not None else {"size": float(path.stat().st_size)}
    if include_image_stats and "luma_mean" not in stats and Image is not None and ImageOps is not None:
        with Image.open(path) as im:
            im_up = ImageOps.exif_transpose(im).convert("RGB")
            stats["width"] = float(im_up.width)
            stats["height"] = float(im_up.height)
            small = im_up.resize((64, 64))
            arr = np.asarray(small, dtype=np.float32) / 255.0
            luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            stats["luma_mean"] = float(np.mean(luma))
            stats["luma_std"] = float(np.std(luma))
            gx = np.abs(np.diff(luma, axis=1)).mean()
            gy = np.abs(np.diff(luma, axis=0)).mean()
            stats["edge_mean"] = float(0.5 * (gx + gy))
    if cache is not None:
        cache[path] = stats
    return stats


def _extract_image_nuisances(
    rec: dict[str, Any],
    image_root: Path | None,
    include_image_stats: bool,
    image_stat_cache: dict[Path, dict[str, float] | None] | None = None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    if image_root is None:
        return out
    images = rec.get("images")
    if not isinstance(images, list) or not images:
        return out

    sizes: list[float] = []
    luma_means: list[float] = []
    luma_stds: list[float] = []
    edge_means: list[float] = []
    widths: list[float] = []
    heights: list[float] = []

    for rel in images:
        if not isinstance(rel, str) or not rel.strip():
            continue
        p = Path(rel)
        if not p.is_absolute():
            p = image_root / p
        stats = _read_single_image_stats(p, include_image_stats=include_image_stats, cache=image_stat_cache)
        if stats is None:
            continue
        sizes.append(stats["size"])
        if include_image_stats and "luma_mean" in stats:
            widths.append(stats["width"])
            heights.append(stats["height"])
            luma_means.append(stats["luma_mean"])
            luma_stds.append(stats["luma_std"])
            edge_means.append(stats["edge_mean"])

    if sizes:
        out["img_bytes_mean"] = float(np.mean(sizes))
        out["img_bytes_first"] = sizes[0]
        if len(sizes) >= 2:
            out["img_bytes_diff_1_0"] = sizes[1] - sizes[0]
    if widths and heights:
        out["img_width_mean"] = float(np.mean(widths))
        out["img_height_mean"] = float(np.mean(heights))
        out["img_aspect_mean"] = float(np.mean([w / max(h, 1.0) for w, h in zip(widths, heights, strict=True)]))
    if luma_means:
        out["img_luma_mean"] = float(np.mean(luma_means))
        out["img_luma_std"] = float(np.mean(luma_stds))
        out["img_edge_energy"] = float(np.mean(edge_means))
        if len(luma_means) >= 2:
            out["img_luma_diff_1_0"] = luma_means[1] - luma_means[0]
    return out


def prepare_record(
    rec: dict[str, Any],
    idx: int,
    *,
    group_key: str = "scene_id",
    image_root: Path | None = None,
    include_image_stats: bool = False,
    image_stat_cache: dict[Path, dict[str, float] | None] | None = None,
) -> PreparedRecord:
    """Convert a raw JSONL dict into a leak-free `PreparedRecord`."""
    task = _normalize_task(rec)
    fmt = _normalize_format(rec)
    intent = _normalize_intent(rec, task)
    num_images = _extract_num_images(rec)
    stratum = (task, intent, fmt, num_images)
    group_id = _extract_group_id(rec, idx, group_key)
    pair_id = _extract_pair_id(rec)
    rec_id = str(rec.get("id") if rec.get("id") is not None else f"row_{idx}")

    sem_ans = _extract_semantic_answer(rec)
    abstention = _extract_abstention(rec, sem_ans)
    next_action = _extract_next_action(rec)

    raw_q = _extract_raw_question(rec)
    clean_q = _strip_trace_boilerplate(raw_q)
    q_tokens = _TOKEN_RE.findall(clean_q.lower())

    numeric: dict[str, float] = {
        "q_char_len": float(len(clean_q)),
        "q_word_len": float(len(q_tokens)),
        "q_digit_count": float(sum(ch.isdigit() for ch in clean_q)),
        "q_punct_count": float(sum(ch in "?,.;:!-()[]{}" for ch in clean_q)),
        "q_upper_ratio": float(sum(ch.isupper() for ch in clean_q)) / float(max(len(clean_q), 1)),
    }

    mcq_opts = _MCQ_OPTION_RE.findall(clean_q)
    if mcq_opts:
        opt_lens = [float(len(txt)) for _, txt in mcq_opts]
        numeric["mcq_opt_count"] = float(len(opt_lens))
        numeric["mcq_opt_len_mean"] = float(np.mean(opt_lens))
        numeric["mcq_opt_len_std"] = float(np.std(opt_lens))
        if len(opt_lens) >= 2:
            numeric["mcq_opt_len_diff_0_1"] = opt_lens[0] - opt_lens[1]

    categorical: dict[str, str] = {}
    for key in (
        "hdri_id",
        "environment",
        "template_id",
        "prompt_profile",
        "domain",
        "source",
        "source_dataset",
        "dataset",
        "bundle_type",
        "action_origin_view",
        "camera_id",
    ):
        val = rec.get(key)
        if val is not None and str(val).strip():
            categorical[key] = str(val).strip()

    cert = rec.get("certificate") if isinstance(rec.get("certificate"), dict) else {}
    cert_extra = cert.get("extra") if isinstance(cert.get("extra"), dict) else {}

    for key in ("clutter_count", "tri_count", "exposure_ev", "spp", "t2_baseline_deg", "camera_baseline_deg"):
        val = _safe_float(rec.get(key))
        if val is None:
            val = _safe_float(cert.get(key))
        if val is None:
            val = _safe_float(cert_extra.get(key))
        if val is not None:
            numeric[key] = val

    rolls = cert_extra.get("camera_rolls_deg")
    if isinstance(rolls, list):
        roll_vals = [f for x in rolls if (f := _safe_float(x)) is not None]
        if roll_vals:
            numeric["cam_roll_0"] = roll_vals[0]
            numeric["cam_roll_abs_max"] = float(max(abs(r) for r in roll_vals))
            if len(roll_vals) >= 2:
                numeric["cam_roll_diff_1_0"] = roll_vals[1] - roll_vals[0]

    for seed_key in ("sobol_seed", "shared_isp_seed"):
        sval = _safe_float(cert_extra.get(seed_key))
        if sval is not None:
            numeric[f"{seed_key}_mod97"] = float(int(sval) % 97)

    target_ref = cert_extra.get("target_referent") or rec.get("target_referent")
    if isinstance(target_ref, str) and target_ref.strip():
        categorical["target_referent"] = target_ref.strip().lower()

    # Clutter and hero identity tokens (exclude causal occluder IDs).
    multi_cats: list[str] = []
    raw_assets = rec.get("asset_ids") if isinstance(rec.get("asset_ids"), list) else cert.get("asset_ids")
    if isinstance(raw_assets, list):
        clutter_n = 0
        hero_n = 0
        for aid in raw_assets:
            if not isinstance(aid, str):
                continue
            low = aid.lower()
            if "clutter_" in low:
                clutter_n += 1
                multi_cats.append(f"asset:{aid}")
            elif "hero_" in low:
                hero_n += 1
                multi_cats.append(f"asset:{aid}")
        numeric["n_clutter_assets"] = float(clutter_n)
        numeric["n_hero_assets"] = float(hero_n)

    # Support explicit custom `nuisance` dict on records (for domain extensions & tests),
    # while skipping any key inside FORBIDDEN_FEATURE_KEYS.
    custom_nuis = rec.get("nuisance") if isinstance(rec.get("nuisance"), dict) else {}
    for k, v in custom_nuis.items():
        if not isinstance(k, str) or k in FORBIDDEN_FEATURE_KEYS:
            continue
        fval = _safe_float(v)
        if fval is not None:
            numeric[f"nuis_{k}"] = fval
        elif isinstance(v, bool):
            numeric[f"nuis_{k}"] = 1.0 if v else 0.0
        elif v is not None and str(v).strip():
            categorical[f"nuis_{k}"] = str(v).strip()

    numeric.update(
        _extract_image_nuisances(
            rec,
            image_root=image_root,
            include_image_stats=include_image_stats,
            image_stat_cache=image_stat_cache,
        )
    )

    crosstab_factors: dict[str, str] = {}
    for fkey in ("template_id", "prompt_profile"):
        fval_raw = rec.get(fkey)
        if fval_raw is None or not str(fval_raw).strip():
            fval_raw = cert.get(fkey)
        if fval_raw is None or not str(fval_raw).strip():
            fval_raw = cert_extra.get(fkey)
        if fval_raw is not None and str(fval_raw).strip():
            crosstab_factors[fkey] = str(fval_raw).strip()
    mode_raw = rec.get("mode") or rec.get("output_mode") or rec.get("format")
    if mode_raw is not None and str(mode_raw).strip():
        crosstab_factors["mode"] = str(mode_raw).strip().lower()
    obj_a_left = _extract_obj_a_eq_left_in_f2(rec, cert, cert_extra, custom_nuis)
    if obj_a_left is not None:
        crosstab_factors["obj_a_eq_left_in_f2"] = obj_a_left
    crosstab_mean_luma = _extract_crosstab_mean_luma(numeric, rec, cert, cert_extra, custom_nuis)

    return PreparedRecord(
        record_id=rec_id,
        stratum=stratum,
        group_id=group_id,
        pair_id=pair_id,
        semantic_answer=sem_ans,
        abstention=abstention,
        next_action=next_action,
        numeric=numeric,
        categorical=categorical,
        multi_categorical=tuple(sorted(set(multi_cats))),
        question_text=clean_q,
        crosstab_factors=crosstab_factors,
        crosstab_mean_luma=crosstab_mean_luma,
    )


def load_jsonl_records(inputs: Sequence[Path | str]) -> list[dict[str, Any]]:
    """Load records from one or more `.jsonl` files or directories containing `.jsonl` files."""
    if not inputs:
        raise ValueError("At least one input JSONL path is required.")
    files: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            rec_file = p / "records.jsonl"
            if rec_file.is_file():
                files.append(rec_file)
            else:
                found = sorted(
                    f for f in p.rglob("*.jsonl") if f.is_file() and not f.name.endswith("certificates.jsonl")
                )
                files.extend(found)
        else:
            raise ValueError(f"Unsupported input path: {p}")
    if not files:
        raise ValueError("No record .jsonl files found in inputs.")

    records: list[dict[str, Any]] = []
    for fpath in files:
        for line_no, raw_line in enumerate(fpath.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw_line.strip():
                continue
            obj = json.loads(raw_line)
            if not isinstance(obj, dict):
                raise ValueError(f"{fpath}:{line_no}: expected JSON object row.")
            records.append(obj)
    return records


def make_stratified_group_folds(
    groups: Sequence[str],
    y: np.ndarray,
    n_folds: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Deterministically assign whole `scene_id` groups to `n_folds` minimizing class skew."""
    n_classes = int(y.max()) + 1
    group_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        group_to_indices[g].append(i)

    unique_groups = sorted(group_to_indices.keys())
    if len(unique_groups) < 2:
        raise ValueError("Need at least 2 distinct groups for grouped CV.")
    k = min(int(n_folds), len(unique_groups))

    # Shuffle deterministically for tie-breaking, then place largest groups first.
    order = rng.permutation(len(unique_groups))
    shuffled_groups = [unique_groups[i] for i in order]
    shuffled_groups.sort(key=lambda g: len(group_to_indices[g]), reverse=True)

    total_counts = np.bincount(y, minlength=n_classes).astype(np.float64)
    target_per_fold = total_counts / float(k)

    fold_counts = np.zeros((k, n_classes), dtype=np.float64)
    fold_sizes = np.zeros(k, dtype=np.int64)
    fold_indices: list[list[int]] = [[] for _ in range(k)]

    for g in shuffled_groups:
        idxs = group_to_indices[g]
        g_hist = np.bincount(y[idxs], minlength=n_classes).astype(np.float64)
        best_fold = 0
        best_score = float("inf")
        for f in range(k):
            cand = fold_counts[f] + g_hist
            imbalance = float(np.sum(((cand - target_per_fold) ** 2) / np.maximum(target_per_fold, 1.0)))
            size_pen = 0.05 * float(fold_sizes[f] + len(idxs))
            score = imbalance + size_pen
            if score < best_score:
                best_score = score
                best_fold = f
        fold_counts[best_fold] += g_hist
        fold_sizes[best_fold] += len(idxs)
        fold_indices[best_fold].extend(idxs)

    # Assert strict group disjointness across every fold pair.
    val_group_sets = [{groups[i] for i in f_idxs} for f_idxs in fold_indices]
    for a in range(k):
        for b in range(a + 1, k):
            overlap = val_group_sets[a] & val_group_sets[b]
            if overlap:  # pragma: no cover - defensive invariant
                raise RuntimeError(f"Grouped CV invariant violated: overlapping groups {sorted(overlap)[:3]}")

    return [np.asarray(sorted(f_idxs), dtype=np.int64) for f_idxs in fold_indices if f_idxs]


def _text_ngrams(text: str) -> list[str]:
    toks = _TOKEN_RE.findall(text.lower())
    grams = list(toks)
    if len(toks) >= 2:
        grams.extend(f"{toks[i]}_{toks[i + 1]}" for i in range(len(toks) - 1))
    return grams


def _encode_tfidf_docs(
    docs: list[list[str]],
    t2i: dict[str, int],
    idf: np.ndarray,
) -> np.ndarray:
    """Encode tokenized documents into L2-normalized sublinear TF-IDF rows."""
    mat = np.zeros((len(docs), len(t2i)), dtype=np.float64)
    for row_i, grams in enumerate(docs):
        if not grams:
            continue
        tf: Counter[int] = Counter()
        for g in grams:
            j = t2i.get(g)
            if j is not None:
                tf[j] += 1
        for j, cnt in tf.items():
            mat[row_i, j] = (1.0 + math.log(float(cnt))) * idf[j]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return mat / norms


def _quantize_for_trees(
    x_train: np.ndarray,
    x_val: np.ndarray,
    max_bins: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin continuous features using training-fold quantiles into `uint8` for fast CART splits."""
    n_tr, n_feat = x_train.shape
    n_va = x_val.shape[0]
    tr_bins = np.zeros((n_tr, n_feat), dtype=np.uint8)
    va_bins = np.zeros((n_va, n_feat), dtype=np.uint8)
    q_grid = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]

    for j in range(n_feat):
        col_tr = x_train[:, j]
        col_min = float(col_tr.min())
        col_max = float(col_tr.max())
        if col_max - col_min <= 1e-12:
            continue
        edges = np.unique(np.quantile(col_tr, q_grid))
        if edges.size == 0:
            continue
        tr_bins[:, j] = np.searchsorted(edges, col_tr, side="right").astype(np.uint8)
        va_bins[:, j] = np.searchsorted(edges, x_val[:, j], side="right").astype(np.uint8)
    return tr_bins, va_bins


def build_fold_designs(
    records: Sequence[PreparedRecord],
    folds: Sequence[np.ndarray],
    *,
    feature_mode: str = "combined",
    max_cat_features: int = 96,
    max_text_features: int = 160,
    max_tree_bins: int = 16,
) -> list[FoldDesign]:
    """Fit encoders strictly inside each training fold and return transformed design matrices."""
    n = len(records)
    all_idx = np.arange(n, dtype=np.int64)
    include_nuis = feature_mode in {"combined", "nuisance_only"}
    include_text = feature_mode in {"combined", "text_only"}
    designs: list[FoldDesign] = []

    for val_idx in folds:
        mask = np.ones(n, dtype=bool)
        mask[val_idx] = False
        tr_idx = all_idx[mask]
        tr_recs = [records[i] for i in tr_idx]
        va_recs = [records[i] for i in val_idx]

        blocks_tr: list[np.ndarray] = []
        blocks_va: list[np.ndarray] = []
        names: list[str] = []

        if include_nuis:
            num_keys = sorted({k for r in tr_recs for k in r.numeric})
            if num_keys:
                num_tr = np.full((len(tr_recs), len(num_keys)), np.nan, dtype=np.float64)
                num_va = np.full((len(va_recs), len(num_keys)), np.nan, dtype=np.float64)
                for row_i, r in enumerate(tr_recs):
                    for col_j, k in enumerate(num_keys):
                        if k in r.numeric:
                            num_tr[row_i, col_j] = r.numeric[k]
                for row_i, r in enumerate(va_recs):
                    for col_j, k in enumerate(num_keys):
                        if k in r.numeric:
                            num_va[row_i, col_j] = r.numeric[k]
                means = np.nanmean(num_tr, axis=0)
                means = np.where(np.isfinite(means), means, 0.0)
                num_tr = np.where(np.isfinite(num_tr), num_tr, means)
                num_va = np.where(np.isfinite(num_va), num_va, means)
                stds = np.std(num_tr, axis=0)
                keep = stds > 1e-12
                if np.any(keep):
                    kept_tr = (num_tr[:, keep] - means[keep]) / stds[keep]
                    kept_va = (num_va[:, keep] - means[keep]) / stds[keep]
                    blocks_tr.append(np.clip(kept_tr, -6.0, 6.0))
                    blocks_va.append(np.clip(kept_va, -6.0, 6.0))
                    names.extend(f"num:{num_keys[j]}" for j in range(len(num_keys)) if keep[j])

            cat_counter: Counter[str] = Counter()
            for r in tr_recs:
                for k, v in r.categorical.items():
                    cat_counter[f"cat:{k}={v}"] += 1
                for mc in r.multi_categorical:
                    cat_counter[f"mcat:{mc}"] += 1
            cat_vocab = [
                tok
                for tok, cnt in sorted(cat_counter.items(), key=lambda kv: (-kv[1], kv[0]))
                if cnt >= 2 and cnt < len(tr_recs)
            ][:max_cat_features]
            if cat_vocab:
                c2i = {tok: j for j, tok in enumerate(cat_vocab)}
                cat_tr = np.zeros((len(tr_recs), len(cat_vocab)), dtype=np.float64)
                cat_va = np.zeros((len(va_recs), len(cat_vocab)), dtype=np.float64)
                for row_i, r in enumerate(tr_recs):
                    for k, v in r.categorical.items():
                        j = c2i.get(f"cat:{k}={v}")
                        if j is not None:
                            cat_tr[row_i, j] = 1.0
                    for mc in r.multi_categorical:
                        j = c2i.get(f"mcat:{mc}")
                        if j is not None:
                            cat_tr[row_i, j] = 1.0
                for row_i, r in enumerate(va_recs):
                    for k, v in r.categorical.items():
                        j = c2i.get(f"cat:{k}={v}")
                        if j is not None:
                            cat_va[row_i, j] = 1.0
                    for mc in r.multi_categorical:
                        j = c2i.get(f"mcat:{mc}")
                        if j is not None:
                            cat_va[row_i, j] = 1.0
                blocks_tr.append(cat_tr)
                blocks_va.append(cat_va)
                names.extend(cat_vocab)

        nuisance_dim = len(names)

        if include_text:
            df_counter: Counter[str] = Counter()
            tr_grams = [_text_ngrams(r.question_text) for r in tr_recs]
            for grams in tr_grams:
                for g in set(grams):
                    df_counter[g] += 1
            n_docs = len(tr_recs)
            text_vocab = [
                g for g, df in sorted(df_counter.items(), key=lambda kv: (-kv[1], kv[0])) if df >= 2 and df < n_docs
            ][:max_text_features]
            if text_vocab:
                t2i = {g: j for j, g in enumerate(text_vocab)}
                idf = np.asarray(
                    [math.log((1.0 + n_docs) / (1.0 + df_counter[g])) + 1.0 for g in text_vocab],
                    dtype=np.float64,
                )
                va_grams = [_text_ngrams(r.question_text) for r in va_recs]
                blocks_tr.append(_encode_tfidf_docs(tr_grams, t2i, idf))
                blocks_va.append(_encode_tfidf_docs(va_grams, t2i, idf))
                names.extend(f"txt:{g}" for g in text_vocab)

        if blocks_tr:
            x_tr = np.hstack(blocks_tr).astype(np.float64, copy=False)
            x_va = np.hstack(blocks_va).astype(np.float64, copy=False)
        else:
            x_tr = np.zeros((len(tr_recs), 1), dtype=np.float64)
            x_va = np.zeros((len(va_recs), 1), dtype=np.float64)
            names = ["const:zero"]

        tr_bins, va_bins = _quantize_for_trees(x_tr, x_va, max_bins=max_tree_bins)
        designs.append(
            FoldDesign(
                val_indices=val_idx,
                x_train=x_tr,
                x_val=x_va,
                x_train_bins=tr_bins,
                x_val_bins=va_bins,
                feature_names=tuple(names),
                nuisance_dim=nuisance_dim,
            )
        )
    return designs


def _fit_predict_l2_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    n_classes: int,
    *,
    l2_reg: float = 2.0,
    max_iter: int = 120,
    tol: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic L2-regularized binary/multinomial logistic regression (Nesterov AGD)."""
    n_tr, n_feat = x_train.shape
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    priors = np.clip(counts / max(float(n_tr), 1.0), 1e-6, 1.0 - 1e-6)
    if np.sum(counts > 0) <= 1:
        maj = int(np.argmax(counts))
        return np.full(x_val.shape[0], maj, dtype=np.int64), np.zeros(n_feat, dtype=np.float64)

    # Upper-bound Lipschitz constant via Frobenius norm scaled for cross-entropy curvature (<= 0.25).
    gram_bound = float(np.sum(x_train * x_train)) / max(float(n_tr), 1.0)
    lam = float(l2_reg) / max(float(n_tr), 1.0)
    lip = max(0.25 * (gram_bound + 1.0) + lam, 1e-3)
    step = 1.0 / lip

    if n_classes == 2:
        yf = y_train.astype(np.float64)
        w = np.zeros(n_feat, dtype=np.float64)
        b = math.log(priors[1] / priors[0])
        v_w = w.copy()
        v_b = b
        t = 1.0
        for _ in range(max_iter):
            logits = np.clip(x_train @ v_w + v_b, -30.0, 30.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            diff = (probs - yf) / float(n_tr)
            grad_w = x_train.T @ diff + lam * v_w
            grad_b = float(np.sum(diff))
            w_new = v_w - step * grad_w
            b_new = v_b - step * grad_b
            delta = float(np.max(np.abs(w_new - w))) + abs(b_new - b)
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            mom = (t - 1.0) / t_new
            v_w = w_new + mom * (w_new - w)
            v_b = b_new + mom * (b_new - b)
            w, b, t = w_new, b_new, t_new
            if delta < tol:
                break
        val_logits = x_val @ w + b
        preds = (val_logits >= 0.0).astype(np.int64)
        return preds, np.abs(w)

    y_onehot = np.zeros((n_tr, n_classes), dtype=np.float64)
    y_onehot[np.arange(n_tr), y_train] = 1.0
    w_mat = np.zeros((n_feat, n_classes), dtype=np.float64)
    b_vec = np.log(priors)
    b_vec -= float(np.mean(b_vec))
    v_w = w_mat.copy()
    v_b = b_vec.copy()
    t = 1.0
    for _ in range(max_iter):
        logits = x_train @ v_w + v_b
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(np.clip(logits, -30.0, 0.0))
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        diff = (probs - y_onehot) / float(n_tr)
        grad_w = x_train.T @ diff + lam * v_w
        grad_b = np.sum(diff, axis=0)
        w_new = v_w - step * grad_w
        b_new = v_b - step * grad_b
        delta = float(np.max(np.abs(w_new - w_mat))) + float(np.max(np.abs(b_new - b_vec)))
        t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        mom = (t - 1.0) / t_new
        v_w = w_new + mom * (w_new - w_mat)
        v_b = b_new + mom * (b_new - b_vec)
        w_mat, b_vec, t = w_new, b_new, t_new
        if delta < tol:
            break
    val_logits = x_val @ w_mat + b_vec
    preds = np.argmax(val_logits, axis=1).astype(np.int64)
    return preds, np.max(np.abs(w_mat), axis=1)


@dataclass
class _TreeNode:
    proba: np.ndarray
    feature: int = -1
    threshold_bin: int = 0
    left: _TreeNode | None = None
    right: _TreeNode | None = None


def _fit_cart_tree(
    x_bins: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    *,
    max_depth: int,
    min_leaf: int,
    max_features: int,
    rng: np.random.Generator,
    importances: np.ndarray,
) -> _TreeNode:
    n_feat = x_bins.shape[1]
    max_bin_val = int(x_bins.max()) + 1 if x_bins.size else 1

    def _build(indices: np.ndarray, depth: int) -> _TreeNode:
        y_sub = y[indices]
        counts = np.bincount(y_sub, minlength=n_classes).astype(np.float64)
        n_sub = float(indices.size)
        proba = counts / max(n_sub, 1.0)
        parent_gini = 1.0 - float(np.sum(proba * proba))
        if depth >= max_depth or indices.size < 2 * min_leaf or parent_gini <= 1e-12:
            return _TreeNode(proba=proba)

        feat_cand = (
            rng.choice(n_feat, size=min(max_features, n_feat), replace=False)
            if max_features < n_feat
            else np.arange(n_feat, dtype=np.int64)
        )
        best_gain = 1e-9
        best_feat = -1
        best_thr = 0

        for f in feat_cand:
            col = x_bins[indices, f]
            c_min = int(col.min())
            c_max = int(col.max())
            if c_min == c_max:
                continue
            n_b = c_max + 1
            hist = np.zeros((n_b, n_classes), dtype=np.float64)
            np.add.at(hist, (col, y_sub), 1.0)
            left_counts = np.cumsum(hist[:-1], axis=0)
            left_n = np.sum(left_counts, axis=1)
            right_n = n_sub - left_n
            valid = (left_n >= min_leaf) & (right_n >= min_leaf)
            if not np.any(valid):
                continue
            right_counts = counts[None, :] - left_counts
            lc = left_counts[valid]
            rc = right_counts[valid]
            ln = left_n[valid]
            rn = right_n[valid]
            left_gini = 1.0 - np.sum(lc * lc, axis=1) / (ln * ln)
            right_gini = 1.0 - np.sum(rc * rc, axis=1) / (rn * rn)
            weighted = (ln * left_gini + rn * right_gini) / n_sub
            gains = parent_gini - weighted
            local_best = int(np.argmax(gains))
            gain = float(gains[local_best])
            if gain > best_gain:
                best_gain = gain
                best_feat = int(f)
                valid_bins = np.flatnonzero(valid)
                best_thr = int(valid_bins[local_best])

        if best_feat < 0 or best_thr >= max_bin_val:
            return _TreeNode(proba=proba)

        importances[best_feat] += best_gain * n_sub
        col_best = x_bins[indices, best_feat]
        left_mask = col_best <= best_thr
        return _TreeNode(
            proba=proba,
            feature=best_feat,
            threshold_bin=best_thr,
            left=_build(indices[left_mask], depth + 1),
            right=_build(indices[~left_mask], depth + 1),
        )

    return _build(np.arange(x_bins.shape[0], dtype=np.int64), 0)


def _predict_cart_tree_proba(node: _TreeNode, x_bins: np.ndarray, n_classes: int) -> np.ndarray:
    out = np.empty((x_bins.shape[0], n_classes), dtype=np.float64)
    stack: list[tuple[_TreeNode, np.ndarray]] = [(node, np.arange(x_bins.shape[0], dtype=np.int64))]
    while stack:
        cur, idxs = stack.pop()
        if idxs.size == 0:
            continue
        if cur.feature < 0 or cur.left is None or cur.right is None:
            out[idxs] = cur.proba
            continue
        left_mask = x_bins[idxs, cur.feature] <= cur.threshold_bin
        stack.append((cur.left, idxs[left_mask]))
        stack.append((cur.right, idxs[~left_mask]))
    return out


def _fit_predict_bagged_trees(
    x_train_bins: np.ndarray,
    y_train: np.ndarray,
    x_val_bins: np.ndarray,
    n_classes: int,
    *,
    n_trees: int,
    max_depth: int,
    min_leaf: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic pure-NumPy bagged CART Gini forest (captures nonlinear/XOR nuisance leaks)."""
    n_tr, n_feat = x_train_bins.shape
    max_features = max(1, int(math.ceil(math.sqrt(float(n_feat)))))
    proba_sum = np.zeros((x_val_bins.shape[0], n_classes), dtype=np.float64)
    importances = np.zeros(n_feat, dtype=np.float64)
    for _ in range(max(1, n_trees)):
        boot_idx = rng.integers(0, n_tr, size=n_tr)
        tree = _fit_cart_tree(
            x_train_bins[boot_idx],
            y_train[boot_idx],
            n_classes,
            max_depth=max_depth,
            min_leaf=min_leaf,
            max_features=max_features,
            rng=rng,
            importances=importances,
        )
        proba_sum += _predict_cart_tree_proba(tree, x_val_bins, n_classes)
    total_imp = float(np.sum(importances))
    if total_imp > 1e-12:
        importances /= total_imp
    return np.argmax(proba_sum, axis=1).astype(np.int64), importances


def _balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    recalls: list[float] = []
    for c in range(n_classes):
        mask = y_true == c
        if np.any(mask):
            recalls.append(float(np.mean(y_pred[mask] == c)))
    return float(np.mean(recalls)) if recalls else 0.0


def _format_class_counts(label_counts: dict[str, int], *, blind: bool) -> dict[str, int]:
    """Return raw `class -> count` or anonymized `class_0 -> count` sorted descending by count in blind mode."""
    if not blind:
        return dict(label_counts)
    ordered = sorted(label_counts.values(), reverse=True)
    return {f"class_{i}": int(cnt) for i, cnt in enumerate(ordered)}


def _build_permutation_plan(
    y: np.ndarray,
    groups: Sequence[str],
    pair_ids: Sequence[str | None] | None = None,
) -> tuple[list[np.ndarray], list[list[np.ndarray]], list[np.ndarray], str]:
    """Partition rows so permutations preserve paired flips, within-scene class balance, and scene homogeneity.

    1. Heterogeneous within-group `pair_id` groups (`flip_pair_id` / `pair_group_id` / `pair_id`
       whose rows all belong to one `group_id` and span >= 2 labels) permute labels strictly
       within each pair (preserving exact paired contrast & zero cross-fold coupling).
    2. Remaining heterogeneous scenes permute labels strictly within each scene (keeping
       homogeneous sub-pairs atomic when a scene's remaining rows partition into equal-sized
       homogeneous pairs).
    3. Homogeneous scenes (all remaining rows share one label) permute scene-level labels across
       the homogeneous scenes whenever >= 2 distinct labels exist among them, so a single mixed
       scene NEVER degrades the entire dataset into unrestricted row shuffling.
    """
    n = int(y.size)
    assigned = np.zeros(n, dtype=bool)
    het_pairs: list[np.ndarray] = []

    if pair_ids is not None:
        pair_to_idxs: dict[str, list[int]] = defaultdict(list)
        for i, pid in enumerate(pair_ids):
            if pid is not None and pid != "":
                pair_to_idxs[pid].append(i)
        for pid in sorted(pair_to_idxs.keys()):
            idxs = pair_to_idxs[pid]
            if len(idxs) < 2:
                continue
            # Keep train/val grouped-CV folds strictly independent: never swap labels across groups.
            if len({groups[i] for i in idxs}) != 1:
                continue
            if len({int(y[i]) for i in idxs}) >= 2:
                arr = np.asarray(idxs, dtype=np.int64)
                het_pairs.append(arr)
                assigned[arr] = True

    rem_group_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i in range(n):
        if not assigned[i]:
            rem_group_to_idxs[groups[i]].append(i)

    het_group_units: list[list[np.ndarray]] = []
    hom_groups: list[np.ndarray] = []
    for g in sorted(rem_group_to_idxs.keys()):
        idxs = rem_group_to_idxs[g]
        if len({int(y[i]) for i in idxs}) < 2:
            hom_groups.append(np.asarray(idxs, dtype=np.int64))
            continue
        # If remaining rows inside this scene consist of homogeneous `pair_id` units, permute units atomically.
        units: list[np.ndarray] | None = None
        if pair_ids is not None:
            sub_pairs: dict[str, list[int]] = defaultdict(list)
            all_paired = True
            for i in idxs:
                pid = pair_ids[i]
                if pid is None or pid == "":
                    all_paired = False
                    break
                sub_pairs[pid].append(i)
            if all_paired and len(sub_pairs) >= 2:
                cand = [np.asarray(sub_pairs[p], dtype=np.int64) for p in sorted(sub_pairs.keys())]
                if all(len({int(y[j]) for j in u}) == 1 for u in cand):
                    units = cand
        if units is not None:
            het_group_units.append(units)
        else:
            het_group_units.append([np.asarray([i], dtype=np.int64) for i in idxs])

    hom_has_variation = len(hom_groups) >= 2 and len({int(y[arr[0]]) for arr in hom_groups}) >= 2
    active_hom = hom_groups if hom_has_variation else []

    parts: list[str] = []
    if het_pairs:
        parts.append("paired_within_group")
    if het_group_units:
        parts.append("within_group")
    if active_hom:
        parts.append("homogeneous_group")
    strategy = "+".join(parts) if parts else "fixed_single_config"
    return het_pairs, het_group_units, active_hom, strategy


def _apply_permutation_plan(
    y: np.ndarray,
    het_pairs: Sequence[np.ndarray],
    het_group_units: Sequence[Sequence[np.ndarray]],
    hom_groups: Sequence[np.ndarray],
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply a precomputed design-preserving permutation plan to `y`."""
    out = y.copy()
    for p_idx in het_pairs:
        out[p_idx] = y[p_idx[rng.permutation(p_idx.size)]]
    for units in het_group_units:
        u_labels = np.asarray([int(y[u[0]]) for u in units], dtype=np.int64)
        perm_u = u_labels[rng.permutation(len(units))]
        for u, lbl in zip(units, perm_u, strict=True):
            out[u] = lbl
    if hom_groups:
        g_labels = np.asarray([int(y[g[0]]) for g in hom_groups], dtype=np.int64)
        perm_g = g_labels[rng.permutation(len(hom_groups))]
        for g, lbl in zip(hom_groups, perm_g, strict=True):
            out[g] = lbl
    return out


def _permute_labels_respecting_groups(
    y: np.ndarray,
    groups: Sequence[str],
    rng: np.random.Generator,
    pair_ids: Sequence[str | None] | None = None,
) -> np.ndarray:
    """Permute labels preserving within-group pair flips, within-group balance, and homogeneous scenes."""
    het_pairs, het_group_units, hom_groups, _ = _build_permutation_plan(y, groups, pair_ids=pair_ids)
    return _apply_permutation_plan(y, het_pairs, het_group_units, hom_groups, rng)


def _scene_clustered_excess_ci(
    obs_correct: np.ndarray,
    perm_item_true_hit: np.ndarray,
    perm_null_mean: float,
    groups: Sequence[str],
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    """Paired scene-clustered bootstrap CI for excess accuracy (in pp) over permutation baseline.

    Uses `perm_item_true_hit = mean_b 1[oof_perm^(b) == y]` shifted by a constant
    `shift = perm_null_mean - mean(perm_item_true_hit)` as a zero-mean-shifted control variate:
    `mean(excess) == obs_acc - perm_null_mean` holds identically while cancelling spurious
    class-prior composition variance across scene bootstrap draws on imbalanced strata.
    """
    obs_acc = float(np.mean(obs_correct))
    delta = obs_acc - perm_null_mean
    shift = perm_null_mean - float(np.mean(perm_item_true_hit))
    excess = obs_correct - (perm_item_true_hit + shift)

    group_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        group_to_idxs[g].append(i)
    g_keys = sorted(group_to_idxs.keys())
    g_sums = np.asarray([float(np.sum(excess[group_to_idxs[g]])) for g in g_keys], dtype=np.float64)
    g_lens = np.asarray([float(len(group_to_idxs[g])) for g in g_keys], dtype=np.float64)
    n_g = len(g_keys)

    if n_g < 2 or n_boot <= 0:
        d_pp = delta * 100.0
        return d_pp, d_pp, d_pp, d_pp

    draws = rng.integers(0, n_g, size=(n_boot, n_g))
    boot_deltas = (np.sum(g_sums[draws], axis=1) / np.maximum(np.sum(g_lens[draws], axis=1), 1.0)) * 100.0
    ci_low = float(np.percentile(boot_deltas, 2.5))
    one_sided_ub95 = float(np.percentile(boot_deltas, 95.0))
    ci_high = float(np.percentile(boot_deltas, 97.5))
    return delta * 100.0, ci_low, one_sided_ub95, ci_high


def _chi2_and_cramers_v(
    row_codes: np.ndarray, col_codes: np.ndarray, n_rows: int, n_cols: int
) -> tuple[float, float, np.ndarray]:
    """Compute Pearson chi-square statistic, Cramér's V, and `(n_rows, n_cols)` count table."""
    flat = row_codes * n_cols + col_codes
    table = np.bincount(flat, minlength=n_rows * n_cols).reshape(n_rows, n_cols).astype(np.float64)
    n_total = float(row_codes.size)
    r_sum = np.sum(table, axis=1, keepdims=True)
    c_sum = np.sum(table, axis=0, keepdims=True)
    expected = (r_sum @ c_sum) / max(n_total, 1.0)
    valid = expected > 1e-12
    chi2 = float(np.sum(((table[valid] - expected[valid]) ** 2) / expected[valid])) if np.any(valid) else 0.0
    denom = n_total * float(max(min(n_rows - 1, n_cols - 1), 1))
    v = math.sqrt(max(chi2 / denom, 0.0)) if denom > 0.0 else 0.0
    return chi2, v, table


def _max_class_share_dev_pp(table: np.ndarray) -> float:
    n_total = float(np.sum(table))
    if n_total <= 0.0:
        return 0.0
    marginal = np.sum(table, axis=0) / n_total
    r_sums = np.sum(table, axis=1)
    max_dev = 0.0
    for r in range(table.shape[0]):
        if r_sums[r] <= 0.0:
            continue
        shares = table[r] / r_sums[r]
        dev = float(np.max(np.abs(shares - marginal)))
        if dev > max_dev:
            max_dev = dev
    return max_dev * 100.0


def _correlation_ratio_and_r(x: np.ndarray, y: np.ndarray, n_classes: int) -> tuple[float, float | None]:
    """Compute correlation ratio `eta in [0, 1]` (plus signed point-biserial `r` for binary `y`)."""
    n = int(x.size)
    if n < 2:
        return 0.0, 0.0 if n_classes == 2 else None
    mu = float(np.mean(x))
    ss_tot = float(np.sum((x - mu) ** 2))
    if ss_tot <= 1e-18:
        return 0.0, 0.0 if n_classes == 2 else None
    ss_between = 0.0
    for c in range(n_classes):
        mask = y == c
        cnt = int(np.sum(mask))
        if cnt > 0:
            diff = float(np.mean(x[mask])) - mu
            ss_between += float(cnt) * diff * diff
    eta = math.sqrt(max(min(ss_between / ss_tot, 1.0), 0.0))
    signed_r: float | None = None
    if n_classes == 2:
        yf = y.astype(np.float64)
        sy = float(np.std(yf))
        sx = float(np.std(x))
        if sx > 1e-12 and sy > 1e-12:
            signed_r = float(np.mean((x - mu) * (yf - float(np.mean(yf)))) / (sx * sy))
        else:
            signed_r = 0.0
    return eta, signed_r


def _deduplicate_constant_pairs_cat(
    rows: Sequence[PreparedRecord],
    targets: Sequence[str],
    factors: Sequence[str],
) -> tuple[list[str], list[str], list[str], list[str | None], bool]:
    """Collapse `pair_id` clusters when BOTH target and factor are identical across every row in each pair."""
    pair_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r.pair_id is not None:
            pair_to_idxs[r.pair_id].append(i)
    multi_pairs = {p: idxs for p, idxs in pair_to_idxs.items() if len(idxs) >= 2}
    if not multi_pairs:
        return (
            list(targets),
            list(factors),
            [r.group_id for r in rows],
            [r.pair_id for r in rows],
            False,
        )
    all_constant = all(
        len({targets[i] for i in idxs}) == 1
        and len({factors[i] for i in idxs}) == 1
        and len({rows[i].group_id for i in idxs}) == 1
        for idxs in multi_pairs.values()
    )
    if not all_constant:
        return (
            list(targets),
            list(factors),
            [r.group_id for r in rows],
            [r.pair_id for r in rows],
            False,
        )
    seen_pairs: set[str] = set()
    u_t: list[str] = []
    u_f: list[str] = []
    u_g: list[str] = []
    u_p: list[str | None] = []
    for i, r in enumerate(rows):
        if r.pair_id is not None and r.pair_id in multi_pairs:
            if r.pair_id in seen_pairs:
                continue
            seen_pairs.add(r.pair_id)
        u_t.append(targets[i])
        u_f.append(factors[i])
        u_g.append(r.group_id)
        u_p.append(None)
    return u_t, u_f, u_g, u_p, True


def _format_contingency_table(
    table: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    *,
    blind: bool,
    preserve_row_order: bool = False,
) -> dict[str, dict[str, int]]:
    n_rows, n_cols = table.shape
    if not blind:
        return {row_labels[r]: {col_labels[c]: int(round(table[r, c])) for c in range(n_cols)} for r in range(n_rows)}
    col_order = sorted(range(n_cols), key=lambda c: -float(np.sum(table[:, c])))
    if preserve_row_order:
        row_order = list(range(n_rows))
        row_prefix = "bin"
    else:
        row_order = sorted(range(n_rows), key=lambda r: -float(np.sum(table[r, :])))
        row_prefix = "level"
    return {
        f"{row_prefix}_{ri}": {f"class_{ci}": int(round(table[r, c])) for ci, c in enumerate(col_order)}
        for ri, r in enumerate(row_order)
    }


def _evaluate_categorical_crosstab(
    scope: str,
    target_name: str,
    factor_name: str,
    rows: Sequence[PreparedRecord],
    raw_targets: Sequence[str],
    raw_factors: Sequence[str],
    *,
    min_samples: int,
    n_permutations: int,
    alpha: float,
    max_v: float,
    blind: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    n_rows_raw = len(rows)
    t_vals = sorted(set(raw_targets))
    f_vals = sorted(set(raw_factors))
    if len(t_vals) < 2 or len(f_vals) < 2:
        return {
            "scope": scope,
            "target": target_name,
            "factor": factor_name,
            "kind": "categorical",
            "status": "skipped_single_level",
            "flagged": False,
            "n_samples": n_rows_raw,
            "n_levels": len(f_vals),
            "n_classes": len(t_vals),
        }
    if n_rows_raw < min_samples:
        return {
            "scope": scope,
            "target": target_name,
            "factor": factor_name,
            "kind": "categorical",
            "status": "skipped_underpowered",
            "flagged": False,
            "n_samples": n_rows_raw,
            "n_levels": len(f_vals),
            "n_classes": len(t_vals),
        }

    u_t, u_f, u_g, u_p, dedup_pairs = _deduplicate_constant_pairs_cat(rows, raw_targets, raw_factors)
    t2i = {c: i for i, c in enumerate(t_vals)}
    f2i = {v: i for i, v in enumerate(f_vals)}
    y = np.asarray([t2i[t] for t in u_t], dtype=np.int64)
    fc = np.asarray([f2i[f] for f in u_f], dtype=np.int64)
    n_levels = len(f_vals)
    n_classes = len(t_vals)
    obs_chi2, obs_v, obs_table = _chi2_and_cramers_v(fc, y, n_levels, n_classes)
    max_dev_pp = _max_class_share_dev_pp(obs_table)

    n_perm = max(200, int(n_permutations))
    het_pairs, het_group_units, hom_groups, strategy = _build_permutation_plan(y, u_g, pair_ids=u_p)
    ge_count = 0
    for _ in range(n_perm):
        y_perm = _apply_permutation_plan(y, het_pairs, het_group_units, hom_groups, rng)
        p_chi2, _, _ = _chi2_and_cramers_v(fc, y_perm, n_levels, n_classes)
        if p_chi2 >= obs_chi2 - 1e-12:
            ge_count += 1
    perm_p = float(1 + ge_count) / float(n_perm + 1)

    exact_alias = obs_v >= 0.999 and y.size >= 8
    flagged = bool((perm_p < alpha and obs_v >= max_v) or exact_alias)
    return {
        "scope": scope,
        "target": target_name,
        "factor": factor_name,
        "kind": "categorical",
        "status": "flagged" if flagged else "passed",
        "flagged": flagged,
        "n_samples": n_rows_raw,
        "n_units": int(y.size),
        "pair_deduplicated": bool(dedup_pairs),
        "n_groups": len(set(u_g)),
        "n_levels": n_levels,
        "n_classes": n_classes,
        "chi2": round(obs_chi2, 4),
        "cramers_v": round(obs_v, 4),
        "max_dev_pp": round(max_dev_pp, 3),
        "perm_p_value": round(perm_p, 6),
        "n_permutations": n_perm,
        "permutation_strategy": strategy,
        "exact_alias": bool(exact_alias),
        "contingency": _format_contingency_table(obs_table, f_vals, t_vals, blind=blind),
    }


def _evaluate_luma_crosstab(
    scope: str,
    target_name: str,
    rows: Sequence[PreparedRecord],
    raw_targets: Sequence[str],
    luma_vals: Sequence[float],
    *,
    min_samples: int,
    n_permutations: int,
    alpha: float,
    max_v: float,
    max_r: float,
    blind: bool,
    rng: np.random.Generator,
) -> dict[str, Any]:
    n_rows_raw = len(rows)
    t_vals = sorted(set(raw_targets))
    if len(t_vals) < 2:
        return {
            "scope": scope,
            "target": target_name,
            "factor": "mean_luma",
            "kind": "continuous",
            "status": "skipped_single_level",
            "flagged": False,
            "n_samples": n_rows_raw,
            "n_classes": len(t_vals),
        }
    if n_rows_raw < min_samples:
        return {
            "scope": scope,
            "target": target_name,
            "factor": "mean_luma",
            "kind": "continuous",
            "status": "skipped_underpowered",
            "flagged": False,
            "n_samples": n_rows_raw,
            "n_classes": len(t_vals),
        }

    x = np.asarray(luma_vals, dtype=np.float64)
    if float(np.std(x)) <= 1e-12:
        return {
            "scope": scope,
            "target": target_name,
            "factor": "mean_luma",
            "kind": "continuous",
            "status": "skipped_constant",
            "flagged": False,
            "n_samples": n_rows_raw,
            "n_classes": len(t_vals),
        }

    t2i = {c: i for i, c in enumerate(t_vals)}
    y = np.asarray([t2i[t] for t in raw_targets], dtype=np.int64)
    groups = [r.group_id for r in rows]
    pair_ids = [r.pair_id for r in rows]
    n_classes = len(t_vals)

    q_points = [1.0 / 3.0, 2.0 / 3.0] if n_rows_raw >= 18 else [0.5]
    edges = np.unique(np.quantile(x, q_points))
    # Keep only interior edges so every bin is non-empty when x has ties at endpoints.
    edges = edges[(edges > float(np.min(x))) & (edges < float(np.max(x)))]
    if edges.size == 0:
        edges = np.asarray([float(np.median(x))], dtype=np.float64)
    bins = np.searchsorted(edges, x, side="right").astype(np.int64)
    uniq_bins, bin_codes = np.unique(bins, return_inverse=True)
    n_bins = int(uniq_bins.size)
    if n_bins == 3:
        bin_labels = ["q1_low", "q2_mid", "q3_high"]
    elif n_bins == 2:
        bin_labels = ["q1_low", "q2_high"]
    else:
        bin_labels = [f"q{i + 1}" for i in range(n_bins)]

    obs_chi2, obs_v, obs_table = _chi2_and_cramers_v(bin_codes, y, n_bins, n_classes)
    max_dev_pp = _max_class_share_dev_pp(obs_table)
    obs_eta, obs_r = _correlation_ratio_and_r(x, y, n_classes)

    n_perm = max(200, int(n_permutations))
    het_pairs, het_group_units, hom_groups, strategy = _build_permutation_plan(y, groups, pair_ids=pair_ids)
    ge_eta = 0
    ge_chi2 = 0
    for _ in range(n_perm):
        y_perm = _apply_permutation_plan(y, het_pairs, het_group_units, hom_groups, rng)
        p_eta, _ = _correlation_ratio_and_r(x, y_perm, n_classes)
        if p_eta >= obs_eta - 1e-12:
            ge_eta += 1
        if n_bins >= 2:
            p_chi2, _, _ = _chi2_and_cramers_v(bin_codes, y_perm, n_bins, n_classes)
            if p_chi2 >= obs_chi2 - 1e-12:
                ge_chi2 += 1
    perm_p_eta = float(1 + ge_eta) / float(n_perm + 1)
    perm_p_chi2 = float(1 + ge_chi2) / float(n_perm + 1) if n_bins >= 2 else 1.0
    perm_p = min(perm_p_eta, perm_p_chi2)

    flagged = bool(
        (perm_p_eta < alpha and obs_eta >= max_r) or (n_bins >= 2 and perm_p_chi2 < alpha and obs_v >= max_v)
    )

    class_order = sorted(range(n_classes), key=lambda c: -int(np.sum(y == c))) if blind else list(range(n_classes))
    per_class_stats: dict[str, dict[str, float | int]] = {}
    for ci, c in enumerate(class_order):
        vals_c = x[y == c]
        ckey = f"class_{ci}" if blind else t_vals[c]
        per_class_stats[ckey] = {
            "n": int(vals_c.size),
            "mean": round(float(np.mean(vals_c)), 5),
            "std": round(float(np.std(vals_c)), 5),
        }

    return {
        "scope": scope,
        "target": target_name,
        "factor": "mean_luma",
        "kind": "continuous",
        "status": "flagged" if flagged else "passed",
        "flagged": flagged,
        "n_samples": n_rows_raw,
        "n_groups": len(set(groups)),
        "n_bins": n_bins,
        "n_classes": n_classes,
        "eta": round(obs_eta, 4),
        "point_biserial_r": round(obs_r, 4) if obs_r is not None else None,
        "chi2": round(obs_chi2, 4),
        "cramers_v": round(obs_v, 4),
        "max_dev_pp": round(max_dev_pp, 3),
        "perm_p_value": round(perm_p, 6),
        "perm_p_eta": round(perm_p_eta, 6),
        "perm_p_chi2": round(perm_p_chi2, 6),
        "n_permutations": n_perm,
        "permutation_strategy": strategy,
        "per_class_stats": per_class_stats,
        "contingency": _format_contingency_table(
            obs_table,
            bin_labels,
            t_vals,
            blind=blind,
            preserve_row_order=True,
        ),
    }


def _run_scope_crosstabs(
    scope: str,
    scope_recs: Sequence[PreparedRecord],
    *,
    min_samples: int,
    n_permutations: int,
    alpha: float,
    max_v: float,
    max_r: float,
    blind: bool,
    seed: int,
) -> list[dict[str, Any]]:
    """Run balance cross-tabulations for one stratum or cross-mode `(task, intent, num_images)` pool."""
    results: list[dict[str, Any]] = []
    target_specs: list[tuple[str, tuple[str, ...]]] = [
        ("semantic_answer", CROSSTAB_CATEGORICAL_FACTORS),
        ("abstention", CROSSTAB_CATEGORICAL_FACTORS),
        ("next_action", CROSSTAB_CATEGORICAL_FACTORS),
        ("obj_a_eq_left_in_f2", ("template_id", "prompt_profile", "mode")),
    ]
    for target_name, cat_factors in target_specs:
        for factor_name in cat_factors:
            rows_f: list[PreparedRecord] = []
            t_f: list[str] = []
            v_f: list[str] = []
            for r in scope_recs:
                fval = r.crosstab_factors.get(factor_name)
                if fval is None:
                    continue
                if target_name == "semantic_answer":
                    tval = r.semantic_answer
                elif target_name == "abstention":
                    tval = None if r.abstention is None else ("abstain" if r.abstention == 1 else "answerable")
                elif target_name == "next_action":
                    tval = r.next_action
                else:
                    tval = r.crosstab_factors.get("obj_a_eq_left_in_f2")
                if tval is None:
                    continue
                rows_f.append(r)
                t_f.append(tval)
                v_f.append(fval)
            if not rows_f:
                continue
            ct_rng = np.random.default_rng(_stable_subseed(seed, f"ct:{scope}:{target_name}:{factor_name}"))
            results.append(
                _evaluate_categorical_crosstab(
                    scope,
                    target_name,
                    factor_name,
                    rows_f,
                    t_f,
                    v_f,
                    min_samples=min_samples,
                    n_permutations=n_permutations,
                    alpha=alpha,
                    max_v=max_v,
                    blind=blind,
                    rng=ct_rng,
                )
            )

        rows_l: list[PreparedRecord] = []
        t_l: list[str] = []
        x_l: list[float] = []
        for r in scope_recs:
            if r.crosstab_mean_luma is None:
                continue
            if target_name == "semantic_answer":
                tval = r.semantic_answer
            elif target_name == "abstention":
                tval = None if r.abstention is None else ("abstain" if r.abstention == 1 else "answerable")
            elif target_name == "next_action":
                tval = r.next_action
            else:
                tval = r.crosstab_factors.get("obj_a_eq_left_in_f2")
            if tval is None:
                continue
            rows_l.append(r)
            t_l.append(tval)
            x_l.append(r.crosstab_mean_luma)
        if rows_l:
            ct_rng = np.random.default_rng(_stable_subseed(seed, f"ct:{scope}:{target_name}:mean_luma"))
            results.append(
                _evaluate_luma_crosstab(
                    scope,
                    target_name,
                    rows_l,
                    t_l,
                    x_l,
                    min_samples=min_samples,
                    n_permutations=n_permutations,
                    alpha=alpha,
                    max_v=max_v,
                    max_r=max_r,
                    blind=blind,
                    rng=ct_rng,
                )
            )
    return results


def _evaluate_model_cv(
    model_kind: str,
    designs: Sequence[FoldDesign],
    y: np.ndarray,
    groups: Sequence[str],
    n_classes: int,
    *,
    pair_ids: Sequence[str | None] | None = None,
    n_permutations: int,
    n_boot: int,
    n_trees: int,
    tree_max_depth: int,
    tree_min_leaf: int,
    max_ub95_pp: float,
    blind: bool = False,
    rng: np.random.Generator,
) -> dict[str, Any]:
    n = y.size
    all_idx = np.arange(n, dtype=np.int64)

    def _run_once(y_vec: np.ndarray, collect_imp: bool) -> tuple[np.ndarray, dict[str, float]]:
        oof = np.empty(n, dtype=np.int64)
        imp_acc: dict[str, float] = defaultdict(float)
        for fd in designs:
            mask = np.ones(n, dtype=bool)
            mask[fd.val_indices] = False
            tr_idx = all_idx[mask]
            y_tr = y_vec[tr_idx]
            if model_kind == "linear":
                preds, imp = _fit_predict_l2_logistic(fd.x_train, y_tr, fd.x_val, n_classes)
            elif model_kind == "tree":
                preds, imp = _fit_predict_bagged_trees(
                    fd.x_train_bins,
                    y_tr,
                    fd.x_val_bins,
                    n_classes,
                    n_trees=n_trees,
                    max_depth=tree_max_depth,
                    min_leaf=tree_min_leaf,
                    rng=rng,
                )
            else:  # pragma: no cover - defensive
                raise ValueError(f"Unknown model_kind: {model_kind}")
            oof[fd.val_indices] = preds
            if collect_imp:
                for fname, fscore in zip(fd.feature_names, imp, strict=True):
                    if fscore > 0.0:
                        imp_acc[fname] += float(fscore) / float(len(designs))
        return oof, imp_acc

    oof_obs, imp_map = _run_once(y, collect_imp=not blind)
    obs_correct = (oof_obs == y).astype(np.float64)
    obs_acc = float(np.mean(obs_correct))
    obs_bal_acc = _balanced_accuracy(y, oof_obs, n_classes)

    het_pairs, het_group_units, hom_groups, perm_strategy = _build_permutation_plan(y, groups, pair_ids=pair_ids)
    perm_accs = np.empty(max(1, n_permutations), dtype=np.float64)
    perm_item_hit_sum = np.zeros(n, dtype=np.float64)
    for b in range(max(1, n_permutations)):
        y_perm = _apply_permutation_plan(y, het_pairs, het_group_units, hom_groups, rng)
        oof_perm, _ = _run_once(y_perm, collect_imp=False)
        perm_accs[b] = float(np.mean(oof_perm == y_perm))
        perm_item_hit_sum += (oof_perm == y).astype(np.float64)

    perm_mean = float(np.mean(perm_accs))
    perm_std = float(np.std(perm_accs))
    perm_q05 = float(np.percentile(perm_accs, 5.0))
    perm_p_value = float(1 + int(np.sum(perm_accs >= obs_acc))) / float(perm_accs.size + 1)
    perm_item_true_hit = perm_item_hit_sum / float(perm_accs.size)

    delta_pp, ci95_low_pp, one_sided_ub95_pp, ci95_high_pp = _scene_clustered_excess_ci(
        obs_correct=obs_correct,
        perm_item_true_hit=perm_item_true_hit,
        perm_null_mean=perm_mean,
        groups=groups,
        n_boot=n_boot,
        rng=rng,
    )

    maj_acc = float(np.max(np.bincount(y, minlength=n_classes))) / float(n)
    n_unique_groups = max(len(set(groups)), 1)
    min_binom_hw_pp = 1.959964 * math.sqrt(max(perm_mean * (1.0 - perm_mean), 0.0) / float(n_unique_groups)) * 100.0
    top_features = (
        []
        if blind
        else [
            {"feature": k, "importance": round(v, 6)}
            for k, v in sorted(imp_map.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        ]
    )

    passed = ci95_high_pp <= max_ub95_pp
    return {
        "model": model_kind,
        "passed": bool(passed),
        "threshold_max_ub95_pp": round(max_ub95_pp, 4),
        "obs_acc_pct": round(obs_acc * 100.0, 3),
        "obs_balanced_acc_pct": round(obs_bal_acc * 100.0, 3),
        "majority_baseline_acc_pct": round(maj_acc * 100.0, 3),
        "perm_mean_acc_pct": round(perm_mean * 100.0, 3),
        "perm_std_acc_pct": round(perm_std * 100.0, 3),
        "perm_p_value": round(perm_p_value, 6),
        "delta_pp": round(delta_pp, 3),
        "delta_vs_perm_q05_pp": round((obs_acc - perm_q05) * 100.0, 3),
        "ci95_low_pp": round(ci95_low_pp, 3),
        "one_sided_ub95_pp": round(one_sided_ub95_pp, 3),
        "ub95_pp": round(ci95_high_pp, 3),
        "group_level_ci95_halfwidth_pp": round(min_binom_hw_pp, 3),
        "statistically_significant_p05": bool(perm_p_value < 0.05 and delta_pp > 0.0),
        "permutation_strategy": perm_strategy,
        "n_permutations": int(perm_accs.size),
        "n_boot": int(n_boot),
        "top_features": top_features,
    }


def _stable_subseed(base_seed: int, label: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**32 - 1)


def run_nuisance_audit(
    records: Sequence[dict[str, Any]],
    *,
    group_key: str = "scene_id",
    feature_mode: str = "combined",
    max_ub95_pp: float = DEFAULT_MAX_UB95_PP,
    n_folds: int = DEFAULT_N_FOLDS,
    n_permutations: int = DEFAULT_N_PERMUTATIONS,
    n_boot: int = DEFAULT_N_BOOT,
    n_trees: int = DEFAULT_N_TREES,
    tree_max_depth: int = DEFAULT_TREE_MAX_DEPTH,
    tree_min_leaf: int = DEFAULT_TREE_MIN_LEAF,
    min_samples: int = DEFAULT_MIN_SAMPLES,
    min_groups: int = DEFAULT_MIN_GROUPS,
    seed: int = DEFAULT_SEED,
    image_root: Path | None = None,
    include_image_stats: bool = False,
    fail_on_underpowered: bool = False,
    fail_on_single_class: bool = False,
    allow_empty_eval: bool = False,
    blind: bool = False,
    check_crosstabs: bool = False,
    crosstab_alpha: float = DEFAULT_CROSSTAB_ALPHA,
    crosstab_max_v: float = DEFAULT_CROSSTAB_MAX_V,
    crosstab_max_r: float = DEFAULT_CROSSTAB_MAX_R,
) -> dict[str, Any]:
    """Run stratified `(task, intent, format, num_images)` scene-grouped CV nuisance audit."""
    if feature_mode not in {"combined", "nuisance_only", "text_only"}:
        raise ValueError(f"Unsupported feature_mode: {feature_mode}")
    if group_key not in {"scene_id", "family_id", "real_scene_id"}:
        raise ValueError(f"Unsupported group_key: {group_key}")
    if max_ub95_pp < 0.0:
        raise ValueError("max_ub95_pp must be non-negative.")

    image_stat_cache: dict[Path, dict[str, float] | None] = {}
    prepared = [
        prepare_record(
            rec,
            idx,
            group_key=group_key,
            image_root=image_root,
            include_image_stats=include_image_stats,
            image_stat_cache=image_stat_cache,
        )
        for idx, rec in enumerate(records)
    ]

    by_stratum: dict[tuple[str, str, str, int], list[PreparedRecord]] = defaultdict(list)
    by_intent_pool: dict[tuple[str, str, int], list[PreparedRecord]] = defaultdict(list)
    for pr in prepared:
        by_stratum[pr.stratum].append(pr)
        by_intent_pool[(pr.stratum[0], pr.stratum[1], pr.stratum[3])].append(pr)

    strata_reports: list[dict[str, Any]] = []
    failed_cells: list[dict[str, Any]] = []
    single_class_cells: list[dict[str, Any]] = []
    underpowered_cells: list[str] = []
    underpowered_cell_details: list[dict[str, Any]] = []
    crosstabs: list[dict[str, Any]] = []
    evaluable_cell_count = 0
    worst_ub95_pp: float | None = None

    for stratum in sorted(by_stratum.keys()):
        s_recs = by_stratum[stratum]
        stratum_label = f"{stratum[0]}|{stratum[1]}|{stratum[2]}|img={stratum[3]}"
        s_groups = {r.group_id for r in s_recs}
        stratum_entry: dict[str, Any] = {
            "stratum_key": stratum_label,
            "task": stratum[0],
            "intent": stratum[1],
            "format": stratum[2],
            "num_images": stratum[3],
            "n_records": len(s_recs),
            "n_groups": len(s_groups),
            "targets": {},
        }

        for target_name in ("semantic_answer", "abstention", "next_action"):
            valid_recs: list[PreparedRecord] = []
            raw_labels: list[str] = []
            for r in s_recs:
                if target_name == "semantic_answer" and r.semantic_answer is not None:
                    valid_recs.append(r)
                    raw_labels.append(r.semantic_answer)
                elif target_name == "abstention" and r.abstention is not None:
                    valid_recs.append(r)
                    raw_labels.append("abstain" if r.abstention == 1 else "answerable")
                elif target_name == "next_action" and r.next_action is not None:
                    valid_recs.append(r)
                    raw_labels.append(r.next_action)

            if target_name == "next_action" and not valid_recs:
                stratum_entry["targets"][target_name] = {
                    "status": "skipped_absent",
                    "reason": "no records contain gold_next / next_action / Next: line",
                    "n_samples": 0,
                    "n_groups": 0,
                    "n_classes": 0,
                    "class_counts": {},
                }
                continue

            label_counts = dict(sorted(Counter(raw_labels).items()))
            display_counts = _format_class_counts(label_counts, blind=blind)
            unique_groups = {r.group_id for r in valid_recs}
            cell_id = f"{stratum_label}::{target_name}"

            if len(label_counts) < 2:
                reason = (
                    f"n_classes={len(label_counts)} (min 2), n_samples={len(valid_recs)}, "
                    f"n_groups={len(unique_groups)}"
                )
                single_class_cells.append(
                    {
                        "cell_id": cell_id,
                        "stratum": stratum_label,
                        "target": target_name,
                        "reason": reason,
                        "n_samples": len(valid_recs),
                        "n_groups": len(unique_groups),
                        "n_classes": len(label_counts),
                        "class_counts": display_counts,
                    }
                )
                stratum_entry["targets"][target_name] = {
                    "status": "skipped_single_class",
                    "reason": reason,
                    "n_samples": len(valid_recs),
                    "n_groups": len(unique_groups),
                    "n_classes": len(label_counts),
                    "class_counts": display_counts,
                }
                continue

            if len(valid_recs) < min_samples or len(unique_groups) < max(2, min_groups):
                reason = (
                    f"n_samples={len(valid_recs)} (min {min_samples}), "
                    f"n_groups={len(unique_groups)} (min {max(2, min_groups)})"
                )
                underpowered_cells.append(f"{cell_id} ({reason})")
                underpowered_cell_details.append(
                    {
                        "cell_id": cell_id,
                        "stratum": stratum_label,
                        "target": target_name,
                        "reason": reason,
                        "n_samples": len(valid_recs),
                        "n_groups": len(unique_groups),
                        "n_classes": len(label_counts),
                        "class_counts": display_counts,
                    }
                )
                stratum_entry["targets"][target_name] = {
                    "status": "skipped_underpowered",
                    "reason": reason,
                    "n_samples": len(valid_recs),
                    "n_groups": len(unique_groups),
                    "n_classes": len(label_counts),
                    "class_counts": display_counts,
                }
                continue

            classes = sorted(label_counts.keys())
            cls_to_id = {c: i for i, c in enumerate(classes)}
            y = np.asarray([cls_to_id[lbl] for lbl in raw_labels], dtype=np.int64)
            groups = [r.group_id for r in valid_recs]
            pair_ids = [r.pair_id for r in valid_recs]

            fold_rng = np.random.default_rng(_stable_subseed(seed, f"{cell_id}:folds"))
            folds = make_stratified_group_folds(groups, y, n_folds=n_folds, rng=fold_rng)
            designs = build_fold_designs(valid_recs, folds, feature_mode=feature_mode)

            model_results: dict[str, dict[str, Any]] = {}
            cell_passed = True
            for model_kind in ("linear", "tree"):
                m_rng = np.random.default_rng(_stable_subseed(seed, f"{cell_id}:{model_kind}"))
                res = _evaluate_model_cv(
                    model_kind,
                    designs,
                    y,
                    groups,
                    len(classes),
                    pair_ids=pair_ids,
                    n_permutations=n_permutations,
                    n_boot=n_boot,
                    n_trees=n_trees,
                    tree_max_depth=tree_max_depth,
                    tree_min_leaf=tree_min_leaf,
                    max_ub95_pp=max_ub95_pp,
                    blind=blind,
                    rng=m_rng,
                )
                model_results[model_kind] = res
                evaluable_cell_count += 1
                ub = float(res["ub95_pp"])
                if worst_ub95_pp is None or ub > worst_ub95_pp:
                    worst_ub95_pp = ub
                if not res["passed"]:
                    cell_passed = False
                    failed_cells.append(
                        {
                            "stratum": stratum_label,
                            "target": target_name,
                            "model": model_kind,
                            "obs_acc_pct": res["obs_acc_pct"],
                            "perm_mean_acc_pct": res["perm_mean_acc_pct"],
                            "delta_pp": res["delta_pp"],
                            "ub95_pp": res["ub95_pp"],
                            "threshold_max_ub95_pp": max_ub95_pp,
                            "perm_p_value": res["perm_p_value"],
                            "top_features": [] if blind else res["top_features"][:5],
                        }
                    )

            stratum_entry["targets"][target_name] = {
                "status": "passed" if cell_passed else "failed",
                "passed": bool(cell_passed),
                "n_samples": len(valid_recs),
                "n_groups": len(unique_groups),
                "n_classes": len(label_counts),
                "n_folds": len(folds),
                "n_features_mean": round(float(np.mean([len(fd.feature_names) for fd in designs])), 2),
                "class_counts": display_counts,
                "models": model_results,
            }

        if check_crosstabs:
            crosstabs.extend(
                _run_scope_crosstabs(
                    stratum_label,
                    s_recs,
                    min_samples=min_samples,
                    n_permutations=n_permutations,
                    alpha=crosstab_alpha,
                    max_v=crosstab_max_v,
                    max_r=crosstab_max_r,
                    blind=blind,
                    seed=seed,
                )
            )

        strata_reports.append(stratum_entry)

    if check_crosstabs:
        for pool_key in sorted(by_intent_pool.keys()):
            pool_recs = by_intent_pool[pool_key]
            distinct_formats = {r.stratum[2] for r in pool_recs}
            if len(distinct_formats) < 2:
                continue
            pool_label = f"pool:{pool_key[0]}|{pool_key[1]}|*|img={pool_key[2]}"
            crosstabs.extend(
                _run_scope_crosstabs(
                    pool_label,
                    pool_recs,
                    min_samples=min_samples,
                    n_permutations=n_permutations,
                    alpha=crosstab_alpha,
                    max_v=crosstab_max_v,
                    max_r=crosstab_max_r,
                    blind=blind,
                    seed=seed,
                )
            )

    crosstab_alerts = [ct for ct in crosstabs if ct.get("flagged")]
    crosstab_evaluated = sum(1 for ct in crosstabs if ct.get("status") in {"passed", "flagged"})
    crosstab_passed: bool | None = (len(crosstab_alerts) == 0) if check_crosstabs else None

    empty_failure = evaluable_cell_count == 0 and not allow_empty_eval
    underpowered_failure = bool(underpowered_cells) and fail_on_underpowered
    single_class_failure = bool(single_class_cells) and fail_on_single_class
    crosstab_failure = bool(crosstab_alerts) and check_crosstabs
    passed = (
        (len(failed_cells) == 0)
        and (not empty_failure)
        and (not underpowered_failure)
        and (not single_class_failure)
        and (not crosstab_failure)
    )

    failure_reasons: list[str] = []
    if failed_cells:
        failure_reasons.append(f"{len(failed_cells)} model cell(s) exceeded ub95_pp <= +{max_ub95_pp:.2f} pp")
    if empty_failure:
        failure_reasons.append("0 evaluable (stratum, target, model) cells (all single-class or underpowered)")
    if underpowered_failure:
        failure_reasons.append(f"{len(underpowered_cells)} underpowered cell(s) with --fail-on-underpowered")
    if single_class_failure:
        failure_reasons.append(f"{len(single_class_cells)} single-class cell(s) with --fail-on-single-class")
    if crosstab_failure:
        failure_reasons.append(f"{len(crosstab_alerts)} crosstab balance check(s) flagged imbalance/aliasing")

    return {
        "schema_version": SCHEMA_VERSION,
        "blind_mode": bool(blind),
        "passed": bool(passed),
        "failure_reasons": failure_reasons,
        "config": {
            "group_key": group_key,
            "feature_mode": feature_mode,
            "max_ub95_pp": max_ub95_pp,
            "n_folds": n_folds,
            "n_permutations": n_permutations,
            "n_boot": n_boot,
            "n_trees": n_trees,
            "tree_max_depth": tree_max_depth,
            "tree_min_leaf": tree_min_leaf,
            "min_samples": min_samples,
            "min_groups": min_groups,
            "seed": seed,
            "include_image_stats": bool(include_image_stats),
            "fail_on_underpowered": bool(fail_on_underpowered),
            "fail_on_single_class": bool(fail_on_single_class),
            "allow_empty_eval": bool(allow_empty_eval),
            "blind": bool(blind),
            "check_crosstabs": bool(check_crosstabs),
            "crosstab_alpha": float(crosstab_alpha),
            "crosstab_max_v": float(crosstab_max_v),
            "crosstab_max_r": float(crosstab_max_r),
        },
        "summary": {
            "total_records": len(prepared),
            "total_strata": len(strata_reports),
            "evaluable_model_cells": evaluable_cell_count,
            "failed_model_cells": len(failed_cells),
            "single_class_cells": len(single_class_cells),
            "underpowered_cells": len(underpowered_cells),
            "crosstab_checks_evaluated": crosstab_evaluated,
            "crosstab_alerts": len(crosstab_alerts),
            "crosstab_passed": crosstab_passed,
            "worst_ub95_pp": round(worst_ub95_pp, 3) if worst_ub95_pp is not None else None,
        },
        "failed_cells": failed_cells,
        "single_class_cells": single_class_cells,
        "underpowered_cells": underpowered_cells,
        "underpowered_cell_details": underpowered_cell_details,
        "crosstab_alerts": crosstab_alerts,
        "crosstabs": crosstabs,
        "strata": strata_reports,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `nuisance_audit.py`."""
    parser = argparse.ArgumentParser(
        description=(
            "Stratified `(task, intent, format, num_images)`, `scene_id`-grouped CV nuisance & "
            "question-only shortcut auditor (linear + tree models; gate: 95% UB <= +5.0 pp)."
        )
    )
    parser.add_argument("--inputs", nargs="+", required=True, help="One or more .jsonl files or run directories.")
    parser.add_argument("--output-json", default="", help="Optional path to write full JSON audit report.")
    parser.add_argument("--group-key", choices=("scene_id", "family_id", "real_scene_id"), default="scene_id")
    parser.add_argument("--feature-mode", choices=("combined", "nuisance_only", "text_only"), default="combined")
    parser.add_argument("--max-ub95-pp", type=float, default=DEFAULT_MAX_UB95_PP)
    parser.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    parser.add_argument("--n-permutations", type=int, default=DEFAULT_N_PERMUTATIONS)
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--n-trees", type=int, default=DEFAULT_N_TREES)
    parser.add_argument("--tree-max-depth", type=int, default=DEFAULT_TREE_MAX_DEPTH)
    parser.add_argument("--tree-min-leaf", type=int, default=DEFAULT_TREE_MIN_LEAF)
    parser.add_argument("--min-samples", type=int, default=DEFAULT_MIN_SAMPLES)
    parser.add_argument("--min-groups", type=int, default=DEFAULT_MIN_GROUPS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--image-root", default="", help="Optional base dir to resolve relative image paths.")
    parser.add_argument(
        "--include-image-stats",
        action="store_true",
        help="Also compute low-res brightness/std/edge-energy nuisances for existing images under --image-root.",
    )
    parser.add_argument("--fail-on-underpowered", action="store_true")
    parser.add_argument("--fail-on-single-class", action="store_true")
    parser.add_argument("--allow-empty-eval", action="store_true")
    parser.add_argument(
        "--blind",
        action="store_true",
        help=(
            "Sealed-panel zero-leakage mode: emit aggregate metrics/counts only, stripping all "
            "`top_features`, raw text tokens, class label names, and categorical level strings."
        ),
    )
    parser.add_argument(
        "--check-crosstabs",
        action="store_true",
        help=(
            "Verify label balance (and `obj_a_eq_left_in_f2` factor independence when present) "
            "against `template_id`, `prompt_profile`, `mode`, `mean_luma`, and `obj_a_eq_left_in_f2`."
        ),
    )
    parser.add_argument("--crosstab-alpha", type=float, default=DEFAULT_CROSSTAB_ALPHA)
    parser.add_argument("--crosstab-max-v", type=float, default=DEFAULT_CROSSTAB_MAX_V)
    parser.add_argument("--crosstab-max-r", type=float, default=DEFAULT_CROSSTAB_MAX_R)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 on pass, 1 on audit failure / error."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        records = load_jsonl_records(args.inputs)
        image_root = Path(args.image_root) if args.image_root else None
        report = run_nuisance_audit(
            records,
            group_key=args.group_key,
            feature_mode=args.feature_mode,
            max_ub95_pp=float(args.max_ub95_pp),
            n_folds=int(args.n_folds),
            n_permutations=int(args.n_permutations),
            n_boot=int(args.n_boot),
            n_trees=int(args.n_trees),
            tree_max_depth=int(args.tree_max_depth),
            tree_min_leaf=int(args.tree_min_leaf),
            min_samples=int(args.min_samples),
            min_groups=int(args.min_groups),
            seed=int(args.seed),
            image_root=image_root,
            include_image_stats=bool(args.include_image_stats),
            fail_on_underpowered=bool(args.fail_on_underpowered),
            fail_on_single_class=bool(args.fail_on_single_class),
            allow_empty_eval=bool(args.allow_empty_eval),
            blind=bool(args.blind),
            check_crosstabs=bool(args.check_crosstabs),
            crosstab_alpha=float(args.crosstab_alpha),
            crosstab_max_v=float(args.crosstab_max_v),
            crosstab_max_r=float(args.crosstab_max_r),
        )
    except Exception as exc:
        if args.blind:
            sys.stderr.write(f"ERROR: {type(exc).__name__}\n")
        else:
            sys.stderr.write(f"ERROR: {exc}\n")
        return 1

    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8", newline="\n")
    sys.stdout.write(rendered)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
