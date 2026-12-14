#!/usr/bin/env python3
"""Assemble Gemma-TRACE v4.5-Lean Pilot-2000 / Full-8000 HF DatasetDict + SynthDev300 eval fixture.

Combines certified spatial rows (default T1 40% / T2 25% / T3 35%, CLI-adjustable after Probe-20)
plus 20% concise General Replay rows into strictly family_id/scene_id-disjoint splits:
  - train:        2,000 rows (pilot) / 8,000 rows (full)
  - test:         300 rows (SynthDev300 certified held-out spatial families)
  - eval fixture: synth_dev_300.jsonl + synth_dev_300_images/ ready for eval_v45_lean.py

Hard fail-closed invariants enforced offline:
  1. Expanded token budget <= max_length (3072), counting 560 soft vision tokens per image.
  2. Strict zero family_id and zero scene_id overlap across train vs SynthDev300 vs external eval sets.
  3. Exact SHA-256 AND 64-bit perceptual dHash deduplication against external eval JSONLs and cross-split.
  4. Exact supervised completion token share logged per slice with hard assertions:
     spatial_token_share >= 0.50 and replay_token_share <= 0.35.
  5. Writes provenance_manifest.json documenting all counts, shares, hashes, and filter statistics.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import math
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, DatasetDict, Features, Sequence, Value
from datasets import Image as HFImage
from PIL import Image, ImageOps
from tokenizers import Tokenizer

try:
    from gemma_trace.eval.eval_trace import P1_SYSTEM_PROMPT_INSPECT, P1_SYSTEM_PROMPT_MCQ
    from gemma_trace.factory.asset_catalog_v5 import asset_family_id as _catalog_asset_family_id
    from gemma_trace.train.build_concise_replay import (
        DEFAULT_MAX_COMPLETION_TOKENS,
        REPLAY_SLICES,
        build_concise_replay_rows,
        contains_spatial_terms,
        count_completion_tokens,
        validate_vqa_source,
    )
except ModuleNotFoundError:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from gemma_trace.eval.eval_trace import P1_SYSTEM_PROMPT_INSPECT, P1_SYSTEM_PROMPT_MCQ
    from gemma_trace.factory.asset_catalog_v5 import asset_family_id as _catalog_asset_family_id
    from gemma_trace.train.build_concise_replay import (
        DEFAULT_MAX_COMPLETION_TOKENS,
        REPLAY_SLICES,
        build_concise_replay_rows,
        contains_spatial_terms,
        count_completion_tokens,
        validate_vqa_source,
    )

TASK_FAMILIES: tuple[str, ...] = ("T1", "T2", "T3")
DEFAULT_T1_RATIO = 0.40
DEFAULT_T2_RATIO = 0.25
DEFAULT_T3_RATIO = 0.35
DEFAULT_REPLAY_RATIO = 0.20
DEFAULT_TRAIN_SIZE = 2000
DEFAULT_DEV_SIZE = 300
DEFAULT_MAX_LENGTH = 3072
DEFAULT_SOFT_TOKENS_PER_IMAGE = 560
DEFAULT_PHASH_MAX_HAMMING = 8
DEFAULT_MIN_SPATIAL_TOKEN_SHARE = 0.50
DEFAULT_MAX_REPLAY_TOKEN_SHARE = 0.35
DEFAULT_P1_SYSTEM_PROMPT_RATIO = 0.50

_PARTITIONED_ASSET_SLUG_RE = re.compile(
    r"^(?:(?:train|val|synth_val|real_val|cf_synth|cf_real|sealed_test|test)[_-]+)?(?:hero|clutter)_\d+_(.+)$",
    re.IGNORECASE,
)


def _build_dct_matrix(n: int = 32) -> np.ndarray:
    """Build exact orthogonal N x N 1D DCT-II transform matrix in float64 (matching verify_splits.py)."""
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] *= np.sqrt(1.0 / n)
    mat[1:, :] *= np.sqrt(2.0 / n)
    return mat


_DCT32: np.ndarray = _build_dct_matrix(32)

# Exact Section 5.1 2,000-row Pilot deterministic slot table (Arm S vs Arm H zero-confound quotas).
V5_PILOT_2K_BASE_SLOTS: dict[str, int] = {
    "replay": 400,
    "T1_inspect": 416,
    "T1_mcq_bare": 224,
    "T2_inspect": 260,
    "T2_mcq_abstention": 28,
    "T2_mcq_fc": 112,
    "T3_inspect": 364,
    "T3_mcq_abstention": 20,
    "T3_mcq_fc": 176,
}
V5_ARM_H_T2_SYNTH_OVERLAP_2K = 16  # 16 synth + 96 real = 112 total T2 forced-choice
V5_ARM_H_T3_SYNTH_OVERLAP_2K = 16  # 16 synth + 160 real = 176 total T3 forced-choice
VALID_V5_ARMS: tuple[str, ...] = ("S", "H")
SPATIAL_MODES: tuple[str, ...] = ("inspect", "mcq_bare", "mcq_abstention", "short_answer", "yes_no", "open_abstain")
NL_TRANSFER_MODES: frozenset[str] = frozenset({"short_answer", "yes_no", "open_abstain"})
P1_SYSTEM_PROMPT_NL = (
    "Answer concisely in plain English based strictly on visible evidence in the image(s). "
    "Respect the requested reference frame. If the target is occluded or cannot be verified from "
    "the provided photo(s), state clearly that you cannot tell without guessing, and suggest one "
    "helpful camera movement when appropriate."
)

# Overhead for <bos>, <|turn>user\n, <turn|>\n, <|turn>model\n, <turn|>\n, and turn markers.
TEMPLATE_OVERHEAD_TOKENS = 32
EOS_SUPERVISED_TOKENS = 1

_INSPECT_PARSE_RE = re.compile(
    r"^Evidence:\s*(visible|hidden|absent)\r?\n"
    r"Seen:\s*(photo1|photo2|none)\r?\n"
    r"Answer:\s*(yes|no|unknown|left|right)\r?\n"
    r"Next:\s*(left|right|above|behind|none)$",
    re.IGNORECASE,
)
_BARE_MCQ_RE = re.compile(r"^\s*\(([A-D])\)\s*$", re.IGNORECASE)

_TASK_FAMILY_ALIASES: dict[str, str] = {
    "t1": "T1",
    "t1_single_view": "T1",
    "single_view": "T1",
    "t2": "T2",
    "t2_two_view": "T2",
    "two_view": "T2",
    "t3": "T3",
    "t3_frame_switch": "T3",
    "frame_switch": "T3",
}


def load_upright_rgb(img_or_path: Any, base_dir: Path | None = None) -> Image.Image:
    """Apply EXIF orientation transpose BEFORE any pixel read, hash, or serialization."""
    if isinstance(img_or_path, Image.Image):
        return ImageOps.exif_transpose(img_or_path).convert("RGB")
    p = Path(str(img_or_path))
    if not p.is_absolute() and base_dir is not None:
        candidates = [base_dir / p, base_dir.parent / p, base_dir.parent.parent / p]
        p = next((cand for cand in candidates if cand.exists()), base_dir / p)
    with Image.open(p) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def compute_image_sha256(img: Image.Image) -> str:
    """Compute canonical SHA-256 over upright RGB dimensions + raw pixel bytes."""
    upright = ImageOps.exif_transpose(img).convert("RGB")
    h = hashlib.sha256()
    h.update(f"{upright.width}x{upright.height}:".encode())
    h.update(upright.tobytes())
    return h.hexdigest()


def compute_dhash64(img: Image.Image) -> int:
    """Compute a 64-bit horizontal difference perceptual hash (dHash) on an upright grayscale 9x8 thumbnail."""
    upright = ImageOps.exif_transpose(img).convert("L")
    small = upright.resize((9, 8), Image.Resampling.LANCZOS)
    pixels = small.tobytes()
    bits = 0
    bit_idx = 0
    for y in range(8):
        row_off = y * 9
        for x in range(8):
            if pixels[row_off + x + 1] > pixels[row_off + x]:
                bits |= 1 << bit_idx
            bit_idx += 1
    return bits


def compute_dct_phash64(img: Image.Image) -> int:
    """Compute 64-bit DCT pHash matching verify_splits.py (32x32 grayscale -> 2D DCT-II -> top-left 8x8 excl DC)."""
    upright = ImageOps.exif_transpose(img).convert("L")
    small = upright.resize((32, 32), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float64)
    dct_2d = _DCT32 @ arr @ _DCT32.T
    low_freq = dct_2d[:8, :8].ravel()
    ac_coeffs = low_freq[1:]
    median_ac = float(np.median(ac_coeffs))
    bits = 0
    for idx, val in enumerate(ac_coeffs):
        if val > median_ac:
            bits |= 1 << idx
    return bits


def dhash_hamming(h1: int, h2: int) -> int:
    """Return Hamming distance in [0, 64] between two 64-bit perceptual hashes."""
    return (h1 ^ h2).bit_count()


def normalize_task_family(raw: Any) -> str:
    """Normalize spatial task family label into canonical 'T1', 'T2', or 'T3'."""
    key = str(raw or "").strip().lower()
    if key in _TASK_FAMILY_ALIASES:
        return _TASK_FAMILY_ALIASES[key]
    raise ValueError(f"Unsupported spatial task_family={raw!r}; expected T1, T2, or T3")


def estimate_expanded_tokens(
    user_text: str,
    assistant_text: str,
    num_images: int,
    *,
    system_prompt: str | None = None,
    tokenizer: Tokenizer | None = None,
    soft_tokens_per_image: int = DEFAULT_SOFT_TOKENS_PER_IMAGE,
) -> tuple[int, int]:
    """Return (total_expanded_tokens, supervised_completion_tokens) for a single VLM SFT row."""
    sys_toks = (count_completion_tokens(system_prompt, tokenizer) + 6) if system_prompt else 0
    user_toks = count_completion_tokens(user_text, tokenizer)
    comp_toks = count_completion_tokens(assistant_text, tokenizer) + EOS_SUPERVISED_TOKENS
    total_toks = sys_toks + user_toks + comp_toks + TEMPLATE_OVERHEAD_TOKENS + num_images * soft_tokens_per_image
    return total_toks, comp_toks


def _extract_user_assistant_texts(item: dict[str, Any]) -> tuple[str, str]:
    """Extract canonical (user_text, assistant_text) from either Halo messages or flat question/answer keys."""
    msgs = item.get("messages")
    if isinstance(msgs, list) and len(msgs) >= 2:
        user_msg = next((m for m in msgs if m.get("role") == "user"), None)
        asst_msg = next((m for m in reversed(msgs) if m.get("role") == "assistant"), None)
        if user_msg is not None and asst_msg is not None:
            u_content = user_msg.get("content", "")
            if isinstance(u_content, list):
                u_text = "\n".join(str(p.get("text", "")) for p in u_content if p.get("type") == "text").strip()
            else:
                u_text = str(u_content).strip()
            a_content = asst_msg.get("content", "")
            if isinstance(a_content, list):
                a_text = "\n".join(str(p.get("text", "")) for p in a_content if p.get("type") == "text").strip()
            else:
                a_text = str(a_content).strip()
            if u_text and a_text:
                return u_text, a_text

    u_text = str(item.get("question") or item.get("prompt") or item.get("prompt_text") or "").strip()
    a_text = str(item.get("answer") or item.get("answer_text") or item.get("completion") or "").strip()
    if not u_text or not a_text:
        raise ValueError(f"Row {item.get('id')!r} missing user question/prompt or assistant answer")
    return u_text, a_text


def _normalize_spatial_mode(raw_mode: Any, assistant_text: str) -> str:
    val = str(raw_mode or "").strip().lower()
    if val in {"inspect", "inspect_v45", "trace_inspect"}:
        return "inspect"
    if val in {"mcq_bare", "mcq", "bare_mcq", "mode_b_bare"}:
        return "mcq_bare"
    if val in {"mcq_abstention", "mcq_abstain", "abstention_mcq", "bare_mcq_abstention"}:
        return "mcq_abstention"
    if val in {"short_answer", "short", "nl_short_answer", "freeform_short", "open_short"}:
        return "short_answer"
    if val in {"yes_no", "yesno", "binary", "nl_yes_no"}:
        return "yes_no"
    if val in {"open_abstain", "abstain_nl", "nl_abstain", "freeform_abstain", "hidden_abstain"}:
        return "open_abstain"
    if _INSPECT_PARSE_RE.match(assistant_text.strip()):
        return "inspect"
    if _BARE_MCQ_RE.match(assistant_text.strip()):
        return "mcq_bare"
    raise ValueError(f"Unsupported v5/v4.5-Lean spatial mode={raw_mode!r} for answer={assistant_text!r}")


def _extract_nl_fields(item: dict[str, Any], mode: str, assistant_text: str) -> dict[str, Any]:
    """Extract canonical gold metadata for natural-language transfer SFT modes (`short_answer`/`yes_no`/`open_abstain`)."""
    gold_ans = str(
        item.get("gold_answer")
        if item.get("gold_answer") is not None
        else (item.get("semantic_answer") if item.get("semantic_answer") is not None else assistant_text.strip())
    ).strip()
    if not gold_ans:
        raise ValueError(f"Natural-language row {item.get('id')!r} (mode={mode!r}) has empty gold answer")
    is_unans = (
        bool(item["is_unanswerable"])
        if "is_unanswerable" in item and item["is_unanswerable"] is not None
        else (mode == "open_abstain")
    )
    default_expected_type = "hidden_abstain" if mode == "open_abstain" else "spatial_relation"
    expected_type = str(item.get("expected_type") or default_expected_type).strip()
    raw_aliases = item.get("gold_aliases") if item.get("gold_aliases") is not None else item.get("acceptable_answers")
    aliases = [str(a).strip() for a in raw_aliases if str(a).strip()] if isinstance(raw_aliases, list) else []
    witnessed_next = item.get("witnessed_next_view") or item.get("gold_next") or item.get("next_action")
    raw_valid_next = item.get("valid_next")
    valid_next = (
        [str(a).strip().lower() for a in raw_valid_next if str(a).strip()]
        if isinstance(raw_valid_next, list)
        else ([str(witnessed_next).strip().lower()] if witnessed_next else [])
    )
    meta: dict[str, Any] = {
        "gold_answer": gold_ans,
        "expected_type": expected_type,
        "is_unanswerable": is_unans,
    }
    if aliases:
        meta["gold_aliases"] = aliases
    if witnessed_next is not None and str(witnessed_next).strip():
        meta["witnessed_next_view"] = str(witnessed_next).strip().lower()
    if valid_next:
        meta["valid_next"] = valid_next
    return meta


def _extract_inspect_fields(item: dict[str, Any], assistant_text: str) -> dict[str, Any]:
    """Extract canonical Inspect gold fields compatible with eval_v45_lean.load_eval_jsonl."""
    m = _INSPECT_PARSE_RE.match(assistant_text.strip())
    ev = item.get("gold_evidence") or item.get("evidence") or (m.group(1).lower() if m else None)
    seen = item.get("gold_seen") or item.get("seen") or (m.group(2).lower() if m else None)
    ans = item.get("gold_answer") or item.get("inspect_answer") or (m.group(3).lower() if m else None)
    nxt = item.get("gold_next") or item.get("next_action") or (m.group(4).lower() if m else None)
    valid_next = item.get("valid_next")
    if not valid_next and nxt is not None:
        valid_next = [nxt]
    if ev is None or seen is None or ans is None or not valid_next:
        raise ValueError(
            f"Inspect row {item.get('id')!r} missing structured gold fields "
            f"(evidence={ev!r}, seen={seen!r}, answer={ans!r}, valid_next={valid_next!r})"
        )
    return {
        "gold_evidence": str(ev).lower(),
        "gold_seen": str(seen).lower(),
        "gold_answer": str(ans).lower(),
        "gold_next": str(nxt or valid_next[0]).lower(),
        "valid_next": [str(a).lower() for a in valid_next],
        "is_unanswerable": bool(item["is_unanswerable"])
        if "is_unanswerable" in item
        else (str(ev).lower() == "hidden"),
    }


def _extract_mcq_fields(item: dict[str, Any], assistant_text: str) -> dict[str, Any]:
    """Extract canonical Bare MCQ gold fields compatible with eval_v45_lean.load_eval_jsonl."""
    m = _BARE_MCQ_RE.match(assistant_text.strip())
    raw_opt = item.get("gold_option") or (m.group(1).upper() if m else None)
    if raw_opt is None:
        raise ValueError(f"MCQ row {item.get('id')!r} missing gold_option and not bare (<X>): {assistant_text!r}")
    gold_opt = str(raw_opt).strip().strip("()").upper()
    abst_raw = item.get("abstention_option")
    abst_opt = str(abst_raw).strip().strip("()").upper() if abst_raw is not None else None
    is_unans = bool(item.get("is_unanswerable", False))
    return {
        "gold_option": gold_opt,
        "abstention_option": abst_opt,
        "is_unanswerable": is_unans,
    }


def _load_jsonl_files(paths: list[Path]) -> list[tuple[Path, dict[str, Any]]]:
    records: list[tuple[Path, dict[str, Any]]] = []
    expanded: list[Path] = []
    for p in paths:
        if p.is_dir():
            consolidated = p / "records.jsonl"
            if consolidated.exists():
                expanded.append(consolidated)
            else:
                top_level = sorted(fp for fp in p.glob("*.jsonl") if fp.name != "certificates.jsonl")
                if top_level:
                    expanded.extend(top_level)
                elif (p / "families").is_dir():
                    expanded.extend(sorted((p / "families").glob("*/record.jsonl")))
        else:
            expanded.append(p)
    for jsonl_path in expanded:
        with jsonl_path.open("r", encoding="utf-8") as fh:
            for line_no, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                try:
                    records.append((jsonl_path, json.loads(line)))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSON at {jsonl_path}:{line_no}: {exc}") from exc
    return records


def load_eval_dedup_index(eval_jsonl_paths: list[Path]) -> dict[str, Any]:
    """Index exact SHA-256s, 64-bit dHashes, 64-bit DCT pHashes, family_ids, and scene_ids from external eval JSONLs."""
    sha256s: set[str] = set()
    dhashes: list[int] = []
    dct_phashes: list[int] = []
    family_ids: set[str] = set()
    scene_ids: set[str] = set()
    image_count = 0

    for jsonl_path, item in _load_jsonl_files(eval_jsonl_paths):
        base_dir = jsonl_path.parent
        if item.get("family_id"):
            family_ids.add(str(item["family_id"]))
        if item.get("scene_id"):
            scene_ids.add(str(item["scene_id"]))

        refs: list[Any] = []
        raw_imgs = item.get("images")
        if isinstance(raw_imgs, list):
            refs.extend(raw_imgs)
        elif item.get("image"):
            refs.append(item["image"])
        view_imgs = item.get("view_images")
        if isinstance(view_imgs, dict):
            refs.extend(view_imgs.values())

        for ref in refs:
            if not ref:
                continue
            img = load_upright_rgb(ref, base_dir=base_dir)
            sha256s.add(compute_image_sha256(img))
            dhashes.append(compute_dhash64(img))
            dct_phashes.append(compute_dct_phash64(img))
            image_count += 1

    return {
        "sha256s": sha256s,
        "dhashes": dhashes,
        "dct_phashes": dct_phashes,
        "family_ids": family_ids,
        "scene_ids": scene_ids,
        "eval_image_count": image_count,
    }


def _largest_remainder_counts(total: int, weights: dict[str, float]) -> dict[str, int]:
    """Allocate integer counts summing strictly to `total` proportional to normalized `weights`."""
    exact = {k: total * w for k, w in weights.items()}
    floors = {k: math.floor(v) for k, v in exact.items()}
    remainder = total - sum(floors.values())
    order = sorted(weights, key=lambda k: (exact[k] - floors[k], k), reverse=True)
    for k in order[:remainder]:
        floors[k] += 1
    return floors


def _build_halo_messages(
    num_images: int,
    user_text: str,
    assistant_text: str,
    *,
    system_prompt: str | None = None,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    user_content: list[dict[str, Any]] = [{"type": "image"} for _ in range(num_images)]
    user_content.append({"type": "text", "text": user_text})
    messages.append({"role": "user", "content": user_content})
    messages.append({"role": "assistant", "content": [{"type": "text", "text": assistant_text}]})
    return messages


def _p1_system_prompt_for_mode(mode: str) -> str:
    if mode == "inspect":
        return P1_SYSTEM_PROMPT_INSPECT
    if mode in NL_TRANSFER_MODES:
        return P1_SYSTEM_PROMPT_NL
    return P1_SYSTEM_PROMPT_MCQ


_V5_SHARED_SPATIAL_SLOTS: frozenset[str] = frozenset(
    {
        "T1_inspect",
        "T1_mcq_bare",
        "T1_short_answer",
        "T1_yes_no",
        "T1_open_abstain",
        "T1_nl_abstain_pair",
        "T2_inspect",
        "T2_mcq_abstention",
        "T2_open_abstain",
        "T3_inspect",
        "T3_mcq_abstention",
        "T3_open_abstain",
    }
)


def _apply_spatial_prompt_profiles(
    spatial_train_rows: list[dict[str, Any]],
    *,
    p1_ratio: float,
    tokenizer: Tokenizer | None,
    soft_tokens_per_image: int,
    seed: int,
) -> dict[str, Any]:
    """Deterministically assign P0/P1 strictly WITHIN each (task_family, slot_stratum, domain) stratum.

    Operates on **atomic units** (`pair_group_id` when present, else singleton row) so:
      1. Every atomic `pair_group_id` flip pair receives **ONE shared profile (`P0` or `P1`)**, NEVER
         splitting adjacent `_a`/`_b` pair mates across `P0`/`P1` (eliminates `prompt_profile -> label` leak!).
      2. Cross-mode `T1` atomic pairs (`open_abstain` + `yes_no` sharing a `pair_group_id`) are unified into
         one `(tf, f"{tf}_nl_abstain_pair", domain)` cell and receive the identical profile & `P1_SYSTEM_PROMPT_NL`.
      3. Every stratum uses prefix-preserving strided discrepancy over atomic units (bit-identical to legacy
         row-level ordering when no `pair_group_id` is present!) so 100% of shared rows between matched Arm S
         and Arm H — including shared slots, `allow_nl_modes=True` bucketed `profile_slot` strata, and synthetic
         forced-choice overlap prefixes (`T2_mcq_fc`, `T3_mcq_fc`) — get byte-identical `(prompt, target)` SHA-256!
    """
    _ = seed
    if not (0.0 <= p1_ratio <= 1.0):
        raise ValueError(f"p1_system_prompt_ratio must be in [0.0, 1.0], got {p1_ratio}")
    if not spatial_train_rows:
        return {"P0": 0, "P1": 0, "P1_share": 0.0, "pair_group_id_profile_splits": 0}

    # Build ordered atomic units preserving first-occurrence slot order (critical for Arm S/H prefix parity!).
    unit_order: list[str] = []
    unit_members: dict[str, list[int]] = {}
    for idx, row in enumerate(spatial_train_rows):
        ag = _row_atomic_group_id(row)
        ukey = ag if ag is not None else f"solo:{idx}"
        if ukey not in unit_members:
            unit_order.append(ukey)
            unit_members[ukey] = []
        unit_members[ukey].append(idx)

    by_stratum: dict[tuple[str, str, str, str], list[list[int]]] = defaultdict(list)
    for ukey in unit_order:
        members = unit_members[ukey]
        first = spatial_train_rows[members[0]]
        tfs = sorted({str(spatial_train_rows[i]["task_family"]) for i in members})
        tf_key = tfs[0] if len(tfs) == 1 else "+".join(tfs)
        domains = sorted({str(spatial_train_rows[i].get("domain") or "synthetic") for i in members})
        dom_key = domains[0] if len(domains) == 1 else "+".join(domains)
        # Prefer canonical v5 `profile_slot` (set when allow_nl_modes=True maps NL rows into Arm S/H slots!)
        slots = sorted(
            {
                str(
                    spatial_train_rows[i].get("profile_slot")
                    or spatial_train_rows[i].get("slot_stratum")
                    or spatial_train_rows[i]["mode"]
                )
                for i in members
            }
        )
        modes = {str(spatial_train_rows[i]["mode"]) for i in members}
        if len(slots) == 1:
            slot_key = slots[0]
        elif modes == {"open_abstain", "yes_no"}:
            slot_key = f"{tf_key}_nl_abstain_pair"
        else:
            slot_key = str(first.get("profile_slot") or first.get("slot_stratum") or first["mode"])
        # AGY Carbon High (#292): stratify real rows by exact mode (`mcq_bare`/`short_answer`/`yes_no`)
        # so mixed real-anchor modes never confound `mode -> P0/P1`, while keeping synthetic prefix parity intact.
        mode_key = "+".join(sorted(modes)) if dom_key == "real" else "*"
        by_stratum[(tf_key, slot_key, mode_key, dom_key)].append(members)

    p1_index_set: set[int] = set()
    stratum_p1_counts: dict[tuple[str, str, str, str], int] = {}
    stratum_row_counts: dict[tuple[str, str, str, str], int] = {}
    has_real_fc = any(k[3] == "real" and k[1].endswith("_mcq_fc") for k in by_stratum)
    shared_keys: list[tuple[str, str, str, str]] = []
    shared_odd_cands: list[tuple[float, tuple[str, str, str, str], int]] = []
    unshared_odd_promote: list[tuple[float, tuple[str, str, str, str], int]] = []
    unshared_odd_demote: list[tuple[float, tuple[str, str, str, str], int]] = []
    unshared_even_promote: list[tuple[tuple[str, str, str, str], int]] = []
    unshared_even_demote: list[tuple[tuple[str, str, str, str], int]] = []

    for key in sorted(by_stratum):
        units = by_stratum[key]
        flat_indices = [ri for u in units for ri in u]
        n_rows = len(flat_indices)
        stratum_row_counts[key] = n_rows
        cnt = 0
        seen_rows_u = 0
        # Use opposite starting polarity on T3_mcq_fc:synthetic (ceil phase) vs T2_mcq_fc:synthetic (floor phase)
        # identically in BOTH Arm S and Arm H: keeps 100% prefix parity AND cancels odd +/-0.5 deficits!
        # Cumulative-row discrepancy keeps |cnt - p1_ratio * seen_rows_u| <= max_u / 2 for arbitrary mixed
        # atomic unit sizes (e.g. size-4 bundle_A_occ + size-2 bundle_C_sliver + size-1 standard rows).
        use_ceil_phase = key == ("T3", "T3_mcq_fc", "*", "synthetic")
        for u_members in units:
            sz = len(u_members)
            if p1_ratio >= 1.0:
                take_p1 = True
            elif p1_ratio <= 0.0:
                take_p1 = False
            else:
                target_after = (seen_rows_u + sz) * p1_ratio
                err_p1 = abs((cnt + sz) - target_after)
                err_p0 = abs(cnt - target_after)
                take_p1 = (err_p1 <= err_p0 + 1e-12) if use_ceil_phase else (err_p1 + 1e-12 < err_p0)
            if take_p1:
                for ri in u_members:
                    p1_index_set.add(ri)
                cnt += sz
            seen_rows_u += sz
        stratum_p1_counts[key] = cnt
        is_shared_slot = key[1] in _V5_SHARED_SPATIAL_SLOTS and key[3] == "synthetic"
        is_protected_fc_prefix = has_real_fc and key[3] == "synthetic" and key[1].endswith("_mcq_fc")
        if is_shared_slot:
            shared_keys.append(key)

        # Only adjust singleton units (len == 1) so deficit rounding NEVER splits an atomic pair_group_id!
        tail_solo = units[-1][0] if (units and len(units[-1]) == 1) else None
        frac = n_rows * p1_ratio - cnt
        if frac > 1e-9 and tail_solo is not None and tail_solo not in p1_index_set:
            if is_shared_slot:
                shared_odd_cands.append((-frac, key, tail_solo))
            elif not is_protected_fc_prefix:
                unshared_odd_promote.append((-frac, key, tail_solo))
        elif frac < -1e-9 and tail_solo is not None and tail_solo in p1_index_set:
            if not is_shared_slot and not is_protected_fc_prefix:
                unshared_odd_demote.append((frac, key, tail_solo))
        elif not is_shared_slot and not is_protected_fc_prefix and n_rows >= 2:
            # Protect any potential Arm S/H synthetic FC overlap prefix on tiny train_size runs too.
            min_safe_row = 0
            if key[3] == "synthetic" and key[1] == "T2_mcq_fc":
                min_safe_row = max(
                    1, round(n_rows * (V5_ARM_H_T2_SYNTH_OVERLAP_2K / V5_PILOT_2K_BASE_SLOTS["T2_mcq_fc"]))
                )
            elif key[3] == "synthetic" and key[1] == "T3_mcq_fc":
                min_safe_row = max(
                    1, round(n_rows * (V5_ARM_H_T3_SYNTH_OVERLAP_2K / V5_PILOT_2K_BASE_SLOTS["T3_mcq_fc"]))
                )
            safe_solos: list[int] = []
            seen_rows = 0
            for u_members in units:
                if len(u_members) == 1 and seen_rows >= min_safe_row:
                    safe_solos.append(u_members[0])
                seen_rows += len(u_members)
            last_p0 = next((ri for ri in reversed(safe_solos) if ri not in p1_index_set), None)
            last_p1 = next((ri for ri in reversed(safe_solos) if ri in p1_index_set), None)
            if last_p0 is not None:
                unshared_even_promote.append((key, last_p0))
            if last_p1 is not None:
                unshared_even_demote.append((key, last_p1))

    # Resolve rounding across sorted odd shared slots INDEPENDENTLY of unshared strata so Arm S & H never couple!
    if shared_keys and shared_odd_cands:
        shared_total_n = sum(stratum_row_counts[k] for k in shared_keys)
        shared_base_p1 = sum(stratum_p1_counts[k] for k in shared_keys)
        shared_deficit = round(shared_total_n * p1_ratio) - shared_base_p1
        if shared_deficit > 0:
            shared_odd_cands.sort(key=lambda item: (item[0], item[1]))
            for _, key, tail_idx in shared_odd_cands[:shared_deficit]:
                p1_index_set.add(tail_idx)
                stratum_p1_counts[key] += 1

    # Resolve any remaining global deficit strictly inside unshared strata (excluding Arm H synth FC prefixes).
    target_p1 = round(len(spatial_train_rows) * p1_ratio)
    rem_deficit = target_p1 - len(p1_index_set)
    if rem_deficit > 0:
        unshared_odd_promote.sort(key=lambda item: (item[0], item[1]))
        for _, key, tail_idx in unshared_odd_promote[:rem_deficit]:
            p1_index_set.add(tail_idx)
            stratum_p1_counts[key] += 1
        rem_deficit = target_p1 - len(p1_index_set)
        if rem_deficit > 0 and unshared_even_promote:
            for key, cand_idx in unshared_even_promote[:rem_deficit]:
                p1_index_set.add(cand_idx)
                stratum_p1_counts[key] += 1
    elif rem_deficit < 0:
        unshared_odd_demote.sort(key=lambda item: (item[0], item[1]))
        for _, key, tail_idx in unshared_odd_demote[:-rem_deficit]:
            p1_index_set.remove(tail_idx)
            stratum_p1_counts[key] -= 1
        rem_deficit = target_p1 - len(p1_index_set)
        if rem_deficit < 0 and unshared_even_demote:
            for key, cand_idx in unshared_even_demote[:-rem_deficit]:
                p1_index_set.remove(cand_idx)
                stratum_p1_counts[key] -= 1

    # Hard per-stratum balance invariant: strict ±1 for singleton strata, ±max_unit_size for atomic pair strata!
    for key in sorted(by_stratum):
        units = by_stratum[key]
        n = stratum_row_counts[key]
        c_p1 = stratum_p1_counts[key]
        expected = n * p1_ratio
        max_u = max((len(u) for u in units), default=1)
        tol = 1.0 if max_u <= 1 else float(max_u)
        if abs(c_p1 - expected) > tol + 1e-9:
            raise AssertionError(
                f"Prompt profile confound in stratum {key}: P1={c_p1}/{n} (expected {expected:.2f} ± {tol:g})"
            )

    n_p1 = 0
    for idx, row in enumerate(spatial_train_rows):
        if idx in p1_index_set:
            sys_prompt = _p1_system_prompt_for_mode(str(row["mode"]))
            row["messages"] = _build_halo_messages(
                len(row["pil_images"]),
                row["user_text"],
                row["assistant_text"],
                system_prompt=sys_prompt,
            )
            exp_toks, comp_toks = estimate_expanded_tokens(
                row["user_text"],
                row["assistant_text"],
                len(row["pil_images"]),
                system_prompt=sys_prompt,
                tokenizer=tokenizer,
                soft_tokens_per_image=soft_tokens_per_image,
            )
            row["expanded_tokens"] = exp_toks
            row["completion_tokens"] = comp_toks
            row["prompt_profile"] = "P1"
            n_p1 += 1
        else:
            row["prompt_profile"] = "P0"

    # Fail-closed invariant (#289 HIGH #2, #386 HIGH #1): every atomic pair_group_id/bundle_id MUST share ONE profile!
    ag_profiles: dict[str, set[str]] = defaultdict(set)
    for row in spatial_train_rows:
        ag = _row_atomic_group_id(row)
        if ag is not None:
            ag_profiles[ag].add(str(row["prompt_profile"]))
    split_ag_profiles = sorted(ag for ag, profs in ag_profiles.items() if len(profs) > 1)
    if split_ag_profiles:
        raise AssertionError(
            f"Atomic pair_group_id/bundle_id split across P0/P1 prompt profiles ({len(split_ag_profiles)}): "
            f"{split_ag_profiles[:10]}"
        )

    n_p0 = len(spatial_train_rows) - n_p1
    return {
        "P0": n_p0,
        "P1": n_p1,
        "P1_share": round(n_p1 / len(spatial_train_rows), 6),
        "pair_group_id_profile_splits": 0,
    }


def compute_v5_arm_slot_quotas(train_size: int, arm: str) -> dict[str, int]:
    """Compute exact Section 5.1 Arm S vs Arm H deterministic slot quotas (zero confound across S and H).

    For train_size=2000:
      - Shared identical slots: replay=400, T1_inspect=416, T1_mcq_bare=224, T2_inspect=260,
        T2_mcq_abstention=28, T3_inspect=364, T3_mcq_abstention=20.
      - Arm S: T2_mcq_fc_synth=112 (real=0), T3_mcq_fc_synth=176 (real=0) -> 0 real spatial rows.
      - Arm H: T2_mcq_fc_synth=16 + T2_mcq_fc_real=96 (=112), T3_mcq_fc_synth=16 + T3_mcq_fc_real=160 (=176)
        -> 256 real HB/LM forced-choice rows (exact 16% of 1,600 spatial rows).
    Scales proportionally (exact 2.5x at train_size=5000).
    """
    arm_norm = str(arm).strip().upper()
    if arm_norm not in VALID_V5_ARMS:
        raise ValueError(f"Unsupported v5 arm={arm!r}; expected one of {VALID_V5_ARMS}")
    if train_size <= 0:
        raise ValueError(f"train_size must be positive, got {train_size}")

    total_ref = float(sum(V5_PILOT_2K_BASE_SLOTS.values()))
    weights = {k: v / total_ref for k, v in V5_PILOT_2K_BASE_SLOTS.items()}
    base_slots = _largest_remainder_counts(train_size, weights)

    t2_fc_total = base_slots["T2_mcq_fc"]
    t3_fc_total = base_slots["T3_mcq_fc"]

    if arm_norm == "S":
        t2_fc_synth, t2_fc_real = t2_fc_total, 0
        t3_fc_synth, t3_fc_real = t3_fc_total, 0
    else:
        t2_overlap_ratio = V5_ARM_H_T2_SYNTH_OVERLAP_2K / V5_PILOT_2K_BASE_SLOTS["T2_mcq_fc"]
        t3_overlap_ratio = V5_ARM_H_T3_SYNTH_OVERLAP_2K / V5_PILOT_2K_BASE_SLOTS["T3_mcq_fc"]
        t2_fc_synth = max(1, round(t2_fc_total * t2_overlap_ratio)) if t2_fc_total >= 2 else 0
        t3_fc_synth = max(1, round(t3_fc_total * t3_overlap_ratio)) if t3_fc_total >= 2 else 0
        t2_fc_real = t2_fc_total - t2_fc_synth
        t3_fc_real = t3_fc_total - t3_fc_synth

    return {
        "replay": base_slots["replay"],
        "T1_inspect": base_slots["T1_inspect"],
        "T1_mcq_bare": base_slots["T1_mcq_bare"],
        "T2_inspect": base_slots["T2_inspect"],
        "T2_mcq_abstention": base_slots["T2_mcq_abstention"],
        "T2_mcq_fc_synth": t2_fc_synth,
        "T2_mcq_fc_real": t2_fc_real,
        "T3_inspect": base_slots["T3_inspect"],
        "T3_mcq_abstention": base_slots["T3_mcq_abstention"],
        "T3_mcq_fc_synth": t3_fc_synth,
        "T3_mcq_fc_real": t3_fc_real,
    }


def classify_spatial_slot(row: dict[str, Any]) -> str:
    """Map a normalized spatial row to its exact Table 5.1 (or multi-format NL transfer) stratum key."""
    tf = str(row["task_family"])
    mode = str(row["mode"])
    if mode == "inspect":
        return f"{tf}_inspect"
    if mode in NL_TRANSFER_MODES:
        return f"{tf}_{mode}"
    if tf == "T1":
        return "T1_mcq_bare"
    if mode == "mcq_abstention":
        return f"{tf}_mcq_abstention"
    has_abst = bool(row.get("include_abstention_option", False))
    return f"{tf}_mcq_abstention" if has_abst else f"{tf}_mcq_fc"


def _extract_provenance_meta(item: dict[str, Any]) -> dict[str, Any]:
    """Preserve split-firewall (including canonical source_slug/asset_family_id) & bundle/eval metadata across exports."""
    meta: dict[str, Any] = {}
    for key in (
        "asset_id",
        "asset_ids",
        "asset_family_id",
        "asset_family_ids",
        "hero_asset_family_id",
        "target_asset_family_id",
        "occluder_asset_family_id",
        "clutter_asset_family_ids",
        "source_slug",
        "source_slugs",
        "hero_source_slug",
        "target_source_slug",
        "occluder_source_slug",
        "clutter_source_slugs",
        "asset_source_slugs",
        "target_asset_id",
        "occluder_asset_id",
        "subject_asset_id",
        "anchor_asset_id",
        "clutter_asset_ids",
        "scene_asset_ids",
        "hero_asset_id",
        "hdri_id",
        "template_id",
        "real_scene_id",
        "bop_scene_id",
        "video_id",
        "cluster_id",
        "parent_world_id",
        "source",
        "license",
        "bundle_id",
        "bundle_type",
        "pair_group_id",
        "pair_id",
        "flip_side",
        "format",
        "expected_type",
        "witnessed_next_view",
        "gold_aliases",
        "acceptable_answers",
        "cell_role",
        "cell_id",
        "semantic_answer",
        "valid_seen",
        "action_origin_view",
        "is_directed_anchor",
        "step2_question",
        "forced_non_resolving_action",
        "canonical_question",
        "highlight_boxes",
        "geometry_arrows",
        "geometry_hints",
        "geometry_cue",
        "occluder_label",
        "subject_facing",
        "image_id",
        "source_image_id",
    ):
        if item.get(key) is not None:
            meta[key] = item[key]

    derived_fams: list[str] = []
    seen_fams: set[str] = set()

    def _add_fam(raw_slug: Any) -> None:
        s = str(raw_slug or "").strip()
        if not s:
            return
        fam = _catalog_asset_family_id(s)
        if fam and fam not in seen_fams:
            seen_fams.add(fam)
            derived_fams.append(fam)

    for skey in ("source_slug", "hero_source_slug", "target_source_slug", "occluder_source_slug"):
        if meta.get(skey):
            _add_fam(meta[skey])
    for skey in ("source_slugs", "clutter_source_slugs", "asset_source_slugs"):
        vals = meta.get(skey)
        if isinstance(vals, list):
            for v in vals:
                _add_fam(v)
    for akey in ("asset_id", "hero_asset_id", "target_asset_id", "occluder_asset_id"):
        if meta.get(akey):
            m = _PARTITIONED_ASSET_SLUG_RE.match(str(meta[akey]).strip())
            if m is not None:
                _add_fam(m.group(1))
    for akey in ("asset_ids", "clutter_asset_ids", "scene_asset_ids"):
        vals = meta.get(akey)
        if isinstance(vals, list):
            for v in vals:
                m = _PARTITIONED_ASSET_SLUG_RE.match(str(v).strip())
                if m is not None:
                    _add_fam(m.group(1))

    if derived_fams:
        if "asset_family_id" not in meta:
            meta["asset_family_id"] = derived_fams[0]
        if "asset_family_ids" not in meta:
            meta["asset_family_ids"] = derived_fams
    return meta


def _resolve_source_image_paths(raw_imgs: list[Any], base_dir: Path | None) -> list[str | None]:
    resolved: list[str | None] = []
    for ref in raw_imgs:
        if isinstance(ref, Image.Image):
            resolved.append(None)
            continue
        p = Path(str(ref))
        if not p.is_absolute() and base_dir is not None:
            candidates = [base_dir / p, base_dir.parent / p, base_dir.parent.parent / p]
            p = next((cand for cand in candidates if cand.exists()), base_dir / p)
        resolved.append(str(p.resolve()) if p.exists() else None)
    return resolved


def _normalize_spatial_record(
    item: dict[str, Any],
    *,
    base_dir: Path | None,
    tokenizer: Tokenizer | None,
    soft_tokens_per_image: int,
    fallback_idx: int,
    is_real_anchor: bool = False,
) -> dict[str, Any]:
    """Validate and normalize one spatial factory or real-anchor JSONL row into internal representation."""
    row_id = str(item.get("id") or f"spatial_{fallback_idx:06d}")
    family_id = str(item.get("family_id") or item.get("scene_id") or item.get("group_id") or row_id)
    scene_id = str(item.get("scene_id") or family_id)
    task_family = normalize_task_family(item.get("task_family") or item.get("family") or item.get("bucket"))
    sub_bucket = str(item.get("sub_bucket") or item.get("subtype") or item.get("bucket") or "default")
    user_text, assistant_text = _extract_user_assistant_texts(item)
    mode = _normalize_spatial_mode(item.get("mode"), assistant_text)

    raw_imgs = item.get("images")
    if raw_imgs is None and item.get("image") is not None:
        raw_imgs = [item["image"]]
    if not raw_imgs:
        raise ValueError(f"Spatial row {row_id!r} must include at least 1 image")

    pil_imgs = [load_upright_rgb(ref, base_dir=base_dir) for ref in raw_imgs]
    src_paths = _resolve_source_image_paths(list(raw_imgs), base_dir)
    img_shas = [compute_image_sha256(im) for im in pil_imgs]
    img_dhashes = [compute_dhash64(im) for im in pil_imgs]
    img_dct_phashes = [compute_dct_phash64(im) for im in pil_imgs]
    expanded_toks, comp_toks = estimate_expanded_tokens(
        user_text,
        assistant_text,
        len(pil_imgs),
        tokenizer=tokenizer,
        soft_tokens_per_image=soft_tokens_per_image,
    )
    p1_expanded_toks, _ = estimate_expanded_tokens(
        user_text,
        assistant_text,
        len(pil_imgs),
        system_prompt=_p1_system_prompt_for_mode(mode),
        tokenizer=tokenizer,
        soft_tokens_per_image=soft_tokens_per_image,
    )

    if mode == "inspect":
        eval_meta = _extract_inspect_fields(item, assistant_text)
    elif mode in NL_TRANSFER_MODES:
        eval_meta = _extract_nl_fields(item, mode, assistant_text)
    else:
        eval_meta = _extract_mcq_fields(item, assistant_text)
    if mode == "mcq_abstention":
        include_abst = True
    elif mode == "mcq_bare":
        if "include_abstention_option" in item and item["include_abstention_option"] is not None:
            include_abst = bool(item["include_abstention_option"])
        else:
            include_abst = eval_meta.get("abstention_option") is not None or bool(
                eval_meta.get("is_unanswerable", False)
            )
    else:
        include_abst = False

    raw_domain = str(item.get("domain") or "").strip().lower()
    domain = "real" if (is_real_anchor or raw_domain == "real") else "synthetic"
    prov_meta = _extract_provenance_meta(item)
    if domain == "real" and "real_scene_id" not in prov_meta:
        prov_meta["real_scene_id"] = scene_id

    view_images_pil: dict[str, Image.Image] = {}
    raw_view_imgs = item.get("view_images")
    if isinstance(raw_view_imgs, dict):
        for view_key, ref in raw_view_imgs.items():
            if ref is not None and ref != "":
                view_images_pil[str(view_key)] = load_upright_rgb(ref, base_dir=base_dir)

    step2_outcomes_clean: dict[str, Any] | None = None
    step2_outcome_imgs_pil: dict[str, Image.Image] = {}
    raw_step2 = item.get("step2_outcomes")
    if isinstance(raw_step2, dict):
        step2_outcomes_clean = {}
        for act_key, outcome in raw_step2.items():
            if isinstance(outcome, dict):
                copied = dict(outcome)
                if copied.get("image"):
                    step2_outcome_imgs_pil[str(act_key)] = load_upright_rgb(copied["image"], base_dir=base_dir)
                step2_outcomes_clean[str(act_key)] = copied
            else:
                step2_outcomes_clean[str(act_key)] = outcome

    raw_pair_group = item.get("pair_group_id")
    pair_group_id = str(raw_pair_group).strip() if raw_pair_group is not None and str(raw_pair_group).strip() else None

    norm: dict[str, Any] = {
        "id": row_id,
        "family_id": family_id,
        "scene_id": scene_id,
        "group_id": str(item.get("group_id") or family_id),
        "pair_group_id": pair_group_id,
        "task_family": task_family,
        "sub_bucket": sub_bucket,
        "mode": mode,
        "domain": domain,
        "include_abstention_option": include_abst,
        "replay_slice": "none",
        "prompt_profile": "P0",
        "reference_frame": item.get("reference_frame"),
        "probe_type": str(item.get("probe_type") or mode),
        "user_text": user_text,
        "assistant_text": assistant_text,
        "messages": _build_halo_messages(len(pil_imgs), user_text, assistant_text),
        "pil_images": pil_imgs,
        "view_images_pil": view_images_pil,
        "step2_outcomes": step2_outcomes_clean,
        "step2_outcome_imgs_pil": step2_outcome_imgs_pil,
        "source_image_paths": src_paths,
        "image_sha256": img_shas,
        "image_dhash": img_dhashes,
        "image_dct_phash": img_dct_phashes,
        "expanded_tokens": expanded_toks,
        "p1_expanded_tokens": p1_expanded_toks,
        "completion_tokens": comp_toks,
        "eval_meta": eval_meta,
        "provenance_meta": prov_meta,
    }
    norm["slot_stratum"] = classify_spatial_slot(norm)
    return norm


def _normalize_replay_record(
    item: dict[str, Any],
    *,
    base_dir: Path | None,
    tokenizer: Tokenizer | None,
    soft_tokens_per_image: int,
    max_replay_completion_tokens: int,
    fallback_idx: int,
) -> dict[str, Any]:
    """Validate and normalize one concise replay row (from JSONL or in-memory generator)."""
    row_id = str(item.get("id") or f"replay_{fallback_idx:06d}")
    replay_slice = str(item.get("replay_slice") or "").strip()
    if replay_slice not in REPLAY_SLICES:
        raise ValueError(f"Replay row {row_id!r} has invalid replay_slice={replay_slice!r}; expected {REPLAY_SLICES}")

    user_text, assistant_text = _extract_user_assistant_texts(item)
    if replay_slice == "clean_vqa":
        validate_vqa_source(str(item.get("source", "")), str(item.get("license", "")))
        if contains_spatial_terms(user_text) or contains_spatial_terms(assistant_text):
            raise ValueError(f"clean_vqa replay row {row_id!r} contains forbidden spatial keywords")

    raw_comp_toks = count_completion_tokens(assistant_text, tokenizer)
    if raw_comp_toks > max_replay_completion_tokens:
        raise ValueError(
            f"Replay row {row_id!r} exceeds concise cap ({raw_comp_toks} > {max_replay_completion_tokens} tokens)"
        )

    pil_imgs: list[Image.Image] = []
    src_paths: list[str | None] = []
    if "_pil_images" in item and item["_pil_images"]:
        pil_imgs = [load_upright_rgb(im) for im in item["_pil_images"]]
        src_paths = [None for _ in pil_imgs]
    else:
        raw_refs = list(item.get("images") or [])
        for ref in raw_refs:
            pil_imgs.append(load_upright_rgb(ref, base_dir=base_dir))
        src_paths = _resolve_source_image_paths(raw_refs, base_dir)

    img_shas = [compute_image_sha256(im) for im in pil_imgs]
    img_dhashes = [compute_dhash64(im) for im in pil_imgs]
    img_dct_phashes = [compute_dct_phash64(im) for im in pil_imgs]
    # Preserve optional inline system prompt (e.g. Gemma 4 native tool declarations in concise replay!).
    replay_sys_prompt: str | None = None
    raw_msgs = item.get("messages")
    if isinstance(raw_msgs, list):
        sys_msg = next((m for m in raw_msgs if isinstance(m, dict) and m.get("role") == "system"), None)
        if sys_msg is not None:
            sc = sys_msg.get("content", "")
            if isinstance(sc, list):
                replay_sys_prompt = (
                    "\n".join(str(p.get("text", "")) for p in sc if isinstance(p, dict) and p.get("type") == "text")
                ).strip() or None
            else:
                replay_sys_prompt = str(sc or "").strip() or None
    if replay_sys_prompt is None and item.get("system_prompt"):
        replay_sys_prompt = str(item.get("system_prompt") or "").strip() or None

    expanded_toks, comp_toks = estimate_expanded_tokens(
        user_text,
        assistant_text,
        len(pil_imgs),
        system_prompt=replay_sys_prompt,
        tokenizer=tokenizer,
        soft_tokens_per_image=soft_tokens_per_image,
    )
    family_id = str(item.get("family_id") or row_id)
    scene_id = str(item.get("scene_id") or family_id)
    return {
        "id": row_id,
        "family_id": family_id,
        "scene_id": scene_id,
        "group_id": family_id,
        "task_family": "replay",
        "sub_bucket": replay_slice,
        "mode": "replay",
        "domain": "replay",
        "include_abstention_option": False,
        "slot_stratum": "replay",
        "replay_slice": replay_slice,
        "prompt_profile": "replay",
        "reference_frame": None,
        "probe_type": "replay",
        "user_text": user_text,
        "assistant_text": assistant_text,
        "messages": _build_halo_messages(len(pil_imgs), user_text, assistant_text, system_prompt=replay_sys_prompt),
        "pil_images": pil_imgs,
        "source_image_paths": src_paths,
        "image_sha256": img_shas,
        "image_dhash": img_dhashes,
        "image_dct_phash": img_dct_phashes,
        "expanded_tokens": expanded_toks,
        "completion_tokens": comp_toks,
        "eval_meta": {},
        "provenance_meta": _extract_provenance_meta(item),
    }


def _image_matches_index(
    img_shas: list[str],
    img_dhashes: list[int],
    ref_shas: set[str],
    ref_dhashes: list[int],
    phash_max_hamming: int,
    *,
    img_dct_phashes: list[int] | tuple[int, ...] = (),
    ref_dct_phashes: list[int] | tuple[int, ...] = (),
) -> str | None:
    """Return 'sha256', 'phash', or None when any image collides on SHA-256, dHash, or DCT pHash."""
    for sha in img_shas:
        if sha in ref_shas:
            return "sha256"
    if phash_max_hamming >= 0:
        if ref_dhashes:
            for dh in img_dhashes:
                for ref_dh in ref_dhashes:
                    if dhash_hamming(dh, ref_dh) <= phash_max_hamming:
                        return "phash"
        if ref_dct_phashes:
            for ph in img_dct_phashes:
                for ref_ph in ref_dct_phashes:
                    if dhash_hamming(ph, ref_ph) <= phash_max_hamming:
                        return "phash"
    return None


def _row_pair_group_id(row: dict[str, Any]) -> str | None:
    """Return canonical non-empty `pair_group_id` for a normalized row, or None."""
    raw = row.get("pair_group_id")
    if raw is None:
        raw = (row.get("provenance_meta") or {}).get("pair_group_id")
    if raw is None:
        return None
    s = str(raw).strip()
    return s or None


def _row_atomic_group_id(row: dict[str, Any]) -> str | None:
    """Return canonical atomic group key (`pg:<pair_group_id>` else `bundle:<bundle_id>`), or None."""
    pg = _row_pair_group_id(row)
    if pg is not None:
        return f"pg:{pg}"
    raw_b = row.get("bundle_id")
    if raw_b is None:
        raw_b = (row.get("provenance_meta") or {}).get("bundle_id")
    if raw_b is None:
        return None
    bs = str(raw_b).strip()
    return f"bundle:{bs}" if bs else None


def _drop_incomplete_pair_groups(
    rows: list[dict[str, Any]],
    tainted_pair_groups: set[str],
) -> tuple[list[dict[str, Any]], int]:
    """Drop surviving rows belonging to any `pair_group_id` or `bundle_id` that lost a mate during filtering/dedup."""
    if not tainted_pair_groups:
        return rows, 0
    kept: list[dict[str, Any]] = []
    dropped = 0
    for r in rows:
        ag = _row_atomic_group_id(r)
        pg = _row_pair_group_id(r)
        raw_b = r.get("bundle_id")
        if raw_b is None:
            raw_b = (r.get("provenance_meta") or {}).get("bundle_id")
        bs = str(raw_b).strip() if raw_b is not None else ""
        if (
            (ag is not None and ag in tainted_pair_groups)
            or (pg is not None and pg in tainted_pair_groups)
            or (bs and bs in tainted_pair_groups)
        ):
            dropped += 1
            continue
        kept.append(r)
    return kept, dropped


def _take_exact_atomic_pairs(
    pool: list[dict[str, Any]],
    need: int,
    label: str,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically shuffle and select exact `need` rows without EVER splitting a `pair_group_id` or `bundle_id`.

    When no row in `pool` carries an atomic group ID, uses the exact legacy row-level shuffle so all
    Arm S / Arm H indices remain bit-identical. When `pair_group_id` flip pairs or synthetic CF `bundle_id`
    groups are present, groups mates into atomic units and selects whole units summing strictly to `need`
    (raising `ValueError` if `need` cannot be satisfied without splitting a group).
    """
    if need == 0:
        return []
    if len(pool) < need:
        raise ValueError(f"Insufficient rows in slot {label!r}: needed {need}, got {len(pool)}")
    if not any(_row_atomic_group_id(r) is not None for r in pool):
        ordered = sorted(pool, key=lambda r: r["id"])
        random.Random(seed).shuffle(ordered)
        return ordered[:need]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    units: list[list[dict[str, Any]]] = []
    for r in sorted(pool, key=lambda item: item["id"]):
        ag = _row_atomic_group_id(r)
        if ag is not None:
            grouped[ag].append(r)
        else:
            units.append([r])
    for ag in sorted(grouped):
        units.append(grouped[ag])

    units.sort(key=lambda u: u[0]["id"])
    random.Random(seed).shuffle(units)

    # Exact subset-sum over shuffled atomic units (preserves shuffled preference order via greedy + DP fallback).
    selected: list[dict[str, Any]] = []
    rem = need
    for unit in units:
        if len(unit) <= rem:
            selected.extend(unit)
            rem -= len(unit)
            if rem == 0:
                return selected

    # Exact DP fallback if greedy pass overshot an odd remainder with pairs/singletons available.
    dp: list[tuple[int, int] | None] = [None] * (need + 1)
    dp[0] = (-1, -1)
    for u_idx, unit in enumerate(units):
        w = len(unit)
        if w > need:
            continue
        for s in range(need, w - 1, -1):
            if dp[s] is None and dp[s - w] is not None:
                dp[s] = (u_idx, s - w)
        if dp[need] is not None:
            break
    if dp[need] is None:
        unit_sizes = sorted({len(u) for u in units})
        raise ValueError(
            f"Cannot select exact {need} rows for slot {label!r} without splitting an atomic pair_group_id "
            f"(available={len(pool)}, unit_sizes={unit_sizes})"
        )
    chosen_indices: list[int] = []
    cur = need
    while cur > 0:
        step = dp[cur]
        assert step is not None
        u_idx, prev = step
        chosen_indices.append(u_idx)
        cur = prev
    chosen_indices.reverse()
    out: list[dict[str, Any]] = []
    for u_idx in chosen_indices:
        out.extend(units[u_idx])
    return out


def _cluster_disjoint_groups(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group spatial rows into atomic connected components sharing family_id, scene_id, bundle_id, or pair_group_id."""
    parent = list(range(len(rows)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_family: dict[str, int] = {}
    by_scene: dict[str, int] = {}
    by_bundle: dict[str, int] = {}
    by_pair_group: dict[str, int] = {}
    for idx, row in enumerate(rows):
        fid = row["family_id"]
        sid = row["scene_id"]
        bid = (row.get("provenance_meta") or {}).get("bundle_id")
        pg = _row_pair_group_id(row)
        if fid in by_family:
            union(idx, by_family[fid])
        else:
            by_family[fid] = idx
        if sid in by_scene:
            union(idx, by_scene[sid])
        else:
            by_scene[sid] = idx
        if bid is not None and str(bid).strip():
            bkey = str(bid).strip()
            if bkey in by_bundle:
                union(idx, by_bundle[bkey])
            else:
                by_bundle[bkey] = idx
        if pg is not None:
            if pg in by_pair_group:
                union(idx, by_pair_group[pg])
            else:
                by_pair_group[pg] = idx

    clusters: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        clusters[find(idx)].append(row)
    return list(clusters.values())


def _partition_atomic_subgroups(cl: list[dict[str, Any]]) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Split a cluster into atomic `(bundle_id / pair_group_id)` multi-row subgroups and singleton rows."""
    parent = list(range(len(cl)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_key: dict[tuple[str, str], int] = {}
    has_group = [False] * len(cl)
    for idx, r in enumerate(cl):
        bid = (r.get("provenance_meta") or {}).get("bundle_id")
        if bid is not None and str(bid).strip():
            has_group[idx] = True
            k = ("b", str(bid).strip())
            if k in by_key:
                union(idx, by_key[k])
            else:
                by_key[k] = idx
        pg = _row_pair_group_id(r)
        if pg is not None:
            has_group[idx] = True
            k = ("p", pg)
            if k in by_key:
                union(idx, by_key[k])
            else:
                by_key[k] = idx

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    singletons: list[dict[str, Any]] = []
    for idx, r in enumerate(cl):
        if has_group[idx]:
            grouped[find(idx)].append(r)
        else:
            singletons.append(r)
    return list(grouped.values()), singletons


def _carve_dev_clusters_atomic(
    clusters: list[list[dict[str, Any]]],
    dev_targets: dict[str, int],
) -> tuple[list[dict[str, Any]], list[list[dict[str, Any]]], set[str], list[int]]:
    """Allocate dev clusters without EVER slicing a bundle_id mid-bundle."""
    if not any(int(v) > 0 for v in dev_targets.values()):
        return [], list(clusters), set(), []

    dev_rows: list[dict[str, Any]] = []
    dev_counts = dict.fromkeys(TASK_FAMILIES, 0)
    dev_shas: set[str] = set()
    dev_dhashes: list[int] = []
    remaining_clusters: list[list[dict[str, Any]]] = []

    for cl in clusters:
        fams = {r["task_family"] for r in cl}
        needs_any = any(dev_counts[tf] < dev_targets.get(tf, 0) for tf in fams)
        if not needs_any:
            remaining_clusters.append(cl)
            continue

        # Partition cluster into atomic bundle_id / pair_group_id groups (taken whole!) and singleton rows.
        grouped_units, unbundled_rows = _partition_atomic_subgroups(cl)

        picked_from_cl: list[dict[str, Any]] = []
        for b_rows in grouped_units:
            if any(dev_counts[r["task_family"]] < dev_targets.get(r["task_family"], 0) for r in b_rows):
                picked_from_cl.extend(b_rows)
                for r in b_rows:
                    dev_counts[r["task_family"]] += 1
        for r in unbundled_rows:
            tf = r["task_family"]
            if dev_counts[tf] < dev_targets.get(tf, 0):
                picked_from_cl.append(r)
                dev_counts[tf] += 1

        if picked_from_cl:
            dev_rows.extend(picked_from_cl)
            for r in cl:
                dev_shas.update(r["image_sha256"])
                dev_dhashes.extend(r["image_dhash"])
            continue
        remaining_clusters.append(cl)

    for tf in TASK_FAMILIES:
        needed = dev_targets.get(tf, 0)
        if dev_counts[tf] < needed:
            raise ValueError(
                f"Insufficient certified spatial families for Synth-Val {tf}: needed {needed}, got {dev_counts[tf]}"
            )
    return dev_rows, remaining_clusters, dev_shas, dev_dhashes


def _select_disjoint_spatial_splits(
    spatial_rows: list[dict[str, Any]],
    *,
    train_targets: dict[str, int],
    dev_targets: dict[str, int],
    seed: int,
    phash_max_hamming: int,
    external_dev_rows: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Partition spatial clusters into strictly family/scene/hash-disjoint train and SynthDev300 splits."""
    rng = random.Random(seed)
    clusters = _cluster_disjoint_groups(spatial_rows)

    # Group atomic clusters by dominant task_family; if a cluster mixes families, split cleanly per-family ONLY
    # when assigning whole clusters to either dev OR train (never splitting one cluster across both!).
    rng.shuffle(clusters)

    # Pass 1: Use external Synth-Val if provided, else allocate SynthDev300 clusters atomically before train selection.
    if external_dev_rows is not None:
        dev_rows = list(external_dev_rows)
        remaining_clusters = clusters
        dev_shas = {s for r in dev_rows for s in r["image_sha256"]}
        dev_dhashes = [h for r in dev_rows for h in r["image_dhash"]]
        dev_dct_phashes = [h for r in dev_rows for h in r.get("image_dct_phash", [])]
    else:
        dev_rows, remaining_clusters, dev_shas, dev_dhashes = _carve_dev_clusters_atomic(clusters, dev_targets)
        dev_dct_phashes = [h for r in dev_rows for h in r.get("image_dct_phash", [])]
    train_rows: list[dict[str, Any]] = []
    train_counts = dict.fromkeys(TASK_FAMILIES, 0)
    cross_split_dropped = {"sha256": 0, "phash": 0}

    # Pass 2: Allocate train clusters strictly disjoint from dev families, scenes, SHA-256s, dHashes, and DCT pHashes.
    for cl in remaining_clusters:
        cl_shas = [s for r in cl for s in r["image_sha256"]]
        cl_dhashes = [h for r in cl for h in r["image_dhash"]]
        cl_dct_phashes = [h for r in cl for h in r.get("image_dct_phash", [])]
        hit = _image_matches_index(
            cl_shas,
            cl_dhashes,
            dev_shas,
            dev_dhashes,
            phash_max_hamming,
            img_dct_phashes=cl_dct_phashes,
            ref_dct_phashes=dev_dct_phashes,
        )
        if hit is not None:
            cross_split_dropped[hit] += len(cl)
            continue

        grouped_units, singletons = _partition_atomic_subgroups(cl)
        for unit in grouped_units:
            unit_needs: dict[str, int] = defaultdict(int)
            for r in unit:
                unit_needs[r["task_family"]] += 1
            if all(train_counts[tf] + cnt <= train_targets[tf] for tf, cnt in unit_needs.items()):
                train_rows.extend(unit)
                for tf, cnt in unit_needs.items():
                    train_counts[tf] += cnt
        for r in singletons:
            tf = r["task_family"]
            if train_counts[tf] < train_targets[tf]:
                train_rows.append(r)
                train_counts[tf] += 1

    for tf in TASK_FAMILIES:
        if train_counts[tf] < train_targets[tf]:
            raise ValueError(
                f"Insufficient certified spatial families for train {tf} after SynthDev300 holdout & dedup: "
                f"needed {train_targets[tf]}, got {train_counts[tf]}"
            )

    return train_rows, dev_rows, cross_split_dropped


def _select_v5_arm_splits(
    synth_candidates: list[dict[str, Any]],
    *,
    real_anchor_candidates: list[dict[str, Any]],
    external_dev_rows: list[dict[str, Any]] | None,
    arm: str,
    quotas: dict[str, int],
    dev_targets: dict[str, int],
    seed: int,
    phash_max_hamming: int,
    allow_nl_modes: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    """Deterministic Table 5.1 Arm S vs Arm H split & exact slot selection (ZERO confound across S and H)."""
    arm_norm = str(arm).strip().upper()
    rng_clusters = random.Random(seed)
    clusters = _cluster_disjoint_groups(synth_candidates)
    rng_clusters.shuffle(clusters)

    cross_split_dropped = {"sha256": 0, "phash": 0}
    dev_rows: list[dict[str, Any]] = []
    dev_shas: set[str] = set()
    dev_dhashes: list[int] = []

    if external_dev_rows is not None:
        dev_rows = list(external_dev_rows)
        for r in dev_rows:
            dev_shas.update(r["image_sha256"])
            dev_dhashes.extend(r["image_dhash"])
        remaining_clusters = clusters
    else:
        dev_rows, remaining_clusters, dev_shas, dev_dhashes = _carve_dev_clusters_atomic(clusters, dev_targets)
    dev_dct_phashes = [h for r in dev_rows for h in r.get("image_dct_phash", [])]

    # Filter remaining synthetic clusters against dev_rows hashes and bucket deterministically by slot_stratum.
    synth_by_slot: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dev_families = {r["family_id"] for r in dev_rows}
    dev_scenes = {r["scene_id"] for r in dev_rows}
    for cl in remaining_clusters:
        if any(r["family_id"] in dev_families or r["scene_id"] in dev_scenes for r in cl):
            continue
        cl_shas = [s for r in cl for s in r["image_sha256"]]
        cl_dhashes = [h for r in cl for h in r["image_dhash"]]
        cl_dct_phashes = [h for r in cl for h in r.get("image_dct_phash", [])]
        hit = _image_matches_index(
            cl_shas,
            cl_dhashes,
            dev_shas,
            dev_dhashes,
            phash_max_hamming,
            img_dct_phashes=cl_dct_phashes,
            ref_dct_phashes=dev_dct_phashes,
        )
        if hit is not None:
            cross_split_dropped[hit] += len(cl)
            continue
        for r in cl:
            if r["domain"] != "synthetic":
                raise ValueError(f"Non-synthetic row {r['id']!r} found inside Engine A synthetic pool")
            bucket_slot = r["slot_stratum"]
            if allow_nl_modes and r["mode"] in NL_TRANSFER_MODES:
                tf = r["task_family"]
                if tf == "T1":
                    bucket_slot = "T1_mcq_bare"
                elif r["mode"] == "open_abstain":
                    bucket_slot = f"{tf}_mcq_abstention"
                else:
                    bucket_slot = f"{tf}_mcq_fc"
            r["profile_slot"] = bucket_slot
            synth_by_slot[bucket_slot].append(r)

    # Guard against slicing any multi-row atomic group (pair_group_id or CF bundle_id) across independent slots!
    ag_to_slots: dict[str, set[str]] = defaultdict(set)
    for skey, srows in synth_by_slot.items():
        for sr in srows:
            ag = _row_atomic_group_id(sr)
            if ag is not None:
                ag_to_slots[ag].add(skey)
    cross_slot_ags = {ag: sorted(skeys) for ag, skeys in ag_to_slots.items() if len(skeys) > 1}
    if cross_slot_ags:
        sample_cs = dict(sorted(cross_slot_ags.items())[:5])
        raise ValueError(
            f"Refusing cross-slot slicing of atomic pair_group_id/bundle_id under --arm {arm_norm}: {sample_cs}"
        )

    slot_order = (
        "T1_inspect",
        "T1_mcq_bare",
        "T2_inspect",
        "T2_mcq_abstention",
        "T2_mcq_fc",
        "T3_inspect",
        "T3_mcq_abstention",
        "T3_mcq_fc",
    )
    slot_seed_by_key = {slot_key: seed + 1000 + idx_s for idx_s, slot_key in enumerate(slot_order)}

    def _take_slot(slot_key: str, need: int, label: str) -> list[dict[str, Any]]:
        return _take_exact_atomic_pairs(synth_by_slot[slot_key], need, label, seed=slot_seed_by_key[slot_key])

    # Prepare Arm H real anchor pools upfront so Arm H substitutes strictly IN-PLACE inside each FC block!
    real_selected: dict[str, list[dict[str, Any]]] = {"T2_mcq_fc_real": [], "T3_mcq_fc_real": []}
    if arm_norm == "H":
        real_by_tf: dict[str, list[dict[str, Any]]] = {"T2": [], "T3": []}
        tainted_real_pairs: set[str] = set()
        allowed_real_modes = {"mcq_bare", "short_answer", "yes_no"} if allow_nl_modes else {"mcq_bare"}
        for r in real_anchor_candidates:
            if r["mode"] == "inspect":
                raise ValueError(
                    f"Real anchor row {r['id']!r} violates I(Y;D|S)=0: real rows are forbidden in Inspect "
                    f"(got mode={r['mode']!r})"
                )
            if r["mode"] not in allowed_real_modes:
                raise ValueError(
                    f"Real anchor row {r['id']!r} violates I(Y;D|S)=0: real rows are forbidden in "
                    f"mode={r['mode']!r} (allowed={sorted(allowed_real_modes)})"
                )
            if r["include_abstention_option"] or r["eval_meta"].get("abstention_option") is not None:
                raise ValueError(
                    f"Real anchor row {r['id']!r} violates I(Y;D|S)=0: real rows are forbidden in abstention-MCQ"
                )
            if r["eval_meta"].get("is_unanswerable", False):
                raise ValueError(
                    f"Real anchor row {r['id']!r} violates I(Y;D|S)=0: real anchor rows must be answerable forced-choice"
                )
            if r["task_family"] not in real_by_tf:
                raise ValueError(
                    f"Real anchor row {r['id']!r} has task_family={r['task_family']!r}; expected T2 or T3 only"
                )
            hit = _image_matches_index(
                r["image_sha256"],
                r["image_dhash"],
                dev_shas,
                dev_dhashes,
                phash_max_hamming,
                img_dct_phashes=r.get("image_dct_phash", []),
                ref_dct_phashes=dev_dct_phashes,
            )
            if hit is not None:
                cross_split_dropped[hit] += 1
                ag = _row_atomic_group_id(r)
                if ag is not None:
                    tainted_real_pairs.add(ag)
                continue
            r["profile_slot"] = f"{r['task_family']}_mcq_fc"
            real_by_tf[r["task_family"]].append(r)

        for idx_tf, (tf, quota_key) in enumerate((("T2", "T2_mcq_fc_real"), ("T3", "T3_mcq_fc_real"))):
            cleaned_pool, _ = _drop_incomplete_pair_groups(real_by_tf[tf], tainted_real_pairs)
            real_selected[quota_key] = _take_exact_atomic_pairs(
                cleaned_pool, quotas[quota_key], quota_key, seed=seed + 2000 + idx_tf
            )

    # ONE shared canonical ordered slot schedule: Arm H replaces ONLY the tail of T2_mcq_fc & T3_mcq_fc IN-PLACE!
    # Every shared row (shared slots + 16/16 synth FC overlap + replay) keeps the EXACT SAME index across Arm S and Arm H!
    spatial_train: list[dict[str, Any]] = []
    for shared_slot in (
        "T1_inspect",
        "T1_mcq_bare",
        "T2_inspect",
        "T2_mcq_abstention",
        "T3_inspect",
        "T3_mcq_abstention",
    ):
        spatial_train.extend(_take_slot(shared_slot, quotas[shared_slot], shared_slot))

    # T2_mcq_fc block (exact length = T2_mcq_fc_synth + T2_mcq_fc_real, identical in Arm S & Arm H!)
    spatial_train.extend(_take_slot("T2_mcq_fc", quotas["T2_mcq_fc_synth"], "T2_mcq_fc_synth"))
    spatial_train.extend(real_selected["T2_mcq_fc_real"])

    # T3_mcq_fc block (exact length = T3_mcq_fc_synth + T3_mcq_fc_real, identical in Arm S & Arm H!)
    spatial_train.extend(_take_slot("T3_mcq_fc", quotas["T3_mcq_fc_synth"], "T3_mcq_fc_synth"))
    spatial_train.extend(real_selected["T3_mcq_fc_real"])

    # Hard I(Y; D | S) = 0 invariants: 0 real images in Inspect or abstention-MCQ!
    real_in_inspect = [r["id"] for r in spatial_train if r["domain"] == "real" and r["mode"] == "inspect"]
    real_in_abst = [
        r["id"]
        for r in spatial_train
        if r["domain"] == "real"
        and (r["include_abstention_option"] or r["eval_meta"].get("abstention_option") is not None)
    ]
    if real_in_inspect or real_in_abst:
        raise AssertionError(
            f"I(Y;D|S)=0 violation: real rows leaked into Inspect ({len(real_in_inspect)}) "
            f"or abstention-MCQ ({len(real_in_abst)})"
        )

    return spatial_train, dev_rows, cross_split_dropped


_HF_DATASET_FEATURES = Features(
    {
        "id": Value("string"),
        "family_id": Value("string"),
        "scene_id": Value("string"),
        "task_family": Value("string"),
        "sub_bucket": Value("string"),
        "mode": Value("string"),
        "domain": Value("string"),
        "slot_stratum": Value("string"),
        "replay_slice": Value("string"),
        "prompt_profile": Value("string"),
        "completion_tokens": Value("int64"),
        "expanded_tokens": Value("int64"),
        "images": Sequence(HFImage()),
        "messages": [
            {
                "role": Value("string"),
                "content": [{"type": Value("string"), "text": Value("string")}],
            }
        ],
    }
)


def _encode_image_for_hf(
    pil_img: Image.Image,
    src_path: str | None,
    png_passthrough_cache: dict[str, bool],
) -> dict[str, Any]:
    """Encode an image for HF `Image()` storage, passing upright RGB PNG bytes straight through without re-encoding."""
    sp = Path(src_path) if src_path else None
    if sp is not None and sp.suffix.lower() == ".png":
        key = str(sp)
        can_passthrough = png_passthrough_cache.get(key)
        if can_passthrough is None:
            can_passthrough = False
            if sp.is_file():
                try:
                    with Image.open(sp) as probe:
                        orient = int(probe.getexif().get(274, 1))
                        can_passthrough = probe.mode == "RGB" and orient == 1 and probe.size == pil_img.size
                except Exception:
                    can_passthrough = False
            png_passthrough_cache[key] = can_passthrough
        if can_passthrough:
            return {"bytes": sp.read_bytes(), "path": sp.name}
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return {"bytes": buf.getvalue(), "path": sp.name if sp is not None else None}


def _to_hf_dataset(
    rows: list[dict[str, Any]],
    *,
    cache_dir: Path | None = None,
    split_name: str = "train",
    writer_batch_size: int = 32,
) -> Dataset:
    """Stream normalized internal rows into a disk-backed Halo 1.3.0 VLM-ready HF Dataset.

    Uses `Dataset.from_generator` with an explicit deterministic fingerprint & schema (`writer_batch_size=32`)
    so multi-GB 1344x960 PNG corpora NEVER trigger PyArrow's 2 GiB 32-bit binary `combine_chunks()` overflow
    during `datasets.fingerprint.generate_fingerprint`, and passes upright RGB PNG bytes through without CPU
    re-encoding (~25x faster assembly on Pilot-2k & full 8k-10k p4d runs!).
    """
    fp_hasher = hashlib.sha256()
    fp_hasher.update(f"{split_name}:{len(rows)}:".encode())
    for r in rows:
        n_imgs = len(r["pil_images"])
        n_placeholders = sum(1 for m in r["messages"] for p in m["content"] if p.get("type") == "image")
        if n_imgs != n_placeholders:
            raise AssertionError(f"Image placeholder count mismatch on {r['id']}: {n_imgs} != {n_placeholders}")
        fp_hasher.update(f"{r['id']}:{n_imgs}:{r.get('prompt_profile', '')}|".encode())
    fingerprint = fp_hasher.hexdigest()[:16]

    png_cache: dict[str, bool] = {}

    def _iter_rows():
        for r in rows:
            src_paths = r.get("source_image_paths") or [None] * len(r["pil_images"])
            enc_imgs = [
                _encode_image_for_hf(im, sp, png_cache) for im, sp in zip(r["pil_images"], src_paths, strict=True)
            ]
            norm_msgs = [
                {
                    "role": str(m["role"]),
                    "content": [
                        {"type": str(p.get("type", "")), "text": None if p.get("text") is None else str(p["text"])}
                        for p in m["content"]
                    ],
                }
                for m in r["messages"]
            ]
            yield {
                "id": str(r["id"]),
                "family_id": str(r["family_id"]),
                "scene_id": str(r["scene_id"]),
                "task_family": str(r["task_family"]),
                "sub_bucket": str(r["sub_bucket"]),
                "mode": str(r["mode"]),
                "domain": str(r.get("domain", "replay" if r["task_family"] == "replay" else "synthetic")),
                "slot_stratum": str(r.get("slot_stratum", r["task_family"])),
                "replay_slice": None if r.get("replay_slice") is None else str(r["replay_slice"]),
                "prompt_profile": str(r.get("prompt_profile", "P0")),
                "completion_tokens": int(r["completion_tokens"]),
                "expanded_tokens": int(r["expanded_tokens"]),
                "images": enc_imgs,
                "messages": norm_msgs,
            }

    gen_kwargs: dict[str, Any] = {
        "features": _HF_DATASET_FEATURES,
        "keep_in_memory": False,
        "fingerprint": fingerprint,
        "writer_batch_size": max(1, int(writer_batch_size)),
    }
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        gen_kwargs["cache_dir"] = str(cache_dir)
    return Dataset.from_generator(_iter_rows, **gen_kwargs)


def _export_train_records_jsonl(train_rows: list[dict[str, Any]], output_dir: Path) -> Path:
    """Export train_records.jsonl preserving provenance metadata + image paths for verify_splits.py auditing."""
    jsonl_path = output_dir / "train_records.jsonl"
    fallback_img_dir = output_dir / "train_inmemory_images"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx, r in enumerate(train_rows):
            img_refs: list[str] = []
            src_paths = r.get("source_image_paths") or [None] * len(r["pil_images"])
            for img_k, (pil_img, src_p) in enumerate(zip(r["pil_images"], src_paths, strict=True)):
                if src_p is not None and Path(src_p).exists():
                    img_refs.append(src_p)
                else:
                    fallback_img_dir.mkdir(parents=True, exist_ok=True)
                    safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"tr_{idx:05d}_{r['id']}_{img_k}.png")
                    dst = fallback_img_dir / safe_name
                    pil_img.save(dst, format="PNG")
                    img_refs.append(f"train_inmemory_images/{safe_name}")
            rec: dict[str, Any] = {
                "id": r["id"],
                "family_id": r["family_id"],
                "scene_id": r["scene_id"],
                "group_id": r["group_id"],
                "task_family": r["task_family"],
                "sub_bucket": r["sub_bucket"],
                "mode": r["mode"],
                "domain": r.get("domain", "synthetic"),
                "slot_stratum": r.get("slot_stratum", r["task_family"]),
                "include_abstention_option": bool(r.get("include_abstention_option", False)),
                "replay_slice": r["replay_slice"],
                "prompt_profile": r.get("prompt_profile", "P0"),
                "images": img_refs,
                "image_sha256": r["image_sha256"],
                "question": r["user_text"],
                "answer": r["assistant_text"],
                **(r.get("provenance_meta") or {}),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return jsonl_path


def _export_synth_dev_jsonl(dev_rows: list[dict[str, Any]], output_dir: Path) -> Path:
    """Export SynthDev300 / Synth-Val eval fixture compatible with eval_trace.load_eval_jsonl & verify_splits.py."""
    img_dir = output_dir / "synth_dev_300_images"
    if img_dir.exists():
        shutil.rmtree(img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "synth_dev_300.jsonl"

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for idx, r in enumerate(dev_rows):
            rel_imgs: list[str] = []
            for img_k, pil_img in enumerate(r["pil_images"]):
                fname = f"dev_{idx:04d}_{r['id']}_{img_k}.png"
                safe_name = re.sub(r"[^a-zA-Z0-9_.-]+", "_", fname)
                dst = img_dir / safe_name
                pil_img.save(dst, format="PNG")
                rel_imgs.append(f"synth_dev_300_images/{safe_name}")

            rel_view_imgs: dict[str, str] | None = None
            view_pils: dict[str, Image.Image] = r.get("view_images_pil") or {}
            if view_pils:
                rel_view_imgs = {}
                for view_key, v_pil in view_pils.items():
                    vname = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"dev_{idx:04d}_{r['id']}_view_{view_key}.png")
                    v_dst = img_dir / vname
                    v_pil.save(v_dst, format="PNG")
                    rel_view_imgs[view_key] = f"synth_dev_300_images/{vname}"

            out_step2: dict[str, Any] | None = None
            raw_step2 = r.get("step2_outcomes")
            step2_pils: dict[str, Image.Image] = r.get("step2_outcome_imgs_pil") or {}
            if isinstance(raw_step2, dict):
                out_step2 = {}
                for act_key, outcome in raw_step2.items():
                    if isinstance(outcome, dict):
                        copied_out = dict(outcome)
                        if act_key in step2_pils:
                            sname = re.sub(r"[^a-zA-Z0-9_.-]+", "_", f"dev_{idx:04d}_{r['id']}_step2_{act_key}.png")
                            s_dst = img_dir / sname
                            step2_pils[act_key].save(s_dst, format="PNG")
                            copied_out["image"] = f"synth_dev_300_images/{sname}"
                        out_step2[act_key] = copied_out
                    else:
                        out_step2[act_key] = outcome

            record: dict[str, Any] = {
                "id": r["id"],
                "family_id": r["family_id"],
                "scene_id": r["scene_id"],
                "group_id": r["group_id"],
                "task_family": r["task_family"],
                "bucket": r["sub_bucket"],
                "probe_type": r["probe_type"],
                "mode": r["mode"],
                "domain": r.get("domain", "synthetic"),
                "include_abstention_option": bool(r.get("include_abstention_option", False)),
                "reference_frame": r["reference_frame"],
                "images": rel_imgs,
                "question": r["user_text"],
                "gold_text": r["assistant_text"],
                **(r.get("provenance_meta") or {}),
                **r["eval_meta"],
            }
            if rel_view_imgs is not None:
                record["view_images"] = rel_view_imgs
            if out_step2 is not None:
                record["step2_outcomes"] = out_step2
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return jsonl_path


def compute_token_share_report(
    train_rows: list[dict[str, Any]],
    *,
    min_spatial_token_share: float = DEFAULT_MIN_SPATIAL_TOKEN_SHARE,
    max_replay_token_share: float = DEFAULT_MAX_REPLAY_TOKEN_SHARE,
) -> dict[str, Any]:
    """Compute exact per-slice supervised completion token share and enforce gradient-balance gates."""
    by_slice: dict[str, list[int]] = defaultdict(list)
    spatial_toks = 0
    replay_toks = 0

    for r in train_rows:
        toks = int(r["completion_tokens"])
        if r["task_family"] == "replay":
            key = f"replay:{r['replay_slice']}"
            replay_toks += toks
        else:
            key = f"spatial:{r['task_family']}"
            spatial_toks += toks
        by_slice[key].append(toks)

    total_toks = spatial_toks + replay_toks
    if total_toks <= 0:
        raise AssertionError("Total supervised completion tokens must be positive")

    spatial_share = spatial_toks / total_toks
    replay_share = replay_toks / total_toks

    per_slice: dict[str, dict[str, Any]] = {}
    for key in sorted(by_slice):
        vals = by_slice[key]
        s_tot = sum(vals)
        per_slice[key] = {
            "row_count": len(vals),
            "row_share": round(len(vals) / len(train_rows), 6),
            "total_completion_tokens": s_tot,
            "mean_completion_tokens": round(s_tot / len(vals), 3),
            "max_completion_tokens": max(vals),
            "supervised_token_share": round(s_tot / total_toks, 6),
        }

    if spatial_share < min_spatial_token_share:
        raise AssertionError(
            f"Spatial supervised completion token share ({spatial_share:.4f}) is below required floor "
            f"({min_spatial_token_share:.2f}) — replay answers are drowning spatial gradient!"
        )
    if replay_share > max_replay_token_share:
        raise AssertionError(
            f"Replay supervised completion token share ({replay_share:.4f}) exceeds cap "
            f"({max_replay_token_share:.2f}) — tighten concise replay completion cap!"
        )

    return {
        "total_train_rows": len(train_rows),
        "total_supervised_completion_tokens": total_toks,
        "spatial_completion_tokens": spatial_toks,
        "replay_completion_tokens": replay_toks,
        "spatial_token_share": round(spatial_share, 6),
        "replay_token_share": round(replay_share, 6),
        "min_spatial_token_share_gate": min_spatial_token_share,
        "max_replay_token_share_gate": max_replay_token_share,
        "gradient_balance_passed": True,
        "per_slice": per_slice,
    }


def assemble_v45_dataset(
    spatial_jsonl_paths: list[Path],
    output_dir: Path,
    *,
    arm: str | None = None,
    real_anchor_jsonl_paths: list[Path] | None = None,
    synth_val_jsonl_path: Path | None = None,
    replay_jsonl_path: Path | None = None,
    allow_synthetic_unit_test_vqa: bool = False,
    eval_dedup_jsonls: list[Path] | None = None,
    tokenizer_json: Path | None = None,
    train_size: int = DEFAULT_TRAIN_SIZE,
    dev_size: int = DEFAULT_DEV_SIZE,
    replay_ratio: float = DEFAULT_REPLAY_RATIO,
    t1_ratio: float = DEFAULT_T1_RATIO,
    t2_ratio: float = DEFAULT_T2_RATIO,
    t3_ratio: float = DEFAULT_T3_RATIO,
    max_length: int = DEFAULT_MAX_LENGTH,
    soft_tokens_per_image: int = DEFAULT_SOFT_TOKENS_PER_IMAGE,
    max_replay_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    phash_max_hamming: int = DEFAULT_PHASH_MAX_HAMMING,
    min_spatial_token_share: float = DEFAULT_MIN_SPATIAL_TOKEN_SHARE,
    max_replay_token_share: float = DEFAULT_MAX_REPLAY_TOKEN_SHARE,
    p1_system_prompt_ratio: float = DEFAULT_P1_SYSTEM_PROMPT_RATIO,
    allow_nl_modes: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble strictly family_id-disjoint Pilot/Full HF DatasetDict + SynthDev300 JSONL + provenance manifest.

    When `arm` is `"S"` or `"H"`, enforces exact TRACE-Factory v5 Table 5.1 deterministic slot reservation
    (identical 400 replay + 1,040 synth Inspect + 224 T1 bare + 48 T2/T3 abstention-MCQ; Arm H swaps exact
    96 T2 + 160 T3 forced-choice bare slots 1:1 with real HB/LM rows while retaining 16+16 synth controls
    and enforcing 0 real rows in Inspect or abstention-MCQ).
    """
    arm_norm: str | None = None
    if arm is not None:
        arm_norm = str(arm).strip().upper()
        if arm_norm not in VALID_V5_ARMS:
            raise ValueError(f"Unsupported arm={arm!r}; expected one of {VALID_V5_ARMS}")
        if arm_norm == "H" and not real_anchor_jsonl_paths:
            raise ValueError("Arm H requires --real-anchor-jsonl pointing to certified HB/LM forced-choice bare rows")
        if arm_norm == "S" and real_anchor_jsonl_paths:
            raise ValueError("Arm S is pure synthetic and forbids --real-anchor-jsonl")

    if not math.isclose(t1_ratio + t2_ratio + t3_ratio, 1.0, abs_tol=1.0e-6):
        raise ValueError(
            f"Spatial task ratios must sum to 1.0, got T1={t1_ratio}, T2={t2_ratio}, T3={t3_ratio} "
            f"(sum={t1_ratio + t2_ratio + t3_ratio:.6f})"
        )
    if min(t1_ratio, t2_ratio, t3_ratio) < 0.0:
        raise ValueError("Spatial task ratios must be non-negative")
    if not (0.0 <= replay_ratio < 0.5):
        raise ValueError(f"replay_ratio must be in [0.0, 0.5), got {replay_ratio}")
    if not (0.0 <= p1_system_prompt_ratio <= 1.0):
        raise ValueError(f"p1_system_prompt_ratio must be in [0.0, 1.0], got {p1_system_prompt_ratio}")
    if train_size <= 0 or (dev_size <= 0 and synth_val_jsonl_path is None):
        raise ValueError(f"train_size ({train_size}) and dev_size ({dev_size}) must be positive")

    tokenizer = Tokenizer.from_file(str(tokenizer_json)) if tokenizer_json is not None else None
    eval_index = load_eval_dedup_index(eval_dedup_jsonls or [])

    # 1. Load, normalize, length-filter, and eval-dedup certified Engine A synthetic spatial rows.
    raw_spatial = _load_jsonl_files(spatial_jsonl_paths)
    if not raw_spatial:
        raise ValueError(f"No spatial rows loaded from {[str(p) for p in spatial_jsonl_paths]}")

    spatial_candidates: list[dict[str, Any]] = []
    filtered_over_length_spatial = 0
    dedup_eval_spatial = {"id_overlap": 0, "sha256": 0, "phash": 0}
    tainted_spatial_pairs: set[str] = set()
    all_input_pair_group_counts: dict[str, int] = defaultdict(int)

    for idx, (src_path, raw_item) in enumerate(raw_spatial):
        norm = _normalize_spatial_record(
            raw_item,
            base_dir=src_path.parent,
            tokenizer=tokenizer,
            soft_tokens_per_image=soft_tokens_per_image,
            fallback_idx=idx,
            is_real_anchor=False,
        )
        pg = _row_atomic_group_id(norm)
        if pg is not None:
            all_input_pair_group_counts[pg] += 1
        budget_toks = norm["p1_expanded_tokens"] if p1_system_prompt_ratio > 0.0 else norm["expanded_tokens"]
        if budget_toks > max_length:
            filtered_over_length_spatial += 1
            if pg is not None:
                tainted_spatial_pairs.add(pg)
            continue
        if norm["family_id"] in eval_index["family_ids"] or norm["scene_id"] in eval_index["scene_ids"]:
            dedup_eval_spatial["id_overlap"] += 1
            if pg is not None:
                tainted_spatial_pairs.add(pg)
            continue
        hit = _image_matches_index(
            norm["image_sha256"],
            norm["image_dhash"],
            eval_index["sha256s"],
            eval_index["dhashes"],
            phash_max_hamming,
            img_dct_phashes=norm["image_dct_phash"],
            ref_dct_phashes=eval_index["dct_phashes"],
        )
        if hit is not None:
            dedup_eval_spatial[hit] += 1
            if pg is not None:
                tainted_spatial_pairs.add(pg)
            continue
        spatial_candidates.append(norm)
    spatial_candidates, dropped_incomplete_spatial_pairs = _drop_incomplete_pair_groups(
        spatial_candidates, tainted_spatial_pairs
    )

    # Optional external pre-split Synth-Val JSONL (Engine A 15% val partition)
    external_dev_rows: list[dict[str, Any]] | None = None
    if synth_val_jsonl_path is not None:
        raw_val = _load_jsonl_files([synth_val_jsonl_path])
        if not raw_val:
            raise ValueError(f"No Synth-Val rows loaded from {synth_val_jsonl_path}")
        external_dev_rows = [
            _normalize_spatial_record(
                raw_item,
                base_dir=src_path.parent,
                tokenizer=tokenizer,
                soft_tokens_per_image=soft_tokens_per_image,
                fallback_idx=idx,
                is_real_anchor=False,
            )
            for idx, (src_path, raw_item) in enumerate(raw_val)
        ]

    # Optional Arm H Real Anchor rows (HB/LM forced-choice bare T2 & T3)
    real_anchor_candidates: list[dict[str, Any]] = []
    filtered_over_length_real = 0
    dedup_eval_real = {"id_overlap": 0, "sha256": 0, "phash": 0}
    tainted_real_eval_pairs: set[str] = set()
    if arm_norm == "H" and real_anchor_jsonl_paths:
        raw_real = _load_jsonl_files(real_anchor_jsonl_paths)
        if not raw_real:
            raise ValueError(f"No real anchor rows loaded from {[str(p) for p in real_anchor_jsonl_paths]}")
        for idx, (src_path, raw_item) in enumerate(raw_real):
            norm = _normalize_spatial_record(
                raw_item,
                base_dir=src_path.parent,
                tokenizer=tokenizer,
                soft_tokens_per_image=soft_tokens_per_image,
                fallback_idx=idx,
                is_real_anchor=True,
            )
            pg = _row_atomic_group_id(norm)
            if pg is not None:
                all_input_pair_group_counts[pg] += 1
            budget_toks = norm["p1_expanded_tokens"] if p1_system_prompt_ratio > 0.0 else norm["expanded_tokens"]
            if budget_toks > max_length:
                filtered_over_length_real += 1
                if pg is not None:
                    tainted_real_eval_pairs.add(pg)
                continue
            if norm["family_id"] in eval_index["family_ids"] or norm["scene_id"] in eval_index["scene_ids"]:
                dedup_eval_real["id_overlap"] += 1
                if pg is not None:
                    tainted_real_eval_pairs.add(pg)
                continue
            hit = _image_matches_index(
                norm["image_sha256"],
                norm["image_dhash"],
                eval_index["sha256s"],
                eval_index["dhashes"],
                phash_max_hamming,
                img_dct_phashes=norm["image_dct_phash"],
                ref_dct_phashes=eval_index["dct_phashes"],
            )
            if hit is not None:
                dedup_eval_real[hit] += 1
                if pg is not None:
                    tainted_real_eval_pairs.add(pg)
                continue
            real_anchor_candidates.append(norm)
    real_anchor_candidates, dropped_incomplete_real_pairs = _drop_incomplete_pair_groups(
        real_anchor_candidates, tainted_real_eval_pairs
    )

    # 2. Compute exact allocations and select train vs Synth-Val splits.
    v5_quotas: dict[str, int] | None = None
    fam_weights = {"T1": t1_ratio, "T2": t2_ratio, "T3": t3_ratio}
    dev_spatial_targets = _largest_remainder_counts(dev_size, fam_weights) if external_dev_rows is None else {}

    if arm_norm is not None:
        v5_quotas = compute_v5_arm_slot_quotas(train_size, arm_norm)
        target_replay = v5_quotas["replay"]
        spatial_train_rows, dev_rows, cross_split_dropped = _select_v5_arm_splits(
            spatial_candidates,
            real_anchor_candidates=real_anchor_candidates,
            external_dev_rows=external_dev_rows,
            arm=arm_norm,
            quotas=v5_quotas,
            dev_targets=dev_spatial_targets,
            seed=seed,
            phash_max_hamming=phash_max_hamming,
            allow_nl_modes=allow_nl_modes,
        )
    else:
        target_replay = round(train_size * replay_ratio)
        target_spatial_train = train_size - target_replay
        train_spatial_targets = _largest_remainder_counts(target_spatial_train, fam_weights)
        spatial_train_rows, dev_rows, cross_split_dropped = _select_disjoint_spatial_splits(
            spatial_candidates,
            train_targets=train_spatial_targets,
            dev_targets=dev_spatial_targets,
            seed=seed,
            phash_max_hamming=phash_max_hamming,
            external_dev_rows=external_dev_rows,
        )

    # Apply deterministic 50/50 P0/P1 system prompt mix to spatial TRAIN rows ONLY (keep Synth-Val clean/raw!).
    spatial_prompt_profiles = _apply_spatial_prompt_profiles(
        spatial_train_rows,
        p1_ratio=p1_system_prompt_ratio,
        tokenizer=tokenizer,
        soft_tokens_per_image=soft_tokens_per_image,
        seed=seed,
    )

    # 3. Load or generate concise replay rows, length-filter, and dedup against eval + Synth-Val.
    dev_shas = {s for r in dev_rows for s in r["image_sha256"]}
    dev_dhashes = [h for r in dev_rows for h in r["image_dhash"]]
    dev_dct_phashes = [h for r in dev_rows for h in r.get("image_dct_phash", [])]
    combined_eval_shas = eval_index["sha256s"] | dev_shas
    combined_eval_dhashes = eval_index["dhashes"] + dev_dhashes
    combined_eval_dct_phashes = eval_index["dct_phashes"] + dev_dct_phashes

    filtered_over_length_replay = 0
    dedup_eval_replay = {"sha256": 0, "phash": 0}
    replay_train_rows: list[dict[str, Any]] = []

    if target_replay > 0:
        if replay_jsonl_path is not None:
            raw_replay_pairs = _load_jsonl_files([replay_jsonl_path])
            replay_source_pairs: list[tuple[Path | None, dict[str, Any]]] = list(raw_replay_pairs)
        else:
            gen_count = (
                target_replay
                if target_replay % len(REPLAY_SLICES) == 0
                else (((target_replay // len(REPLAY_SLICES)) + 1) * len(REPLAY_SLICES))
            )
            gen_rows, _ = build_concise_replay_rows(
                total_rows=max(gen_count, len(REPLAY_SLICES)),
                seed=seed + 7000,
                max_completion_tokens=max_replay_completion_tokens,
                tokenizer_json=tokenizer_json,
                allow_synthetic_unit_test_vqa=allow_synthetic_unit_test_vqa,
                keep_pil_images=True,
            )
            replay_source_pairs = [(None, r) for r in gen_rows]

        by_replay_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for idx, (src_path, raw_item) in enumerate(replay_source_pairs):
            norm = _normalize_replay_record(
                raw_item,
                base_dir=src_path.parent if src_path is not None else None,
                tokenizer=tokenizer,
                soft_tokens_per_image=soft_tokens_per_image,
                max_replay_completion_tokens=max_replay_completion_tokens,
                fallback_idx=idx,
            )
            if norm["expanded_tokens"] > max_length:
                filtered_over_length_replay += 1
                continue
            hit = _image_matches_index(
                norm["image_sha256"],
                norm["image_dhash"],
                combined_eval_shas,
                combined_eval_dhashes,
                phash_max_hamming,
                img_dct_phashes=norm["image_dct_phash"],
                ref_dct_phashes=combined_eval_dct_phashes,
            )
            if hit is not None:
                dedup_eval_replay[hit] += 1
                continue
            by_replay_slice[norm["replay_slice"]].append(norm)

        slice_weights = {s: 1.0 / len(REPLAY_SLICES) for s in REPLAY_SLICES}
        slice_targets = _largest_remainder_counts(target_replay, slice_weights)
        rng_rep = random.Random(seed + 13)
        for sl in REPLAY_SLICES:
            pool = sorted(by_replay_slice[sl], key=lambda r: r["id"])
            rng_rep.shuffle(pool)
            need = slice_targets[sl]
            if len(pool) < need:
                raise ValueError(f"Insufficient replay rows in slice {sl!r}: needed {need}, got {len(pool)}")
            replay_train_rows.extend(pool[:need])

    train_rows = [*spatial_train_rows, *replay_train_rows]
    rng_shuffle = random.Random(seed + 99)
    rng_shuffle.shuffle(train_rows)

    # 4. Hard post-assembly invariants!
    train_families = {r["family_id"] for r in train_rows}
    dev_families = {r["family_id"] for r in dev_rows}
    train_scenes = {r["scene_id"] for r in train_rows}
    dev_scenes = {r["scene_id"] for r in dev_rows}
    if train_families & dev_families:
        raise AssertionError(
            f"family_id leakage across train/SynthDev300: {sorted(train_families & dev_families)[:5]}"
        )
    if train_scenes & dev_scenes:
        raise AssertionError(f"scene_id leakage across train/SynthDev300: {sorted(train_scenes & dev_scenes)[:5]}")

    train_shas = {s for r in train_rows for s in r["image_sha256"]}
    if train_shas & dev_shas:
        raise AssertionError("Exact image SHA-256 leakage detected between train and SynthDev300!")
    if train_shas & eval_index["sha256s"]:
        raise AssertionError("Exact image SHA-256 leakage detected between train and external eval set!")

    real_in_inspect_cnt = sum(1 for r in train_rows if r.get("domain") == "real" and r["mode"] == "inspect")
    real_in_abst_cnt = sum(
        1
        for r in train_rows
        if r.get("domain") == "real"
        and (r.get("include_abstention_option") or r["eval_meta"].get("abstention_option") is not None)
    )
    if real_in_inspect_cnt > 0 or real_in_abst_cnt > 0:
        raise AssertionError(
            f"I(Y;D|S)=0 violation: real_in_inspect={real_in_inspect_cnt}, real_in_abstention={real_in_abst_cnt}"
        )

    # Hard atomic `pair_group_id`/`bundle_id` invariant: ZERO split groups across train/dev or mid-selection!
    train_pg_counts: dict[str, int] = defaultdict(int)
    for r in train_rows:
        ag = _row_atomic_group_id(r)
        if ag is not None:
            train_pg_counts[ag] += 1
    dev_pg_counts: dict[str, int] = defaultdict(int)
    for r in dev_rows:
        ag = _row_atomic_group_id(r)
        if ag is not None:
            dev_pg_counts[ag] += 1
    cross_pg = sorted(set(train_pg_counts) & set(dev_pg_counts))
    if cross_pg:
        raise AssertionError(f"Atomic pair_group_id/bundle_id split across train/SynthDev300: {cross_pg[:5]}")
    partial_train_pg = sorted(
        pg for pg, cnt in train_pg_counts.items() if cnt != all_input_pair_group_counts.get(pg, cnt)
    )
    if partial_train_pg:
        raise AssertionError(f"Incomplete pair_group_id/bundle_id sampled into train: {partial_train_pg[:5]}")
    partial_dev_pg = sorted(
        pg
        for pg, cnt in dev_pg_counts.items()
        if external_dev_rows is None and cnt != all_input_pair_group_counts.get(pg, cnt)
    )
    if partial_dev_pg:
        raise AssertionError(f"Incomplete pair_group_id/bundle_id sampled into SynthDev300: {partial_dev_pg[:5]}")

    max_obs_train_toks = max(r["expanded_tokens"] for r in train_rows)
    max_obs_dev_toks = max(r["expanded_tokens"] for r in dev_rows)
    if max_obs_train_toks > max_length or max_obs_dev_toks > max_length:
        raise AssertionError(
            f"Over-length row survived pre-filtering: train_max={max_obs_train_toks}, "
            f"dev_max={max_obs_dev_toks}, budget={max_length}"
        )

    token_share_report = compute_token_share_report(
        train_rows,
        min_spatial_token_share=min_spatial_token_share,
        max_replay_token_share=max_replay_token_share,
    )

    # 5. Save HF DatasetDict (<=256MB Arrow shards, disk-backed generator -> avoids 2GB Arrow binary overflow!)
    output_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = output_dir / "hf_dataset"
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    tmp_hf_cache = output_dir / "_tmp_hf_gen_cache"
    if tmp_hf_cache.exists():
        shutil.rmtree(tmp_hf_cache, ignore_errors=True)
    ds_dict: DatasetDict | None = None
    try:
        ds_dict = DatasetDict(
            {
                "train": _to_hf_dataset(train_rows, cache_dir=tmp_hf_cache, split_name="train"),
                "test": _to_hf_dataset(dev_rows, cache_dir=tmp_hf_cache, split_name="test"),
            }
        )
        ds_dict.save_to_disk(str(hf_dir), max_shard_size="256MB")
    finally:
        ds_dict = None
        gc.collect()
        shutil.rmtree(tmp_hf_cache, ignore_errors=True)

    train_jsonl_path = _export_train_records_jsonl(train_rows, output_dir)
    dev_jsonl_path = _export_synth_dev_jsonl(dev_rows, output_dir)

    slot_counts: dict[str, int] = {}
    for r in train_rows:
        sk = str(r.get("slot_stratum") or r["task_family"])
        if sk in {"T2_mcq_fc", "T3_mcq_fc"}:
            sk = f"{sk}_{'real' if r.get('domain') == 'real' else 'synth'}"
        slot_counts[sk] = slot_counts.get(sk, 0) + 1
    domain_counts: dict[str, int] = {}
    for r in train_rows:
        dom = str(r.get("domain") or "synthetic")
        domain_counts[dom] = domain_counts.get(dom, 0) + 1

    prompt_profiles_by_stratum: dict[str, dict[str, int]] = {}
    for r in spatial_train_rows:
        skey = f"{r['task_family']}:{r.get('slot_stratum') or r['mode']}:{r.get('domain') or 'synthetic'}"
        entry = prompt_profiles_by_stratum.setdefault(skey, {"P0": 0, "P1": 0, "total": 0})
        prof = str(r.get("prompt_profile") or "P0")
        entry[prof] = entry.get(prof, 0) + 1
        entry["total"] += 1

    mode_counts: dict[str, int] = {}
    for r in spatial_train_rows:
        mk = str(r["mode"])
        mode_counts[mk] = mode_counts.get(mk, 0) + 1

    manifest: dict[str, Any] = {
        "schema_version": "trace-factory-v5" if arm_norm is not None else "v4.5-lean",
        "arm": arm_norm,
        "v5_slot_quotas": v5_quotas,
        "seed": seed,
        "output_dir": str(output_dir),
        "hf_dataset_dir": str(hf_dir),
        "train_records_jsonl": str(train_jsonl_path),
        "synth_dev_300_jsonl": str(dev_jsonl_path),
        "tokenizer_used": str(tokenizer_json) if tokenizer_json is not None else "word_punct_fallback",
        "max_length": max_length,
        "soft_tokens_per_image": soft_tokens_per_image,
        "observed_max_expanded_tokens": {"train": max_obs_train_toks, "synth_dev_300": max_obs_dev_toks},
        "requested_mix": {
            "arm": arm_norm,
            "train_size": train_size,
            "dev_size": len(dev_rows),
            "replay_ratio": replay_ratio,
            "p1_system_prompt_ratio": p1_system_prompt_ratio,
            "T1": t1_ratio,
            "T2": t2_ratio,
            "T3": t3_ratio,
        },
        "split_counts": {
            "train_total": len(train_rows),
            "train_spatial": len(spatial_train_rows),
            "train_replay": len(replay_train_rows),
            "train_inspect": sum(1 for r in spatial_train_rows if r["mode"] == "inspect"),
            "train_mcq_bare": sum(1 for r in spatial_train_rows if r["mode"] == "mcq_bare"),
            "train_by_mode": dict(sorted(mode_counts.items())),
            "train_by_domain": domain_counts,
            "train_by_slot_stratum": dict(sorted(slot_counts.items())),
            "train_real_in_inspect": real_in_inspect_cnt,
            "train_real_in_abstention_mcq": real_in_abst_cnt,
            "train_spatial_prompt_profiles": spatial_prompt_profiles,
            "train_spatial_prompt_profiles_by_stratum": dict(sorted(prompt_profiles_by_stratum.items())),
            "train_by_task_family": {
                tf: sum(1 for r in spatial_train_rows if r["task_family"] == tf) for tf in TASK_FAMILIES
            },
            "synth_dev_300_total": len(dev_rows),
            "synth_dev_300_by_task_family": {
                tf: sum(1 for r in dev_rows if r["task_family"] == tf) for tf in TASK_FAMILIES
            },
        },
        "disjointness_verified": {
            "train_unique_families": len(train_families),
            "dev_unique_families": len(dev_families),
            "family_id_overlap": 0,
            "scene_id_overlap": 0,
            "image_sha256_overlap": 0,
            "pair_group_id_splits": 0,
            "train_atomic_pair_groups": len(train_pg_counts),
            "real_in_inspect_or_abstention": 0,
        },
        "filtering_and_dedup": {
            "phash_max_hamming": phash_max_hamming,
            "eval_dedup_sources": [str(p) for p in (eval_dedup_jsonls or [])],
            "eval_dedup_images_indexed": eval_index["eval_image_count"],
            "filtered_over_length_spatial": filtered_over_length_spatial,
            "filtered_over_length_real_anchor": filtered_over_length_real,
            "filtered_over_length_replay": filtered_over_length_replay,
            "dedup_eval_spatial": dedup_eval_spatial,
            "dedup_eval_real_anchor": dedup_eval_real,
            "dedup_eval_replay": dedup_eval_replay,
            "dedup_cross_split_spatial": cross_split_dropped,
            "dropped_incomplete_pair_groups_spatial": dropped_incomplete_spatial_pairs,
            "dropped_incomplete_pair_groups_real_anchor": dropped_incomplete_real_pairs,
        },
        "supervised_token_shares": token_share_report,
    }
    manifest_path = output_dir / "provenance_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Assemble Gemma-TRACE v5 / v4.5-Lean Pilot/Full dataset + Synth-Val.")
    parser.add_argument(
        "--spatial-jsonl",
        required=True,
        action="append",
        type=Path,
        help="Path to certified Engine A synthetic spatial JSONL file or directory (repeatable).",
    )
    parser.add_argument(
        "--arm",
        choices=list(VALID_V5_ARMS),
        default=None,
        help="Section 5.1 exact deterministic slot reservation arm: 'S' (pure synth) or 'H' (synth + 16%% real HB/LM).",
    )
    parser.add_argument(
        "--real-anchor-jsonl",
        action="append",
        type=Path,
        default=[],
        help="Arm H ONLY: certified HB/LM forced-choice mcq_bare T2/T3 real anchor JSONL (repeatable).",
    )
    parser.add_argument(
        "--synth-val-jsonl",
        type=Path,
        default=None,
        help="Optional pre-split Engine A 15%% Val JSONL (if omitted, splits disjoint dev_size families from spatial).",
    )
    parser.add_argument("--replay-jsonl", type=Path, default=None, help="Pre-built concise replay JSONL.")
    parser.add_argument(
        "--allow-synthetic-unit-test-vqa",
        action="store_true",
        help="Offline CPU unit tests ONLY: unlock procedural VQA replay if --replay-jsonl is omitted.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--eval-dedup-jsonl",
        action="append",
        type=Path,
        default=[],
        help="Optional external eval JSONL(s) (e.g. Real-Val, CF-Bench) for SHA-256 + dHash dedup.",
    )
    parser.add_argument("--tokenizer-json", type=Path, default=None)
    parser.add_argument("--train-size", type=int, default=DEFAULT_TRAIN_SIZE)
    parser.add_argument("--dev-size", type=int, default=DEFAULT_DEV_SIZE)
    parser.add_argument("--replay-ratio", type=float, default=DEFAULT_REPLAY_RATIO)
    parser.add_argument("--t1-ratio", type=float, default=DEFAULT_T1_RATIO)
    parser.add_argument("--t2-ratio", type=float, default=DEFAULT_T2_RATIO)
    parser.add_argument("--t3-ratio", type=float, default=DEFAULT_T3_RATIO)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--soft-tokens-per-image", type=int, default=DEFAULT_SOFT_TOKENS_PER_IMAGE)
    parser.add_argument("--max-replay-completion-tokens", type=int, default=DEFAULT_MAX_COMPLETION_TOKENS)
    parser.add_argument("--phash-max-hamming", type=int, default=DEFAULT_PHASH_MAX_HAMMING)
    parser.add_argument("--min-spatial-token-share", type=float, default=DEFAULT_MIN_SPATIAL_TOKEN_SHARE)
    parser.add_argument("--max-replay-token-share", type=float, default=DEFAULT_MAX_REPLAY_TOKEN_SHARE)
    parser.add_argument("--p1-system-prompt-ratio", type=float, default=DEFAULT_P1_SYSTEM_PROMPT_RATIO)
    parser.add_argument(
        "--allow-nl-modes",
        action="store_true",
        help="Allow natural-language transfer SFT modes (`short_answer`, `yes_no`, `open_abstain`) inside v5 Arm S/H slots.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    manifest = assemble_v45_dataset(
        spatial_jsonl_paths=args.spatial_jsonl,
        output_dir=args.output_dir,
        arm=args.arm,
        real_anchor_jsonl_paths=args.real_anchor_jsonl or None,
        synth_val_jsonl_path=args.synth_val_jsonl,
        replay_jsonl_path=args.replay_jsonl,
        allow_synthetic_unit_test_vqa=args.allow_synthetic_unit_test_vqa,
        eval_dedup_jsonls=args.eval_dedup_jsonl,
        tokenizer_json=args.tokenizer_json,
        train_size=args.train_size,
        dev_size=args.dev_size,
        replay_ratio=args.replay_ratio,
        t1_ratio=args.t1_ratio,
        t2_ratio=args.t2_ratio,
        t3_ratio=args.t3_ratio,
        max_length=args.max_length,
        soft_tokens_per_image=args.soft_tokens_per_image,
        max_replay_completion_tokens=args.max_replay_completion_tokens,
        phash_max_hamming=args.phash_max_hamming,
        min_spatial_token_share=args.min_spatial_token_share,
        max_replay_token_share=args.max_replay_token_share,
        p1_system_prompt_ratio=args.p1_system_prompt_ratio,
        allow_nl_modes=args.allow_nl_modes,
        seed=args.seed,
    )
    rendered = json.dumps(manifest, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)


if __name__ == "__main__":
    main()
