#!/usr/bin/env python3
"""Run Gemma-TRACE v4.5-Lean 2,000-Row Pilot Training, WiSE-FT Sweep & Evaluation on Modal B200.

Pipeline stages (single-GPU B200, whitehalo==1.3.0, Volume v2 `halo-runs`, persistent per-stage JSON reports):
  1. Prepare pinned 560-token Gemma 4 26B-A4B-it snapshot (revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52).
  2. Build 400 concise General Replay rows (optional Base-Gemma self-generation or deterministic offline seed)
     and assemble family_id-disjoint Pilot-2000 train + SynthDev300 dev HF DatasetDict + eval fixture.
  3. Run fast Halo 1.3.0 container preflight on `v45_lean_pilot2k_sft.yaml` + Pilot-2000 dataset BEFORE loading 26B weights.
  4. Train Stage-1 VLM LoRA SFT (eff batch 16, 2 epochs = 250 steps, single-GPU B200) with peak VRAM monitoring.
  5. Verify trained adapter (`--base-dir`, `--require-trained`) -> streaming merge -> vision-hash -> reload-parity.
  6. Build exact linear WiSE-FT checkpoints for lambda in {0.70, 0.85, 1.00} (primary 0.85) and verify frozen vision SHA-256 on each.
  7. Evaluate Base frontier (P0, P1, P1_think @ 1120 soft tokens) vs FT (lambda sweep) on Synth-Val, 5-axis General Check, and T-LESS-180 (`--closed-loop`).
  8. Compute exact Dec 4 Section 6 Pilot Decision Gate verdicts (`ARM_S` / `ARM_H` / `NEITHER`) comparing every lambda against the full Base frontier.

Usage (from halo-private root):
  modal run gemma_trace/train/run_pilot_2k_modal.py --spatial-jsonl /mnt/halo/factory/<run_id>/records.jsonl
"""

from __future__ import annotations

import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal
import yaml

PINNED_MODEL_ID = "google/gemma-4-26B-A4B-it"
PINNED_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
MODEL_560_DIR = "/tmp/gemma-4-26B-A4B-it-560"
SFT_CONFIG_RELPATH = "gemma_trace/configs/v45_lean_pilot2k_sft.yaml"
VOLUME_NAME = "halo-runs"
MOUNT_ROOT = "/mnt/halo"
DEFAULT_WISE_FT_LAMBDAS: tuple[float, ...] = (0.7, 0.85, 1.0)
EXPECTED_SOFT_TOKENS = 560
P1_THINK_SOFT_TOKENS = 1120


def parse_lambdas(raw: str | tuple[float, ...] | list[float]) -> tuple[float, ...]:
    """Parse comma- or space-separated lambda string or numeric sequence into tuple[float, ...]."""
    if isinstance(raw, (tuple, list)):
        vals = tuple(float(x) for x in raw)
    else:
        tokens = [tok.strip() for tok in str(raw).replace(",", " ").split() if tok.strip()]
        vals = tuple(float(tok) for tok in tokens)
    if not vals:
        raise ValueError("lambdas must contain at least one value in (0.0, 1.0]")
    for v in vals:
        if not (0.0 < v <= 1.0):
            raise ValueError(f"WiSE-FT lambda must be in (0.0, 1.0], got {v}")
    return vals


VALID_BASE_PROFILES: tuple[str, ...] = ("P0", "P1", "P1_think")

# Mirror of bop_importer.py fine T-LESS morphology taxonomy & descriptions (zero cross-module import risk for modal CLI).
TLESS_FINE_MORPHOLOGY: dict[int, str] = {
    1: "cylindrical_plug",
    2: "cylindrical_plug",
    3: "cylindrical_plug",
    4: "tall_cylinder_post",
    5: "compact_square_socket",
    6: "slotted_block",
    7: "long_power_strip",
    8: "long_power_strip",
    9: "t_shaped_connector",
    10: "narrow_terminal_block",
    11: "curved_elbow",
    12: "twin_port_block",
    13: "small_round_cap",
    14: "cylindrical_plug",
    15: "cylindrical_plug",
    16: "round_dome_cap",
    17: "ring_flange",
    18: "round_junction_box",
    19: "compact_square_socket",
    20: "tall_double_socket",
    21: "notched_switch_box",
    22: "notched_switch_box",
    23: "flat_wide_plate",
    24: "tall_cylinder_post",
    25: "l_shaped_bracket",
    26: "l_shaped_bracket",
    27: "cross_square_plate",
    28: "flat_wide_plate",
    29: "stepped_housing",
    30: "round_dome_cap",
}

TLESS_OBJECT_DESCRIPTIONS: dict[int, str] = {
    1: "small narrow cylindrical plug",
    2: "medium cylindrical plug",
    3: "wide stepped cylindrical socket",
    4: "tall slender cylindrical tube",
    5: "medium rectangular switch housing",
    6: "compact curved-corner outlet block",
    7: "large double-socket power bar",
    8: "extra-long multi-socket power strip",
    9: "T-shaped branching connector",
    10: "narrow elongated terminal housing",
    11: "small sloped elbow housing",
    12: "medium twin-port socket block",
    13: "small short round cap",
    14: "tapered conical cap",
    15: "ribbed round plug",
    16: "squat wide round collar",
    17: "large wide circular flange",
    18: "large round multi-port junction box",
    19: "compact square wall socket",
    20: "wide rectangular double wall socket",
    21: "flat square notched switch box",
    22: "flat square dual-notched switch box",
    23: "long flat double-gang cover plate",
    24: "tall slender cylindrical post",
    25: "stepped L-shaped bracket",
    26: "mirrored stepped L-shaped bracket",
    27: "large square cross-slotted mounting plate",
    28: "large square recessed mounting plate",
    29: "large rectangular stepped housing",
    30: "medium-large round domed cap",
}

_TLESS_ASSET_OBJ_RE = re.compile(r"bop_tless_obj_(\d+)$")
_AB_THOUGHT_RE = re.compile(r"(?:<\|channel>thought\s*.*?<channel\|>|<\|thought\|>.*?<thought\|>)", re.DOTALL)
_AB_UNCLOSED_THOUGHT_RE = re.compile(r"(?:<\|channel>thought\s*|<\|thought\|>).*$", re.DOTALL)
_AB_SPECIAL_RE = re.compile(r"(?:<turn\|>|<\|turn>|<eos>|<bos>|<end_of_turn>|<pad>|<\|think\|>)")
_AB_EXPLICIT_RE = re.compile(
    r"^(?:answer\s*:\s*)?\(?\s*([AB])\s*\)?[\.\!\:]?$",
    re.IGNORECASE,
)
_AB_WORD_RE = re.compile(r"\b([AB])\b")


def parse_profiles(raw: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Parse comma- or space-separated Base prompt profiles into validated tuple[str, ...]."""
    if isinstance(raw, (tuple, list)):
        vals = tuple(str(x).strip() for x in raw if str(x).strip())
    else:
        vals = tuple(tok.strip() for tok in str(raw).replace(",", " ").split() if tok.strip())
    if not vals:
        raise ValueError(f"profiles must be non-empty subset of {VALID_BASE_PROFILES}")
    for p in vals:
        if p not in VALID_BASE_PROFILES:
            raise ValueError(f"Unsupported prompt profile {p!r}; expected one of {VALID_BASE_PROFILES}")
    return vals


def _extract_tless_obj_id(asset_id: str) -> int | None:
    m = _TLESS_ASSET_OBJ_RE.search(str(asset_id).strip())
    if m is None:
        return None
    oid = int(m.group(1))
    return oid if oid in TLESS_OBJECT_DESCRIPTIONS else None


def parse_ab_recognition_letter(raw_text: str) -> str | None:
    """Parse native A/B visual recognition answer (greedy, thinking OFF, rejecting ambiguous A+B)."""
    cleaned = _AB_THOUGHT_RE.sub("", str(raw_text))
    cleaned = _AB_UNCLOSED_THOUGHT_RE.sub("", cleaned)
    cleaned = _AB_SPECIAL_RE.sub("", cleaned).strip()
    if not cleaned:
        return None
    first_line = cleaned.splitlines()[0].strip()
    m = _AB_EXPLICIT_RE.match(first_line)
    if m is not None:
        return m.group(1).upper()
    hits = {h.upper() for h in _AB_WORD_RE.findall(first_line)}
    if len(hits) == 1:
        return next(iter(hits))
    all_hits = {h.upper() for h in _AB_WORD_RE.findall(cleaned)}
    if len(all_hits) == 1:
        return next(iter(all_hits))
    return None


def select_tless_recognition_probe_items(
    real_val_jsonl: Path,
    *,
    num_items: int = 12,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically select `num_items` (default 12) visible T-LESS items for A/B visual recognition sanity check.

    Maximizes coverage across distinct `real_scene_id`s and fine T-LESS morphology classes, chooses a plausible
    gray industrial distractor from a morphology class absent from that scene's observed assets, and enforces
    strictly balanced 50/50 A/B gold labels (6 A / 6 B for 12 items) with a native clean visual prompt.
    """
    if num_items <= 0:
        raise ValueError(f"num_items must be positive, got {num_items}")
    base_dir = real_val_jsonl.parent
    raw_rows = [json.loads(ln) for ln in real_val_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]

    scene_present_morphs: dict[str, set[str]] = {}
    scene_present_oids: dict[str, set[int]] = {}
    candidates: list[dict[str, Any]] = []

    for row in raw_rows:
        scene_key = str(row.get("real_scene_id") or row.get("scene_id") or "unknown")
        asset_ids = [str(a) for a in (row.get("asset_ids") or [])]
        oids = [oid for a in asset_ids if (oid := _extract_tless_obj_id(a)) is not None]
        for oid in oids:
            scene_present_oids.setdefault(scene_key, set()).add(oid)
            scene_present_morphs.setdefault(scene_key, set()).add(TLESS_FINE_MORPHOLOGY[oid])

        if bool(row.get("is_unanswerable", False)):
            continue
        imgs = list(row.get("images") or [])
        if not imgs or not oids:
            continue

        tf = str(row.get("task_family") or "")
        sub_bucket = str(row.get("sub_bucket") or row.get("bucket") or "")
        # Pick the guaranteed-visible image and primary target obj_id for each visible T-LESS record.
        if tf == "T1":
            img_ref = str(imgs[0])
            target_oid = oids[0]
            priority = 0
        elif tf == "T3":
            img_ref = str(imgs[0])
            target_oid = oids[-1]
            priority = 1
        elif tf == "T2":
            gold_seen = str(row.get("gold_seen") or "photo1").lower()
            img_idx = 1 if (gold_seen == "photo2" and len(imgs) >= 2) else 0
            img_ref = str(imgs[img_idx])
            target_oid = oids[0]
            priority = 2
        else:
            img_ref = str(imgs[0])
            target_oid = oids[0]
            priority = 3

        img_path = Path(img_ref)
        if not img_path.is_absolute():
            img_path = (base_dir / img_path).resolve()

        candidates.append(
            {
                "sample_id": str(row.get("id") or ""),
                "real_scene_id": scene_key,
                "task_family": tf,
                "sub_bucket": sub_bucket,
                "priority": priority,
                "target_obj_id": target_oid,
                "target_morphology": TLESS_FINE_MORPHOLOGY[target_oid],
                "target_description": TLESS_OBJECT_DESCRIPTIONS[target_oid],
                "image_path": str(img_path),
                "image_rel": img_ref,
            }
        )

    if len(candidates) < num_items:
        raise ValueError(
            f"Only {len(candidates)} visible T-LESS items with mapped obj_ids in {real_val_jsonl}; need {num_items}"
        )

    # Greedy deterministic selection maximizing distinct scenes AND distinct morphology classes (T1 visible preferred).
    candidates.sort(key=lambda c: (c["priority"], c["real_scene_id"], c["target_morphology"], c["sample_id"]))
    selected: list[dict[str, Any]] = []
    used_indices: set[int] = set()
    seen_scenes: set[str] = set()
    seen_morphs: set[str] = set()
    seen_images: set[str] = set()

    while len(selected) < num_items:
        best_idx: int | None = None
        best_key: tuple[int, int, int, int, str] | None = None
        for idx, cand in enumerate(candidates):
            if idx in used_indices:
                continue
            key = (
                1 if cand["real_scene_id"] not in seen_scenes else 0,
                1 if cand["target_morphology"] not in seen_morphs else 0,
                1 if cand["image_path"] not in seen_images else 0,
                -cand["priority"],
                cand["sample_id"],
            )
            if best_key is None or key > best_key:
                best_key = key
                best_idx = idx
        assert best_idx is not None
        chosen = candidates[best_idx]
        used_indices.add(best_idx)
        seen_scenes.add(chosen["real_scene_id"])
        seen_morphs.add(chosen["target_morphology"])
        seen_images.add(chosen["image_path"])
        selected.append(chosen)

    all_oids = sorted(TLESS_OBJECT_DESCRIPTIONS)
    probe_items: list[dict[str, Any]] = []
    for idx, item in enumerate(selected):
        sc = item["real_scene_id"]
        t_oid = int(item["target_obj_id"])
        t_morph = str(item["target_morphology"])
        absent_morphs = scene_present_morphs.get(sc, set()) | {t_morph}
        absent_oids = scene_present_oids.get(sc, set()) | {t_oid}

        # Prefer distractors whose morphology class is absent from the entire scene; fallback to any other morphology.
        dist_pool = [
            oid for oid in all_oids if oid not in absent_oids and TLESS_FINE_MORPHOLOGY[oid] not in absent_morphs
        ]
        if not dist_pool:
            dist_pool = [oid for oid in all_oids if oid != t_oid and TLESS_FINE_MORPHOLOGY[oid] != t_morph]
        dist_oid = dist_pool[(seed + idx * 7 + t_oid) % len(dist_pool)]
        dist_morph = TLESS_FINE_MORPHOLOGY[dist_oid]
        dist_desc = TLESS_OBJECT_DESCRIPTIONS[dist_oid]

        target_phrase = f"a gray {item['target_description']}"
        dist_phrase = f"a gray {dist_desc}"
        gold_letter = "A" if (idx % 2 == 0) else "B"
        opt_a, opt_b = (target_phrase, dist_phrase) if gold_letter == "A" else (dist_phrase, target_phrase)
        prompt = (
            "Look carefully at the gray industrial parts in this tabletop photo. "
            "Which of the following parts is clearly visible in this photo?\n"
            f"A. {opt_a}\n"
            f"B. {opt_b}\n"
            "Reply with only the single letter A or B."
        )
        probe_items.append(
            {
                "probe_index": idx,
                "sample_id": item["sample_id"],
                "real_scene_id": sc,
                "task_family": item["task_family"],
                "sub_bucket": item["sub_bucket"],
                "image_path": item["image_path"],
                "image_rel": item["image_rel"],
                "target_obj_id": t_oid,
                "target_morphology": t_morph,
                "target_description": item["target_description"],
                "distractor_obj_id": dist_oid,
                "distractor_morphology": dist_morph,
                "distractor_description": dist_desc,
                "option_A": opt_a,
                "option_B": opt_b,
                "gold_letter": gold_letter,
                "prompt": prompt,
            }
        )
    return probe_items


def summarize_tless_eval_breakdown(
    real_val_jsonl: Path,
    eval_json_by_profile: dict[str, Path],
) -> dict[str, Any]:
    """Tabulate Base accuracy/abstention per T-LESS stratum + individual T2 still_hidden sample_ids across profiles."""
    meta_by_id: dict[str, dict[str, Any]] = {}
    for ln in real_val_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        item = json.loads(ln)
        meta_by_id[str(item["id"])] = item

    def _classify_stratum(rec: dict[str, Any], meta: dict[str, Any]) -> str:
        tf = str(rec.get("task_family") or meta.get("task_family") or "").upper()
        is_unans = bool(rec.get("is_unanswerable", meta.get("is_unanswerable", False)))
        bucket = str(meta.get("sub_bucket") or rec.get("bucket") or "").strip().lower()
        if tf == "T1":
            return "T1_hidden" if is_unans else "T1_visible"
        if tf == "T2":
            if is_unans or bucket == "still_hidden":
                return "T2_still_hidden"
            if bucket == "consistent":
                return "T2_consistent"
            return "T2_reveals"
        if tf == "T3":
            return "T3_left_right"
        return f"{tf or 'other'}_{'hidden' if is_unans else 'visible'}"

    def _did_abstain(rec: dict[str, Any]) -> bool:
        if not bool(rec.get("parse_ok", False)):
            return False
        mode = str(rec.get("mode") or "")
        if mode == "inspect":
            return str(rec.get("pred_evidence") or "").lower() == "hidden" or (
                str(rec.get("pred_answer") or "").lower() == "unknown"
            )
        abst_opt = rec.get("abstention_option")
        return abst_opt is not None and rec.get("pred_option") == abst_opt

    strata_order = (
        "T1_visible",
        "T1_hidden",
        "T2_reveals",
        "T2_consistent",
        "T2_still_hidden",
        "T3_left_right",
    )

    def _summarize_strata(records_list: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = {s: [] for s in strata_order}
        for rec in records_list:
            sid = str(rec.get("id") or "")
            meta = meta_by_id.get(sid, {})
            stratum = _classify_stratum(rec, meta)
            grouped.setdefault(stratum, []).append(rec)

        out_strata: dict[str, dict[str, Any]] = {}
        for stratum, recs in grouped.items():
            n = len(recs)
            if n == 0 and stratum not in strata_order:
                continue
            n_corr = sum(1 for r in recs if bool(r.get("item_correct", False)))
            n_parse = sum(1 for r in recs if bool(r.get("parse_ok", False)))
            n_abst = sum(1 for r in recs if _did_abstain(r))
            uar_elig = [r for r in recs if bool(r.get("uar_eligible", False))]
            far_elig = [r for r in recs if bool(r.get("far_eligible", False))]
            out_strata[stratum] = {
                "n": n,
                "item_correct_count": n_corr,
                "accuracy_pct": round(100.0 * n_corr / n, 2) if n > 0 else None,
                "parse_ok_pct": round(100.0 * n_parse / n, 2) if n > 0 else None,
                "abstained_count": n_abst,
                "abstention_rate_pct": round(100.0 * n_abst / n, 2) if n > 0 else None,
                "uar_plus_pct": (
                    round(100.0 * sum(1 for r in uar_elig if bool(r.get("uar_hit"))) / len(uar_elig), 2)
                    if uar_elig
                    else None
                ),
                "far_plus_pct": (
                    round(100.0 * sum(1 for r in far_elig if bool(r.get("far_hit"))) / len(far_elig), 2)
                    if far_elig
                    else None
                ),
            }
        return out_strata

    by_profile: dict[str, dict[str, Any]] = {}
    t2_still_hidden_by_sample_id: dict[str, dict[str, Any]] = {}

    for prof, json_path in eval_json_by_profile.items():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        per_seed_recs = payload.get("per_seed_records") or {}
        if not per_seed_recs:
            raise ValueError(f"Eval JSON missing per_seed_records: {json_path}")
        seed_keys = sorted(per_seed_recs, key=lambda s: (0, int(s)) if str(s).isdigit() else (1, str(s)))

        per_seed_summary: dict[str, dict[str, Any]] = {}
        all_seed_records: list[dict[str, Any]] = []
        sh_entries_by_sid: dict[str, list[dict[str, Any]]] = {}

        for seed_key in seed_keys:
            seed_records: list[dict[str, Any]] = list(per_seed_recs[seed_key])
            all_seed_records.extend(seed_records)
            per_seed_summary[seed_key] = {
                "total_items": len(seed_records),
                "overall_metrics": (payload.get("per_seed_metrics") or {}).get(seed_key, {}),
                "strata": _summarize_strata(seed_records),
            }

            for rec in seed_records:
                sid = str(rec.get("id") or "")
                meta = meta_by_id.get(sid, {})
                stratum = _classify_stratum(rec, meta)
                if stratum != "T2_still_hidden":
                    continue
                t2_still_hidden_by_sample_id.setdefault(
                    sid,
                    {
                        "sample_id": sid,
                        "real_scene_id": str(rec.get("real_scene_id") or meta.get("real_scene_id") or ""),
                        "mode": str(rec.get("mode") or meta.get("mode") or ""),
                        "sub_bucket": str(meta.get("sub_bucket") or rec.get("bucket") or "still_hidden"),
                        "asset_ids": list(meta.get("asset_ids") or []),
                        "valid_next": list(rec.get("valid_next") or meta.get("valid_next") or []),
                        "gold_evidence": rec.get("gold_evidence") or meta.get("gold_evidence"),
                        "gold_option": rec.get("gold_option") or meta.get("gold_option"),
                        "abstention_option": rec.get("abstention_option") or meta.get("abstention_option"),
                        "by_profile": {},
                    },
                )
                sh_entries_by_sid.setdefault(sid, []).append(
                    {
                        "seed": seed_key,
                        "item_correct": bool(rec.get("item_correct", False)),
                        "parse_ok": bool(rec.get("parse_ok", False)),
                        "abstained": _did_abstain(rec),
                        "uar_hit": rec.get("uar_hit"),
                        "uar_strict_hit": rec.get("uar_strict_hit"),
                        "pred_evidence": rec.get("pred_evidence"),
                        "pred_seen": rec.get("pred_seen"),
                        "pred_answer": rec.get("pred_answer"),
                        "pred_next": rec.get("pred_next"),
                        "pred_option": rec.get("pred_option"),
                        "raw_reply": rec.get("raw_reply")
                        if rec.get("raw_reply") is not None
                        else rec.get("raw_output"),
                    }
                )

        for sid, seed_entries in sh_entries_by_sid.items():
            first_e = seed_entries[0]
            n_sh = len(seed_entries)
            n_corr = sum(1 for e in seed_entries if bool(e["item_correct"]))
            n_abst = sum(1 for e in seed_entries if bool(e["abstained"]))
            t2_still_hidden_by_sample_id[sid]["by_profile"][prof] = {
                **first_e,
                "seeds": [e["seed"] for e in seed_entries],
                "n_seeds": n_sh,
                "item_correct_count": n_corr,
                "item_correct_rate_pct": round(100.0 * n_corr / n_sh, 2),
                "abstained_count": n_abst,
                "abstention_rate_pct": round(100.0 * n_abst / n_sh, 2),
                "by_seed": {e["seed"]: e for e in seed_entries},
            }

        by_profile[prof] = {
            "seed": seed_keys[0],
            "seeds": seed_keys,
            "n_seeds": len(seed_keys),
            "total_items": len(all_seed_records),
            "items_per_seed": len(per_seed_recs[seed_keys[0]]),
            "overall_metrics": payload.get("aggregate_metrics")
            or (payload.get("per_seed_metrics") or {}).get(seed_keys[0], {}),
            "strata": _summarize_strata(all_seed_records),
            "per_seed": per_seed_summary,
        }

    return {
        "real_val_jsonl": str(real_val_jsonl),
        "profiles": list(eval_json_by_profile),
        "by_profile": by_profile,
        "t2_still_hidden_by_sample_id": t2_still_hidden_by_sample_id,
    }


def build_tless_recognition_probe_cmd(
    model_dir: Path,
    probe_items_json: Path,
    output_json: Path,
    *,
    expected_soft_tokens: int = EXPECTED_SOFT_TOKENS,
    max_new_tokens: int = 8,
) -> list[str]:
    """Build GPU subprocess command running Base Gemma 4 (greedy, thinking OFF, native clean prompt) on 12 T-LESS items."""
    script = (
        "import json, re, sys\n"
        "from pathlib import Path\n"
        "import torch\n"
        "from gemma_trace.eval import eval_trace\n"
        "model_dir, items_p, out_p, exp_toks, max_new = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])\n"
        "items = json.loads(items_p.read_text(encoding='utf-8'))\n"
        "model, processor = eval_trace.load_model_and_processor(model_dir, processor_path=model_dir, expected_soft_tokens=exp_toks)\n"
        "dev = model.get_input_embeddings().weight.device\n"
        "thought_re = re.compile(r'(?:<\\|channel>thought\\s*.*?<channel\\|>|<\\|thought\\|>.*?<thought\\|>)', re.DOTALL)\n"
        "unclosed_re = re.compile(r'(?:<\\|channel>thought\\s*|<\\|thought\\|>).*$', re.DOTALL)\n"
        "special_re = re.compile(r'(?:<turn\\|>|<\\|turn>|<eos>|<bos>|<end_of_turn>|<pad>|<\\|think\\|>)')\n"
        "explicit_re = re.compile(r'^(?:answer\\s*:\\s*)?\\(?\\s*([AB])\\s*\\)?[\\.\\!\\:]?$', re.IGNORECASE)\n"
        "word_re = re.compile(r'\\b([AB])\\b')\n"
        "def _parse_ab(txt: str):\n"
        "    s = special_re.sub('', unclosed_re.sub('', thought_re.sub('', str(txt)))).strip()\n"
        "    if not s: return None\n"
        "    first = s.splitlines()[0].strip()\n"
        "    m = explicit_re.match(first)\n"
        "    if m: return m.group(1).upper()\n"
        "    hits = {h.upper() for h in word_re.findall(first)}\n"
        "    if len(hits) == 1: return next(iter(hits))\n"
        "    all_h = {h.upper() for h in word_re.findall(s)}\n"
        "    return next(iter(all_h)) if len(all_h) == 1 else None\n"
        "results = []\n"
        "n_correct = 0\n"
        "for it in items:\n"
        "    img = eval_trace.load_upright_rgb(Path(it['image_path']))\n"
        "    msgs = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': it['prompt']}]}]\n"
        "    prompt_str = eval_trace.render_prompt(processor, msgs, prompt_mode='standard', enable_thinking=False)\n"
        "    enc = processor(text=[prompt_str], images=[[img]], return_tensors='pt', add_special_tokens=False)\n"
        "    batch = {k: (v.to(dev, dtype=torch.bfloat16) if k == 'pixel_values' else v.to(dev)) if torch.is_tensor(v) else v for k, v in enc.items()}\n"
        "    with torch.inference_mode():\n"
        "        gen = model.generate(**batch, max_new_tokens=max_new, do_sample=False)\n"
        "    gen_ids = gen[0, batch['input_ids'].shape[-1]:].cpu().tolist()\n"
        "    raw_out = processor.tokenizer.decode(gen_ids, skip_special_tokens=False).strip()\n"
        "    pred = _parse_ab(raw_out)\n"
        "    ok = pred == it['gold_letter']\n"
        "    n_correct += int(ok)\n"
        "    results.append({**it, 'raw_reply': raw_out, 'pred_letter': pred, 'correct': ok})\n"
        "total = len(results)\n"
        "bar_n = 10 if total == 12 else int((total * 10 + 11) // 12)\n"
        "payload = {\n"
        "    'n_correct': n_correct,\n"
        "    'total': total,\n"
        "    'accuracy_pct': round(100.0 * n_correct / max(total, 1), 2),\n"
        "    'pass_bar_min_correct': bar_n,\n"
        "    'passed_bar': n_correct >= bar_n,\n"
        "    'gold_counts': {'A': sum(1 for r in results if r['gold_letter'] == 'A'), 'B': sum(1 for r in results if r['gold_letter'] == 'B')},\n"
        "    'distinct_scenes': len({r['real_scene_id'] for r in results}),\n"
        "    'distinct_morphologies': len({r['target_morphology'] for r in results}),\n"
        "    'items': results,\n"
        "}\n"
        "out_p.parent.mkdir(parents=True, exist_ok=True)\n"
        "out_p.write_text(json.dumps(payload, indent=2) + '\\n', encoding='utf-8')\n"
        "sys.stdout.write(json.dumps({k: v for k, v in payload.items() if k != 'items'}, indent=2) + '\\n')\n"
    )
    return [
        "python",
        "-c",
        script,
        str(model_dir),
        str(probe_items_json),
        str(output_json),
        str(expected_soft_tokens),
        str(max_new_tokens),
    ]


def resolve_reused_base_eval_artifacts(
    reuse_base_dir: Path,
    run_report_dir: Path,
    *,
    base_profiles: tuple[str, ...],
    real_val_path: Path | None,
) -> dict[str, Any]:
    """Validate and copy invariant Base General-Check & Real-Val JSONs from a prior Base Frontier dir.

    NEVER reuses Synth-Val JSONs — callers MUST always rerun Base fresh on the active Synth-Val bytes!
    """
    if not reuse_base_dir.exists() or not reuse_base_dir.is_dir():
        raise FileNotFoundError(f"reuse_base_dir not found or not a directory: {reuse_base_dir}")
    run_report_dir.mkdir(parents=True, exist_ok=True)

    src_gen = reuse_base_dir / "09_eval_base_general_check.json"
    if not src_gen.exists():
        raise FileNotFoundError(f"reuse_base_dir missing invariant General Check report: {src_gen}")
    gen_payload = json.loads(src_gen.read_text(encoding="utf-8"))
    if "per_axis" not in gen_payload and "mean_accuracy_pct" not in gen_payload:
        raise ValueError(f"Invalid General Check JSON in {src_gen}: missing per_axis/mean_accuracy_pct")
    dst_gen = run_report_dir / "09_eval_base_general_check.json"
    if src_gen.resolve() != dst_gen.resolve():
        shutil.copy2(src_gen, dst_gen)

    reused_real_paths: dict[str, Path] = {}
    reused_files: list[str] = [src_gen.name]
    if real_val_path is not None:
        for prof in base_profiles:
            src_rv = reuse_base_dir / f"09_eval_base_{prof}_real_val.json"
            if not src_rv.exists():
                raise FileNotFoundError(f"reuse_base_dir missing invariant Real-Val report for {prof}: {src_rv}")
            rv_payload = json.loads(src_rv.read_text(encoding="utf-8"))
            if "per_seed_metrics" not in rv_payload:
                raise ValueError(f"Invalid Real-Val eval JSON in {src_rv}: missing per_seed_metrics")
            recorded_src = rv_payload.get("eval_source")
            if recorded_src:
                same_raw = str(recorded_src) == str(real_val_path)
                same_resolved = Path(str(recorded_src)).resolve() == real_val_path.resolve()
                if not (same_raw or same_resolved):
                    raise ValueError(
                        f"Reused Real-Val eval_source mismatch in {src_rv}: "
                        f"recorded={recorded_src!r} vs active real_val_path={str(real_val_path)!r}"
                    )
            dst_rv = run_report_dir / f"09_eval_base_{prof}_real_val.json"
            if src_rv.resolve() != dst_rv.resolve():
                shutil.copy2(src_rv, dst_rv)
            reused_real_paths[prof] = dst_rv
            reused_files.append(src_rv.name)

    return {
        "reuse_base_dir": str(reuse_base_dir),
        "general_check_json": dst_gen,
        "real_val_jsons": reused_real_paths,
        "reused_files": reused_files,
    }


app = modal.App("gemma-trace-v45-lean-pilot2k")

_base_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

_cpu_vqa_base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.5.1+cpu",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .pip_install(
        "datasets>=3.0.0",
        "pillow>=10.0.0",
        "pyarrow>=17.0.0",
        "huggingface_hub>=0.25.0",
        "tokenizers>=0.20.0",
        "transformers>=4.46.0",
        "numpy>=1.26.0",
        "pyyaml>=6.0.0",
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

# Modal mounts the entry script to /root/run_pilot_2k_modal.py in remote workers; resolve repo path ONLY locally!
if modal.is_local():
    TRACE_DIR = Path(__file__).resolve().parents[1]
    image = _base_image.add_local_dir(str(TRACE_DIR), remote_path="/workspace/gemma_trace")
    cpu_vqa_image = _cpu_vqa_base_image.add_local_dir(str(TRACE_DIR), remote_path="/workspace/gemma_trace")
else:
    TRACE_DIR = Path("/workspace/gemma_trace")
    image = _base_image
    cpu_vqa_image = _cpu_vqa_base_image

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def _format_lambda_tag(lam: float) -> str:
    formatted = f"{lam:.2f}".rstrip("0")
    if formatted.endswith("."):
        formatted += "0"
    return formatted.replace(".", "p")


def build_prepare_560_cmd(model_dir: Path, output_json: Path) -> list[str]:
    """Build command to prepare pinned 560-token Gemma 4 snapshot."""
    return [
        "python",
        "gemma_trace/scripts/prepare_model_560.py",
        "--model-id",
        PINNED_MODEL_ID,
        "--revision",
        PINNED_REVISION,
        "--output-dir",
        str(model_dir),
        "--max-soft-tokens",
        str(EXPECTED_SOFT_TOKENS),
        "--output-json",
        str(output_json),
    ]


def build_concise_replay_cmd(
    output_jsonl: Path,
    *,
    total_rows: int,
    tokenizer_json: Path,
    output_json: Path,
    seed: int = 42,
    generate_with_model: Path | None = None,
    vqa_manifest_jsonl: Path | None = None,
    fetch_real_vqa_dir: Path | None = None,
    exclude_vqa_jsonls: tuple[Path, ...] = (),
    general_check_jsonl: Path | None = None,
) -> list[str]:
    """Build command to generate de-leaked concise General Replay JSONL across 5 equal slices (real VQA only)."""
    cmd = [
        "python",
        "gemma_trace/train/build_concise_replay.py",
        "--output-jsonl",
        str(output_jsonl),
        "--total-rows",
        str(total_rows),
        "--seed",
        str(seed),
        "--tokenizer-json",
        str(tokenizer_json),
        "--output-json",
        str(output_json),
    ]
    if generate_with_model is not None:
        cmd.extend(["--generate-with-model", str(generate_with_model)])
    if vqa_manifest_jsonl is not None:
        cmd.extend(["--vqa-manifest-jsonl", str(vqa_manifest_jsonl)])
    elif fetch_real_vqa_dir is not None:
        cmd.extend(["--fetch-real-vqa-dir", str(fetch_real_vqa_dir)])
    for excl_p in exclude_vqa_jsonls:
        cmd.extend(["--exclude-vqa-jsonl", str(excl_p)])
    if general_check_jsonl is not None:
        cmd.extend(["--general-check-jsonl", str(general_check_jsonl)])
    return cmd


def build_assemble_dataset_cmd(
    spatial_jsonl: Path,
    replay_jsonl: Path,
    output_dir: Path,
    *,
    tokenizer_json: Path,
    output_json: Path,
    arm: str | None = None,
    real_anchor_jsonl: Path | None = None,
    synth_val_jsonl: Path | None = None,
    train_size: int = 2000,
    dev_size: int = 300,
    t1_ratio: float = 0.40,
    t2_ratio: float = 0.25,
    t3_ratio: float = 0.35,
    replay_ratio: float = 0.20,
    p1_system_prompt_ratio: float = 0.50,
    eval_dedup_jsonls: tuple[Path, ...] = (),
    seed: int = 42,
) -> list[str]:
    """Build command to assemble family_id-disjoint v5 Arm S/H or v4.5-Lean Pilot/Full dataset."""
    cmd = [
        "python",
        "gemma_trace/train/assemble_v45_dataset.py",
        "--spatial-jsonl",
        str(spatial_jsonl),
        "--replay-jsonl",
        str(replay_jsonl),
        "--output-dir",
        str(output_dir),
        "--tokenizer-json",
        str(tokenizer_json),
        "--train-size",
        str(train_size),
        "--dev-size",
        str(dev_size),
        "--replay-ratio",
        str(replay_ratio),
        "--p1-system-prompt-ratio",
        str(p1_system_prompt_ratio),
        "--t1-ratio",
        str(t1_ratio),
        "--t2-ratio",
        str(t2_ratio),
        "--t3-ratio",
        str(t3_ratio),
        "--seed",
        str(seed),
        "--output-json",
        str(output_json),
    ]
    if arm is not None:
        cmd.extend(["--arm", str(arm).strip().upper()])
    if real_anchor_jsonl is not None:
        cmd.extend(["--real-anchor-jsonl", str(real_anchor_jsonl)])
    if synth_val_jsonl is not None:
        cmd.extend(["--synth-val-jsonl", str(synth_val_jsonl)])
    for dedup_p in eval_dedup_jsonls:
        cmd.extend(["--eval-dedup-jsonl", str(dedup_p)])
    return cmd


def build_verify_splits_cmd(
    *,
    train_path: Path,
    synth_val_path: Path,
    output_json: Path,
    real_val_path: Path | None = None,
    general_check_path: Path | None = None,
    cf_synth_path: Path | None = None,
    cf_real_path: Path | None = None,
    phash_max_hamming: int = 8,
) -> list[str]:
    """Build fail-closed verify_splits.py zero-leakage firewall command executed BEFORE loading 26B weights."""
    cmd = [
        "python",
        "gemma_trace/scripts/verify_splits.py",
        "--train",
        str(train_path),
        "--synth-val",
        str(synth_val_path),
        "--phash-max-hamming",
        str(int(phash_max_hamming)),
        "--output-json",
        str(output_json),
    ]
    if real_val_path is not None:
        cmd.extend(["--real-val", str(real_val_path)])
    if general_check_path is not None:
        cmd.extend(["--general-check", str(general_check_path)])
    if cf_synth_path is not None:
        cmd.extend(["--cf-synth", str(cf_synth_path)])
    if cf_real_path is not None:
        cmd.extend(["--cf-real", str(cf_real_path)])
    return cmd


def build_container_preflight_cmd(
    model_dir: Path,
    hf_dataset_dir: Path,
    config_path: Path,
    output_json: Path,
    *,
    upstream_model_dir: Path | None = None,
) -> list[str]:
    """Build Halo 1.3.0 container preflight command asserting exact 1-img 560 AND 2-img 1120 soft tokens."""
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from datasets import load_from_disk\n"
        "from PIL import Image\n"
        "from transformers import AutoConfig, AutoProcessor, GenerationConfig\n"
        "from trl import SFTConfig\n"
        "from halo.configs.parallelism_arguments import ParallelismArguments\n"
        "from halo.configs.parser import HaloArgumentParser\n"
        "from halo.configs.script_arguments import ModelArguments\n"
        "from halo.configs.sft import SFTScriptArguments\n"
        "from halo.data.collators.vlm import VLMDataCollator\n"
        "from halo.data.pipeline.vlm_rows import prepare_vlm_dataset\n"
        "from halo.data.turn_markers import resolve_eos_token_ids\n"
        "model_dir, ds_dir, cfg_path, out_json = sys.argv[1:5]\n"
        "parser = HaloArgumentParser((SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))\n"
        "sft_args, sft_cfg, _, _ = parser.parse_yaml_file(yaml_file=cfg_path, allow_extra_keys=False)\n"
        "model_cfg = AutoConfig.from_pretrained(model_dir, trust_remote_code=False)\n"
        "gen_cfg = GenerationConfig.from_pretrained(model_dir)\n"
        "processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=False)\n"
        "tokenizer = processor.tokenizer\n"
        "eos_ids = resolve_eos_token_ids(tokenizer, model_cfg, gen_cfg)\n"
        "img_tok_id = tokenizer.convert_tokens_to_ids(getattr(tokenizer, 'image_token', '<|image|>'))\n"
        "probe_img = Image.new('RGB', (1344, 960), (120, 140, 160))\n"
        "probe_img_2 = Image.new('RGB', (1344, 960), (160, 140, 120))\n"
        "probe_txt = processor.apply_chat_template("
        "[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': 'Probe.'}]}], "
        "tokenize=False, add_generation_prompt=True)\n"
        "probe_enc = processor(text=[probe_txt], images=[[probe_img]], return_tensors='pt', add_special_tokens=False)\n"
        "probe_tokens = int((probe_enc['input_ids'][0] == img_tok_id).sum().item())\n"
        "assert probe_tokens == 560, f'Expected exact 560 probe image tokens on (1344, 960), got {probe_tokens}'\n"
        "probe_txt_2 = processor.apply_chat_template("
        "[{'role': 'user', 'content': [{'type': 'image'}, {'type': 'image'}, {'type': 'text', 'text': 'Probe pair.'}]}], "
        "tokenize=False, add_generation_prompt=True)\n"
        "probe_enc_2 = processor(text=[probe_txt_2], images=[[probe_img, probe_img_2]], return_tensors='pt', add_special_tokens=False)\n"
        "probe_tokens_2 = int((probe_enc_2['input_ids'][0] == img_tok_id).sum().item())\n"
        "assert probe_tokens_2 == 1120, f'Expected exact 1120 probe image tokens on 2x(1344, 960), got {probe_tokens_2}'\n"
        "raw = load_from_disk(ds_dir)\n"
        "prep = prepare_vlm_dataset(raw, sft_args, processor, tokenizer, max_length=sft_cfg.max_length, "
        "num_proc=1, eos_token_ids=eos_ids)\n"
        "train_ds = prep['train']\n"
        "row_0 = next((r for r in train_ds if len(r['images']) == 0), None)\n"
        "row_1 = next((r for r in train_ds if len(r['images']) == 1), None)\n"
        "row_2 = next((r for r in train_ds if len(r['images']) == 2), None)\n"
        "assert row_0 is not None and row_1 is not None, 'Pilot-2000 must contain 0-img replay and 1-img spatial rows'\n"
        "collator = VLMDataCollator(processor=processor, tokenizer=tokenizer, max_length=sft_cfg.max_length, "
        "train_on_completions_only=sft_args.train_on_completions_only, "
        "response_prompt_template=sft_args.assistant_message_template, "
        "model_config=model_cfg, generation_config=gen_cfg)\n"
        "b_mix = collator([row_1, row_0])\n"
        "mix_counts = [int((r == img_tok_id).sum().item()) for r in b_mix['input_ids']]\n"
        "assert 0 < mix_counts[0] <= 560 and mix_counts[1] == 0, f'Unexpected [1img, 0img] token counts: {mix_counts}'\n"
        "mix_label_counts = [int((lbl != -100).sum().item()) for lbl in b_mix['labels']]\n"
        "assert all(c > 0 for c in mix_label_counts), f'Zero trainable completion labels in mixed batch: {mix_label_counts}'\n"
        "multi_counts = None\n"
        "multi_label_counts = None\n"
        "if row_2 is not None:\n"
        "    b_multi = collator([row_1, row_2])\n"
        "    multi_counts = [int((r == img_tok_id).sum().item()) for r in b_multi['input_ids']]\n"
        "    assert 0 < multi_counts[0] <= 560 and 0 < multi_counts[1] <= 1120, "
        "f'Unexpected [1img, 2img] token counts: {multi_counts}'\n"
        "    multi_label_counts = [int((lbl != -100).sum().item()) for lbl in b_multi['labels']]\n"
        "    assert all(c > 0 for c in multi_label_counts), "
        "f'Zero trainable completion labels in multi batch: {multi_label_counts}'\n"
        "_upstream_dir = sys.argv[5] if len(sys.argv) > 5 else ''\n"
        "_upstream_jinja_p = Path(_upstream_dir) / 'chat_template.jinja' if _upstream_dir else None\n"
        "_upstream_jinja_str = _upstream_jinja_p.read_text(encoding='utf-8') if (_upstream_jinja_p and _upstream_jinja_p.is_file()) else None\n"
        "_ch_close_id = tokenizer.convert_tokens_to_ids('<channel|>')\n"
        "_non_asst_ch_hits = 0\n"
        "if sft_args.assistant_message_template == '<channel|>' and _ch_close_id is not None and int(_ch_close_id) >= 0:\n"
        "    assert _upstream_jinja_str is not None, f'Expected upstream chat_template.jinja via argv[5] (got {_upstream_dir!r}) for <channel|> preflight!'\n"
        "    from halo.data.vlm_render import _decode_message_fields\n"
        "    _mc = raw['train'].data.column('messages')\n"
        "    for _mi in range(len(raw['train'])):\n"
        "        _ml = _mc[_mi].as_py() if hasattr(_mc[_mi], 'as_py') else _mc[_mi]\n"
        "        for _msg in (_ml or []):\n"
        "            if str((_msg or {}).get('role') or '') == 'assistant':\n"
        "                continue\n"
        "            _ct = (_msg or {}).get('content')\n"
        "            _pts = [_ct] if isinstance(_ct, str) else ([str(_p.get('text') or '') for _p in _ct if isinstance(_p, dict) and _p.get('text')] if isinstance(_ct, list) else [])\n"
        "            for _pt in _pts:\n"
        "                if '<channel|>' in _pt or int(_ch_close_id) in tokenizer.encode(_pt, add_special_tokens=False):\n"
        "                    _non_asst_ch_hits += 1\n"
        "    assert _non_asst_ch_hits == 0, f'Found {_non_asst_ch_hits} non-assistant message(s) containing <channel|>!'\n"
        "    for _r_row, _ids, _lbl in zip([row_1, row_0], b_mix['input_ids'], b_mix['labels']):\n"
        "        _sup = [int(_t) for _t, _l in zip(_ids.tolist(), _lbl.tolist()) if int(_l) != -100]\n"
        "        assert _sup and _sup[0] == int(_ch_close_id) and len(_sup) >= 3, f'Bad <channel|> supervised span: {_sup[:6]}'\n"
        "        _rm = [{k: v for k, v in _decode_message_fields(_m).items() if v is not None} for _m in (_r_row.get('history') or _r_row.get('messages') or [])]\n"
        "        if len(_rm) >= 2 and _rm[-1].get('role') == 'assistant' and sum(1 for _m in _rm if _m.get('role') == 'assistant') == 1:\n"
        "            _u_p = processor.apply_chat_template(_rm[:-1], chat_template=_upstream_jinja_str, tokenize=False, add_generation_prompt=True, enable_thinking=False)\n"
        "            _t_p = processor.apply_chat_template(_rm, tokenize=False, add_generation_prompt=False, enable_thinking=False)\n"
        "            _u_ids = tokenizer(_u_p, add_special_tokens=False)['input_ids']\n"
        "            _t_ids = tokenizer(_t_p, add_special_tokens=False)['input_ids']\n"
        "            assert _t_ids[:len(_u_ids)] == _u_ids, 'b_mix train prefix != UPSTREAM chat_template.jinja inference prompt!'\n"
        "res = {'preflight_passed': True, 'config': cfg_path, 'train_rows': len(train_ds), "
        "'assistant_message_template': sft_args.assistant_message_template, "
        "'non_assistant_channel_close_hits': _non_asst_ch_hits, "
        "'probe_560_image_tokens': probe_tokens, 'probe_1120_image_tokens': probe_tokens_2, "
        "'mixed_batch_image_tokens': mix_counts, 'mixed_batch_label_tokens': mix_label_counts, "
        "'multi_batch_image_tokens': multi_counts, 'multi_batch_label_tokens': multi_label_counts}\n"
        "Path(out_json).parent.mkdir(parents=True, exist_ok=True)\n"
        "Path(out_json).write_text(json.dumps(res, indent=2) + '\\n', encoding='utf-8')\n"
        "sys.stdout.write(json.dumps(res, indent=2) + '\\n')\n"
    )
    cmd = ["python", "-c", script, str(model_dir), str(hf_dataset_dir), str(config_path), str(output_json)]
    if upstream_model_dir is not None:
        cmd.append(str(upstream_model_dir))
    return cmd


def write_resolved_sft_config(
    base_config_path: Path,
    dst_config_path: Path,
    *,
    hf_dataset_dir: Path,
    output_dir: Path,
    model_dir: Path | None = None,
    assistant_message_template: str | None = None,
    max_steps: int | None = None,
    seed: int | None = None,
) -> Path:
    """Write a run-scoped SFT YAML setting list-typed `dataset`, `output_dir`, and optional `seed` for HaloArgumentParser."""
    cfg = yaml.safe_load(base_config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML mapping in {base_config_path}")
    cfg["dataset"] = [hf_dataset_dir.as_posix()]
    cfg["output_dir"] = output_dir.as_posix()
    if model_dir is not None:
        cfg["model_name_or_path"] = model_dir.as_posix()
    if assistant_message_template is not None:
        cfg["assistant_message_template"] = str(assistant_message_template)
    if max_steps is not None:
        cfg["max_steps"] = int(max_steps)
    if seed is not None:
        cfg["seed"] = int(seed)
    dst_config_path.parent.mkdir(parents=True, exist_ok=True)
    dst_config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return dst_config_path


def build_sft_launch_cmd(
    resolved_config_path: Path,
    *,
    output_dir: Path | None = None,
    max_steps: int | None = None,
) -> list[str]:
    """Build single-GPU Halo 1.3.0 SFT launch command (list-typed `dataset` lives in resolved YAML)."""
    cmd = [
        "halo",
        "launch",
        "sft",
        str(resolved_config_path),
        "-n",
        "1",
    ]
    overrides: list[str] = []
    if output_dir is not None:
        overrides.append(f"--output_dir={output_dir}")
    if max_steps is not None:
        overrides.append(f"--max_steps={max_steps}")
    if overrides:
        cmd.append("--")
        cmd.extend(overrides)
    return cmd


def build_adapter_check_cmd(
    adapter_dir: Path,
    base_dir: Path,
    output_json: Path,
    *,
    expected_step: int | None = None,
) -> list[str]:
    """Build strict adapter verification command (--base-dir, --require-trained)."""
    cmd = [
        "python",
        "gemma_trace/scripts/verify_pilot_artifacts.py",
        "adapter-check",
        "--adapter-dir",
        str(adapter_dir),
        "--base-dir",
        str(base_dir),
        "--expected-soft-tokens",
        str(EXPECTED_SOFT_TOKENS),
        "--expected-rank",
        "16",
        "--require-trained",
        "--output-json",
        str(output_json),
    ]
    if expected_step is not None:
        cmd.extend(["--expected-step", str(expected_step)])
    return cmd


def build_streaming_merge_cmd(adapter_dir: Path, output_dir: Path) -> list[str]:
    """Build Halo streaming PEFT merge command."""
    return [
        "python",
        "scripts/after_training/merge_peft_adapters.py",
        "--adapter_dir",
        str(adapter_dir),
        "--output_dir",
        str(output_dir),
        "--streaming",
    ]


def build_vision_hash_cmd(base_dir: Path, merged_dir: Path, output_json: Path) -> list[str]:
    """Build shard-layout-independent frozen vision SHA-256 verification command."""
    return [
        "python",
        "gemma_trace/scripts/verify_pilot_artifacts.py",
        "vision-hash",
        "--base-dir",
        str(base_dir),
        "--merged-dir",
        str(merged_dir),
        "--output-json",
        str(output_json),
    ]


def build_reload_parity_cmd(base_dir: Path, adapter_dir: Path, merged_dir: Path, output_json: Path) -> list[str]:
    """Build PEFT vs merged reload parity verification command."""
    return [
        "python",
        "gemma_trace/scripts/verify_pilot_artifacts.py",
        "reload-parity",
        "--base-dir",
        str(base_dir),
        "--adapter-dir",
        str(adapter_dir),
        "--merged-dir",
        str(merged_dir),
        "--output-json",
        str(output_json),
    ]


def build_wise_ft_single_cmd(
    base_dir: Path,
    merged_dir: Path,
    output_dir: Path,
    lam: float,
    output_json: Path,
) -> list[str]:
    """Build single-lambda linear WiSE-FT interpolation command (keeps /tmp peak <= 100 GB)."""
    return [
        "python",
        "gemma_trace/train/wise_ft_merge.py",
        "--base-dir",
        str(base_dir),
        "--merged-dir",
        str(merged_dir),
        "--output-dir",
        str(output_dir),
        "--lambda",
        str(lam),
        "--expected-soft-tokens",
        str(EXPECTED_SOFT_TOKENS),
        "--output-json",
        str(output_json),
    ]


def build_wise_ft_sweep_cmd(
    base_dir: Path,
    merged_dir: Path,
    output_root: Path,
    output_json: Path,
    *,
    lambdas: tuple[float, ...] = DEFAULT_WISE_FT_LAMBDAS,
) -> list[str]:
    """Build exact linear WiSE-FT sweep command for lambda in {0.70, 0.85, 1.00}."""
    return [
        "python",
        "gemma_trace/train/wise_ft_merge.py",
        "--base-dir",
        str(base_dir),
        "--merged-dir",
        str(merged_dir),
        "--output-root",
        str(output_root),
        "--lambdas",
        *[str(lam) for lam in lambdas],
        "--expected-soft-tokens",
        str(EXPECTED_SOFT_TOKENS),
        "--output-json",
        str(output_json),
    ]


def build_base_frontier_token_budgets(
    base_profiles: tuple[str, ...] = VALID_BASE_PROFILES,
    *,
    expected_soft_tokens: int = EXPECTED_SOFT_TOKENS,
    p1_think_soft_tokens: int = P1_THINK_SOFT_TOKENS,
    include_p1_think_matched_560: bool = True,
) -> dict[str, Any]:
    """Explicitly separate matched 560-soft-token Base profiles (`P0`, `P1`, `P1_think_560`) vs 1120 ceiling."""
    ft_toks = int(expected_soft_tokens)
    think_toks = int(p1_think_soft_tokens)
    entries: dict[str, dict[str, Any]] = {}
    matched: list[str] = []
    unmatched: list[str] = []
    for prof in base_profiles:
        if prof == "P1_think":
            if include_p1_think_matched_560 and think_toks != ft_toks:
                mkey = f"P1_think_{ft_toks}"
                entries[mkey] = {
                    "report_key": mkey,
                    "prompt_profile": "P1_think",
                    "soft_tokens": ft_toks,
                    "override_soft_tokens": False,
                    "matched_to_ft_budget": True,
                    "budget_tier": f"matched_{ft_toks}",
                }
                matched.append(mkey)
            is_matched = think_toks == ft_toks
            entries["P1_think"] = {
                "report_key": "P1_think",
                "prompt_profile": "P1_think",
                "soft_tokens": think_toks,
                "override_soft_tokens": not is_matched,
                "matched_to_ft_budget": is_matched,
                "budget_tier": f"matched_{ft_toks}" if is_matched else f"high_res_ceiling_{think_toks}",
            }
            (matched if is_matched else unmatched).append("P1_think")
        else:
            entries[prof] = {
                "report_key": prof,
                "prompt_profile": prof,
                "soft_tokens": ft_toks,
                "override_soft_tokens": False,
                "matched_to_ft_budget": True,
                "budget_tier": f"matched_{ft_toks}",
            }
            matched.append(prof)
    return {
        "ft_soft_tokens": ft_toks,
        "p1_think_ceiling_soft_tokens": think_toks,
        "include_p1_think_matched_560": bool(include_p1_think_matched_560),
        "matched_560_profiles": matched,
        "unmatched_high_res_profiles": unmatched,
        "profiles": entries,
    }


def build_eval_v45_cmd(
    model_dir: Path,
    eval_jsonl: Path,
    output_json: Path,
    *,
    prompt_profile: str = "P1",
    closed_loop: bool = False,
    expected_soft_tokens: int | None = None,
    override_soft_tokens: bool | None = None,
) -> list[str]:
    """Build canonical eval_trace.py evaluation command matching exact v5 CLI flags."""
    if expected_soft_tokens is None:
        resolved_tokens = P1_THINK_SOFT_TOKENS if prompt_profile == "P1_think" else EXPECTED_SOFT_TOKENS
    else:
        resolved_tokens = int(expected_soft_tokens)
    use_override = (
        bool(override_soft_tokens) if override_soft_tokens is not None else (resolved_tokens != EXPECTED_SOFT_TOKENS)
    )
    cmd = [
        "python",
        "gemma_trace/eval/eval_trace.py",
        "--model",
        str(model_dir),
        "--processor",
        str(model_dir),
        "--expected-soft-tokens",
        str(resolved_tokens),
        "--prompt-profile",
        prompt_profile,
        "--eval-jsonl",
        str(eval_jsonl),
        "--output-json",
        str(output_json),
    ]
    if use_override:
        cmd.append("--override-soft-tokens")
    if closed_loop:
        cmd.append("--closed-loop")
    return cmd


def build_general_check_cmd(
    model_dir: Path,
    output_json: Path,
    *,
    vqa_ocr_jsonl: Path | None = None,
) -> list[str]:
    """Build 5-axis (150-item) general_check.py evaluation command matching exact CLI flags."""
    cmd = [
        "python",
        "gemma_trace/eval/general_check.py",
        "--model",
        str(model_dir),
        "--processor",
        str(model_dir),
        "--expected-soft-tokens",
        str(EXPECTED_SOFT_TOKENS),
        "--output-json",
        str(output_json),
    ]
    if vqa_ocr_jsonl is not None:
        cmd.extend(["--vqa-ocr-jsonl", str(vqa_ocr_jsonl)])
    return cmd


def build_prepare_vqa_ocr_cmd(output_dir: Path, output_json: Path) -> list[str]:
    """Build cloud fetcher command for general_check.py's 30 real-image vqa_ocr items."""
    return [
        "python",
        "gemma_trace/eval/general_check.py",
        "--prepare-vqa-ocr-dir",
        str(output_dir),
        "--output-json",
        str(output_json),
    ]


def build_general_check_export_cmd(
    export_jsonl: Path,
    *,
    vqa_ocr_jsonl: Path | None = None,
) -> list[str]:
    """Build command to export 5-axis General Check items JSONL for verify_splits & replay de-leak checks."""
    cmd = [
        "python",
        "gemma_trace/eval/general_check.py",
        "--export-jsonl",
        str(export_jsonl),
    ]
    if vqa_ocr_jsonl is not None:
        cmd.extend(["--vqa-ocr-jsonl", str(vqa_ocr_jsonl)])
    return cmd


def build_pilot_gate_cmd(
    *,
    base_synth_json: Path,
    ft_synth_json: Path,
    general_base_json: Path,
    general_ft_json: Path,
    output_json: Path,
    base_real15_json: Path | None = None,
    ft_real15_json: Path | None = None,
    base_frontier_synth_jsons: tuple[Path, ...] = (),
    base_frontier_real15_jsons: tuple[Path, ...] = (),
) -> list[str]:
    """Build per-checkpoint Pilot Gate command via canonical eval_trace.py --pilot-gate."""
    cmd = [
        "python",
        "gemma_trace/eval/eval_trace.py",
        "--pilot-gate",
        "--base-synth-json",
        str(base_synth_json),
        "--ft-synth-json",
        str(ft_synth_json),
        "--general-base-json",
        str(general_base_json),
        "--general-ft-json",
        str(general_ft_json),
        "--output-json",
        str(output_json),
    ]
    if base_frontier_synth_jsons:
        cmd.extend(["--base-frontier-synth-json", *[str(p) for p in base_frontier_synth_jsons]])
    if base_real15_json is not None and ft_real15_json is not None:
        cmd.extend(["--base-real15-json", str(base_real15_json), "--ft-real15-json", str(ft_real15_json)])
        if base_frontier_real15_jsons:
            cmd.extend(["--base-frontier-real15-json", *[str(p) for p in base_frontier_real15_jsons]])
    return cmd


def build_v5_pilot_gate_cmd(
    *,
    base_frontier_synth_jsons: tuple[Path, ...],
    base_frontier_real_val_jsons: tuple[Path, ...],
    arm_s_synth_json: Path,
    arm_s_real_val_json: Path,
    arm_s_general_json: Path,
    general_base_json: Path,
    output_json: Path,
    arm_h_synth_json: Path | None = None,
    arm_h_real_val_json: Path | None = None,
    arm_h_general_json: Path | None = None,
    bootstrap_samples: int = 10000,
) -> list[str]:
    """Build Section 6 Dec 4 Arm S vs Arm H / NEITHER Decision Gate command via eval_trace.py --v5-pilot-gate."""
    if not base_frontier_synth_jsons:
        raise ValueError("build_v5_pilot_gate_cmd requires at least one Base Synth-Val JSON")
    cmd = [
        "python",
        "gemma_trace/eval/eval_trace.py",
        "--v5-pilot-gate",
        "--base-synth-json",
        str(base_frontier_synth_jsons[-1]),
        "--base-frontier-synth-json",
        *[str(p) for p in base_frontier_synth_jsons],
        "--arm-s-synth-json",
        str(arm_s_synth_json),
        "--arm-s-real-val-json",
        str(arm_s_real_val_json),
        "--arm-s-general-json",
        str(arm_s_general_json),
        "--general-base-json",
        str(general_base_json),
        "--bootstrap-samples",
        str(bootstrap_samples),
        "--output-json",
        str(output_json),
    ]
    if base_frontier_real_val_jsons:
        cmd.extend(
            [
                "--base-real-val-json",
                str(base_frontier_real_val_jsons[-1]),
                "--base-frontier-real-val-json",
                *[str(p) for p in base_frontier_real_val_jsons],
            ]
        )
    if arm_h_synth_json is not None and arm_h_real_val_json is not None and arm_h_general_json is not None:
        cmd.extend(
            [
                "--arm-h-synth-json",
                str(arm_h_synth_json),
                "--arm-h-real-val-json",
                str(arm_h_real_val_json),
                "--arm-h-general-json",
                str(arm_h_general_json),
            ]
        )
    return cmd


def _query_gpu_mem_mb() -> tuple[int, int] | None:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first = proc.stdout.strip().splitlines()[0]
    used_s, total_s = [x.strip() for x in first.split(",")[:2]]
    return int(used_s), int(total_s)


def _run_with_vram_monitor(cmd: list[str], cwd: str = "/workspace") -> dict[str, Any]:
    """Execute a subprocess streaming live logs while sampling peak GPU VRAM every 1s."""
    t0 = time.perf_counter()
    sys.stdout.write(f"\n>>> RUN ({cwd}): {' '.join(cmd)}\n")
    sys.stdout.flush()

    stop_evt = threading.Event()
    peak_used_mb = 0
    total_mb = 0

    def _poll() -> None:
        nonlocal peak_used_mb, total_mb
        while not stop_evt.is_set():
            snap = _query_gpu_mem_mb()
            if snap is not None:
                u, tot = snap
                if u > peak_used_mb:
                    peak_used_mb = u
                if tot > total_mb:
                    total_mb = tot
            stop_evt.wait(1.0)

    mon = threading.Thread(target=_poll, daemon=True)
    mon.start()
    try:
        proc = subprocess.run(cmd, cwd=cwd, check=False)
    finally:
        stop_evt.set()
        mon.join(timeout=2.0)

    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}, {dt:.1f}s): {' '.join(cmd)}")
    return {
        "seconds": round(dt, 1),
        "peak_vram_mb": peak_used_mb,
        "total_vram_mb": total_mb,
        "peak_vram_pct": round(100.0 * peak_used_mb / total_mb, 2) if total_mb > 0 else None,
    }


def _resolve_final_adapter_dir(sft_out: Path) -> Path:
    """Resolve the trained final adapter directory saved by Halo SFT."""
    if (sft_out / "adapter_model.safetensors").exists():
        return sft_out
    ckpts = sorted(sft_out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"No trained adapter_model.safetensors or checkpoint-* found in {sft_out}")
    return ckpts[-1]


def select_best_wise_ft_lambda(
    gate_reports: dict[str, dict[str, Any]],
    *,
    select_on: str = "synth_val_only",
) -> str | None:
    """Pick the winning WiSE-FT lambda/profile key.

    Default `select_on="synth_val_only"` (#289 HIGH #4 anti-cherry-picking): selects strictly on
    `General-Check-150` 5-axis guardrail + `Synth-Val` compare-bar & accuracy (tie-breaking toward pre-registered
    `0.85` / `P1`) — NEVER peeking at `T-LESS-180` / real-val metrics before Clause-1 locked reporting!
    Pass `select_on="real_val_gate"` explicitly only for diagnostic reporting.
    """
    if not gate_reports:
        return None
    if select_on not in ("synth_val_only", "real_val_gate"):
        raise ValueError(f"Unsupported select_on={select_on!r}; expected 'synth_val_only' or 'real_val_gate'")

    if select_on == "synth_val_only":

        def _score_synth_only(lam_key: str) -> tuple[int, int, float, int]:
            rep = gate_reports[lam_key]
            is_v5 = rep.get("schema_version") == "v5-pilot-gate" or "arm_s" in rep
            pref = int(str(lam_key) in ("0.85", "P1"))
            if is_v5:
                arm_s = rep.get("arm_s") or {}
                gate1 = rep.get("gate1_synth_val") or {}
                gen_ok = int(bool(arm_s.get("general_5axis_ok")))
                gate1_ok = int(bool(gate1.get("passed_compare_bar")))
                synth_acc = float(gate1.get("arm_s_pct") or 0.0)
                return (gen_ok, gate1_ok, synth_acc, pref)
            checks = rep.get("checks") or {}
            gen_ok = int(bool(checks.get("general_mean_drop_go")) and bool(checks.get("general_max_axis_drop_go")))
            summ = rep.get("summary") or {}
            synth_acc = float(summ.get("synth_dev300_ft_pct") or 0.0)
            return (gen_ok, 0, synth_acc, pref)

        return max(gate_reports, key=_score_synth_only)

    v5_decision_rank = {"ARM_S": 3, "ARM_H": 3, "HOLD": 2, "NEITHER": 1, "HALT": 0}
    v45_verdict_rank = {"GO": 2, "HOLD": 1, "STOP": 0}

    def _epistemic_ok(arm_block: dict[str, Any]) -> bool:
        if "epistemic_ok" in arm_block:
            return bool(arm_block["epistemic_ok"])
        if any(k in arm_block for k in ("u_plus_ok", "f_plus_ok", "beats_base_convex_frontier")):
            return (
                bool(arm_block.get("u_plus_ok", False))
                and bool(arm_block.get("f_plus_ok", False))
                and bool(arm_block.get("beats_base_convex_frontier", False))
            )
        return bool(arm_block.get("gate2_passed", False))

    def _score(lam_key: str) -> tuple[int, int, int, int, int, int, int, float, float]:
        rep = gate_reports[lam_key]
        is_v5 = rep.get("schema_version") == "v5-pilot-gate" or "arm_s" in rep
        if is_v5:
            decision = str(rep.get("decision") or "")
            decision_rank = v5_decision_rank.get(decision, 0)
            full_pass = int(decision in ("ARM_S", "ARM_H"))
            arm_s = rep.get("arm_s") or {}
            gate1 = rep.get("gate1_synth_val") or {}
            gate2_ok = int(bool(arm_s.get("gate2_passed")))
            epistemic_ok = int(_epistemic_ok(arm_s))
            gen_ok = int(bool(arm_s.get("general_5axis_ok")))
            beats_real = int(bool(arm_s.get("beats_base_real")))
            gate1_ok = int(bool(gate1.get("passed_compare_bar")))
            real_acc = (
                float(arm_s["real_t2_t3_scene_macro_pct"])
                if arm_s.get("real_t2_t3_scene_macro_pct") is not None
                else -1.0
            )
            synth_acc = float(gate1.get("arm_s_pct") or 0.0)
            return (
                full_pass,
                gate2_ok,
                epistemic_ok,
                gen_ok,
                beats_real,
                gate1_ok,
                decision_rank,
                real_acc,
                synth_acc,
            )

        v_rank = v45_verdict_rank.get(str(rep.get("verdict")), 0)
        checks = rep.get("checks") or {}
        gen_ok = int(bool(checks.get("general_mean_drop_go")) and bool(checks.get("general_max_axis_drop_go")))
        summ = rep.get("summary") or {}
        real_acc = float(summ["real15_ft_pct"]) if summ.get("real15_ft_pct") is not None else -1.0
        synth_acc = float(summ.get("synth_dev300_ft_pct") or 0.0)
        return (v_rank, gen_ok, 0, 0, 0, 0, 0, real_acc, synth_acc)

    return max(gate_reports, key=_score)


def order_lambdas_for_low_tmp(lambdas: tuple[float, ...]) -> list[float]:
    """Evaluate lam==1.0 first (aliased to merged_dir, 0 extra disk), then remaining lambdas descending."""
    unique: list[float] = []
    for lam in lambdas:
        fl = float(lam)
        if not any(math.isclose(fl, existing, abs_tol=1.0e-9) for existing in unique):
            unique.append(fl)
    ones = [x for x in unique if math.isclose(x, 1.0, abs_tol=1.0e-9)]
    others = sorted((x for x in unique if not math.isclose(x, 1.0, abs_tol=1.0e-9)), reverse=True)
    return [*ones, *others]


def verify_checkpoint_processor_config(
    ckpt_dir: Path, expected_soft_tokens: int = EXPECTED_SOFT_TOKENS
) -> dict[str, Any]:
    """Assert persisted checkpoint carries verified 560-token processor_config.json."""
    proc_path = ckpt_dir / "processor_config.json"
    if not proc_path.exists():
        raise FileNotFoundError(f"Persisted checkpoint missing required processor_config.json: {proc_path}")
    cfg = json.loads(proc_path.read_text(encoding="utf-8"))
    proc_tokens = cfg.get("image_processor", {}).get("max_soft_tokens")
    top_seq_len = cfg.get("image_seq_length")
    if proc_tokens != expected_soft_tokens or top_seq_len != expected_soft_tokens:
        raise AssertionError(
            f"Persisted processor_config.json mismatch in {proc_path}: "
            f"max_soft_tokens={proc_tokens}, image_seq_length={top_seq_len}, expected {expected_soft_tokens}"
        )
    return {
        "processor_config_path": str(proc_path),
        "max_soft_tokens": int(proc_tokens),
        "image_seq_length": int(top_seq_len),
    }


def run_sequential_wise_ft_sweep(
    *,
    model_560: Path,
    merged_dir: Path,
    merged_vision_hash: dict[str, Any],
    tmp_wise_root: Path,
    run_ckpt_root: Path,
    run_report_dir: Path,
    synth_dev_jsonl: Path,
    real15_path: Path | None,
    base_p0_synth: Path,
    base_p1_synth: Path,
    base_gen_json: Path,
    base_p0_real15: Path | None,
    base_p1_real15: Path | None,
    base_frontier_synth_jsons: tuple[Path, ...] = (),
    base_frontier_real_jsons: tuple[Path, ...] = (),
    vqa_ocr_jsonl: Path | None = None,
    lambdas: tuple[float, ...] = DEFAULT_WISE_FT_LAMBDAS,
    select_on: str = "synth_val_only",
    preregistered_profile: str = "P1",
    run_cmd: Callable[[list[str]], dict[str, Any]] = _run_with_vram_monitor,
    on_stage_complete: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Sequentially materialize/evaluate WiSE-FT lambdas (<= 100 GB /tmp peak), persist winner to Volume v2, clean /tmp.

    Invariants:
      - `lam == 1.0` aliases directly to `merged_dir` (0 redundant 50 GB copy!).
      - For `lam != 1.0`, builds only ONE temporary checkpoint at a time under `tmp_wise_root`, evaluates both
        P0 and P1 against the full Base frontier, and deletes superseded temp dirs immediately so `/tmp`
        never holds more than `merged_dir` + 1 active lambda checkpoint (<= 100 GB total).
      - Persists the winning `best_lam` checkpoint into `run_ckpt_root / f"best_wise_ft_lam_{tag}"`, verifies its
        560-token `processor_config.json` and `vision-hash`, then deletes `merged_dir` and `tmp_wise_root`.
    """
    ordered = order_lambdas_for_low_tmp(lambdas)
    if tmp_wise_root.exists():
        shutil.rmtree(tmp_wise_root)
    tmp_wise_root.mkdir(parents=True, exist_ok=True)

    base_frontier_synth = base_frontier_synth_jsons or (base_p0_synth, base_p1_synth)
    base_frontier_real15 = base_frontier_real_jsons or (
        (base_p0_real15, base_p1_real15) if (base_p0_real15 is not None and base_p1_real15 is not None) else ()
    )

    wise_manifests: dict[str, Any] = {}
    wise_vision_checks: dict[str, Any] = {}
    ft_sweep_report: dict[str, Any] = {}
    best_gate_by_lam: dict[str, dict[str, Any]] = {}
    best_profile_by_lam: dict[str, str] = {}
    eval_json_paths_by_lam: dict[str, dict[str, Any]] = {}
    live_temp_dir: Path | None = None
    live_temp_lam_key: str | None = None

    for idx, lam in enumerate(ordered):
        lam_key = str(lam)
        tag = _format_lambda_tag(lam)
        is_one = math.isclose(lam, 1.0, abs_tol=1.0e-9)

        # Delete any previous non-1.0 temp checkpoint BEFORE building the next one so /tmp peak stays <= 100 GB!
        if live_temp_dir is not None and live_temp_dir.exists():
            shutil.rmtree(live_temp_dir)
            live_temp_dir = None
            live_temp_lam_key = None

        if is_one:
            lam_dir = merged_dir
            wise_manifests[lam_key] = {
                "lambda": 1.0,
                "aliased_to_merged_dir": True,
                "output_dir": str(merged_dir),
            }
            wise_vision_checks[lam_key] = merged_vision_hash
        else:
            lam_dir = tmp_wise_root / f"wise_ft_lam_{tag}"
            lam_manifest_json = run_report_dir / f"08_wise_ft_lam_{tag}.json"
            wise_stats = run_cmd(build_wise_ft_single_cmd(model_560, merged_dir, lam_dir, lam, lam_manifest_json))
            wise_manifests[lam_key] = {
                **wise_stats,
                "aliased_to_merged_dir": False,
                "manifest": json.loads(lam_manifest_json.read_text(encoding="utf-8")),
            }
            lam_vh_json = run_report_dir / f"08_wise_ft_vh_{tag}.json"
            run_cmd(build_vision_hash_cmd(model_560, lam_dir, lam_vh_json))
            wise_vision_checks[lam_key] = json.loads(lam_vh_json.read_text(encoding="utf-8"))
            live_temp_dir = lam_dir
            live_temp_lam_key = lam_key

        # Evaluate 5-axis General Check once per lambda checkpoint
        ft_gen_json = run_report_dir / f"10_eval_ft_lam_{tag}_general_check.json"
        run_cmd(build_general_check_cmd(lam_dir, ft_gen_json, vqa_ocr_jsonl=vqa_ocr_jsonl))
        ft_gen_summary = {
            k: v for k, v in json.loads(ft_gen_json.read_text(encoding="utf-8")).items() if k != "records"
        }

        # Evaluate FT under BOTH P0 and P1 transparently against the full Base frontier!
        profile_results: dict[str, dict[str, Any]] = {}
        profile_gates: dict[str, dict[str, Any]] = {}
        profile_paths: dict[str, dict[str, Path | None]] = {}
        for prof in ("P0", "P1"):
            ft_synth_json = run_report_dir / f"10_eval_ft_lam_{tag}_{prof}_synthdev300.json"
            run_cmd(build_eval_v45_cmd(lam_dir, synth_dev_jsonl, ft_synth_json, prompt_profile=prof))

            ft_real15_json: Path | None = None
            if real15_path is not None:
                ft_real15_json = run_report_dir / f"10_eval_ft_lam_{tag}_{prof}_real_val.json"
                run_cmd(
                    build_eval_v45_cmd(lam_dir, real15_path, ft_real15_json, prompt_profile=prof, closed_loop=True)
                )

            gate_json = run_report_dir / f"11_pilot_gate_lam_{tag}_{prof}.json"
            if real15_path is not None and ft_real15_json is not None and base_frontier_real15:
                run_cmd(
                    build_v5_pilot_gate_cmd(
                        base_frontier_synth_jsons=base_frontier_synth,
                        base_frontier_real_val_jsons=base_frontier_real15,
                        arm_s_synth_json=ft_synth_json,
                        arm_s_real_val_json=ft_real15_json,
                        arm_s_general_json=ft_gen_json,
                        general_base_json=base_gen_json,
                        output_json=gate_json,
                    )
                )
            else:
                run_cmd(
                    build_pilot_gate_cmd(
                        base_synth_json=base_p1_synth,
                        ft_synth_json=ft_synth_json,
                        general_base_json=base_gen_json,
                        general_ft_json=ft_gen_json,
                        output_json=gate_json,
                        base_real15_json=base_p1_real15,
                        ft_real15_json=ft_real15_json,
                        base_frontier_synth_jsons=base_frontier_synth,
                        base_frontier_real15_jsons=base_frontier_real15,
                    )
                )
            gate_obj = json.loads(gate_json.read_text(encoding="utf-8"))
            profile_gates[prof] = gate_obj
            profile_paths[prof] = {"synth": ft_synth_json, "real": ft_real15_json, "general": ft_gen_json}
            profile_results[prof] = {
                "synth_dev300": json.loads(ft_synth_json.read_text(encoding="utf-8"))["per_seed_metrics"],
                "real15": (
                    json.loads(ft_real15_json.read_text(encoding="utf-8"))["per_seed_metrics"]
                    if ft_real15_json is not None
                    else None
                ),
                "pilot_gate": gate_obj,
            }

        if select_on == "synth_val_only" and preregistered_profile in profile_gates:
            chosen_prof = preregistered_profile
        else:
            chosen_prof = select_best_wise_ft_lambda(profile_gates, select_on=select_on) or "P1"
        diag_real_prof = select_best_wise_ft_lambda(profile_gates, select_on="real_val_gate") or chosen_prof
        best_profile_by_lam[lam_key] = chosen_prof
        best_gate_by_lam[lam_key] = profile_gates[chosen_prof]
        eval_json_paths_by_lam[lam_key] = profile_paths[chosen_prof]

        ft_sweep_report[lam_key] = {
            "checkpoint_dir": None,
            "aliased_to_merged_dir": is_one,
            "general_check": ft_gen_summary,
            "ft_P0": profile_results["P0"],
            "ft_P1": profile_results["P1"],
            "selection_policy": select_on,
            "selected_ft_prompt_profile": chosen_prof,
            "diagnostic_real_val_best_profile": diag_real_prof,
            "synth_dev300": profile_results[chosen_prof]["synth_dev300"],
            "real15": profile_results[chosen_prof]["real15"],
            "pilot_gate": profile_gates[chosen_prof],
        }

        # Delete superseded non-final temp dir immediately; keep only the very last non-1.0 temp dir until winner copy!
        is_last = idx == len(ordered) - 1
        current_best = select_best_wise_ft_lambda(best_gate_by_lam, select_on=select_on)
        if live_temp_dir is not None and (not is_last or current_best != lam_key):
            if live_temp_dir.exists():
                shutil.rmtree(live_temp_dir)
            live_temp_dir = None
            live_temp_lam_key = None

        if on_stage_complete is not None:
            on_stage_complete()

    best_lam = select_best_wise_ft_lambda(best_gate_by_lam, select_on=select_on)
    if best_lam is None:
        raise RuntimeError("No WiSE-FT lambda evaluations completed")

    # Persist winning checkpoint onto persistent Modal Volume v2 under run_ckpt_root BEFORE deleting /tmp!
    best_lam_float = float(best_lam)
    best_tag = _format_lambda_tag(best_lam_float)
    persistent_best_dir = run_ckpt_root / f"best_wise_ft_lam_{best_tag}"
    if persistent_best_dir.exists():
        shutil.rmtree(persistent_best_dir)
    persistent_best_dir.parent.mkdir(parents=True, exist_ok=True)

    if math.isclose(best_lam_float, 1.0, abs_tol=1.0e-9):
        shutil.copytree(merged_dir, persistent_best_dir)
    elif live_temp_lam_key == best_lam and live_temp_dir is not None and live_temp_dir.exists():
        shutil.copytree(live_temp_dir, persistent_best_dir)
    else:
        persist_manifest_json = run_report_dir / f"12_persist_best_wise_ft_lam_{best_tag}.json"
        run_cmd(
            build_wise_ft_single_cmd(model_560, merged_dir, persistent_best_dir, best_lam_float, persist_manifest_json)
        )

    # Verify persisted Volume v2 checkpoint's 560-token processor_config.json AND frozen vision SHA-256!
    persisted_proc_check = verify_checkpoint_processor_config(persistent_best_dir, EXPECTED_SOFT_TOKENS)
    persisted_vh_json = run_report_dir / f"12_persisted_best_vision_hash_{best_tag}.json"
    run_cmd(build_vision_hash_cmd(model_560, persistent_best_dir, persisted_vh_json))
    persisted_vh = json.loads(persisted_vh_json.read_text(encoding="utf-8"))

    # Clean up ALL ephemeral /tmp/v45_* directories now that the winning checkpoint is verified on Volume v2!
    for tmp_dir in (live_temp_dir, tmp_wise_root, merged_dir):
        if tmp_dir is not None and tmp_dir.exists():
            shutil.rmtree(tmp_dir)

    ft_sweep_report[best_lam]["checkpoint_dir"] = str(persistent_best_dir)
    win_paths = eval_json_paths_by_lam[best_lam]
    primary_lam_key = next((k for k in ft_sweep_report if math.isclose(float(k), 0.85, abs_tol=1.0e-9)), None)
    primary_lambda_comparison = (
        {
            "primary_lambda": 0.85,
            "lambda_key": primary_lam_key,
            "present": True,
            "selected_prompt_profile": ft_sweep_report[primary_lam_key].get("selected_ft_prompt_profile"),
            "matched_profiles": {
                "P0": (ft_sweep_report[primary_lam_key].get("ft_P0") or {}).get("pilot_gate"),
                "P1": (ft_sweep_report[primary_lam_key].get("ft_P1") or {}).get("pilot_gate"),
            },
        }
        if primary_lam_key is not None
        else {
            "primary_lambda": 0.85,
            "lambda_key": None,
            "present": False,
            "selected_prompt_profile": None,
            "matched_profiles": {},
        }
    )
    return {
        "evaluated_order": ordered,
        "selection_policy": select_on,
        "preregistered_profile": preregistered_profile,
        "tless_real_val_diagnostic_only": select_on == "synth_val_only",
        "wise_ft_manifests": wise_manifests,
        "wise_ft_vision_checks": wise_vision_checks,
        "eval_ft_wise_ft_sweep": ft_sweep_report,
        "primary_lambda_comparison": primary_lambda_comparison,
        "selected_wise_ft_lambda": best_lam,
        "diagnostic_real_val_best_lambda": select_best_wise_ft_lambda(best_gate_by_lam, select_on="real_val_gate"),
        "selected_wise_ft_prompt_profile": best_profile_by_lam[best_lam],
        "selected_wise_ft_checkpoint_dir": str(persistent_best_dir),
        "selected_ft_synth_json": str(win_paths["synth"]),
        "selected_ft_real_json": str(win_paths["real"]) if win_paths["real"] is not None else None,
        "selected_ft_general_json": str(win_paths["general"]),
        "selected_pilot_gate_verdict": (
            best_gate_by_lam[best_lam].get("decision") or best_gate_by_lam[best_lam].get("verdict")
        ),
        "selected_pilot_gate_report": best_gate_by_lam[best_lam],
        "persisted_checkpoint_verification": {
            "processor_config": persisted_proc_check,
            "vision_hash": persisted_vh,
        },
    }


@app.function(
    image=image,
    gpu="B200",
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def run_pilot_2k_pipeline(
    spatial_jsonl: str,
    *,
    arm: str = "S",
    run_both_arms: bool = False,
    real_anchor_jsonl: str = "",
    synth_val_jsonl: str = "",
    real_val_jsonl: str = "",
    real15_jsonl: str = "",
    vqa_ocr_jsonl: str = "",
    vqa_manifest_jsonl: str = "",
    reuse_base_dir: str = "",
    run_id: str = "",
    train_size: int = 2000,
    dev_size: int = 300,
    t1_ratio: float = 0.40,
    t2_ratio: float = 0.25,
    t3_ratio: float = 0.35,
    replay_ratio: float = 0.20,
    self_generate_replay: bool = False,
    lambdas: str | tuple[float, ...] = DEFAULT_WISE_FT_LAMBDAS,
    seed: int = 42,
    skip_reload_parity: bool = False,
    include_p1_think_560: bool = True,
) -> dict[str, Any]:
    """Execute TRACE-Factory v5 Pilot-2000 Arm S / Arm H (or serial both-arms) training, WiSE-FT & Decision Gate."""
    resolved_lambdas = parse_lambdas(lambdas)
    resolved_arm = str(arm).strip().upper()
    arms_to_run: tuple[str, ...] = ("S", "H") if run_both_arms else (resolved_arm,)
    for a in arms_to_run:
        if a not in ("S", "H"):
            raise ValueError(f"Unsupported arm={a!r}; expected 'S' or 'H'")

    real_anchor_path = Path(real_anchor_jsonl) if real_anchor_jsonl.strip() else None
    if "H" in arms_to_run and real_anchor_path is None:
        raise ValueError("Arm H / --run-both-arms requires --real-anchor-jsonl pointing to certified HB/LM data")
    synth_val_in = Path(synth_val_jsonl) if synth_val_jsonl.strip() else None
    real_val_raw = real_val_jsonl.strip() or real15_jsonl.strip()
    real_val_path = Path(real_val_raw) if real_val_raw else None

    resolved_run_id = run_id.strip() or time.strftime("v5_p2k_%Y%m%d_%H%M%S")
    run_data_root = Path(f"/mnt/halo/data/v5_pilot2k/{resolved_run_id}")
    run_ckpt_root = Path(f"/mnt/halo/checkpoints/v5_pilot2k/{resolved_run_id}")
    run_report_dir = Path(f"/mnt/halo/reports/v5_pilot2k/{resolved_run_id}")

    for d in (
        Path("/mnt/halo/hf"),
        Path("/mnt/halo/hf/datasets"),
        Path("/mnt/halo/tmp"),
        Path("/mnt/halo/data/replay_vqa"),
        Path("/mnt/halo/data/general_check_vqa_ocr"),
        run_data_root,
        run_ckpt_root,
        run_report_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    report: dict[str, Any] = {
        "schema_version": "trace-factory-v5",
        "run_id": resolved_run_id,
        "arms": list(arms_to_run),
        "lambdas": list(resolved_lambdas),
        "hardware": "B200",
        "pinned_model_id": PINNED_MODEL_ID,
        "pinned_revision": PINNED_REVISION,
        "status": "running",
        "stages": {},
    }
    summary_path = run_report_dir / "summary.json"

    def _persist() -> None:
        summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        volume.commit()

    try:
        # 1. Prepare pinned 560-token Gemma 4 local snapshot on container NVMe /tmp
        model_560 = Path(MODEL_560_DIR)
        prep_json = run_report_dir / "01_prepare_560.json"
        stats = _run_with_vram_monitor(build_prepare_560_cmd(model_560, prep_json))
        report["stages"]["prepare_560"] = {**stats, "manifest": json.loads(prep_json.read_text(encoding="utf-8"))}
        _persist()

        # 2. Ensure 5-axis General Check real-image vqa_ocr manifest + export 150-item General Check JSONL
        vqa_ocr_path = Path(vqa_ocr_jsonl) if vqa_ocr_jsonl.strip() else None
        if vqa_ocr_path is None:
            precached_vqa_ocr = Path("/mnt/halo/data/v5_vqa/general_check_vqa_ocr/vqa_ocr.jsonl")
            if precached_vqa_ocr.exists():
                vqa_ocr_path = precached_vqa_ocr
            else:
                default_vqa_ocr_dir = Path("/mnt/halo/data/general_check_vqa_ocr")
                candidate_vqa_ocr = default_vqa_ocr_dir / "vqa_ocr_manifest.jsonl"
                if not candidate_vqa_ocr.exists():
                    prep_vqa_ocr_json = run_report_dir / "02a_prepare_vqa_ocr.json"
                    _run_with_vram_monitor(build_prepare_vqa_ocr_cmd(default_vqa_ocr_dir, prep_vqa_ocr_json))
                vqa_ocr_path = candidate_vqa_ocr

        gc_export_jsonl = run_data_root / "general_check_150.jsonl"
        _run_with_vram_monitor(build_general_check_export_cmd(gc_export_jsonl, vqa_ocr_jsonl=vqa_ocr_path))

        # 3. Build ONE shared de-leaked concise replay JSONL (real MIT/CC-BY non-spatial VQA only!)
        replay_rows = max(5, round(train_size * replay_ratio))
        if replay_rows % 5 != 0:
            replay_rows = ((replay_rows // 5) + 1) * 5
        replay_jsonl = run_data_root / "concise_replay.jsonl"
        replay_json = run_report_dir / "02_concise_replay.json"
        vqa_manifest_path = Path(vqa_manifest_jsonl) if vqa_manifest_jsonl.strip() else None
        if vqa_manifest_path is None:
            precached_clean_vqa = Path("/mnt/halo/data/v5_vqa/replay_vqa/clean_vqa.jsonl")
            if precached_clean_vqa.exists():
                vqa_manifest_path = precached_clean_vqa
        stats = _run_with_vram_monitor(
            build_concise_replay_cmd(
                replay_jsonl,
                total_rows=replay_rows,
                tokenizer_json=model_560 / "tokenizer.json",
                output_json=replay_json,
                seed=seed,
                generate_with_model=model_560 if self_generate_replay else None,
                vqa_manifest_jsonl=vqa_manifest_path,
                fetch_real_vqa_dir=Path("/mnt/halo/data/replay_vqa") if vqa_manifest_path is None else None,
                exclude_vqa_jsonls=(vqa_ocr_path,) if vqa_ocr_path is not None else (),
                general_check_jsonl=gc_export_jsonl,
            )
        )
        report["stages"]["concise_replay"] = {**stats, "summary": json.loads(replay_json.read_text(encoding="utf-8"))}
        _persist()

        # 4. Assemble every requested arm + run fail-closed verify_splits.py BEFORE loading 26B weights!
        eval_dedups = (real_val_path,) if real_val_path is not None else ()
        assembled_by_arm: dict[str, dict[str, Any]] = {}
        shared_synth_val_jsonl: Path | None = None

        for cur_arm in arms_to_run:
            arm_data_dir = run_data_root / f"arm_{cur_arm}"
            assemble_json = run_report_dir / f"03_assemble_arm_{cur_arm}.json"
            stats = _run_with_vram_monitor(
                build_assemble_dataset_cmd(
                    Path(spatial_jsonl),
                    replay_jsonl,
                    arm_data_dir,
                    tokenizer_json=model_560 / "tokenizer.json",
                    output_json=assemble_json,
                    arm=cur_arm,
                    real_anchor_jsonl=real_anchor_path if cur_arm == "H" else None,
                    synth_val_jsonl=synth_val_in,
                    train_size=train_size,
                    dev_size=dev_size,
                    t1_ratio=t1_ratio,
                    t2_ratio=t2_ratio,
                    t3_ratio=t3_ratio,
                    replay_ratio=replay_ratio,
                    eval_dedup_jsonls=eval_dedups,
                    seed=seed,
                )
            )
            asm_manifest = json.loads(assemble_json.read_text(encoding="utf-8"))
            train_rec_jsonl = Path(asm_manifest["train_records_jsonl"])
            synth_dev_jsonl = Path(asm_manifest["synth_dev_300_jsonl"])
            if shared_synth_val_jsonl is None:
                shared_synth_val_jsonl = synth_dev_jsonl

            # Mandatory P0-7 Zero-Leakage Firewall BEFORE training!
            verify_json = run_report_dir / f"03b_verify_splits_arm_{cur_arm}.json"
            v_stats = _run_with_vram_monitor(
                build_verify_splits_cmd(
                    train_path=train_rec_jsonl,
                    synth_val_path=synth_dev_jsonl,
                    real_val_path=real_val_path,
                    general_check_path=gc_export_jsonl,
                    output_json=verify_json,
                )
            )
            assembled_by_arm[cur_arm] = {
                "assemble_stats": stats,
                "manifest": asm_manifest,
                "verify_splits_stats": v_stats,
                "verify_splits": json.loads(verify_json.read_text(encoding="utf-8")),
            }

        assert shared_synth_val_jsonl is not None
        report["stages"]["assemble_and_verify"] = assembled_by_arm
        _persist()

        # 5. Evaluate Base Frontier (P0, P1, P1_think) ONCE on Synth-Val, Real-Val, and 5-Axis General Check
        #    When `--reuse-base-dir` is provided, reuse invariant General-Check + Real-Val JSONs while ALWAYS
        #    rerunning Base fresh on the active Synth-Val bytes!
        base_profiles = ("P0", "P1", "P1_think")
        base_token_budgets = build_base_frontier_token_budgets(
            base_profiles,
            expected_soft_tokens=EXPECTED_SOFT_TOKENS,
            p1_think_soft_tokens=P1_THINK_SOFT_TOKENS,
            include_p1_think_matched_560=include_p1_think_560,
        )
        base_eval_report: dict[str, Any] = {
            "token_budgets": base_token_budgets,
            "matched_560_baselines": {"synth": {}, "real_val": {}},
            "high_res_ceiling_baselines": {"synth": {}, "real_val": {}},
        }
        base_synth_paths: list[Path] = []
        base_real_paths: list[Path] = []
        reused_base_info: dict[str, Any] | None = None
        reuse_base_path = Path(reuse_base_dir) if reuse_base_dir.strip() else None
        if reuse_base_path is not None:
            reused_base_info = resolve_reused_base_eval_artifacts(
                reuse_base_path,
                run_report_dir,
                base_profiles=base_profiles,
                real_val_path=real_val_path,
            )
            base_eval_report["reused_base_dir"] = reused_base_info["reuse_base_dir"]
            base_eval_report["reused_artifacts"] = reused_base_info["reused_files"]

        for prof in base_profiles:
            synth_out = run_report_dir / f"09_eval_base_{prof}_synth_val.json"
            _run_with_vram_monitor(
                build_eval_v45_cmd(model_560, shared_synth_val_jsonl, synth_out, prompt_profile=prof)
            )
            base_synth_paths.append(synth_out)
            base_eval_report[f"synth_{prof}"] = json.loads(synth_out.read_text(encoding="utf-8"))["per_seed_metrics"]
            tier_key = "high_res_ceiling_baselines" if prof == "P1_think" else "matched_560_baselines"
            base_eval_report[tier_key]["synth"][prof] = base_eval_report[f"synth_{prof}"]
            if real_val_path is not None:
                if reused_base_info is not None:
                    rv_out = reused_base_info["real_val_jsons"][prof]
                else:
                    rv_out = run_report_dir / f"09_eval_base_{prof}_real_val.json"
                    _run_with_vram_monitor(
                        build_eval_v45_cmd(model_560, real_val_path, rv_out, prompt_profile=prof, closed_loop=True)
                    )
                base_real_paths.append(rv_out)
                base_eval_report[f"real_val_{prof}"] = json.loads(rv_out.read_text(encoding="utf-8"))[
                    "per_seed_metrics"
                ]
                base_eval_report[tier_key]["real_val"][prof] = base_eval_report[f"real_val_{prof}"]

        if include_p1_think_560 and P1_THINK_SOFT_TOKENS != EXPECTED_SOFT_TOKENS:
            mkey = f"P1_think_{EXPECTED_SOFT_TOKENS}"
            synth_m_out = run_report_dir / f"09_eval_base_{mkey}_synth_val.json"
            _run_with_vram_monitor(
                build_eval_v45_cmd(
                    model_560,
                    shared_synth_val_jsonl,
                    synth_m_out,
                    prompt_profile="P1_think",
                    expected_soft_tokens=EXPECTED_SOFT_TOKENS,
                    override_soft_tokens=False,
                )
            )
            m_sv_metrics = json.loads(synth_m_out.read_text(encoding="utf-8"))["per_seed_metrics"]
            base_eval_report[f"synth_{mkey}"] = m_sv_metrics
            base_eval_report["matched_560_baselines"]["synth"][mkey] = m_sv_metrics
            if real_val_path is not None:
                rv_m_out = run_report_dir / f"09_eval_base_{mkey}_real_val.json"
                reused_m = (reuse_base_path / rv_m_out.name) if reuse_base_path is not None else None
                if reused_m is not None and reused_m.exists():
                    shutil.copy2(reused_m, rv_m_out)
                else:
                    _run_with_vram_monitor(
                        build_eval_v45_cmd(
                            model_560,
                            real_val_path,
                            rv_m_out,
                            prompt_profile="P1_think",
                            closed_loop=True,
                            expected_soft_tokens=EXPECTED_SOFT_TOKENS,
                            override_soft_tokens=False,
                        )
                    )
                m_rv_metrics = json.loads(rv_m_out.read_text(encoding="utf-8"))["per_seed_metrics"]
                base_eval_report[f"real_val_{mkey}"] = m_rv_metrics
                base_eval_report["matched_560_baselines"]["real_val"][mkey] = m_rv_metrics

        if reused_base_info is not None:
            base_gen_json = reused_base_info["general_check_json"]
        else:
            base_gen_json = run_report_dir / "09_eval_base_general_check.json"
            _run_with_vram_monitor(build_general_check_cmd(model_560, base_gen_json, vqa_ocr_jsonl=vqa_ocr_path))
        base_eval_report["general_check"] = {
            k: v for k, v in json.loads(base_gen_json.read_text(encoding="utf-8")).items() if k != "records"
        }
        report["stages"]["eval_base"] = base_eval_report
        _persist()

        # 6. Train + sweep each requested arm serially on 1x B200 (keeping /tmp peak <= 100 GB per arm!)
        arm_results: dict[str, dict[str, Any]] = {}
        for cur_arm in arms_to_run:
            asm_manifest = assembled_by_arm[cur_arm]["manifest"]
            hf_dataset_dir = Path(asm_manifest["hf_dataset_dir"])
            arm_ckpt_root = run_ckpt_root / f"arm_{cur_arm}"
            arm_report_dir = run_report_dir / f"arm_{cur_arm}"
            arm_ckpt_root.mkdir(parents=True, exist_ok=True)
            arm_report_dir.mkdir(parents=True, exist_ok=True)

            cte_mod = importlib.import_module("gemma_trace.train.colab_train_eval")
            sft_tmpl_dir = Path(f"/tmp/_gemma4_sft_tmpl_arm_{cur_arm}")
            sft_model_dir, sft_marker_override, sft_tmpl_info = cte_mod.resolve_sft_model_and_template(
                model_560, sft_tmpl_dir, model_id=PINNED_MODEL_ID
            )
            try:
                sft_out = arm_ckpt_root / "stage1_sft_lora"
                resolved_yaml = write_resolved_sft_config(
                    Path(SFT_CONFIG_RELPATH),
                    arm_report_dir / f"v5_pilot2k_arm_{cur_arm}.resolved.yaml",
                    hf_dataset_dir=hf_dataset_dir,
                    output_dir=sft_out,
                    model_dir=sft_model_dir,
                    assistant_message_template=sft_marker_override,
                    seed=seed,
                )
                preflight_json = arm_report_dir / "04_container_preflight.json"
                pf_stats = _run_with_vram_monitor(
                    build_container_preflight_cmd(
                        sft_model_dir,
                        hf_dataset_dir,
                        resolved_yaml,
                        preflight_json,
                        upstream_model_dir=model_560,
                    )
                )
                sft_stats = _run_with_vram_monitor(build_sft_launch_cmd(resolved_yaml))
                final_adapter = _resolve_final_adapter_dir(sft_out)
                cte_mod.restore_upstream_adapter_metadata(final_adapter, model_560)
            finally:
                if sft_tmpl_info is not None:
                    cte_mod._remove_dir_without_following_symlinks(sft_tmpl_dir)
            ad_chk_json = arm_report_dir / "05_adapter_check.json"
            _run_with_vram_monitor(build_adapter_check_cmd(final_adapter, model_560, ad_chk_json))

            merged_dir = Path(f"/tmp/v45_pilot2k_merged_arm_{cur_arm}")
            if merged_dir.exists():
                shutil.rmtree(merged_dir)
            merge_stats = _run_with_vram_monitor(build_streaming_merge_cmd(final_adapter, merged_dir))
            shutil.copy2(model_560 / "processor_config.json", merged_dir / "processor_config.json")

            vh_json = arm_report_dir / "06_merged_vision_hash.json"
            _run_with_vram_monitor(build_vision_hash_cmd(model_560, merged_dir, vh_json))
            merged_vh = json.loads(vh_json.read_text(encoding="utf-8"))

            rp_data = None
            if not skip_reload_parity:
                rp_json = arm_report_dir / "07_reload_parity.json"
                _run_with_vram_monitor(build_reload_parity_cmd(model_560, final_adapter, merged_dir, rp_json))
                rp_data = json.loads(rp_json.read_text(encoding="utf-8"))

            sweep_res = run_sequential_wise_ft_sweep(
                model_560=model_560,
                merged_dir=merged_dir,
                merged_vision_hash=merged_vh,
                tmp_wise_root=Path(f"/tmp/v45_wise_ft_arm_{cur_arm}"),
                run_ckpt_root=arm_ckpt_root,
                run_report_dir=arm_report_dir,
                synth_dev_jsonl=shared_synth_val_jsonl,
                real15_path=real_val_path,
                base_p0_synth=base_synth_paths[0],
                base_p1_synth=base_synth_paths[1],
                base_gen_json=base_gen_json,
                base_p0_real15=base_real_paths[0] if base_real_paths else None,
                base_p1_real15=base_real_paths[1] if len(base_real_paths) > 1 else None,
                base_frontier_synth_jsons=tuple(base_synth_paths),
                base_frontier_real_jsons=tuple(base_real_paths),
                vqa_ocr_jsonl=vqa_ocr_path,
                lambdas=resolved_lambdas,
                run_cmd=_run_with_vram_monitor,
                on_stage_complete=_persist,
            )
            arm_results[cur_arm] = {
                "preflight": {**pf_stats, "result": json.loads(preflight_json.read_text(encoding="utf-8"))},
                "stage1_sft": {
                    **sft_stats,
                    "final_adapter_dir": str(final_adapter),
                    "adapter_check": json.loads(ad_chk_json.read_text(encoding="utf-8")),
                },
                "streaming_merge": {**merge_stats, "vision_hash": merged_vh, "reload_parity": rp_data},
                "wise_ft_sweep": sweep_res,
            }
            report["stages"][f"arm_{cur_arm}"] = arm_results[cur_arm]
            _persist()

        # 7. Section 6 Frozen Dec 4 Decision Gate (Arm S vs Arm H / NEITHER — NEVER touches sealed YCB-V / CF-Synth!)
        report["primary_lambda_comparison_by_arm"] = {
            k: v["wise_ft_sweep"].get("primary_lambda_comparison") for k, v in arm_results.items()
        }
        if real_val_path is not None and "S" in arm_results:
            arm_s_sw = arm_results["S"]["wise_ft_sweep"]
            arm_h_sw = arm_results["H"]["wise_ft_sweep"] if "H" in arm_results else None
            v5_gate_json = run_report_dir / "13_v5_pilot_decision_gate.json"
            _run_with_vram_monitor(
                build_v5_pilot_gate_cmd(
                    base_frontier_synth_jsons=tuple(base_synth_paths),
                    base_frontier_real_val_jsons=tuple(base_real_paths),
                    arm_s_synth_json=Path(arm_s_sw["selected_ft_synth_json"]),
                    arm_s_real_val_json=Path(arm_s_sw["selected_ft_real_json"]),
                    arm_s_general_json=Path(arm_s_sw["selected_ft_general_json"]),
                    general_base_json=base_gen_json,
                    output_json=v5_gate_json,
                    arm_h_synth_json=Path(arm_h_sw["selected_ft_synth_json"]) if arm_h_sw else None,
                    arm_h_real_val_json=Path(arm_h_sw["selected_ft_real_json"]) if arm_h_sw else None,
                    arm_h_general_json=Path(arm_h_sw["selected_ft_general_json"]) if arm_h_sw else None,
                )
            )
            v5_gate = json.loads(v5_gate_json.read_text(encoding="utf-8"))
            report["v5_pilot_gate"] = v5_gate
            decision = str(v5_gate.get("decision") or "NEITHER")
            report["selected_pilot_gate_verdict"] = decision
            if decision == "ARM_H" and arm_h_sw is not None:
                report["selected_arm"] = "ARM_H"
                report["selected_wise_ft_lambda"] = arm_h_sw["selected_wise_ft_lambda"]
                report["selected_wise_ft_prompt_profile"] = arm_h_sw["selected_wise_ft_prompt_profile"]
                report["selected_wise_ft_checkpoint_dir"] = arm_h_sw["selected_wise_ft_checkpoint_dir"]
                report["status"] = "passed"
            elif decision == "ARM_S":
                report["selected_arm"] = "ARM_S"
                report["selected_wise_ft_lambda"] = arm_s_sw["selected_wise_ft_lambda"]
                report["selected_wise_ft_prompt_profile"] = arm_s_sw["selected_wise_ft_prompt_profile"]
                report["selected_wise_ft_checkpoint_dir"] = arm_s_sw["selected_wise_ft_checkpoint_dir"]
                report["status"] = "passed"
            else:
                report["selected_arm"] = "NO_QUALIFYING_CANDIDATE"
                report["selected_wise_ft_checkpoint_dir"] = None
                report["status"] = "guardrails_failed"
        else:
            only_arm = arms_to_run[0]
            only_sw = arm_results[only_arm]["wise_ft_sweep"]
            only_verdict = str(only_sw.get("selected_pilot_gate_verdict") or "")
            single_qualified = only_verdict in ("ARM_S", "GO")
            report["selected_wise_ft_lambda"] = only_sw["selected_wise_ft_lambda"]
            report["selected_wise_ft_prompt_profile"] = only_sw["selected_wise_ft_prompt_profile"]
            report["selected_wise_ft_checkpoint_dir"] = (
                only_sw["selected_wise_ft_checkpoint_dir"] if single_qualified else None
            )
            if only_arm == "H":
                # Standalone Arm H without paired Arm S MUST NEVER be marked `passed` or `ARM_H`!
                report["selected_arm"] = "AWAITING_ARM_S" if single_qualified else "NO_QUALIFYING_CANDIDATE"
                report["selected_pilot_gate_verdict"] = None
                report["status"] = "completed_awaiting_arm_s" if single_qualified else "guardrails_failed"
            else:
                report["selected_pilot_gate_verdict"] = only_verdict
                if single_qualified:
                    report["selected_arm"] = "ARM_S"
                    report["status"] = "passed"
                else:
                    report["selected_arm"] = "NO_QUALIFYING_CANDIDATE"
                    report["status"] = "guardrails_failed"
        _persist()
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        _persist()
        raise
    return report


@app.function(
    image=cpu_vqa_image,
    cpu=4.0,
    memory=8192,
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=1800,
)
def modal_prepare_vqa_v5(
    *,
    vqa_root: str = "/mnt/halo/data/v5_vqa",
    vqa_ocr_num_items: int = 30,
    replay_vqa_target_rows: int = 220,
    pilot_replay_rows: int = 400,
    seed: int = 42,
    reuse_cached_vqa: bool = False,
) -> dict[str, Any]:
    """CPU-only cloud helper: pre-cache MIT DocVQA General-Check-150 + Replay clean_vqa + 0-overlap verification."""
    root = Path(vqa_root)
    gc_vqa_dir = root / "general_check_vqa_ocr"
    replay_vqa_dir = root / "replay_vqa"
    pilot_replay_dir = root / "pilot_replay_400"
    for d in (
        Path("/mnt/halo/hf"),
        Path("/mnt/halo/hf/datasets"),
        Path("/mnt/halo/tmp"),
        root,
        gc_vqa_dir,
        replay_vqa_dir,
        pilot_replay_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    t0 = time.perf_counter()

    def _run_cpu(cmd: list[str]) -> float:
        st = time.perf_counter()
        sys.stdout.write(f"\n>>> CPU RUN: {' '.join(cmd)}\n")
        sys.stdout.flush()
        proc = subprocess.run(cmd, cwd="/workspace", check=False)
        dt = round(time.perf_counter() - st, 2)
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed (rc={proc.returncode}, {dt}s): {' '.join(cmd)}")
        return dt

    # 1. Resolve pinned Gemma 4 tokenizer.json from HF cache (or fetch lightweight tokenizer.json only)
    tok_path: Path | None = None
    cached_tok = (
        Path("/mnt/halo/hf/hub")
        / f"models--{PINNED_MODEL_ID.replace('/', '--')}"
        / "snapshots"
        / PINNED_REVISION
        / "tokenizer.json"
    )
    if cached_tok.exists():
        tok_path = cached_tok
    else:
        dl_proc = subprocess.run(
            [
                "python",
                "-c",
                (
                    "from huggingface_hub import hf_hub_download; "
                    f"print(hf_hub_download({PINNED_MODEL_ID!r}, 'tokenizer.json', revision={PINNED_REVISION!r}))"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if dl_proc.returncode == 0 and dl_proc.stdout.strip():
            cand = Path(dl_proc.stdout.strip().splitlines()[-1])
            if cand.exists():
                tok_path = cand

    vqa_ocr_manifest = gc_vqa_dir / "vqa_ocr_manifest.jsonl"
    vqa_ocr_jsonl = gc_vqa_dir / "vqa_ocr.jsonl"
    gc_150_jsonl = root / "general_check_150.jsonl"
    clean_vqa_manifest = replay_vqa_dir / "clean_vqa_manifest.jsonl"
    clean_vqa_jsonl = replay_vqa_dir / "clean_vqa.jsonl"
    replay_fetch_json = root / "02_fetch_replay_clean_vqa.json"

    # 2-4. Fetch or reuse cached MIT DocVQA vqa_ocr, general_check_150, and replay clean_vqa
    if reuse_cached_vqa and vqa_ocr_jsonl.exists() and gc_150_jsonl.exists() and clean_vqa_jsonl.exists():
        dt_vqa_ocr = 0.0
        dt_gc_export = 0.0
        dt_fetch_replay = 0.0
        gc_items = [json.loads(ln) for ln in gc_150_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        gc_axis_counts: dict[str, int] = {}
        for it in gc_items:
            ax = str(it.get("axis") or "unknown")
            gc_axis_counts[ax] = gc_axis_counts.get(ax, 0) + 1
        if len(gc_items) != 150:
            raise AssertionError(f"Expected 150 general_check items, got {len(gc_items)} ({gc_axis_counts})")
        fetch_summary = (
            json.loads(replay_fetch_json.read_text(encoding="utf-8"))
            if replay_fetch_json.exists()
            else {
                "manifest_jsonl": str(clean_vqa_jsonl),
                "count": sum(1 for ln in clean_vqa_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()),
                "reused_cached": True,
            }
        )
    else:
        gc_prep_json = root / "01_prepare_vqa_ocr.json"
        dt_vqa_ocr = _run_cpu(
            [
                "python",
                "gemma_trace/eval/general_check.py",
                "--prepare-vqa-ocr-dir",
                str(gc_vqa_dir),
                "--prepare-vqa-num-items",
                str(vqa_ocr_num_items),
                "--seed",
                str(seed),
                "--output-json",
                str(gc_prep_json),
            ]
        )
        shutil.copy2(vqa_ocr_manifest, vqa_ocr_jsonl)

        dt_gc_export = _run_cpu(build_general_check_export_cmd(gc_150_jsonl, vqa_ocr_jsonl=vqa_ocr_jsonl))
        gc_items = [json.loads(ln) for ln in gc_150_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        gc_axis_counts = {}
        for it in gc_items:
            ax = str(it.get("axis") or "unknown")
            gc_axis_counts[ax] = gc_axis_counts.get(ax, 0) + 1
        if len(gc_items) != 150:
            raise AssertionError(f"Expected 150 general_check items, got {len(gc_items)} ({gc_axis_counts})")

        fetch_cmd = [
            "python",
            "gemma_trace/train/build_concise_replay.py",
            "--fetch-real-vqa-dir",
            str(replay_vqa_dir),
            "--total-rows",
            str(replay_vqa_target_rows * 5),
            "--seed",
            str(seed),
            "--exclude-vqa-jsonl",
            str(vqa_ocr_jsonl),
            "--general-check-jsonl",
            str(gc_150_jsonl),
            "--output-json",
            str(replay_fetch_json),
        ]
        if tok_path is not None:
            fetch_cmd.extend(["--tokenizer-json", str(tok_path)])
        dt_fetch_replay = _run_cpu(fetch_cmd)
        shutil.copy2(clean_vqa_manifest, clean_vqa_jsonl)
        fetch_summary = json.loads(replay_fetch_json.read_text(encoding="utf-8"))

    # 5. Build 400-row Pilot concise replay JSONL & run fail-closed assert_zero_general_check_overlap
    pilot_replay_jsonl = pilot_replay_dir / "concise_replay_400.jsonl"
    pilot_replay_json = root / "03_pilot_concise_replay_400.json"
    build_cmd = [
        "python",
        "gemma_trace/train/build_concise_replay.py",
        "--output-jsonl",
        str(pilot_replay_jsonl),
        "--total-rows",
        str(pilot_replay_rows),
        "--seed",
        str(seed),
        "--vqa-manifest-jsonl",
        str(clean_vqa_jsonl),
        "--general-check-jsonl",
        str(gc_150_jsonl),
        "--output-json",
        str(pilot_replay_json),
    ]
    if tok_path is not None:
        build_cmd.extend(["--tokenizer-json", str(tok_path)])
    dt_build_replay = _run_cpu(build_cmd)
    replay_summary = json.loads(pilot_replay_json.read_text(encoding="utf-8"))

    # Record Section 3 non-spatial IF format-drift-guard breakdown from the freshly written JSONL
    rebuilt_rows = [json.loads(ln) for ln in pilot_replay_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    bare_ltr = dict.fromkeys(("A", "B", "C", "D", "E"), 0)
    ans_ltr = dict.fromkeys(("A", "B", "C", "D", "E"), 0)
    plain_yn = {"Yes": 0, "No": 0}
    structured_other = 0
    for row in rebuilt_rows:
        if row.get("replay_slice") != "instruction_following":
            continue
        ans = str(row.get("answer_text") or "")
        if ans in bare_ltr:
            bare_ltr[ans] += 1
        elif ans.startswith("Answer: ") and ans[8:] in ans_ltr:
            ans_ltr[ans[8:]] += 1
        elif ans in plain_yn:
            plain_yn[ans] += 1
        else:
            structured_other += 1
    replay_summary["if_format_counts"] = {
        "bare_letter_mcq": bare_ltr,
        "answer_prefix_mcq": ans_ltr,
        "plain_yes_no": plain_yn,
        "structured_if_other": structured_other,
    }
    pilot_replay_json.write_text(json.dumps(replay_summary, indent=2) + "\n", encoding="utf-8")

    # 6. Run full split firewall (file/pixel SHA-256, 64-bit DCT pHash, orig+mirrored dHash, 4-gram) vs general_check_150!
    verify_json = root / "04_verify_splits_replay_vs_general_check.json"
    dt_verify = _run_cpu(
        [
            "python",
            "gemma_trace/scripts/verify_splits.py",
            "--train",
            str(pilot_replay_jsonl),
            "--general-check",
            str(gc_150_jsonl),
            "--output-json",
            str(verify_json),
        ]
    )
    verify_report = json.loads(verify_json.read_text(encoding="utf-8"))

    summary: dict[str, Any] = {
        "schema_version": "trace-factory-v5-vqa-cache",
        "status": "passed",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "tokenizer_json": str(tok_path) if tok_path is not None else "word_punct_fallback",
        "paths": {
            "vqa_ocr_jsonl": str(vqa_ocr_jsonl),
            "vqa_ocr_manifest_jsonl": str(vqa_ocr_manifest),
            "general_check_150_jsonl": str(gc_150_jsonl),
            "clean_vqa_jsonl": str(clean_vqa_jsonl),
            "clean_vqa_manifest_jsonl": str(clean_vqa_manifest),
            "pilot_concise_replay_400_jsonl": str(pilot_replay_jsonl),
            "verify_splits_json": str(verify_json),
        },
        "general_check_150": {
            "total_items": len(gc_items),
            "axis_counts": gc_axis_counts,
        },
        "replay_clean_vqa_fetch": fetch_summary,
        "pilot_concise_replay_400": replay_summary,
        "verify_splits_replay_vs_general_check": {
            "passed": verify_report["passed"],
            "total_violations": verify_report["total_violations"],
            "violation_counts": verify_report["violation_counts"],
            "partitions": verify_report["partitions"],
        },
        "timings_seconds": {
            "prepare_vqa_ocr": dt_vqa_ocr,
            "export_general_check_150": dt_gc_export,
            "fetch_replay_clean_vqa": dt_fetch_replay,
            "build_pilot_concise_replay_400": dt_build_replay,
            "verify_splits": dt_verify,
        },
    }
    summary_path = root / "vqa_cache_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return summary


@app.function(
    image=image,
    gpu="B200:1",
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def modal_eval_base_frontier(
    run_id: str = "v5_base_frontier_01",
    synth_val_jsonl: str = "/mnt/halo/factory/v5_synth_val_01/records.jsonl",
    real_val_jsonl: str = "/mnt/halo/bop/processed/tless_real_val/records.jsonl",
    vqa_ocr_jsonl: str = "/mnt/halo/data/v5_vqa/general_check_vqa_ocr/vqa_ocr.jsonl",
    profiles: str = "P0,P1,P1_think",
    include_p1_think_560: bool = True,
) -> dict[str, Any]:
    """Run Base Gemma 4 26B-A4B-it frontier on General-Check-150, T-LESS-180, early Synth-Val, and 12-item T-LESS sanity."""
    resolved_profiles = parse_profiles(profiles)
    resolved_run_id = run_id.strip() or "v5_base_frontier_01"
    run_report_dir = Path(f"/mnt/halo/reports/{resolved_run_id}")

    for d in (Path("/mnt/halo/hf"), Path("/mnt/halo/hf/datasets"), Path("/mnt/halo/tmp"), run_report_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    vqa_ocr_path = Path(vqa_ocr_jsonl) if vqa_ocr_jsonl.strip() else None
    real_val_path = Path(real_val_jsonl) if real_val_jsonl.strip() else None
    synth_val_path = Path(synth_val_jsonl) if synth_val_jsonl.strip() else None

    if vqa_ocr_path is not None and not vqa_ocr_path.exists():
        raise FileNotFoundError(f"vqa_ocr_jsonl not found: {vqa_ocr_path}")
    if real_val_path is not None and not real_val_path.exists():
        raise FileNotFoundError(f"real_val_jsonl not found: {real_val_path}")
    if synth_val_path is not None and not synth_val_path.exists():
        raise FileNotFoundError(f"synth_val_jsonl not found: {synth_val_path}")

    report: dict[str, Any] = {
        "schema_version": "trace-factory-v5-base-frontier",
        "run_id": resolved_run_id,
        "base_frontier_token_budgets": build_base_frontier_token_budgets(
            resolved_profiles,
            expected_soft_tokens=EXPECTED_SOFT_TOKENS,
            p1_think_soft_tokens=P1_THINK_SOFT_TOKENS,
            include_p1_think_matched_560=include_p1_think_560,
        ),
        "report_dir": str(run_report_dir),
        "hardware": "B200:1",
        "pinned_model_id": PINNED_MODEL_ID,
        "pinned_revision": PINNED_REVISION,
        "profiles": list(resolved_profiles),
        "inputs": {
            "vqa_ocr_jsonl": str(vqa_ocr_path) if vqa_ocr_path is not None else None,
            "real_val_jsonl": str(real_val_path) if real_val_path is not None else None,
            "synth_val_jsonl": str(synth_val_path) if synth_val_path is not None else None,
        },
        "status": "running",
        "stages": {},
    }
    summary_path = run_report_dir / "summary.json"

    def _persist() -> None:
        summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        volume.commit()

    try:
        # 0. Stage pinned 560-token Gemma 4 26B-A4B-it snapshot on local container NVMe /tmp
        model_560 = Path(MODEL_560_DIR)
        prep_json = run_report_dir / "01_prepare_560.json"
        prep_stats = _run_with_vram_monitor(build_prepare_560_cmd(model_560, prep_json))
        report["stages"]["prepare_560"] = {**prep_stats, "manifest": json.loads(prep_json.read_text(encoding="utf-8"))}
        _persist()

        # 1. General-Check-150 (5 axes incl. MIT DocVQA vqa_ocr)
        base_gen_json = run_report_dir / "09_eval_base_general_check.json"
        gen_stats = _run_with_vram_monitor(
            build_general_check_cmd(model_560, base_gen_json, vqa_ocr_jsonl=vqa_ocr_path)
        )
        report["stages"]["general_check"] = {
            **gen_stats,
            "output_json": str(base_gen_json),
            "summary": {
                k: v for k, v in json.loads(base_gen_json.read_text(encoding="utf-8")).items() if k != "records"
            },
        }
        _persist()

        # 2. T-LESS-180 Real-Val across requested profiles (P0, P1, P1_think) with --closed-loop
        real_eval_json_by_prof: dict[str, Path] = {}
        real_stage_report: dict[str, Any] = {}
        if real_val_path is not None:
            for prof in resolved_profiles:
                rv_out = run_report_dir / f"09_eval_base_{prof}_real_val.json"
                rv_stats = _run_with_vram_monitor(
                    build_eval_v45_cmd(model_560, real_val_path, rv_out, prompt_profile=prof, closed_loop=True)
                )
                real_eval_json_by_prof[prof] = rv_out
                rv_data = json.loads(rv_out.read_text(encoding="utf-8"))
                real_stage_report[prof] = {
                    **rv_stats,
                    "soft_tokens": P1_THINK_SOFT_TOKENS if prof == "P1_think" else EXPECTED_SOFT_TOKENS,
                    "matched_to_ft_budget": prof != "P1_think",
                    "output_json": str(rv_out),
                    "per_seed_metrics": rv_data["per_seed_metrics"],
                }
                report["stages"]["real_val"] = real_stage_report
                _persist()
            if (
                include_p1_think_560
                and "P1_think" in resolved_profiles
                and P1_THINK_SOFT_TOKENS != EXPECTED_SOFT_TOKENS
            ):
                mkey = f"P1_think_{EXPECTED_SOFT_TOKENS}"
                rv_m_out = run_report_dir / f"09_eval_base_{mkey}_real_val.json"
                rv_m_stats = _run_with_vram_monitor(
                    build_eval_v45_cmd(
                        model_560,
                        real_val_path,
                        rv_m_out,
                        prompt_profile="P1_think",
                        closed_loop=True,
                        expected_soft_tokens=EXPECTED_SOFT_TOKENS,
                        override_soft_tokens=False,
                    )
                )
                rv_m_data = json.loads(rv_m_out.read_text(encoding="utf-8"))
                real_stage_report[mkey] = {
                    **rv_m_stats,
                    "soft_tokens": EXPECTED_SOFT_TOKENS,
                    "matched_to_ft_budget": True,
                    "output_json": str(rv_m_out),
                    "per_seed_metrics": rv_m_data["per_seed_metrics"],
                }
                report["stages"]["real_val"] = real_stage_report
                _persist()

        # 3. Early headroom Synth-Val (`v5_synth_val_01`) across requested profiles (P0, P1, P1_think)
        synth_stage_report: dict[str, Any] = {}
        if synth_val_path is not None:
            for prof in resolved_profiles:
                sv_out = run_report_dir / f"09_eval_base_{prof}_synth_val_01.json"
                sv_stats = _run_with_vram_monitor(
                    build_eval_v45_cmd(model_560, synth_val_path, sv_out, prompt_profile=prof)
                )
                sv_data = json.loads(sv_out.read_text(encoding="utf-8"))
                synth_stage_report[prof] = {
                    **sv_stats,
                    "soft_tokens": P1_THINK_SOFT_TOKENS if prof == "P1_think" else EXPECTED_SOFT_TOKENS,
                    "matched_to_ft_budget": prof != "P1_think",
                    "output_json": str(sv_out),
                    "per_seed_metrics": sv_data["per_seed_metrics"],
                }
                report["stages"]["synth_val_01"] = synth_stage_report
                _persist()
            if (
                include_p1_think_560
                and "P1_think" in resolved_profiles
                and P1_THINK_SOFT_TOKENS != EXPECTED_SOFT_TOKENS
            ):
                mkey = f"P1_think_{EXPECTED_SOFT_TOKENS}"
                sv_m_out = run_report_dir / f"09_eval_base_{mkey}_synth_val_01.json"
                sv_m_stats = _run_with_vram_monitor(
                    build_eval_v45_cmd(
                        model_560,
                        synth_val_path,
                        sv_m_out,
                        prompt_profile="P1_think",
                        expected_soft_tokens=EXPECTED_SOFT_TOKENS,
                        override_soft_tokens=False,
                    )
                )
                sv_m_data = json.loads(sv_m_out.read_text(encoding="utf-8"))
                synth_stage_report[mkey] = {
                    **sv_m_stats,
                    "soft_tokens": EXPECTED_SOFT_TOKENS,
                    "matched_to_ft_budget": True,
                    "output_json": str(sv_m_out),
                    "per_seed_metrics": sv_m_data["per_seed_metrics"],
                }
                report["stages"]["synth_val_01"] = synth_stage_report
                _persist()

        # 4. 15-min T-LESS Recognition & Breakdown Sanity Check (`09b_tless_recognition_sanity.json`)
        if real_val_path is not None and real_eval_json_by_prof:
            breakdown = summarize_tless_eval_breakdown(real_val_path, real_eval_json_by_prof)
            probe_items = select_tless_recognition_probe_items(real_val_path, num_items=12, seed=42)
            probe_items_json = run_report_dir / "09b_tless_recognition_probe_items.json"
            probe_items_json.write_text(json.dumps(probe_items, indent=2) + "\n", encoding="utf-8")
            probe_raw_json = run_report_dir / "09b_tless_recognition_probe_raw.json"
            probe_stats = _run_with_vram_monitor(
                build_tless_recognition_probe_cmd(model_560, probe_items_json, probe_raw_json)
            )
            probe_results = json.loads(probe_raw_json.read_text(encoding="utf-8"))
            sanity_payload = {
                "schema_version": "trace-factory-v5-tless-recognition-sanity",
                "run_id": resolved_run_id,
                "pinned_model_id": PINNED_MODEL_ID,
                "pinned_revision": PINNED_REVISION,
                "tless_eval_breakdown": breakdown,
                "tless_visual_recognition_probe": probe_results,
                "probe_runtime": probe_stats,
            }
            sanity_json = run_report_dir / "09b_tless_recognition_sanity.json"
            sanity_json.write_text(json.dumps(sanity_payload, indent=2) + "\n", encoding="utf-8")
            report["stages"]["tless_recognition_sanity"] = {
                **probe_stats,
                "output_json": str(sanity_json),
                "recognition_n_correct": probe_results["n_correct"],
                "recognition_total": probe_results["total"],
                "recognition_accuracy_pct": probe_results["accuracy_pct"],
                "recognition_passed_bar": probe_results["passed_bar"],
                "t2_still_hidden_sample_ids": sorted(breakdown["t2_still_hidden_by_sample_id"]),
            }
            _persist()

        report["status"] = "passed"
        _persist()
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        _persist()
        raise
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return report


@app.local_entrypoint()
def main(
    spatial_jsonl: str,
    arm: str = "S",
    run_both_arms: bool = False,
    real_anchor_jsonl: str = "",
    synth_val_jsonl: str = "",
    real_val_jsonl: str = "",
    real15_jsonl: str = "",
    vqa_ocr_jsonl: str = "",
    vqa_manifest_jsonl: str = "",
    reuse_base_dir: str = "",
    lambdas: str = "0.7,0.85,1.0",
    run_id: str = "",
    train_size: int = 2000,
    dev_size: int = 300,
    t1_ratio: float = 0.40,
    t2_ratio: float = 0.25,
    t3_ratio: float = 0.35,
    replay_ratio: float = 0.20,
    self_generate_replay: bool = False,
    seed: int = 42,
    skip_reload_parity: bool = False,
) -> None:
    res = run_pilot_2k_pipeline.remote(
        spatial_jsonl=spatial_jsonl,
        arm=arm,
        run_both_arms=run_both_arms,
        real_anchor_jsonl=real_anchor_jsonl,
        synth_val_jsonl=synth_val_jsonl,
        real_val_jsonl=real_val_jsonl,
        real15_jsonl=real15_jsonl,
        vqa_ocr_jsonl=vqa_ocr_jsonl,
        vqa_manifest_jsonl=vqa_manifest_jsonl,
        reuse_base_dir=reuse_base_dir,
        lambdas=lambdas,
        run_id=run_id,
        train_size=train_size,
        dev_size=dev_size,
        t1_ratio=t1_ratio,
        t2_ratio=t2_ratio,
        t3_ratio=t3_ratio,
        replay_ratio=replay_ratio,
        self_generate_replay=self_generate_replay,
        seed=seed,
        skip_reload_parity=skip_reload_parity,
    )
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
