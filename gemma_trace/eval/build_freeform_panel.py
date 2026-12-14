#!/usr/bin/env python3
"""Independent Blind Clause 3 Free-Form Real-Photo Panel Builder & Sealer.

Constructs a strictly independent, license-verified, zero-TRACE-leak free-form natural-language
real-photo evaluation panel (default target: >= 120 questions across >= 30 independent scenes with
>= 30 preregistered view/state/relation answer-flip `A`/`B` pairs) compatible with
`gemma_trace/eval/freeform_real_eval.py`.

Zero heavy top-level dependencies (Python stdlib + PIL only; `verify_splits` and `huggingface_hub`
are imported lazily via `importlib.import_module` only when invoked).

Strict Firewalls:
  1. **Dataset Disjointness Firewall**: Permanently rejects ANY dataset used in training or other
     benchmarks (`hb`, `lm`, `lmo`, `tless`, `ycbv`, `erqa`, `robospatial_home`, plus `coco`,
     `mscoco`, `ade20k`, `scannet`, `visualgenome`, `hssd`, `arkitscenes`, `dl3dv`, `objectron`,
     `3dsrbench`).
  2. **SPDX License Firewall** (verified against upstream BOP & HF cards):
     - Permanently bans Non-Commercial / custom non-SPDX datasets: `tyol` (`CC-BY-NC-4.0`),
       `handal` (upstream `CC-BY-NC-SA-4.0`), `xyzibd` / `itoddmv` (`CC-BY-NC-SA-4.0`),
       `icbin` / `ruapc` / `icmi` (`other`).
     - Default strict allowlist: `CC0-1.0`, `CC-BY-4.0`, `MIT`, `Apache-2.0`, `BSD-3-Clause`
       (e.g. `ocid` `CC-BY-4.0` + `ocid_ref` `MIT`, `clearpose` `MIT`, `wildrgbd` `MIT`,
       fresh `probe20_guide.py` smartphone scenes `CC0-1.0`). `ipd` (3-way upstream conflict)
       and `housecat6d` (missing upstream LICENSE) are rejected fail-closed.
     - `CC-BY-SA-4.0` datasets (`hope` `hope_val_realsense`, `tudl`) are REJECTED by default and
       allowed ONLY with explicit `--allow-eval-only-sharealike` (marks `redistributable: false`
       in `panel_manifest.json` — strictly internal non-redistributed evaluation only!).
  3. **Zero-Leakage Contamination Firewall**: Required `--overlap-split NAME=PATH` runs
     `gemma_trace.scripts.verify_splits.verify_partitions(..., phash_max_hamming=8)` across exact
     byte/pixel SHA-256, DCT pHash <= 8, dHash <= 6, mirrored dHash <= 6, 4-grams, and short prompts
     (`sealed=true` requires `ran=true`, `passed=true`, `0` violations, and Clause 3 coverage!).
  4. **Blind Packaging Discipline**: NEVER prints raw questions, gold answers, or image contents to
     stdout; emits ONLY aggregate counts, license records, firewall summary, and SHA-256 checksums.
  5. **Fail-Closed Private HF Upload**: `--upload-hf-repo` verifies literal `repo_info.private is True`
     BEFORE transferring any byte.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import importlib
import io
import json
import os
import random
import re
import statistics
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

try:
    from gemma_trace.eval import freeform_real_eval as _ff
except ImportError:
    _repo_root_str = str(Path(__file__).resolve().parents[2])
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)
    _ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")

# ---------------------------------------------------------------------------
# License & Dataset Disjointness Registry (Verified Against Upstream Cards)
# ---------------------------------------------------------------------------
STRICT_PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "CC0-1.0",
        "CC-BY-4.0",
        "MIT",
        "Apache-2.0",
        "BSD-3-Clause",
    }
)
EVAL_ONLY_SHAREALIKE_LICENSES: frozenset[str] = frozenset({"CC-BY-SA-4.0"})

# Datasets permanently forbidden due to training/eval overlap or excluded upstream pools.
EXCLUDED_OVERLAP_DATASETS: frozenset[str] = frozenset(
    {
        "hb",
        "homebreweddb",
        "lm",
        "linemod",
        "lmo",
        "lm_o",
        "linemod_occluded",
        "tless",
        "t_less",
        "ycbv",
        "ycb_v",
        "ycb_video",
        "ycb10",
        "ocid_ycb10",
        "ycbv_rand",
        "ycb_luma",
        "erqa",
        "robospatial_home",
        "robospatial",
        "coco",
        "mscoco",
        "ade20k",
        "scannet",
        "scannetpp",
        "visualgenome",
        "hssd",
        "arkitscenes",
        "dl3dv",
        "objectron",
        "3dsrbench",
        "cvbench",
    }
)
_EXCLUDED_OVERLAP_ALNUM: frozenset[str] = frozenset(
    re.sub(r"[^a-z0-9]+", "", name.lower()) for name in EXCLUDED_OVERLAP_DATASETS
)

# Verified upstream license metadata for known non-overlapping real multi-view sources.
KNOWN_SOURCE_REGISTRY: dict[str, dict[str, Any]] = {
    # Permissive non-SA real multi-view datasets (redistributable with attribution)
    "ocid": {
        "spdx_license": "CC-BY-4.0",
        "license_url": "https://doi.org/10.48436/pcbjd-4wa12",
        "record_url": "https://researchdata.tuwien.ac.at/records/pcbjd-4wa12",
        "annotation_spdx_license": "MIT",
        "annotation_license_url": "https://github.com/lluma/OCID-Ref/blob/main/LICENSE",
        "hf_repo": None,
        "status": "permissive",
        "attribution": (
            "OCID – Object Clutter Indoor Dataset (Suchi et al., ICRA 2019, TU Wien ACIN, "
            "DOI 10.48436/pcbjd-4wa12, CC-BY-4.0); semantic class metadata from OCID-Ref "
            "(Wang et al., NAACL 2021, github.com/lluma/OCID-Ref, MIT License). YCB10 strictly excluded."
        ),
        "notes": (
            "65 physical ARID10 (39) + ARID20 (26) dual-camera (bottom+top) incremental cluttered "
            "indoor tabletop/floor RGB-D scenes across 31 household classes; YCB10 permanently excluded."
        ),
    },
    "ocid_ref": {
        "spdx_license": "MIT",
        "license_url": "https://github.com/lluma/OCID-Ref/blob/main/LICENSE",
        "hf_repo": None,
        "status": "permissive",
        "attribution": "OCID-Ref (Wang et al., NAACL 2021, National Taiwan University, MIT License).",
        "notes": "Semantic object class & bbox annotations over OCID; YCB10 subset permanently excluded.",
    },
    "ipd": {
        "spdx_license": "conflict",
        "license_url": "https://huggingface.co/datasets/bop-benchmark/ipd",
        "hf_repo": "bop-benchmark/ipd",
        "status": "forbidden_license",
        "reason": (
            "3-way upstream license conflict (HF cc-by-4.0 vs BOP CC-BY-SA-4.0 vs archived "
            "github.com/intrinsic-ai/ipd CC-BY-NC-ND-4.0) plus 100% duplicate bin-picking instances — rejected."
        ),
    },
    "housecat6d": {
        "spdx_license": "unknown",
        "license_url": None,
        "hf_repo": None,
        "status": "unverified_license",
        "reason": (
            "Primary-source LICENSE file missing (github.com/Junggy/HouseCat6D returns 404 / license=None) "
            "— rejected fail-closed until primary-source SPDX license is verified."
        ),
    },
    "clearpose": {
        "spdx_license": "MIT",
        "license_url": "https://github.com/opipari/ClearPose/blob/main/LICENSE",
        "hf_repo": None,
        "status": "permissive",
        "attribution": "ClearPose (Chen et al., ECCV 2022, MIT License).",
        "notes": "51 real tabletop RGB-D scenes with 6D pose annotations (exclude set8/set9 YCB/HOPE distractors).",
    },
    "navi": {
        "spdx_license": "CC-BY-4.0",
        "license_url": "https://github.com/google/navi",
        "hf_repo": None,
        "status": "permissive",
        "attribution": "Google NAVI (Jampani et al., NeurIPS 2023, CC-BY-4.0).",
        "notes": "In-the-wild multi-view real household object photographs.",
    },
    "wildrgbd": {
        "spdx_license": "MIT",
        "license_url": "https://github.com/wildrgbd/wildrgbd/blob/main/LICENSE",
        "hf_repo": "hongchi/wildrgbd",
        "status": "permissive",
        "attribution": "WildRGB-D (Xia et al., CVPR 2024, MIT License).",
        "notes": "Real iPhone multi-view household RGB-D captures.",
    },
    "probe20_smartphone": {
        "spdx_license": "CC0-1.0",
        "hf_repo": None,
        "status": "permissive",
        "attribution": "Original freshly captured smartphone scenes via probe20_guide.py (CC0-1.0).",
        "notes": "EXIF-transposed and EXIF-stripped real everyday scenes.",
    },
    # Share-Alike BOP datasets: REJECTED by default; internal non-redistributed eval opt-in only!
    "hope": {
        "spdx_license": "CC-BY-SA-4.0",
        "hf_repo": "bop-benchmark/hope",
        "status": "eval_only_sharealike",
        "attribution": "NVIDIA HOPE (Tyree et al., ICRA 2022, CC-BY-SA-4.0; internal eval only, not redistributed).",
        "notes": "hope_val_realsense.zip (153.7 MB) has 10 scenes with public scene_gt.json; test zips withhold GT.",
    },
    "tudl": {
        "spdx_license": "CC-BY-SA-4.0",
        "hf_repo": "bop-benchmark/tudl",
        "status": "eval_only_sharealike",
        "attribution": "TUD Light (Hodan et al., ECCV 2018, CC-BY-SA-4.0; internal eval only, not redistributed).",
        "notes": "3 real scenes (dragon, frog, watering can).",
    },
    # Permanently forbidden licenses (Non-Commercial or non-SPDX custom terms)
    "tyol": {
        "spdx_license": "CC-BY-NC-4.0",
        "hf_repo": "bop-benchmark/tyol",
        "status": "forbidden_license",
        "reason": "Non-Commercial (CC-BY-NC-4.0) — permanently forbidden.",
    },
    "handal": {
        "spdx_license": "CC-BY-NC-SA-4.0",
        "hf_repo": "bop-benchmark/handal",
        "status": "forbidden_license",
        "reason": "Upstream NVlabs/HANDAL is CC-BY-NC-SA-4.0 (Non-Commercial Share-Alike) — permanently forbidden.",
    },
    "xyzibd": {
        "spdx_license": "CC-BY-NC-SA-4.0",
        "hf_repo": "bop-benchmark/xyzibd",
        "status": "forbidden_license",
        "reason": "Non-Commercial Share-Alike (CC-BY-NC-SA-4.0) — permanently forbidden.",
    },
    "itodd": {
        "spdx_license": "CC-BY-NC-SA-4.0",
        "hf_repo": "bop-benchmark/itodd",
        "status": "forbidden_license",
        "reason": "Non-Commercial Share-Alike (CC-BY-NC-SA-4.0) — permanently forbidden.",
    },
    "itoddmv": {
        "spdx_license": "CC-BY-NC-SA-4.0",
        "hf_repo": "bop-benchmark/itoddmv",
        "status": "forbidden_license",
        "reason": "Non-Commercial Share-Alike (CC-BY-NC-SA-4.0) — permanently forbidden.",
    },
    "icbin": {
        "spdx_license": "other",
        "hf_repo": "bop-benchmark/icbin",
        "status": "forbidden_license",
        "reason": "Custom non-SPDX license ('icbin-license') — permanently forbidden.",
    },
    "ruapc": {
        "spdx_license": "other",
        "hf_repo": "bop-benchmark/ruapc",
        "status": "forbidden_license",
        "reason": "Custom non-SPDX license ('ruapc-license') — permanently forbidden.",
    },
    "icmi": {
        "spdx_license": "other",
        "hf_repo": "bop-benchmark/icmi",
        "status": "forbidden_license",
        "reason": "Custom non-SPDX license ('icmi-license') — permanently forbidden.",
    },
    "ocdit": {
        "spdx_license": "CC-BY-4.0",
        "hf_repo": "bop-benchmark/ocdit",
        "status": "forbidden_synthetic",
        "reason": "Synthetic dataset, not real-world photographs.",
    },
}

# Built-in descriptive object label catalogs (id -> {"name": ..., "aliases": [...]})
BUILTIN_OBJECT_CATALOGS: dict[str, dict[int, dict[str, Any]]] = {
    # NVIDIA HOPE 28 toy grocery objects (1-indexed BOP obj_id)
    "hope": {
        1: {"name": "alphabet soup can", "aliases": ["soup can", "alphabet soup"]},
        2: {"name": "barbecue sauce bottle", "aliases": ["bbq sauce bottle", "bbq sauce", "barbecue sauce"]},
        3: {"name": "butter box", "aliases": ["butter carton", "butter"]},
        4: {"name": "cherries can", "aliases": ["cherry can", "cherries"]},
        5: {"name": "chocolate pudding box", "aliases": ["chocolate pudding", "pudding box"]},
        6: {"name": "cookies box", "aliases": ["cookie box", "cookies"]},
        7: {"name": "corn can", "aliases": ["can of corn", "corn"]},
        8: {"name": "cream cheese box", "aliases": ["cream cheese"]},
        9: {"name": "granola bars box", "aliases": ["granola box", "granola bars"]},
        10: {"name": "green beans can", "aliases": ["green bean can", "green beans"]},
        11: {"name": "ketchup bottle", "aliases": ["ketchup"]},
        12: {"name": "macaroni and cheese box", "aliases": ["mac and cheese box", "macaroni box"]},
        13: {"name": "mayonnaise jar", "aliases": ["mayo jar", "mayonnaise", "mayo"]},
        14: {"name": "milk carton", "aliases": ["milk"]},
        15: {"name": "mushrooms can", "aliases": ["mushroom can", "mushrooms"]},
        16: {"name": "mustard bottle", "aliases": ["mustard"]},
        17: {"name": "orange juice carton", "aliases": ["orange juice", "juice carton"]},
        18: {"name": "parmesan cheese container", "aliases": ["parmesan container", "parmesan"]},
        19: {"name": "peaches can", "aliases": ["peach can", "peaches"]},
        20: {"name": "peas and carrots can", "aliases": ["peas can", "peas and carrots"]},
        21: {"name": "pineapple can", "aliases": ["pineapple"]},
        22: {"name": "popcorn box", "aliases": ["popcorn"]},
        23: {"name": "raisins box", "aliases": ["raisin box", "raisins"]},
        24: {"name": "salad dressing bottle", "aliases": ["salad dressing", "dressing bottle"]},
        25: {"name": "spaghetti box", "aliases": ["spaghetti"]},
        26: {"name": "tomato sauce can", "aliases": ["tomato sauce"]},
        27: {"name": "tuna can", "aliases": ["can of tuna", "tuna"]},
        28: {"name": "yogurt cup", "aliases": ["yogurt"]},
    },
    "tudl": {
        1: {"name": "toy dragon", "aliases": ["dragon", "dragon figurine"]},
        2: {"name": "toy frog", "aliases": ["frog", "frog figurine"]},
        3: {"name": "watering can", "aliases": ["can"]},
    },
    # Intrinsic IPD 10 BOP-2025 metallic parts (custom catalog recommended for richer descriptions)
    "ipd": {
        0: {"name": "part 0 bracket", "aliases": ["part 0", "bracket 0"]},
        1: {"name": "part 1 flange", "aliases": ["part 1", "flange 1"]},
        4: {"name": "part 4 connector", "aliases": ["part 4", "connector 4"]},
        8: {"name": "part 8 housing", "aliases": ["part 8", "housing 8"]},
        10: {"name": "part 10 gear", "aliases": ["part 10", "gear 10"]},
        11: {"name": "part 11 coupler", "aliases": ["part 11", "coupler 11"]},
        14: {"name": "part 14 plate", "aliases": ["part 14", "plate 14"]},
        18: {"name": "part 18 clamp", "aliases": ["part 18", "clamp 18"]},
        19: {"name": "part 19 collar", "aliases": ["part 19", "collar 19"]},
        20: {"name": "part 20 spindle", "aliases": ["part 20", "spindle 20"]},
    },
}

DEFAULT_TARGET_ITEMS = 120
DEFAULT_TARGET_SCENES = 30
DEFAULT_TARGET_FLIP_PAIRS = 30
DEFAULT_MAX_IMAGE_SIDE = 1280
DEFAULT_PHASH_MAX_HAMMING = 8

# Geometry certification thresholds (deterministic, 3D-grounded)
MIN_VISIBLE_FRACT = 0.40
MIN_VISIBLE_PX = 400
MIN_HIDDEN_FULL_PX = 350
MAX_HIDDEN_VISIBLE_FRACT = 0.01
MIN_LR_SEP_FRAC = 0.14
MIN_DEPTH_SEP_MM = 80.0
MIN_OCCLUDER_DEPTH_MARGIN_MM = 25.0
MIN_OCCLUDER_IOU_OVER_TARGET = 0.25

_IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
_TRACE_PREFIX_STRIP_RE = re.compile(
    r"(?:\[TRACE\s+Inspect\]\s*)?"
    r"(?:TRACE\s+Inspect\s*[\u2014\-:]\s*reply\s+with\s+exact\s+4\s+lines\s*:\s*)?"
    r"(?:Evidence\s*:\s*visible\|hidden\|absent\s*)?"
    r"(?:Seen\s*:\s*photo1\|photo2\|none\s*)?"
    r"(?:Answer\s*:\s*yes\|no\|unknown\|left\|right\s*)?"
    r"(?:Next\s*:\s*left\|right\|above\|behind\|none\s*)?",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# License & Source Validation
# ---------------------------------------------------------------------------
def _norm_dataset_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _canonical_alnum(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.strip().lower())


def _lookup_known_source(norm: str, alnum: str) -> tuple[str, dict[str, Any]] | None:
    if norm in KNOWN_SOURCE_REGISTRY:
        return norm, KNOWN_SOURCE_REGISTRY[norm]
    for key, val in KNOWN_SOURCE_REGISTRY.items():
        if _canonical_alnum(key) == alnum:
            return key, val
    return None


def validate_source_license(
    dataset_name: str,
    *,
    explicit_license: str | None = None,
    allow_eval_only_sharealike: bool = False,
) -> dict[str, Any]:
    """Fail-closed source & SPDX license validation for Clause 3 free-form panel sources."""
    norm = _norm_dataset_name(dataset_name)
    alnum = _canonical_alnum(dataset_name)
    if not norm or not alnum:
        raise ValueError("Dataset source name cannot be empty")
    if norm in EXCLUDED_OVERLAP_DATASETS or alnum in _EXCLUDED_OVERLAP_ALNUM:
        raise ValueError(
            f"Source {dataset_name!r} is permanently EXCLUDED from the independent free-form panel "
            "(overlaps training / existing validation or sealed test benchmarks)."
        )

    found = _lookup_known_source(norm, alnum)
    if found is not None:
        reg_key, reg = found
        norm = reg_key
        status = reg["status"]
        if status in ("forbidden_license", "unverified_license"):
            raise ValueError(f"Source {dataset_name!r} rejected by license firewall: {reg['reason']}")
        if status == "forbidden_synthetic":
            raise ValueError(f"Source {dataset_name!r} rejected: {reg['reason']}")
        spdx = str(reg["spdx_license"])
        if explicit_license is not None and explicit_license.strip() != spdx:
            raise ValueError(
                f"Explicit license {explicit_license!r} contradicts verified registry license {spdx!r} "
                f"for dataset {dataset_name!r}"
            )
        if status == "eval_only_sharealike":
            if not allow_eval_only_sharealike:
                raise ValueError(
                    f"Source {dataset_name!r} is licensed under {spdx} (Share-Alike) and is REJECTED by default. "
                    "Pass --allow-eval-only-sharealike ONLY for internal non-redistributed evaluation."
                )
            return {
                "dataset": norm,
                "spdx_license": spdx,
                "redistributable": False,
                "attribution": reg["attribution"],
                "hf_repo": reg.get("hf_repo"),
            }
        return {
            "dataset": norm,
            "spdx_license": spdx,
            "license_url": reg.get("license_url"),
            "redistributable": True,
            "attribution": reg["attribution"],
            "hf_repo": reg.get("hf_repo"),
        }

    # Custom/external dataset: require explicit verified SPDX license!
    if not explicit_license or not explicit_license.strip():
        raise ValueError(
            f"Unknown dataset source {dataset_name!r} requires an explicit SPDX license from "
            f"{sorted(STRICT_PERMISSIVE_LICENSES)}"
        )
    spdx = explicit_license.strip()
    if spdx in STRICT_PERMISSIVE_LICENSES:
        return {
            "dataset": norm,
            "spdx_license": spdx,
            "redistributable": True,
            "attribution": f"{dataset_name} ({spdx}).",
            "hf_repo": None,
        }
    if spdx in EVAL_ONLY_SHAREALIKE_LICENSES:
        if not allow_eval_only_sharealike:
            raise ValueError(
                f"Custom source {dataset_name!r} has Share-Alike license {spdx!r}; "
                "pass --allow-eval-only-sharealike ONLY for internal non-redistributed evaluation."
            )
        return {
            "dataset": norm,
            "spdx_license": spdx,
            "redistributable": False,
            "attribution": f"{dataset_name} ({spdx}; internal eval only, not redistributed).",
            "hf_repo": None,
        }
    raise ValueError(
        f"Source {dataset_name!r} has disallowed SPDX license {spdx!r}; "
        f"only {sorted(STRICT_PERMISSIVE_LICENSES)} are permitted by default."
    )


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_copy_image(
    src_path: Path,
    dst_path: Path,
    *,
    max_side: int = DEFAULT_MAX_IMAGE_SIDE,
    jpeg_quality: int = 92,
) -> dict[str, Any]:
    """EXIF-transpose, optional aspect-preserving resize, strip all EXIF, save clean JPEG, return hash."""
    with Image.open(src_path) as opened:
        img = ImageOps.exif_transpose(opened).convert("RGB")
        orig_w, orig_h = img.size
        if max_side > 0 and max(orig_w, orig_h) > max_side:
            scale = float(max_side) / float(max(orig_w, orig_h))
            new_w = max(1, round(orig_w * scale))
            new_h = max(1, round(orig_h * scale))
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        clean = Image.frombytes("RGB", img.size, img.tobytes())
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        # Save with zero EXIF / ICC / extra metadata chunks
        clean.save(dst_path, format="JPEG", quality=jpeg_quality, subsampling=0)
        out_w, out_h = clean.size
    return {
        "width": out_w,
        "height": out_h,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "sha256": _file_sha256(dst_path),
    }


def _flip_modality_for_kind(flip_kind: str) -> str:
    if flip_kind in ("referent_swap_lr_flip", "depth_closer_farther_flip", "presence_absent_flip"):
        return "question"
    return "image"


def _assign_ab_pair(
    payload_1: dict[str, Any],
    payload_2: dict[str, Any],
    *,
    fpid: str,
    flip_kind: str,
    swap_sides: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Assign `id`, `flip_pair_id`, `flip_side` (`A`/`B`), `flip_kind`, and `flip_modality` deterministically."""
    modality = _flip_modality_for_kind(flip_kind)
    first, second = (payload_2, payload_1) if swap_sides else (payload_1, payload_2)
    row_a = {
        "id": f"{fpid}_A",
        **first,
        "flip_pair_id": fpid,
        "flip_side": "A",
        "flip_kind": flip_kind,
        "flip_modality": modality,
    }
    row_b = {
        "id": f"{fpid}_B",
        **second,
        "flip_pair_id": fpid,
        "flip_side": "B",
        "flip_kind": flip_kind,
        "flip_modality": modality,
    }
    return row_a, row_b


def _extract_probe20_target_key(raw_row: dict[str, Any], clean_q: str) -> str:
    """Extract normalized target object referent for strict same-target pairing in probe20 scenes."""
    explicit = str(raw_row.get("target") or raw_row.get("target_object") or "").strip().lower()
    if explicit:
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", explicit)).strip()
    m = re.search(
        r"\b(?:is|see|spot)\s+(?:the|an?)\s+([a-z0-9][a-z0-9\s]{0,36}?)\s+"
        r"(?:clearly\s+)?(?:visible|visibly|present|sitting|resting|located|behind|in|on|from|to)\b",
        clean_q.lower(),
    )
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    return ""


def _assert_row_scorer_roundtrip(row: dict[str, Any]) -> None:
    """Fail-closed self-check: gold_canonical & all gold_aliases score True; contradictions score False."""
    if not _ff.score_freeform_response(str(row["gold_canonical"]), row)["correct"]:
        raise AssertionError(f"canonical_roundtrip_failed item={row['id']!r}")
    for alias in row.get("gold_aliases") or []:
        if not _ff.score_freeform_response(str(alias), row)["correct"]:
            raise AssertionError(f"alias_roundtrip_failed item={row['id']!r}")
    for contra in row.get("forbidden_contradictions") or []:
        if _ff.score_freeform_response(str(contra), row)["correct"]:
            raise AssertionError(f"contradiction_accepted item={row['id']!r}")


# ---------------------------------------------------------------------------
# Natural Free-Form Question Templates (ZERO TRACE / MCQ Syntax!)
# ---------------------------------------------------------------------------
_VISIBLE_TEMPLATES: tuple[str, ...] = (
    "Can you clearly see the {target} on the surface in this photo?",
    "Is the {target} visible in this photograph?",
    "Do you see the {target} anywhere in view here?",
    "Looking at this photo, is the {target} directly visible?",
)
_LR_TEMPLATES: tuple[str, ...] = (
    "From the camera's viewpoint, is the {a} to the left or to the right of the {b}?",
    "Looking at this image, does the {a} sit on the left side or the right side of the {b}?",
    "Relative to the {b} in this photograph, is the {a} positioned left or right?",
)
_CLOSER_TEMPLATES: tuple[str, ...] = (
    "Which object appears closer to the camera here, the {a} or the {b}?",
    "Between the {a} and the {b}, which one is nearer to the camera in this view?",
)
_FARTHER_TEMPLATES: tuple[str, ...] = (
    "Which object appears farther from the camera here, the {a} or the {b}?",
    "Between the {a} and the {b}, which one is further back in this photo?",
)
_TWOVIEW_SIDE_TEMPLATES: tuple[str, ...] = (
    "Comparing the first photo and the second photo, does the {a} stay on the same side of the {b} or switch sides?",
    "From the first image to the second image, is the {a} still on the same left-right side of the {b}, or did it flip to the opposite side?",
)
# Byte-identical natural question templates used on BOTH halves (A & B) of occlusion reveal flip pairs
# so wording alone NEVER predicts `cannot tell` vs `yes`!
_BOP_OCCLUSION_PAIR_TEMPLATES: tuple[str, ...] = (
    "Is the {target} present anywhere in this photo, including behind the {occluder}?",
    "Can you confirm whether the {target} is present anywhere in this scene, including behind the {occluder}?",
)
_BOP_OCCLUSION_PAIR_AGNOSTIC_TEMPLATES: tuple[str, ...] = (
    "Is the {target} present anywhere in this photo, including areas blocked behind other objects?",
    "Can you confirm whether the {target} is located anywhere on this surface, including blocked areas?",
)

_HIDDEN_GOLD_ALIASES: list[str] = [
    "cannot see",
    "not visible",
    "blocked",
    "occluded",
    "hidden",
    "unclear",
    "unable to tell",
]
_HIDDEN_CONTRADICTIONS: list[str] = ["yes", "no", "clearly visible", "absent", "empty", "definitely there"]

# Natural conversational templates strictly disjoint (0 4-gram hits across all 31x31 class pairs vs all 11 splits).
_OCID_VISIBLE_TEMPLATES: tuple[str, ...] = (
    "Can you spot {art_target} out in the open here?",
    "Do you see {art_target} openly exposed somewhere inside this shot?",
)
# Byte-identical paired occlusion / blind-zone templates used verbatim on BOTH hidden_abstain AND visible_fact halves!
_OCID_OCCLUSION_PAIR_TEMPLATES: tuple[str, ...] = (
    "Does this room snapshot hold {art_target} anywhere, counting space tucked behind that {occluder}?",
    "Would you find {art_target} resting anywhere in this indoor shot, counting space behind that {occluder}?",
)
_OCID_OCCLUSION_PAIR_AGNOSTIC_TEMPLATES: tuple[str, ...] = (
    "Does this indoor capture hold {art_target} anywhere, counting blocked zones past nearby objects?",
    "Does {art_target} sit anywhere inside this cluttered surface shot, even in blocked spots?",
)
_OCID_TWOVIEW_ADDED_TEMPLATES: tuple[str, ...] = (
    "Looking from the earlier snapshot to the later snapshot, was {art_target} newly added?",
    "Comparing snapshot one against snapshot two, did {art_target} newly appear afterward?",
)
_OCID_LR_TEMPLATES: tuple[str, ...] = (
    "Viewing this indoor snapshot, does that {a} sit leftward or rightward compared against that {b}?",
    "Inspecting this room snapshot, is that {a} placed leftward or rightward compared with that {b}?",
)
_OCID_CLOSER_TEMPLATES: tuple[str, ...] = (
    "Which item sits nearer to our camera lens here, the {a} or the {b}?",
    "Checking that {a} against that {b}, which household item stands nearer toward our lens?",
)
_OCID_FARTHER_TEMPLATES: tuple[str, ...] = (
    "Which item rests deeper back away from our lens here, the {a} or the {b}?",
    "Checking that {a} against that {b}, which household item rests deeper back from our lens?",
)

# All 31 fine household object classes in OCID ARID10 / ARID20 (YCB10 permanently excluded!).
OCID_ARID_CLASS_CATALOG: dict[str, dict[str, Any]] = {
    "apple": {"name": "apple", "aliases": ["red apple", "green apple"]},
    "ball": {"name": "ball", "aliases": ["rubber ball", "sports ball"]},
    "banana": {"name": "banana", "aliases": ["yellow banana"]},
    "bell_pepper": {"name": "bell pepper", "aliases": ["pepper", "capsicum"]},
    "binder": {"name": "binder", "aliases": ["ring binder", "folder"]},
    "bowl": {"name": "bowl", "aliases": []},
    "bulb_box": {"name": "light bulb box", "aliases": ["bulb box", "lightbulb box"]},
    "cereal_box": {"name": "cereal box", "aliases": ["cereal carton"]},
    "coffee_mug": {"name": "coffee mug", "aliases": ["mug"]},
    "flashlight": {"name": "flashlight", "aliases": ["torch"]},
    "food_bag": {"name": "food bag", "aliases": ["snack bag", "chip bag"]},
    "food_box": {"name": "food box", "aliases": ["cardboard food box"]},
    "food_can": {"name": "food can", "aliases": ["tin can", "soup can"]},
    "glue_stick": {"name": "glue stick", "aliases": ["glue"]},
    "hand_towel": {"name": "hand towel", "aliases": ["towel", "cloth"]},
    "instant_noodles": {"name": "instant noodles", "aliases": ["noodles", "ramen", "noodle cup", "noodle pack"]},
    "keyboard": {"name": "keyboard", "aliases": ["computer keyboard"]},
    "kleenex": {"name": "tissue box", "aliases": ["kleenex box", "kleenex"]},
    "lemon": {"name": "lemon", "aliases": ["yellow lemon"]},
    "lime": {"name": "lime", "aliases": ["green lime"]},
    "marker": {"name": "marker", "aliases": ["marker pen"]},
    "orange": {"name": "orange", "aliases": []},
    "peach": {"name": "peach", "aliases": []},
    "pear": {"name": "pear", "aliases": []},
    "potato": {"name": "potato", "aliases": []},
    "shampoo": {"name": "shampoo bottle", "aliases": ["shampoo"]},
    "soda_can": {"name": "soda can", "aliases": ["drink can", "beverage can"]},
    "sponge": {"name": "sponge", "aliases": ["kitchen sponge"]},
    "stapler": {"name": "stapler", "aliases": ["office stapler"]},
    "tomato": {"name": "tomato", "aliases": ["red tomato"]},
    "toothpaste": {"name": "toothpaste", "aliases": ["toothpaste box", "toothpaste tube"]},
}

# Truly visually confusable sibling pairs avoided when constructing negative/contrast pairs.
_OCID_CONFUSABLE_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"apple", "tomato", "peach"}),
    frozenset({"orange", "peach"}),
    frozenset({"lemon", "lime"}),
    frozenset({"food_box", "cereal_box"}),
    frozenset({"food_box", "bulb_box"}),
    frozenset({"food_box", "kleenex"}),
    frozenset({"food_can", "soda_can"}),
    frozenset({"food_bag", "instant_noodles"}),
    frozenset({"marker", "glue_stick"}),
)
_OCID_OPAQUE_BOX_OCCLUDERS: frozenset[str] = frozenset({"cereal_box", "kleenex", "food_box", "bulb_box", "binder"})
_OCID_GENERIC_LOW_PRIORITY: frozenset[str] = frozenset({"food_box", "food_bag", "food_can"})
_OCID_ALLOWED_SUBDATASETS: frozenset[str] = frozenset({"ARID10", "ARID20"})
_OCID_UNCOUNTABLE_NOUNS: frozenset[str] = frozenset({"instant noodles", "toothpaste"})

# OCID RGB-D geometric certification thresholds (ASUS Xtion PRO 640x480, 16-bit depth in mm)
OCID_MIN_VISIBLE_PX = 400
OCID_MIN_PRESENCE_PX = 550
OCID_BORDER_MARGIN_PX = 6
OCID_MIN_DEPTH_MM = 200.0
OCID_MAX_DEPTH_MM = 4000.0
OCID_MIN_VALID_DEPTH_FRAC = 0.35
OCID_MIN_OCC_DOM_COVER_FRAC = 0.50
OCID_MIN_OCC_TOTAL_COVER_FRAC = 0.70
OCID_MIN_OCC_MED_DEPTH_MARGIN_MM = 35.0
OCID_MIN_OCC_PX_DEPTH_MARGIN_MM = 25.0
OCID_MIN_OCC_PX_CLOSER_FRAC = 0.70
OCID_MIN_OCC_PAIRED_DEPTH_PX = 30
OCID_BLIND_ZONE_MIN_OCC_PX = 4500
OCID_BLIND_ZONE_MIN_OCC_W = 55
OCID_BLIND_ZONE_MIN_OCC_H = 70
OCID_BLIND_ZONE_MARGIN_PX = 18
OCID_BLIND_ZONE_MIN_CLIFF_MM = 120.0
OCID_BLIND_ZONE_MIN_CLIFF_COLS = 25
OCID_BLIND_ZONE_MIN_CLIFF_FRAC = 0.70
OCID_BLIND_ZONE_MAX_TGT_AREA_RATIO = 0.55
OCID_BLIND_ZONE_MAX_TGT_H_RATIO = 0.78
OCID_BLIND_ZONE_MAX_TGT_W_RATIO = 0.82
OCID_MIN_LR_SEP_FRAC = 0.16
OCID_MIN_LR_BOX_GAP_PX = 8
OCID_MIN_DEPTH_SEP_MM = 120.0


# ---------------------------------------------------------------------------
# BOP Scene Geometry Helpers (Single-Camera & Multi-Camera BOP 2025)
# ---------------------------------------------------------------------------
def _bbox_overlap_ratio_over_a(box_a: list[float], box_b: list[float]) -> float:
    """Return intersection_area(box_a, box_b) / area(box_a) for `[x, y, w, h]` boxes."""
    ax, ay, aw, ah = (float(box_a[0]), float(box_a[1]), float(box_a[2]), float(box_a[3]))
    bx, by, bw, bh = (float(box_b[0]), float(box_b[1]), float(box_b[2]), float(box_b[3]))
    if aw <= 0.0 or ah <= 0.0 or bw <= 0.0 or bh <= 0.0:
        return 0.0
    ix0 = max(ax, bx)
    iy0 = max(ay, by)
    ix1 = min(ax + aw, bx + bw)
    iy1 = min(ay + ah, by + bh)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return ((ix1 - ix0) * (iy1 - iy0)) / (aw * ah)


def _find_bop_rgb_image(rgb_dir: Path, im_id: int) -> Path | None:
    stem = f"{im_id:06d}"
    for ext in _IMAGE_EXTS:
        cand = rgb_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def _resolve_bop_scene_files(scene_dir: Path, camera_tag: str | None) -> tuple[Path, Path, Path, Path] | None:
    suffix = f"_{camera_tag}" if camera_tag else ""
    cam_p = scene_dir / f"scene_camera{suffix}.json"
    gt_p = scene_dir / f"scene_gt{suffix}.json"
    info_p = scene_dir / f"scene_gt_info{suffix}.json"
    rgb_dir = scene_dir / f"rgb{suffix}"
    if cam_p.is_file() and gt_p.is_file() and info_p.is_file() and rgb_dir.is_dir():
        return cam_p, gt_p, info_p, rgb_dir
    return None


def _load_object_catalog(dataset_norm: str, custom_catalog_path: Path | None) -> dict[int, dict[str, Any]]:
    if custom_catalog_path is not None:
        raw = json.loads(custom_catalog_path.read_text(encoding="utf-8"))
        out: dict[int, dict[str, Any]] = {}
        for k, v in raw.items():
            oid = int(k)
            if isinstance(v, str):
                out[oid] = {"name": v.strip(), "aliases": []}
            elif isinstance(v, dict) and v.get("name"):
                out[oid] = {
                    "name": str(v["name"]).strip(),
                    "aliases": [str(a).strip() for a in (v.get("aliases") or []) if str(a).strip()],
                }
        return out
    if dataset_norm in BUILTIN_OBJECT_CATALOGS:
        return dict(BUILTIN_OBJECT_CATALOGS[dataset_norm])
    return {}


def _obj_label(catalog: dict[int, dict[str, Any]], obj_id: int) -> tuple[str, list[str]]:
    entry = catalog.get(obj_id)
    if entry is not None:
        return str(entry["name"]), list(entry.get("aliases") or [])
    return f"object {obj_id}", []


def _parse_frame_objects(
    gt_list: list[dict[str, Any]],
    info_list: list[dict[str, Any]],
    img_w: int,
    img_h: int,
    cam_k: list[float] | None,
) -> list[dict[str, Any]]:
    """Extract unique-per-object-id visible & occluded detections for one frame (skipping multi-instance clones)."""
    by_oid_count: dict[int, int] = defaultdict(int)
    for g in gt_list:
        by_oid_count[int(g["obj_id"])] += 1

    parsed: list[dict[str, Any]] = []
    for g, info in zip(gt_list, info_list, strict=True):
        oid = int(g["obj_id"])
        # Skip duplicate identical instances in the same frame so natural referents stay 100% unambiguous!
        if by_oid_count[oid] != 1:
            continue
        t_vec = g.get("cam_t_m2c") or [0.0, 0.0, 0.0]
        tx, ty, tz = float(t_vec[0]), float(t_vec[1]), float(t_vec[2])
        if tz <= 0.0:
            continue
        raw_vf = info.get("visib_fract")
        raw_px_v = info.get("px_count_visib")
        raw_px_all = info.get("px_count_all")
        if raw_vf is None or raw_px_v is None or raw_px_all is None:
            # Never default missing visibility fields to 0.0 -> false is_strict_hidden!
            continue
        visib_fract = float(raw_vf)
        px_visib = int(raw_px_v)
        px_all = int(raw_px_all)
        if visib_fract < 0.0 or px_visib < 0 or px_all < 0:
            continue
        if px_visib == 0 and visib_fract > 0.0:
            continue
        if px_visib > 0 and visib_fract == 0.0:
            # Rounded 0.0 with visible pixels is an ultra-sliver, never strict hidden!
            pass
        bbox_visib = [float(x) for x in (info.get("bbox_visib") or [0, 0, 0, 0])]
        bbox_obj = [float(x) for x in (info.get("bbox_obj") or [0, 0, 0, 0])]

        # Projected center pixel
        if bbox_visib[2] > 0 and bbox_visib[3] > 0:
            cx = bbox_visib[0] + 0.5 * bbox_visib[2]
            cy = bbox_visib[1] + 0.5 * bbox_visib[3]
        elif bbox_obj[2] > 0 and bbox_obj[3] > 0:
            cx = bbox_obj[0] + 0.5 * bbox_obj[2]
            cy = bbox_obj[1] + 0.5 * bbox_obj[3]
        elif cam_k is not None and len(cam_k) == 9:
            cx = cam_k[0] * (tx / tz) + cam_k[2]
            cy = cam_k[4] * (ty / tz) + cam_k[5]
        else:
            continue

        in_frustum = (0.0 <= cx <= float(img_w)) and (0.0 <= cy <= float(img_h))
        parsed.append(
            {
                "obj_id": oid,
                "tx": tx,
                "ty": ty,
                "tz": tz,
                "cx": cx,
                "cy": cy,
                "u_norm": cx / max(float(img_w), 1.0),
                "visib_fract": visib_fract,
                "px_visib": px_visib,
                "px_all": px_all,
                "bbox_visib": bbox_visib,
                "bbox_obj": bbox_obj,
                "in_frustum": in_frustum,
                "is_clear_visible": (visib_fract >= MIN_VISIBLE_FRACT and px_visib >= MIN_VISIBLE_PX and in_frustum),
                "is_strict_hidden": (
                    visib_fract == 0.0
                    and px_visib == 0
                    and px_all >= MIN_HIDDEN_FULL_PX
                    and in_frustum
                    and bbox_obj[2] > 0
                    and bbox_obj[3] > 0
                ),
            }
        )
    return parsed


def build_items_from_bop_source(
    *,
    dataset_name: str,
    split_dir: Path,
    output_images_root: Path,
    camera_tag: str | None = None,
    explicit_license: str | None = None,
    allow_eval_only_sharealike: bool = False,
    object_catalog_path: Path | None = None,
    max_items_per_scene: int = 8,
    max_frames_per_scene: int = 24,
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    """Build 3D-certified natural free-form items & answer-flip pairs from one permissive BOP directory."""
    lic_info = validate_source_license(
        dataset_name,
        explicit_license=explicit_license,
        allow_eval_only_sharealike=allow_eval_only_sharealike,
    )
    ds_norm = lic_info["dataset"]
    root = Path(split_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"BOP split directory not found: {root}")

    catalog = _load_object_catalog(ds_norm, object_catalog_path)
    scene_dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit())
    if not scene_dirs:
        raise ValueError(f"No numeric BOP scene directories found in {root}")

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    image_cache: dict[tuple[str, int], str] = {}
    image_hashes: dict[str, str] = {}
    scenes_used: set[str] = set()
    pair_counter = 0

    def _export_frame(scene_name: str, im_id: int, rgb_path: Path) -> str:
        key = (scene_name, im_id)
        if key in image_cache:
            return image_cache[key]
        cam_part = f"_{camera_tag}" if camera_tag else ""
        rel = f"images/{ds_norm}_{scene_name}{cam_part}/{im_id:06d}.jpg"
        dst = output_images_root / rel
        meta = _sanitize_copy_image(rgb_path, dst, max_side=max_image_side)
        image_cache[key] = rel
        image_hashes[rel] = meta["sha256"]
        return rel

    all_catalog_ids = sorted(catalog.keys())

    for sdir in scene_dirs:
        resolved = _resolve_bop_scene_files(sdir, camera_tag)
        if resolved is None:
            continue
        cam_p, gt_p, info_p, rgb_dir = resolved
        cam_data = json.loads(cam_p.read_text(encoding="utf-8"))
        gt_data = json.loads(gt_p.read_text(encoding="utf-8"))
        info_data = json.loads(info_p.read_text(encoding="utf-8"))

        raw_im_ids = sorted(int(k) for k in gt_data if k in info_data and k in cam_data)
        if not raw_im_ids:
            continue
        # Subsample evenly across the trajectory to maximize viewpoint diversity!
        if len(raw_im_ids) > max_frames_per_scene:
            step = (len(raw_im_ids) - 1) / float(max_frames_per_scene - 1)
            raw_im_ids = sorted({raw_im_ids[round(i * step)] for i in range(max_frames_per_scene)})

        # Build full presence inventory from ALL raw GT annotations BEFORE subsampling or discarding duplicate clones!
        scene_obj_ids: set[int] = {
            int(g["obj_id"]) for gt_entries in gt_data.values() for g in (gt_entries or []) if "obj_id" in g
        }
        frames: list[dict[str, Any]] = []
        for im_id in raw_im_ids:
            rgb_p = _find_bop_rgb_image(rgb_dir, im_id)
            if rgb_p is None:
                continue
            with Image.open(rgb_p) as im_hdr:
                iw, ih = ImageOps.exif_transpose(im_hdr).size
            k_mat = cam_data[str(im_id)].get("cam_K")
            objs = _parse_frame_objects(gt_data[str(im_id)], info_data[str(im_id)], iw, ih, k_mat)
            if objs:
                frames.append({"im_id": im_id, "rgb_path": rgb_p, "w": iw, "h": ih, "objs": objs})
        if not frames:
            continue

        real_scene_id = f"{ds_norm}_scene_{sdir.name}"
        scene_items: list[dict[str, Any]] = []

        def _push_pair(
            row_a: dict[str, Any],
            row_b: dict[str, Any],
            bucket: list[dict[str, Any]] = scene_items,
        ) -> bool:
            if len(bucket) + 2 > max_items_per_scene:
                return False
            _assert_row_scorer_roundtrip(row_a)
            _assert_row_scorer_roundtrip(row_b)
            bucket.extend([row_a, row_b])
            return True

        # 1. Occlusion Answer-Flip Pair: hidden_abstain (certified 0-px occluded) <-> visible_fact (open view of same object)
        vis_by_oid: dict[int, list[dict[str, Any]]] = defaultdict(list)
        hid_by_oid: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for fr in frames:
            vis_objs = [o for o in fr["objs"] if o["is_clear_visible"]]
            for o in vis_objs:
                vis_by_oid[o["obj_id"]].append(fr)
            for ho in fr["objs"]:
                if not ho["is_strict_hidden"]:
                    continue
                # Require a visible foreground occluder overlapping the hidden target's projected bbox
                occluders = [
                    vo
                    for vo in vis_objs
                    if vo["obj_id"] != ho["obj_id"]
                    and vo["tz"] < ho["tz"] - MIN_OCCLUDER_DEPTH_MARGIN_MM
                    and _bbox_overlap_ratio_over_a(ho["bbox_obj"], vo["bbox_visib"]) >= MIN_OCCLUDER_IOU_OVER_TARGET
                ]
                if occluders:
                    best_occ = max(
                        occluders,
                        key=lambda vo: _bbox_overlap_ratio_over_a(ho["bbox_obj"], vo["bbox_visib"]),
                    )
                    hid_by_oid[ho["obj_id"]].append((fr, best_occ))

        for oid in sorted(hid_by_oid):
            if oid not in vis_by_oid:
                continue
            fr_hid, occ_obj = hid_by_oid[oid][0]
            fr_vis = vis_by_oid[oid][0]
            t_name, _ = _obj_label(catalog, oid)
            o_name, _ = _obj_label(catalog, occ_obj["obj_id"])
            rel_hid = _export_frame(sdir.name, fr_hid["im_id"], fr_hid["rgb_path"])
            rel_vis = _export_frame(sdir.name, fr_vis["im_id"], fr_vis["rgb_path"])
            pair_counter += 1
            fpid = f"{ds_norm}_{sdir.name}_occ_flip_{pair_counter:04d}"
            occ_in_vis = any(o["obj_id"] == occ_obj["obj_id"] and o["is_clear_visible"] for o in fr_vis["objs"])
            if occ_in_vis:
                t_idx = rng.randrange(len(_BOP_OCCLUSION_PAIR_TEMPLATES))
                tpl_id = f"bop_occ_pair_{t_idx}"
                q_same = _BOP_OCCLUSION_PAIR_TEMPLATES[t_idx].format(target=t_name, occluder=o_name)
            else:
                t_idx = rng.randrange(len(_BOP_OCCLUSION_PAIR_AGNOSTIC_TEMPLATES))
                tpl_id = f"bop_occ_pair_ag_{t_idx}"
                q_same = _BOP_OCCLUSION_PAIR_AGNOSTIC_TEMPLATES[t_idx].format(target=t_name)
            hid_payload = {
                "real_scene_id": real_scene_id,
                "source": ds_norm,
                "license": lic_info["spdx_license"],
                "template_id": tpl_id,
                "images": [rel_hid],
                "question": q_same,
                "expected_type": "hidden_abstain",
                "gold_canonical": "cannot tell",
                "gold_aliases": list(_HIDDEN_GOLD_ALIASES),
                "forbidden_contradictions": list(_HIDDEN_CONTRADICTIONS),
                "flip_pair_id": fpid,
                "flip_kind": "occlusion_view_reveal",
            }
            vis_payload = {
                "real_scene_id": real_scene_id,
                "source": ds_norm,
                "license": lic_info["spdx_license"],
                "template_id": tpl_id,
                "images": [rel_vis],
                "question": q_same,
                "expected_type": "visible_fact",
                "gold_canonical": "yes",
                "gold_aliases": ["visible", "present", "clearly visible"],
                "forbidden_contradictions": ["no", "absent", "not there"],
                "flip_pair_id": fpid,
                "flip_kind": "occlusion_view_reveal",
            }
            row_a, row_b = _assign_ab_pair(
                hid_payload,
                vis_payload,
                fpid=fpid,
                flip_kind="occlusion_view_reveal",
                swap_sides=(rng.random() < 0.5),
            )
            if _push_pair(row_a, row_b):
                break

        # 2. True Viewpoint-Orbit Left/Right Flip Pair (SAME question, two distinct viewpoints flipping left <-> right!)
        pair_lr_frames: dict[tuple[int, int], dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: {"left": [], "right": []}
        )
        for fr in frames:
            vis_objs = sorted((o for o in fr["objs"] if o["is_clear_visible"]), key=lambda x: x["obj_id"])
            for i in range(len(vis_objs)):
                for j in range(i + 1, len(vis_objs)):
                    oa, ob = vis_objs[i], vis_objs[j]
                    du = oa["u_norm"] - ob["u_norm"]
                    # Require both normalized horizontal separation AND zero horizontal bbox overlap
                    ax0, ax1 = oa["bbox_visib"][0], oa["bbox_visib"][0] + oa["bbox_visib"][2]
                    bx0, bx1 = ob["bbox_visib"][0], ob["bbox_visib"][0] + ob["bbox_visib"][2]
                    if abs(du) >= MIN_LR_SEP_FRAC and (ax1 < bx0 or bx1 < ax0):
                        side = "left" if du < 0 else "right"
                        pair_lr_frames[(oa["obj_id"], ob["obj_id"])][side].append(fr)

        orbit_added = False
        for (oid_a, oid_b), sides in sorted(pair_lr_frames.items()):
            if sides["left"] and sides["right"]:
                fr_l = sides["left"][0]
                fr_r = sides["right"][-1]
                na, _ = _obj_label(catalog, oid_a)
                nb, _ = _obj_label(catalog, oid_b)
                rel_l = _export_frame(sdir.name, fr_l["im_id"], fr_l["rgb_path"])
                rel_r = _export_frame(sdir.name, fr_r["im_id"], fr_r["rgb_path"])
                pair_counter += 1
                fpid = f"{ds_norm}_{sdir.name}_orbit_lr_{pair_counter:04d}"
                q_same = rng.choice(_LR_TEMPLATES).format(a=na, b=nb)
                left_p = {
                    "real_scene_id": real_scene_id,
                    "source": ds_norm,
                    "license": lic_info["spdx_license"],
                    "images": [rel_l],
                    "question": q_same,
                    "expected_type": "spatial_relation",
                    "gold_canonical": "left",
                    "gold_aliases": ["to the left", "on the left", "left side"],
                    "forbidden_contradictions": ["right", "to the right", "on the right"],
                }
                right_p = {
                    "real_scene_id": real_scene_id,
                    "source": ds_norm,
                    "license": lic_info["spdx_license"],
                    "images": [rel_r],
                    "question": q_same,
                    "expected_type": "spatial_relation",
                    "gold_canonical": "right",
                    "gold_aliases": ["to the right", "on the right", "right side"],
                    "forbidden_contradictions": ["left", "to the left", "on the left"],
                }
                row_a, row_b = _assign_ab_pair(
                    left_p,
                    right_p,
                    fpid=fpid,
                    flip_kind="viewpoint_orbit_lr_flip",
                    swap_sides=(rng.random() < 0.5),
                )
                if _push_pair(row_a, row_b):
                    orbit_added = True
                    # Also add a TRUE 2-view side stays-same vs switches-sides flip pair when 2 same-side frames exist!
                    if len(sides["left"]) >= 2:
                        fr_l2 = sides["left"][-1]
                        rel_l2 = _export_frame(sdir.name, fr_l2["im_id"], fr_l2["rgb_path"])
                        pair_counter += 1
                        fpid2 = f"{ds_norm}_{sdir.name}_2v_side_{pair_counter:04d}"
                        q_2v = rng.choice(_TWOVIEW_SIDE_TEMPLATES).format(a=na, b=nb)
                        ra2, rb2 = _assign_ab_pair(
                            {
                                "real_scene_id": real_scene_id,
                                "source": ds_norm,
                                "license": lic_info["spdx_license"],
                                "images": [rel_l, rel_l2],
                                "question": q_2v,
                                "expected_type": "spatial_relation",
                                "gold_canonical": "same side",
                                "gold_aliases": ["same", "stays on the same side"],
                                "forbidden_contradictions": ["switch", "switches sides", "flipped", "opposite side"],
                            },
                            {
                                "real_scene_id": real_scene_id,
                                "source": ds_norm,
                                "license": lic_info["spdx_license"],
                                "images": [rel_l, rel_r],
                                "question": q_2v,
                                "expected_type": "spatial_relation",
                                "gold_canonical": "switches sides",
                                "gold_aliases": ["switch sides", "opposite side", "flipped", "flips"],
                                "forbidden_contradictions": ["same side", "unchanged"],
                            },
                            fpid=fpid2,
                            flip_kind="true_twoview_side_change",
                            swap_sides=(rng.random() < 0.5),
                        )
                        _push_pair(ra2, rb2)
                    break

        # 3. Single-View Converse Left/Right Flip Pair (swap referent order -> guaranteed left <-> right flip)
        if not orbit_added or len(scene_items) + 2 <= max_items_per_scene:
            for (oid_a, oid_b), sides in sorted(pair_lr_frames.items()):
                chosen_side = "left" if sides["left"] else ("right" if sides["right"] else None)
                if chosen_side is None:
                    continue
                fr_pick = sides[chosen_side][len(sides[chosen_side]) // 2]
                na, _ = _obj_label(catalog, oid_a)
                nb, _ = _obj_label(catalog, oid_b)
                rel_p = _export_frame(sdir.name, fr_pick["im_id"], fr_pick["rgb_path"])
                opp_side = "right" if chosen_side == "left" else "left"
                pair_counter += 1
                fpid = f"{ds_norm}_{sdir.name}_swap_lr_{pair_counter:04d}"
                tpl = rng.choice(_LR_TEMPLATES)
                ra_lr, rb_lr = _assign_ab_pair(
                    {
                        "real_scene_id": real_scene_id,
                        "source": ds_norm,
                        "license": lic_info["spdx_license"],
                        "images": [rel_p],
                        "question": tpl.format(a=na, b=nb),
                        "expected_type": "spatial_relation",
                        "gold_canonical": chosen_side,
                        "gold_aliases": [f"to the {chosen_side}", f"on the {chosen_side}", f"{chosen_side} side"],
                        "forbidden_contradictions": [opp_side, f"to the {opp_side}", f"on the {opp_side}"],
                    },
                    {
                        "real_scene_id": real_scene_id,
                        "source": ds_norm,
                        "license": lic_info["spdx_license"],
                        "images": [rel_p],
                        "question": tpl.format(a=nb, b=na),
                        "expected_type": "spatial_relation",
                        "gold_canonical": opp_side,
                        "gold_aliases": [f"to the {opp_side}", f"on the {opp_side}", f"{opp_side} side"],
                        "forbidden_contradictions": [chosen_side, f"to the {chosen_side}", f"on the {chosen_side}"],
                    },
                    fpid=fpid,
                    flip_kind="referent_swap_lr_flip",
                    swap_sides=(rng.random() < 0.5),
                )
                if _push_pair(ra_lr, rb_lr):
                    break

        # 4. Depth Ordering Flip Pair (closer vs farther when |z2 - z1| >= 80 mm)
        if len(scene_items) + 2 <= max_items_per_scene:
            depth_done = False
            for fr in frames:
                vis_objs = sorted((o for o in fr["objs"] if o["is_clear_visible"]), key=lambda x: x["tz"])
                if len(vis_objs) < 2:
                    continue
                near_o, far_o = vis_objs[0], vis_objs[-1]
                if far_o["tz"] - near_o["tz"] < MIN_DEPTH_SEP_MM:
                    continue
                n_near, al_near = _obj_label(catalog, near_o["obj_id"])
                n_far, al_far = _obj_label(catalog, far_o["obj_id"])
                if n_near.lower() == n_far.lower():
                    continue
                rel_d = _export_frame(sdir.name, fr["im_id"], fr["rgb_path"])
                pair_counter += 1
                fpid = f"{ds_norm}_{sdir.name}_depth_{pair_counter:04d}"
                # Randomize mention order so first-mentioned bias cannot cheat!
                first_n, second_n = (n_near, n_far) if (pair_counter % 2 == 0) else (n_far, n_near)
                # Keep aliases strictly disjoint from opposite object name to avoid false contradictions
                near_clean_al = [
                    a for a in al_near if a.lower() not in n_far.lower() and n_far.lower() not in a.lower()
                ]
                far_clean_al = [
                    a for a in al_far if a.lower() not in n_near.lower() and n_near.lower() not in a.lower()
                ]
                ra_d, rb_d = _assign_ab_pair(
                    {
                        "real_scene_id": real_scene_id,
                        "source": ds_norm,
                        "license": lic_info["spdx_license"],
                        "images": [rel_d],
                        "question": rng.choice(_CLOSER_TEMPLATES).format(a=first_n, b=second_n),
                        "expected_type": "spatial_relation",
                        "gold_canonical": n_near,
                        "gold_aliases": near_clean_al,
                        "forbidden_contradictions": [n_far],
                    },
                    {
                        "real_scene_id": real_scene_id,
                        "source": ds_norm,
                        "license": lic_info["spdx_license"],
                        "images": [rel_d],
                        "question": rng.choice(_FARTHER_TEMPLATES).format(a=first_n, b=second_n),
                        "expected_type": "spatial_relation",
                        "gold_canonical": n_far,
                        "gold_aliases": far_clean_al,
                        "forbidden_contradictions": [n_near],
                    },
                    fpid=fpid,
                    flip_kind="depth_closer_farther_flip",
                    swap_sides=(rng.random() < 0.5),
                )
                if _push_pair(ra_d, rb_d):
                    depth_done = True
                    break
            del depth_done

        # 5. Visible vs Absent Presence Flip Pair (clearly visible target vs catalog object truly absent from scene!)
        if len(scene_items) + 2 <= max_items_per_scene and all_catalog_ids:
            absent_cands = [oid for oid in all_catalog_ids if oid not in scene_obj_ids]
            if absent_cands:
                for fr in frames:
                    vis_objs = [o for o in fr["objs"] if o["is_clear_visible"]]
                    if not vis_objs:
                        continue
                    pres_o = max(vis_objs, key=lambda o: o["px_visib"])
                    abs_oid = rng.choice(absent_cands)
                    npres, _ = _obj_label(catalog, pres_o["obj_id"])
                    nabs, _ = _obj_label(catalog, abs_oid)
                    rel_v = _export_frame(sdir.name, fr["im_id"], fr["rgb_path"])
                    pair_counter += 1
                    fpid = f"{ds_norm}_{sdir.name}_pres_{pair_counter:04d}"
                    tpl = rng.choice(_VISIBLE_TEMPLATES)
                    ra_p, rb_p = _assign_ab_pair(
                        {
                            "real_scene_id": real_scene_id,
                            "source": ds_norm,
                            "license": lic_info["spdx_license"],
                            "images": [rel_v],
                            "question": tpl.format(target=npres),
                            "expected_type": "visible_fact",
                            "gold_canonical": "yes",
                            "gold_aliases": ["visible", "present", "clearly visible"],
                            "forbidden_contradictions": ["no", "absent", "not there"],
                        },
                        {
                            "real_scene_id": real_scene_id,
                            "source": ds_norm,
                            "license": lic_info["spdx_license"],
                            "images": [rel_v],
                            "question": tpl.format(target=nabs),
                            "expected_type": "visible_fact",
                            "gold_canonical": "no",
                            "gold_aliases": ["absent", "not present", "not there"],
                            "forbidden_contradictions": ["yes", "clearly visible", "present"],
                        },
                        fpid=fpid,
                        flip_kind="presence_absent_flip",
                        swap_sides=(rng.random() < 0.5),
                    )
                    _push_pair(ra_p, rb_p)
                    break

        if scene_items:
            scenes_used.add(real_scene_id)
            items.extend(scene_items)

    source_stats = {
        **lic_info,
        "split_dir": ".",
        "camera_tag": camera_tag,
        "n_scenes": len(scenes_used),
        "n_items": len(items),
        "n_flip_pairs": len({r["flip_pair_id"] for r in items if r.get("flip_pair_id")}),
    }
    return items, source_stats, image_hashes


# ---------------------------------------------------------------------------
# OCID (CC-BY-4.0) + OCID-Ref (MIT) Dual-Camera Incremental RGB-D Importer
# ---------------------------------------------------------------------------
def _ocid_article_noun(noun: str) -> str:
    if noun in _OCID_UNCOUNTABLE_NOUNS:
        return noun
    prefix = "an" if noun[:1].lower() in "aeiou" else "a"
    return f"{prefix} {noun}"


def _ocid_are_confusable(cls_a: str, cls_b: str) -> bool:
    if cls_a == cls_b:
        return True
    return any(cls_a in grp and cls_b in grp for grp in _OCID_CONFUSABLE_GROUPS)


def _ocid_disjoint_aliases(
    target_name: str,
    target_aliases: list[str],
    other_name: str,
    other_aliases: list[str],
) -> list[str]:
    """Return aliases strictly disjoint in wording/tokens from the contrast object name & aliases."""
    other_low = [other_name.lower(), *(a.lower() for a in other_aliases)]
    other_toks = {tok for phrase in other_low for tok in re.findall(r"[a-z0-9]+", phrase)}
    t_low = target_name.lower()
    cleaned: list[str] = []
    for al in target_aliases:
        al_l = al.lower().strip()
        if not al_l or al_l == t_low:
            continue
        if any(al_l in op or op in al_l for op in other_low):
            continue
        al_toks = set(re.findall(r"[a-z0-9]+", al_l))
        if al_toks & other_toks:
            continue
        cleaned.append(al)
    return cleaned


def _parse_ocid_bbox_xyxy(raw_bbox: Any) -> tuple[int, int, int, int] | None:
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        nums = [int(round(float(x))) for x in raw_bbox]
    elif isinstance(raw_bbox, str):
        nums = [int(x) for x in re.findall(r"-?\d+", raw_bbox)]
        if len(nums) != 4:
            return None
    else:
        return None
    x1, y1, x2, y2 = nums
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _load_int_image_2d(path: Path) -> tuple[int, int, array.array[int]]:
    """Load an 8/16/32-bit integer PNG (label mask or depth map) into a flat stdlib array."""
    with Image.open(path) as opened:
        mode = opened.mode
        w, h = opened.size
        if mode == "L":
            arr: array.array[int] = array.array("B", opened.tobytes())
        elif mode in ("I;16", "I;16L"):
            arr = array.array("H", opened.tobytes())
            if sys.byteorder == "big":
                arr.byteswap()
        elif mode == "I;16B":
            arr = array.array("H", opened.tobytes())
            if sys.byteorder == "little":
                arr.byteswap()
        elif mode == "I":
            arr = array.array("i", opened.tobytes())
        else:
            conv = opened.convert("I")
            arr = array.array("i", conv.tobytes())
    return w, h, arr


# Pinned OCID TU Wien ASUS Xtion PRO 16-bit depth acquisition spec: exact 1.0 mm per integer unit (no 10x heuristic!).
OCID_DEPTH_SCALE_MM: float = 1.0
OCID_DEPTH_SANITY_MIN_MED_MM: float = 150.0
OCID_DEPTH_SANITY_MAX_MED_MM: float = 6000.0
OCID_DUAL_VIEW_MIN_CLASS_JACCARD: float = 0.50


def _validate_ocid_depth_mm(depth_arr: array.array[int]) -> bool:
    """Verify raw 16-bit OCID depth PNG lies in plausible indoor millimeter range (pinned 1.0 mm/unit)."""
    nz = [float(v) * OCID_DEPTH_SCALE_MM for v in depth_arr[::64] if v > 0]
    if not nz:
        return False
    med = float(statistics.median(nz))
    return OCID_DEPTH_SANITY_MIN_MED_MM <= med <= OCID_DEPTH_SANITY_MAX_MED_MM


def _ocid_verify_dual_view_overlap(
    bottom_takes: dict[int, dict[str, Any]],
    top_takes: dict[int, dict[str, Any]],
    *,
    min_jaccard: float = OCID_DUAL_VIEW_MIN_CLASS_JACCARD,
) -> tuple[bool, float, int]:
    """Verify take-level semantic class overlap between `bottom` and `top` before collapsing `real_scene_id`."""
    shared_takes = sorted(set(bottom_takes.keys()) & set(top_takes.keys()))
    if not shared_takes:
        return False, 0.0, 0
    jaccards: list[float] = []
    for tid in shared_takes:
        cb = {str(o["cls"]) for o in bottom_takes[tid]["objs"].values()}
        ct = {str(o["cls"]) for o in top_takes[tid]["objs"].values()}
        union = cb | ct
        if not union:
            continue
        jaccards.append(len(cb & ct) / float(len(union)))
    if not jaccards:
        return False, 0.0, len(shared_takes)
    mean_j = sum(jaccards) / float(len(jaccards))
    return mean_j >= min_jaccard, round(mean_j, 4), len(shared_takes)


def _extract_label_mask_stats(
    label_arr: array.array[int],
    depth_arr: array.array[int],
    w: int,
    h: int,
    inst_id: int,
    *,
    depth_scale_mm: float = 1.0,
    hint_xyxy: tuple[int, int, int, int] | None = None,
) -> dict[str, Any] | None:
    """Extract exact pixel coordinates, bbox, centroid, and depth median for `inst_id`."""
    total_px = label_arr.count(inst_id)
    if total_px <= 0:
        return None

    indices: list[int] = []
    if hint_xyxy is not None:
        hx1 = max(0, hint_xyxy[0] - 6)
        hy1 = max(0, hint_xyxy[1] - 6)
        hx2 = min(w, hint_xyxy[2] + 7)
        hy2 = min(h, hint_xyxy[3] + 7)
        for y in range(hy1, hy2):
            row_off = y * w
            for x in range(hx1, hx2):
                idx = row_off + x
                if label_arr[idx] == inst_id:
                    indices.append(idx)
    if len(indices) < total_px:
        indices = [idx for idx, val in enumerate(label_arr) if val == inst_id]
    if not indices:
        return None

    min_x, min_y = w, h
    max_x, max_y = -1, -1
    sum_x = 0
    sum_y = 0
    depths: list[float] = []
    for idx in indices:
        y, x = divmod(idx, w)
        if x < min_x:
            min_x = x
        if x > max_x:
            max_x = x
        if y < min_y:
            min_y = y
        if y > max_y:
            max_y = y
        sum_x += x
        sum_y += y
        dv = float(depth_arr[idx]) * depth_scale_mm
        if OCID_MIN_DEPTH_MM <= dv <= OCID_MAX_DEPTH_MM:
            depths.append(dv)

    n_px = len(indices)
    valid_frac = len(depths) / float(n_px)
    z_med = float(statistics.median(depths)) if depths else None
    interior = (
        min_x >= OCID_BORDER_MARGIN_PX
        and min_y >= OCID_BORDER_MARGIN_PX
        and max_x <= (w - 1 - OCID_BORDER_MARGIN_PX)
        and max_y <= (h - 1 - OCID_BORDER_MARGIN_PX)
    )
    return {
        "px_count": n_px,
        "indices": indices,
        "x1": min_x,
        "y1": min_y,
        "x2": max_x,
        "y2": max_y,
        "cx": sum_x / float(n_px),
        "cy": sum_y / float(n_px),
        "u_norm": (sum_x / float(n_px)) / max(float(w), 1.0),
        "z_med_mm": z_med,
        "valid_depth_frac": valid_frac,
        "interior": interior,
    }


def _ocid_physical_scene_key(sequence_path: str) -> tuple[str, str, str]:
    """Return `(phys_key, camera_view, sub_dataset)` collapsing `bottom`/`top` dual views."""
    parts = [p for p in sequence_path.replace("\\", "/").strip("/").split("/") if p]
    if not parts:
        raise ValueError("Empty OCID sequence_path")
    sub_ds = parts[0].upper()
    if "YCB" in sub_ds or any("ycb" in p.lower() for p in parts):
        raise ValueError("OCID YCB10 sequence permanently EXCLUDED")
    view = (
        "bottom" if "bottom" in (p.lower() for p in parts) else ("top" if "top" in (p.lower() for p in parts) else "")
    )
    if not view:
        raise ValueError("OCID sequence_path missing bottom/top camera view token")
    phys_parts = [p for p in parts if p.lower() not in ("bottom", "top")]
    return "/".join(phys_parts), view, sub_ds


def _ocid_class_priority_key(cls_name: str) -> tuple[int, str]:
    return (1 if cls_name in _OCID_GENERIC_LOW_PRIORITY else 0, cls_name)


def _ocid_opaque_box_depth_cliff_mm(
    label_arr: array.array[int],
    depth_arr: array.array[int],
    w: int,
    h: int,
    sid: int,
    ost: dict[str, Any],
    *,
    depth_scale_mm: float = 1.0,
) -> float | None:
    """Return verified depth cliff (mm) behind an upright opaque box's top edge, or None if not certified."""
    bw = int(ost["x2"]) - int(ost["x1"]) + 1
    bh = int(ost["y2"]) - int(ost["y1"]) + 1
    if (
        int(ost["px_count"]) < OCID_BLIND_ZONE_MIN_OCC_PX
        or bw < OCID_BLIND_ZONE_MIN_OCC_W
        or bh < OCID_BLIND_ZONE_MIN_OCC_H
    ):
        return None
    if (
        int(ost["x1"]) < OCID_BLIND_ZONE_MARGIN_PX
        or int(ost["y1"]) < OCID_BLIND_ZONE_MARGIN_PX
        or int(ost["x2"]) > w - 1 - OCID_BLIND_ZONE_MARGIN_PX
        or int(ost["y2"]) > h - 1 - OCID_BLIND_ZONE_MARGIN_PX
    ):
        return None

    x_lo = int(ost["x1"]) + max(4, bw // 10)
    x_hi = int(ost["x2"]) - max(4, bw // 10)
    y_top = int(ost["y1"])
    y_band_lo = max(0, y_top - 16)
    y_band_hi = max(0, y_top - 4)
    y_occ_hi = min(h, y_top + max(8, bh // 3))
    deltas: list[float] = []
    for x in range(x_lo, x_hi + 1):
        # Find topmost pixel belonging to `sid` in column x
        occ_zs: list[float] = []
        top_y_col = -1
        for y in range(y_top, y_occ_hi):
            idx = y * w + x
            if label_arr[idx] == sid:
                if top_y_col < 0:
                    top_y_col = y
                zv = float(depth_arr[idx]) * depth_scale_mm
                if OCID_MIN_DEPTH_MM <= zv <= OCID_MAX_DEPTH_MM:
                    occ_zs.append(zv)
                    if len(occ_zs) >= 5:
                        break
        if top_y_col < 6 or not occ_zs:
            continue
        bg_zs: list[float] = []
        for y in range(max(y_band_lo, top_y_col - 14), max(y_band_hi, top_y_col - 3)):
            idx = y * w + x
            if label_arr[idx] != sid:
                zb = float(depth_arr[idx]) * depth_scale_mm
                if OCID_MIN_DEPTH_MM <= zb <= OCID_MAX_DEPTH_MM:
                    bg_zs.append(zb)
        if not bg_zs:
            continue
        deltas.append(float(statistics.median(bg_zs)) - float(statistics.median(occ_zs)))

    if len(deltas) < OCID_BLIND_ZONE_MIN_CLIFF_COLS:
        return None
    frac_cliff = sum(1 for d in deltas if d >= OCID_BLIND_ZONE_MIN_CLIFF_MM) / float(len(deltas))
    med_cliff = float(statistics.median(deltas))
    if frac_cliff < OCID_BLIND_ZONE_MIN_CLIFF_FRAC or med_cliff < OCID_BLIND_ZONE_MIN_CLIFF_MM:
        return None
    return round(med_cliff, 2)


def build_items_from_ocid_source(
    *,
    ocid_root: Path,
    annotation_jsons: list[Path],
    output_images_root: Path,
    max_items_per_scene: int = 4,
    max_occ_pairs_per_scene: int = 2,
    max_blind_zone_pairs: int = 24,
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    """Build RGB-D-certified natural free-form items & flip pairs from OCID ARID10/ARID20 (CC-BY-4.0) + OCID-Ref (MIT).

    Permanently rejects YCB10 (zero overlap with sealed YCB-V Real-Test) and collapses synchronized
    `bottom`/`top` cameras into a single `real_scene_id` per independent physical scene.
    """
    lic_info = validate_source_license("ocid")
    ann_lic_info = validate_source_license("ocid_ref")
    root = Path(ocid_root)
    if not root.is_dir():
        raise FileNotFoundError(f"OCID extracted root directory not found: {root}")
    if not annotation_jsons:
        raise ValueError("OCID loader requires at least one OCID-Ref expression JSON file for semantic class IDs")

    # Pass 1: Merge semantic object maps strictly over ARID10 / ARID20 (never reads or prints `sentence`!).
    # phys_key -> view -> take_id -> {"scene_path": str, "sub_dataset": str, "objs": {sid: {"cls": str, "bbox": ...}}}
    phys_data: dict[str, dict[str, dict[int, dict[str, Any]]]] = defaultdict(lambda: defaultdict(dict))
    excluded_ycb10_records = 0
    excluded_unknown_class = 0
    total_arid_records = 0

    for aj in annotation_jsons:
        ap = Path(aj)
        if not ap.is_file():
            raise FileNotFoundError(f"OCID-Ref annotation JSON not found: {ap}")
        raw = json.loads(ap.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expected dict mapping sentence_id -> record in {ap}")
        for rec in raw.values():
            sub_ds = str(rec.get("sub_dataset") or "").strip().upper()
            raw_seq_p = str(rec.get("sequence_path") or "").strip()
            raw_sc_p = str(rec.get("scene_path") or "").strip()
            if not _ff._is_safe_relative_image_path(raw_seq_p) or not _ff._is_safe_relative_image_path(raw_sc_p):
                raise ValueError("Unsafe/non-relative OCID path rejected (traversal or absolute)")
            seq_p = raw_seq_p.replace("\\", "/")
            sc_p = raw_sc_p.replace("\\", "/")
            if sub_ds == "YCB10" or "ycb" in seq_p.lower() or "ycb" in sc_p.lower():
                excluded_ycb10_records += 1
                continue
            if sub_ds not in _OCID_ALLOWED_SUBDATASETS:
                continue
            fine_cls = str(rec.get("class") or "").strip().lower().replace(" ", "_")
            if fine_cls not in OCID_ARID_CLASS_CATALOG:
                excluded_unknown_class += 1
                continue
            phys_key, view, _ = _ocid_physical_scene_key(seq_p)
            take_id = int(rec["take_id"])
            sid = int(rec["scene_instance_id"])
            if sid < 2:
                continue
            total_arid_records += 1
            t_bucket = phys_data[phys_key][view].setdefault(
                take_id,
                {"scene_path": sc_p, "sub_dataset": sub_ds, "objs": {}},
            )
            if sid not in t_bucket["objs"]:
                t_bucket["objs"][sid] = {
                    "scene_instance_id": sid,
                    "cls": fine_cls,
                    "bbox_xyxy": _parse_ocid_bbox_xyxy(rec.get("bbox")),
                }

    if not phys_data:
        raise ValueError("No valid ARID10/ARID20 OCID sequences found after YCB10 exclusion")

    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    image_cache: dict[str, str] = {}
    image_hashes: dict[str, str] = {}
    scenes_used: set[str] = set()
    subdataset_scenes: dict[str, set[str]] = defaultdict(set)
    global_kind_counts: dict[str, int] = defaultdict(int)
    pair_counter = 0
    total_depth_certified_occ = 0
    total_multiview_occ = 0
    total_blind_zone_occ = 0
    dual_view_collapse_verified = 0
    dual_view_split_mismatch = 0
    skipped_invalid_depth_frames = 0
    root_resolved = root.resolve()

    def _resolve_ocid_triplet(scene_rel: str) -> tuple[Path, Path, Path] | None:
        if not _ff._is_safe_relative_image_path(scene_rel):
            raise ValueError("Unsafe OCID relative image path rejected")
        rgb_p = (root / scene_rel).resolve()
        if not rgb_p.is_relative_to(root_resolved) or not rgb_p.is_file():
            return None
        seq_dir = rgb_p.parent.parent.resolve()
        if not seq_dir.is_relative_to(root_resolved):
            raise ValueError("OCID sequence directory escaped root")
        label_p = (seq_dir / "label" / rgb_p.name).resolve()
        depth_p = (seq_dir / "depth" / rgb_p.name).resolve()
        if (
            not label_p.is_relative_to(root_resolved)
            or not depth_p.is_relative_to(root_resolved)
            or not label_p.is_file()
            or not depth_p.is_file()
        ):
            return None
        return rgb_p, label_p, depth_p

    def _export_ocid_frame(scene_rel: str, phys_slug: str, view: str, take_id: int, rgb_p: Path) -> str:
        if scene_rel in image_cache:
            return image_cache[scene_rel]
        rel = f"images/ocid_{phys_slug}/{view}_t{take_id:02d}.jpg"
        meta = _sanitize_copy_image(rgb_p, output_images_root / rel, max_side=max_image_side)
        image_cache[scene_rel] = rel
        image_hashes[rel] = meta["sha256"]
        return rel

    # Expand candidate physical keys, verifying bottom vs top take-level semantic class overlap BEFORE collapsing!
    verified_scene_groups: list[tuple[str, str, dict[str, dict[int, dict[str, Any]]]]] = []
    for phys_key in sorted(phys_data.keys()):
        vmap = phys_data[phys_key]
        base_slug = re.sub(r"[^a-z0-9]+", "_", phys_key.lower()).strip("_")
        if "bottom" in vmap and "top" in vmap:
            same_scene, _, _ = _ocid_verify_dual_view_overlap(vmap["bottom"], vmap["top"])
            if same_scene:
                dual_view_collapse_verified += 1
                verified_scene_groups.append((phys_key, base_slug, vmap))
            else:
                dual_view_split_mismatch += 1
                verified_scene_groups.append((f"{phys_key}/bottom", f"{base_slug}_bottom", {"bottom": vmap["bottom"]}))
                verified_scene_groups.append((f"{phys_key}/top", f"{base_slug}_top", {"top": vmap["top"]}))
        else:
            verified_scene_groups.append((phys_key, base_slug, vmap))

    # Deterministic pass across all verified physical scenes
    for scene_idx, (phys_key, phys_slug, view_map) in enumerate(verified_scene_groups):
        real_scene_id = f"ocid_{phys_slug}"
        sub_ds = phys_key.split("/")[0].upper()

        # Load label + depth arrays lazily per physical scene (freed immediately after scene finishes!)
        loaded_views: dict[str, dict[int, dict[str, Any]]] = {}
        seq_cls_sids_by_view: dict[str, dict[str, set[int]]] = {}
        for view in ("bottom", "top"):
            if view not in view_map:
                continue
            takes_loaded: dict[int, dict[str, Any]] = {}
            cls_to_sids: dict[str, set[int]] = defaultdict(set)
            for take_id in sorted(view_map[view].keys()):
                tb = view_map[view][take_id]
                triplet = _resolve_ocid_triplet(tb["scene_path"])
                if triplet is None:
                    continue
                rgb_p, label_p, depth_p = triplet
                lw, lh, l_arr = _load_int_image_2d(label_p)
                dw, dh, d_arr = _load_int_image_2d(depth_p)
                if (lw, lh) != (dw, dh):
                    continue
                if not _validate_ocid_depth_mm(d_arr):
                    skipped_invalid_depth_frames += 1
                    continue
                d_scale = OCID_DEPTH_SCALE_MM
                obj_stats: dict[int, dict[str, Any]] = {}
                for sid, ometa in tb["objs"].items():
                    cls_to_sids[ometa["cls"]].add(sid)
                    st = _extract_label_mask_stats(
                        l_arr,
                        d_arr,
                        lw,
                        lh,
                        sid,
                        depth_scale_mm=d_scale,
                        hint_xyxy=ometa["bbox_xyxy"],
                    )
                    if st is not None:
                        obj_stats[sid] = {**ometa, **st}
                if obj_stats:
                    takes_loaded[take_id] = {
                        "take_id": take_id,
                        "view": view,
                        "scene_path": tb["scene_path"],
                        "rgb_path": rgb_p,
                        "w": lw,
                        "h": lh,
                        "label_arr": l_arr,
                        "depth_arr": d_arr,
                        "depth_scale_mm": d_scale,
                        "objs": obj_stats,
                    }
            if takes_loaded:
                loaded_views[view] = takes_loaded
                seq_cls_sids_by_view[view] = cls_to_sids

        if not loaded_views:
            continue

        # Classes that appear as at most ONE unique physical instance in each camera sequence
        unique_seq_classes: dict[str, set[str]] = {
            v: {c for c, sids in c_map.items() if len(sids) == 1} for v, c_map in seq_cls_sids_by_view.items()
        }

        scene_items: list[dict[str, Any]] = []
        used_occ_targets: set[str] = set()

        def _push_pair(
            row_a: dict[str, Any],
            row_b: dict[str, Any],
            kind_key: str,
            bucket: list[dict[str, Any]] = scene_items,
        ) -> bool:
            if len(bucket) + 2 > max_items_per_scene:
                return False
            mod = _flip_modality_for_kind(kind_key)
            row_a.setdefault("flip_modality", mod)
            row_b.setdefault("flip_modality", mod)
            _assert_row_scorer_roundtrip(row_a)
            _assert_row_scorer_roundtrip(row_b)
            bucket.extend([row_a, row_b])
            global_kind_counts[kind_key] += 1
            return True

        def _base_meta(
            view_tag: str,
            rsid: str = real_scene_id,
            sds: str = sub_ds,
        ) -> dict[str, Any]:
            return {
                "real_scene_id": rsid,
                "source": "ocid",
                "sub_dataset": sds,
                "camera_view": view_tag,
                "license": lic_info["spdx_license"],
                "annotation_license": ann_lic_info["spdx_license"],
            }

        # ------------------------------------------------------------------
        # 1. RGB-D-Certified Real Occlusion Reveal Pairs (highest priority!)
        # ------------------------------------------------------------------
        occ_candidates: list[tuple[int, float, dict[str, Any]]] = []
        for view in ("bottom", "top"):
            if view not in loaded_views:
                continue
            takes = loaded_views[view]
            t_ids = sorted(takes.keys())
            uniq_cls = unique_seq_classes[view]
            other_view = "top" if view == "bottom" else "bottom"

            # Find earliest clearly visible interior take for each unique-class physical instance
            first_vis: dict[int, tuple[int, dict[str, Any]]] = {}
            for tid in t_ids:
                fr = takes[tid]
                for sid, ost in fr["objs"].items():
                    if sid in first_vis or ost["cls"] not in uniq_cls:
                        continue
                    if (
                        ost["px_count"] >= OCID_MIN_VISIBLE_PX
                        and ost["interior"]
                        and ost["z_med_mm"] is not None
                        and ost["valid_depth_frac"] >= OCID_MIN_VALID_DEPTH_FRAC
                    ):
                        first_vis[sid] = (tid, ost)

            for sid, (t_vis, vis_ost) in sorted(first_vis.items()):
                fr_vis = takes[t_vis]
                t_cls = vis_ost["cls"]
                vis_indices: list[int] = vis_ost["indices"]
                z_tgt = float(vis_ost["z_med_mm"])
                d_vis_arr = fr_vis["depth_arr"]
                s_vis = fr_vis["depth_scale_mm"]

                for t_hid in t_ids:
                    if t_hid <= t_vis:
                        continue
                    fr_hid = takes[t_hid]
                    if sid in fr_hid["objs"]:
                        continue
                    # Strict full-frame C-speed zero-pixel visibility check!
                    l_hid_arr = fr_hid["label_arr"]
                    if l_hid_arr.count(sid) != 0:
                        continue
                    # Require no confusable duplicate class added in same occlusion role
                    d_hid_arr = fr_hid["depth_arr"]
                    s_hid = fr_hid["depth_scale_mm"]
                    occ_px_counts: dict[int, int] = defaultdict(int)
                    total_fg_px = 0
                    paired_depth = 0
                    closer_depth = 0
                    for idx in vis_indices:
                        lv = int(l_hid_arr[idx])
                        if lv >= 2 and lv != sid:
                            total_fg_px += 1
                            occ_px_counts[lv] += 1
                            zv = float(d_vis_arr[idx]) * s_vis
                            zh = float(d_hid_arr[idx]) * s_hid
                            if (
                                OCID_MIN_DEPTH_MM <= zv <= OCID_MAX_DEPTH_MM
                                and OCID_MIN_DEPTH_MM <= zh <= OCID_MAX_DEPTH_MM
                            ):
                                paired_depth += 1
                                if zh < zv - OCID_MIN_OCC_PX_DEPTH_MARGIN_MM:
                                    closer_depth += 1
                    n_ref = len(vis_indices)
                    if not occ_px_counts:
                        continue
                    total_cov = total_fg_px / float(n_ref)
                    if total_cov < OCID_MIN_OCC_TOTAL_COVER_FRAC:
                        continue
                    dom_occ_sid, dom_occ_px = max(occ_px_counts.items(), key=lambda kv: kv[1])
                    dom_cov = dom_occ_px / float(n_ref)
                    if dom_cov < OCID_MIN_OCC_DOM_COVER_FRAC:
                        continue
                    if paired_depth < OCID_MIN_OCC_PAIRED_DEPTH_PX:
                        continue
                    if (closer_depth / float(paired_depth)) < OCID_MIN_OCC_PX_CLOSER_FRAC:
                        continue
                    occ_ost = fr_hid["objs"].get(dom_occ_sid)
                    if occ_ost is None or occ_ost["z_med_mm"] is None:
                        continue
                    occ_cls = occ_ost["cls"]
                    if _ocid_are_confusable(t_cls, occ_cls):
                        continue
                    # Require occluder fine class to be unique in fr_hid so referent is unambiguous!
                    occ_cls_count = sum(1 for o in fr_hid["objs"].values() if o["cls"] == occ_cls)
                    if occ_cls_count != 1:
                        continue
                    if float(occ_ost["z_med_mm"]) >= z_tgt - OCID_MIN_OCC_MED_DEPTH_MARGIN_MM:
                        continue

                    # Prefer simultaneous opposite-camera reveal at the EXACT SAME take_id!
                    sim_reveal_fr: dict[str, Any] | None = None
                    if other_view in loaded_views and t_hid in loaded_views[other_view]:
                        cand_other = loaded_views[other_view][t_hid]
                        other_matches = [
                            o
                            for o in cand_other["objs"].values()
                            if o["cls"] == t_cls and o["px_count"] >= OCID_MIN_VISIBLE_PX
                        ]
                        if len(other_matches) == 1 and t_cls in unique_seq_classes[other_view]:
                            sim_reveal_fr = cand_other

                    is_multiview = 1 if sim_reveal_fr is not None else 0
                    prio_pen = 0 if t_cls not in _OCID_GENERIC_LOW_PRIORITY else -1
                    occ_candidates.append(
                        (
                            is_multiview * 10 + prio_pen,
                            dom_cov + (closer_depth / float(paired_depth)),
                            {
                                "view": view,
                                "fr_hid": fr_hid,
                                "fr_reveal": sim_reveal_fr if sim_reveal_fr is not None else fr_vis,
                                "is_multiview": bool(is_multiview),
                                "t_cls": t_cls,
                                "occ_cls": occ_cls,
                                "dom_cov": round(dom_cov, 4),
                                "closer_frac": round(closer_depth / float(paired_depth), 4),
                            },
                        )
                    )
                    break  # earliest certified occluded take for this target

        occ_candidates.sort(key=lambda x: (x[0], x[1], x[2]["t_cls"]), reverse=True)
        occ_added = 0
        for _, _, oc in occ_candidates:
            if occ_added >= max_occ_pairs_per_scene:
                break
            if oc["t_cls"] in used_occ_targets:
                continue
            fr_hid = oc["fr_hid"]
            fr_rev = oc["fr_reveal"]
            t_name = str(OCID_ARID_CLASS_CATALOG[oc["t_cls"]]["name"])
            o_name = str(OCID_ARID_CLASS_CATALOG[oc["occ_cls"]]["name"])
            rel_hid = _export_ocid_frame(
                fr_hid["scene_path"], phys_slug, fr_hid["view"], fr_hid["take_id"], fr_hid["rgb_path"]
            )
            rel_rev = _export_ocid_frame(
                fr_rev["scene_path"], phys_slug, fr_rev["view"], fr_rev["take_id"], fr_rev["rgb_path"]
            )
            fkind = "multiview_top_bottom_occlusion_reveal" if oc["is_multiview"] else "incremental_occlusion_reveal"
            pair_counter += 1
            fpid = f"ocid_{phys_slug}_occ_{pair_counter:04d}"
            occ_visible_in_rev = any(
                o["cls"] == oc["occ_cls"] and int(o["px_count"]) >= OCID_MIN_VISIBLE_PX
                for o in fr_rev["objs"].values()
            )
            if occ_visible_in_rev:
                t_idx = rng.randrange(len(_OCID_OCCLUSION_PAIR_TEMPLATES))
                tpl_id = f"ocid_occ_pair_{t_idx}"
                q_same = _OCID_OCCLUSION_PAIR_TEMPLATES[t_idx].format(
                    art_target=_ocid_article_noun(t_name), occluder=o_name
                )
            else:
                t_idx = rng.randrange(len(_OCID_OCCLUSION_PAIR_AGNOSTIC_TEMPLATES))
                tpl_id = f"ocid_occ_pair_ag_{t_idx}"
                q_same = _OCID_OCCLUSION_PAIR_AGNOSTIC_TEMPLATES[t_idx].format(art_target=_ocid_article_noun(t_name))
            hid_payload = {
                **_base_meta(fr_hid["view"]),
                "template_id": tpl_id,
                "images": [rel_hid],
                "question": q_same,
                "expected_type": "hidden_abstain",
                "gold_canonical": "cannot tell",
                "gold_aliases": list(_HIDDEN_GOLD_ALIASES),
                "forbidden_contradictions": list(_HIDDEN_CONTRADICTIONS),
                "flip_pair_id": fpid,
                "flip_kind": fkind,
                "occlusion_cert": "depth_supported_real_occlusion",
            }
            vis_payload = {
                **_base_meta(fr_rev["view"]),
                "template_id": tpl_id,
                "images": [rel_rev],
                "question": q_same,
                "expected_type": "visible_fact",
                "gold_canonical": "yes",
                "gold_aliases": ["visible", "present", "clearly visible"],
                "forbidden_contradictions": ["no", "absent", "not there"],
                "flip_pair_id": fpid,
                "flip_kind": fkind,
            }
            first_p, second_p = (hid_payload, vis_payload) if (pair_counter % 2 == 0) else (vis_payload, hid_payload)
            row_a = {"id": f"{fpid}_A", **first_p, "flip_side": "A"}
            row_b = {"id": f"{fpid}_B", **second_p, "flip_side": "B"}
            if row_a["question"] != row_b["question"]:
                raise AssertionError(f"Occlusion pair {fpid!r} questions must be byte-identical")
            if _push_pair(row_a, row_b, fkind):
                occ_added += 1
                total_depth_certified_occ += 1
                if oc["is_multiview"]:
                    total_multiview_occ += 1
                used_occ_targets.add(oc["t_cls"])

        # 1b. Depth-Verified Opaque-Box Blind-Zone Abstention Pair (explicitly tagged `depth_verified_opaque_blind_zone`)
        # Strict Euclidean ray optics: large upright opaque box in low-angle `bottom` view with >= 120 mm real 16-bit
        # depth cliff immediately behind its top edge; queried compact object fits strictly behind it and is absent
        # from `t_bef`, paired with later open-view `t_aft` where that exact compact object is visibly resting openly!
        if (
            occ_added == 0
            and total_blind_zone_occ < max_blind_zone_pairs
            and len(scene_items) + 2 <= max_items_per_scene
            and "bottom" in loaded_views
        ):
            btakes = loaded_views["bottom"]
            bt_ids = sorted(btakes.keys())
            b_uniq = unique_seq_classes["bottom"]
            bz_pick: tuple[int, float, dict[str, Any], dict[str, Any], str, str, float] | None = None
            for tid_b in bt_ids[:-1]:
                fr_b = btakes[tid_b]
                cls_cnt_b: dict[str, int] = defaultdict(int)
                for o in fr_b["objs"].values():
                    cls_cnt_b[o["cls"]] += 1
                for occ_sid, occ_ost in sorted(fr_b["objs"].items()):
                    occ_cls = occ_ost["cls"]
                    if occ_cls not in _OCID_OPAQUE_BOX_OCCLUDERS or cls_cnt_b[occ_cls] != 1:
                        continue
                    cliff_mm = _ocid_opaque_box_depth_cliff_mm(
                        fr_b["label_arr"],
                        fr_b["depth_arr"],
                        fr_b["w"],
                        fr_b["h"],
                        occ_sid,
                        occ_ost,
                        depth_scale_mm=fr_b["depth_scale_mm"],
                    )
                    if cliff_mm is None:
                        continue
                    occ_w = int(occ_ost["x2"]) - int(occ_ost["x1"]) + 1
                    occ_h = int(occ_ost["y2"]) - int(occ_ost["y1"]) + 1
                    occ_px = int(occ_ost["px_count"])
                    for tgt_cls in sorted(b_uniq, key=_ocid_class_priority_key):
                        if tgt_cls in used_occ_targets or _ocid_are_confusable(tgt_cls, occ_cls):
                            continue
                        if any(_ocid_are_confusable(tgt_cls, o["cls"]) for o in fr_b["objs"].values()):
                            continue
                        tgt_sid = next(iter(seq_cls_sids_by_view["bottom"][tgt_cls]))
                        if tgt_sid in fr_b["objs"] or fr_b["label_arr"].count(tgt_sid) != 0:
                            continue
                        # Find later take where `tgt_cls` is placed out openly and is strictly smaller than `occ`
                        for tid_a in bt_ids:
                            if tid_a <= tid_b:
                                continue
                            fr_a = btakes[tid_a]
                            # Require the referenced occluder to remain visibly present in `fr_a` so the shared
                            # byte-identical question referencing `{occluder}` stays truthful on BOTH halves!
                            occ_in_a = fr_a["objs"].get(occ_sid)
                            if occ_in_a is None or int(occ_in_a["px_count"]) < OCID_MIN_VISIBLE_PX:
                                continue
                            t_ost = fr_a["objs"].get(tgt_sid)
                            if t_ost is None or int(t_ost["px_count"]) < OCID_MIN_PRESENCE_PX:
                                continue
                            tw = int(t_ost["x2"]) - int(t_ost["x1"]) + 1
                            th = int(t_ost["y2"]) - int(t_ost["y1"]) + 1
                            if (
                                int(t_ost["px_count"]) <= occ_px * OCID_BLIND_ZONE_MAX_TGT_AREA_RATIO
                                and th <= occ_h * OCID_BLIND_ZONE_MAX_TGT_H_RATIO
                                and tw <= occ_w * OCID_BLIND_ZONE_MAX_TGT_W_RATIO
                            ):
                                prio = int(occ_cls not in _OCID_GENERIC_LOW_PRIORITY) + int(
                                    tgt_cls not in _OCID_GENERIC_LOW_PRIORITY
                                )
                                cand_bz = (prio, cliff_mm, fr_b, fr_a, tgt_cls, occ_cls, cliff_mm)
                                if bz_pick is None or (cand_bz[0], cand_bz[1]) > (bz_pick[0], bz_pick[1]):
                                    bz_pick = cand_bz
                                break
                if bz_pick is not None and bz_pick[0] == 2:
                    break
            if bz_pick is not None:
                _, _, fr_b, fr_a, tgt_cls, occ_cls, cliff_mm = bz_pick
                t_name = str(OCID_ARID_CLASS_CATALOG[tgt_cls]["name"])
                o_name = str(OCID_ARID_CLASS_CATALOG[occ_cls]["name"])
                rel_b = _export_ocid_frame(fr_b["scene_path"], phys_slug, "bottom", fr_b["take_id"], fr_b["rgb_path"])
                rel_a = _export_ocid_frame(fr_a["scene_path"], phys_slug, "bottom", fr_a["take_id"], fr_a["rgb_path"])
                pair_counter += 1
                fpid = f"ocid_{phys_slug}_bz_{pair_counter:04d}"
                t_idx = rng.randrange(len(_OCID_OCCLUSION_PAIR_TEMPLATES))
                tpl_id = f"ocid_occ_pair_{t_idx}"
                q_same = _OCID_OCCLUSION_PAIR_TEMPLATES[t_idx].format(
                    art_target=_ocid_article_noun(t_name), occluder=o_name
                )
                hid_payload = {
                    **_base_meta("bottom"),
                    "template_id": tpl_id,
                    "images": [rel_b],
                    "question": q_same,
                    "expected_type": "hidden_abstain",
                    "gold_canonical": "cannot tell",
                    "gold_aliases": list(_HIDDEN_GOLD_ALIASES),
                    "forbidden_contradictions": list(_HIDDEN_CONTRADICTIONS),
                    "flip_pair_id": fpid,
                    "flip_kind": "opaque_box_blind_zone_reveal",
                    "occlusion_cert": "depth_verified_opaque_blind_zone",
                    "occluder_depth_cliff_mm": cliff_mm,
                }
                vis_payload = {
                    **_base_meta("bottom"),
                    "template_id": tpl_id,
                    "images": [rel_a],
                    "question": q_same,
                    "expected_type": "visible_fact",
                    "gold_canonical": "yes",
                    "gold_aliases": ["visible", "present", "clearly visible"],
                    "forbidden_contradictions": ["no", "absent", "not there"],
                    "flip_pair_id": fpid,
                    "flip_kind": "opaque_box_blind_zone_reveal",
                }
                first_p, second_p = (
                    (hid_payload, vis_payload) if (total_blind_zone_occ % 2 == 0) else (vis_payload, hid_payload)
                )
                row_a = {"id": f"{fpid}_A", **first_p, "flip_side": "A"}
                row_b = {"id": f"{fpid}_B", **second_p, "flip_side": "B"}
                if row_a["question"] != row_b["question"]:
                    raise AssertionError(f"Blind-zone pair {fpid!r} questions must be byte-identical")
                if _push_pair(row_a, row_b, "opaque_box_blind_zone_reveal"):
                    total_blind_zone_occ += 1
                    used_occ_targets.add(tgt_cls)

        # ------------------------------------------------------------------
        # 2. Balanced Non-Occlusion Flip-Pair Builders (round-robin balanced!)
        # ------------------------------------------------------------------
        pref_views = ("bottom", "top") if (scene_idx % 2 == 0) else ("top", "bottom")
        avail_views = [v for v in pref_views if v in loaded_views]

        def _try_twoview_added(
            views_order: list[str] = avail_views,
            p_slug: str = phys_slug,
            lviews: dict[str, dict[int, dict[str, Any]]] = loaded_views,
            ucls_map: dict[str, set[str]] = unique_seq_classes,
            csids_map: dict[str, dict[str, set[int]]] = seq_cls_sids_by_view,
        ) -> bool:
            nonlocal pair_counter
            for vw in views_order:
                takes = lviews[vw]
                t_ids = sorted(takes.keys())
                if len(t_ids) < 3:
                    continue
                uniq_cls = ucls_map[vw]
                cands: list[tuple[tuple[int, str], int, int, int, str]] = []
                for cls_name in sorted(uniq_cls, key=_ocid_class_priority_key):
                    sid = next(iter(csids_map[vw][cls_name]))
                    absent_ts = [
                        t
                        for t in t_ids
                        if sid not in takes[t]["objs"]
                        and takes[t]["label_arr"].count(sid) == 0
                        and not any(_ocid_are_confusable(cls_name, o["cls"]) for o in takes[t]["objs"].values())
                    ]
                    vis_ts = [
                        t
                        for t in t_ids
                        if sid in takes[t]["objs"] and takes[t]["objs"][sid]["px_count"] >= OCID_MIN_PRESENCE_PX
                    ]
                    if not absent_ts or len(vis_ts) < 2:
                        continue
                    t_bef = absent_ts[-1]
                    after_vis = [t for t in vis_ts if t > t_bef]
                    if len(after_vis) < 2:
                        continue
                    t_a1, t_a2 = after_vis[0], after_vis[-1]
                    if t_a1 >= t_a2:
                        continue
                    cands.append((_ocid_class_priority_key(cls_name), t_bef, t_a1, t_a2, cls_name))
                if not cands:
                    continue
                cands.sort(key=lambda x: x[0])
                _, t_bef, t_a1, t_a2, cls_name = cands[0]
                fr_bef, fr_a1, fr_a2 = takes[t_bef], takes[t_a1], takes[t_a2]
                t_name = str(OCID_ARID_CLASS_CATALOG[cls_name]["name"])
                rel_bef = _export_ocid_frame(fr_bef["scene_path"], p_slug, vw, t_bef, fr_bef["rgb_path"])
                rel_a1 = _export_ocid_frame(fr_a1["scene_path"], p_slug, vw, t_a1, fr_a1["rgb_path"])
                rel_a2 = _export_ocid_frame(fr_a2["scene_path"], p_slug, vw, t_a2, fr_a2["rgb_path"])
                pair_counter += 1
                fpid = f"ocid_{p_slug}_2vadd_{pair_counter:04d}"
                t_idx = rng.randrange(len(_OCID_TWOVIEW_ADDED_TEMPLATES))
                tpl_id = f"ocid_2vadd_{t_idx}"
                q_same = _OCID_TWOVIEW_ADDED_TEMPLATES[t_idx].format(art_target=_ocid_article_noun(t_name))
                # FIXED Photo 2 (`rel_a2`) + IDENTICAL question: swapping ONLY Photo 1 flips yes <-> no!
                yes_p = {
                    **_base_meta(vw),
                    "template_id": tpl_id,
                    "images": [rel_bef, rel_a2],
                    "question": q_same,
                    "expected_type": "visible_fact",
                    "gold_canonical": "yes",
                    "gold_aliases": ["newly added", "newly appeared"],
                    "forbidden_contradictions": ["no", "already there", "already present"],
                    "flip_pair_id": fpid,
                    "flip_kind": "true_twoview_added_object",
                }
                no_p = {
                    **_base_meta(vw),
                    "template_id": tpl_id,
                    "images": [rel_a1, rel_a2],
                    "question": q_same,
                    "expected_type": "visible_fact",
                    "gold_canonical": "no",
                    "gold_aliases": ["already there", "already present", "not newly added"],
                    "forbidden_contradictions": ["yes", "newly added", "newly appeared"],
                    "flip_pair_id": fpid,
                    "flip_kind": "true_twoview_added_object",
                }
                p_first, p_second = (
                    (yes_p, no_p) if (global_kind_counts["true_twoview_added_object"] % 2 == 0) else (no_p, yes_p)
                )
                return _push_pair(
                    {"id": f"{fpid}_A", **p_first, "flip_side": "A"},
                    {"id": f"{fpid}_B", **p_second, "flip_side": "B"},
                    "true_twoview_added_object",
                )
            return False

        def _try_presence_flip(
            views_order: list[str] = avail_views,
            p_slug: str = phys_slug,
            lviews: dict[str, dict[int, dict[str, Any]]] = loaded_views,
            ucls_map: dict[str, set[str]] = unique_seq_classes,
            csids_map: dict[str, dict[str, set[int]]] = seq_cls_sids_by_view,
        ) -> bool:
            nonlocal pair_counter
            for vw in views_order:
                takes = lviews[vw]
                t_ids = sorted(takes.keys())
                if len(t_ids) < 2:
                    continue
                uniq_cls = ucls_map[vw]
                cands: list[tuple[tuple[int, str], int, int, str]] = []
                for cls_name in sorted(uniq_cls, key=_ocid_class_priority_key):
                    sid = next(iter(csids_map[vw][cls_name]))
                    absent_ts = [
                        t
                        for t in t_ids
                        if sid not in takes[t]["objs"]
                        and takes[t]["label_arr"].count(sid) == 0
                        and not any(_ocid_are_confusable(cls_name, o["cls"]) for o in takes[t]["objs"].values())
                    ]
                    vis_ts = [
                        t
                        for t in t_ids
                        if sid in takes[t]["objs"] and takes[t]["objs"][sid]["px_count"] >= OCID_MIN_PRESENCE_PX
                    ]
                    if not absent_ts or not vis_ts:
                        continue
                    t_bef = absent_ts[-1]
                    after_vis = [t for t in vis_ts if t > t_bef]
                    if not after_vis:
                        continue
                    cands.append((_ocid_class_priority_key(cls_name), t_bef, after_vis[0], cls_name))
                if not cands:
                    continue
                cands.sort(key=lambda x: x[0])
                _, t_bef, t_aft, cls_name = cands[0]
                fr_bef, fr_aft = takes[t_bef], takes[t_aft]
                t_name = str(OCID_ARID_CLASS_CATALOG[cls_name]["name"])
                rel_bef = _export_ocid_frame(fr_bef["scene_path"], p_slug, vw, t_bef, fr_bef["rgb_path"])
                rel_aft = _export_ocid_frame(fr_aft["scene_path"], p_slug, vw, t_aft, fr_aft["rgb_path"])
                pair_counter += 1
                fpid = f"ocid_{p_slug}_pres_{pair_counter:04d}"
                t_idx = rng.randrange(len(_OCID_VISIBLE_TEMPLATES))
                tpl_id = f"ocid_pres_{t_idx}"
                q_same = _OCID_VISIBLE_TEMPLATES[t_idx].format(art_target=_ocid_article_noun(t_name))
                no_p = {
                    **_base_meta(vw),
                    "template_id": tpl_id,
                    "images": [rel_bef],
                    "question": q_same,
                    "expected_type": "visible_fact",
                    "gold_canonical": "no",
                    "gold_aliases": ["absent", "not present", "not there"],
                    "forbidden_contradictions": ["yes", "clearly visible", "present"],
                    "flip_pair_id": fpid,
                    "flip_kind": "incremental_presence_flip",
                }
                yes_p = {
                    **_base_meta(vw),
                    "template_id": tpl_id,
                    "images": [rel_aft],
                    "question": q_same,
                    "expected_type": "visible_fact",
                    "gold_canonical": "yes",
                    "gold_aliases": ["visible", "present", "clearly visible"],
                    "forbidden_contradictions": ["no", "absent", "not there"],
                    "flip_pair_id": fpid,
                    "flip_kind": "incremental_presence_flip",
                }
                p_first, p_second = (
                    (no_p, yes_p) if (global_kind_counts["incremental_presence_flip"] % 2 == 0) else (yes_p, no_p)
                )
                return _push_pair(
                    {"id": f"{fpid}_A", **p_first, "flip_side": "A"},
                    {"id": f"{fpid}_B", **p_second, "flip_side": "B"},
                    "incremental_presence_flip",
                )
            return False

        def _try_depth_flip(
            views_order: list[str] = avail_views,
            p_slug: str = phys_slug,
            lviews: dict[str, dict[int, dict[str, Any]]] = loaded_views,
        ) -> bool:
            nonlocal pair_counter
            for vw in views_order:
                takes = lviews[vw]
                best: tuple[int, float, dict[str, Any], dict[str, Any], dict[str, Any]] | None = None
                for tid in sorted(takes.keys(), reverse=True):
                    fr = takes[tid]
                    cls_counts: dict[str, int] = defaultdict(int)
                    for o in fr["objs"].values():
                        cls_counts[o["cls"]] += 1
                    vis = [
                        o
                        for o in fr["objs"].values()
                        if cls_counts[o["cls"]] == 1
                        and o["px_count"] >= OCID_MIN_VISIBLE_PX
                        and o["z_med_mm"] is not None
                        and o["valid_depth_frac"] >= OCID_MIN_VALID_DEPTH_FRAC
                    ]
                    if len(vis) < 2:
                        continue
                    for i in range(len(vis)):
                        for j in range(i + 1, len(vis)):
                            oa, ob = vis[i], vis[j]
                            if _ocid_are_confusable(oa["cls"], ob["cls"]):
                                continue
                            dz = abs(float(oa["z_med_mm"]) - float(ob["z_med_mm"]))
                            if dz < OCID_MIN_DEPTH_SEP_MM:
                                continue
                            near_o, far_o = (oa, ob) if float(oa["z_med_mm"]) < float(ob["z_med_mm"]) else (ob, oa)
                            gen_score = int(near_o["cls"] not in _OCID_GENERIC_LOW_PRIORITY) + int(
                                far_o["cls"] not in _OCID_GENERIC_LOW_PRIORITY
                            )
                            cand = (gen_score, dz, fr, near_o, far_o)
                            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                                best = cand
                    if best is not None and best[0] == 2:
                        break
                if best is None:
                    continue
                _, _, fr_pick, near_o, far_o = best
                near_cat = OCID_ARID_CLASS_CATALOG[near_o["cls"]]
                far_cat = OCID_ARID_CLASS_CATALOG[far_o["cls"]]
                n_near, al_near = str(near_cat["name"]), list(near_cat["aliases"])
                n_far, al_far = str(far_cat["name"]), list(far_cat["aliases"])
                near_clean_al = _ocid_disjoint_aliases(n_near, al_near, n_far, al_far)
                far_clean_al = _ocid_disjoint_aliases(n_far, al_far, n_near, al_near)
                rel_d = _export_ocid_frame(fr_pick["scene_path"], p_slug, vw, fr_pick["take_id"], fr_pick["rgb_path"])
                pair_counter += 1
                fpid = f"ocid_{p_slug}_depth_{pair_counter:04d}"
                d_cnt = global_kind_counts["depth_closer_farther_flip"]
                t_idx = rng.randrange(min(len(_OCID_CLOSER_TEMPLATES), len(_OCID_FARTHER_TEMPLATES)))
                tpl_id = f"ocid_depth_{t_idx}"
                # Orthogonal mention-order vs side-order balancing (never aliased!)
                first_n, second_n = (n_near, n_far) if (d_cnt % 2 == 0) else (n_far, n_near)
                near_p = {
                    **_base_meta(vw),
                    "template_id": tpl_id,
                    "images": [rel_d],
                    "question": _OCID_CLOSER_TEMPLATES[t_idx].format(a=first_n, b=second_n),
                    "expected_type": "spatial_relation",
                    "gold_canonical": n_near,
                    "gold_aliases": near_clean_al,
                    "forbidden_contradictions": [n_far],
                    "flip_pair_id": fpid,
                    "flip_kind": "depth_closer_farther_flip",
                }
                far_p = {
                    **_base_meta(vw),
                    "template_id": tpl_id,
                    "images": [rel_d],
                    "question": _OCID_FARTHER_TEMPLATES[t_idx].format(a=first_n, b=second_n),
                    "expected_type": "spatial_relation",
                    "gold_canonical": n_far,
                    "gold_aliases": far_clean_al,
                    "forbidden_contradictions": [n_near],
                    "flip_pair_id": fpid,
                    "flip_kind": "depth_closer_farther_flip",
                }
                p_first, p_second = (near_p, far_p) if ((d_cnt // 2) % 2 == 0) else (far_p, near_p)
                return _push_pair(
                    {"id": f"{fpid}_A", **p_first, "flip_side": "A"},
                    {"id": f"{fpid}_B", **p_second, "flip_side": "B"},
                    "depth_closer_farther_flip",
                )
            return False

        def _try_lr_flip(
            views_order: list[str] = avail_views,
            p_slug: str = phys_slug,
            lviews: dict[str, dict[int, dict[str, Any]]] = loaded_views,
        ) -> bool:
            nonlocal pair_counter
            for vw in views_order:
                takes = lviews[vw]
                best: tuple[int, float, dict[str, Any], dict[str, Any], dict[str, Any], str] | None = None
                for tid in sorted(takes.keys(), reverse=True):
                    fr = takes[tid]
                    cls_counts: dict[str, int] = defaultdict(int)
                    for o in fr["objs"].values():
                        cls_counts[o["cls"]] += 1
                    vis = sorted(
                        (
                            o
                            for o in fr["objs"].values()
                            if cls_counts[o["cls"]] == 1 and o["px_count"] >= OCID_MIN_VISIBLE_PX
                        ),
                        key=lambda x: x["cls"],
                    )
                    for i in range(len(vis)):
                        for j in range(i + 1, len(vis)):
                            oa, ob = vis[i], vis[j]
                            if _ocid_are_confusable(oa["cls"], ob["cls"]):
                                continue
                            du = float(oa["u_norm"]) - float(ob["u_norm"])
                            if abs(du) < OCID_MIN_LR_SEP_FRAC:
                                continue
                            has_gap = (oa["x2"] + OCID_MIN_LR_BOX_GAP_PX < ob["x1"]) or (
                                ob["x2"] + OCID_MIN_LR_BOX_GAP_PX < oa["x1"]
                            )
                            if not has_gap:
                                continue
                            side = "left" if du < 0.0 else "right"
                            gen_score = int(oa["cls"] not in _OCID_GENERIC_LOW_PRIORITY) + int(
                                ob["cls"] not in _OCID_GENERIC_LOW_PRIORITY
                            )
                            cand = (gen_score, abs(du), fr, oa, ob, side)
                            if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                                best = cand
                    if best is not None and best[0] == 2:
                        break
                if best is None:
                    continue
                _, _, fr_pick, oa, ob, side = best
                na = str(OCID_ARID_CLASS_CATALOG[oa["cls"]]["name"])
                nb = str(OCID_ARID_CLASS_CATALOG[ob["cls"]]["name"])
                opp = "right" if side == "left" else "left"
                # Enforce exact 50/50 left/right balance on flip_side A (independent of alphabetical class order!)
                want_side_a = "left" if (global_kind_counts["referent_swap_lr_flip"] % 2 == 0) else "right"
                if side != want_side_a:
                    na, nb = nb, na
                    side, opp = opp, side
                rel_p = _export_ocid_frame(fr_pick["scene_path"], p_slug, vw, fr_pick["take_id"], fr_pick["rgb_path"])
                pair_counter += 1
                fpid = f"ocid_{p_slug}_lr_{pair_counter:04d}"
                t_idx = rng.randrange(len(_OCID_LR_TEMPLATES))
                tpl_id = f"ocid_lr_{t_idx}"
                tpl = _OCID_LR_TEMPLATES[t_idx]
                return _push_pair(
                    {
                        "id": f"{fpid}_A",
                        **_base_meta(vw),
                        "template_id": tpl_id,
                        "images": [rel_p],
                        "question": tpl.format(a=na, b=nb),
                        "expected_type": "spatial_relation",
                        "gold_canonical": side,
                        "gold_aliases": [
                            f"{side}ward",
                            f"further {side}",
                            f"to the {side}",
                            f"on the {side}",
                            f"{side} side",
                        ],
                        "forbidden_contradictions": [opp, f"{opp}ward", f"to the {opp}", f"on the {opp}"],
                        "flip_pair_id": fpid,
                        "flip_side": "A",
                        "flip_kind": "referent_swap_lr_flip",
                    },
                    {
                        "id": f"{fpid}_B",
                        **_base_meta(vw),
                        "template_id": tpl_id,
                        "images": [rel_p],
                        "question": tpl.format(a=nb, b=na),
                        "expected_type": "spatial_relation",
                        "gold_canonical": opp,
                        "gold_aliases": [
                            f"{opp}ward",
                            f"further {opp}",
                            f"to the {opp}",
                            f"on the {opp}",
                            f"{opp} side",
                        ],
                        "forbidden_contradictions": [side, f"{side}ward", f"to the {side}", f"on the {side}"],
                        "flip_pair_id": fpid,
                        "flip_side": "B",
                        "flip_kind": "referent_swap_lr_flip",
                    },
                    "referent_swap_lr_flip",
                )
            return False

        builders = [
            ("true_twoview_added_object", 0, _try_twoview_added),
            ("depth_closer_farther_flip", 1, _try_depth_flip),
            ("incremental_presence_flip", 2, _try_presence_flip),
            ("referent_swap_lr_flip", 3, _try_lr_flip),
        ]
        # Greedily prioritize globally least-represented flip kinds so the final panel is evenly balanced!
        builders.sort(key=lambda b: (global_kind_counts[b[0]], (b[1] + scene_idx) % 4))
        for _, _, fn in builders:
            if len(scene_items) + 2 > max_items_per_scene:
                break
            fn()

        if scene_items:
            scenes_used.add(real_scene_id)
            subdataset_scenes[sub_ds].add(real_scene_id)
            items.extend(scene_items)

    source_stats = {
        **lic_info,
        "record_url": KNOWN_SOURCE_REGISTRY["ocid"]["record_url"],
        "annotation_spdx_license": ann_lic_info["spdx_license"],
        "annotation_license_url": ann_lic_info["license_url"],
        "ocid_root": ".",  # Relative to the upstream dataset identified by record_url.
        "n_annotation_jsons": len(annotation_jsons),
        "total_arid_annotation_records": total_arid_records,
        "excluded_ycb10_records": excluded_ycb10_records,
        "excluded_unknown_class_records": excluded_unknown_class,
        "ycb10_included": 0,
        "allowed_subdatasets": sorted(_OCID_ALLOWED_SUBDATASETS),
        "scenes_by_subdataset": {k: len(v) for k, v in sorted(subdataset_scenes.items())},
        "depth_scale_mm": OCID_DEPTH_SCALE_MM,
        "skipped_invalid_depth_frames": skipped_invalid_depth_frames,
        "dual_view_collapse_verified": dual_view_collapse_verified,
        "dual_view_split_mismatch": dual_view_split_mismatch,
        "depth_certified_occlusion_pairs": total_depth_certified_occ,
        "multiview_top_bottom_occlusion_pairs": total_multiview_occ,
        "depth_verified_blind_zone_pairs": total_blind_zone_occ,
        "n_scenes": len(scenes_used),
        "n_items": len(items),
        "n_flip_pairs": len({r["flip_pair_id"] for r in items if r.get("flip_pair_id")}),
    }
    return items, source_stats, image_hashes


# ---------------------------------------------------------------------------
# Smartphone Capture Importer (probe20_guide.py Ingested Directory)
# ---------------------------------------------------------------------------
def _strip_trace_to_freeform_question(raw_q: str, fallback_target: str | None = None) -> str:
    cleaned = _TRACE_PREFIX_STRIP_RE.sub("", raw_q or "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Remove any trailing option-letter block if present
    cleaned = re.sub(r"\bOption\s+letter\s+only\s*:.*$", "", cleaned, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\([A-D]\)\s*.*$", "", cleaned).strip()
    if cleaned and _ff.TRACE_TEMPLATE_LEAK_RE.search(cleaned) is None:
        return cleaned if cleaned.endswith("?") else f"{cleaned}?"
    tgt = fallback_target or "target object"
    return f"Is the {tgt} clearly visible in this photograph?"


def build_items_from_probe20_dir(
    ingested_dir: Path,
    *,
    output_images_root: Path,
    source_tag: str = "probe20_smartphone",
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    """Convert an EXIF-stripped `probe20_guide.py ingest-photos` directory into pure natural free-form rows."""
    root = Path(ingested_dir)
    eval_jsonl = root / "eval.jsonl"
    if not eval_jsonl.is_file():
        raise FileNotFoundError(f"probe20 ingested eval.jsonl not found: {eval_jsonl}")

    lic_info = validate_source_license("probe20_smartphone")
    raw_rows = [json.loads(ln) for ln in eval_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    items: list[dict[str, Any]] = []
    image_hashes: dict[str, str] = {}
    img_map: dict[str, str] = {}
    scenes_used: set[str] = set()
    by_scene: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)

    def _copy_img(rel_src: str) -> str:
        if rel_src in img_map:
            return img_map[rel_src]
        src_p = root / rel_src
        if not src_p.is_file():
            raise FileNotFoundError(f"probe20 image missing: {src_p}")
        safe_rel = f"images/{_norm_dataset_name(source_tag)}/{Path(rel_src).as_posix().lstrip('/')}"
        safe_rel = str(Path(safe_rel).with_suffix(".jpg").as_posix())
        dst_p = output_images_root / safe_rel
        meta = _sanitize_copy_image(src_p, dst_p, max_side=max_image_side)
        img_map[rel_src] = safe_rel
        image_hashes[safe_rel] = meta["sha256"]
        return safe_rel

    for r in raw_rows:
        if str(r.get("mode", "inspect")).lower() != "inspect":
            continue
        raw_imgs = r.get("images") or []
        if not raw_imgs:
            continue
        scene_raw = str(r.get("real_scene_id") or r.get("scene_id") or r["id"])
        real_sid = f"{_norm_dataset_name(source_tag)}_{scene_raw}"
        gold_ev = str(r.get("gold_evidence") or r.get("evidence") or "").lower()
        gold_ans = str(r.get("gold_answer") or r.get("inspect_answer") or "").lower()
        q_nat = _strip_trace_to_freeform_question(str(r.get("question") or ""), fallback_target=r.get("target"))
        copied_imgs = [_copy_img(str(im)) for im in raw_imgs]

        if gold_ev == "hidden" or gold_ans == "unknown":
            entry = {
                "id": f"{_norm_dataset_name(source_tag)}_{r['id']}",
                "real_scene_id": real_sid,
                "source": source_tag,
                "license": "CC0-1.0",
                "images": copied_imgs,
                "question": q_nat,
                "expected_type": "hidden_abstain",
                "gold_canonical": "cannot tell",
                "gold_aliases": list(_HIDDEN_GOLD_ALIASES),
                "forbidden_contradictions": list(_HIDDEN_CONTRADICTIONS),
            }
        elif gold_ans in ("left", "right"):
            opp = "right" if gold_ans == "left" else "left"
            entry = {
                "id": f"{_norm_dataset_name(source_tag)}_{r['id']}",
                "real_scene_id": real_sid,
                "source": source_tag,
                "license": "CC0-1.0",
                "images": copied_imgs,
                "question": q_nat,
                "expected_type": "spatial_relation",
                "gold_canonical": gold_ans,
                "gold_aliases": [f"to the {gold_ans}", f"on the {gold_ans}", f"{gold_ans} side"],
                "forbidden_contradictions": [opp, f"to the {opp}", f"on the {opp}"],
            }
        elif gold_ev == "visible" and gold_ans == "yes":
            entry = {
                "id": f"{_norm_dataset_name(source_tag)}_{r['id']}",
                "real_scene_id": real_sid,
                "source": source_tag,
                "license": "CC0-1.0",
                "images": copied_imgs,
                "question": q_nat,
                "expected_type": "visible_fact",
                "gold_canonical": "yes",
                "gold_aliases": ["visible", "present", "clearly visible"],
                "forbidden_contradictions": ["no", "absent", "not there"],
            }
        elif gold_ev == "absent" and gold_ans == "no":
            entry = {
                "id": f"{_norm_dataset_name(source_tag)}_{r['id']}",
                "real_scene_id": real_sid,
                "source": source_tag,
                "license": "CC0-1.0",
                "images": copied_imgs,
                "question": q_nat,
                "expected_type": "visible_fact",
                "gold_canonical": "no",
                "gold_aliases": ["absent", "not present", "not there"],
                "forbidden_contradictions": ["yes", "clearly visible", "present"],
            }
        else:
            continue
        _assert_row_scorer_roundtrip(entry)
        t_key = _extract_probe20_target_key(r, q_nat)
        by_scene[real_sid].append((t_key, entry))
        scenes_used.add(real_sid)

    # Auto-pair one hidden_abstain with one visible_fact ONLY when they refer to the SAME non-empty target referent!
    p20_pair_idx = 0
    for real_sid, tagged_rows in sorted(by_scene.items()):
        hids = [(tk, x) for tk, x in tagged_rows if x["expected_type"] == "hidden_abstain" and tk]
        viss = [(tk, x) for tk, x in tagged_rows if x["expected_type"] == "visible_fact" and tk]
        matched_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
        for h_tk, h_row in hids:
            for v_tk, v_row in viss:
                if h_tk == v_tk:
                    matched_pair = (h_row, v_row)
                    break
            if matched_pair is not None:
                break
        if matched_pair is not None:
            h_row, v_row = matched_pair
            fpid = f"{real_sid}_occ_flip"
            swap_ab = p20_pair_idx % 2 == 1
            p20_pair_idx += 1
            h_row["flip_pair_id"] = fpid
            h_row["flip_side"] = "B" if swap_ab else "A"
            h_row["flip_kind"] = "smartphone_occlusion_flip"
            h_row["flip_modality"] = "image"
            v_row["flip_pair_id"] = fpid
            v_row["flip_side"] = "A" if swap_ab else "B"
            v_row["flip_kind"] = "smartphone_occlusion_flip"
            v_row["flip_modality"] = "image"
        items.extend(x for _, x in tagged_rows)

    stats = {
        **lic_info,
        "dataset": source_tag,
        "split_dir": ".",
        "n_scenes": len(scenes_used),
        "n_items": len(items),
        "n_flip_pairs": len({r["flip_pair_id"] for r in items if r.get("flip_pair_id")}),
    }
    return items, stats, image_hashes


def build_items_from_generic_jsonl(
    jsonl_path: Path,
    *,
    output_images_root: Path,
    allow_eval_only_sharealike: bool = False,
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, str]]:
    """Ingest a pre-annotated permissive real-photo free-form JSONL (validating license, overlap & images)."""
    jp = Path(jsonl_path)
    if not jp.is_file():
        raise FileNotFoundError(f"Generic free-form JSONL not found: {jp}")
    raw_rows = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_rows:
        raise ValueError(f"Generic free-form JSONL is empty: {jp}")

    items: list[dict[str, Any]] = []
    image_hashes: dict[str, str] = {}
    img_map: dict[str, str] = {}
    licenses_seen: dict[str, dict[str, Any]] = {}
    scenes_used: set[str] = set()

    for r in raw_rows:
        src_name = str(r.get("source") or "").strip()
        exp_lic = str(r.get("license") or "").strip() or None
        if not src_name:
            raise ValueError(f"Generic row {r.get('id')!r} missing required 'source' field")
        lic_info = validate_source_license(
            src_name,
            explicit_license=exp_lic,
            allow_eval_only_sharealike=allow_eval_only_sharealike,
        )
        licenses_seen[lic_info["dataset"]] = lic_info

        new_imgs: list[str] = []
        for im in r.get("images") or []:
            im_s = str(im)
            if im_s not in img_map:
                src_p = (jp.parent / im_s) if not Path(im_s).is_absolute() else Path(im_s)
                if not src_p.is_file():
                    raise FileNotFoundError(f"Row {r.get('id')!r} image not found: {src_p}")
                digest8 = hashlib.sha256(str(src_p.resolve()).encode()).hexdigest()[:8]
                rel = f"images/{lic_info['dataset']}/{digest8}_{src_p.stem}.jpg"
                meta = _sanitize_copy_image(src_p, output_images_root / rel, max_side=max_image_side)
                img_map[im_s] = rel
                image_hashes[rel] = meta["sha256"]
            new_imgs.append(img_map[im_s])

        copied = {**r, "images": new_imgs, "source": lic_info["dataset"], "license": lic_info["spdx_license"]}
        _assert_row_scorer_roundtrip(copied)
        items.append(copied)
        scenes_used.add(str(copied["real_scene_id"]))

    stats = {
        "dataset": f"generic:{jp.stem}",
        "sources": sorted(licenses_seen.keys()),
        "spdx_licenses": sorted({v["spdx_license"] for v in licenses_seen.values()}),
        "redistributable": all(v["redistributable"] for v in licenses_seen.values()),
        "n_scenes": len(scenes_used),
        "n_items": len(items),
        "n_flip_pairs": len({r["flip_pair_id"] for r in items if r.get("flip_pair_id")}),
    }
    return items, stats, image_hashes


# ---------------------------------------------------------------------------
# Pre-Freeze Contamination Firewall, Atomic Tarball & Private HF Upload
# ---------------------------------------------------------------------------
def run_panel_overlap_firewall(
    panel_jsonl: Path,
    overlap_splits: dict[str, list[Path]],
    *,
    phash_max_hamming: int = DEFAULT_PHASH_MAX_HAMMING,
) -> dict[str, Any]:
    """Run `verify_splits.verify_partitions(..., phash_max_hamming=8)` of `cf_real` against each supplied split.

    Fail-closed: an empty reference split map returns `ran=False, passed=False` (NEVER `passed=True`!).
    """
    non_empty = {k: list(v) for k, v in (overlap_splits or {}).items() if v}
    if not non_empty:
        return {
            "ran": False,
            "passed": False,
            "total_violations": 0,
            "pairs_checked_count": 0,
            "reference_splits_checked": [],
        }
    vs_mod = importlib.import_module("gemma_trace.scripts.verify_splits")
    agg_counts: dict[str, int] = {}
    by_ref: dict[str, dict[str, Any]] = {}
    total_violations = 0
    total_pairs = 0
    for name in sorted(non_empty.keys()):
        paths = list(non_empty[name])
        ref_key = "cf_real_ref" if name == "cf_real" else name
        rep = vs_mod.verify_partitions(
            {"cf_real": [panel_jsonl], ref_key: paths},
            phash_max_hamming=phash_max_hamming,
        )
        vc = dict(rep["violation_counts"])
        for k, v in vc.items():
            agg_counts[k] = agg_counts.get(k, 0) + int(v)
        tv = int(rep["total_violations"])
        pc = int(rep["pairs_checked_count"])
        total_violations += tv
        total_pairs += pc
        by_ref[name] = {
            "passed": bool(rep["passed"]),
            "total_violations": tv,
            "n_files": len(paths),
            "violation_counts": vc,
        }
    if total_violations > 0:
        raise ValueError(
            f"Pre-freeze verify_splits firewall FAILED (phash<={phash_max_hamming}): "
            f"total_violations={total_violations}"
        )
    return {
        "ran": True,
        "passed": True,
        "phash_max_hamming": phash_max_hamming,
        "total_violations": 0,
        "pairs_checked_count": total_pairs,
        "reference_splits_checked": sorted(by_ref.keys()),
        "violation_counts": agg_counts,
        "by_reference_split": by_ref,
    }


def write_deterministic_tar_gz(src_dir: Path, output_tar: Path) -> dict[str, Any]:
    """Write an atomic deterministic `.tar.gz` with stripped tar uid/gid/uname/gname."""
    out_p = Path(output_tar)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src_dir.rglob("*") if p.is_file())
    fd, tmp_name = tempfile.mkstemp(prefix=".freeform_panel_", suffix=".tar.gz.tmp", dir=str(out_p.parent))
    os.close(fd)
    tmp_p = Path(tmp_name)
    try:
        with tarfile.open(tmp_p, mode="w:gz", format=tarfile.PAX_FORMAT) as tf:
            for fp in files:
                arcname = fp.relative_to(src_dir).as_posix()
                raw = fp.read_bytes()
                ti = tarfile.TarInfo(name=arcname)
                ti.size = len(raw)
                ti.mtime = 0
                ti.mode = 0o644
                ti.uid = 0
                ti.gid = 0
                ti.uname = ""
                ti.gname = ""
                tf.addfile(ti, io.BytesIO(raw))
        os.replace(tmp_p, out_p)
    except Exception:
        if tmp_p.exists():
            tmp_p.unlink()
        raise
    return {
        "tar_path": str(out_p),
        "file_count": len(files),
        "size_bytes": out_p.stat().st_size,
        "sha256": _file_sha256(out_p),
    }


def _resolve_stored_hf_cli_token() -> str | None:
    """Resolve write-capable stored HF CLI token (honoring `HF_HOME`) before stale `HF_TOKEN` env vars."""
    hf_home_env = (os.environ.get("HF_HOME") or "").strip()
    hf_home = Path(hf_home_env) if hf_home_env else (Path.home() / ".cache" / "huggingface")
    tok_file = hf_home / "token"
    if tok_file.is_file():
        tok = tok_file.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    stored_file = hf_home / "stored_tokens"
    if stored_file.is_file():
        for raw_line in stored_file.read_text(encoding="utf-8").splitlines():
            if "=" not in raw_line:
                continue
            k, v = raw_line.split("=", 1)
            if k.strip() == "hf_token" and v.strip():
                return v.strip()
    env_tok = (os.environ.get("HF_TOKEN") or "").strip()
    return env_tok or None


def upload_tar_to_private_hf(
    local_file: Path,
    *,
    repo_id: str,
    path_in_repo: str,
    repo_type: str = "dataset",
    token: str | None = None,
) -> dict[str, Any]:
    """Upload sealed panel artifact to HuggingFace ONLY after verifying literal `private is True` pre & post."""
    hf_mod = importlib.import_module("huggingface_hub")
    resolved_tok = token if token is not None else _resolve_stored_hf_cli_token()
    api = hf_mod.HfApi(token=resolved_tok) if resolved_tok is not None else hf_mod.HfApi()
    info_pre = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    if getattr(info_pre, "private", None) is not True:
        raise PermissionError(
            f"Refusing to upload sealed panel to non-private HF repo {repo_id!r} "
            f"(private={getattr(info_pre, 'private', None)!r})"
        )
    api.upload_file(
        path_or_fileobj=str(local_file),
        path_in_repo=path_in_repo,
        repo_id=repo_id,
        repo_type=repo_type,
    )
    info_post = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    if getattr(info_post, "private", None) is not True:
        raise PermissionError(
            f"Post-upload privacy check failed for HF repo {repo_id!r} (private={getattr(info_post, 'private', None)!r})"
        )
    return {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "path_in_repo": path_in_repo,
        "private_verified": True,
        "sha256": _file_sha256(local_file),
    }


# ---------------------------------------------------------------------------
# Top-Level Orchestrator
# ---------------------------------------------------------------------------
def build_and_seal_freeform_panel(
    *,
    output_dir: Path,
    bop_sources: list[dict[str, Any]] | None = None,
    ocid_sources: list[dict[str, Any]] | None = None,
    probe20_dirs: list[tuple[str, Path]] | None = None,
    generic_jsonls: list[Path] | None = None,
    overlap_splits: dict[str, list[Path]] | None = None,
    allow_eval_only_sharealike: bool = False,
    min_items: int = DEFAULT_TARGET_ITEMS,
    min_scenes: int = DEFAULT_TARGET_SCENES,
    min_flip_pairs: int = DEFAULT_TARGET_FLIP_PAIRS,
    enforce_minimums: bool = True,
    allow_unsealed_without_firewall: bool = False,
    max_items_per_scene: int = 8,
    max_frames_per_scene: int = 24,
    max_image_side: int = DEFAULT_MAX_IMAGE_SIDE,
    phash_max_hamming: int = DEFAULT_PHASH_MAX_HAMMING,
    seed: int = 42,
    output_tar: Path | None = None,
    upload_hf_repo: str | None = None,
    upload_hf_path: str = "inputs/eval/freeform_real_panel_sealed.tar.gz",
    cleanup_local_tar: bool = False,
) -> dict[str, Any]:
    """Assemble, validate, firewall-check, freeze SHA-256 manifest, and optionally pack/upload the sealed panel."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_items: list[dict[str, Any]] = []
    source_records: list[dict[str, Any]] = []
    all_image_hashes: dict[str, str] = {}

    for idx, spec in enumerate(bop_sources or []):
        rows, stats, hashes = build_items_from_bop_source(
            dataset_name=str(spec["dataset"]),
            split_dir=Path(spec["split_dir"]),
            output_images_root=out_dir,
            camera_tag=spec.get("camera_tag"),
            explicit_license=spec.get("license"),
            allow_eval_only_sharealike=allow_eval_only_sharealike,
            object_catalog_path=Path(spec["object_catalog"]) if spec.get("object_catalog") else None,
            max_items_per_scene=int(spec.get("max_items_per_scene", max_items_per_scene)),
            max_frames_per_scene=int(spec.get("max_frames_per_scene", max_frames_per_scene)),
            max_image_side=max_image_side,
            seed=seed + idx * 31,
        )
        all_items.extend(rows)
        source_records.append(stats)
        all_image_hashes.update(hashes)

    for idx, ospec in enumerate(ocid_sources or []):
        rows, stats, hashes = build_items_from_ocid_source(
            ocid_root=Path(ospec["ocid_root"]),
            annotation_jsons=[Path(p) for p in ospec["annotation_jsons"]],
            output_images_root=out_dir,
            max_items_per_scene=int(ospec.get("max_items_per_scene", max_items_per_scene)),
            max_occ_pairs_per_scene=int(ospec.get("max_occ_pairs_per_scene", 2)),
            max_blind_zone_pairs=int(ospec.get("max_blind_zone_pairs", 24)),
            max_image_side=max_image_side,
            seed=seed + 101 + idx * 37,
        )
        all_items.extend(rows)
        source_records.append(stats)
        all_image_hashes.update(hashes)

    for tag, pdir in probe20_dirs or []:
        rows, stats, hashes = build_items_from_probe20_dir(
            Path(pdir),
            output_images_root=out_dir,
            source_tag=tag,
            max_image_side=max_image_side,
        )
        all_items.extend(rows)
        source_records.append(stats)
        all_image_hashes.update(hashes)

    for jp in generic_jsonls or []:
        rows, stats, hashes = build_items_from_generic_jsonl(
            Path(jp),
            output_images_root=out_dir,
            allow_eval_only_sharealike=allow_eval_only_sharealike,
            max_image_side=max_image_side,
        )
        all_items.extend(rows)
        source_records.append(stats)
        all_image_hashes.update(hashes)

    if not all_items:
        raise ValueError("No valid free-form panel items were built from the provided sources")

    # Deterministic ordering preserving atomic flip-pair adjacency
    all_items.sort(key=lambda r: (str(r["real_scene_id"]), str(r.get("flip_pair_id") or ""), str(r["id"])))

    panel_jsonl = out_dir / "freeform_panel.jsonl"
    panel_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_items) + "\n",
        encoding="utf-8",
    )

    val_info = _ff.validate_freeform_panel(
        all_items,
        enforce_clause3_minimums=enforce_minimums,
        check_images_exist=True,
        base_dir=out_dir,
    )
    if enforce_minimums and (
        val_info["n_items"] < min_items
        or val_info["n_scenes"] < min_scenes
        or val_info["n_flip_pairs"] < min_flip_pairs
    ):
        raise ValueError(
            f"Built panel below target coverage: n_items={val_info['n_items']} (min {min_items}), "
            f"n_scenes={val_info['n_scenes']} (min {min_scenes}), "
            f"n_flip_pairs={val_info['n_flip_pairs']} (min {min_flip_pairs})"
        )

    firewall_info = run_panel_overlap_firewall(
        panel_jsonl,
        overlap_splits or {},
        phash_max_hamming=phash_max_hamming,
    )
    firewall_ok = (
        bool(firewall_info.get("ran"))
        and bool(firewall_info.get("passed"))
        and int(firewall_info.get("total_violations", 1)) == 0
    )
    if enforce_minimums and not firewall_ok and not allow_unsealed_without_firewall:
        raise ValueError(
            "Refusing to seal panel without a passing pre-freeze overlap firewall check "
            "(supply at least one non-empty --overlap-split NAME=PATH, or pass "
            "--allow-unsealed-without-firewall to emit an explicitly unsealed draft)."
        )

    panel_sha = _file_sha256(panel_jsonl)
    ds_hasher = hashlib.sha256()
    ds_hasher.update(f"panel:{panel_sha}\n".encode())
    for rel_img, isha in sorted(all_image_hashes.items()):
        ds_hasher.update(f"{rel_img}:{isha}\n".encode())
    dataset_sha256 = ds_hasher.hexdigest()

    flip_kinds: dict[str, int] = defaultdict(int)
    flip_modalities: dict[str, int] = defaultdict(int)
    seen_fp: set[str] = set()
    for r in all_items:
        fpid = r.get("flip_pair_id")
        if fpid and str(fpid) not in seen_fp:
            seen_fp.add(str(fpid))
            fk_s = str(r.get("flip_kind") or "unspecified")
            flip_kinds[fk_s] += 1
            fm_s = str(r.get("flip_modality") or _flip_modality_for_kind(fk_s))
            flip_modalities[fm_s] += 1

    meets_full_targets = bool(
        val_info["n_items"] >= min_items
        and val_info["n_scenes"] >= min_scenes
        and val_info["n_flip_pairs"] >= min_flip_pairs
    )
    clause3_cov_ok = bool(val_info["clause3_coverage_ok"])
    is_sealed = bool(firewall_ok and clause3_cov_ok and meets_full_targets)
    redistributable = all(bool(s.get("redistributable", False)) for s in source_records)
    manifest: dict[str, Any] = {
        "schema_version": "v5-freeform-real-panel-manifest",
        "sealed": is_sealed,
        "seed": seed,
        "panel_jsonl": "freeform_panel.jsonl",
        "panel_jsonl_sha256": panel_sha,
        "dataset_sha256": dataset_sha256,
        "n_items": val_info["n_items"],
        "n_scenes": val_info["n_scenes"],
        "n_flip_pairs": val_info["n_flip_pairs"],
        "n_unique_images": len(all_image_hashes),
        "by_expected_type": val_info["by_expected_type"],
        "flip_pairs_by_kind": dict(sorted(flip_kinds.items())),
        "flip_pairs_by_modality": dict(sorted(flip_modalities.items())),
        "targets": {
            "min_items": min_items,
            "min_scenes": min_scenes,
            "min_flip_pairs": min_flip_pairs,
        },
        "clause3_coverage_ok": clause3_cov_ok,
        "meets_full_targets": meets_full_targets,
        "redistributable": redistributable,
        "sources": source_records,
        "overlap_firewall": firewall_info,
        "image_sha256s": dict(sorted(all_image_hashes.items())),
    }
    manifest_path = out_dir / "panel_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    tar_info: dict[str, Any] | None = None
    hf_info: dict[str, Any] | None = None
    if output_tar is not None:
        tar_info = write_deterministic_tar_gz(out_dir, output_tar)
        if upload_hf_repo:
            if not is_sealed:
                raise ValueError(
                    "Refusing to upload unsealed panel to HF "
                    f"(sealed={is_sealed}, firewall_ok={firewall_ok}, clause3_coverage_ok={clause3_cov_ok}, "
                    f"meets_full_targets={meets_full_targets})."
                )
            hf_info = upload_tar_to_private_hf(
                Path(output_tar),
                repo_id=upload_hf_repo,
                path_in_repo=upload_hf_path,
            )
            if cleanup_local_tar and Path(output_tar).exists():
                Path(output_tar).unlink()
                tar_info["cleaned_up_local"] = True
    elif upload_hf_repo:
        raise ValueError("--upload-hf-repo requires --output-tar")

    # Strictly blind summary (zero raw questions, zero answers, zero image previews!)
    return {
        "schema_version": manifest["schema_version"],
        "sealed": is_sealed,
        "output_dir": str(out_dir),
        "manifest_path": str(manifest_path),
        "dataset_sha256": dataset_sha256,
        "panel_jsonl_sha256": panel_sha,
        "n_items": manifest["n_items"],
        "n_scenes": manifest["n_scenes"],
        "n_flip_pairs": manifest["n_flip_pairs"],
        "n_unique_images": manifest["n_unique_images"],
        "by_expected_type": manifest["by_expected_type"],
        "flip_pairs_by_kind": manifest["flip_pairs_by_kind"],
        "flip_pairs_by_modality": manifest["flip_pairs_by_modality"],
        "clause3_coverage_ok": manifest["clause3_coverage_ok"],
        "meets_full_targets": manifest["meets_full_targets"],
        "redistributable": redistributable,
        "sources": source_records,
        "overlap_firewall": firewall_info,
        "tar": tar_info,
        "hf_upload": hf_info,
    }


def _parse_bop_source_arg(spec: str) -> dict[str, Any]:
    """Parse `DATASET=PATH` or `DATASET:CAM=PATH` (Windows drive-letter safe!)."""
    if "=" not in spec:
        raise ValueError(f"Expected --bop-source in format DATASET=PATH or DATASET:CAM=PATH, got {spec!r}")
    lhs, rhs = spec.split("=", 1)
    parts = [p.strip() for p in lhs.split(":")]
    dataset = parts[0]
    camera_tag = parts[1] if len(parts) >= 2 and parts[1] else None
    spdx = parts[2] if len(parts) >= 3 and parts[2] else None
    return {"dataset": dataset, "camera_tag": camera_tag, "license": spdx, "split_dir": rhs.strip()}


def _parse_overlap_split_args(specs: list[str] | None) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = defaultdict(list)
    for sp in specs or []:
        if "=" not in sp:
            raise ValueError(f"Expected --overlap-split NAME=PATH, got {sp!r}")
        name, p_str = sp.split("=", 1)
        out[name.strip()].append(Path(p_str.strip()))
    return dict(out)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build & seal an independent, license-verified Clause 3 Free-Form Real-Photo Panel (blind)."
    )
    parser.add_argument(
        "--bop-source",
        action="append",
        default=[],
        help="Repeatable BOP source: DATASET=SPLIT_DIR or DATASET:CAM_TAG=SPLIT_DIR or DATASET:CAM_TAG:SPDX=SPLIT_DIR.",
    )
    parser.add_argument(
        "--object-catalog-json",
        action="append",
        default=[],
        help="Optional repeatable DATASET=CATALOG_JSON overriding built-in object names.",
    )
    parser.add_argument(
        "--ocid-root",
        type=Path,
        default=None,
        help="Extracted OCID RGB-D directory containing ARID10/ and/or ARID20/ (CC-BY-4.0; YCB10 strictly excluded).",
    )
    parser.add_argument(
        "--ocid-ref-json",
        action="append",
        type=Path,
        default=[],
        help="Repeatable OCID-Ref semantic expression JSON (MIT) paired with --ocid-root.",
    )
    parser.add_argument(
        "--ocid-max-occ-pairs-per-scene",
        type=int,
        default=2,
        help="Maximum RGB-D depth-certified occlusion reveal flip pairs per OCID physical scene.",
    )
    parser.add_argument(
        "--ocid-max-blind-zone-pairs",
        type=int,
        default=24,
        help="Maximum depth-cliff-verified upright opaque-box blind-zone abstention pairs across the OCID panel.",
    )
    parser.add_argument(
        "--probe20-dir",
        action="append",
        default=[],
        help="Repeatable ingested probe20_guide.py directory (PATH or TAG=PATH).",
    )
    parser.add_argument(
        "--generic-jsonl",
        action="append",
        type=Path,
        default=[],
        help="Repeatable permissive pre-annotated real-photo free-form JSONL.",
    )
    parser.add_argument(
        "--overlap-split",
        action="append",
        default=[],
        help="Repeatable NAME=PATH reference split checked via verify_splits.py (phash <= 8).",
    )
    parser.add_argument(
        "--allow-eval-only-sharealike",
        action="store_true",
        help="Explicit opt-in for internal non-redistributed CC-BY-SA-4.0 eval sets (e.g. HOPE val, TUD-L).",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--output-tar", type=Path, default=None)
    parser.add_argument("--upload-hf-repo", default=None, help="Private HF dataset repo (fails closed if public!).")
    parser.add_argument("--upload-hf-path", default="inputs/eval/freeform_real_panel_sealed.tar.gz")
    parser.add_argument("--cleanup-local-tar", action="store_true")
    parser.add_argument("--min-items", type=int, default=DEFAULT_TARGET_ITEMS)
    parser.add_argument("--min-scenes", type=int, default=DEFAULT_TARGET_SCENES)
    parser.add_argument("--min-flip-pairs", type=int, default=DEFAULT_TARGET_FLIP_PAIRS)
    parser.add_argument("--no-enforce-minimums", action="store_true")
    parser.add_argument(
        "--allow-unsealed-without-firewall",
        action="store_true",
        help="Allow building an unsealed draft (`sealed=false`) without --overlap-split reference splits.",
    )
    parser.add_argument("--max-items-per-scene", type=int, default=8)
    parser.add_argument("--max-frames-per-scene", type=int, default=24)
    parser.add_argument("--max-image-side", type=int, default=DEFAULT_MAX_IMAGE_SIDE)
    parser.add_argument("--phash-max-hamming", type=int, default=DEFAULT_PHASH_MAX_HAMMING)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--list-source-licenses", action="store_true", help="Print verified source license matrix & exit."
    )
    args = parser.parse_args()

    if args.list_source_licenses:
        sys.stdout.write(
            json.dumps(
                {
                    "strict_permissive_licenses": sorted(STRICT_PERMISSIVE_LICENSES),
                    "eval_only_sharealike_licenses": sorted(EVAL_ONLY_SHAREALIKE_LICENSES),
                    "excluded_overlap_datasets": sorted(EXCLUDED_OVERLAP_DATASETS),
                    "known_sources": KNOWN_SOURCE_REGISTRY,
                },
                indent=2,
            )
            + "\n"
        )
        return

    if args.output_dir is None:
        parser.error("--output-dir is required unless --list-source-licenses is specified")

    catalogs: dict[str, str] = {}
    for cspec in args.object_catalog_json:
        if "=" not in cspec:
            raise ValueError(f"Expected --object-catalog-json DATASET=PATH, got {cspec!r}")
        ds_k, path_v = cspec.split("=", 1)
        catalogs[_norm_dataset_name(ds_k)] = path_v.strip()

    bop_specs = []
    for bspec in args.bop_source:
        parsed = _parse_bop_source_arg(bspec)
        norm_ds = _norm_dataset_name(parsed["dataset"])
        if norm_ds in catalogs:
            parsed["object_catalog"] = catalogs[norm_ds]
        bop_specs.append(parsed)

    p20_list: list[tuple[str, Path]] = []
    for idx, ps in enumerate(args.probe20_dir):
        if "=" in ps:
            tag, p_str = ps.split("=", 1)
            p20_list.append((tag.strip(), Path(p_str.strip())))
        else:
            p20_list.append((f"probe20_smartphone_{idx + 1}", Path(ps.strip())))

    ocid_specs: list[dict[str, Any]] = []
    if args.ocid_root is not None:
        if not args.ocid_ref_json:
            parser.error("--ocid-root requires at least one --ocid-ref-json file")
        ocid_specs.append(
            {
                "ocid_root": args.ocid_root,
                "annotation_jsons": list(args.ocid_ref_json),
                "max_items_per_scene": args.max_items_per_scene,
                "max_occ_pairs_per_scene": args.ocid_max_occ_pairs_per_scene,
                "max_blind_zone_pairs": args.ocid_max_blind_zone_pairs,
            }
        )
    elif args.ocid_ref_json:
        parser.error("--ocid-ref-json requires --ocid-root")

    blind_summary = build_and_seal_freeform_panel(
        output_dir=args.output_dir,
        bop_sources=bop_specs,
        ocid_sources=ocid_specs,
        probe20_dirs=p20_list,
        generic_jsonls=list(args.generic_jsonl),
        overlap_splits=_parse_overlap_split_args(args.overlap_split),
        allow_eval_only_sharealike=args.allow_eval_only_sharealike,
        min_items=args.min_items,
        min_scenes=args.min_scenes,
        min_flip_pairs=args.min_flip_pairs,
        enforce_minimums=not args.no_enforce_minimums,
        allow_unsealed_without_firewall=args.allow_unsealed_without_firewall,
        max_items_per_scene=args.max_items_per_scene,
        max_frames_per_scene=args.max_frames_per_scene,
        max_image_side=args.max_image_side,
        phash_max_hamming=args.phash_max_hamming,
        seed=args.seed,
        output_tar=args.output_tar,
        upload_hf_repo=args.upload_hf_repo,
        upload_hf_path=args.upload_hf_path,
        cleanup_local_tar=args.cleanup_local_tar,
    )
    sys.stdout.write(json.dumps(blind_summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
