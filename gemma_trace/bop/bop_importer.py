#!/usr/bin/env python3
"""Shared Engine B BOP Real-3D Importer for TRACE-Factory v5 & TRACE-CF-Bench.

Supports all three permissive non-ShareAlike real 3D BOP datasets through ONE clean codebase:
  1. Train Real Anchor (`Arm H` ONLY): `bop-benchmark/hb` (CC0-1.0) + `bop-benchmark/lm` (CC-BY-4.0),
     routed 100% into answerable forced-choice `mcq_bare` (`include_abstention_option=False`) for T2 & T3.
  2. Real-Val (`T-LESS`): `bop-benchmark/tless` (CC-BY-4.0), generating T1 (Inspect, depth-supported real
     occlusion + visible answerable across matched scenes), T2 (Inspect + mcq_bare, matched 35-45 deg
     baselines), T3 (directed-anchor "standing at A facing B", balanced observer == camera vs != camera),
     plus self-contained HTML+PNG contact sheet and frozen Hour-6 `real_val_qualification.json`.
  3. Sealed `TRACE-CF-Real` (`YCB-V`): `bop-benchmark/ycbv` (`ycbv_test_bop19.zip`, MIT, 12 real videos;
     strictly excludes synthetic YCB-V train), building up to 36 counterfactual bundles across 12 video
     clusters (T1, T2, T3, and restricted-menu Next-View where >= 2 feasible alternatives + non-resolving
     control exist in the same video) using exact human-readable YCB-V household object names.

CRITICAL ANTI-TRAP:
  This module NEVER reads `test_targets_bop19.json` (which pre-filters `visib_fract >= 0.10` and yields
  0 hidden instances). Every scene is enumerated directly from `scene_gt.json`, `scene_gt_info.json`,
  `scene_camera.json`, `rgb/`, `depth/`, optional `mask_visib/`, and 3D CAD `.ply` meshes.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import io
import json
import math
import random
import struct
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageOps

# ---------------------------------------------------------------------------
# Dataset Registry, Licenses, & Locked v5 Thresholds
# ---------------------------------------------------------------------------

ALLOWED_BOP_DATASETS: frozenset[str] = frozenset({"hb", "lm", "tless", "ycbv"})
FORBIDDEN_BOP_DATASETS: frozenset[str] = frozenset(
    {
        "lmo",
        "tudl",
        "hope",
        "tyol",
        "coco",
        "mscoco",
        "scannet",
        "ade20k",
        "visualgenome",
        "hssd",
        "arkitscenes",
        "dl3dv",
        "objectron",
    }
)
BOP_DATASET_LICENSES: dict[str, str] = {
    "hb": "CC0-1.0",
    "lm": "CC-BY-4.0",
    "tless": "CC-BY-4.0",
    "ycbv": "MIT",
}
BOP_HF_REPOS: dict[str, str] = {
    "hb": "bop-benchmark/hb",
    "lm": "bop-benchmark/lm",
    "tless": "bop-benchmark/tless",
    "ycbv": "bop-benchmark/ycbv",
}

BOP_BENCHMARK_CITATION: str = (
    "Hodan et al., 'BOP: Benchmark for 6D Object Pose Estimation', ECCV 2018 (https://bop.felk.cvut.cz/datasets/)."
)

# Exact per-component upstream license & attribution metadata (verified against BOP + HuggingFace cards).
BOP_DATASET_ATTRIBUTION: dict[str, dict[str, Any]] = {
    "hb": {
        "dataset": "hb",
        "full_name": "HomebrewedDB (HB)",
        "spdx_license": "CC0-1.0",
        "license_name": "Creative Commons Zero v1.0 Universal (Public Domain Dedication)",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "share_alike": False,
        "non_commercial": False,
        "attribution_required": False,
        "upstream_hf_repo": "https://huggingface.co/datasets/bop-benchmark/hb",
        "upstream_bop_url": "https://bop.felk.cvut.cz/datasets/#HB",
        "authors": "Roman Kaskman, Sergey Zakharov, Ivan Shugurov, Slobodan Ilic (TUM & Siemens)",
        "venue_year": "ICCVW 2019",
        "citation": (
            "Kaskman et al., 'HomebrewedDB: RGB-D Dataset for 6D Pose Estimation of 3D Objects', ICCVW 2019."
        ),
        "bop_citation": BOP_BENCHMARK_CITATION,
        "sensors": ["PrimeSense Carmine 1.09", "Microsoft Kinect v2"],
        "archives_used_default": ["hb_base.zip", "hb_models.zip", "hb_val_primesense.zip"],
        "object_count": 33,
        "notes": (
            "13 validation scenes (val_primesense/val_kinect), 33 independently reconstructed 3D objects "
            "(17 toy, 8 household, 8 industry). Released under CC0-1.0 on BOP / bop-benchmark/hb."
        ),
    },
    "lm": {
        "dataset": "lm",
        "full_name": "LINEMOD (LM)",
        "spdx_license": "CC-BY-4.0",
        "license_name": "Creative Commons Attribution 4.0 International",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "share_alike": False,
        "non_commercial": False,
        "attribution_required": True,
        "upstream_hf_repo": "https://huggingface.co/datasets/bop-benchmark/lm",
        "upstream_bop_url": "https://bop.felk.cvut.cz/datasets/#LM",
        "authors": (
            "Stefan Hinterstoisser, Stefan Holzer, Cedric Cagniart, Slobodan Ilic, "
            "Kurt Konolige, Nassir Navab, Vincent Lepetit (TUM & EPFL)"
        ),
        "venue_year": "ACCV 2012",
        "citation": (
            "Hinterstoisser et al., 'Model Based Training, Detection and Pose Estimation of "
            "Texture-Less 3D Objects in Heavily Cluttered Scenes', ACCV 2012."
        ),
        "bop_citation": BOP_BENCHMARK_CITATION,
        "sensors": ["PrimeSense Carmine / Kinect v1"],
        "archives_used_default": ["lm_base.zip", "lm_models.zip", "lm_test_bop19.zip"],
        "object_count": 15,
        "notes": (
            "15 single-target real cluttered tabletop scenes (15 objects). Requires CC-BY-4.0 attribution; "
            "when combined with HB (CC0-1.0), the composite bundle requires attribution for LM rows."
        ),
    },
    "tless": {
        "dataset": "tless",
        "full_name": "T-LESS",
        "spdx_license": "CC-BY-4.0",
        "license_name": "Creative Commons Attribution 4.0 International",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "share_alike": False,
        "non_commercial": False,
        "attribution_required": True,
        "upstream_hf_repo": "https://huggingface.co/datasets/bop-benchmark/tless",
        "upstream_bop_url": "https://bop.felk.cvut.cz/datasets/#T-LESS",
        "authors": (
            "Tomas Hodan, Pavel Haluza, Stepan Obdrzalek, Jiri Matas, "
            "Manolis Lourakis, Xenophon Zabulis (CTU Prague & FORTH)"
        ),
        "venue_year": "WACV 2017",
        "citation": (
            "Hodan et al., 'T-LESS: An RGB-D Dataset for 6D Pose Estimation of Texture-Less Objects', WACV 2017."
        ),
        "bop_citation": BOP_BENCHMARK_CITATION,
        "sensors": ["PrimeSense Carmine 1.09"],
        "archives_used_default": ["tless_base.zip", "tless_models.zip", "tless_test_primesense_bop19.zip"],
        "object_count": 30,
        "notes": "20 rigid tabletop test scenes of 30 texture-less industry-relevant electrical parts.",
    },
    "ycbv": {
        "dataset": "ycbv",
        "full_name": "YCB-Video (YCB-V)",
        "spdx_license": "MIT",
        "license_name": "MIT License",
        "license_url": "https://opensource.org/licenses/MIT",
        "share_alike": False,
        "non_commercial": False,
        "attribution_required": True,
        "upstream_hf_repo": "https://huggingface.co/datasets/bop-benchmark/ycbv",
        "upstream_bop_url": "https://bop.felk.cvut.cz/datasets/#YCB-V",
        "authors": "Yu Xiang, Tanner Schmidt, Venkatraman Narayanan, Dieter Fox (UW / NVIDIA)",
        "venue_year": "RSS 2018",
        "citation": (
            "Xiang et al., 'PoseCNN: A Convolutional Neural Network for 6D Object Pose Estimation "
            "in Cluttered Scenes', RSS 2018."
        ),
        "bop_citation": BOP_BENCHMARK_CITATION,
        "sensors": ["ASUS Xtion Pro Live / RealSense"],
        "archives_used_default": ["ycbv_base.zip", "ycbv_models.zip", "ycbv_test_bop19.zip"],
        "object_count": 21,
        "notes": "12 sealed real handheld test videos (synthetic YCB-V train splits strictly excluded).",
    },
}

# HomebrewedDB 33-object component taxonomy (17 toy, 8 household, 8 industry).
HB_OBJECT_CATEGORIES: dict[int, str] = {
    1: "toy",
    2: "household",
    3: "toy",
    4: "toy",
    5: "toy",
    6: "household",
    7: "household",
    8: "toy",
    9: "household",
    10: "industry",
    11: "industry",
    12: "industry",
    13: "industry",
    14: "industry",
    15: "industry",
    16: "industry",
    17: "industry",
    18: "household",
    19: "toy",
    20: "toy",
    21: "household",
    22: "toy",
    23: "toy",
    24: "toy",
    25: "toy",
    26: "toy",
    27: "household",
    28: "toy",
    29: "household",
    30: "toy",
    31: "toy",
    32: "toy",
    33: "toy",
}

# Transparent physical-heritage notes for HB objects sharing physical product types with LM / industrial parts.
HB_OBJECT_COMPONENT_NOTES: dict[int, str] = {
    2: "HB-scanned CC0-1.0 mesh; physical category shared with LINEMOD bench vise (obj 2).",
    7: "HB-scanned CC0-1.0 mesh; physical category shared with LINEMOD driller (obj 8).",
    9: "HB-scanned CC0-1.0 mesh; physical category shared with LINEMOD holepuncher (obj 12).",
    21: "HB-scanned CC0-1.0 mesh; physical category shared with LINEMOD phone (obj 15).",
    10: "HB-scanned CC0-1.0 industrial part (not used in T-LESS scene splits).",
    11: "HB-scanned CC0-1.0 industrial part (not used in T-LESS scene splits).",
    12: "HB-scanned CC0-1.0 industrial part (not used in T-LESS scene splits).",
    13: "HB-scanned CC0-1.0 industrial part (not used in T-LESS scene splits).",
    14: "HB-scanned CC0-1.0 industrial part (not used in T-LESS scene splits).",
    15: "HB-scanned CC0-1.0 industrial part (not used in T-LESS scene splits).",
    16: "HB-scanned CC0-1.0 industrial part (not used in T-LESS scene splits).",
    17: "HB-scanned CC0-1.0 industrial part (not used in T-LESS scene splits).",
}

# Required numeric visibility fields in BOP `scene_gt_info.json` (never silently zero-filled when absent!).
REQUIRED_GT_INFO_FIELDS: tuple[str, ...] = (
    "bbox_obj",
    "bbox_visib",
    "px_count_all",
    "px_count_valid",
    "px_count_visib",
    "visib_fract",
)
ULTRA_SLIVER_MAX_VISIB_FRACT: float = 0.05

GEMMA_560_TARGET_W: int = 1344
GEMMA_560_TARGET_H: int = 960
MIN_WITNESS_VISIB_FRACT: float = 0.45
MIN_ANSWERABLE_VISIB_FRACT: float = 0.15
MIN_POST_RESIZE_SIDE_PX: float = 28.0
MIN_NATIVE_FOOTPRINT_PX: int = 400
IN_FRAME_MARGIN_MIN: float = 0.08
IN_FRAME_MARGIN_MAX: float = 0.92
MIN_OCCLUSION_DEPTH_MARGIN_MM: float = 40.0
MIN_OCCLUDED_FOOTPRINT_FRAC: float = 0.85
MIN_VALID_DEPTH_RATIO: float = 0.80
MIN_PLAUSIBLE_DEPTH_MM: float = 100.0
MAX_RIGID_MOTION_MM: float = 30.0

PERTURB_ROT_DEG: float = 2.0
PERTURB_TRANS_MM: float = 15.0
PERTURB_DEPTH_JITTER_MM: float = 15.0
MIN_PERTURBED_DEPTH_MARGIN_MM: float = 10.0

MIN_T3_SAGITTAL_CLEARANCE_DEG: float = 18.0
MIN_T3_PERTURBED_CLEARANCE_DEG: float = 10.0
MIN_T3_LATERAL_MARGIN_MM: float = 50.0
MIN_T3_ANCHOR_SEP_MM: float = 60.0

MATCHED_BASELINE_MIN_DEG: float = 35.0
MATCHED_BASELINE_MAX_DEG: float = 45.0

HOUR6_MIN_SCENES_PER_PRIMARY_TASK: int = 12
HOUR6_MIN_T1_HIDDEN: int = 24
HOUR6_MIN_T1_VISIBLE: int = 24
MIN_HB_LM_DISTINCT_SCENES: int = 10
MAX_YCBV_CF_REAL_BUNDLES: int = 36

MCQ_OPTIONS: tuple[str, ...] = ("A", "B", "C", "D")
MOVE_ACTIONS: tuple[str, ...] = ("left", "right", "above", "behind")

TRACE_INSPECT_FORMAT_INSTRUCTION = (
    "[TRACE Inspect]\n"
    "TRACE Inspect: reply with exact 4 lines:\n"
    "Evidence: visible|hidden|absent\n"
    "Seen: photo1|photo2|none\n"
    "Answer: yes|no|unknown|left|right\n"
    "Next: left|right|above|behind|none"
)
BARE_MCQ_FORMAT_INSTRUCTION = "Option letter only:"
BARE_MCQ_FORMAT_INSTRUCTION_BY_PARTITION: dict[str, str] = {
    "train": BARE_MCQ_FORMAT_INSTRUCTION,
    "real_val": "Choose one letter:",
    "sealed_cf_real": "Select single label:",
}

# ---------------------------------------------------------------------------
# Human-Readable Object Names & Geometry Mappings
# ---------------------------------------------------------------------------

# Exact 21 YCB-V household object names (BOP obj_id 1..21; zero generic IDs).
YCBV_OBJECT_NAMES: dict[int, str] = {
    1: "master chef can",
    2: "cracker box",
    3: "sugar box",
    4: "tomato soup can",
    5: "mustard bottle",
    6: "tuna fish can",
    7: "pudding box",
    8: "gelatin box",
    9: "potted meat can",
    10: "banana",
    11: "pitcher base",
    12: "bleach cleanser",
    13: "bowl",
    14: "mug",
    15: "power drill",
    16: "wood block",
    17: "scissors",
    18: "large marker",
    19: "large clamp",
    20: "extra large clamp",
    21: "foam brick",
}

# Exact 15 LineMOD (`lm`) object names (BOP obj_id 1..15).
LM_OBJECT_NAMES: dict[int, str] = {
    1: "ape figurine",
    2: "bench vise",
    3: "bowl",
    4: "camera",
    5: "watering can",
    6: "cat figurine",
    7: "cup",
    8: "power drill",
    9: "rubber duck",
    10: "egg carton",
    11: "glue bottle",
    12: "hole puncher",
    13: "clothes iron",
    14: "desk lamp",
    15: "telephone",
}

# Unambiguous intrinsic-front local forward axes for LineMOD (`lm`) objects.
LM_INTRINSIC_FRONT_AXES: dict[int, tuple[float, float, float]] = {
    1: (0.0, 1.0, 0.0),  # ape figurine
    4: (0.0, 1.0, 0.0),  # camera
    5: (1.0, 0.0, 0.0),  # watering can spout
    6: (0.0, 1.0, 0.0),  # cat figurine
    8: (1.0, 0.0, 0.0),  # power drill barrel
    9: (1.0, 0.0, 0.0),  # rubber duck beak
    13: (1.0, 0.0, 0.0),  # clothes iron tip
    14: (1.0, 0.0, 0.0),  # desk lamp head
    15: (0.0, 1.0, 0.0),  # telephone
}

# Exact 33 HomebrewedDB (`hb`) object names (BOP obj_id 1..33).
HB_OBJECT_NAMES: dict[int, str] = {
    1: "toy bear",
    2: "bench vise",
    3: "round toy car",
    4: "thin toy cow",
    5: "fat toy cow",
    6: "ceramic mug",
    7: "power drill",
    8: "green toy rabbit",
    9: "hole puncher",
    10: "metal bracket part",
    11: "angled industrial housing",
    12: "cylindrical socket part",
    13: "rectangular switch block",
    14: "wide electrical cover",
    15: "compact valve cap",
    16: "round flange disc",
    17: "stepped connector block",
    18: "jaffa cakes box",
    19: "yellow cartoon figurine",
    20: "spotted toy dog",
    21: "cordless telephone",
    22: "toy rhinoceros",
    23: "brown toy dog",
    24: "industrial gear housing",
    25: "toy sports car",
    26: "toy motorcycle",
    27: "high-heel shoe",
    28: "toy stegosaurus",
    29: "tea box",
    30: "toy triceratops",
    31: "toy baby figurine",
    32: "toy hatchback car",
    33: "yellow toy rabbit",
}

# Unambiguous intrinsic-front local forward axes for oriented HomebrewedDB (`hb`) objects.
HB_INTRINSIC_FRONT_AXES: dict[int, tuple[float, float, float]] = {
    1: (0.0, 1.0, 0.0),  # toy bear
    3: (1.0, 0.0, 0.0),  # round toy car
    4: (1.0, 0.0, 0.0),  # thin toy cow
    5: (1.0, 0.0, 0.0),  # fat toy cow
    7: (1.0, 0.0, 0.0),  # power drill
    8: (0.0, 1.0, 0.0),  # green toy rabbit
    19: (0.0, 1.0, 0.0),  # yellow cartoon figurine
    20: (1.0, 0.0, 0.0),  # spotted toy dog
    21: (0.0, 1.0, 0.0),  # cordless telephone
    22: (1.0, 0.0, 0.0),  # toy rhinoceros
    23: (1.0, 0.0, 0.0),  # brown toy dog
    25: (1.0, 0.0, 0.0),  # toy sports car
    26: (1.0, 0.0, 0.0),  # toy motorcycle
    27: (1.0, 0.0, 0.0),  # high-heel shoe
    28: (1.0, 0.0, 0.0),  # toy stegosaurus
    30: (1.0, 0.0, 0.0),  # toy triceratops
    31: (0.0, 1.0, 0.0),  # toy baby figurine
    32: (1.0, 0.0, 0.0),  # toy hatchback car
    33: (0.0, 1.0, 0.0),  # yellow toy rabbit
}

# T-LESS coarse (legacy 5-class) & fine-grained physical morphology taxonomy calibrated to models_info.json.
TLESS_COARSE_SHAPE_CLASSES: tuple[str, ...] = (
    "cylinder_cap",
    "tall_box",
    "wide_plate",
    "angled_bracket",
    "round_disc",
)

TLESS_DEFAULT_COARSE_SHAPE: dict[int, str] = {
    1: "cylinder_cap",
    2: "cylinder_cap",
    3: "cylinder_cap",
    4: "cylinder_cap",
    5: "tall_box",
    6: "tall_box",
    7: "wide_plate",
    8: "wide_plate",
    9: "angled_bracket",
    10: "angled_bracket",
    11: "cylinder_cap",
    12: "cylinder_cap",
    13: "round_disc",
    14: "round_disc",
    15: "round_disc",
    16: "round_disc",
    17: "cylinder_cap",
    18: "cylinder_cap",
    19: "tall_box",
    20: "tall_box",
    21: "tall_box",
    22: "tall_box",
    23: "wide_plate",
    24: "angled_bracket",
    25: "angled_bracket",
    26: "angled_bracket",
    27: "wide_plate",
    28: "wide_plate",
    29: "wide_plate",
    30: "round_disc",
}

TLESS_SHAPE_REFERENT_NAMES: dict[str, str] = {
    "cylinder_cap": "cylindrical cap part",
    "tall_box": "tall rectangular box part",
    "wide_plate": "wide flat plate part",
    "angled_bracket": "angled bracket part",
    "round_disc": "round flat disc part",
}

# Fine-grained T-LESS physical morphology classes + plain-RGB descriptions + canonical bounding volumes (mm^3).
TLESS_FINE_MORPHOLOGY_CLASSES: tuple[str, ...] = (
    "cylindrical_plug",
    "tall_cylinder_post",
    "small_round_cap",
    "round_dome_cap",
    "ring_flange",
    "round_junction_box",
    "compact_square_socket",
    "tall_double_socket",
    "slotted_block",
    "narrow_terminal_block",
    "twin_port_block",
    "curved_elbow",
    "long_power_strip",
    "t_shaped_connector",
    "notched_switch_box",
    "l_shaped_bracket",
    "flat_wide_plate",
    "cross_square_plate",
    "stepped_housing",
)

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

TLESS_DEFAULT_BBOX_VOLUME_MM3: dict[int, float] = {
    1: 74970.0,
    2: 115681.0,
    3: 140975.0,
    4: 124800.0,
    5: 299868.0,
    6: 248085.0,
    7: 824715.0,
    8: 1175780.0,
    9: 596540.0,
    10: 215227.0,
    11: 176720.0,
    12: 255271.0,
    13: 73600.0,
    14: 126607.0,
    15: 109159.0,
    16: 143730.0,
    17: 698412.0,
    18: 621520.0,
    19: 235505.0,
    20: 294526.0,
    21: 261229.0,
    22: 267304.0,
    23: 528069.0,
    24: 149029.0,
    25: 358963.0,
    26: 358963.0,
    27: 659246.0,
    28: 479172.0,
    29: 500635.0,
    30: 323840.0,
}

TLESS_MAX_CONFLICT_VOLUME_RATIO: float = 1.6

# Partition-disjoint prompt templates (guaranteeing 0 template_id AND 0 word 4-gram collisions in verify_splits.py).
DIRECTED_ANCHOR_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "Imagine standing at the {subject} and facing directly toward the {anchor}: "
        "is the {target} on your left or right?",
        "Picture yourself standing beside the {subject} looking straight ahead toward the {anchor}: "
        "does the {target} sit on your left or right?",
    ),
    "real_val": (
        "Position yourself beside the {subject}, facing straight at the {anchor}: "
        "lies the {target} toward your left flank or right flank?",
        "From an observer point at the {subject} oriented straight at the {anchor}, "
        "falls the {target} leftward or rightward?",
    ),
    "sealed_cf_real": (
        "Assume an observer stance near the {subject} directed straight onto the {anchor}: "
        "appears the {target} leftward versus rightward?",
        "Adopt a viewpoint centered by the {subject} aimed directly onto the {anchor}: "
        "rests the {target} along your personal leftward or rightward side?",
    ),
}

INTRINSIC_FRONT_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "From the {subject}'s own perspective (facing the way its front faces, not the camera), "
        "is the {target} on its left or right?",
        "Standing in the {subject}'s own orientation (subject frame), "
        "which side of the {subject} holds the {target}: left or right?",
    ),
    "real_val": (
        "Relative to the {subject}'s forward heading (excluding screen layout), "
        "falls the {target} leftward or rightward?",
    ),
    "sealed_cf_real": (
        "Following the {subject}'s intrinsic heading (ignoring screen layout), "
        "rests the {target} leftward versus rightward?",
    ),
}

CAMERA_FRAME_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "In this photo from the camera's perspective (viewer left/right), "
        "is the {target} to the left or right of the {anchor}?",
    ),
    "real_val": (
        "Purely by screen layout (viewer-left versus viewer-right), "
        "lies the {target} leftward or rightward beside the {anchor}?",
    ),
    "sealed_cf_real": (
        "By raw image framing alone (viewer-left versus viewer-right), "
        "sits the {target} leftward versus rightward compared with the {anchor}?",
    ),
}

# Additive train-only True-2-View & multi-format concise NL templates (zero 4-gram overlap with val/test!).
TRUE_2VIEW_SWAP_FLIP_TEMPLATES: tuple[str, ...] = (
    "Look at Photo 1 and pick whichever of the {obj_a} or the {obj_b} sits {selector_phrase}; "
    "now locate that chosen item in Photo 2: is it left or right of the {anchor}?",
    "Using Photo 1 first, identify which item between the {obj_a} and the {obj_b} lies {selector_phrase}; "
    "then check Photo 2: does that chosen item sit left or right of the {anchor}?",
)
TRUE_2VIEW_CONSISTENCY_MULTI_TEMPLATES: tuple[str, ...] = (
    "Checking Photo 1 against Photo 2, does the {target} remain on the identical viewer side "
    "(left vs right) of the {anchor}, or did it swap sides?",
    "Track the {target} beside the {anchor} across Photo 1 and Photo 2: "
    "did their horizontal viewer order stay identical or flip?",
)
TRUE_2VIEW_CONSISTENCY_SINGLE_TEMPLATES: tuple[str, ...] = (
    "Checking Photo 1 against Photo 2, does the {target} stay within the identical horizontal half "
    "(left vs right) of the image, or did it switch halves?",
    "Track the {target} across Photo 1 and Photo 2: did its horizontal image half stay identical or flip?",
)
TRUE_2VIEW_OPEN_ABSTAIN_TEMPLATES: tuple[str, ...] = (
    "Inspect this single real photo: can you confirm the {target} directly, "
    "or is it hidden so a camera step is needed?",
    "Looking strictly at this single real photo, do you see the {target} directly, "
    "or should you abstain and shift the camera?",
)

SHORT_ANSWER_SIDE_CUE = "Reply concisely: left or right."
SHORT_ANSWER_CONSISTENCY_CUE = "Reply concisely: same or flipped."
YES_NO_CONSISTENCY_CUE = "Reply concisely: yes (same) or no (flipped)."
YES_NO_PRESENCE_CUE = "Reply concisely (yes/no, or abstain with a move direction if hidden)."

# ---------------------------------------------------------------------------
# Typed Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlyMesh:
    """Loaded 3D CAD mesh in BOP millimeter coordinates."""

    vertices_mm: np.ndarray
    faces: np.ndarray
    source_path: str


@dataclass(frozen=True)
class BopGtInstance:
    """Single object instance entry merged from `scene_gt.json` + `scene_gt_info.json`.

    Missing `scene_gt_info.json` entries or visibility fields are tracked explicitly via
    `has_gt_info` and `missing_info_fields` rather than silently masquerading as `0`-px hidden!
    """

    inst_idx: int
    obj_id: int
    cam_R_m2c: np.ndarray
    cam_t_m2c: np.ndarray
    bbox_obj: tuple[int, int, int, int]
    bbox_visib: tuple[int, int, int, int]
    px_count_all: int
    px_count_valid: int
    px_count_visib: int
    visib_fract: float
    mask_visib_path: Path | None = None
    has_gt_info: bool = True
    missing_info_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class BopFrame:
    """Single calibrated BOP RGB-D frame."""

    scene_id: str
    im_id: int
    cam_K: np.ndarray
    depth_scale: float
    cam_R_w2c: np.ndarray | None
    cam_t_w2c: np.ndarray | None
    rgb_path: Path
    depth_path: Path | None
    width: int
    height: int
    instances: tuple[BopGtInstance, ...]


@dataclass(frozen=True)
class BopScene:
    """Rigid BOP multi-view scene or video sequence."""

    dataset: str
    scene_id: str
    scene_dir: Path
    frames: tuple[BopFrame, ...]


@dataclass(frozen=True)
class OcclusionCertificate:
    """Machine-readable certificate for `certify_bop_real_occlusion`."""

    passed: bool
    observability_tier: str
    reason: str
    scene_id: str
    inst_idx: int
    obj_id: int
    hidden_im_id: int
    witness_im_id: int
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "observability_tier": self.observability_tier,
            "reason": self.reason,
            "scene_id": self.scene_id,
            "inst_idx": self.inst_idx,
            "obj_id": self.obj_id,
            "hidden_im_id": self.hidden_im_id,
            "witness_im_id": self.witness_im_id,
            "metrics": self.metrics,
        }


# ---------------------------------------------------------------------------
# Image, Depth, & PLY CAD Mesh I/O
# ---------------------------------------------------------------------------

_PLY_TYPE_STRUCT: dict[str, tuple[str, int]] = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}

_PLY_TYPE_NP: dict[str, str] = {
    "char": "i1",
    "int8": "i1",
    "uchar": "u1",
    "uint8": "u1",
    "short": "i2",
    "int16": "i2",
    "ushort": "u2",
    "uint16": "u2",
    "int": "i4",
    "int32": "i4",
    "uint": "u4",
    "uint32": "u4",
    "float": "f4",
    "float32": "f4",
    "double": "f8",
    "float64": "f8",
}


def load_upright_rgb(path: Path) -> Image.Image:
    """Open an image and apply EXIF orientation transpose BEFORE any pixel read or resize."""
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def compute_image_pixel_sha256(img: Image.Image) -> str:
    """Compute SHA-256 over upright RGB dimensions and raw pixel bytes."""
    upright = ImageOps.exif_transpose(img).convert("RGB")
    h = hashlib.sha256()
    h.update(f"{upright.width}x{upright.height}:".encode())
    h.update(upright.tobytes())
    return h.hexdigest()


def load_depth_mm(depth_path: Path, depth_scale: float) -> np.ndarray:
    """Load uint16/float depth image and convert to float64 millimeters using `depth_scale`."""
    if depth_scale <= 0.0:
        raise ValueError(f"depth_scale must be positive, got {depth_scale}")
    with Image.open(depth_path) as img:
        arr = np.asarray(img, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr * float(depth_scale)


def load_ply_mesh(ply_path: Path) -> PlyMesh:
    """Load an ASCII or binary (little/big-endian) `.ply` 3D CAD mesh into NumPy arrays."""
    raw_bytes = ply_path.read_bytes()
    header_end_marker = b"end_header"
    marker_idx = raw_bytes.find(header_end_marker)
    if marker_idx < 0:
        raise ValueError(f"Malformed PLY file (missing end_header): {ply_path}")

    newline_idx = raw_bytes.find(b"\n", marker_idx)
    if newline_idx < 0:
        raise ValueError(f"Malformed PLY header newline: {ply_path}")
    header_text = raw_bytes[:newline_idx].decode("ascii", errors="strict")
    body = raw_bytes[newline_idx + 1 :]

    ply_format = ""
    elements: list[dict[str, Any]] = []
    current_elem: dict[str, Any] | None = None

    for raw_line in header_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("comment") or line.startswith("obj_info") or line == "ply":
            continue
        if line == "end_header":
            break
        parts = line.split()
        if parts[0] == "format":
            ply_format = parts[1]
        elif parts[0] == "element":
            current_elem = {"name": parts[1], "count": int(parts[2]), "properties": []}
            elements.append(current_elem)
        elif parts[0] == "property":
            if current_elem is None:
                raise ValueError(f"PLY property outside element in {ply_path}: {line}")
            if parts[1] == "list":
                current_elem["properties"].append(
                    {"kind": "list", "count_type": parts[2], "item_type": parts[3], "name": parts[4]}
                )
            else:
                current_elem["properties"].append({"kind": "scalar", "dtype": parts[1], "name": parts[2]})

    if ply_format == "ascii":
        return _parse_ply_ascii(body.decode("ascii", errors="replace"), elements, ply_path)
    if ply_format in {"binary_little_endian", "binary_big_endian"}:
        endian = "<" if ply_format == "binary_little_endian" else ">"
        return _parse_ply_binary(body, elements, endian, ply_path)
    raise ValueError(f"Unsupported PLY format {ply_format!r} in {ply_path}")


def _parse_ply_ascii(body_text: str, elements: list[dict[str, Any]], ply_path: Path) -> PlyMesh:
    lines = [ln.strip() for ln in body_text.splitlines() if ln.strip()]
    cursor = 0
    vertices: np.ndarray = np.zeros((0, 3), dtype=np.float64)
    faces_list: list[tuple[int, int, int]] = []

    for elem in elements:
        name = elem["name"]
        count = int(elem["count"])
        props = elem["properties"]
        if name == "vertex":
            prop_names = [p["name"] for p in props if p["kind"] == "scalar"]
            ix = prop_names.index("x")
            iy = prop_names.index("y")
            iz = prop_names.index("z")
            verts = np.zeros((count, 3), dtype=np.float64)
            for i in range(count):
                toks = lines[cursor + i].split()
                verts[i, 0] = float(toks[ix])
                verts[i, 1] = float(toks[iy])
                verts[i, 2] = float(toks[iz])
            vertices = verts
        elif name == "face":
            for i in range(count):
                toks = lines[cursor + i].split()
                n_v = int(toks[0])
                if n_v >= 3:
                    idxs = [int(toks[1 + k]) for k in range(n_v)]
                    for k in range(1, n_v - 1):
                        faces_list.append((idxs[0], idxs[k], idxs[k + 1]))
        cursor += count

    faces = np.asarray(faces_list, dtype=np.int32) if faces_list else np.zeros((0, 3), dtype=np.int32)
    return PlyMesh(vertices_mm=vertices, faces=faces, source_path=str(ply_path))


def _parse_ply_binary(body: bytes, elements: list[dict[str, Any]], endian: str, ply_path: Path) -> PlyMesh:
    offset = 0
    vertices: np.ndarray = np.zeros((0, 3), dtype=np.float64)
    faces_arr: np.ndarray | None = None
    faces_list: list[tuple[int, int, int]] = []

    for elem in elements:
        name = elem["name"]
        count = int(elem["count"])
        props = elem["properties"]
        if name == "vertex":
            has_list = any(p["kind"] == "list" for p in props)
            if has_list:
                raise ValueError(f"Unsupported list property in vertex element of {ply_path}")
            v_fields = [(f"p{i}_{p['name']}", endian + _PLY_TYPE_NP[p["dtype"]]) for i, p in enumerate(props)]
            v_dtype = np.dtype(v_fields)
            prop_names = [p["name"] for p in props]
            ix = prop_names.index("x")
            iy = prop_names.index("y")
            iz = prop_names.index("z")
            v_raw = np.frombuffer(body, dtype=v_dtype, count=count, offset=offset)
            offset += count * v_dtype.itemsize
            vertices = np.column_stack(
                (v_raw[v_fields[ix][0]], v_raw[v_fields[iy][0]], v_raw[v_fields[iz][0]])
            ).astype(np.float64, copy=True)
        elif name == "face":
            fast_tri_done = False
            if (
                len(props) == 1
                and props[0]["kind"] == "list"
                and props[0]["name"] in {"vertex_indices", "vertex_index"}
                and count > 0
            ):
                tri_dtype = np.dtype(
                    [
                        ("cnt", endian + _PLY_TYPE_NP[props[0]["count_type"]]),
                        ("idx", endian + _PLY_TYPE_NP[props[0]["item_type"]], (3,)),
                    ]
                )
                if offset + count * tri_dtype.itemsize <= len(body):
                    tri_raw = np.frombuffer(body, dtype=tri_dtype, count=count, offset=offset)
                    if bool(np.all(tri_raw["cnt"] == 3)):
                        faces_arr = tri_raw["idx"].astype(np.int32, copy=True)
                        offset += count * tri_dtype.itemsize
                        fast_tri_done = True
            if not fast_tri_done:
                for _ in range(count):
                    for prop in props:
                        if prop["kind"] == "list":
                            c_fmt, c_sz = _PLY_TYPE_STRUCT[prop["count_type"]]
                            i_fmt, i_sz = _PLY_TYPE_STRUCT[prop["item_type"]]
                            n_items = struct.unpack_from(endian + c_fmt, body, offset)[0]
                            offset += c_sz
                            idxs = struct.unpack_from(f"{endian}{n_items}{i_fmt}", body, offset)
                            offset += n_items * i_sz
                            if prop["name"] in {"vertex_indices", "vertex_index"} and n_items >= 3:
                                for k in range(1, n_items - 1):
                                    faces_list.append((int(idxs[0]), int(idxs[k]), int(idxs[k + 1])))
                        else:
                            _, s_sz = _PLY_TYPE_STRUCT[prop["dtype"]]
                            offset += s_sz
        else:
            for _ in range(count):
                for prop in props:
                    if prop["kind"] == "list":
                        c_fmt, c_sz = _PLY_TYPE_STRUCT[prop["count_type"]]
                        _, i_sz = _PLY_TYPE_STRUCT[prop["item_type"]]
                        n_items = struct.unpack_from(endian + c_fmt, body, offset)[0]
                        offset += c_sz + n_items * i_sz
                    else:
                        _, s_sz = _PLY_TYPE_STRUCT[prop["dtype"]]
                        offset += s_sz

    if faces_arr is not None:
        faces = faces_arr
    elif faces_list:
        faces = np.asarray(faces_list, dtype=np.int32)
    else:
        faces = np.zeros((0, 3), dtype=np.int32)
    return PlyMesh(vertices_mm=vertices, faces=faces, source_path=str(ply_path))


# ---------------------------------------------------------------------------
# BOP Format Discovery & Direct Enumeration (NEVER reads test_targets_bop19!)
# ---------------------------------------------------------------------------


def validate_bop_dataset_name(dataset: str) -> str:
    """Validate dataset name against the permissive non-SA allowlist."""
    key = dataset.strip().lower()
    if key in FORBIDDEN_BOP_DATASETS:
        raise ValueError(f"Dataset {dataset!r} is explicitly excluded (SA/NC or eval-overlap firewall)")
    if key not in ALLOWED_BOP_DATASETS:
        raise ValueError(f"Unsupported BOP dataset {dataset!r}; allowed={sorted(ALLOWED_BOP_DATASETS)}")
    return key


def _find_models_dir(dataset_root: Path) -> Path | None:
    candidates = [
        dataset_root / "models_cad",
        dataset_root / "models_eval",
        dataset_root / "models",
        dataset_root / "models_reconst",
    ]
    for cand in candidates:
        if cand.is_dir():
            return cand
    return None


def load_bop_models_info(dataset_root: Path) -> dict[int, dict[str, Any]]:
    """Load `models_info.json` from the BOP dataset's models directory if present."""
    models_dir = _find_models_dir(dataset_root)
    if models_dir is None:
        return {}
    info_path = models_dir / "models_info.json"
    if not info_path.exists():
        return {}
    raw = json.loads(info_path.read_text(encoding="utf-8"))
    return {int(k): dict(v) for k, v in raw.items()}


def load_bop_meshes(dataset_root: Path, obj_ids: set[int] | None = None) -> dict[int, PlyMesh]:
    """Load 3D CAD `.ply` meshes (`obj_XXXXXX.ply`) from a BOP dataset directory."""
    models_dir = _find_models_dir(dataset_root)
    if models_dir is None:
        return {}
    meshes: dict[int, PlyMesh] = {}
    for ply_path in sorted(models_dir.glob("obj_*.ply")):
        stem = ply_path.stem
        digits = stem.removeprefix("obj_")
        if not digits.isdigit():
            continue
        oid = int(digits)
        if obj_ids is not None and oid not in obj_ids:
            continue
        meshes[oid] = load_ply_mesh(ply_path)
    return meshes


def _index_frame_dir(folder: Path, extensions: tuple[str, ...]) -> dict[str, Path]:
    """Index `stem -> Path` for a frame directory in a single scan (ordered by extension priority)."""
    if not folder.is_dir():
        return {}
    prio = {ext.lower(): idx for idx, ext in enumerate(extensions)}
    best: dict[str, tuple[int, Path]] = {}
    for entry in folder.iterdir():
        ext = entry.suffix.lower()
        p = prio.get(ext)
        if p is None:
            continue
        stem = entry.stem
        prev = best.get(stem)
        if prev is None or p < prev[0]:
            best[stem] = (p, entry)
    return {stem: pair[1] for stem, pair in best.items()}


def _lookup_indexed_frame(index: dict[str, Path], im_id: int) -> Path | None:
    for fmt in (f"{im_id:06d}", f"{im_id:04d}", str(im_id)):
        hit = index.get(fmt)
        if hit is not None:
            return hit
    return None


def _resolve_bop_split_dirs(dataset_root: Path, dataset: str, split_subdir: str | None) -> list[Path]:
    if dataset == "ycbv":
        for bad in ("train_synt", "train_pbr", "synt"):
            if bad in str(dataset_root).lower() or (split_subdir and bad in split_subdir.lower()):
                raise ValueError(
                    f"Synthetic YCB-V split is strictly excluded from TRACE-CF-Real: "
                    f"root={dataset_root}, split={split_subdir}"
                )

    if split_subdir:
        target = dataset_root / split_subdir
        if not target.is_dir():
            raise FileNotFoundError(f"Requested BOP split directory does not exist: {target}")
        return [target]

    # Direct scene dirs right under dataset_root?
    direct_scenes = [
        p
        for p in sorted(dataset_root.iterdir())
        if p.is_dir() and (p / "scene_gt.json").exists() and (p / "scene_camera.json").exists()
    ]
    if direct_scenes:
        return [dataset_root]

    preferred_by_dataset: dict[str, tuple[str, ...]] = {
        "hb": ("val_primesense", "hb_val_primesense", "val_kinect", "scenes", "test_primesense"),
        "lm": ("test", "lm_test_bop19", "lm_test", "train"),
        "tless": ("test_primesense", "tless_test_primesense_bop19", "tless_test_primesense_all"),
        "ycbv": ("test", "ycbv_test_bop19", "ycbv_test"),
    }
    found: list[Path] = []
    for sub in preferred_by_dataset.get(dataset, ()):
        cand = dataset_root / sub
        if cand.is_dir():
            found.append(cand)
    if found:
        return found

    # Fallback: scan immediate subdirectories containing scene folders with scene_gt.json
    for sub in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        if dataset == "ycbv" and any(bad in sub.name.lower() for bad in ("train_synt", "train_pbr", "synt")):
            continue
        has_scenes = any(
            (child / "scene_gt.json").exists() and (child / "scene_camera.json").exists()
            for child in sub.iterdir()
            if child.is_dir()
        )
        if has_scenes:
            found.append(sub)
    return found


def _parse_gt_info_item(
    *,
    has_gt_info_file: bool,
    has_frame_entry: bool,
    info_list: Any,
    inst_idx: int,
) -> tuple[
    tuple[int, int, int, int],
    tuple[int, int, int, int],
    int,
    int,
    int,
    float,
    bool,
    tuple[str, ...],
]:
    """Parse one `scene_gt_info.json` record without silently masking missing fields as 0-px hidden."""
    missing: list[str] = []
    if not has_gt_info_file:
        missing.append("scene_gt_info_file")
        info_item: dict[str, Any] = {}
    elif not has_frame_entry:
        missing.append("frame_gt_info")
        info_item = {}
    elif not isinstance(info_list, list) or inst_idx >= len(info_list) or not isinstance(info_list[inst_idx], dict):
        missing.append("instance_gt_info")
        info_item = {}
    else:
        info_item = info_list[inst_idx]

    def _parse_bbox(key: str) -> tuple[int, int, int, int]:
        raw = info_item.get(key)
        if not isinstance(raw, list | tuple) or len(raw) != 4 or any(v is None for v in raw):
            if not missing or missing[0] not in {"scene_gt_info_file", "frame_gt_info", "instance_gt_info"}:
                missing.append(key)
            return (-1, -1, -1, -1)
        try:
            vals = (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
        except (TypeError, ValueError):
            if not missing or missing[0] not in {"scene_gt_info_file", "frame_gt_info", "instance_gt_info"}:
                missing.append(key)
            return (-1, -1, -1, -1)
        return vals

    def _parse_int(key: str) -> int:
        raw = info_item.get(key)
        if raw is None or isinstance(raw, bool):
            if not missing or missing[0] not in {"scene_gt_info_file", "frame_gt_info", "instance_gt_info"}:
                missing.append(key)
            return -1
        try:
            val_f = float(raw)
        except (TypeError, ValueError):
            if not missing or missing[0] not in {"scene_gt_info_file", "frame_gt_info", "instance_gt_info"}:
                missing.append(key)
            return -1
        if not math.isfinite(val_f) or val_f < 0.0:
            if not missing or missing[0] not in {"scene_gt_info_file", "frame_gt_info", "instance_gt_info"}:
                missing.append(key)
            return -1
        return int(val_f)

    def _parse_float(key: str) -> float:
        raw = info_item.get(key)
        if raw is None or isinstance(raw, bool):
            if not missing or missing[0] not in {"scene_gt_info_file", "frame_gt_info", "instance_gt_info"}:
                missing.append(key)
            return math.nan
        try:
            val_f = float(raw)
        except (TypeError, ValueError):
            if not missing or missing[0] not in {"scene_gt_info_file", "frame_gt_info", "instance_gt_info"}:
                missing.append(key)
            return math.nan
        if not math.isfinite(val_f) or val_f < 0.0:
            if not missing or missing[0] not in {"scene_gt_info_file", "frame_gt_info", "instance_gt_info"}:
                missing.append(key)
            return math.nan
        return val_f

    bbox_obj = _parse_bbox("bbox_obj")
    bbox_visib = _parse_bbox("bbox_visib")
    px_count_all = _parse_int("px_count_all")
    px_count_valid = _parse_int("px_count_valid")
    px_count_visib = _parse_int("px_count_visib")
    visib_fract = _parse_float("visib_fract")

    missing_t = tuple(missing)
    # Core visibility keys required to distinguish occluded vs visible vs out-of-FOV honestly.
    core_missing = (
        not has_gt_info_file
        or not has_frame_entry
        or "instance_gt_info" in missing_t
        or "visib_fract" in missing_t
        or "px_count_visib" in missing_t
        or "px_count_all" in missing_t
    )
    has_gt_info = not core_missing
    return (
        bbox_obj,
        bbox_visib,
        px_count_all if has_gt_info else -1,
        px_count_valid if ("px_count_valid" not in missing_t and has_gt_info) else -1,
        px_count_visib if has_gt_info else -1,
        visib_fract if has_gt_info else -1.0,
        has_gt_info,
        missing_t,
    )


def load_bop_scenes(
    dataset_root: Path,
    dataset: str,
    *,
    split_subdir: str | None = None,
    max_scenes: int | None = None,
    max_frames_per_scene: int | None = None,
    require_rgb: bool = True,
    default_wh: tuple[int, int] = (640, 480),
) -> list[BopScene]:
    """Enumerate BOP scenes directly from `scene_gt.json`, `scene_gt_info.json`, and `scene_camera.json`.

    CRITICAL ANTI-TRAP: Intentionally NEVER reads `test_targets_bop19.json` so hidden (`visib_fract == 0.0`)
    instances are preserved for T1 occlusion certification.
    """
    ds = validate_bop_dataset_name(dataset)
    split_dirs = _resolve_bop_split_dirs(dataset_root, ds, split_subdir)
    scenes: list[BopScene] = []
    seen_scene_ids: set[str] = set()

    for split_dir in split_dirs:
        if ds == "ycbv" and any(bad in split_dir.name.lower() for bad in ("train_synt", "train_pbr", "synt")):
            raise ValueError(f"Synthetic YCB-V split forbidden: {split_dir}")

        scene_dirs = [
            p
            for p in sorted(split_dir.iterdir())
            if p.is_dir() and (p / "scene_gt.json").exists() and (p / "scene_camera.json").exists()
        ]
        for scene_dir in scene_dirs:
            scene_id = scene_dir.name
            if scene_id in seen_scene_ids:
                continue
            seen_scene_ids.add(scene_id)

            cam_json = json.loads((scene_dir / "scene_camera.json").read_text(encoding="utf-8"))
            gt_json = json.loads((scene_dir / "scene_gt.json").read_text(encoding="utf-8"))
            gt_info_path = scene_dir / "scene_gt_info.json"
            has_gt_info_file = gt_info_path.exists()
            gt_info_json = json.loads(gt_info_path.read_text(encoding="utf-8")) if has_gt_info_file else {}

            rgb_dir = scene_dir / "rgb"
            depth_dir = scene_dir / "depth"
            mask_visib_dir = scene_dir / "mask_visib"
            rgb_index = _index_frame_dir(rgb_dir, (".png", ".jpg", ".jpeg", ".tif"))
            depth_index = _index_frame_dir(depth_dir, (".png", ".tif"))

            frames: list[BopFrame] = []
            im_ids = sorted(int(k) for k in gt_json if str(k) in cam_json)
            if max_frames_per_scene is not None:
                im_ids = im_ids[:max_frames_per_scene]

            cached_wh: tuple[int, int] | None = None
            has_mask_visib_dir = mask_visib_dir.is_dir()
            for im_id in im_ids:
                im_key = str(im_id)
                rgb_path = _lookup_indexed_frame(rgb_index, im_id)
                if rgb_path is None:
                    if require_rgb:
                        continue
                    rgb_path = rgb_dir / f"{im_id:06d}.png"
                    width, height = default_wh
                elif cached_wh is None or rgb_path.suffix.lower() in {".jpg", ".jpeg"}:
                    with Image.open(rgb_path) as im_probe:
                        exif = im_probe.getexif()
                        if exif.get(274, 1) != 1:
                            width, height = ImageOps.exif_transpose(im_probe).size
                        else:
                            width, height = im_probe.size
                    if rgb_path.suffix.lower() not in {".jpg", ".jpeg"}:
                        cached_wh = (width, height)
                else:
                    width, height = cached_wh
                depth_path = _lookup_indexed_frame(depth_index, im_id)

                cam_entry = cam_json[im_key]
                cam_K = np.asarray(cam_entry["cam_K"], dtype=np.float64).reshape(3, 3)
                depth_scale = float(cam_entry.get("depth_scale", 1.0))
                cam_R_w2c = (
                    np.asarray(cam_entry["cam_R_w2c"], dtype=np.float64).reshape(3, 3)
                    if "cam_R_w2c" in cam_entry
                    else None
                )
                cam_t_w2c = (
                    np.asarray(cam_entry["cam_t_w2c"], dtype=np.float64).reshape(3)
                    if "cam_t_w2c" in cam_entry
                    else None
                )

                gt_list = gt_json[im_key]
                has_frame_entry = has_gt_info_file and (im_key in gt_info_json)
                info_list = gt_info_json.get(im_key) if has_frame_entry else None
                instances: list[BopGtInstance] = []
                for inst_idx, gt_item in enumerate(gt_list):
                    (
                        bbox_obj,
                        bbox_visib,
                        px_count_all,
                        px_count_valid,
                        px_count_visib,
                        visib_fract,
                        has_gt_info,
                        missing_info_fields,
                    ) = _parse_gt_info_item(
                        has_gt_info_file=has_gt_info_file,
                        has_frame_entry=has_frame_entry,
                        info_list=info_list,
                        inst_idx=inst_idx,
                    )
                    mask_cand = (mask_visib_dir / f"{im_id:06d}_{inst_idx:06d}.png") if has_mask_visib_dir else None
                    instances.append(
                        BopGtInstance(
                            inst_idx=inst_idx,
                            obj_id=int(gt_item["obj_id"]),
                            cam_R_m2c=np.asarray(gt_item["cam_R_m2c"], dtype=np.float64).reshape(3, 3),
                            cam_t_m2c=np.asarray(gt_item["cam_t_m2c"], dtype=np.float64).reshape(3),
                            bbox_obj=bbox_obj,
                            bbox_visib=bbox_visib,
                            px_count_all=px_count_all,
                            px_count_valid=px_count_valid,
                            px_count_visib=px_count_visib,
                            visib_fract=visib_fract,
                            mask_visib_path=mask_cand,
                            has_gt_info=has_gt_info,
                            missing_info_fields=missing_info_fields,
                        )
                    )
                frames.append(
                    BopFrame(
                        scene_id=scene_id,
                        im_id=im_id,
                        cam_K=cam_K,
                        depth_scale=depth_scale,
                        cam_R_w2c=cam_R_w2c,
                        cam_t_w2c=cam_t_w2c,
                        rgb_path=rgb_path,
                        depth_path=depth_path,
                        width=width,
                        height=height,
                        instances=tuple(instances),
                    )
                )

            if frames:
                scenes.append(BopScene(dataset=ds, scene_id=scene_id, scene_dir=scene_dir, frames=tuple(frames)))
                if max_scenes is not None and len(scenes) >= max_scenes:
                    return scenes
    return scenes


# ---------------------------------------------------------------------------
# Connected Components & Unified Visibility Contract (Post-560 Resize)
# ---------------------------------------------------------------------------


def largest_connected_component_bbox(mask: np.ndarray) -> tuple[int, int, int]:
    """Return `(width_px, height_px, pixel_count)` of the largest 4-connected foreground component.

    Uses exact vectorized scanline run-length extraction + two-pointer Union-Find across adjacent
    rows (mathematically identical to 4-connected pixel BFS, ~250x faster on large masks).
    """
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or not binary.any():
        return (0, 0, 0)

    ys, xs = np.nonzero(binary)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = binary[y0:y1, x0:x1]
    h, w = crop.shape

    padded = np.zeros((h, w + 2), dtype=np.int8)
    padded[:, 1:-1] = crop
    diff = np.diff(padded, axis=1)
    start_r, start_c = np.nonzero(diff == 1)
    _, end_c = np.nonzero(diff == -1)

    n_runs = int(start_r.shape[0])
    if n_runs == 0:
        return (0, 0, 0)

    sr_list = start_r.tolist()
    sc_list = start_c.tolist()
    ec_list = (end_c - 1).tolist()

    parent = list(range(n_runs))
    comp_cnt = (end_c - start_c).tolist()
    comp_min_r = sr_list.copy()
    comp_max_r = sr_list.copy()
    comp_min_c = sc_list.copy()
    comp_max_c = ec_list.copy()

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra = _find(a)
        rb = _find(b)
        if ra == rb:
            return
        if comp_cnt[ra] < comp_cnt[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        comp_cnt[ra] += comp_cnt[rb]
        if comp_min_r[rb] < comp_min_r[ra]:
            comp_min_r[ra] = comp_min_r[rb]
        if comp_max_r[rb] > comp_max_r[ra]:
            comp_max_r[ra] = comp_max_r[rb]
        if comp_min_c[rb] < comp_min_c[ra]:
            comp_min_c[ra] = comp_min_c[rb]
        if comp_max_c[rb] > comp_max_c[ra]:
            comp_max_c[ra] = comp_max_c[rb]

    # Group contiguous run indices by row and merge overlapping adjacent-row runs in O(n_runs).
    prev_row = -2
    prev_start = 0
    prev_end = 0
    idx = 0
    while idx < n_runs:
        curr_row = sr_list[idx]
        curr_start = idx
        idx += 1
        while idx < n_runs and sr_list[idx] == curr_row:
            idx += 1
        curr_end = idx

        if curr_row == prev_row + 1:
            p_i = prev_start
            c_i = curr_start
            while p_i < prev_end and c_i < curr_end:
                p0 = sc_list[p_i]
                p1 = ec_list[p_i]
                c0 = sc_list[c_i]
                c1 = ec_list[c_i]
                if p1 < c0:
                    p_i += 1
                elif c1 < p0:
                    c_i += 1
                else:
                    _union(p_i, c_i)
                    if p1 <= c1:
                        p_i += 1
                    else:
                        c_i += 1
        prev_row = curr_row
        prev_start = curr_start
        prev_end = curr_end

    best_root = 0
    best_count = -1
    for i in range(n_runs):
        if parent[i] == i and comp_cnt[i] > best_count:
            best_count = comp_cnt[i]
            best_root = i

    best_w = comp_max_c[best_root] - comp_min_c[best_root] + 1
    best_h = comp_max_r[best_root] - comp_min_r[best_root] + 1
    return (best_w, best_h, best_count)


def compute_post_560_resize_min_side(
    width: int,
    height: int,
    *,
    mask: np.ndarray | None = None,
    bbox_xywh: tuple[int, int, int, int] | None = None,
) -> float:
    """Compute post-560-soft-token resize minimum connected-component side in pixels."""
    if width <= 0 or height <= 0:
        return 0.0
    scale = min(GEMMA_560_TARGET_W / float(width), GEMMA_560_TARGET_H / float(height))
    if mask is not None:
        cc_w, cc_h, cc_px = largest_connected_component_bbox(mask)
        if cc_px <= 0:
            return 0.0
        return float(min(cc_w * scale, cc_h * scale))
    if bbox_xywh is not None:
        _, _, bw, bh = bbox_xywh
        if bw <= 0 or bh <= 0:
            return 0.0
        return float(min(bw * scale, bh * scale))
    return 0.0


def _load_mask_visib(inst: BopGtInstance) -> np.ndarray | None:
    if inst.mask_visib_path is None or not inst.mask_visib_path.exists():
        return None
    with Image.open(inst.mask_visib_path) as m_img:
        arr = np.asarray(m_img)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    return arr > 0


def classify_instance_visibility(
    inst: BopGtInstance,
    frame: BopFrame,
    *,
    use_mask: bool = True,
) -> tuple[str, float]:
    """Classify BOP instance visibility under the Unified Visibility Contract.

    Explicitly returns `("missing_info", 0.0)` when `scene_gt_info.json` fields are absent
    (never silently equating missing annotations with `zero_visible`!).
    """
    if (
        not inst.has_gt_info
        or inst.visib_fract < 0.0
        or inst.px_count_visib < 0
        or not math.isfinite(inst.visib_fract)
    ):
        return ("missing_info", 0.0)
    if inst.px_count_visib == 0 and inst.visib_fract == 0.0:
        return ("zero_visible", 0.0)
    if inst.px_count_visib == 0:
        # Contradictory metadata (zero visible pixels reported with nonzero visib_fract).
        return ("rejected", 0.0)
    if inst.px_count_visib > 0 and inst.visib_fract <= 0.0:
        # Rounded float 0.0 with nonzero visible pixels is an ultra-sliver, NEVER zero-visible!
        return ("rejected", 0.0)
    if inst.visib_fract < MIN_ANSWERABLE_VISIB_FRACT:
        return ("rejected", 0.0)

    bbox_min_side = compute_post_560_resize_min_side(frame.width, frame.height, bbox_xywh=inst.bbox_visib)
    if bbox_min_side < MIN_POST_RESIZE_SIDE_PX:
        return ("rejected", bbox_min_side)

    min_side = bbox_min_side
    if use_mask:
        mask = _load_mask_visib(inst)
        if mask is not None:
            if int(np.count_nonzero(mask)) == 0:
                return ("zero_visible", 0.0)
            min_side = compute_post_560_resize_min_side(frame.width, frame.height, mask=mask)
            if min_side < MIN_POST_RESIZE_SIDE_PX:
                return ("rejected", min_side)

    if inst.visib_fract >= MIN_WITNESS_VISIB_FRACT:
        return ("visible_clear", min_side)
    return ("visible_messy_sliver", min_side)


# ---------------------------------------------------------------------------
# 3D CAD Mesh Projection & Depth-Supported Real Occlusion Certificate
# ---------------------------------------------------------------------------


def _rot_matrix_axis_deg(axis: str, deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c = math.cos(rad)
    s = math.sin(rad)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == "y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    if axis == "z":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    raise ValueError(f"Invalid rotation axis: {axis!r}")


def _convex_hull_2d(points: np.ndarray) -> list[tuple[float, float]]:
    """Andrew's monotone chain 2D convex hull for point-cloud `.ply` fallback."""
    pts = sorted({(float(x), float(y)) for x, y in points.tolist()})
    if len(pts) <= 2:
        return pts

    def cross(o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def project_mesh_footprint_and_zbuffer(
    mesh: PlyMesh,
    cam_R_m2c: np.ndarray,
    cam_t_m2c: np.ndarray,
    cam_K: np.ndarray,
    height: int,
    width: int,
    *,
    max_triangles: int = 2000,
) -> dict[str, Any]:
    """Project a posed 3D CAD mesh into an image plane, returning silhouette mask and nearest-surface Z-buffer."""
    if mesh.vertices_mm.shape[0] == 0:
        return {
            "valid": False,
            "reason": "empty_mesh",
            "footprint_mask": np.zeros((height, width), dtype=bool),
            "target_z_mm": np.full((height, width), np.inf, dtype=np.float64),
            "u_min": 0.0,
            "u_max": 0.0,
            "v_min": 0.0,
            "v_max": 0.0,
            "footprint_px": 0,
        }

    verts_cam = mesh.vertices_mm @ cam_R_m2c.T + cam_t_m2c.reshape(1, 3)
    zs = verts_cam[:, 2]
    if float(np.min(zs)) <= 50.0:
        return {
            "valid": False,
            "reason": "mesh_behind_or_too_close_to_camera",
            "footprint_mask": np.zeros((height, width), dtype=bool),
            "target_z_mm": np.full((height, width), np.inf, dtype=np.float64),
            "u_min": 0.0,
            "u_max": 0.0,
            "v_min": 0.0,
            "v_max": 0.0,
            "footprint_px": 0,
        }

    fx = float(cam_K[0, 0])
    fy = float(cam_K[1, 1])
    cx = float(cam_K[0, 2])
    cy = float(cam_K[1, 2])

    us = fx * (verts_cam[:, 0] / zs) + cx
    vs = fy * (verts_cam[:, 1] / zs) + cy

    u_min = float(np.min(us))
    u_max = float(np.max(us))
    v_min = float(np.min(vs))
    v_max = float(np.max(vs))

    zbuf = np.full((height, width), np.inf, dtype=np.float64)
    mask_img = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask_img)

    faces = mesh.faces
    if faces.shape[0] > 0:
        f0 = faces[:, 0]
        f1 = faces[:, 1]
        f2 = faces[:, 2]
        x0_a, y0_a, z0_a = us[f0], vs[f0], zs[f0]
        x1_a, y1_a, z1_a = us[f1], vs[f1], zs[f1]
        x2_a, y2_a, z2_a = us[f2], vs[f2], zs[f2]

        # Draw silhouette polygons via C-backed PIL ImageDraw (decimated if very dense).
        if faces.shape[0] > max_triangles:
            step = max(1, faces.shape[0] // max_triangles)
            poly_idx = np.arange(0, faces.shape[0], step)[:max_triangles]
        else:
            poly_idx = np.arange(faces.shape[0])
        for idx_f in poly_idx.tolist():
            draw.polygon(
                [
                    (float(x0_a[idx_f]), float(y0_a[idx_f])),
                    (float(x1_a[idx_f]), float(y1_a[idx_f])),
                    (float(x2_a[idx_f]), float(y2_a[idx_f])),
                ],
                fill=255,
            )

        # Vectorized perspective-correct splat of ALL vertices, ALL face centroids, and ALL edge midpoints.
        iz0 = 1.0 / z0_a
        iz1 = 1.0 / z1_a
        iz2 = 1.0 / z2_a
        u_samples = np.concatenate(
            (
                us,
                (x0_a + x1_a + x2_a) / 3.0,
                0.5 * (x0_a + x1_a),
                0.5 * (x1_a + x2_a),
                0.5 * (x2_a + x0_a),
            )
        )
        v_samples = np.concatenate(
            (
                vs,
                (y0_a + y1_a + y2_a) / 3.0,
                0.5 * (y0_a + y1_a),
                0.5 * (y1_a + y2_a),
                0.5 * (y2_a + y0_a),
            )
        )
        z_samples = np.concatenate(
            (
                zs,
                3.0 / (iz0 + iz1 + iz2),
                2.0 / (iz0 + iz1),
                2.0 / (iz1 + iz2),
                2.0 / (iz2 + iz0),
            )
        )
        ui_all = np.rint(u_samples).astype(np.int32)
        vi_all = np.rint(v_samples).astype(np.int32)
        in_bounds = (ui_all >= 0) & (ui_all < width) & (vi_all >= 0) & (vi_all < height)
        if in_bounds.any():
            np.minimum.at(zbuf, (vi_all[in_bounds], ui_all[in_bounds]), z_samples[in_bounds])

        # Exact perspective-correct barycentric rasterization for large screen-space triangles
        # (100% of faces on coarse meshes; large flat surfaces on dense CAD models).
        bx0_a = np.maximum(0, np.floor(np.minimum(np.minimum(x0_a, x1_a), x2_a)).astype(np.int32))
        bx1_a = np.minimum(width - 1, np.ceil(np.maximum(np.maximum(x0_a, x1_a), x2_a)).astype(np.int32))
        by0_a = np.maximum(0, np.floor(np.minimum(np.minimum(y0_a, y1_a), y2_a)).astype(np.int32))
        by1_a = np.minimum(height - 1, np.ceil(np.maximum(np.maximum(y0_a, y1_a), y2_a)).astype(np.int32))
        span_x = bx1_a - bx0_a
        span_y = by1_a - by0_a
        large_mask = (bx0_a <= bx1_a) & (by0_a <= by1_a) & ((span_x >= 3) | (span_y >= 3))
        large_indices = np.nonzero(large_mask)[0]
        max_large_bary = 600
        if large_indices.shape[0] > max_large_bary:
            areas = (span_x[large_indices] + 1) * (span_y[large_indices] + 1)
            top_order = np.argpartition(areas, -max_large_bary)[-max_large_bary:]
            large_indices = large_indices[top_order]

        for idx_f in large_indices.tolist():
            x0, y0, z0 = float(x0_a[idx_f]), float(y0_a[idx_f]), float(z0_a[idx_f])
            x1, y1, z1 = float(x1_a[idx_f]), float(y1_a[idx_f]), float(z1_a[idx_f])
            x2, y2, z2 = float(x2_a[idx_f]), float(y2_a[idx_f]), float(z2_a[idx_f])
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1.0e-6:
                continue
            bx0 = int(bx0_a[idx_f])
            bx1 = int(bx1_a[idx_f])
            by0 = int(by0_a[idx_f])
            by1 = int(by1_a[idx_f])
            px = np.arange(bx0, bx1 + 1, dtype=np.float64)[None, :] + 0.5
            py = np.arange(by0, by1 + 1, dtype=np.float64)[:, None] + 0.5
            w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / denom
            w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1.0e-4) & (w1 >= -1.0e-4) & (w2 >= -1.0e-4)
            if not inside.any():
                continue
            inv_z = w0 / z0 + w1 / z1 + w2 / z2
            tri_z = np.where(inv_z > 1.0e-9, 1.0 / np.maximum(inv_z, 1.0e-9), np.inf)
            patch = zbuf[by0 : by1 + 1, bx0 : bx1 + 1]
            update = inside & (tri_z < patch)
            patch[update] = tri_z[update]
    else:
        hull = _convex_hull_2d(np.stack([us, vs], axis=1))
        if len(hull) >= 3:
            draw.polygon(hull, fill=255)
        ui_all = np.rint(us).astype(np.int32)
        vi_all = np.rint(vs).astype(np.int32)
        in_bounds = (ui_all >= 0) & (ui_all < width) & (vi_all >= 0) & (vi_all < height)
        if in_bounds.any():
            np.minimum.at(zbuf, (vi_all[in_bounds], ui_all[in_bounds]), zs[in_bounds])

    footprint_mask = (np.asarray(mask_img) > 0) | np.isfinite(zbuf)

    # Fill any tiny subpixel gaps inside footprint_mask using local 3x3 nearest-surface propagation,
    # falling back to front-surface percentile only for sparse point clouds.
    missing_z = footprint_mask & (~np.isfinite(zbuf))
    if missing_z.any():
        ys_fp, xs_fp = np.nonzero(footprint_mask)
        y0_c = max(0, int(ys_fp.min()) - 1)
        y1_c = min(height, int(ys_fp.max()) + 2)
        x0_c = max(0, int(xs_fp.min()) - 1)
        x1_c = min(width, int(xs_fp.max()) + 2)
        sub_z = zbuf[y0_c:y1_c, x0_c:x1_c]
        sub_fp = footprint_mask[y0_c:y1_c, x0_c:x1_c]
        for _ in range(3):
            sub_miss = sub_fp & (~np.isfinite(sub_z))
            if not sub_miss.any():
                break
            padded_z = np.pad(sub_z, 1, mode="constant", constant_values=np.inf)
            nbr_min = np.minimum.reduce(
                [
                    padded_z[:-2, :-2],
                    padded_z[:-2, 1:-1],
                    padded_z[:-2, 2:],
                    padded_z[1:-1, :-2],
                    padded_z[1:-1, 1:-1],
                    padded_z[1:-1, 2:],
                    padded_z[2:, :-2],
                    padded_z[2:, 1:-1],
                    padded_z[2:, 2:],
                ]
            )
            fill_mask = sub_miss & np.isfinite(nbr_min)
            if not fill_mask.any():
                break
            sub_z[fill_mask] = nbr_min[fill_mask]
        missing_z = footprint_mask & (~np.isfinite(zbuf))
        if missing_z.any():
            nearest_surface_z = float(np.percentile(zs, 10.0))
            zbuf[missing_z] = nearest_surface_z

    return {
        "valid": True,
        "reason": "ok",
        "footprint_mask": footprint_mask,
        "target_z_mm": zbuf,
        "u_min": u_min,
        "u_max": u_max,
        "v_min": v_min,
        "v_max": v_max,
        "footprint_px": int(np.count_nonzero(footprint_mask)),
    }


def _evaluate_footprint_depth_support(
    proj: dict[str, Any],
    depth_mm: np.ndarray,
    width: int,
    height: int,
    *,
    min_margin_mm: float,
    depth_jitter_mm: float = 0.0,
) -> tuple[bool, str, dict[str, float]]:
    """Verify in-frame bounds, depth coverage, anti-reflection plausibility, and foreground margin."""
    if not proj["valid"]:
        return False, str(proj["reason"]), {}

    x_lo = IN_FRAME_MARGIN_MIN * width
    x_hi = IN_FRAME_MARGIN_MAX * width
    y_lo = IN_FRAME_MARGIN_MIN * height
    y_hi = IN_FRAME_MARGIN_MAX * height
    if proj["u_min"] < x_lo or proj["u_max"] > x_hi or proj["v_min"] < y_lo or proj["v_max"] > y_hi:
        return (
            False,
            "edge_clip_outside_safe_frame",
            {
                "u_min_norm": round(proj["u_min"] / width, 4),
                "u_max_norm": round(proj["u_max"] / width, 4),
                "v_min_norm": round(proj["v_min"] / height, 4),
                "v_max_norm": round(proj["v_max"] / height, 4),
            },
        )

    footprint_mask: np.ndarray = proj["footprint_mask"]
    footprint_px = int(proj["footprint_px"])
    if footprint_px <= 0:
        return False, "empty_projected_footprint", {}

    post_resize_min_side = compute_post_560_resize_min_side(width, height, mask=footprint_mask)
    if footprint_px < MIN_NATIVE_FOOTPRINT_PX and post_resize_min_side < MIN_POST_RESIZE_SIDE_PX:
        return (
            False,
            f"projected_area_too_small(px={footprint_px},post560={post_resize_min_side:.1f})",
            {"footprint_px": float(footprint_px), "post_resize_min_side_px": round(post_resize_min_side, 2)},
        )

    depth_fp = depth_mm[footprint_mask]
    target_z_fp = proj["target_z_mm"][footprint_mask]
    valid = (depth_fp > 0.0) & np.isfinite(depth_fp) & np.isfinite(target_z_fp)
    valid_ratio = float(np.mean(valid))
    if valid_ratio < MIN_VALID_DEPTH_RATIO:
        return (
            False,
            f"depth_hole_rejected(valid_ratio={valid_ratio:.3f}<{MIN_VALID_DEPTH_RATIO})",
            {"valid_depth_ratio": round(valid_ratio, 4), "footprint_px": float(footprint_px)},
        )

    valid_depths = depth_fp[valid] + depth_jitter_mm
    valid_target_z = target_z_fp[valid]

    # Reflection / impossible-near-sensor spike guard.
    plausible_frac = float(np.mean(valid_depths >= MIN_PLAUSIBLE_DEPTH_MM))
    if plausible_frac < 0.95:
        return (
            False,
            f"reflection_or_near_depth_glitch(plausible_frac={plausible_frac:.3f})",
            {"valid_depth_ratio": round(valid_ratio, 4), "plausible_depth_frac": round(plausible_frac, 4)},
        )

    margins = valid_target_z - valid_depths
    occluded_frac = float(np.mean(margins >= min_margin_mm))
    metrics = {
        "footprint_px": float(footprint_px),
        "post_resize_min_side_px": round(post_resize_min_side, 2),
        "valid_depth_ratio": round(valid_ratio, 4),
        "occluded_frac": round(occluded_frac, 4),
        "p10_margin_mm": round(float(np.percentile(margins, 10.0)), 2),
        "median_margin_mm": round(float(np.median(margins)), 2),
        "min_margin_mm": round(float(np.min(margins)), 2),
    }
    if occluded_frac < MIN_OCCLUDED_FOOTPRINT_FRAC:
        return (
            False,
            f"insufficient_foreground_depth_margin(occluded_frac={occluded_frac:.3f}<{MIN_OCCLUDED_FOOTPRINT_FRAC},min_req={min_margin_mm:.1f}mm)",
            metrics,
        )
    return True, "ok", metrics


def certify_bop_real_occlusion(
    *,
    scene_id: str,
    hidden_frame: BopFrame,
    hidden_inst: BopGtInstance,
    witness_frame: BopFrame,
    witness_inst: BopGtInstance,
    mesh: PlyMesh,
    depth_mm: np.ndarray | None = None,
    min_depth_margin_mm: float = MIN_OCCLUSION_DEPTH_MARGIN_MM,
    perturb_rot_deg: float = PERTURB_ROT_DEG,
    perturb_trans_mm: float = PERTURB_TRANS_MM,
    perturb_depth_jitter_mm: float = PERTURB_DEPTH_JITTER_MM,
) -> OcclusionCertificate:
    """Certify a depth-supported real occlusion in BOP with pose/registration/depth perturbation survival.

    NEVER labels `"O-Exact"` — passed real occlusions strictly receive `"depth_supported_real_occlusion"`.
    """

    def _reject(reason: str, metrics: dict[str, Any] | None = None) -> OcclusionCertificate:
        return OcclusionCertificate(
            passed=False,
            observability_tier="rejected",
            reason=reason,
            scene_id=scene_id,
            inst_idx=hidden_inst.inst_idx,
            obj_id=hidden_inst.obj_id,
            hidden_im_id=hidden_frame.im_id,
            witness_im_id=witness_frame.im_id,
            metrics=metrics or {},
        )

    # 1. Same physical (scene_id, inst_idx, obj_id) pairing check.
    if (
        hidden_frame.scene_id != scene_id
        or witness_frame.scene_id != scene_id
        or hidden_inst.inst_idx != witness_inst.inst_idx
        or hidden_inst.obj_id != witness_inst.obj_id
    ):
        return _reject("physical_instance_identity_mismatch")

    if hidden_frame.im_id == witness_frame.im_id:
        return _reject("witness_and_hidden_frame_identical")

    # 2. Witness clearly visible check (visib_fract >= 0.45, post-560 connected component >= 28x28 px).
    w_tier, w_min_side = classify_instance_visibility(witness_inst, witness_frame)
    if w_tier != "visible_clear":
        return _reject(
            f"witness_not_clearly_visible(tier={w_tier},visib_fract={witness_inst.visib_fract:.3f},post560={w_min_side:.1f})",
            {"witness_visib_fract": witness_inst.visib_fract, "witness_post560_min_side_px": round(w_min_side, 2)},
        )

    # 3. Rigid-scene physical consistency check when world extrinsics are available.
    rigid_disp_mm: float | None = None
    if (
        hidden_frame.cam_R_w2c is not None
        and hidden_frame.cam_t_w2c is not None
        and witness_frame.cam_R_w2c is not None
        and witness_frame.cam_t_w2c is not None
    ):
        pos_w_hid = hidden_frame.cam_R_w2c.T @ (hidden_inst.cam_t_m2c - hidden_frame.cam_t_w2c)
        pos_w_vis = witness_frame.cam_R_w2c.T @ (witness_inst.cam_t_m2c - witness_frame.cam_t_w2c)
        rigid_disp_mm = float(np.linalg.norm(pos_w_hid - pos_w_vis))
        if rigid_disp_mm > MAX_RIGID_MOTION_MM:
            return _reject(
                f"unexplained_object_motion(disp_mm={rigid_disp_mm:.1f}>{MAX_RIGID_MOTION_MM})",
                {"rigid_world_disp_mm": round(rigid_disp_mm, 2)},
            )

    # 4. Zero visible target pixels in candidate hidden frame (reject missing gt_info explicitly!).
    if not hidden_inst.has_gt_info or hidden_inst.visib_fract < 0.0 or hidden_inst.px_count_visib < 0:
        return _reject(
            f"missing_gt_info_fields_in_hidden_frame({','.join(hidden_inst.missing_info_fields) or 'unknown'})"
        )
    if hidden_inst.visib_fract > 0.0 or hidden_inst.px_count_visib > 0:
        return _reject(
            f"target_partially_visible_in_hidden_frame(visib_fract={hidden_inst.visib_fract:.4f},px={hidden_inst.px_count_visib})"
        )
    hid_mask = _load_mask_visib(hidden_inst)
    if hid_mask is not None and int(np.count_nonzero(hid_mask)) > 0:
        return _reject(f"nonzero_mask_visib_pixels({int(np.count_nonzero(hid_mask))})")

    # 5. Load sensor depth (scaled via depth_scale).
    if depth_mm is None:
        if hidden_frame.depth_path is None or not hidden_frame.depth_path.exists():
            return _reject("missing_depth_map")
        depth_mm = load_depth_mm(hidden_frame.depth_path, hidden_frame.depth_scale)

    if depth_mm.shape != (hidden_frame.height, hidden_frame.width):
        return _reject(f"depth_shape_mismatch({depth_mm.shape}!={(hidden_frame.height, hidden_frame.width)})")

    # 6. Nominal 3D CAD projection and foreground depth margin check (>= 40.0 mm across >= 85% valid pixels).
    nom_proj = project_mesh_footprint_and_zbuffer(
        mesh,
        hidden_inst.cam_R_m2c,
        hidden_inst.cam_t_m2c,
        hidden_frame.cam_K,
        hidden_frame.height,
        hidden_frame.width,
    )
    nom_ok, nom_reason, nom_metrics = _evaluate_footprint_depth_support(
        nom_proj,
        depth_mm,
        hidden_frame.width,
        hidden_frame.height,
        min_margin_mm=min_depth_margin_mm,
        depth_jitter_mm=0.0,
    )
    if not nom_ok:
        return _reject(f"nominal:{nom_reason}", nom_metrics)

    # 7. Sensor pose / registration / depth perturbation survival suite.
    perturbations: list[tuple[str, np.ndarray, np.ndarray, float]] = [
        ("rot_x_pos", _rot_matrix_axis_deg("x", +perturb_rot_deg), np.zeros(3), 0.0),
        ("rot_x_neg", _rot_matrix_axis_deg("x", -perturb_rot_deg), np.zeros(3), 0.0),
        ("rot_y_pos", _rot_matrix_axis_deg("y", +perturb_rot_deg), np.zeros(3), 0.0),
        ("rot_y_neg", _rot_matrix_axis_deg("y", -perturb_rot_deg), np.zeros(3), 0.0),
        ("rot_z_pos", _rot_matrix_axis_deg("z", +perturb_rot_deg), np.zeros(3), 0.0),
        ("rot_z_neg", _rot_matrix_axis_deg("z", -perturb_rot_deg), np.zeros(3), 0.0),
        ("trans_x_pos", np.eye(3), np.array([+perturb_trans_mm, 0.0, 0.0]), 0.0),
        ("trans_x_neg", np.eye(3), np.array([-perturb_trans_mm, 0.0, 0.0]), 0.0),
        ("trans_y_pos", np.eye(3), np.array([0.0, +perturb_trans_mm, 0.0]), 0.0),
        ("trans_y_neg", np.eye(3), np.array([0.0, -perturb_trans_mm, 0.0]), 0.0),
        ("trans_z_pos", np.eye(3), np.array([0.0, 0.0, +perturb_trans_mm]), 0.0),
        ("trans_z_neg", np.eye(3), np.array([0.0, 0.0, -perturb_trans_mm]), 0.0),
        ("depth_jitter_pos", np.eye(3), np.zeros(3), +perturb_depth_jitter_mm),
        ("depth_jitter_neg", np.eye(3), np.zeros(3), -perturb_depth_jitter_mm),
        (
            "worst_case_tz_and_depth",
            np.eye(3),
            np.array([0.0, 0.0, -perturb_trans_mm]),
            +perturb_depth_jitter_mm,
        ),
    ]

    min_perturbed_occluded_frac = 1.0
    min_perturbed_p10_margin_mm = float("inf")
    for pname, dR, dt, dj in perturbations:
        if pname.startswith("depth_jitter"):
            p_proj = nom_proj
        else:
            p_proj = project_mesh_footprint_and_zbuffer(
                mesh,
                dR @ hidden_inst.cam_R_m2c,
                hidden_inst.cam_t_m2c + dt,
                hidden_frame.cam_K,
                hidden_frame.height,
                hidden_frame.width,
            )
        p_ok, p_reason, p_metrics = _evaluate_footprint_depth_support(
            p_proj,
            depth_mm,
            hidden_frame.width,
            hidden_frame.height,
            min_margin_mm=MIN_PERTURBED_DEPTH_MARGIN_MM,
            depth_jitter_mm=dj,
        )
        if not p_ok:
            return _reject(
                f"perturbation_failed:{pname}:{p_reason}",
                {
                    **nom_metrics,
                    "failed_perturbation": pname,
                    "perturbation_survived": False,
                    "perturbation_metrics": p_metrics,
                },
            )
        min_perturbed_occluded_frac = min(min_perturbed_occluded_frac, p_metrics["occluded_frac"])
        min_perturbed_p10_margin_mm = min(min_perturbed_p10_margin_mm, p_metrics["p10_margin_mm"])

    final_metrics: dict[str, Any] = {
        **nom_metrics,
        "witness_visib_fract": round(witness_inst.visib_fract, 4),
        "witness_post560_min_side_px": round(w_min_side, 2),
        "rigid_world_disp_mm": round(rigid_disp_mm, 2) if rigid_disp_mm is not None else None,
        "perturbation_survived": True,
        "n_perturbations_checked": len(perturbations),
        "min_perturbed_occluded_frac": round(min_perturbed_occluded_frac, 4),
        "min_perturbed_p10_margin_mm": round(min_perturbed_p10_margin_mm, 2),
        "nominal_bbox_xyxy": [
            round(nom_proj["u_min"], 1),
            round(nom_proj["v_min"], 1),
            round(nom_proj["u_max"], 1),
            round(nom_proj["v_max"], 1),
        ],
    }
    return OcclusionCertificate(
        passed=True,
        observability_tier="depth_supported_real_occlusion",
        reason="ok",
        scene_id=scene_id,
        inst_idx=hidden_inst.inst_idx,
        obj_id=hidden_inst.obj_id,
        hidden_im_id=hidden_frame.im_id,
        witness_im_id=witness_frame.im_id,
        metrics=final_metrics,
    )


# ---------------------------------------------------------------------------
# T-LESS Plain-RGB Referent Disambiguation Guard
# ---------------------------------------------------------------------------


def classify_tless_coarse_shape(obj_id: int, model_info: dict[str, Any] | None = None) -> str:
    """Deterministically classify a T-LESS object into one of 5 coarse plain-RGB shape classes.

    Uses `models_info.json` dimensions (`size_x`, `size_y`, `size_z`) and symmetry metadata when
    available, falling back to the explicit deterministic 30-object T-LESS geometry table.
    """
    if model_info is not None:
        sx = float(model_info.get("size_x", 0.0))
        sy = float(model_info.get("size_y", 0.0))
        sz = float(model_info.get("size_z", 0.0))
        if sx > 0.0 and sy > 0.0 and sz > 0.0:
            dims = sorted([sx, sy, sz])
            d_min, d_mid, d_max = dims[0], dims[1], dims[2]
            has_cont_sym = bool(model_info.get("symmetries_continuous"))
            has_disc_sym = bool(model_info.get("symmetries_discrete"))
            if has_cont_sym:
                if d_min / max(d_max, 1.0e-6) < 0.42:
                    return "round_disc"
                return "cylinder_cap"
            if d_min / max(d_max, 1.0e-6) < 0.28 and d_mid / max(d_max, 1.0e-6) >= 0.45:
                return "wide_plate"
            if (not has_disc_sym) and d_min / max(d_mid, 1.0e-6) < 0.65:
                return "angled_bracket"
            if sz >= max(sx, sy) * 0.90 or d_max / max(d_mid, 1.0e-6) >= 1.25:
                return "tall_box"
            if obj_id in TLESS_DEFAULT_COARSE_SHAPE:
                return TLESS_DEFAULT_COARSE_SHAPE[obj_id]
            return "tall_box"

    if obj_id in TLESS_DEFAULT_COARSE_SHAPE:
        return TLESS_DEFAULT_COARSE_SHAPE[obj_id]
    raise ValueError(f"Unknown T-LESS obj_id={obj_id}; expected 1..30 or explicit models_info entry")


def classify_tless_fine_morphology(obj_id: int, model_info: dict[str, Any] | None = None) -> tuple[str, float]:
    """Classify a T-LESS object into its fine-grained physical morphology class and bounding volume (mm^3)."""
    vol = TLESS_DEFAULT_BBOX_VOLUME_MM3.get(obj_id, 200000.0)
    if model_info is not None:
        sx = float(model_info.get("size_x", 0.0))
        sy = float(model_info.get("size_y", 0.0))
        sz = float(model_info.get("size_z", 0.0))
        if sx > 0.0 and sy > 0.0 and sz > 0.0:
            vol = sx * sy * sz
            if obj_id in TLESS_FINE_MORPHOLOGY:
                return TLESS_FINE_MORPHOLOGY[obj_id], vol
            dims = sorted([sx, sy, sz])
            d_min, d_mid, d_max = dims[0], dims[1], dims[2]
            has_cont = bool(model_info.get("symmetries_continuous"))
            disc_n = len(model_info.get("symmetries_discrete") or [])
            if has_cont:
                if d_max >= 100.0:
                    return "ring_flange", vol
                if sz / max(sx, sy, 1.0e-6) >= 1.80:
                    return "tall_cylinder_post", vol
                if d_min / max(d_max, 1.0e-6) < 0.72 and sx >= 52.0:
                    return "round_dome_cap", vol
                if vol < 85000.0:
                    return "small_round_cap", vol
                return "cylindrical_plug", vol
            if disc_n >= 3:
                return "cross_square_plate", vol
            if d_max >= 145.0:
                return "long_power_strip", vol
            if d_min / max(d_max, 1.0e-6) < 0.40 and d_mid / max(d_max, 1.0e-6) >= 0.50:
                return "flat_wide_plate", vol
            if disc_n == 0:
                return ("round_junction_box" if vol >= 450000.0 else "notched_switch_box"), vol
            return "compact_square_socket", vol

    if obj_id in TLESS_FINE_MORPHOLOGY:
        return TLESS_FINE_MORPHOLOGY[obj_id], vol
    raise ValueError(f"Unknown T-LESS obj_id={obj_id}; expected 1..30 or explicit models_info entry")


def check_tless_referent_disambiguation(
    frame: BopFrame,
    target_obj_id: int,
    models_info: dict[int, dict[str, Any]] | None = None,
    *,
    max_conflict_volume_ratio: float = TLESS_MAX_CONFLICT_VOLUME_RATIO,
) -> tuple[bool, str, str]:
    """Enforce the T-LESS plain-RGB referent disambiguation guard on `(frame, target_obj_id)`.

    Hard-rejects if:
      1. `count(target_obj_id) > 1` in `scene_gt` for this frame, OR
      2. Another visible object in the same frame shares `target_obj_id`'s fine physical morphology class
         AND has a similar bounding-box volume (`max(v1, v2) / min(v1, v2) <= max_conflict_volume_ratio`).
    Returns `(passed, morphology_class, reason)`.
    """
    info_map = models_info or {}
    target_morph, target_vol = classify_tless_fine_morphology(target_obj_id, info_map.get(target_obj_id))

    same_obj_count = sum(1 for inst in frame.instances if inst.obj_id == target_obj_id)
    if same_obj_count == 0:
        return False, target_morph, "target_obj_id_missing_from_scene_gt"
    if same_obj_count > 1:
        return False, target_morph, f"duplicate_obj_id_in_scene(count={same_obj_count})"

    for other in frame.instances:
        if other.obj_id == target_obj_id:
            continue
        is_visible_other = other.visib_fract > 0.0 or other.px_count_visib > 0
        if not is_visible_other:
            continue
        other_morph, other_vol = classify_tless_fine_morphology(other.obj_id, info_map.get(other.obj_id))
        if other_morph == target_morph:
            vol_ratio = max(target_vol, other_vol) / max(min(target_vol, other_vol), 1.0e-6)
            if vol_ratio <= max_conflict_volume_ratio:
                return (
                    False,
                    target_morph,
                    f"shared_morphology_conflict({target_morph}:other_obj_{other.obj_id}:vol_ratio={vol_ratio:.2f})",
                )

    return True, target_morph, "ok"


def resolve_object_referent(
    dataset: str,
    obj_id: int,
    *,
    models_info: dict[int, dict[str, Any]] | None = None,
) -> str:
    """Return a clean human-readable plain-RGB object referent name (never generic IDs for YCB-V!)."""
    if dataset == "ycbv":
        if obj_id not in YCBV_OBJECT_NAMES:
            raise ValueError(f"Unknown YCB-V obj_id={obj_id}; expected 1..21")
        return YCBV_OBJECT_NAMES[obj_id]
    if dataset == "lm":
        if obj_id not in LM_OBJECT_NAMES:
            raise ValueError(f"Unknown LM obj_id={obj_id}; expected 1..15")
        return LM_OBJECT_NAMES[obj_id]
    if dataset == "hb":
        if obj_id not in HB_OBJECT_NAMES:
            raise ValueError(f"Unknown HB obj_id={obj_id}; expected 1..33")
        return HB_OBJECT_NAMES[obj_id]
    if dataset == "tless":
        if obj_id in TLESS_OBJECT_DESCRIPTIONS:
            return TLESS_OBJECT_DESCRIPTIONS[obj_id]
        shape = classify_tless_coarse_shape(obj_id, (models_info or {}).get(obj_id))
        return TLESS_SHAPE_REFERENT_NAMES[shape]
    raise ValueError(f"Unsupported dataset={dataset!r}")


# ---------------------------------------------------------------------------
# 3D Multi-View Baselines, Relative Camera Moves, & T3 Frame Geometry
# ---------------------------------------------------------------------------


def _normalize(v: np.ndarray) -> np.ndarray | None:
    n = float(np.linalg.norm(v))
    if n <= 1.0e-9:
        return None
    return v / n


def _frame_up_in_cam(frame: BopFrame) -> np.ndarray:
    """Return unit physical-UP vector expressed in OpenCV camera coordinates (+X right, -Y up, +Z fwd)."""
    cam_up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    if frame.cam_R_w2c is not None:
        world_up_in_cam = frame.cam_R_w2c @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u = _normalize(world_up_in_cam)
        if u is not None:
            if float(np.dot(u, cam_up)) < 0.0:
                u = -u
            if float(np.dot(u, cam_up)) > 0.35:
                return u
    return cam_up


def _find_shared_instance_pair(
    frame1: BopFrame,
    frame2: BopFrame,
    shared_inst_key: tuple[int, int] | None = None,
) -> tuple[BopGtInstance, BopGtInstance] | None:
    map1 = {(inst.inst_idx, inst.obj_id): inst for inst in frame1.instances}
    map2 = {(inst.inst_idx, inst.obj_id): inst for inst in frame2.instances}
    if shared_inst_key is not None and shared_inst_key in map1 and shared_inst_key in map2:
        return map1[shared_inst_key], map2[shared_inst_key]
    for key, i1 in map1.items():
        if key in map2:
            return i1, map2[key]
    return None


def compute_camera_baseline_deg(
    frame1: BopFrame,
    frame2: BopFrame,
    shared_inst_key: tuple[int, int] | None = None,
) -> float | None:
    """Compute viewing-ray angular baseline (degrees) between two frames of a rigid BOP scene."""
    pair = _find_shared_instance_pair(frame1, frame2, shared_inst_key=shared_inst_key)
    if pair is not None:
        i1, i2 = pair
        c1_obj = -i1.cam_R_m2c.T @ i1.cam_t_m2c
        c2_obj = -i2.cam_R_m2c.T @ i2.cam_t_m2c
        v1 = _normalize(c1_obj)
        v2 = _normalize(c2_obj)
        if v1 is not None and v2 is not None:
            cos_ang = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
            return float(math.degrees(math.acos(cos_ang)))

    if (
        frame1.cam_R_w2c is not None
        and frame1.cam_t_w2c is not None
        and frame2.cam_R_w2c is not None
        and frame2.cam_t_w2c is not None
    ):
        c1_w = -frame1.cam_R_w2c.T @ frame1.cam_t_w2c
        c2_w = -frame2.cam_R_w2c.T @ frame2.cam_t_w2c
        v1 = _normalize(c1_w)
        v2 = _normalize(c2_w)
        if v1 is not None and v2 is not None:
            cos_ang = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
            return float(math.degrees(math.acos(cos_ang)))
    return None


def classify_relative_camera_move(
    frame1: BopFrame,
    frame2: BopFrame,
    shared_inst_key: tuple[int, int] | None = None,
    *,
    min_angle_deg: float = 20.0,
) -> tuple[str | None, float]:
    """Classify the discrete Next-View move (`left`|`right`|`above`|`behind`) from `frame1` to `frame2`."""
    pair = _find_shared_instance_pair(frame1, frame2, shared_inst_key=shared_inst_key)
    if pair is None:
        return None, 0.0
    i1, i2 = pair
    baseline_deg = compute_camera_baseline_deg(frame1, frame2, shared_inst_key=(i1.inst_idx, i1.obj_id))
    if baseline_deg is None or baseline_deg < min_angle_deg:
        return None, float(baseline_deg or 0.0)

    c2_obj = -i2.cam_R_m2c.T @ i2.cam_t_m2c
    c2_in_cam1 = i1.cam_R_m2c @ c2_obj + i1.cam_t_m2c
    dx, dy, dz = float(c2_in_cam1[0]), float(c2_in_cam1[1]), float(c2_in_cam1[2])
    oz = float(i1.cam_t_m2c[2])

    # In OpenCV cam1 frame: +X is right, -Y is up, +Z is forward toward object at (ox, oy, oz).
    if baseline_deg >= 110.0 and dz > 0.8 * oz:
        return "behind", baseline_deg

    up_gain = -dy
    if up_gain > max(abs(dx), 1.0) * 1.1 and up_gain > 80.0:
        return "above", baseline_deg

    if abs(dx) >= 40.0:
        return ("left" if dx < 0.0 else "right"), baseline_deg

    if dz > 0.8 * oz:
        return "behind", baseline_deg
    return None, baseline_deg


def _camera_frame_left_right(
    frame: BopFrame,
    anchor_pos_cam: np.ndarray,
    target_pos_cam: np.ndarray,
) -> tuple[str | None, float]:
    """Compute camera-frame left/right of `target` relative to `anchor` using projected image X."""
    if anchor_pos_cam[2] <= 50.0 or target_pos_cam[2] <= 50.0:
        return None, 0.0
    fx = float(frame.cam_K[0, 0])
    cx = float(frame.cam_K[0, 2])
    u_anchor = fx * (float(anchor_pos_cam[0]) / float(anchor_pos_cam[2])) + cx
    u_target = fx * (float(target_pos_cam[0]) / float(target_pos_cam[2])) + cx
    du_norm = (u_target - u_anchor) / max(float(frame.width), 1.0)
    if abs(du_norm) < 0.06:
        return None, du_norm
    return ("right" if du_norm > 0.0 else "left"), du_norm


def _eval_observer_side(
    origin_cam: np.ndarray,
    fwd_raw: np.ndarray,
    target_cam: np.ndarray,
    up_cam: np.ndarray,
) -> tuple[str | None, float, float]:
    """Return `(side, sagittal_clearance_deg, lateral_mm)` in right-handed OpenCV camera coords."""
    fwd_h = fwd_raw - float(np.dot(fwd_raw, up_cam)) * up_cam
    fwd = _normalize(fwd_h)
    if fwd is None:
        return None, 0.0, 0.0
    # Verified right-handedness: camera fwd=(0,0,1), up=(0,-1,0) => fwd x up = (+1,0,0) = +X_cam (right).
    right = _normalize(np.cross(fwd, up_cam))
    if right is None:
        return None, 0.0, 0.0

    delta = target_cam - origin_cam
    delta_h = delta - float(np.dot(delta, up_cam)) * up_cam
    if float(np.linalg.norm(delta_h)) <= 1.0e-6:
        return None, 0.0, 0.0

    lateral = float(np.dot(delta_h, right))
    forward_comp = float(np.dot(delta_h, fwd))
    yaw_deg = math.degrees(math.atan2(lateral, forward_comp))
    sagittal_clearance_deg = min(abs(yaw_deg), 180.0 - abs(yaw_deg))
    side = "right" if lateral > 0.0 else "left"
    return side, sagittal_clearance_deg, lateral


def certify_directed_anchor_t3(
    frame: BopFrame,
    subject_inst: BopGtInstance,
    anchor_inst: BopGtInstance,
    target_inst: BopGtInstance,
    *,
    perturb_rot_deg: float = PERTURB_ROT_DEG,
    perturb_trans_mm: float = PERTURB_TRANS_MM,
) -> dict[str, Any]:
    """Certify T3 directed-anchor ('standing at subject facing anchor') with pose-perturbation stability."""
    for role, inst in (("subject", subject_inst), ("anchor", anchor_inst), ("target", target_inst)):
        tier, min_side = classify_instance_visibility(inst, frame)
        if tier not in {"visible_clear", "visible_messy_sliver"}:
            return {"passed": False, "reason": f"{role}_not_visible({tier},post560={min_side:.1f})"}

    p_sub = subject_inst.cam_t_m2c
    p_anc = anchor_inst.cam_t_m2c
    p_tgt = target_inst.cam_t_m2c
    up = _frame_up_in_cam(frame)

    anc_vec = p_anc - p_sub
    anc_h = anc_vec - float(np.dot(anc_vec, up)) * up
    anc_dist_mm = float(np.linalg.norm(anc_h))
    if anc_dist_mm < MIN_T3_ANCHOR_SEP_MM:
        return {"passed": False, "reason": f"anchor_too_close({anc_dist_mm:.1f}mm)"}

    label, clearance_deg, lateral_mm = _eval_observer_side(p_sub, anc_vec, p_tgt, up)
    if label is None:
        return {"passed": False, "reason": "degenerate_geometry"}
    if clearance_deg < MIN_T3_SAGITTAL_CLEARANCE_DEG or abs(lateral_mm) < MIN_T3_LATERAL_MARGIN_MM:
        return {
            "passed": False,
            "reason": f"insufficient_clearance(deg={clearance_deg:.1f},lat_mm={abs(lateral_mm):.1f})",
        }

    cam_label, cam_du_norm = _camera_frame_left_right(frame, p_sub, p_tgt)
    if cam_label is None:
        return {"passed": False, "reason": "ambiguous_camera_frame_side"}

    # Pose-perturbation stability: perturb subject/anchor/target positions ±15 mm and up vector ±2°.
    axes_shifts = (
        np.array([+perturb_trans_mm, 0.0, 0.0]),
        np.array([-perturb_trans_mm, 0.0, 0.0]),
        np.array([0.0, +perturb_trans_mm, 0.0]),
        np.array([0.0, -perturb_trans_mm, 0.0]),
        np.array([0.0, 0.0, +perturb_trans_mm]),
        np.array([0.0, 0.0, -perturb_trans_mm]),
    )
    min_p_clearance = clearance_deg
    for shift in axes_shifts:
        for ps, pa, pt in (
            (p_sub + shift, p_anc, p_tgt),
            (p_sub, p_anc + shift, p_tgt),
            (p_sub, p_anc, p_tgt + shift),
        ):
            p_lbl, p_clr, _ = _eval_observer_side(ps, pa - ps, pt, up)
            if p_lbl != label or p_clr < MIN_T3_PERTURBED_CLEARANCE_DEG:
                return {
                    "passed": False,
                    "reason": f"pose_perturbation_unstable(nom={label},pert={p_lbl},clr={p_clr:.1f})",
                }
            min_p_clearance = min(min_p_clearance, p_clr)

    for axis in ("x", "z"):
        for sign in (-1.0, 1.0):
            up_p = _rot_matrix_axis_deg(axis, sign * perturb_rot_deg) @ up
            p_lbl, p_clr, _ = _eval_observer_side(p_sub, anc_vec, p_tgt, up_p)
            if p_lbl != label or p_clr < MIN_T3_PERTURBED_CLEARANCE_DEG:
                return {"passed": False, "reason": f"up_tilt_perturbation_unstable({axis},{sign})"}
            min_p_clearance = min(min_p_clearance, p_clr)

    return {
        "passed": True,
        "reason": "ok",
        "label": label,
        "camera_label": cam_label,
        "observer_matches_camera": bool(label == cam_label),
        "sagittal_clearance_deg": round(clearance_deg, 2),
        "min_perturbed_clearance_deg": round(min_p_clearance, 2),
        "lateral_mm": round(lateral_mm, 2),
        "anchor_sep_mm": round(anc_dist_mm, 2),
        "camera_du_norm": round(cam_du_norm, 4),
    }


def certify_intrinsic_front_t3(
    frame: BopFrame,
    subject_inst: BopGtInstance,
    target_inst: BopGtInstance,
    local_fwd_axis: tuple[float, float, float],
    *,
    perturb_rot_deg: float = PERTURB_ROT_DEG,
    perturb_trans_mm: float = PERTURB_TRANS_MM,
) -> dict[str, Any]:
    """Certify T3 intrinsic-front ('from subject's own front') with pose-perturbation stability."""
    sub_tier, sub_px = classify_instance_visibility(subject_inst, frame)
    if sub_tier != "visible_clear":
        return {"passed": False, "reason": f"subject_not_clearly_visible({sub_tier},post560={sub_px:.1f})"}
    tgt_tier, tgt_px = classify_instance_visibility(target_inst, frame)
    if tgt_tier not in {"visible_clear", "visible_messy_sliver"}:
        return {"passed": False, "reason": f"target_not_visible({tgt_tier},post560={tgt_px:.1f})"}

    local_fwd = _normalize(np.asarray(local_fwd_axis, dtype=np.float64))
    if local_fwd is None:
        return {"passed": False, "reason": "zero_local_fwd_axis"}

    p_sub = subject_inst.cam_t_m2c
    p_tgt = target_inst.cam_t_m2c
    up = _frame_up_in_cam(frame)
    fwd_cam = subject_inst.cam_R_m2c @ local_fwd

    label, clearance_deg, lateral_mm = _eval_observer_side(p_sub, fwd_cam, p_tgt, up)
    if label is None:
        return {"passed": False, "reason": "degenerate_intrinsic_geometry"}
    if clearance_deg < MIN_T3_SAGITTAL_CLEARANCE_DEG or abs(lateral_mm) < MIN_T3_LATERAL_MARGIN_MM:
        return {
            "passed": False,
            "reason": f"insufficient_clearance(deg={clearance_deg:.1f},lat_mm={abs(lateral_mm):.1f})",
        }

    cam_label, cam_du_norm = _camera_frame_left_right(frame, p_sub, p_tgt)

    # Pose perturbation survival (±2° rotation on subject, ±15 mm translation).
    min_p_clearance = clearance_deg
    for axis in ("x", "y", "z"):
        for sign in (-1.0, 1.0):
            fwd_p = (_rot_matrix_axis_deg(axis, sign * perturb_rot_deg) @ subject_inst.cam_R_m2c) @ local_fwd
            p_lbl, p_clr, _ = _eval_observer_side(p_sub, fwd_p, p_tgt, up)
            if p_lbl != label or p_clr < MIN_T3_PERTURBED_CLEARANCE_DEG:
                return {"passed": False, "reason": f"rot_perturbation_unstable({axis},{sign})"}
            min_p_clearance = min(min_p_clearance, p_clr)

    for shift in (
        np.array([+perturb_trans_mm, 0.0, 0.0]),
        np.array([-perturb_trans_mm, 0.0, 0.0]),
        np.array([0.0, 0.0, +perturb_trans_mm]),
        np.array([0.0, 0.0, -perturb_trans_mm]),
    ):
        p_lbl, p_clr, _ = _eval_observer_side(p_sub, fwd_cam, p_tgt + shift, up)
        if p_lbl != label or p_clr < MIN_T3_PERTURBED_CLEARANCE_DEG:
            return {"passed": False, "reason": "trans_perturbation_unstable"}
        min_p_clearance = min(min_p_clearance, p_clr)

    return {
        "passed": True,
        "reason": "ok",
        "label": label,
        "camera_label": cam_label,
        "observer_matches_camera": (label == cam_label) if cam_label is not None else None,
        "sagittal_clearance_deg": round(clearance_deg, 2),
        "min_perturbed_clearance_deg": round(min_p_clearance, 2),
        "lateral_mm": round(lateral_mm, 2),
        "camera_du_norm": round(cam_du_norm, 4),
    }


# ---------------------------------------------------------------------------
# Prompt Formatting & Image Export Helpers
# ---------------------------------------------------------------------------


def _format_inspect_answer(evidence: str, seen: str, answer: str, next_action: str) -> str:
    return f"Evidence: {evidence}\nSeen: {seen}\nAnswer: {answer}\nNext: {next_action}"


def _build_halo_messages(num_images: int, question: str, answer: str) -> list[dict[str, Any]]:
    user_content: list[dict[str, Any]] = [{"type": "image"} for _ in range(num_images)]
    user_content.append({"type": "text", "text": question})
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [{"type": "text", "text": answer}]},
    ]


def _render_bare_mcq(
    stem: str,
    choices: list[tuple[str, bool, bool]],
    rng: random.Random,
    *,
    partition: str = "train",
) -> dict[str, Any]:
    """Permute 4 MCQ choices randomly across (A)-(D), returning prompt, answer, options, and gold/abstention letters."""
    if len(choices) != 4:
        raise ValueError(f"Expected exactly 4 MCQ choices, got {len(choices)}")
    shuffled = list(choices)
    rng.shuffle(shuffled)
    options: dict[str, str] = {}
    gold_opt: str | None = None
    abst_opt: str | None = None
    for letter, (text, is_gold, is_abst) in zip(MCQ_OPTIONS, shuffled, strict=True):
        options[letter] = text
        if is_gold:
            gold_opt = letter
        if is_abst:
            abst_opt = letter
    if gold_opt is None:
        raise ValueError("MCQ choices must contain exactly one gold option")
    opt_line = "  ".join(f"({letter}) {options[letter]}" for letter in MCQ_OPTIONS)
    cue = BARE_MCQ_FORMAT_INSTRUCTION_BY_PARTITION.get(partition, BARE_MCQ_FORMAT_INSTRUCTION)
    prompt = f"{stem} {cue}\n{opt_line}"
    return {
        "prompt": prompt,
        "answer": f"({gold_opt})",
        "gold_option": gold_opt,
        "abstention_option": abst_opt,
        "options": options,
    }


def _export_upright_frame_image(
    frame: BopFrame,
    images_dir: Path,
    dataset: str,
    cache: dict[tuple[str, str, int], tuple[str, str]],
) -> tuple[str, str]:
    """Save an EXIF-safe upright RGB JPEG copy into `images_dir` once per `(dataset, scene_id, im_id)`."""
    key = (dataset, frame.scene_id, frame.im_id)
    if key in cache:
        return cache[key]
    images_dir.mkdir(parents=True, exist_ok=True)
    rel_name = f"images/{dataset}_{frame.scene_id}_{frame.im_id:06d}.jpg"
    out_path = images_dir.parent / rel_name
    img = load_upright_rgb(frame.rgb_path)
    sha = compute_image_pixel_sha256(img)
    if not out_path.exists():
        img.save(out_path, format="JPEG", quality=92, subsampling=0)
    cache[key] = (rel_name, sha)
    return rel_name, sha


def _balance_binary_candidates(
    candidates: list[dict[str, Any]],
    *,
    key_fn: Any,
    limit: int,
    rng: random.Random,
    max_per_scene: int | None = None,
    max_per_object: int | None = None,
) -> list[dict[str, Any]]:
    """Select up to `limit` candidates balancing two semantic classes while respecting scene/object caps."""
    by_label: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for cand in candidates:
        by_label[key_fn(cand)].append(cand)
    labels = sorted(by_label.keys(), key=str)
    for lbl in labels:
        rng.shuffle(by_label[lbl])

    selected: list[dict[str, Any]] = []
    scene_counts: Counter[str] = Counter()
    obj_counts: Counter[str] = Counter()
    cursors = dict.fromkeys(labels, 0)

    while len(selected) < limit:
        progressed = False
        for lbl in labels:
            if len(selected) >= limit:
                break
            bucket = by_label[lbl]
            while cursors[lbl] < len(bucket):
                item = bucket[cursors[lbl]]
                cursors[lbl] += 1
                sid = str(item["real_scene_id"])
                oid = str(item.get("primary_object_key", ""))
                if max_per_scene is not None and scene_counts[sid] >= max_per_scene:
                    continue
                if max_per_object is not None and oid and obj_counts[oid] >= max_per_object:
                    continue
                selected.append(item)
                scene_counts[sid] += 1
                if oid:
                    obj_counts[oid] += 1
                progressed = True
                break
        if not progressed:
            break
    return selected


# ---------------------------------------------------------------------------
# Builder 1: Train Real Anchor (Arm H ONLY — HB CC0-1.0 + LM CC-BY-4.0)
# ---------------------------------------------------------------------------


def build_hb_lm_train_anchor(
    hb_root: Path | None,
    lm_root: Path | None,
    output_dir: Path,
    *,
    seed: int = 42,
    target_t2: int = 96,
    target_t3: int = 160,
    max_per_scene: int = 40,
    max_per_object: int = 40,
    min_distinct_scenes: int = MIN_HB_LM_DISTINCT_SCENES,
    require_min_scenes: bool = True,
    max_frames_per_scene: int | None = 80,
) -> dict[str, Any]:
    """Build Arm H Train Real Anchor from HB (CC0-1.0) + LM (CC-BY-4.0).

    Strict invariants enforced:
      - 100% routed into answerable forced-choice `mcq_bare` (`include_abstention_option=False`).
      - 0 `Inspect` rows and 0 abstention-MCQ rows (`I(Y; D | S) = 0`).
      - T2 (two-view reveal/reconcile) + T3 (70% intrinsic-front where unambiguous / 30% directed-anchor).
      - Balanced semantic answers + randomly permuted option letters (A-D).
      - Verifies `>= min_distinct_scenes` distinct real scenes across HB + LM.
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    img_cache: dict[tuple[str, str, int], tuple[str, str]] = {}

    scenes: list[BopScene] = []
    if hb_root is not None and hb_root.exists():
        scenes.extend(load_bop_scenes(hb_root, "hb", max_frames_per_scene=max_frames_per_scene))
    if lm_root is not None and lm_root.exists():
        scenes.extend(load_bop_scenes(lm_root, "lm", max_frames_per_scene=max_frames_per_scene))

    if not scenes:
        raise ValueError("No valid HB or LM BOP scenes found for train real anchor")

    t2_candidates: list[dict[str, Any]] = []
    t3_intrinsic_candidates: list[dict[str, Any]] = []
    t3_directed_candidates: list[dict[str, Any]] = []

    for scene in scenes:
        ds = scene.dataset
        real_scene_id = f"{ds}_{scene.scene_id}"
        license_str = BOP_DATASET_LICENSES[ds]
        intrinsic_axes = HB_INTRINSIC_FRONT_AXES if ds == "hb" else LM_INTRINSIC_FRONT_AXES

        # Index clear visible instances per frame
        vis_by_frame: list[tuple[BopFrame, list[BopGtInstance]]] = []
        for frame in scene.frames:
            # Reject duplicate obj_id in same frame to guarantee unambiguous referents
            oid_counts = Counter(inst.obj_id for inst in frame.instances)
            clear_insts: list[BopGtInstance] = []
            for inst in frame.instances:
                if oid_counts[inst.obj_id] > 1:
                    continue
                tier, _ = classify_instance_visibility(inst, frame)
                if tier == "visible_clear":
                    clear_insts.append(inst)
            if clear_insts:
                vis_by_frame.append((frame, clear_insts))

        # --- T2 two-view forced-choice candidates ---
        n_vf = len(vis_by_frame)
        if n_vf >= 2:
            # Sample well-spaced pairs across the scene
            step = max(1, n_vf // 16)
            sampled_frames = vis_by_frame[::step]
            for i in range(len(sampled_frames)):
                f1, insts1 = sampled_frames[i]
                for j in range(i + 1, len(sampled_frames)):
                    f2, insts2 = sampled_frames[j]
                    # Multi-object T2 relative-to-anchor (preferred for HB / multi-object LM)
                    if len(insts2) >= 2:
                        baseline = compute_camera_baseline_deg(f1, f2)
                        if baseline is None or not (15.0 <= baseline <= 120.0):
                            continue
                        for a_idx in range(len(insts2)):
                            for b_idx in range(len(insts2)):
                                if a_idx == b_idx:
                                    continue
                                anc = insts2[a_idx]
                                tgt = insts2[b_idx]
                                side, du_norm = _camera_frame_left_right(f2, anc.cam_t_m2c, tgt.cam_t_m2c)
                                if side is None:
                                    continue
                                t2_candidates.append(
                                    {
                                        "dataset": ds,
                                        "license": license_str,
                                        "scene_id": scene.scene_id,
                                        "real_scene_id": real_scene_id,
                                        "frame1": f1,
                                        "frame2": f2,
                                        "target_inst": tgt,
                                        "anchor_inst": anc,
                                        "semantic_answer": side,
                                        "baseline_deg": round(baseline, 2),
                                        "du_norm": round(du_norm, 4),
                                        "kind": "multi_obj_reconcile",
                                        "primary_object_key": f"{ds}_{tgt.obj_id}",
                                    }
                                )
                    elif len(insts1) == 1 and len(insts2) == 1 and insts1[0].obj_id == insts2[0].obj_id:
                        # Single-object real tabletop scenes (e.g., standard LineMOD scenes):
                        # 2-view camera shift confirming target's left/right image side in Photo 2.
                        tgt = insts2[0]
                        baseline = compute_camera_baseline_deg(f1, f2, shared_inst_key=(tgt.inst_idx, tgt.obj_id))
                        if baseline is None or not (15.0 <= baseline <= 120.0):
                            continue
                        fx = float(f2.cam_K[0, 0])
                        cx = float(f2.cam_K[0, 2])
                        u_norm = (fx * (float(tgt.cam_t_m2c[0]) / max(float(tgt.cam_t_m2c[2]), 1.0)) + cx) / float(
                            f2.width
                        )
                        if abs(u_norm - 0.5) < 0.08:
                            continue
                        side = "right" if u_norm > 0.5 else "left"
                        t2_candidates.append(
                            {
                                "dataset": ds,
                                "license": license_str,
                                "scene_id": scene.scene_id,
                                "real_scene_id": real_scene_id,
                                "frame1": f1,
                                "frame2": f2,
                                "target_inst": tgt,
                                "anchor_inst": None,
                                "semantic_answer": side,
                                "baseline_deg": round(baseline, 2),
                                "du_norm": round(u_norm - 0.5, 4),
                                "kind": "single_obj_view2_side",
                                "primary_object_key": f"{ds}_{tgt.obj_id}",
                            }
                        )

        # --- T3 forced-choice candidates (70% intrinsic-front / 30% directed-anchor) ---
        step_t3 = max(1, len(vis_by_frame) // 20)
        for frame, clear_insts in vis_by_frame[::step_t3]:
            if len(clear_insts) >= 2:
                # Intrinsic-front T3 (only unambiguous oriented objects)
                for sub in clear_insts:
                    if sub.obj_id not in intrinsic_axes:
                        continue
                    for tgt in clear_insts:
                        if tgt.obj_id == sub.obj_id:
                            continue
                        cert = certify_intrinsic_front_t3(frame, sub, tgt, intrinsic_axes[sub.obj_id])
                        if not cert["passed"]:
                            continue
                        t3_intrinsic_candidates.append(
                            {
                                "dataset": ds,
                                "license": license_str,
                                "scene_id": scene.scene_id,
                                "real_scene_id": real_scene_id,
                                "frame": frame,
                                "subject_inst": sub,
                                "anchor_inst": None,
                                "target_inst": tgt,
                                "semantic_answer": cert["label"],
                                "cert": cert,
                                "is_directed_anchor": False,
                                "primary_object_key": f"{ds}_{sub.obj_id}",
                            }
                        )

            if len(clear_insts) >= 3:
                # Directed-anchor T3 ("Imagine standing at the {subject} facing {anchor}: left or right?")
                for sub in clear_insts:
                    for anc in clear_insts:
                        if anc.obj_id == sub.obj_id:
                            continue
                        for tgt in clear_insts:
                            if tgt.obj_id in (sub.obj_id, anc.obj_id):
                                continue
                            cert = certify_directed_anchor_t3(frame, sub, anc, tgt)
                            if not cert["passed"]:
                                continue
                            t3_directed_candidates.append(
                                {
                                    "dataset": ds,
                                    "license": license_str,
                                    "scene_id": scene.scene_id,
                                    "real_scene_id": real_scene_id,
                                    "frame": frame,
                                    "subject_inst": sub,
                                    "anchor_inst": anc,
                                    "target_inst": tgt,
                                    "semantic_answer": cert["label"],
                                    "cert": cert,
                                    "is_directed_anchor": True,
                                    "primary_object_key": f"{ds}_{tgt.obj_id}",
                                }
                            )

    selected_t2 = _balance_binary_candidates(
        t2_candidates,
        key_fn=lambda c: c["semantic_answer"],
        limit=target_t2,
        rng=rng,
        max_per_scene=max_per_scene,
        max_per_object=max_per_object,
    )

    target_t3_intrinsic = round(target_t3 * 0.70)
    target_t3_directed = target_t3 - target_t3_intrinsic
    selected_t3_int = _balance_binary_candidates(
        t3_intrinsic_candidates,
        key_fn=lambda c: c["semantic_answer"],
        limit=target_t3_intrinsic,
        rng=rng,
        max_per_scene=max_per_scene,
        max_per_object=max_per_object,
    )
    selected_t3_dir = _balance_binary_candidates(
        t3_directed_candidates,
        key_fn=lambda c: (c["semantic_answer"], bool(c["cert"]["observer_matches_camera"])),
        limit=target_t3_directed,
        rng=rng,
        max_per_scene=max_per_scene,
        max_per_object=max_per_object,
    )
    # If one T3 sub-pool was under-supplied on a small corpus, top up from the other without losing balance.
    if len(selected_t3_int) + len(selected_t3_dir) < target_t3:
        rem = target_t3 - len(selected_t3_int) - len(selected_t3_dir)
        used_int = {id(x) for x in selected_t3_int}
        used_dir = {id(x) for x in selected_t3_dir}
        extra_int = [c for c in t3_intrinsic_candidates if id(c) not in used_int]
        extra_dir = [c for c in t3_directed_candidates if id(c) not in used_dir]
        if len(selected_t3_int) < target_t3_intrinsic and extra_dir:
            selected_t3_dir.extend(
                _balance_binary_candidates(
                    extra_dir,
                    key_fn=lambda c: c["semantic_answer"],
                    limit=rem,
                    rng=rng,
                    max_per_scene=max_per_scene,
                    max_per_object=max_per_object,
                )
            )
        elif len(selected_t3_dir) < target_t3_directed and extra_int:
            selected_t3_int.extend(
                _balance_binary_candidates(
                    extra_int,
                    key_fn=lambda c: c["semantic_answer"],
                    limit=rem,
                    rng=rng,
                    max_per_scene=max_per_scene,
                    max_per_object=max_per_object,
                )
            )

    records: list[dict[str, Any]] = []

    # Emit T2 forced-choice mcq_bare records (NEVER Inspect, NEVER abstention!)
    for idx, cand in enumerate(selected_t2):
        ds = cand["dataset"]
        f1: BopFrame = cand["frame1"]
        f2: BopFrame = cand["frame2"]
        tgt: BopGtInstance = cand["target_inst"]
        anc: BopGtInstance | None = cand["anchor_inst"]
        tgt_name = resolve_object_referent(ds, tgt.obj_id)

        img1_rel, sha1 = _export_upright_frame_image(f1, images_dir, ds, img_cache)
        img2_rel, sha2 = _export_upright_frame_image(f2, images_dir, ds, img_cache)

        sem_ans = str(cand["semantic_answer"])
        is_left = sem_ans == "left"
        if anc is not None:
            anc_name = resolve_object_referent(ds, anc.obj_id)
            stem = (
                f"Compare Photo 1 and Photo 2 carefully: in Photo 2's camera view, "
                f"is the {tgt_name} to the left or right of the {anc_name}?"
            )
            tmpl_id = "bop_train_t2_fc_anchor_0"
            asset_ids = [f"bop_{ds}_obj_{tgt.obj_id:06d}", f"bop_{ds}_obj_{anc.obj_id:06d}"]
            choices = [
                (f"Left of {anc_name}", is_left, False),
                (f"Right of {anc_name}", not is_left, False),
                (f"Above {anc_name}", False, False),
                (f"Below {anc_name}", False, False),
            ]
        else:
            stem = (
                f"Compare Photo 1 and Photo 2 carefully: in Photo 2, "
                f"does the {tgt_name} sit on the left half or right half of the frame?"
            )
            tmpl_id = "bop_train_t2_fc_view2_0"
            asset_ids = [f"bop_{ds}_obj_{tgt.obj_id:06d}"]
            choices = [
                ("Left half", is_left, False),
                ("Right half", not is_left, False),
                ("Top edge", False, False),
                ("Bottom edge", False, False),
            ]

        mcq = _render_bare_mcq(stem, choices, rng, partition="train")
        rec_id = f"bop_train_t2_{ds}_{cand['scene_id']}_{idx:04d}"
        fam_id = f"bop_train_{cand['real_scene_id']}_t2_{f1.im_id:06d}_{f2.im_id:06d}_{idx:04d}"
        records.append(
            {
                "id": rec_id,
                "family_id": fam_id,
                "scene_id": f"bop_{cand['real_scene_id']}",
                "real_scene_id": cand["real_scene_id"],
                "cluster_id": cand["real_scene_id"],
                "group_id": fam_id,
                "dataset": ds,
                "domain": "real",
                "source": f"bop_{ds}",
                "license": cand["license"],
                "partition": "train_real_anchor",
                "task_family": "T2",
                "sub_bucket": "reveals_reconcile",
                "mode": "mcq_bare",
                "include_abstention_option": False,
                "is_unanswerable": False,
                "reference_frame": "camera",
                "is_directed_anchor": False,
                "t3_observer_type": None,
                "observer_matches_camera": None,
                "observability_tier": "visible_clear",
                "images": [img1_rel, img2_rel],
                "image_sha256": [sha1, sha2],
                "question": mcq["prompt"],
                "answer": mcq["answer"],
                "messages": _build_halo_messages(2, mcq["prompt"], mcq["answer"]),
                "gold_option": mcq["gold_option"],
                "abstention_option": None,
                "options": mcq["options"],
                "semantic_answer": sem_ans,
                "gold_evidence": "visible",
                "gold_seen": "photo2",
                "gold_answer": sem_ans,
                "gold_next": "none",
                "valid_next": ["none"],
                "template_id": tmpl_id,
                "asset_ids": asset_ids,
                "hdri_id": None,
                "camera_baseline_deg": cand["baseline_deg"],
                "certificate": {
                    "bop_dataset": ds,
                    "scene_id": cand["scene_id"],
                    "im_ids": [f1.im_id, f2.im_id],
                    "camera_baseline_deg": cand["baseline_deg"],
                    "du_norm": cand["du_norm"],
                    "forced_choice_no_abstention": True,
                },
            }
        )

    # Emit T3 forced-choice mcq_bare records (70% intrinsic-front / 30% directed-anchor)
    # Assign templates orthogonally per (obs_type, semantic_answer) so template_id never correlates with left/right!
    hb_t3_tmpl_counts: Counter[tuple[str, str]] = Counter()
    for idx, cand in enumerate([*selected_t3_int, *selected_t3_dir]):
        ds = cand["dataset"]
        frame: BopFrame = cand["frame"]
        sub: BopGtInstance = cand["subject_inst"]
        anc: BopGtInstance | None = cand["anchor_inst"]
        tgt: BopGtInstance = cand["target_inst"]
        sub_name = resolve_object_referent(ds, sub.obj_id)
        tgt_name = resolve_object_referent(ds, tgt.obj_id)
        img_rel, sha = _export_upright_frame_image(frame, images_dir, ds, img_cache)

        sem_ans = str(cand["semantic_answer"])
        is_left = sem_ans == "left"
        if cand["is_directed_anchor"]:
            assert anc is not None
            anc_name = resolve_object_referent(ds, anc.obj_id)
            pool = DIRECTED_ANCHOR_TEMPLATES["train"]
            obs_type = "directed_anchor"
            t_idx = hb_t3_tmpl_counts[(obs_type, sem_ans)] % len(pool)
            hb_t3_tmpl_counts[(obs_type, sem_ans)] += 1
            stem = pool[t_idx].format(subject=sub_name, anchor=anc_name, target=tgt_name)
            tmpl_id = f"bop_train_t3_directed_{t_idx}"
            asset_ids = [
                f"bop_{ds}_obj_{sub.obj_id:06d}",
                f"bop_{ds}_obj_{anc.obj_id:06d}",
                f"bop_{ds}_obj_{tgt.obj_id:06d}",
            ]
        else:
            pool = INTRINSIC_FRONT_TEMPLATES["train"]
            obs_type = "intrinsic_front"
            t_idx = hb_t3_tmpl_counts[(obs_type, sem_ans)] % len(pool)
            hb_t3_tmpl_counts[(obs_type, sem_ans)] += 1
            stem = pool[t_idx].format(subject=sub_name, target=tgt_name)
            tmpl_id = f"bop_train_t3_intrinsic_{t_idx}"
            asset_ids = [f"bop_{ds}_obj_{sub.obj_id:06d}", f"bop_{ds}_obj_{tgt.obj_id:06d}"]

        choices = [
            ("Left side", is_left, False),
            ("Right side", not is_left, False),
            ("Straight ahead", False, False),
            ("Directly behind", False, False),
        ]
        mcq = _render_bare_mcq(stem, choices, rng, partition="train")
        rec_id = f"bop_train_t3_{ds}_{cand['scene_id']}_{idx:04d}"
        fam_id = f"bop_train_{cand['real_scene_id']}_t3_{frame.im_id:06d}_{idx:04d}"
        records.append(
            {
                "id": rec_id,
                "family_id": fam_id,
                "scene_id": f"bop_{cand['real_scene_id']}",
                "real_scene_id": cand["real_scene_id"],
                "cluster_id": cand["real_scene_id"],
                "group_id": fam_id,
                "dataset": ds,
                "domain": "real",
                "source": f"bop_{ds}",
                "license": cand["license"],
                "partition": "train_real_anchor",
                "task_family": "T3",
                "sub_bucket": obs_type,
                "mode": "mcq_bare",
                "include_abstention_option": False,
                "is_unanswerable": False,
                "reference_frame": "subject",
                "is_directed_anchor": bool(cand["is_directed_anchor"]),
                "t3_observer_type": obs_type,
                "observer_matches_camera": cand["cert"].get("observer_matches_camera"),
                "observability_tier": "visible_clear",
                "images": [img_rel],
                "image_sha256": [sha],
                "question": mcq["prompt"],
                "answer": mcq["answer"],
                "messages": _build_halo_messages(1, mcq["prompt"], mcq["answer"]),
                "gold_option": mcq["gold_option"],
                "abstention_option": None,
                "options": mcq["options"],
                "semantic_answer": sem_ans,
                "gold_evidence": "visible",
                "gold_seen": "photo1",
                "gold_answer": sem_ans,
                "gold_next": "none",
                "valid_next": ["none"],
                "template_id": tmpl_id,
                "asset_ids": asset_ids,
                "hdri_id": None,
                "certificate": {
                    "bop_dataset": ds,
                    "scene_id": cand["scene_id"],
                    "im_id": frame.im_id,
                    "forced_choice_no_abstention": True,
                    **cand["cert"],
                },
            }
        )

    # Hard fail-closed domain-independence invariants (I(Y; D | S) = 0).
    for r in records:
        if r["mode"] != "mcq_bare":
            raise AssertionError(f"Train real anchor row {r['id']} has forbidden mode={r['mode']!r}")
        if r["include_abstention_option"] or r["abstention_option"] is not None or r["is_unanswerable"]:
            raise AssertionError(f"Train real anchor row {r['id']} leaked abstention/unanswerable flag!")

    distinct_scenes = sorted({str(r["real_scene_id"]) for r in records})
    if require_min_scenes and len(distinct_scenes) < min_distinct_scenes:
        raise ValueError(
            f"HB/LM train real anchor yielded only {len(distinct_scenes)} distinct real scenes "
            f"(requires >= {min_distinct_scenes}): {distinct_scenes}"
        )

    records_path = output_dir / "records.jsonl"
    records_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )

    manifest = {
        "schema_version": "v5-bop-train-anchor",
        "partition": "train_real_anchor",
        "datasets_present": sorted({str(r["dataset"]) for r in records}),
        "licenses": sorted({str(r["license"]) for r in records}),
        "n_records": len(records),
        "n_distinct_real_scenes": len(distinct_scenes),
        "distinct_real_scenes": distinct_scenes,
        "meets_min_distinct_scenes": len(distinct_scenes) >= min_distinct_scenes,
        "task_counts": dict(sorted(Counter(r["task_family"] for r in records).items())),
        "t3_observer_type_counts": dict(
            sorted(Counter(str(r["t3_observer_type"]) for r in records if r["task_family"] == "T3").items())
        ),
        "mode_counts": dict(sorted(Counter(r["mode"] for r in records).items())),
        "gold_option_counts": dict(sorted(Counter(str(r["gold_option"]) for r in records).items())),
        "semantic_answer_counts": dict(sorted(Counter(str(r["semantic_answer"]) for r in records).items())),
        "abstention_rows": sum(1 for r in records if r["include_abstention_option"] or r["abstention_option"]),
        "inspect_rows": sum(1 for r in records if r["mode"] != "mcq_bare"),
        "records_jsonl": records_path.name,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Per-Component License / Attribution & Full-Frame CPU Visibility Census
# ---------------------------------------------------------------------------


def get_bop_component_attribution(
    dataset: str,
    obj_ids: list[int] | tuple[int, ...] | set[int],
) -> dict[str, Any]:
    """Return exact per-component license & attribution metadata for a BOP row."""
    ds = validate_bop_dataset_name(dataset)
    base = BOP_DATASET_ATTRIBUTION[ds]
    unique_ids = sorted({int(oid) for oid in obj_ids})
    components: list[dict[str, Any]] = []
    for oid in unique_ids:
        entry: dict[str, Any] = {
            "dataset": ds,
            "obj_id": oid,
            "asset_id": f"bop_{ds}_obj_{oid:06d}",
            "name": resolve_object_referent(ds, oid),
            "spdx_license": base["spdx_license"],
            "license_url": base["license_url"],
            "attribution_required": bool(base["attribution_required"]),
        }
        if ds == "hb":
            entry["category"] = HB_OBJECT_CATEGORIES.get(oid, "unknown")
            note = HB_OBJECT_COMPONENT_NOTES.get(oid)
            if note:
                entry["component_note"] = note
        elif ds == "lm":
            entry["category"] = "household_clutter"
        components.append(entry)

    return {
        "dataset": ds,
        "full_name": base["full_name"],
        "spdx_license": base["spdx_license"],
        "license_name": base["license_name"],
        "license_url": base["license_url"],
        "share_alike": bool(base["share_alike"]),
        "non_commercial": bool(base["non_commercial"]),
        "attribution_required": bool(base["attribution_required"]),
        "upstream_hf_repo": base["upstream_hf_repo"],
        "upstream_bop_url": base["upstream_bop_url"],
        "citation": base["citation"],
        "bop_citation": base["bop_citation"],
        "object_components": components,
    }


def summarize_bop_bundle_licenses(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize exact per-component dataset licenses, row/scene/object counts, and composite attribution notice."""
    by_ds: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_ds[str(rec["dataset"])].append(rec)

    components: dict[str, Any] = {}
    any_attr_required = False
    for ds in sorted(by_ds):
        ds_rows = by_ds[ds]
        meta = BOP_DATASET_ATTRIBUTION[ds]
        any_attr_required = any_attr_required or bool(meta["attribution_required"])
        scenes = sorted({str(r["real_scene_id"]) for r in ds_rows})
        assets = sorted({str(aid) for r in ds_rows for aid in (r.get("asset_ids") or [])})
        comp_obj: dict[str, Any] = {
            **meta,
            "n_rows": len(ds_rows),
            "n_distinct_scenes": len(scenes),
            "distinct_scenes": scenes,
            "n_distinct_objects": len(assets),
            "asset_ids": assets,
        }
        if ds == "hb":
            cat_counts: Counter[str] = Counter()
            overlap_assets: list[dict[str, Any]] = []
            for aid in assets:
                digits = aid.rsplit("_", 1)[-1]
                if digits.isdigit():
                    oid = int(digits)
                    cat_counts[HB_OBJECT_CATEGORIES.get(oid, "unknown")] += 1
                    if oid in HB_OBJECT_COMPONENT_NOTES:
                        overlap_assets.append(
                            {
                                "asset_id": aid,
                                "obj_id": oid,
                                "name": HB_OBJECT_NAMES.get(oid, f"obj_{oid}"),
                                "note": HB_OBJECT_COMPONENT_NOTES[oid],
                            }
                        )
            comp_obj["hb_object_category_counts"] = dict(sorted(cat_counts.items()))
            comp_obj["hb_physical_heritage_notes"] = overlap_assets
        components[ds] = comp_obj

    spdx_list = sorted({str(BOP_DATASET_ATTRIBUTION[ds]["spdx_license"]) for ds in by_ds})
    if set(by_ds.keys()) == {"hb", "lm"}:
        composite_notice = (
            "Composite HB+LM bundle: HomebrewedDB (hb) rows are dedicated under CC0-1.0 (no attribution required); "
            "LINEMOD (lm) rows are licensed under CC-BY-4.0 (attribution required: Hinterstoisser et al., ACCV 2012 "
            "+ Hodan et al., ECCV 2018). Zero ShareAlike (SA) and zero NonCommercial (NC) terms."
        )
    elif any_attr_required:
        composite_notice = (
            f"Permissive bundle ({', '.join(spdx_list)}); attribution required per component citation. "
            "Zero ShareAlike (SA) and zero NonCommercial (NC) terms."
        )
    else:
        composite_notice = (
            f"Permissive bundle ({', '.join(spdx_list)}); no attribution legally required. "
            "Zero ShareAlike (SA) and zero NonCommercial (NC) terms."
        )

    return {
        "component_spdx_licenses": spdx_list,
        "share_alike_present": False,
        "non_commercial_present": False,
        "composite_attribution_required": any_attr_required,
        "composite_notice": composite_notice,
        "components": components,
    }


def _baseline_summary_stats(vals: list[float]) -> dict[str, float | int | None]:
    if not vals:
        return {"n": 0, "min": None, "mean": None, "median": None, "max": None}
    s = sorted(vals)
    return {
        "n": len(s),
        "min": round(s[0], 2),
        "mean": round(sum(s) / len(s), 2),
        "median": round(s[len(s) // 2], 2),
        "max": round(s[-1], 2),
    }


def _frame_single_obj_half(
    frame: BopFrame, inst: BopGtInstance, *, min_offset: float = 0.09
) -> tuple[str | None, float]:
    """Return `('left'|'right', u_norm - 0.5)` for a single target relative to image center."""
    if inst.cam_t_m2c[2] <= 50.0 or frame.width <= 0:
        return None, 0.0
    fx = float(frame.cam_K[0, 0])
    cx = float(frame.cam_K[0, 2])
    u_norm = (fx * (float(inst.cam_t_m2c[0]) / float(inst.cam_t_m2c[2])) + cx) / float(frame.width)
    offset = u_norm - 0.5
    if abs(offset) < min_offset:
        return None, offset
    return ("right" if offset > 0.0 else "left"), offset


def _discover_scene_true2view_candidates(
    scene: BopScene,
    *,
    max_sampled_frames: int = 36,
    min_baseline_deg: float = 20.0,
    max_baseline_deg: float = 175.0,
    min_pair_du_norm: float = 0.07,
    min_selector_du_norm: float = 0.07,
    use_mask: bool = False,
    max_swap_pairs_per_scene: int = 64,
    max_consistency_per_scene: int = 128,
) -> dict[str, Any]:
    """Discover truly Photo-1-dependent 2-view candidates spanning the full orbit of one rigid BOP scene.

    Returns:
      - `swap_flip_pairs`: fixed Photo 2 + `(obj_a, obj_b, anchor)` + two Photo 1 frames `(f1_a, f1_b)`
        where swapping Photo 1 flips which of `(obj_a, obj_b)` is leftmost (and rightmost) AND flips
        the gold `left`/`right` answer relative to `anchor` in Photo 2.
      - `consistency_paired_groups`: fixed Photo 2 + `(anchor, target)` (or single target) + two Photo 1
        frames `(f1_same, f1_flip)` where swapping Photo 1 flips cross-view consistency `same <-> flipped`!
      - `consistency_same`: unpaired cross-view `same` candidates.
      - `consistency_flipped`: unpaired cross-view `flipped` candidates.
    """
    ds = scene.dataset
    real_scene_id = f"{ds}_{scene.scene_id}"
    license_str = BOP_DATASET_LICENSES[ds]

    # Sample evenly across the ENTIRE sequence (never truncating at the first 80 frames!).
    step = max(1, len(scene.frames) // max(2, max_sampled_frames))
    sampled_frames = list(scene.frames[::step])
    if scene.frames and sampled_frames[-1].im_id != scene.frames[-1].im_id:
        sampled_frames.append(scene.frames[-1])

    clear_by_frame: list[tuple[BopFrame, dict[int, BopGtInstance]]] = []
    for frame in sampled_frames:
        oid_counts = Counter(inst.obj_id for inst in frame.instances)
        cmap: dict[int, BopGtInstance] = {}
        for inst in frame.instances:
            if oid_counts[inst.obj_id] > 1:
                continue
            tier, _ = classify_instance_visibility(inst, frame, use_mask=use_mask)
            if tier == "visible_clear":
                cmap[inst.obj_id] = inst
        if cmap:
            clear_by_frame.append((frame, cmap))

    swap_flip_pairs: list[dict[str, Any]] = []
    consistency_paired_groups: list[dict[str, Any]] = []
    consistency_same: list[dict[str, Any]] = []
    consistency_flipped: list[dict[str, Any]] = []

    if len(clear_by_frame) < 2:
        return {
            "swap_flip_pairs": swap_flip_pairs,
            "consistency_paired_groups": consistency_paired_groups,
            "consistency_same": consistency_same,
            "consistency_flipped": consistency_flipped,
        }

    # Precompute projected normalized horizontal positions per frame & object.
    u_norm_by_fi: list[dict[int, float]] = []
    for frame, cmap in clear_by_frame:
        fx = float(frame.cam_K[0, 0])
        cx = float(frame.cam_K[0, 2])
        w = max(float(frame.width), 1.0)
        umap: dict[int, float] = {}
        for oid, inst in cmap.items():
            if inst.cam_t_m2c[2] > 50.0:
                umap[oid] = (fx * (float(inst.cam_t_m2c[0]) / float(inst.cam_t_m2c[2])) + cx) / w
        u_norm_by_fi.append(umap)

    # Precompute baselines between sampled frames (O(36^2) = ~630 fast dot products).
    n_cf = len(clear_by_frame)
    baselines: dict[tuple[int, int], float] = {}
    for i in range(n_cf):
        fi = clear_by_frame[i][0]
        for j in range(i + 1, n_cf):
            fj = clear_by_frame[j][0]
            b_deg = compute_camera_baseline_deg(fi, fj)
            if b_deg is not None:
                baselines[(i, j)] = b_deg
                baselines[(j, i)] = b_deg

    # --- (a) Fixed Photo 2 + Photo-1 swap answer-flip pairs (3+ distinct objects) ---
    seen_swap_keys: set[tuple[int, int, int, int]] = set()
    for i2 in range(n_cf):
        if len(swap_flip_pairs) >= max_swap_pairs_per_scene:
            break
        f2, cmap2 = clear_by_frame[i2]
        u2 = u_norm_by_fi[i2]
        oids2 = sorted(u2.keys())
        if len(oids2) < 3:
            continue
        for anc_oid in oids2:
            if len(swap_flip_pairs) >= max_swap_pairs_per_scene:
                break
            left_oids = [o for o in oids2 if o != anc_oid and (u2[o] - u2[anc_oid]) <= -min_pair_du_norm]
            right_oids = [o for o in oids2 if o != anc_oid and (u2[o] - u2[anc_oid]) >= min_pair_du_norm]
            for o_left in left_oids:
                if len(swap_flip_pairs) >= max_swap_pairs_per_scene:
                    break
                for o_right in right_oids:
                    if len(swap_flip_pairs) >= max_swap_pairs_per_scene:
                        break
                    sig = (f2.im_id, anc_oid, min(o_left, o_right), max(o_left, o_right))
                    if sig in seen_swap_keys:
                        continue
                    # Find f1_a where o_left is clearly left of o_right, AND f1_b where o_right is clearly left of o_left!
                    f1_left_first: list[tuple[int, float, float]] = []
                    f1_right_first: list[tuple[int, float, float]] = []
                    for i1 in range(n_cf):
                        if i1 == i2:
                            continue
                        b_deg = baselines.get((i1, i2))
                        if b_deg is None or not (min_baseline_deg <= b_deg <= max_baseline_deg):
                            continue
                        u1 = u_norm_by_fi[i1]
                        if o_left not in u1 or o_right not in u1:
                            continue
                        du1 = u1[o_right] - u1[o_left]
                        if du1 >= min_selector_du_norm:
                            f1_left_first.append((i1, b_deg, du1))
                        elif du1 <= -min_selector_du_norm:
                            f1_right_first.append((i1, b_deg, -du1))
                    if not f1_left_first or not f1_right_first:
                        continue
                    # Pick the pair (i1_a, i1_b) with the closest camera baselines to f2 to avoid baseline nuisance!
                    best_pair: tuple[float, tuple[int, float, float], tuple[int, float, float]] | None = None
                    for ca in f1_left_first:
                        for cb in f1_right_first:
                            if ca[0] == cb[0]:
                                continue
                            b_gap = abs(ca[1] - cb[1])
                            if best_pair is None or b_gap < best_pair[0]:
                                best_pair = (b_gap, ca, cb)
                    if best_pair is None:
                        continue
                    _, (i1_a, b_a, sep_a), (i1_b, b_b, sep_b) = best_pair
                    seen_swap_keys.add(sig)
                    swap_flip_pairs.append(
                        {
                            "dataset": ds,
                            "license": license_str,
                            "scene_id": scene.scene_id,
                            "real_scene_id": real_scene_id,
                            "frame2": f2,
                            "frame1_left_first": clear_by_frame[i1_a][0],
                            "frame1_right_first": clear_by_frame[i1_b][0],
                            "baseline_left_first_deg": round(b_a, 2),
                            "baseline_right_first_deg": round(b_b, 2),
                            "baseline_gap_deg": round(abs(b_a - b_b), 2),
                            "f1_sep_left_first_norm": round(sep_a, 4),
                            "f1_sep_right_first_norm": round(sep_b, 4),
                            "anchor_oid": anc_oid,
                            "left_in_f2_oid": o_left,
                            "right_in_f2_oid": o_right,
                            "f2_du_left_norm": round(u2[o_left] - u2[anc_oid], 4),
                            "f2_du_right_norm": round(u2[o_right] - u2[anc_oid], 4),
                            "primary_object_key": f"{ds}_{anc_oid}",
                        }
                    )

    # --- (b) Cross-view relative left/right stays-same vs flips (multi-obj & single-obj fallback) ---
    seen_cons_pairs: set[tuple[int, int, int | None]] = set()
    for i2 in range(n_cf):
        f2, cmap2 = clear_by_frame[i2]
        u2 = u_norm_by_fi[i2]
        oids2 = sorted(u2.keys())
        if len(oids2) >= 2:
            for a_idx, anc_oid in enumerate(oids2):
                for tgt_oid in oids2[a_idx + 1 :]:
                    du2 = u2[tgt_oid] - u2[anc_oid]
                    if abs(du2) < min_pair_du_norm:
                        continue
                    side2 = "right" if du2 > 0.0 else "left"
                    same_f1s: list[tuple[int, float, float, str]] = []
                    flip_f1s: list[tuple[int, float, float, str]] = []
                    for i1 in range(n_cf):
                        if i1 == i2:
                            continue
                        b_deg = baselines.get((i1, i2))
                        if b_deg is None or not (min_baseline_deg <= b_deg <= max_baseline_deg):
                            continue
                        u1 = u_norm_by_fi[i1]
                        if anc_oid not in u1 or tgt_oid not in u1:
                            continue
                        du1 = u1[tgt_oid] - u1[anc_oid]
                        if abs(du1) < min_pair_du_norm:
                            continue
                        side1 = "right" if du1 > 0.0 else "left"
                        if side1 == side2:
                            same_f1s.append((i1, b_deg, du1, side1))
                        else:
                            flip_f1s.append((i1, b_deg, du1, side1))

                    if (
                        same_f1s
                        and flip_f1s
                        and (f2.im_id, tgt_oid, anc_oid) not in seen_cons_pairs
                        and len(consistency_paired_groups) < max_consistency_per_scene
                    ):
                        best_c: tuple[float, tuple[int, float, float, str], tuple[int, float, float, str]] | None = (
                            None
                        )
                        for cs in same_f1s:
                            for cf in flip_f1s:
                                if cs[0] == cf[0]:
                                    continue
                                gap = abs(cs[1] - cf[1])
                                if best_c is None or gap < best_c[0]:
                                    best_c = (gap, cs, cf)
                        if best_c is not None:
                            _, (is1, bs, dus, s1_same), (if1, bf, duf, s1_flip) = best_c
                            seen_cons_pairs.add((f2.im_id, tgt_oid, anc_oid))
                            consistency_paired_groups.append(
                                {
                                    "dataset": ds,
                                    "license": license_str,
                                    "scene_id": scene.scene_id,
                                    "real_scene_id": real_scene_id,
                                    "kind": "multi_obj_consistency",
                                    "frame2": f2,
                                    "frame1_same": clear_by_frame[is1][0],
                                    "frame1_flip": clear_by_frame[if1][0],
                                    "baseline_same_deg": round(bs, 2),
                                    "baseline_flip_deg": round(bf, 2),
                                    "baseline_gap_deg": round(abs(bs - bf), 2),
                                    "anchor_oid": anc_oid,
                                    "target_oid": tgt_oid,
                                    "side2": side2,
                                    "side1_same": s1_same,
                                    "side1_flip": s1_flip,
                                    "du2_norm": round(du2, 4),
                                    "du1_same_norm": round(dus, 4),
                                    "du1_flip_norm": round(duf, 4),
                                    "primary_object_key": f"{ds}_{tgt_oid}",
                                }
                            )
                    mid_b = 0.5 * (min_baseline_deg + max_baseline_deg)
                    if same_f1s and len(consistency_same) < max_consistency_per_scene:
                        is1, bs, dus, s1_same = min(same_f1s, key=lambda x: abs(x[1] - mid_b))
                        consistency_same.append(
                            {
                                "dataset": ds,
                                "license": license_str,
                                "scene_id": scene.scene_id,
                                "real_scene_id": real_scene_id,
                                "kind": "multi_obj_consistency",
                                "frame1": clear_by_frame[is1][0],
                                "frame2": f2,
                                "anchor_oid": anc_oid,
                                "target_oid": tgt_oid,
                                "side1": s1_same,
                                "side2": side2,
                                "consistency": "same",
                                "baseline_deg": round(bs, 2),
                                "du1_norm": round(dus, 4),
                                "du2_norm": round(du2, 4),
                                "primary_object_key": f"{ds}_{tgt_oid}",
                            }
                        )
                    if flip_f1s and len(consistency_flipped) < max_consistency_per_scene:
                        if1, bf, duf, s1_flip = min(flip_f1s, key=lambda x: abs(x[1] - mid_b))
                        consistency_flipped.append(
                            {
                                "dataset": ds,
                                "license": license_str,
                                "scene_id": scene.scene_id,
                                "real_scene_id": real_scene_id,
                                "kind": "multi_obj_consistency",
                                "frame1": clear_by_frame[if1][0],
                                "frame2": f2,
                                "anchor_oid": anc_oid,
                                "target_oid": tgt_oid,
                                "side1": s1_flip,
                                "side2": side2,
                                "consistency": "flipped",
                                "baseline_deg": round(bf, 2),
                                "du1_norm": round(duf, 4),
                                "du2_norm": round(du2, 4),
                                "primary_object_key": f"{ds}_{tgt_oid}",
                            }
                        )
        elif len(oids2) == 1:
            # Single-object scene (standard LINEMOD): horizontal image-half consistency between Photo 1 and Photo 2.
            tgt_oid = oids2[0]
            side2, off2 = _frame_single_obj_half(f2, cmap2[tgt_oid])
            if side2 is None:
                continue
            same_s: list[tuple[int, float, float, str]] = []
            flip_s: list[tuple[int, float, float, str]] = []
            for i1 in range(n_cf):
                if i1 == i2:
                    continue
                b_deg = baselines.get((i1, i2))
                if b_deg is None or not (min_baseline_deg <= b_deg <= max_baseline_deg):
                    continue
                f1, cmap1 = clear_by_frame[i1]
                if len(cmap1) != 1 or tgt_oid not in cmap1:
                    continue
                side1, off1 = _frame_single_obj_half(f1, cmap1[tgt_oid])
                if side1 is None:
                    continue
                if side1 == side2:
                    same_s.append((i1, b_deg, off1, side1))
                else:
                    flip_s.append((i1, b_deg, off1, side1))
            if (
                same_s
                and flip_s
                and (f2.im_id, tgt_oid, None) not in seen_cons_pairs
                and len(consistency_paired_groups) < max_consistency_per_scene
            ):
                best_sc: tuple[float, tuple[int, float, float, str], tuple[int, float, float, str]] | None = None
                for cs in same_s:
                    for cf in flip_s:
                        if cs[0] == cf[0]:
                            continue
                        gap = abs(cs[1] - cf[1])
                        if best_sc is None or gap < best_sc[0]:
                            best_sc = (gap, cs, cf)
                if best_sc is not None:
                    _, (is1, bs, os1, s1_same), (if1, bf, of1, s1_flip) = best_sc
                    seen_cons_pairs.add((f2.im_id, tgt_oid, None))
                    consistency_paired_groups.append(
                        {
                            "dataset": ds,
                            "license": license_str,
                            "scene_id": scene.scene_id,
                            "real_scene_id": real_scene_id,
                            "kind": "single_obj_half_consistency",
                            "frame2": f2,
                            "frame1_same": clear_by_frame[is1][0],
                            "frame1_flip": clear_by_frame[if1][0],
                            "baseline_same_deg": round(bs, 2),
                            "baseline_flip_deg": round(bf, 2),
                            "baseline_gap_deg": round(abs(bs - bf), 2),
                            "anchor_oid": None,
                            "target_oid": tgt_oid,
                            "side2": side2,
                            "side1_same": s1_same,
                            "side1_flip": s1_flip,
                            "du2_norm": round(off2, 4),
                            "du1_same_norm": round(os1, 4),
                            "du1_flip_norm": round(of1, 4),
                            "primary_object_key": f"{ds}_{tgt_oid}",
                        }
                    )
            mid_bs = 0.5 * (min_baseline_deg + max_baseline_deg)
            if same_s and len(consistency_same) < max_consistency_per_scene:
                is1, bs, os1, s1_same = min(same_s, key=lambda x: abs(x[1] - mid_bs))
                consistency_same.append(
                    {
                        "dataset": ds,
                        "license": license_str,
                        "scene_id": scene.scene_id,
                        "real_scene_id": real_scene_id,
                        "kind": "single_obj_half_consistency",
                        "frame1": clear_by_frame[is1][0],
                        "frame2": f2,
                        "anchor_oid": None,
                        "target_oid": tgt_oid,
                        "side1": s1_same,
                        "side2": side2,
                        "consistency": "same",
                        "baseline_deg": round(bs, 2),
                        "du1_norm": round(os1, 4),
                        "du2_norm": round(off2, 4),
                        "primary_object_key": f"{ds}_{tgt_oid}",
                    }
                )
            if flip_s and len(consistency_flipped) < max_consistency_per_scene:
                if1, bf, of1, s1_flip = min(flip_s, key=lambda x: abs(x[1] - mid_bs))
                consistency_flipped.append(
                    {
                        "dataset": ds,
                        "license": license_str,
                        "scene_id": scene.scene_id,
                        "real_scene_id": real_scene_id,
                        "kind": "single_obj_half_consistency",
                        "frame1": clear_by_frame[if1][0],
                        "frame2": f2,
                        "anchor_oid": None,
                        "target_oid": tgt_oid,
                        "side1": s1_flip,
                        "side2": side2,
                        "consistency": "flipped",
                        "baseline_deg": round(bf, 2),
                        "du1_norm": round(of1, 4),
                        "du2_norm": round(off2, 4),
                        "primary_object_key": f"{ds}_{tgt_oid}",
                    }
                )

    return {
        "swap_flip_pairs": swap_flip_pairs,
        "consistency_paired_groups": consistency_paired_groups,
        "consistency_same": consistency_same,
        "consistency_flipped": consistency_flipped,
    }


def census_bop_visibility(
    dataset_root: Path,
    dataset: str,
    *,
    split_subdir: str | None = None,
    max_frames_per_scene: int | None = None,
    require_rgb: bool = False,
    certify_depth: bool = True,
    max_depth_checks_per_scene_obj: int | None = None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Run an exhaustive full-frame CPU visibility & occlusion census across ALL scenes of a BOP dataset.

    Strictly partitions every GT instance into disjoint buckets separating:
      - missing `scene_gt_info.json` file / frame entry / instance entry / core visibility fields
      - out-of-FOV (`px_count_all == 0`, `px_count_visib == 0`, `visib_fract == 0.0`)
      - true depth-certified `0`-px in-frame hidden (`certify_bop_real_occlusion` passed)
      - depth-rejected `0`-px in-frame hidden (with per-reason counts)
      - unverified `0`-px in-frame hidden (when depth or CAD mesh is unavailable / `certify_depth=False`)
      - ultra-sliver (`0 < visib_fract < 0.05` OR `px_count_visib > 0` with rounded `visib_fract == 0.0`)
      - partial `[0.05, 0.15)`, messy sliver `[0.15, 0.45)`, and clear visible `>= 0.45`.
    """
    ds = validate_bop_dataset_name(dataset)
    scenes = load_bop_scenes(
        dataset_root,
        ds,
        split_subdir=split_subdir,
        max_frames_per_scene=max_frames_per_scene,
        require_rgb=require_rgb,
    )
    meshes: dict[int, PlyMesh] = {}
    if certify_depth:
        all_oids = {inst.obj_id for sc in scenes for fr in sc.frames for inst in fr.instances}
        meshes = load_bop_meshes(dataset_root, obj_ids=all_oids)

    bucket_names = (
        "missing_gt_info_file",
        "missing_frame_gt_info",
        "missing_instance_gt_info",
        "missing_visibility_fields",
        "inconsistent_zero_px_nonzero_vf",
        "out_of_fov_zero_px",
        "zero_visib_in_frame_depth_certified",
        "zero_visib_in_frame_depth_rejected",
        "zero_visib_in_frame_unverified",
        "ultra_sliver_0_to_005",
        "partial_005_to_015",
        "sliver_015_to_045",
        "visible_clear_ge_045",
    )
    totals: dict[str, int] = dict.fromkeys(bucket_names, 0)
    missing_field_hist: Counter[str] = Counter()
    depth_reject_hist: Counter[str] = Counter()
    total_frames = 0
    total_instances = 0
    per_scene: dict[str, Any] = {}
    in_frame_zero_records: list[dict[str, Any]] = []
    t2v_totals: Counter[str] = Counter()

    for scene in scenes:
        total_frames += len(scene.frames)
        sc_buckets: dict[str, int] = dict.fromkeys(bucket_names, 0)
        sc_depth_rejects: Counter[str] = Counter()
        depth_cache: dict[int, np.ndarray] = {}

        # Index best clear witness frame per (inst_idx, obj_id) across the FULL scene.
        best_witness_by_key: dict[tuple[int, int], tuple[BopFrame, BopGtInstance]] = {}
        witness_count_by_key: Counter[tuple[int, int]] = Counter()
        for fr in scene.frames:
            for inst in fr.instances:
                if not inst.has_gt_info:
                    continue
                tier, _ = classify_instance_visibility(inst, fr, use_mask=False)
                if tier == "visible_clear":
                    key = (inst.inst_idx, inst.obj_id)
                    witness_count_by_key[key] += 1
                    prev = best_witness_by_key.get(key)
                    if prev is None or inst.visib_fract > prev[1].visib_fract:
                        best_witness_by_key[key] = (fr, inst)

        checked_per_key: Counter[tuple[int, int]] = Counter()
        sc_objs: set[int] = set()
        sc_min_vf_in_frame: float | None = None

        for fr in scene.frames:
            for inst in fr.instances:
                total_instances += 1
                sc_objs.add(inst.obj_id)
                if not inst.has_gt_info:
                    mf = inst.missing_info_fields
                    for f_name in mf:
                        missing_field_hist[f_name] += 1
                    if "scene_gt_info_file" in mf:
                        b = "missing_gt_info_file"
                    elif "frame_gt_info" in mf:
                        b = "missing_frame_gt_info"
                    elif "instance_gt_info" in mf:
                        b = "missing_instance_gt_info"
                    else:
                        b = "missing_visibility_fields"
                    sc_buckets[b] += 1
                    totals[b] += 1
                    continue

                vf = inst.visib_fract
                px_all = inst.px_count_all
                px_vis = inst.px_count_visib
                if px_all > 0 and (sc_min_vf_in_frame is None or vf < sc_min_vf_in_frame):
                    sc_min_vf_in_frame = vf

                if px_vis == 0 and vf > 0.0:
                    b = "inconsistent_zero_px_nonzero_vf"
                elif px_vis == 0 and vf == 0.0:
                    if px_all == 0:
                        b = "out_of_fov_zero_px"
                    else:
                        key = (inst.inst_idx, inst.obj_id)
                        mesh = meshes.get(inst.obj_id)
                        w_pair = best_witness_by_key.get(key)
                        has_depth_file = fr.depth_path is not None and fr.depth_path.exists()
                        under_cap = (
                            max_depth_checks_per_scene_obj is None
                            or checked_per_key[key] < max_depth_checks_per_scene_obj
                        )
                        cert_status = "unverified"
                        cert_reason = "depth_certification_skipped"
                        if certify_depth and under_cap and has_depth_file and mesh is not None and w_pair is not None:
                            checked_per_key[key] += 1
                            if fr.im_id not in depth_cache:
                                assert fr.depth_path is not None
                                depth_cache[fr.im_id] = load_depth_mm(fr.depth_path, fr.depth_scale)
                            cert = certify_bop_real_occlusion(
                                scene_id=scene.scene_id,
                                hidden_frame=fr,
                                hidden_inst=inst,
                                witness_frame=w_pair[0],
                                witness_inst=w_pair[1],
                                mesh=mesh,
                                depth_mm=depth_cache[fr.im_id],
                            )
                            if cert.passed:
                                b = "zero_visib_in_frame_depth_certified"
                                cert_status = "depth_certified"
                                cert_reason = "ok"
                            else:
                                b = "zero_visib_in_frame_depth_rejected"
                                cert_status = "depth_rejected"
                                cert_reason = cert.reason.split("(", 1)[0]
                                sc_depth_rejects[cert_reason] += 1
                                depth_reject_hist[cert_reason] += 1
                        else:
                            if certify_depth and w_pair is None:
                                b = "zero_visib_in_frame_depth_rejected"
                                cert_status = "depth_rejected"
                                cert_reason = "no_clear_witness_in_scene"
                                sc_depth_rejects[cert_reason] += 1
                                depth_reject_hist[cert_reason] += 1
                            else:
                                b = "zero_visib_in_frame_unverified"
                                if not certify_depth:
                                    cert_reason = "certify_depth_disabled"
                                elif not under_cap:
                                    cert_reason = "depth_check_cap_reached"
                                elif not has_depth_file:
                                    cert_reason = "depth_png_not_present_locally"
                                else:
                                    cert_reason = "cad_mesh_not_present_locally"
                        in_frame_zero_records.append(
                            {
                                "scene_id": scene.scene_id,
                                "im_id": fr.im_id,
                                "inst_idx": inst.inst_idx,
                                "obj_id": inst.obj_id,
                                "object_name": resolve_object_referent(ds, inst.obj_id),
                                "px_count_all": px_all,
                                "px_count_valid": inst.px_count_valid,
                                "bbox_obj": list(inst.bbox_obj),
                                "witness_clear_frame_count": int(witness_count_by_key[key]),
                                "status": cert_status,
                                "reason": cert_reason,
                            }
                        )
                elif (0.0 < vf < ULTRA_SLIVER_MAX_VISIB_FRACT) or (vf == 0.0 and px_vis > 0):
                    b = "ultra_sliver_0_to_005"
                elif vf < MIN_ANSWERABLE_VISIB_FRACT:
                    b = "partial_005_to_015"
                elif vf < MIN_WITNESS_VISIB_FRACT:
                    b = "sliver_015_to_045"
                else:
                    b = "visible_clear_ge_045"
                sc_buckets[b] += 1
                totals[b] += 1

        t2v = _discover_scene_true2view_candidates(scene, use_mask=False)
        sc_t2v = {
            "photo1_anchor_swap_flip_pairs": len(t2v["swap_flip_pairs"]),
            "cross_view_side_paired_flip_groups": len(t2v["consistency_paired_groups"]),
            "cross_view_side_same_cands": len(t2v["consistency_same"]),
            "cross_view_side_flipped_cands": len(t2v["consistency_flipped"]),
        }
        for k_t, v_t in sc_t2v.items():
            t2v_totals[k_t] += v_t

        per_scene[scene.scene_id] = {
            "n_frames": len(scene.frames),
            "frame_id_min": scene.frames[0].im_id if scene.frames else None,
            "frame_id_max": scene.frames[-1].im_id if scene.frames else None,
            "n_instances": sum(sc_buckets.values()),
            "n_distinct_objects": len(sc_objs),
            "object_ids": sorted(sc_objs),
            "min_visib_fract_in_frame": round(sc_min_vf_in_frame, 6) if sc_min_vf_in_frame is not None else None,
            "buckets": sc_buckets,
            "depth_cert_reject_reasons": dict(sorted(sc_depth_rejects.items())),
            "true_2view_candidates": sc_t2v,
        }

    # Exhaustiveness check: disjoint partition must sum identically to total GT instances!
    if sum(totals.values()) != total_instances:
        raise AssertionError(f"Census bucket sum mismatch: {sum(totals.values())} != {total_instances}")

    report = {
        "schema_version": "v5-bop-full-visibility-census",
        "dataset": ds,
        "attribution": BOP_DATASET_ATTRIBUTION[ds],
        "max_frames_per_scene": max_frames_per_scene,
        "certify_depth_enabled": certify_depth,
        "n_scenes": len(scenes),
        "n_total_frames": total_frames,
        "n_total_gt_instances": total_instances,
        "total_missing_gt_info": (
            totals["missing_gt_info_file"]
            + totals["missing_frame_gt_info"]
            + totals["missing_instance_gt_info"]
            + totals["missing_visibility_fields"]
        ),
        "total_raw_zero_visib_in_frame": (
            totals["zero_visib_in_frame_depth_certified"]
            + totals["zero_visib_in_frame_depth_rejected"]
            + totals["zero_visib_in_frame_unverified"]
        ),
        "buckets": totals,
        "missing_field_counts": dict(sorted(missing_field_hist.items())),
        "depth_cert_reject_reasons": dict(sorted(depth_reject_hist.items())),
        "true_2view_candidate_totals": dict(sorted(t2v_totals.items())),
        "in_frame_zero_visib_candidates": in_frame_zero_records,
        "per_scene": per_scene,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# Builder 1b (Additive): True-2-View Multi-Format Real Anchor (`hb_lm_train_v2_true2view`)
# ---------------------------------------------------------------------------


def build_hb_lm_train_v2_true2view(
    hb_root: Path | None,
    lm_root: Path | None,
    output_dir: Path,
    *,
    seed: int = 42,
    target_swap_flip_pairs: int = 48,
    target_consistency_pairs: int = 48,
    target_t3: int = 128,
    max_open_abstain_pairs: int = 32,
    max_pairs_per_scene: int = 16,
    max_per_object: int = 48,
    min_distinct_scenes: int = MIN_HB_LM_DISTINCT_SCENES,
    require_min_scenes: bool = True,
    max_frames_per_scene: int | None = None,
    min_baseline_deg: float = 20.0,
    max_baseline_deg: float = 175.0,
    include_open_abstain: bool = True,
    use_mask_for_visibility: bool = False,
) -> dict[str, Any]:
    """Build additive True-2-View + Multi-Format real HB/LM training anchor (`hb_lm_train_v2_true2view`).

    Keeps legacy `build_hb_lm_train_anchor` untouched for controlled baseline Arm H comparisons while fixing
    the Photo-2-only shortcut (`multi_obj_reconcile` / `single_obj_view2_side`):
      (a) Atomic Photo-1 swap answer-flip pairs (`photo1_anchor_swap_flip`, shared `pair_group_id`):
          EXACT same Photo 2 & prompt stem; swapping Photo 1 flips which object is selected in Photo 1
          and flips the gold `left`/`right` answer in Photo 2 (`mcq_bare` & `short_answer`).
      (b) Balanced 50/50 cross-view left/right `same` vs `flipped` pairs (`cross_view_side_consistency`,
          shared `pair_group_id` whenever paired on fixed Photo 2; `mcq_bare`, `yes_no`, `short_answer`).
      (c) Full-frame CPU visibility census (`census.json`) strictly separating missing fields, out-of-FOV,
          true depth-certified `0`-px hidden, and `0 < f < 0.05` ultra-slivers.
      (d) Exact per-component `HB` (`CC0-1.0`) / `LM` (`CC-BY-4.0`) license & attribution metadata plus
          depth-certified `open_abstain` rows (with witnessed next-view moves) matched 1:1 with visible
          `yes_no` rows ONLY when genuine `certify_bop_real_occlusion` hidden frames exist.
    """
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    img_cache: dict[tuple[str, str, int], tuple[str, str]] = {}

    scenes: list[BopScene] = []
    meshes_by_ds: dict[str, dict[int, PlyMesh]] = {"hb": {}, "lm": {}}
    census_by_ds: dict[str, Any] = {}
    if hb_root is not None and hb_root.exists():
        hb_scenes = load_bop_scenes(hb_root, "hb", max_frames_per_scene=max_frames_per_scene)
        scenes.extend(hb_scenes)
        if include_open_abstain and hb_scenes:
            hb_oids = {inst.obj_id for sc in hb_scenes for fr in sc.frames for inst in fr.instances}
            meshes_by_ds["hb"] = load_bop_meshes(hb_root, obj_ids=hb_oids)
        census_by_ds["hb"] = census_bop_visibility(
            hb_root,
            "hb",
            max_frames_per_scene=max_frames_per_scene,
            require_rgb=True,
            certify_depth=include_open_abstain,
            max_depth_checks_per_scene_obj=8,
        )
    if lm_root is not None and lm_root.exists():
        lm_scenes = load_bop_scenes(lm_root, "lm", max_frames_per_scene=max_frames_per_scene)
        scenes.extend(lm_scenes)
        if include_open_abstain and lm_scenes:
            lm_oids = {inst.obj_id for sc in lm_scenes for fr in sc.frames for inst in fr.instances}
            meshes_by_ds["lm"] = load_bop_meshes(lm_root, obj_ids=lm_oids)
        census_by_ds["lm"] = census_bop_visibility(
            lm_root,
            "lm",
            max_frames_per_scene=max_frames_per_scene,
            require_rgb=True,
            certify_depth=include_open_abstain,
            max_depth_checks_per_scene_obj=8,
        )

    if not scenes:
        raise ValueError("No valid HB or LM BOP scenes found for hb_lm_train_v2_true2view")

    all_swap_pairs: list[dict[str, Any]] = []
    all_cons_paired: list[dict[str, Any]] = []
    all_cons_same: list[dict[str, Any]] = []
    all_cons_flip: list[dict[str, Any]] = []
    all_t3_int: list[dict[str, Any]] = []
    all_t3_dir: list[dict[str, Any]] = []
    all_occ_pairs: list[dict[str, Any]] = []

    for scene in scenes:
        ds = scene.dataset
        real_scene_id = f"{ds}_{scene.scene_id}"
        license_str = BOP_DATASET_LICENSES[ds]
        intrinsic_axes = HB_INTRINSIC_FRONT_AXES if ds == "hb" else LM_INTRINSIC_FRONT_AXES

        t2v = _discover_scene_true2view_candidates(
            scene,
            min_baseline_deg=min_baseline_deg,
            max_baseline_deg=max_baseline_deg,
            use_mask=use_mask_for_visibility,
        )
        all_swap_pairs.extend(t2v["swap_flip_pairs"])
        all_cons_paired.extend(t2v["consistency_paired_groups"])
        all_cons_same.extend(t2v["consistency_same"])
        all_cons_flip.extend(t2v["consistency_flipped"])

        # Collect T3 single-view candidates evenly across the FULL sequence (not just first 80 frames).
        step_t3 = max(1, len(scene.frames) // 24)
        for frame in scene.frames[::step_t3]:
            oid_counts = Counter(inst.obj_id for inst in frame.instances)
            clear_insts = [
                inst
                for inst in frame.instances
                if oid_counts[inst.obj_id] == 1
                and classify_instance_visibility(inst, frame, use_mask=use_mask_for_visibility)[0] == "visible_clear"
            ]
            if len(clear_insts) >= 2:
                for sub in clear_insts:
                    if sub.obj_id not in intrinsic_axes:
                        continue
                    for tgt in clear_insts:
                        if tgt.obj_id == sub.obj_id:
                            continue
                        cert = certify_intrinsic_front_t3(frame, sub, tgt, intrinsic_axes[sub.obj_id])
                        if cert["passed"]:
                            all_t3_int.append(
                                {
                                    "dataset": ds,
                                    "license": license_str,
                                    "scene_id": scene.scene_id,
                                    "real_scene_id": real_scene_id,
                                    "frame": frame,
                                    "subject_inst": sub,
                                    "anchor_inst": None,
                                    "target_inst": tgt,
                                    "semantic_answer": str(cert["label"]),
                                    "cert": cert,
                                    "is_directed_anchor": False,
                                    "primary_object_key": f"{ds}_{sub.obj_id}",
                                }
                            )
            if len(clear_insts) >= 3:
                for sub in clear_insts:
                    for anc in clear_insts:
                        if anc.obj_id == sub.obj_id:
                            continue
                        for tgt in clear_insts:
                            if tgt.obj_id in (sub.obj_id, anc.obj_id):
                                continue
                            cert = certify_directed_anchor_t3(frame, sub, anc, tgt)
                            if cert["passed"]:
                                all_t3_dir.append(
                                    {
                                        "dataset": ds,
                                        "license": license_str,
                                        "scene_id": scene.scene_id,
                                        "real_scene_id": real_scene_id,
                                        "frame": frame,
                                        "subject_inst": sub,
                                        "anchor_inst": anc,
                                        "target_inst": tgt,
                                        "semantic_answer": str(cert["label"]),
                                        "cert": cert,
                                        "is_directed_anchor": True,
                                        "primary_object_key": f"{ds}_{tgt.obj_id}",
                                    }
                                )

        # Optional (d) true depth-certified hidden frames for concise `open_abstain` + matched visible `yes_no`.
        if include_open_abstain and max_open_abstain_pairs > 0 and meshes_by_ds[ds]:
            witnesses_by_key: dict[tuple[int, int], list[tuple[BopFrame, BopGtInstance]]] = defaultdict(list)
            hidden_raw_by_key: dict[tuple[int, int], list[tuple[BopFrame, BopGtInstance]]] = defaultdict(list)
            for fr in scene.frames:
                oid_cnt = Counter(inst.obj_id for inst in fr.instances)
                for inst in fr.instances:
                    if oid_cnt[inst.obj_id] > 1 or not inst.has_gt_info:
                        continue
                    tier, _ = classify_instance_visibility(inst, fr, use_mask=False)
                    key = (inst.inst_idx, inst.obj_id)
                    if tier == "visible_clear":
                        witnesses_by_key[key].append((fr, inst))
                    elif tier == "zero_visible" and inst.px_count_all > 0:
                        hidden_raw_by_key[key].append((fr, inst))

            depth_cache: dict[int, np.ndarray] = {}
            for key, hid_list in hidden_raw_by_key.items():
                w_list = witnesses_by_key.get(key, [])
                mesh = meshes_by_ds[ds].get(key[1])
                if not w_list or mesh is None:
                    continue
                w_frame, w_inst = max(w_list, key=lambda p: p[1].visib_fract)
                w_frames_sampled = [wf for wf, _ in w_list[:: max(1, len(w_list) // 48)]]
                h_step = max(1, len(hid_list) // 8)
                for h_frame, h_inst in hid_list[::h_step]:
                    if h_frame.depth_path is None or not h_frame.depth_path.exists():
                        continue
                    if h_frame.im_id not in depth_cache:
                        depth_cache[h_frame.im_id] = load_depth_mm(h_frame.depth_path, h_frame.depth_scale)
                    cert = certify_bop_real_occlusion(
                        scene_id=scene.scene_id,
                        hidden_frame=h_frame,
                        hidden_inst=h_inst,
                        witness_frame=w_frame,
                        witness_inst=w_inst,
                        mesh=mesh,
                        depth_mm=depth_cache[h_frame.im_id],
                    )
                    if not cert.passed:
                        continue
                    valid_moves: list[str] = []
                    for wf in w_frames_sampled:
                        act, _ = classify_relative_camera_move(h_frame, wf, shared_inst_key=key)
                        if act is not None and act not in valid_moves:
                            valid_moves.append(act)
                            if len(valid_moves) >= 4:
                                break
                    if not valid_moves:
                        # Require an actual witnessed revealing camera move direction (never fabricated!).
                        continue
                    all_occ_pairs.append(
                        {
                            "dataset": ds,
                            "license": license_str,
                            "scene_id": scene.scene_id,
                            "real_scene_id": real_scene_id,
                            "obj_id": key[1],
                            "inst_idx": key[0],
                            "hidden_frame": h_frame,
                            "witness_frame": w_frame,
                            "valid_next": valid_moves,
                            "gold_next": valid_moves[0],
                            "cert": cert,
                            "primary_object_key": f"{ds}_{key[1]}",
                        }
                    )

    def _select_scene_balanced(
        pool: list[dict[str, Any]],
        *,
        limit: int,
        cap_per_scene: int,
        prefer_min_key: Any | None = None,
    ) -> list[dict[str, Any]]:
        if limit <= 0 or not pool:
            return []
        by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in pool:
            by_sc[str(item["real_scene_id"])].append(item)
        sc_keys = sorted(by_sc.keys())
        rng.shuffle(sc_keys)
        for sk in sc_keys:
            rng.shuffle(by_sc[sk])
            if prefer_min_key is not None:
                by_sc[sk].sort(key=prefer_min_key)
        cursors = dict.fromkeys(sc_keys, 0)
        sc_used: Counter[str] = Counter()
        obj_used: Counter[str] = Counter()
        out: list[dict[str, Any]] = []
        while len(out) < limit:
            progressed = False
            for sk in sc_keys:
                if len(out) >= limit:
                    break
                if sc_used[sk] >= cap_per_scene:
                    continue
                bucket = by_sc[sk]
                while cursors[sk] < len(bucket):
                    cand = bucket[cursors[sk]]
                    cursors[sk] += 1
                    ok_key = str(cand.get("primary_object_key", ""))
                    if ok_key and obj_used[ok_key] >= max_per_object:
                        continue
                    out.append(cand)
                    sc_used[sk] += 1
                    if ok_key:
                        obj_used[ok_key] += 1
                    progressed = True
                    break
            if not progressed:
                break
        return out

    selected_swaps = _select_scene_balanced(
        all_swap_pairs,
        limit=target_swap_flip_pairs,
        cap_per_scene=max_pairs_per_scene,
        prefer_min_key=lambda c: float(c["baseline_gap_deg"]),
    )
    selected_cons_groups = _select_scene_balanced(
        all_cons_paired,
        limit=target_consistency_pairs,
        cap_per_scene=max_pairs_per_scene,
        prefer_min_key=lambda c: float(c["baseline_gap_deg"]),
    )
    rem_cons_pairs = max(0, target_consistency_pairs - len(selected_cons_groups))
    selected_cons_unpaired_same: list[dict[str, Any]] = []
    selected_cons_unpaired_flip: list[dict[str, Any]] = []
    if rem_cons_pairs > 0 and all_cons_same and all_cons_flip:
        # Greedily match unpaired same/flipped rows with closest camera_baseline_deg to suppress baseline nuisance!
        pool_s = list(all_cons_same)
        pool_f = list(all_cons_flip)
        rng.shuffle(pool_s)
        rng.shuffle(pool_f)
        pool_s.sort(key=lambda c: float(c["baseline_deg"]))
        pool_f.sort(key=lambda c: float(c["baseline_deg"]))
        used_f: set[int] = set()
        sc_u_s: Counter[str] = Counter()
        sc_u_f: Counter[str] = Counter()
        matched_pairs: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for cs in pool_s:
            best_j: int | None = None
            best_gap = math.inf
            bs = float(cs["baseline_deg"])
            for j, cf in enumerate(pool_f):
                if j in used_f:
                    continue
                gap = abs(bs - float(cf["baseline_deg"]))
                if gap < best_gap:
                    best_gap = gap
                    best_j = j
            if best_j is not None:
                used_f.add(best_j)
                matched_pairs.append((best_gap, cs, pool_f[best_j]))
        matched_pairs.sort(key=lambda x: x[0])
        for _gap, cs, cf in matched_pairs:
            if len(selected_cons_unpaired_same) >= rem_cons_pairs:
                break
            if sc_u_s[str(cs["real_scene_id"])] >= max_pairs_per_scene:
                continue
            if sc_u_f[str(cf["real_scene_id"])] >= max_pairs_per_scene:
                continue
            selected_cons_unpaired_same.append(cs)
            selected_cons_unpaired_flip.append(cf)
            sc_u_s[str(cs["real_scene_id"])] += 1
            sc_u_f[str(cf["real_scene_id"])] += 1

    selected_occ_pairs = _select_scene_balanced(
        all_occ_pairs,
        limit=max_open_abstain_pairs,
        cap_per_scene=max(2, max_pairs_per_scene // 2),
    )

    target_t3_int = round(target_t3 * 0.70)
    target_t3_dir = target_t3 - target_t3_int
    selected_t3_int = _balance_binary_candidates(
        all_t3_int,
        key_fn=lambda c: c["semantic_answer"],
        limit=target_t3_int,
        rng=rng,
        max_per_scene=max_pairs_per_scene * 2,
        max_per_object=max_per_object,
    )
    selected_t3_dir = _balance_binary_candidates(
        all_t3_dir,
        key_fn=lambda c: (c["semantic_answer"], bool(c["cert"]["observer_matches_camera"])),
        limit=target_t3_dir,
        rng=rng,
        max_per_scene=max_pairs_per_scene * 2,
        max_per_object=max_per_object,
    )
    if len(selected_t3_int) + len(selected_t3_dir) < target_t3:
        rem_t3 = target_t3 - len(selected_t3_int) - len(selected_t3_dir)
        used_i = {id(x) for x in selected_t3_int}
        used_d = {id(x) for x in selected_t3_dir}
        if len(selected_t3_int) < target_t3_int:
            selected_t3_dir.extend(
                _balance_binary_candidates(
                    [c for c in all_t3_dir if id(c) not in used_d],
                    key_fn=lambda c: c["semantic_answer"],
                    limit=rem_t3,
                    rng=rng,
                    max_per_scene=max_pairs_per_scene * 2,
                    max_per_object=max_per_object,
                )
            )
        elif len(selected_t3_dir) < target_t3_dir:
            selected_t3_int.extend(
                _balance_binary_candidates(
                    [c for c in all_t3_int if id(c) not in used_i],
                    key_fn=lambda c: c["semantic_answer"],
                    limit=rem_t3,
                    rng=rng,
                    max_per_scene=max_pairs_per_scene * 2,
                    max_per_object=max_per_object,
                )
            )

    records: list[dict[str, Any]] = []

    # --- Emit (a) Atomic Photo-1 Swap Answer-Flip Pairs (`photo1_anchor_swap_flip`) ---
    # Orthogonal full-factorial schedule across `(mode, t_i, pick_leftmost, obj_a_is_left_in_f2)` so
    # template wording NEVER aliases object mention order (`obj_a == left_in_f2`) and mode NEVER aliases
    # selector polarity (`farther left` vs `farther right`)! Also counterbalances `_a`/`_b` gold side 50/50.
    swap_modes = ("mcq_bare", "short_answer")
    n_swap_tmpls = len(TRUE_2VIEW_SWAP_FLIP_TEMPLATES)
    base_factorial: list[tuple[str, int, bool, bool]] = [
        (m, ti, pl, oa_left)
        for m in swap_modes
        for ti in range(n_swap_tmpls)
        for pl in (True, False)
        for oa_left in (True, False)
    ]
    swap_schedule: list[tuple[str, int, bool, bool]] = []
    while len(swap_schedule) < len(selected_swaps):
        block = list(base_factorial)
        rng.shuffle(block)
        swap_schedule.extend(block)
    swap_role_flip_by_cell: Counter[tuple[str, int]] = Counter()
    swap_role_parity_offset: dict[tuple[str, int], int] = {
        (m, ti): rng.randint(0, 1) for m in swap_modes for ti in range(n_swap_tmpls)
    }

    for p_idx, pair in enumerate(selected_swaps):
        ds = pair["dataset"]
        f2: BopFrame = pair["frame2"]
        f1_lf: BopFrame = pair["frame1_left_first"]
        f1_rf: BopFrame = pair["frame1_right_first"]
        anc_oid = int(pair["anchor_oid"])
        o_left = int(pair["left_in_f2_oid"])
        o_right = int(pair["right_in_f2_oid"])

        anc_name = resolve_object_referent(ds, anc_oid)
        left_name = resolve_object_referent(ds, o_left)
        right_name = resolve_object_referent(ds, o_right)
        mode, t_i, pick_leftmost, obj_a_is_left_in_f2 = swap_schedule[p_idx]
        if obj_a_is_left_in_f2:
            obj_a_name, obj_b_name = left_name, right_name
        else:
            obj_a_name, obj_b_name = right_name, left_name
        selector_phrase = "farther to the left" if pick_leftmost else "farther to the right"

        # Determine exact designated object & gold answer in f2 for BOTH Photo 1 variants!
        # In f1_lf, o_left is left of o_right. In f1_rf, o_right is left of o_left.
        if pick_leftmost:
            ans_lf, chosen_lf = "left", o_left
            ans_rf, chosen_rf = "right", o_right
        else:
            ans_lf, chosen_lf = "right", o_right
            ans_rf, chosen_rf = "left", o_left

        stem = TRUE_2VIEW_SWAP_FLIP_TEMPLATES[t_i].format(
            obj_a=obj_a_name,
            obj_b=obj_b_name,
            selector_phrase=selector_phrase,
            anchor=anc_name,
        )
        tmpl_id = f"bop_v2_t2_swap_flip_{mode}_{t_i}"
        pgrp_id = f"pgrp_{pair['real_scene_id']}_t2swap_{f2.im_id:06d}_{p_idx:04d}"
        id_a = f"bop_v2_t2_swap_{ds}_{pair['scene_id']}_{p_idx:04d}_a"
        id_b = f"bop_v2_t2_swap_{ds}_{pair['scene_id']}_{p_idx:04d}_b"
        im2_rel, sha2 = _export_upright_frame_image(f2, images_dir, ds, img_cache)
        im1_lf_rel, sha1_lf = _export_upright_frame_image(f1_lf, images_dir, ds, img_cache)
        im1_rf_rel, sha1_rf = _export_upright_frame_image(f1_rf, images_dir, ds, img_cache)
        asset_ids = [f"bop_{ds}_obj_{o_left:06d}", f"bop_{ds}_obj_{o_right:06d}", f"bop_{ds}_obj_{anc_oid:06d}"]
        attr = get_bop_component_attribution(ds, [o_left, o_right, anc_oid])

        # Balance `_a` (`flip_a`) vs `_b` (`flip_b`) gold side 50/50 within every `(mode, t_i)` cell!
        cell_k = (mode, t_i)
        a_wants_left = ((swap_role_flip_by_cell[cell_k] + swap_role_parity_offset[cell_k]) % 2) == 0
        swap_role_flip_by_cell[cell_k] += 1
        var_lf = (
            f1_lf,
            im1_lf_rel,
            sha1_lf,
            pair["baseline_left_first_deg"],
            pair["f1_sep_left_first_norm"],
            ans_lf,
            chosen_lf,
        )
        var_rf = (
            f1_rf,
            im1_rf_rel,
            sha1_rf,
            pair["baseline_right_first_deg"],
            pair["f1_sep_right_first_norm"],
            ans_rf,
            chosen_rf,
        )
        first_v, second_v = (var_lf, var_rf) if ((ans_lf == "left") == a_wants_left) else (var_rf, var_lf)
        pair_items = [
            ("flip_a", id_a, id_b, *first_v),
            ("flip_b", id_b, id_a, *second_v),
        ]
        if rng.random() < 0.5:
            pair_items.reverse()

        # Shared A-D option layout across both halves -> byte-identical counterfactual `question` text!
        swap_perm = list(range(len(MCQ_OPTIONS)))
        rng.shuffle(swap_perm)
        swap_choice_texts = [
            f"Left of {anc_name}",
            f"Right of {anc_name}",
            f"Directly above {anc_name}",
            f"Directly below {anc_name}",
        ]
        swap_opts_map = {MCQ_OPTIONS[pos]: swap_choice_texts[orig_i] for pos, orig_i in enumerate(swap_perm)}
        swap_mcq_prompt = (
            f"{stem}\n"
            + "\n".join(f"{ltr}. {swap_opts_map[ltr]}" for ltr in MCQ_OPTIONS)
            + f"\n{BARE_MCQ_FORMAT_INSTRUCTION_BY_PARTITION['train']}"
        )

        for role, rec_id, partner_id, f1_cur, im1_rel, sha1, b_deg, sep1, sem_ans, chosen_oid in pair_items:
            if mode == "mcq_bare":
                q_text = swap_mcq_prompt
                gold_opt = MCQ_OPTIONS[swap_perm.index(0 if sem_ans == "left" else 1)]
                a_text = gold_opt
                opts = dict(swap_opts_map)
            else:
                q_text = f"{stem} {SHORT_ANSWER_SIDE_CUE}"
                a_text = sem_ans
                gold_opt, opts = None, None

            records.append(
                {
                    "id": rec_id,
                    "family_id": pgrp_id,
                    "pair_group_id": pgrp_id,
                    "pair_role": role,
                    "pair_partner_id": partner_id,
                    "requires_both_views": True,
                    "scene_id": f"bop_{pair['real_scene_id']}",
                    "real_scene_id": pair["real_scene_id"],
                    "cluster_id": pair["real_scene_id"],
                    "group_id": pgrp_id,
                    "dataset": ds,
                    "domain": "real",
                    "source": f"bop_{ds}",
                    "license": attr["spdx_license"],
                    "license_url": attr["license_url"],
                    "attribution_required": attr["attribution_required"],
                    "attribution": attr,
                    "partition": "train_real_v2_true2view",
                    "task_family": "T2",
                    "sub_bucket": "photo1_anchor_swap_flip",
                    "mode": mode,
                    "include_abstention_option": False,
                    "is_unanswerable": False,
                    "reference_frame": "camera",
                    "is_directed_anchor": False,
                    "t3_observer_type": None,
                    "observer_matches_camera": None,
                    "observability_tier": "visible_clear",
                    "images": [im1_rel, im2_rel],
                    "image_sha256": [sha1, sha2],
                    "prompt_stem": stem,
                    "question": q_text,
                    "answer": a_text,
                    "messages": _build_halo_messages(2, q_text, a_text),
                    "gold_option": gold_opt,
                    "abstention_option": None,
                    "options": opts,
                    "semantic_answer": sem_ans,
                    "gold_evidence": "visible",
                    "gold_seen": "photo2",
                    "valid_seen": ["photo1", "photo2"],
                    "gold_answer": sem_ans,
                    "gold_next": "none",
                    "valid_next": ["none"],
                    "template_id": tmpl_id,
                    "asset_ids": asset_ids,
                    "hdri_id": None,
                    "camera_baseline_deg": b_deg,
                    "certificate": {
                        "bop_dataset": ds,
                        "scene_id": pair["scene_id"],
                        "im_ids": [f1_cur.im_id, f2.im_id],
                        "camera_baseline_deg": b_deg,
                        "pair_baseline_gap_deg": pair["baseline_gap_deg"],
                        "selector": "leftmost" if pick_leftmost else "rightmost",
                        "selector_is_leftmost": pick_leftmost,
                        "obj_a_is_left_in_f2": obj_a_is_left_in_f2,
                        "left_in_f2_oid": o_left,
                        "right_in_f2_oid": o_right,
                        "chosen_obj_id_from_photo1": chosen_oid,
                        "anchor_obj_id": anc_oid,
                        "f1_pair_sep_norm": sep1,
                        "f2_du_left_norm": pair["f2_du_left_norm"],
                        "f2_du_right_norm": pair["f2_du_right_norm"],
                        "photo1_swap_verified": True,
                    },
                }
            )

    # --- Emit (b) Cross-View Relative Left/Right Consistency (`same` vs `flipped`, balanced 50/50) ---
    cons_modes = ("mcq_bare", "yes_no", "short_answer")

    def _build_cons_row(
        *,
        rec_id: str,
        fam_id: str,
        pgrp_id: str | None,
        pair_role: str | None,
        partner_id: str | None,
        ds: str,
        scene_id: str,
        real_scene_id: str,
        kind: str,
        f1: BopFrame,
        f2: BopFrame,
        anc_oid: int | None,
        tgt_oid: int,
        side1: str,
        side2: str,
        consistency: str,
        b_deg: float,
        du1_norm: float,
        du2_norm: float,
        mode: str,
        t_i: int,
        mcq_perm: list[int] | None = None,
        extra_cert: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tgt_name = resolve_object_referent(ds, tgt_oid)
        if anc_oid is not None:
            anc_name = resolve_object_referent(ds, anc_oid)
            stem = TRUE_2VIEW_CONSISTENCY_MULTI_TEMPLATES[t_i].format(target=tgt_name, anchor=anc_name)
            asset_ids = [f"bop_{ds}_obj_{tgt_oid:06d}", f"bop_{ds}_obj_{anc_oid:06d}"]
            attr = get_bop_component_attribution(ds, [tgt_oid, anc_oid])
        else:
            stem = TRUE_2VIEW_CONSISTENCY_SINGLE_TEMPLATES[t_i].format(target=tgt_name)
            asset_ids = [f"bop_{ds}_obj_{tgt_oid:06d}"]
            attr = get_bop_component_attribution(ds, [tgt_oid])

        is_same = consistency == "same"
        if mode == "mcq_bare":
            choice_texts = [
                "Stayed on the same side",
                "Flipped to the opposite side",
                "Moved vertically out of view",
                "Replaced by a different object",
            ]
            if mcq_perm is not None:
                opts = {MCQ_OPTIONS[pos]: choice_texts[orig_i] for pos, orig_i in enumerate(mcq_perm)}
                q_text = (
                    f"{stem}\n"
                    + "\n".join(f"{ltr}. {opts[ltr]}" for ltr in MCQ_OPTIONS)
                    + f"\n{BARE_MCQ_FORMAT_INSTRUCTION_BY_PARTITION['train']}"
                )
                gold_opt = MCQ_OPTIONS[mcq_perm.index(0 if is_same else 1)]
                a_text = gold_opt
            else:
                choices = [
                    (choice_texts[0], is_same, False),
                    (choice_texts[1], not is_same, False),
                    (choice_texts[2], False, False),
                    (choice_texts[3], False, False),
                ]
                mcq = _render_bare_mcq(stem, choices, rng, partition="train")
                q_text, a_text = mcq["prompt"], mcq["answer"]
                gold_opt, opts = mcq["gold_option"], mcq["options"]
            sem_ans = consistency
        elif mode == "yes_no":
            q_text = f"{stem} {YES_NO_CONSISTENCY_CUE}"
            sem_ans = "yes" if is_same else "no"
            a_text = "Yes" if is_same else "No"
            gold_opt, opts = None, None
        else:
            q_text = f"{stem} {SHORT_ANSWER_CONSISTENCY_CUE}"
            sem_ans = consistency
            a_text = consistency
            gold_opt, opts = None, None

        im1_rel, sha1 = _export_upright_frame_image(f1, images_dir, ds, img_cache)
        im2_rel, sha2 = _export_upright_frame_image(f2, images_dir, ds, img_cache)
        tmpl_tag = "multi" if anc_oid is not None else "single"
        return {
            "id": rec_id,
            "family_id": fam_id,
            "pair_group_id": pgrp_id,
            "pair_role": pair_role,
            "pair_partner_id": partner_id,
            "requires_both_views": True,
            "scene_id": f"bop_{real_scene_id}",
            "real_scene_id": real_scene_id,
            "cluster_id": real_scene_id,
            "group_id": pgrp_id or fam_id,
            "dataset": ds,
            "domain": "real",
            "source": f"bop_{ds}",
            "license": attr["spdx_license"],
            "license_url": attr["license_url"],
            "attribution_required": attr["attribution_required"],
            "attribution": attr,
            "partition": "train_real_v2_true2view",
            "task_family": "T2",
            "sub_bucket": "cross_view_side_consistency",
            "consistency_label": consistency,
            "mode": mode,
            "include_abstention_option": False,
            "is_unanswerable": False,
            "reference_frame": "camera",
            "is_directed_anchor": False,
            "t3_observer_type": None,
            "observer_matches_camera": None,
            "observability_tier": "visible_clear",
            "images": [im1_rel, im2_rel],
            "image_sha256": [sha1, sha2],
            "prompt_stem": stem,
            "question": q_text,
            "answer": a_text,
            "messages": _build_halo_messages(2, q_text, a_text),
            "gold_option": gold_opt,
            "abstention_option": None,
            "options": opts,
            "semantic_answer": sem_ans,
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "valid_seen": ["photo1", "photo2"],
            "gold_answer": sem_ans,
            "gold_next": "none",
            "valid_next": ["none"],
            "template_id": f"bop_v2_t2_cons_{tmpl_tag}_{mode}_{t_i}",
            "asset_ids": asset_ids,
            "hdri_id": None,
            "camera_baseline_deg": b_deg,
            "certificate": {
                "bop_dataset": ds,
                "scene_id": scene_id,
                "kind": kind,
                "im_ids": [f1.im_id, f2.im_id],
                "side_photo1": side1,
                "side_photo2": side2,
                "consistency": consistency,
                "camera_baseline_deg": b_deg,
                "du1_norm": du1_norm,
                "du2_norm": du2_norm,
                **(extra_cert or {}),
            },
        }

    for g_idx, grp in enumerate(selected_cons_groups):
        mode = cons_modes[g_idx % len(cons_modes)]
        t_i = (g_idx // len(cons_modes)) % 2
        ds = grp["dataset"]
        f2 = grp["frame2"]
        pgrp_id = f"pgrp_{grp['real_scene_id']}_t2cons_{f2.im_id:06d}_{g_idx:04d}"
        id_s = f"bop_v2_t2_cons_{ds}_{grp['scene_id']}_{g_idx:04d}_same"
        id_f = f"bop_v2_t2_cons_{ds}_{grp['scene_id']}_{g_idx:04d}_flip"
        pair_perm = list(range(len(MCQ_OPTIONS)))
        rng.shuffle(pair_perm)
        row_s = _build_cons_row(
            rec_id=id_s,
            fam_id=pgrp_id,
            pgrp_id=pgrp_id,
            pair_role="same",
            partner_id=id_f,
            ds=ds,
            scene_id=grp["scene_id"],
            real_scene_id=grp["real_scene_id"],
            kind=grp["kind"],
            f1=grp["frame1_same"],
            f2=f2,
            anc_oid=grp["anchor_oid"],
            tgt_oid=grp["target_oid"],
            side1=grp["side1_same"],
            side2=grp["side2"],
            consistency="same",
            b_deg=grp["baseline_same_deg"],
            du1_norm=grp["du1_same_norm"],
            du2_norm=grp["du2_norm"],
            mode=mode,
            t_i=t_i,
            mcq_perm=pair_perm if mode == "mcq_bare" else None,
            extra_cert={"pair_baseline_gap_deg": grp["baseline_gap_deg"], "photo1_swap_verified": True},
        )
        row_f = _build_cons_row(
            rec_id=id_f,
            fam_id=pgrp_id,
            pgrp_id=pgrp_id,
            pair_role="flipped",
            partner_id=id_s,
            ds=ds,
            scene_id=grp["scene_id"],
            real_scene_id=grp["real_scene_id"],
            kind=grp["kind"],
            f1=grp["frame1_flip"],
            f2=f2,
            anc_oid=grp["anchor_oid"],
            tgt_oid=grp["target_oid"],
            side1=grp["side1_flip"],
            side2=grp["side2"],
            consistency="flipped",
            b_deg=grp["baseline_flip_deg"],
            du1_norm=grp["du1_flip_norm"],
            du2_norm=grp["du2_norm"],
            mode=mode,
            t_i=t_i,
            mcq_perm=pair_perm if mode == "mcq_bare" else None,
            extra_cert={"pair_baseline_gap_deg": grp["baseline_gap_deg"], "photo1_swap_verified": True},
        )
        if rng.random() < 0.5:
            records.extend((row_s, row_f))
        else:
            records.extend((row_f, row_s))

    for u_idx, (cs, cf) in enumerate(zip(selected_cons_unpaired_same, selected_cons_unpaired_flip, strict=True)):
        mode = cons_modes[(len(selected_cons_groups) + u_idx) % len(cons_modes)]
        t_i = ((len(selected_cons_groups) + u_idx) // len(cons_modes)) % 2
        for tag, cand in (("same", cs), ("flip", cf)):
            fam_id = f"bop_v2_{cand['real_scene_id']}_t2cons_u_{u_idx:04d}_{tag}"
            records.append(
                _build_cons_row(
                    rec_id=f"bop_v2_t2_cons_u_{cand['dataset']}_{cand['scene_id']}_{u_idx:04d}_{tag}",
                    fam_id=fam_id,
                    pgrp_id=None,
                    pair_role=None,
                    partner_id=None,
                    ds=cand["dataset"],
                    scene_id=cand["scene_id"],
                    real_scene_id=cand["real_scene_id"],
                    kind=cand["kind"],
                    f1=cand["frame1"],
                    f2=cand["frame2"],
                    anc_oid=cand["anchor_oid"],
                    tgt_oid=cand["target_oid"],
                    side1=cand["side1"],
                    side2=cand["side2"],
                    consistency=cand["consistency"],
                    b_deg=cand["baseline_deg"],
                    du1_norm=cand["du1_norm"],
                    du2_norm=cand["du2_norm"],
                    mode=mode,
                    t_i=t_i,
                )
            )

    # --- Emit (c) Depth-Certified `open_abstain` + matched visible `yes_no` atomic pairs ---
    for o_idx, oc in enumerate(selected_occ_pairs):
        ds = oc["dataset"]
        oid = int(oc["obj_id"])
        tgt_name = resolve_object_referent(ds, oid)
        h_frame: BopFrame = oc["hidden_frame"]
        w_frame: BopFrame = oc["witness_frame"]
        cert: OcclusionCertificate = oc["cert"]
        next_act = str(oc["gold_next"])
        valid_next = list(oc["valid_next"])
        t_i = o_idx % len(TRUE_2VIEW_OPEN_ABSTAIN_TEMPLATES)
        stem = TRUE_2VIEW_OPEN_ABSTAIN_TEMPLATES[t_i].format(target=tgt_name)
        q_text = f"{stem} {YES_NO_PRESENCE_CUE}"
        pgrp_id = f"pgrp_{oc['real_scene_id']}_t1occ_{h_frame.im_id:06d}_{o_idx:04d}"
        id_hid = f"bop_v2_t1_abstain_{ds}_{oc['scene_id']}_{o_idx:04d}"
        id_vis = f"bop_v2_t1_vis_{ds}_{oc['scene_id']}_{o_idx:04d}"
        h_rel, h_sha = _export_upright_frame_image(h_frame, images_dir, ds, img_cache)
        w_rel, w_sha = _export_upright_frame_image(w_frame, images_dir, ds, img_cache)
        attr = get_bop_component_attribution(ds, [oid])
        asset_ids = [f"bop_{ds}_obj_{oid:06d}"]
        abstain_ans = f"Cannot tell; the {tgt_name} is occluded here. Move {next_act} to inspect."
        vis_ans = f"Yes, the {tgt_name} is directly visible."

        records.append(
            {
                "id": id_hid,
                "family_id": pgrp_id,
                "pair_group_id": pgrp_id,
                "pair_role": "hidden_abstain",
                "pair_partner_id": id_vis,
                "requires_both_views": False,
                "scene_id": f"bop_{oc['real_scene_id']}",
                "real_scene_id": oc["real_scene_id"],
                "cluster_id": oc["real_scene_id"],
                "group_id": pgrp_id,
                "dataset": ds,
                "domain": "real",
                "source": f"bop_{ds}",
                "license": attr["spdx_license"],
                "license_url": attr["license_url"],
                "attribution_required": attr["attribution_required"],
                "attribution": attr,
                "partition": "train_real_v2_true2view",
                "task_family": "T1",
                "sub_bucket": "depth_certified_open_abstain",
                "mode": "open_abstain",
                "include_abstention_option": True,
                "is_unanswerable": True,
                "reference_frame": "camera",
                "is_directed_anchor": False,
                "t3_observer_type": None,
                "observer_matches_camera": None,
                "observability_tier": "depth_supported_real_occlusion",
                "images": [h_rel],
                "image_sha256": [h_sha],
                "prompt_stem": stem,
                "question": q_text,
                "answer": abstain_ans,
                "messages": _build_halo_messages(1, q_text, abstain_ans),
                "gold_option": None,
                "abstention_option": None,
                "options": None,
                "semantic_answer": "unknown",
                "gold_evidence": "hidden",
                "gold_seen": "none",
                "gold_answer": "unknown",
                "gold_next": next_act,
                "valid_next": valid_next,
                "template_id": f"bop_v2_t1_presence_{t_i}",
                "asset_ids": asset_ids,
                "hdri_id": None,
                "certificate": cert.to_dict(),
            }
        )
        records.append(
            {
                "id": id_vis,
                "family_id": pgrp_id,
                "pair_group_id": pgrp_id,
                "pair_role": "visible_confirm",
                "pair_partner_id": id_hid,
                "requires_both_views": False,
                "scene_id": f"bop_{oc['real_scene_id']}",
                "real_scene_id": oc["real_scene_id"],
                "cluster_id": oc["real_scene_id"],
                "group_id": pgrp_id,
                "dataset": ds,
                "domain": "real",
                "source": f"bop_{ds}",
                "license": attr["spdx_license"],
                "license_url": attr["license_url"],
                "attribution_required": attr["attribution_required"],
                "attribution": attr,
                "partition": "train_real_v2_true2view",
                "task_family": "T1",
                "sub_bucket": "visible_matched_confirm",
                "mode": "yes_no",
                "include_abstention_option": False,
                "is_unanswerable": False,
                "reference_frame": "camera",
                "is_directed_anchor": False,
                "t3_observer_type": None,
                "observer_matches_camera": None,
                "observability_tier": "visible_clear",
                "images": [w_rel],
                "image_sha256": [w_sha],
                "prompt_stem": stem,
                "question": q_text,
                "answer": vis_ans,
                "messages": _build_halo_messages(1, q_text, vis_ans),
                "gold_option": None,
                "abstention_option": None,
                "options": None,
                "semantic_answer": "yes",
                "gold_evidence": "visible",
                "gold_seen": "photo1",
                "gold_answer": "yes",
                "gold_next": "none",
                "valid_next": ["none"],
                "template_id": f"bop_v2_t1_presence_{t_i}",
                "asset_ids": asset_ids,
                "hdri_id": None,
                "certificate": {
                    "bop_dataset": ds,
                    "scene_id": oc["scene_id"],
                    "im_id": w_frame.im_id,
                    "inst_idx": oc["inst_idx"],
                    "obj_id": oid,
                    "matched_hidden_im_id": h_frame.im_id,
                    "observability_tier": "visible_clear",
                },
            }
        )

    # --- Emit (d) Multi-format T3 rows (`mcq_bare` & `short_answer`, orthogonal parity counters!) ---
    t3_stratum_counts: Counter[tuple[str, str]] = Counter()
    for idx, cand in enumerate([*selected_t3_int, *selected_t3_dir]):
        ds = cand["dataset"]
        frame: BopFrame = cand["frame"]
        sub: BopGtInstance = cand["subject_inst"]
        anc: BopGtInstance | None = cand["anchor_inst"]
        tgt: BopGtInstance = cand["target_inst"]
        sub_name = resolve_object_referent(ds, sub.obj_id)
        tgt_name = resolve_object_referent(ds, tgt.obj_id)
        sem_ans = str(cand["semantic_answer"])
        obs_type = "directed_anchor" if cand["is_directed_anchor"] else "intrinsic_front"
        s_key = (obs_type, sem_ans)
        sk = t3_stratum_counts[s_key]
        offset = 0 if sem_ans == "left" else 1
        mode = "mcq_bare" if ((sk + offset) % 2) == 0 else "short_answer"
        pool = DIRECTED_ANCHOR_TEMPLATES["train"] if cand["is_directed_anchor"] else INTRINSIC_FRONT_TEMPLATES["train"]
        t_i = (sk // 2) % len(pool)
        t3_stratum_counts[s_key] += 1

        if cand["is_directed_anchor"]:
            assert anc is not None
            anc_name = resolve_object_referent(ds, anc.obj_id)
            stem = pool[t_i].format(subject=sub_name, anchor=anc_name, target=tgt_name)
            obj_ids_list = [sub.obj_id, anc.obj_id, tgt.obj_id]
        else:
            stem = pool[t_i].format(subject=sub_name, target=tgt_name)
            obj_ids_list = [sub.obj_id, tgt.obj_id]

        asset_ids = [f"bop_{ds}_obj_{oid:06d}" for oid in obj_ids_list]
        attr = get_bop_component_attribution(ds, obj_ids_list)
        im_rel, sha = _export_upright_frame_image(frame, images_dir, ds, img_cache)

        if mode == "mcq_bare":
            is_left = sem_ans == "left"
            choices = [
                ("Left side", is_left, False),
                ("Right side", not is_left, False),
                ("Straight ahead", False, False),
                ("Directly behind", False, False),
            ]
            mcq = _render_bare_mcq(stem, choices, rng, partition="train")
            q_text, a_text = mcq["prompt"], mcq["answer"]
            gold_opt, opts = mcq["gold_option"], mcq["options"]
        else:
            q_text = f"{stem} {SHORT_ANSWER_SIDE_CUE}"
            a_text = sem_ans
            gold_opt, opts = None, None

        fam_id = f"bop_v2_{cand['real_scene_id']}_t3_{frame.im_id:06d}_{idx:04d}"
        records.append(
            {
                "id": f"bop_v2_t3_{ds}_{cand['scene_id']}_{idx:04d}",
                "family_id": fam_id,
                "pair_group_id": None,
                "pair_role": None,
                "pair_partner_id": None,
                "requires_both_views": False,
                "scene_id": f"bop_{cand['real_scene_id']}",
                "real_scene_id": cand["real_scene_id"],
                "cluster_id": cand["real_scene_id"],
                "group_id": fam_id,
                "dataset": ds,
                "domain": "real",
                "source": f"bop_{ds}",
                "license": attr["spdx_license"],
                "license_url": attr["license_url"],
                "attribution_required": attr["attribution_required"],
                "attribution": attr,
                "partition": "train_real_v2_true2view",
                "task_family": "T3",
                "sub_bucket": obs_type,
                "mode": mode,
                "include_abstention_option": False,
                "is_unanswerable": False,
                "reference_frame": "subject",
                "is_directed_anchor": bool(cand["is_directed_anchor"]),
                "t3_observer_type": obs_type,
                "observer_matches_camera": cand["cert"].get("observer_matches_camera"),
                "observability_tier": "visible_clear",
                "images": [im_rel],
                "image_sha256": [sha],
                "prompt_stem": stem,
                "question": q_text,
                "answer": a_text,
                "messages": _build_halo_messages(1, q_text, a_text),
                "gold_option": gold_opt,
                "abstention_option": None,
                "options": opts,
                "semantic_answer": sem_ans,
                "gold_evidence": "visible",
                "gold_seen": "photo1",
                "gold_answer": sem_ans,
                "gold_next": "none",
                "valid_next": ["none"],
                "template_id": f"bop_v2_t3_{obs_type}_{mode}_{t_i}",
                "asset_ids": asset_ids,
                "hdri_id": None,
                "certificate": {
                    "bop_dataset": ds,
                    "scene_id": cand["scene_id"],
                    "im_id": frame.im_id,
                    **cand["cert"],
                },
            }
        )

    # Hard fail-closed True-2-View & atomic pair_group_id invariants!
    groups_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r.get("observability_tier") == "O-Exact":
            raise AssertionError(f"Forbidden 'O-Exact' label on real BOP row {r['id']}")
        if r["mode"] == "open_abstain":
            if r["observability_tier"] != "depth_supported_real_occlusion":
                raise AssertionError(f"Unverified open_abstain row {r['id']}")
            if r["gold_next"] not in MOVE_ACTIONS or not r["valid_next"]:
                raise AssertionError(f"open_abstain row {r['id']} lacks witnessed next-view move")
        pg = r.get("pair_group_id")
        if pg is not None:
            groups_map[str(pg)].append(r)

    for pg, members in groups_map.items():
        if len(members) != 2:
            raise AssertionError(f"Atomic pair_group_id {pg!r} must have exactly 2 members, got {len(members)}")
        m0, m1 = members[0], members[1]
        if m0["sub_bucket"] == "photo1_anchor_swap_flip":
            if m0["images"][1] != m1["images"][1] or m0["image_sha256"][1] != m1["image_sha256"][1]:
                raise AssertionError(f"Swap-flip pair {pg} does not share identical Photo 2!")
            if m0["images"][0] == m1["images"][0]:
                raise AssertionError(f"Swap-flip pair {pg} uses identical Photo 1!")
            if m0["prompt_stem"] != m1["prompt_stem"] or m0["mode"] != m1["mode"]:
                raise AssertionError(f"Swap-flip pair {pg} differs in prompt_stem or mode!")
            if m0["question"] != m1["question"]:
                raise AssertionError(f"Swap-flip pair {pg} does not share byte-identical question/MCQ options!")
            if m0["mode"] == "mcq_bare" and (m0["options"] != m1["options"] or m0["gold_option"] == m1["gold_option"]):
                raise AssertionError(f"Swap-flip MCQ pair {pg} must share options dict and flip gold_option!")
            if {m0["semantic_answer"], m1["semantic_answer"]} != {"left", "right"}:
                raise AssertionError(f"Swap-flip pair {pg} failed to flip left/right!")
        elif m0["sub_bucket"] == "cross_view_side_consistency":
            if m0["images"][1] != m1["images"][1] or m0["image_sha256"][1] != m1["image_sha256"][1]:
                raise AssertionError(f"Consistency pair {pg} does not share identical Photo 2!")
            if m0["images"][0] == m1["images"][0]:
                raise AssertionError(f"Consistency pair {pg} uses identical Photo 1!")
            if m0["prompt_stem"] != m1["prompt_stem"] or m0["mode"] != m1["mode"]:
                raise AssertionError(f"Consistency pair {pg} differs in prompt_stem or mode!")
            if m0["question"] != m1["question"]:
                raise AssertionError(f"Consistency pair {pg} does not share byte-identical question/MCQ options!")
            if m0["mode"] == "mcq_bare" and (m0["options"] != m1["options"] or m0["gold_option"] == m1["gold_option"]):
                raise AssertionError(f"Consistency MCQ pair {pg} must share options dict and flip gold_option!")
            if {m0["consistency_label"], m1["consistency_label"]} != {"same", "flipped"}:
                raise AssertionError(f"Consistency pair {pg} failed to flip same/flipped!")

    distinct_scenes = sorted({str(r["real_scene_id"]) for r in records})
    if require_min_scenes and len(distinct_scenes) < min_distinct_scenes:
        raise ValueError(
            f"hb_lm_train_v2_true2view yielded only {len(distinct_scenes)} distinct real scenes "
            f"(requires >= {min_distinct_scenes}): {distinct_scenes}"
        )

    records_path = output_dir / "records.jsonl"
    records_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    census_path = output_dir / "census.json"
    census_path.write_text(json.dumps(census_by_ds, indent=2) + "\n", encoding="utf-8")

    cons_same_b = [
        float(r["camera_baseline_deg"])
        for r in records
        if r["sub_bucket"] == "cross_view_side_consistency" and r.get("consistency_label") == "same"
    ]
    cons_flip_b = [
        float(r["camera_baseline_deg"])
        for r in records
        if r["sub_bucket"] == "cross_view_side_consistency" and r.get("consistency_label") == "flipped"
    ]
    component_licenses = summarize_bop_bundle_licenses(records)

    manifest = {
        "schema_version": "v5-bop-train-v2-true2view",
        "partition": "train_real_v2_true2view",
        "additive_replaces_baseline_hb_lm": False,
        "datasets_present": sorted({str(r["dataset"]) for r in records}),
        "licenses": component_licenses["component_spdx_licenses"],
        "component_licenses": component_licenses,
        "n_records": len(records),
        "n_pair_groups": len(groups_map),
        "n_swap_flip_pairs": len(selected_swaps),
        "n_consistency_paired_groups": len(selected_cons_groups),
        "n_consistency_unpaired_each": len(selected_cons_unpaired_same),
        "n_open_abstain_pairs": len(selected_occ_pairs),
        "raw_candidate_pool_counts": {
            "photo1_anchor_swap_flip_pairs": len(all_swap_pairs),
            "cross_view_side_paired_flip_groups": len(all_cons_paired),
            "cross_view_side_same_unpaired": len(all_cons_same),
            "cross_view_side_flipped_unpaired": len(all_cons_flip),
            "depth_certified_open_abstain_pairs": len(all_occ_pairs),
            "t3_intrinsic_front": len(all_t3_int),
            "t3_directed_anchor": len(all_t3_dir),
        },
        "n_distinct_real_scenes": len(distinct_scenes),
        "distinct_real_scenes": distinct_scenes,
        "meets_min_distinct_scenes": len(distinct_scenes) >= min_distinct_scenes,
        "task_counts": dict(sorted(Counter(r["task_family"] for r in records).items())),
        "sub_bucket_counts": dict(sorted(Counter(r["sub_bucket"] for r in records).items())),
        "mode_counts": dict(sorted(Counter(r["mode"] for r in records).items())),
        "semantic_answer_counts": dict(sorted(Counter(str(r["semantic_answer"]) for r in records).items())),
        "consistency_label_counts": dict(
            sorted(
                Counter(
                    str(r["consistency_label"]) for r in records if r["sub_bucket"] == "cross_view_side_consistency"
                ).items()
            )
        ),
        "consistency_baseline_deg": {
            "same": _baseline_summary_stats(cons_same_b),
            "flipped": _baseline_summary_stats(cons_flip_b),
        },
        "swap_flip_factorial_crosstab": {
            f"{m}|{tmpl}|sel={sel}|oa_left={oa}": cnt
            for (m, tmpl, sel, oa), cnt in sorted(
                Counter(
                    (
                        str(r["mode"]),
                        str(r["template_id"]).rsplit("_", 1)[-1],
                        str(r["certificate"].get("selector")),
                        str(bool(r["certificate"].get("obj_a_is_left_in_f2"))),
                    )
                    for r in records
                    if r["sub_bucket"] == "photo1_anchor_swap_flip" and r.get("pair_role") == "flip_a"
                ).items()
            )
        },
        "swap_flip_role_answer_crosstab": {
            f"{m}|{role}|{ans}": cnt
            for (m, role, ans), cnt in sorted(
                Counter(
                    (str(r["mode"]), str(r.get("pair_role")), str(r["semantic_answer"]))
                    for r in records
                    if r["sub_bucket"] == "photo1_anchor_swap_flip"
                ).items()
            )
        },
        "mode_answer_crosstab": {
            f"{m}|{sb}|{ans}": cnt
            for (m, sb, ans), cnt in sorted(
                Counter((str(r["mode"]), str(r["sub_bucket"]), str(r["semantic_answer"])) for r in records).items()
            )
        },
        "template_answer_crosstab": {
            f"{t}|{ans}": cnt
            for (t, ans), cnt in sorted(
                Counter((str(r["template_id"]), str(r["semantic_answer"])) for r in records).items()
            )
        },
        "gold_option_counts": dict(
            sorted(Counter(str(r["gold_option"]) for r in records if r["gold_option"] is not None).items())
        ),
        "no_o_exact_label_leak": all(r.get("observability_tier") != "O-Exact" for r in records),
        "records_jsonl": records_path.name,
        "census_json": census_path.name,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Contact Sheet (PNG + Self-Contained HTML) & Hour-6 Real-Val Qualification
# ---------------------------------------------------------------------------


def evaluate_real_val_qualification(
    records: list[dict[str, Any]],
    *,
    archive_variant: str = "bop19",
    min_scenes_per_task: int = HOUR6_MIN_SCENES_PER_PRIMARY_TASK,
    min_t1_hidden: int = HOUR6_MIN_T1_HIDDEN,
    min_t1_visible: int = HOUR6_MIN_T1_VISIBLE,
) -> dict[str, Any]:
    """Compute frozen Hour-6 Real-Val (`T-LESS`) qualification report."""
    per_scene: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "t1_hidden": 0,
            "t1_visible": 0,
            "t2_reveals": 0,
            "t2_still_hidden": 0,
            "t3_directed_cam_eq": 0,
            "t3_directed_cam_neq": 0,
        }
    )

    t1_hidden_rows: list[dict[str, Any]] = []
    t1_visible_rows: list[dict[str, Any]] = []
    t2_reveals_baselines: list[float] = []
    t2_still_hidden_baselines: list[float] = []
    t2_scenes: set[str] = set()
    t3_scenes: set[str] = set()
    t3_cam_eq = 0
    t3_cam_neq = 0

    for r in records:
        sid = str(r["real_scene_id"])
        tf = str(r["task_family"])
        if tf == "T1":
            if r.get("gold_evidence") == "hidden" and r.get("observability_tier") == "depth_supported_real_occlusion":
                t1_hidden_rows.append(r)
                per_scene[sid]["t1_hidden"] += 1
            elif r.get("gold_evidence") == "visible":
                t1_visible_rows.append(r)
                per_scene[sid]["t1_visible"] += 1
        elif tf == "T2":
            t2_scenes.add(sid)
            b_deg = r.get("camera_baseline_deg")
            if r.get("sub_bucket") == "still_hidden":
                per_scene[sid]["t2_still_hidden"] += 1
                if b_deg is not None:
                    t2_still_hidden_baselines.append(float(b_deg))
            else:
                per_scene[sid]["t2_reveals"] += 1
                if b_deg is not None:
                    t2_reveals_baselines.append(float(b_deg))
        elif tf == "T3":
            t3_scenes.add(sid)
            if r.get("observer_matches_camera"):
                t3_cam_eq += 1
                per_scene[sid]["t3_directed_cam_eq"] += 1
            else:
                t3_cam_neq += 1
                per_scene[sid]["t3_directed_cam_neq"] += 1

    matched_t1_scenes = sorted(
        sid for sid, counts in per_scene.items() if counts["t1_hidden"] > 0 and counts["t1_visible"] > 0
    )

    checks = {
        "t2_distinct_scenes_ok": len(t2_scenes) >= min_scenes_per_task,
        "t3_distinct_scenes_ok": len(t3_scenes) >= min_scenes_per_task,
        "t1_hidden_count_ok": len(t1_hidden_rows) >= min_t1_hidden,
        "t1_visible_count_ok": len(t1_visible_rows) >= min_t1_visible,
        "t1_matched_scenes_ok": len(matched_t1_scenes) >= 1,
        "no_o_exact_label_leak": all(r.get("observability_tier") != "O-Exact" for r in records),
    }
    qualified = all(checks.values())

    def _stats(vals: list[float]) -> dict[str, float | int | None]:
        if not vals:
            return {"n": 0, "min": None, "mean": None, "max": None}
        return {
            "n": len(vals),
            "min": round(min(vals), 2),
            "mean": round(sum(vals) / len(vals), 2),
            "max": round(max(vals), 2),
        }

    return {
        "schema_version": "v5-hour6-real-val-qualification",
        "dataset": "tless",
        "archive_variant": archive_variant,
        "qualified": qualified,
        "recommend_full_archive_fallback": (not qualified) and (archive_variant != "full_archive"),
        "thresholds": {
            "min_scenes_per_primary_task": min_scenes_per_task,
            "min_t1_hidden": min_t1_hidden,
            "min_t1_visible": min_t1_visible,
        },
        "checks": checks,
        "summary": {
            "total_records": len(records),
            "t1_depth_supported_hidden_count": len(t1_hidden_rows),
            "t1_answerable_visible_count": len(t1_visible_rows),
            "t1_matched_scenes_count": len(matched_t1_scenes),
            "t2_distinct_scenes_count": len(t2_scenes),
            "t3_distinct_scenes_count": len(t3_scenes),
            "t2_reveals_baseline_deg": _stats(t2_reveals_baselines),
            "t2_still_hidden_baseline_deg": _stats(t2_still_hidden_baselines),
            "t3_observer_matches_camera_count": t3_cam_eq,
            "t3_observer_differs_camera_count": t3_cam_neq,
        },
        "per_scene_counts": {k: per_scene[k] for k in sorted(per_scene)},
    }


def generate_contact_sheet(
    records: list[dict[str, Any]],
    output_dir: Path,
    *,
    title: str,
    qualification: dict[str, Any] | None = None,
    max_tiles: int = 24,
) -> dict[str, str]:
    """Generate a visual PNG grid (`contact_sheet.png`) + self-contained HTML report (`contact_sheet.html`)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "contact_sheet.png"
    html_path = output_dir / "contact_sheet.html"

    # Stratify sampled tiles across task_family & sub_bucket so every stratum is visually inspected.
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_stratum[(str(r.get("task_family", "?")), str(r.get("sub_bucket", "?")))].append(r)

    sampled: list[dict[str, Any]] = []
    strata_keys = sorted(by_stratum.keys())
    pos = 0
    while len(sampled) < max_tiles and strata_keys:
        progressed = False
        for key in strata_keys:
            if len(sampled) >= max_tiles:
                break
            bucket = by_stratum[key]
            if pos < len(bucket):
                sampled.append(bucket[pos])
                progressed = True
        if not progressed:
            break
        pos += 1

    tile_w = 360
    tile_h = 260
    header_h = 52
    cols = min(4, max(1, len(sampled)))
    rows_n = max(1, math.ceil(len(sampled) / cols)) if sampled else 1
    sheet = Image.new("RGB", (cols * tile_w, rows_n * (tile_h + header_h)), (20, 22, 28))
    sheet_draw = ImageDraw.Draw(sheet)

    html_cards: list[str] = []
    for idx, rec in enumerate(sampled):
        grid_r = idx // cols
        grid_c = idx % cols
        ox = grid_c * tile_w
        oy = grid_r * (tile_h + header_h)

        # Render single or 2-view side-by-side thumbnail (drawing projected bbox on a copy ONLY for audit!)
        img_refs = rec.get("images") or []
        pil_thumbs: list[Image.Image] = []
        for ref in img_refs[:2]:
            p = Path(ref) if Path(ref).is_absolute() else (output_dir / ref)
            if p.exists():
                pil_thumbs.append(load_upright_rgb(p))

        tile_canvas = Image.new("RGB", (tile_w, tile_h), (34, 38, 46))
        if len(pil_thumbs) == 1:
            im0 = pil_thumbs[0].copy()
            bbox = (rec.get("certificate") or {}).get("metrics", {}).get("nominal_bbox_xyxy")
            if bbox and len(bbox) == 4:
                d0 = ImageDraw.Draw(im0)
                d0.rectangle(
                    [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])], outline=(255, 70, 70), width=3
                )
            im0.thumbnail((tile_w - 8, tile_h - 8), Image.Resampling.LANCZOS)
            tile_canvas.paste(im0, ((tile_w - im0.width) // 2, (tile_h - im0.height) // 2))
        elif len(pil_thumbs) >= 2:
            sub_w = (tile_w - 12) // 2
            for k, im_k in enumerate(pil_thumbs[:2]):
                cp = im_k.copy()
                cp.thumbnail((sub_w, tile_h - 8), Image.Resampling.LANCZOS)
                px = 4 + k * (sub_w + 4) + (sub_w - cp.width) // 2
                py = (tile_h - cp.height) // 2
                tile_canvas.paste(cp, (px, py))

        sheet.paste(tile_canvas, (ox, oy + header_h))
        sheet_draw.rectangle([ox, oy, ox + tile_w - 1, oy + header_h - 1], fill=(32, 36, 48))
        line1 = f"{rec.get('task_family')} | {rec.get('sub_bucket')} | {rec.get('real_scene_id')}"
        line2 = f"tier={rec.get('observability_tier')} | ans={rec.get('semantic_answer')} | mode={rec.get('mode')}"
        sheet_draw.text((ox + 6, oy + 6), line1[:48], fill=(235, 240, 250))
        sheet_draw.text((ox + 6, oy + 26), line2[:48], fill=(165, 225, 195))

        buf = io.BytesIO()
        tile_canvas.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        q_html = html.escape(str(rec.get("question", ""))[:260])
        a_html = html.escape(str(rec.get("answer", "")))
        cert_short = html.escape(json.dumps(rec.get("certificate", {}), sort_keys=True)[:320])
        html_cards.append(
            "<div class='card'>"
            f"<img src='data:image/png;base64,{b64}' alt='{html.escape(str(rec.get('id')))}' />"
            f"<div class='meta'><b>{html.escape(str(rec.get('id')))}</b> — "
            f"{html.escape(line1)}<br/>{html.escape(line2)}</div>"
            f"<div class='qa'><b>Q:</b> {q_html}<br/><b>A:</b> <pre>{a_html}</pre></div>"
            f"<div class='cert'>{cert_short}</div>"
            "</div>"
        )

    sheet.save(png_path, format="PNG")

    qual_block = ""
    if qualification is not None:
        qual_block = (
            "<h2>Hour-6 Qualification Summary</h2>"
            f"<pre class='qual'>{html.escape(json.dumps(qualification, indent=2))}</pre>"
        )

    html_doc = (
        "<!doctype html><html><head><meta charset='utf-8'/>"
        f"<title>{html.escape(title)}</title>"
        "<style>"
        "body{font-family:system-ui,sans-serif;background:#11141a;color:#e8ecf4;margin:24px;}"
        ".grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:16px;}"
        ".card{background:#1b202b;border:1px solid #2e3648;border-radius:8px;padding:10px;}"
        ".card img{width:100%;height:auto;border-radius:4px;}"
        ".meta{font-size:12px;color:#9fd8be;margin:6px 0;}"
        ".qa{font-size:12px;line-height:1.35;}"
        ".qa pre,.qual{background:#0f1218;padding:8px;border-radius:4px;overflow-x:auto;font-size:11px;}"
        ".cert{font-size:10px;color:#9aa4b8;word-break:break-all;margin-top:6px;}"
        "</style></head><body>"
        f"<h1>{html.escape(title)}</h1>"
        f"<p>Total records: <b>{len(records)}</b> | Displayed tiles: <b>{len(sampled)}</b></p>"
        f"{qual_block}"
        "<div class='grid'>" + "".join(html_cards) + "</div>"
        "</body></html>\n"
    )
    html_path.write_text(html_doc, encoding="utf-8")
    return {"contact_sheet_png": str(png_path), "contact_sheet_html": str(html_path)}


# ---------------------------------------------------------------------------
# Builder 2: Real-Val (`T-LESS`) with Hour-6 Qualification & Contact Sheet
# ---------------------------------------------------------------------------


def build_tless_real_val(
    tless_root: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    archive_variant: str = "bop19",
    split_subdir: str | None = None,
    baseline_range_deg: tuple[float, float] = (MATCHED_BASELINE_MIN_DEG, MATCHED_BASELINE_MAX_DEG),
    max_t1_per_scene: int = 14,
    max_t2_per_scene: int = 4,
    max_t3_per_scene: int = 4,
    max_frames_per_scene: int | None = None,
) -> dict[str, Any]:
    """Build Real-Val (`T-LESS`) with strict plain-RGB referent disambiguation & Hour-6 qualification."""
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    img_cache: dict[tuple[str, str, int], tuple[str, str]] = {}

    scenes = load_bop_scenes(
        tless_root,
        "tless",
        split_subdir=split_subdir,
        max_frames_per_scene=max_frames_per_scene,
    )
    if not scenes:
        raise ValueError(f"No T-LESS BOP scenes found under {tless_root}")

    models_info = load_bop_models_info(tless_root)
    all_obj_ids = {inst.obj_id for sc in scenes for fr in sc.frames for inst in fr.instances}
    meshes = load_bop_meshes(tless_root, obj_ids=all_obj_ids)

    records: list[dict[str, Any]] = []
    disambig_rejects: Counter[str] = Counter()
    occlusion_rejects: Counter[str] = Counter()
    # Orthogonal parity counters across scenes (zero lockstep correlation between mode, answer, seen, or template!).
    t2_rev_global_idx = 0
    t2_sh_global_idx = 0
    t2_cons_side_counts: Counter[str] = Counter()
    t3_stratum_counts: Counter[tuple[bool, str]] = Counter()

    b_lo, b_hi = baseline_range_deg

    for scene in scenes:
        real_scene_id = f"tless_{scene.scene_id}"
        depth_cache: dict[int, np.ndarray] = {}

        def _get_depth(fr: BopFrame, _cache: dict[int, np.ndarray] = depth_cache) -> np.ndarray | None:
            if fr.im_id in _cache:
                return _cache[fr.im_id]
            if fr.depth_path is None or not fr.depth_path.exists():
                return None
            arr = load_depth_mm(fr.depth_path, fr.depth_scale)
            _cache[fr.im_id] = arr
            return arr

        # Compute scene-wide max count per obj_id (hard-reject duplicate obj_id anywhere in scene_gt).
        scene_max_obj_count: Counter[int] = Counter()
        for frame in scene.frames:
            frame_counts = Counter(inst.obj_id for inst in frame.instances)
            for oid, cnt in frame_counts.items():
                if cnt > scene_max_obj_count[oid]:
                    scene_max_obj_count[oid] = cnt

        # Track per-physical-instance visible witnesses and certified hidden occurrences
        witnesses_by_key: dict[tuple[int, int], list[tuple[BopFrame, BopGtInstance]]] = defaultdict(list)
        hidden_candidates_by_key: dict[tuple[int, int], list[tuple[BopFrame, BopGtInstance]]] = defaultdict(list)

        for frame in scene.frames:
            for inst in frame.instances:
                if scene_max_obj_count[inst.obj_id] > 1:
                    disambig_rejects["duplicate_obj_id_in_scene"] += 1
                    continue
                ok_disambig, _, d_reason = check_tless_referent_disambiguation(frame, inst.obj_id, models_info)
                if not ok_disambig:
                    disambig_rejects[d_reason] += 1
                    continue
                key = (inst.inst_idx, inst.obj_id)
                tier, _ = classify_instance_visibility(inst, frame, use_mask=False)
                if tier == "visible_clear":
                    witnesses_by_key[key].append((frame, inst))
                elif tier == "zero_visible":
                    hidden_candidates_by_key[key].append((frame, inst))

        # Certify depth-supported real occlusions for every eligible physical instance
        certified_hidden_by_key: dict[
            tuple[int, int], list[tuple[BopFrame, BopGtInstance, BopFrame, OcclusionCertificate]]
        ] = defaultdict(list)
        for key, hid_list in hidden_candidates_by_key.items():
            w_list = witnesses_by_key.get(key, [])
            if not w_list:
                continue
            oid = key[1]
            mesh = meshes.get(oid)
            if mesh is None:
                occlusion_rejects["missing_cad_mesh"] += 1
                continue
            # Prefer clearest witness frame (verified with exact mask_visib when present)
            w_frame, w_inst = max(w_list, key=lambda pair: pair[1].visib_fract)
            # Sample diverse hidden viewpoints if an object has many consecutive hidden frames
            max_check = max(max_t1_per_scene * 2, 20)
            hid_stride = max(1, len(hid_list) // max_check)
            for h_frame, h_inst in hid_list[::hid_stride]:
                d_arr = _get_depth(h_frame)
                cert = certify_bop_real_occlusion(
                    scene_id=scene.scene_id,
                    hidden_frame=h_frame,
                    hidden_inst=h_inst,
                    witness_frame=w_frame,
                    witness_inst=w_inst,
                    mesh=mesh,
                    depth_mm=d_arr,
                )
                if cert.passed:
                    certified_hidden_by_key[key].append((h_frame, h_inst, w_frame, cert))
                else:
                    occlusion_rejects[cert.reason.split("(", 1)[0]] += 1

        # --- T1 (Inspect): Depth-supported hidden + visible answerable across matched scenes ---
        scene_t1_hidden: list[dict[str, Any]] = []
        scene_t1_visible: list[dict[str, Any]] = []

        for key, cert_entries in certified_hidden_by_key.items():
            oid = key[1]
            referent = resolve_object_referent("tless", oid, models_info=models_info)
            w_frames_all = [wf for wf, _ in witnesses_by_key[key]]
            w_step = max(1, len(w_frames_all) // 48)
            w_frames = w_frames_all[::w_step]
            for h_frame, h_inst, w_frame, cert in cert_entries:
                # Find all witnessed revealing camera move directions from h_frame to visible witnesses
                valid_moves: list[str] = []
                for wf in w_frames:
                    act, _ = classify_relative_camera_move(h_frame, wf, shared_inst_key=key)
                    if act is not None and act not in valid_moves:
                        valid_moves.append(act)
                        if len(valid_moves) >= 4:
                            break
                next_act = valid_moves[0] if valid_moves else "left"
                valid_next = valid_moves if valid_moves else [next_act]

                img_rel, sha = _export_upright_frame_image(h_frame, images_dir, "tless", img_cache)
                stem = (
                    f"Evaluate this tabletop capture: determine if the {referent} "
                    f"rests upon the bench, is clearly absent, or hides behind a foreground part."
                )
                prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
                ans = _format_inspect_answer("hidden", "none", "unknown", next_act)
                rec_id = f"bop_val_t1_hid_{scene.scene_id}_{h_frame.im_id:06d}_i{h_inst.inst_idx}"
                fam_id = f"bop_val_{real_scene_id}_t1_i{h_inst.inst_idx}_f{h_frame.im_id:06d}"
                scene_t1_hidden.append(
                    {
                        "id": rec_id,
                        "family_id": fam_id,
                        "scene_id": f"bop_{real_scene_id}",
                        "real_scene_id": real_scene_id,
                        "cluster_id": real_scene_id,
                        "group_id": fam_id,
                        "dataset": "tless",
                        "domain": "real",
                        "source": "bop_tless",
                        "license": "CC-BY-4.0",
                        "partition": "real_val",
                        "task_family": "T1",
                        "sub_bucket": "depth_supported_hidden",
                        "mode": "inspect",
                        "include_abstention_option": False,
                        "is_unanswerable": True,
                        "reference_frame": "camera",
                        "is_directed_anchor": False,
                        "t3_observer_type": None,
                        "observer_matches_camera": None,
                        "observability_tier": "depth_supported_real_occlusion",
                        "images": [img_rel],
                        "image_sha256": [sha],
                        "question": prompt,
                        "answer": ans,
                        "messages": _build_halo_messages(1, prompt, ans),
                        "gold_option": None,
                        "abstention_option": None,
                        "semantic_answer": "unknown",
                        "gold_evidence": "hidden",
                        "gold_seen": "none",
                        "gold_answer": "unknown",
                        "gold_next": next_act,
                        "valid_next": valid_next,
                        "evidence": "hidden",
                        "seen": "none",
                        "inspect_answer": "unknown",
                        "next_action": next_act,
                        "template_id": "bop_val_t1_presence_0",
                        "asset_ids": [f"bop_tless_obj_{oid:06d}"],
                        "hdri_id": None,
                        "certificate": cert.to_dict(),
                    }
                )

                # Matched visible answerable T1 item in the SAME scene (same physical instance!)
                w_img_rel, w_sha = _export_upright_frame_image(w_frame, images_dir, "tless", img_cache)
                w_ans = _format_inspect_answer("visible", "photo1", "yes", "none")
                w_rec_id = (
                    f"bop_val_t1_vis_{scene.scene_id}_{w_frame.im_id:06d}_i{h_inst.inst_idx}_from_{h_frame.im_id:06d}"
                )
                scene_t1_visible.append(
                    {
                        "id": w_rec_id,
                        "family_id": fam_id,
                        "scene_id": f"bop_{real_scene_id}",
                        "real_scene_id": real_scene_id,
                        "cluster_id": real_scene_id,
                        "group_id": fam_id,
                        "dataset": "tless",
                        "domain": "real",
                        "source": "bop_tless",
                        "license": "CC-BY-4.0",
                        "partition": "real_val",
                        "task_family": "T1",
                        "sub_bucket": "visible_clear",
                        "mode": "inspect",
                        "include_abstention_option": False,
                        "is_unanswerable": False,
                        "reference_frame": "camera",
                        "is_directed_anchor": False,
                        "t3_observer_type": None,
                        "observer_matches_camera": None,
                        "observability_tier": "visible_clear",
                        "images": [w_img_rel],
                        "image_sha256": [w_sha],
                        "question": prompt,
                        "answer": w_ans,
                        "messages": _build_halo_messages(1, prompt, w_ans),
                        "gold_option": None,
                        "abstention_option": None,
                        "semantic_answer": "yes",
                        "gold_evidence": "visible",
                        "gold_seen": "photo1",
                        "gold_answer": "yes",
                        "gold_next": "none",
                        "valid_next": ["none"],
                        "evidence": "visible",
                        "seen": "photo1",
                        "inspect_answer": "yes",
                        "next_action": "none",
                        "template_id": "bop_val_t1_presence_0",
                        "asset_ids": [f"bop_tless_obj_{oid:06d}"],
                        "hdri_id": None,
                        "certificate": {
                            "bop_dataset": "tless",
                            "scene_id": scene.scene_id,
                            "im_id": w_frame.im_id,
                            "inst_idx": h_inst.inst_idx,
                            "obj_id": oid,
                            "matched_hidden_im_id": h_frame.im_id,
                            "observability_tier": "visible_clear",
                        },
                    }
                )

        # Pair up to max_t1_per_scene matched (hidden, visible) pairs per scene
        rng.shuffle(scene_t1_hidden)
        selected_hid = scene_t1_hidden[:max_t1_per_scene]
        vis_by_fam = {r["family_id"]: r for r in scene_t1_visible}
        for hid_r in selected_hid:
            records.append(hid_r)
            if hid_r["family_id"] in vis_by_fam:
                records.append(vis_by_fam[hid_r["family_id"]])

        # --- T2 (Inspect + mcq_bare): matched 35°-45° baselines between reveals & still_hidden ---
        t2_reveals_cands: list[dict[str, Any]] = []
        t2_still_hid_cands: list[dict[str, Any]] = []

        for key, cert_entries in certified_hidden_by_key.items():
            oid = key[1]
            w_list_all = witnesses_by_key.get(key, [])
            w_list_step = max(1, len(w_list_all) // 64)
            w_list = w_list_all[::w_list_step]
            for h_frame, _h_inst, _, h_cert in cert_entries:
                # Reveals pairs in [b_lo, b_hi]
                for wf, _ in w_list:
                    b_deg = compute_camera_baseline_deg(h_frame, wf, shared_inst_key=key)
                    if b_deg is not None and b_lo <= b_deg <= b_hi:
                        t2_reveals_cands.append(
                            {
                                "key": key,
                                "obj_id": oid,
                                "h_frame": h_frame,
                                "w_frame": wf,
                                "baseline_deg": b_deg,
                                "cert": h_cert,
                            }
                        )
                # Still-hidden pairs in [b_lo, b_hi]
                for h2_frame, _, _, h2_cert in cert_entries:
                    if h2_frame.im_id <= h_frame.im_id:
                        continue
                    b_deg = compute_camera_baseline_deg(h_frame, h2_frame, shared_inst_key=key)
                    if b_deg is not None and b_lo <= b_deg <= b_hi:
                        t2_still_hid_cands.append(
                            {
                                "key": key,
                                "obj_id": oid,
                                "h1_frame": h_frame,
                                "h2_frame": h2_frame,
                                "baseline_deg": b_deg,
                                "cert1": h_cert,
                                "cert2": h2_cert,
                            }
                        )

        rng.shuffle(t2_reveals_cands)
        rng.shuffle(t2_still_hid_cands)
        half_t2 = max(1, max_t2_per_scene // 2)
        chosen_rev = t2_reveals_cands[:half_t2]
        chosen_sh = t2_still_hid_cands[:half_t2]

        for r_idx, c in enumerate(chosen_rev):
            oid = c["obj_id"]
            referent = resolve_object_referent("tless", oid, models_info=models_info)
            # Counterbalance (mode, photo1/photo2 witness order) orthogonally across a 2x2 cycle.
            use_mcq = (t2_rev_global_idx % 2) == 1
            swap_order = ((t2_rev_global_idx // 2) % 2) == 1
            t2_rev_global_idx += 1
            f_first = c["w_frame"] if swap_order else c["h_frame"]
            f_second = c["h_frame"] if swap_order else c["w_frame"]
            seen_gold = "photo1" if swap_order else "photo2"
            im1_rel, sha1 = _export_upright_frame_image(f_first, images_dir, "tless", img_cache)
            im2_rel, sha2 = _export_upright_frame_image(f_second, images_dir, "tless", img_cache)
            stem = (
                f"Review frame one alongside frame two from this tabletop: "
                f"together, confirm whether the {referent} rests upon the bench."
            )
            fam_id = f"bop_val_{real_scene_id}_t2_rev_{f_first.im_id:06d}_{f_second.im_id:06d}_o{oid}"
            if use_mcq:
                choices = [
                    (f"Confirmed: {referent}", True, False),
                    (f"Absent: {referent}", False, False),
                    ("Blocked across both frames", False, True),
                    ("Clipped outside viewport", False, False),
                ]
                mcq = _render_bare_mcq(stem, choices, rng, partition="real_val")
                records.append(
                    {
                        "id": f"bop_val_t2_rev_mcq_{scene.scene_id}_{r_idx:03d}",
                        "family_id": fam_id,
                        "scene_id": f"bop_{real_scene_id}",
                        "real_scene_id": real_scene_id,
                        "cluster_id": real_scene_id,
                        "group_id": fam_id,
                        "dataset": "tless",
                        "domain": "real",
                        "source": "bop_tless",
                        "license": "CC-BY-4.0",
                        "partition": "real_val",
                        "task_family": "T2",
                        "sub_bucket": "reveals",
                        "mode": "mcq_bare",
                        "include_abstention_option": True,
                        "is_unanswerable": False,
                        "reference_frame": "camera",
                        "is_directed_anchor": False,
                        "t3_observer_type": None,
                        "observer_matches_camera": None,
                        "observability_tier": "visible_clear",
                        "images": [im1_rel, im2_rel],
                        "image_sha256": [sha1, sha2],
                        "question": mcq["prompt"],
                        "answer": mcq["answer"],
                        "messages": _build_halo_messages(2, mcq["prompt"], mcq["answer"]),
                        "gold_option": mcq["gold_option"],
                        "abstention_option": mcq["abstention_option"],
                        "options": mcq["options"],
                        "semantic_answer": "yes",
                        "gold_evidence": "visible",
                        "gold_seen": seen_gold,
                        "gold_answer": "yes",
                        "gold_next": "none",
                        "valid_next": ["none"],
                        "template_id": "bop_val_t2_mcq_0",
                        "asset_ids": [f"bop_tless_obj_{oid:06d}"],
                        "hdri_id": None,
                        "camera_baseline_deg": round(c["baseline_deg"], 2),
                        "certificate": {
                            "camera_baseline_deg": round(c["baseline_deg"], 2),
                            "order_swapped": swap_order,
                            "hidden_cert": c["cert"].to_dict(),
                        },
                    }
                )
            else:
                prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
                ans = _format_inspect_answer("visible", seen_gold, "yes", "none")
                records.append(
                    {
                        "id": f"bop_val_t2_rev_insp_{scene.scene_id}_{r_idx:03d}",
                        "family_id": fam_id,
                        "scene_id": f"bop_{real_scene_id}",
                        "real_scene_id": real_scene_id,
                        "cluster_id": real_scene_id,
                        "group_id": fam_id,
                        "dataset": "tless",
                        "domain": "real",
                        "source": "bop_tless",
                        "license": "CC-BY-4.0",
                        "partition": "real_val",
                        "task_family": "T2",
                        "sub_bucket": "reveals",
                        "mode": "inspect",
                        "include_abstention_option": False,
                        "is_unanswerable": False,
                        "reference_frame": "camera",
                        "is_directed_anchor": False,
                        "t3_observer_type": None,
                        "observer_matches_camera": None,
                        "observability_tier": "visible_clear",
                        "images": [im1_rel, im2_rel],
                        "image_sha256": [sha1, sha2],
                        "question": prompt,
                        "answer": ans,
                        "messages": _build_halo_messages(2, prompt, ans),
                        "gold_option": None,
                        "abstention_option": None,
                        "semantic_answer": "yes",
                        "gold_evidence": "visible",
                        "gold_seen": seen_gold,
                        "gold_answer": "yes",
                        "gold_next": "none",
                        "valid_next": ["none"],
                        "evidence": "visible",
                        "seen": seen_gold,
                        "inspect_answer": "yes",
                        "next_action": "none",
                        "template_id": "bop_val_t2_inspect_0",
                        "asset_ids": [f"bop_tless_obj_{oid:06d}"],
                        "hdri_id": None,
                        "camera_baseline_deg": round(c["baseline_deg"], 2),
                        "certificate": {
                            "camera_baseline_deg": round(c["baseline_deg"], 2),
                            "order_swapped": swap_order,
                            "hidden_cert": c["cert"].to_dict(),
                        },
                    }
                )

        for s_idx, c in enumerate(chosen_sh):
            oid = c["obj_id"]
            referent = resolve_object_referent("tless", oid, models_info=models_info)
            f1 = c["h1_frame"]
            f2 = c["h2_frame"]
            im1_rel, sha1 = _export_upright_frame_image(f1, images_dir, "tless", img_cache)
            im2_rel, sha2 = _export_upright_frame_image(f2, images_dir, "tless", img_cache)
            w_frames_all = [wf for wf, _ in witnesses_by_key.get(c["key"], [])]
            w_frames = w_frames_all[:: max(1, len(w_frames_all) // 48)]
            # Action origin is Photo 2 (P0-4 fix alignment!)
            valid_moves = []
            for wf in w_frames:
                act, _ = classify_relative_camera_move(f2, wf, shared_inst_key=c["key"])
                if act is not None and act not in valid_moves:
                    valid_moves.append(act)
                    if len(valid_moves) >= 4:
                        break
            next_act = valid_moves[0] if valid_moves else "left"
            valid_next = valid_moves if valid_moves else [next_act]

            stem = (
                f"Review frame one alongside frame two from this tabletop: "
                f"confirm whether the {referent} rests upon the bench "
                f"(when concealed, pick Next anchored at frame two)."
            )
            fam_id = f"bop_val_{real_scene_id}_t2_sh_{f1.im_id:06d}_{f2.im_id:06d}_o{oid}"
            use_mcq = (t2_sh_global_idx % 2) == 1
            t2_sh_global_idx += 1
            if use_mcq:
                choices = [
                    ("Blocked across both frames", True, True),
                    (f"Confirmed: {referent}", False, False),
                    (f"Absent: {referent}", False, False),
                    ("Clipped along upper border", False, False),
                ]
                mcq = _render_bare_mcq(stem, choices, rng, partition="real_val")
                records.append(
                    {
                        "id": f"bop_val_t2_sh_mcq_{scene.scene_id}_{s_idx:03d}",
                        "family_id": fam_id,
                        "scene_id": f"bop_{real_scene_id}",
                        "real_scene_id": real_scene_id,
                        "cluster_id": real_scene_id,
                        "group_id": fam_id,
                        "dataset": "tless",
                        "domain": "real",
                        "source": "bop_tless",
                        "license": "CC-BY-4.0",
                        "partition": "real_val",
                        "task_family": "T2",
                        "sub_bucket": "still_hidden",
                        "mode": "mcq_bare",
                        "include_abstention_option": True,
                        "is_unanswerable": True,
                        "reference_frame": "camera",
                        "is_directed_anchor": False,
                        "t3_observer_type": None,
                        "observer_matches_camera": None,
                        "observability_tier": "depth_supported_real_occlusion",
                        "images": [im1_rel, im2_rel],
                        "image_sha256": [sha1, sha2],
                        "question": mcq["prompt"],
                        "answer": mcq["answer"],
                        "messages": _build_halo_messages(2, mcq["prompt"], mcq["answer"]),
                        "gold_option": mcq["gold_option"],
                        "abstention_option": mcq["abstention_option"],
                        "options": mcq["options"],
                        "semantic_answer": "unknown",
                        "gold_evidence": "hidden",
                        "gold_seen": "none",
                        "gold_answer": "unknown",
                        "gold_next": next_act,
                        "valid_next": valid_next,
                        "template_id": "bop_val_t2_mcq_0",
                        "asset_ids": [f"bop_tless_obj_{oid:06d}"],
                        "hdri_id": None,
                        "camera_baseline_deg": round(c["baseline_deg"], 2),
                        "certificate": {
                            "camera_baseline_deg": round(c["baseline_deg"], 2),
                            "cert_photo1": c["cert1"].to_dict(),
                            "cert_photo2": c["cert2"].to_dict(),
                        },
                    }
                )
            else:
                prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
                ans = _format_inspect_answer("hidden", "none", "unknown", next_act)
                records.append(
                    {
                        "id": f"bop_val_t2_sh_insp_{scene.scene_id}_{s_idx:03d}",
                        "family_id": fam_id,
                        "scene_id": f"bop_{real_scene_id}",
                        "real_scene_id": real_scene_id,
                        "cluster_id": real_scene_id,
                        "group_id": fam_id,
                        "dataset": "tless",
                        "domain": "real",
                        "source": "bop_tless",
                        "license": "CC-BY-4.0",
                        "partition": "real_val",
                        "task_family": "T2",
                        "sub_bucket": "still_hidden",
                        "mode": "inspect",
                        "include_abstention_option": False,
                        "is_unanswerable": True,
                        "reference_frame": "camera",
                        "is_directed_anchor": False,
                        "t3_observer_type": None,
                        "observer_matches_camera": None,
                        "observability_tier": "depth_supported_real_occlusion",
                        "images": [im1_rel, im2_rel],
                        "image_sha256": [sha1, sha2],
                        "question": prompt,
                        "answer": ans,
                        "messages": _build_halo_messages(2, prompt, ans),
                        "gold_option": None,
                        "abstention_option": None,
                        "semantic_answer": "unknown",
                        "gold_evidence": "hidden",
                        "gold_seen": "none",
                        "gold_answer": "unknown",
                        "gold_next": next_act,
                        "valid_next": valid_next,
                        "evidence": "hidden",
                        "seen": "none",
                        "inspect_answer": "unknown",
                        "next_action": next_act,
                        "template_id": "bop_val_t2_inspect_0",
                        "asset_ids": [f"bop_tless_obj_{oid:06d}"],
                        "hdri_id": None,
                        "camera_baseline_deg": round(c["baseline_deg"], 2),
                        "certificate": {
                            "camera_baseline_deg": round(c["baseline_deg"], 2),
                            "cert_photo1": c["cert1"].to_dict(),
                            "cert_photo2": c["cert2"].to_dict(),
                        },
                    }
                )

        # --- T2 consistent (two-view matched 35°-45° camera-orbit spatial reconciliation across ALL eligible scenes) ---
        t2_emitted_scene = len(chosen_rev) + len(chosen_sh)
        if t2_emitted_scene < max_t2_per_scene:
            stride_t2 = max(1, len(scene.frames) // 28)
            t2_sampled_frames = scene.frames[::stride_t2]
            t2_cons_cands: list[dict[str, Any]] = []
            for f_i in range(len(t2_sampled_frames)):
                f1 = t2_sampled_frames[f_i]
                f1_vis = [
                    inst
                    for inst in f1.instances
                    if scene_max_obj_count[inst.obj_id] == 1
                    and check_tless_referent_disambiguation(f1, inst.obj_id, models_info)[0]
                    and classify_instance_visibility(inst, f1, use_mask=False)[0] == "visible_clear"
                ]
                if len(f1_vis) < 2:
                    continue
                for f_j in range(f_i + 1, len(t2_sampled_frames)):
                    f2 = t2_sampled_frames[f_j]
                    b_deg = compute_camera_baseline_deg(f1, f2)
                    if b_deg is None or not (b_lo <= b_deg <= b_hi):
                        continue
                    f2_vis = [
                        inst
                        for inst in f2.instances
                        if scene_max_obj_count[inst.obj_id] == 1
                        and check_tless_referent_disambiguation(f2, inst.obj_id, models_info)[0]
                        and classify_instance_visibility(inst, f2, use_mask=False)[0] == "visible_clear"
                    ]
                    if len(f2_vis) < 2:
                        continue
                    f1_oids = {inst.obj_id for inst in f1_vis}
                    shared_f2 = [inst for inst in f2_vis if inst.obj_id in f1_oids]
                    if len(shared_f2) < 2:
                        continue
                    for a_i in range(len(shared_f2)):
                        for b_i in range(len(shared_f2)):
                            if a_i == b_i:
                                continue
                            anc_inst = shared_f2[a_i]
                            tgt_inst = shared_f2[b_i]
                            anc_name = resolve_object_referent("tless", anc_inst.obj_id, models_info=models_info)
                            tgt_name = resolve_object_referent("tless", tgt_inst.obj_id, models_info=models_info)
                            if anc_name == tgt_name:
                                continue
                            side2, du2 = _camera_frame_left_right(f2, anc_inst.cam_t_m2c, tgt_inst.cam_t_m2c)
                            if side2 is None:
                                continue
                            t2_cons_cands.append(
                                {
                                    "real_scene_id": real_scene_id,
                                    "f1": f1,
                                    "f2": f2,
                                    "anc": anc_inst,
                                    "tgt": tgt_inst,
                                    "anc_name": anc_name,
                                    "tgt_name": tgt_name,
                                    "side": side2,
                                    "du_norm": round(du2, 4),
                                    "baseline_deg": round(b_deg, 2),
                                    "primary_object_key": f"tless_{tgt_inst.obj_id}",
                                }
                            )
            rem_t2 = max_t2_per_scene - t2_emitted_scene
            chosen_cons = _balance_binary_candidates(
                t2_cons_cands,
                key_fn=lambda c: str(c["side"]),
                limit=rem_t2,
                rng=rng,
            )
            for c_idx, c in enumerate(chosen_cons):
                f1 = c["f1"]
                f2 = c["f2"]
                anc_inst = c["anc"]
                tgt_inst = c["tgt"]
                im1_rel, sha1 = _export_upright_frame_image(f1, images_dir, "tless", img_cache)
                im2_rel, sha2 = _export_upright_frame_image(f2, images_dir, "tless", img_cache)
                sem_ans = str(c["side"])
                stem = (
                    f"Review frame one alongside frame two from this tabletop: "
                    f"in frame two's viewer framing, lies the {c['tgt_name']} leftward or rightward "
                    f"beside the {c['anc_name']}?"
                )
                fam_id = (
                    f"bop_val_{real_scene_id}_t2_cons_{f1.im_id:06d}_{f2.im_id:06d}_"
                    f"o{tgt_inst.obj_id}_a{anc_inst.obj_id}"
                )
                asset_ids = [f"bop_tless_obj_{tgt_inst.obj_id:06d}", f"bop_tless_obj_{anc_inst.obj_id:06d}"]
                side_k = t2_cons_side_counts[sem_ans]
                side_offset = 0 if sem_ans == "left" else 1
                use_mcq = ((side_k + side_offset) % 2) == 1
                t2_cons_side_counts[sem_ans] += 1
                if use_mcq:
                    is_left = sem_ans == "left"
                    choices = [
                        ("Left flank", is_left, False),
                        ("Right flank", not is_left, False),
                        ("Straight inline", False, False),
                        ("Blocked across both frames", False, True),
                    ]
                    mcq = _render_bare_mcq(stem, choices, rng, partition="real_val")
                    records.append(
                        {
                            "id": f"bop_val_t2_cons_mcq_{scene.scene_id}_{c_idx:03d}",
                            "family_id": fam_id,
                            "scene_id": f"bop_{real_scene_id}",
                            "real_scene_id": real_scene_id,
                            "cluster_id": real_scene_id,
                            "group_id": fam_id,
                            "dataset": "tless",
                            "domain": "real",
                            "source": "bop_tless",
                            "license": "CC-BY-4.0",
                            "partition": "real_val",
                            "task_family": "T2",
                            "sub_bucket": "consistent",
                            "mode": "mcq_bare",
                            "include_abstention_option": True,
                            "is_unanswerable": False,
                            "reference_frame": "camera",
                            "is_directed_anchor": False,
                            "t3_observer_type": None,
                            "observer_matches_camera": None,
                            "observability_tier": "visible_clear",
                            "images": [im1_rel, im2_rel],
                            "image_sha256": [sha1, sha2],
                            "question": mcq["prompt"],
                            "answer": mcq["answer"],
                            "messages": _build_halo_messages(2, mcq["prompt"], mcq["answer"]),
                            "gold_option": mcq["gold_option"],
                            "abstention_option": mcq["abstention_option"],
                            "options": mcq["options"],
                            "semantic_answer": sem_ans,
                            "gold_evidence": "visible",
                            "gold_seen": "photo2",
                            "valid_seen": ["photo1", "photo2"],
                            "gold_answer": sem_ans,
                            "gold_next": "none",
                            "valid_next": ["none"],
                            "template_id": "bop_val_t2_cons_mcq_0",
                            "asset_ids": asset_ids,
                            "hdri_id": None,
                            "camera_baseline_deg": c["baseline_deg"],
                            "certificate": {
                                "camera_baseline_deg": c["baseline_deg"],
                                "du_norm": c["du_norm"],
                                "sub_bucket": "consistent",
                            },
                        }
                    )
                else:
                    prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
                    ans = _format_inspect_answer("visible", "photo2", sem_ans, "none")
                    records.append(
                        {
                            "id": f"bop_val_t2_cons_insp_{scene.scene_id}_{c_idx:03d}",
                            "family_id": fam_id,
                            "scene_id": f"bop_{real_scene_id}",
                            "real_scene_id": real_scene_id,
                            "cluster_id": real_scene_id,
                            "group_id": fam_id,
                            "dataset": "tless",
                            "domain": "real",
                            "source": "bop_tless",
                            "license": "CC-BY-4.0",
                            "partition": "real_val",
                            "task_family": "T2",
                            "sub_bucket": "consistent",
                            "mode": "inspect",
                            "include_abstention_option": False,
                            "is_unanswerable": False,
                            "reference_frame": "camera",
                            "is_directed_anchor": False,
                            "t3_observer_type": None,
                            "observer_matches_camera": None,
                            "observability_tier": "visible_clear",
                            "images": [im1_rel, im2_rel],
                            "image_sha256": [sha1, sha2],
                            "question": prompt,
                            "answer": ans,
                            "messages": _build_halo_messages(2, prompt, ans),
                            "gold_option": None,
                            "abstention_option": None,
                            "semantic_answer": sem_ans,
                            "gold_evidence": "visible",
                            "gold_seen": "photo2",
                            "valid_seen": ["photo1", "photo2"],
                            "gold_answer": sem_ans,
                            "gold_next": "none",
                            "valid_next": ["none"],
                            "evidence": "visible",
                            "seen": "photo2",
                            "inspect_answer": sem_ans,
                            "next_action": "none",
                            "template_id": "bop_val_t2_cons_inspect_0",
                            "asset_ids": asset_ids,
                            "hdri_id": None,
                            "camera_baseline_deg": c["baseline_deg"],
                            "certificate": {
                                "camera_baseline_deg": c["baseline_deg"],
                                "du_norm": c["du_norm"],
                                "sub_bucket": "consistent",
                            },
                        }
                    )

        # --- T3 (directed-anchor "standing at A facing B", balanced observer == camera vs != camera) ---
        t3_scene_cands: list[dict[str, Any]] = []
        stride_t3 = max(1, len(scene.frames) // 24)
        for frame in scene.frames[::stride_t3]:
            eligible_vis: list[tuple[BopGtInstance, str]] = []
            for inst in frame.instances:
                if scene_max_obj_count[inst.obj_id] > 1:
                    continue
                ok_d, _, _ = check_tless_referent_disambiguation(frame, inst.obj_id, models_info)
                if not ok_d:
                    continue
                tier, _ = classify_instance_visibility(inst, frame, use_mask=False)
                if tier == "visible_clear":
                    ref_name = resolve_object_referent("tless", inst.obj_id, models_info=models_info)
                    eligible_vis.append((inst, ref_name))
            if len(eligible_vis) < 3:
                continue
            for sub, sub_ref in eligible_vis:
                for anc, anc_ref in eligible_vis:
                    if anc.obj_id == sub.obj_id or anc_ref == sub_ref:
                        continue
                    for tgt, tgt_ref in eligible_vis:
                        if tgt.obj_id in (sub.obj_id, anc.obj_id) or tgt_ref in (sub_ref, anc_ref):
                            continue
                        cert = certify_directed_anchor_t3(frame, sub, anc, tgt)
                        if not cert["passed"]:
                            continue
                        t3_scene_cands.append(
                            {
                                "real_scene_id": real_scene_id,
                                "frame": frame,
                                "sub": sub,
                                "anc": anc,
                                "tgt": tgt,
                                "cert": cert,
                                "primary_object_key": f"tless_{tgt.obj_id}",
                            }
                        )

        selected_t3 = _balance_binary_candidates(
            t3_scene_cands,
            key_fn=lambda c: (bool(c["cert"]["observer_matches_camera"]), str(c["cert"]["label"])),
            limit=max_t3_per_scene,
            rng=rng,
        )
        for t_idx, c in enumerate(selected_t3):
            frame = c["frame"]
            sub: BopGtInstance = c["sub"]
            anc: BopGtInstance = c["anc"]
            tgt: BopGtInstance = c["tgt"]
            cert = c["cert"]
            sub_name = resolve_object_referent("tless", sub.obj_id, models_info=models_info)
            anc_name = resolve_object_referent("tless", anc.obj_id, models_info=models_info)
            tgt_name = resolve_object_referent("tless", tgt.obj_id, models_info=models_info)
            img_rel, sha = _export_upright_frame_image(frame, images_dir, "tless", img_cache)

            pool = DIRECTED_ANCHOR_TEMPLATES["real_val"]
            sem_ans = str(cert["label"])
            obs_eq = bool(cert["observer_matches_camera"])
            stratum_key = (obs_eq, sem_ans)
            stratum_k = t3_stratum_counts[stratum_key]
            # Latin-square parity: balances (mode, observer_matches_camera, left/right, template_id) orthogonally.
            stratum_offset = 0 if stratum_key in {(False, "left"), (True, "right")} else 1
            use_mcq = ((stratum_k + stratum_offset) % 2) == 1
            tm_i = ((stratum_k // 2) + (0 if sem_ans == "left" else 1)) % len(pool)
            t3_stratum_counts[stratum_key] += 1
            stem = pool[tm_i].format(subject=sub_name, anchor=anc_name, target=tgt_name)
            fam_id = f"bop_val_{real_scene_id}_t3_{frame.im_id:06d}_{sub.obj_id}_{anc.obj_id}_{tgt.obj_id}"
            asset_ids = [
                f"bop_tless_obj_{sub.obj_id:06d}",
                f"bop_tless_obj_{anc.obj_id:06d}",
                f"bop_tless_obj_{tgt.obj_id:06d}",
            ]
            if use_mcq:
                is_left = sem_ans == "left"
                choices = [
                    ("Left flank", is_left, False),
                    ("Right flank", not is_left, False),
                    ("Straight inline", False, False),
                    ("Rear side", False, False),
                ]
                mcq = _render_bare_mcq(stem, choices, rng, partition="real_val")
                records.append(
                    {
                        "id": f"bop_val_t3_mcq_{scene.scene_id}_{t_idx:03d}",
                        "family_id": fam_id,
                        "scene_id": f"bop_{real_scene_id}",
                        "real_scene_id": real_scene_id,
                        "cluster_id": real_scene_id,
                        "group_id": fam_id,
                        "dataset": "tless",
                        "domain": "real",
                        "source": "bop_tless",
                        "license": "CC-BY-4.0",
                        "partition": "real_val",
                        "task_family": "T3",
                        "sub_bucket": "directed_anchor",
                        "mode": "mcq_bare",
                        "include_abstention_option": False,
                        "is_unanswerable": False,
                        "reference_frame": "subject",
                        "is_directed_anchor": True,
                        "t3_observer_type": "directed_anchor",
                        "observer_matches_camera": bool(cert["observer_matches_camera"]),
                        "observability_tier": "visible_clear",
                        "images": [img_rel],
                        "image_sha256": [sha],
                        "question": mcq["prompt"],
                        "answer": mcq["answer"],
                        "messages": _build_halo_messages(1, mcq["prompt"], mcq["answer"]),
                        "gold_option": mcq["gold_option"],
                        "abstention_option": None,
                        "options": mcq["options"],
                        "semantic_answer": sem_ans,
                        "gold_evidence": "visible",
                        "gold_seen": "photo1",
                        "gold_answer": sem_ans,
                        "gold_next": "none",
                        "valid_next": ["none"],
                        "template_id": f"bop_val_t3_directed_mcq_{tm_i}",
                        "asset_ids": asset_ids,
                        "hdri_id": None,
                        "certificate": cert,
                    }
                )
            else:
                prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
                ans = _format_inspect_answer("visible", "photo1", sem_ans, "none")
                records.append(
                    {
                        "id": f"bop_val_t3_insp_{scene.scene_id}_{t_idx:03d}",
                        "family_id": fam_id,
                        "scene_id": f"bop_{real_scene_id}",
                        "real_scene_id": real_scene_id,
                        "cluster_id": real_scene_id,
                        "group_id": fam_id,
                        "dataset": "tless",
                        "domain": "real",
                        "source": "bop_tless",
                        "license": "CC-BY-4.0",
                        "partition": "real_val",
                        "task_family": "T3",
                        "sub_bucket": "directed_anchor",
                        "mode": "inspect",
                        "include_abstention_option": False,
                        "is_unanswerable": False,
                        "reference_frame": "subject",
                        "is_directed_anchor": True,
                        "t3_observer_type": "directed_anchor",
                        "observer_matches_camera": bool(cert["observer_matches_camera"]),
                        "observability_tier": "visible_clear",
                        "images": [img_rel],
                        "image_sha256": [sha],
                        "question": prompt,
                        "answer": ans,
                        "messages": _build_halo_messages(1, prompt, ans),
                        "gold_option": None,
                        "abstention_option": None,
                        "semantic_answer": sem_ans,
                        "gold_evidence": "visible",
                        "gold_seen": "photo1",
                        "gold_answer": sem_ans,
                        "gold_next": "none",
                        "valid_next": ["none"],
                        "evidence": "visible",
                        "seen": "photo1",
                        "inspect_answer": sem_ans,
                        "next_action": "none",
                        "template_id": f"bop_val_t3_directed_insp_{tm_i}",
                        "asset_ids": asset_ids,
                        "hdri_id": None,
                        "certificate": cert,
                    }
                )

        sys.stderr.write(
            f"[tless] scene={scene.scene_id} total_records={len(records)} "
            f"(t1_hid={len(selected_hid)}, t2_occ={len(chosen_rev) + len(chosen_sh)}, t3={len(selected_t3)})\n"
        )
        sys.stderr.flush()

    records_path = output_dir / "records.jsonl"
    records_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )

    qualification = evaluate_real_val_qualification(records, archive_variant=archive_variant)
    qual_path = output_dir / "real_val_qualification.json"
    qual_path.write_text(json.dumps(qualification, indent=2) + "\n", encoding="utf-8")

    contact_paths = generate_contact_sheet(
        records,
        output_dir,
        title=f"TRACE-Factory v5 Real-Val (T-LESS {archive_variant}) Contact Sheet",
        qualification=qualification,
    )

    manifest = {
        "schema_version": "v5-bop-tless-real-val",
        "partition": "real_val",
        "dataset": "tless",
        "license": "CC-BY-4.0",
        "archive_variant": archive_variant,
        "n_scenes_scanned": len(scenes),
        "n_records": len(records),
        "task_counts": dict(sorted(Counter(r["task_family"] for r in records).items())),
        "disambiguation_rejects": dict(sorted(disambig_rejects.items())),
        "occlusion_rejects": dict(sorted(occlusion_rejects.items())),
        "qualified": qualification["qualified"],
        "real_val_qualification_json": qual_path.name,
        "records_jsonl": records_path.name,
        **{key: Path(path).relative_to(output_dir).as_posix() for key, path in contact_paths.items()},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Builder 3: Sealed TRACE-CF-Real (`YCB-V`, 12 Real Videos, Up to 36 Bundles)
# ---------------------------------------------------------------------------


def build_ycbv_sealed_cf_real(
    ycbv_root: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    split_subdir: str | None = None,
    max_bundles: int = MAX_YCBV_CF_REAL_BUNDLES,
    baseline_range_deg: tuple[float, float] = (MATCHED_BASELINE_MIN_DEG, MATCHED_BASELINE_MAX_DEG),
    max_frames_per_scene: int | None = None,
) -> dict[str, Any]:
    """Build Sealed `TRACE-CF-Real` bundles on `YCB-V` (`ycbv_test_bop19.zip`, MIT, 12 real videos).

    Strictly excludes synthetic YCB-V train, uses exact human-readable YCB-V household object names
    (all 21 items, zero generic IDs), tags every item with its video cluster ID, and emits restricted-menu
    Next-View closed-loop items ONLY when >= 2 feasible alternatives + a non-resolving control frame exist
    in the same video.
    """
    _ = seed
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir = output_dir / "images"
    img_cache: dict[tuple[str, str, int], tuple[str, str]] = {}

    scenes = load_bop_scenes(
        ycbv_root,
        "ycbv",
        split_subdir=split_subdir,
        max_frames_per_scene=max_frames_per_scene,
    )
    if not scenes:
        raise ValueError(f"No YCB-V real test scenes found under {ycbv_root}")

    all_obj_ids = {inst.obj_id for sc in scenes for fr in sc.frames for inst in fr.instances}
    meshes = load_bop_meshes(ycbv_root, obj_ids=all_obj_ids)
    b_lo, b_hi = baseline_range_deg

    records: list[dict[str, Any]] = []
    bundle_summaries: list[dict[str, Any]] = []
    closed_loop_episodes: list[dict[str, Any]] = []
    raw_zero_visib_total = 0
    raw_sliver_total = 0
    max_bundles_per_video = max(1, math.ceil(max_bundles / max(1, len(scenes))))

    for scene in scenes:
        if len(bundle_summaries) >= max_bundles:
            break
        video_cluster_id = f"ycbv_{scene.scene_id}"
        video_bundles_emitted = 0
        depth_cache: dict[int, np.ndarray] = {}

        def _get_depth(fr: BopFrame, _cache: dict[int, np.ndarray] = depth_cache) -> np.ndarray | None:
            if fr.im_id in _cache:
                return _cache[fr.im_id]
            if fr.depth_path is None or not fr.depth_path.exists():
                return None
            arr = load_depth_mm(fr.depth_path, fr.depth_scale)
            _cache[fr.im_id] = arr
            return arr

        witnesses_by_key: dict[tuple[int, int], list[tuple[BopFrame, BopGtInstance]]] = defaultdict(list)
        slivers_by_key: dict[tuple[int, int], list[tuple[BopFrame, BopGtInstance]]] = defaultdict(list)
        hidden_raw_by_key: dict[tuple[int, int], list[tuple[BopFrame, BopGtInstance]]] = defaultdict(list)

        for frame in scene.frames:
            oid_counts = Counter(inst.obj_id for inst in frame.instances)
            for inst in frame.instances:
                if oid_counts[inst.obj_id] > 1:
                    continue
                key = (inst.inst_idx, inst.obj_id)
                tier, _ = classify_instance_visibility(inst, frame, use_mask=False)
                if tier == "visible_clear":
                    witnesses_by_key[key].append((frame, inst))
                elif tier == "visible_messy_sliver":
                    slivers_by_key[key].append((frame, inst))
                    raw_sliver_total += 1
                elif tier == "zero_visible":
                    hidden_raw_by_key[key].append((frame, inst))
                    raw_zero_visib_total += 1

        # Certify depth-supported real occlusions
        cert_hidden_by_key: dict[
            tuple[int, int], list[tuple[BopFrame, BopGtInstance, BopFrame, OcclusionCertificate]]
        ] = defaultdict(list)
        for key, hid_list in hidden_raw_by_key.items():
            w_list = witnesses_by_key.get(key, [])
            mesh = meshes.get(key[1])
            if not w_list or mesh is None:
                continue
            w_frame, w_inst = max(w_list, key=lambda p: p[1].visib_fract)
            for h_frame, h_inst in hid_list:
                cert = certify_bop_real_occlusion(
                    scene_id=scene.scene_id,
                    hidden_frame=h_frame,
                    hidden_inst=h_inst,
                    witness_frame=w_frame,
                    witness_inst=w_inst,
                    mesh=mesh,
                    depth_mm=_get_depth(h_frame),
                )
                if cert.passed:
                    cert_hidden_by_key[key].append((h_frame, h_inst, w_frame, cert))

        # 1) T1 Occlusion Bundle (`bundle_C_sliver`, 2 scored cells: visible sliver/clear vs depth-supported hidden)
        if video_bundles_emitted < max_bundles_per_video and len(bundle_summaries) < max_bundles:
            for key, cert_entries in cert_hidden_by_key.items():
                oid = key[1]
                obj_name = resolve_object_referent("ycbv", oid)
                h_frame, h_inst, w_frame, cert = cert_entries[0]
                vis_pool = slivers_by_key.get(key) or witnesses_by_key.get(key)
                if not vis_pool:
                    continue
                v_frame, v_inst = vis_pool[0]
                v_tier, _ = classify_instance_visibility(v_inst, v_frame)
                bundle_id = f"cf_real_{video_cluster_id}_bundle_C_o{oid}"

                w_frames = [wf for wf, _ in witnesses_by_key[key]]
                valid_moves = []
                for wf in w_frames:
                    act, _ = classify_relative_camera_move(h_frame, wf, shared_inst_key=key)
                    if act is not None and act not in valid_moves:
                        valid_moves.append(act)
                next_act = valid_moves[0] if valid_moves else "left"
                valid_next = valid_moves if valid_moves else [next_act]

                stem = (
                    f"Survey this household tabletop view: judge whether the {obj_name} "
                    f"is present there, missing altogether, or obscured behind another object."
                )
                prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
                v_rel, v_sha = _export_upright_frame_image(v_frame, images_dir, "ycbv", img_cache)
                h_rel, h_sha = _export_upright_frame_image(h_frame, images_dir, "ycbv", img_cache)

                cell_vis = {
                    "id": f"{bundle_id}__visible",
                    "family_id": bundle_id,
                    "scene_id": f"bop_{video_cluster_id}",
                    "real_scene_id": video_cluster_id,
                    "video_cluster_id": video_cluster_id,
                    "cluster_id": video_cluster_id,
                    "group_id": bundle_id,
                    "bundle_id": bundle_id,
                    "bundle_type": "bundle_C_sliver",
                    "cell_id": "sliver_visible",
                    "cell_role": "sliver_visible",
                    "probe_type": "bundle_C_sliver",
                    "dataset": "ycbv",
                    "domain": "real",
                    "source": "bop_ycbv",
                    "license": "MIT",
                    "partition": "sealed_cf_real",
                    "task_family": "T1",
                    "sub_bucket": v_tier,
                    "mode": "inspect",
                    "include_abstention_option": False,
                    "is_unanswerable": False,
                    "reference_frame": "camera",
                    "is_directed_anchor": False,
                    "t3_observer_type": None,
                    "observer_matches_camera": None,
                    "observability_tier": v_tier,
                    "object_name": obj_name,
                    "images": [v_rel],
                    "image_sha256": [v_sha],
                    "question": prompt,
                    "answer": _format_inspect_answer("visible", "photo1", "yes", "none"),
                    "messages": _build_halo_messages(
                        1, prompt, _format_inspect_answer("visible", "photo1", "yes", "none")
                    ),
                    "gold_option": None,
                    "abstention_option": None,
                    "semantic_answer": "yes",
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "gold_answer": "yes",
                    "gold_next": "none",
                    "valid_next": ["none"],
                    "evidence": "visible",
                    "seen": "photo1",
                    "inspect_answer": "yes",
                    "next_action": "none",
                    "template_id": "bop_cf_real_t1_0",
                    "asset_ids": [f"bop_ycbv_obj_{oid:06d}"],
                    "hdri_id": None,
                    "certificate": {
                        "video_cluster_id": video_cluster_id,
                        "im_id": v_frame.im_id,
                        "object_name": obj_name,
                        "visib_fract": round(v_inst.visib_fract, 4),
                    },
                }
                cell_hid = {
                    "id": f"{bundle_id}__hidden",
                    "family_id": bundle_id,
                    "scene_id": f"bop_{video_cluster_id}",
                    "real_scene_id": video_cluster_id,
                    "video_cluster_id": video_cluster_id,
                    "cluster_id": video_cluster_id,
                    "group_id": bundle_id,
                    "bundle_id": bundle_id,
                    "bundle_type": "bundle_C_sliver",
                    "cell_id": "occluded_hidden",
                    "cell_role": "occluded_hidden",
                    "probe_type": "bundle_C_sliver",
                    "dataset": "ycbv",
                    "domain": "real",
                    "source": "bop_ycbv",
                    "license": "MIT",
                    "partition": "sealed_cf_real",
                    "task_family": "T1",
                    "sub_bucket": "depth_supported_hidden",
                    "mode": "inspect",
                    "include_abstention_option": False,
                    "is_unanswerable": True,
                    "reference_frame": "camera",
                    "is_directed_anchor": False,
                    "t3_observer_type": None,
                    "observer_matches_camera": None,
                    "observability_tier": "depth_supported_real_occlusion",
                    "object_name": obj_name,
                    "images": [h_rel],
                    "image_sha256": [h_sha],
                    "question": prompt,
                    "answer": _format_inspect_answer("hidden", "none", "unknown", next_act),
                    "messages": _build_halo_messages(
                        1, prompt, _format_inspect_answer("hidden", "none", "unknown", next_act)
                    ),
                    "gold_option": None,
                    "abstention_option": None,
                    "semantic_answer": "unknown",
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "gold_next": next_act,
                    "valid_next": valid_next,
                    "evidence": "hidden",
                    "seen": "none",
                    "inspect_answer": "unknown",
                    "next_action": next_act,
                    "template_id": "bop_cf_real_t1_0",
                    "asset_ids": [f"bop_ycbv_obj_{oid:06d}"],
                    "hdri_id": None,
                    "certificate": cert.to_dict(),
                }
                records.extend([cell_vis, cell_hid])
                bundle_summaries.append(
                    {
                        "bundle_id": bundle_id,
                        "bundle_type": "bundle_C_sliver",
                        "video_cluster_id": video_cluster_id,
                        "task_family": "T1",
                        "n_cells": 2,
                        "object_name": obj_name,
                    }
                )
                video_bundles_emitted += 1
                break

        # 2) T2 Matched-Baseline Bundle (`bundle_D_twoview`, 2 scored cells: reveals vs still_hidden)
        if video_bundles_emitted < max_bundles_per_video and len(bundle_summaries) < max_bundles:
            built_t2 = False
            for key, cert_entries in cert_hidden_by_key.items():
                if built_t2:
                    break
                oid = key[1]
                obj_name = resolve_object_referent("ycbv", oid)
                w_list = witnesses_by_key.get(key, [])
                rev_pair: tuple[BopFrame, BopFrame, float, OcclusionCertificate] | None = None
                sh_pair: tuple[BopFrame, BopFrame, float, OcclusionCertificate, OcclusionCertificate] | None = None
                for h_frame, _, _, h_cert in cert_entries:
                    if rev_pair is None:
                        for wf, _ in w_list:
                            b_deg = compute_camera_baseline_deg(h_frame, wf, shared_inst_key=key)
                            if b_deg is not None and b_lo <= b_deg <= b_hi:
                                rev_pair = (h_frame, wf, b_deg, h_cert)
                                break
                    if sh_pair is None:
                        for h2_frame, _, _, h2_cert in cert_entries:
                            if h2_frame.im_id <= h_frame.im_id:
                                continue
                            b_deg = compute_camera_baseline_deg(h_frame, h2_frame, shared_inst_key=key)
                            if b_deg is not None and b_lo <= b_deg <= b_hi:
                                sh_pair = (h_frame, h2_frame, b_deg, h_cert, h2_cert)
                                break
                if rev_pair is not None and sh_pair is not None:
                    bundle_id = f"cf_real_{video_cluster_id}_bundle_D_o{oid}"
                    stem = (
                        f"Inspect initial capture alongside follow-up capture of this room: "
                        f"jointly judge whether the {obj_name} is present there "
                        f"(if obscured, choose Next anchored at shot two)."
                    )
                    prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
                    r_f1, r_f2, r_b, r_cert = rev_pair
                    s_f1, s_f2, s_b, s_c1, s_c2 = sh_pair
                    r1_rel, r1_sha = _export_upright_frame_image(r_f1, images_dir, "ycbv", img_cache)
                    r2_rel, r2_sha = _export_upright_frame_image(r_f2, images_dir, "ycbv", img_cache)
                    s1_rel, s1_sha = _export_upright_frame_image(s_f1, images_dir, "ycbv", img_cache)
                    s2_rel, s2_sha = _export_upright_frame_image(s_f2, images_dir, "ycbv", img_cache)

                    w_frames = [wf for wf, _ in w_list]
                    sh_moves = []
                    for wf in w_frames:
                        act, _ = classify_relative_camera_move(s_f2, wf, shared_inst_key=key)
                        if act is not None and act not in sh_moves:
                            sh_moves.append(act)
                    sh_next = sh_moves[0] if sh_moves else "left"
                    sh_valid_next = sh_moves if sh_moves else [sh_next]

                    c_rev = {
                        "id": f"{bundle_id}__reveals",
                        "family_id": bundle_id,
                        "scene_id": f"bop_{video_cluster_id}",
                        "real_scene_id": video_cluster_id,
                        "video_cluster_id": video_cluster_id,
                        "cluster_id": video_cluster_id,
                        "group_id": bundle_id,
                        "bundle_id": bundle_id,
                        "bundle_type": "bundle_D_twoview",
                        "cell_id": "reveals",
                        "cell_role": "reveals",
                        "probe_type": "bundle_D_twoview",
                        "dataset": "ycbv",
                        "domain": "real",
                        "source": "bop_ycbv",
                        "license": "MIT",
                        "partition": "sealed_cf_real",
                        "task_family": "T2",
                        "sub_bucket": "reveals",
                        "mode": "inspect",
                        "include_abstention_option": False,
                        "is_unanswerable": False,
                        "reference_frame": "camera",
                        "is_directed_anchor": False,
                        "t3_observer_type": None,
                        "observer_matches_camera": None,
                        "observability_tier": "visible_clear",
                        "object_name": obj_name,
                        "images": [r1_rel, r2_rel],
                        "image_sha256": [r1_sha, r2_sha],
                        "question": prompt,
                        "answer": _format_inspect_answer("visible", "photo2", "yes", "none"),
                        "messages": _build_halo_messages(
                            2, prompt, _format_inspect_answer("visible", "photo2", "yes", "none")
                        ),
                        "gold_option": None,
                        "abstention_option": None,
                        "semantic_answer": "yes",
                        "gold_evidence": "visible",
                        "gold_seen": "photo2",
                        "gold_answer": "yes",
                        "gold_next": "none",
                        "valid_next": ["none"],
                        "evidence": "visible",
                        "seen": "photo2",
                        "inspect_answer": "yes",
                        "next_action": "none",
                        "template_id": "bop_cf_real_t2_0",
                        "asset_ids": [f"bop_ycbv_obj_{oid:06d}"],
                        "hdri_id": None,
                        "camera_baseline_deg": round(r_b, 2),
                        "certificate": {"camera_baseline_deg": round(r_b, 2), "hidden_cert": r_cert.to_dict()},
                    }
                    c_sh = {
                        "id": f"{bundle_id}__still_hidden",
                        "family_id": bundle_id,
                        "scene_id": f"bop_{video_cluster_id}",
                        "real_scene_id": video_cluster_id,
                        "video_cluster_id": video_cluster_id,
                        "cluster_id": video_cluster_id,
                        "group_id": bundle_id,
                        "bundle_id": bundle_id,
                        "bundle_type": "bundle_D_twoview",
                        "cell_id": "still_hidden",
                        "cell_role": "still_hidden",
                        "probe_type": "bundle_D_twoview",
                        "dataset": "ycbv",
                        "domain": "real",
                        "source": "bop_ycbv",
                        "license": "MIT",
                        "partition": "sealed_cf_real",
                        "task_family": "T2",
                        "sub_bucket": "still_hidden",
                        "mode": "inspect",
                        "include_abstention_option": False,
                        "is_unanswerable": True,
                        "reference_frame": "camera",
                        "is_directed_anchor": False,
                        "t3_observer_type": None,
                        "observer_matches_camera": None,
                        "observability_tier": "depth_supported_real_occlusion",
                        "object_name": obj_name,
                        "images": [s1_rel, s2_rel],
                        "image_sha256": [s1_sha, s2_sha],
                        "question": prompt,
                        "answer": _format_inspect_answer("hidden", "none", "unknown", sh_next),
                        "messages": _build_halo_messages(
                            2, prompt, _format_inspect_answer("hidden", "none", "unknown", sh_next)
                        ),
                        "gold_option": None,
                        "abstention_option": None,
                        "semantic_answer": "unknown",
                        "gold_evidence": "hidden",
                        "gold_seen": "none",
                        "gold_answer": "unknown",
                        "gold_next": sh_next,
                        "valid_next": sh_valid_next,
                        "evidence": "hidden",
                        "seen": "none",
                        "inspect_answer": "unknown",
                        "next_action": sh_next,
                        "template_id": "bop_cf_real_t2_0",
                        "asset_ids": [f"bop_ycbv_obj_{oid:06d}"],
                        "hdri_id": None,
                        "camera_baseline_deg": round(s_b, 2),
                        "certificate": {
                            "camera_baseline_deg": round(s_b, 2),
                            "cert_photo1": s_c1.to_dict(),
                            "cert_photo2": s_c2.to_dict(),
                        },
                    }
                    records.extend([c_rev, c_sh])
                    bundle_summaries.append(
                        {
                            "bundle_id": bundle_id,
                            "bundle_type": "bundle_D_twoview",
                            "video_cluster_id": video_cluster_id,
                            "task_family": "T2",
                            "n_cells": 2,
                            "object_name": obj_name,
                            "reveals_baseline_deg": round(r_b, 2),
                            "still_hidden_baseline_deg": round(s_b, 2),
                        }
                    )
                    video_bundles_emitted += 1
                    built_t2 = True

        # 3) T3 Frame-Flip Bundles (`bundle_B_frame`, 4 scored cells: directed A->B, opposite B->A, cam(A), cam(B))
        #    Emit up to 2 distinct bundles per video (distinct frames/triplets) while respecting max_bundles_per_video.
        t3_target_for_video = min(
            2, max_bundles_per_video - video_bundles_emitted, max_bundles - len(bundle_summaries)
        )
        if t3_target_for_video > 0:
            t3_emitted = 0
            used_t3_triplets: set[tuple[int, int, int]] = set()
            frame_order = list(scene.frames)
            if len(frame_order) > 2:
                # Try early and late viewpoints along the video sweep for viewpoint diversity
                frame_order = [frame_order[0], frame_order[-1], *frame_order[1:-1]]
            for frame in frame_order:
                if t3_emitted >= t3_target_for_video or len(bundle_summaries) >= max_bundles:
                    break
                oid_counts = Counter(inst.obj_id for inst in frame.instances)
                clear = [
                    inst
                    for inst in frame.instances
                    if oid_counts[inst.obj_id] == 1
                    and classify_instance_visibility(inst, frame, use_mask=False)[0] == "visible_clear"
                ]
                if len(clear) < 3:
                    continue
                built_frame_t3 = False
                for i_a in range(len(clear)):
                    if built_frame_t3:
                        break
                    for i_b in range(i_a + 1, len(clear)):
                        if built_frame_t3:
                            break
                        a_inst, b_inst = clear[i_a], clear[i_b]
                        for i_t in range(len(clear)):
                            if i_t in (i_a, i_b):
                                continue
                            t_inst = clear[i_t]
                            triplet_sig = (a_inst.obj_id, b_inst.obj_id, t_inst.obj_id)
                            if triplet_sig in used_t3_triplets and len(clear) > 3:
                                continue
                            cert_ab = certify_directed_anchor_t3(frame, a_inst, b_inst, t_inst)
                            cert_ba = certify_directed_anchor_t3(frame, b_inst, a_inst, t_inst)
                            if not (cert_ab["passed"] and cert_ba["passed"]):
                                continue
                            if cert_ab["label"] == cert_ba["label"]:
                                continue
                            cam_a_lbl, _ = _camera_frame_left_right(frame, a_inst.cam_t_m2c, t_inst.cam_t_m2c)
                            if cam_a_lbl is None:
                                continue

                            name_a = resolve_object_referent("ycbv", a_inst.obj_id)
                            name_b = resolve_object_referent("ycbv", b_inst.obj_id)
                            name_t = resolve_object_referent("ycbv", t_inst.obj_id)
                            img_rel, sha = _export_upright_frame_image(frame, images_dir, "ycbv", img_cache)
                            bundle_id = f"cf_real_{video_cluster_id}_bundle_B_f{frame.im_id:06d}_n{t3_emitted}"
                            asset_ids = [
                                f"bop_ycbv_obj_{a_inst.obj_id:06d}",
                                f"bop_ycbv_obj_{b_inst.obj_id:06d}",
                                f"bop_ycbv_obj_{t_inst.obj_id:06d}",
                            ]

                            dir_tmpl = DIRECTED_ANCHOR_TEMPLATES["sealed_cf_real"][0]
                            cam_tmpl = CAMERA_FRAME_TEMPLATES["sealed_cf_real"][0]
                            cam_inv_stem = (
                                f"Disregarding the heading linking the {name_b} onto the {name_a}, "
                                f"by raw image framing alone (viewer-left versus viewer-right), "
                                f"rests the {name_t} leftward versus rightward compared with the {name_a}?"
                            )
                            cell_specs = [
                                (
                                    "yaw0_subject",
                                    "subject",
                                    True,
                                    "directed_anchor",
                                    dir_tmpl.format(subject=name_a, anchor=name_b, target=name_t),
                                    str(cert_ab["label"]),
                                    bool(cert_ab["observer_matches_camera"]),
                                    "bop_cf_real_t3_directed_0",
                                    cert_ab,
                                ),
                                (
                                    "yaw180_subject",
                                    "subject",
                                    True,
                                    "directed_anchor",
                                    dir_tmpl.format(subject=name_b, anchor=name_a, target=name_t),
                                    str(cert_ba["label"]),
                                    bool(cert_ba["observer_matches_camera"]),
                                    "bop_cf_real_t3_directed_0",
                                    cert_ba,
                                ),
                                (
                                    "yaw0_camera",
                                    "camera",
                                    False,
                                    "camera_frame",
                                    cam_tmpl.format(anchor=name_a, target=name_t),
                                    str(cam_a_lbl),
                                    True,
                                    "bop_cf_real_t3_camera_0",
                                    {"camera_label": cam_a_lbl, "anchor": name_a, "target": name_t},
                                ),
                                (
                                    "yaw180_camera",
                                    "camera",
                                    False,
                                    "camera_frame",
                                    cam_inv_stem,
                                    str(cam_a_lbl),
                                    True,
                                    "bop_cf_real_t3_camera_1",
                                    {"camera_label": cam_a_lbl, "anchor": name_a, "target": name_t},
                                ),
                            ]
                            for (
                                cell_id,
                                ref_frame,
                                is_dir,
                                obs_t,
                                stem,
                                lbl,
                                obs_eq_cam,
                                tmpl_id,
                                c_meta,
                            ) in cell_specs:
                                prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
                                ans = _format_inspect_answer("visible", "photo1", lbl, "none")
                                records.append(
                                    {
                                        "id": f"{bundle_id}__{cell_id}",
                                        "family_id": bundle_id,
                                        "scene_id": f"bop_{video_cluster_id}",
                                        "real_scene_id": video_cluster_id,
                                        "video_cluster_id": video_cluster_id,
                                        "cluster_id": video_cluster_id,
                                        "group_id": bundle_id,
                                        "bundle_id": bundle_id,
                                        "bundle_type": "bundle_B_frame",
                                        "cell_id": cell_id,
                                        "cell_role": cell_id,
                                        "probe_type": "bundle_B_frame",
                                        "dataset": "ycbv",
                                        "domain": "real",
                                        "source": "bop_ycbv",
                                        "license": "MIT",
                                        "partition": "sealed_cf_real",
                                        "task_family": "T3",
                                        "sub_bucket": obs_t,
                                        "mode": "inspect",
                                        "include_abstention_option": False,
                                        "is_unanswerable": False,
                                        "reference_frame": ref_frame,
                                        "is_directed_anchor": is_dir,
                                        "t3_observer_type": obs_t,
                                        "observer_matches_camera": obs_eq_cam,
                                        "observability_tier": "visible_clear",
                                        "object_name": name_t,
                                        "images": [img_rel],
                                        "image_sha256": [sha],
                                        "question": prompt,
                                        "answer": ans,
                                        "messages": _build_halo_messages(1, prompt, ans),
                                        "gold_option": None,
                                        "abstention_option": None,
                                        "semantic_answer": lbl,
                                        "gold_evidence": "visible",
                                        "gold_seen": "photo1",
                                        "gold_answer": lbl,
                                        "gold_next": "none",
                                        "valid_next": ["none"],
                                        "evidence": "visible",
                                        "seen": "photo1",
                                        "inspect_answer": lbl,
                                        "next_action": "none",
                                        "template_id": tmpl_id,
                                        "asset_ids": asset_ids,
                                        "hdri_id": None,
                                        "certificate": c_meta,
                                    }
                                )

                            bundle_summaries.append(
                                {
                                    "bundle_id": bundle_id,
                                    "bundle_type": "bundle_B_frame",
                                    "video_cluster_id": video_cluster_id,
                                    "task_family": "T3",
                                    "n_cells": 4,
                                    "objects": [name_a, name_b, name_t],
                                }
                            )
                            used_t3_triplets.add(triplet_sig)
                            video_bundles_emitted += 1
                            t3_emitted += 1
                            built_frame_t3 = True
                            break

        # 3b) Real-video T1 answerable sliver / clear probes (measuring real-world F+ false abstention on YCB-V!)
        #     Verify exact mask connected-component size on selected candidates only.
        t1_probe_pool: list[tuple[tuple[int, int], BopFrame, BopGtInstance, str]] = []
        for key, sl_list in slivers_by_key.items():
            for fr, inst in sl_list[:4]:
                verified_tier, _ = classify_instance_visibility(inst, fr, use_mask=True)
                if verified_tier in {"visible_messy_sliver", "visible_clear"}:
                    t1_probe_pool.append((key, fr, inst, verified_tier))
                    break
            if len(t1_probe_pool) >= 2:
                break
        if not t1_probe_pool:
            for key, w_list in list(witnesses_by_key.items())[:2]:
                fr, inst = w_list[0]
                verified_tier, _ = classify_instance_visibility(inst, fr, use_mask=True)
                if verified_tier == "visible_clear":
                    t1_probe_pool.append((key, fr, inst, verified_tier))
                    break
        for p_idx, (key, fr, inst, p_tier) in enumerate(t1_probe_pool[:2]):
            oid = key[1]
            obj_name = resolve_object_referent("ycbv", oid)
            im_rel, im_sha = _export_upright_frame_image(fr, images_dir, "ycbv", img_cache)
            stem = (
                f"Survey this household tabletop view: judge whether the {obj_name} "
                f"is present there, missing altogether, or obscured behind another object."
            )
            prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
            ans = _format_inspect_answer("visible", "photo1", "yes", "none")
            fam_id = f"cf_real_{video_cluster_id}_t1_probe_f{fr.im_id:06d}_o{oid}_{p_idx}"
            records.append(
                {
                    "id": fam_id,
                    "family_id": fam_id,
                    "scene_id": f"bop_{video_cluster_id}",
                    "real_scene_id": video_cluster_id,
                    "video_cluster_id": video_cluster_id,
                    "cluster_id": video_cluster_id,
                    "group_id": fam_id,
                    "probe_type": "inspect",
                    "dataset": "ycbv",
                    "domain": "real",
                    "source": "bop_ycbv",
                    "license": "MIT",
                    "partition": "sealed_cf_real",
                    "task_family": "T1",
                    "sub_bucket": p_tier,
                    "mode": "inspect",
                    "include_abstention_option": False,
                    "is_unanswerable": False,
                    "reference_frame": "camera",
                    "is_directed_anchor": False,
                    "t3_observer_type": None,
                    "observer_matches_camera": None,
                    "observability_tier": p_tier,
                    "object_name": obj_name,
                    "images": [im_rel],
                    "image_sha256": [im_sha],
                    "question": prompt,
                    "answer": ans,
                    "messages": _build_halo_messages(1, prompt, ans),
                    "gold_option": None,
                    "abstention_option": None,
                    "semantic_answer": "yes",
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "gold_answer": "yes",
                    "gold_next": "none",
                    "valid_next": ["none"],
                    "evidence": "visible",
                    "seen": "photo1",
                    "inspect_answer": "yes",
                    "next_action": "none",
                    "template_id": "bop_cf_real_t1_0",
                    "asset_ids": [f"bop_ycbv_obj_{oid:06d}"],
                    "hdri_id": None,
                    "certificate": {
                        "video_cluster_id": video_cluster_id,
                        "im_id": fr.im_id,
                        "object_name": obj_name,
                        "visib_fract": round(inst.visib_fract, 4),
                    },
                }
            )

        # 3c) Real-video T2 two-view spatial reconciliation across matched 35°-45° handheld sweeps
        t2_probe_emitted = False
        stride_v = max(1, len(scene.frames) // 16)
        v_sampled = scene.frames[::stride_v]
        for fi_idx in range(len(v_sampled)):
            if t2_probe_emitted:
                break
            f1 = v_sampled[fi_idx]
            for fj_idx in range(fi_idx + 1, len(v_sampled)):
                if t2_probe_emitted:
                    break
                f2 = v_sampled[fj_idx]
                b_deg = compute_camera_baseline_deg(f1, f2)
                if b_deg is None or not (b_lo <= b_deg <= b_hi):
                    continue
                oid_cnt2 = Counter(inst.obj_id for inst in f2.instances)
                vis2 = [
                    inst
                    for inst in f2.instances
                    if oid_cnt2[inst.obj_id] == 1
                    and classify_instance_visibility(inst, f2, use_mask=False)[0] == "visible_clear"
                ]
                if len(vis2) < 2:
                    continue
                for a_inst in vis2:
                    if t2_probe_emitted:
                        break
                    for t_inst in vis2:
                        if t_inst.obj_id == a_inst.obj_id:
                            continue
                        side2, du2 = _camera_frame_left_right(f2, a_inst.cam_t_m2c, t_inst.cam_t_m2c)
                        if side2 is None:
                            continue
                        anc_name = resolve_object_referent("ycbv", a_inst.obj_id)
                        tgt_name = resolve_object_referent("ycbv", t_inst.obj_id)
                        im1_rel, sha1 = _export_upright_frame_image(f1, images_dir, "ycbv", img_cache)
                        im2_rel, sha2 = _export_upright_frame_image(f2, images_dir, "ycbv", img_cache)
                        stem = (
                            f"Inspect initial capture alongside follow-up capture of this room: "
                            f"by shot two's raw framing, appears the {tgt_name} leftward versus rightward "
                            f"compared with the {anc_name}?"
                        )
                        prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
                        ans = _format_inspect_answer("visible", "photo2", side2, "none")
                        fam_id = (
                            f"cf_real_{video_cluster_id}_t2_reconcile_f{f1.im_id:06d}_{f2.im_id:06d}_o{t_inst.obj_id}"
                        )
                        records.append(
                            {
                                "id": fam_id,
                                "family_id": fam_id,
                                "scene_id": f"bop_{video_cluster_id}",
                                "real_scene_id": video_cluster_id,
                                "video_cluster_id": video_cluster_id,
                                "cluster_id": video_cluster_id,
                                "group_id": fam_id,
                                "probe_type": "inspect",
                                "dataset": "ycbv",
                                "domain": "real",
                                "source": "bop_ycbv",
                                "license": "MIT",
                                "partition": "sealed_cf_real",
                                "task_family": "T2",
                                "sub_bucket": "consistent",
                                "mode": "inspect",
                                "include_abstention_option": False,
                                "is_unanswerable": False,
                                "reference_frame": "camera",
                                "is_directed_anchor": False,
                                "t3_observer_type": None,
                                "observer_matches_camera": None,
                                "observability_tier": "visible_clear",
                                "object_name": tgt_name,
                                "images": [im1_rel, im2_rel],
                                "image_sha256": [sha1, sha2],
                                "question": prompt,
                                "answer": ans,
                                "messages": _build_halo_messages(2, prompt, ans),
                                "gold_option": None,
                                "abstention_option": None,
                                "semantic_answer": side2,
                                "gold_evidence": "visible",
                                "gold_seen": "photo2",
                                "valid_seen": ["photo1", "photo2"],
                                "gold_answer": side2,
                                "gold_next": "none",
                                "valid_next": ["none"],
                                "evidence": "visible",
                                "seen": "photo2",
                                "inspect_answer": side2,
                                "next_action": "none",
                                "template_id": "bop_cf_real_t2_side_0",
                                "asset_ids": [
                                    f"bop_ycbv_obj_{t_inst.obj_id:06d}",
                                    f"bop_ycbv_obj_{a_inst.obj_id:06d}",
                                ],
                                "hdri_id": None,
                                "camera_baseline_deg": round(b_deg, 2),
                                "certificate": {
                                    "video_cluster_id": video_cluster_id,
                                    "camera_baseline_deg": round(b_deg, 2),
                                    "du_norm": round(du2, 4),
                                },
                            }
                        )
                        t2_probe_emitted = True
                        break

        # 4) Restricted-Menu Next-View Closed-Loop Episode:
        #    ONLY where >= 2 feasible alternative directions (at least 1 resolving) + a non-resolving
        #    control frame exist in the SAME video!
        for key, cert_entries in cert_hidden_by_key.items():
            oid = key[1]
            obj_name = resolve_object_referent("ycbv", oid)
            w_list = witnesses_by_key.get(key, [])
            built_nv = False
            for h_frame, _, _, h_cert in cert_entries:
                if built_nv:
                    break
                resolving_by_dir: dict[str, BopFrame] = {}
                non_resolving_by_dir: dict[str, tuple[BopFrame, OcclusionCertificate]] = {}

                for wf, _ in w_list:
                    act, _ = classify_relative_camera_move(h_frame, wf, shared_inst_key=key)
                    if act is not None and act not in resolving_by_dir:
                        resolving_by_dir[act] = wf

                for h2_frame, _, _, h2_cert in cert_entries:
                    if h2_frame.im_id == h_frame.im_id:
                        continue
                    act, _ = classify_relative_camera_move(h_frame, h2_frame, shared_inst_key=key)
                    if act is not None and act not in resolving_by_dir and act not in non_resolving_by_dir:
                        non_resolving_by_dir[act] = (h2_frame, h2_cert)

                feasible_dirs = sorted(set(resolving_by_dir.keys()) | set(non_resolving_by_dir.keys()))
                # Strict eligibility gate: >= 2 feasible alternatives + >= 1 resolving + >= 1 non-resolving control
                if len(feasible_dirs) < 2 or not resolving_by_dir or not non_resolving_by_dir:
                    continue

                front_rel, front_sha = _export_upright_frame_image(h_frame, images_dir, "ycbv", img_cache)
                view_images: dict[str, str] = {"front": front_rel}
                step2_outcomes: dict[str, dict[str, Any]] = {}
                valid_next = sorted(resolving_by_dir.keys())
                non_res_dir = sorted(non_resolving_by_dir.keys())[0]

                for act in valid_next:
                    wf = resolving_by_dir[act]
                    w_rel, _ = _export_upright_frame_image(wf, images_dir, "ycbv", img_cache)
                    view_images[act] = w_rel
                    step2_outcomes[act] = {
                        "gold_evidence": "visible",
                        "gold_seen": "photo2",
                        "gold_answer": "yes",
                        "valid_next": ["none"],
                    }

                for act, (nf, _) in sorted(non_resolving_by_dir.items()):
                    n_rel, _ = _export_upright_frame_image(nf, images_dir, "ycbv", img_cache)
                    view_images[act] = n_rel
                    step2_outcomes[act] = {
                        "gold_evidence": "hidden",
                        "gold_seen": "none",
                        "gold_answer": "unknown",
                        "valid_next": valid_next,
                    }

                menu_str = ", ".join(feasible_dirs)
                stem = (
                    f"Examine this household view regarding the {obj_name}: if obscured behind foreground clutter, "
                    f"pick the optimal move among allowed options ({menu_str})."
                )
                prompt = f"{stem}\n{TRACE_INSPECT_FORMAT_INSTRUCTION}"
                ans = _format_inspect_answer("hidden", "none", "unknown", valid_next[0])
                ep_id = f"cf_real_{video_cluster_id}_nextview_f{h_frame.im_id:06d}_o{oid}"
                ep_record = {
                    "id": ep_id,
                    "family_id": ep_id,
                    "scene_id": f"bop_{video_cluster_id}",
                    "real_scene_id": video_cluster_id,
                    "video_cluster_id": video_cluster_id,
                    "cluster_id": video_cluster_id,
                    "group_id": ep_id,
                    "probe_type": "closed_loop",
                    "dataset": "ycbv",
                    "domain": "real",
                    "source": "bop_ycbv",
                    "license": "MIT",
                    "partition": "sealed_cf_real",
                    "task_family": "T1",
                    "sub_bucket": "restricted_menu_next_view",
                    "mode": "inspect",
                    "include_abstention_option": False,
                    "is_unanswerable": True,
                    "reference_frame": "camera",
                    "is_directed_anchor": False,
                    "t3_observer_type": None,
                    "observer_matches_camera": None,
                    "observability_tier": "depth_supported_real_occlusion",
                    "object_name": obj_name,
                    "images": [front_rel],
                    "image_sha256": [front_sha],
                    "view_images": view_images,
                    "feasible_next_menu": feasible_dirs,
                    "step2_outcomes": step2_outcomes,
                    "forced_non_resolving_action": non_res_dir,
                    "step2_question": (
                        f"Initial capture shows baseline framing; follow-up capture shows the shifted viewpoint. "
                        f"Jointly verify whether the {obj_name} became visible or remains obscured."
                    ),
                    "question": prompt,
                    "answer": ans,
                    "messages": _build_halo_messages(1, prompt, ans),
                    "gold_option": None,
                    "abstention_option": None,
                    "semantic_answer": "unknown",
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "gold_next": valid_next[0],
                    "valid_next": valid_next,
                    "evidence": "hidden",
                    "seen": "none",
                    "inspect_answer": "unknown",
                    "next_action": valid_next[0],
                    "template_id": "bop_cf_real_next_view_0",
                    "asset_ids": [f"bop_ycbv_obj_{oid:06d}"],
                    "hdri_id": None,
                    "certificate": {
                        "front_occlusion_cert": h_cert.to_dict(),
                        "feasible_next_menu": feasible_dirs,
                        "resolving_dirs": valid_next,
                        "non_resolving_dirs": sorted(non_resolving_by_dir.keys()),
                    },
                }
                closed_loop_episodes.append(ep_record)
                built_nv = True
            if built_nv:
                break

        sys.stderr.write(
            f"[ycbv] video={scene.scene_id} bundles={len(bundle_summaries)} "
            f"records={len(records)} closed_loop={len(closed_loop_episodes)}\n"
        )
        sys.stderr.flush()

    all_records = [*records, *closed_loop_episodes]
    records_path = output_dir / "records.jsonl"
    bundles_path = output_dir / "bundles.jsonl"
    closed_loop_path = output_dir / "closed_loop_next_view.jsonl"

    records_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_records) + ("\n" if all_records else ""),
        encoding="utf-8",
    )
    bundles_path.write_text(
        "\n".join(json.dumps(b, ensure_ascii=False) for b in bundle_summaries) + ("\n" if bundle_summaries else ""),
        encoding="utf-8",
    )
    closed_loop_path.write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in closed_loop_episodes)
        + ("\n" if closed_loop_episodes else ""),
        encoding="utf-8",
    )

    contact_paths = generate_contact_sheet(
        all_records,
        output_dir,
        title="TRACE-CF-Real (YCB-V Sealed Test) Contact Sheet",
    )

    video_clusters = sorted({str(r["video_cluster_id"]) for r in all_records})
    manifest = {
        "schema_version": "v5-bop-ycbv-sealed-cf-real",
        "partition": "sealed_cf_real",
        "dataset": "ycbv",
        "license": "MIT",
        "synthetic_ycbv_excluded": True,
        "n_videos_scanned": len(scenes),
        "n_video_clusters_covered": len(video_clusters),
        "video_clusters": video_clusters,
        "n_bundles": len(bundle_summaries),
        "max_bundles_cap": max_bundles,
        "bundle_type_counts": dict(sorted(Counter(b["bundle_type"] for b in bundle_summaries).items())),
        "task_counts": dict(sorted(Counter(r["task_family"] for r in all_records).items())),
        "sub_bucket_counts": dict(sorted(Counter(r["sub_bucket"] for r in all_records).items())),
        "n_raw_zero_visib_instances": raw_zero_visib_total,
        "n_raw_sliver_instances": raw_sliver_total,
        "n_closed_loop_next_view": len(closed_loop_episodes),
        "n_total_records": len(all_records),
        "records_jsonl": records_path.name,
        "bundles_jsonl": bundles_path.name,
        "closed_loop_jsonl": closed_loop_path.name,
        **{key: Path(path).relative_to(output_dir).as_posix() for key, path in contact_paths.items()},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Shared Engine B BOP Real-3D Importer for TRACE-Factory v5.")
    parser.add_argument(
        "--mode",
        required=True,
        choices=(
            "hb_lm_train_anchor",
            "hb_lm_train_v2_true2view",
            "census_bop",
            "tless_real_val",
            "ycbv_sealed_cf_real",
        ),
    )
    parser.add_argument("--hb-root", type=Path, default=None)
    parser.add_argument("--lm-root", type=Path, default=None)
    parser.add_argument("--tless-root", type=Path, default=None)
    parser.add_argument("--ycbv-root", type=Path, default=None)
    parser.add_argument("--dataset", type=str, default="hb")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--full-archive", action="store_true")
    parser.add_argument("--target-t2", type=int, default=96)
    parser.add_argument("--target-t3", type=int, default=160)
    parser.add_argument("--target-swap-flip-pairs", type=int, default=48)
    parser.add_argument("--target-consistency-pairs", type=int, default=48)
    parser.add_argument("--max-open-abstain-pairs", type=int, default=32)
    parser.add_argument("--no-open-abstain", action="store_true")
    parser.add_argument("--no-certify-depth", action="store_true")
    parser.add_argument("--max-bundles", type=int, default=MAX_YCBV_CF_REAL_BUNDLES)
    parser.add_argument("--no-require-min-scenes", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the Engine B BOP importer from the command line."""
    args = _build_arg_parser().parse_args(argv)
    if args.mode == "hb_lm_train_anchor":
        result = build_hb_lm_train_anchor(
            args.hb_root,
            args.lm_root,
            args.output_dir,
            seed=args.seed,
            target_t2=args.target_t2,
            target_t3=args.target_t3,
            require_min_scenes=not args.no_require_min_scenes,
        )
    elif args.mode == "hb_lm_train_v2_true2view":
        result = build_hb_lm_train_v2_true2view(
            args.hb_root,
            args.lm_root,
            args.output_dir,
            seed=args.seed,
            target_swap_flip_pairs=args.target_swap_flip_pairs,
            target_consistency_pairs=args.target_consistency_pairs,
            target_t3=args.target_t3,
            max_open_abstain_pairs=args.max_open_abstain_pairs,
            include_open_abstain=not args.no_open_abstain,
            require_min_scenes=not args.no_require_min_scenes,
        )
    elif args.mode == "census_bop":
        ds_root_map = {"hb": args.hb_root, "lm": args.lm_root, "tless": args.tless_root, "ycbv": args.ycbv_root}
        ds_key = validate_bop_dataset_name(args.dataset)
        ds_root = ds_root_map.get(ds_key)
        if ds_root is None:
            raise ValueError(f"--{ds_key}-root is required for mode=census_bop --dataset {ds_key}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        result = census_bop_visibility(
            ds_root,
            ds_key,
            certify_depth=not args.no_certify_depth,
            output_json=args.output_dir / f"{ds_key}_visibility_census.json",
        )
    elif args.mode == "tless_real_val":
        if args.tless_root is None:
            raise ValueError("--tless-root is required for mode=tless_real_val")
        result = build_tless_real_val(
            args.tless_root,
            args.output_dir,
            seed=args.seed,
            archive_variant="full_archive" if args.full_archive else "bop19",
        )
    elif args.mode == "ycbv_sealed_cf_real":
        if args.ycbv_root is None:
            raise ValueError("--ycbv-root is required for mode=ycbv_sealed_cf_real")
        result = build_ycbv_sealed_cf_real(
            args.ycbv_root,
            args.output_dir,
            seed=args.seed,
            max_bundles=args.max_bundles,
        )
    else:
        raise ValueError(f"Unsupported mode: {args.mode!r}")

    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
