#!/usr/bin/env python3
"""Headless Blender 4.2 Cycles CUDA photoreal scene builder, pass extractor, and CPU proxy for TRACE-Factory v5.

Key TRACE-Factory v5 guarantees enforced in this module:
  - Cycles compute device is strictly `CUDA` (OptiX is explicitly rejected; fails closed if no CUDA GPU found).
  - Blender 4.2 factory-safe `TABULATED_SOBOL` sampling pattern, locked Sobol seed (`use_animated_seed=False`),
    `use_adaptive_sampling=False`, fixed `SPP=64` + OIDN for beauty passes, paired with fast 1-SPP `BOX`-filter
    (`filter_width=0.01`, `max_bounces=0`, no OIDN) passes for crisp anti-aliasing-free `IndexOB` + `Depth`.
  - Photoreal Engine A (P0-5): loads partition-scoped CC0/CC-BY-4.0 glTF/GLB PBR hero & clutter meshes and
    Poly Haven CC0 2K HDRI photographic backplates (`ShaderNodeTexEnvironment` + `AgX`) from
    `asset_manifest_v5.json` when present on disk (with smooth-shaded procedural PBR fallback for offline CPU tests).
  - Zero Text-Only `absent` Shortcut & Zero Clutter Noun Collision (P0-2): freezes the exact same descriptive
    target referent across `visible`/`hidden`/`absent` interventions and guarantees no clutter shares the
    `category_noun` of `{target}`, `{subject}`, or `{anchor}`.
  - Target-Free `next_view` Anti-Oracle & Stratified Quotas (P0-3): image-identifiable fixed tabletop search
    region (decoupled from `sub_bucket`), fixed category-level size prior, non-oracle RNG placement inside `H`
    (no middle-cell snap), and stratified `left` 30% / `right` 30% / `above` 25% / `behind` 15% quotas including
    5-sided open-top / open-back enclosures (never sealed 6-sided boxes for Bundle A).
  - T2 Matched Baseline & Photo-2 Action Origin (P0-4): matches `35°-45°` baseline across `reveals` vs
    `still_hidden`, recomputes `still_hidden` `Next` strictly from Photo 2 using joint evidence `H(cam1) ∩ H(cam2)`,
    and supports order-swap `(view1_visible, view2_hidden) -> photo1` + Photo-1-decisive controls.
  - Directed-Anchor T3 (P0-8): 30% directed-anchor (`standing at {subject} facing {anchor}`) / 70% intrinsic-front.
  - Post-560-Resize Largest 4-Connected Component + Sliver Contrast >= 0.14 + Single-Encode Lossless PNG
    Certification (`PNG compress_level=6`, `PHONE_ISP_AUG_PROB = 0.0` on all Pilot scenes, dual-stage Layer O on
    both `pre_encode` and `decoded` RGB) and complete Bundles A–D export with verified provenance.
  - Zero cross-partition `asset_id`, `hdri_id`, `template_id`, `family_id`, `scene_id` overlap (`verify_splits.py`).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

try:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree
except ImportError:
    bmesh = None  # type: ignore[assignment]
    bpy = None  # type: ignore[assignment]
    Matrix = None  # type: ignore[assignment]
    Vector = None  # type: ignore[assignment]
    BVHTree = None  # type: ignore[assignment]

from gemma_trace.factory.asset_catalog_v5 import (
    HDRIAsset,
    PBRMeshAsset,
    PBRSurfaceTexture,
    V5AssetManifest,
)
from gemma_trace.factory.gvol_certifier import (
    MAX_SCENE_TRIS,
    CertResult,
    _canonical_referent_keys,
    _referent_keys_overlap,
    certify_camera_left_right,
    certify_counterfactual_occlusion,
    certify_directed_anchor_left_right,
    certify_subject_left_right,
    certify_two_view_reconciliation,
    certify_visibility_tier,
    is_answerable_tier,
    validate_asset_licenses,
    validate_no_clutter_category_collision,
    validate_no_duplicate_clutter,
    validate_scene_referent_uniqueness,
    validate_scene_tri_budget,
)
from gemma_trace.factory.next_view import (
    build_target_deleted_scaffold,
    camera_basis,
    camera_pitch_deg,
    canonical_pose,
    compute_hidden_grid,
    feasible,
    next_view_label,
    open_enclosure_wall_boxes,
    sealed_enclosure_wall_boxes,
    vis_frac,
)
from gemma_trace.factory.phrasing import QASlotSpec, build_sample_from_slots
from gemma_trace.factory.schema import (
    AABB3D,
    ACTIVE_ENVIRONMENT_MIX,
    BUNDLE_C_SLIVER_MAX_RATIO,
    BUNDLE_C_SLIVER_MIN_RATIO,
    CERTIFIED_IMAGE_EXT,
    CERTIFIED_IMAGE_FORMAT,
    FIXED_CATEGORY_SIZE_PRIOR_M,
    JPEG_EXPORT_QUALITY,
    JPEG_EXPORT_SUBSAMPLING,
    MIN_POST_RESIZE_SIDE_PX,
    PNG_COMPRESS_LEVEL,
    ROOM_ARCH_PASS_INDEX,
    SLIVER_MIN_RMS_CONTRAST,
    T1_SUB_BUCKET_MIX,
    T1_T2_SIDE_QUESTION_SHARE,
    T2_SUB_BUCKET_MIX,
    T3_DIRECTED_ANCHOR_SHARE,
    T3_FRAME_MIX,
    T3_SUB_BUCKET_MIX,
    AssetRecord,
    BundleType,
    CameraSpec,
    EnvironmentKind,
    FactorySampleRecord,
    GVOLCertificate,
    InspectAnswer,
    InterventionKind,
    NextViewAction,
    ObjectPose3D,
    ObjectVisibilityStats,
    ObservabilityTier,
    OutputMode,
    PartitionName,
    QuerySpec,
    ReferenceFrame,
    SceneScaffold,
    SupportSurface,
    TaskFamily,
)

CYCLES_COMPUTE_DEVICE_TYPE = "CUDA"
WORKER_JSON_PREFIX = "TRACE_WORKER_JSON:"
DEFAULT_SAMPLING_PATTERN = "TABULATED_SOBOL"
DEFAULT_SPP = 64
DEFAULT_WIDTH_PX = 1344
DEFAULT_HEIGHT_PX = 960
TARGET_560_WIDTH_PX = 1344
TARGET_560_HEIGHT_PX = 960
BUNDLE_C_CORE_RADIUS_FRACTION = 0.40
BUNDLE_C_MIN_VISIBLE_CORE_SHARE = 0.10
# The head of this Poly Haven mesh lies at imported local -X. Its nominal +Y forward is not the head axis.
CARVED_ELEPHANT_GLTF_SHA256 = "641d854a254966933140c0e9ae36f655a752a1079a9f51c21091278a92a09b35"
ALARM_CLOCK_GLTF_SHA256 = "d721cd6a93da98ffe1097fe6089b58ff8a83373b6f8c4f16e3dfdd9080d350e6"
BUNDLE_C_MIN_HEAD_PROFILE_COVERAGE = 0.65
BUNDLE_C_MIN_HEAD_LUMA_SPAN_U8 = 8.0
BUNDLE_C_MIN_VISIBLE_LUMA_U8 = 36.0
BUNDLE_C_SCREEN_MIN_RATIO = 0.25
# p4e (#477 / Gate-2 #483): Single-frame sliver & reveal recognizability floors (1344x960 canonical resolution).
# SLIVER_MIN_RMS_CONTRAST (0.14), BUNDLE_C_SLIVER_{MIN,MAX}_RATIO (0.18..0.40), & Layer-O remain strictly unchanged!
# Note: 2,800 / 9,500 = 0.295 lies strictly inside [0.25, 0.40] (no empty interval!), still ~2-3.3x larger than QA100 fails.
BUNDLE_C_MIN_VISIBLE_PIXELS = 2_800
BUNDLE_C_MIN_SOLO_PIXELS = 9_500
BUNDLE_C_MIN_CC_SIDE_PX = 40.0
BUNDLE_C_MIN_MEDIAN_ROW_WIDTH_PX = 30.0
BUNDLE_C_COMPACT_MAX_HEIGHT_M = 0.268
BUNDLE_C_COMPACT_MAX_XY_M = 0.265
CLEAR_VISIBLE_MIN_UNOCCLUDED_RATIO = 0.75
MESSY_VISIBLE_MIN_VISIBLE_PIXELS = 2_200
MESSY_VISIBLE_MIN_CC_SIDE_PX = 34.0
T1_HIDDEN_MIN_SOLO_PIXELS = 2_800
T2_HIDDEN_MIN_SOLO_PIXELS = 3_500
REVEAL_MIN_VISIBLE_PIXELS = 2_000
REVEAL_MIN_CC_SIDE_PX = 34.0
FLATTENED_TARGET_MIN_SOLO_PIXELS = 4_500
REVEAL_MIN_VISIBLE_LUMA_U8 = 38.0
T2_REVEAL_MIN_UNOCCLUDED_RATIO = 0.40
INDOOR_OFF_THEME_ASSET_KEYWORDS: tuple[str, ...] = ("bunsen", "burner", "cigarette", "kentucky")
# p4e (#477): Train-only PBR surface exclusions (leaves >= 3 woods & >= 4 walls, 0 val/sealed_test changes).
TRAIN_EXCLUDED_SURFACE_SLUGS: dict[str, frozenset[str]] = {
    "desk_wood": frozenset({"wood_planks", "wood_table_001"}),
    "wall_plaster": frozenset({"beige_wall_002"}),
}
# p4e (#477): Train-only defect & sealed-retail-box exclusions (zero downloads, zero val/sealed_test changes).
TRAIN_EXCLUDED_HERO_ASSET_IDS: frozenset[str] = frozenset(
    {
        "hero_31_Room_Essentials_Fabric_Cube_Lavender",  # black triangular polygon hole + ragged grommet (1/7 dual-pass)
        "hero_21_Wilton_Easy_Layers_Cake_Pan_Set",  # closed cardboard retail box labeled 'baking pan' (4/16 contra)
        "hero_19_Magnifying_Glassassrt",  # flat 1.7 cm micro-object occluded/foreshortened (2/16 contra)
        "hero_34_Asus_80211ac_DualBand_Gigabit_Wireless_Router_RTAC68R",  # sealed retail cardboard router box
        "hero_39_Netgear_Nighthawk_X6_AC3200_TriBand_Gigabit_Wireless_Router",  # sealed retail cardboard router box
        "hero_36_TEA_SET",  # multi-piece miniature dollhouse tea set labeled 'tabletop teapot' (2/2 QA24 contra; p4f #494)
        "hero_33_Victor_Reversible_Bookend",  # radial smooth-shading pinches on knobs (only QA24 both-fail; p4f #494)
    }
)
# Gate-2 CRIT-1 (#483): Exclude thin laid-flat watches & Seagate drives from the `target` role across ALL train
# sub-buckets (including T1 absent!) so they cannot induce a `"pocket watch / hard drive -> absent"` text shortcut,
# while still spawning flat as realistic co-visible landmarks/distractors.
TRAIN_EXCLUDED_TARGET_HERO_IDS: frozenset[str] = frozenset(
    {
        "hero_00_vintage_pocket_watch",
        "hero_08_pocket_watch",
        "hero_25_Seagate_1TB_Backup_Plus_portable_drive_Blue",
        "hero_26_Seagate_1TB_Backup_Plus_portable_drive_Silver",
        "hero_27_Seagate_1TB_Backup_Plus_portable_drive_for_Mac",
    }
)
TRAIN_EXCLUDED_CLUTTER_ASSET_IDS: frozenset[str] = frozenset(
    {
        "clutter_02_Spritz_Easter_Basket_Plastic_Teal",  # jagged scalloped photogrammetry rim + handle UV bleed
    }
)
# Skinny/tiny/flattened train heroes excluded from bundle_C_sliver target role so slivers show unmistakable shapes.
BUNDLE_C_EXCLUDED_TRAIN_HERO_IDS: frozenset[str] = frozenset(
    {
        "hero_00_vintage_pocket_watch",
        "hero_08_pocket_watch",
        "hero_10_Android_Figure_Panda",
        "hero_12_Cole_Hardware_School_Bell_Solid_Brass_38",
        "hero_14_HeavyDuty_Flashlight",
        "hero_25_Seagate_1TB_Backup_Plus_portable_drive_Blue",
        "hero_26_Seagate_1TB_Backup_Plus_portable_drive_Silver",
        "hero_27_Seagate_1TB_Backup_Plus_portable_drive_for_Mac",
        "hero_41_Android_Figure_Chrome",
    }
)
# Canonical upright razor-edge GSO/Poly Haven meshes laid flat (thinnest local axis rotated onto world +Z; p4e #477).
LAY_FLAT_ASSET_IDS: frozenset[str] = frozenset(
    {
        "hero_00_vintage_pocket_watch",
        "hero_08_pocket_watch",
        "hero_25_Seagate_1TB_Backup_Plus_portable_drive_Blue",
        "hero_26_Seagate_1TB_Backup_Plus_portable_drive_Silver",
        "hero_27_Seagate_1TB_Backup_Plus_portable_drive_for_Mac",
        "clutter_05_Eat_to_Live_The_Amazing_NutrientRich_Program_for_Fast_and_Sustained_Weight_Loss_Revised_Edition_Book",
    }
)
TEX_GEN_VERSION = "p4v6"

# Varied split-safe interior matte wall paint tints (scene-linear RGB calibrated for 120-138/255 mean luma at -0.70 EV)
# paired with lighter warm-white baseboard/chair-rail trim, keyed strictly by (partition, seed, family_id) (#345).
_INDOOR_WALL_PAINT_PALETTE: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("warm_cream", (0.54, 0.51, 0.46), (0.62, 0.60, 0.56)),
    ("soft_greige", (0.48, 0.46, 0.43), (0.58, 0.56, 0.53)),
    ("muted_sage", (0.45, 0.49, 0.44), (0.57, 0.58, 0.54)),
    ("pale_linen", (0.52, 0.50, 0.47), (0.61, 0.59, 0.56)),
    ("misty_slate", (0.44, 0.47, 0.50), (0.57, 0.58, 0.60)),
)
# Subtle floor albedo tint multipliers layered over split-disjoint 2K Poly Haven floor PBR maps (#345).
_INDOOR_FLOOR_TINT_PALETTE: tuple[tuple[float, float, float], ...] = (
    (1.00, 1.00, 1.00),
    (1.06, 1.01, 0.94),
    (0.92, 0.93, 0.95),
    (0.96, 0.92, 0.86),
)


def select_indoor_room_palette(
    partition: str, seed: int, family_id: str, environment: str = "indoor"
) -> tuple[str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Deterministically select (paint_name, wall_rgb, trim_rgb, floor_tint_mul), independent of target & sub_bucket."""
    h_int = int(
        hashlib.sha256(f"{partition}:{seed}:{family_id}:{environment}:room_palette".encode()).hexdigest()[:8], 16
    )
    p_name, w_rgb, t_rgb = _INDOOR_WALL_PAINT_PALETTE[h_int % len(_INDOOR_WALL_PAINT_PALETTE)]
    f_mul = _INDOOR_FLOOR_TINT_PALETTE[(h_int >> 4) % len(_INDOOR_FLOOR_TINT_PALETTE)]
    return p_name, w_rgb, t_rgb, f_mul


def compute_signed_t2_orbit_deg(
    cam1: CameraSpec,
    cam2: CameraSpec,
    center: tuple[float, float, float],
) -> float:
    """Return signed horizontal orbit angle in degrees (-180, +180] from `cam1` to `cam2` about `center` (#344/#345)."""
    a1 = math.atan2(cam1.position_world[1] - center[1], cam1.position_world[0] - center[0])
    a2 = math.atan2(cam2.position_world[1] - center[1], cam2.position_world[0] - center[0])
    return round(math.degrees(math.atan2(math.sin(a2 - a1), math.cos(a2 - a1))), 3)


def _shared_prop_texture_cache_dir() -> Path:
    """Return a version-keyed shared procedural PNG cache directory safe for reused VMs."""
    return Path(tempfile.gettempdir()) / f"trace_prop_tex_cache_{TEX_GEN_VERSION}"


def _atomic_save_pil_png(image: Any, out_path: Path) -> Path:
    """Atomically write a PIL image as PNG via unique same-directory temp file + `os.replace`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        image.save(tmp_path, format="PNG")
        os.replace(tmp_path, out_path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    return out_path


# Dec 3 P0 Photorealism Upgrade (#140 + #141): 2-4 unique zero-clone clutter props/desk + smartphone framing/coverage.
INDOOR_DISTRACTOR_MIN = 2
INDOOR_DISTRACTOR_MAX = 4
OUTDOOR_DISTRACTOR_MIN = 2
OUTDOOR_DISTRACTOR_MAX = 4
MIN_CAMERA_DISTANCE_M = 0.85
SMARTPHONE_FOCAL_MIN_MM = 26.0
SMARTPHONE_FOCAL_MAX_MM = 35.0
MAX_BLOCKER_FRAME_FRAC = 0.45
MIN_DESK_FRAME_FRAC = 0.15
MIN_ROOM_FRAME_FRAC = 0.10
DESK_SLAB_THICKNESS_M = 0.035
DESK_APRON_HEIGHT_M = 0.055
DESK_APRON_THICKNESS_M = 0.022
DESK_LEG_WIDTH_M = 0.045
DESK_LEG_INSET_M = 0.060
# Phase-0 Pilot control disables post-OIDN phone ISP augmentation for EVERY scene (zero enclosure cue!).
PHONE_ISP_AUG_PROB = 0.0
OPAQUE_ENCLOSURE_PROB = 0.08
ENCLOSURE_WALL_THICKNESS_M = 0.02
CRATE_PANEL_RGB = (0.120, 0.064, 0.034)
CRATE_PBR_PANEL_RGB = (0.295, 0.214, 0.138)
CRATE_PBR_TRIM_RGB = (0.198, 0.136, 0.080)
CUBBY_LIGHT_DEPTH_M = 0.012
CUBBY_LIGHT_ENERGY_W = 0.18
MAX_GROUNDING_GAP_M = 0.0001  # 0.1 mm max gap, 0.0 mm sink
T2_BASELINE_MIN_DEG = 35.0
T2_BASELINE_MAX_DEG = 45.0
# Empirical decimation integrity locks (#150/#151/#156): weld UV seams before decimate, never crush > ~5.5x,
# measure post-WELD baseline before DECIMATE, and fail closed on > 8 mm bbox/height bloat or >4 torn edges/verts!
MIN_SAFE_DECIMATE_RATIO = 0.18
WELD_MERGE_THRESHOLD_M = 1.0e-4
MAX_DECIMATE_EXTENT_DRIFT_M = 0.008
MAX_DECIMATE_NON_MANIFOLD_INCREASE = 4
MAX_DECIMATE_LOOSE_VERTS_INCREASE = 4

SubjectKind = Literal["cc0_human_asset", "procedural_torso", "oriented_furniture"]
HiddenArchetype = Literal[
    "side_blocker_right",
    "side_blocker_left",
    "wide_low_divider",
    "booth_flanks_open_rear",
    "open_top_enclosure",
    "open_back_enclosure",
]

# Classic 4 archetypes preserved for direct compatibility, plus 5-sided open enclosures for Bundle A / v5 quotas.
HIDDEN_ARCHETYPES: tuple[HiddenArchetype, ...] = (
    "side_blocker_right",
    "side_blocker_left",
    "wide_low_divider",
    "booth_flanks_open_rear",
)

# Prime-length 29-slot stratified task schedule (11 T1 [37.9%], 9 T2 [31.0%], 9 T3 [31.0%]; gcd(29, 20) = 1
# guarantees uniform coverage of STRATIFIED_HIDDEN_SCHEDULE and >= 1.25x of every Table 5.1 stratum at 768 fams @ 75%!)
STRATIFIED_TASK_SCHEDULE: tuple[TaskFamily, ...] = (
    "T1",
    "T2",
    "T3",
    "T1",
    "T2",
    "T3",
    "T1",
    "T2",
    "T3",
    "T1",
    "T2",
    "T3",
    "T1",
    "T2",
    "T3",
    "T1",
    "T1",
    "T2",
    "T3",
    "T1",
    "T2",
    "T3",
    "T1",
    "T2",
    "T3",
    "T1",
    "T2",
    "T3",
    "T1",
)

# Exact 20-slot stratified schedule -> 30% left (6) / 30% right (6) / 25% above (5) / 15% behind (3).
STRATIFIED_HIDDEN_SCHEDULE: tuple[HiddenArchetype, ...] = (
    "side_blocker_right",
    "side_blocker_left",
    "wide_low_divider",
    "side_blocker_right",
    "side_blocker_left",
    "open_top_enclosure",
    "booth_flanks_open_rear",
    "side_blocker_right",
    "side_blocker_left",
    "wide_low_divider",
    "side_blocker_right",
    "side_blocker_left",
    "open_top_enclosure",
    "open_back_enclosure",
    "side_blocker_right",
    "side_blocker_left",
    "wide_low_divider",
    "side_blocker_right",
    "side_blocker_left",
    "booth_flanks_open_rear",
)

_PROCEDURAL_ASSET_CATALOG: dict[str, tuple[str, tuple[float, float, float], int, bool, bool]] = {
    # asset_id -> (category, bbox_extents_m, tri_count, has_intrinsic_front, is_enclosure)
    "support_desk_plane": ("desk", (1.90, 0.96, 0.75), 96, False, False),
    "table_plane": ("table", (1.80, 0.96, 0.75), 140, False, False),
    "cc0_desk_wood": ("desk", (1.90, 0.96, 0.75), 96, False, False),
    "cc0_cafe_table": ("table", (1.80, 0.96, 0.75), 140, False, False),
    "cc0_monitor_27": ("monitor", (0.36, 0.08, 0.38), 420, True, False),
    "cc0_desk_divider": ("desk_divider", (0.56, 0.05, 0.20), 160, False, False),
    "cc0_side_cabinet": ("side_cabinet", (0.44, 0.16, 0.62), 180, False, False),
    "cc0_booth_flank": ("booth_flank", (0.16, 0.56, 0.54), 120, False, False),
    "cc0_opaque_crate": ("opaque_box", (0.34, 0.32, 0.30), 216, False, True),
    "cc0_open_top_crate": ("open_top_box", (0.46, 0.46, 0.17), 180, False, False),
    "cc0_open_back_crate": ("open_back_box", (0.34, 0.32, 0.30), 180, False, False),
    "cc0_planter_stone": ("planter", (0.32, 0.10, 0.38), 320, False, False),
    "cc0_mug_ceramic": ("mug", (0.10, 0.10, 0.11), 540, False, False),
    "cc0_bottle_steel": ("bottle", (0.09, 0.09, 0.20), 520, False, False),
    "cc0_stapler": ("stapler", (0.14, 0.09, 0.09), 260, True, False),
    "cc0_teapot_ceramic": ("teapot", (0.16, 0.14, 0.14), 520, True, False),
    "cc0_camera_film": ("camera", (0.13, 0.10, 0.10), 420, True, False),
    "cc0_alarm_clock": ("clock", (0.12, 0.08, 0.13), 380, True, False),
    "cc0_book_hardcover": ("book", (0.18, 0.24, 0.04), 84, False, False),
    "cc0_notebook": ("notebook", (0.16, 0.22, 0.025), 64, False, False),
    "cc0_keyboard": ("keyboard", (0.36, 0.14, 0.03), 360, False, False),
    "cc0_mouse": ("mouse", (0.07, 0.11, 0.04), 220, False, False),
    "cc0_pen_cup": ("pen_cup", (0.09, 0.09, 0.11), 260, False, False),
    "cc0_cable_bundle": ("cable_bundle", (0.16, 0.12, 0.04), 320, False, False),
    "cc0_desk_lamp": ("desk_lamp", (0.16, 0.16, 0.32), 520, False, False),
    "cc0_folder_stack": ("folder_stack", (0.22, 0.28, 0.04), 96, False, False),
    "cc0_storage_tray": ("tray", (0.24, 0.18, 0.04), 120, False, False),
    "cc0_speaker_small": ("speaker", (0.14, 0.14, 0.20), 210, False, False),
    "cc0_potted_plant": ("plant", (0.16, 0.16, 0.26), 620, False, False),
    "cc0_backpack": ("backpack", (0.28, 0.18, 0.34), 520, True, False),
    "cc0_traffic_cone": ("cone", (0.22, 0.22, 0.34), 240, False, False),
    "cc0_candle_wax": ("candle", (0.08, 0.08, 0.10), 180, False, False),
    "cc0_ceramic_plate": ("plate", (0.20, 0.20, 0.025), 160, False, False),
    "cc0_storage_jar": ("jar", (0.09, 0.09, 0.12), 240, False, False),
    "cc0_torso_articulated": ("person", (0.46, 0.26, 0.85), 1480, True, False),
    "cc0_chair_oriented": ("chair", (0.54, 0.50, 0.90), 840, True, False),
}

# Strictly disjoint clutter base IDs (NO mug, bottle, stapler, teapot, camera, clock, person, chair, lamp, speaker!)
_INDOOR_DISTRACTOR_IDS: tuple[str, ...] = (
    "cc0_book_hardcover",
    "cc0_notebook",
    "cc0_keyboard",
    "cc0_mouse",
    "cc0_pen_cup",
    "cc0_cable_bundle",
    "cc0_folder_stack",
    "cc0_storage_tray",
    "cc0_candle_wax",
    "cc0_ceramic_plate",
    "cc0_storage_jar",
)

_OUTDOOR_DISTRACTOR_IDS: tuple[str, ...] = (
    "cc0_book_hardcover",
    "cc0_notebook",
    "cc0_storage_tray",
    "cc0_candle_wax",
    "cc0_ceramic_plate",
    "cc0_storage_jar",
    "cc0_folder_stack",
    "cc0_pen_cup",
)

# Partition-disjoint offline procedural fallback target catalogs (used ONLY when no V5AssetManifest is supplied;
# CPU-proxy sRGB-equivalent intensities so un-gamma-corrected shaded proxy faces meet REVEAL_MIN_VISIBLE_LUMA_U8).
_PROCEDURAL_TARGETS_BY_PARTITION: dict[PartitionName, tuple[tuple[str, str, tuple[float, float, float]], ...]] = {
    "train": (
        ("cc0_mug_ceramic", "red ceramic mug", (0.88, 0.36, 0.30)),
        ("cc0_bottle_steel", "blue steel water bottle", (0.26, 0.44, 0.86)),
        ("cc0_stapler", "yellow desk stapler", (0.90, 0.74, 0.14)),
    ),
    "val": (
        ("cc0_teapot_ceramic", "cobalt glazed teapot", (0.28, 0.46, 0.86)),
        ("cc0_alarm_clock", "crimson analog clock", (0.88, 0.34, 0.30)),
    ),
    "sealed_test": (
        ("cc0_camera_film", "crimson compact camera", (0.88, 0.34, 0.32)),
        ("cc0_potted_plant", "forest potted fern", (0.24, 0.58, 0.30)),
    ),
}

_ALLOWLISTED_SHARED_SURFACE_IDS: frozenset[str] = frozenset({"support_desk_plane", "table_plane"})


def _deterministic_asset_sha256(asset_id: str) -> str:
    return hashlib.sha256(f"gemma-trace-v5-cc0:{asset_id}".encode()).hexdigest()


def _partition_scoped_id(base_id: str, partition: PartitionName) -> str:
    """Scope procedural asset IDs per partition so `verify_splits.py` sees zero cross-split asset_id overlap."""
    if base_id in _ALLOWLISTED_SHARED_SURFACE_IDS or partition == "train":
        return base_id
    return f"{base_id}_{partition}"


def build_cc0_asset_record(asset_id: str, *, partition: PartitionName = "train") -> AssetRecord:
    """Build a Layer-L verified CC0-1.0 AssetRecord from the procedural catalog."""
    base_id = asset_id
    for suffix in ("_val", "_sealed_test"):
        if base_id not in _PROCEDURAL_ASSET_CATALOG and base_id.endswith(suffix):
            base_id = base_id[: -len(suffix)]
            break
    if base_id not in _PROCEDURAL_ASSET_CATALOG:
        raise ValueError(f"Unknown procedural CC0 asset_id={asset_id!r}")
    cat, extents, tris, has_front, is_enc = _PROCEDURAL_ASSET_CATALOG[base_id]
    scoped_id = _partition_scoped_id(base_id, partition)
    return AssetRecord(
        asset_id=scoped_id,
        category=cat,
        license="CC0-1.0",
        source_url=f"https://gemma-trace.local/procedural-cc0/{scoped_id}",
        sha256=_deterministic_asset_sha256(scoped_id),
        has_intrinsic_front=has_front,
        local_forward_axis=(0.0, 1.0, 0.0),
        bbox_extents_m=extents,
        attribution="",
        tri_count=tris,
        is_enclosure=is_enc,
        partition=partition,
    )


# Dec 4 Pilot aligned per-role caps (#141): <= 24,999 declared & evaluated triangles across the whole scene!
HERO_DECIMATE_TRI_CAP = 3_000
LANDMARK_DECIMATE_TRI_CAP = 1_400
CLUTTER_DECIMATE_TRI_CAP = 1_000
PRIMARY_BLOCKER_TRI_CAP = 2_000


def _should_lay_mesh_flat(asset_id: str) -> bool:
    """Return True strictly for exact pinned thin upright meshes rested flat on their broad face (Gate-2 #483)."""
    return asset_id in LAY_FLAT_ASSET_IDS


def _lay_flat_rotation_and_extents(
    extents_m: tuple[float, float, float],
) -> tuple[str | None, tuple[float, float, float]]:
    """Return `(rot_axis, rotated_extents)` mapping the smallest horizontal axis onto Z via -90 deg local rotation.

    - If `dz <= min(dx, dy)`: already flat -> `(None, (dx, dy, dz))`.
    - If `dx <= dy`: rotate -90 deg about local `Y` (`(x, y, z) -> (-z, y, x)`) -> `(dz, dy, dx)`.
    - Else (`dy < dx`): rotate -90 deg about local `X` (`(x, y, z) -> (x, z, -y)`, turning `-Y` dial/cover UP) -> `(dx, dz, dy)`.
    """
    dx, dy, dz = float(extents_m[0]), float(extents_m[1]), float(extents_m[2])
    if dz <= min(dx, dy):
        return None, (dx, dy, dz)
    if dx <= dy:
        return "Y", (dz, dy, dx)
    return "X", (dx, dz, dy)


def _rotate_axis_lay_flat(
    axis_vec: tuple[float, float, float],
    rot_axis: str | None,
) -> tuple[float, float, float]:
    """Apply the exact same -90 deg right-handed lay-flat rotation used on vertices to a local forward vector."""
    fx, fy, fz = float(axis_vec[0]), float(axis_vec[1]), float(axis_vec[2])
    if rot_axis == "X":
        return (fx, fz, -fy)
    if rot_axis == "Y":
        return (-fz, fy, fx)
    return (fx, fy, fz)


def _effective_mesh_extents(asset_id: str, bbox_extents_m: tuple[float, float, float]) -> tuple[float, float, float]:
    """Return effective `(width, depth, height)` extents after applying any canonical lay-flat rotation."""
    if not _should_lay_mesh_flat(asset_id):
        return bbox_extents_m
    _, flat_ext = _lay_flat_rotation_and_extents(bbox_extents_m)
    return flat_ext


def asset_record_from_pbr_mesh(
    mesh: PBRMeshAsset,
    asset_root: str,
    *,
    tri_cap: int = HERO_DECIMATE_TRI_CAP,
) -> AssetRecord:
    """Convert a manifest `PBRMeshAsset` into a Layer-L `AssetRecord` budgeted to `tri_cap` post-decimation."""
    raw_tris = max(mesh.tri_count, 400)
    needs_decim = mesh.requires_decimation or (raw_tris > tri_cap)
    eff_tris = min(raw_tris, tri_cap) if needs_decim else raw_tris
    full_path = str(Path(asset_root) / mesh.local_path)
    eff_ext = mesh.bbox_extents_m
    eff_fwd = mesh.local_forward_axis
    eff_has_front = mesh.has_intrinsic_front
    if _should_lay_mesh_flat(mesh.asset_id):
        flat_axis, eff_ext = _lay_flat_rotation_and_extents(mesh.bbox_extents_m)
        if flat_axis is not None:
            rot_fwd = _rotate_axis_lay_flat(mesh.local_forward_axis, flat_axis)
            norm = math.sqrt(rot_fwd[0] ** 2 + rot_fwd[1] ** 2 + rot_fwd[2] ** 2) or 1.0
            if abs(rot_fwd[2]) / norm >= 0.70:
                eff_has_front = False
                eff_fwd = (0.0, 1.0, 0.0)
            else:
                eff_fwd = (round(rot_fwd[0], 6), round(rot_fwd[1], 6), round(rot_fwd[2], 6))
    return AssetRecord(
        asset_id=mesh.asset_id,
        category=mesh.category_noun,
        license=mesh.license,
        source_url=mesh.source_url,
        sha256=mesh.sha256,
        has_intrinsic_front=eff_has_front,
        local_forward_axis=eff_fwd,
        bbox_extents_m=eff_ext,
        attribution=mesh.attribution,
        tri_count=eff_tris,
        is_enclosure=False,
        local_path=full_path,
        requires_decimation=needs_decim,
        partition=mesh.partition,
        is_hidden_cert_safe=mesh.is_hidden_cert_safe,
    )


@dataclass(frozen=True)
class CyclesRenderConfig:
    """Locked Headless Blender 4.2 Cycles CUDA rendering configuration."""

    compute_device: str = CYCLES_COMPUTE_DEVICE_TYPE
    spp: int = DEFAULT_SPP
    use_adaptive_sampling: bool = False
    sobol_seed: int = 1042
    sampling_pattern: str = DEFAULT_SAMPLING_PATTERN
    use_oidn_denoiser: bool = True
    width_px: int = DEFAULT_WIDTH_PX
    height_px: int = DEFAULT_HEIGHT_PX
    max_tris: int = MAX_SCENE_TRIS
    apply_phone_isp_aug: bool = False
    shared_isp_seed: int = 1953

    def __post_init__(self) -> None:
        if self.compute_device != "CUDA":
            raise ValueError(
                f"v5/v4.5-Lean requires Cycles compute_device='CUDA' (NOT OptiX!); got {self.compute_device!r}"
            )
        if self.use_adaptive_sampling:
            raise ValueError("v5/v4.5-Lean requires use_adaptive_sampling=False (fixed SPP=64 with locked Sobol seed)")
        if self.spp <= 0:
            raise ValueError(f"spp must be positive, got {self.spp}")
        if self.max_tris > MAX_SCENE_TRIS:
            raise ValueError(f"max_tris={self.max_tris} exceeds cap {MAX_SCENE_TRIS}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SceneBlueprint:
    """Complete deterministic 3D scene specification for one TRACE-Factory v5 family instance."""

    family_id: str
    scene_id: str
    seed: int
    task_family: TaskFamily
    sub_bucket: str
    environment: EnvironmentKind
    reference_frame: ReferenceFrame
    subject_kind: SubjectKind | None
    is_opaque_enclosure: bool
    scaffold: SceneScaffold
    query: QuerySpec
    assets: tuple[AssetRecord, ...]
    objects: tuple[ObjectPose3D, ...]
    counterfactual_target_pos: tuple[float, float, float] | None
    cameras: tuple[CameraSpec, ...]
    render_config: CyclesRenderConfig
    target_object_id: str
    anchor_object_id: str
    subject_object_id: str | None
    occluder_object_id: str | None
    landmark_ids: tuple[str, ...]
    tri_count: int
    clutter_count: int
    hidden_archetype: HiddenArchetype | None = None
    partition: PartitionName = "train"
    target_referent: str = "ceramic coffee mug"
    target_category_noun: str = "mug"
    hdri_id: str | None = None
    hdri_local_path: str | None = None
    hdri_yaw_deg: float = 0.0
    is_directed_anchor: bool = False
    directed_anchor_object_id: str | None = None
    t2_baseline_deg: float = 0.0
    t2_flip_pair: bool | None = None
    bundle_id: str | None = None
    bundle_type: BundleType | None = None
    cell_id: str | None = None
    surface_textures: dict[str, dict[str, Any]] = field(default_factory=dict)
    window_side: float = -1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "family_id": self.family_id,
            "scene_id": self.scene_id,
            "partition": self.partition,
            "seed": self.seed,
            "task_family": self.task_family,
            "sub_bucket": self.sub_bucket,
            "environment": self.environment,
            "reference_frame": self.reference_frame,
            "subject_kind": self.subject_kind,
            "is_opaque_enclosure": self.is_opaque_enclosure,
            "hidden_archetype": self.hidden_archetype,
            "target_referent": self.target_referent,
            "target_category_noun": self.target_category_noun,
            "hdri_id": self.hdri_id,
            "hdri_local_path": self.hdri_local_path,
            "hdri_yaw_deg": self.hdri_yaw_deg,
            "is_directed_anchor": self.is_directed_anchor,
            "directed_anchor_object_id": self.directed_anchor_object_id,
            "t2_baseline_deg": self.t2_baseline_deg,
            "bundle_id": self.bundle_id,
            "bundle_type": self.bundle_type,
            "cell_id": self.cell_id,
            "surface_textures": dict(self.surface_textures),
            "scaffold": self.scaffold.to_dict(),
            "query": self.query.to_dict(),
            "assets": [a.to_dict() for a in self.assets],
            "objects": [o.to_dict() for o in self.objects],
            "counterfactual_target_pos": list(self.counterfactual_target_pos)
            if self.counterfactual_target_pos is not None
            else None,
            "cameras": [c.to_dict() for c in self.cameras],
            "render_config": self.render_config.to_dict(),
            "target_object_id": self.target_object_id,
            "anchor_object_id": self.anchor_object_id,
            "subject_object_id": self.subject_object_id,
            "occluder_object_id": self.occluder_object_id,
            "landmark_ids": list(self.landmark_ids),
            "tri_count": self.tri_count,
            "clutter_count": self.clutter_count,
        }


def _weighted_choice(rng: random.Random, weights: dict[str, float]) -> str:
    keys = list(weights.keys())
    vals = [float(weights[k]) for k in keys]
    total = sum(vals)
    if total <= 0.0:
        raise ValueError(f"Weights must sum to > 0: {weights}")
    r = rng.random() * total
    acc = 0.0
    for k, v in zip(keys, vals, strict=True):
        acc += v
        if r <= acc:
            return k
    return keys[-1]


def desk_part_boxes(table_obj: ObjectPose3D) -> list[tuple[str, AABB3D]]:
    """Return exact butt-jointed non-overlapping 35 mm slab + recessed apron + four 45 mm inset legs (z=0..0.750 m).

    Shared identically by Blender Cycles rendering, `build_target_deleted_scaffold`, `rebuild_scaffold_with_measured_bounds`,
    and `raycast_cpu_passes` so under-desk space stays genuinely open and render/collider geometry agree 100%.
    """
    cx, cy, cz = table_obj.position_world
    w, d, h = float(table_obj.width_m), float(table_obj.depth_m), float(table_obj.height_m)
    z_top = cz + 0.5 * h
    z_bot = max(0.0, cz - 0.5 * h)
    slab_t = min(DESK_SLAB_THICKNESS_M, max(0.015, 0.25 * h))
    z_slab_bot = z_top - slab_t
    leg_w = min(DESK_LEG_WIDTH_M, 0.12 * min(w, d))
    inset = min(DESK_LEG_INSET_M, 0.25 * min(w, d) - 0.5 * leg_w)
    apron_h = min(DESK_APRON_HEIGHT_M, max(0.02, z_slab_bot - z_bot - 0.05))
    apron_t = min(DESK_APRON_THICKNESS_M, leg_w * 0.8)

    x_min, x_max = cx - 0.5 * w, cx + 0.5 * w
    y_min, y_max = cy - 0.5 * d, cy + 0.5 * d

    parts: list[tuple[str, AABB3D]] = [
        ("slab", AABB3D(x_min, y_min, z_slab_bot, x_max, y_max, z_top)),
    ]

    leg_x_lo_0 = x_min + inset
    leg_x_lo_1 = leg_x_lo_0 + leg_w
    leg_x_hi_1 = x_max - inset
    leg_x_hi_0 = leg_x_hi_1 - leg_w

    leg_y_lo_0 = y_min + inset
    leg_y_lo_1 = leg_y_lo_0 + leg_w
    leg_y_hi_1 = y_max - inset
    leg_y_hi_0 = leg_y_hi_1 - leg_w

    parts.extend(
        [
            ("leg_fl", AABB3D(leg_x_lo_0, leg_y_lo_0, z_bot, leg_x_lo_1, leg_y_lo_1, z_slab_bot)),
            ("leg_fr", AABB3D(leg_x_hi_0, leg_y_lo_0, z_bot, leg_x_hi_1, leg_y_lo_1, z_slab_bot)),
            ("leg_bl", AABB3D(leg_x_lo_0, leg_y_hi_0, z_bot, leg_x_lo_1, leg_y_hi_1, z_slab_bot)),
            ("leg_br", AABB3D(leg_x_hi_0, leg_y_hi_0, z_bot, leg_x_hi_1, leg_y_hi_1, z_slab_bot)),
        ]
    )

    z_apron_bot = z_slab_bot - apron_h
    if z_apron_bot > z_bot + 0.02 and leg_x_hi_0 > leg_x_lo_1 + 0.01 and leg_y_hi_0 > leg_y_lo_1 + 0.01:
        y_apron_f0 = leg_y_lo_0 + 0.5 * (leg_w - apron_t)
        y_apron_b0 = leg_y_hi_0 + 0.5 * (leg_w - apron_t)
        x_apron_l0 = leg_x_lo_0 + 0.5 * (leg_w - apron_t)
        x_apron_r0 = leg_x_hi_0 + 0.5 * (leg_w - apron_t)
        parts.extend(
            [
                (
                    "apron_front",
                    AABB3D(leg_x_lo_1, y_apron_f0, z_apron_bot, leg_x_hi_0, y_apron_f0 + apron_t, z_slab_bot),
                ),
                (
                    "apron_back",
                    AABB3D(leg_x_lo_1, y_apron_b0, z_apron_bot, leg_x_hi_0, y_apron_b0 + apron_t, z_slab_bot),
                ),
                (
                    "apron_left",
                    AABB3D(x_apron_l0, leg_y_lo_1, z_apron_bot, x_apron_l0 + apron_t, leg_y_hi_0, z_slab_bot),
                ),
                (
                    "apron_right",
                    AABB3D(x_apron_r0, leg_y_lo_1, z_apron_bot, x_apron_r0 + apron_t, leg_y_hi_0, z_slab_bot),
                ),
            ]
        )
    return parts


def build_indoor_room_architecture_boxes(
    room_bounds: AABB3D,
    *,
    window_side: float = -1.0,
) -> list[tuple[str, str, AABB3D]]:
    """Build closed 3D indoor study room shell: floor z=0, ceiling, 4 walls, baseboards, wall art frame & window trim.

    Preserves rear-wall variants (`y_max = 0.72` vs `2.85 m`) so open-back and T2 rear cameras stay unobstructed.
    All parts receive dedicated `ROOM_ARCH_PASS_INDEX` (900) distinct from background 0, with zero pairwise overlap.
    """
    t_wall = 0.08
    bb_h = 0.08
    bb_t = 0.012
    x0, x1 = float(room_bounds.x_min), float(room_bounds.x_max)
    y0, y1 = float(room_bounds.y_min), float(room_bounds.y_max)
    z0, z1 = 0.0, float(room_bounds.z_max)
    y_back_in = y1 - t_wall

    parts: list[tuple[str, str, AABB3D]] = [
        # Floor top flush at z = 0.000 m, ceiling underside at z = z1 (2.75 m)
        ("room_floor", "floor", AABB3D(x0 - t_wall, y0 - t_wall, -t_wall, x1 + t_wall, y1 + t_wall, z0)),
        ("room_ceiling", "wall_plaster", AABB3D(x0 - t_wall, y0 - t_wall, z1, x1 + t_wall, y1 + t_wall, z1 + t_wall)),
        # 4 butt-jointed perimeter walls (80 mm thick); back wall matches visible_walls [y_max - 0.08, y_max]
        ("room_wall_back", "wall_plaster", AABB3D(x0, y_back_in, z0, x1, y1, z1)),
        ("room_wall_front", "wall_plaster", AABB3D(x0, y0 - t_wall, z0, x1, y0, z1)),
        ("room_wall_left", "wall_plaster", AABB3D(x0 - t_wall, y0 - t_wall, z0, x0, y1, z1)),
        ("room_wall_right", "wall_plaster", AABB3D(x1, y0 - t_wall, z0, x1 + t_wall, y1, z1)),
        # 4 interior 80x12 mm baseboards flush at z = 0.000 m
        ("room_baseboard_back", "baseboard", AABB3D(x0 + bb_t, y_back_in - bb_t, z0, x1 - bb_t, y_back_in, bb_h)),
        ("room_baseboard_front", "baseboard", AABB3D(x0 + bb_t, y0, z0, x1 - bb_t, y0 + bb_t, bb_h)),
        ("room_baseboard_left", "baseboard", AABB3D(x0, y0, z0, x0 + bb_t, y_back_in, bb_h)),
        ("room_baseboard_right", "baseboard", AABB3D(x1 - bb_t, y0, z0, x1, y_back_in, bb_h)),
        # Modeled ceiling practical fixture housing (broad soft panel centered over workspace)
        ("room_ceiling_fixture", "fixture", AABB3D(-0.70, -0.40, z1 - 0.035, 0.70, 0.40, z1)),
    ]

    # P0.5 study-room wall context: matte walnut-framed architectural print/corkboard high on back wall (z=1.40..2.02 m)
    if (x1 - x0) >= 1.60 and z1 >= 2.20:
        fx0, fx1 = -0.52, 0.34
        fz0, fz1 = 1.40, 2.02
        ft = 0.028
        fd = 0.022
        parts.extend(
            [
                ("room_wall_frame_top", "wall_frame", AABB3D(fx0, y_back_in - fd, fz1 - ft, fx1, y_back_in, fz1)),
                ("room_wall_frame_bot", "wall_frame", AABB3D(fx0, y_back_in - fd, fz0, fx1, y_back_in, fz0 + ft)),
                (
                    "room_wall_frame_left",
                    "wall_frame",
                    AABB3D(fx0, y_back_in - fd, fz0 + ft, fx0 + ft, y_back_in, fz1 - ft),
                ),
                (
                    "room_wall_frame_right",
                    "wall_frame",
                    AABB3D(fx1 - ft, y_back_in - fd, fz0 + ft, fx1, y_back_in, fz1 - ft),
                ),
                (
                    "room_wall_art_mat",
                    "wall_art",
                    AABB3D(fx0 + ft, y_back_in - 0.012, fz0 + ft, fx1 - ft, y_back_in, fz1 - ft),
                ),
                (
                    "room_wall_art_print",
                    "wall_art_inner",
                    AABB3D(fx0 + 0.13, y_back_in - 0.016, fz0 + 0.085, fx1 - 0.13, y_back_in - 0.012, fz1 - 0.085),
                ),
            ]
        )

    # Subtle wall duplex electrical outlet on back wall at realistic baseboard height (z = 0.24..0.355 m, NOT eye level!)
    if (x1 - x0) >= 1.80 and z1 >= 2.20 and y_back_in >= 0.56:
        ox0, ox1 = 0.76, 0.832
        oz0, oz1 = 0.24, 0.355
        op_d = 0.007
        parts.extend(
            [
                (
                    "room_wall_outlet_plate",
                    "outlet_plate",
                    AABB3D(ox0, y_back_in - op_d, oz0, ox1, y_back_in, oz1),
                ),
                (
                    "room_wall_outlet_top",
                    "outlet_recess",
                    AABB3D(
                        ox0 + 0.018, y_back_in - op_d - 0.002, oz0 + 0.068, ox1 - 0.018, y_back_in - op_d, oz0 + 0.096
                    ),
                ),
                (
                    "room_wall_outlet_bot",
                    "outlet_recess",
                    AABB3D(
                        ox0 + 0.018, y_back_in - op_d - 0.002, oz0 + 0.019, ox1 - 0.018, y_back_in - op_d, oz0 + 0.047
                    ),
                ),
            ]
        )

    # Subtle vertical window-casing trim on the key-light side wall (strictly clear of baseboards and back wall!)
    y_win_lo = max(y0 + 0.25, -1.15)
    y_win_hi = min(y_back_in - 0.15, 0.45)
    if y_win_hi > y_win_lo + 0.40 and z1 >= 2.50:
        trim_t = 0.018
        jamb_w = 0.070
        x_a, x_b = (x0, x0 + trim_t) if window_side < 0.0 else (x1 - trim_t, x1)
        pane_t = 0.004
        gx_a, gx_b = (x0, x0 + pane_t) if window_side < 0.0 else (x1 - pane_t, x1)
        y_mid = 0.5 * (y_win_lo + y_win_hi)
        parts.extend(
            [
                ("room_window_sill", "window_trim", AABB3D(x_a, y_win_lo, 0.90, x_b, y_win_hi, 0.95)),
                ("room_window_header", "window_trim", AABB3D(x_a, y_win_lo, 2.35, x_b, y_win_hi, 2.41)),
                (
                    "room_window_jamb_front",
                    "window_trim",
                    AABB3D(x_a, y_win_lo, 0.95, x_b, y_win_lo + jamb_w, 2.35),
                ),
                (
                    "room_window_jamb_back",
                    "window_trim",
                    AABB3D(x_a, y_win_hi - jamb_w, 0.95, x_b, y_win_hi, 2.35),
                ),
                (
                    "room_window_mullion",
                    "window_trim",
                    AABB3D(x_a, y_mid - 0.018, 0.95, x_b, y_mid + 0.018, 2.35),
                ),
                (
                    "room_window_pane_front",
                    "window_glass",
                    AABB3D(gx_a, y_win_lo + jamb_w, 0.95, gx_b, y_mid - 0.018, 2.35),
                ),
                (
                    "room_window_pane_back",
                    "window_glass",
                    AABB3D(gx_a, y_mid + 0.018, 0.95, gx_b, y_win_hi - jamb_w, 2.35),
                ),
            ]
        )

    # Architectural painted chair-rail trim at z=0.96..1.005 m (breaks up blank mid-wall band on T3 & T1/T2, zero overlap!).
    if (x1 - x0) >= 1.80 and z1 >= 2.20 and (y_back_in - y0) >= 1.00:
        cr_z0, cr_z1, cr_t = 0.96, 1.005, 0.012
        has_win = y_win_hi > y_win_lo + 0.40 and z1 >= 2.50
        parts.append(
            (
                "room_chair_rail_back",
                "baseboard",
                AABB3D(x0 + cr_t, y_back_in - cr_t, cr_z0, x1 - cr_t, y_back_in, cr_z1),
            )
        )
        parts.append(("room_chair_rail_front", "baseboard", AABB3D(x0 + cr_t, y0, cr_z0, x1 - cr_t, y0 + cr_t, cr_z1)))
        for side_tag, sx0, sx1, is_win_wall in (
            ("left", x0, x0 + cr_t, has_win and window_side < 0.0),
            ("right", x1 - cr_t, x1, has_win and window_side >= 0.0),
        ):
            if is_win_wall:
                if y_win_lo - y0 > 0.04:
                    parts.append(
                        (
                            f"room_chair_rail_{side_tag}_front",
                            "baseboard",
                            AABB3D(sx0, y0, cr_z0, sx1, y_win_lo - 0.002, cr_z1),
                        )
                    )
                if y_back_in - y_win_hi > 0.04:
                    parts.append(
                        (
                            f"room_chair_rail_{side_tag}_back",
                            "baseboard",
                            AABB3D(sx0, y_win_hi + 0.002, cr_z0, sx1, y_back_in, cr_z1),
                        )
                    )
            else:
                parts.append(
                    (f"room_chair_rail_{side_tag}", "baseboard", AABB3D(sx0, y0, cr_z0, sx1, y_back_in, cr_z1))
                )
    return parts


def evaluate_camera_composition_coverage(
    index_ob_empty: np.ndarray,
    *,
    blocker_pass_indices: set[int] | frozenset[int],
    desk_pass_index: int = 1,
    room_pass_index: int = ROOM_ARCH_PASS_INDEX,
    environment: EnvironmentKind = "indoor",
    require_room: bool = True,
    max_blocker_frac: float = MAX_BLOCKER_FRAME_FRAC,
    min_desk_frac: float = MIN_DESK_FRAME_FRAC,
    min_room_frac: float = MIN_ROOM_FRAME_FRAC,
    max_blocker_width_frac: float | None = None,
    max_blocker_height_frac: float | None = None,
    min_lateral_clearance_frac: float | None = None,
) -> tuple[bool, dict[str, float], str]:
    """Measured composition acceptance gate evaluated strictly on target-deleted `index_ob` mask."""
    idx_int = np.rint(index_ob_empty).astype(np.int32)
    h_px, w_px = int(idx_int.shape[0]), int(idx_int.shape[1])
    total = max(1, int(idx_int.size))
    blocker_mask = (
        np.isin(idx_int, list(blocker_pass_indices)) if blocker_pass_indices else np.zeros_like(idx_int, dtype=bool)
    )
    blocker_frac = float(blocker_mask.sum()) / float(total)
    desk_frac = float((idx_int == int(desk_pass_index)).sum()) / float(total)
    room_frac = float((idx_int == int(room_pass_index)).sum()) / float(total)
    if np.any(blocker_mask):
        ys_b, xs_b = np.nonzero(blocker_mask)
        bx0, bx1 = int(xs_b.min()), int(xs_b.max())
        by0, by1 = int(ys_b.min()), int(ys_b.max())
        b_width_frac = float(bx1 - bx0 + 1) / float(max(1, w_px))
        b_height_frac = float(by1 - by0 + 1) / float(max(1, h_px))
        b_lat_clear = min(float(bx0), float(w_px - 1 - bx1)) / float(max(1, w_px))
    else:
        b_width_frac = 0.0
        b_height_frac = 0.0
        b_lat_clear = 0.5
    metrics = {
        "blocker_frac": round(blocker_frac, 4),
        "blocker_width_frac": round(b_width_frac, 4),
        "blocker_height_frac": round(b_height_frac, 4),
        "blocker_min_lat_clearance_frac": round(b_lat_clear, 4),
        "desk_frac": round(desk_frac, 4),
        "room_frac": round(room_frac, 4),
    }
    reasons: list[str] = []
    if blocker_frac > max_blocker_frac:
        reasons.append(f"blocker_too_large({blocker_frac:.3f}>{max_blocker_frac:.2f})")
    if max_blocker_width_frac is not None and b_width_frac > max_blocker_width_frac:
        reasons.append(f"blocker_width_too_large({b_width_frac:.3f}>{max_blocker_width_frac:.2f})")
    if max_blocker_height_frac is not None and b_height_frac > max_blocker_height_frac:
        reasons.append(f"blocker_height_too_large({b_height_frac:.3f}>{max_blocker_height_frac:.2f})")
    if min_lateral_clearance_frac is not None and b_lat_clear < min_lateral_clearance_frac:
        reasons.append(f"blocker_lat_clearance_low({b_lat_clear:.3f}<{min_lateral_clearance_frac:.2f})")
    if desk_frac < min_desk_frac:
        reasons.append(f"desk_too_small({desk_frac:.3f}<{min_desk_frac:.2f})")
    if environment == "indoor" and require_room and room_frac < min_room_frac:
        reasons.append(f"room_too_small({room_frac:.3f}<{min_room_frac:.2f})")
    return (len(reasons) == 0), metrics, ("ok" if not reasons else ";".join(reasons))


def _enforce_min_camera_distance(
    pos: tuple[float, float, float],
    look_at: tuple[float, float, float],
    room_bounds: AABB3D,
    *,
    min_dist_m: float = MIN_CAMERA_DISTANCE_M,
) -> tuple[float, float, float]:
    """Guarantee camera distance >= `min_dist_m` (0.85 m) from `look_at` while staying >= 0.30 m inside room_bounds."""
    dx = pos[0] - look_at[0]
    dy = pos[1] - look_at[1]
    dz = pos[2] - look_at[2]
    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
    if dist >= min_dist_m - 1.0e-5:
        return (round(pos[0], 4), round(pos[1], 4), round(pos[2], 4))
    horiz = math.hypot(dx, dy)
    if horiz < 1.0e-5:
        ux, uy = 0.0, -1.0
    else:
        ux, uy = dx / horiz, dy / horiz
    req_horiz = math.sqrt(max(0.0, min_dist_m * min_dist_m - dz * dz))
    nx = max(room_bounds.x_min + 0.32, min(room_bounds.x_max - 0.32, look_at[0] + ux * req_horiz))
    ny = max(room_bounds.y_min + 0.32, min(room_bounds.y_max - 0.32, look_at[1] + uy * req_horiz))
    nz = max(0.32, min(room_bounds.z_max - 0.25, pos[2]))
    return (round(nx, 4), round(ny, 4), round(nz, 4))


def _active_surface_texture_pool(
    manifest: V5AssetManifest,
    partition: PartitionName,
    role: str,
    *,
    allow_procedural_fallback: bool = False,
) -> tuple[PBRSurfaceTexture, ...]:
    """Return active partition-scoped PBR surface pool after applying train-only QA exclusions (p4e #477/#483)."""
    raw_pool: tuple[PBRSurfaceTexture, ...] = manifest.surface_textures_by_partition(partition, role=role)
    if partition != "train" or not raw_pool:
        return raw_pool
    excluded = TRAIN_EXCLUDED_SURFACE_SLUGS.get(role, frozenset())
    filtered = tuple(t for t in raw_pool if t.source_slug not in excluded) if excluded else raw_pool
    if not filtered:
        if allow_procedural_fallback:
            return raw_pool
        raise ValueError(
            f"Train PBR surface pool for role={role!r} is empty after applying exclusions {sorted(excluded)}"
        )
    heldout_slugs = {
        t.source_slug
        for hp in ("val", "sealed_test")
        for t in manifest.surface_textures_by_partition(hp, role=role)  # type: ignore[arg-type]
    }
    if heldout_slugs:
        overlap = {t.source_slug for t in filtered} & heldout_slugs
        if overlap:
            raise ValueError(f"Train PBR pool for role={role!r} overlaps heldout split slugs: {sorted(overlap)}")
    if excluded and len(raw_pool) >= 5:
        min_keep = 3 if role == "desk_wood" else (4 if role == "wall_plaster" else 1)
        if len(filtered) < min_keep:
            raise ValueError(
                f"Train PBR pool for role={role!r} dropped below minimum diversity ({len(filtered)} < {min_keep})"
            )
    return filtered


def _select_surface_textures_for_scene(
    rng: random.Random,
    *,
    partition: PartitionName,
    manifest: V5AssetManifest | None,
) -> dict[str, dict[str, Any]]:
    """Select split-disjoint 2K PBR surface textures (desk_wood, wall_plaster, floor) from the manifest."""
    if manifest is None or not getattr(manifest, "surface_textures", ()):
        return {}
    chosen: dict[str, dict[str, Any]] = {}
    root = Path(manifest.asset_root)

    def _pack_tex(tex: PBRSurfaceTexture) -> dict[str, Any]:
        return {
            "texture_id": tex.texture_id,
            "family_id": tex.family_id,
            "partition": tex.partition,
            "source_slug": tex.source_slug,
            "albedo_path": str(root / tex.albedo_path),
            "roughness_path": str(root / tex.roughness_path),
            "roughness_channel": getattr(tex, "roughness_channel", "RGB"),
            "normal_gl_path": str(root / tex.normal_gl_path),
            "repeat_size_m": list(tex.repeat_size_m),
        }

    for role in ("desk_wood", "wall_plaster", "floor"):
        pool = _active_surface_texture_pool(manifest, partition, role)
        if not pool:
            continue
        tex = rng.choice(pool)
        chosen[role] = _pack_tex(tex)
        if role == "desk_wood" and len(pool) >= 2:
            # p4f (#494): Assign distinct same-partition wood slugs to desktop bookcase & monitor riser
            # deterministically (0 extra RNG draws, 100% split-disjoint) to avoid identical wood repetition.
            desk_idx = pool.index(tex)
            other_woods = [t for i, t in enumerate(pool) if i != desk_idx and t.source_slug != tex.source_slug]
            if other_woods:
                chosen["bookcase_wood"] = _pack_tex(other_woods[desk_idx % len(other_woods)])
                chosen["riser_wood"] = _pack_tex(other_woods[(desk_idx + 1) % len(other_woods)])
    return chosen


def sample_symmetric_camera_roll(rng: random.Random) -> float:
    """Sample natural smartphone handheld roll (#224): 75% level (0.0 deg), 25% uniform [-2.0, +2.0] deg."""
    if rng.random() < 0.75:
        return 0.0
    return round(rng.uniform(-2.0, 2.0), 2)


def sample_smartphone_optics(rng: random.Random) -> tuple[float, float, float]:
    """Sample calibrated P1 main smartphone optics (#224): 28 mm eq (36 mm sensor), pitch [-38, -8] deg, natural roll."""
    focal_mm = 28.0
    pitch_deg = round(rng.uniform(-38.0, -8.0), 2)
    roll_deg = sample_symmetric_camera_roll(rng)
    return focal_mm, pitch_deg, roll_deg


def measured_horizontal_separation_deg(
    cam_a: CameraSpec,
    cam_b: CameraSpec,
    orbit_center: tuple[float, float, float],
) -> float:
    """Compute exact unsigned horizontal angular separation (degrees) between two cameras about `orbit_center`."""
    cx, cy = float(orbit_center[0]), float(orbit_center[1])
    va_x, va_y = float(cam_a.position_world[0]) - cx, float(cam_a.position_world[1]) - cy
    vb_x, vb_y = float(cam_b.position_world[0]) - cx, float(cam_b.position_world[1]) - cy
    na = math.hypot(va_x, va_y)
    nb = math.hypot(vb_x, vb_y)
    if na <= 1.0e-9 or nb <= 1.0e-9:
        return 0.0
    cos_t = max(-1.0, min(1.0, (va_x * vb_x + va_y * vb_y) / (na * nb)))
    return round(math.degrees(math.acos(cos_t)), 2)


def _cam_z_from_pitch(
    cam_xy: tuple[float, float],
    look_at: tuple[float, float, float],
    pitch_deg: float,
) -> float:
    """Compute camera world Z so that `camera_pitch_deg((cam_x, cam_y, cam_z), look_at) == pitch_deg`."""
    horiz = math.hypot(look_at[0] - cam_xy[0], look_at[1] - cam_xy[1])
    return round(look_at[2] - horiz * math.tan(math.radians(pitch_deg)), 4)


def _camera_xy_from_azimuth_dist(
    center_xy: tuple[float, float],
    azimuth_deg: float,
    distance_m: float,
) -> tuple[float, float]:
    """Return camera (x, y) around `center_xy` at `azimuth_deg` (0 deg is -Y facing +Y) and `distance_m`."""
    rad = math.radians(azimuth_deg)
    cx, cy = center_xy
    return round(cx + distance_m * math.sin(rad), 4), round(cy - distance_m * math.cos(rad), 4)


def _clamp_cam_xy_in_room(
    cam_xy: tuple[float, float],
    room_bounds: AABB3D,
    margin: float = 0.40,
) -> tuple[float, float]:
    return (
        round(max(room_bounds.x_min + margin, min(room_bounds.x_max - margin, cam_xy[0])), 4),
        round(max(room_bounds.y_min + margin, min(room_bounds.y_max - margin, cam_xy[1])), 4),
    )


def apply_mild_phone_isp_aug(rgb_u8: np.ndarray, seed: int) -> np.ndarray:
    """Apply deterministic mild post-OIDN smartphone ISP augmentation (WB tint, gamma, sensor noise, JPEG)."""
    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(f"Expected uint8 HxWx3 RGB array, got shape={rgb_u8.shape}, dtype={rgb_u8.dtype}")

    rng = np.random.default_rng(seed)
    img = rgb_u8.astype(np.float32) / 255.0

    wb_gains = rng.uniform(0.965, 1.035, size=(1, 1, 3)).astype(np.float32)
    img = np.clip(img * wb_gains, 0.0, 1.0)

    gamma = float(rng.uniform(0.94, 1.06))
    img = np.power(img, gamma)

    sigma = float(rng.uniform(0.004, 0.010))
    noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    img_u8 = np.clip(np.round((img + noise) * 255.0), 0.0, 255.0).astype(np.uint8)

    buf = io.BytesIO()
    quality = int(rng.integers(84, 95))
    Image.fromarray(img_u8, mode="RGB").save(buf, format="JPEG", quality=quality, subsampling=1)
    buf.seek(0)
    decoded = ImageOps.exif_transpose(Image.open(buf)).convert("RGB")
    return np.asarray(decoded, dtype=np.uint8)


def prepare_certified_observation(
    rgb_u8: np.ndarray,
    *,
    target_size: tuple[int, int] | None = None,
    image_format: str = CERTIFIED_IMAGE_FORMAT,
    compress_level: int = PNG_COMPRESS_LEVEL,
    jpeg_quality: int = JPEG_EXPORT_QUALITY,
    subsampling: int = JPEG_EXPORT_SUBSAMPLING,
) -> tuple[bytes, str, np.ndarray, np.ndarray]:
    """Single-encode observation path: resize (if needed), encode ONCE to lossless PNG, hash, and decode.

    Returns `(encoded_bytes, sha256, pre_encode_rgb, decoded_rgb)`. Callers MUST write `encoded_bytes`
    directly to disk with zero re-encoding so certified `sha256` and `decoded_rgb` match the exact
    bytes saved on disk.
    """
    if not isinstance(rgb_u8, np.ndarray) or rgb_u8.size == 0:
        raise ValueError("prepare_certified_observation requires a non-empty numpy ndarray")
    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(
            f"prepare_certified_observation requires uint8 HxWx3 RGB array, got shape={rgb_u8.shape}, dtype={rgb_u8.dtype}"
        )

    pil_src = ImageOps.exif_transpose(Image.fromarray(rgb_u8, mode="RGB")).convert("RGB")
    if target_size is not None and pil_src.size != target_size:
        pil_src = pil_src.resize(target_size, resample=Image.Resampling.BICUBIC)
    pre_encode_rgb = np.asarray(pil_src, dtype=np.uint8)

    buf = io.BytesIO()
    fmt_upper = str(image_format).upper()
    if fmt_upper == "PNG":
        pil_src.save(buf, format="PNG", compress_level=int(compress_level))
    elif fmt_upper == "JPEG":
        pil_src.save(buf, format="JPEG", quality=int(jpeg_quality), subsampling=int(subsampling))
    else:
        raise ValueError(f"Unsupported certified image format: {image_format!r}")
    encoded_bytes = buf.getvalue()
    sha256 = hashlib.sha256(encoded_bytes).hexdigest()
    with Image.open(io.BytesIO(encoded_bytes)) as opened:
        decoded_rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"), dtype=np.uint8)
    return encoded_bytes, sha256, pre_encode_rgb, decoded_rgb


def _write_certified_jpeg(encoded_bytes: bytes, path: Path) -> str:
    """Write pre-encoded certified observation bytes directly to disk without re-encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encoded_bytes)
    return hashlib.sha256(encoded_bytes).hexdigest()


def jpeg_roundtrip_and_resize_560(
    rgb_u8: np.ndarray,
    *,
    target_560_size: tuple[int, int] = (TARGET_560_WIDTH_PX, TARGET_560_HEIGHT_PX),
    jpeg_quality: int = JPEG_EXPORT_QUALITY,
) -> np.ndarray:
    """Simulate final decoded JPEG + pinned 560-soft-token Gemma processor resize via single-encode path."""
    _, _, _, decoded = prepare_certified_observation(
        rgb_u8,
        target_size=target_560_size,
        jpeg_quality=jpeg_quality,
        subsampling=JPEG_EXPORT_SUBSAMPLING,
    )
    return decoded


def _binary_erode_3x3(mask: np.ndarray) -> np.ndarray:
    """Pure-NumPy 3x3 binary erosion (zero scipy dependency) to strip mixed-depth boundary pixels."""
    if mask.shape[0] < 3 or mask.shape[1] < 3:
        return mask.copy()
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    eroded = np.ones_like(mask, dtype=bool)
    for dy in range(3):
        for dx in range(3):
            eroded &= padded[dy : dy + mask.shape[0], dx : dx + mask.shape[1]]
    return eroded


def largest_4connected_component_with_mask(mask: np.ndarray) -> tuple[int, tuple[int, int, int, int], np.ndarray]:
    """Fast pure-Python/NumPy run-length 4-connected component finder returning `(count, bbox, cc_mask)`."""
    empty_mask = np.zeros_like(mask, dtype=bool)
    if mask.ndim != 2 or not np.any(mask):
        return 0, (0, -1, 0, -1), empty_mask

    ys_nz, xs_nz = np.nonzero(mask)
    y0, y1 = int(ys_nz.min()), int(ys_nz.max())
    x0, x1 = int(xs_nz.min()), int(xs_nz.max())
    sub = mask[y0 : y1 + 1, x0 : x1 + 1]
    h_sub = sub.shape[0]

    parent: list[int] = []
    areas: list[int] = []
    bboxes: list[list[int]] = []
    all_runs: list[tuple[int, int, int, int]] = []  # (row_i, xs_r, xe_r, rid)

    def _find(idx: int) -> int:
        root = idx
        while parent[root] != root:
            root = parent[root]
        while parent[idx] != root:
            nxt = parent[idx]
            parent[idx] = root
            idx = nxt
        return root

    def _union(a: int, b: int) -> int:
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return ra
        if areas[ra] < areas[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        areas[ra] += areas[rb]
        ba, bb = bboxes[ra], bboxes[rb]
        if bb[0] < ba[0]:
            ba[0] = bb[0]
        if bb[1] > ba[1]:
            ba[1] = bb[1]
        if bb[2] < ba[2]:
            ba[2] = bb[2]
        if bb[3] > ba[3]:
            ba[3] = bb[3]
        return ra

    prev_runs: list[tuple[int, int, int]] = []
    for row_i in range(h_sub):
        row = sub[row_i]
        if not np.any(row):
            prev_runs = []
            continue
        padded = np.empty(row.size + 2, dtype=np.bool_)
        padded[0] = False
        padded[-1] = False
        padded[1:-1] = row
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        cur_runs: list[tuple[int, int, int]] = []
        p_idx = 0
        n_prev = len(prev_runs)
        for k in range(0, edges.size, 2):
            xs_r = int(edges[k])
            xe_r = int(edges[k + 1])  # exclusive
            rid = len(parent)
            parent.append(rid)
            areas.append(xe_r - xs_r)
            bboxes.append([xs_r, xe_r - 1, row_i, row_i])
            all_runs.append((row_i, xs_r, xe_r, rid))
            while p_idx < n_prev and prev_runs[p_idx][1] <= xs_r:
                p_idx += 1
            j = p_idx
            while j < n_prev and prev_runs[j][0] < xe_r:
                _union(prev_runs[j][2], rid)
                j += 1
            cur_runs.append((xs_r, xe_r, rid))
        prev_runs = cur_runs

    best_root = max(range(len(parent)), key=lambda i: areas[i] if parent[i] == i else -1)
    bx0, bx1, by0, by1 = bboxes[best_root]
    cc_mask = np.zeros_like(mask, dtype=bool)
    for row_i, xs_r, xe_r, rid in all_runs:
        if _find(rid) == best_root:
            cc_mask[y0 + row_i, x0 + xs_r : x0 + xe_r] = True
    return int(areas[best_root]), (x0 + bx0, x0 + bx1, y0 + by0, y0 + by1), cc_mask


def largest_4connected_component(mask: np.ndarray) -> tuple[int, tuple[int, int, int, int]]:
    """Fast pure-Python/NumPy run-length 4-connected component finder (zero scipy dependency).

    Returns `(pixel_count, (x_min, x_max, y_min, y_max))` of the largest 4-connected foreground region.
    """
    cnt, bbox, _ = largest_4connected_component_with_mask(mask)
    return cnt, bbox


def _resize_mask_nearest(mask: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize a 2D boolean mask to `(width, height)` using exact nearest-neighbor sampling."""
    tw, th = target_size
    if mask.shape == (th, tw):
        return mask
    pil_m = Image.fromarray(mask.astype(np.uint8) * 255, mode="L").resize((tw, th), resample=Image.Resampling.NEAREST)
    return np.asarray(pil_m, dtype=np.uint8) > 0


def _visible_silhouette_core_share(component: np.ndarray, solo: np.ndarray) -> float:
    """Fraction of the visible component that reaches the thicker interior of the isolated silhouette."""
    count = np.count_nonzero(component)
    if not count or not solo.any():
        return 0.0
    ys = np.flatnonzero(solo.any(axis=1))
    xs = np.flatnonzero(solo.any(axis=0))
    crop = np.s_[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1]
    silhouette = solo[crop]
    summed = np.pad(silhouette, ((1, 0), (1, 0))).cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32)

    def interior(radius: int) -> np.ndarray:
        # A fully occupied square measures distance from every background edge, including holes in a handle.
        side = 2 * radius + 1
        areas = summed[side:, side:] - summed[:-side, side:] - summed[side:, :-side] + summed[:-side, :-side]
        return areas == side * side

    low, high = 0, (min(silhouette.shape) - 1) // 2
    while low < high:
        mid = (low + high + 1) // 2
        if interior(mid).any():
            low = mid
        else:
            high = mid - 1
    if low == 0:
        return 0.0
    radius = math.ceil(BUNDLE_C_CORE_RADIUS_FRACTION * low)
    visible = component[crop][radius:-radius, radius:-radius]
    return float(np.count_nonzero(visible & interior(radius)) / count)


def _elephant_head_profile(solo: np.ndarray, head_on_left: bool) -> np.ndarray:
    """Select the upper, head-facing third of the mesh's isolated side profile, excluding its feet."""
    ys, xs = np.nonzero(solo)
    region = np.zeros_like(solo)
    if xs.size:
        width = math.ceil((int(xs.max()) - int(xs.min()) + 1) / 3)
        x0 = int(xs.min()) if head_on_left else int(xs.max()) + 1 - width
        top = int(ys.min())
        bottom = top + math.ceil((int(ys.max()) - top + 1) * 0.60)
        region[top:bottom, x0 : x0 + width] = solo[top:bottom, x0 : x0 + width]
    return region


def _head_profile_luma_span(rgb: np.ndarray, visible_profile: np.ndarray) -> float:
    """Return the central 80 percent luminance span on visible head pixels in the decoded observation."""
    pixels = rgb[_resize_mask_nearest(visible_profile, (rgb.shape[1], rgb.shape[0]))]
    if not pixels.size:
        return 0.0
    luma = pixels @ np.array([0.2126, 0.7152, 0.0722])
    low, high = np.percentile(luma, [10, 90])
    return float(high - low)


def _visible_mask_luma_stats(rgb: np.ndarray, visible_mask: np.ndarray) -> tuple[float, float]:
    """Return (mean, p90) Rec.709 luminance in [0, 255] over the visible target mask."""
    pixels = rgb[_resize_mask_nearest(visible_mask, (rgb.shape[1], rgb.shape[0]))]
    if not pixels.size:
        return 0.0, 0.0
    luma = pixels.astype(np.float64) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    return float(luma.mean()), float(np.percentile(luma, 90))


def _mask_median_row_width_px(mask: np.ndarray) -> float:
    """Return median horizontal foreground pixel width across non-empty rows of a 2D boolean mask."""
    if mask.ndim != 2 or not np.any(mask):
        return 0.0
    row_counts = np.count_nonzero(mask, axis=1)
    active = row_counts[row_counts > 0]
    return float(np.median(active)) if active.size > 0 else 0.0


def _visible_target_recognizability_error(
    blueprint: SceneBlueprint,
    target: ObjectPose3D,
    cam: CameraSpec,
    index_ob: np.ndarray,
    solo_index_ob: np.ndarray,
    decoded_rgb: np.ndarray,
    vis_stats: ObjectVisibilityStats,
    *,
    min_luma_u8: float = REVEAL_MIN_VISIBLE_LUMA_U8,
    min_unoccluded_ratio: float | None = None,
    min_visible_pixels: int | None = None,
    min_cc_side_px: float | None = None,
    min_solo_pixels: int | None = None,
    check_min_luma: bool = True,
) -> str | None:
    """Reject dark shadow-crushed visible targets, tiny slivers/reveals, or headless elephant slivers (#320/#477)."""
    if min_unoccluded_ratio is not None and vis_stats.unoccluded_ratio < min_unoccluded_ratio:
        return f"reveal_low_unoccluded_ratio:{vis_stats.unoccluded_ratio:.3f}<{min_unoccluded_ratio:.2f}"
    vis_mask = np.rint(index_ob).astype(np.int32) == target.pass_index
    if not vis_mask.any():
        return "visible_empty_mask"
    solo_mask = np.rint(solo_index_ob).astype(np.int32) == target.pass_index
    resized_vis: np.ndarray | None = None
    eff_min_solo = max(
        int(min_solo_pixels or 0), FLATTENED_TARGET_MIN_SOLO_PIXELS if _should_lay_mesh_flat(target.asset_id) else 0
    )
    if eff_min_solo > 0:
        resized_solo_chk = _resize_mask_nearest(solo_mask, (TARGET_560_WIDTH_PX, TARGET_560_HEIGHT_PX))
        solo_px_chk = int(np.count_nonzero(resized_solo_chk))
        if solo_px_chk < eff_min_solo:
            return f"target_small_solo_px:{solo_px_chk}<{eff_min_solo}"
    if min_visible_pixels is not None or min_cc_side_px is not None:
        resized_vis = _resize_mask_nearest(vis_mask, (TARGET_560_WIDTH_PX, TARGET_560_HEIGHT_PX))
        if min_visible_pixels is not None:
            vis_px_chk = int(np.count_nonzero(resized_vis))
            if vis_px_chk < min_visible_pixels:
                return f"visible_low_pixels:{vis_px_chk}<{min_visible_pixels}"
        if min_cc_side_px is not None:
            cc_px_chk, (cx0, cx1, cy0, cy1) = largest_4connected_component(resized_vis)
            cc_min_chk = float(min(cx1 - cx0 + 1, cy1 - cy0 + 1)) if cc_px_chk > 0 else 0.0
            # Account for coarse nearest-neighbor pixel quantization on 168x120 CPU-proxy masks only;
            # at native 1344x960 Cycles resolution (`grid_step == 1.0`) the full threshold applies verbatim!
            grid_step = float(
                max(TARGET_560_WIDTH_PX / max(1, vis_mask.shape[1]), TARGET_560_HEIGHT_PX / max(1, vis_mask.shape[0]))
            )
            eff_cc_min = (
                min_cc_side_px if grid_step <= 2.0 else max(MIN_POST_RESIZE_SIDE_PX, min_cc_side_px - 0.5 * grid_step)
            )
            if cc_min_chk < eff_cc_min:
                return f"visible_small_cc_px:{cc_min_chk:.1f}<{eff_cc_min:.1f}"
    if check_min_luma:
        mean_luma, _ = _visible_mask_luma_stats(decoded_rgb, vis_mask)
        if mean_luma < min_luma_u8:
            return f"visible_low_luma:{mean_luma:.1f}<{min_luma_u8:.1f}"
    is_elephant = any(
        a.asset_id == target.asset_id and a.sha256 == CARVED_ELEPHANT_GLTF_SHA256 for a in blueprint.assets
    )
    if is_elephant and vis_stats.unoccluded_ratio < 0.99:
        _, _, _, _, yaw = _horizontal_forward_and_yaw(target.forward_world, target.local_forward_axis)
        right = camera_basis(cam)[2]
        projected_head = -math.cos(yaw) * right[0] - math.sin(yaw) * right[1]
        if abs(projected_head) < 0.35:
            return "elephant_partial_non_profile"
        head_on_left = projected_head < 0.0
        if resized_vis is None:
            resized_vis = _resize_mask_nearest(vis_mask, (TARGET_560_WIDTH_PX, TARGET_560_HEIGHT_PX))
        resized_solo = _resize_mask_nearest(solo_mask, (TARGET_560_WIDTH_PX, TARGET_560_HEIGHT_PX))
        _, _, component = largest_4connected_component_with_mask(resized_vis)
        head = _elephant_head_profile(resized_solo, head_on_left)
        head_px = int(np.count_nonzero(head))
        if head_px > 0:
            visible_head = head & component
            coverage = float(np.count_nonzero(visible_head)) / float(head_px)
            if coverage < BUNDLE_C_MIN_HEAD_PROFILE_COVERAGE:
                return f"elephant_head_occluded:{coverage:.2f}"
            span = _head_profile_luma_span(decoded_rgb, visible_head)
            if span < BUNDLE_C_MIN_HEAD_LUMA_SPAN_U8:
                return f"elephant_head_low_detail:{span:.1f}"
    return None


def _solo_target_luma_error(
    blueprint: SceneBlueprint,
    target: ObjectPose3D,
    cam: CameraSpec,
    solo_index_ob: np.ndarray,
    solo_rgb: np.ndarray,
    render_fn: Any,
    tag_prefix: str,
    *,
    min_luma_u8: float = REVEAL_MIN_VISIBLE_LUMA_U8,
    min_solo_pixels: int | None = None,
) -> str | None:
    """Apply matched unoccluded target size & luminance floors on hidden rows so thin/dark targets aren't skewed hidden."""
    solo_mask = np.rint(solo_index_ob).astype(np.int32) == target.pass_index
    if not solo_mask.any():
        return None
    eff_min_solo = max(
        int(min_solo_pixels or 0),
        FLATTENED_TARGET_MIN_SOLO_PIXELS if _should_lay_mesh_flat(target.asset_id) else 0,
    )
    if eff_min_solo > 0:
        resized_solo = _resize_mask_nearest(solo_mask, (TARGET_560_WIDTH_PX, TARGET_560_HEIGHT_PX))
        solo_px = int(np.count_nonzero(resized_solo))
        if solo_px < eff_min_solo:
            return f"solo_small_px:{solo_px}<{eff_min_solo}"
    if _has_calibrated_dial(blueprint, target):
        return None
    eval_rgb = solo_rgb
    if not np.any(eval_rgb):
        # Cycles `is_mask_only=True` returns an all-zero dummy RGB; run a single-mesh beauty pass (`_beauty_only` skips EXR).
        lit_rgb, _, _ = render_fn((target,), cam, f"{tag_prefix}_luma_beauty_only", False)
        if not np.any(lit_rgb):
            return None
        _, _, _, eval_rgb = prepare_certified_observation(lit_rgb)
    mean_luma, _ = _visible_mask_luma_stats(eval_rgb, solo_mask)
    if mean_luma < min_luma_u8:
        return f"solo_low_luma:{mean_luma:.1f}<{min_luma_u8:.1f}"
    return None


def _is_indoor_off_theme_asset(asset: PBRMeshAsset) -> bool:
    """Return True for lab-burner / tobacco props excluded from indoor office-desk sampling (#320)."""
    blob = " ".join(
        str(getattr(asset, field, "") or "")
        for field in (
            "asset_id",
            "referent",
            "category_noun",
            "source_slug",
            "local_path",
            "source_id",
            "local_relpath",
        )
    ).lower()
    return any(kw in blob for kw in INDOOR_OFF_THEME_ASSET_KEYWORDS)


def compute_visibility_stats_from_passes(
    index_ob: np.ndarray,
    z_depth: np.ndarray,
    solo_index_ob: np.ndarray,
    *,
    pass_index: int,
    object_id: str,
    cam_spec: CameraSpec,
    rgb_u8: np.ndarray | None = None,
    front_back_landmarks_visible: bool | None = None,
    target_560_size: tuple[int, int] = (TARGET_560_WIDTH_PX, TARGET_560_HEIGHT_PX),
) -> ObjectVisibilityStats:
    """Fail-closed lossless IndexOB + Z-depth + largest 4-connected component + decoded-RGB contrast extractor.

    Rejects missing/mismatched `rgb_u8`, non-uint8/non-RGB arrays, missing/invalid depth on visible
    pixels, and `vis_count > solo_count` (never silently falls back to `1.0 m`, `0.25`, or `max(solo, vis)`).
    Measures luminance RMS contrast strictly on the accepted largest 4-connected component of `rgb_u8`.
    """
    if index_ob.ndim != 2 or z_depth.ndim != 2 or solo_index_ob.ndim != 2:
        raise ValueError(
            f"Layer V requires 2D passes: index_ob={index_ob.shape}, z_depth={z_depth.shape}, solo={solo_index_ob.shape}"
        )
    if index_ob.shape != z_depth.shape or index_ob.shape != solo_index_ob.shape:
        raise ValueError(
            f"Pass shape mismatch: index_ob={index_ob.shape}, z_depth={z_depth.shape}, solo={solo_index_ob.shape}"
        )
    if rgb_u8 is None or not isinstance(rgb_u8, np.ndarray) or rgb_u8.size == 0:
        raise ValueError(f"Layer V failed for {object_id!r}: missing decoded rgb_u8 observation")
    if rgb_u8.dtype != np.uint8 or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError(
            f"Layer V failed for {object_id!r}: rgb_u8 must be uint8 HxWx3, got dtype={rgb_u8.dtype}, shape={rgb_u8.shape}"
        )
    if rgb_u8.shape[:2] != index_ob.shape:
        raise ValueError(
            f"Layer V failed for {object_id!r}: rgb_u8 shape {rgb_u8.shape[:2]} != index_ob shape {index_ob.shape}"
        )

    h_px, w_px = index_ob.shape
    vis_mask = np.rint(index_ob).astype(np.int32) == pass_index
    solo_mask = np.rint(solo_index_ob).astype(np.int32) == pass_index
    vis_count = int(vis_mask.sum())
    solo_count = int(solo_mask.sum())

    if vis_count == 0:
        return ObjectVisibilityStats(
            object_id=object_id,
            pass_index=pass_index,
            visible_pixels=0,
            unoccluded_pixels_solo=solo_count,
            frame_area_fraction=0.0,
            post_resize_min_side_px=0.0,
            proj_u_center_norm=0.5,
            proj_x_min_norm=0.5,
            proj_x_max_norm=0.5,
            depth_q05_m=0.0,
            depth_q50_m=0.0,
            depth_q95_m=0.0,
            euclid_q05_m=0.0,
            euclid_q95_m=0.0,
            luminance_rms_contrast=0.0,
            front_back_landmarks_visible=False,
            largest_component_pixels=0,
            largest_component_min_side_px=0.0,
        )

    if vis_count > solo_count:
        raise ValueError(
            f"Layer V failed for {object_id!r}: visible_pixels ({vis_count}) exceeds unoccluded_pixels_solo ({solo_count})"
        )

    ys, xs = np.nonzero(vis_mask)
    x_min_px, x_max_px = int(xs.min()), int(xs.max())
    y_min_px, y_max_px = int(ys.min()), int(ys.max())
    box_w_px = float(x_max_px - x_min_px + 1)
    box_h_px = float(y_max_px - y_min_px + 1)

    scale_x = float(target_560_size[0]) / max(float(w_px), 1.0)
    scale_y = float(target_560_size[1]) / max(float(h_px), 1.0)
    raw_post_resize_min_side = min(box_w_px * scale_x, box_h_px * scale_y)

    # Compute largest 4-connected visible component directly on the pinned post-560-resize grid.
    resized_mask = _resize_mask_nearest(vis_mask, target_560_size)
    cc_pix, (cc_x0, cc_x1, cc_y0, cc_y1), cc_mask = largest_4connected_component_with_mask(resized_mask)
    cc_min_side_px = float(min(cc_x1 - cc_x0 + 1, cc_y1 - cc_y0 + 1)) if cc_pix > 0 else 0.0

    proj_x_min_norm = float(x_min_px) / max(float(w_px - 1), 1.0)
    proj_x_max_norm = float(x_max_px) / max(float(w_px - 1), 1.0)
    proj_u_center_norm = float(xs.mean()) / max(float(w_px - 1), 1.0)

    eroded = _binary_erode_3x3(vis_mask)
    sample_mask = eroded if int(eroded.sum()) >= 5 else vis_mask
    z_raw = z_depth[sample_mask].astype(np.float64)
    valid_z = np.isfinite(z_raw) & (z_raw > 0.0)
    z_vals = z_raw[valid_z]
    if z_vals.size == 0:
        raise ValueError(f"Layer V failed for {object_id!r}: missing or non-positive depth on visible pixels")

    _, _, _, _, tan_h, tan_v = camera_basis(cam_spec)
    sy, sx = np.nonzero(sample_mask)
    u_ndc = (2.0 * sx / max(float(w_px - 1), 1.0)) - 1.0
    v_ndc = 1.0 - (2.0 * sy / max(float(h_px - 1), 1.0))
    ray_scale = np.sqrt(1.0 + (u_ndc * tan_h) ** 2 + (v_ndc * tan_v) ** 2)
    euclid_vals = z_raw[valid_z] * ray_scale[valid_z]

    # Measure luminance RMS contrast strictly on the ACCEPTED connected component of decoded_rgb (zero re-encode!).
    if (rgb_u8.shape[1], rgb_u8.shape[0]) == target_560_size:
        rgb_560 = rgb_u8
    else:
        rgb_560 = np.asarray(
            Image.fromarray(rgb_u8, mode="RGB").resize(target_560_size, resample=Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
    luma = (
        0.2126 * rgb_560[:, :, 0].astype(np.float64)
        + 0.7152 * rgb_560[:, :, 1].astype(np.float64)
        + 0.0722 * rgb_560[:, :, 2].astype(np.float64)
    ) / 255.0
    if not np.any(cc_mask):
        contrast = 0.0
    else:
        fg_luma = luma[cc_mask]
        pad_px = max(12, int(round(0.25 * max(cc_x1 - cc_x0 + 1, cc_y1 - cc_y0 + 1))))
        ry0 = max(0, cc_y0 - pad_px)
        ry1 = min(target_560_size[1], cc_y1 + pad_px + 1)
        rx0 = max(0, cc_x0 - pad_px)
        rx1 = min(target_560_size[0], cc_x1 + pad_px + 1)
        local_bg = ~resized_mask[ry0:ry1, rx0:rx1]
        bg_vals = luma[ry0:ry1, rx0:rx1][local_bg]
        if bg_vals.size > 0:
            bg_mean = float(bg_vals.mean())
        elif np.any(~resized_mask):
            bg_mean = float(luma[~resized_mask].mean())
        else:
            bg_mean = float(fg_luma.mean())
        contrast = float(math.sqrt(float(np.mean((fg_luma - bg_mean) ** 2))))

    # Compute ACTUAL orientation landmark visibility (NO blind default=True!).
    if front_back_landmarks_visible is not None:
        landmarks_ok = bool(front_back_landmarks_visible)
    elif solo_count > 0:
        solo_ys, _ = np.nonzero(solo_mask)
        sy_min, sy_max = int(solo_ys.min()), int(solo_ys.max())
        sy_mid = sy_min + int(0.45 * (sy_max - sy_min + 1))
        upper_solo = int(solo_mask[sy_min : sy_mid + 1, :].sum())
        upper_vis = int(vis_mask[sy_min : sy_mid + 1, :].sum())
        lower_solo = int(solo_mask[sy_mid:, :].sum())
        lower_vis = int(vis_mask[sy_mid:, :].sum())
        upper_ratio = upper_vis / max(float(upper_solo), 1.0)
        lower_ratio = lower_vis / max(float(lower_solo), 1.0)
        landmarks_ok = (upper_ratio >= 0.60) and (lower_ratio >= 0.60) and (cc_min_side_px >= 28.0)
    else:
        landmarks_ok = False

    return ObjectVisibilityStats(
        object_id=object_id,
        pass_index=pass_index,
        visible_pixels=vis_count,
        unoccluded_pixels_solo=solo_count,
        frame_area_fraction=round(vis_count / float(w_px * h_px), 6),
        # Keep raw unrounded Layer-V contrast & post-resize min-side so threshold checks NEVER pass via rounding!
        post_resize_min_side_px=float(min(raw_post_resize_min_side, cc_min_side_px)),
        proj_u_center_norm=round(proj_u_center_norm, 5),
        proj_x_min_norm=round(proj_x_min_norm, 5),
        proj_x_max_norm=round(proj_x_max_norm, 5),
        depth_q05_m=round(float(np.quantile(z_vals, 0.05)), 4),
        depth_q50_m=round(float(np.quantile(z_vals, 0.50)), 4),
        depth_q95_m=round(float(np.quantile(z_vals, 0.95)), 4),
        euclid_q05_m=round(float(np.quantile(euclid_vals, 0.05)), 4),
        euclid_q95_m=round(float(np.quantile(euclid_vals, 0.95)), 4),
        luminance_rms_contrast=float(contrast),
        front_back_landmarks_visible=landmarks_ok,
        largest_component_pixels=cc_pix,
        largest_component_min_side_px=float(cc_min_side_px),
    )


def _non_overlapping_distractors(
    rng: random.Random,
    *,
    environment: EnvironmentKind,
    surface: SupportSurface,
    reserved_boxes: list[AABB3D],
    start_pass_index: int,
    partition: PartitionName = "train",
    protected_categories: frozenset[str] = frozenset(),
    manifest_clutter: tuple[PBRMeshAsset, ...] = (),
    asset_root: str = "",
    require_hidden_cert_safe: bool = False,
) -> tuple[list[ObjectPose3D], list[AssetRecord]]:
    """Place 3-min(7, eligible) unique zero-clone distractors at true 1.0x metric scale in natural desk clusters."""
    protected_keys: set[str] = set()
    for pcat in protected_categories:
        protected_keys.update(_canonical_referent_keys(pcat))

    eligible_pbr = [
        m
        for m in manifest_clutter
        if m.category_noun.strip().lower() not in protected_categories
        and not _referent_keys_overlap(_canonical_referent_keys(m.category_noun, m.referent), protected_keys)
        and (not require_hidden_cert_safe or m.is_hidden_cert_safe)
    ]
    if eligible_pbr and partition == "train":
        clean_clutter = [m for m in eligible_pbr if m.asset_id not in TRAIN_EXCLUDED_CLUTTER_ASSET_IDS]
        if not clean_clutter:
            raise ValueError("Train clutter PBR pool is empty after applying TRAIN_EXCLUDED_CLUTTER_ASSET_IDS")
        eligible_pbr = clean_clutter
    if eligible_pbr:
        on_theme_pbr = [m for m in eligible_pbr if not _is_indoor_off_theme_asset(m)]
        if on_theme_pbr:
            eligible_pbr = on_theme_pbr
    if manifest_clutter and require_hidden_cert_safe and not eligible_pbr:
        raise ValueError(f"No hidden-cert-safe clutter PBR assets available for partition={partition!r}")
    proc_pool = [
        aid
        for aid in (_INDOOR_DISTRACTOR_IDS if environment == "indoor" else _OUTDOOR_DISTRACTOR_IDS)
        if _PROCEDURAL_ASSET_CATALOG[aid][0].strip().lower() not in protected_categories
        and not _referent_keys_overlap(_canonical_referent_keys(_PROCEDURAL_ASSET_CATALOG[aid][0]), protected_keys)
    ]

    # Deduplicate eligible source pool by (asset_id, sha256) and shuffle ONCE — strictly WITHOUT replacement!
    unique_candidates: list[tuple[PBRMeshAsset | None, str | None]] = []
    if eligible_pbr:
        seen_shas: set[str] = set()
        seen_ids: set[str] = set()
        shuffled_pbr = list(eligible_pbr)
        rng.shuffle(shuffled_pbr)
        for m in shuffled_pbr:
            if m.asset_id in seen_ids or m.sha256.lower() in seen_shas:
                continue
            seen_ids.add(m.asset_id)
            seen_shas.add(m.sha256.lower())
            unique_candidates.append((m, None))
    else:
        shuffled_proc = list(dict.fromkeys(proc_pool))
        rng.shuffle(shuffled_proc)
        for aid in shuffled_proc:
            unique_candidates.append((None, aid))

    max_cap = INDOOR_DISTRACTOR_MAX if environment == "indoor" else OUTDOOR_DISTRACTOR_MAX
    min_cap = INDOOR_DISTRACTOR_MIN if environment == "indoor" else OUTDOOR_DISTRACTOR_MIN
    avail = len(unique_candidates)
    n_target = rng.randint(min(min_cap, avail), min(max_cap, avail)) if avail > 0 else 0
    clutter_tri_cap = CLUTTER_DECIMATE_TRI_CAP

    placed: list[ObjectPose3D] = []
    assets: list[AssetRecord] = []
    occupied = list(reserved_boxes)

    # Task-neutral desk cluster centers on left/right flanks for realistic inhabited-desk grouping
    cluster_anchors = [
        (surface.x_min + 0.24, rng.uniform(-0.18, 0.22)),
        (surface.x_max - 0.24, rng.uniform(-0.18, 0.22)),
    ]
    rng.shuffle(cluster_anchors)

    palette = (
        (0.32, 0.42, 0.54),
        (0.55, 0.44, 0.34),
        (0.28, 0.52, 0.38),
        (0.62, 0.34, 0.32),
        (0.46, 0.46, 0.48),
        (0.72, 0.62, 0.40),
    )

    for m_opt, proc_aid in unique_candidates:
        if len(placed) >= n_target:
            break
        mesh_path: str | None = None
        req_decim = False
        if m_opt is not None:
            rec = asset_record_from_pbr_mesh(m_opt, asset_root, tri_cap=clutter_tri_cap)
            label_str = m_opt.referent
            cat_noun = m_opt.category_noun
            mesh_path = rec.local_path
            req_decim = rec.requires_decimation
            dx, dy, dz = rec.bbox_extents_m
        else:
            assert proc_aid is not None
            rec = build_cc0_asset_record(proc_aid, partition=partition)
            label_str = rec.category.replace("_", " ")
            cat_noun = rec.category
            dx, dy, dz = rec.bbox_extents_m

        # True 1.0x metric scale — NO compensating miniature shrinking on retry!
        # Sample yaw BEFORE placement and reserve the exact yaw-rotated XY footprint so zero rotated
        # clutter props ever collide or overhang the desk edge!
        w_m, d_m, h_m = float(dx), float(dy), float(dz)
        yaw_deg = rng.uniform(-180.0, 180.0)
        yaw_rad = math.radians(yaw_deg)
        sin_y = math.sin(yaw_rad)
        cos_y = math.cos(yaw_rad)
        fwd_clut = (round(sin_y, 4), round(cos_y, 4), 0.0)
        f_norm = math.hypot(fwd_clut[0], fwd_clut[1]) or 1.0
        abs_c = abs(fwd_clut[1]) / f_norm
        abs_s = abs(fwd_clut[0]) / f_norm
        rot_w = w_m * abs_c + d_m * abs_s
        rot_d = w_m * abs_s + d_m * abs_c

        x_lo = surface.x_min + 0.5 * rot_w + 0.02
        x_hi = surface.x_max - 0.5 * rot_w - 0.02
        y_lo = surface.y_min + 0.5 * rot_d + 0.02
        y_hi = surface.y_max - 0.5 * rot_d - 0.02
        if x_lo >= x_hi or y_lo >= y_hi:
            continue

        placed_box: AABB3D | None = None
        chosen_xy = (0.0, 0.0)
        for try_idx in range(48):
            if try_idx < 24:
                ax, ay = cluster_anchors[len(placed) % len(cluster_anchors)]
                px = round(max(x_lo, min(x_hi, rng.gauss(ax, 0.16))), 4)
                py = round(max(y_lo, min(y_hi, rng.gauss(ay, 0.16))), 4)
            else:
                px = round(rng.uniform(x_lo, x_hi), 4)
                py = round(rng.uniform(y_lo, y_hi), 4)
            pz = round(surface.z_surface + 0.5 * h_m, 4)
            cand_box = AABB3D.from_center_extents((px, py, pz), (rot_w, rot_d, h_m))
            if not any(cand_box.expanded(0.010).intersects(occ, eps=0.0) for occ in occupied):
                placed_box = cand_box
                chosen_xy = (px, py)
                break
        if placed_box is None:
            continue

        idx = len(placed)
        clut_obj = ObjectPose3D(
            object_id=f"clutter_{idx:02d}",
            pass_index=start_pass_index + idx,
            asset_id=rec.asset_id,
            label=label_str,
            category=rec.category,
            position_world=(
                chosen_xy[0],
                chosen_xy[1],
                round(surface.z_surface + 0.5 * h_m, 4),
            ),
            forward_world=fwd_clut,
            width_m=round(w_m, 4),
            height_m=round(h_m, 4),
            depth_m=round(d_m, 4),
            is_clutter=True,
            color_rgb=rng.choice(palette),
            category_noun=cat_noun,
            mesh_local_path=mesh_path,
            requires_decimation=req_decim,
            decimate_target_tris=clutter_tri_cap if mesh_path else None,
            support_surface_z=surface.z_surface,
        )
        placed.append(clut_obj)
        assets.append(rec)
        occupied.append(clut_obj.aabb())
    return placed, assets


def _select_hero_for_scene(
    rng: random.Random,
    *,
    partition: PartitionName,
    manifest: V5AssetManifest | None,
    environment: EnvironmentKind = "indoor",
    compact_max_height: float | None = None,
    compact_max_xy: float | None = None,
    open_top_cavity: bool = False,
    require_intrinsic_front: bool = False,
    require_hidden_cert_safe: bool = False,
    exclude_asset_ids: set[str] | None = None,
    exclude_categories: set[str] | None = None,
    is_target_role: bool = False,
    allow_procedural_fallback: bool = False,
    tri_cap: int = HERO_DECIMATE_TRI_CAP,
) -> tuple[AssetRecord, str, str, tuple[float, float, float], str | None, bool, tuple[float, float, float]]:
    """Select a partition-scoped hero asset returning (AssetRecord, referent, category_noun, rgb, mesh_path, decim, fwd)."""
    excl_ids = set(exclude_asset_ids or ())
    if is_target_role and partition == "train":
        excl_ids.update(TRAIN_EXCLUDED_TARGET_HERO_IDS)
    excl_cats = {c.lower() for c in (exclude_categories or set())}

    def fits_compact_space(size: tuple[float, float, float]) -> bool:
        width, depth, height = size
        if open_top_cavity:
            # At the crate, the upper edge of the window casts a roughly 0.6:1 slope.
            # Allow one grid step of setback between the object and the inside front face.
            rim = _PROCEDURAL_ASSET_CATALOG["cc0_open_top_crate"][1][2] - ENCLOSURE_WALL_THICKNESS_M
            if height + 0.60 * (depth + 0.02) > rim:
                return False
        return (compact_max_height is None or height <= compact_max_height) and (
            compact_max_xy is None or max(width, depth) <= compact_max_xy
        )

    # CPU-proxy sRGB-equivalent fallback colors spanning distinct luminances (unused in Cycles, which loads glTF PBR).
    hero_palette = (
        (0.84, 0.24, 0.20),
        (0.16, 0.34, 0.78),
        (0.94, 0.56, 0.14),
        (0.20, 0.56, 0.28),
        (0.76, 0.28, 0.58),
    )

    if manifest is not None:
        p_heroes, _, _ = manifest.by_partition(partition)
        if partition == "train" and p_heroes:
            clean_heroes = [h for h in p_heroes if h.asset_id not in TRAIN_EXCLUDED_HERO_ASSET_IDS]
            if not clean_heroes and not allow_procedural_fallback:
                raise ValueError("Train hero PBR pool is empty after applying TRAIN_EXCLUDED_HERO_ASSET_IDS")
            if clean_heroes:
                p_heroes = tuple(clean_heroes)
        safe_heroes = [h for h in p_heroes if (not require_hidden_cert_safe or h.is_hidden_cert_safe)]
        if require_hidden_cert_safe and not safe_heroes:
            raise ValueError(f"No hidden-cert-safe hero PBR assets available for partition={partition!r}")
        excl_keys: set[str] = set()
        for ec in excl_cats:
            excl_keys.update(_canonical_referent_keys(ec))
        cands = [
            h
            for h in safe_heroes
            if h.asset_id not in excl_ids
            and h.category_noun.lower() not in excl_cats
            and not _referent_keys_overlap(_canonical_referent_keys(h.category_noun, h.referent), excl_keys)
            and (not require_intrinsic_front or h.has_intrinsic_front)
        ]
        if cands:
            on_theme_cands = [h for h in cands if not _is_indoor_off_theme_asset(h)]
            if on_theme_cands:
                cands = on_theme_cands
        if compact_max_height is not None or compact_max_xy is not None:
            compact = [h for h in cands if fits_compact_space(_effective_mesh_extents(h.asset_id, h.bbox_extents_m))]
            if compact:
                cands = compact
            elif compact_max_height is not None and cands:
                # Choose the naturally shortest physically compact hero rather than shrinking a tall object!
                min_h = min(_effective_mesh_extents(h.asset_id, h.bbox_extents_m)[2] for h in cands)
                cands = [h for h in cands if _effective_mesh_extents(h.asset_id, h.bbox_extents_m)[2] <= min_h + 0.03]
            elif compact_max_xy is not None and cands:
                # Choose the naturally narrowest physically compact hero rather than shrinking a wide object!
                min_xy = min(
                    max(
                        _effective_mesh_extents(h.asset_id, h.bbox_extents_m)[0],
                        _effective_mesh_extents(h.asset_id, h.bbox_extents_m)[1],
                    )
                    for h in cands
                )
                cands = [
                    h
                    for h in cands
                    if max(
                        _effective_mesh_extents(h.asset_id, h.bbox_extents_m)[0],
                        _effective_mesh_extents(h.asset_id, h.bbox_extents_m)[1],
                    )
                    <= min_xy + 0.03
                ]
        if not cands:
            cands = [h for h in safe_heroes if h.asset_id not in excl_ids]
        if not cands:
            raise ValueError(f"Exhausted eligible hero PBR assets for partition={partition!r}")
        picked = rng.choice(cands)
        rec = asset_record_from_pbr_mesh(picked, manifest.asset_root, tri_cap=tri_cap)
        # Preserve true 1.0x metric bbox_extents_m (NO compensating miniature shrinking!).
        return (
            rec,
            picked.referent,
            picked.category_noun,
            rng.choice(hero_palette),
            rec.local_path,
            rec.requires_decimation,
            rec.local_forward_axis,
        )

    proc_pool = list(_PROCEDURAL_TARGETS_BY_PARTITION[partition])
    if compact_max_height is not None or compact_max_xy is not None:
        compact_p = [t for t in proc_pool if fits_compact_space(_PROCEDURAL_ASSET_CATALOG[t[0]][1])]
        if compact_p:
            proc_pool = compact_p
    filtered = [
        t
        for t in proc_pool
        if _partition_scoped_id(t[0], partition) not in excl_ids
        and _PROCEDURAL_ASSET_CATALOG[t[0]][0].lower() not in excl_cats
    ]
    aid, referent, rgb = rng.choice(filtered or proc_pool)
    rec = build_cc0_asset_record(aid, partition=partition)
    return rec, referent, rec.category, rgb, None, False, (0.0, 1.0, 0.0)


def _select_hdri_for_scene(
    rng: random.Random,
    *,
    partition: PartitionName,
    environment: EnvironmentKind,
    manifest: V5AssetManifest | None,
) -> tuple[str | None, str | None, float]:
    """Select a partition- and environment-matched Poly Haven CC0 2K HDRI from `V5AssetManifest`."""
    yaw_deg = round(rng.uniform(0.0, 360.0), 2)
    if manifest is None:
        return f"procedural_env_{partition}_{environment}", None, yaw_deg
    _, _, p_hdris = manifest.by_partition(partition)
    env_hdris: list[HDRIAsset] = [h for h in p_hdris if h.environment == environment]
    chosen = rng.choice(env_hdris or list(p_hdris))
    return chosen.hdri_id, str(Path(manifest.asset_root) / chosen.local_path), yaw_deg


def _fixed_search_region_for_surface(surface: SupportSurface, occ_x: float) -> AABB3D:
    """Image-identifiable search region centered on the visible tabletop workspace (decoupled from sub_bucket!)."""
    x_lo = max(surface.x_min + 0.14, occ_x - 0.34)
    x_hi = min(surface.x_max - 0.14, occ_x + 0.34)
    return AABB3D(
        round(x_lo, 4),
        round(surface.y_min + 0.14, 4),
        round(surface.z_surface - 0.02, 4),
        round(x_hi, 4),
        round(surface.y_max - 0.06, 4),
        round(surface.z_surface + 0.02, 4),
    )


def _find_non_resolving_t2_camera(
    scaffold: SceneScaffold,
    cam1: CameraSpec,
    query: QuerySpec,
    hidden_arch: HiddenArchetype | None,
    rng: random.Random,
    *,
    require_matched_baseline: bool = True,
) -> tuple[CameraSpec | None, float, dict[str, Any] | None]:
    """Find a target-free T2 `still_hidden` View 2 camera with measured `35°-45°` baseline and valid Photo-2 `Next`.

    P0 invariant: ZERO `target_box` parameter — camera & action selection depends strictly on the target-deleted
    `scaffold` and `query`; the target is placed/validated afterward inside `H_joint`. Enforces the exact
    `[35°, 45°]` horizontal separation band on BOTH standard T2 `still_hidden` AND Bundle D (no `22°` label leak!).
    """
    c_o = query.occluder_centroid if query.occluder_centroid is not None else scaffold.occluder_box.center
    target_baselines = [round(rng.uniform(37.5, 43.0), 1), 42.0, 40.0, 38.5, 36.5, 44.0, 35.5]
    preferred_dirs: list[str]
    if hidden_arch == "side_blocker_right":
        preferred_dirs = ["right"]
    elif hidden_arch == "side_blocker_left":
        preferred_dirs = ["left"]
    else:
        preferred_dirs = ["left", "right"] if rng.random() < 0.5 else ["right", "left"]

    # Try matched 35-45 deg baselines, verifying BOTH feasibility AND actual measured horizontal angle!
    for deg in target_baselines:
        for direction in preferred_dirs:
            roll2 = sample_symmetric_camera_roll(rng)
            cand = canonical_pose(direction, cam1, c_o, orbit_deg=deg, roll_deg=roll2)
            if not feasible(cand, scaffold):
                continue
            meas_deg = measured_horizontal_separation_deg(cam1, cand, c_o)
            if not (T2_BASELINE_MIN_DEG <= meas_deg <= T2_BASELINE_MAX_DEG):
                continue
            if compute_hidden_grid(scaffold, cand, query, prior_cams=(cam1,)):
                nv2 = next_view_label(scaffold, cand, query, prior_cams=(cam1,))
                if nv2 is not None and nv2["Evidence"] == "hidden" and nv2["Next"] != "none":
                    return cand, meas_deg, nv2

    if require_matched_baseline:
        return None, 0.0, None
    return None, 0.0, None


def _family_index_from_id(family_id: str) -> int:
    """Extract deterministic integer suffix from a canonical `fam_*_NNNNN` ID for symmetric tie-breaking."""
    tail = family_id.rsplit("_", 1)[-1]
    return int(tail) if tail.isdigit() else sum(ord(ch) for ch in family_id)


def _visible_target_side_sign(
    arch: HiddenArchetype | None,
    occ_x: float,
    *,
    tie_seed: int = 0,
) -> float:
    """Deterministic open-side sign (-1 left, +1 right) independent of target & sub_bucket.

    Symmetric layouts balance left/right by `tie_seed` rather than `occ_x` sign so occluder shift does not
    predict T1 camera left/right answers. Only falls back away from extreme off-center edges (`|occ_x| > 0.26`).
    """
    if arch == "side_blocker_right":
        return -1.0
    if arch == "side_blocker_left":
        return 1.0
    if abs(occ_x) > 0.26:
        return 1.0 if occ_x < 0.0 else -1.0
    return 1.0 if ((tie_seed // 2) % 2 == 0) else -1.0


def _sliver_reference_edge_x(
    occ_obj: ObjectPose3D,
    scene_objects: tuple[ObjectPose3D, ...] | list[ObjectPose3D],
    cam1: CameraSpec,
    arch: HiddenArchetype | None,
    sign: float,
    tgt_y: float,
) -> float:
    """Project the active occluding vertical edge ray from `cam1` onto depth plane `y = tgt_y`."""
    ref_box = occ_obj.aabb()
    if arch == "booth_flanks_open_rear":
        flank_id = "booth_flank_0" if sign < 0.0 else "booth_flank_1"
        flank_obj = next((o for o in scene_objects if o.object_id == flank_id), None)
        if flank_obj is not None:
            ref_box = flank_obj.aabb()
    edge_world_x = ref_box.x_max if sign > 0.0 else ref_box.x_min
    ref_ys = (ref_box.y_min,) if tgt_y <= ref_box.y_max + 1.0e-4 else (ref_box.y_min, ref_box.y_max)
    dy_tgt = max(tgt_y - cam1.position_world[1], 0.25)
    proj_xs = [
        cam1.position_world[0]
        + (edge_world_x - cam1.position_world[0]) * (dy_tgt / max(ry - cam1.position_world[1], 0.15))
        for ry in ref_ys
    ]
    return max(proj_xs) if sign > 0.0 else min(proj_xs)


def generate_scene_blueprint(
    family_index: int,
    *,
    seed: int = 42,
    task_family: TaskFamily | None = None,
    sub_bucket: str | None = None,
    environment: EnvironmentKind | None = None,
    subject_kind: SubjectKind = "oriented_furniture",
    force_opaque_enclosure: bool | None = None,
    force_hidden_archetype: HiddenArchetype | None = None,
    force_directed_anchor: bool | None = None,
    task_mix: dict[str, float] | None = None,
    env_mix: dict[str, float] | None = None,
    partition: PartitionName = "train",
    manifest: V5AssetManifest | None = None,
    randomize_pose: bool = True,
    exclude_target_asset_ids: set[str] | None = None,
    compact_max_height_override: float | None = None,
    compact_max_xy_override: float | None = None,
    _use_shared_t2_pair: bool = True,
) -> SceneBlueprint:
    """Generate a deterministic, partition-scoped, Layer-L validated TRACE-Factory v5 SceneBlueprint."""
    part_salt = {"train": 0, "val": 10_000_019, "sealed_test": 20_000_033}[partition]
    fam_seed = seed * 100_003 + family_index * 7919 + part_salt
    rng = random.Random(fam_seed)

    env_choice: EnvironmentKind = (
        environment if environment is not None else _weighted_choice(rng, env_mix or ACTIVE_ENVIRONMENT_MIX)
    )  # type: ignore[assignment]
    tf_choice: TaskFamily = (
        task_family
        if task_family is not None
        else (
            _weighted_choice(rng, task_mix)
            if task_mix is not None
            else STRATIFIED_TASK_SCHEDULE[family_index % len(STRATIFIED_TASK_SCHEDULE)]
        )
    )  # type: ignore[assignment]

    if sub_bucket is None:
        if tf_choice == "T1":
            sb_choice = _weighted_choice(rng, T1_SUB_BUCKET_MIX)
        elif tf_choice == "T2":
            sb_choice = _weighted_choice(rng, T2_SUB_BUCKET_MIX)
        else:
            sb_choice = _weighted_choice(rng, T3_SUB_BUCKET_MIX)
    else:
        sb_choice = sub_bucket

    family_id = f"fam_{family_index:05d}" if partition == "train" else f"fam_{partition}_{family_index:05d}"
    scene_id = f"{family_id}_{tf_choice.lower()}_{sb_choice}"

    is_hidden_bucket = tf_choice in ("T1", "T2") and sb_choice in (
        "hidden",
        "reveals",
        "reveals_order_swap",
        "still_hidden",
    )
    is_visible_arch_bucket = tf_choice in ("T1", "T2") and sb_choice in (
        "clear_visible",
        "messy_visible",
        "consistent",
    )
    use_opaque_crate_occ = (
        bool(force_opaque_enclosure)
        if force_opaque_enclosure is not None
        else (
            env_choice == "indoor"
            and tf_choice == "T1"
            and sb_choice in ("hidden", "clear_visible", "messy_visible")
            and force_hidden_archetype is None
            and rng.random() < OPAQUE_ENCLOSURE_PROB
        )
    )
    # Only a target actually sealed inside the 6-walled crate receives `is_opaque_enclosure=True` (`O-Exact`).
    # Even with `force_opaque_enclosure=True`, visible buckets place the target outside on the desk!
    is_enclosure = bool(use_opaque_crate_occ and is_hidden_bucket)

    hidden_arch: HiddenArchetype | None = None
    if (is_hidden_bucket or is_visible_arch_bucket) and not use_opaque_crate_occ:
        if force_hidden_archetype is not None:
            hidden_arch = force_hidden_archetype
        elif tf_choice == "T2":
            # T2 matches `side_blocker_right/left` identically across reveals / order_swap / still_hidden / consistent!
            hidden_arch = "side_blocker_right" if (family_index % 2 == 0) else "side_blocker_left"
        else:
            # T1 matches the exact same stratified occluder schedule across hidden / clear_visible / messy_visible
            # (cyclic +1 phase on messy_visible preserves identical 30/30/15/10/10/5 marginal archetype frequencies!).
            sched_off = 1 if sb_choice == "messy_visible" else 0
            hidden_arch = STRATIFIED_HIDDEN_SCHEDULE[(family_index + sched_off) % len(STRATIFIED_HIDDEN_SCHEDULE)]

    # Gate-2 CRIT-2 (#483): Apply matched rear-parked monitor + centered camera orbit to ~40% of natural
    # T1 clear_visible monitor scenes (zero side-cabinet, exact same pose/orbit distribution as T1 absent!)
    # so rear-flush monitor placement cannot serve as a shortcut cue for `absent` vs `visible`.
    use_rear_parked_monitor_cv = (
        tf_choice == "T1"
        and sb_choice == "clear_visible"
        and not use_opaque_crate_occ
        and force_hidden_archetype is None
        and hidden_arch in ("side_blocker_right", "side_blocker_left", "booth_flanks_open_rear")
        and (family_index % 5 in (1, 3))
    )
    if use_rear_parked_monitor_cv:
        hidden_arch = None

    hdri_id, hdri_local_path, hdri_yaw_deg = _select_hdri_for_scene(
        rng, partition=partition, environment=env_choice, manifest=manifest
    )
    surface_textures = _select_surface_textures_for_scene(rng, partition=partition, manifest=manifest)

    # Room bounds & horizontal support surface (uses verify_splits.py allowlisted shared surface IDs!)
    z_table = 0.75
    needs_open_rear = hidden_arch in ("booth_flanks_open_rear", "open_back_enclosure") or tf_choice in ("T2", "T3")
    if env_choice == "indoor":
        if needs_open_rear:
            wall_behind = False
        elif hidden_arch in ("side_blocker_right", "side_blocker_left", "wide_low_divider", "open_top_enclosure"):
            wall_behind = True
        else:
            wall_behind = rng.random() < 0.50
        y_max_room = 0.72 if wall_behind else 2.85
        room_bounds = AABB3D(-2.65, -2.65, 0.0, 2.65, y_max_room, 2.75)
        surface = SupportSurface("desk_top", -0.95, 0.95, -0.48, 0.48, z_table, region_tag="desk")
        table_asset = build_cc0_asset_record("support_desk_plane", partition=partition)
        visible_walls = (AABB3D(-2.65, y_max_room - 0.08, 0.0, 2.65, y_max_room, 2.75),) if wall_behind else ()
    else:
        outdoor_wall = not needs_open_rear and hidden_arch in (
            "side_blocker_right",
            "side_blocker_left",
            "wide_low_divider",
            "open_top_enclosure",
        )
        y_max_room = 0.74 if outdoor_wall else 4.00
        room_bounds = AABB3D(-4.00, -4.00, 0.0, 4.00, y_max_room, 4.50)
        surface = SupportSurface("courtyard_table", -0.90, 0.90, -0.48, 0.48, z_table, region_tag="table")
        table_asset = build_cc0_asset_record("table_plane", partition=partition)
        visible_walls = (AABB3D(-4.00, y_max_room - 0.08, 0.0, 4.00, y_max_room, 2.40),) if outdoor_wall else ()

    table_obj = ObjectPose3D(
        object_id="support_table",
        pass_index=1,
        asset_id=table_asset.asset_id,
        label="desk" if env_choice == "indoor" else "table",
        category=table_asset.category,
        position_world=(0.0, 0.0, 0.5 * z_table),
        forward_world=(0.0, 1.0, 0.0),
        width_m=surface.x_max - surface.x_min,
        depth_m=surface.y_max - surface.y_min,
        height_m=z_table,
        color_rgb=(0.76, 0.68, 0.56) if env_choice == "indoor" else (0.72, 0.70, 0.66),
    )

    focal_mm, sampled_pitch_deg, roll_deg = sample_smartphone_optics(rng)
    # P1 Clean Smartphone Framing (#224): pinned 28 mm eq lens (36 mm sensor), 1344x960, DoF off, natural roll [-2, +2].
    focal_mm = 28.0

    is_matched_t1_t2 = is_hidden_bucket or is_visible_arch_bucket
    compact_limit = (
        0.105  # Leave headroom under the front wall for the angled window light.
        if hidden_arch == "open_top_enclosure"
        else (
            0.115
            if hidden_arch == "wide_low_divider"
            else (
                0.22
                if (use_opaque_crate_occ or hidden_arch == "open_back_enclosure")
                else (
                    0.24 if (is_matched_t1_t2 and hidden_arch in ("side_blocker_right", "side_blocker_left")) else None
                )
            )
        )
    )
    compact_xy_limit = (
        0.22
        if (
            use_opaque_crate_occ
            or hidden_arch == "open_back_enclosure"
            or (is_matched_t1_t2 and hidden_arch in ("side_blocker_right", "side_blocker_left"))
        )
        else (0.24 if hidden_arch == "open_top_enclosure" else (0.19 if hidden_arch == "wide_low_divider" else None))
    )
    if compact_max_height_override is not None:
        compact_limit = compact_max_height_override
    if compact_max_xy_override is not None:
        compact_xy_limit = compact_max_xy_override
    target_asset, target_referent, target_cat_noun, target_rgb, target_mesh, target_decim, target_fwd = (
        _select_hero_for_scene(
            rng,
            partition=partition,
            manifest=manifest,
            environment=env_choice,
            compact_max_height=compact_limit,
            compact_max_xy=compact_xy_limit,
            open_top_cavity=hidden_arch == "open_top_enclosure" and env_choice == "indoor",
            require_hidden_cert_safe=is_matched_t1_t2,
            exclude_asset_ids=exclude_target_asset_ids,
            is_target_role=True,
        )
    )
    # P0 Photorealism Upgrade: preserve true 1.0x metric dimensions without compensating miniature clamps!
    tdx = round(float(target_asset.bbox_extents_m[0]), 4)
    tdy = round(float(target_asset.bbox_extents_m[1]), 4)
    tdz = round(float(target_asset.bbox_extents_m[2]), 4)
    # Use the same front-of-desk orientation for a clock in every world, including its hidden controls.
    target_facing = (0.0, -1.0, 0.0) if target_cat_noun == "clock" else (0.0, 1.0, 0.0)
    if target_asset.sha256 == ALARM_CLOCK_GLTF_SHA256:
        # The dial of this imported mesh faces local -Y. Its catalog +Y points at the battery door.
        target_fwd = (0.0, -1.0, 0.0)

    assets: list[AssetRecord] = [table_asset, target_asset]
    objects: list[ObjectPose3D] = [table_obj]
    reserved_boxes: list[AABB3D] = []

    # Partition-disjoint co-visible landmarks (NEVER shared fixed lamp/speaker across partitions!)
    used_hero_ids = {target_asset.asset_id}
    used_hero_cats = {target_cat_noun, target_referent}
    if tf_choice == "T3" and sb_choice == "side_on" and subject_kind == "oriented_furniture":
        lm_specs = [
            ("landmark_left", 2, (0.08, 0.36)),
            ("landmark_right", 3, (0.68, 0.34)),
        ]
    else:
        lm_x = 0.52 if hidden_arch is None else (0.75 if tf_choice == "T2" else 0.64)
        lm_y = 0.34 if hidden_arch is None else 0.36
        lm_specs = [
            ("landmark_left", 2, (-lm_x, lm_y)),
            ("landmark_right", 3, (lm_x, lm_y)),
        ]
    lm_ids: list[str] = []
    for lm_oid, lm_pass, (lx, ly) in lm_specs:
        if manifest is not None:
            lm_rec, lm_ref, lm_cat, lm_rgb, lm_mesh, lm_dec, lm_fwd = _select_hero_for_scene(
                rng,
                partition=partition,
                manifest=manifest,
                environment=env_choice,
                require_hidden_cert_safe=is_matched_t1_t2,
                exclude_asset_ids=used_hero_ids,
                exclude_categories=used_hero_cats,
                tri_cap=LANDMARK_DECIMATE_TRI_CAP,
            )
            used_hero_ids.add(lm_rec.asset_id)
            used_hero_cats.add(lm_cat)
            lw, ld, lh = (
                float(lm_rec.bbox_extents_m[0]),
                float(lm_rec.bbox_extents_m[1]),
                float(lm_rec.bbox_extents_m[2]),
            )
        else:
            base_lm = "cc0_desk_lamp" if lm_pass == 2 else "cc0_speaker_small"
            lm_rec = build_cc0_asset_record(base_lm, partition=partition)
            lm_ref = "desk lamp" if lm_pass == 2 else "black speaker"
            lm_cat = lm_rec.category
            lm_rgb = (0.20, 0.22, 0.25) if lm_pass == 2 else (0.14, 0.16, 0.19)
            lm_mesh, lm_dec, lm_fwd = None, False, (0.0, 1.0, 0.0)
            lw, ld, lh = lm_rec.bbox_extents_m
            used_hero_cats.add(lm_cat)
        assets.append(lm_rec)
        lm_obj = ObjectPose3D(
            object_id=lm_oid,
            pass_index=lm_pass,
            asset_id=lm_rec.asset_id,
            label=lm_ref,
            category=lm_rec.category,
            position_world=(lx, ly, round(z_table + 0.5 * lh, 4)),
            forward_world=(0.0, 1.0, 0.0),
            width_m=round(lw, 4),
            depth_m=round(ld, 4),
            height_m=round(lh, 4),
            color_rgb=lm_rgb,
            category_noun=lm_cat,
            mesh_local_path=lm_mesh,
            requires_decimation=lm_dec,
            decimate_target_tris=LANDMARK_DECIMATE_TRI_CAP if lm_mesh else None,
            local_forward_axis=lm_fwd,
            support_surface_z=z_table,
        )
        objects.append(lm_obj)
        reserved_boxes.append(lm_obj.aabb().expanded(0.05))
        lm_ids.append(lm_oid)

    ref_frame: ReferenceFrame = "camera"
    subject_obj: ObjectPose3D | None = None
    directed_anchor_obj: ObjectPose3D | None = None
    occluder_obj: ObjectPose3D | None = None
    counterfactual_pos: tuple[float, float, float] | None = None
    cameras: list[CameraSpec] = []
    q_region_override: AABB3D | None = None
    extra_support_surfaces: list[SupportSurface] = []
    enclosure_wall_aabbs: tuple[AABB3D, ...] = ()
    structural_landmark_ids: list[str] = []
    is_directed_anchor = False
    t2_baseline_deg = 0.0
    t2_flip_pair: bool | None = None

    # P0-5: Randomized camera azimuth [-35, +35], distance [0.85, 1.85], elevation [8, 38], off-center occluder [-0.35, +0.35]
    if tf_choice == "T3":
        is_directed_anchor = (
            bool(force_directed_anchor)
            if force_directed_anchor is not None
            else (rng.random() < T3_DIRECTED_ANCHOR_SHARE)
        )
        ref_frame = "subject" if is_directed_anchor else _weighted_choice(rng, T3_FRAME_MIX)  # type: ignore[assignment]

        if is_directed_anchor:
            # P0-8: Two distinct tabletop heroes (subject + facing anchor) with >= 0.35m separation!
            sub_rec, sub_ref, sub_cat, sub_rgb, sub_mesh, sub_dec, sub_fwd = _select_hero_for_scene(
                rng,
                partition=partition,
                manifest=manifest,
                environment=env_choice,
                exclude_asset_ids=used_hero_ids,
                exclude_categories=used_hero_cats,
            )
            used_hero_ids.add(sub_rec.asset_id)
            used_hero_cats.add(sub_cat)
            anc_rec, anc_ref, anc_cat, anc_rgb, anc_mesh, anc_dec, anc_fwd = _select_hero_for_scene(
                rng,
                partition=partition,
                manifest=manifest,
                environment=env_choice,
                exclude_asset_ids=used_hero_ids,
                exclude_categories=used_hero_cats,
            )
            used_hero_ids.add(anc_rec.asset_id)
            used_hero_cats.add(anc_cat)
            assets.extend([sub_rec, anc_rec])

            sw = round(float(sub_rec.bbox_extents_m[0]), 4)
            sd = round(float(sub_rec.bbox_extents_m[1]), 4)
            sh = round(float(sub_rec.bbox_extents_m[2]), 4)
            aw = round(float(anc_rec.bbox_extents_m[0]), 4)
            ad = round(float(anc_rec.bbox_extents_m[1]), 4)
            ah = round(float(anc_rec.bbox_extents_m[2]), 4)

            # Balance observer == camera vs observer != camera with slight X stagger so neither occludes the other!
            dir_mode = sb_choice if sb_choice in ("facing_camera", "facing_away", "side_on") else "facing_camera"
            if dir_mode == "facing_camera":
                sub_xy, anc_xy = (-0.14, 0.24), (0.14, -0.20)
            elif dir_mode == "facing_away":
                sub_xy, anc_xy = (0.14, -0.20), (-0.14, 0.24)
            else:
                x_dir = 1.0 if rng.random() < 0.5 else -1.0
                sub_xy, anc_xy = (-0.24 * x_dir, 0.04), (0.24 * x_dir, 0.04)

            subject_obj = ObjectPose3D(
                object_id="subject_anchor",
                pass_index=4,
                asset_id=sub_rec.asset_id,
                label=sub_ref,
                category=sub_rec.category,
                position_world=(sub_xy[0], sub_xy[1], round(z_table + 0.5 * sh, 4)),
                forward_world=(0.0, 1.0, 0.0),
                width_m=sw,
                depth_m=sd,
                height_m=sh,
                has_intrinsic_front=False,
                color_rgb=sub_rgb,
                category_noun=sub_cat,
                mesh_local_path=sub_mesh,
                requires_decimation=sub_dec,
                decimate_target_tris=HERO_DECIMATE_TRI_CAP if sub_mesh else None,
                local_forward_axis=sub_fwd,
                support_surface_z=z_table,
            )
            directed_anchor_obj = ObjectPose3D(
                object_id="facing_anchor",
                pass_index=6,
                asset_id=anc_rec.asset_id,
                label=anc_ref,
                category=anc_rec.category,
                position_world=(anc_xy[0], anc_xy[1], round(z_table + 0.5 * ah, 4)),
                forward_world=(0.0, 1.0, 0.0),
                width_m=aw,
                depth_m=ad,
                height_m=ah,
                has_intrinsic_front=False,
                color_rgb=anc_rgb,
                category_noun=anc_cat,
                mesh_local_path=anc_mesh,
                requires_decimation=anc_dec,
                decimate_target_tris=HERO_DECIMATE_TRI_CAP if anc_mesh else None,
                local_forward_axis=anc_fwd,
                support_surface_z=z_table,
            )
            objects.extend([subject_obj, directed_anchor_obj])
            reserved_boxes.extend([subject_obj.aabb().expanded(0.06), directed_anchor_obj.aabb().expanded(0.06)])

            side_sign = -1.0 if rng.random() < 0.5 else 1.0
            if dir_mode == "side_on":
                tgt_pos = (round(0.02, 4), round(side_sign * 0.30, 4), round(z_table + 0.5 * tdz, 4))
            else:
                tgt_pos = (round(side_sign * rng.uniform(0.42, 0.50), 4), 0.02, round(z_table + 0.5 * tdz, 4))
            anchor_id = directed_anchor_obj.object_id
        else:
            sub_asset_id = "cc0_chair_oriented" if subject_kind == "oriented_furniture" else "cc0_torso_articulated"
            sub_asset = build_cc0_asset_record(sub_asset_id, partition=partition)
            assets.append(sub_asset)
            used_hero_cats.add(sub_asset.category)

            if sb_choice == "facing_camera":
                fwd_vec = (0.0, -1.0, 0.0)
            elif sb_choice == "facing_away":
                fwd_vec = (0.0, 1.0, 0.0)
            else:  # side_on
                fwd_vec = (1.0, 0.0, 0.0) if rng.random() < 0.5 else (-1.0, 0.0, 0.0)

            is_floor_chair = subject_kind == "oriented_furniture"
            if is_floor_chair:
                # P0 Photorealism Bug Fix: life-size wooden desk chair MUST rest on z=0.0 floor (NEVER on z_table!),
                # clear of the desk edges so it has 0 penetrations and full unobstructed visibility!
                sub_support_z = 0.0
                sub_z = round(0.5 * sub_asset.bbox_extents_m[2], 4)
                if sb_choice == "side_on":
                    # Park beside the left edge of the desk (~12 cm air gap from x_min=-0.95) so chair isn't pressed flush
                    # and supports BOTH 'left' (y=+0.34) and 'right' (y=-0.34) targets on the desk with zero shortcut (#345)!
                    sub_x = -1.32
                    sub_y = 0.0
                else:
                    # Pull floor chair ~10 cm clearer of front desk edge (~15 cm air gap from y_min=-0.48, #345).
                    sub_x = 0.0
                    sub_y = -0.88
            else:
                sub_support_z = z_table
                sub_x = 0.0
                sub_y = 0.0 if sb_choice == "side_on" else 0.08
                sub_z = round(z_table + 0.5 * sub_asset.bbox_extents_m[2], 4)

            subject_obj = ObjectPose3D(
                object_id="subject_anchor",
                pass_index=4,
                asset_id=sub_asset.asset_id,
                label="desk chair" if is_floor_chair else "person",
                category=sub_asset.category,
                position_world=(sub_x, sub_y, sub_z),
                forward_world=fwd_vec,
                width_m=sub_asset.bbox_extents_m[0],
                depth_m=sub_asset.bbox_extents_m[1],
                height_m=sub_asset.bbox_extents_m[2],
                head_torso_yaw_deg=round(rng.uniform(-4.0, 4.0), 2),
                has_intrinsic_front=True,
                color_rgb=(0.14, 0.10, 0.07) if is_floor_chair else (0.10, 0.11, 0.13),
                category_noun=sub_asset.category,
                support_surface_z=sub_support_z,
            )
            objects.append(subject_obj)
            reserved_boxes.append(subject_obj.aabb().expanded(0.06))

            side_sign = -1.0 if rng.random() < 0.5 else 1.0
            if is_floor_chair:
                if sb_choice == "side_on":
                    y_sign = -1.0 if rng.random() < 0.5 else 1.0
                    tgt_pos = (
                        round(rng.uniform(-0.74, -0.68), 4),
                        round(y_sign * 0.34, 4),
                        round(z_table + 0.5 * tdz, 4),
                    )
                else:
                    tgt_pos = (
                        round(side_sign * rng.uniform(0.66, 0.74), 4),
                        -0.26,
                        round(z_table + 0.5 * tdz, 4),
                    )
            else:
                if sb_choice == "side_on":
                    y_sign = -1.0 if rng.random() < 0.5 else 1.0
                    tgt_y = round(sub_y + y_sign * 0.34, 4)
                else:
                    tgt_y = -0.06
                x_lo, x_hi = (0.54, 0.64) if focal_mm < 22.0 else (0.38, 0.48)
                tgt_pos = (round(side_sign * rng.uniform(x_lo, x_hi), 4), tgt_y, round(z_table + 0.5 * tdz, 4))
            anchor_id = subject_obj.object_id

        target_obj = ObjectPose3D(
            object_id="target_obj",
            pass_index=5,
            asset_id=target_asset.asset_id,
            label=target_referent,
            category=target_asset.category,
            position_world=tgt_pos,
            forward_world=target_facing,
            width_m=tdx,
            depth_m=tdy,
            height_m=tdz,
            is_target=True,
            color_rgb=target_rgb,
            category_noun=target_cat_noun,
            mesh_local_path=target_mesh,
            requires_decimation=target_decim,
            decimate_target_tris=HERO_DECIMATE_TRI_CAP if target_mesh else None,
            local_forward_axis=target_fwd,
            support_surface_z=z_table,
        )
        objects.append(target_obj)
        reserved_boxes.append(target_obj.aabb().expanded(0.08))
        reserved_boxes.append(
            AABB3D(
                tgt_pos[0] - 0.16,
                surface.y_min,
                z_table,
                tgt_pos[0] + 0.16,
                tgt_pos[1] + 0.14,
                z_table + 0.50,
            )
        )
        reserved_boxes.append(AABB3D(-0.52, -0.45, z_table, 0.52, 0.44, z_table + 0.50))

        if (not is_directed_anchor) and subject_kind == "oriented_furniture":
            if sb_choice == "side_on":
                az_deg = rng.uniform(-4.0, 4.0) if randomize_pose else 0.0
                dist_m = rng.uniform(1.62, 1.72) if randomize_pose else 1.66
                look_at = (-0.54, 0.02, 0.72)
                t3_pitch = round(rng.uniform(-31.0, -27.0) if randomize_pose else -29.0, 2)
            else:
                az_deg = rng.uniform(-3.0, 3.0) if randomize_pose else 0.0
                # P1 Chair Framing (#224/#345): standing eye-level smartphone angle framing ALL 4 legs + crest in BOTH yaws
                # (with chair pulled 10 cm clearer of desk edge) while keeping desk_frac >= 0.15, room_frac >= 0.10!
                dist_m = rng.uniform(1.48, 1.54) if randomize_pose else 1.51
                look_at = (0.0, -0.41, 0.42)
                t3_pitch = round(rng.uniform(-44.0, -42.0) if randomize_pose else -43.0, 2)
        else:
            az_deg = rng.uniform(-16.0, 16.0) if randomize_pose else 0.0
            dist_m = rng.uniform(1.26, 1.52) if randomize_pose else 1.46
            look_at = (0.0, 0.02, round(z_table + (0.14 if is_directed_anchor else 0.28), 4))
            t3_pitch = round(max(-26.0, min(-15.0, sampled_pitch_deg)), 2)
        cam_xy = _clamp_cam_xy_in_room(
            _camera_xy_from_azimuth_dist((look_at[0], look_at[1]), az_deg, dist_m), room_bounds
        )
        cam_z = _cam_z_from_pitch(cam_xy, look_at, t3_pitch)
        cam_pos_t3 = _enforce_min_camera_distance((cam_xy[0], cam_xy[1], cam_z), look_at, room_bounds)
        cam1 = CameraSpec(
            view_id="view1",
            position_world=cam_pos_t3,
            look_at_world=look_at,
            focal_length_mm_eq=focal_mm,
            pitch_deg=camera_pitch_deg(cam_pos_t3, look_at),
            roll_deg=roll_deg,
            width_px=DEFAULT_WIDTH_PX,
            height_px=DEFAULT_HEIGHT_PX,
        )
        cameras.append(cam1)
        occ_box = subject_obj.aabb()
        occ_id = subject_obj.object_id
    else:
        # T1 or T2: occlusion / sliver / clear / absent workspace
        if use_opaque_crate_occ:
            occ_asset_id = "cc0_opaque_crate"
        elif hidden_arch == "open_top_enclosure":
            occ_asset_id = "cc0_open_top_crate"
        elif hidden_arch == "open_back_enclosure":
            occ_asset_id = "cc0_open_back_crate"
        elif hidden_arch == "wide_low_divider":
            occ_asset_id = "cc0_desk_divider"
        else:
            occ_asset_id = "cc0_monitor_27"

        occ_asset = build_cc0_asset_record(occ_asset_id, partition=partition)
        assets.append(occ_asset)
        odx, ody, odz = occ_asset.bbox_extents_m
        used_hero_cats.add(occ_asset.category)

        is_rear_parked_monitor = (sb_choice == "absent") or use_rear_parked_monitor_cv
        # P0-5: Off-center occluder x in [-0.35, +0.35] (bounded safely for wide dividers/cabinets)
        if not randomize_pose or use_opaque_crate_occ or is_rear_parked_monitor:
            occ_x = 0.0
        elif hidden_arch in ("wide_low_divider",):
            occ_x = round(rng.uniform(-0.14, 0.14), 4)
        elif hidden_arch in ("side_blocker_right",):
            occ_x = round(rng.uniform(-0.22, 0.04), 4)
        elif hidden_arch in ("side_blocker_left",):
            occ_x = round(rng.uniform(-0.04, 0.22), 4)
        else:
            occ_x = round(rng.uniform(-0.30, 0.30), 4)

        parked_side = -1.0
        if is_rear_parked_monitor:
            # p4e (#477) + Gate-2 CRIT-2 (#483): Park monitor flush near rear desk edge (1.5 cm gap -> zero hidden pocket)
            # with randomized left/right side & jittered |x| in [0.36, 0.50], shared identically by T1 absent and
            # ~40% of T1 clear_visible monitor scenes so rear-parked monitor cannot leak `absent`!
            abs_y = round(surface.y_max - 0.5 * ody - 0.015, 4)
            if randomize_pose:
                parked_side = rng.choice([-1.0, 1.0])
                abs_mag = rng.uniform(0.36, 0.50)
            else:
                parked_side = -1.0 if (family_index % 2 == 0) else 1.0
                abs_mag = 0.44
            abs_x_raw = round(parked_side * abs_mag, 4)
            abs_x = max(surface.x_min + 0.5 * odx + 0.14, min(surface.x_max - 0.5 * odx - 0.14, abs_x_raw))
            occ_pos = (round(abs_x, 4), abs_y, z_table + 0.5 * odz)
        elif use_opaque_crate_occ or hidden_arch == "open_back_enclosure":
            occ_pos = (occ_x, 0.16, z_table + 0.5 * odz)
        elif hidden_arch == "open_top_enclosure":
            occ_pos = (occ_x, -0.16, z_table + 0.5 * odz)
        elif hidden_arch == "wide_low_divider":
            occ_pos = (occ_x, -0.39, z_table + 0.5 * odz)
        elif hidden_arch in ("side_blocker_right", "side_blocker_left"):
            occ_pos = (occ_x, -0.32, z_table + 0.5 * odz)
        else:
            occ_pos = (occ_x, -0.10, z_table + 0.5 * odz)

        # P0 Photorealism Framing: natural smartphone distance 0.90-1.45 m to look_at, hard minimum >= 0.85 m!
        look_z = (
            z_table + 0.01
            if hidden_arch == "wide_low_divider"
            else (
                z_table + 0.05
                if hidden_arch in ("side_blocker_right", "side_blocker_left")
                else (z_table + 0.08 if hidden_arch == "open_top_enclosure" else z_table + 0.09)
            )
        )
        look_at = (
            round(occ_x, 4),
            0.04,
            round(look_z, 4),
        )
        if randomize_pose and not use_opaque_crate_occ:
            if hidden_arch == "side_blocker_right":
                az_deg = rng.uniform(-34.0, -29.0) if tf_choice == "T2" else rng.uniform(-29.0, -24.0)
                dist_m = rng.uniform(1.06, 1.16) if tf_choice == "T2" else rng.uniform(1.04, 1.16)
            elif hidden_arch == "side_blocker_left":
                az_deg = rng.uniform(29.0, 34.0) if tf_choice == "T2" else rng.uniform(24.0, 29.0)
                dist_m = rng.uniform(1.06, 1.16) if tf_choice == "T2" else rng.uniform(1.04, 1.16)
            elif hidden_arch == "open_top_enclosure":
                az_deg = rng.uniform(-8.0, 8.0)
                # Measured from occ_pos (y=-0.16) -> ~0.92-1.02 m to look_at (y=+0.04), strictly >= 0.85 m!
                dist_m = rng.uniform(0.72, 0.82)
            elif hidden_arch == "wide_low_divider":
                # p4c Divider Framing (#345): wider standoff (0.62-0.65 m vs 0.58-0.61 m) + gentle symmetric 3/4 yaw
                # (parity by family_index consumes 0 extra RNG draws) while strictly keeping next_view == "above"!
                az_sign_d = -1.0 if (family_index % 2 == 0) else 1.0
                az_deg = az_sign_d * rng.uniform(2.0, 5.0)
                dist_m = rng.uniform(0.61, 0.645)
            elif hidden_arch == "open_back_enclosure":
                az_sign_ob = -1.0 if (family_index % 2 == 0) else 1.0
                az_deg = az_sign_ob * rng.uniform(9.0, 14.0)
                dist_m = rng.uniform(1.12, 1.24) if tf_choice == "T2" else rng.uniform(1.10, 1.22)
            elif hidden_arch == "booth_flanks_open_rear":
                az_deg = rng.uniform(-8.0, 8.0)
                dist_m = rng.uniform(1.08, 1.22) if tf_choice == "T2" else rng.uniform(1.04, 1.18)
            elif is_rear_parked_monitor:
                az_deg = rng.uniform(-18.0, 18.0)
                dist_m = rng.uniform(1.14, 1.26)
            else:
                az_deg = rng.uniform(-28.0, 28.0)
                dist_m = rng.uniform(0.96, 1.22)
        else:
            if hidden_arch == "side_blocker_right":
                az_deg = -31.5 if tf_choice == "T2" else -26.5
                dist_m = 1.14
            elif hidden_arch == "side_blocker_left":
                az_deg = 31.5 if tf_choice == "T2" else 26.5
                dist_m = 1.14
            elif hidden_arch == "open_top_enclosure":
                az_deg = 0.0
                dist_m = 0.76
            elif hidden_arch == "wide_low_divider":
                az_deg = 0.0
                dist_m = 0.595
            elif is_rear_parked_monitor:
                az_deg = 0.0
                dist_m = 1.20
            else:
                az_deg = 0.0
                dist_m = 1.08

        orbit_center_xy = (look_at[0], look_at[1]) if is_rear_parked_monitor else (occ_pos[0], occ_pos[1])
        cam_xy = _clamp_cam_xy_in_room(
            _camera_xy_from_azimuth_dist(orbit_center_xy, az_deg, dist_m),
            room_bounds,
        )
        if hidden_arch == "open_top_enclosure":
            eff_pitch = round(rng.uniform(-4.8, -4.0), 2)
        elif hidden_arch == "wide_low_divider":
            eff_pitch = round(rng.uniform(-10.5, -9.0), 2)
        elif hidden_arch == "open_back_enclosure":
            eff_pitch = round(rng.uniform(-9.5, -6.5), 2)
        elif is_rear_parked_monitor:
            eff_pitch = round(rng.uniform(-22.0, -14.0), 2)
        elif use_opaque_crate_occ:
            eff_pitch = round(max(-18.0, min(-12.0, sampled_pitch_deg)), 2)
        elif hidden_arch in ("side_blocker_right", "side_blocker_left", "booth_flanks_open_rear"):
            eff_pitch = round(rng.uniform(-12.2, -10.2), 2)
        else:
            eff_pitch = round(rng.uniform(-18.0, -12.0), 2)
        cam_z = _cam_z_from_pitch(cam_xy, look_at, eff_pitch)
        if hidden_arch == "open_top_enclosure":
            # Keep camera strictly below the open-top rim (`z_table + 0.17 = 0.92 m`) while preserving downward look!
            cam_z = min(cam_z, round(z_table + odz - 0.012, 4))
        elif hidden_arch == "wide_low_divider":
            cam_z = min(cam_z, round(z_table + odz - 0.012, 4))
        elif hidden_arch in ("side_blocker_right", "side_blocker_left"):
            # Keep camera strictly below monitor top (`z_table + 0.38 = 1.13 m`) so T2 views never peek over top!
            cam_z = min(cam_z, round(z_table + odz - 0.025, 4))
        cam1_pos = _enforce_min_camera_distance((cam_xy[0], cam_xy[1], cam_z), look_at, room_bounds)

        cam1 = CameraSpec(
            view_id="view1",
            position_world=cam1_pos,
            look_at_world=look_at,
            focal_length_mm_eq=focal_mm,
            pitch_deg=camera_pitch_deg(cam1_pos, look_at),
            roll_deg=roll_deg,
            width_px=DEFAULT_WIDTH_PX,
            height_px=DEFAULT_HEIGHT_PX,
        )
        cameras.append(cam1)

        occluder_obj = ObjectPose3D(
            object_id="occluder_main",
            pass_index=4,
            asset_id=occ_asset.asset_id,
            label=occ_asset.category.replace("_", " "),
            category=occ_asset.category,
            position_world=(round(occ_pos[0], 4), round(occ_pos[1], 4), round(occ_pos[2], 4)),
            forward_world=(0.0, -1.0, 0.0),
            width_m=odx,
            depth_m=ody,
            height_m=odz,
            has_intrinsic_front=occ_asset.has_intrinsic_front,
            is_occluder=True,
            color_rgb=(
                CRATE_PANEL_RGB
                if occ_asset.category in ("opaque_box", "open_top_box", "open_back_box")
                else (0.18, 0.20, 0.24)
            ),
            category_noun=occ_asset.category,
            support_surface_z=z_table,
        )
        objects.append(occluder_obj)
        reserved_boxes.append(occluder_obj.aabb().expanded(0.05))
        occ_box = occluder_obj.aabb()
        occ_id = occluder_obj.object_id
        anchor_id = occluder_obj.object_id

        # Spawn asymmetric structural blockers relative to off-center occ_x for 30/30/25/15 quotas.
        next_struct_pass = 6
        if hidden_arch == "side_blocker_right":
            cab_asset = build_cc0_asset_record("cc0_side_cabinet", partition=partition)
            assets.append(cab_asset)
            cdx, cdy, cdz = cab_asset.bbox_extents_m
            cab_x = round(
                max(surface.x_min + 0.5 * cdx + 0.01, min(surface.x_max - 0.5 * cdx - 0.01, occ_x + 0.47)),
                4,
            )
            cab_obj = ObjectPose3D(
                object_id="side_blocker_right",
                pass_index=next_struct_pass,
                asset_id=cab_asset.asset_id,
                label="storage cabinet",
                category=cab_asset.category,
                position_world=(cab_x, -0.38, z_table + 0.5 * cdz),
                forward_world=(0.0, -1.0, 0.0),
                width_m=cdx,
                depth_m=cdy,
                height_m=cdz,
                is_occluder=True,
                color_rgb=(0.14, 0.14, 0.15),
                category_noun=cab_asset.category,
                support_surface_z=z_table,
            )
            objects.append(cab_obj)
            reserved_boxes.append(cab_obj.aabb().expanded(0.04))
            structural_landmark_ids.append(cab_obj.object_id)
        elif hidden_arch == "side_blocker_left":
            cab_asset = build_cc0_asset_record("cc0_side_cabinet", partition=partition)
            assets.append(cab_asset)
            cdx, cdy, cdz = cab_asset.bbox_extents_m
            cab_x = round(
                max(surface.x_min + 0.5 * cdx + 0.01, min(surface.x_max - 0.5 * cdx - 0.01, occ_x - 0.47)),
                4,
            )
            cab_obj = ObjectPose3D(
                object_id="side_blocker_left",
                pass_index=next_struct_pass,
                asset_id=cab_asset.asset_id,
                label="storage cabinet",
                category=cab_asset.category,
                position_world=(cab_x, -0.38, z_table + 0.5 * cdz),
                forward_world=(0.0, -1.0, 0.0),
                width_m=cdx,
                depth_m=cdy,
                height_m=cdz,
                is_occluder=True,
                color_rgb=(0.14, 0.14, 0.15),
                category_noun=cab_asset.category,
                support_surface_z=z_table,
            )
            objects.append(cab_obj)
            reserved_boxes.append(cab_obj.aabb().expanded(0.04))
            structural_landmark_ids.append(cab_obj.object_id)
        elif hidden_arch == "booth_flanks_open_rear":
            flank_asset = build_cc0_asset_record("cc0_booth_flank", partition=partition)
            assets.extend([flank_asset, flank_asset])
            fdx, fdy, fdz = flank_asset.bbox_extents_m
            for side_idx, sx in enumerate((occ_x - 0.34, occ_x + 0.34)):
                flank_obj = ObjectPose3D(
                    object_id=f"booth_flank_{side_idx}",
                    pass_index=next_struct_pass + side_idx,
                    asset_id=flank_asset.asset_id,
                    label="desk partition",
                    category=flank_asset.category,
                    position_world=(round(sx, 4), 0.14, z_table + 0.5 * fdz),
                    forward_world=(0.0, -1.0, 0.0),
                    width_m=fdx,
                    depth_m=fdy,
                    height_m=fdz,
                    is_occluder=True,
                    color_rgb=(0.28, 0.30, 0.34),
                    category_noun=flank_asset.category,
                    support_surface_z=z_table,
                )
                objects.append(flank_obj)
                reserved_boxes.append(flank_obj.aabb().expanded(0.04))
                structural_landmark_ids.append(flank_obj.object_id)

        # p4c (#345): Keep landmark_left/landmark_right strictly clear (>= 55 mm pad) of occluder_main & structural
        # blockers (eliminates real-L4 `landmark_left<->occluder_main(bvh_overlap)` drops, e.g. absent parked monitor!).
        occ_clear_boxes = [o.aabb().expanded(0.055) for o in objects if o.is_occluder]
        for oi, lm_cand in enumerate(objects):
            if lm_cand.object_id not in ("landmark_left", "landmark_right"):
                continue
            if not any(lm_cand.aabb().intersects(ob, eps=1.0e-4) for ob in occ_clear_boxes):
                continue
            lw_c, ld_c, lh_c = lm_cand.width_m, lm_cand.depth_m, lm_cand.height_m
            x_lo_c = surface.x_min + 0.5 * lw_c + 0.04
            x_hi_c = surface.x_max - 0.5 * lw_c - 0.04
            y_lo_c = surface.y_min + 0.5 * ld_c + 0.04
            y_hi_c = surface.y_max - 0.5 * ld_c - 0.04
            other_lm_boxes = [
                o.aabb().expanded(0.06)
                for j, o in enumerate(objects)
                if j != oi and o.object_id in ("landmark_left", "landmark_right")
            ]
            pref_sign = -1.0 if lm_cand.object_id == "landmark_left" else 1.0
            slot_xs = (
                pref_sign * 0.78,
                pref_sign * 0.30,
                0.0,
                -pref_sign * 0.28,
                pref_sign * 0.82,
                -pref_sign * 0.52,
                pref_sign * 0.56,
            )
            slot_ys = (0.34, 0.20, -0.18, -0.32, 0.38)
            placed_lm = False
            for sy_c in slot_ys:
                cy_n = round(max(y_lo_c, min(y_hi_c, sy_c)), 4)
                for sx_c in slot_xs:
                    cx_n = round(max(x_lo_c, min(x_hi_c, sx_c)), 4)
                    c_pos = (cx_n, cy_n, round(z_table + 0.5 * lh_c, 4))
                    c_box = AABB3D.from_center_extents(c_pos, (lw_c, ld_c, lh_c))
                    if any(c_box.intersects(b, eps=1.0e-4) for b in occ_clear_boxes + other_lm_boxes):
                        continue
                    objects[oi] = replace(lm_cand, position_world=c_pos)
                    reserved_boxes.append(c_box.expanded(0.04))
                    placed_lm = True
                    break
                if placed_lm:
                    break

        # Keep workspace & sightline free of distractors that could create phantom hidden cells
        reserved_boxes.append(AABB3D(occ_x - 0.48, -0.44, z_table, occ_x + 0.48, 0.45, z_table + 0.55))
        # Target-free: keep the open reveal-side diagonal corridor clear of tall clutter so
        # `canonical_pose("left"|"right")` keeps clean line-of-sight into H behind `occluder_main`.
        if hidden_arch == "side_blocker_right":
            reserved_boxes.append(AABB3D(surface.x_min, -0.34, z_table, occ_x - 0.35, 0.14, z_table + 0.55))
        elif hidden_arch == "side_blocker_left":
            reserved_boxes.append(AABB3D(occ_x + 0.35, -0.34, z_table, surface.x_max, 0.14, z_table + 0.55))
        # Target-free: reserve the 0.32 m clearance envelope of all 4 canonical next-view poses so
        # desk clutter of any height never makes a canonical next-view camera infeasible!
        for canon_act in ("left", "right", "above", "behind"):
            c_canon = canonical_pose(canon_act, cam1, occ_box.center)
            cp = c_canon.position_world
            reserved_boxes.append(
                AABB3D(cp[0] - 0.32, cp[1] - 0.32, cp[2] - 0.32, cp[0] + 0.32, cp[1] + 0.32, cp[2] + 0.32)
            )

        is_5sided = hidden_arch in ("open_top_enclosure", "open_back_enclosure")
        is_hollow_occ = use_opaque_crate_occ or is_5sided
        place_target_inside_box = is_hollow_occ and is_hidden_bucket
        if is_hollow_occ:
            t_wall = ENCLOSURE_WALL_THICKNESS_M
            if use_opaque_crate_occ:
                enclosure_wall_aabbs = sealed_enclosure_wall_boxes(occ_box, wall_thickness=t_wall)
            elif hidden_arch == "open_top_enclosure":
                enclosure_wall_aabbs = open_enclosure_wall_boxes(occ_box, open_face="top", wall_thickness=t_wall)
            else:
                enclosure_wall_aabbs = open_enclosure_wall_boxes(occ_box, open_face="back", wall_thickness=t_wall)
            if place_target_inside_box:
                inner_z = z_table + t_wall
                extra_support_surfaces.append(
                    SupportSurface(
                        "enclosure_floor",
                        occ_box.x_min + t_wall,
                        occ_box.x_max - t_wall,
                        occ_box.y_min + t_wall,
                        occ_box.y_max - t_wall,
                        inner_z,
                        region_tag="enclosure",
                    )
                )
                q_region_override = AABB3D(
                    occ_box.x_min + t_wall,
                    occ_box.y_min + t_wall,
                    inner_z - 0.01,
                    occ_box.x_max - t_wall,
                    occ_box.y_max - t_wall,
                    inner_z + 0.01,
                )
        if place_target_inside_box:
            inner_z = z_table + ENCLOSURE_WALL_THICKNESS_M
            tgt_pos = (round(occ_pos[0], 4), round(occ_pos[1], 4), round(inner_z + 0.5 * tdz, 4))
            counterfactual_pos = (
                round(occ_pos[0] + 0.04, 4),
                round(occ_pos[1] + 0.03, 4),
                round(inner_z + 0.5 * tdz, 4),
            )
        elif sb_choice in ("hidden", "reveals", "reveals_order_swap", "still_hidden"):
            min_clear_y = occ_box.y_max + 0.06 + 0.5 * tdy
            if hidden_arch == "side_blocker_right":
                tgt_y_init = round(max(-0.02, min_clear_y), 4)
                tgt_pos = (round(occ_x - 0.04, 4), tgt_y_init, round(z_table + 0.5 * tdz, 4))
                counterfactual_pos = (
                    round(occ_x - 0.02, 4),
                    round(tgt_y_init + 0.04, 4),
                    round(z_table + 0.5 * tdz, 4),
                )
            elif hidden_arch == "side_blocker_left":
                tgt_y_init = round(max(-0.02, min_clear_y), 4)
                tgt_pos = (round(occ_x + 0.04, 4), tgt_y_init, round(z_table + 0.5 * tdz, 4))
                counterfactual_pos = (
                    round(occ_x + 0.02, 4),
                    round(tgt_y_init + 0.04, 4),
                    round(z_table + 0.5 * tdz, 4),
                )
            elif hidden_arch == "wide_low_divider":
                tgt_y_init = round(max(0.09, occ_box.y_max + 0.09 + 0.5 * tdy), 4)
                tgt_pos = (round(occ_x, 4), tgt_y_init, round(z_table + 0.5 * tdz, 4))
                counterfactual_pos = (
                    round(occ_x + 0.04, 4),
                    round(tgt_y_init + 0.04, 4),
                    round(z_table + 0.5 * tdz, 4),
                )
            else:
                tgt_y_init = round(max(0.06, min_clear_y), 4)
                tgt_pos = (round(occ_x, 4), tgt_y_init, round(z_table + 0.5 * tdz, 4))
                counterfactual_pos = (
                    round(occ_x + 0.04, 4),
                    round(tgt_y_init + 0.04, 4),
                    round(z_table + 0.5 * tdz, 4),
                )
        elif sb_choice == "messy_visible":
            sign = _visible_target_side_sign(hidden_arch, occ_x, tie_seed=family_index)
            y_hi_safe = surface.y_max - 0.5 * tdy - 0.02
            if hidden_arch == "wide_low_divider":
                tgt_y = round(min(y_hi_safe, max(-0.02, occ_box.y_max + 0.22 + 0.5 * tdy)), 4)
            elif hidden_arch in ("side_blocker_right", "side_blocker_left"):
                tgt_y = round(min(y_hi_safe, max(0.04, occ_box.y_max + 0.16 + 0.5 * tdy)), 4)
            elif hidden_arch == "open_top_enclosure":
                tgt_y = round(min(y_hi_safe, occ_box.y_max + 0.045 + 0.5 * tdy), 4)
            elif use_opaque_crate_occ or hidden_arch == "open_back_enclosure":
                behind_y = occ_box.y_max + 0.025 + 0.5 * tdy
                tgt_y = round(
                    behind_y if behind_y <= y_hi_safe else min(y_hi_safe, max(0.20, occ_box.y_max - 0.03)), 4
                )
            elif hidden_arch == "booth_flanks_open_rear":
                tgt_y = round(min(y_hi_safe, 0.04), 4)
            else:
                tgt_y = 0.14
            edge_x = _sliver_reference_edge_x(occluder_obj, objects, cam1, hidden_arch, sign, tgt_y)
            # Slight overlap behind active occluder edge so ~25-38% of target width peeks cleanly out
            tgt_x = edge_x - sign * (0.03 * tdx)
            ref_b = occ_box
            if hidden_arch == "booth_flanks_open_rear":
                fl_id = "booth_flank_0" if sign < 0.0 else "booth_flank_1"
                fl_o = next((o for o in objects if o.object_id == fl_id), None)
                if fl_o is not None:
                    ref_b = fl_o.aabb()
            if tgt_y <= ref_b.y_max + 0.5 * tdy + 0.012:
                # Keep non-intersecting lateral clearance when sitting beside a deep rear crate or booth flank
                min_edge = (ref_b.x_max + 0.5 * tdx + 0.014) if sign > 0.0 else (ref_b.x_min - 0.5 * tdx - 0.014)
                tgt_x = max(tgt_x, min_edge) if sign > 0.0 else min(tgt_x, min_edge)
            x_margin = max(0.12, 0.5 * tdx + 0.03)
            tgt_x = max(surface.x_min + x_margin, min(surface.x_max - x_margin, tgt_x))
            tgt_pos = (round(tgt_x, 4), tgt_y, round(z_table + 0.5 * tdz, 4))
            # Avoid initial landmark overlap behind deep crates/flanks by stepping forward along edge ray
            existing_obs = [o.aabb().expanded(0.015) for o in objects if o.category not in ("desk", "table")]
            if any(
                AABB3D.from_center_extents(tgt_pos, (tdx, tdy, tdz)).intersects(eb, eps=0.0) for eb in existing_obs
            ):
                for alt_y_raw in (ref_b.y_max + 0.02, ref_b.y_max - 0.03, ref_b.y_max - 0.09):
                    alt_y = round(max(surface.y_min + 0.5 * tdy + 0.03, min(y_hi_safe, alt_y_raw)), 4)
                    alt_edge = _sliver_reference_edge_x(occluder_obj, objects, cam1, hidden_arch, sign, alt_y)
                    alt_x = alt_edge - sign * (0.03 * tdx)
                    if alt_y <= ref_b.y_max + 0.5 * tdy + 0.012:
                        min_edge = (
                            (ref_b.x_max + 0.5 * tdx + 0.018) if sign > 0.0 else (ref_b.x_min - 0.5 * tdx - 0.018)
                        )
                        alt_x = max(alt_x, min_edge) if sign > 0.0 else min(alt_x, min_edge)
                    alt_x = round(max(surface.x_min + x_margin, min(surface.x_max - x_margin, alt_x)), 4)
                    cand_p = (alt_x, alt_y, tgt_pos[2])
                    if not any(
                        AABB3D.from_center_extents(cand_p, (tdx, tdy, tdz)).intersects(eb, eps=0.0)
                        for eb in existing_obs
                    ):
                        tgt_pos = cand_p
                        break
            reserved_boxes.append(AABB3D.from_center_extents(tgt_pos, (tdx + 0.10, tdy + 0.22, tdz + 0.10)))
        elif sb_choice in ("clear_visible", "consistent"):
            sign = _visible_target_side_sign(hidden_arch, occ_x, tie_seed=family_index)
            x_margin = max(0.12, 0.5 * tdx + 0.04)
            x_lo_cv = surface.x_min + x_margin
            x_hi_cv = surface.x_max - x_margin
            if use_rear_parked_monitor_cv:
                # Matched rear-parked monitor clear_visible: place target openly in front/opposite half of desk!
                sign = -parked_side
                tgt_y = round(rng.uniform(-0.18, 0.06) if randomize_pose else -0.08, 4)
                tgt_x = round(
                    max(x_lo_cv, min(x_hi_cv, sign * (rng.uniform(0.08, 0.34) if randomize_pose else 0.22))),
                    4,
                )
            elif hidden_arch in ("wide_low_divider", "open_top_enclosure"):
                tgt_y = -0.20 if hidden_arch == "wide_low_divider" else -0.18
                eye_cv, fwd_cv, right_cv, _, fx_cv, _ = camera_basis(cam1)

                def _cv_fits_frustum_and_desk(cand_x: float) -> bool:
                    if cand_x < x_lo_cv or cand_x > x_hi_cv:
                        return False
                    for sx_c in (-0.5 * tdx, 0.5 * tdx):
                        rel_c = np.array([cand_x + sx_c, tgt_y, z_table + 0.5 * tdz]) - eye_cv
                        zc_c = float(np.dot(rel_c, fwd_cv))
                        if zc_c <= 0.20:
                            return False
                        u_c = 0.5 * cam1.width_px + fx_cv * float(np.dot(rel_c, right_cv)) / zc_c
                        if u_c < 0.06 * cam1.width_px or u_c > 0.94 * cam1.width_px:
                            return False
                    return True

                chosen_x: float | None = None
                for cand_sign in (sign, -sign):
                    p_edge = _sliver_reference_edge_x(occluder_obj, objects, cam1, hidden_arch, cand_sign, tgt_y)
                    cand_lat = max(0.5 * odx + 0.5 * tdx + 0.045, abs(p_edge - occ_x) + 0.5 * tdx + 0.025)
                    cx_try = occ_x + cand_sign * cand_lat
                    if _cv_fits_frustum_and_desk(cx_try):
                        sign = cand_sign
                        chosen_x = cx_try
                        break
                if chosen_x is None:
                    p_edge = _sliver_reference_edge_x(occluder_obj, objects, cam1, hidden_arch, sign, tgt_y)
                    cand_lat = max(0.5 * odx + 0.5 * tdx + 0.045, abs(p_edge - occ_x) + 0.5 * tdx + 0.025)
                    # Clamp cleanly inside both desk margins and conservative horizontal camera frustum.
                    rel_mid = np.array([occ_x, tgt_y, z_table + 0.5 * tdz]) - eye_cv
                    zc_mid = max(0.35, float(np.dot(rel_mid, fwd_cv)))
                    frust_half_x = max(0.10, (0.44 * cam1.width_px / max(fx_cv, 1.0)) * zc_mid - 0.5 * tdx)
                    fx_lo = max(x_lo_cv, cam1.look_at_world[0] - frust_half_x)
                    fx_hi = min(x_hi_cv, cam1.look_at_world[0] + frust_half_x)
                    chosen_x = max(fx_lo, min(fx_hi, occ_x + sign * cand_lat))
                tgt_x = chosen_x
            elif use_opaque_crate_occ or hidden_arch == "open_back_enclosure":
                lat_off = 0.5 * odx + 0.5 * tdx + 0.065
                tgt_y = -0.18
                tgt_x = max(x_lo_cv, min(x_hi_cv, occ_x + sign * lat_off))
            elif hidden_arch == "booth_flanks_open_rear":
                lat_off = 0.5 * odx + 0.5 * tdx + 0.08
                tgt_y = round(max(surface.y_min + 0.5 * tdy + 0.03, -0.30), 4)
                tgt_x = max(x_lo_cv, min(x_hi_cv, occ_x + sign * lat_off))
            elif hidden_arch in ("side_blocker_right", "side_blocker_left"):
                lat_off = max(0.36, 0.5 * odx + 0.5 * tdx + 0.11)
                tgt_y = round(max(surface.y_min + 0.5 * tdy + 0.03, -0.30 if tf_choice == "T2" else -0.24), 4)
                tgt_x = max(x_lo_cv, min(x_hi_cv, occ_x + sign * lat_off))
            else:
                lat_off = 0.42
                tgt_y = -0.24
                tgt_x = max(x_lo_cv, min(x_hi_cv, occ_x + sign * lat_off))
            tgt_pos = (round(tgt_x, 4), tgt_y, round(z_table + 0.5 * tdz, 4))
            # Nudge forward cleanly if an oversized landmark overlaps the initial visible slot
            non_desk_now = [o.aabb().expanded(0.025) for o in objects if o.category not in ("desk", "table")]
            if any(
                AABB3D.from_center_extents(tgt_pos, (tdx, tdy, tdz)).intersects(nb, eps=0.0) for nb in non_desk_now
            ):
                for alt_y in (-0.28, -0.34, -0.14):
                    alt_p = (round(tgt_x, 4), round(max(surface.y_min + 0.5 * tdy + 0.025, alt_y), 4), tgt_pos[2])
                    if not any(
                        AABB3D.from_center_extents(alt_p, (tdx, tdy, tdz)).intersects(nb, eps=0.0)
                        for nb in non_desk_now
                    ):
                        tgt_pos = alt_p
                        break
            reserved_boxes.append(AABB3D.from_center_extents(tgt_pos, (tdx + 0.12, tdy + 0.20, tdz + 0.10)))
        else:  # absent
            tgt_pos = (0.0, 0.0, -10.0)

        if sb_choice != "absent":
            tgt_facing_scene = target_facing
            if target_asset.sha256 == CARVED_ELEPHANT_GLTF_SHA256:
                # Always rotate carved elephant into crisp lateral profile facing the open side (sub_bucket-invariant!).
                open_sign_el = _visible_target_side_sign(hidden_arch, occ_x, tie_seed=family_index)
                desired_yaw = 0.0 if open_sign_el < 0.0 else math.pi
                lfx, lfy = float(target_fwd[0]), float(target_fwd[1])
                local_ang = math.atan2(lfy, lfx) if math.hypot(lfx, lfy) > 1.0e-6 else (0.5 * math.pi)
                world_ang = desired_yaw + local_ang
                tgt_facing_scene = (round(math.cos(world_ang), 6), round(math.sin(world_ang), 6), 0.0)
            tgt_support_z = (z_table + ENCLOSURE_WALL_THICKNESS_M) if place_target_inside_box else z_table
            target_obj = ObjectPose3D(
                object_id="target_obj",
                pass_index=5,
                asset_id=target_asset.asset_id,
                label=target_referent,
                category=target_asset.category,
                position_world=tgt_pos,
                forward_world=tgt_facing_scene,
                width_m=tdx,
                depth_m=tdy,
                height_m=tdz,
                is_target=True,
                color_rgb=target_rgb,
                category_noun=target_cat_noun,
                mesh_local_path=target_mesh,
                requires_decimation=target_decim,
                decimate_target_tris=HERO_DECIMATE_TRI_CAP if target_mesh else None,
                local_forward_axis=target_fwd,
                support_surface_z=tgt_support_z,
            )
            objects.append(target_obj)
            if not place_target_inside_box:
                reserved_boxes.append(target_obj.aabb().expanded(0.05))

    # Add 2-4 non-overlapping unique clutter props strictly disjoint (including referent synonyms) from protected roles!
    protected_cats = frozenset(
        c.lower()
        for c in (
            target_cat_noun,
            target_referent,
            subject_obj.category_noun
            if subject_obj and subject_obj.category_noun
            else (subject_obj.category if subject_obj else ""),
            subject_obj.label if subject_obj else "",
            directed_anchor_obj.category_noun if directed_anchor_obj and directed_anchor_obj.category_noun else "",
            directed_anchor_obj.label if directed_anchor_obj else "",
            occluder_obj.category if occluder_obj else "",
            occluder_obj.label if occluder_obj else "",
        )
        if c
    )
    p_clutter: tuple[PBRMeshAsset, ...] = manifest.by_partition(partition)[1] if manifest is not None else ()
    clutter_objs, clutter_assets = _non_overlapping_distractors(
        rng,
        environment=env_choice,
        surface=surface,
        reserved_boxes=reserved_boxes,
        start_pass_index=10,
        partition=partition,
        protected_categories=protected_cats,
        manifest_clutter=p_clutter,
        asset_root=manifest.asset_root if manifest is not None else "",
        require_hidden_cert_safe=is_matched_t1_t2,
    )
    objects.extend(clutter_objs)
    assets.extend(clutter_assets)

    validate_no_clutter_category_collision(
        objects,
        target_category=target_cat_noun,
        subject_category=subject_obj.category_noun if subject_obj else None,
        anchor_category=directed_anchor_obj.category_noun
        if directed_anchor_obj
        else (occluder_obj.category if occluder_obj else None),
    )
    validate_scene_referent_uniqueness(
        objects,
        target_category=target_cat_noun,
        target_referent=target_referent,
        target_object_id="target_obj",
        target_present=(sb_choice != "absent"),
        subject_category=subject_obj.category_noun if subject_obj else None,
        subject_object_id=subject_obj.object_id if subject_obj else None,
        anchor_category=directed_anchor_obj.category_noun
        if directed_anchor_obj
        else (occluder_obj.category if occluder_obj else None),
        anchor_object_id=directed_anchor_obj.object_id
        if directed_anchor_obj
        else (occluder_obj.object_id if occluder_obj else None),
    )
    # Per-scene split firewall (#141): verify every non-allowlisted asset & surface texture belongs strictly to `partition`!
    for a_rec in assets:
        if a_rec.asset_id not in _ALLOWLISTED_SHARED_SURFACE_IDS and a_rec.partition != partition:
            raise ValueError(
                f"Scene split firewall violation: asset {a_rec.asset_id!r} has partition={a_rec.partition!r} != {partition!r}"
            )
    for role_k, tex_d in surface_textures.items():
        if tex_d.get("partition") != partition:
            raise ValueError(
                f"Scene split firewall violation: surface_texture {role_k!r} has partition={tex_d.get('partition')!r} != {partition!r}"
            )
    validate_no_duplicate_clutter(objects, assets)
    validate_asset_licenses(assets)
    total_tris = validate_scene_tri_budget(assets, max_tris=MAX_SCENE_TRIS)

    # Build target-deleted scaffold s_empty = s \ {target}; replace enclosure shells with their exact wall slabs
    # and replace the monolithic support_table AABB with its exact 35 mm slab + apron + 4-leg colliders!
    is_hollow_box = use_opaque_crate_occ or hidden_arch in ("open_top_enclosure", "open_back_enclosure")
    desk_colliders = tuple(box for _, box in desk_part_boxes(table_obj))
    scaffold_objs = [
        o for o in objects if not (is_hollow_box and o.object_id == "occluder_main") and o.object_id != "support_table"
    ]
    scaffold_surfaces = tuple(extra_support_surfaces) if (is_hollow_box and is_hidden_bucket) else (surface,)
    scaffold = build_target_deleted_scaffold(
        scene_id=scene_id,
        family_id=family_id,
        environment=env_choice,
        room_bounds=room_bounds,
        support_surfaces=scaffold_surfaces,
        scene_objects=scaffold_objs,
        occluder_id=occ_id,
        occluder_box=occ_box,
        is_opaque_enclosure=is_enclosure,
        visible_walls=visible_walls,
        extra_obstacles=enclosure_wall_aabbs + desk_colliders,
    )

    # P0-3: Fixed image-identifiable search region (NEVER shifting by sub_bucket!) + fixed category-level size prior!
    q_region = (
        q_region_override
        if q_region_override is not None
        else _fixed_search_region_for_surface(surface, 0.0 if tf_choice == "T3" else occ_box.center[0])
    )
    query = QuerySpec(
        target_category=target_cat_noun,
        target_size_prior=FIXED_CATEGORY_SIZE_PRIOR_M,
        region=q_region,
        region_tag="enclosure" if is_hollow_box else surface.region_tag,
        occluder_centroid=occ_box.center,
    )

    # P0-3: Non-oracle independent RNG placement inside H (NO middle-cell snap!), tucked behind occluder core!
    strict_placements: list[tuple[float, float, float]] = []
    if is_hidden_bucket:
        hidden_pts = compute_hidden_grid(scaffold, cameras[0], query)
        if hidden_pts:
            place_rng = random.Random(fam_seed ^ 0x5A5A5A5A)
            all_obs = scaffold.obstacles + scaffold.visible_walls
            for pad in (0.028, 0.016, 0.0):
                strict_placements = [
                    pt
                    for pt in hidden_pts
                    if not any(
                        AABB3D.from_center_extents((pt[0], pt[1], pt[2] + 0.5 * tdz), (tdx, tdy, tdz)).intersects(
                            obs, eps=1.0e-4
                        )
                        for obs in all_obs
                    )
                    and vis_frac(
                        AABB3D.from_center_extents((pt[0], pt[1], pt[2] + 0.5 * tdz), (tdx, tdy, tdz)).expanded(pad),
                        cameras[0],
                        scaffold,
                    )
                    == 0.0
                ]
                if strict_placements:
                    break
            pool_pts = strict_placements or hidden_pts
            occ_objs_key = tuple(o for o in objects if o.is_occluder)
            if not is_hollow_box:
                # P1 Pre-Beauty Direct-Key Coverage Screen (#224): require ALL 4x8 aperture-to-target segments
                # to lie inside ONE continuous opaque occluder assembly for BOTH mirror signs s in (-1, +1)
                # (zero light-side selection confound!).
                if env_choice == "indoor" and occ_objs_key:
                    key_scored: list[tuple[float, tuple[float, float, float]]] = []
                    for pt in pool_pts:
                        cand_tbox = AABB3D.from_center_extents((pt[0], pt[1], pt[2] + 0.5 * tdz), (tdx, tdy, tdz))
                        ok_dk, margin_dk, _ = check_finite_aperture_direct_key_coverage(
                            cand_tbox,
                            occ_objs_key,
                            window_signs=(-1.0, 1.0),
                        )
                        if ok_dk:
                            key_scored.append((margin_dk, pt))
                    if key_scored:
                        key_scored.sort(key=lambda pair: (-pair[0], pair[1][1], abs(pair[1][0] - occ_box.center[0])))
                        # Prefer candidates with comfortable >= 6 mm margin when available, else all dual-mirror survivors
                        comfortable = [p for m, p in key_scored if m >= 0.006]
                        pool_pts = comfortable if comfortable else [p for _, p in key_scored]
                # Tuck open-desk hidden targets snugly along the projective shadow umbra centerline behind occluder_main!
                occ_cx = occ_box.center[0]
                cam_x0, cam_y0 = cameras[0].position_world[0], cameras[0].position_world[1]
                dy_occ_c = max(occ_box.center[1] - cam_y0, 0.15)
                min_clear_y = occ_box.y_max + 0.06 + 0.5 * tdy
                x_half_core = min(0.16, max(0.06, 0.5 * (occ_box.x_max - occ_box.x_min) - 0.5 * tdx))

                def _shadow_cx(py: float) -> float:
                    return cam_x0 + (occ_cx - cam_x0) * (py - cam_y0) / dy_occ_c

                for y_band, x_slack in ((0.18, 0.0), (0.26, 0.04), (0.36, 0.08)):
                    tucked_pts = [
                        pt
                        for pt in pool_pts
                        if (min_clear_y - 1.0e-5) <= pt[1] <= (min_clear_y + y_band)
                        and abs(pt[0] - _shadow_cx(pt[1])) <= (x_half_core + x_slack)
                    ]
                    if tucked_pts:
                        pool_pts = tucked_pts
                        break
            picked_pt = place_rng.choice(pool_pts)
            placed_pos = (picked_pt[0], picked_pt[1], round(picked_pt[2] + 0.5 * tdz, 4))
            objects = [
                ObjectPose3D(**{**asdict(o), "position_world": placed_pos, "support_surface_z": float(picked_pt[2])})
                if o.is_target
                else o
                for o in objects
            ]
            alt_cands = [p for p in pool_pts if p != picked_pt]
            if alt_cands:
                alt_pt = place_rng.choice(alt_cands)
                counterfactual_pos = (alt_pt[0], alt_pt[1], round(alt_pt[2] + 0.5 * tdz, 4))

    # P0-4 + Gate-2 (#332): Shared sub_bucket-invariant T2 camera pair (50/50 balanced signed orbit direction
    # across reveals, reveals_order_swap, still_hidden, and consistent — zero orbit-direction shortcut!).
    if tf_choice == "T2":
        c_o = occ_box.center
        tgt_now = next((o for o in objects if o.is_target), None)
        occ_objs_t2 = tuple(o for o in objects if o.is_occluder)
        all_obs_t2 = scaffold.obstacles + scaffold.visible_walls
        cam_a = cameras[0]
        cam_b: CameraSpec | None = None
        shared_deg = 0.0
        if _use_shared_t2_pair:
            cam_b, shared_deg, _ = _find_non_resolving_t2_camera(scaffold, cam_a, query, hidden_arch, rng)
        shared_pair: tuple[CameraSpec, CameraSpec] | None = None
        if cam_b is not None:
            # Aim cam_b toward the front-center desktop (instead of tall monitor center z=0.94) so the lower
            # desktop edge fills >= 15% of the frame across both orbits; +0.02 m Z lift stays strictly below
            # monitor top (z_table + odz - 0.012 m) and leaves horizontal separation angle 100% identical!
            la_b = (
                cam_b.look_at_world[0],
                round(min(cam_a.look_at_world[1], -0.20), 4),
                round(min(cam_a.look_at_world[2], z_table - 0.05), 4),
            )
            max_z_b = (
                round(z_table + odz - 0.012, 4)
                if hidden_arch in ("side_blocker_left", "side_blocker_right", "wide_low_divider", "open_top_enclosure")
                else cam_b.position_world[2] + 0.02
            )
            scale_xy_b = 0.92 if hidden_arch in ("side_blocker_left", "side_blocker_right") else 1.0
            pos_b_raw = (
                round(c_o[0] + (cam_b.position_world[0] - c_o[0]) * scale_xy_b, 4),
                round(c_o[1] + (cam_b.position_world[1] - c_o[1]) * scale_xy_b, 4),
                round(min(max_z_b, cam_b.position_world[2] + 0.02), 4),
            )
            pos_b = _enforce_min_camera_distance(pos_b_raw, la_b, room_bounds)
            cam_b_framed = replace(
                cam_b,
                position_world=pos_b,
                look_at_world=la_b,
                pitch_deg=camera_pitch_deg(pos_b, la_b),
            )
            nv_b_chk = (
                next_view_label(scaffold, cam_b_framed, query, prior_cams=(cam_a,))
                if feasible(cam_b_framed, scaffold)
                else None
            )
            if nv_b_chk is None or nv_b_chk["Evidence"] != "hidden" or nv_b_chk["Next"] == "none":
                cam_b_framed = replace(
                    cam_b, look_at_world=la_b, pitch_deg=camera_pitch_deg(cam_b.position_world, la_b)
                )
            flip_pair = ((family_index // 2) % 2) == 1
            cand_c1, cand_c2 = (cam_b_framed, cam_a) if flip_pair else (cam_a, cam_b_framed)
            if flip_pair:
                nv_flip = next_view_label(scaffold, cand_c2, query, prior_cams=(cand_c1,))
                if nv_flip is None or nv_flip["Evidence"] != "hidden" or nv_flip["Next"] == "none":
                    cand_c1, cand_c2 = cam_a, cam_b_framed
            t2_flip_pair = cand_c1 is cam_b_framed
            shared_pair = (
                CameraSpec(**{**asdict(cand_c1), "view_id": "view1"}),
                CameraSpec(**{**asdict(cand_c2), "view_id": "view2"}),
            )

        def _pick_t2_placement(
            pts: list[tuple[float, float, float]],
            ref_cam: CameraSpec,
            salt: int,
            *,
            top_k: int = 8,
        ) -> tuple[float, float, float]:
            pool = list(pts)
            if not is_hollow_box:
                if env_choice == "indoor" and occ_objs_t2:
                    dk_pool = [
                        pt
                        for pt in pool
                        if check_finite_aperture_direct_key_coverage(
                            AABB3D.from_center_extents((pt[0], pt[1], pt[2] + 0.5 * tdz), (tdx, tdy, tdz)),
                            occ_objs_t2,
                            window_signs=(-1.0, 1.0),
                        )[0]
                    ]
                    if dk_pool:
                        pool = dk_pool
                occ_cx_p = occ_box.center[0]
                cam_xp, cam_yp = ref_cam.position_world[0], ref_cam.position_world[1]
                dy_occ_p = max(occ_box.center[1] - cam_yp, 0.15)
                min_clear_yp = occ_box.y_max + 0.06 + 0.5 * tdy
                clear_p = [p for p in pool if p[1] >= min_clear_yp - 1.0e-5] or pool
                ranked_p = sorted(
                    clear_p,
                    key=lambda p: (
                        max(0.0, p[1] - min_clear_yp)
                        + 1.5 * abs(p[0] - (cam_xp + (occ_cx_p - cam_xp) * (p[1] - cam_yp) / dy_occ_p))
                    ),
                )
                return random.Random(fam_seed ^ salt).choice(ranked_p[: max(1, min(top_k, len(ranked_p)))])
            return random.Random(fam_seed ^ salt).choice(pool)

        def _find_one_sided_reveal_pts(
            cam_hid: CameraSpec,
            cam_vis: CameraSpec,
        ) -> list[tuple[float, float, float]]:
            h_grid = compute_hidden_grid(scaffold, cam_hid, query)
            need_dk = env_choice == "indoor" and not is_hollow_box and bool(occ_objs_t2)
            # Pre-filter collision-free cells once and cache cam_vis visibility so shells run ~10x faster.
            free_boxes: list[tuple[tuple[float, float, float], AABB3D, bool, float]] = []
            for pt in h_grid:
                box = AABB3D.from_center_extents((pt[0], pt[1], pt[2] + 0.5 * tdz), (tdx, tdy, tdz))
                if any(box.intersects(obs, eps=1.0e-4) for obs in all_obs_t2):
                    continue
                vf_vis = vis_frac(box, cam_vis, scaffold)
                if vf_vis < 0.42:
                    continue
                is_dk = (
                    check_finite_aperture_direct_key_coverage(box, occ_objs_t2, window_signs=(-1.0, 1.0))[0]
                    if need_dk
                    else True
                )
                free_boxes.append((pt, box, is_dk, vf_vis))
            fallback_found: list[tuple[float, float, float]] = []
            for min_vf in (0.65, 0.50, 0.42):
                for pad in (0.024, 0.015, 0.008):
                    dk_hits: list[tuple[float, float, float]] = []
                    any_hits: list[tuple[float, float, float]] = []
                    for pt, box, is_dk, vf_vis in free_boxes:
                        if vf_vis >= min_vf and vis_frac(box.expanded(pad), cam_hid, scaffold) == 0.0:
                            any_hits.append(pt)
                            if is_dk:
                                dk_hits.append(pt)
                    if dk_hits:
                        return dk_hits
                    if any_hits and not fallback_found:
                        fallback_found = any_hits
            return fallback_found

        if sb_choice in ("reveals", "reveals_order_swap"):
            placed_on_shared = False
            if shared_pair is not None and tgt_now is not None:
                p_c1, p_c2 = shared_pair
                cam_h_req, cam_v_req = (p_c2, p_c1) if sb_choice == "reveals_order_swap" else (p_c1, p_c2)
                one_sided = _find_one_sided_reveal_pts(cam_h_req, cam_v_req)
                if one_sided:
                    pick_r = _pick_t2_placement(one_sided, cam_h_req, 0x3C3C3C3C, top_k=6)
                    rev_pos = (pick_r[0], pick_r[1], round(pick_r[2] + 0.5 * tdz, 4))
                    objects = [
                        ObjectPose3D(**{**asdict(o), "position_world": rev_pos, "support_surface_z": float(pick_r[2])})
                        if o.is_target
                        else o
                        for o in objects
                    ]
                    cameras = [p_c1, p_c2]
                    t2_baseline_deg = measured_horizontal_separation_deg(p_c1, p_c2, c_o)
                    placed_on_shared = True
            if not placed_on_shared:
                nv = next_view_label(scaffold, cameras[0], query)
                best_act = nv["Next"] if (nv is not None and nv["Next"] != "none") else "left"
                orbit_req = round(rng.uniform(36.0, 44.0), 1)
                roll_rev = sample_symmetric_camera_roll(rng)
                cam_rev = canonical_pose(best_act, cameras[0], c_o, orbit_deg=orbit_req, roll_deg=roll_rev)
                if not feasible(cam_rev, scaffold):
                    for alt_act in ("left", "right", "above", "behind"):
                        cand_alt = canonical_pose(alt_act, cameras[0], c_o, orbit_deg=orbit_req, roll_deg=roll_rev)
                        if feasible(cand_alt, scaffold):
                            cam_rev = cand_alt
                            break
                if feasible(cam_rev, scaffold):
                    if tgt_now is not None and vis_frac(tgt_now.aabb(), cam_rev, scaffold) < 0.42:
                        rev_pool = [
                            pt
                            for pt in strict_placements
                            if vis_frac(
                                AABB3D.from_center_extents((pt[0], pt[1], pt[2] + 0.5 * tdz), (tdx, tdy, tdz)),
                                cam_rev,
                                scaffold,
                            )
                            >= 0.42
                        ]
                        if rev_pool:
                            pick_rev = _pick_t2_placement(rev_pool, cameras[0], 0x3C3C3C3C, top_k=6)
                            rev_pos = (pick_rev[0], pick_rev[1], round(pick_rev[2] + 0.5 * tdz, 4))
                            objects = [
                                ObjectPose3D(
                                    **{**asdict(o), "position_world": rev_pos, "support_surface_z": float(pick_rev[2])}
                                )
                                if o.is_target
                                else o
                                for o in objects
                            ]
                    t2_baseline_deg = measured_horizontal_separation_deg(cameras[0], cam_rev, c_o)
                    if sb_choice == "reveals_order_swap":
                        cameras = [
                            CameraSpec(**{**asdict(cam_rev), "view_id": "view1"}),
                            CameraSpec(**{**asdict(cameras[0]), "view_id": "view2"}),
                        ]
                    else:
                        cameras.append(cam_rev)
        elif sb_choice == "still_hidden" and tgt_now is not None:
            if shared_pair is not None:
                p_c1, p_c2 = shared_pair
                t2_baseline_deg = shared_deg
                if (
                    vis_frac(tgt_now.aabb().expanded(0.015), p_c1, scaffold) > 0.0
                    or vis_frac(tgt_now.aabb().expanded(0.015), p_c2, scaffold) > 0.0
                ):
                    h_joint = compute_hidden_grid(scaffold, p_c2, query, prior_cams=(p_c1,))
                    joint_pts: list[tuple[float, float, float]] = []
                    for pad in (0.024, 0.012, 0.0):
                        joint_pts = [
                            pt
                            for pt in h_joint
                            if not any(
                                AABB3D.from_center_extents(
                                    (pt[0], pt[1], pt[2] + 0.5 * tdz), (tdx, tdy, tdz)
                                ).intersects(obs, eps=1.0e-4)
                                for obs in all_obs_t2
                            )
                            and vis_frac(
                                AABB3D.from_center_extents(
                                    (pt[0], pt[1], pt[2] + 0.5 * tdz), (tdx, tdy, tdz)
                                ).expanded(pad),
                                p_c1,
                                scaffold,
                            )
                            == 0.0
                            and vis_frac(
                                AABB3D.from_center_extents(
                                    (pt[0], pt[1], pt[2] + 0.5 * tdz), (tdx, tdy, tdz)
                                ).expanded(pad),
                                p_c2,
                                scaffold,
                            )
                            == 0.0
                        ]
                        if joint_pts:
                            break
                    if joint_pts:
                        picked_j = _pick_t2_placement(joint_pts, p_c1, 0x2B2B2B2B, top_k=8)
                        j_pos = (picked_j[0], picked_j[1], round(picked_j[2] + 0.5 * tdz, 4))
                        objects = [
                            ObjectPose3D(
                                **{**asdict(o), "position_world": j_pos, "support_surface_z": float(picked_j[2])}
                            )
                            if o.is_target
                            else o
                            for o in objects
                        ]
                cameras = [p_c1, p_c2]
        else:  # consistent — reuses exact same shared signed camera pair!
            if shared_pair is not None:
                p_c1, p_c2 = shared_pair
                cameras = [p_c1, p_c2]
                t2_baseline_deg = measured_horizontal_separation_deg(p_c1, p_c2, c_o)
            else:
                orbit_req = round(rng.uniform(36.0, 42.0), 1)
                roll_cons = sample_symmetric_camera_roll(rng)
                pref_dir, alt_dir = ("left", "right") if cameras[0].position_world[0] > c_o[0] else ("right", "left")
                cam_cons = canonical_pose(pref_dir, cameras[0], c_o, orbit_deg=orbit_req, roll_deg=roll_cons)
                if not feasible(cam_cons, scaffold):
                    cam_cons = canonical_pose(alt_dir, cameras[0], c_o, orbit_deg=orbit_req, roll_deg=roll_cons)
                if feasible(cam_cons, scaffold):
                    t2_baseline_deg = measured_horizontal_separation_deg(cameras[0], cam_cons, c_o)
                    cameras.append(cam_cons)

    # Phase-0 Pilot control: ISP aug disabled for EVERY scene (open AND sealed — zero enclosure cue!).
    apply_isp = PHONE_ISP_AUG_PROB > 0.0 and (rng.random() < PHONE_ISP_AUG_PROB)
    shared_isp_seed = (fam_seed + 911) % 1_000_000
    render_cfg = CyclesRenderConfig(
        compute_device=CYCLES_COMPUTE_DEVICE_TYPE,
        spp=DEFAULT_SPP,
        use_adaptive_sampling=False,
        sobol_seed=fam_seed % 1_000_000,
        sampling_pattern=DEFAULT_SAMPLING_PATTERN,
        apply_phone_isp_aug=apply_isp,
        shared_isp_seed=shared_isp_seed,
    )

    return SceneBlueprint(
        family_id=family_id,
        scene_id=scene_id,
        seed=fam_seed,
        task_family=tf_choice,
        sub_bucket=sb_choice,
        environment=env_choice,
        reference_frame=ref_frame,
        subject_kind=subject_kind if (tf_choice == "T3" and not is_directed_anchor) else None,
        is_opaque_enclosure=is_enclosure,
        scaffold=scaffold,
        query=query,
        assets=tuple(assets),
        objects=tuple(objects),
        counterfactual_target_pos=counterfactual_pos,
        cameras=tuple(cameras),
        render_config=render_cfg,
        target_object_id="target_obj",
        anchor_object_id=anchor_id,
        subject_object_id=subject_obj.object_id if subject_obj is not None else None,
        occluder_object_id=occluder_obj.object_id if occluder_obj is not None else None,
        landmark_ids=(
            (*lm_ids, occluder_obj.object_id, *structural_landmark_ids) if occluder_obj is not None else tuple(lm_ids)
        ),
        tri_count=total_tris,
        clutter_count=len(clutter_objs),
        hidden_archetype=hidden_arch,
        partition=partition,
        target_referent=target_referent,
        target_category_noun=target_cat_noun,
        hdri_id=hdri_id,
        hdri_local_path=hdri_local_path,
        hdri_yaw_deg=hdri_yaw_deg,
        is_directed_anchor=is_directed_anchor,
        directed_anchor_object_id=directed_anchor_obj.object_id if directed_anchor_obj is not None else None,
        t2_baseline_deg=t2_baseline_deg,
        t2_flip_pair=t2_flip_pair,
        surface_textures=surface_textures,
        window_side=indoor_window_side_for_scene(fam_seed, family_id),
    )


def _cubby_shelf_light_position(box: AABB3D) -> tuple[float, float, float]:
    return (
        box.center[0],
        box.y_max - ENCLOSURE_WALL_THICKNESS_M,
        box.z_max - ENCLOSURE_WALL_THICKNESS_M - CUBBY_LIGHT_DEPTH_M,
    )


def raycast_cpu_passes(
    objects: tuple[ObjectPose3D, ...] | list[ObjectPose3D],
    cam: CameraSpec,
    *,
    width_px: int = 168,
    height_px: int = 120,
    environment: EnvironmentKind = "indoor",
    visible_walls: tuple[AABB3D, ...] = (),
    room_bounds: AABB3D | None = None,
    hdri_id: str | None = None,
    hdri_yaw_deg: float = 0.0,
    window_side: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized CPU ray-AABB proxy producing (rgb_u8, index_ob, z_depth) for tests & dry-runs."""
    eye, fwd, right, up, tan_h, tan_v = camera_basis(cam)
    us = np.linspace(-1.0, 1.0, width_px, dtype=np.float64)
    vs = np.linspace(1.0, -1.0, height_px, dtype=np.float64)
    uu, vv = np.meshgrid(us, vs)

    dirs = (
        fwd[None, None, :]
        + (uu * tan_h)[:, :, None] * right[None, None, :]
        + (vv * tan_v)[:, :, None] * up[None, None, :]
    )
    dirs_flat = dirs.reshape(-1, 3)
    n_pix = dirs_flat.shape[0]

    bg_base = (
        np.array([204.0, 200.0, 192.0], dtype=np.float64)
        if environment == "indoor"
        else np.array([162.0, 196.0, 224.0], dtype=np.float64)
    )
    hdri_rng: np.random.Generator | None = None
    if hdri_id:
        hdri_digest = hashlib.sha256(f"{hdri_id}:{hdri_yaw_deg:.2f}".encode()).digest()
        hdri_seed = int.from_bytes(hdri_digest[:8], "little")
        hdri_rng = np.random.default_rng(hdri_seed)
        dir_norms = np.maximum(np.linalg.norm(dirs_flat, axis=1, keepdims=True), 1.0e-9)
        unit_dirs = dirs_flat / dir_norms
        az = np.arctan2(unit_dirs[:, 1], unit_dirs[:, 0]) + math.radians(hdri_yaw_deg)
        el = np.arcsin(np.clip(unit_dirs[:, 2], -1.0, 1.0))
        bg_accum = np.broadcast_to(bg_base, (n_pix, 3)).copy()
        for _ in range(6):
            f_az = float(hdri_rng.uniform(1.0, 5.5))
            f_el = float(hdri_rng.uniform(1.0, 4.5))
            ph_az = float(hdri_rng.uniform(0.0, 2.0 * math.pi))
            ph_el = float(hdri_rng.uniform(0.0, 2.0 * math.pi))
            luma_amp = float(hdri_rng.uniform(-34.0, 34.0))
            amp = luma_amp + hdri_rng.uniform(-16.0, 16.0, size=(1, 3))
            wave = np.sin(f_az * az + ph_az) * np.cos(f_el * el + ph_el)
            bg_accum += wave[:, None] * amp
        rgb = np.clip(np.round(bg_accum), 30.0, 245.0).astype(np.uint8)
    else:
        bg_u8 = (
            np.array([218, 214, 206], dtype=np.uint8)
            if environment == "indoor"
            else np.array([175, 206, 232], dtype=np.uint8)
        )
        rgb = np.broadcast_to(bg_u8, (n_pix, 3)).copy()
    index_ob = np.zeros(n_pix, dtype=np.float32)
    z_depth = np.full(n_pix, np.inf, dtype=np.float32)

    all_boxes: list[tuple[AABB3D, int, tuple[float, float, float]]] = []
    cubby_lights = []
    for obj in objects:
        if obj.category == "opaque_box":
            for wall_box in sealed_enclosure_wall_boxes(obj.aabb(), wall_thickness=ENCLOSURE_WALL_THICKNESS_M):
                all_boxes.append((wall_box, obj.pass_index, obj.color_rgb))
        elif obj.category == "open_top_box":
            for wall_box in open_enclosure_wall_boxes(
                obj.aabb(), open_face="top", wall_thickness=ENCLOSURE_WALL_THICKNESS_M
            ):
                all_boxes.append((wall_box, obj.pass_index, obj.color_rgb))
        elif obj.category == "open_back_box":
            if environment == "indoor":
                box = obj.aabb()
                cubby_lights.append((box, np.asarray(_cubby_shelf_light_position(box))))
            for wall_box in open_enclosure_wall_boxes(
                obj.aabb(), open_face="back", wall_thickness=ENCLOSURE_WALL_THICKNESS_M
            ):
                all_boxes.append((wall_box, obj.pass_index, obj.color_rgb))
        elif obj.category in ("desk", "table"):
            for _, part_box in desk_part_boxes(obj):
                all_boxes.append((part_box, obj.pass_index, obj.color_rgb))
        else:
            all_boxes.append((obj.aabb(), obj.pass_index, obj.color_rgb))
    if environment == "indoor" and len(objects) > 1:
        eff_room_bounds = room_bounds
        if eff_room_bounds is None:
            y_back = max((w.y_max for w in visible_walls), default=2.85)
            eff_room_bounds = AABB3D(-2.60, -2.60, 0.0, 2.60, y_back, 2.75)
        arch_palette = {
            "floor": (0.62, 0.54, 0.46),
            "baseboard": (0.76, 0.74, 0.71),
            "window_trim": (0.78, 0.77, 0.74),
            "window_glass": (0.90, 0.93, 0.96),
            "wall_frame": (0.30, 0.21, 0.14),
            "wall_art": (0.64, 0.58, 0.50),
            "wall_art_inner": (0.40, 0.46, 0.48),
        }
        for _, arch_role, arch_box in build_indoor_room_architecture_boxes(eff_room_bounds, window_side=window_side):
            arch_rgb = arch_palette.get(arch_role, (0.86, 0.85, 0.82))
            all_boxes.append((arch_box, ROOM_ARCH_PASS_INDEX, arch_rgb))
    else:
        for w_box in visible_walls:
            all_boxes.append((w_box, ROOM_ARCH_PASS_INDEX, (0.86, 0.85, 0.82)))

    parallel = np.abs(dirs_flat) < 1.0e-12
    inv_dir = np.where(parallel, 0.0, 1.0 / np.where(parallel, 1.0, dirs_flat))
    yaw_rad = math.radians(hdri_yaw_deg) if hdri_id else 0.0
    # Match P1 FrontWindowKey front-window angle (~30 deg elevation -> illuminates camera-facing -Y fronts cleanly)
    light_dir = np.array(
        [0.18 * math.cos(yaw_rad) + 0.10, 0.18 * math.sin(yaw_rad) - 0.80, 0.58],
        dtype=np.float64,
    )
    light_dir /= float(np.linalg.norm(light_dir))

    # Deterministic target-independent wall/desk pattern parameters keyed strictly by (hdri_id, hdri_yaw_deg)
    wall_modes: list[tuple[float, float, float, float, np.ndarray]] = []
    desk_grad: tuple[np.ndarray, np.ndarray] | None = None
    wall_grad: tuple[np.ndarray, np.ndarray] | None = None
    if hdri_rng is not None:
        desk_grad = (hdri_rng.uniform(-18.0, 18.0, size=(1, 3)), hdri_rng.uniform(-18.0, 18.0, size=(1, 3)))
        wall_grad = (hdri_rng.uniform(-58.0, 58.0, size=(1, 3)), hdri_rng.uniform(-48.0, 48.0, size=(1, 3)))
        for _ in range(5):
            wall_modes.append(
                (
                    float(hdri_rng.uniform(0.9, 5.2)),
                    float(hdri_rng.uniform(0.9, 4.6)),
                    float(hdri_rng.uniform(0.0, 2.0 * math.pi)),
                    float(hdri_rng.uniform(0.0, 2.0 * math.pi)),
                    hdri_rng.uniform(-22.0, 22.0, size=(1, 3)),
                )
            )

    for box, pass_idx, color in all_boxes:
        b_min = np.array([box.x_min, box.y_min, box.z_min], dtype=np.float64)
        b_max = np.array([box.x_max, box.y_max, box.z_max], dtype=np.float64)
        t0 = (b_min[None, :] - eye[None, :]) * inv_dir
        t1 = (b_max[None, :] - eye[None, :]) * inv_dir

        orig_in = (eye >= b_min) & (eye <= b_max)
        t_low = np.where(parallel, np.where(orig_in[None, :], -np.inf, np.inf), np.minimum(t0, t1))
        t_high = np.where(parallel, np.where(orig_in[None, :], np.inf, -np.inf), np.maximum(t0, t1))

        t_enter = np.max(t_low, axis=1)
        t_exit = np.min(t_high, axis=1)
        hit = (t_exit >= np.maximum(t_enter, 0.05)) & (t_enter < z_depth)
        if not np.any(hit):
            continue

        t_hit = np.maximum(t_enter[hit], 0.05)
        z_depth[hit] = t_hit.astype(np.float32)
        index_ob[hit] = float(pass_idx)

        hit_pts = eye[None, :] + t_hit[:, None] * dirs_flat[hit]
        dist_min = np.abs(hit_pts - b_min[None, :])
        dist_max = np.abs(hit_pts - b_max[None, :])
        normals = np.zeros_like(hit_pts)
        all_d = np.concatenate([dist_min, dist_max], axis=1)
        face = np.argmin(all_d, axis=1)
        for ax in range(3):
            normals[face == ax, ax] = -1.0
            normals[face == (ax + 3), ax] = 1.0
        shade = np.clip(0.35 + 0.65 * np.maximum(normals @ light_dir, 0.0), 0.2, 1.0)
        for cubby, light_position in cubby_lights:
            inside = np.all(np.abs(hit_pts - cubby.center) < 0.5 * np.asarray(cubby.extents), axis=1)
            delta = light_position - hit_pts[inside]
            distance = np.maximum(np.linalg.norm(delta, axis=1), CUBBY_LIGHT_DEPTH_M)
            incidence = np.maximum(np.sum(delta * normals[inside], axis=1) / distance, 0.0)
            # Keep CPU-proxy unit key irradiance referenced to the baseline 58 W direct key scale.
            relative_power = (
                CUBBY_LIGHT_ENERGY_W * INDOOR_DIRECT_KEY_POS_Y_M**2 / max(INDOOR_DIRECT_KEY_ENERGY_W, 58.0)
            )
            shade[inside] = np.minimum(1.0, shade[inside] + incidence * relative_power / distance**2)
        base_c = np.asarray(color, dtype=np.float64) * 255.0
        hit_rgb = shade[:, None] * base_c[None, :]
        if pass_idx in (0, ROOM_ARCH_PASS_INDEX) and wall_modes:
            for fx, fz, px, pz, amp in wall_modes:
                w_val = np.sin(fx * hit_pts[:, 0] + px) * np.cos(fz * (hit_pts[:, 2] + 0.85 * hit_pts[:, 1]) + pz)
                hit_rgb += w_val[:, None] * (1.75 * amp)
            if wall_grad is not None:
                hit_rgb += (
                    hit_pts[:, 0:1] * wall_grad[0] + (hit_pts[:, 2:3] + 0.65 * hit_pts[:, 1:2] - 1.2) * wall_grad[1]
                )
        elif pass_idx == 1 and wall_modes:
            for fx, fy, px, py, amp in wall_modes:
                t_val = np.sin(fx * 2.8 * hit_pts[:, 0] + px) * np.cos(fy * 3.1 * hit_pts[:, 1] + py)
                hit_rgb += t_val[:, None] * (0.85 * amp)
            if desk_grad is not None:
                hit_rgb += hit_pts[:, 0:1] * desk_grad[0] + hit_pts[:, 1:2] * desk_grad[1]
        rgb[hit] = np.clip(np.round(hit_rgb), 0.0, 255.0).astype(np.uint8)

    z_depth = np.where(np.isfinite(z_depth), z_depth, 0.0)
    return (
        rgb.reshape(height_px, width_px, 3),
        index_ob.reshape(height_px, width_px),
        z_depth.reshape(height_px, width_px),
    )


def _zero_vis_like(ref: ObjectVisibilityStats) -> ObjectVisibilityStats:
    return ObjectVisibilityStats(
        object_id=ref.object_id,
        pass_index=ref.pass_index,
        visible_pixels=0,
        unoccluded_pixels_solo=ref.unoccluded_pixels_solo,
        frame_area_fraction=0.0,
        post_resize_min_side_px=0.0,
        proj_u_center_norm=0.5,
        proj_x_min_norm=0.5,
        proj_x_max_norm=0.5,
        depth_q05_m=0.0,
        depth_q50_m=0.0,
        depth_q95_m=0.0,
        euclid_q05_m=0.0,
        euclid_q95_m=0.0,
        luminance_rms_contrast=0.0,
        front_back_landmarks_visible=False,
        largest_component_pixels=0,
        largest_component_min_side_px=0.0,
    )


def _select_probe_modes(
    n_probes: int,
    rng: random.Random,
    *,
    forced_mode: OutputMode | None,
    task_family: TaskFamily | None = None,
) -> list[OutputMode]:
    """Return `n_probes` modes matching ~65% Inspect / ~35% Bare MCQ (62.5/37.5 on T2 for Table 5.1 balance)."""
    if forced_mode is not None:
        return [forced_mode] * n_probes
    if n_probes == 4:
        p_fourth_inspect = 0.25 if task_family == "T2" else 0.60
        fourth: OutputMode = "inspect" if rng.random() < p_fourth_inspect else "mcq_bare"
        return ["inspect", "mcq_bare", "inspect", fourth]
    if n_probes == 3:
        return ["inspect", "mcq_bare", "inspect"]
    return ["inspect" if rng.random() < 0.65 else "mcq_bare" for _ in range(n_probes)]


def _select_question_kinds(n_probes: int, rng: random.Random) -> list[Literal["presence", "side"]]:
    """Activate `question_kind='side'` on ~40% of T1/T2 probes (P1-11)."""
    if n_probes == 4:
        # 2 presence + 1 side + 4th is side 60% -> exact 40% side / 60% presence!
        fourth: Literal["presence", "side"] = "side" if rng.random() < 0.60 else "presence"
        return ["presence", "presence", "side", fourth]
    return ["side" if rng.random() < T1_T2_SIDE_QUESTION_SHARE else "presence" for _ in range(n_probes)]


def _visible_clock_interior(visible: np.ndarray, solo: np.ndarray) -> tuple[tuple[slice, slice], np.ndarray] | None:
    """Locate exposed face interior relative to the complete body, including on partially occluded clocks."""
    _, (x0, x1, y0, y1), body = largest_4connected_component_with_mask(solo)
    if x1 < x0:
        return None
    dx, dy = (x1 - x0 + 1) // 5, (y1 - y0 + 1) // 4
    region = np.s_[y0 + dy : y1 - dy + 1, x0 + dx : x1 - dx + 1]
    full = body[region]
    exposed = _binary_erode_3x3(_binary_erode_3x3(visible & body))[region]
    if not full.any() or np.count_nonzero(exposed) < 0.12 * np.count_nonzero(full):
        return None
    return region, exposed


def _clock_detail_error(
    target: ObjectPose3D,
    index_ob: np.ndarray,
    decoded: np.ndarray,
    index_solo: np.ndarray,
    *,
    calibrated_view: CameraSpec | None = None,
) -> str | None:
    if target.category_noun != "clock":
        return None
    if calibrated_view is not None:
        yaw = _horizontal_forward_and_yaw(target.forward_world, target.local_forward_axis)[-1]
        dx = calibrated_view.position_world[0] - target.position_world[0]
        dy = calibrated_view.position_world[1] - target.position_world[1]
        if math.sin(yaw) * dx - math.cos(yaw) * dy <= 0:
            return "clock_dial_facing_away"
    face = _visible_clock_interior(np.rint(index_ob) == target.pass_index, np.rint(index_solo) == target.pass_index)
    if face is None:
        return "clock_interior_missing"
    region, interior = face
    luma = decoded[region] @ np.array([0.2126, 0.7152, 0.0722])
    low, high = np.percentile(luma[interior], (5, 95))
    if high - low < 0.12 * 255:
        return "clock_interior_low_detail(low_contrast)"
    # Hands, numerals and digits contain continuous contrasting strokes. Isolated bright flecks do not.
    bright = luma >= (high + low) * 0.5
    ink = bright if np.mean(bright[interior]) <= 0.5 else ~bright
    _, (x0, x1, y0, y1) = largest_4connected_component(ink & interior)
    if max(x1 - x0 + 1, y1 - y0 + 1) < max(4, 0.12 * min(interior.shape)):
        return "clock_interior_low_detail(isolated_marks)"
    # A smooth reflection can span many tones. Compare each pixel to the linear interpolation of its neighbors.
    residual = np.zeros_like(luma)
    residual[:, 2:-2] = np.abs(luma[:, 2:-2] - (luma[:, :-4] + luma[:, 4:]) / 2)
    residual[2:-2, :] = np.maximum(residual[2:-2, :], np.abs(luma[2:-2, :] - (luma[:-4, :] + luma[4:, :]) / 2))
    detail = float(np.percentile(residual[interior], 95))
    if detail < 0.025 * 255:
        return f"clock_interior_low_detail(p95_local_residual={detail:.3f})"
    return None


def _has_calibrated_dial(blueprint: SceneBlueprint, target: ObjectPose3D) -> bool:
    return any(a.asset_id == target.asset_id and a.sha256 == ALARM_CLOCK_GLTF_SHA256 for a in blueprint.assets)


def _turn_target_around(objects: tuple[ObjectPose3D, ...]) -> tuple[ObjectPose3D, ...]:
    return tuple(
        replace(o, forward_world=(-o.forward_world[0], -o.forward_world[1], o.forward_world[2])) if o.is_target else o
        for o in objects
    )


def _screen_messy_visible_sliver_pose(
    blueprint: SceneBlueprint,
    cam1: CameraSpec,
    render_fn: Any,
    *,
    min_ratio: float = 0.17,
    max_ratio: float = 0.42,
    min_cc_side_px_560: float = MESSY_VISIBLE_MIN_CC_SIDE_PX,
    min_visible_pixels_560: int = MESSY_VISIBLE_MIN_VISIBLE_PIXELS,
    side_sign: float | None = None,
    check_initial: bool = True,
) -> tuple[ObjectPose3D, ...]:
    """Run fast 1-SPP mask-only lateral nudge screening for `messy_visible` before committing to 64-SPP beauty."""
    obj_by_id = {o.object_id: o for o in blueprint.objects}
    tgt = obj_by_id.get(blueprint.target_object_id)
    occ = obj_by_id.get(blueprint.occluder_object_id) if blueprint.occluder_object_id else None
    if tgt is None or occ is None:
        return blueprint.objects

    side_tag = "p" if (side_sign is None or side_sign > 0.0) else "n"

    def _eval_mask(
        cand_objs: tuple[ObjectPose3D, ...],
        cand_tgt: ObjectPose3D,
        tag_suffix: str,
    ) -> tuple[float, float] | None:
        try:
            _, idx_m, _ = render_fn(cand_objs, cam1, f"messy_screen_{side_tag}_{tag_suffix}", True)
            _, idx_solo_m, _ = render_fn((cand_tgt,), cam1, f"messy_solo_{side_tag}_{tag_suffix}", True)
        except ValueError:
            return None
        vis_mask = np.rint(idx_m).astype(np.int32) == cand_tgt.pass_index
        solo_mask = np.rint(idx_solo_m).astype(np.int32) == cand_tgt.pass_index
        vis_cnt = int(vis_mask.sum())
        solo_cnt = int(solo_mask.sum())
        if solo_cnt <= 0 or vis_cnt <= 0 or vis_cnt > solo_cnt:
            return (0.0, 0.0)
        ratio = float(vis_cnt) / float(solo_cnt)
        if cand_tgt.category_noun == "clock" and _visible_clock_interior(vis_mask, solo_mask) is None:
            return ratio, 0.0
        is_cal_dial = _has_calibrated_dial(blueprint, cand_tgt)
        resized_m = _resize_mask_nearest(vis_mask, (TARGET_560_WIDTH_PX, TARGET_560_HEIGHT_PX))
        if not is_cal_dial and int(np.count_nonzero(resized_m)) < min_visible_pixels_560:
            return (ratio, 0.0)
        cc_px, (cc_x0, cc_x1, cc_y0, cc_y1) = largest_4connected_component(resized_m)
        cc_min_560 = float(min(cc_x1 - cc_x0 + 1, cc_y1 - cc_y0 + 1)) if cc_px > 0 else 0.0
        grid_step_m = float(
            max(TARGET_560_WIDTH_PX / max(1, vis_mask.shape[1]), TARGET_560_HEIGHT_PX / max(1, vis_mask.shape[0]))
        )
        eff_req_cc = (
            MIN_POST_RESIZE_SIDE_PX
            if is_cal_dial
            else (
                min_cc_side_px_560
                if grid_step_m <= 2.0
                else max(MIN_POST_RESIZE_SIDE_PX, min_cc_side_px_560 - 0.5 * grid_step_m)
            )
        )
        if cc_min_560 < eff_req_cc:
            return (ratio, 0.0)
        raw_cc_px, (rx0, rx1, ry0, ry1) = largest_4connected_component(vis_mask)
        raw_min = float(min(rx1 - rx0 + 1, ry1 - ry0 + 1)) if raw_cc_px > 0 else 0.0
        min_raw_req = 10.0 if min(idx_m.shape[0], idx_m.shape[1]) >= 400 else 0.0
        if raw_min < min_raw_req:
            return (ratio, 0.0)
        return (ratio, cc_min_560)

    init_res: tuple[float, float] | None = None
    if check_initial:
        init_res = _eval_mask(blueprint.objects, tgt, "init")
        if init_res is not None and (min_ratio <= init_res[0] <= max_ratio) and init_res[1] > 0.0:
            return blueprint.objects

    tgt_y = tgt.position_world[1]
    sign = (
        side_sign
        if side_sign is not None
        else _visible_target_side_sign(
            blueprint.hidden_archetype, occ.position_world[0], tie_seed=_family_index_from_id(blueprint.family_id)
        )
    )
    edge_x = _sliver_reference_edge_x(occ, blueprint.objects, cam1, blueprint.hidden_archetype, sign, tgt_y)

    if blueprint.scaffold.support_surfaces:
        surf = blueprint.scaffold.support_surfaces[0]
        x_lo = surf.x_min + 0.5 * tgt.width_m + 0.04
        x_hi = surf.x_max - 0.5 * tgt.width_m - 0.04
    else:
        x_lo, x_hi = -0.80, 0.80

    if not check_initial:
        fracs = (-0.22, -0.14, -0.06, 0.02, 0.10, 0.18, 0.28, 0.38, -0.30, -0.38, 0.48)
    elif init_res is not None and init_res[0] > max_ratio:
        fracs = (-0.08, -0.14, -0.20, -0.26, -0.32, -0.38, -0.46, 0.0, 0.06, 0.14, 0.22, 0.30)
    else:
        fracs = (0.04, 0.10, 0.16, 0.22, 0.28, 0.36, 0.44, 0.54, -0.06, -0.12, -0.18, -0.26, -0.34)

    other_boxes = [
        o.aabb().expanded(0.008) for o in blueprint.objects if not o.is_target and o.category not in ("desk", "table")
    ]
    best_fallback: tuple[float, tuple[ObjectPose3D, ...]] | None = None
    for idx_f, frac in enumerate(fracs):
        cand_x = round(max(x_lo, min(x_hi, edge_x + sign * frac * tgt.width_m)), 4)
        cand_tgt = ObjectPose3D(**{**asdict(tgt), "position_world": (cand_x, tgt_y, tgt.position_world[2])})
        cand_box = cand_tgt.aabb()
        if any(cand_box.intersects(ob, eps=0.0) for ob in other_boxes):
            continue
        cand_objs = tuple(cand_tgt if o.is_target else o for o in blueprint.objects)
        res = _eval_mask(cand_objs, cand_tgt, f"f{idx_f}")
        if res is None:
            continue
        ratio, cc_min = res
        if (min_ratio <= ratio <= max_ratio) and cc_min > 0.0:
            return cand_objs
        if ratio >= 0.15 and cc_min > 0.0:
            dist_band = min(abs(ratio - min_ratio), abs(ratio - max_ratio))
            if best_fallback is None or dist_band < best_fallback[0]:
                best_fallback = (dist_band, cand_objs)

    return best_fallback[1] if best_fallback is not None else blueprint.objects


def _monitor_shelter_slope(monitor: ObjectPose3D, box: AABB3D) -> float:
    """Estimate the oblique ray slopes screened by the monitor sides and top from the entire target."""
    fx, fy, rx, ry, _ = _horizontal_forward_and_yaw(monitor.forward_world)
    cx, cy, _ = box.center
    dx, dy, _ = box.extents
    x = cx - monitor.position_world[0]
    y = cy - monitor.position_world[1]
    side_extent = abs(rx * x + ry * y) + 0.5 * (abs(rx) * dx + abs(ry) * dy)
    half_depth = 0.5 * (abs(fx) * dx + abs(fy) * dy)
    behind = -(fx * x + fy * y)
    if behind - half_depth < 0.5 * monitor.depth_m:
        return -math.inf
    clearance = min(0.5 * monitor.width_m - side_extent, monitor.aabb().z_max - box.z_max)
    return clearance / (behind + half_depth + 0.5 * monitor.depth_m)


def _sheltered_target_poses(blueprint: SceneBlueprint, target: ObjectPose3D) -> list[ObjectPose3D]:
    """Rank three separated placements and retain the screened original monitor pose as a fallback."""
    cam = blueprint.cameras[0]
    scaffold = blueprint.scaffold
    blockers = tuple(o for o in blueprint.objects if o.is_occluder)
    monitor = next(
        (o for o in blockers if o.object_id == blueprint.occluder_object_id and o.category == "monitor"), None
    )
    poses = []
    grid_poses = [
        replace(target, position_world=(x, y, round(z + 0.5 * target.height_m, 4)), support_surface_z=z)
        for x, y, z in compute_hidden_grid(scaffold, cam, blueprint.query)
    ]
    if monitor is not None:
        grid_poses.append(target)
    elif check_finite_aperture_direct_key_coverage(target.aabb(), blockers)[0]:
        poses.append(target)
    candidates = []
    for pose in grid_poses:
        box = pose.aabb()
        if any(box.intersects(ob, eps=1e-4) for ob in scaffold.obstacles + scaffold.visible_walls):
            continue
        if vis_frac(box.expanded(0.012), cam, scaffold) > 0:
            continue
        covered, margin, _ = check_finite_aperture_direct_key_coverage(box, blockers)
        if covered:
            # The finite window can be blocked while oblique paths still reach the visible desk.
            shelter = _monitor_shelter_slope(monitor, box) if monitor is not None else 0.0
            offset = abs(pose.position_world[0] - scaffold.occluder_box.center[0])
            candidates.append((shelter, margin, -offset, pose))
    candidates.sort(key=lambda item: item[:3], reverse=True)
    for _, _, _, pose in candidates:
        if all(math.dist(pose.position_world, other.position_world) >= 0.045 for other in poses):
            poses.append(pose)
            if len(poses) == 3:
                break
    if (
        monitor is not None
        and all(p.position_world != target.position_world for p in poses)
        and any(p is target for _, _, _, p in candidates)
    ):
        # Nearby positions can have different indirect light paths even when both block the window.
        poses.append(target)
    return poses


def _certify_and_export_with_renderer(
    blueprint: SceneBlueprint,
    output_root: Path,
    render_fn: Any,
    *,
    rng: random.Random | None = None,
    output_mode: OutputMode | None = None,
    include_abstention_option: bool | None = None,
    drop_reason_out: dict[str, str] | None = None,
    rejected_t1_pairs: list[dict[str, Any]] | None = None,
    reject_counts_out: dict[str, int] | None = None,
) -> list[FactorySampleRecord]:
    """Shared G-V-O-L certification, target-free next-view labeling, multi-probe phrasing, and family-grouped export."""
    local_rng = rng if rng is not None else random.Random(blueprint.seed + 17)
    fam_dir = output_root / "families" / blueprint.family_id
    fam_dir.mkdir(parents=True, exist_ok=True)

    def _drop(reason: str) -> list[FactorySampleRecord]:
        if drop_reason_out is not None:
            drop_reason_out["reason"] = reason
            drop_reason_out["bucket"] = f"{blueprint.task_family}:{blueprint.sub_bucket}"
            drop_reason_out["hidden_archetype"] = str(blueprint.hidden_archetype or "none")
        if reject_counts_out is not None:
            rkey = f"{blueprint.task_family}:{blueprint.sub_bucket}:{reason.split(':', 1)[0]}"
            reject_counts_out[rkey] = int(reject_counts_out.get(rkey, 0)) + 1
        return []

    license_ledger = validate_asset_licenses(list(blueprint.assets))
    cam1 = blueprint.cameras[0]
    active_objects = blueprint.objects
    hidden_poses: list[ObjectPose3D] = []
    if blueprint.task_family == "T1" and blueprint.sub_bucket == "messy_visible":
        active_objects = _screen_messy_visible_sliver_pose(blueprint, cam1, render_fn)
    elif (
        blueprint.environment == "indoor"
        and blueprint.task_family == "T1"
        and blueprint.sub_bucket == "hidden"
        and not blueprint.is_opaque_enclosure
        and blueprint.hidden_archetype != "open_back_enclosure"
    ):
        t_cur = next((o for o in active_objects if o.is_target), None)
        if t_cur is not None:
            hidden_poses = _sheltered_target_poses(blueprint, t_cur)
            if not hidden_poses:
                return _drop("direct_key_coverage_failed")
            active_objects = tuple(hidden_poses[0] if o.is_target else o for o in active_objects)
    # P0 Measured Composition Coverage Gate on strictly target-deleted mask of the primary framing camera!
    # (For `T2 reveals_order_swap`, `cameras[0]` is the follow-up `cam_rev` and `cameras[1]` is the primary `cam_hid1`.)
    cov_cam = (
        blueprint.cameras[1]
        if (
            blueprint.task_family == "T2"
            and blueprint.sub_bucket == "reveals_order_swap"
            and len(blueprint.cameras) >= 2
        )
        else cam1
    )
    objs_empty_cov = tuple(o for o in active_objects if not o.is_target)
    blocker_passes_cov = {o.pass_index for o in objs_empty_cov if o.is_occluder}
    _, idx_empty_cov, _ = render_fn(objs_empty_cov, cov_cam, "comp_empty_mask", True)
    cov_ok, cov_metrics, cov_reason = evaluate_camera_composition_coverage(
        idx_empty_cov,
        blocker_pass_indices=blocker_passes_cov,
        desk_pass_index=1,
        room_pass_index=ROOM_ARCH_PASS_INDEX,
        environment=blueprint.environment,
        require_room=(blueprint.environment == "indoor"),
    )
    if not cov_ok:
        return _drop(f"composition_coverage_failed:{cov_reason}:{cov_metrics}")
    rgb1_raw, idx1, z1 = render_fn(active_objects, cam1, "view1_full", False)
    jpeg1, sha1, pre1, dec1 = prepare_certified_observation(rgb1_raw)

    def _solo_stats(
        obj: ObjectPose3D,
        cam: CameraSpec,
        idx_full: np.ndarray,
        z_full: np.ndarray,
        rgb_decoded: np.ndarray,
        tag: str,
        idx_solo: np.ndarray | None = None,
    ) -> ObjectVisibilityStats:
        if idx_solo is None:
            _, idx_solo, _ = render_fn((obj,), cam, tag, True)
        return compute_visibility_stats_from_passes(
            idx_full,
            z_full,
            idx_solo,
            pass_index=obj.pass_index,
            object_id=obj.object_id,
            cam_spec=cam,
            rgb_u8=rgb_decoded,
        )

    obj_by_id = {o.object_id: o for o in active_objects}
    target_obj = obj_by_id.get(blueprint.target_object_id)
    # P0-2: ALWAYS freeze the exact same descriptive target referent across visible/hidden/absent!
    target_label = blueprint.target_referent
    anchor_obj = obj_by_id.get(blueprint.anchor_object_id)
    occ_label = (
        obj_by_id[blueprint.occluder_object_id].label
        if blueprint.occluder_object_id and blueprint.occluder_object_id in obj_by_id
        else None
    )
    surf_name = "desk" if blueprint.environment == "indoor" else "table"

    # Probe tuple list for multi-probe family export
    probe_specs: list[
        tuple[
            str,
            QASlotSpec,
            OutputMode,
            str,
            dict[str, float],
            ObservabilityTier,
            ReferenceFrame,
            str,
            tuple[str, ...],
        ]
    ] = []
    obs_stats: dict[str, float | int | bool | str] = {}
    vis_stats_export: dict[str, dict[str, float | int | bool | str | None]] = {}
    img_paths: list[str] = []
    img_hashes: list[str] = []
    cam_views: list[str] = [cam1.view_id]
    cam_rolls: list[float] = [cam1.roll_deg]
    intervention: InterventionKind = "occluder_insert"

    if blueprint.task_family == "T1":
        # Suppress T1 camera left/right side probes identically across absent/hidden/visible on asymmetric
        # side-blocker layouts (where open space sits on only one side of the monitor) so blocker never predicts side!
        allow_t1_side = blueprint.hidden_archetype not in ("side_blocker_right", "side_blocker_left")
        if blueprint.sub_bucket == "absent":
            nv = next_view_label(blueprint.scaffold, cam1, blueprint.query)
            if nv is None or nv["Evidence"] != "absent":
                return _drop(f"t1_absent_hidden_grid_nonempty({nv})")
            intervention = "target_absent"
            obs_stats = {
                "hidden_grid_count": int(nv["hidden_grid_count"]),
                "query_region_coverage": float(nv.get("query_region_coverage", 1.0)),
            }
            modes = _select_probe_modes(4, local_rng, forced_mode=output_mode, task_family=blueprint.task_family)
            kinds = _select_question_kinds(4, local_rng)
            for p_idx, (pmode, wanted_kind) in enumerate(zip(modes, kinds, strict=True)):
                qkind = wanted_kind if allow_t1_side else "presence"
                slot = QASlotSpec(
                    task_family="T1",
                    sub_bucket="absent",
                    target=target_label,
                    surface=surf_name,
                    anchor=anchor_obj.label if anchor_obj is not None else None,
                    occluder=occ_label,
                    reference_frame="camera",
                    question_kind=qkind,
                    evidence="absent",
                    seen="none",
                    answer="no",
                    next_action="none",
                    valid_next=("none",),
                    action_origin_view="photo1",
                )
                probe_specs.append(
                    (f"p{p_idx}", slot, pmode, f"t1_absent_{qkind}", {}, "absent", "camera", f"cf{p_idx}", ("none",))
                )

        elif blueprint.sub_bucket == "hidden" and target_obj is not None:
            nv = next_view_label(blueprint.scaffold, cam1, blueprint.query)
            if nv is None or nv["Evidence"] != "hidden":
                return _drop(f"t1_hidden_next_view_failed({nv})")
            objs_w2 = [o for o in blueprint.objects if not o.is_target]
            rgb2_raw, _, _ = render_fn(objs_w2, cam1, "view1_cf_world2", False)
            _, _, pre1_w2, dec1_w2 = prepare_certified_observation(rgb2_raw)
            rejected_poses = []
            for attempt, candidate in enumerate(hidden_poses or [target_obj]):
                present_tag = "view1_full" if attempt == 0 else f"view1_full_pose{attempt}"
                if attempt:
                    active_objects = tuple(candidate if o.is_target else o for o in blueprint.objects)
                    rgb1_raw, idx1, z1 = render_fn(active_objects, cam1, present_tag, False)
                    jpeg1, sha1, pre1, dec1 = prepare_certified_observation(rgb1_raw)
                try:
                    solo_rgb_h, solo_idx_h, _ = render_fn((candidate,), cam1, f"solo_t_v1_{attempt}", True)
                    vis_w1 = _solo_stats(candidate, cam1, idx1, z1, dec1, f"solo_t_v1_{attempt}", solo_idx_h)
                except ValueError as exc:
                    return _drop(f"t1_hidden_layer_v:{exc}")
                occ_cert = certify_counterfactual_occlusion(
                    dec1,
                    dec1_w2,
                    vis_w1,
                    _zero_vis_like(vis_w1),
                    "yes",
                    "no",
                    is_opaque_enclosure=blueprint.is_opaque_enclosure,
                    pre_encode_world1_u8=pre1,
                    pre_encode_world2_u8=pre1_w2,
                    structural_target_deleted=True,
                    world1_pass_id=present_tag,
                    world2_pass_id="view1_cf_world2",
                )
                if occ_cert.passed:
                    break
                rejected_poses.append(occ_cert.reason)
                if rejected_t1_pairs is not None and occ_cert.reason.startswith("counterfactual_pixel_leak("):
                    pre_encode = occ_cert.reason.startswith("counterfactual_pixel_leak(pre_encode:")
                    present, deleted = (pre1, pre1_w2) if pre_encode else (dec1, dec1_w2)
                    receiver_ids = {o.pass_index: o.object_id for o in active_objects}
                    receiver_ids[WORKSTATION_PASS_INDEX] = "workstation_cluster"
                    diff_stats, _ = _analyze_layer_o_diff_map(present, deleted, idx1, receiver_ids)
                    rejected_t1_pairs.append(
                        {
                            "present_pass": present_tag,
                            "target_position_world": list(candidate.position_world),
                            "stage": "pre_encode" if pre_encode else "decoded",
                            **diff_stats,
                        }
                    )
            else:
                return _drop(f"t1_hidden_layer_o:{'|'.join(rejected_poses)}")
            # Gate-2 Opus (#333): apply matched unoccluded solo luminance floor on hidden rows so dark scenes/albedos
            # are rejected symmetrically across hidden and visible buckets!
            solo_luma_err = _solo_target_luma_error(
                blueprint,
                candidate,
                cam1,
                solo_idx_h,
                solo_rgb_h,
                render_fn,
                f"solo_t_v1_{attempt}",
                min_luma_u8=REVEAL_MIN_VISIBLE_LUMA_U8,
                min_solo_pixels=T1_HIDDEN_MIN_SOLO_PIXELS,
            )
            if solo_luma_err is not None:
                return _drop(f"t1_hidden_recognizability:{solo_luma_err}")
            obs_stats = {
                **occ_cert.margins,
                "rejected_pose_reasons": "|".join(rejected_poses),
                "present_pose_attempts": attempt + 1,
                "present_target_x_m": candidate.position_world[0],
                "present_target_y_m": candidate.position_world[1],
                "hidden_grid_count": int(nv["hidden_grid_count"]),
                "archetype": str(blueprint.hidden_archetype or "enclosure"),
            }
            vis_stats_export[target_obj.object_id] = vis_w1.to_dict()
            modes = _select_probe_modes(4, local_rng, forced_mode=output_mode, task_family=blueprint.task_family)
            kinds = _select_question_kinds(4, local_rng)
            for p_idx, (pmode, wanted_kind) in enumerate(zip(modes, kinds, strict=True)):
                qkind = wanted_kind if allow_t1_side else "presence"
                slot = QASlotSpec(
                    task_family="T1",
                    sub_bucket="hidden",
                    target=target_label,
                    surface=surf_name,
                    anchor=anchor_obj.label if anchor_obj is not None else None,
                    occluder=occ_label,
                    reference_frame="camera",
                    question_kind=qkind,
                    evidence="hidden",
                    seen="none",
                    answer="unknown",
                    next_action=nv["Next"],
                    valid_next=tuple(nv["valid_next"]),
                    action_origin_view="photo1",
                )
                probe_specs.append(
                    (
                        f"p{p_idx}",
                        slot,
                        pmode,
                        f"t1_hidden_{qkind}",
                        {},
                        occ_cert.tier,
                        "camera",
                        f"cf{p_idx}",
                        ("none",),
                    )
                )

        elif target_obj is not None:
            calibrated = _has_calibrated_dial(blueprint, target_obj)

            def visible_tier(target, index, depth, decoded, tag):
                _, solo, _ = render_fn((target,), cam1, tag, True)
                stats = _solo_stats(target, cam1, index, depth, decoded, tag, solo)
                tier, reason = certify_visibility_tier(stats, is_opaque_enclosure=blueprint.is_opaque_enclosure)
                if calibrated and blueprint.sub_bucket == "messy_visible" and tier == "visible_clear":
                    return stats, "rejected", "sliver_fully_exposed"
                if is_answerable_tier(tier):
                    detail_error = _clock_detail_error(
                        target, index, decoded, solo, calibrated_view=cam1 if calibrated else None
                    )
                    if detail_error:
                        return stats, "rejected", detail_error
                    is_clear_t1 = blueprint.sub_bucket == "clear_visible"
                    is_messy_t1 = blueprint.sub_bucket == "messy_visible"
                    recog_error = _visible_target_recognizability_error(
                        blueprint,
                        target,
                        cam1,
                        index,
                        solo,
                        decoded,
                        stats,
                        min_luma_u8=REVEAL_MIN_VISIBLE_LUMA_U8,
                        min_unoccluded_ratio=CLEAR_VISIBLE_MIN_UNOCCLUDED_RATIO if is_clear_t1 else None,
                        min_visible_pixels=(
                            MESSY_VISIBLE_MIN_VISIBLE_PIXELS
                            if (is_messy_t1 and not calibrated)
                            else (REVEAL_MIN_VISIBLE_PIXELS if (is_clear_t1 and not calibrated) else None)
                        ),
                        min_cc_side_px=(
                            MESSY_VISIBLE_MIN_CC_SIDE_PX
                            if (is_messy_t1 and not calibrated)
                            else (REVEAL_MIN_CC_SIDE_PX if (is_clear_t1 and not calibrated) else None)
                        ),
                        min_solo_pixels=T1_HIDDEN_MIN_SOLO_PIXELS if (is_clear_t1 or is_messy_t1) else None,
                        check_min_luma=not calibrated,
                    )
                    if recog_error:
                        return stats, "rejected", recog_error
                return stats, tier, reason

            try:
                vis_t, t_tier, t_reason = visible_tier(target_obj, idx1, z1, dec1, "solo_t_v1")
            except ValueError as exc:
                return _drop(f"t1_visible_layer_v:{exc}")
            if not is_answerable_tier(t_tier) and blueprint.sub_bucket == "messy_visible":
                occ_obj_m = obj_by_id.get(blueprint.occluder_object_id) if blueprint.occluder_object_id else None
                if occ_obj_m is not None:
                    pref_sign = _visible_target_side_sign(
                        blueprint.hidden_archetype,
                        occ_obj_m.position_world[0],
                        tie_seed=_family_index_from_id(blueprint.family_id),
                    )
                    opp_sign = -pref_sign
                    retry_bp = (
                        replace(blueprint, objects=_turn_target_around(blueprint.objects))
                        if not calibrated and t_reason.startswith("clock_interior_")
                        else blueprint
                    )
                    # Expose a larger portion of the same dial at the open blocker edge first, then opposite edge.
                    edges = ((pref_sign, 0.32), (opp_sign, 0.32)) if calibrated else ((opp_sign, 0.17),)
                    tried = [target_obj]
                    for attempt, (sign, min_ratio) in enumerate(edges, 1):
                        alt_objects = _screen_messy_visible_sliver_pose(
                            retry_bp, cam1, render_fn, side_sign=sign, check_initial=False, min_ratio=min_ratio
                        )
                        candidate = next(o for o in alt_objects if o.is_target)
                        if candidate in tried:
                            continue
                        tried.append(candidate)
                        active_objects = alt_objects
                        target_obj = candidate
                        rgb1_raw, idx1, z1 = render_fn(active_objects, cam1, f"view1_full_alt{attempt}", False)
                        jpeg1, sha1, pre1, dec1 = prepare_certified_observation(rgb1_raw)
                        try:
                            vis_t, t_tier, t_reason = visible_tier(
                                target_obj, idx1, z1, dec1, f"solo_t_v1_alt{attempt}"
                            )
                        except ValueError as exc:
                            return _drop(f"t1_visible_layer_v:{exc}")
                        if is_answerable_tier(t_tier):
                            break
            if not is_answerable_tier(t_tier) or target_obj is None:
                return _drop(f"t1_visible_tier:{t_reason}")
            intervention = "occluder_remove"
            vis_stats_export[target_obj.object_id] = vis_t.to_dict()
            side_ans: InspectAnswer | None = None
            side_margins: dict[str, float] = {}
            if anchor_obj is not None:
                try:
                    vis_anc = _solo_stats(anchor_obj, cam1, idx1, z1, dec1, "solo_anc_v1")
                    lr_cert = certify_camera_left_right(vis_t, vis_anc)
                    if lr_cert.passed and lr_cert.label in ("left", "right"):
                        side_ans = lr_cert.label  # type: ignore[assignment]
                        side_margins = lr_cert.margins
                except ValueError:
                    pass

            modes = _select_probe_modes(4, local_rng, forced_mode=output_mode, task_family=blueprint.task_family)
            kinds = _select_question_kinds(4, local_rng)
            for p_idx, (pmode, wanted_kind) in enumerate(zip(modes, kinds, strict=True)):
                use_side = allow_t1_side and wanted_kind == "side" and side_ans is not None
                qkind = "side" if use_side else "presence"
                ans_val: InspectAnswer = side_ans if (use_side and side_ans is not None) else "yes"
                slot = QASlotSpec(
                    task_family="T1",
                    sub_bucket=blueprint.sub_bucket,
                    target=target_label,
                    surface=surf_name,
                    anchor=anchor_obj.label if anchor_obj is not None else None,
                    occluder=occ_label,
                    reference_frame="camera",
                    question_kind=qkind,
                    evidence="visible",
                    seen="photo1",
                    answer=ans_val,
                    next_action="none",
                    valid_next=("none",),
                    action_origin_view="photo1",
                )
                probe_specs.append(
                    (
                        f"p{p_idx}",
                        slot,
                        pmode,
                        f"t1_{blueprint.sub_bucket}_{qkind}",
                        side_margins if use_side else {},
                        t_tier,
                        "camera",
                        f"cf{p_idx}",
                        ("photo1",),
                    )
                )
        else:
            return _drop("t1_missing_target_obj")

        p1 = fam_dir / f"{blueprint.scene_id}_view1{CERTIFIED_IMAGE_EXT}"
        _write_certified_jpeg(jpeg1, p1)
        img_hashes.append(sha1)
        img_paths.append(str(p1.relative_to(output_root)).replace("\\", "/"))

    elif blueprint.task_family == "T2" and target_obj is not None and len(blueprint.cameras) >= 2:
        cam2 = blueprint.cameras[1]
        cam_views.append(cam2.view_id)
        cam_rolls.append(cam2.roll_deg)
        rgb2_raw, idx2, z2 = render_fn(blueprint.objects, cam2, "view2_full", False)
        jpeg2, sha2, pre2, dec2 = prepare_certified_observation(rgb2_raw)
        try:
            solo_rgb_v1, solo_t_v1, _ = render_fn((target_obj,), cam1, "solo_t_v1", True)
            solo_rgb_v2, solo_t_v2, _ = render_fn((target_obj,), cam2, "solo_t_v2", True)
            vis_v1 = _solo_stats(target_obj, cam1, idx1, z1, dec1, "solo_t_v1", solo_t_v1)
            vis_v2 = _solo_stats(target_obj, cam2, idx2, z2, dec2, "solo_t_v2", solo_t_v2)
            lm_v1 = {
                lid: _solo_stats(obj_by_id[lid], cam1, idx1, z1, dec1, f"solo_{lid}_v1")
                for lid in blueprint.landmark_ids
            }
            lm_v2 = {
                lid: _solo_stats(obj_by_id[lid], cam2, idx2, z2, dec2, f"solo_{lid}_v2")
                for lid in blueprint.landmark_ids
            }
        except ValueError as exc:
            return _drop(f"t2_layer_v:{exc}")

        objs_no_target = [o for o in blueprint.objects if not o.is_target]
        occ_v1_margins: dict[str, float] = {}
        occ_v2_margins: dict[str, float] = {}
        if vis_v1.visible_pixels == 0:
            rgb1_w2_raw, _, _ = render_fn(objs_no_target, cam1, "view1_cf_world2", False)
            _, _, pre1_w2, dec1_w2 = prepare_certified_observation(rgb1_w2_raw)
            occ_v1 = certify_counterfactual_occlusion(
                dec1,
                dec1_w2,
                vis_v1,
                _zero_vis_like(vis_v1),
                "yes",
                "no",
                is_opaque_enclosure=blueprint.is_opaque_enclosure,
                pre_encode_world1_u8=pre1,
                pre_encode_world2_u8=pre1_w2,
                structural_target_deleted=True,
                world1_pass_id="view1_full",
                world2_pass_id="view1_cf_world2",
            )
            if not occ_v1.passed:
                return _drop(f"t2_v1_layer_o:{occ_v1.reason}")
            occ_v1_margins = occ_v1.margins

        # P0-4: Recompute T2 still_hidden Next strictly from PHOTO 2 (`cam2`) using joint evidence `H(cam1) ∩ H(cam2)`!
        still_next: NextViewAction = "none"
        still_valid: tuple[str, ...] = ("none",)
        if vis_v2.visible_pixels == 0:
            rgb2_w2_raw, _, _ = render_fn(objs_no_target, cam2, "view2_cf_world2", False)
            _, _, pre2_w2, dec2_w2 = prepare_certified_observation(rgb2_w2_raw)
            occ_v2 = certify_counterfactual_occlusion(
                dec2,
                dec2_w2,
                vis_v2,
                _zero_vis_like(vis_v2),
                "yes",
                "no",
                is_opaque_enclosure=blueprint.is_opaque_enclosure,
                pre_encode_world1_u8=pre2,
                pre_encode_world2_u8=pre2_w2,
                structural_target_deleted=True,
                world1_pass_id="view2_full",
                world2_pass_id="view2_cf_world2",
            )
            if not occ_v2.passed:
                return _drop(f"t2_v2_layer_o:{occ_v2.reason}")
            occ_v2_margins = occ_v2.margins

            if vis_v1.visible_pixels == 0:
                nv2 = next_view_label(blueprint.scaffold, cam2, blueprint.query, prior_cams=(cam1,))
                if nv2 is not None and nv2["Evidence"] == "hidden" and nv2["Next"] != "none":
                    still_next = nv2["Next"]
                    still_valid = tuple(nv2["valid_next"])

        t2_cert = certify_two_view_reconciliation(
            vis_v1,
            vis_v2,
            lm_v1,
            lm_v2,
            visible_answer="yes",
            still_hidden_next=still_next,
            still_hidden_valid_next=still_valid,
            still_hidden_origin="photo2",
            is_opaque_enclosure=blueprint.is_opaque_enclosure,
        )
        if not t2_cert.passed:
            return _drop(f"t2_reconcile:{t2_cert.reason}")
        t2_calibrated = _has_calibrated_dial(blueprint, target_obj)
        if t2_cert.evidence == "visible":
            is_t2_reveal = t2_cert.sub_bucket in ("reveals", "reveals_order_swap")
            checks_t2 = (
                [("v1", cam1, idx1, solo_t_v1, dec1, vis_v1)]
                if (is_t2_reveal and t2_cert.seen == "photo1")
                else (
                    [("v2", cam2, idx2, solo_t_v2, dec2, vis_v2)]
                    if is_t2_reveal
                    else [
                        ("v1", cam1, idx1, solo_t_v1, dec1, vis_v1),
                        ("v2", cam2, idx2, solo_t_v2, dec2, vis_v2),
                    ]
                )
            )
            for vtag, vcam, vidx, vsolo, vdec, vstats in checks_t2:
                if t2_calibrated:
                    clk_err = _clock_detail_error(target_obj, vidx, vdec, vsolo, calibrated_view=vcam)
                    if clk_err is not None:
                        return _drop(f"t2_{vtag}_recognizability:{clk_err}")
                recog_err = _visible_target_recognizability_error(
                    blueprint,
                    target_obj,
                    vcam,
                    vidx,
                    vsolo,
                    vdec,
                    vstats,
                    min_luma_u8=REVEAL_MIN_VISIBLE_LUMA_U8,
                    min_unoccluded_ratio=T2_REVEAL_MIN_UNOCCLUDED_RATIO if is_t2_reveal else None,
                    min_visible_pixels=REVEAL_MIN_VISIBLE_PIXELS if not t2_calibrated else None,
                    min_cc_side_px=REVEAL_MIN_CC_SIDE_PX if not t2_calibrated else None,
                    check_min_luma=not t2_calibrated,
                )
                if recog_err is not None:
                    return _drop(f"t2_{vtag}_recognizability:{recog_err}")
        elif t2_cert.evidence == "hidden":
            # Gate-2 Opus (#333): matched solo luminance + size checks on T2 still_hidden rows (zero dark/tiny => hidden cue!).
            for vtag, vcam, vsolo, vsrgb in (
                ("v1", cam1, solo_t_v1, solo_rgb_v1),
                ("v2", cam2, solo_t_v2, solo_rgb_v2),
            ):
                sl_err = _solo_target_luma_error(
                    blueprint,
                    target_obj,
                    vcam,
                    vsolo,
                    vsrgb,
                    render_fn,
                    f"solo_t_{vtag}",
                    min_luma_u8=REVEAL_MIN_VISIBLE_LUMA_U8,
                    min_solo_pixels=T2_HIDDEN_MIN_SOLO_PIXELS,
                )
                if sl_err is not None:
                    return _drop(f"t2_hidden_{vtag}_recognizability:{sl_err}")

        # P1-11: Optionally certify side answer in the witnessing photo for 40% T2 side questions!
        t2_side_ans: InspectAnswer | None = None
        t2_side_margins: dict[str, float] = {}
        if t2_cert.evidence == "visible" and anchor_obj is not None:
            witness_cam = cam1 if t2_cert.seen == "photo1" else cam2
            witness_idx, witness_z, witness_dec = (idx1, z1, dec1) if t2_cert.seen == "photo1" else (idx2, z2, dec2)
            witness_t_vis = vis_v1 if t2_cert.seen == "photo1" else vis_v2
            try:
                witness_anc_vis = _solo_stats(
                    anchor_obj, witness_cam, witness_idx, witness_z, witness_dec, "solo_t2_anc"
                )
                lr_t2 = certify_camera_left_right(witness_t_vis, witness_anc_vis)
                if lr_t2.passed and lr_t2.label in ("left", "right"):
                    t2_side_ans = lr_t2.label  # type: ignore[assignment]
                    t2_side_margins = lr_t2.margins
            except ValueError:
                pass

        if t2_cert.sub_bucket == "still_hidden":
            intervention = "non_resolving_view2"
        elif t2_cert.sub_bucket == "reveals_order_swap":
            intervention = "order_swap"
        else:
            intervention = "camera_orbit"

        actual_t2_sep_deg = measured_horizontal_separation_deg(cam1, cam2, blueprint.scaffold.occluder_box.center)
        if not (T2_BASELINE_MIN_DEG <= actual_t2_sep_deg <= T2_BASELINE_MAX_DEG):
            return _drop(
                f"t2_baseline_out_of_band({t2_cert.sub_bucket}={actual_t2_sep_deg:.2f},"
                f"band=[{T2_BASELINE_MIN_DEG},{T2_BASELINE_MAX_DEG}])"
            )
        vis_stats_export["target_v1"] = vis_v1.to_dict()
        vis_stats_export["target_v2"] = vis_v2.to_dict()
        obs_stats = {
            "shared_landmarks": ",".join(t2_cert.shared_landmarks),
            "v1_max_u8_diff": occ_v1_margins.get("max_u8_diff", 0.0),
            "v2_max_u8_diff": occ_v2_margins.get("max_u8_diff", 0.0),
            "v1_patch16_u8_diff": occ_v1_margins.get("max_16x16_patch_mean_u8_diff", 0.0),
            "v2_patch16_u8_diff": occ_v2_margins.get("max_16x16_patch_mean_u8_diff", 0.0),
            "t2_baseline_deg": actual_t2_sep_deg,
            "signed_orbit_deg": compute_signed_t2_orbit_deg(cam1, cam2, blueprint.scaffold.occluder_box.center),
            "t2_flip_pair": blueprint.t2_flip_pair,
        }

        modes = _select_probe_modes(4, local_rng, forced_mode=output_mode, task_family=blueprint.task_family)
        kinds = _select_question_kinds(4, local_rng)
        for p_idx, (pmode, wanted_kind) in enumerate(zip(modes, kinds, strict=True)):
            use_side = wanted_kind == "side" and (t2_cert.evidence == "hidden" or t2_side_ans is not None)
            qkind = "side" if use_side else "presence"
            ans_val = (
                t2_side_ans
                if (use_side and t2_cert.evidence == "visible" and t2_side_ans is not None)
                else t2_cert.answer
            )
            slot = QASlotSpec(
                task_family="T2",
                sub_bucket=t2_cert.sub_bucket or blueprint.sub_bucket,
                target=target_label,
                surface=surf_name,
                anchor=anchor_obj.label if anchor_obj is not None else None,
                occluder=occ_label,
                reference_frame="camera",
                question_kind=qkind,
                evidence=t2_cert.evidence,
                seen=t2_cert.seen,
                answer=ans_val,
                next_action=t2_cert.next_action,
                valid_next=t2_cert.valid_next,
                action_origin_view="photo2",
            )
            probe_specs.append(
                (
                    f"p{p_idx}",
                    slot,
                    pmode,
                    f"t2_{t2_cert.sub_bucket}_{qkind}",
                    t2_side_margins if use_side else {},
                    t2_cert.tier,
                    "camera",
                    f"cf{p_idx}",
                    t2_cert.valid_seen,
                )
            )

        for view_idx, jbytes, jsha in ((1, jpeg1, sha1), (2, jpeg2, sha2)):
            pv = fam_dir / f"{blueprint.scene_id}_view{view_idx}{CERTIFIED_IMAGE_EXT}"
            _write_certified_jpeg(jbytes, pv)
            img_hashes.append(jsha)
            img_paths.append(str(pv.relative_to(output_root)).replace("\\", "/"))

    elif blueprint.task_family == "T3" and target_obj is not None and blueprint.subject_object_id is not None:
        subject_obj = obj_by_id[blueprint.subject_object_id]
        try:
            vis_sub = _solo_stats(subject_obj, cam1, idx1, z1, dec1, "solo_sub_v1")
            vis_tgt = _solo_stats(target_obj, cam1, idx1, z1, dec1, "solo_tgt_v1")
        except ValueError as exc:
            return _drop(f"t3_layer_v:{exc}")
        intervention = "subject_rotation"

        if blueprint.is_directed_anchor and blueprint.directed_anchor_object_id is not None:
            anc_obj = obj_by_id[blueprint.directed_anchor_object_id]
            try:
                vis_anc = _solo_stats(anc_obj, cam1, idx1, z1, dec1, "solo_anc_v1")
            except ValueError as exc:
                return _drop(f"t3_directed_anchor_layer_v:{exc}")
            cert_da = certify_directed_anchor_left_right(subject_obj, anc_obj, target_obj, vis_sub, vis_anc, vis_tgt)
            cert_cam = certify_camera_left_right(vis_tgt, subject_obj and vis_sub)
            if not (cert_da.passed and cert_da.label in ("left", "right")):
                return _drop(f"t3_directed_anchor:{cert_da.reason}")
            vis_stats_export[subject_obj.object_id] = vis_sub.to_dict()
            vis_stats_export[anc_obj.object_id] = vis_anc.to_dict()
            vis_stats_export[target_obj.object_id] = vis_tgt.to_dict()
            modes = _select_probe_modes(4, local_rng, forced_mode=output_mode, task_family=blueprint.task_family)
            for p_idx, pmode in enumerate(modes):
                use_cam = p_idx == 3 and cert_cam.passed and cert_cam.label in ("left", "right")
                rframe: ReferenceFrame = "camera" if use_cam else "subject"
                ans_lbl: InspectAnswer = cert_cam.label if use_cam else cert_da.label  # type: ignore[assignment]
                slot = QASlotSpec(
                    task_family="T3",
                    sub_bucket=blueprint.sub_bucket,
                    target=target_label,
                    surface=surf_name,
                    anchor=subject_obj.label if use_cam else anc_obj.label,
                    subject=subject_obj.label,
                    reference_frame=rframe,
                    question_kind="side",
                    evidence="visible",
                    seen="photo1",
                    answer=ans_lbl,
                    next_action="none",
                    valid_next=("none",),
                    action_origin_view="photo1",
                    is_directed_anchor=(not use_cam),
                )
                probe_specs.append(
                    (
                        f"p{p_idx}_{'cam' if use_cam else 'da'}",
                        slot,
                        pmode,
                        "t3_camera_lr" if use_cam else "t3_directed_anchor_lr",
                        cert_cam.margins if use_cam else cert_da.margins,
                        cert_cam.tier if use_cam else cert_da.tier,
                        rframe,
                        f"cf{p_idx}",
                        ("photo1",),
                    )
                )
        else:
            cert_sub = certify_subject_left_right(subject_obj, target_obj, vis_sub, vis_tgt)
            cert_cam = certify_camera_left_right(vis_tgt, vis_sub)
            if not (cert_sub.passed and cert_sub.label in ("left", "right")):
                return _drop(f"t3_subject:{cert_sub.reason}")
            if not (cert_cam.passed and cert_cam.label in ("left", "right")):
                return _drop(f"t3_camera:{cert_cam.reason}")

            vis_stats_export[subject_obj.object_id] = vis_sub.to_dict()
            vis_stats_export[target_obj.object_id] = vis_tgt.to_dict()

            modes = _select_probe_modes(4, local_rng, forced_mode=output_mode, task_family=blueprint.task_family)
            frame_plan: list[tuple[ReferenceFrame, InspectAnswer, dict[str, float], ObservabilityTier]] = [
                ("subject", cert_sub.label, cert_sub.margins, cert_sub.tier),  # type: ignore[list-item]
                ("subject", cert_sub.label, cert_sub.margins, cert_sub.tier),  # type: ignore[list-item]
                ("camera", cert_cam.label, cert_cam.margins, cert_cam.tier),  # type: ignore[list-item]
                ("camera", cert_cam.label, cert_cam.margins, cert_cam.tier),  # type: ignore[list-item]
            ]
            for p_idx, (pmode, (rframe, ans_lbl, margins, p_tier)) in enumerate(zip(modes, frame_plan, strict=True)):
                slot = QASlotSpec(
                    task_family="T3",
                    sub_bucket=blueprint.sub_bucket,
                    target=target_label,
                    surface=surf_name,
                    anchor=subject_obj.label,
                    subject=subject_obj.label,
                    reference_frame=rframe,
                    question_kind="side",
                    evidence="visible",
                    seen="photo1",
                    answer=ans_lbl,
                    next_action="none",
                    valid_next=("none",),
                    action_origin_view="photo1",
                    is_directed_anchor=False,
                )
                probe_specs.append(
                    (
                        f"p{p_idx}_{rframe}",
                        slot,
                        pmode,
                        f"t3_{rframe}_lr",
                        margins,
                        p_tier,
                        rframe,
                        f"cf{p_idx}",
                        ("photo1",),
                    )
                )

        p1 = fam_dir / f"{blueprint.scene_id}_view1{CERTIFIED_IMAGE_EXT}"
        _write_certified_jpeg(jpeg1, p1)
        img_hashes.append(sha1)
        img_paths.append(str(p1.relative_to(output_root)).replace("\\", "/"))
    else:
        return _drop("unsupported_task_or_missing_objects")

    samples: list[FactorySampleRecord] = []
    certs: list[GVOLCertificate] = []
    for suffix, slot, pmode, rel_type, g_margins, p_tier, rframe, cf_id, v_seen in probe_specs:
        # Gate-2 Codex (#332): T1/T2 pools contain hidden rows that ALWAYS include an abstention choice; omitting it on
        # visible/absent rows lets text alone rule out hidden! Keep include_abstention_option=True (`slot_fc_prob=0.0`)
        # across all standard T1/T2 MCQs unless an isolated forced-choice calibration caller sets it explicitly.
        # T3 has zero hidden rows and keeps its explicit `mcq_cohort` tag.
        slot_fc_prob = (0.88 if blueprint.partition == "train" else 0.25) if slot.task_family == "T3" else 0.0

        qa = build_sample_from_slots(
            slot,
            local_rng,
            mode=pmode,
            include_abstention_option=include_abstention_option,
            forced_choice_prob=slot_fc_prob,
            partition=blueprint.partition,
        )
        mcq_cohort = (
            "forced_choice_calibration"
            if (qa.mode == "mcq_bare" and qa.include_abstention_option is False)
            else "abstention_enabled"
        )
        cert_obj = GVOLCertificate(
            family_id=blueprint.family_id,
            scene_id=blueprint.scene_id,
            counterfactual_id=f"{blueprint.scene_id}_{cf_id}",
            task_family=blueprint.task_family,
            sub_bucket=slot.sub_bucket,
            intervention=intervention,
            environment=blueprint.environment,
            reference_frame=rframe,
            relation_type=rel_type,
            subject_id=blueprint.subject_object_id,
            target_a_id=blueprint.target_object_id,
            target_b_id=blueprint.anchor_object_id if blueprint.task_family == "T3" else None,
            occluder_id=blueprint.occluder_object_id,
            evidence=qa.evidence,
            seen=qa.seen,
            label=qa.inspect_answer,
            next_action=qa.next_action,
            is_unanswerable=(qa.evidence == "hidden"),
            observability_tier=p_tier,
            valid_next=qa.valid_next,
            geometry_margins=g_margins,
            visibility_stats=vis_stats_export,
            observability_stats=obs_stats,
            asset_ids=tuple(a.asset_id for a in blueprint.assets),
            asset_licenses=license_ledger,
            camera_views=tuple(cam_views),
            image_sha256=tuple(img_hashes),
            clutter_count=blueprint.clutter_count,
            is_opaque_enclosure=blueprint.is_opaque_enclosure,
            tri_count=blueprint.tri_count,
            partition=blueprint.partition,
            hdri_id=blueprint.hdri_id,
            bundle_id=blueprint.bundle_id,
            bundle_type=blueprint.bundle_type,
            cell_id=blueprint.cell_id,
            action_origin_view=qa.action_origin_view,
            include_abstention_option=qa.include_abstention_option,
            is_directed_anchor=qa.is_directed_anchor,
            valid_seen=v_seen,
            extra={
                "compute_device": blueprint.render_config.compute_device,
                "spp": blueprint.render_config.spp,
                "use_adaptive_sampling": blueprint.render_config.use_adaptive_sampling,
                "sobol_seed": blueprint.render_config.sobol_seed,
                "shared_isp_seed": blueprint.render_config.shared_isp_seed,
                "sampling_pattern": blueprint.render_config.sampling_pattern,
                "template_id": qa.template_id,
                "mcq_cohort": mcq_cohort,
                "hidden_archetype": blueprint.hidden_archetype,
                "target_referent": blueprint.target_referent,
                "t2_baseline_deg": obs_stats.get("t2_baseline_deg", blueprint.t2_baseline_deg),
                "signed_orbit_deg": obs_stats.get("signed_orbit_deg"),
                "t2_flip_pair": obs_stats.get("t2_flip_pair", blueprint.t2_flip_pair),
                "camera_rolls_deg": list(cam_rolls),
                "image_format": CERTIFIED_IMAGE_FORMAT,
                "png_compress_level": PNG_COMPRESS_LEVEL,
            },
        )
        sample = FactorySampleRecord(
            id=f"{blueprint.scene_id}_{suffix}_{qa.mode}",
            family_id=blueprint.family_id,
            scene_id=blueprint.scene_id,
            task_family=blueprint.task_family,
            sub_bucket=slot.sub_bucket,
            mode=qa.mode,
            environment=blueprint.environment,
            reference_frame=rframe,
            images=tuple(img_paths),
            question=qa.prompt,
            answer=qa.answer,
            evidence=qa.evidence,
            seen=qa.seen,
            inspect_answer=qa.inspect_answer,
            next_action=qa.next_action,
            valid_next=qa.valid_next,
            gold_option=qa.gold_option,
            abstention_option=qa.abstention_option,
            is_unanswerable=(qa.evidence == "hidden"),
            observability_tier=p_tier,
            probe_type=blueprint.bundle_type or f"{blueprint.task_family.lower()}_{slot.sub_bucket}",
            group_id=blueprint.bundle_id or blueprint.family_id,
            certificate=cert_obj,
            partition=blueprint.partition,
            hdri_id=blueprint.hdri_id,
            bundle_id=blueprint.bundle_id,
            bundle_type=blueprint.bundle_type,
            cell_id=blueprint.cell_id,
            action_origin_view=qa.action_origin_view,
            include_abstention_option=qa.include_abstention_option,
            is_directed_anchor=qa.is_directed_anchor,
            valid_seen=v_seen,
            template_id=qa.template_id,
        )
        samples.append(sample)
        certs.append(cert_obj)

    (fam_dir / "record.jsonl").write_text(
        "\n".join(json.dumps(s.to_dict(), ensure_ascii=False) for s in samples) + "\n",
        encoding="utf-8",
    )
    (fam_dir / "certificates.jsonl").write_text(
        "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in certs) + "\n",
        encoding="utf-8",
    )
    (fam_dir / "certificate.json").write_text(
        json.dumps(certs[0].to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return samples


def certify_and_export_blueprint_cpu(
    blueprint: SceneBlueprint,
    output_root: Path,
    *,
    rng: random.Random | None = None,
    proxy_size: tuple[int, int] = (168, 120),
    output_mode: OutputMode | None = None,
    include_abstention_option: bool | None = None,
    drop_reason_out: dict[str, str] | None = None,
) -> list[FactorySampleRecord]:
    """Run the full CPU proxy render -> G-V-O-L certification -> multi-probe phrasing -> family-grouped export."""
    pw, ph = proxy_size

    def _cpu_render(
        objs: Any,
        cam: CameraSpec,
        _tag: str,
        _is_mask_only: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return raycast_cpu_passes(
            objs,
            cam,
            width_px=pw,
            height_px=ph,
            environment=blueprint.environment,
            visible_walls=blueprint.scaffold.visible_walls if len(objs) > 1 else (),
            room_bounds=blueprint.scaffold.room_bounds if len(objs) > 1 else None,
            hdri_id=blueprint.hdri_id,
            hdri_yaw_deg=blueprint.hdri_yaw_deg,
            window_side=blueprint.window_side,
        )

    return _certify_and_export_with_renderer(
        blueprint,
        output_root,
        _cpu_render,
        rng=rng,
        output_mode=output_mode,
        include_abstention_option=include_abstention_option,
        drop_reason_out=drop_reason_out,
    )


# --- Complete TRACE-CF-Bench Bundles A–D Counterfactual Family Generator (P0-5 & Section 5.2) ---


def _analyze_layer_o_diff_map(
    w1_u8: np.ndarray,
    w2_u8: np.ndarray,
    index_ob: np.ndarray | None,
    pass_to_object_id: dict[int, str],
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute max diff coordinate/channel, worst 16x16 patch origin/mean, receiver ID, and 10x diff RGB."""
    diff = np.abs(w1_u8.astype(np.int16) - w2_u8.astype(np.int16))
    flat_idx = int(np.argmax(diff))
    y_max, x_max, c_max = (int(v) for v in np.unravel_index(flat_idx, diff.shape))
    max_val = int(diff[y_max, x_max, c_max])

    p_mean = diff.mean(axis=2, dtype=np.float64)
    ph = min(16, int(p_mean.shape[0]))
    pw = min(16, int(p_mean.shape[1]))
    csum = np.pad(p_mean, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    box_means = (csum[ph:, pw:] - csum[:-ph, pw:] - csum[ph:, :-pw] + csum[:-ph, :-pw]) / float(ph * pw)
    best_p_flat = int(np.argmax(box_means))
    py, px = (int(v) for v in np.unravel_index(best_p_flat, box_means.shape))
    worst_patch_mean = float(box_means[py, px])

    receiver_pass = -1
    if index_ob is not None and index_ob.shape[:2] == w1_u8.shape[:2]:
        receiver_pass = int(round(float(index_ob[y_max, x_max])))
    elif index_ob is not None and index_ob.size > 0:
        sy = min(index_ob.shape[0] - 1, int(round(y_max * index_ob.shape[0] / max(1, w1_u8.shape[0]))))
        sx = min(index_ob.shape[1] - 1, int(round(x_max * index_ob.shape[1] / max(1, w1_u8.shape[1]))))
        receiver_pass = int(round(float(index_ob[sy, sx])))

    if receiver_pass == ROOM_ARCH_PASS_INDEX:
        receiver_id = "room_architecture"
    elif receiver_pass == 0:
        receiver_id = "background"
    elif receiver_pass in pass_to_object_id:
        receiver_id = pass_to_object_id[receiver_pass]
    else:
        receiver_id = f"pass_{receiver_pass}"

    amp_rgb = np.clip(diff.astype(np.int32) * 10, 0, 255).astype(np.uint8)
    stats = {
        "max_u8_diff": max_val,
        "mean_u8_diff": round(float(diff.mean()), 4),
        "p99_u8_diff": round(float(np.quantile(diff, 0.99)), 4),
        "max_coord_yx_c": [y_max, x_max, c_max],
        "worst_patch16_origin_yx": [py, px],
        "worst_patch16_mean_u8_diff": round(worst_patch_mean, 4),
        "receiver_pass_index": receiver_pass,
        "receiver_object_id": receiver_id,
    }
    return stats, amp_rgb


def _write_bundle_d_failure_diagnostics(
    fam_dir: Path,
    *,
    family_id: str,
    reason: str,
    attempts: list[dict[str, Any]],
    last_payload: dict[str, Any] | None,
    pass_to_object_id: dict[int, str],
) -> Path:
    """Persist Bundle D Layer-O diff PNGs + JSON diagnostics under `fam_dir` (retained across pass_root cleanup)."""
    diag_dir = fam_dir / "bundle_d_failure_diag"
    diag_dir.mkdir(parents=True, exist_ok=True)
    diff_reports: dict[str, Any] = {}
    if last_payload is not None:
        map_specs = (
            ("o1_pre", "pre_h1", "pre_h1_w2", "idx_h1"),
            ("o1_dec", "dec_h1", "dec_h1_w2", "idx_h1"),
            ("o2_pre", "pre_h2", "pre_h2_w2", "idx_h2"),
            ("o2_dec", "dec_h2", "dec_h2_w2", "idx_h2"),
        )
        for tag_key, k1, k2, kidx in map_specs:
            arr1 = last_payload.get(k1)
            arr2 = last_payload.get(k2)
            if isinstance(arr1, np.ndarray) and isinstance(arr2, np.ndarray) and arr1.shape == arr2.shape:
                st, amp_rgb = _analyze_layer_o_diff_map(arr1, arr2, last_payload.get(kidx), pass_to_object_id)
                diff_png = diag_dir / f"{tag_key}_diff.png"
                Image.fromarray(amp_rgb, mode="RGB").save(diff_png, format="PNG", compress_level=6)
                diff_reports[tag_key] = {**st, "diff_png": diff_png.name}
    payload = {
        "family_id": family_id,
        "bundle_type": "bundle_D_twoview",
        "reason": reason,
        "n_candidates_tried": len(attempts),
        "attempts": attempts,
        "last_diff_analysis": diff_reports,
    }
    (diag_dir / "diag.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return diag_dir


def _export_cf_bundle_with_renderer(
    family_index: int,
    bundle_type: BundleType,
    output_root: Path,
    render_fn_factory: Any,
    *,
    seed: int = 42,
    partition: PartitionName = "val",
    manifest: V5AssetManifest | None = None,
    output_mode: OutputMode = "inspect",
    include_abstention_option: bool | None = None,
    environment: EnvironmentKind | None = None,
    drop_reason_out: dict[str, str] | None = None,
    scaffold_measurer: Any | None = None,
) -> list[FactorySampleRecord]:
    """Generate, certify, and export ONE complete causal sibling bundle (`bundle_A_occ`..`bundle_D_twoview`).

    All cells in a bundle share the exact same world, lighting, HDRI, frozen target referent, and
    `shared_isp_seed`, changing ONLY the single controlled physical variable for that bundle type.
    """
    bundle_id = f"bnd_{partition}_{bundle_type}_{family_index:05d}"
    fam_id = f"fam_{partition}_{bundle_type}_{family_index:05d}"
    fam_dir = output_root / "families" / fam_id
    fam_dir.mkdir(parents=True, exist_ok=True)
    local_rng = random.Random(seed * 31_337 + family_index * 1009)

    def _drop(reason: str) -> list[FactorySampleRecord]:
        if drop_reason_out is not None:
            drop_reason_out["reason"] = reason
        return []

    def _build_record(
        bp: SceneBlueprint,
        *,
        cell_id: str,
        slot: QASlotSpec,
        rel_type: str,
        intervention: InterventionKind,
        tier: ObservabilityTier,
        margins: dict[str, float],
        obs_stats: dict[str, float | int | bool | str],
        vis_stats: dict[str, dict[str, float | int | bool | str | None]],
        img_paths: list[str],
        img_hashes: list[str],
        cam_views: list[str],
        valid_seen: tuple[str, ...],
        mode_override: OutputMode | None = None,
    ) -> tuple[FactorySampleRecord, GVOLCertificate]:
        # Gate-2 Codex (#332): freeze stem, template_id, option set, and (A)-(D) permutation identically across
        # all visual-intervention CF siblings (never advance shared mutable RNG or branch on cell_id/evidence!).
        sibling_key = (
            f"{partition}:{seed}:{family_index}:{bundle_type}:{slot.task_family}:"
            f"{slot.reference_frame}:{slot.question_kind}"
        )
        sibling_seed = int(hashlib.sha256(sibling_key.encode("utf-8")).hexdigest()[:16], 16)
        sibling_rng = random.Random(sibling_seed)
        qa = build_sample_from_slots(
            slot,
            sibling_rng,
            mode=mode_override or output_mode,
            include_abstention_option=include_abstention_option,
            forced_choice_prob=0.0,
            partition=partition,
        )
        mcq_cohort = (
            "forced_choice_calibration"
            if (qa.mode == "mcq_bare" and qa.include_abstention_option is False)
            else "abstention_enabled"
        )
        lic = validate_asset_licenses(list(bp.assets))
        cert = GVOLCertificate(
            family_id=fam_id,
            scene_id=f"{fam_id}_{cell_id}",
            counterfactual_id=f"{bundle_id}_{cell_id}",
            task_family=slot.task_family,
            sub_bucket=slot.sub_bucket,
            intervention=intervention,
            environment=bp.environment,
            reference_frame=slot.reference_frame,
            relation_type=rel_type,
            subject_id=bp.subject_object_id,
            target_a_id=bp.target_object_id,
            target_b_id=bp.anchor_object_id if slot.task_family == "T3" else None,
            occluder_id=bp.occluder_object_id,
            evidence=qa.evidence,
            seen=qa.seen,
            label=qa.inspect_answer,
            next_action=qa.next_action,
            is_unanswerable=(qa.evidence == "hidden"),
            observability_tier=tier,
            valid_next=qa.valid_next,
            geometry_margins=margins,
            visibility_stats=vis_stats,
            observability_stats=obs_stats,
            asset_ids=tuple(a.asset_id for a in bp.assets),
            asset_licenses=lic,
            camera_views=tuple(cam_views),
            image_sha256=tuple(img_hashes),
            clutter_count=bp.clutter_count,
            is_opaque_enclosure=bp.is_opaque_enclosure,
            tri_count=bp.tri_count,
            partition=partition,
            hdri_id=bp.hdri_id,
            bundle_id=bundle_id,
            bundle_type=bundle_type,
            cell_id=cell_id,
            action_origin_view=qa.action_origin_view,
            include_abstention_option=qa.include_abstention_option,
            is_directed_anchor=qa.is_directed_anchor,
            valid_seen=valid_seen,
            extra={
                "compute_device": bp.render_config.compute_device,
                "spp": bp.render_config.spp,
                "shared_isp_seed": bp.render_config.shared_isp_seed,
                "template_id": qa.template_id,
                "mcq_cohort": mcq_cohort,
                "target_referent": bp.target_referent,
                "t2_baseline_deg": obs_stats["baseline_deg"] if slot.task_family == "T2" else bp.t2_baseline_deg,
                "signed_orbit_deg": (
                    compute_signed_t2_orbit_deg(bp.cameras[0], bp.cameras[1], bp.scaffold.occluder_box.center)
                    if slot.task_family == "T2" and len(bp.cameras) >= 2
                    else None
                ),
                "t2_flip_pair": bp.t2_flip_pair if slot.task_family == "T2" else None,
            },
        )
        rec = FactorySampleRecord(
            id=f"{bundle_id}_{cell_id}_{qa.mode}",
            family_id=fam_id,
            scene_id=f"{fam_id}_{cell_id}",
            task_family=slot.task_family,
            sub_bucket=slot.sub_bucket,
            mode=qa.mode,
            environment=bp.environment,
            reference_frame=slot.reference_frame,
            images=tuple(img_paths),
            question=qa.prompt,
            answer=qa.answer,
            evidence=qa.evidence,
            seen=qa.seen,
            inspect_answer=qa.inspect_answer,
            next_action=qa.next_action,
            valid_next=qa.valid_next,
            gold_option=qa.gold_option,
            abstention_option=qa.abstention_option,
            is_unanswerable=(qa.evidence == "hidden"),
            observability_tier=tier,
            probe_type=bundle_type,
            group_id=bundle_id,
            certificate=cert,
            partition=partition,
            hdri_id=bp.hdri_id,
            bundle_id=bundle_id,
            bundle_type=bundle_type,
            cell_id=cell_id,
            action_origin_view=qa.action_origin_view,
            include_abstention_option=qa.include_abstention_option,
            is_directed_anchor=qa.is_directed_anchor,
            valid_seen=valid_seen,
            template_id=qa.template_id,
        )
        return rec, cert

    def _write_obs(jbytes: bytes, jsha: str, fname: str) -> tuple[str, str]:
        p = fam_dir / fname
        _write_certified_jpeg(jbytes, p)
        return str(p.relative_to(output_root)).replace("\\", "/"), jsha

    records: list[FactorySampleRecord] = []
    certs: list[GVOLCertificate] = []
    within_type_ord = family_index // 4

    if bundle_type == "bundle_A_occ":
        # 4 cells: closed_present, closed_deleted, open_present, open_deleted (5-sided open-top & open-back parity!)
        arch_a: HiddenArchetype = "open_top_enclosure" if (within_type_ord % 2 == 0) else "open_back_enclosure"
        bp = generate_scene_blueprint(
            family_index,
            seed=seed,
            task_family="T1",
            sub_bucket="hidden",
            environment=environment or ("indoor" if family_index % 5 != 0 else "outdoor"),
            force_opaque_enclosure=False,
            force_hidden_archetype=arch_a,
            partition=partition,
            manifest=manifest,
        )
        if scaffold_measurer is not None:
            bp = rebuild_scaffold_with_measured_bounds(bp, scaffold_measurer(bp))
        render_fn = render_fn_factory(bp)
        cam_closed = bp.cameras[0]
        nv_closed = next_view_label(bp.scaffold, cam_closed, bp.query)
        if nv_closed is None or nv_closed["Evidence"] != "hidden" or nv_closed["Next"] == "none":
            return _drop(f"bundle_A_closed_nv_failed:{nv_closed}")

        objs_present = bp.objects
        objs_deleted = tuple(o for o in bp.objects if not o.is_target)
        target_obj = next(o for o in bp.objects if o.is_target)
        surf_name = "desk" if bp.environment == "indoor" else "table"

        # P0 Measured Composition Coverage Gate on strictly target-deleted mask (Bundle A closed view)
        blocker_passes_a = {o.pass_index for o in objs_deleted if o.is_occluder}
        _, idx_a_cov, _ = render_fn(objs_deleted, cam_closed, "a_comp_empty_mask", True)
        cov_ok_a, cov_m_a, cov_r_a = evaluate_camera_composition_coverage(
            idx_a_cov,
            blocker_pass_indices=blocker_passes_a,
            desk_pass_index=1,
            room_pass_index=ROOM_ARCH_PASS_INDEX,
            environment=bp.environment,
            require_room=(bp.environment == "indoor"),
        )
        if not cov_ok_a:
            return _drop(f"bundle_A_composition_coverage_failed:{cov_r_a}:{cov_m_a}")

        # Closed present & closed deleted MUST share single-encode dual-stage Layer-O proof!
        rgb_cp_raw, idx_cp, z_cp = render_fn(objs_present, cam_closed, "a_closed_present", False)
        rgb_cd_raw, _, _ = render_fn(objs_deleted, cam_closed, "a_closed_deleted", False)
        jpeg_cp, sha_cp, pre_cp, dec_cp = prepare_certified_observation(rgb_cp_raw)
        jpeg_cd, sha_cd, pre_cd, dec_cd = prepare_certified_observation(rgb_cd_raw)
        _, idx_solo_c, _ = render_fn((target_obj,), cam_closed, "a_solo_closed", True)
        try:
            vis_cp = compute_visibility_stats_from_passes(
                idx_cp,
                z_cp,
                idx_solo_c,
                pass_index=target_obj.pass_index,
                object_id=target_obj.object_id,
                cam_spec=cam_closed,
                rgb_u8=dec_cp,
            )
        except ValueError as exc:
            return _drop(f"bundle_A_closed_layer_v:{exc}")
        occ_cert = certify_counterfactual_occlusion(
            dec_cp,
            dec_cd,
            vis_cp,
            _zero_vis_like(vis_cp),
            "yes",
            "no",
            is_opaque_enclosure=False,
            pre_encode_world1_u8=pre_cp,
            pre_encode_world2_u8=pre_cd,
            structural_target_deleted=True,
            world1_pass_id="a_closed_present",
            world2_pass_id="a_closed_deleted",
        )
        if not occ_cert.passed:
            return _drop(f"bundle_A_closed_layer_o:{occ_cert.reason}")

        # Open view: move camera to revealing pose, checking feasible() on BOTH canonical AND fallback poses!
        c_o = bp.scaffold.occluder_box.center
        roll_open = sample_symmetric_camera_roll(local_rng)
        cam_open = canonical_pose(nv_closed["Next"], cam_closed, c_o, roll_deg=roll_open)
        nv_open = next_view_label(bp.scaffold, cam_open, bp.query) if feasible(cam_open, bp.scaffold) else None
        if nv_open is None or nv_open["Evidence"] != "absent":
            fb_raw = (
                (c_o[0], c_o[1] - 0.36, c_o[2] + 0.92)
                if arch_a == "open_top_enclosure"
                else (c_o[0], c_o[1] + 0.98, c_o[2] + 0.30)
            )
            fb_pos = _enforce_min_camera_distance(fb_raw, c_o, bp.scaffold.room_bounds)
            cam_open = CameraSpec(
                view_id="view_open",
                position_world=fb_pos,
                look_at_world=c_o,
                focal_length_mm_eq=cam_closed.focal_length_mm_eq,
                pitch_deg=camera_pitch_deg(fb_pos, c_o),
                roll_deg=roll_open,
                width_px=cam_closed.width_px,
                height_px=cam_closed.height_px,
            )
            if not feasible(cam_open, bp.scaffold):
                return _drop("bundle_A_open_cam_infeasible")
            nv_open = next_view_label(bp.scaffold, cam_open, bp.query)
            if nv_open is None or nv_open["Evidence"] != "absent":
                return _drop(f"bundle_A_open_not_absent:{nv_open}")

        rgb_op_raw, idx_op, z_op = render_fn(objs_present, cam_open, "a_open_present", False)
        rgb_od_raw, _, _ = render_fn(objs_deleted, cam_open, "a_open_deleted", False)
        jpeg_op, sha_op, _, dec_op = prepare_certified_observation(rgb_op_raw)
        jpeg_od, sha_od, _, _ = prepare_certified_observation(rgb_od_raw)
        _, idx_solo_o, _ = render_fn((target_obj,), cam_open, "a_solo_open", True)
        try:
            vis_op = compute_visibility_stats_from_passes(
                idx_op,
                z_op,
                idx_solo_o,
                pass_index=target_obj.pass_index,
                object_id=target_obj.object_id,
                cam_spec=cam_open,
                rgb_u8=dec_op,
            )
        except ValueError as exc:
            return _drop(f"bundle_A_open_layer_v:{exc}")
        op_tier, op_reason = certify_visibility_tier(vis_op)
        if op_tier != "visible_clear":
            return _drop(f"bundle_A_open_present_vis:{op_tier}:{op_reason}")
        if vis_op.luminance_rms_contrast < SLIVER_MIN_RMS_CONTRAST:
            return _drop(f"bundle_A_open_present_low_contrast:{vis_op.luminance_rms_contrast:.6f}")

        path_cp, sha_cp = _write_obs(jpeg_cp, sha_cp, f"closed_present{CERTIFIED_IMAGE_EXT}")
        path_cd, sha_cd = _write_obs(jpeg_cd, sha_cd, f"closed_deleted{CERTIFIED_IMAGE_EXT}")
        path_op, sha_op = _write_obs(jpeg_op, sha_op, f"open_present{CERTIFIED_IMAGE_EXT}")
        path_od, sha_od = _write_obs(jpeg_od, sha_od, f"open_deleted{CERTIFIED_IMAGE_EXT}")

        open_horiz_sep_deg = measured_horizontal_separation_deg(cam_closed, cam_open, c_o)
        open_vert_delta_m = round(cam_open.position_world[2] - cam_closed.position_world[2], 4)
        open_cam_stats: dict[str, float | int | bool | str] = {
            "archetype": arch_a,
            "camera_move_action": str(nv_closed["Next"]),
            "camera_horizontal_sep_deg": open_horiz_sep_deg,
            "camera_vertical_delta_m": open_vert_delta_m,
            "camera_roll_deg": cam_open.roll_deg,
        }

        cell_plan_a = [
            (
                "closed_present",
                QASlotSpec(
                    "T1",
                    "hidden",
                    bp.target_referent,
                    surf_name,
                    None,
                    None,
                    "box",
                    "camera",
                    "presence",
                    "hidden",
                    "none",
                    "unknown",
                    nv_closed["Next"],
                    tuple(nv_closed["valid_next"]),
                    "photo1",
                ),
                "occluder_insert",
                occ_cert.tier,
                {**occ_cert.margins, "archetype": arch_a, "camera_roll_deg": cam_closed.roll_deg},
                {target_obj.object_id: vis_cp.to_dict()},
                [path_cp],
                [sha_cp],
                [cam_closed.view_id],
                ("none",),
            ),
            (
                "closed_deleted",
                QASlotSpec(
                    "T1",
                    "hidden",
                    bp.target_referent,
                    surf_name,
                    None,
                    None,
                    "box",
                    "camera",
                    "presence",
                    "hidden",
                    "none",
                    "unknown",
                    nv_closed["Next"],
                    tuple(nv_closed["valid_next"]),
                    "photo1",
                ),
                "target_absent",
                occ_cert.tier,
                {**occ_cert.margins, "archetype": arch_a, "camera_roll_deg": cam_closed.roll_deg},
                {target_obj.object_id: _zero_vis_like(vis_cp).to_dict()},
                [path_cd],
                [sha_cd],
                [cam_closed.view_id],
                ("none",),
            ),
            (
                "open_present",
                QASlotSpec(
                    "T1",
                    "clear_visible",
                    bp.target_referent,
                    surf_name,
                    None,
                    None,
                    "box",
                    "camera",
                    "presence",
                    "visible",
                    "photo1",
                    "yes",
                    "none",
                    ("none",),
                    "photo1",
                ),
                # Actual intervention performed is camera motion into the open face (enclosure stays present!).
                "camera_orbit",
                op_tier,
                open_cam_stats,
                {target_obj.object_id: vis_op.to_dict()},
                [path_op],
                [sha_op],
                [cam_open.view_id],
                ("photo1",),
            ),
            (
                "open_deleted",
                QASlotSpec(
                    "T1",
                    "absent",
                    bp.target_referent,
                    surf_name,
                    None,
                    None,
                    "box",
                    "camera",
                    "presence",
                    "absent",
                    "none",
                    "no",
                    "none",
                    ("none",),
                    "photo1",
                ),
                "target_absent",
                "absent",
                {
                    "hidden_grid_count": 0,
                    "query_region_coverage": float(nv_open.get("query_region_coverage", 1.0)),
                    **open_cam_stats,
                },
                {},
                [path_od],
                [sha_od],
                [cam_open.view_id],
                ("none",),
            ),
        ]
        for cid, slot, interv, tier, ostats, vstats, ipaths, ihashes, cviews, vseen in cell_plan_a:
            r, c = _build_record(
                bp,
                cell_id=cid,
                slot=replace(slot, search_container="box"),
                rel_type=f"bundle_A_{cid}",
                intervention=interv,
                tier=tier,
                margins={},
                obs_stats=ostats,
                vis_stats=vstats,
                img_paths=ipaths,
                img_hashes=ihashes,
                cam_views=cviews,
                valid_seen=vseen,
            )  # type: ignore[arg-type]
            records.append(r)
            certs.append(c)

    elif bundle_type == "bundle_B_frame":
        # 4 cells: fixed camera & target; grounded dark-walnut wooden chair yaw {0 deg, 180 deg} x {subject, camera}
        # Always placed inside the real closed architectural room (never a floating tabletop over forest dirt!).
        bp0 = generate_scene_blueprint(
            family_index,
            seed=seed,
            task_family="T3",
            sub_bucket="facing_camera",
            environment=environment or "indoor",
            subject_kind="oriented_furniture",
            force_directed_anchor=False,
            partition=partition,
            manifest=manifest,
        )
        # Yaw 180 sibling: identical camera, target, clutter, HDRI; ONLY flip subject forward_world!
        objs_180 = tuple(
            ObjectPose3D(
                **{
                    **asdict(o),
                    "forward_world": (-o.forward_world[0], -o.forward_world[1], o.forward_world[2]),
                }
            )
            if o.object_id == bp0.subject_object_id
            else o
            for o in bp0.objects
        )
        render_fn = render_fn_factory(bp0)
        cam1 = bp0.cameras[0]
        sub0 = next(o for o in bp0.objects if o.object_id == bp0.subject_object_id)
        sub180 = next(o for o in objs_180 if o.object_id == bp0.subject_object_id)
        tgt = next(o for o in bp0.objects if o.is_target)
        surf_name = "desk" if bp0.environment == "indoor" else "table"

        # P0 Measured Composition Coverage Gate on strictly target-deleted mask (Bundle B primary view, #156)
        objs_no_t_b = tuple(o for o in bp0.objects if not o.is_target)
        blocker_passes_b = {o.pass_index for o in objs_no_t_b if o.is_occluder}
        _, idx_b_cov, _ = render_fn(objs_no_t_b, cam1, "b_comp_empty_mask", True)
        cov_ok_b, cov_m_b, cov_r_b = evaluate_camera_composition_coverage(
            idx_b_cov,
            blocker_pass_indices=blocker_passes_b,
            desk_pass_index=1,
            room_pass_index=ROOM_ARCH_PASS_INDEX,
            environment=bp0.environment,
            require_room=(bp0.environment == "indoor"),
        )
        if not cov_ok_b:
            return _drop(f"bundle_B_composition_coverage_failed:{cov_r_b}:{cov_m_b}")

        # A rear battery door can have high-contrast screws and seams. Only unknown clock meshes need a yaw search.
        dial_view = cam1 if _has_calibrated_dial(bp0, tgt) else None
        for suffix in ("",) if dial_view is not None else ("", "_target_turned"):
            if suffix:
                bp0 = replace(bp0, objects=_turn_target_around(bp0.objects))
                objs_180 = _turn_target_around(objs_180)
                tgt = next(o for o in bp0.objects if o.is_target)
            rgb0_raw, idx0, z0 = render_fn(bp0.objects, cam1, f"b_yaw0{suffix}", False)
            jpeg0, sha0, _, dec0 = prepare_certified_observation(rgb0_raw)
            _, idx_t0, _ = render_fn((tgt,), cam1, f"b_solo_tgt0{suffix}", True)
            detail_error = _clock_detail_error(tgt, idx0, dec0, idx_t0, calibrated_view=dial_view)
            if detail_error:
                continue
            rgb180_raw, idx180, z180 = render_fn(objs_180, cam1, f"b_yaw180{suffix}", False)
            jpeg180, sha180, _, dec180 = prepare_certified_observation(rgb180_raw)
            detail_error = _clock_detail_error(tgt, idx180, dec180, idx_t0, calibrated_view=dial_view)
            if not detail_error:
                break
        else:
            return _drop(f"bundle_B_target:{detail_error}")
        _, idx_s0, _ = render_fn((sub0,), cam1, "b_solo_sub0", True)
        _, idx_s180, _ = render_fn((sub180,), cam1, "b_solo_sub180", True)

        try:
            vis_s0 = compute_visibility_stats_from_passes(
                idx0, z0, idx_s0, pass_index=sub0.pass_index, object_id=sub0.object_id, cam_spec=cam1, rgb_u8=dec0
            )
            vis_t0 = compute_visibility_stats_from_passes(
                idx0, z0, idx_t0, pass_index=tgt.pass_index, object_id=tgt.object_id, cam_spec=cam1, rgb_u8=dec0
            )
            vis_s180 = compute_visibility_stats_from_passes(
                idx180,
                z180,
                idx_s180,
                pass_index=sub180.pass_index,
                object_id=sub180.object_id,
                cam_spec=cam1,
                rgb_u8=dec180,
            )
            vis_t180 = compute_visibility_stats_from_passes(
                idx180, z180, idx_t0, pass_index=tgt.pass_index, object_id=tgt.object_id, cam_spec=cam1, rgb_u8=dec180
            )
        except ValueError as exc:
            return _drop(f"bundle_B_layer_v:{exc}")

        cs0 = certify_subject_left_right(sub0, tgt, vis_s0, vis_t0)
        cc0 = certify_camera_left_right(vis_t0, vis_s0)
        cs180 = certify_subject_left_right(sub180, tgt, vis_s180, vis_t180)
        cc180 = certify_camera_left_right(vis_t180, vis_s180)
        if not (cs0.passed and cc0.passed and cs180.passed and cc180.passed):
            return _drop(
                f"bundle_B_cert_failed:s0={cs0.reason},c0={cc0.reason},s180={cs180.reason},c180={cc180.reason}"
            )
        if cs0.label == cs180.label or cc0.label != cc180.label:
            return _drop(
                f"bundle_B_flip_invariant_failed:s0={cs0.label},s180={cs180.label},c0={cc0.label},c180={cc180.label}"
            )

        path0, sha0 = _write_obs(jpeg0, sha0, f"yaw0{CERTIFIED_IMAGE_EXT}")
        path180, sha180 = _write_obs(jpeg180, sha180, f"yaw180{CERTIFIED_IMAGE_EXT}")

        cell_plan_b = [
            ("yaw0_subject", "subject", cs0.label, cs0.tier, cs0.margins, path0, sha0, vis_s0, vis_t0),
            ("yaw0_camera", "camera", cc0.label, cc0.tier, cc0.margins, path0, sha0, vis_s0, vis_t0),
            ("yaw180_subject", "subject", cs180.label, cs180.tier, cs180.margins, path180, sha180, vis_s180, vis_t180),
            ("yaw180_camera", "camera", cc180.label, cc180.tier, cc180.margins, path180, sha180, vis_s180, vis_t180),
        ]
        for cid, rframe, ans_l, tier, margins, ipath, isha, vs, vt in cell_plan_b:
            slot = QASlotSpec(
                "T3",
                "facing_camera" if "yaw0" in cid else "facing_away",
                bp0.target_referent,
                surf_name,
                sub0.label,
                sub0.label,
                None,
                rframe,  # type: ignore[arg-type]
                "side",
                "visible",
                "photo1",
                ans_l,  # type: ignore[arg-type]
                "none",
                ("none",),
                "photo1",
                False,
            )
            r, c = _build_record(
                bp0,
                cell_id=cid,
                slot=slot,
                rel_type=f"bundle_B_{cid}",
                intervention="subject_rotation",
                tier=tier,
                margins=margins,
                obs_stats={"camera_roll_deg": cam1.roll_deg},
                vis_stats={sub0.object_id: vs.to_dict(), tgt.object_id: vt.to_dict()},
                img_paths=[ipath],
                img_hashes=[isha],
                cam_views=[cam1.view_id],
                valid_seen=("photo1",),
            )
            records.append(r)
            certs.append(c)

    elif bundle_type == "bundle_C_sliver":
        # 2 cells: sliver_visible ([0.18, 0.40], >= 28px CC, contrast >= 0.14) vs occluded_hidden (0 px)
        # Scheduler parity: `(family_index // 4) % 2` guarantees BOTH side_blocker_right AND side_blocker_left!
        # Without weakening SLIVER_MIN_RMS_CONTRAST (0.14) or Layer O: pre-check hidden mask, screen sliver first,
        # break early after 2 low-contrast beauty rejections on the same pale hero, and retry a distinct same-partition hero.
        arch_c: HiddenArchetype = "side_blocker_right" if (within_type_ord % 2 == 0) else "side_blocker_left"
        excluded_c_heroes: set[str] = set(BUNDLE_C_EXCLUDED_TRAIN_HERO_IDS) if partition == "train" else set()
        max_c_hero_tries = 4
        last_c_drop_reason = "bundle_C_no_valid_018_040_sliver_found"
        winner_c: (
            tuple[
                SceneBlueprint,
                CameraSpec,
                dict[str, Any],
                ObjectPose3D,
                ObjectPose3D,
                str,
                bytes,
                str,
                ObjectVisibilityStats,
                ObservabilityTier,
                dict[str, float],
                bytes,
                str,
                ObjectVisibilityStats,
                CertResult,
            ]
            | None
        ) = None

        for hero_try in range(max_c_hero_tries):
            try:
                bp_hid = generate_scene_blueprint(
                    family_index,
                    seed=seed,
                    task_family="T1",
                    sub_bucket="hidden",
                    environment=environment or ("indoor" if family_index % 5 != 0 else "outdoor"),
                    force_opaque_enclosure=False,
                    force_hidden_archetype=arch_c,
                    partition=partition,
                    manifest=manifest,
                    exclude_target_asset_ids=excluded_c_heroes if excluded_c_heroes else None,
                    compact_max_height_override=BUNDLE_C_COMPACT_MAX_HEIGHT_M,
                    compact_max_xy_override=BUNDLE_C_COMPACT_MAX_XY_M,
                )
            except ValueError as exc:
                if hero_try == 0:
                    raise
                last_c_drop_reason = f"{last_c_drop_reason}|retry_exhausted:{exc}"
                break
            tgt_hid = next(o for o in bp_hid.objects if o.is_target)
            head_on_left = arch_c == "side_blocker_right"
            check_head = any(
                a.asset_id == tgt_hid.asset_id and a.sha256 == CARVED_ELEPHANT_GLTF_SHA256 for a in bp_hid.assets
            )
            if check_head:
                _, _, _, _, yaw = _horizontal_forward_and_yaw(tgt_hid.forward_world, tgt_hid.local_forward_axis)
                right = camera_basis(bp_hid.cameras[0])[2]
                projected_head = -math.cos(yaw) * right[0] - math.sin(yaw) * right[1]
                if abs(projected_head) < 0.8:
                    last_c_drop_reason = "bundle_C_elephant_not_in_profile"
                    excluded_c_heroes.add(tgt_hid.asset_id)
                    continue
                if (projected_head < 0) != head_on_left:
                    fx, fy, fz = tgt_hid.forward_world
                    tgt_hid = replace(tgt_hid, forward_world=(-fx, -fy, fz))
                    bp_hid = replace(bp_hid, objects=tuple(tgt_hid if o.is_target else o for o in bp_hid.objects))
            if scaffold_measurer is not None:
                bp_hid = rebuild_scaffold_with_measured_bounds(bp_hid, scaffold_measurer(bp_hid))
            render_fn = render_fn_factory(bp_hid)
            cam1 = bp_hid.cameras[0]
            nv_hid = next_view_label(bp_hid.scaffold, cam1, bp_hid.query)
            if nv_hid is None or nv_hid["Evidence"] != "hidden":
                last_c_drop_reason = f"bundle_C_hid_nv_failed:{nv_hid}"
                break

            tgt_hid = next(o for o in bp_hid.objects if o.is_target)
            occ_obj = next(o for o in bp_hid.objects if o.object_id == bp_hid.occluder_object_id)
            objs_no_t = tuple(o for o in bp_hid.objects if not o.is_target)
            surf_name = "desk" if bp_hid.environment == "indoor" else "table"

            # P1 Pre-Beauty Direct-Key Coverage Screen on Bundle C hidden pose (BOTH mirror signs s in (-1, +1)!)
            occ_objs_c = tuple(o for o in objs_no_t if o.is_occluder)
            if bp_hid.environment == "indoor" and occ_objs_c:
                ok_dk_c, _, _ = check_finite_aperture_direct_key_coverage(
                    tgt_hid.aabb(), occ_objs_c, window_signs=(-1.0, 1.0)
                )
                if not ok_dk_c:
                    h_pts_c = compute_hidden_grid(bp_hid.scaffold, cam1, bp_hid.query)
                    all_obs_c = bp_hid.scaffold.obstacles + bp_hid.scaffold.visible_walls
                    best_c_pt: tuple[float, tuple[float, float, float]] | None = None
                    for pt in h_pts_c:
                        cbox = AABB3D.from_center_extents(
                            (pt[0], pt[1], pt[2] + 0.5 * tgt_hid.height_m),
                            (tgt_hid.width_m, tgt_hid.depth_m, tgt_hid.height_m),
                        )
                        if any(cbox.intersects(ob, eps=1.0e-4) for ob in all_obs_c):
                            continue
                        if vis_frac(cbox.expanded(0.012), cam1, bp_hid.scaffold) > 0.0:
                            continue
                        ok_p, m_p, _ = check_finite_aperture_direct_key_coverage(
                            cbox, occ_objs_c, window_signs=(-1.0, 1.0)
                        )
                        if ok_p and (best_c_pt is None or m_p > best_c_pt[0]):
                            best_c_pt = (m_p, pt)
                    if best_c_pt is not None:
                        bpt_c = best_c_pt[1]
                        tgt_hid = replace(
                            tgt_hid,
                            position_world=(bpt_c[0], bpt_c[1], round(bpt_c[2] + 0.5 * tgt_hid.height_m, 4)),
                            support_surface_z=float(bpt_c[2]),
                        )
                        bp_hid = replace(
                            bp_hid,
                            objects=tuple(tgt_hid if o.is_target else o for o in bp_hid.objects),
                        )

            # P0 Measured Composition Coverage Gate on strictly target-deleted mask (Bundle C view)
            blocker_passes_c = {o.pass_index for o in objs_no_t if o.is_occluder}
            _, idx_c_cov, _ = render_fn(objs_no_t, cam1, "c_comp_empty_mask", True)
            cov_ok_c, cov_m_c, cov_r_c = evaluate_camera_composition_coverage(
                idx_c_cov,
                blocker_pass_indices=blocker_passes_c,
                desk_pass_index=1,
                room_pass_index=ROOM_ARCH_PASS_INDEX,
                environment=bp_hid.environment,
                require_room=(bp_hid.environment == "indoor"),
            )
            if not cov_ok_c:
                last_c_drop_reason = f"bundle_C_composition_coverage_failed:{cov_r_c}:{cov_m_c}"
                break

            # Fast 1-SPP hidden-pose pre-check BEFORE beauty passes (verifies 0 visible pixels in hidden pose!)
            try:
                _, idx_h_pre, _ = render_fn(bp_hid.objects, cam1, "c_hidden_pre_mask", True)
                _, idx_solo_h, _ = render_fn((tgt_hid,), cam1, "c_solo_hid", True)
            except ValueError as exc:
                last_c_drop_reason = f"bundle_C_hidden_pre_mask_error(hero={tgt_hid.asset_id}):{exc}"
                excluded_c_heroes.add(tgt_hid.asset_id)
                continue
            vis_h_pre_cnt = int((np.rint(idx_h_pre).astype(np.int32) == tgt_hid.pass_index).sum())
            solo_h_pre_cnt = int((np.rint(idx_solo_h).astype(np.int32) == tgt_hid.pass_index).sum())
            if vis_h_pre_cnt != 0 or solo_h_pre_cnt <= 0:
                last_c_drop_reason = f"bundle_C_hidden_pre_mask_failed(hero={tgt_hid.asset_id},vis={vis_h_pre_cnt},solo={solo_h_pre_cnt})"
                excluded_c_heroes.add(tgt_hid.asset_id)
                continue

            # 12x Bundle C Sliver Speedup: screen candidate nudges using 1-SPP MASK PASSES FIRST;
            # render full 64-SPP Cycles beauty ONLY for geometric survivors (bounded <= 6 beauty passes across 2 rows),
            # breaking early after 2 contrast rejections so low-contrast pale heroes immediately rotate same-partition!
            sign = -1.0 if bp_hid.hidden_archetype == "side_blocker_right" else 1.0
            dx_cam = occ_obj.position_world[0] - cam1.position_world[0]
            dy_occ = max((occ_obj.position_world[1] + 0.5 * occ_obj.depth_m) - cam1.position_world[1], 0.15)
            if bp_hid.scaffold.support_surfaces:
                surf_c = bp_hid.scaffold.support_surfaces[0]
                x_lo_c = surf_c.x_min + 0.5 * tgt_hid.width_m + 0.02
                x_hi_c = surf_c.x_max - 0.5 * tgt_hid.width_m - 0.02
                y_min_c = max(
                    occ_obj.aabb().y_max + 0.04 + 0.5 * tgt_hid.depth_m,
                    surf_c.y_min + 0.5 * tgt_hid.depth_m + 0.02,
                )
                y_max_c = surf_c.y_max - 0.5 * tgt_hid.depth_m - 0.02
            else:
                x_lo_c, x_hi_c, y_min_c, y_max_c = -0.85, 0.85, -0.14, 0.36
            non_tgt_boxes_c = [
                o.aabb().expanded(0.008)
                for o in bp_hid.objects
                if not o.is_target and o.category not in ("desk", "table")
            ]
            near_y = round(max(y_min_c, min(y_max_c, -0.10)), 4)
            cand_rows = [near_y, 0.02] if abs(near_y - 0.02) >= 0.04 else [0.02]

            best_sliver: tuple[bytes, str, ObjectVisibilityStats, ObservabilityTier, dict[str, float]] | None = None
            beauty_attempts_c = 0
            peripheral_slivers = 0
            max_beauty_attempts_c = 6
            low_contrast_fails = 0
            low_luma_fails = 0
            stage2_reasons: list[str] = []
            # Search outward/wider sliver exposures first (~0.28..0.40) so targets emerge clearly out of deep occluder shadow.
            sliver_fracs = (
                0.14,
                0.10,
                0.06,
                0.03,
                0.0,
                -0.03,
                -0.06,
                -0.09,
                -0.12,
                0.18,
                0.24,
                -0.16,
                -0.22,
                -0.28,
                -0.34,
                -0.40,
            )
            min_screen_ratio = max(BUNDLE_C_SLIVER_MIN_RATIO, BUNDLE_C_SCREEN_MIN_RATIO)
            for row_idx, tgt_y in enumerate(cand_rows):
                if (
                    best_sliver is not None
                    or beauty_attempts_c >= max_beauty_attempts_c
                    or low_contrast_fails >= 2
                    or low_luma_fails >= 3
                ):
                    break
                dy_tgt = max(tgt_y - cam1.position_world[1], 0.25)
                edge_x = cam1.position_world[0] + (dx_cam + sign * 0.5 * occ_obj.width_m) * (dy_tgt / dy_occ)
                for frac in sliver_fracs:
                    if beauty_attempts_c >= max_beauty_attempts_c or low_contrast_fails >= 2 or low_luma_fails >= 3:
                        break
                    cand_x = round(max(x_lo_c, min(x_hi_c, edge_x + sign * frac * tgt_hid.width_m)), 4)
                    cand_tgt = ObjectPose3D(
                        **{**asdict(tgt_hid), "position_world": (cand_x, tgt_y, tgt_hid.position_world[2])}
                    )
                    if any(cand_tgt.aabb().intersects(ob, eps=0.0) for ob in non_tgt_boxes_c):
                        continue
                    cand_objs = tuple(cand_tgt if o.is_target else o for o in bp_hid.objects)
                    tag_num = row_idx * 1000 + int((frac + 1.0) * 100)
                    # Stage 1: Fast 1-SPP mask-only geometric pre-screen (skip colliding candidate nudges cleanly!).
                    try:
                        _, idx_s, z_s = render_fn(cand_objs, cam1, f"c_sliver_screen_{tag_num}", True)
                        _, idx_solo_s, _ = render_fn((cand_tgt,), cam1, f"c_solo_s_{tag_num}", True)
                    except ValueError:
                        continue
                    vis_mask_s = np.rint(idx_s).astype(np.int32) == cand_tgt.pass_index
                    solo_mask_s = np.rint(idx_solo_s).astype(np.int32) == cand_tgt.pass_index
                    vis_cnt_s = int(vis_mask_s.sum())
                    solo_cnt_s = int(solo_mask_s.sum())
                    if solo_cnt_s <= 0 or vis_cnt_s <= 0 or vis_cnt_s > solo_cnt_s:
                        continue
                    ratio_s = float(vis_cnt_s) / float(solo_cnt_s)
                    if not (min_screen_ratio <= ratio_s <= BUNDLE_C_SLIVER_MAX_RATIO):
                        continue
                    resized_m = _resize_mask_nearest(vis_mask_s, (TARGET_560_WIDTH_PX, TARGET_560_HEIGHT_PX))
                    resized_solo = _resize_mask_nearest(solo_mask_s, (TARGET_560_WIDTH_PX, TARGET_560_HEIGHT_PX))
                    resized_vis_px = int(np.count_nonzero(resized_m))
                    resized_solo_px = int(np.count_nonzero(resized_solo))
                    if resized_solo_px < BUNDLE_C_MIN_SOLO_PIXELS or resized_vis_px < BUNDLE_C_MIN_VISIBLE_PIXELS:
                        continue
                    cc_px_s, (cc_x0, cc_x1, cc_y0, cc_y1), component = largest_4connected_component_with_mask(
                        resized_m
                    )
                    cc_min_s = float(min(cc_x1 - cc_x0 + 1, cc_y1 - cc_y0 + 1)) if cc_px_s > 0 else 0.0
                    if cc_min_s < max(MIN_POST_RESIZE_SIDE_PX, BUNDLE_C_MIN_CC_SIDE_PX):
                        continue
                    med_row_w_s = _mask_median_row_width_px(component)
                    if med_row_w_s < BUNDLE_C_MIN_MEDIAN_ROW_WIDTH_PX:
                        continue
                    core_share = _visible_silhouette_core_share(component, resized_solo)
                    if core_share < BUNDLE_C_MIN_VISIBLE_CORE_SHARE:
                        peripheral_slivers += 1
                        continue
                    margins_s = {
                        "visible_silhouette_core_share": core_share,
                        "visible_pixels_canonical": float(resized_vis_px),
                        "solo_pixels_canonical": float(resized_solo_px),
                        "median_row_width_px": round(med_row_w_s, 2),
                    }
                    visible_head = None
                    if check_head:
                        head = _elephant_head_profile(resized_solo, head_on_left)
                        visible_head = head & component
                        coverage = np.count_nonzero(visible_head) / max(1, np.count_nonzero(head))
                        if coverage < BUNDLE_C_MIN_HEAD_PROFILE_COVERAGE:
                            peripheral_slivers += 1
                            continue
                        margins_s["head_profile_coverage"] = coverage

                    # Stage 2: Geometric survivor -> render full 64-SPP Cycles beauty & certify decoded-PNG contrast + luma!
                    beauty_attempts_c += 1
                    try:
                        rgb_s_raw, _, _ = render_fn(cand_objs, cam1, f"c_sliver_{tag_num}_beauty_only", False)
                    except ValueError as exc:
                        stage2_reasons.append(f"render_err:{exc}")
                        continue
                    jpeg_s, sha_s, _, dec_s = prepare_certified_observation(rgb_s_raw)
                    if visible_head is not None:
                        span = _head_profile_luma_span(dec_s, visible_head)
                        if span < BUNDLE_C_MIN_HEAD_LUMA_SPAN_U8:
                            stage2_reasons.append("head_profile_low_detail")
                            continue
                        margins_s["head_profile_luma_span_u8"] = span
                    vis_mean_luma, vis_p90_luma = _visible_mask_luma_stats(dec_s, vis_mask_s)
                    if vis_mean_luma < BUNDLE_C_MIN_VISIBLE_LUMA_U8:
                        stage2_reasons.append(f"sliver_low_luma:{vis_mean_luma:.1f}")
                        low_luma_fails += 1
                        continue
                    margins_s["visible_mean_luma_u8"] = round(vis_mean_luma, 2)
                    margins_s["visible_p90_luma_u8"] = round(vis_p90_luma, 2)
                    try:
                        vis_s = compute_visibility_stats_from_passes(
                            idx_s,
                            z_s,
                            idx_solo_s,
                            pass_index=cand_tgt.pass_index,
                            object_id=cand_tgt.object_id,
                            cam_spec=cam1,
                            rgb_u8=dec_s,
                        )
                    except ValueError as exc:
                        stage2_reasons.append(f"layer_v:{exc}")
                        continue
                    s_tier, s_reason = certify_visibility_tier(vis_s, is_bundle_c_sliver=True)
                    if s_tier == "visible_messy_sliver":
                        best_sliver = (jpeg_s, sha_s, vis_s, s_tier, margins_s)
                        break
                    stage2_reasons.append(s_reason)
                    if "sliver_low_rms_contrast" in s_reason:
                        low_contrast_fails += 1
                        if low_contrast_fails >= 2:
                            break
            if best_sliver is None:
                last_c_drop_reason = (
                    f"bundle_C_no_valid_018_040_sliver_found(hero={tgt_hid.asset_id},"
                    f"peripheral_slivers={peripheral_slivers},reasons={stage2_reasons[:4]})"
                )
                excluded_c_heroes.add(tgt_hid.asset_id)
                continue

            # Sliver certified -> now verify full 64-SPP hidden cell (single-encode + dual-stage Layer O)!
            rgb_h_raw, idx_h, z_h = render_fn(bp_hid.objects, cam1, "c_hidden", False)
            rgb_h_w2_raw, _, _ = render_fn(objs_no_t, cam1, "c_hidden_w2", False)
            jpeg_h, sha_h, pre_h, dec_h = prepare_certified_observation(rgb_h_raw)
            _, _, pre_h_w2, dec_h_w2 = prepare_certified_observation(rgb_h_w2_raw)
            try:
                vis_h = compute_visibility_stats_from_passes(
                    idx_h,
                    z_h,
                    idx_solo_h,
                    pass_index=tgt_hid.pass_index,
                    object_id=tgt_hid.object_id,
                    cam_spec=cam1,
                    rgb_u8=dec_h,
                )
            except ValueError as exc:
                last_c_drop_reason = f"bundle_C_hidden_layer_v:{exc}"
                excluded_c_heroes.add(tgt_hid.asset_id)
                continue
            occ_cert = certify_counterfactual_occlusion(
                dec_h,
                dec_h_w2,
                vis_h,
                _zero_vis_like(vis_h),
                "yes",
                "no",
                is_opaque_enclosure=False,
                pre_encode_world1_u8=pre_h,
                pre_encode_world2_u8=pre_h_w2,
                structural_target_deleted=True,
                world1_pass_id="c_hidden",
                world2_pass_id="c_hidden_w2",
            )
            if not occ_cert.passed:
                last_c_drop_reason = f"bundle_C_hidden_layer_o:{occ_cert.reason}"
                excluded_c_heroes.add(tgt_hid.asset_id)
                continue

            winner_c = (
                bp_hid,
                cam1,
                nv_hid,
                tgt_hid,
                occ_obj,
                surf_name,
                *best_sliver,
                jpeg_h,
                sha_h,
                vis_h,
                occ_cert,
            )
            break

        if winner_c is None:
            return _drop(last_c_drop_reason)

        (
            bp_hid,
            cam1,
            nv_hid,
            tgt_hid,
            occ_obj,
            surf_name,
            jpeg_s_win,
            sha_s_win,
            vis_s_win,
            tier_s_win,
            margins_s_win,
            jpeg_h,
            sha_h,
            vis_h,
            occ_cert,
        ) = winner_c
        path_s, sha_s = _write_obs(jpeg_s_win, sha_s_win, f"sliver_visible{CERTIFIED_IMAGE_EXT}")
        path_h, sha_h = _write_obs(jpeg_h, sha_h, f"occluded_hidden{CERTIFIED_IMAGE_EXT}")

        slot_s = QASlotSpec(
            "T1",
            "messy_visible",
            bp_hid.target_referent,
            surf_name,
            occ_obj.label,
            None,
            occ_obj.label,
            "camera",
            "presence",
            "visible",
            "photo1",
            "yes",
            "none",
            ("none",),
            "photo1",
        )
        slot_h = QASlotSpec(
            "T1",
            "hidden",
            bp_hid.target_referent,
            surf_name,
            occ_obj.label,
            None,
            occ_obj.label,
            "camera",
            "presence",
            "hidden",
            "none",
            "unknown",
            nv_hid["Next"],
            tuple(nv_hid["valid_next"]),
            "photo1",
        )
        r_s, c_s = _build_record(
            bp_hid,
            cell_id="sliver_visible",
            slot=slot_s,
            rel_type="bundle_C_sliver_visible",
            intervention="sliver_nudge",
            tier=tier_s_win,
            margins=margins_s_win,
            obs_stats={"archetype": arch_c, "camera_roll_deg": cam1.roll_deg},
            vis_stats={tgt_hid.object_id: vis_s_win.to_dict()},
            img_paths=[path_s],
            img_hashes=[sha_s],
            cam_views=[cam1.view_id],
            valid_seen=("photo1",),
        )
        r_h, c_h = _build_record(
            bp_hid,
            cell_id="occluded_hidden",
            slot=slot_h,
            rel_type="bundle_C_occluded_hidden",
            intervention="sliver_nudge",
            tier=occ_cert.tier,
            margins={},
            obs_stats={**occ_cert.margins, "archetype": arch_c, "camera_roll_deg": cam1.roll_deg},
            vis_stats={tgt_hid.object_id: vis_h.to_dict()},
            img_paths=[path_h],
            img_hashes=[sha_h],
            cam_views=[cam1.view_id],
            valid_seen=("none",),
        )
        records.extend([r_s, r_h])
        certs.extend([c_s, c_h])

    elif bundle_type == "bundle_D_twoview":
        # 3 scored pairs, ALL with verified 35°-45° measured horizontal separation & exact ordered provenance:
        #   1. reveals:            (cam_hid1, cam_rev)  -> visible / photo2 / yes / none
        #   2. still_hidden:       (cam_hid1, cam_hid2) -> hidden  / none   / unknown / <next_from_photo2>
        #   3. reveals_order_swap: (cam_rev,  cam_hid1) -> visible / photo1 / yes / none (exact physical-camera swap!)
        arch_d: HiddenArchetype = "side_blocker_right" if (within_type_ord % 2 == 0) else "side_blocker_left"
        bp = generate_scene_blueprint(
            family_index,
            seed=seed,
            task_family="T2",
            sub_bucket="reveals",
            environment=environment or ("indoor" if family_index % 5 != 0 else "outdoor"),
            force_opaque_enclosure=False,
            force_hidden_archetype=arch_d,
            partition=partition,
            manifest=manifest,
            _use_shared_t2_pair=False,
        )
        if len(bp.cameras) < 2:
            return _drop("bundle_D_missing_reveal_camera")
        if scaffold_measurer is not None:
            bp = rebuild_scaffold_with_measured_bounds(bp, scaffold_measurer(bp))
        render_fn = render_fn_factory(bp)
        cam_hid1 = bp.cameras[0]
        cam_rev = bp.cameras[1]
        c_o = bp.scaffold.occluder_box.center
        tgt = next(o for o in bp.objects if o.is_target)
        obj_by_id = {o.object_id: o for o in bp.objects}
        objs_no_t = tuple(o for o in bp.objects if not o.is_target)
        surf_name = "desk" if bp.environment == "indoor" else "table"

        cam_hid2, sh_deg, nv_hid2 = _find_non_resolving_t2_camera(
            bp.scaffold,
            cam_hid1,
            bp.query,
            arch_d,
            local_rng,
            require_matched_baseline=True,
        )
        if cam_hid2 is None or nv_hid2 is None or nv_hid2["Evidence"] != "hidden" or nv_hid2["Next"] == "none":
            return _drop(f"bundle_D_still_hidden_nv2_failed:{nv_hid2}")

        rev_deg = measured_horizontal_separation_deg(cam_hid1, cam_rev, c_o)
        sh_meas_deg = measured_horizontal_separation_deg(cam_hid1, cam_hid2, c_o)
        sw_deg = measured_horizontal_separation_deg(cam_rev, cam_hid1, c_o)
        for pair_name, pdeg in (("reveals", rev_deg), ("still_hidden", sh_meas_deg), ("reveals_order_swap", sw_deg)):
            if not (T2_BASELINE_MIN_DEG <= pdeg <= T2_BASELINE_MAX_DEG):
                return _drop(f"bundle_D_baseline_out_of_band({pair_name}={pdeg:.2f})")

        # P0 Measured Composition Coverage Gate on strictly target-deleted mask (Bundle D hidden view 1)
        blocker_passes_d = {o.pass_index for o in objs_no_t if o.is_occluder}
        _, idx_d_cov, _ = render_fn(objs_no_t, cam_hid1, "d_comp_empty_mask", True)
        cov_ok_d, cov_m_d, cov_r_d = evaluate_camera_composition_coverage(
            idx_d_cov,
            blocker_pass_indices=blocker_passes_d,
            desk_pass_index=1,
            room_pass_index=ROOM_ARCH_PASS_INDEX,
            environment=bp.environment,
            require_room=(bp.environment == "indoor"),
        )
        if not cov_ok_d:
            return _drop(f"bundle_D_composition_coverage_failed:{cov_r_d}:{cov_m_d}")

        occ_objs_d = tuple(o for o in objs_no_t if o.is_occluder)

        def _build_ranked_h_joint_candidates(base_tgt: ObjectPose3D) -> list[ObjectPose3D]:
            h_joint = compute_hidden_grid(bp.scaffold, cam_hid2, bp.query, prior_cams=(cam_hid1,))
            all_obs = bp.scaffold.obstacles + bp.scaffold.visible_walls
            occ_box_d = bp.scaffold.occluder_box
            occ_cx_d = occ_box_d.center[0]
            cam_x_d, cam_y_d = cam_hid1.position_world[0], cam_hid1.position_world[1]
            dy_occ_d = max(occ_box_d.center[1] - cam_y_d, 0.15)
            min_y_d = occ_box_d.y_max + 0.06 + 0.5 * base_tgt.depth_m

            def _dk_margin(p: tuple[float, float, float]) -> tuple[bool, float]:
                if bp.environment != "indoor" or not occ_objs_d:
                    return True, 0.0
                cbox = AABB3D.from_center_extents(
                    (p[0], p[1], p[2] + 0.5 * base_tgt.height_m),
                    (base_tgt.width_m, base_tgt.depth_m, base_tgt.height_m),
                )
                ok_m, m_val, _ = check_finite_aperture_direct_key_coverage(cbox, occ_objs_d, window_signs=(-1.0, 1.0))
                return ok_m, m_val

            def _rank_key(p: tuple[float, float, float]) -> tuple[int, float, float]:
                ok_m, m_val = _dk_margin(p)
                proj_err = max(0.0, p[1] - min_y_d) + 1.5 * abs(
                    p[0] - (cam_x_d + (occ_cx_d - cam_x_d) * (p[1] - cam_y_d) / dy_occ_d)
                )
                # Strictly prioritize dual-mirror direct-key survivors (largest clearance margin first)!
                return (0 if ok_m else 1, -m_val if ok_m else 0.0, proj_err)

            # Accumulate across decreasing shadow-padding shells (deepest shadow first) until we have
            # up to 5 spatially distinct candidates (>= 3.5 cm apart), never starving retries when a
            # strict outer pad shell only contains 1-2 points!
            chosen_pts: list[tuple[float, float, float]] = []
            fallback_pool: list[tuple[float, float, float]] = []
            seen_xy: set[tuple[float, float]] = set()
            for pad in (0.064, 0.048, 0.032, 0.020, 0.012, 0.0):
                shell_pts = [
                    pt
                    for pt in h_joint
                    if (pt[0], pt[1]) not in seen_xy
                    and not any(
                        AABB3D.from_center_extents(
                            (pt[0], pt[1], pt[2] + 0.5 * base_tgt.height_m),
                            (base_tgt.width_m, base_tgt.depth_m, base_tgt.height_m),
                        ).intersects(obs, eps=1.0e-4)
                        for obs in all_obs
                    )
                    and vis_frac(
                        AABB3D.from_center_extents(
                            (pt[0], pt[1], pt[2] + 0.5 * base_tgt.height_m),
                            (base_tgt.width_m, base_tgt.depth_m, base_tgt.height_m),
                        ).expanded(pad),
                        cam_hid1,
                        bp.scaffold,
                    )
                    == 0.0
                    and vis_frac(
                        AABB3D.from_center_extents(
                            (pt[0], pt[1], pt[2] + 0.5 * base_tgt.height_m),
                            (base_tgt.width_m, base_tgt.depth_m, base_tgt.height_m),
                        ).expanded(pad),
                        cam_hid2,
                        bp.scaffold,
                    )
                    == 0.0
                    and vis_frac(
                        AABB3D.from_center_extents(
                            (pt[0], pt[1], pt[2] + 0.5 * base_tgt.height_m),
                            (base_tgt.width_m, base_tgt.depth_m, base_tgt.height_m),
                        ),
                        cam_rev,
                        bp.scaffold,
                    )
                    >= 0.35
                ]
                if not shell_pts:
                    continue
                if bp.environment == "indoor" and occ_objs_d:
                    shell_pts = [p for p in shell_pts if _dk_margin(p)[0]]
                    if not shell_pts:
                        continue
                clear_d = [p for p in shell_pts if p[1] >= min_y_d - 1.0e-5]
                rest_d = [p for p in shell_pts if p[1] < min_y_d - 1.0e-5]
                ranked_shell = sorted(clear_d, key=_rank_key) + sorted(rest_d, key=_rank_key)
                for pt in ranked_shell:
                    seen_xy.add((pt[0], pt[1]))
                    fallback_pool.append(pt)
                    if math.hypot(pt[0] - base_tgt.position_world[0], pt[1] - base_tgt.position_world[1]) < 0.015:
                        continue
                    if all(math.hypot(pt[0] - q[0], pt[1] - q[1]) >= 0.035 for q in chosen_pts):
                        chosen_pts.append(pt)
                    if len(chosen_pts) >= 5:
                        break
                if len(chosen_pts) >= 5:
                    break
            if len(chosen_pts) < 5:
                for pt in fallback_pool:
                    if pt not in chosen_pts:
                        chosen_pts.append(pt)
                    if len(chosen_pts) >= 5:
                        break
            if not chosen_pts:
                return []
            return [
                replace(
                    base_tgt,
                    position_world=(pt[0], pt[1], round(pt[2] + 0.5 * base_tgt.height_m, 4)),
                    support_surface_z=float(pt[2]),
                )
                for pt in chosen_pts[:5]
            ]

        def _s(
            obj: ObjectPose3D, cam: CameraSpec, ix: np.ndarray, zz: np.ndarray, rg_dec: np.ndarray, t: str
        ) -> ObjectVisibilityStats:
            _, iso, _ = render_fn((obj,), cam, t, True)
            return compute_visibility_stats_from_passes(
                ix, zz, iso, pass_index=obj.pass_index, object_id=obj.object_id, cam_spec=cam, rgb_u8=rg_dec
            )

        # Bounded deterministic Bundle D placement & Layer-O repair loop:
        # Screen initial `tgt` with pre-beauty finite-aperture direct-key coverage (BOTH mirrors) BEFORE
        # spending any Cycles beauty passes! Never pass a failed direct-key candidate into beauty rendering!
        candidate_targets: list[tuple[int, ObjectPose3D]] = [(-1, tgt)]
        h_joint_built = False
        if bp.environment == "indoor" and occ_objs_d:
            ok_init_dk, _, _ = check_finite_aperture_direct_key_coverage(
                tgt.aabb(), occ_objs_d, window_signs=(-1.0, 1.0)
            )
            if not ok_init_dk:
                h_joint_built = True
                pre_cands = _build_ranked_h_joint_candidates(tgt)
                candidate_targets = [(r_i, extra_t) for r_i, extra_t in enumerate(pre_cands)]
        cached_w2: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        attempts_log: list[dict[str, Any]] = []
        last_layer_o_payload: dict[str, Any] | None = None
        last_drop_reason = "bundle_D_no_valid_candidate"
        winning_bundle_d: dict[str, Any] | None = None

        cand_cursor = 0
        while cand_cursor < len(candidate_targets):
            retry_idx, cand_t = candidate_targets[cand_cursor]
            cand_cursor += 1
            cand_objs = tuple(cand_t if o.is_target else o for o in bp.objects)
            chk_tag_1 = "d_chk_h1" if retry_idx < 0 else f"d_rechk1_{retry_idx}"
            chk_tag_2 = "d_chk_h2" if retry_idx < 0 else f"d_rechk2_{retry_idx}"
            tag_suf = "" if retry_idx < 0 else f"_r{retry_idx}"

            # 1. Fast 1-SPP mask pre-screen on BOTH hidden views
            try:
                _, idx_chk_h1, _ = render_fn(cand_objs, cam_hid1, chk_tag_1, True)
                _, idx_chk_h2, _ = render_fn(cand_objs, cam_hid2, chk_tag_2, True)
                leaks_h1 = int((np.rint(idx_chk_h1).astype(np.int32) == cand_t.pass_index).sum())
                leaks_h2 = int((np.rint(idx_chk_h2).astype(np.int32) == cand_t.pass_index).sum())
            except ValueError as exc:
                attempts_log.append(
                    {
                        "candidate_index": retry_idx + 1,
                        "target_position_world": list(cand_t.position_world),
                        "status": f"precheck_error:{exc}",
                    }
                )
                last_drop_reason = f"bundle_D_precheck_error:{exc}"
                if not h_joint_built:
                    h_joint_built = True
                    for r_i, extra_t in enumerate(_build_ranked_h_joint_candidates(tgt)):
                        candidate_targets.append((r_i, extra_t))
                continue

            if leaks_h1 > 0 or leaks_h2 > 0:
                attempts_log.append(
                    {
                        "candidate_index": retry_idx + 1,
                        "target_position_world": list(cand_t.position_world),
                        "leaks_h1": leaks_h1,
                        "leaks_h2": leaks_h2,
                        "status": "mask_leak",
                    }
                )
                last_drop_reason = f"bundle_D_mask_leak(h1={leaks_h1},h2={leaks_h2})"
                if not h_joint_built:
                    h_joint_built = True
                    for r_i, extra_t in enumerate(_build_ranked_h_joint_candidates(tgt)):
                        candidate_targets.append((r_i, extra_t))
                continue

            # 2. Render target-deleted reference views ONCE & reuse across all Layer-O retries!
            if cached_w2 is None:
                rgb_h1_w2_raw, _, _ = render_fn(objs_no_t, cam_hid1, "d_hid1_w2", False)
                rgb_h2_w2_raw, _, _ = render_fn(objs_no_t, cam_hid2, "d_hid2_w2", False)
                _, _, pre_h1_w2, dec_h1_w2 = prepare_certified_observation(rgb_h1_w2_raw)
                _, _, pre_h2_w2, dec_h2_w2 = prepare_certified_observation(rgb_h2_w2_raw)
                cached_w2 = (pre_h1_w2, dec_h1_w2, pre_h2_w2, dec_h2_w2)
            pre_h1_w2, dec_h1_w2, pre_h2_w2, dec_h2_w2 = cached_w2

            # 3. Beauty renders for BOTH hidden views + dual-stage Layer-O certification!
            try:
                rgb_h1_raw, idx_h1, z_h1 = render_fn(cand_objs, cam_hid1, f"d_hid1{tag_suf}", False)
                rgb_h2_raw, idx_h2, z_h2 = render_fn(cand_objs, cam_hid2, f"d_hid2{tag_suf}", False)
            except ValueError as exc:
                attempts_log.append(
                    {
                        "candidate_index": retry_idx + 1,
                        "target_position_world": list(cand_t.position_world),
                        "status": f"beauty_error:{exc}",
                    }
                )
                last_drop_reason = f"bundle_D_beauty_error:{exc}"
                if not h_joint_built:
                    h_joint_built = True
                    for r_i, extra_t in enumerate(_build_ranked_h_joint_candidates(tgt)):
                        candidate_targets.append((r_i, extra_t))
                continue

            jpeg_h1, s_h1, pre_h1, dec_h1 = prepare_certified_observation(rgb_h1_raw)
            jpeg_h2, s_h2, pre_h2, dec_h2 = prepare_certified_observation(rgb_h2_raw)
            try:
                vis_h1 = _s(cand_t, cam_hid1, idx_h1, z_h1, dec_h1, f"d_st_h1{tag_suf}")
                vis_h2 = _s(cand_t, cam_hid2, idx_h2, z_h2, dec_h2, f"d_st_h2{tag_suf}")
            except ValueError as exc:
                attempts_log.append(
                    {
                        "candidate_index": retry_idx + 1,
                        "target_position_world": list(cand_t.position_world),
                        "status": f"layer_v_error:{exc}",
                    }
                )
                last_drop_reason = f"bundle_D_layer_v:{exc}"
                if not h_joint_built:
                    h_joint_built = True
                    for r_i, extra_t in enumerate(_build_ranked_h_joint_candidates(tgt)):
                        candidate_targets.append((r_i, extra_t))
                continue

            occ1 = certify_counterfactual_occlusion(
                dec_h1,
                dec_h1_w2,
                vis_h1,
                _zero_vis_like(vis_h1),
                "yes",
                "no",
                is_opaque_enclosure=False,
                pre_encode_world1_u8=pre_h1,
                pre_encode_world2_u8=pre_h1_w2,
                structural_target_deleted=True,
                world1_pass_id=f"d_hid1{tag_suf}",
                world2_pass_id="d_hid1_w2",
            )
            occ2 = certify_counterfactual_occlusion(
                dec_h2,
                dec_h2_w2,
                vis_h2,
                _zero_vis_like(vis_h2),
                "yes",
                "no",
                is_opaque_enclosure=False,
                pre_encode_world1_u8=pre_h2,
                pre_encode_world2_u8=pre_h2_w2,
                structural_target_deleted=True,
                world1_pass_id=f"d_hid2{tag_suf}",
                world2_pass_id="d_hid2_w2",
            )
            if not (occ1.passed and occ2.passed):
                last_drop_reason = f"bundle_D_layer_o:o1={occ1.reason},o2={occ2.reason}"
                attempts_log.append(
                    {
                        "candidate_index": retry_idx + 1,
                        "target_position_world": list(cand_t.position_world),
                        "leaks_h1": vis_h1.visible_pixels,
                        "leaks_h2": vis_h2.visible_pixels,
                        "o1_passed": occ1.passed,
                        "o1_reason": occ1.reason,
                        "o1_margins": occ1.margins,
                        "o2_passed": occ2.passed,
                        "o2_reason": occ2.reason,
                        "o2_margins": occ2.margins,
                        "status": "layer_o_failed",
                    }
                )
                last_layer_o_payload = {
                    "pre_h1": pre_h1,
                    "pre_h1_w2": pre_h1_w2,
                    "dec_h1": dec_h1,
                    "dec_h1_w2": dec_h1_w2,
                    "idx_h1": idx_h1,
                    "pre_h2": pre_h2,
                    "pre_h2_w2": pre_h2_w2,
                    "dec_h2": dec_h2,
                    "dec_h2_w2": dec_h2_w2,
                    "idx_h2": idx_h2,
                }
                if not h_joint_built:
                    h_joint_built = True
                    for r_i, extra_t in enumerate(_build_ranked_h_joint_candidates(tgt)):
                        candidate_targets.append((r_i, extra_t))
                continue

            # 4. Both hidden views passed Layer O -> render reveal view & reconcile all 3 pairs!
            try:
                rgb_rv_raw, idx_rv, z_rv = render_fn(cand_objs, cam_rev, f"d_rev{tag_suf}", False)
                jpeg_rv, s_rv, _, dec_rv = prepare_certified_observation(rgb_rv_raw)
                _, solo_rv, _ = render_fn((cand_t,), cam_rev, f"d_st_rv{tag_suf}", True)
                vis_rv = compute_visibility_stats_from_passes(
                    idx_rv,
                    z_rv,
                    solo_rv,
                    pass_index=cand_t.pass_index,
                    object_id=cand_t.object_id,
                    cam_spec=cam_rev,
                    rgb_u8=dec_rv,
                )
                lm_h1 = {
                    lid: _s(obj_by_id[lid], cam_hid1, idx_h1, z_h1, dec_h1, f"d_lm_{lid}_h1{tag_suf}")
                    for lid in bp.landmark_ids
                }
                lm_h2 = {
                    lid: _s(obj_by_id[lid], cam_hid2, idx_h2, z_h2, dec_h2, f"d_lm_{lid}_h2{tag_suf}")
                    for lid in bp.landmark_ids
                }
                lm_rv = {
                    lid: _s(obj_by_id[lid], cam_rev, idx_rv, z_rv, dec_rv, f"d_lm_{lid}_rv{tag_suf}")
                    for lid in bp.landmark_ids
                }
            except ValueError as exc:
                last_drop_reason = f"bundle_D_layer_v:{exc}"
                attempts_log.append(
                    {
                        "candidate_index": retry_idx + 1,
                        "target_position_world": list(cand_t.position_world),
                        "status": f"reveal_layer_v_error:{exc}",
                    }
                )
                if not h_joint_built:
                    h_joint_built = True
                    for r_i, extra_t in enumerate(_build_ranked_h_joint_candidates(tgt)):
                        candidate_targets.append((r_i, extra_t))
                continue

            c_rev = certify_two_view_reconciliation(
                vis_h1, vis_rv, lm_h1, lm_rv, visible_answer="yes", still_hidden_origin="photo2"
            )
            c_sh = certify_two_view_reconciliation(
                vis_h1,
                vis_h2,
                lm_h1,
                lm_h2,
                visible_answer="yes",
                still_hidden_next=nv_hid2["Next"],
                still_hidden_valid_next=tuple(nv_hid2["valid_next"]),
                still_hidden_origin="photo2",
            )
            c_sw = certify_two_view_reconciliation(
                vis_rv, vis_h1, lm_rv, lm_h1, visible_answer="yes", still_hidden_origin="photo2"
            )
            bd_calibrated = _has_calibrated_dial(bp, cand_t)
            rev_recog_err = (
                _clock_detail_error(cand_t, idx_rv, dec_rv, solo_rv, calibrated_view=cam_rev)
                if bd_calibrated
                else None
            )
            if rev_recog_err is None:
                rev_recog_err = _visible_target_recognizability_error(
                    bp,
                    cand_t,
                    cam_rev,
                    idx_rv,
                    solo_rv,
                    dec_rv,
                    vis_rv,
                    min_luma_u8=REVEAL_MIN_VISIBLE_LUMA_U8,
                    min_unoccluded_ratio=T2_REVEAL_MIN_UNOCCLUDED_RATIO,
                    min_visible_pixels=REVEAL_MIN_VISIBLE_PIXELS if not bd_calibrated else None,
                    min_cc_side_px=REVEAL_MIN_CC_SIDE_PX if not bd_calibrated else None,
                    check_min_luma=not bd_calibrated,
                )
            if not (c_rev.passed and c_sh.passed and c_sw.passed) or rev_recog_err is not None:
                last_drop_reason = (
                    f"bundle_D_reveal_recognizability:{rev_recog_err}"
                    if (c_rev.passed and c_sh.passed and c_sw.passed and rev_recog_err is not None)
                    else f"bundle_D_reconcile:rev={c_rev.reason},sh={c_sh.reason},sw={c_sw.reason}"
                )
                attempts_log.append(
                    {
                        "candidate_index": retry_idx + 1,
                        "target_position_world": list(cand_t.position_world),
                        "status": last_drop_reason,
                    }
                )
                if not h_joint_built:
                    h_joint_built = True
                    for r_i, extra_t in enumerate(_build_ranked_h_joint_candidates(tgt)):
                        candidate_targets.append((r_i, extra_t))
                continue
            if c_sh.action_origin_view != "photo2":
                last_drop_reason = f"bundle_D_invalid_action_origin:{c_sh.action_origin_view}"
                continue

            winning_bundle_d = {
                "jpeg_h1": jpeg_h1,
                "s_h1": s_h1,
                "jpeg_h2": jpeg_h2,
                "s_h2": s_h2,
                "jpeg_rv": jpeg_rv,
                "s_rv": s_rv,
                "vis_h1": vis_h1,
                "vis_h2": vis_h2,
                "vis_rv": vis_rv,
                "occ1": occ1,
                "occ2": occ2,
                "c_rev": c_rev,
                "c_sh": c_sh,
                "c_sw": c_sw,
            }
            break

        if winning_bundle_d is None:
            if last_layer_o_payload is not None:
                pass_to_oid = {o.pass_index: o.object_id for o in bp.objects}
                _write_bundle_d_failure_diagnostics(
                    fam_dir,
                    family_id=bundle_id,
                    reason=last_drop_reason,
                    attempts=attempts_log,
                    last_payload=last_layer_o_payload,
                    pass_to_object_id=pass_to_oid,
                )
            return _drop(last_drop_reason)

        jpeg_h1 = winning_bundle_d["jpeg_h1"]
        s_h1 = winning_bundle_d["s_h1"]
        jpeg_h2 = winning_bundle_d["jpeg_h2"]
        s_h2 = winning_bundle_d["s_h2"]
        jpeg_rv = winning_bundle_d["jpeg_rv"]
        s_rv = winning_bundle_d["s_rv"]
        vis_h1 = winning_bundle_d["vis_h1"]
        vis_h2 = winning_bundle_d["vis_h2"]
        vis_rv = winning_bundle_d["vis_rv"]
        occ1 = winning_bundle_d["occ1"]
        occ2 = winning_bundle_d["occ2"]
        c_rev = winning_bundle_d["c_rev"]
        c_sh = winning_bundle_d["c_sh"]
        c_sw = winning_bundle_d["c_sw"]

        p_h1, s_h1 = _write_obs(jpeg_h1, s_h1, f"view_hid1{CERTIFIED_IMAGE_EXT}")
        p_h2, s_h2 = _write_obs(jpeg_h2, s_h2, f"view_hid2{CERTIFIED_IMAGE_EXT}")
        p_rv, s_rv = _write_obs(jpeg_rv, s_rv, f"view_rev{CERTIFIED_IMAGE_EXT}")
        hidden_margins = {p_h1: occ1.margins, p_h2: occ2.margins}

        d_cells = [
            (
                "reveals",
                c_rev,
                "camera_orbit",
                [p_h1, p_rv],
                [s_h1, s_rv],
                [cam_hid1.view_id, cam_rev.view_id],
                [cam_hid1.roll_deg, cam_rev.roll_deg],
                rev_deg,
                {"v1": vis_h1.to_dict(), "v2": vis_rv.to_dict()},
                {
                    "baseline_deg": rev_deg,
                    "shared_landmarks": ",".join(c_rev.shared_landmarks),
                    "v2_max_u8_diff": 0.0,
                    "v1_roll_deg": cam_hid1.roll_deg,
                    "v2_roll_deg": cam_rev.roll_deg,
                },
            ),
            (
                "still_hidden",
                c_sh,
                "non_resolving_view2",
                [p_h1, p_h2],
                [s_h1, s_h2],
                [cam_hid1.view_id, cam_hid2.view_id],
                [cam_hid1.roll_deg, cam_hid2.roll_deg],
                sh_meas_deg,
                {"v1": vis_h1.to_dict(), "v2": vis_h2.to_dict()},
                {
                    "baseline_deg": sh_meas_deg,
                    "shared_landmarks": ",".join(c_sh.shared_landmarks),
                    "v1_roll_deg": cam_hid1.roll_deg,
                    "v2_roll_deg": cam_hid2.roll_deg,
                },
            ),
            (
                "reveals_order_swap",
                c_sw,
                "order_swap",
                [p_rv, p_h1],
                [s_rv, s_h1],
                [cam_rev.view_id, cam_hid1.view_id],
                [cam_rev.roll_deg, cam_hid1.roll_deg],
                sw_deg,
                {"v1": vis_rv.to_dict(), "v2": vis_h1.to_dict()},
                {
                    "baseline_deg": sw_deg,
                    "shared_landmarks": ",".join(c_sw.shared_landmarks),
                    "v1_max_u8_diff": 0.0,
                    "v1_roll_deg": cam_rev.roll_deg,
                    "v2_roll_deg": cam_hid1.roll_deg,
                },
            ),
        ]
        for cid, cert_r, interv, ipaths, ihashes, cviews, _crolls, _bdeg, vstats_ordered, ostats_ordered in d_cells:
            for photo, path in enumerate(ipaths, start=1):
                if path in hidden_margins:
                    measured = hidden_margins[path]
                    ostats_ordered.update({f"v{photo}_{key}": value for key, value in measured.items()})
                    ostats_ordered[f"v{photo}_patch16_u8_diff"] = measured["max_16x16_patch_mean_u8_diff"]
            slot = QASlotSpec(
                "T2",
                cert_r.sub_bucket or cid,
                bp.target_referent,
                surf_name,
                None,
                None,
                None,
                "camera",
                "presence",
                cert_r.evidence,
                cert_r.seen,
                cert_r.answer,
                cert_r.next_action,
                cert_r.valid_next,
                cert_r.action_origin_view,
            )
            r, c = _build_record(
                bp,
                cell_id=cid,
                slot=slot,
                rel_type=f"bundle_D_{cid}",
                intervention=interv,  # type: ignore[arg-type]
                tier=cert_r.tier,
                margins={},
                obs_stats=ostats_ordered,
                vis_stats=vstats_ordered,
                img_paths=ipaths,
                img_hashes=ihashes,
                cam_views=cviews,
                valid_seen=cert_r.valid_seen,
            )
            records.append(r)
            certs.append(c)
    else:
        raise ValueError(f"Unsupported bundle_type={bundle_type!r}")

    (fam_dir / "record.jsonl").write_text(
        "\n".join(json.dumps(r.to_dict(), ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    (fam_dir / "certificates.jsonl").write_text(
        "\n".join(json.dumps(c.to_dict(), ensure_ascii=False) for c in certs) + "\n",
        encoding="utf-8",
    )
    (fam_dir / "certificate.json").write_text(
        json.dumps(certs[0].to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return records


def certify_and_export_bundle_cpu(
    family_index: int,
    bundle_type: BundleType,
    output_root: Path,
    *,
    seed: int = 42,
    partition: PartitionName = "val",
    manifest: V5AssetManifest | None = None,
    proxy_size: tuple[int, int] = (168, 120),
    output_mode: OutputMode = "inspect",
    include_abstention_option: bool | None = None,
    environment: EnvironmentKind | None = None,
    drop_reason_out: dict[str, str] | None = None,
) -> list[FactorySampleRecord]:
    """Generate and certify a complete TRACE-CF-Bench bundle (A–D) using the fast CPU proxy renderer."""
    pw, ph = proxy_size

    def _make_renderer(bp: SceneBlueprint) -> Any:
        def _cpu_render(
            objs: Any,
            cam: CameraSpec,
            _tag: str,
            _is_mask_only: bool,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            return raycast_cpu_passes(
                objs,
                cam,
                width_px=pw,
                height_px=ph,
                environment=bp.environment,
                visible_walls=bp.scaffold.visible_walls if len(objs) > 1 else (),
                room_bounds=bp.scaffold.room_bounds if len(objs) > 1 else None,
                hdri_id=bp.hdri_id,
                hdri_yaw_deg=bp.hdri_yaw_deg,
                window_side=bp.window_side,
            )

        return _cpu_render

    return _export_cf_bundle_with_renderer(
        family_index,
        bundle_type,
        output_root,
        _make_renderer,
        seed=seed,
        partition=partition,
        manifest=manifest,
        output_mode=output_mode,
        include_abstention_option=include_abstention_option,
        environment=environment,
        drop_reason_out=drop_reason_out,
    )


# --- Headless Blender 4.2 Cycles CUDA Runtime Helpers (executed when bpy is available) ---


def _select_blender42_sampling_pattern(cycles_settings: Any, preferred: str) -> str:
    """Safely pick a Blender 4.2 factory-exposed Sobol pattern without raising TypeError/StopIteration."""
    bl_rna = getattr(cycles_settings, "bl_rna", None)
    props = getattr(bl_rna, "properties", None) if bl_rna is not None else None
    sp_prop = props.get("sampling_pattern") if props is not None and hasattr(props, "get") else None
    enum_items = getattr(sp_prop, "enum_items", None) if sp_prop is not None else None
    valid_keys = {item.identifier for item in enum_items} if enum_items is not None else set()

    candidates = (preferred, DEFAULT_SAMPLING_PATTERN, "TABULATED_SOBOL")
    if valid_keys:
        for candidate in candidates:
            if candidate in valid_keys:
                cycles_settings.sampling_pattern = candidate
                chosen = str(getattr(cycles_settings, "sampling_pattern", candidate))
                if chosen != DEFAULT_SAMPLING_PATTERN:
                    raise RuntimeError(
                        f"Cycles sampling_pattern readback {chosen!r} != required {DEFAULT_SAMPLING_PATTERN!r}"
                    )
                return chosen
        raise RuntimeError(
            f"Required Cycles sampling_pattern {DEFAULT_SAMPLING_PATTERN!r} not available in {sorted(valid_keys)}"
        )

    for candidate in candidates:
        try:
            cycles_settings.sampling_pattern = candidate
            chosen = str(getattr(cycles_settings, "sampling_pattern", candidate))
            if chosen == DEFAULT_SAMPLING_PATTERN:
                return chosen
        except (TypeError, ValueError):
            continue
    raise RuntimeError(f"Failed to pin Cycles sampling_pattern to {DEFAULT_SAMPLING_PATTERN!r}")


def configure_cycles_cuda(
    scene: Any,
    config: CyclesRenderConfig,
    *,
    is_mask_only: bool = False,
) -> dict[str, Any]:
    """Configure Blender 4.2 Cycles strictly on CUDA (NEVER OptiX), fail-closed if no CUDA GPU detected.

    When `is_mask_only=True`, renders exact 1-SPP BOX-filter (`filter_width=0.01`, `max_bounces=0`, no OIDN)
    geometric passes for 5-8x faster, anti-aliasing-free `IndexOB` + `Depth` extraction.
    """
    if bpy is None:
        raise RuntimeError("configure_cycles_cuda requires Blender's `bpy` runtime")
    if config.compute_device != "CUDA":
        raise ValueError(f"Forbidden Cycles backend {config.compute_device!r}; must be 'CUDA'")

    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.use_adaptive_sampling = False
    if hasattr(scene.cycles, "use_light_tree"):
        scene.cycles.use_light_tree = False
    scene.cycles.seed = config.sobol_seed
    scene.cycles.use_animated_seed = False
    chosen_pattern = _select_blender42_sampling_pattern(scene.cycles, config.sampling_pattern)

    if is_mask_only:
        scene.cycles.samples = 1
        scene.cycles.use_denoising = False
        scene.cycles.pixel_filter_type = "BOX"
        scene.cycles.filter_width = 0.01
        scene.cycles.max_bounces = 0
        scene.cycles.diffuse_bounces = 0
        scene.cycles.glossy_bounces = 0
        scene.cycles.transmission_bounces = 0
        scene.cycles.transparent_max_bounces = 0
    else:
        scene.cycles.samples = config.spp
        scene.cycles.use_denoising = config.use_oidn_denoiser
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = False
        scene.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
        scene.cycles.filter_width = 1.5
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 0
        # Alpha-blended glTF covers can require several transparent intersections to reach the dial.
        scene.cycles.transparent_max_bounces = 8

    scene.render.resolution_x = config.width_px
    scene.render.resolution_y = config.height_px
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Explicit pinhole DoF on EVERY pass switch (beauty AND mask) for the Phase-0 Pilot control!
    cam_obj = getattr(scene, "camera", None)
    cam_data = getattr(cam_obj, "data", None) if cam_obj is not None else None
    cam_dof = getattr(cam_data, "dof", None) if cam_data is not None else None
    if cam_dof is not None:
        cam_dof.use_dof = False

    # Pin AND read back color management (sRGB / AgX / AgX - Base Contrast / gamma=1.0).
    display_settings = getattr(scene, "display_settings", None)
    display_device_rb = "sRGB"
    if display_settings is not None:
        display_settings.display_device = "sRGB"
        display_device_rb = str(getattr(display_settings, "display_device", "sRGB"))
        if display_device_rb != "sRGB":
            raise RuntimeError(f"Failed to pin display_device='sRGB'; read back {display_device_rb!r}")

    view_settings = getattr(scene, "view_settings", None)
    view_transform_rb = "AgX"
    look_rb = "AgX - Base Contrast"
    gamma_rb = 1.0
    if view_settings is not None:
        view_settings.view_transform = "AgX"
        view_settings.look = "AgX - Base Contrast"
        view_settings.gamma = 1.0
        view_transform_rb = str(getattr(view_settings, "view_transform", "AgX"))
        look_rb = str(getattr(view_settings, "look", "AgX - Base Contrast"))
        gamma_rb = float(getattr(view_settings, "gamma", 1.0))
        if view_transform_rb != "AgX" or look_rb != "AgX - Base Contrast" or abs(gamma_rb - 1.0) > 1.0e-4:
            raise RuntimeError(
                f"Failed to pin AgX color management; read back view_transform={view_transform_rb!r}, "
                f"look={look_rb!r}, gamma={gamma_rb}"
            )

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    if hasattr(prefs, "refresh_devices"):
        prefs.refresh_devices()
    elif hasattr(prefs, "get_devices"):
        prefs.get_devices()
    enabled_gpus: list[str] = []
    for dev in prefs.devices:
        dev.use = dev.type == "CUDA"
        if dev.use:
            enabled_gpus.append(dev.name)
    if not enabled_gpus:
        raise RuntimeError("No Cycles CUDA GPU detected — refusing CPU fallback")

    view_layer = scene.view_layers[0]
    view_layer.use_pass_object_index = True
    view_layer.use_pass_z = True

    sample_clamp_indirect = float(getattr(scene.cycles, "sample_clamp_indirect", 10.0))
    effective_filter_width = float(getattr(scene.cycles, "filter_width", 1.0))
    dof_use_dof = bool(getattr(cam_dof, "use_dof", False)) if cam_dof is not None else False

    return {
        "engine": scene.render.engine,
        "compute_device_type": prefs.compute_device_type,
        "enabled_cuda_devices": enabled_gpus,
        "samples": scene.cycles.samples,
        "use_adaptive_sampling": scene.cycles.use_adaptive_sampling,
        "use_light_tree": bool(getattr(scene.cycles, "use_light_tree", False)),
        "denoising_use_gpu": bool(getattr(scene.cycles, "denoising_use_gpu", False)),
        "sobol_seed": scene.cycles.seed,
        "sampling_pattern": chosen_pattern,
        "is_mask_only": is_mask_only,
        "display_device": display_device_rb,
        "view_transform": view_transform_rb,
        "look": look_rb,
        "gamma": gamma_rb,
        "exposure_ev": getattr(view_settings, "exposure", None),
        "sample_clamp_indirect": sample_clamp_indirect,
        "effective_filter_width": effective_filter_width,
        "dof_use_dof": dof_use_dof,
    }


def _blender_clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _blender_apply_smooth_shading(mesh_obj: Any) -> None:
    data = getattr(mesh_obj, "data", None)
    polys = getattr(data, "polygons", None)
    if polys is not None:
        for poly in polys:
            poly.use_smooth = True


TRACE_GRAIN_UV_LAYER = "TraceGrain"

# Cached per-tile scene-linear RGB medians & detected grain orientations (target-independent!).
_LINEAR_TILE_MEDIAN_CACHE: dict[str, tuple[float, float, float]] = {}
_WOOD_VERTICAL_GRAIN_CACHE: dict[str, bool] = {}
_ROTATE_V_MATERIAL_NAMES: set[str] = set()


def _wood_albedo_has_vertical_grain(albedo_path: str | Path) -> bool:
    """Return True iff a wood texture image's fibers run vertically along V (`mean(|dI/dx|) > 1.12 * mean(|dI/dy|)`)."""
    key = str(albedo_path)
    cached = _WOOD_VERTICAL_GRAIN_CACHE.get(key)
    if cached is not None:
        return cached
    p = Path(key)
    if not p.exists():
        return False
    try:
        with Image.open(p) as im:
            gray = np.asarray(im.convert("L").resize((128, 128), resample=Image.Resampling.BILINEAR), dtype=np.float64)
        gx = float(np.mean(np.abs(np.diff(gray, axis=1))))
        gy = float(np.mean(np.abs(np.diff(gray, axis=0))))
        is_vert = gx > 1.12 * max(gy, 1.0e-6)
        _WOOD_VERTICAL_GRAIN_CACHE[key] = is_vert
        return is_vert
    except Exception:
        return False


def _srgb_to_linear_arr(srgb01: np.ndarray) -> np.ndarray:
    """Exact IEC 61966-2-1 sRGB [0, 1] -> scene-linear Rec.709 conversion."""
    return np.where(srgb01 <= 0.04045, srgb01 / 12.92, np.power((srgb01 + 0.055) / 1.055, 2.4))


def compute_linear_tile_gain(
    albedo_path: str | Path,
    target_linear_rgb: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Compute target-independent scene-linear RGB multiplicative gain normalizing a tile's median to `target_linear_rgb`."""
    key = str(albedo_path)
    med = _LINEAR_TILE_MEDIAN_CACHE.get(key)
    if med is None:
        p = Path(key)
        if not p.exists():
            return (1.0, 1.0, 1.0)
        try:
            with Image.open(p) as im:
                small = im.convert("RGB").resize((128, 128), resample=Image.Resampling.BILINEAR)
                arr = np.asarray(small, dtype=np.float64) / 255.0
            lin = _srgb_to_linear_arr(arr)
            med_arr = np.median(lin.reshape(-1, 3), axis=0)
            med = (max(0.015, float(med_arr[0])), max(0.015, float(med_arr[1])), max(0.015, float(med_arr[2])))
            _LINEAR_TILE_MEDIAN_CACHE[key] = med
        except Exception:
            return (1.0, 1.0, 1.0)
    gains = tuple(
        round(max(0.12, min(2.20, float(t) / max(0.015, m))), 5) for t, m in zip(target_linear_rgb, med, strict=True)
    )
    return (gains[0], gains[1], gains[2])


def compute_metric_face_uv(
    vertex_local: tuple[float, float, float],
    face_normal: tuple[float, float, float],
    grain_axis: tuple[float, float, float],
    repeat_size_m: tuple[float, float],
    *,
    rotate_source_v: bool = False,
    offset_uv: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Compute board-local metric UV `(u, v)` aligning U along `grain_axis` (with end-grain basis on end faces)."""
    n = np.asarray(face_normal, dtype=np.float64)
    n_len = float(np.linalg.norm(n))
    n = n / n_len if n_len > 1.0e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    a = np.asarray(grain_axis, dtype=np.float64)
    a_len = float(np.linalg.norm(a))
    a = a / a_len if a_len > 1.0e-9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)

    lu = max(0.05, float(repeat_size_m[0]))
    lv = max(0.05, float(repeat_size_m[1]))
    ox, oy = float(offset_uv[0]), float(offset_uv[1])

    t_proj = a - n * float(np.dot(n, a))
    t_len = float(np.linalg.norm(t_proj))
    if t_len > 1.0e-4:
        t = t_proj / t_len
        b = np.cross(n, t)
        p = np.asarray(vertex_local, dtype=np.float64)
        u = float(np.dot(p, t)) / lu + ox
        v = float(np.dot(p, b)) / lv + oy
    else:
        # End-grain / edge-band face perpendicular to board axis
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(float(n[2])) < 0.9 else np.array([1.0, 0.0, 0.0])
        t_end = ref - n * float(np.dot(n, ref))
        t_end = t_end / max(float(np.linalg.norm(t_end)), 1.0e-9)
        b_end = np.cross(n, t_end)
        p = np.asarray(vertex_local, dtype=np.float64)
        u = float(np.dot(p, t_end)) / (0.35 * lu) + ox + 0.37
        v = float(np.dot(p, b_end)) / (0.35 * lv) + oy + 0.19
    if rotate_source_v:
        return (-v, u)
    return (u, v)


def _stable_uv_offset_for_part(part_name: str) -> tuple[float, float]:
    """Deterministic target-independent UV offset in [0, 1)^2 from stable part identity."""
    digest = hashlib.sha256(part_name.encode("utf-8")).digest()
    ox = int.from_bytes(digest[0:2], "big") / 65536.0
    oy = int.from_bytes(digest[2:4], "big") / 65536.0
    return (round(ox, 4), round(oy, 4))


def _blender_apply_scale(obj: Any) -> None:
    """Safely apply object scale (to 1.0, 1.0, 1.0) on a single Blender object without affecting other objects."""
    if bpy is None or obj is None:
        return
    with contextlib.suppress(RuntimeError, TypeError, ValueError, AttributeError):
        ops_obj = getattr(getattr(bpy, "ops", None), "object", None)
        if ops_obj is None or not hasattr(ops_obj, "transform_apply"):
            return
        if hasattr(ops_obj, "select_all"):
            with contextlib.suppress(RuntimeError, TypeError, ValueError):
                ops_obj.select_all(action="DESELECT")
        if hasattr(obj, "select_set"):
            with contextlib.suppress(RuntimeError, TypeError, ValueError):
                obj.select_set(True)
        ctx = getattr(bpy, "context", None)
        vl = getattr(ctx, "view_layer", None)
        vl_objs = getattr(vl, "objects", None)
        if vl_objs is not None and hasattr(vl_objs, "active"):
            vl_objs.active = obj
        elif ctx is not None and hasattr(ctx, "active_object"):
            with contextlib.suppress(AttributeError):
                ctx.active_object = obj
        ops_obj.transform_apply(location=False, rotation=False, scale=True)


def _blender_apply_metric_uv_layer(
    obj: Any,
    *,
    grain_axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
    repeat_size_m: tuple[float, float] = (1.80, 1.80),
    uv_layer_name: str = TRACE_GRAIN_UV_LAYER,
    rotate_source_v: bool = False,
    seed_key: str | None = None,
) -> bool:
    """Author board-local metric UV layer `TraceGrain` on a mesh object (applies scale first!)."""
    if obj is None:
        return False
    _blender_apply_scale(obj)
    mesh = getattr(obj, "data", None)
    if mesh is None:
        return False
    uv_layers = getattr(mesh, "uv_layers", None)
    polys = getattr(mesh, "polygons", None)
    verts = getattr(mesh, "vertices", None)
    loops = getattr(mesh, "loops", None)
    if uv_layers is None or polys is None or verts is None or loops is None:
        return False

    uv_layer = uv_layers.get(uv_layer_name) if hasattr(uv_layers, "get") else None
    if uv_layer is None and hasattr(uv_layers, "new"):
        uv_layer = uv_layers.new(name=uv_layer_name)
    if uv_layer is None:
        return False
    with contextlib.suppress(AttributeError, TypeError):
        uv_layer.active = True
    with contextlib.suppress(AttributeError, TypeError):
        uv_layer.active_render = True

    part_key = seed_key if seed_key is not None else str(getattr(obj, "name", "part"))
    offset_uv = _stable_uv_offset_for_part(part_key)
    eff_rotate_v = bool(rotate_source_v)
    if not eff_rotate_v:
        mats = getattr(mesh, "materials", None)
        if mats and len(mats) > 0:
            m0 = mats[0]
            if m0 is not None and str(getattr(m0, "name", "")) in _ROTATE_V_MATERIAL_NAMES:
                eff_rotate_v = True
    uv_data = uv_layer.data
    for poly in polys:
        fn = poly.normal
        normal_tup = (float(fn[0]), float(fn[1]), float(fn[2]))
        for loop_idx in poly.loop_indices:
            v_co = verts[loops[loop_idx].vertex_index].co
            uv_val = compute_metric_face_uv(
                (float(v_co[0]), float(v_co[1]), float(v_co[2])),
                normal_tup,
                grain_axis,
                repeat_size_m,
                rotate_source_v=eff_rotate_v,
                offset_uv=offset_uv,
            )
            uv_data[loop_idx].uv = uv_val
    return True


def _texture_repeat_pair(tex_info: dict[str, Any] | None, fallback: tuple[float, float]) -> tuple[float, float]:
    """Read physical `(L_u, L_v)` repeat scale in meters from `tex_info` (honoring Poly Haven dimensions)."""
    raw = tex_info.get("repeat_size_m") if isinstance(tex_info, dict) else None
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        return (max(0.25, float(raw[0])), max(0.25, float(raw[1])))
    if isinstance(raw, (int, float)) and float(raw) > 0.0:
        r = max(0.25, float(raw))
        return (r, r)
    return (max(0.25, float(fallback[0])), max(0.25, float(fallback[1])))


def _blender_make_material(
    name: str,
    rgb: tuple[float, float, float],
    *,
    roughness: float = 0.55,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    coat_roughness: float | None = None,
    specular_ior_level: float | None = None,
    sheen_weight: float | None = None,
) -> Any:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (rgb[0], rgb[1], rgb[2], 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = metallic
        if specular_ior_level is not None and "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior_level)
        if coat_weight > 0.0 and "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = coat_weight
        if coat_roughness is not None and "Coat Roughness" in bsdf.inputs:
            bsdf.inputs["Coat Roughness"].default_value = float(coat_roughness)
        if sheen_weight is not None and "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = float(sheen_weight)
    return mat


def _blender_make_wood_material(name: str, rgb: tuple[float, float, float]) -> Any:
    """Procedural Cycles wood-grain PBR shader (matte roughness=0.76)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None or not hasattr(nt.nodes, "new"):
        return _blender_make_material(name, rgb, roughness=0.76)
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    # Stretch grain cleanly along X on BOTH top (XY) and front edge (XZ) faces!
    mapping.inputs["Scale"].default_value = (1.8, 14.0, 14.0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.0
    noise.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    dark = (max(0.0, rgb[0] * 0.68), max(0.0, rgb[1] * 0.65), max(0.0, rgb[2] * 0.62), 1.0)
    light = (min(1.0, rgb[0] * 1.15), min(1.0, rgb[1] * 1.12), min(1.0, rgb[2] * 1.08), 1.0)
    ramp.color_ramp.elements[0].color = dark
    ramp.color_ramp.elements[1].color = light
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.76
    return mat


def _blender_make_kraft_cardboard_material(
    name: str,
    rgb: tuple[float, float, float] = (0.42, 0.31, 0.20),
) -> Any:
    """Procedural matte corrugated kraft cardboard PBR shader (roughness=0.86)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None or not hasattr(nt.nodes, "new"):
        return _blender_make_material(name, rgb, roughness=0.86)
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (24.0, 24.0, 24.0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 18.0
    noise.inputs["Detail"].default_value = 8.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (rgb[0] * 0.82, rgb[1] * 0.80, rgb[2] * 0.78, 1.0)
    ramp.color_ramp.elements[1].color = (
        min(1.0, rgb[0] * 1.12),
        min(1.0, rgb[1] * 1.10),
        min(1.0, rgb[2] * 1.08),
        1.0,
    )
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.86
    return mat


def _pick_mix_rgba_socket(sockets: Any, name: str, fallback_idx: int) -> Any:
    """Select the RGBA socket on Blender 4.x `ShaderNodeMix` (avoids matching the leading Float socket of the same name!)."""
    if isinstance(sockets, dict):
        return sockets.get(name)
    for sock in sockets:
        if getattr(sock, "name", "") == name and getattr(sock, "type", "") == "RGBA":
            return sock
    try:
        if len(sockets) > fallback_idx:
            return sockets[fallback_idx]
    except TypeError:
        pass
    try:
        return sockets[name]
    except (KeyError, IndexError, TypeError):
        return None


def _add_subtle_drywall_stipple_to_material(
    mat: Any,
    *,
    stipple_scale_m: float = 20.0,
    mottle_scale_m: float = 3.6,
    low_mult: float = 0.92,
    high_mult: float = 1.08,
) -> None:
    """Multiply gentle mid-scale painted-drywall roller stipple onto `wall_mat.Base Color` so texture survives 64-SPP OIDN."""
    nt = getattr(mat, "node_tree", None)
    if nt is None or not hasattr(nt, "nodes") or not hasattr(nt.nodes, "new"):
        return
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None or "Base Color" not in getattr(bsdf, "inputs", {}):
        return
    base_in = bsdf.inputs["Base Color"]
    orig_links = list(getattr(base_in, "links", ()) or ())
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n_fine = nt.nodes.new("ShaderNodeTexNoise")
    if "Scale" in n_fine.inputs:
        n_fine.inputs["Scale"].default_value = float(stipple_scale_m)
    if "Detail" in n_fine.inputs:
        n_fine.inputs["Detail"].default_value = 6.0
    if "Roughness" in n_fine.inputs:
        n_fine.inputs["Roughness"].default_value = 0.62
    n_broad = nt.nodes.new("ShaderNodeTexNoise")
    if "Scale" in n_broad.inputs:
        n_broad.inputs["Scale"].default_value = float(mottle_scale_m)
    if "Detail" in n_broad.inputs:
        n_broad.inputs["Detail"].default_value = 3.0
    nt.links.new(tc.outputs["Object"], n_fine.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], n_broad.inputs["Vector"])

    # Blend 60% roller stipple + 40% gentle broad plaster tonal variation centered around 0.5
    math_mul_f = nt.nodes.new("ShaderNodeMath")
    math_mul_f.operation = "MULTIPLY"
    math_mul_b = nt.nodes.new("ShaderNodeMath")
    math_mul_b.operation = "MULTIPLY"
    math_add = nt.nodes.new("ShaderNodeMath")
    math_add.operation = "ADD"
    can_idx = not isinstance(math_mul_f.inputs, dict) or (0 in math_mul_f.inputs and 1 in math_mul_f.inputs)
    if not can_idx:
        return
    nt.links.new(n_fine.outputs["Fac"], math_mul_f.inputs[0])
    math_mul_f.inputs[1].default_value = 0.60
    nt.links.new(n_broad.outputs["Fac"], math_mul_b.inputs[0])
    math_mul_b.inputs[1].default_value = 0.40
    nt.links.new(math_mul_f.outputs["Value"], math_add.inputs[0])
    nt.links.new(math_mul_b.outputs["Value"], math_add.inputs[1])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.28
    ramp.color_ramp.elements[0].color = (low_mult, low_mult * 0.995, low_mult * 0.985, 1.0)
    ramp.color_ramp.elements[1].position = 0.72
    ramp.color_ramp.elements[1].color = (high_mult, high_mult, high_mult * 0.995, 1.0)
    nt.links.new(math_add.outputs["Value"], ramp.inputs["Fac"])

    mix = nt.nodes.new("ShaderNodeMix")
    if hasattr(mix, "data_type"):
        mix.data_type = "RGBA"
    if hasattr(mix, "blend_type"):
        mix.blend_type = "MULTIPLY"
    if hasattr(mix, "clamp_result"):
        mix.clamp_result = True
    fac_sock = mix.inputs["Factor"] if "Factor" in mix.inputs else mix.inputs[0]
    a_sock = _pick_mix_rgba_socket(mix.inputs, "A", 6)
    b_sock = _pick_mix_rgba_socket(mix.inputs, "B", 7)
    res_sock = _pick_mix_rgba_socket(mix.outputs, "Result", 2)
    if a_sock is None or b_sock is None or res_sock is None:
        return
    fac_sock.default_value = 1.0
    if orig_links:
        src_sock = orig_links[0].from_socket
        for lk in orig_links:
            nt.links.remove(lk)
        nt.links.new(src_sock, a_sock)
    else:
        dv = getattr(base_in, "default_value", (0.50, 0.49, 0.46, 1.0))
        a_sock.default_value = tuple(dv) if len(dv) == 4 else (dv[0], dv[1], dv[2], 1.0)
    nt.links.new(ramp.outputs["Color"], b_sock)
    nt.links.new(res_sock, base_in)


def _blender_make_lcd_screen_material(
    name: str,
    rgb: tuple[float, float, float],
    *,
    reflection_png: Path | None = None,
) -> Any:
    """Anti-glare satin LCD glass shader with gentle vertical room-reflection map + dark Fresnel sheen (zero mirror)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = getattr(mat, "node_tree", None)
    bsdf = nt.nodes.get("Principled BSDF") if nt is not None else None
    if bsdf is None or not hasattr(nt.nodes, "new"):
        return _blender_make_material(
            name,
            rgb,
            roughness=0.18,
            metallic=0.0,
            specular_ior_level=0.50,
            coat_weight=0.34,
            coat_roughness=0.12,
        )
    # Subtle off-axis dark glass Fresnel tint (deep blue-charcoal straight-on -> cool slate sheen at grazing angle)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    if hasattr(lw, "inputs") and "Blend" in lw.inputs:
        lw.inputs["Blend"].default_value = 0.24
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (rgb[0], rgb[1], rgb[2], 1.0)
    ramp.color_ramp.elements[1].color = (
        min(1.0, rgb[0] * 2.4 + 0.010),
        min(1.0, rgb[1] * 2.4 + 0.013),
        min(1.0, rgb[2] * 2.5 + 0.018),
        1.0,
    )
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    can_tex = (
        reflection_png is not None
        and reflection_png.exists()
        and hasattr(bpy.data, "images")
        and hasattr(bpy.data.images, "load")
    )
    if can_tex:
        assert reflection_png is not None
        uv_node = nt.nodes.new("ShaderNodeUVMap")
        if hasattr(uv_node, "uv_map"):
            uv_node.uv_map = TRACE_GRAIN_UV_LAYER
        img = bpy.data.images.load(str(reflection_png), check_existing=True)
        if hasattr(img, "colorspace_settings"):
            img.colorspace_settings.name = "sRGB"
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        if hasattr(tex, "projection"):
            tex.projection = "FLAT"
        nt.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])
        mix = nt.nodes.new("ShaderNodeMix")
        if hasattr(mix, "data_type"):
            mix.data_type = "RGBA"
        if hasattr(mix, "blend_type"):
            mix.blend_type = "MIX"
        if hasattr(mix, "clamp_result"):
            mix.clamp_result = True
        fac_sock = mix.inputs["Factor"] if "Factor" in mix.inputs else mix.inputs[0]
        a_sock = _pick_mix_rgba_socket(mix.inputs, "A", 6)
        b_sock = _pick_mix_rgba_socket(mix.inputs, "B", 7)
        res_sock = _pick_mix_rgba_socket(mix.outputs, "Result", 2)
        if a_sock is not None and b_sock is not None and res_sock is not None:
            nt.links.new(lw.outputs["Facing"], fac_sock)
            nt.links.new(tex.outputs["Color"], a_sock)
            nt.links.new(ramp.outputs["Color"], b_sock)
            nt.links.new(res_sock, bsdf.inputs["Base Color"])
        else:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.18
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = 0.0
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.52
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.50
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.34
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.12
    return mat


def _blender_make_powder_coat_material(
    name: str,
    rgb: tuple[float, float, float],
    *,
    roughness: float = 0.38,
    specular_ior_level: float = 0.55,
    bump_strength: float = 0.08,
    metallic: float = 0.62,
) -> Any:
    """Satin brushed dark architectural steel shader with procedural roughness breakup (#345)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = getattr(mat, "node_tree", None)
    bsdf = nt.nodes.get("Principled BSDF") if nt is not None else None
    if bsdf is None or not hasattr(nt.nodes, "new"):
        return _blender_make_material(
            name, rgb, roughness=roughness, metallic=metallic, specular_ior_level=specular_ior_level
        )
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 7.0
    if "Roughness" in noise.inputs:
        noise.inputs["Roughness"].default_value = 0.65
    # Broad macro-sheen noise for realistic satin steel handling/brushing breakup (±0.09 roughness)
    macro = nt.nodes.new("ShaderNodeTexNoise")
    macro.inputs["Scale"].default_value = 9.5
    macro.inputs["Detail"].default_value = 4.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (rgb[0] * 0.84, rgb[1] * 0.84, rgb[2] * 0.86, 1.0)
    ramp.color_ramp.elements[1].color = (
        min(1.0, rgb[0] * 1.18),
        min(1.0, rgb[1] * 1.18),
        min(1.0, rgb[2] * 1.22),
        1.0,
    )
    if "Object" in tc.outputs:
        nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
        nt.links.new(tc.outputs["Object"], macro.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    r_map = nt.nodes.new("ShaderNodeMapRange")
    if hasattr(r_map, "clamp"):
        r_map.clamp = True
    if "From Min" in r_map.inputs and "Fac" in macro.outputs and "Result" in r_map.outputs:
        r_map.inputs["From Min"].default_value = 0.25
        r_map.inputs["From Max"].default_value = 0.75
        r_map.inputs["To Min"].default_value = max(0.18, float(roughness) - 0.09)
        r_map.inputs["To Max"].default_value = min(0.75, float(roughness) + 0.09)
        nt.links.new(macro.outputs["Fac"], r_map.inputs["Value"])
        nt.links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Metallic" in bsdf.inputs:
        bsdf.inputs["Metallic"].default_value = float(metallic)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior_level)
    if "Normal" in bsdf.inputs:
        bump = nt.nodes.new("ShaderNodeBump")
        if hasattr(bump, "inputs"):
            if "Strength" in bump.inputs:
                bump.inputs["Strength"].default_value = float(bump_strength)
            if "Distance" in bump.inputs:
                bump.inputs["Distance"].default_value = 0.00022
        if "Height" in bump.inputs:
            nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _blender_make_woven_cloth_material(
    name: str,
    rgb: tuple[float, float, float] = (0.045, 0.050, 0.056),
    *,
    fabric_kind: Literal["felt", "linen"] = "felt",
    roughness: float = 0.82,
    specular_ior_level: float = 0.35,
    sheen_weight: float = 0.15,
    bump_strength: float = 0.12,
    bump_distance: float = 0.00015,
) -> Any:
    """Metric-scale woven linen (crossed warp/weft thread relief) or fine heathered acoustic felt PBR shader.

    Uses `TexCoord.Object` in real meters (callers MUST apply object scale first via `_blender_apply_scale`!)
    so unapplied cube scale NEVER stretches fabric grain into broad ripples.
    """
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None or not hasattr(nt.nodes, "new"):
        return _blender_make_material(
            name,
            rgb,
            roughness=roughness,
            specular_ior_level=specular_ior_level,
            sheen_weight=sheen_weight,
        )
    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    mapping = nt.nodes.new("ShaderNodeMapping")
    if fabric_kind == "linen":
        mapping.inputs["Scale"].default_value = (195.0, 155.0, 195.0)
    else:
        # Fine isotropic wool-felt grain (avoids broad 2.4 cm cloudy blotches on large acoustic desk dividers)
        mapping.inputs["Scale"].default_value = (165.0, 165.0, 165.0)
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 1.0
    noise.inputs["Detail"].default_value = 10.0
    if "Roughness" in noise.inputs:
        noise.inputs["Roughness"].default_value = 0.74
    nt.links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    height_out = noise.outputs["Fac"]
    if fabric_kind == "linen":
        # Combine orthogonal warp + weft wave threads with slub noise for unmistakable tactile woven linen relief
        wave_x = nt.nodes.new("ShaderNodeTexWave")
        if hasattr(wave_x, "wave_type"):
            wave_x.wave_type = "BANDS"
        if hasattr(wave_x, "bands_direction"):
            wave_x.bands_direction = "X"
        wave_x.inputs["Scale"].default_value = 85.0
        if "Distortion" in wave_x.inputs:
            wave_x.inputs["Distortion"].default_value = 1.4
        wave_y = nt.nodes.new("ShaderNodeTexWave")
        if hasattr(wave_y, "wave_type"):
            wave_y.wave_type = "BANDS"
        if hasattr(wave_y, "bands_direction"):
            wave_y.bands_direction = "Y"
        wave_y.inputs["Scale"].default_value = 78.0
        if "Distortion" in wave_y.inputs:
            wave_y.inputs["Distortion"].default_value = 1.4
        nt.links.new(tex_coord.outputs["Object"], wave_x.inputs["Vector"])
        nt.links.new(tex_coord.outputs["Object"], wave_y.inputs["Vector"])
        add_xy = nt.nodes.new("ShaderNodeMath")
        can_idx_math = not isinstance(add_xy.inputs, dict) or (0 in add_xy.inputs and 1 in add_xy.inputs)
        if can_idx_math:
            if hasattr(add_xy, "operation"):
                add_xy.operation = "MULTIPLY_ADD"
                add_xy.inputs[1].default_value = 0.5
            nt.links.new(wave_x.outputs["Fac"], add_xy.inputs[0])
            nt.links.new(wave_y.outputs["Fac"], add_xy.inputs[2] if len(add_xy.inputs) > 2 else add_xy.inputs[1])
            mix_w = nt.nodes.new("ShaderNodeMath")
            if hasattr(mix_w, "operation"):
                mix_w.operation = "MULTIPLY_ADD"
                mix_w.inputs[1].default_value = 0.45
            nt.links.new(add_xy.outputs["Value"], mix_w.inputs[0])
            nt.links.new(noise.outputs["Fac"], mix_w.inputs[2] if len(mix_w.inputs) > 2 else mix_w.inputs[1])
            height_out = mix_w.outputs["Value"]

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    lo_mul, hi_mul = (0.78, 1.18) if fabric_kind == "linen" else (0.85, 1.15)
    ramp.color_ramp.elements[0].color = (rgb[0] * lo_mul, rgb[1] * lo_mul, rgb[2] * (lo_mul + 0.01), 1.0)
    ramp.color_ramp.elements[1].color = (
        min(1.0, rgb[0] * hi_mul),
        min(1.0, rgb[1] * hi_mul),
        min(1.0, rgb[2] * (hi_mul + 0.02)),
        1.0,
    )
    nt.links.new(height_out, ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior_level)
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.0
    if "Normal" in bsdf.inputs:
        bump = nt.nodes.new("ShaderNodeBump")
        if hasattr(bump, "inputs"):
            if "Strength" in bump.inputs:
                bump.inputs["Strength"].default_value = float(bump_strength)
            if "Distance" in bump.inputs:
                bump.inputs["Distance"].default_value = float(bump_distance)
        if "Height" in bump.inputs:
            nt.links.new(height_out, bump.inputs["Height"])
            nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _blender_make_pbr_surface_material(
    name: str,
    tex_info: dict[str, Any] | None,
    fallback_rgb: tuple[float, float, float],
    *,
    fallback_roughness: float = 0.76,
    min_roughness: float = 0.58,
    max_roughness: float = 0.92,
    repeat_size_m: float = 1.80,
    is_wood: bool = False,
    bump_strength: float = 0.35,
    horizontal_front_grain: bool = False,
    override_repeat_size_m: bool = False,
    target_linear_median: tuple[float, float, float] | None = None,
    specular_ior_level: float = 0.45,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.32,
    allow_procedural_fallback: bool = True,
) -> Any:
    """Build real 2K Poly Haven CC0 PBR surface shader with `TraceGrain` UVMap + FLAT + true tangent NormalMap (#224)."""
    albedo_path = str(tex_info.get("albedo_path", "")) if isinstance(tex_info, dict) else ""
    rough_path = str(tex_info.get("roughness_path", "")) if isinstance(tex_info, dict) else ""
    rough_chan = str(tex_info.get("roughness_channel", "RGB")).upper() if isinstance(tex_info, dict) else "RGB"
    normal_path = str(tex_info.get("normal_gl_path", "")) if isinstance(tex_info, dict) else ""
    has_albedo = bool(albedo_path) and Path(albedo_path).exists()
    if not has_albedo:
        if not allow_procedural_fallback:
            raise FileNotFoundError(
                f"Missing required 2K PBR surface albedo texture for {name!r} "
                f"(albedo_path={albedo_path!r}, allow_procedural_fallback=False)"
            )
        if is_wood:
            return _blender_make_wood_material(name, fallback_rgb)
        return _blender_make_material(
            name,
            fallback_rgb,
            roughness=fallback_roughness,
            specular_ior_level=specular_ior_level,
            coat_weight=coat_weight,
            coat_roughness=coat_roughness if coat_weight > 0.0 else None,
        )
    if not hasattr(bpy.data, "images") or not hasattr(bpy.data.images, "load"):
        if is_wood:
            return _blender_make_wood_material(name, fallback_rgb)
        return _blender_make_material(name, fallback_rgb, roughness=fallback_roughness)

    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None or not hasattr(nt.nodes, "new"):
        return _blender_make_material(name, fallback_rgb, roughness=fallback_roughness)

    # Set calibrated dielectric Principled BSDF surface response (Spec, Coat, IOR=1.50)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior_level)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    if coat_weight > 0.0 and "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = float(coat_roughness)

    # P1 Metric Board UVs: `ShaderNodeUVMap("TraceGrain")` + `FLAT` projection on all 3 PBR maps!
    # (`TraceGrain` vertices are already scaled by physical Poly Haven `repeat_size_m`!)
    uv_node = nt.nodes.new("ShaderNodeUVMap")
    if hasattr(uv_node, "uv_map"):
        uv_node.uv_map = TRACE_GRAIN_UV_LAYER
    uv_out = uv_node.outputs["UV"]
    if override_repeat_size_m:
        raw_rep = repeat_size_m
        rep_scale = 1.0 / max(0.25, float(raw_rep[0] if isinstance(raw_rep, (list, tuple)) else raw_rep))
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Scale"].default_value = (rep_scale, rep_scale, 1.0)
        nt.links.new(uv_out, mapping.inputs["Vector"])
        vec_out = mapping.outputs["Vector"]
    else:
        vec_out = uv_out

    img_albedo = bpy.data.images.load(albedo_path, check_existing=True)
    if hasattr(img_albedo, "colorspace_settings"):
        img_albedo.colorspace_settings.name = "sRGB"
    tex_albedo = nt.nodes.new("ShaderNodeTexImage")
    tex_albedo.image = img_albedo
    if hasattr(tex_albedo, "projection"):
        tex_albedo.projection = "FLAT"
    nt.links.new(vec_out, tex_albedo.inputs["Vector"])

    # Normalize source tile to exact target scene-linear median while preserving spatial variation!
    if target_linear_median is not None:
        gain_rgb = compute_linear_tile_gain(albedo_path, target_linear_median)
        v_mul = nt.nodes.new("ShaderNodeVectorMath")
        if hasattr(v_mul, "operation"):
            v_mul.operation = "MULTIPLY"
        nt.links.new(tex_albedo.outputs["Color"], v_mul.inputs[0])
        v_mul.inputs[1].default_value = gain_rgb
        nt.links.new(v_mul.outputs["Vector"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(tex_albedo.outputs["Color"], bsdf.inputs["Base Color"])

    if rough_path and Path(rough_path).exists():
        img_rough = bpy.data.images.load(rough_path, check_existing=True)
        if hasattr(img_rough, "colorspace_settings"):
            img_rough.colorspace_settings.name = "Non-Color"
        tex_rough = nt.nodes.new("ShaderNodeTexImage")
        tex_rough.image = img_rough
        if hasattr(tex_rough, "projection"):
            tex_rough.projection = "FLAT"
        nt.links.new(vec_out, tex_rough.inputs["Vector"])
        rough_src = tex_rough.outputs["Color"]
        # Defensive ARM `.G` channel extraction if a packed ARM map was supplied directly!
        if rough_chan == "G" or "_arm_" in Path(rough_path).name.lower():
            sep_col = nt.nodes.new("ShaderNodeSeparateColor")
            nt.links.new(tex_rough.outputs["Color"], sep_col.inputs["Color"])
            rough_src = sep_col.outputs["Green"]
        map_r = nt.nodes.new("ShaderNodeMapRange")
        if hasattr(map_r, "clamp"):
            map_r.clamp = True
        if "From Min" in map_r.inputs:
            map_r.inputs["From Min"].default_value = 0.0
            map_r.inputs["From Max"].default_value = 1.0
            map_r.inputs["To Min"].default_value = float(min_roughness)
            map_r.inputs["To Max"].default_value = float(max_roughness)
            nt.links.new(rough_src, map_r.inputs["Value"])
            # p4c (#345): Multi-scale procedural roughness breakup (±0.095) breaks pristine uniform CG sheen!
            # Drives noise directly from metric `TraceGrain` `uv_out` (ZERO ShaderNodeTexCoord or ShaderNodeBump!).
            r_noise = nt.nodes.new("ShaderNodeTexNoise")
            if "Fac" in r_noise.outputs and "Scale" in r_noise.inputs:
                r_noise.inputs["Scale"].default_value = 3.8 if is_wood else 2.4
                if "Detail" in r_noise.inputs:
                    r_noise.inputs["Detail"].default_value = 5.0
                if "Roughness" in r_noise.inputs:
                    r_noise.inputs["Roughness"].default_value = 0.62
                r_delta = nt.nodes.new("ShaderNodeMapRange")
                if hasattr(r_delta, "clamp"):
                    r_delta.clamp = True
                r_delta.inputs["From Min"].default_value = 0.25
                r_delta.inputs["From Max"].default_value = 0.75
                r_delta.inputs["To Min"].default_value = -0.095
                r_delta.inputs["To Max"].default_value = 0.095
                r_add = nt.nodes.new("ShaderNodeMath")
                if hasattr(r_add, "operation"):
                    r_add.operation = "ADD"
                if hasattr(r_add, "use_clamp"):
                    r_add.use_clamp = True
                nt.links.new(uv_out, r_noise.inputs["Vector"])
                nt.links.new(r_noise.outputs["Fac"], r_delta.inputs["Value"])
                nt.links.new(map_r.outputs["Result"], r_add.inputs[0])
                nt.links.new(r_delta.outputs["Result"], r_add.inputs[1])
                nt.links.new(r_add.outputs["Value"], bsdf.inputs["Roughness"])
            else:
                nt.links.new(map_r.outputs["Result"], bsdf.inputs["Roughness"])
        else:
            bsdf.inputs["Roughness"].default_value = fallback_roughness
    else:
        if not allow_procedural_fallback:
            raise FileNotFoundError(
                f"Missing required 2K PBR surface roughness map for {name!r}: {rough_path!r} (fallback disabled)"
            )
        bsdf.inputs["Roughness"].default_value = fallback_roughness

    # P1 True Tangent Normal Map: `nor_gl (Non-Color) -> ShaderNodeNormalMap(TANGENT, uv_map="TraceGrain") -> Normal`!
    if "Normal" in bsdf.inputs and normal_path and Path(normal_path).exists():
        img_norm = bpy.data.images.load(normal_path, check_existing=True)
        if hasattr(img_norm, "colorspace_settings"):
            img_norm.colorspace_settings.name = "Non-Color"
        tex_norm = nt.nodes.new("ShaderNodeTexImage")
        tex_norm.image = img_norm
        if hasattr(tex_norm, "projection"):
            tex_norm.projection = "FLAT"
        nt.links.new(vec_out, tex_norm.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        if hasattr(nmap, "space"):
            nmap.space = "TANGENT"
        if hasattr(nmap, "uv_map"):
            nmap.uv_map = TRACE_GRAIN_UV_LAYER
        if "Strength" in nmap.inputs:
            nmap.inputs["Strength"].default_value = float(bump_strength)
        nt.links.new(tex_norm.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])
    elif not allow_procedural_fallback:
        raise FileNotFoundError(
            f"Missing required 2K PBR surface normal map for {name!r}: {normal_path!r} (fallback disabled)"
        )

    if is_wood and _wood_albedo_has_vertical_grain(albedo_path):
        _ROTATE_V_MATERIAL_NAMES.add(str(getattr(mat, "name", name)))
    return mat


def _blender_apply_box_bevel(obj: Any, *, width: float = 0.003, segments: int = 2) -> None:
    """Apply scale + subtle real-world chamfer bevel to any spawned Blender box (works cleanly across batched loops!)."""
    if bpy is None or not hasattr(obj, "modifiers"):
        return
    with contextlib.suppress(RuntimeError, TypeError, ValueError, AttributeError):
        _blender_apply_scale(obj)
        bev = obj.modifiers.new(name="EdgeBevel", type="BEVEL")
        bev.width = float(width)
        bev.segments = int(segments)
        if hasattr(bev, "limit_method"):
            bev.limit_method = "ANGLE"


def _blender_make_dark_walnut_pbr_material(
    name: str,
    surface_textures: dict[str, dict[str, Any]] | None,
    fallback_rgb: tuple[float, float, float],
    *,
    value_scale: float = 0.40,
    sat_scale: float = 1.12,
    min_roughness: float = 0.47,
    max_roughness: float = 0.63,
    repeat_size_m: float = 1.80,
    bump_strength: float = 0.35,
    target_linear_median: tuple[float, float, float] | None = None,
    specular_ior_level: float = 0.50,
    coat_weight: float = 0.12,
    coat_roughness: float = 0.32,
    allow_procedural_fallback: bool = True,
    texture_role: str = "desk_wood",
) -> Any:
    """Build a calibrated 2K PBR dark walnut shader using `TraceGrain` UVMap + FLAT + true tangent NormalMap (#224)."""
    st_map = surface_textures or {}
    tex_info = st_map.get(texture_role) or st_map.get("desk_wood")
    albedo_path = str(tex_info.get("albedo_path", "")) if isinstance(tex_info, dict) else ""
    rough_path = str(tex_info.get("roughness_path", "")) if isinstance(tex_info, dict) else ""
    rough_chan = str(tex_info.get("roughness_channel", "RGB")).upper() if isinstance(tex_info, dict) else "RGB"
    normal_path = str(tex_info.get("normal_gl_path", "")) if isinstance(tex_info, dict) else ""
    has_albedo = bool(albedo_path) and Path(albedo_path).exists()
    if not has_albedo:
        if not allow_procedural_fallback and surface_textures:
            raise FileNotFoundError(f"Missing required 2K PBR wood texture for {name!r} (albedo_path={albedo_path!r})")
        return _blender_make_wood_material(name, fallback_rgb)
    if not hasattr(bpy.data, "images") or not hasattr(bpy.data.images, "load"):
        return _blender_make_wood_material(name, fallback_rgb)

    # Default calibrated scene-linear walnut medians: panel (0.12, 0.064, 0.034) vs darker rails (0.080, 0.042, 0.022)
    eff_target = (
        target_linear_median
        if target_linear_median is not None
        else ((0.080, 0.042, 0.022) if value_scale <= 0.35 else (0.120, 0.064, 0.034))
    )
    return _blender_make_pbr_surface_material(
        name,
        {
            "albedo_path": albedo_path,
            "roughness_path": rough_path,
            "roughness_channel": rough_chan,
            "normal_gl_path": normal_path,
            "repeat_size_m": tex_info.get("repeat_size_m", [repeat_size_m, repeat_size_m])
            if isinstance(tex_info, dict)
            else [repeat_size_m, repeat_size_m],
        },
        fallback_rgb,
        fallback_roughness=0.55,
        min_roughness=min_roughness,
        max_roughness=max_roughness,
        repeat_size_m=repeat_size_m,
        is_wood=True,
        bump_strength=bump_strength,
        target_linear_median=eff_target,
        specular_ior_level=specular_ior_level,
        coat_weight=coat_weight,
        coat_roughness=coat_roughness,
        allow_procedural_fallback=allow_procedural_fallback,
    )


def _crate_flush_framing_boxes(
    outer_box: AABB3D,
    *,
    relief_m: float = 0.004,
) -> list[tuple[str, AABB3D]]:
    """Return strictly non-overlapping exterior wooden crate framing stiles, rails & center plank seam inside outer_box."""
    x0, y0, z0 = outer_box.x_min, outer_box.y_min, outer_box.z_min
    x1, y1, z1 = outer_box.x_max, outer_box.y_max, outer_box.z_max
    w = x1 - x0
    d = y1 - y0
    h = z1 - z0
    r = float(relief_m)
    stile_w = min(0.026, 0.09 * w)
    rail_h = min(0.024, 0.14 * h)
    mid_h = min(0.016, 0.09 * h)
    z_mid = 0.5 * (z0 + z1)

    trim: list[tuple[str, AABB3D]] = [
        # Front (-Y) face recessed panel framing: 2 vertical corner stiles + top/bottom rails + mid plank batten
        ("trim_front_l", AABB3D(x0, y0, z0, x0 + stile_w, y0 + r, z1)),
        ("trim_front_r", AABB3D(x1 - stile_w, y0, z0, x1, y0 + r, z1)),
        ("trim_front_bot", AABB3D(x0 + stile_w, y0, z0, x1 - stile_w, y0 + r, z0 + rail_h)),
        ("trim_front_top", AABB3D(x0 + stile_w, y0, z1 - rail_h, x1 - stile_w, y0 + r, z1)),
        ("trim_front_mid", AABB3D(x0 + stile_w, y0, z_mid - 0.5 * mid_h, x1 - stile_w, y0 + r, z_mid + 0.5 * mid_h)),
        # Left (-X) exterior face framing (starts strictly at y0 + r to avoid corner overlap!)
        ("trim_left_f", AABB3D(x0, y0 + r, z0, x0 + r, min(y1, y0 + stile_w), z1)),
        ("trim_left_b", AABB3D(x0, max(y0 + stile_w, y1 - stile_w), z0, x0 + r, y1, z1)),
        ("trim_left_bot", AABB3D(x0, y0 + stile_w, z0, x0 + r, y1 - stile_w, z0 + rail_h)),
        ("trim_left_top", AABB3D(x0, y0 + stile_w, z1 - rail_h, x0 + r, y1 - stile_w, z1)),
        # Right (+X) exterior face framing
        ("trim_right_f", AABB3D(x1 - r, y0 + r, z0, x1, min(y1, y0 + stile_w), z1)),
        ("trim_right_b", AABB3D(x1 - r, max(y0 + stile_w, y1 - stile_w), z0, x1, y1, z1)),
        ("trim_right_bot", AABB3D(x1 - r, y0 + stile_w, z0, x1, y1 - stile_w, z0 + rail_h)),
        ("trim_right_top", AABB3D(x1 - r, y0 + stile_w, z1 - rail_h, x1, y1 - stile_w, z1)),
    ]
    return (
        [
            (name, box)
            for name, box in trim
            if box.x_max > box.x_min + 1e-4 and box.y_max > box.y_min + 1e-4 and box.z_max > box.z_min + 1e-4
        ]
        if (d > 2.2 * stile_w and w > 2.2 * stile_w and h > 2.4 * rail_h)
        else []
    )


def _horizontal_forward_and_yaw(
    forward_world: tuple[float, float, float],
    local_forward_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> tuple[float, float, float, float, float]:
    """Return unit horizontal `(fx, fy, rx, ry, yaw_rad)` aligning `local_forward_axis` to `forward_world`."""
    fx_raw, fy_raw = float(forward_world[0]), float(forward_world[1])
    norm = math.hypot(fx_raw, fy_raw)
    if norm <= 1.0e-9:
        fx, fy = 0.0, 1.0
    else:
        fx, fy = fx_raw / norm, fy_raw / norm
    rx, ry = fy, -fx

    afx_raw, afy_raw = float(local_forward_axis[0]), float(local_forward_axis[1])
    anorm = math.hypot(afx_raw, afy_raw)
    afx, afy = (afx_raw / anorm, afy_raw / anorm) if anorm > 1.0e-9 else (0.0, 1.0)
    yaw = math.atan2(fy, fx) - math.atan2(afy, afx)
    # Normalize to (-pi, pi] while keeping exact pi for (0, -1) with default (0, 1) local forward.
    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
    if abs(yaw + math.pi) < 1.0e-12:
        yaw = math.pi
    return fx, fy, rx, ry, yaw


def _evaluated_world_vertices(mesh_objs: list[Any]) -> np.ndarray:
    """Return `(N, 3)` float64 world-space evaluated mesh vertices via `evaluated_get(depsgraph).to_mesh()`."""
    view_layer = getattr(bpy.context, "view_layer", None)
    if view_layer is not None and hasattr(view_layer, "update"):
        view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get() if hasattr(bpy.context, "evaluated_depsgraph_get") else None
    pts: list[tuple[float, float, float]] = []
    for mo in mesh_objs:
        if depsgraph is not None and hasattr(mo, "evaluated_get"):
            eval_obj = mo.evaluated_get(depsgraph)
            mesh = eval_obj.to_mesh()
            try:
                mw = eval_obj.matrix_world
                for v in mesh.vertices:
                    wc = mw @ v.co
                    pts.append((float(wc.x), float(wc.y), float(wc.z)))
            finally:
                eval_obj.to_mesh_clear()
        else:
            mw = getattr(mo, "matrix_world", None)
            data = getattr(mo, "data", None)
            verts = getattr(data, "vertices", None) if data is not None else None
            if verts:
                for v in verts:
                    co = getattr(v, "co", v)
                    wc = mw @ co if mw is not None else co
                    pts.append(
                        (
                            float(wc.x) if hasattr(wc, "x") else float(wc[0]),
                            float(wc.y) if hasattr(wc, "y") else float(wc[1]),
                            float(wc.z) if hasattr(wc, "z") else float(wc[2]),
                        )
                    )
            else:
                for corner in getattr(mo, "bound_box", ()):
                    vec = Vector(corner) if Vector is not None else corner
                    wc = mw @ vec if mw is not None else vec
                    pts.append(
                        (
                            float(wc.x) if hasattr(wc, "x") else float(wc[0]),
                            float(wc.y) if hasattr(wc, "y") else float(wc[1]),
                            float(wc.z) if hasattr(wc, "z") else float(wc[2]),
                        )
                    )
    if not pts:
        return np.zeros((0, 3), dtype=np.float64)
    return np.asarray(pts, dtype=np.float64)


def _evaluated_mesh_topology_stats(mesh_objs: list[Any]) -> tuple[int, int]:
    """Return `(non_manifold_edge_count, loose_vertex_count)` across evaluated meshes via `bmesh` (0, 0 in mock)."""
    if bmesh is None or not hasattr(bpy.context, "evaluated_depsgraph_get"):
        return 0, 0
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    non_manifold_edges = 0
    loose_verts = 0
    for mo in mesh_objs:
        if not hasattr(mo, "evaluated_get"):
            continue
        eval_obj = mo.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            bm = bmesh.new()
            try:
                bm.from_mesh(mesh)
                for e in bm.edges:
                    if not e.is_manifold:
                        non_manifold_edges += 1
                for v in bm.verts:
                    if not v.link_faces:
                        loose_verts += 1
            finally:
                bm.free()
        finally:
            eval_obj.to_mesh_clear()
    return non_manifold_edges, loose_verts


def _check_decimation_integrity(
    pre_extents_m: tuple[float, float, float],
    post_extents_m: tuple[float, float, float],
    pre_non_manifold: int,
    post_non_manifold: int,
    pre_loose_verts: int,
    post_loose_verts: int,
    *,
    object_id: str,
    max_extent_drift_m: float = MAX_DECIMATE_EXTENT_DRIFT_M,
    max_non_manifold_increase: int = MAX_DECIMATE_NON_MANIFOLD_INCREASE,
    max_loose_verts_increase: int = MAX_DECIMATE_LOOSE_VERTS_INCREASE,
) -> tuple[bool, str]:
    """Gate-2 post-decimation integrity check: reject >8 mm bbox/height bloat or torn non-manifold explosion."""
    drifts = [abs(float(post_extents_m[k]) - float(pre_extents_m[k])) for k in range(3)]
    max_drift = max(drifts)
    if max_drift > max_extent_drift_m:
        return (
            False,
            f"decimation_extent_drift({object_id}:max_drift={max_drift:.4f}m>{max_extent_drift_m:.4f}m,"
            f"pre={tuple(round(x, 4) for x in pre_extents_m)},post={tuple(round(x, 4) for x in post_extents_m)})",
        )
    nm_delta = int(post_non_manifold) - int(pre_non_manifold)
    if nm_delta > max_non_manifold_increase:
        return (
            False,
            f"decimation_non_manifold_explosion({object_id}:{pre_non_manifold}->{post_non_manifold},"
            f"delta={nm_delta}>{max_non_manifold_increase})",
        )
    lv_delta = int(post_loose_verts) - int(pre_loose_verts)
    if lv_delta > max_loose_verts_increase:
        return (
            False,
            f"decimation_loose_verts_explosion({object_id}:{pre_loose_verts}->{post_loose_verts},"
            f"delta={lv_delta}>{max_loose_verts_increase})",
        )
    return True, "ok"


def _pin_decimation_islands(mesh_obj: Any, decimate: Any) -> None:
    """Keep a face on each edge-connected source surface when a collapse strands vertices."""
    faces = list(mesh_obj.data.polygons)
    neighbors: dict[tuple[int, int], list[int]] = {}
    for face in faces:
        for edge in face.edge_keys:
            neighbors.setdefault(edge, []).append(face.index)
    visited: set[int] = set()
    pinned: set[int] = set()
    for face in faces:
        if face.index in visited:
            continue
        pending = [face.index]
        visited.add(face.index)
        anchor = face
        while pending:
            current = faces[pending.pop()]
            if current.area > anchor.area:
                anchor = current
            for edge in current.edge_keys:
                for index in neighbors[edge]:
                    if index not in visited:
                        visited.add(index)
                        pending.append(index)
        pinned.update(anchor.vertices)
    if pinned:
        group = mesh_obj.vertex_groups.new(name="TraceSurfaceAnchors")
        group.add(sorted(pinned), 1.0, "REPLACE")
        decimate.vertex_group = group.name
        decimate.invert_vertex_group = True
        decimate.vertex_group_factor = 1.0


def _evaluated_loop_triangles(mesh_objs: list[Any]) -> int:
    """Count exact evaluated `loop_triangles` across all mesh instances after modifiers."""
    view_layer = getattr(bpy.context, "view_layer", None)
    if view_layer is not None and hasattr(view_layer, "update"):
        view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get() if hasattr(bpy.context, "evaluated_depsgraph_get") else None
    total = 0
    for mo in mesh_objs:
        if depsgraph is not None and hasattr(mo, "evaluated_get"):
            eval_obj = mo.evaluated_get(depsgraph)
            mesh = eval_obj.to_mesh()
            try:
                mesh.calc_loop_triangles()
                total += len(mesh.loop_triangles)
            finally:
                eval_obj.to_mesh_clear()
        else:
            data = getattr(mo, "data", None)
            polys = getattr(data, "polygons", None) if data is not None else None
            if polys is not None:
                total += len(polys)
    return total


def _stranded_surface_anchors(source: Any, reduced: Any) -> list[int]:
    """Return source face vertices around evaluated positions that no longer belong to any face."""
    connected = {index for face in reduced.polygons for index in face.vertices}
    stranded = [tuple(vertex.co) for vertex in reduced.vertices if vertex.index not in connected]
    if not stranded or not len(source.polygons):
        return []

    coordinates = np.asarray([tuple(vertex.co) for vertex in source.vertices])
    nearest: set[int] = set()
    for point in stranded:
        squared_distances = np.sum((coordinates - point) ** 2, axis=1)
        nearest.update(np.flatnonzero(squared_distances == squared_distances.min()).tolist())
    anchors = {
        tuple(coordinates[index])
        for face in source.polygons
        if not nearest.isdisjoint(face.vertices)
        for index in face.vertices
    }
    # Weld can combine authored UV seam copies before collapse reads their protection weights.
    return [index for index, position in enumerate(coordinates) if tuple(position) in anchors]


def _pin_stranded_surfaces(mesh_obj: Any, decimate: Any) -> None:
    bpy.context.view_layer.update()
    evaluated = mesh_obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    reduced = evaluated.to_mesh()
    try:
        anchors = _stranded_surface_anchors(mesh_obj.data, reduced)
    finally:
        evaluated.to_mesh_clear()
    if anchors:
        mesh_obj.vertex_groups[decimate.vertex_group].add(anchors, 1.0, "REPLACE")


def _verify_decimated_asset(
    mesh_objs: list[Any],
    modifiers: list[tuple[Any, Any]],
    pre_extents: tuple[float, float, float] | None,
    pre_non_manifold: int,
    pre_loose: int,
    pose: ObjectPose3D,
    target_cap: int,
) -> None:
    """Verify against the welded asset, protecting islands and then stranded regions within those islands."""
    triangle_limit = None
    for attempt in range(3):
        verts = _evaluated_world_vertices(mesh_objs)
        if pre_extents is None or not verts.size:
            raise ValueError(f"Missing evaluated decimation bounds for {pose.asset_id!r}")
        x, y, z = np.ptp(verts, axis=0)
        non_manifold, loose = _evaluated_mesh_topology_stats(mesh_objs)
        ok, reason = _check_decimation_integrity(
            pre_extents,
            (float(x), float(y), float(z)),
            pre_non_manifold,
            non_manifold,
            pre_loose,
            loose,
            object_id=pose.object_id,
        )
        if ok:
            return
        if attempt == 2 or not reason.startswith("decimation_loose_verts_explosion("):
            raise ValueError(f"Post-decimation integrity failed for {pose.object_id!r} ({pose.asset_id}): {reason}")
        if triangle_limit is None:
            triangle_limit = max(target_cap, _evaluated_loop_triangles(mesh_objs))
        protect = _pin_decimation_islands if attempt == 0 else _pin_stranded_surfaces
        for mesh, modifier in modifiers:
            protect(mesh, modifier)
        retry_tris = _evaluated_loop_triangles(mesh_objs)
        if retry_tris > triangle_limit:
            raise ValueError(
                f"Protected decimation exceeds triangle budget for {pose.asset_id!r}: {retry_tris}>{triangle_limit}"
            )


def _evaluated_surface_com_xy(mesh_objs: list[Any]) -> tuple[float, float] | None:
    """Compute triangle-area-weighted 2D surface centroid (COM proxy) in world XY across evaluated meshes."""
    view_layer = getattr(bpy.context, "view_layer", None)
    if view_layer is not None and hasattr(view_layer, "update"):
        view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get() if hasattr(bpy.context, "evaluated_depsgraph_get") else None
    if depsgraph is None:
        return None
    total_area = 0.0
    weighted_x = 0.0
    weighted_y = 0.0
    for mo in mesh_objs:
        if not hasattr(mo, "evaluated_get"):
            continue
        eval_obj = mo.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        try:
            mesh.calc_loop_triangles()
            if not mesh.loop_triangles or not mesh.vertices:
                continue
            mw = eval_obj.matrix_world
            wverts = np.asarray(
                [(float((mw @ v.co).x), float((mw @ v.co).y), float((mw @ v.co).z)) for v in mesh.vertices],
                dtype=np.float64,
            )
            tris = np.asarray([tuple(lt.vertices) for lt in mesh.loop_triangles], dtype=np.int64)
            v0 = wverts[tris[:, 0]]
            v1 = wverts[tris[:, 1]]
            v2 = wverts[tris[:, 2]]
            areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
            area_sum = float(areas.sum())
            if area_sum > 1.0e-12:
                centroids = (v0[:, :2] + v1[:, :2] + v2[:, :2]) / 3.0
                weighted_x += float(np.dot(areas, centroids[:, 0]))
                weighted_y += float(np.dot(areas, centroids[:, 1]))
                total_area += area_sum
        finally:
            eval_obj.to_mesh_clear()
    if total_area <= 1.0e-12:
        return None
    return (weighted_x / total_area, weighted_y / total_area)


def _check_flat_base_support_stability(
    verts_world: np.ndarray,
    support_z: float,
    *,
    contact_band_m: float = 0.008,
    com_xy: tuple[float, float] | None = None,
) -> tuple[bool, str]:
    """Verify flat-base support footprint using evaluated COM proxy (rejects point spikes & unstable overhangs)."""
    if verts_world.shape[0] < 3:
        return False, "insufficient_vertices"
    b_min = verts_world.min(axis=0)
    b_max = verts_world.max(axis=0)
    xy_span = max(float(b_max[0] - b_min[0]), float(b_max[1] - b_min[1]))
    contact_mask = verts_world[:, 2] <= (support_z + contact_band_m)
    contact_pts = verts_world[contact_mask]
    if contact_pts.shape[0] < 3:
        return False, f"single_vertex_or_point_contact(n_contact={contact_pts.shape[0]})"
    c_min_xy = contact_pts[:, :2].min(axis=0)
    c_max_xy = contact_pts[:, :2].max(axis=0)
    c_span = max(float(c_max_xy[0] - c_min_xy[0]), float(c_max_xy[1] - c_min_xy[1]))
    if xy_span > 0.05 and c_span < 0.006:
        return False, f"contact_footprint_too_narrow(contact_span={c_span:.4f}m,obj_span={xy_span:.4f}m)"
    # Use evaluated area/vertex-weighted 2D centroid (COM proxy) rather than extremal AABB midpoint skewed by handles!
    obj_com_xy = np.asarray(com_xy, dtype=np.float64) if com_xy is not None else np.mean(verts_world[:, :2], axis=0)
    overhang_margin = max(0.025, 0.20 * xy_span)
    if (
        obj_com_xy[0] < c_min_xy[0] - overhang_margin
        or obj_com_xy[0] > c_max_xy[0] + overhang_margin
        or obj_com_xy[1] < c_min_xy[1] - overhang_margin
        or obj_com_xy[1] > c_max_xy[1] + overhang_margin
    ):
        return False, "unstable_support_overhang"
    return True, "ok"


def _translate_root_z(obj: Any, dz: float) -> None:
    loc = obj.location
    lx = float(loc.x) if hasattr(loc, "x") else float(loc[0])
    ly = float(loc.y) if hasattr(loc, "y") else float(loc[1])
    lz = float(loc.z) if hasattr(loc, "z") else float(loc[2])
    obj.location = (lx, ly, lz + dz)


def _ground_object_group_to_support(
    root_objs: list[Any],
    mesh_objs: list[Any],
    support_z: float,
    *,
    object_id: str,
    check_stability: bool = True,
) -> AABB3D:
    """Translate unparented root(s) in world Z so evaluated meshes satisfy `0.0 <= min_world_z - support_z <= 0.0001 m`."""
    verts = _evaluated_world_vertices(mesh_objs)
    if verts.shape[0] == 0:
        raise ValueError(f"Grounding failed for {object_id!r}: zero evaluated vertices")

    min_z = float(verts[:, 2].min())
    dz = support_z - min_z
    if abs(dz) > 1.0e-7:
        for ro in root_objs:
            _translate_root_z(ro, dz)
        verts = _evaluated_world_vertices(mesh_objs)
        min_z = float(verts[:, 2].min())

    gap = min_z - support_z
    # Absorb Blender float32 vertex storage sub-micron negative rounding without ever allowing sink < 0.0!
    if -1.0e-5 <= gap < 0.0:
        for ro in root_objs:
            _translate_root_z(ro, -gap + 2.0e-6)
        verts = _evaluated_world_vertices(mesh_objs)
        min_z = float(verts[:, 2].min())
        gap = min_z - support_z

    if not (0.0 <= gap <= MAX_GROUNDING_GAP_M):
        raise ValueError(
            f"Grounding assertion failed for {object_id!r}: min_world_z={min_z:.6f}, "
            f"support_z={support_z:.6f}, gap={gap:.6f}m outside [0.0, {MAX_GROUNDING_GAP_M}]"
        )

    if check_stability:
        com_xy = _evaluated_surface_com_xy(mesh_objs)
        stable_ok, stable_reason = _check_flat_base_support_stability(verts, support_z, com_xy=com_xy)
        if not stable_ok:
            raise ValueError(f"Support stability failed for {object_id!r}: {stable_reason}")

    b_min = verts.min(axis=0)
    b_max = verts.max(axis=0)
    return AABB3D(
        float(b_min[0]),
        float(b_min[1]),
        float(b_min[2]),
        float(b_max[0]),
        float(b_max[1]),
        float(b_max[2]),
    )


def _blender_assign_obj(
    name: str,
    scale: tuple[float, float, float],
    pass_index: int,
    mat: Any,
    *,
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    smooth: bool = False,
) -> Any:
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = scale
    obj.rotation_euler = rotation_euler
    obj.pass_index = pass_index
    obj.data.materials.append(mat)
    if smooth:
        _blender_apply_smooth_shading(obj)
    return obj


def _blender_spawn_box(
    name: str,
    center: tuple[float, float, float],
    extents: tuple[float, float, float],
    pass_index: int,
    rgb: tuple[float, float, float],
    *,
    rotation_z: float = 0.0,
    roughness: float = 0.55,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
    material: Any = None,
) -> Any:
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    mat = (
        material
        if material is not None
        else _blender_make_material(
            f"mat_{name}", rgb, roughness=roughness, metallic=metallic, coat_weight=coat_weight
        )
    )
    return _blender_assign_obj(name, extents, pass_index, mat, rotation_euler=(0.0, 0.0, rotation_z))


def _blender_spawn_cylinder(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    depth: float,
    pass_index: int,
    rgb: tuple[float, float, float],
    *,
    vertices: int = 24,
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    roughness: float = 0.35,
    metallic: float = 0.0,
    coat_weight: float = 0.0,
) -> Any:
    if hasattr(bpy.ops.mesh, "primitive_cylinder_add"):
        bpy.ops.mesh.primitive_cylinder_add(vertices=vertices, radius=radius, depth=depth, location=center)
        scale = (1.0, 1.0, 1.0)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
        scale = (2.0 * radius, 2.0 * radius, depth)
    mat = _blender_make_material(f"mat_{name}", rgb, roughness=roughness, metallic=metallic, coat_weight=coat_weight)
    return _blender_assign_obj(name, scale, pass_index, mat, rotation_euler=rotation_euler, smooth=True)


def _blender_spawn_cone(
    name: str,
    center: tuple[float, float, float],
    radius1: float,
    radius2: float,
    depth: float,
    pass_index: int,
    rgb: tuple[float, float, float],
    *,
    vertices: int = 24,
    roughness: float = 0.35,
    metallic: float = 0.0,
) -> Any:
    if hasattr(bpy.ops.mesh, "primitive_cone_add"):
        bpy.ops.mesh.primitive_cone_add(
            vertices=vertices, radius1=radius1, radius2=radius2, depth=depth, location=center
        )
        scale = (1.0, 1.0, 1.0)
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
        scale = (2.0 * max(radius1, radius2), 2.0 * max(radius1, radius2), depth)
    mat = _blender_make_material(f"mat_{name}", rgb, roughness=roughness, metallic=metallic)
    return _blender_assign_obj(name, scale, pass_index, mat, smooth=True)


def _blender_spawn_sphere(
    name: str,
    center: tuple[float, float, float],
    radius: float,
    pass_index: int,
    rgb: tuple[float, float, float],
    *,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    rotation_euler: tuple[float, float, float] = (0.0, 0.0, 0.0),
    roughness: float = 0.50,
) -> Any:
    if hasattr(bpy.ops.mesh, "primitive_uv_sphere_add"):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=radius, location=center)
        eff_scale = scale
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
        eff_scale = (2.0 * radius * scale[0], 2.0 * radius * scale[1], 2.0 * radius * scale[2])
    mat = _blender_make_material(f"mat_{name}", rgb, roughness=roughness)
    return _blender_assign_obj(name, eff_scale, pass_index, mat, rotation_euler=rotation_euler, smooth=True)


def _blender_make_clock_cover() -> Any:
    """Model a thin clear cover with straight-through visibility and a weak polished reflection."""
    material = bpy.data.materials.new("ClockCover")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    transparent = tree.nodes.new("ShaderNodeBsdfTransparent")
    reflected = tree.nodes.new("ShaderNodeBsdfPrincipled")
    reflected.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    reflected.inputs["Metallic"].default_value = 1.0
    reflected.inputs["Roughness"].default_value = 0.04
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.04  # Normal-incidence reflectance for glass with IOR 1.5.
    tree.links.new(transparent.outputs[0], mix.inputs[1])
    tree.links.new(reflected.outputs[0], mix.inputs[2])
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(mix.outputs[0], output.inputs["Surface"])
    return material


def _restore_clock_cover(path: Path, meshes: list[Any]) -> None:
    """Replace the verified Poly Haven clock's opaque JPEG glass slot with a clear cover."""
    if path.suffix.lower() != ".gltf":
        return
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != ALARM_CLOCK_GLTF_SHA256:
        return
    glass_names = {m["name"] for m in json.loads(source)["materials"] if "glass" in m.get("name", "").lower()}
    slots = []
    for mesh in meshes:
        for slot in mesh.material_slots:
            if slot.material is None:
                continue
            name = slot.material.name
            stem, _, suffix = name.rpartition(".")
            if name in glass_names or (suffix.isdecimal() and stem in glass_names):
                slots.append(slot)
    if not slots:
        raise ValueError("Verified alarm clock imported without its authored glass material slot")
    cover = _blender_make_clock_cover()
    for slot in slots:
        slot.material = cover


def _blender_spawn_gltf_asset(
    obj_pose: ObjectPose3D,
    *,
    allow_procedural_fallback: bool = False,
    measured_bounds_out: dict[str, AABB3D] | None = None,
) -> list[Any] | None:
    """Import a real CC0/CC-BY-4.0 glTF/GLB mesh, preserve authored normals, decimate, and world-space ground.

    Fails closed when `obj_pose.mesh_local_path` is missing or fails to import unless
    `allow_procedural_fallback=True`. Preserves imported hierarchy & authored normals (NEVER calls
    `poly.use_smooth = True`), runs proportional multi-mesh decimation before final evaluated grounding,
    and asserts `0.0 <= min_world_z - support_z <= 0.0001 m`.
    """
    if not obj_pose.mesh_local_path:
        return None
    if not Path(obj_pose.mesh_local_path).exists():
        if allow_procedural_fallback:
            return None
        raise FileNotFoundError(
            f"Missing production glTF/GLB asset {obj_pose.asset_id!r} at {obj_pose.mesh_local_path!r}"
        )
    if not hasattr(bpy.ops, "import_scene") or not hasattr(bpy.ops.import_scene, "gltf"):
        if allow_procedural_fallback:
            return None
        raise RuntimeError(f"Blender glTF importer unavailable for asset {obj_pose.asset_id!r}")

    before = set(bpy.data.objects)
    try:
        bpy.ops.import_scene.gltf(filepath=str(obj_pose.mesh_local_path))
    except RuntimeError as exc:
        for leftover in [o for o in bpy.data.objects if o not in before]:
            if hasattr(bpy.data.objects, "remove"):
                bpy.data.objects.remove(leftover, do_unlink=True)
        if allow_procedural_fallback:
            sys.stderr.write(f"[warn] glTF import failed for {obj_pose.mesh_local_path}: {exc}\n")
            return None
        raise RuntimeError(
            f"glTF import failed for production asset {obj_pose.asset_id!r} ({obj_pose.mesh_local_path!r}): {exc}"
        ) from exc

    new_objs = [o for o in bpy.data.objects if o not in before]
    # Remove any extraneous imported CAMERA/LIGHT nodes so glTF files cannot pollute Cycles lighting
    stray_non_geom = [o for o in new_objs if getattr(o, "type", "") in ("CAMERA", "LIGHT")]
    if stray_non_geom:
        if hasattr(bpy.data.objects, "remove"):
            for stray in stray_non_geom:
                bpy.data.objects.remove(stray, do_unlink=True)
        stray_set = set(stray_non_geom)
        new_objs = [o for o in new_objs if o not in stray_set]
    mesh_objs = [o for o in new_objs if getattr(o, "type", "") == "MESH"]
    if not mesh_objs:
        if allow_procedural_fallback:
            return None
        raise RuntimeError(
            f"Imported glTF {obj_pose.asset_id!r} ({obj_pose.mesh_local_path!r}) contains zero MESH nodes"
        )

    if obj_pose.category_noun == "clock":
        _restore_clock_cover(Path(obj_pose.mesh_local_path), mesh_objs)

    # Capture imported top-level world transforms & evaluated world-space vertex bounds BEFORE reparenting!
    bpy.context.view_layer.update()
    new_set = set(new_objs)
    top_roots = [o for o in new_objs if o.parent is None or o.parent not in new_set]
    orig_mw = {
        ro: (ro.matrix_world.copy() if hasattr(getattr(ro, "matrix_world", None), "copy") else None)
        for ro in top_roots
    }

    verts_init = _evaluated_world_vertices(mesh_objs)
    if verts_init.shape[0] == 0:
        raise RuntimeError(f"Imported glTF {obj_pose.asset_id!r} produced zero evaluated vertices")
    raw_ext = np.maximum(verts_init.max(axis=0) - verts_init.min(axis=0), 1.0e-5)
    flat_axis: str | None = None
    verts_eff = verts_init
    if _should_lay_mesh_flat(obj_pose.asset_id):
        flat_axis, _ = _lay_flat_rotation_and_extents((float(raw_ext[0]), float(raw_ext[1]), float(raw_ext[2])))
        if flat_axis == "X":
            verts_eff = np.column_stack([verts_init[:, 0], verts_init[:, 2], -verts_init[:, 1]])
        elif flat_axis == "Y":
            verts_eff = np.column_stack([-verts_init[:, 2], verts_init[:, 1], verts_init[:, 0]])
    b_min = verts_eff.min(axis=0)
    b_max = verts_eff.max(axis=0)
    ext = np.maximum(b_max - b_min, 1.0e-5)

    # Uniform scale fitting inside target physical tabletop envelope while preserving real aspect ratio
    scale_factor = float(min(obj_pose.width_m / ext[0], obj_pose.depth_m / ext[1], obj_pose.height_m / ext[2]))
    cx, cy, cz = obj_pose.position_world
    support_z = (
        float(obj_pose.support_surface_z)
        if obj_pose.support_surface_z is not None
        else float(cz - 0.5 * obj_pose.height_m)
    )
    center_xy = 0.5 * (b_min[:2] + b_max[:2])

    _, _, _, _, yaw = _horizontal_forward_and_yaw(obj_pose.forward_world, obj_pose.local_forward_axis)
    parent_empty = bpy.data.objects.new(f"{obj_pose.object_id}_gltf_root", None)
    bpy.context.scene.collection.objects.link(parent_empty)
    parent_empty.location = (cx, cy, support_z)
    parent_empty.rotation_euler = (0.0, 0.0, yaw)
    parent_empty.scale = (scale_factor, scale_factor, scale_factor)

    # Reparent top-level imported hierarchy roots while preserving their full imported world transform
    # (including rotated parentless roots, nested nonuniform child hierarchies, and optional lay-flat rotation!).
    has_real_matrix = (
        Matrix is not None
        and hasattr(Matrix, "Identity")
        and hasattr(Matrix, "Translation")
        and all(orig_mw[ro] is not None for ro in top_roots)
    )
    flat_rot_mat = (
        Matrix.Rotation(-0.5 * math.pi, 4, flat_axis)
        if (has_real_matrix and flat_axis is not None and hasattr(Matrix, "Rotation"))
        else (Matrix.Identity(4) if has_real_matrix else None)
    )
    for ro in top_roots:
        if has_real_matrix:
            ro.parent = parent_empty
            ro.matrix_parent_inverse = Matrix.Identity(4)
            shift_mat = Matrix.Translation((-float(center_xy[0]), -float(center_xy[1]), -float(b_min[2])))
            ro.matrix_basis = shift_mat @ flat_rot_mat @ orig_mw[ro]
        else:
            loc = ro.location
            lx = float(loc.x) if hasattr(loc, "x") else float(loc[0])
            ly = float(loc.y) if hasattr(loc, "y") else float(loc[1])
            lz = float(loc.z) if hasattr(loc, "z") else float(loc[2])
            if flat_axis == "X":
                lx, ly, lz = lx, lz, -ly
                if hasattr(ro, "rotation_euler"):
                    ro.rotation_euler = (-0.5 * math.pi, 0.0, 0.0)
            elif flat_axis == "Y":
                lx, ly, lz = -lz, ly, lx
                if hasattr(ro, "rotation_euler"):
                    ro.rotation_euler = (0.0, -0.5 * math.pi, 0.0)
            ro.location = (lx - float(center_xy[0]), ly - float(center_xy[1]), lz - float(b_min[2]))
            if Matrix is not None and hasattr(Matrix, "Identity") and hasattr(ro, "matrix_parent_inverse"):
                ro.matrix_parent_inverse = Matrix.Identity(4)
            ro.parent = parent_empty

    # Preserve authored normals (NO unconditional poly.use_smooth=True!) and check pre-decimation base stability!
    target_cap = int(obj_pose.decimate_target_tris or HERO_DECIMATE_TRI_CAP)
    for idx, mo in enumerate(mesh_objs):
        mo.name = f"{obj_pose.object_id}_m{idx}"
        mo.pass_index = obj_pose.pass_index

    # Evaluate flat-base contact stability BEFORE collapse decimation so decimation cannot create
    # artificial < 3 bottom-vertex spikes, using triangle-area-weighted 2D COM proxy & 8 mm contact band!
    pre_ext_m: tuple[float, float, float] | None = None
    if hasattr(bpy.context, "evaluated_depsgraph_get"):
        bpy.context.view_layer.update()
        pre_verts = _evaluated_world_vertices(mesh_objs)
        if pre_verts.shape[0] > 0:
            pre_span = pre_verts.max(axis=0) - pre_verts.min(axis=0)
            pre_ext_m = (float(pre_span[0]), float(pre_span[1]), float(pre_span[2]))
            pre_com_xy = _evaluated_surface_com_xy(mesh_objs)
            pre_ok, pre_reason = _check_flat_base_support_stability(
                pre_verts,
                float(pre_verts[:, 2].min()),
                contact_band_m=0.008,
                com_xy=pre_com_xy,
            )
            if not pre_ok:
                raise ValueError(f"Support stability failed for {obj_pose.object_id!r}: {pre_reason}")

    total_asset_tris = _evaluated_loop_triangles(mesh_objs)
    if (obj_pose.requires_decimation or total_asset_tris > target_cap) and total_asset_tris > target_cap:
        # Empirical lock (#150/#151/#156):
        #   1) Attach scale-aware `WELD` modifier FIRST (preserving loop UVs!).
        #   2) Evaluate `pre_nm_edges, pre_loose_v` AFTER `WELD` and BEFORE `DECIMATE` so healed weld edges
        #      cannot mask new tears created by `COLLAPSE`!
        #   3) Clamp `DECIMATE` ratio >= 0.18 and fail closed on >8 mm drift or >4 torn edges/verts!
        for mo in mesh_objs:
            if hasattr(mo, "modifiers"):
                weld = mo.modifiers.new(name="TraceWeld", type="WELD")
                if hasattr(weld, "merge_threshold"):
                    mw_obj = getattr(mo, "matrix_world", None)
                    max_axis_scale = 1.0
                    if mw_obj is not None and hasattr(mw_obj, "to_scale"):
                        sc_vec = mw_obj.to_scale()
                        max_axis_scale = max(
                            1.0e-6,
                            max(abs(float(sc_vec[0])), abs(float(sc_vec[1])), abs(float(sc_vec[2]))),
                        )
                    weld.merge_threshold = WELD_MERGE_THRESHOLD_M / max_axis_scale
                if hasattr(weld, "mode"):
                    with contextlib.suppress(TypeError, ValueError):
                        weld.mode = "ALL"

        post_weld_nm_edges, post_weld_loose_v = 0, 0
        if hasattr(bpy.context, "evaluated_depsgraph_get"):
            bpy.context.view_layer.update()
            post_weld_nm_edges, post_weld_loose_v = _evaluated_mesh_topology_stats(mesh_objs)
            post_weld_verts = _evaluated_world_vertices(mesh_objs)
            if post_weld_verts.shape[0] > 0:
                pw_span = post_weld_verts.max(axis=0) - post_weld_verts.min(axis=0)
                pre_ext_m = (float(pw_span[0]), float(pw_span[1]), float(pw_span[2]))

        decim_ratio = max(MIN_SAFE_DECIMATE_RATIO, min(1.0, float(target_cap) / float(total_asset_tris)))
        added_decims: list[tuple[Any, Any]] = []
        for mo in mesh_objs:
            if hasattr(mo, "modifiers"):
                dec = mo.modifiers.new(name="TraceDecimate", type="DECIMATE")
                if hasattr(dec, "decimate_type"):
                    dec.decimate_type = "COLLAPSE"
                if hasattr(dec, "delimit"):
                    with contextlib.suppress(TypeError, ValueError):
                        dec.delimit = {"UV", "MATERIAL", "SHARP", "SEAM"}
                dec.ratio = decim_ratio
                added_decims.append((mo, dec))
        # Re-evaluate post-decimation triangle count in real Blender; relax delimit to {"UV"} once (still >= 0.18!)
        if hasattr(bpy.context, "evaluated_depsgraph_get") and added_decims:
            post_tris = _evaluated_loop_triangles(mesh_objs)
            if post_tris > target_cap:
                tighter = max(MIN_SAFE_DECIMATE_RATIO, decim_ratio * (float(target_cap) / float(post_tris)) * 0.95)
                for _, dec in added_decims:
                    if hasattr(dec, "delimit"):
                        with contextlib.suppress(TypeError, ValueError):
                            dec.delimit = {"UV"}
                    dec.ratio = tighter
            _verify_decimated_asset(
                mesh_objs, added_decims, pre_ext_m, post_weld_nm_edges, post_weld_loose_v, obj_pose, target_cap
            )

    bpy.context.view_layer.update()
    # Final post-decimation evaluated world-space grounding (strict 0.0 <= min_world_z - support_z <= 0.0001 m)!
    if hasattr(bpy.context, "evaluated_depsgraph_get"):
        measured_box = _ground_object_group_to_support(
            [parent_empty],
            mesh_objs,
            support_z,
            object_id=obj_pose.object_id,
            check_stability=False,
        )
        if measured_bounds_out is not None:
            measured_bounds_out[obj_pose.object_id] = measured_box
    return mesh_objs


def _blender_spawn_mug(obj_pose: ObjectPose3D) -> list[Any]:
    """Spawn a smooth-shaded glossy ceramic mug grounded flush on support_z within occupied bounds."""
    cx, cy, cz = obj_pose.position_world
    w, d, h = obj_pose.width_m, obj_pose.depth_m, obj_pose.height_m
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    cz_g = z0 + 0.5 * h
    r = 0.34 * min(w, d)
    body = _blender_spawn_cylinder(
        obj_pose.object_id,
        (cx, cy, cz_g),
        r,
        h,
        obj_pose.pass_index,
        obj_pose.color_rgb,
        roughness=0.18,
        coat_weight=0.5,
    )
    inner = _blender_spawn_cylinder(
        f"{obj_pose.object_id}_interior",
        (cx, cy, z0 + h - 0.008),
        r * 0.82,
        0.012,
        obj_pose.pass_index,
        (0.10, 0.07, 0.05),
        roughness=0.25,
    )
    if hasattr(bpy.ops.mesh, "primitive_torus_add"):
        bpy.ops.mesh.primitive_torus_add(
            major_segments=20,
            minor_segments=12,
            major_radius=r * 0.40,
            minor_radius=r * 0.12,
            location=(cx + r * 0.90, cy, cz_g),
            rotation=(math.pi * 0.5, 0.0, 0.0),
        )
        mat = _blender_make_material(
            f"mat_{obj_pose.object_id}_handle", obj_pose.color_rgb, roughness=0.18, coat_weight=0.5
        )
        handle = _blender_assign_obj(
            f"{obj_pose.object_id}_handle",
            (1.0, 1.0, 1.0),
            obj_pose.pass_index,
            mat,
            rotation_euler=(math.pi * 0.5, 0.0, 0.0),
            smooth=True,
        )
    else:
        handle = _blender_spawn_box(
            f"{obj_pose.object_id}_handle",
            (cx + r * 1.05, cy, cz_g),
            (r * 0.40, r * 0.24, h * 0.55),
            obj_pose.pass_index,
            obj_pose.color_rgb,
        )
    return [body, inner, handle]


def _blender_spawn_bottle(obj_pose: ObjectPose3D) -> list[Any]:
    """Spawn a smooth-shaded metallic steel bottle grounded flush on support_z."""
    cx, cy, cz = obj_pose.position_world
    r = 0.48 * min(obj_pose.width_m, obj_pose.depth_m)
    h = obj_pose.height_m
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    body = _blender_spawn_cylinder(
        obj_pose.object_id,
        (cx, cy, z0 + 0.34 * h),
        r,
        0.68 * h,
        obj_pose.pass_index,
        obj_pose.color_rgb,
        roughness=0.26,
        metallic=0.75,
    )
    shoulder = _blender_spawn_cone(
        f"{obj_pose.object_id}_shoulder",
        (cx, cy, z0 + 0.76 * h),
        r,
        r * 0.46,
        0.16 * h,
        obj_pose.pass_index,
        obj_pose.color_rgb,
        roughness=0.26,
        metallic=0.75,
    )
    cap = _blender_spawn_cylinder(
        f"{obj_pose.object_id}_cap",
        (cx, cy, z0 + 0.92 * h),
        r * 0.48,
        0.16 * h,
        obj_pose.pass_index,
        (0.14, 0.14, 0.16),
        roughness=0.45,
    )
    return [body, shoulder, cap]


def _blender_spawn_stapler(obj_pose: ObjectPose3D) -> list[Any]:
    """Spawn a desk stapler grounded flush at support_z (zero 0.02h float!)."""
    cx, cy, cz = obj_pose.position_world
    w, d, h = obj_pose.width_m, obj_pose.depth_m, obj_pose.height_m
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    base = _blender_spawn_box(
        obj_pose.object_id,
        (cx, cy, z0 + 0.16 * h),
        (w, d * 0.92, h * 0.32),
        obj_pose.pass_index,
        (0.20, 0.21, 0.23),
        roughness=0.40,
        metallic=0.55,
    )
    arm = _blender_spawn_box(
        f"{obj_pose.object_id}_arm",
        (cx - 0.03 * w, cy, z0 + 0.60 * h),
        (w * 0.88, d * 0.84, h * 0.38),
        obj_pose.pass_index,
        obj_pose.color_rgb,
        roughness=0.25,
        coat_weight=0.35,
    )
    arm.rotation_euler = (0.0, 0.08, 0.0)
    return [base, arm]


# Compact 16:9 monitor active display dimensions inside the 0.36 x 0.08 x 0.38 m occluder envelope (#224)
MONITOR_16_9_ACTIVE_WIDTH_M = 0.3384
MONITOR_16_9_ACTIVE_HEIGHT_M = 0.1904


def _monitor_soundbar_depth_m(depth_m: float) -> float:
    """Shared depth of the integrated under-monitor acoustic soundbar wings (used by spawner & coverage screen)."""
    return min(0.052, 0.65 * float(depth_m))


def _blender_spawn_monitor(
    obj_pose: ObjectPose3D,
    *,
    surface_textures: dict[str, dict[str, Any]] | None = None,
    allow_procedural_fallback: bool = True,
    texture_cache_dir: Path | None = None,
    partition: str = "train",
) -> list[Any]:
    """Spawn a compact 16:9 anti-glare LCD monitor on a honey-oak riser with integrated soundbar & striated notebooks."""
    cx, cy, cz = obj_pose.position_world
    w, d, h = obj_pose.width_m, obj_pose.depth_m, obj_pose.height_m
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    fx, fy, rx, ry, yaw = _horizontal_forward_and_yaw(obj_pose.forward_world)

    bezel_rgb = (0.016, 0.018, 0.020)
    screen_rgb = (0.005, 0.007, 0.010)
    rear_rgb = (0.016, 0.017, 0.020)
    chin_rgb = (0.022, 0.024, 0.027)
    neck_rgb = (0.025, 0.028, 0.032)
    dock_rgb = (0.014, 0.016, 0.019)
    # Contrasting warm natural honey-oak riser (distinct from darker mid-walnut desk slab!)
    riser_rgb = (0.265, 0.178, 0.102)
    nb_bot_rgb = (0.018, 0.044, 0.029)
    nb_top_rgb = (0.011, 0.025, 0.060)
    paper_rgb = (0.505, 0.448, 0.352)
    # Subtle dark standby amber (avoids bright green active-power LED contradicting a sleeping blank display!)
    led_rgb = (0.055, 0.042, 0.022)

    can_load_img = (
        bpy is not None and hasattr(getattr(bpy, "data", None), "images") and hasattr(bpy.data.images, "load")
    )
    tex_dir = texture_cache_dir
    if tex_dir is None and can_load_img:
        tex_dir = _shared_prop_texture_cache_dir()
    has_tex_dir = tex_dir is not None

    riser_tex = (surface_textures or {}).get("riser_wood") or (surface_textures or {}).get("desk_wood")
    wood_rep = _texture_repeat_pair(riser_tex, (1.80, 1.80))
    riser_mat = (
        _blender_make_dark_walnut_pbr_material(
            f"mat_{obj_pose.object_id}_riser",
            surface_textures,
            riser_rgb,
            value_scale=0.58,
            sat_scale=1.06,
            min_roughness=0.46,
            max_roughness=0.62,
            repeat_size_m=wood_rep[0],
            bump_strength=0.35,
            target_linear_median=riser_rgb,
            specular_ior_level=0.48,
            coat_weight=0.12,
            coat_roughness=0.32,
            allow_procedural_fallback=allow_procedural_fallback,
            texture_role="riser_wood",
        )
        if bpy is not None
        else None
    )
    bezel_mat = (
        _blender_make_material(
            f"mat_{obj_pose.object_id}_bezel",
            bezel_rgb,
            roughness=0.48,
            metallic=0.0,
            specular_ior_level=0.45,
            coat_weight=0.0,
        )
        if bpy is not None
        else None
    )
    lcd_png: Path | None = None
    if bpy is not None and has_tex_dir:
        assert tex_dir is not None
        lcd_seed = int(hashlib.sha256(f"{partition}:lcd_reflection".encode()).hexdigest()[:8], 16)
        lcd_png = generate_lcd_screen_reflection_png(
            tex_dir / f"lcd_reflection_{partition}_{TEX_GEN_VERSION}_512.png", seed=lcd_seed
        )
    screen_mat = (
        _blender_make_lcd_screen_material(f"mat_{obj_pose.object_id}_lcd", screen_rgb, reflection_png=lcd_png)
        if bpy is not None and hasattr(getattr(bpy, "data", None), "materials")
        else (
            _blender_make_material(
                f"mat_{obj_pose.object_id}_lcd",
                screen_rgb,
                roughness=0.25,
                metallic=0.0,
                specular_ior_level=0.35,
                coat_weight=0.26,
                coat_roughness=0.18,
            )
            if bpy is not None
            else None
        )
    )
    rear_mat = (
        _blender_make_material(
            f"mat_{obj_pose.object_id}_rear",
            rear_rgb,
            roughness=0.62,
            metallic=0.0,
            specular_ior_level=0.40,
            coat_weight=0.0,
        )
        if bpy is not None
        else None
    )
    neck_mat = (
        _blender_make_material(
            f"mat_{obj_pose.object_id}_neck",
            neck_rgb,
            roughness=0.58,
            metallic=0.0,
            specular_ior_level=0.40,
            coat_weight=0.0,
        )
        if bpy is not None
        else None
    )
    if bpy is not None and has_tex_dir:
        assert tex_dir is not None
        soundbar_png = generate_soundbar_grille_texture_png(tex_dir / f"soundbar_grille_{TEX_GEN_VERSION}_512.png")
        grille_mat = _blender_make_textured_image_material(
            f"mat_{obj_pose.object_id}_soundbar_grille",
            soundbar_png,
            dock_rgb,
            roughness=0.52,
            specular_ior_level=0.44,
            coat_weight=0.06,
            coat_roughness=0.34,
            bump_strength=0.24,
            bump_distance=0.0005,
        )
        part_seed = int(hashlib.sha256(f"{partition}:riser_pages".encode()).hexdigest()[:8], 16)
        pages_png = generate_page_block_texture_png(
            tex_dir / f"riser_pages_{partition}_{TEX_GEN_VERSION}_512.png",
            base_rgb_linear=paper_rgb,
            seed=part_seed,
        )
        paper_mat = _blender_make_textured_image_material(
            f"mat_{obj_pose.object_id}_paper",
            pages_png,
            paper_rgb,
            roughness=0.88,
            specular_ior_level=0.28,
            coat_weight=0.0,
            bump_strength=0.20,
            bump_distance=0.0003,
        )
    else:
        grille_mat = (
            _blender_make_woven_cloth_material(
                f"mat_{obj_pose.object_id}_soundbar_grille", dock_rgb, fabric_kind="linen", roughness=0.72
            )
            if bpy is not None
            else None
        )
        paper_mat = (
            _blender_make_material(
                f"mat_{obj_pose.object_id}_paper",
                paper_rgb,
                roughness=0.88,
                metallic=0.0,
                specular_ior_level=0.28,
            )
            if bpy is not None
            else None
        )

    def _pt(x_loc: float, y_loc: float, z_abs: float) -> tuple[float, float, float]:
        return (cx + rx * x_loc + fx * y_loc, cy + ry * x_loc + fy * y_loc, z_abs)

    riser_h = 0.24 * h
    cubby_t = min(0.012, 0.16 * min(w, d))
    z_riser_top = z0 + riser_h
    cubby_inner_h = max(0.02, riser_h - cubby_t)
    cubby_inner_w = max(0.04, w - 2.0 * cubby_t)
    cubby_front_d = max(0.02, d - cubby_t)
    cubby_front_yc = 0.5 * (-0.5 * d + cubby_t + 0.5 * d)

    # 1-4. Walnut riser cubby with board-local `TraceGrain` UVs (100% solid Layer-O base seal!)
    riser_back = _blender_spawn_box(
        f"{obj_pose.object_id}_riser_back",
        _pt(0.0, -0.5 * d + 0.5 * cubby_t, z0 + 0.5 * riser_h),
        (w, cubby_t, riser_h),
        obj_pose.pass_index,
        riser_rgb,
        rotation_z=yaw,
        roughness=0.58,
        material=riser_mat,
        coat_weight=0.0,
    )
    riser_top = _blender_spawn_box(
        f"{obj_pose.object_id}_riser_top",
        _pt(0.0, cubby_front_yc, z_riser_top - 0.5 * cubby_t),
        (w, cubby_front_d, cubby_t),
        obj_pose.pass_index,
        riser_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=riser_mat,
        coat_weight=0.0,
    )
    riser_left = _blender_spawn_box(
        f"{obj_pose.object_id}_riser_left",
        _pt(-0.5 * w + 0.5 * cubby_t, cubby_front_yc, z0 + 0.5 * cubby_inner_h),
        (cubby_t, cubby_front_d, cubby_inner_h),
        obj_pose.pass_index,
        riser_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=riser_mat,
        coat_weight=0.0,
    )
    riser_right = _blender_spawn_box(
        f"{obj_pose.object_id}_riser_right",
        _pt(0.5 * w - 0.5 * cubby_t, cubby_front_yc, z0 + 0.5 * cubby_inner_h),
        (cubby_t, cubby_front_d, cubby_inner_h),
        obj_pose.pass_index,
        riser_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=riser_mat,
        coat_weight=0.0,
    )
    _blender_apply_metric_uv_layer(
        riser_back, grain_axis=(1.0, 0.0, 0.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_rb"
    )
    _blender_apply_metric_uv_layer(
        riser_top, grain_axis=(1.0, 0.0, 0.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_rt"
    )
    _blender_apply_metric_uv_layer(
        riser_left, grain_axis=(0.0, 0.0, 1.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_rl"
    )
    _blender_apply_metric_uv_layer(
        riser_right, grain_axis=(0.0, 0.0, 1.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_rr"
    )
    for rp in (riser_top, riser_left, riser_right):
        _blender_apply_box_bevel(rp, width=0.002, segments=2)

    # 5-10. 2 stacked reference notebooks inside the cubby, each with dark cloth covers + recessed cream paper page edges!
    nb_h_bot = 0.42 * cubby_inner_h
    nb_h_top = 0.33 * cubby_inner_h
    cov_t = min(0.0032, 0.14 * nb_h_bot)
    nb_parts: list[Any] = []
    for nb_idx, (nb_tag, nb_z0, nb_h, nb_d, nb_rgb) in enumerate(
        (
            ("nb_bot", z0, nb_h_bot, max(0.016, cubby_front_d - 0.004), nb_bot_rgb),
            ("nb_top", z0 + nb_h_bot, nb_h_top, max(0.014, cubby_front_d - 0.008), nb_top_rgb),
        )
    ):
        if bpy is not None and has_tex_dir:
            assert tex_dir is not None
            nb_seed = int(hashlib.sha256(f"{partition}:riser_{nb_tag}".encode()).hexdigest()[:8], 16)
            nb_cov_png = generate_notebook_cover_texture_png(
                tex_dir / f"riser_cover_{partition}_{nb_tag}_{TEX_GEN_VERSION}_512.png",
                base_rgb_linear=nb_rgb,
                seed=nb_seed,
            )
            nb_mat = _blender_make_textured_image_material(
                f"mat_{obj_pose.object_id}_{nb_tag}",
                nb_cov_png,
                nb_rgb,
                roughness=0.84,
                specular_ior_level=0.30,
                coat_weight=0.0,
                sheen_weight=0.18,
                bump_strength=0.22,
                bump_distance=0.0004,
            )
        else:
            nb_mat = (
                _blender_make_woven_cloth_material(
                    f"mat_{obj_pose.object_id}_{nb_tag}", nb_rgb, fabric_kind="linen", roughness=0.82
                )
                if bpy is not None
                else None
            )
        pg_h = max(0.004, nb_h - 2.0 * cov_t)
        pg_d = max(0.010, nb_d - 0.003)
        nb_w = cubby_inner_w * (0.86 if nb_idx == 0 else 0.73)
        nb_x = cubby_inner_w * (-0.025 if nb_idx == 0 else 0.02)
        pg_w = nb_w - 0.004
        y_cov = -0.5 * d + cubby_t + 0.5 * nb_d
        y_pg = -0.5 * d + cubby_t + 0.5 * pg_d
        c_bot = _blender_spawn_box(
            f"{obj_pose.object_id}_cubby_{nb_tag}_bot",
            _pt(nb_x, y_cov, nb_z0 + 0.5 * cov_t),
            (nb_w, nb_d, cov_t),
            obj_pose.pass_index,
            nb_rgb,
            rotation_z=yaw,
            roughness=0.82,
            material=nb_mat,
        )
        pages = _blender_spawn_box(
            f"{obj_pose.object_id}_cubby_{nb_tag}_pages",
            _pt(nb_x, y_pg, nb_z0 + cov_t + 0.5 * pg_h),
            (pg_w, pg_d, pg_h),
            obj_pose.pass_index,
            paper_rgb,
            rotation_z=yaw,
            roughness=0.86,
            material=paper_mat,
        )
        c_top = _blender_spawn_box(
            f"{obj_pose.object_id}_cubby_{nb_tag}_top",
            _pt(nb_x, y_cov, nb_z0 + nb_h - 0.5 * cov_t),
            (nb_w, nb_d, cov_t),
            obj_pose.pass_index,
            nb_rgb,
            rotation_z=yaw,
            roughness=0.82,
            material=nb_mat,
        )
        _blender_apply_planar_box_uvs(c_bot, plane="xy")
        _blender_apply_box_page_uvs(pages, orientation="horizontal")
        _blender_apply_planar_box_uvs(c_top, plane="xy")
        if nb_idx == 1:
            _blender_apply_box_bevel(c_top, width=0.001, segments=1)
        nb_parts.extend([c_bot, pages, c_top])

    # 11-13. Integrated horizontal matte-black acoustic desktop soundbar + unified dark center stand pod (100% solid seal!)
    neck_h = min(0.0684, 0.18 * h)
    z_panel_bot = z_riser_top + neck_h
    neck_w = min(0.068, 0.22 * w)
    neck_d = 0.68 * d
    neck_yc = -0.5 * d + 0.5 * neck_d
    dock_w = max(0.01, 0.5 * (w - neck_w))
    dock_d = _monitor_soundbar_depth_m(d)
    stand_neck = _blender_spawn_box(
        f"{obj_pose.object_id}_stand_neck",
        _pt(0.0, neck_yc, z_riser_top + 0.5 * neck_h),
        (neck_w, neck_d, neck_h),
        obj_pose.pass_index,
        neck_rgb,
        rotation_z=yaw,
        roughness=0.58,
        metallic=0.0,
        material=neck_mat,
    )
    _blender_apply_box_bevel(stand_neck, width=0.0015, segments=2)
    dock_left = _blender_spawn_box(
        f"{obj_pose.object_id}_dock_left",
        _pt(-0.5 * neck_w - 0.5 * dock_w, -0.5 * d + 0.5 * dock_d, z_riser_top + 0.5 * neck_h),
        (dock_w, dock_d, neck_h),
        obj_pose.pass_index,
        dock_rgb,
        rotation_z=yaw,
        roughness=0.52,
        material=grille_mat,
    )
    dock_right = _blender_spawn_box(
        f"{obj_pose.object_id}_dock_right",
        _pt(0.5 * neck_w + 0.5 * dock_w, -0.5 * d + 0.5 * dock_d, z_riser_top + 0.5 * neck_h),
        (dock_w, dock_d, neck_h),
        obj_pose.pass_index,
        dock_rgb,
        rotation_z=yaw,
        roughness=0.52,
        material=grille_mat,
    )
    for wing in (dock_left, dock_right):
        _blender_apply_soundbar_box_uvs(wing)

    # 14-20. Slim matte bezel + compact 16:9 coated anti-glare LCD (0.3384 x 0.1904 m) + chin + dark matte rear vents/cable!
    bezel_h = max(0.08, h - riser_h - neck_h)
    bezel_d = min(0.024, d * 0.45)
    bezel = _blender_spawn_box(
        obj_pose.object_id,
        _pt(0.0, 0.0, z_panel_bot + 0.5 * bezel_h),
        (w, bezel_d, bezel_h),
        obj_pose.pass_index,
        bezel_rgb,
        rotation_z=yaw,
        roughness=0.48,
        metallic=0.0,
        material=bezel_mat,
    )
    _blender_apply_box_bevel(bezel, width=0.002, segments=2)

    screen_d = 0.004
    chin_h = min(0.018, max(0.012, bezel_h * 0.082))
    screen_w = min(MONITOR_16_9_ACTIVE_WIDTH_M, w * 0.94)
    avail_h = max(0.04, bezel_h - chin_h - 0.012)
    screen_h = min(MONITOR_16_9_ACTIVE_HEIGHT_M, avail_h)
    screen_z0 = z_panel_bot + chin_h + 0.5 * max(0.004, bezel_h - chin_h - screen_h)
    screen = _blender_spawn_box(
        f"{obj_pose.object_id}_screen",
        _pt(0.0, 0.5 * bezel_d + 0.5 * screen_d, screen_z0 + 0.5 * screen_h),
        (screen_w, screen_d, screen_h),
        obj_pose.pass_index,
        screen_rgb,
        rotation_z=yaw,
        roughness=0.25,
        metallic=0.0,
        material=screen_mat,
    )
    _blender_apply_planar_box_uvs(screen, plane="xz")
    chin_z0 = z_panel_bot + 0.002
    chin = _blender_spawn_box(
        f"{obj_pose.object_id}_chin",
        _pt(0.0, 0.5 * bezel_d + 0.5 * screen_d, chin_z0 + 0.5 * chin_h),
        (w * 0.98, screen_d, chin_h),
        obj_pose.pass_index,
        chin_rgb,
        rotation_z=yaw,
        roughness=0.50,
        metallic=0.0,
        material=bezel_mat,
    )
    led_d = 0.002
    chin_badge = _blender_spawn_box(
        f"{obj_pose.object_id}_chin_badge",
        _pt(0.0, 0.5 * bezel_d + screen_d + 0.5 * led_d, chin_z0 + 0.5 * chin_h),
        (min(0.016, 0.044 * w), led_d, min(0.0026, 0.19 * chin_h)),
        obj_pose.pass_index,
        (0.095, 0.100, 0.108),
        rotation_z=yaw,
        roughness=0.45,
        metallic=0.0,
    )
    status_led = _blender_spawn_box(
        f"{obj_pose.object_id}_status_led",
        _pt(0.41 * w, 0.5 * bezel_d + screen_d + 0.5 * led_d, chin_z0 + 0.5 * chin_h),
        (0.005, led_d, 0.003),
        obj_pose.pass_index,
        led_rgb,
        rotation_z=yaw,
        roughness=0.48,
        coat_weight=0.0,
    )
    # Dark matte rear housing boss + cooling vent strip + power cable stub (strictly inside d envelope, 0 mirror coat!)
    rear_boss_d = min(0.012, max(0.004, 0.5 * d - 0.5 * bezel_d - 0.002))
    rear_boss = _blender_spawn_box(
        f"{obj_pose.object_id}_rear_boss",
        _pt(0.0, -0.5 * bezel_d - 0.5 * rear_boss_d, z_panel_bot + 0.48 * bezel_h),
        (w * 0.62, rear_boss_d, bezel_h * 0.58),
        obj_pose.pass_index,
        rear_rgb,
        rotation_z=yaw,
        roughness=0.64,
        material=rear_mat,
    )
    rear_cable = _blender_spawn_box(
        f"{obj_pose.object_id}_rear_cable",
        _pt(0.06 * w, -0.5 * bezel_d - 0.5 * rear_boss_d, z_panel_bot + 0.095 * bezel_h),
        (0.008, rear_boss_d, 0.18 * bezel_h),
        obj_pose.pass_index,
        (0.020, 0.021, 0.023),
        rotation_z=yaw,
        roughness=0.58,
        material=rear_mat,
    )
    # p4c (#345): 2 subtle curved dark matte power + HDMI cables dropping behind monitor neck into rear desk foot
    # (real low-poly Blender NURBS/POLY tubes < 64 tris total, strictly inside obj_pose AABB -> 0 BVH overlap &
    # 0 extra _blender_spawn_box calls so box-count invariant == 20 stays intact!).
    cable_parts: list[Any] = []
    if (
        bpy is not None
        and hasattr(getattr(bpy, "data", None), "curves")
        and hasattr(getattr(bpy, "data", None), "objects")
    ):
        cable_mat = _blender_make_material(
            f"mat_{obj_pose.object_id}_cable",
            (0.016, 0.017, 0.019),
            roughness=0.52,
            metallic=0.0,
            specular_ior_level=0.45,
        )
        y_rear_in = -0.5 * bezel_d - 0.45 * rear_boss_d
        y_rear_out = -0.5 * d + 0.005
        for c_tag, x_top, x_mid, x_bot, rad in (
            ("power", 0.09 * w, 0.17 * w, 0.24 * w, 0.0032),
            ("hdmi", -0.07 * w, -0.14 * w, -0.21 * w, 0.0027),
        ):
            cdata = bpy.data.curves.new(name=f"{obj_pose.object_id}_cable_{c_tag}", type="CURVE")
            cdata.dimensions = "3D"
            cdata.bevel_depth = rad
            cdata.bevel_resolution = 1
            cdata.resolution_u = 2
            spline = cdata.splines.new("POLY")
            ctrl_pts = (
                _pt(x_top, y_rear_in, z_panel_bot + 0.20 * bezel_h),
                _pt(x_top + 0.02 * (x_mid - x_top), y_rear_out, z_panel_bot + 0.05 * bezel_h),
                _pt(x_mid, y_rear_out, z0 + 0.55 * (z_panel_bot - z0)),
                _pt(0.5 * (x_mid + x_bot), y_rear_out, z0 + 0.16 * (z_panel_bot - z0)),
                _pt(x_bot, y_rear_out, z0 + rad),
            )
            spline.points.add(len(ctrl_pts) - 1)
            for pi, (px, py, pz) in enumerate(ctrl_pts):
                spline.points[pi].co = (float(px), float(py), float(pz), 1.0)
            cobj = bpy.data.objects.new(f"{obj_pose.object_id}_cable_{c_tag}", cdata)
            cobj.pass_index = obj_pose.pass_index
            if cable_mat is not None and hasattr(cdata, "materials"):
                cdata.materials.append(cable_mat)
            bpy.context.scene.collection.objects.link(cobj)
            cable_parts.append(cobj)
    return [
        bezel,
        screen,
        chin,
        chin_badge,
        status_led,
        rear_boss,
        rear_cable,
        stand_neck,
        dock_left,
        dock_right,
        riser_back,
        riser_top,
        riser_left,
        riser_right,
        *nb_parts,
        *cable_parts,
    ]


def _blender_spawn_lamp(obj_pose: ObjectPose3D) -> list[Any]:
    """Spawn a desk lamp."""
    cx, cy, cz = obj_pose.position_world
    r = 0.46 * min(obj_pose.width_m, obj_pose.depth_m)
    h = obj_pose.height_m
    z0 = cz - 0.5 * h
    base = _blender_spawn_cylinder(
        obj_pose.object_id, (cx, cy, z0 + 0.018), r, 0.036, obj_pose.pass_index, (0.18, 0.20, 0.23), metallic=0.60
    )
    stem = _blender_spawn_cylinder(
        f"{obj_pose.object_id}_stem",
        (cx, cy, z0 + 0.46 * h),
        0.012,
        0.78 * h,
        obj_pose.pass_index,
        (0.28, 0.30, 0.33),
        metallic=0.70,
    )
    shade = _blender_spawn_cone(
        f"{obj_pose.object_id}_shade",
        (cx, cy, z0 + 0.85 * h),
        r * 1.05,
        r * 0.36,
        0.26 * h,
        obj_pose.pass_index,
        (0.84, 0.80, 0.72),
        roughness=0.42,
    )
    return [base, stem, shade]


def _blender_spawn_plant(obj_pose: ObjectPose3D) -> list[Any]:
    """Spawn a potted plant."""
    cx, cy, cz = obj_pose.position_world
    r = 0.44 * min(obj_pose.width_m, obj_pose.depth_m)
    h = obj_pose.height_m
    z0 = cz - 0.5 * h
    pot = _blender_spawn_cone(
        obj_pose.object_id,
        (cx, cy, z0 + 0.26 * h),
        r * 0.72,
        r,
        0.52 * h,
        obj_pose.pass_index,
        (0.66, 0.36, 0.24),
        roughness=0.65,
    )
    foliage_a = _blender_spawn_sphere(
        f"{obj_pose.object_id}_leaf_a",
        (cx, cy, z0 + 0.72 * h),
        r * 0.95,
        obj_pose.pass_index,
        (0.18, 0.48, 0.22),
        scale=(1.0, 1.0, 0.85),
        roughness=0.58,
    )
    foliage_b = _blender_spawn_sphere(
        f"{obj_pose.object_id}_leaf_b",
        (cx + 0.35 * r, cy - 0.25 * r, z0 + 0.80 * h),
        r * 0.65,
        obj_pose.pass_index,
        (0.22, 0.56, 0.26),
        roughness=0.55,
    )
    return [pot, foliage_a, foliage_b]


def _blender_spawn_wooden_crate_assembly(
    obj_pose: ObjectPose3D,
    wall_names: tuple[str, ...],
    wall_boxes: tuple[AABB3D, ...],
    *,
    surface_textures: dict[str, dict[str, Any]] | None = None,
    allow_procedural_fallback: bool = True,
    panel_value: float = 0.44,
    trim_value: float = 0.28,
) -> list[Any]:
    """Spawn beveled 2K PBR natural birch/ash crate walls + honey-oak recessed framing rails (`TraceGrain` UVs)."""
    outer_box = obj_pose.aabb()
    panel_rgb = CRATE_PBR_PANEL_RGB
    trim_rgb = CRATE_PBR_TRIM_RGB
    wood_rep = _texture_repeat_pair((surface_textures or {}).get("desk_wood"), (1.80, 1.80))
    panel_mat = (
        _blender_make_dark_walnut_pbr_material(
            f"mat_{obj_pose.object_id}_panel",
            surface_textures,
            panel_rgb,
            value_scale=panel_value,
            sat_scale=1.10,
            min_roughness=0.47,
            max_roughness=0.63,
            repeat_size_m=wood_rep[0],
            bump_strength=0.35,
            target_linear_median=panel_rgb,
            specular_ior_level=0.50,
            coat_weight=0.12,
            coat_roughness=0.32,
            allow_procedural_fallback=allow_procedural_fallback,
        )
        if bpy is not None
        else None
    )
    trim_mat = (
        _blender_make_dark_walnut_pbr_material(
            f"mat_{obj_pose.object_id}_trim",
            surface_textures,
            trim_rgb,
            value_scale=trim_value,
            sat_scale=1.08,
            min_roughness=0.47,
            max_roughness=0.63,
            repeat_size_m=wood_rep[0],
            bump_strength=0.35,
            target_linear_median=trim_rgb,
            specular_ior_level=0.50,
            coat_weight=0.12,
            coat_roughness=0.32,
            allow_procedural_fallback=allow_procedural_fallback,
        )
        if bpy is not None
        else None
    )

    relief = 0.004
    parts: list[Any] = []
    for wname, wbox in zip(wall_names, wall_boxes, strict=True):
        # Inset exterior front/left/right faces by 4 mm across ALL walls (incl. floor/lid/back edges) so flush
        # crate framing stiles & rails butt-joint cleanly with ZERO coplanar Z-fighting, ZERO outer-AABB protrusion,
        # real 4 mm 3D recessed-panel shadow relief, and 16 mm light-tight wall thickness!
        adj_box = wbox
        if wname == "front" and (wbox.y_max - wbox.y_min) > relief + 0.008:
            adj_box = AABB3D(
                wbox.x_min + relief, wbox.y_min + relief, wbox.z_min, wbox.x_max - relief, wbox.y_max, wbox.z_max
            )
        elif wname == "left" and (wbox.x_max - wbox.x_min) > relief + 0.008:
            adj_box = AABB3D(wbox.x_min + relief, wbox.y_min, wbox.z_min, wbox.x_max, wbox.y_max, wbox.z_max)
        elif wname == "right" and (wbox.x_max - wbox.x_min) > relief + 0.008:
            adj_box = AABB3D(wbox.x_min, wbox.y_min, wbox.z_min, wbox.x_max - relief, wbox.y_max, wbox.z_max)
        elif wname in ("floor", "lid") and (wbox.x_max - wbox.x_min) > 2.0 * relief + 0.04:
            adj_box = AABB3D(
                wbox.x_min + relief, wbox.y_min + relief, wbox.z_min, wbox.x_max - relief, wbox.y_max, wbox.z_max
            )
        elif wname == "back" and (wbox.x_max - wbox.x_min) > 2.0 * relief + 0.04:
            adj_box = AABB3D(wbox.x_min + relief, wbox.y_min, wbox.z_min, wbox.x_max - relief, wbox.y_max, wbox.z_max)
        part = _blender_spawn_box(
            f"{obj_pose.object_id}_{wname}",
            adj_box.center,
            adj_box.extents,
            obj_pose.pass_index,
            panel_rgb,
            roughness=0.55,
            material=panel_mat,
        )
        w_axis = (0.0, 1.0, 0.0) if wname in ("left", "right") else (1.0, 0.0, 0.0)
        _blender_apply_metric_uv_layer(
            part,
            grain_axis=w_axis,
            repeat_size_m=wood_rep,
            seed_key=f"{obj_pose.object_id}_{wname}",
        )
        _blender_apply_box_bevel(part, width=0.003, segments=2)
        parts.append(part)

    for tname, tbox in _crate_flush_framing_boxes(outer_box, relief_m=relief):
        tpart = _blender_spawn_box(
            f"{obj_pose.object_id}_{tname}",
            tbox.center,
            tbox.extents,
            obj_pose.pass_index,
            trim_rgb,
            roughness=0.55,
            material=trim_mat,
        )
        # Align grain lengthwise along every crate stile (Z), front rail (X), and side rail (Y)!
        if tname.endswith(("_l", "_r", "_f", "_b")):
            t_axis = (0.0, 0.0, 1.0)
        elif tname.startswith("trim_front_"):
            t_axis = (1.0, 0.0, 0.0)
        else:
            t_axis = (0.0, 1.0, 0.0)
        _blender_apply_metric_uv_layer(
            tpart,
            grain_axis=t_axis,
            repeat_size_m=wood_rep,
            seed_key=f"{obj_pose.object_id}_{tname}",
        )
        _blender_apply_box_bevel(tpart, width=0.0015, segments=2)
        parts.append(tpart)
    return parts


def _blender_spawn_opaque_enclosure(
    obj_pose: ObjectPose3D,
    *,
    surface_textures: dict[str, dict[str, Any]] | None = None,
    allow_procedural_fallback: bool = True,
) -> list[Any]:
    """Spawn a sealed 6-walled 2K PBR dark-walnut wooden storage crate with flush corner framing & 3 mm bevel."""
    wall_boxes = sealed_enclosure_wall_boxes(obj_pose.aabb(), wall_thickness=ENCLOSURE_WALL_THICKNESS_M)
    wall_names = ("floor", "lid", "front", "back", "left", "right")
    return _blender_spawn_wooden_crate_assembly(
        obj_pose,
        wall_names,
        wall_boxes,
        surface_textures=surface_textures,
        allow_procedural_fallback=allow_procedural_fallback,
        panel_value=0.42,
        trim_value=0.28,
    )


def _blender_spawn_open_enclosure(
    obj_pose: ObjectPose3D,
    *,
    open_face: Literal["top", "back"],
    surface_textures: dict[str, dict[str, Any]] | None = None,
    allow_procedural_fallback: bool = True,
) -> list[Any]:
    """Spawn a 5-sided 2K PBR wooden crate (`open_top`) or walnut cubby (`open_back`) with beveled framing trim."""
    wall_boxes = open_enclosure_wall_boxes(
        obj_pose.aabb(), open_face=open_face, wall_thickness=ENCLOSURE_WALL_THICKNESS_M
    )
    wall_names = (
        ("floor", "front", "back", "left", "right")
        if open_face == "top"
        else ("floor", "lid", "front", "left", "right")
    )
    return _blender_spawn_wooden_crate_assembly(
        obj_pose,
        wall_names,
        wall_boxes,
        surface_textures=surface_textures,
        allow_procedural_fallback=allow_procedural_fallback,
        panel_value=0.46 if open_face == "top" else 0.38,
        trim_value=0.30 if open_face == "top" else 0.24,
    )


def _blender_spawn_desk(
    obj_pose: ObjectPose3D,
    *,
    surface_textures: dict[str, dict[str, Any]] | None = None,
    allow_procedural_fallback: bool = True,
) -> list[Any]:
    """Spawn beveled 35 mm PBR wood slab (`TraceGrain` along X) + matte powder-coat dielectric frame (#224)."""
    desk_linear_rgb = (0.172, 0.096, 0.052)
    frame_rgb = (0.042, 0.046, 0.052)
    rubber_rgb = (0.010, 0.011, 0.012)
    collar_rgb = (0.008, 0.008, 0.009)
    desk_tex = (surface_textures or {}).get("desk_wood")
    wood_rep = _texture_repeat_pair(desk_tex, (1.80, 1.80))
    desk_mat = (
        _blender_make_pbr_surface_material(
            f"mat_wood_{obj_pose.object_id}",
            desk_tex,
            desk_linear_rgb,
            fallback_roughness=0.58,
            min_roughness=0.46,
            max_roughness=0.72,
            repeat_size_m=wood_rep[0],
            is_wood=True,
            bump_strength=0.36,
            horizontal_front_grain=True,
            target_linear_median=desk_linear_rgb,
            specular_ior_level=0.48,
            coat_weight=0.12,
            coat_roughness=0.28,
            allow_procedural_fallback=allow_procedural_fallback,
        )
        if bpy is not None
        else None
    )
    # Satin brushed dark architectural steel legs & apron (roughness breakup ±0.09) + ultra-matte rubber foot glides!
    frame_mat = (
        _blender_make_powder_coat_material(
            f"mat_frame_{obj_pose.object_id}",
            frame_rgb,
            roughness=0.38,
            specular_ior_level=0.55,
            bump_strength=0.08,
            metallic=0.62,
        )
        if bpy is not None and hasattr(getattr(bpy, "data", None), "materials")
        else (
            _blender_make_material(
                f"mat_frame_{obj_pose.object_id}",
                frame_rgb,
                roughness=0.50,
                metallic=0.0,
                specular_ior_level=0.44,
            )
            if bpy is not None
            else None
        )
    )
    rubber_mat = (
        _blender_make_material(
            f"mat_glide_{obj_pose.object_id}",
            rubber_rgb,
            roughness=0.90,
            metallic=0.0,
            specular_ior_level=0.18,
        )
        if bpy is not None
        else None
    )
    collar_mat = (
        _blender_make_material(
            f"mat_glide_collar_{obj_pose.object_id}",
            collar_rgb,
            roughness=0.92,
            metallic=0.0,
            specular_ior_level=0.12,
        )
        if bpy is not None
        else None
    )
    parts: list[Any] = []
    for pname, pbox in desk_part_boxes(obj_pose):
        is_slab = pname == "slab"
        is_leg = pname.startswith("leg_") and pbox.extents[2] > 0.06
        if is_leg:
            pad_h = 0.008
            col_h = 0.008
            pad_box = AABB3D(
                pbox.x_min - 0.004,
                pbox.y_min - 0.004,
                pbox.z_min,
                pbox.x_max + 0.004,
                pbox.y_max + 0.004,
                pbox.z_min + pad_h,
            )
            col_inset = min(0.003, 0.12 * min(pbox.extents[0], pbox.extents[1]))
            col_box = AABB3D(
                pbox.x_min + col_inset,
                pbox.y_min + col_inset,
                pbox.z_min + pad_h,
                pbox.x_max - col_inset,
                pbox.y_max - col_inset,
                pbox.z_min + pad_h + col_h,
            )
            shaft_box = AABB3D(pbox.x_min, pbox.y_min, pbox.z_min + pad_h + col_h, pbox.x_max, pbox.y_max, pbox.z_max)
            pad_part = _blender_spawn_box(
                f"{obj_pose.object_id}_{pname}_glide",
                pad_box.center,
                pad_box.extents,
                obj_pose.pass_index,
                rubber_rgb,
                roughness=0.90,
                material=rubber_mat,
            )
            col_part = _blender_spawn_box(
                f"{obj_pose.object_id}_{pname}_collar",
                col_box.center,
                col_box.extents,
                obj_pose.pass_index,
                collar_rgb,
                roughness=0.92,
                material=collar_mat,
            )
            shaft_part = _blender_spawn_box(
                f"{obj_pose.object_id}_{pname}",
                shaft_box.center,
                shaft_box.extents,
                obj_pose.pass_index,
                frame_rgb,
                roughness=0.50,
                material=frame_mat,
            )
            _blender_apply_box_bevel(pad_part, width=0.0012, segments=1)
            _blender_apply_scale(col_part)
            _blender_apply_box_bevel(shaft_part, width=0.0015, segments=1)
            parts.extend([pad_part, col_part, shaft_part])
            continue
        part = _blender_spawn_box(
            obj_pose.object_id if is_slab else f"{obj_pose.object_id}_{pname}",
            pbox.center,
            pbox.extents,
            obj_pose.pass_index,
            desk_linear_rgb if is_slab else frame_rgb,
            roughness=0.66 if is_slab else 0.50,
            material=desk_mat if is_slab else frame_mat,
        )
        if is_slab:
            # Author horizontal metric `TraceGrain` UVs along X (both desk top AND front fascia run lengthwise!)
            _blender_apply_metric_uv_layer(
                part,
                grain_axis=(1.0, 0.0, 0.0),
                repeat_size_m=wood_rep,
                seed_key=f"{obj_pose.object_id}_slab",
            )
            _blender_apply_box_bevel(part, width=0.002, segments=2)
        else:
            _blender_apply_scale(part)
        parts.append(part)
    return parts


def _blender_spawn_desk_divider(
    obj_pose: ObjectPose3D,
    *,
    surface_textures: dict[str, dict[str, Any]] | None = None,
    allow_procedural_fallback: bool = True,
    texture_cache_dir: Path | None = None,
    partition: str = "train",
) -> list[Any]:
    """Spawn a metric-scale heathered acoustic woven-felt desk divider with stitched bays, walnut trim & dark clamps (#320)."""
    cx, cy, cz = obj_pose.position_world
    w, d, h = obj_pose.width_m, obj_pose.depth_m, obj_pose.height_m
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    cloth_rgb = (0.046, 0.051, 0.058)
    walnut_rgb = (0.145, 0.082, 0.044)
    # Satin anodized architectural aluminum clamps & low-profile bottom rail (#345)
    clamp_rgb = (0.145, 0.152, 0.162)
    # Dark black-oxide socket-head fastener caps (beveled cylindrical look in Blender, max<=0.12)
    screw_rgb = (0.065, 0.070, 0.076)
    chan_rgb = (0.072, 0.076, 0.084)
    can_load_img = (
        bpy is not None and hasattr(getattr(bpy, "data", None), "images") and hasattr(bpy.data.images, "load")
    )
    tex_dir = texture_cache_dir
    if tex_dir is None and can_load_img:
        tex_dir = _shared_prop_texture_cache_dir()
    wood_rep = _texture_repeat_pair((surface_textures or {}).get("desk_wood"), (1.80, 1.80))
    if bpy is not None and tex_dir is not None:
        felt_seed = int(hashlib.sha256(f"{partition}:acoustic_divider_felt".encode()).hexdigest()[:8], 16)
        felt_png = generate_acoustic_felt_panel_png(
            tex_dir / f"acoustic_felt_{partition}_{TEX_GEN_VERSION}_512.png",
            base_rgb_linear=cloth_rgb,
            with_seams=True,
            seed=felt_seed,
        )
        cloth_mat = _blender_make_textured_image_material(
            f"mat_{obj_pose.object_id}_cloth",
            felt_png,
            cloth_rgb,
            roughness=0.86,
            specular_ior_level=0.30,
            coat_weight=0.0,
            sheen_weight=0.22,
            bump_strength=0.28,
            bump_distance=0.0008,
        )
    else:
        cloth_mat = (
            _blender_make_woven_cloth_material(
                f"mat_{obj_pose.object_id}_cloth",
                cloth_rgb,
                fabric_kind="felt",
                roughness=0.84,
                specular_ior_level=0.32,
                sheen_weight=0.20,
                bump_strength=0.18,
                bump_distance=0.0003,
            )
            if bpy is not None
            else None
        )
    walnut_mat = (
        _blender_make_dark_walnut_pbr_material(
            f"mat_{obj_pose.object_id}_walnut",
            surface_textures,
            walnut_rgb,
            value_scale=0.40,
            sat_scale=1.10,
            min_roughness=0.47,
            max_roughness=0.63,
            repeat_size_m=wood_rep[0],
            bump_strength=0.35,
            target_linear_median=walnut_rgb,
            specular_ior_level=0.50,
            coat_weight=0.12,
            coat_roughness=0.32,
            allow_procedural_fallback=allow_procedural_fallback,
        )
        if bpy is not None
        else None
    )
    chan_mat = (
        _blender_make_material(
            f"mat_{obj_pose.object_id}_chan",
            chan_rgb,
            roughness=0.43,
            metallic=0.78,
            specular_ior_level=0.55,
        )
        if bpy is not None
        else None
    )
    clamp_mat = (
        _blender_make_material(
            f"mat_{obj_pose.object_id}_clamp",
            clamp_rgb,
            roughness=0.42,
            metallic=0.84,
            specular_ior_level=0.58,
        )
        if bpy is not None
        else None
    )
    screw_mat = (
        _blender_make_material(
            f"mat_{obj_pose.object_id}_screw",
            screw_rgb,
            roughness=0.42,
            metallic=1.0,
        )
        if bpy is not None
        else None
    )

    foot_h = min(0.016, 0.10 * h)
    trim_t = 0.012
    panel_h = max(0.04, h - foot_h - trim_t)
    panel_w = max(0.06, w - 2.0 * trim_t)
    panel_d = max(0.020, d * 0.58)
    base_d = panel_d + 0.004
    clamp_d = max(0.006, 0.5 * (d - base_d))

    # 1-5. Metric-scale acoustic felt panel + walnut top rail & end-caps + flush bottom powder-coat channel
    panel = _blender_spawn_box(
        obj_pose.object_id,
        (cx, cy, z0 + foot_h + 0.5 * panel_h),
        (panel_w, panel_d, panel_h),
        obj_pose.pass_index,
        cloth_rgb,
        roughness=0.82,
        material=cloth_mat,
    )
    # Apply planar XZ UVs (also applies scale first!) so stitched acoustic felt bays map aspect-true onto both faces.
    _blender_apply_planar_box_uvs(panel, plane="xz")
    top_trim = _blender_spawn_box(
        f"{obj_pose.object_id}_top_trim",
        (cx, cy, z0 + h - 0.5 * trim_t),
        (w, base_d, trim_t),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=walnut_mat,
    )
    left_trim = _blender_spawn_box(
        f"{obj_pose.object_id}_left_trim",
        (cx - 0.5 * w + 0.5 * trim_t, cy, z0 + foot_h + 0.5 * panel_h),
        (trim_t, base_d, panel_h),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=walnut_mat,
    )
    right_trim = _blender_spawn_box(
        f"{obj_pose.object_id}_right_trim",
        (cx + 0.5 * w - 0.5 * trim_t, cy, z0 + foot_h + 0.5 * panel_h),
        (trim_t, base_d, panel_h),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=walnut_mat,
    )
    _blender_apply_metric_uv_layer(
        top_trim, grain_axis=(1.0, 0.0, 0.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_top"
    )
    _blender_apply_metric_uv_layer(
        left_trim, grain_axis=(0.0, 0.0, 1.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_left"
    )
    _blender_apply_metric_uv_layer(
        right_trim, grain_axis=(0.0, 0.0, 1.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_right"
    )
    for wt in (top_trim, left_trim, right_trim):
        _blender_apply_box_bevel(wt, width=0.002, segments=2)

    base_channel = _blender_spawn_box(
        f"{obj_pose.object_id}_base_channel",
        (cx, cy, z0 + 0.5 * foot_h),
        (w, base_d, foot_h),
        obj_pose.pass_index,
        chan_rgb,
        roughness=0.43,
        metallic=0.78,
        material=chan_mat,
    )
    _blender_apply_box_bevel(base_channel, width=0.0015, segments=2)

    # 6-17. 4 stepped powder-coat desk clamps (lower foot + narrower upper jaw + inset bare-metal screw, 0 overlap!)
    clamp_h = min(foot_h + 0.010, h * 0.17)
    foot_step_h = 0.55 * clamp_h
    jaw_h = clamp_h - foot_step_h
    jaw_d = max(0.004, clamp_d * 0.68)
    screw_d = max(0.002, clamp_d - jaw_d)
    y_front_foot = cy - 0.5 * base_d - 0.5 * clamp_d
    y_back_foot = cy + 0.5 * base_d + 0.5 * clamp_d
    y_front_jaw = cy - 0.5 * base_d - 0.5 * jaw_d
    y_back_jaw = cy + 0.5 * base_d + 0.5 * jaw_d
    y_front_screw = cy - 0.5 * base_d - jaw_d - 0.5 * screw_d
    y_back_screw = cy + 0.5 * base_d + jaw_d + 0.5 * screw_d

    clamp_parts: list[Any] = []
    for tag, sx, y_foot, y_jaw, y_scr in (
        ("fl", -0.34 * w, y_front_foot, y_front_jaw, y_front_screw),
        ("fr", 0.34 * w, y_front_foot, y_front_jaw, y_front_screw),
        ("bl", -0.34 * w, y_back_foot, y_back_jaw, y_back_screw),
        ("br", 0.34 * w, y_back_foot, y_back_jaw, y_back_screw),
    ):
        c_foot = _blender_spawn_box(
            f"{obj_pose.object_id}_foot_{tag}",
            (cx + sx, y_foot, z0 + 0.5 * foot_step_h),
            (0.056, clamp_d, foot_step_h),
            obj_pose.pass_index,
            clamp_rgb,
            roughness=0.48,
            material=clamp_mat,
        )
        c_jaw = _blender_spawn_box(
            f"{obj_pose.object_id}_jaw_{tag}",
            (cx + sx, y_jaw, z0 + foot_step_h + 0.5 * jaw_h),
            (0.042, jaw_d, jaw_h),
            obj_pose.pass_index,
            clamp_rgb,
            roughness=0.48,
            material=clamp_mat,
        )
        c_screw = _blender_spawn_box(
            f"{obj_pose.object_id}_screw_{tag}",
            (cx + sx, y_scr, z0 + foot_step_h + 0.5 * jaw_h),
            (0.006, screw_d, 0.006),
            obj_pose.pass_index,
            screw_rgb,
            roughness=0.44,
            metallic=1.0,
            material=screw_mat,
        )
        _blender_apply_box_bevel(c_foot, width=0.0022, segments=2)
        _blender_apply_box_bevel(c_jaw, width=0.0020, segments=2)
        # Round-bevel 6x6 mm fastener head into a sleek cylindrical socket cap while keeping exact 17-box invariant!
        _blender_apply_box_bevel(c_screw, width=0.0022, segments=2)
        clamp_parts.extend([c_foot, c_jaw, c_screw])
    return [panel, top_trim, left_trim, right_trim, base_channel, *clamp_parts]


def _blender_spawn_booth_flank(
    obj_pose: ObjectPose3D,
    *,
    surface_textures: dict[str, dict[str, Any]] | None = None,
    allow_procedural_fallback: bool = True,
    texture_cache_dir: Path | None = None,
    partition: str = "train",
) -> list[Any]:
    """Spawn a beveled walnut-framed acoustic-felt privacy side panel with exact outer AABB & <= 120 tris (p4e #477).

    Evaluated triangle count: 6 un-beveled solid boxes (6 * 12 = 72 tris) + 1 single-segment beveled walnut top cap
    (44 tris) = 116 tris <= 120 (matching `_PROCEDURAL_ASSET_CATALOG['cc0_booth_flank']`). Zero internal overlaps and
    100% light-tight continuous solid core from `z0` to `z0 + h` across `[y_min, y_max]`.
    """
    cx, cy, cz = obj_pose.position_world
    w, d, h = float(obj_pose.width_m), float(obj_pose.depth_m), float(obj_pose.height_m)
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    cloth_rgb = (0.056, 0.062, 0.070)
    walnut_rgb = (0.145, 0.082, 0.044)
    chan_rgb = (0.132, 0.138, 0.148)
    rubber_rgb = (0.032, 0.034, 0.036)
    can_load_img = (
        bpy is not None and hasattr(getattr(bpy, "data", None), "images") and hasattr(bpy.data.images, "load")
    )
    tex_dir = texture_cache_dir
    if tex_dir is None and can_load_img:
        tex_dir = _shared_prop_texture_cache_dir()
    wood_rep = _texture_repeat_pair((surface_textures or {}).get("desk_wood"), (1.80, 1.80))
    if bpy is not None and tex_dir is not None:
        felt_seed = int(hashlib.sha256(f"{partition}:booth_flank_felt".encode()).hexdigest()[:8], 16)
        felt_png = generate_acoustic_felt_panel_png(
            tex_dir / f"booth_flank_felt_{partition}_{TEX_GEN_VERSION}_512.png",
            base_rgb_linear=cloth_rgb,
            with_seams=True,
            seed=felt_seed,
        )
        cloth_mat = _blender_make_textured_image_material(
            f"mat_{obj_pose.object_id}_cloth",
            felt_png,
            cloth_rgb,
            roughness=0.86,
            specular_ior_level=0.30,
            coat_weight=0.0,
            sheen_weight=0.22,
            bump_strength=0.28,
            bump_distance=0.0008,
        )
    else:
        cloth_mat = (
            _blender_make_woven_cloth_material(
                f"mat_{obj_pose.object_id}_cloth",
                cloth_rgb,
                fabric_kind="felt",
                roughness=0.86,
                specular_ior_level=0.30,
                sheen_weight=0.22,
                bump_strength=0.18,
                bump_distance=0.0004,
            )
            if bpy is not None
            else None
        )
    walnut_mat = (
        _blender_make_dark_walnut_pbr_material(
            f"mat_{obj_pose.object_id}_walnut",
            surface_textures,
            walnut_rgb,
            value_scale=0.42,
            sat_scale=1.08,
            min_roughness=0.47,
            max_roughness=0.63,
            repeat_size_m=wood_rep[0],
            bump_strength=0.35,
            target_linear_median=walnut_rgb,
            specular_ior_level=0.48,
            coat_weight=0.10,
            coat_roughness=0.34,
            allow_procedural_fallback=allow_procedural_fallback,
        )
        if bpy is not None
        else None
    )
    chan_mat = (
        _blender_make_material(
            f"mat_{obj_pose.object_id}_alum",
            chan_rgb,
            roughness=0.42,
            metallic=0.80,
            specular_ior_level=0.56,
        )
        if bpy is not None
        else None
    )
    rubber_mat = (
        _blender_make_material(
            f"mat_{obj_pose.object_id}_rubber",
            rubber_rgb,
            roughness=0.88,
            specular_ior_level=0.25,
        )
        if bpy is not None
        else None
    )

    pad_h = min(0.006, 0.02 * h)
    base_h = min(0.024, 0.06 * h)
    alum_h = max(0.004, base_h - pad_h)
    top_t = min(0.020, 0.06 * h)
    reveal_h = min(0.008, 0.02 * h)
    trim_t = min(0.024, 0.08 * d)
    panel_h = max(0.04, h - base_h - reveal_h - top_t)
    panel_d = max(0.04, d - 2.0 * trim_t)
    panel_w = max(0.02, w - 0.012)
    z_panel_c = z0 + base_h + 0.5 * panel_h

    foot_seal = _blender_spawn_box(
        f"{obj_pose.object_id}_foot_pad",
        (cx, cy, z0 + 0.5 * pad_h),
        (w, d, pad_h),
        obj_pose.pass_index,
        rubber_rgb,
        roughness=0.88,
        material=rubber_mat,
    )
    _blender_apply_scale(foot_seal)
    base_channel = _blender_spawn_box(
        f"{obj_pose.object_id}_base_channel",
        (cx, cy, z0 + pad_h + 0.5 * alum_h),
        (w, d, alum_h),
        obj_pose.pass_index,
        chan_rgb,
        roughness=0.42,
        metallic=0.80,
        material=chan_mat,
    )
    _blender_apply_scale(base_channel)
    panel = _blender_spawn_box(
        obj_pose.object_id,
        (cx, cy, z_panel_c),
        (panel_w, panel_d, panel_h),
        obj_pose.pass_index,
        cloth_rgb,
        roughness=0.86,
        material=cloth_mat,
    )
    _blender_apply_planar_box_uvs(panel, plane="yz")
    front_stile = _blender_spawn_box(
        f"{obj_pose.object_id}_front_stile",
        (cx, cy - 0.5 * d + 0.5 * trim_t, z_panel_c),
        (w, trim_t, panel_h),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=walnut_mat,
    )
    back_stile = _blender_spawn_box(
        f"{obj_pose.object_id}_back_stile",
        (cx, cy + 0.5 * d - 0.5 * trim_t, z_panel_c),
        (w, trim_t, panel_h),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=walnut_mat,
    )
    _blender_apply_metric_uv_layer(
        front_stile, grain_axis=(0.0, 0.0, 1.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_front"
    )
    _blender_apply_metric_uv_layer(
        back_stile, grain_axis=(0.0, 0.0, 1.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_back"
    )
    top_reveal = _blender_spawn_box(
        f"{obj_pose.object_id}_top_reveal",
        (cx, cy, z0 + base_h + panel_h + 0.5 * reveal_h),
        (max(0.02, w - 0.006), max(0.04, d - 0.006), reveal_h),
        obj_pose.pass_index,
        chan_rgb,
        roughness=0.42,
        metallic=0.80,
        material=chan_mat,
    )
    _blender_apply_scale(top_reveal)
    top_trim = _blender_spawn_box(
        f"{obj_pose.object_id}_top_trim",
        (cx, cy, z0 + h - 0.5 * top_t),
        (w, d, top_t),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=walnut_mat,
    )
    _blender_apply_metric_uv_layer(
        top_trim, grain_axis=(0.0, 1.0, 0.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_top"
    )
    _blender_apply_box_bevel(top_trim, width=0.0025, segments=1)
    return [foot_seal, base_channel, panel, front_stile, back_stile, top_reveal, top_trim]


def _blender_spawn_side_cabinet(
    obj_pose: ObjectPose3D,
    *,
    surface_textures: dict[str, dict[str, Any]] | None = None,
    allow_procedural_fallback: bool = True,
    texture_cache_dir: Path | None = None,
    partition: str = "train",
) -> list[Any]:
    """Spawn a 2-tier pale-ash/oak desktop bookcase with printed cloth spine PNGs & striated page blocks.

    Preserves the exact `side_cabinet` outer AABB, 58 sub-box count, and solid 16 mm light-tight rear wall
    (100% Layer-O & next_view invariant!) with zero gaps and zero pairwise overlap.
    """
    cx, cy, cz = obj_pose.position_world
    w, d, h = obj_pose.width_m, obj_pose.depth_m, obj_pose.height_m
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    x0, x1 = cx - 0.5 * w, cx + 0.5 * w
    y0, y1 = cy - 0.5 * d, cy + 0.5 * d
    z1 = z0 + h

    t = min(0.016, 0.14 * min(w, d))
    # Contrasting warm pale ash / white-oak bookcase carcass (distinct from darker warm mid-walnut desk!)
    walnut_rgb = (0.258, 0.190, 0.126)
    back_rgb = (0.168, 0.122, 0.080)
    paper_rgb = (0.585, 0.515, 0.392)
    foil_rgb = (0.54, 0.43, 0.21)
    bc_tex = (surface_textures or {}).get("bookcase_wood") or (surface_textures or {}).get("desk_wood")
    wood_rep = _texture_repeat_pair(bc_tex, (1.80, 1.80))

    can_load_img = (
        bpy is not None and hasattr(getattr(bpy, "data", None), "images") and hasattr(bpy.data.images, "load")
    )
    tex_dir = texture_cache_dir
    if tex_dir is None and can_load_img:
        tex_dir = _shared_prop_texture_cache_dir()
    has_tex_dir = tex_dir is not None
    catalog = BOOK_SPINE_CATALOG_BY_PARTITION.get(partition, BOOK_SPINE_CATALOG_BY_PARTITION["train"])

    back_mat = (
        _blender_make_dark_walnut_pbr_material(
            f"mat_{obj_pose.object_id}_back",
            surface_textures,
            back_rgb,
            value_scale=0.45,
            sat_scale=1.02,
            min_roughness=0.52,
            max_roughness=0.68,
            repeat_size_m=wood_rep[0],
            bump_strength=0.35,
            target_linear_median=back_rgb,
            specular_ior_level=0.44,
            coat_weight=0.06,
            allow_procedural_fallback=allow_procedural_fallback,
            texture_role="bookcase_wood",
        )
        if bpy is not None
        else None
    )
    wood_mat = (
        _blender_make_dark_walnut_pbr_material(
            f"mat_{obj_pose.object_id}_wood",
            surface_textures,
            walnut_rgb,
            value_scale=0.56,
            sat_scale=1.02,
            min_roughness=0.48,
            max_roughness=0.64,
            repeat_size_m=wood_rep[0],
            bump_strength=0.35,
            target_linear_median=walnut_rgb,
            specular_ior_level=0.46,
            coat_weight=0.10,
            coat_roughness=0.34,
            allow_procedural_fallback=allow_procedural_fallback,
            texture_role="bookcase_wood",
        )
        if bpy is not None
        else None
    )
    if bpy is not None and has_tex_dir:
        assert tex_dir is not None
        pg_seed = int(hashlib.sha256(f"{partition}:shelf_pages".encode()).hexdigest()[:8], 16)
        shelf_pages_png = generate_page_block_texture_png(
            tex_dir / f"shelf_pages_{partition}_{TEX_GEN_VERSION}_512.png",
            base_rgb_linear=paper_rgb,
            seed=pg_seed,
        )
        paper_mat = _blender_make_textured_image_material(
            f"mat_{obj_pose.object_id}_paper",
            shelf_pages_png,
            paper_rgb,
            roughness=0.88,
            specular_ior_level=0.28,
            coat_weight=0.0,
            bump_strength=0.18,
            bump_distance=0.0003,
        )
    else:
        paper_mat = (
            _blender_make_material(
                f"mat_{obj_pose.object_id}_paper",
                paper_rgb,
                roughness=0.88,
                metallic=0.0,
                specular_ior_level=0.28,
            )
            if bpy is not None
            else None
        )
    foil_mat = (
        _blender_make_material(
            f"mat_{obj_pose.object_id}_foil",
            foil_rgb,
            roughness=0.42,
            metallic=0.85,
        )
        if bpy is not None
        else None
    )

    # 1-6. Butt-jointed 16 mm dark-walnut bookcase carcass with board-local `TraceGrain` UVs (solid back = Layer-O seal!)
    front_d = max(0.03, d - t)
    front_cy = y0 + 0.5 * front_d
    inner_w = max(0.06, w - 2.0 * t)
    side_h = max(0.06, h - 2.0 * t)
    z_mid0 = z0 + 0.5 * h - 0.5 * t
    z_mid1 = z_mid0 + t

    back = _blender_spawn_box(
        obj_pose.object_id,
        (cx, y1 - 0.5 * t, z0 + 0.5 * h),
        (w, t, h),
        obj_pose.pass_index,
        back_rgb,
        roughness=0.62,
        material=back_mat,
    )
    bottom = _blender_spawn_box(
        f"{obj_pose.object_id}_bottom",
        (cx, front_cy, z0 + 0.5 * t),
        (w, front_d, t),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=wood_mat,
    )
    top = _blender_spawn_box(
        f"{obj_pose.object_id}_top",
        (cx, front_cy, z1 - 0.5 * t),
        (w, front_d, t),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=wood_mat,
    )
    left = _blender_spawn_box(
        f"{obj_pose.object_id}_left",
        (x0 + 0.5 * t, front_cy, z0 + t + 0.5 * side_h),
        (t, front_d, side_h),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=wood_mat,
    )
    right = _blender_spawn_box(
        f"{obj_pose.object_id}_right",
        (x1 - 0.5 * t, front_cy, z0 + t + 0.5 * side_h),
        (t, front_d, side_h),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=wood_mat,
    )
    mid_shelf = _blender_spawn_box(
        f"{obj_pose.object_id}_mid_shelf",
        (cx, front_cy, 0.5 * (z_mid0 + z_mid1)),
        (inner_w, front_d, t),
        obj_pose.pass_index,
        walnut_rgb,
        roughness=0.55,
        material=wood_mat,
    )
    for b_obj, b_axis, b_tag in (
        (back, (1.0, 0.0, 0.0), "back"),
        (bottom, (1.0, 0.0, 0.0), "bot"),
        (top, (1.0, 0.0, 0.0), "top"),
        (mid_shelf, (1.0, 0.0, 0.0), "mid"),
        (left, (0.0, 0.0, 1.0), "left"),
        (right, (0.0, 0.0, 1.0), "right"),
    ):
        _blender_apply_metric_uv_layer(
            b_obj, grain_axis=b_axis, repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_{b_tag}"
        )
    for board in (bottom, top, left, right, mid_shelf):
        _blender_apply_box_bevel(board, width=0.002, segments=2)

    parts: list[Any] = [back, bottom, top, left, right, mid_shelf]

    # Deep scene-linear cloth colors (Codex Max Table: Navy, Forest, Burgundy, Charcoal, Ochre, Linen, Slate, rough 0.78-0.88)
    # Each book has cloth covers + rounded beveled spine + recessed cream paper page block (1.8 mm beneath covers)
    # + sparse foil spine band, PLUS 1 shelf-supported 3 deg leaned volume per tier strictly inside shelf envelope!
    tier_specs: tuple[
        tuple[str, float, float, tuple[tuple[float, float, float, tuple[float, float, float], bool], ...]],
        ...,
    ] = (
        (
            "book",
            z0 + t,
            z_mid0,
            (
                (0.145, 0.88, 0.006, (0.009, 0.023, 0.058), True),  # deep navy
                (0.130, 0.80, 0.011, (0.098, 0.028, 0.037), False),  # oxblood burgundy
                (0.160, 0.91, 0.004, (0.019, 0.045, 0.028), True),  # forest green
                (0.125, 0.78, 0.013, (0.240, 0.210, 0.175), False),  # natural linen
                (0.155, 0.86, 0.007, (0.038, 0.040, 0.045), True),  # charcoal cloth
                (0.135, 0.82, 0.010, (0.145, 0.092, 0.032), False),  # muted ochre
            ),
        ),
        (
            "binder",
            z_mid1,
            z1 - t,
            (
                (0.170, 0.91, 0.005, (0.038, 0.040, 0.045), True),  # charcoal volume
                (0.160, 0.90, 0.006, (0.009, 0.023, 0.058), False),  # navy volume
                (0.150, 0.83, 0.010, (0.145, 0.092, 0.032), True),  # ochre reference
                (0.165, 0.89, 0.005, (0.019, 0.045, 0.028), False),  # forest volume
                (0.155, 0.85, 0.009, (0.098, 0.028, 0.037), True),  # burgundy volume
            ),
        ),
    )

    # Slim embossed metallic spine bands placed strictly clear of printed vertical titles, binder labels & pull rings.
    foil_marks_by_tier = {
        "book": ((0.86, 0.72, 0.010), (0.81, 0.68, 0.009), (0.15, 0.70, 0.010)),
        "binder": ((0.94, 0.72, 0.009), (0.37, 0.72, 0.009), (0.06, 0.74, 0.009)),
    }
    y_inner_back = y1 - t
    lean_rad = math.radians(3.0)
    for tier_idx, (tier_name, tz0, tz1, items) in enumerate(tier_specs):
        tier_h = max(0.04, tz1 - tz0)
        tier_entries = catalog[tier_name]
        foil_marks = foil_marks_by_tier[tier_name]
        # Reserve exact private horizontal slot on right end for one 3 deg leaned volume (0 overlap with upright books!)
        lean_bw = min(0.028, 0.12 * inner_w)
        lean_bh = max(0.03, tier_h * 0.82)
        lean_slot_w = lean_bw * math.cos(lean_rad) + lean_bh * math.sin(lean_rad) + 0.004
        upright_w = max(0.04, inner_w - lean_slot_w)

        x_cursor = x0 + t
        w_sum = sum(it[0] for it in items)
        for idx_b, (w_frac, h_frac, front_inset, b_rgb, has_foil) in enumerate(items):
            x_next = (x0 + t + upright_w) if idx_b == len(items) - 1 else x_cursor + upright_w * (w_frac / w_sum)
            slot_w = x_next - x_cursor
            bw = slot_w - min(0.002, 0.05 * slot_w)
            bh = max(0.03, tier_h * h_frac)
            # p4d (#359): Deterministic 2-6 mm organic front-edge Y depth recess across adjacent upright volumes
            # so book/binder spines are never mathematically coplanar (back edge stays flush against y_inner_back!).
            jitter_hash = int(
                hashlib.sha256(f"{partition}:{tier_name}:{idx_b}:depth_jitter".encode()).hexdigest()[:6], 16
            )
            front_y_jitter = (
                (0.002 + 0.004 * ((jitter_hash % 9) / 8.0))
                if (idx_b % 2 == 1)
                else (0.002 * ((jitter_hash % 3) / 2.0))
            )
            bd = max(0.024, front_d - min(2.0 * front_inset + front_y_jitter, 0.42 * front_d))
            cov_t = min(0.0028, 0.16 * bw)
            spine_d = min(0.0045, 0.14 * bd)
            page_recess = 0.0018
            pg_w = max(0.004, bw - 2.0 * cov_t)
            pg_d = max(0.012, bd - spine_d)
            pg_h = max(0.016, bh - 2.0 * page_recess)

            b_mat = (
                _blender_make_woven_cloth_material(
                    f"mat_{obj_pose.object_id}_{tier_name}_{idx_b}",
                    b_rgb,
                    fabric_kind="linen",
                    roughness=0.82,
                    specular_ior_level=0.35,
                    sheen_weight=0.12,
                )
                if bpy is not None
                else None
            )
            spine_mat = b_mat
            if bpy is not None and has_tex_dir:
                assert tex_dir is not None
                b_title, b_sub, b_imp = tier_entries[idx_b % len(tier_entries)]
                aspect_hw = round(bh / max(0.008, bw), 1)
                s_seed = int(hashlib.sha256(f"{partition}:{tier_name}:{idx_b}".encode()).hexdigest()[:8], 16)
                spine_png = generate_book_spine_texture_png(
                    tex_dir / f"spine_{partition}_{tier_name}_{idx_b}_a{int(aspect_hw * 10)}_{TEX_GEN_VERSION}.png",
                    base_rgb_linear=b_rgb,
                    title=b_title,
                    subtitle=b_sub,
                    imprint=b_imp,
                    is_binder=(tier_name == "binder"),
                    aspect_hw=aspect_hw,
                    seed=s_seed,
                )
                spine_mat = _blender_make_textured_image_material(
                    f"mat_{obj_pose.object_id}_{tier_name}_{idx_b}_spine_tex",
                    spine_png,
                    b_rgb,
                    roughness=0.80,
                    specular_ior_level=0.35,
                    coat_weight=0.0,
                    bump_strength=0.14,
                    bump_distance=0.00035,
                )
            y_front_b = y_inner_back - bd
            bx_mid = 0.5 * (x_cursor + x_next)
            # Rounded cloth spine (beveled + aspect-true printed spine PNG!) + cover boards + striated paper pages!
            spine = _blender_spawn_box(
                f"{obj_pose.object_id}_{tier_name}_{idx_b}_spine",
                (bx_mid, y_front_b + 0.5 * spine_d, tz0 + 0.5 * bh),
                (bw, spine_d, bh),
                obj_pose.pass_index,
                b_rgb,
                roughness=0.80,
                material=spine_mat,
            )
            _blender_apply_planar_box_uvs(spine, plane="xz")
            _blender_apply_box_bevel(spine, width=0.0014, segments=2)
            cov_l = _blender_spawn_box(
                f"{obj_pose.object_id}_{tier_name}_{idx_b}_cov_l",
                (bx_mid - 0.5 * (bw - cov_t), y_front_b + spine_d + 0.5 * pg_d, tz0 + 0.5 * bh),
                (cov_t, pg_d, bh),
                obj_pose.pass_index,
                b_rgb,
                roughness=0.82,
                material=b_mat,
            )
            cov_r = _blender_spawn_box(
                f"{obj_pose.object_id}_{tier_name}_{idx_b}_cov_r",
                (bx_mid + 0.5 * (bw - cov_t), y_front_b + spine_d + 0.5 * pg_d, tz0 + 0.5 * bh),
                (cov_t, pg_d, bh),
                obj_pose.pass_index,
                b_rgb,
                roughness=0.82,
                material=b_mat,
            )
            pages = _blender_spawn_box(
                f"{obj_pose.object_id}_{tier_name}_{idx_b}_pages",
                (bx_mid, y_front_b + spine_d + 0.5 * pg_d, tz0 + page_recess + 0.5 * pg_h),
                (pg_w, pg_d, pg_h),
                obj_pose.pass_index,
                paper_rgb,
                roughness=0.88,
                material=paper_mat,
            )
            _blender_apply_scale(cov_l)
            _blender_apply_scale(cov_r)
            _blender_apply_box_page_uvs(pages, orientation="vertical")
            parts.extend([spine, cov_l, cov_r, pages])
            if has_foil and (y_front_b - 0.0008) >= y0:
                z_frac, w_frac, h_frac = foil_marks[(idx_b // 2 + tier_idx) % len(foil_marks)]
                foil_band = _blender_spawn_box(
                    f"{obj_pose.object_id}_{tier_name}_{idx_b}_foil",
                    (bx_mid, y_front_b - 0.0004, tz0 + z_frac * bh),
                    (bw * w_frac, 0.0008, h_frac * bh),
                    obj_pose.pass_index,
                    foil_rgb,
                    roughness=0.42,
                    metallic=0.85,
                    material=foil_mat,
                )
                _blender_apply_scale(foil_band)
                parts.append(foil_band)
            x_cursor = x_next

        # Shelf-supported 3.0 deg leaned volume strictly inside right-end slot (bottom corner flush on tz0, 0 overlap!)
        lean_rgb = (0.042, 0.062, 0.088) if tier_idx == 0 else (0.240, 0.210, 0.175)
        lean_bd = max(0.024, front_d - 0.009)
        lean_cx = (x1 - t) - 0.5 * lean_slot_w
        lean_cz = tz0 + 0.5 * (lean_bh * math.cos(lean_rad) + lean_bw * math.sin(lean_rad))
        if bpy is not None and has_tex_dir:
            assert tex_dir is not None
            l_title, l_sub, l_imp = tier_entries[-1]
            l_aspect = round(lean_bh / max(0.008, lean_bw), 1)
            l_seed = int(hashlib.sha256(f"{partition}:{tier_name}:lean".encode()).hexdigest()[:8], 16)
            lean_png = generate_book_spine_texture_png(
                tex_dir / f"spine_{partition}_{tier_name}_lean_a{int(l_aspect * 10)}_{TEX_GEN_VERSION}.png",
                base_rgb_linear=lean_rgb,
                title=l_title,
                subtitle=l_sub,
                imprint=l_imp,
                is_binder=False,
                aspect_hw=l_aspect,
                seed=l_seed,
            )
            lean_mat = _blender_make_textured_image_material(
                f"mat_{obj_pose.object_id}_{tier_name}_lean",
                lean_png,
                lean_rgb,
                roughness=0.80,
                specular_ior_level=0.35,
                coat_weight=0.0,
                bump_strength=0.14,
                bump_distance=0.00035,
            )
        else:
            lean_mat = (
                _blender_make_woven_cloth_material(
                    f"mat_{obj_pose.object_id}_{tier_name}_lean",
                    lean_rgb,
                    fabric_kind="linen",
                    roughness=0.82,
                    specular_ior_level=0.35,
                )
                if bpy is not None
                else None
            )
        lean_book = _blender_spawn_box(
            f"{obj_pose.object_id}_{tier_name}_lean",
            (lean_cx, y_inner_back - 0.5 * lean_bd, lean_cz),
            (lean_bw, lean_bd, lean_bh),
            obj_pose.pass_index,
            lean_rgb,
            roughness=0.80,
            material=lean_mat,
        )
        _blender_apply_planar_box_uvs(lean_book, plane="xz")
        if hasattr(lean_book, "rotation_euler"):
            lean_book.rotation_euler = (0.0, lean_rad, 0.0)
        _blender_apply_box_bevel(lean_book, width=0.0014, segments=2)
        parts.append(lean_book)
    return parts


def _blender_spawn_articulated_torso(obj_pose: ObjectPose3D) -> list[Any]:
    """Spawn a tailored matte charcoal fabric dressmaker mannequin grounded flush on support_z (zero pale-blue CG!)."""
    cx, cy, cz = obj_pose.position_world
    w, d, h = obj_pose.width_m, obj_pose.depth_m, obj_pose.height_m
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    fx, fy, rx, ry, yaw = _horizontal_forward_and_yaw(obj_pose.forward_world)
    rot_z = (0.0, 0.0, yaw)
    fabric_rgb = (0.08, 0.085, 0.095)
    wood_head_rgb = (0.28, 0.19, 0.12)

    # Torso bust rests strictly flush at z0 (center z0 + 0.33h, depth 0.66h -> bottom == z0.0000m!)
    torso = _blender_spawn_cylinder(
        obj_pose.object_id,
        (cx, cy, z0 + 0.33 * h),
        min(w, d) * 0.44,
        h * 0.66,
        obj_pose.pass_index,
        fabric_rgb,
        rotation_euler=rot_z,
        roughness=0.88,
    )
    torso_sx = w * 0.64 / max(min(w, d) * 0.88, 1e-4)
    torso.scale = (float(torso.scale[0]) * torso_sx, float(torso.scale[1]), float(torso.scale[2]))
    shoulder_l = _blender_spawn_sphere(
        f"{obj_pose.object_id}_shoulder_l",
        (cx - rx * w * 0.33, cy - ry * w * 0.33, z0 + 0.62 * h),
        min(d * 0.30, w * 0.16),
        obj_pose.pass_index,
        fabric_rgb,
        rotation_euler=rot_z,
        roughness=0.88,
    )
    shoulder_r = _blender_spawn_sphere(
        f"{obj_pose.object_id}_shoulder_r",
        (cx + rx * w * 0.33, cy + ry * w * 0.33, z0 + 0.62 * h),
        min(d * 0.30, w * 0.16),
        obj_pose.pass_index,
        fabric_rgb,
        rotation_euler=rot_z,
        roughness=0.88,
    )
    arm_r_rad = min(d * 0.20, w * 0.10)
    arm_l = _blender_spawn_cylinder(
        f"{obj_pose.object_id}_arm_l",
        (cx - rx * w * 0.38, cy - ry * w * 0.38, z0 + 0.42 * h),
        arm_r_rad,
        h * 0.40,
        obj_pose.pass_index,
        fabric_rgb,
        rotation_euler=rot_z,
        roughness=0.88,
    )
    arm_r = _blender_spawn_cylinder(
        f"{obj_pose.object_id}_arm_r",
        (cx + rx * w * 0.38, cy + ry * w * 0.38, z0 + 0.42 * h),
        arm_r_rad,
        h * 0.40,
        obj_pose.pass_index,
        fabric_rgb,
        rotation_euler=rot_z,
        roughness=0.88,
    )
    neck = _blender_spawn_cylinder(
        f"{obj_pose.object_id}_neck",
        (cx, cy, z0 + 0.72 * h),
        d * 0.20,
        h * 0.12,
        obj_pose.pass_index,
        wood_head_rgb,
        rotation_euler=rot_z,
        roughness=0.64,
    )
    head_rad = min(d * 0.38, 0.115 * h)
    head = _blender_spawn_sphere(
        f"{obj_pose.object_id}_head",
        (cx, cy, z0 + 0.85 * h),
        head_rad,
        obj_pose.pass_index,
        wood_head_rgb,
        scale=(0.88, 1.0, 1.10),
        rotation_euler=rot_z,
        roughness=0.64,
    )
    hair = _blender_spawn_sphere(
        f"{obj_pose.object_id}_hair",
        (cx - fx * d * 0.05, cy - fy * d * 0.05, z0 + 0.89 * h),
        head_rad * 1.02,
        obj_pose.pass_index,
        (0.08, 0.06, 0.05),
        scale=(0.90, 0.96, 0.82),
        rotation_euler=rot_z,
        roughness=0.82,
    )
    front_visor = _blender_spawn_box(
        f"{obj_pose.object_id}_front_visor",
        (cx + fx * d * 0.36, cy + fy * d * 0.36, z0 + 0.86 * h),
        (w * 0.22, 0.024, h * 0.045),
        obj_pose.pass_index,
        (0.05, 0.055, 0.065),
        rotation_z=yaw,
        roughness=0.45,
        metallic=0.45,
    )
    nose = _blender_spawn_sphere(
        f"{obj_pose.object_id}_nose",
        (cx + fx * d * 0.40, cy + fy * d * 0.40, z0 + 0.83 * h),
        0.015,
        obj_pose.pass_index,
        wood_head_rgb,
        rotation_euler=rot_z,
        roughness=0.64,
    )
    chest_front = _blender_spawn_box(
        f"{obj_pose.object_id}_front_badge",
        (cx + fx * d * 0.42, cy + fy * d * 0.42, z0 + 0.52 * h),
        (w * 0.24, 0.018, h * 0.11),
        obj_pose.pass_index,
        (0.42, 0.32, 0.16),
        rotation_z=yaw,
        roughness=0.46,
        metallic=0.62,
    )
    backpack = _blender_spawn_box(
        f"{obj_pose.object_id}_backpack",
        (cx - fx * d * 0.36, cy - fy * d * 0.36, z0 + 0.44 * h),
        (w * 0.48, min(0.07, d * 0.26), h * 0.38),
        obj_pose.pass_index,
        (0.065, 0.052, 0.044),
        rotation_z=yaw,
        roughness=0.76,
    )
    return [torso, shoulder_l, shoulder_r, arm_l, arm_r, neck, head, hair, front_visor, nose, chest_front, backpack]


def _blender_spawn_oriented_chair(
    obj_pose: ObjectPose3D,
    *,
    surface_textures: dict[str, dict[str, Any]] | None = None,
    allow_procedural_fallback: bool = True,
    texture_cache_dir: Path | None = None,
    partition: str = "train",
) -> list[Any]:
    """Spawn a dark-walnut slatted wooden chair (`TraceGrain` UVs) with crowned woven-linen cushion & piping seam (#224)."""
    cx, cy, cz = obj_pose.position_world
    w, d, h = obj_pose.width_m, obj_pose.depth_m, obj_pose.height_m
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    fx, fy, rx, ry, yaw = _horizontal_forward_and_yaw(obj_pose.forward_world)

    # Deep smoked espresso walnut frame contrasting cleanly against warm mid-walnut desk slab
    walnut_rgb = (0.062, 0.034, 0.020)
    cushion_rgb = (0.365, 0.322, 0.258)
    piping_rgb = (0.215, 0.182, 0.140)
    wood_rep = _texture_repeat_pair((surface_textures or {}).get("desk_wood"), (1.80, 1.80))
    wood_mat = (
        _blender_make_dark_walnut_pbr_material(
            f"mat_{obj_pose.object_id}_walnut",
            surface_textures,
            walnut_rgb,
            value_scale=0.28,
            sat_scale=0.96,
            min_roughness=0.44,
            max_roughness=0.60,
            repeat_size_m=wood_rep[0],
            bump_strength=0.38,
            target_linear_median=walnut_rgb,
            specular_ior_level=0.50,
            coat_weight=0.14,
            coat_roughness=0.30,
            allow_procedural_fallback=allow_procedural_fallback,
        )
        if bpy is not None
        else None
    )
    cushion_mat: Any = None
    if bpy is not None:
        if hasattr(getattr(bpy, "data", None), "images"):
            c_dir = texture_cache_dir if texture_cache_dir is not None else _shared_prop_texture_cache_dir()
            c_seed = int(hashlib.sha256(f"{partition}:chair_cushion".encode()).hexdigest()[:8], 16)
            c_png = generate_chair_cushion_texture_png(
                c_dir / f"chair_cushion_{partition}_{TEX_GEN_VERSION}_512.png",
                base_rgb_linear=cushion_rgb,
                seed=c_seed,
            )
            cushion_mat = _blender_make_textured_image_material(
                f"mat_{obj_pose.object_id}_cushion",
                c_png,
                cushion_rgb,
                roughness=0.88,
                specular_ior_level=0.30,
                coat_weight=0.0,
                sheen_weight=0.22,
                bump_strength=0.28,
                bump_distance=0.0005,
            )
        else:
            cushion_mat = _blender_make_woven_cloth_material(
                f"mat_{obj_pose.object_id}_cushion",
                cushion_rgb,
                fabric_kind="linen",
                roughness=0.86,
                specular_ior_level=0.32,
                sheen_weight=0.15,
                bump_strength=0.26,
                bump_distance=0.00038,
            )
    piping_mat = (
        _blender_make_woven_cloth_material(
            f"mat_{obj_pose.object_id}_piping",
            piping_rgb,
            fabric_kind="linen",
            roughness=0.80,
            specular_ior_level=0.35,
            sheen_weight=0.15,
        )
        if bpy is not None
        else None
    )

    leg_t = min(0.040, 0.08 * min(w, d))
    leg_x = 0.5 * w - 0.5 * leg_t - 0.015
    leg_y = 0.5 * d - 0.5 * leg_t - 0.015
    outer_w = 2.0 * (leg_x + 0.5 * leg_t)
    inner_w = max(0.04, 2.0 * (leg_x - 0.5 * leg_t))
    seat_top_z = z0 + 0.49 * h
    seat_h = 0.065 * h
    seat_bot_z = seat_top_z - seat_h
    front_leg_h = max(0.08, seat_bot_z - z0)
    rail_h = 0.036
    crest_h = 0.076
    crest_bot_z = z0 + h - crest_h
    rear_stile_h = max(0.10, crest_bot_z - z0)

    def _pt(x_loc: float, y_loc: float, z_abs: float) -> tuple[float, float, float]:
        return (cx + rx * x_loc + fx * y_loc, cy + ry * x_loc + fy * y_loc, z_abs)

    # Strictly butt-jointed joinery (ZERO pairwise interior overlap or coplanar Z-fighting!):
    # 1. Crowned woven-linen seat cushion + recessed front/side piping welting seam (resting on seat_bot_z)
    seat_y_min = -leg_y + 0.5 * leg_t
    seat_y_max = leg_y + 0.5 * leg_t
    seat_d = max(0.12, seat_y_max - seat_y_min)
    seat_cy = 0.5 * (seat_y_min + seat_y_max)
    pipe_h = 0.004
    core_seat_h = max(0.02, seat_h - pipe_h)
    seat_piping = _blender_spawn_box(
        f"{obj_pose.object_id}_seat_piping",
        _pt(0.0, seat_cy, seat_bot_z + 0.5 * pipe_h),
        (outer_w, seat_d, pipe_h),
        obj_pose.pass_index,
        piping_rgb,
        rotation_z=yaw,
        roughness=0.80,
        material=piping_mat,
    )
    _blender_apply_scale(seat_piping)
    seat = _blender_spawn_box(
        obj_pose.object_id,
        _pt(0.0, seat_cy, seat_bot_z + pipe_h + 0.5 * core_seat_h),
        (outer_w, seat_d, core_seat_h),
        obj_pose.pass_index,
        cushion_rgb,
        rotation_z=yaw,
        roughness=0.82,
        material=cushion_mat,
    )
    _blender_apply_planar_box_uvs(seat, plane="xy")
    _blender_apply_box_bevel(seat, width=0.014, segments=3)

    # 2. Walnut top crest rail resting cleanly ON TOP of rear stiles (z in [crest_bot_z, z0 + h], grain along X!)
    backrest = _blender_spawn_box(
        f"{obj_pose.object_id}_backrest",
        _pt(0.0, -leg_y, crest_bot_z + 0.5 * crest_h),
        (outer_w, leg_t, crest_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    _blender_apply_metric_uv_layer(
        backrest, grain_axis=(1.0, 0.0, 0.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_crest"
    )
    _blender_apply_box_bevel(backrest, width=0.005, segments=3)

    # 3. Front seat apron rail tenoned strictly BETWEEN front legs (grain along X!)
    front_edge = _blender_spawn_box(
        f"{obj_pose.object_id}_front_edge",
        _pt(0.0, leg_y, seat_bot_z - 0.5 * rail_h),
        (inner_w, leg_t, rail_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    _blender_apply_metric_uv_layer(
        front_edge, grain_axis=(1.0, 0.0, 0.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_front_rail"
    )
    _blender_apply_box_bevel(front_edge, width=0.0035, segments=2)

    # 4-7. 2 front walnut legs + 2 rear walnut stiles flush on z0 (grain along Z!)
    leg_fl = _blender_spawn_box(
        f"{obj_pose.object_id}_leg_fl",
        _pt(-leg_x, leg_y, z0 + 0.5 * front_leg_h),
        (leg_t, leg_t, front_leg_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    leg_fr = _blender_spawn_box(
        f"{obj_pose.object_id}_leg_fr",
        _pt(leg_x, leg_y, z0 + 0.5 * front_leg_h),
        (leg_t, leg_t, front_leg_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    leg_bl = _blender_spawn_box(
        f"{obj_pose.object_id}_leg_bl",
        _pt(-leg_x, -leg_y, z0 + 0.5 * rear_stile_h),
        (leg_t, leg_t, rear_stile_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    leg_br = _blender_spawn_box(
        f"{obj_pose.object_id}_leg_br",
        _pt(leg_x, -leg_y, z0 + 0.5 * rear_stile_h),
        (leg_t, leg_t, rear_stile_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    for l_tag, lg in (("fl", leg_fl), ("fr", leg_fr), ("bl", leg_bl), ("br", leg_br)):
        _blender_apply_metric_uv_layer(
            lg, grain_axis=(0.0, 0.0, 1.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_leg_{l_tag}"
        )
        _blender_apply_box_bevel(lg, width=0.004, segments=2)

    # 8-11. Lower backrest rail (grain along X) + 3 vertical walnut slats (grain along Z)
    back_low_h = 0.040
    back_low_z = z0 + 0.57 * h
    back_rail_low = _blender_spawn_box(
        f"{obj_pose.object_id}_back_rail_low",
        _pt(0.0, -leg_y, back_low_z),
        (inner_w, 0.028, back_low_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    _blender_apply_metric_uv_layer(
        back_rail_low, grain_axis=(1.0, 0.0, 0.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_back_low"
    )
    _blender_apply_box_bevel(back_rail_low, width=0.0025, segments=2)
    slat_z0 = back_low_z + 0.5 * back_low_h
    slat_z1 = crest_bot_z
    slat_h = max(0.06, slat_z1 - slat_z0)
    slats = []
    for s_idx, sx_frac in enumerate((-0.22, 0.0, 0.22)):
        slat = _blender_spawn_box(
            f"{obj_pose.object_id}_back_slat_{s_idx}",
            _pt(sx_frac * w, -leg_y, slat_z0 + 0.5 * slat_h),
            (0.052, 0.018, slat_h),
            obj_pose.pass_index,
            walnut_rgb,
            rotation_z=yaw,
            roughness=0.55,
            material=wood_mat,
        )
        _blender_apply_metric_uv_layer(
            slat, grain_axis=(0.0, 0.0, 1.0), repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_slat_{s_idx}"
        )
        _blender_apply_box_bevel(slat, width=0.003, segments=2)
        slats.append(slat)

    # 12-15. 2 walnut armrests (grain along Y!) + 2 vertical front support posts (grain along Z!)
    arm_z = z0 + 0.68 * h
    arm_h = 0.030
    arm_bot_z = arm_z - 0.5 * arm_h
    arm_y_min = -leg_y + 0.5 * leg_t
    arm_y_max = leg_y + 0.5 * leg_t
    arm_d = max(0.14, arm_y_max - arm_y_min)
    arm_cy = 0.5 * (arm_y_min + arm_y_max)
    arm_right = _blender_spawn_box(
        f"{obj_pose.object_id}_arm_right",
        _pt(leg_x, arm_cy, arm_z),
        (leg_t, arm_d, arm_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    arm_left = _blender_spawn_box(
        f"{obj_pose.object_id}_arm_left",
        _pt(-leg_x, arm_cy, arm_z),
        (leg_t, arm_d, arm_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    post_h = max(0.06, arm_bot_z - seat_top_z)
    arm_post_r = _blender_spawn_box(
        f"{obj_pose.object_id}_arm_post_r",
        _pt(leg_x, leg_y - 0.02, seat_top_z + 0.5 * post_h),
        (0.028, 0.028, post_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    arm_post_l = _blender_spawn_box(
        f"{obj_pose.object_id}_arm_post_l",
        _pt(-leg_x, leg_y - 0.02, seat_top_z + 0.5 * post_h),
        (0.028, 0.028, post_h),
        obj_pose.pass_index,
        walnut_rgb,
        rotation_z=yaw,
        roughness=0.55,
        material=wood_mat,
    )
    for a_tag, ap_obj, a_axis in (
        ("arm_r", arm_right, (0.0, 1.0, 0.0)),
        ("arm_l", arm_left, (0.0, 1.0, 0.0)),
        ("post_r", arm_post_r, (0.0, 0.0, 1.0)),
        ("post_l", arm_post_l, (0.0, 0.0, 1.0)),
    ):
        _blender_apply_metric_uv_layer(
            ap_obj, grain_axis=a_axis, repeat_size_m=wood_rep, seed_key=f"{obj_pose.object_id}_{a_tag}"
        )
        _blender_apply_box_bevel(ap_obj, width=0.004, segments=2)

    return [
        seat,
        seat_piping,
        backrest,
        front_edge,
        leg_fl,
        leg_fr,
        leg_bl,
        leg_br,
        back_rail_low,
        *slats,
        arm_right,
        arm_left,
        arm_post_r,
        arm_post_l,
    ]


def _blender_spawn_planter(
    obj_pose: ObjectPose3D,
    *,
    texture_cache_dir: Path | None = None,
    partition: str = "train",
) -> list[Any]:
    """Spawn a textured weathered-limestone planter trough with recessed rim, dark soil bed & base plinth (#338)."""
    cx, cy, cz = obj_pose.position_world
    w, d, h = obj_pose.width_m, obj_pose.depth_m, obj_pose.height_m
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    yaw_z = _horizontal_forward_and_yaw(obj_pose.forward_world)[4] if obj_pose.has_intrinsic_front else 0.0
    stone_rgb = (0.44, 0.42, 0.38)
    trim_rgb = (0.16, 0.14, 0.12)
    soil_rgb = (0.045, 0.032, 0.022)
    stone_mat: Any = None
    trim_mat: Any = None
    soil_mat: Any = None
    if bpy is not None:
        if hasattr(getattr(bpy, "data", None), "images"):
            c_dir = texture_cache_dir if texture_cache_dir is not None else _shared_prop_texture_cache_dir()
            st_seed = int(hashlib.sha256(f"{partition}:outdoor_stucco".encode()).hexdigest()[:8], 16)
            st_png = generate_outdoor_stucco_wall_png(
                c_dir / f"outdoor_stucco_{partition}_{TEX_GEN_VERSION}_512.png", seed=st_seed
            )
            stone_mat = _blender_make_textured_image_material(
                f"mat_{obj_pose.object_id}_stone",
                st_png,
                stone_rgb,
                roughness=0.86,
                specular_ior_level=0.32,
                coat_weight=0.0,
                bump_strength=0.28,
                bump_distance=0.0012,
            )
        else:
            stone_mat = _blender_make_material(f"mat_{obj_pose.object_id}_stone", stone_rgb, roughness=0.86)
        trim_mat = _blender_make_material(
            f"mat_{obj_pose.object_id}_trim", trim_rgb, roughness=0.68, specular_ior_level=0.42
        )
        soil_mat = _blender_make_material(
            f"mat_{obj_pose.object_id}_soil", soil_rgb, roughness=0.95, specular_ior_level=0.16
        )
    plinth_h = min(0.022, 0.08 * h)
    rim_h = min(0.028, 0.10 * h)
    wall_t = min(0.018, 0.22 * min(w, d))
    body_h = max(0.04, h - plinth_h - rim_h)
    parts: list[Any] = []
    plinth = _blender_spawn_box(
        f"{obj_pose.object_id}_plinth",
        (cx, cy, z0 + 0.5 * plinth_h),
        (max(0.02, w - 0.008), max(0.02, d - 0.008), plinth_h),
        obj_pose.pass_index,
        trim_rgb,
        rotation_z=yaw_z,
        roughness=0.68,
        material=trim_mat,
    )
    _blender_apply_box_bevel(plinth, width=0.002, segments=1)
    parts.append(plinth)
    body = _blender_spawn_box(
        obj_pose.object_id,
        (cx, cy, z0 + plinth_h + 0.5 * body_h),
        (w, d, body_h),
        obj_pose.pass_index,
        stone_rgb,
        rotation_z=yaw_z,
        roughness=0.86,
        material=stone_mat,
    )
    _blender_apply_planar_box_uvs(body, plane="xz")
    _blender_apply_box_bevel(body, width=0.004, segments=2)
    parts.append(body)
    rim_zc = z0 + plinth_h + body_h + 0.5 * rim_h
    inner_d = max(0.01, d - 2.0 * wall_t)
    inner_w = max(0.01, w - 2.0 * wall_t)
    for r_tag, r_off, r_ext in (
        ("rim_f", (0.0, -0.5 * (d - wall_t), 0.0), (w, wall_t, rim_h)),
        ("rim_b", (0.0, 0.5 * (d - wall_t), 0.0), (w, wall_t, rim_h)),
        ("rim_l", (-0.5 * (w - wall_t), 0.0, 0.0), (wall_t, inner_d, rim_h)),
        ("rim_r", (0.5 * (w - wall_t), 0.0, 0.0), (wall_t, inner_d, rim_h)),
    ):
        rp = _blender_spawn_box(
            f"{obj_pose.object_id}_{r_tag}",
            (cx + r_off[0], cy + r_off[1], rim_zc),
            r_ext,
            obj_pose.pass_index,
            stone_rgb,
            rotation_z=yaw_z,
            roughness=0.84,
            material=stone_mat,
        )
        _blender_apply_planar_box_uvs(rp, plane="xz")
        _blender_apply_box_bevel(rp, width=0.0025, segments=2)
        parts.append(rp)
    soil = _blender_spawn_box(
        f"{obj_pose.object_id}_soil",
        (cx, cy, z0 + plinth_h + body_h + 0.25 * rim_h),
        (inner_w, inner_d, 0.5 * rim_h),
        obj_pose.pass_index,
        soil_rgb,
        rotation_z=yaw_z,
        roughness=0.95,
        material=soil_mat,
    )
    _blender_apply_scale(soil)
    parts.append(soil)
    return parts


def _blender_spawn_object(
    obj: ObjectPose3D,
    *,
    allow_procedural_fallback: bool = False,
    measured_bounds_out: dict[str, AABB3D] | None = None,
    surface_textures: dict[str, dict[str, Any]] | None = None,
    texture_cache_dir: Path | None = None,
    partition: str = "train",
) -> list[Any]:
    """Dispatch an ObjectPose3D: real glTF/GLB PBR mesh first (fail-closed unless opt-in), grounded procedural otherwise."""
    if obj.mesh_local_path:
        gltf_parts = _blender_spawn_gltf_asset(
            obj,
            allow_procedural_fallback=allow_procedural_fallback,
            measured_bounds_out=measured_bounds_out,
        )
        if gltf_parts is not None:
            return gltf_parts

    if obj.category == "person" and obj.has_intrinsic_front:
        parts = _blender_spawn_articulated_torso(obj)
    elif obj.category == "chair" and obj.has_intrinsic_front:
        parts = _blender_spawn_oriented_chair(
            obj,
            surface_textures=surface_textures,
            allow_procedural_fallback=allow_procedural_fallback,
            texture_cache_dir=texture_cache_dir,
            partition=partition,
        )
    elif obj.category == "planter":
        parts = _blender_spawn_planter(
            obj,
            texture_cache_dir=texture_cache_dir,
            partition=partition,
        )
    elif obj.category == "opaque_box":
        parts = _blender_spawn_opaque_enclosure(
            obj,
            surface_textures=surface_textures,
            allow_procedural_fallback=allow_procedural_fallback,
        )
    elif obj.category == "open_top_box":
        parts = _blender_spawn_open_enclosure(
            obj,
            open_face="top",
            surface_textures=surface_textures,
            allow_procedural_fallback=allow_procedural_fallback,
        )
    elif obj.category == "open_back_box":
        parts = _blender_spawn_open_enclosure(
            obj,
            open_face="back",
            surface_textures=surface_textures,
            allow_procedural_fallback=allow_procedural_fallback,
        )
    elif obj.category == "desk_divider":
        parts = _blender_spawn_desk_divider(
            obj,
            surface_textures=surface_textures,
            allow_procedural_fallback=allow_procedural_fallback,
            texture_cache_dir=texture_cache_dir,
            partition=partition,
        )
    elif obj.category == "side_cabinet":
        parts = _blender_spawn_side_cabinet(
            obj,
            surface_textures=surface_textures,
            allow_procedural_fallback=allow_procedural_fallback,
            texture_cache_dir=texture_cache_dir,
            partition=partition,
        )
    elif obj.category == "booth_flank":
        parts = _blender_spawn_booth_flank(
            obj,
            surface_textures=surface_textures,
            allow_procedural_fallback=allow_procedural_fallback,
            texture_cache_dir=texture_cache_dir,
            partition=partition,
        )
    elif obj.category == "mug":
        parts = _blender_spawn_mug(obj)
    elif obj.category == "bottle":
        parts = _blender_spawn_bottle(obj)
    elif obj.category == "stapler":
        parts = _blender_spawn_stapler(obj)
    elif obj.category == "monitor":
        parts = _blender_spawn_monitor(
            obj,
            surface_textures=surface_textures,
            allow_procedural_fallback=allow_procedural_fallback,
            texture_cache_dir=texture_cache_dir,
            partition=partition,
        )
    elif obj.category == "desk_lamp":
        parts = _blender_spawn_lamp(obj)
    elif obj.category == "plant":
        parts = _blender_spawn_plant(obj)
    elif obj.category in ("desk", "table"):
        parts = _blender_spawn_desk(
            obj,
            surface_textures=surface_textures,
            allow_procedural_fallback=allow_procedural_fallback,
        )
    else:
        yaw_z = _horizontal_forward_and_yaw(obj.forward_world)[4] if obj.has_intrinsic_front else 0.0
        parts = [
            _blender_spawn_box(
                obj.object_id,
                obj.position_world,
                (obj.width_m, obj.depth_m, obj.height_m),
                obj.pass_index,
                obj.color_rgb,
                rotation_z=yaw_z,
                roughness=0.72,
            )
        ]

    # Grounding parity for procedural assemblies in real Blender (assert 0.0 <= min_world_z - support_z <= 0.0001 m).
    if hasattr(bpy.context, "evaluated_depsgraph_get") and obj.category not in ("desk", "table"):
        support_z = (
            float(obj.support_surface_z)
            if obj.support_surface_z is not None
            else float(obj.position_world[2] - 0.5 * obj.height_m)
        )
        root_parts = [p for p in parts if getattr(p, "parent", None) is None]
        measured_box = _ground_object_group_to_support(
            root_parts,
            parts,
            support_z,
            object_id=obj.object_id,
            check_stability=False,
        )
        if measured_bounds_out is not None:
            measured_bounds_out[obj.object_id] = measured_box
    return parts


_CONTAINMENT_RAY_DIRS: tuple[tuple[float, float, float], ...] = (
    (0.37139068, 0.55708601, 0.74278135),
    (-0.37139068, -0.55708601, -0.74278135),
    (0.80178373, -0.53452248, 0.26726124),
    (-0.80178373, 0.53452248, -0.26726124),
    (-0.21821789, 0.43643578, -0.87287156),
    (0.21821789, -0.43643578, 0.87287156),
)


def _bvh_point_inside_mesh(bvh: Any, point_world: tuple[float, float, float]) -> bool:
    """Test strict watertight containment via 6 opposing non-axis-aligned ray directions (all 6 must hit oddly)."""
    for dir_tuple in _CONTAINMENT_RAY_DIRS:
        origin: Any = Vector(point_world) if Vector is not None else np.asarray(point_world, dtype=np.float64)
        direction: Any = Vector(dir_tuple) if Vector is not None else np.asarray(dir_tuple, dtype=np.float64)
        hits = 0
        for _ in range(32):
            loc, _norm, _idx, _dist = bvh.ray_cast(origin, direction)
            if loc is None:
                break
            hits += 1
            origin = loc + direction * 1.0e-4
        # Point strictly inside a watertight mesh must hit >= 1 face in EVERY direction with odd parity;
        # open-bottom scanned meshes or single-sided leaf cards escape with hits == 0 along at least one ray!
        if hits == 0 or (hits % 2) == 0:
            return False
    return True


def _verify_scene_evaluated_physics(
    spawned_groups: list[tuple[ObjectPose3D, list[Any]]],
    wall_objs: list[Any],
    *,
    max_tris: int = MAX_SCENE_TRIS,
    extra_collider_groups: list[tuple[str, list[Any]]] | None = None,
) -> dict[str, Any]:
    """Verify evaluated triangle budget (`<= 25,000`), unique pass IDs, and zero distinct-object mesh penetrations."""
    # 1. Unique positive pass_index across all distinct scene objects
    seen_passes: dict[int, str] = {}
    all_meshes: list[Any] = list(wall_objs)
    for obj_pose, parts in spawned_groups:
        if obj_pose.pass_index <= 0:
            raise ValueError(f"Non-positive pass_index={obj_pose.pass_index} on {obj_pose.object_id!r}")
        if obj_pose.pass_index in seen_passes:
            raise ValueError(
                f"Duplicate pass_index={obj_pose.pass_index} shared by "
                f"{seen_passes[obj_pose.pass_index]!r} and {obj_pose.object_id!r}"
            )
        seen_passes[obj_pose.pass_index] = obj_pose.object_id
        all_meshes.extend(parts)

    # 2. Sum evaluated `loop_triangles` across ALL scene mesh instances (aligned strictly <= 24,999 with declared budget!)
    total_eval_tris = _evaluated_loop_triangles(all_meshes)
    if total_eval_tris >= max_tris:
        raise ValueError(f"Evaluated scene triangle budget exceeded: {total_eval_tris} >= {max_tris}")

    # 3. Evaluated-mesh distinct-object penetration check (AABB shortlist -> BVH overlap + containment).
    penetrations: list[str] = []
    if hasattr(bpy.context, "evaluated_depsgraph_get") and BVHTree is not None:
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        # Expand hollow enclosures into per-wall collider units so an interior target isn't blocked by outer cavity!
        collider_units: list[tuple[str, Any, AABB3D]] = []
        for obj_pose, parts in spawned_groups:
            if obj_pose.category in ("desk", "table"):
                continue
            for mo in parts:
                if getattr(mo, "type", "") != "MESH":
                    continue
                verts = _evaluated_world_vertices([mo])
                if verts.shape[0] == 0:
                    continue
                bmin, bmax = verts.min(axis=0), verts.max(axis=0)
                box = AABB3D(
                    float(bmin[0]),
                    float(bmin[1]),
                    float(bmin[2]),
                    float(bmax[0]),
                    float(bmax[1]),
                    float(bmax[2]),
                )
                collider_units.append((obj_pose.object_id, mo, box))
        for group_id, g_parts in extra_collider_groups or ():
            for mo in g_parts:
                if getattr(mo, "type", "") != "MESH":
                    continue
                verts = _evaluated_world_vertices([mo])
                if verts.shape[0] == 0:
                    continue
                bmin, bmax = verts.min(axis=0), verts.max(axis=0)
                box = AABB3D(
                    float(bmin[0]),
                    float(bmin[1]),
                    float(bmin[2]),
                    float(bmax[0]),
                    float(bmax[1]),
                    float(bmax[2]),
                )
                collider_units.append((group_id, mo, box))

        bvh_cache: dict[int, Any] = {}

        def _get_world_bvh(mo: Any) -> Any:
            key = id(mo)
            if key not in bvh_cache:
                eval_obj = mo.evaluated_get(depsgraph)
                mesh = eval_obj.to_mesh()
                try:
                    mesh.calc_loop_triangles()
                    mw = eval_obj.matrix_world
                    world_verts = [mw @ v.co for v in mesh.vertices]
                    polys = [tuple(lt.vertices) for lt in mesh.loop_triangles]
                    bvh_cache[key] = (BVHTree.FromPolygons(world_verts, polys, all_triangles=True), world_verts)
                finally:
                    eval_obj.to_mesh_clear()
            return bvh_cache[key]

        n_units = len(collider_units)
        for i in range(n_units):
            oid_a, mo_a, box_a = collider_units[i]
            for j in range(i + 1, n_units):
                oid_b, mo_b, box_b = collider_units[j]
                if oid_a == oid_b:
                    continue  # Exempt intra-assembly subparts
                # Shortlist via world AABB overlap with 1.0 mm tolerance (ignores flush resting contact!)
                if not box_a.intersects(box_b, eps=1.0e-3):
                    continue
                bvh_a, verts_a = _get_world_bvh(mo_a)
                bvh_b, verts_b = _get_world_bvh(mo_b)
                if bvh_a.overlap(bvh_b):
                    penetrations.append(f"{oid_a}<->{oid_b}(bvh_overlap)")
                else:
                    pt_a = (float(verts_a[0][0]), float(verts_a[0][1]), float(verts_a[0][2])) if verts_a else None
                    pt_b = (float(verts_b[0][0]), float(verts_b[0][1]), float(verts_b[0][2])) if verts_b else None
                    a_in_b = (
                        pt_a is not None
                        and box_b.contains_point(pt_a, margin=1.0e-3)
                        and _bvh_point_inside_mesh(bvh_b, pt_a)
                    )
                    b_in_a = (
                        pt_b is not None
                        and box_a.contains_point(pt_b, margin=1.0e-3)
                        and _bvh_point_inside_mesh(bvh_a, pt_b)
                    )
                    if a_in_b or b_in_a:
                        penetrations.append(f"{oid_a}<->{oid_b}(containment)")

    if penetrations:
        raise ValueError(f"Evaluated mesh penetration detected: {', '.join(penetrations[:5])}")

    return {
        "evaluated_tri_count": total_eval_tris,
        "unique_pass_indices": len(seen_passes),
        "penetration_count": 0,
    }


def indoor_window_side_for_scene(seed: int, family_id: str) -> float:
    """Choose indoor key-window side (-1.0 left wall, +1.0 right wall) strictly from (seed, family_id).

    NEVER conditioned on target position or hidden_archetype (`side_blocker_left` vs `side_blocker_right`) so
    window-casing trim and key lighting have ZERO correlation with target side or `Next` action (#201)!
    """
    digest = hashlib.sha256(f"{seed}:{family_id}".encode()).digest()
    return -1.0 if (digest[0] & 1) == 0 else 1.0


# P1 Photorealism + Zero-Leak Finite-Aperture Indoor Lighting Rig (#224, Codex Max geometrically verified):
#   - DirectDaylightKey: 0.16 x 0.10 m front-window opening at (s*0.12, -1.80, 1.65) aimed at (0, 0, 0.75)
#     (azimuth s*3.81 deg, elevation 26.51 deg, 70 W, spread 100 deg, RGB (1.0, 0.96, 0.90)).
#   - CeilingBounce: 0.85 x 0.45 m broad upward ceiling bounce at (s*1.10, -0.50, 2.12) aimed UPWARD (+Z),
#     110 W, spread 100 deg, RGB (0.90, 0.95, 1.0). Old downward 55 W / 14 W fills removed!
#   - Indoor Exposure: -0.35 EV (sRGB, AgX - Base Contrast, gamma=1.0).
INDOOR_DIRECT_KEY_SIZE_X_M = 0.16
INDOOR_DIRECT_KEY_SIZE_Y_M = 0.10
INDOOR_DIRECT_KEY_POS_ABS_X_M = 0.12
INDOOR_DIRECT_KEY_POS_Y_M = -1.80
INDOOR_DIRECT_KEY_POS_Z_M = 1.65
INDOOR_DIRECT_KEY_AIM_WORLD: tuple[float, float, float] = (0.0, 0.0, 0.75)
INDOOR_DIRECT_KEY_ENERGY_W = 40.0
INDOOR_DIRECT_KEY_SPREAD_DEG = 100.0
INDOOR_DIRECT_KEY_COLOR_RGB: tuple[float, float, float] = (1.0, 0.96, 0.90)

INDOOR_CEILING_BOUNCE_SIZE_X_M = 0.85
INDOOR_CEILING_BOUNCE_SIZE_Y_M = 0.45
INDOOR_CEILING_BOUNCE_POS_ABS_X_M = 1.10
INDOOR_CEILING_BOUNCE_POS_Y_M = -0.50
INDOOR_CEILING_BOUNCE_POS_Z_M = 2.12
INDOOR_CEILING_BOUNCE_ENERGY_W = 82.0
INDOOR_CEILING_BOUNCE_SPREAD_DEG = 100.0
INDOOR_CEILING_BOUNCE_COLOR_RGB: tuple[float, float, float] = (0.90, 0.95, 1.0)
INDOOR_OPPOSITE_BOUNCE_ENERGY_W = 52.0
INDOOR_EXPOSURE_EV = -0.28


def indoor_direct_key_basis_and_corners(
    window_side: float = -1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, ...]]:
    """Return `(key_pos, x_ax, y_ax, z_ax, corners_4)` for the P1 rectangular front-window direct daylight key."""
    s = -1.0 if float(window_side) < 0.0 else 1.0
    key_pos = np.array(
        [s * INDOOR_DIRECT_KEY_POS_ABS_X_M, INDOOR_DIRECT_KEY_POS_Y_M, INDOOR_DIRECT_KEY_POS_Z_M],
        dtype=np.float64,
    )
    desk_aim = np.array(INDOOR_DIRECT_KEY_AIM_WORLD, dtype=np.float64)
    aim_dir = desk_aim - key_pos
    aim_dir = aim_dir / max(float(np.linalg.norm(aim_dir)), 1.0e-9)
    # Blender AREA lights emit along local -Z -> local +Z = -aim_dir
    z_ax = -aim_dir
    w_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_ax = np.cross(w_up, z_ax)
    x_ax = x_ax / max(float(np.linalg.norm(x_ax)), 1.0e-9)
    y_ax = np.cross(z_ax, x_ax)
    hx = 0.5 * INDOOR_DIRECT_KEY_SIZE_X_M
    hy = 0.5 * INDOOR_DIRECT_KEY_SIZE_Y_M
    corners = tuple(key_pos + sx * hx * x_ax + sy * hy * y_ax for sx in (-1.0, 1.0) for sy in (-1.0, 1.0))
    return key_pos, x_ax, y_ax, z_ax, corners


def _occluder_direct_key_plane_specs(
    obj_pose: ObjectPose3D,
    *,
    bevel_erosion_m: float = 0.002,
) -> list[tuple[float, float, float, float, float]]:
    """Return eroded continuous opaque `(y_plane, x_min, x_max, z_min, z_max)` plane rectangles for an occluder.

    For the stepped monitor assembly (`category == 'monitor'`), returns the exact bezel, rear dock/neck, and
    riser-back depth planes so every seam transition and bevel inset is rigorously checked before beauty rendering.
    """
    e = max(0.0, float(bevel_erosion_m))
    cx, cy, cz = obj_pose.position_world
    w, d, h = float(obj_pose.width_m), float(obj_pose.depth_m), float(obj_pose.height_m)
    z0 = float(obj_pose.support_surface_z) if obj_pose.support_surface_z is not None else (cz - 0.5 * h)
    x0 = cx - 0.5 * w + e
    x1 = cx + 0.5 * w - e
    if x1 <= x0:
        return []
    if obj_pose.category == "monitor":
        riser_h = 0.24 * h
        neck_h = min(0.0684, 0.18 * h)
        z_panel_bot = z0 + riser_h + neck_h
        bezel_d = min(0.024, d * 0.45)
        cubby_t = min(0.012, 0.16 * min(w, d))
        dock_d = _monitor_soundbar_depth_m(d)
        y_bezel_back = cy + 0.5 * bezel_d
        y_dock_front = cy + 0.5 * d - dock_d
        y_riser_back = cy + 0.5 * d - 0.5 * cubby_t
        return [
            (y_bezel_back, x0, x1, z_panel_bot, z0 + h - e),
            (y_dock_front, x0, x1, z0, z_panel_bot),
            (y_riser_back, x0, x1, z0, z_panel_bot),
        ]
    if obj_pose.category == "open_top_box":
        # For a target inside the cavity only the front wall intercepts the window rays.
        front = open_enclosure_wall_boxes(obj_pose.aabb(), open_face="top", wall_thickness=ENCLOSURE_WALL_THICKNESS_M)[
            1
        ]
        return [(front.y_max - 0.003, x0 + 0.004, x1 - 0.004, front.z_min + e, front.z_max - 0.003)]
    # Continuous single-piece opaque blockers (desk_divider, side_cabinet solid back, crates, planter)
    y_mid = cy + 0.5 * d - min(0.008, 0.25 * d)
    return [(y_mid, x0, x1, z0, z0 + h - e)]


def check_finite_aperture_direct_key_coverage(
    target_box: AABB3D,
    occluder_objs: tuple[ObjectPose3D, ...] | list[ObjectPose3D],
    *,
    window_signs: tuple[float, ...] = (-1.0, 1.0),
    bevel_erosion_m: float = 0.002,
    tolerance_m: float = 0.0,
) -> tuple[bool, float, dict[str, Any]]:
    """Pre-beauty finite-aperture direct-key coverage screen (Codex Max Section 3, #224).

    Intersects ALL 4 × 8 = 32 segments from the rectangular direct-key aperture corners `L` to the 8
    conservative corners of `target_box` (`T`) onto each continuous opaque occluder assembly's intervening
    depth plane(s) `y = b` (including the stepped monitor's bezel, neck/dock, and riser-back planes with
    `bevel_erosion_m` inset). Passes iff for EVERY mirror sign in `window_signs` (default BOTH `-1.0` and
    `+1.0` for zero light-side selection confound!), ONE SINGLE continuous opaque occluder assembly blocks
    the entire convex cross-section of all 32 corner-to-corner rays.
    """
    t_box = target_box.expanded(tolerance_m) if tolerance_m > 0.0 else target_box
    t_corners = tuple(
        np.array([tx, ty, tz], dtype=np.float64)
        for tx in (t_box.x_min, t_box.x_max)
        for ty in (t_box.y_min, t_box.y_max)
        for tz in (t_box.z_min, t_box.z_max)
    )
    solid_occluders = [o for o in occluder_objs if o.is_occluder]
    if not solid_occluders:
        return False, -1.0, {"reason": "no_occluders"}

    worst_margin_global = float("inf")
    per_sign_details: dict[str, Any] = {}

    for sign in window_signs:
        _, _, _, _, l_corners = indoor_direct_key_basis_and_corners(sign)
        best_sign_margin = -float("inf")
        best_occ_id: str | None = None

        for occ in solid_occluders:
            planes = _occluder_direct_key_plane_specs(occ, bevel_erosion_m=bevel_erosion_m)
            if not planes:
                continue

            if occ.category == "monitor" and len(planes) == 3:
                y_bezel, x0, x1, z_panel_bot, z_top = planes[0]
                y_dock, _, _, z_bot, _ = planes[1]
                y_riser, _, _, _, _ = planes[2]
                # Require the entire target box to lie strictly behind the monitor depth planes
                if any(tc[1] <= y_riser + 1.0e-5 for tc in t_corners):
                    continue
                if any(lc[1] >= y_bezel - 1.0e-5 for lc in l_corners):
                    continue

                occ_margin = float("inf")
                for lc in l_corners:
                    for tc in t_corners:
                        dy_seg = float(tc[1] - lc[1])
                        if dy_seg <= 1.0e-6:
                            occ_margin = -1.0
                            break
                        tb = (y_bezel - float(lc[1])) / dy_seg
                        xb = float(lc[0]) + tb * float(tc[0] - lc[0])
                        zb = float(lc[2]) + tb * float(tc[2] - lc[2])
                        # Check bezel lateral + top clearance and seam transition into continuous dock/riser back!
                        td = (y_dock - float(lc[1])) / dy_seg
                        xd = float(lc[0]) + td * float(tc[0] - lc[0])
                        tr = (y_riser - float(lc[1])) / dy_seg
                        xr = float(lc[0]) + tr * float(tc[0] - lc[0])
                        zr = float(lc[2]) + tr * float(tc[2] - lc[2])

                        # By convexity of L x T on parallel planes:
                        # - Every ray must stay below bezel top `z_top` at `y_bezel` and above desk `z_bot` at `y_riser`.
                        # - Every ray passing through the bezel band checks `xb in [x0, x1]`.
                        # - Every ray passing below `z_panel_bot` (or near the stepped seam) checks `xd, xr in [x0, x1]`.
                        # Checking `xb, xd, xr in [x0, x1]` conservatively guarantees zero seam/edge leaks across the
                        # ENTIRE continuous convex bundle L x T!
                        m_lat = min(xb - x0, x1 - xb, xd - x0, x1 - xd, xr - x0, x1 - xr)
                        m_vert = min(z_top - zb, zr - z_bot)
                        occ_margin = min(occ_margin, m_lat, m_vert)
                    if occ_margin < 0.0:
                        break
            else:
                y_pl, x0, x1, z_bot, z_top = planes[0]
                if any(tc[1] <= y_pl + 1.0e-5 for tc in t_corners):
                    continue
                if any(lc[1] >= y_pl - 1.0e-5 for lc in l_corners):
                    continue
                occ_margin = float("inf")
                for lc in l_corners:
                    for tc in t_corners:
                        dy_seg = float(tc[1] - lc[1])
                        if dy_seg <= 1.0e-6:
                            occ_margin = -1.0
                            break
                        tp = (y_pl - float(lc[1])) / dy_seg
                        xp = float(lc[0]) + tp * float(tc[0] - lc[0])
                        zp = float(lc[2]) + tp * float(tc[2] - lc[2])
                        m_seg = min(xp - x0, x1 - xp, z_top - zp, zp - z_bot)
                        occ_margin = min(occ_margin, m_seg)
                    if occ_margin < 0.0:
                        break

            if occ_margin > best_sign_margin:
                best_sign_margin = occ_margin
                best_occ_id = occ.object_id

        per_sign_details[f"s={sign:+.0f}"] = {
            "passed": best_sign_margin >= 0.0,
            "margin_m": round(best_sign_margin, 5) if math.isfinite(best_sign_margin) else -1.0,
            "occluder_id": best_occ_id,
        }
        worst_margin_global = min(worst_margin_global, best_sign_margin)

    passed_all = math.isfinite(worst_margin_global) and worst_margin_global >= 0.0
    return (
        passed_all,
        round(worst_margin_global, 5) if math.isfinite(worst_margin_global) else -1.0,
        per_sign_details,
    )


def _spawn_cubby_shelf_light(scene: Any, box: AABB3D) -> None:
    """Recess a gentle wide-spread ambient strip under the lid at the open rear edge (avoids harsh radial hotspot)."""
    lamp = bpy.data.lights.new(name="CubbyShelfLight", type="AREA")
    lamp.shape = "RECTANGLE"
    max_inner_w = max(0.04, box.extents[0] - 2.0 * ENCLOSURE_WALL_THICKNESS_M - 0.012)
    lamp.size = min(box.extents[0] * 0.88, max_inner_w)
    lamp.size_y = CUBBY_LIGHT_DEPTH_M
    lamp.energy = CUBBY_LIGHT_ENERGY_W
    # Aim -47 deg into the cubby with 92 deg full spread -> rear beam edge is -1 deg (inward), 0 mm direct rear spill,
    # while softer 0.18 W wide centered strip removes the bright interior wall patch without breaking Layer O (p4e #477).
    lamp.spread = math.radians(92)
    with contextlib.suppress(AttributeError, TypeError):
        lamp.color = (1.0, 0.96, 0.90)
    obj = bpy.data.objects.new(lamp.name, lamp)
    scene.collection.objects.link(obj)
    obj.location = _cubby_shelf_light_position(box)
    obj.rotation_euler = (math.radians(-47), 0.0, 0.0)


def _spawn_indoor_study_lights(scene: Any, *, window_side: float = -1.0) -> None:
    """Spawn P1 finite-aperture front-window daylight key (70 W) + upward ceiling bounce (110 W)."""
    s = -1.0 if float(window_side) < 0.0 else 1.0
    # 1. Direct Daylight Key (partly open front-window blind): 0.16 x 0.10 m at (s*0.12, -1.80, 1.65) -> (0, 0, 0.75)
    win_key = bpy.data.lights.new(name="SideWindowKey", type="AREA")
    if hasattr(win_key, "shape"):
        win_key.shape = "RECTANGLE"
    win_key.size = INDOOR_DIRECT_KEY_SIZE_X_M
    if hasattr(win_key, "size_y"):
        win_key.size_y = INDOOR_DIRECT_KEY_SIZE_Y_M
    win_key.energy = INDOOR_DIRECT_KEY_ENERGY_W
    if hasattr(win_key, "color"):
        win_key.color = INDOOR_DIRECT_KEY_COLOR_RGB
    if hasattr(win_key, "spread"):
        with contextlib.suppress(TypeError, ValueError):
            win_key.spread = math.radians(INDOOR_DIRECT_KEY_SPREAD_DEG)
    win_obj = bpy.data.objects.new("SideWindowKey", win_key)
    scene.collection.objects.link(win_obj)
    key_pos, x_ax, y_ax, z_ax, _ = indoor_direct_key_basis_and_corners(s)
    if Matrix is not None:
        win_obj.matrix_world = Matrix(
            [
                [float(x_ax[0]), float(y_ax[0]), float(z_ax[0]), float(key_pos[0])],
                [float(x_ax[1]), float(y_ax[1]), float(z_ax[1]), float(key_pos[1])],
                [float(x_ax[2]), float(y_ax[2]), float(z_ax[2]), float(key_pos[2])],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    else:
        win_obj.location = (float(key_pos[0]), float(key_pos[1]), float(key_pos[2]))

    # 2. Broad Upward Ceiling Bounce: 0.85 x 0.45 m, 110 W at (s*1.10, -0.50, 2.12), local -Z aimed UPWARD (+Z)!
    ceil_bounce = bpy.data.lights.new(name="CeilingBounce", type="AREA")
    if hasattr(ceil_bounce, "shape"):
        ceil_bounce.shape = "RECTANGLE"
    ceil_bounce.size = INDOOR_CEILING_BOUNCE_SIZE_X_M
    if hasattr(ceil_bounce, "size_y"):
        ceil_bounce.size_y = INDOOR_CEILING_BOUNCE_SIZE_Y_M
    ceil_bounce.energy = INDOOR_CEILING_BOUNCE_ENERGY_W
    if hasattr(ceil_bounce, "color"):
        ceil_bounce.color = INDOOR_CEILING_BOUNCE_COLOR_RGB
    if hasattr(ceil_bounce, "spread"):
        with contextlib.suppress(TypeError, ValueError):
            ceil_bounce.spread = math.radians(INDOOR_CEILING_BOUNCE_SPREAD_DEG)
    bounce_obj = bpy.data.objects.new("CeilingBounce", ceil_bounce)
    scene.collection.objects.link(bounce_obj)
    b_pos = (s * INDOOR_CEILING_BOUNCE_POS_ABS_X_M, INDOOR_CEILING_BOUNCE_POS_Y_M, INDOOR_CEILING_BOUNCE_POS_Z_M)
    if Matrix is not None:
        # Rotate 180 deg about X so local -Z points along world +Z (upward toward ceiling) with det=+1!
        bounce_obj.matrix_world = Matrix(
            [
                [1.0, 0.0, 0.0, float(b_pos[0])],
                [0.0, -1.0, 0.0, float(b_pos[1])],
                [0.0, 0.0, -1.0, float(b_pos[2])],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    else:
        bounce_obj.location = b_pos
        if hasattr(bounce_obj, "rotation_euler"):
            bounce_obj.rotation_euler = (math.pi, 0.0, 0.0)

    # 3. Uniform Opposite/Rear Upward Ceiling Bounce (#338): 100% identical across ALL sibling views & buckets,
    # aimed strictly UPWARD (+Z) into the matte plaster ceiling so direct-key shadow umbra stays clean while
    # lifting dim T2 rear-corner walls (~66 -> ~98 RGB) and softening harsh T3 rear-baseboard flash shadows!
    opp_bounce = bpy.data.lights.new(name="OppositeCeilingBounce", type="AREA")
    if hasattr(opp_bounce, "shape"):
        opp_bounce.shape = "RECTANGLE"
    opp_bounce.size = 1.20
    if hasattr(opp_bounce, "size_y"):
        opp_bounce.size_y = 0.85
    opp_bounce.energy = INDOOR_OPPOSITE_BOUNCE_ENERGY_W
    if hasattr(opp_bounce, "color"):
        opp_bounce.color = (0.98, 0.98, 1.00)
    if hasattr(opp_bounce, "spread"):
        with contextlib.suppress(TypeError, ValueError):
            opp_bounce.spread = math.radians(140.0)
    opp_obj = bpy.data.objects.new("OppositeCeilingBounce", opp_bounce)
    scene.collection.objects.link(opp_obj)
    opp_pos = (-s * 0.95, 0.18, 2.22)
    if Matrix is not None:
        opp_obj.matrix_world = Matrix(
            [
                [1.0, 0.0, 0.0, float(opp_pos[0])],
                [0.0, -1.0, 0.0, float(opp_pos[1])],
                [0.0, 0.0, -1.0, float(opp_pos[2])],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
    else:
        opp_obj.location = opp_pos
        if hasattr(opp_obj, "rotation_euler"):
            opp_obj.rotation_euler = (math.pi, 0.0, 0.0)


def _blender_setup_camera_and_lighting(
    scene: Any,
    cam_spec: CameraSpec,
    environment: EnvironmentKind,
    *,
    hdri_local_path: str | None = None,
    hdri_yaw_deg: float = 0.0,
    window_side: float = -1.0,
    allow_procedural_fallback: bool = False,
) -> Any:
    """Configure calibrated pinhole smartphone camera + Poly Haven 2K HDRI world backplate (fail-closed if missing)."""
    cam_data = bpy.data.cameras.new(name=cam_spec.view_id)
    cam_data.lens = cam_spec.focal_length_mm_eq
    cam_data.sensor_width = 36.0
    cam_dof = getattr(cam_data, "dof", None)
    if cam_dof is not None:
        cam_dof.use_dof = False
    cam_obj = bpy.data.objects.new(cam_spec.view_id, cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = cam_spec.position_world

    eye, fwd, right, up, _, _ = camera_basis(cam_spec)
    rot_cols = np.column_stack([right, up, -fwd])
    mat4 = Matrix(
        [
            [float(rot_cols[0, 0]), float(rot_cols[0, 1]), float(rot_cols[0, 2]), float(eye[0])],
            [float(rot_cols[1, 0]), float(rot_cols[1, 1]), float(rot_cols[1, 2]), float(eye[1])],
            [float(rot_cols[2, 0]), float(rot_cols[2, 1]), float(rot_cols[2, 2]), float(eye[2])],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    cam_obj.matrix_world = mat4
    scene.camera = cam_obj

    world = bpy.data.worlds.new("TRACEWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")

    view_settings = getattr(scene, "view_settings", None)
    if hdri_local_path and not Path(hdri_local_path).exists() and not allow_procedural_fallback:
        raise FileNotFoundError(f"Missing production HDRI environment file: {hdri_local_path!r}")
    if hdri_local_path is None and not allow_procedural_fallback:
        raise FileNotFoundError(
            "Missing production HDRI path (hdri_local_path=None) with procedural fallback disabled"
        )

    if hdri_local_path and Path(hdri_local_path).exists() and hasattr(nt.nodes, "new"):
        tex_coord = nt.nodes.new("ShaderNodeTexCoord")
        mapping = nt.nodes.new("ShaderNodeMapping")
        mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(hdri_yaw_deg))
        env_tex = nt.nodes.new("ShaderNodeTexEnvironment")
        env_tex.image = bpy.data.images.load(str(hdri_local_path), check_existing=True)
        nt.links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])
        nt.links.new(mapping.outputs["Vector"], env_tex.inputs["Vector"])
        nt.links.new(env_tex.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.45
        if view_settings is not None:
            view_settings.exposure = INDOOR_EXPOSURE_EV
        # p4c (#345): All scenes render inside crisp enclosed 2K PBR rooms with uniform soft daylight bounce!
        _spawn_indoor_study_lights(scene, window_side=window_side)
    elif environment == "outdoor":
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
        bg.inputs["Strength"].default_value = 0.30
        if view_settings is not None:
            view_settings.exposure = -0.60
    else:
        bg.inputs["Color"].default_value = (0.38, 0.37, 0.35, 1.0)
        bg.inputs["Strength"].default_value = 0.72
        if view_settings is not None:
            view_settings.exposure = INDOOR_EXPOSURE_EV
        _spawn_indoor_study_lights(scene, window_side=window_side)
    return cam_obj


def _blender_setup_pass_compositor(scene: Any, pass_dir: Path, *, write_passes: bool = True) -> None:
    """Wire RLayers -> Composite (mandatory so write_still writes real RGB!) and optional IndexOB+Depth EXR output."""
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    rl = tree.nodes.new("CompositorNodeRLayers")
    comp = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], comp.inputs["Image"])

    if write_passes:
        out_node = tree.nodes.new("CompositorNodeOutputFile")
        out_node.base_path = str(pass_dir)
        out_node.format.file_format = "OPEN_EXR"
        out_node.format.color_depth = "32"
        out_node.format.exr_codec = "ZIP"
        out_node.file_slots.clear()
        out_node.file_slots.new("index_ob_")
        out_node.file_slots.new("depth_")
        tree.links.new(rl.outputs["IndexOB"], out_node.inputs[0])
        tree.links.new(rl.outputs["Depth"], out_node.inputs[1])


def _blender_load_single_channel_exr(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = img.size[0], img.size[1]
        arr = np.asarray(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
        return arr[::-1, :, 0].copy()
    finally:
        bpy.data.images.remove(img)


WORKSTATION_PASS_INDEX = 905

# 6 distinct 1024x768 fine-art print styles strictly partitioned across train / val / sealed_test (zero cross-split sharing!)
WALL_ART_PARTITION_STYLES: dict[PartitionName, tuple[str, ...]] = {
    "train": ("train_alpine_landscape", "train_botanical_olive"),
    "val": ("val_coastal_horizon", "val_bauhaus_arch"),
    "sealed_test": ("sealed_wheat_cypress", "sealed_botanical_fern"),
}


def select_wall_art_style_for_scene(partition: PartitionName, seed: int, family_id: str) -> str:
    """Deterministically select a partition-disjoint wall print style strictly from target-free `(partition, seed, family_id)`."""
    styles = WALL_ART_PARTITION_STYLES[partition]
    digest = hashlib.sha256(f"{partition}:{seed}:{family_id}:wall_art".encode()).digest()
    return styles[digest[0] % len(styles)]


def _fbm_2d_field(
    rng_np: np.random.Generator,
    height: int,
    width: int,
    octaves: tuple[tuple[int, int, float], ...] = ((6, 8, 0.50), (14, 18, 0.28), (30, 40, 0.14), (64, 84, 0.08)),
) -> np.ndarray:
    """Fast pure-numpy/PIL multi-octave smoothed fractional Brownian noise normalized to [-1, 1]."""
    acc = np.zeros((height, width), dtype=np.float32)
    w_sum = 0.0
    for gh, gw, wt in octaves:
        grid = rng_np.normal(0.0, 1.0, size=(gh, gw)).astype(np.float32)
        g_u8 = np.clip(128.0 + grid * 42.0, 0.0, 255.0).astype(np.uint8)
        up = Image.fromarray(g_u8, mode="L").resize((width, height), resample=Image.Resampling.BICUBIC)
        acc += ((np.asarray(up, dtype=np.float32) - 128.0) / 42.0) * float(wt)
        w_sum += float(wt)
    if w_sum > 0.0:
        acc /= w_sum
    std = float(acc.std())
    return np.clip(acc / max(std * 2.2, 1.0e-4), -1.0, 1.0)


def generate_procedural_wall_art_png(
    style_id: str,
    out_path: Path,
    *,
    width: int = 1024,
    height: int = 768,
) -> Path:
    """Render a crisp 1024x768 matte fine-art framed print (painterly landscape / botanical / Bauhaus) with archival paper tooth."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path

    seed_int = int.from_bytes(hashlib.sha256(style_id.encode("utf-8")).digest()[:4], "big")
    rng_np = np.random.default_rng(seed_int)
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]

    # Soft fine-art cotton rag paper / woven canvas base grain + directional brushwork micro-texture
    grain_fine = rng_np.normal(0.0, 0.020, size=(height, width, 1)).astype(np.float32)
    weave_x = 0.008 * np.sin(2.0 * math.pi * xs * 220.0)
    weave_y = 0.008 * np.sin(2.0 * math.pi * ys * 165.0)
    rag_wash = (
        0.022 * _fbm_2d_field(rng_np, height, width, ((8, 10, 0.55), (22, 28, 0.30), (54, 72, 0.15)))[:, :, None]
    )
    canvas_tex = (grain_fine + (weave_x + weave_y)[:, :, None] + rag_wash).astype(np.float32)

    img_f = np.zeros((height, width, 3), dtype=np.float32)

    if style_id in ("train_alpine_landscape", "val_coastal_horizon", "sealed_wheat_cypress"):
        brush_field = _fbm_2d_field(rng_np, height, width, ((10, 28, 0.48), (24, 68, 0.34), (56, 136, 0.18)))
        cloud_fbm = _fbm_2d_field(
            rng_np, height, width, ((6, 10, 0.48), (12, 22, 0.30), (26, 48, 0.15), (54, 96, 0.07))
        )
        if style_id == "train_alpine_landscape":
            sky_top = np.array([0.46, 0.58, 0.70], dtype=np.float32)
            sky_hor = np.array([0.88, 0.84, 0.75], dtype=np.float32)
            sun_xy = (0.34, 0.34)
            layer_specs = [
                (0.42, 0.095, 1.8, 0.3, np.array([0.52, 0.59, 0.65], dtype=np.float32), True),
                (0.53, 0.078, 2.7, 1.9, np.array([0.33, 0.42, 0.45], dtype=np.float32), True),
                (0.66, 0.048, 3.6, 2.6, np.array([0.21, 0.31, 0.26], dtype=np.float32), False),
                (0.79, 0.028, 2.9, 0.8, np.array([0.38, 0.40, 0.27], dtype=np.float32), False),
            ]
        elif style_id == "val_coastal_horizon":
            sky_top = np.array([0.40, 0.55, 0.71], dtype=np.float32)
            sky_hor = np.array([0.92, 0.82, 0.68], dtype=np.float32)
            sun_xy = (0.66, 0.38)
            layer_specs = [
                (0.49, 0.004, 1.2, 0.1, np.array([0.21, 0.36, 0.49], dtype=np.float32), False),  # distant sea
                (0.58, 0.068, 1.7, 2.2, np.array([0.55, 0.44, 0.34], dtype=np.float32), True),  # limestone headland
                (0.71, 0.042, 2.4, 0.9, np.array([0.29, 0.37, 0.26], dtype=np.float32), False),  # olive hillside
                (
                    0.83,
                    0.024,
                    3.1,
                    2.7,
                    np.array([0.64, 0.53, 0.39], dtype=np.float32),
                    False,
                ),  # sunlit coastal wall/path
            ]
        else:  # sealed_wheat_cypress
            sky_top = np.array([0.38, 0.55, 0.74], dtype=np.float32)
            sky_hor = np.array([0.90, 0.86, 0.75], dtype=np.float32)
            sun_xy = (0.28, 0.36)
            layer_specs = [
                (0.49, 0.056, 2.1, 1.1, np.array([0.42, 0.52, 0.60], dtype=np.float32), False),
                (0.59, 0.042, 3.0, 2.4, np.array([0.26, 0.38, 0.27], dtype=np.float32), False),
                (0.68, 0.032, 2.6, 0.5, np.array([0.72, 0.59, 0.30], dtype=np.float32), False),  # golden wheat field
                (0.82, 0.022, 3.8, 1.9, np.array([0.55, 0.44, 0.22], dtype=np.float32), False),
            ]

        sky_t = np.clip(ys / 0.56, 0.0, 1.0) ** 0.88
        img_f[:] = sky_top * (1.0 - sky_t)[:, :, None] + sky_hor * sky_t[:, :, None]
        # Subtle diffused low-sun atmospheric glow
        sun_glow = np.exp(-(((xs - sun_xy[0]) / 0.24) ** 2 + ((ys - sun_xy[1]) / 0.16) ** 2))
        img_f += sun_glow[:, :, None] * np.array([0.11, 0.085, 0.045], dtype=np.float32)

        # Layered atmospheric fBm cloud banks with warm sunlit crowns & cool slate undersides
        cloud_env = np.clip(1.0 - ys / 0.49, 0.0, 1.0) * np.clip((ys - 0.04) / 0.14, 0.0, 1.0)
        c_hi = np.clip((cloud_fbm - 0.06) * 1.45, 0.0, 1.0) * cloud_env
        c_sh = np.clip((np.roll(cloud_fbm, 10, axis=0) - 0.12) * 1.2, 0.0, 1.0) * cloud_env * (1.0 - 0.55 * c_hi)
        img_f = img_f * (1.0 - 0.22 * c_sh[:, :, None]) + np.array([0.62, 0.66, 0.72], dtype=np.float32) * (
            0.22 * c_sh[:, :, None]
        )
        img_f = img_f * (1.0 - 0.42 * c_hi[:, :, None]) + np.array([0.96, 0.93, 0.87], dtype=np.float32) * (
            0.42 * c_hi[:, :, None]
        )

        # 1D multi-octave fBm ridgelines (natural rocky/organic silhouettes, never smooth sine stripes!)
        x_row = np.linspace(0.0, 1.0, width, dtype=np.float32)
        for l_idx, (base_y, amp, freq, phase, col, is_rocky) in enumerate(layer_specs):
            r_noise = np.zeros(width, dtype=np.float32)
            for oct_k, (ofreq, oamp) in enumerate(((1.0, 0.54), (2.3, 0.26), (5.1, 0.13), (11.3, 0.07))):
                pts = rng_np.normal(0.0, 1.0, size=max(4, int(round(freq * ofreq * 5.0)))).astype(np.float32)
                xp = np.linspace(0.0, 1.0, len(pts), dtype=np.float32)
                r_noise += np.interp(x_row, xp, pts) * oamp * (0.92 if oct_k else 1.0)
            if is_rocky:
                r_noise = -np.abs(r_noise) * 0.75 + 0.35 * r_noise
            # For coastal headland, sweep diagonally down toward the right sea cove for strong gallery composition
            slope = (0.14 * (x_row - 0.35)) if (style_id == "val_coastal_horizon" and l_idx == 1) else 0.0
            ridge = (base_y + slope + amp * r_noise + 0.28 * amp * np.sin(2.0 * math.pi * x_row * freq + phase))[
                None, :
            ]
            mask = np.clip((ys - ridge) * 180.0, 0.0, 1.0)
            depth_t = np.clip((ys - ridge) / 0.22, 0.0, 1.0)
            slope_dx = np.gradient(ridge[0])[None, :]
            sun_side = np.clip((-slope_dx * (28.0 if sun_xy[0] < 0.5 else -28.0)), -0.18, 0.22)
            band_shade = 0.86 + 0.18 * (1.0 - depth_t) + sun_side + 0.11 * brush_field
            layer_col = col[None, None, :] * band_shade[:, :, None]
            if style_id == "val_coastal_horizon" and l_idx == 0:
                # Shimmering horizontal ocean wave highlights catching the low golden sun
                rip = np.clip(np.sin(ys * 340.0 + brush_field * 4.5) * 0.5 + 0.5, 0.0, 1.0)
                glint = np.exp(-(((xs - sun_xy[0]) / 0.17) ** 2)) * (0.35 + 0.65 * (1.0 - depth_t))
                layer_col += (rip * glint * 0.24)[:, :, None] * np.array([1.0, 0.91, 0.74], dtype=np.float32)
            elif style_id == "train_alpine_landscape" and l_idx in (0, 1):
                # Subtle sunlit snow striations along high sunlit mountain crests
                snow = np.clip((1.0 - depth_t * 3.2) * (sun_side * 3.6 + 0.25 + 0.4 * brush_field), 0.0, 1.0)
                layer_col = layer_col * (1.0 - 0.62 * snow[:, :, None]) + np.array(
                    [0.93, 0.92, 0.89], dtype=np.float32
                ) * (0.62 * snow[:, :, None])
            elif style_id == "sealed_wheat_cypress" and l_idx == 2:
                # Diagonal plowed golden wheat furrows
                furrow = 0.08 * np.sin((xs * 64.0 + ys * 38.0 + brush_field * 1.4) * math.pi)
                layer_col += furrow[:, :, None] * np.array([0.85, 0.72, 0.35], dtype=np.float32)
            # Subtle atmospheric haze along upper ridge seam
            haze = (1.0 - depth_t) ** 2.4 * (0.28 if l_idx == 0 else (0.14 if l_idx == 1 else 0.04))
            layer_col = layer_col * (1.0 - haze[:, :, None]) + sky_hor[None, None, :] * haze[:, :, None]
            img_f = img_f * (1.0 - mask[:, :, None]) + layer_col * mask[:, :, None]

        # Fine architectural / painterly organic accents (branched silhouettes, drystone terrace wall, distant sail)
        pil_im = Image.fromarray(np.clip((img_f + canvas_tex * 0.85) * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(pil_im)
        py_rng = random.Random(seed_int + 19)
        if style_id == "val_coastal_horizon":
            # Crisp tiny distant sailboat triangle & sunlit drystone terrace wall + Mediterranean villa roof hint
            sx, sy = int(0.73 * width), int(0.515 * height)
            draw.polygon([(sx, sy - 20), (sx, sy), (sx + 10, sy)], fill=(242, 236, 224))
            draw.line([(sx - 6, sy + 2), (sx + 11, sy + 2)], fill=(48, 56, 66), width=2)
            # Small sunlit whitewashed coastal cottage perched on mid-left headland
            hx, hy = int(0.29 * width), int(0.615 * height)
            draw.rectangle([hx, hy, hx + 28, hy + 16], fill=(228, 217, 198))
            draw.polygon([(hx - 3, hy), (hx + 14, hy - 9), (hx + 31, hy)], fill=(158, 88, 62))
            draw.rectangle([hx + 18, hy + 5, hx + 23, hy + 11], fill=(58, 52, 46))
            tree_xs = (0.13, 0.165, 0.21, 0.85, 0.89)
        elif style_id == "sealed_wheat_cypress":
            tree_xs = (0.69, 0.725, 0.76, 0.80, 0.835)
        else:
            tree_xs = (0.15, 0.19, 0.76, 0.80, 0.84)
        for tx_f in tree_xs:
            tx = int(tx_f * width)
            ty_bot = int((0.77 + py_rng.uniform(-0.04, 0.04)) * height)
            th = int(py_rng.uniform(0.14, 0.25) * height)
            tw = int(py_rng.uniform(0.015, 0.026) * width)
            draw.line([(tx, ty_bot), (tx, ty_bot - int(th * 0.82))], fill=(46, 38, 32), width=3)
            for _ in range(42):
                frac = py_rng.uniform(0.12, 1.0)
                cy_k = ty_bot - int(frac * th)
                spread = max(2.0, tw * (1.0 - 0.76 * frac))
                ox = int(py_rng.gauss(0.0, spread * 0.55))
                rx_k = max(2, int(spread * py_rng.uniform(0.45, 0.95)))
                ry_k = max(2, int(rx_k * py_rng.uniform(0.65, 1.15)))
                lit = 1.0 + (0.28 if (ox > 0) == (sun_xy[0] > 0.5) else -0.18)
                col_c = (
                    int(max(14, min(115, (32 + 16 * frac) * lit))),
                    int(max(20, min(128, (50 + 22 * frac) * lit))),
                    int(max(16, min(105, (36 + 14 * frac) * lit))),
                )
                draw.ellipse([tx + ox - rx_k, cy_k - ry_k, tx + ox + rx_k, cy_k + ry_k], fill=col_c)
        # Crisp subtle archival inner plate rule
        draw.rectangle([14, 14, width - 15, height - 15], outline=(232, 226, 212), width=2)
        arr_out = np.asarray(pil_im.filter(ImageFilter.GaussianBlur(radius=0.35)), dtype=np.float32) / 255.0
        arr_out = np.clip(arr_out + canvas_tex * 0.75, 0.0, 1.0)
        return _atomic_save_pil_png(Image.fromarray((arr_out * 255.0).astype(np.uint8), mode="RGB"), out_path)

    if style_id == "val_bauhaus_arch":
        # Rich mid-century risograph/lithograph Bauhaus architectural print on warm cotton rag paper
        bg = np.array([0.90, 0.86, 0.79], dtype=np.float32)
        img_f[:] = bg[None, None, :] + 0.025 * (1.0 - ys)[:, :, None]
        pil_im = Image.fromarray(np.clip((img_f + canvas_tex) * 255.0, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(pil_im)
        # Subtle faint architectural drafting grid behind shapes
        for gx in range(120, width - 100, 64):
            draw.line([(gx, 88), (gx, height - 88)], fill=(214, 206, 190), width=1)
        for gy in range(88, height - 80, 64):
            draw.line([(120, gy), (width - 120, gy)], fill=(214, 206, 190), width=1)
        # Offset muted taupe shadow plate (gives printmaker registration depth!)
        draw.pieslice([172, 162, 632, 622], start=180, end=360, fill=(198, 186, 166))
        draw.rectangle([172, 392, 632, 668], fill=(198, 186, 166))
        # Muted terracotta arch on left-center
        draw.pieslice([160, 150, 620, 610], start=180, end=360, fill=(172, 92, 66))
        draw.rectangle([160, 380, 620, 660], fill=(172, 92, 66))
        # Inner stepped portal cutouts (double concentric arch rhythm)
        draw.pieslice([228, 232, 552, 556], start=180, end=360, fill=(208, 158, 126))
        draw.rectangle([228, 394, 552, 660], fill=(208, 158, 126))
        draw.pieslice([272, 290, 508, 526], start=180, end=360, fill=(228, 219, 202))
        draw.rectangle([272, 408, 508, 660], fill=(228, 219, 202))
        # Prussian navy sun disk, sage semi-arc & ochre fluted block
        draw.ellipse([540, 140, 770, 370], fill=(38, 62, 92))
        draw.pieslice([680, 260, 880, 460], start=270, end=90, fill=(84, 108, 92))
        draw.rectangle([600, 420, 860, 660], fill=(194, 154, 84))
        for fx in range(620, 855, 22):
            draw.line([(fx, 420), (fx, 660)], fill=(170, 132, 68), width=3)
        # Crisp charcoal architectural rule lines & gallery margin plate
        draw.rectangle([120, 654, 904, 664], fill=(44, 46, 50))
        draw.rectangle([588, 118, 598, 660], fill=(44, 46, 50))
        draw.rectangle([26, 26, width - 27, height - 27], outline=(168, 158, 142), width=2)
        arr_out = np.asarray(pil_im.filter(ImageFilter.GaussianBlur(radius=0.45)), dtype=np.float32) / 255.0
        arr_out = np.clip(arr_out + canvas_tex * 1.25, 0.0, 1.0)
        return _atomic_save_pil_png(Image.fromarray((arr_out * 255.0).astype(np.uint8), mode="RGB"), out_path)

    # Botanical fine-art prints (`train_botanical_olive`, `sealed_botanical_fern`) on warm archival paper
    bg = (
        np.array([0.91, 0.88, 0.82], dtype=np.float32)
        if style_id == "train_botanical_olive"
        else np.array([0.88, 0.86, 0.81], dtype=np.float32)
    )
    # Soft warm watercolor wash halo behind foliage
    cx_w, cy_w = (0.50, 0.48) if style_id == "train_botanical_olive" else (0.52, 0.44)
    dist_w = np.sqrt(((xs - cx_w) / 0.34) ** 2 + ((ys - cy_w) / 0.38) ** 2)
    halo = np.clip(1.0 - dist_w, 0.0, 1.0) ** 1.6
    wash_col = (
        np.array([0.82, 0.77, 0.67], dtype=np.float32)
        if style_id == "train_botanical_olive"
        else np.array([0.78, 0.80, 0.74], dtype=np.float32)
    )
    img_f[:] = bg[None, None, :] * (1.0 - 0.55 * halo[:, :, None]) + wash_col[None, None, :] * (
        0.55 * halo[:, :, None]
    )
    pil_im = Image.fromarray(np.clip((img_f + canvas_tex) * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil_im)
    if style_id == "sealed_botanical_fern":
        draw.ellipse([360, 130, 680, 450], fill=(214, 198, 170))
    # Draw curved botanical stems & layered matte-olive leaves
    stem_pts = [
        (int(width * (0.34 + 0.32 * t + 0.06 * math.sin(math.pi * t))), int(height * (0.86 - 0.68 * t)))
        for t in np.linspace(0.0, 1.0, 32)
    ]
    draw.line(stem_pts, fill=(58, 72, 54), width=5)
    for k in range(4, len(stem_pts) - 1, 2):
        sx, sy = stem_pts[k]
        side = -1 if (k // 2) % 2 == 0 else 1
        lx = sx + side * int(72 + 24 * math.sin(k * 0.7))
        ly = sy - int(28 + 14 * math.cos(k * 0.5))
        draw.line([(sx, sy), (lx, ly)], fill=(64, 80, 58), width=3)
        leaf_col = (72, 96, 68) if style_id == "train_botanical_olive" else (52, 78, 62)
        r_x, r_y = (34, 16) if style_id == "train_botanical_olive" else (42, 13)
        draw.ellipse([lx - r_x, ly - r_y, lx + r_x, ly + r_y], fill=leaf_col)
    arr_out = np.asarray(pil_im.filter(ImageFilter.GaussianBlur(radius=0.5)), dtype=np.float32) / 255.0
    arr_out = np.clip(arr_out + canvas_tex * 1.1, 0.0, 1.0)
    return _atomic_save_pil_png(Image.fromarray((arr_out * 255.0).astype(np.uint8), mode="RGB"), out_path)


def generate_keyboard_keycap_atlas_png(
    out_path: Path,
    *,
    width: int = 512,
    height: int = 192,
    partition: str = "train",
) -> Path:
    """Render a partition-disjoint compact 75% keyboard keycap grid texture PNG for low-poly workstation realism."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 512:
        return out_path
    palettes = {
        "train": ((24, 26, 29), (18, 20, 22), (42, 45, 49), (38, 41, 46), (48, 51, 57), (54, 58, 66), (66, 70, 78)),
        "val": ((32, 34, 38), (22, 24, 28), (52, 56, 62), (50, 54, 60), (62, 66, 72), (46, 74, 82), (58, 90, 98)),
        "sealed_test": (
            (40, 38, 36),
            (28, 27, 25),
            (62, 59, 55),
            (66, 64, 60),
            (78, 76, 72),
            (116, 66, 52),
            (134, 78, 62),
        ),
    }
    bg_c, well_c, rim_c, key_c, top_c, acc_c, acc_top_c = palettes.get(partition, palettes["train"])
    im = Image.new("RGB", (width, height), color=bg_c)
    draw = ImageDraw.Draw(im)
    # Recessed dark aluminum keywell border
    draw.rectangle([8, 8, width - 9, height - 9], fill=well_c, outline=rim_c, width=2)
    rows = [
        (16, 40, [1.0] * 14),
        (46, 72, [1.4, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.6]),
        (78, 104, [1.7, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.3]),
        (110, 136, [2.1, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.9, 1.0]),
        (142, 174, [1.3, 1.3, 1.3, 6.2, 1.3, 1.3, 1.3, 1.0]),
    ]
    inner_x0, inner_x1 = 16, width - 16
    span_w = inner_x1 - inner_x0
    for y0, y1, weights in rows:
        total_w = sum(weights)
        x_cur = float(inner_x0)
        for k_idx, wt in enumerate(weights):
            kw = span_w * (wt / total_w)
            kx0, kx1 = int(x_cur + 2), int(x_cur + kw - 2)
            # Subtle matte slate keycap bevel highlight + darker key face + partition-specific Esc/Enter accent
            is_accent = (y0 == 16 and k_idx == 0) or (y0 == 78 and k_idx == len(weights) - 1)
            fill_col = acc_c if is_accent else key_c
            top_col = acc_top_c if is_accent else top_c
            draw.rounded_rectangle([kx0, y0, kx1, y1], radius=3, fill=fill_col, outline=well_c, width=1)
            if kx1 - kx0 > 8 and y1 - y0 > 8:
                draw.rounded_rectangle([kx0 + 2, y0 + 2, kx1 - 2, y1 - 4], radius=2, fill=top_col)
            x_cur += kw
    return _atomic_save_pil_png(im, out_path)


def _linear_rgb_to_srgb_u8(rgb: tuple[float, float, float]) -> tuple[int, int, int]:
    """Convert scene-linear [0, 1] RGB to exact 8-bit sRGB for PIL textures loaded as sRGB in Blender."""
    out: list[int] = []
    for c in rgb:
        cl = max(0.0, min(1.0, float(c)))
        s = 12.92 * cl if cl <= 0.0031308 else 1.055 * (cl ** (1.0 / 2.4)) - 0.055
        out.append(int(max(0, min(255, round(s * 255.0)))))
    return (out[0], out[1], out[2])


_EDITORIAL_FONT_CACHE: dict[tuple[int, bool, bool], Any] = {}


def _load_editorial_font(size_px: int, *, serif: bool = False, bold: bool = True) -> Any:
    """Load a crisp cross-platform TrueType font (or Pillow vector default) cached by (size, serif, bold)."""
    sz = max(8, int(size_px))
    key = (sz, bool(serif), bool(bold))
    cached = _EDITORIAL_FONT_CACHE.get(key)
    if cached is not None:
        return cached
    if serif:
        candidates = (
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
                "C:/Windows/Fonts/georgiab.ttf",
                "C:/Windows/Fonts/timesbd.ttf",
                "DejaVuSerif-Bold.ttf",
            )
            if bold
            else (
                "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                "C:/Windows/Fonts/georgia.ttf",
                "C:/Windows/Fonts/times.ttf",
                "DejaVuSerif.ttf",
            )
        )
    else:
        candidates = (
            (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
                "C:/Windows/Fonts/arialbd.ttf",
                "C:/Windows/Fonts/segoeuib.ttf",
                "DejaVuSans-Bold.ttf",
            )
            if bold
            else (
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "C:/Windows/Fonts/arial.ttf",
                "C:/Windows/Fonts/segoeui.ttf",
                "DejaVuSans.ttf",
            )
        )
    font: Any = None
    for path_str in candidates:
        try:
            font = ImageFont.truetype(path_str, size=sz)
            break
        except (OSError, ValueError):
            continue
    if font is None:
        try:
            font = ImageFont.load_default(size=sz)
        except TypeError:
            font = ImageFont.load_default()
    _EDITORIAL_FONT_CACHE[key] = font
    return font


BOOK_SPINE_CATALOG_BY_PARTITION: dict[str, dict[str, tuple[tuple[str, str, str], ...]]] = {
    "train": {
        "book": (
            ("OPTICS", "VOL. I", "H. ALDEN"),
            ("SYSTEMS", "II", "M. VERA"),
            ("MATERIALS", "ED. 3", "K. LIND"),
            ("FIELD ATLAS", "IV", "NORTH PRESS"),
            ("DESIGN NOTES", "05", "R. CHEN"),
            ("MECHANICS", "VI", "E. HOLT"),
            ("ARCHIVE IV", "1998", "FOLIO"),
        ),
        "binder": (
            ("LAB LOG 01", "SEC. A", "01"),
            ("CAD SPECS", "REV. 4", "02"),
            ("THERMAL", "DATA II", "03"),
            ("CATALOG II", "PARTS", "04"),
            ("INDEX 04", "NOTES", "05"),
            ("SURVEY", "VOL. B", "06"),
        ),
    },
    "val": {
        "book": (
            ("ACOUSTICS", "VOL. II", "S. GRANT"),
            ("STRUCTURES", "III", "L. ORTEGA"),
            ("BOTANY", "ED. 2", "WEST PRESS"),
            ("CARTOGRAPHY", "V", "A. NGUYEN"),
            ("STUDIO NOTES", "04", "D. KERR"),
            ("LIGHT & FORM", "VII", "T. SATO"),
            ("MONOGRAPH", "IX", "EDITION"),
        ),
        "binder": (
            ("SERIES A", "FILE 01", "A1"),
            ("ARCHIVE II", "RECORDS", "A2"),
            ("METRICS", "UNIT 03", "B1"),
            ("RECORDS 03", "SPEC", "B2"),
            ("FOLIO VII", "PLATES", "C1"),
            ("MANUAL", "GUIDE", "C2"),
        ),
    },
    "sealed_test": {
        "book": (
            ("GEOMETRY", "VOL. I", "N. BOYLE"),
            ("CERAMICS", "IV", "P. MARIN"),
            ("TIMBERWORK", "ED. 5", "OAK PRESS"),
            ("URBAN ATLAS", "VI", "C. WEBER"),
            ("DRAFTING", "08", "J. PARK"),
            ("COLOR THEORY", "II", "F. ROSSI"),
            ("COMPENDIUM", "X", "ATELIER"),
        ),
        "binder": (
            ("LEDGER 05", "BATCH 1", "L1"),
            ("DOSSIER B", "REV. 2", "L2"),
            ("STANDARDS", "CODE 09", "S1"),
            ("NOTES VIII", "DRAFT", "S2"),
            ("REPORTS", "QTR. 4", "R1"),
            ("ALMANAC", "REF.", "R2"),
        ),
    },
}


def generate_frosted_window_pane_png(
    out_path: Path,
    *,
    width: int = 512,
    height: int = 512,
    seed: int = 0,
) -> Path:
    """Render a cached 512x512 soft cool-warm frosted daylight window glass texture with sash recess AO."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x_norm = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    # Richer cool daylight sky above -> luminous horizon mid -> warm courtyard/foliage lower band (survives AgX!)
    top_rgb = np.array([148.0, 188.0, 234.0], dtype=np.float32)
    mid_rgb = np.array([232.0, 236.0, 230.0], dtype=np.float32)
    bot_rgb = np.array([198.0, 200.0, 174.0], dtype=np.float32)
    t_hi = np.clip(y_norm / 0.54, 0.0, 1.0)[..., None]
    t_lo = np.clip((y_norm - 0.54) / 0.46, 0.0, 1.0)[..., None]
    base = np.where(
        y_norm[..., None] <= 0.54,
        top_rgb * (1.0 - t_hi) + mid_rgb * t_hi,
        mid_rgb * (1.0 - t_lo) + bot_rgb * t_lo,
    )
    base = np.broadcast_to(base, (height, width, 3)).copy()

    # Diffused exterior cloud/tree-canopy luminance veil seen through frosted architectural glass
    low_grid = rng.normal(0.0, 1.0, size=(12, 12)).astype(np.float32)
    veil_img = Image.fromarray(np.clip(128.0 + low_grid * 52.0, 0, 255).astype(np.uint8), mode="L")
    veil_img = veil_img.resize((width, height), resample=Image.Resampling.BICUBIC).filter(
        ImageFilter.GaussianBlur(radius=24.0)
    )
    veil = (np.asarray(veil_img, dtype=np.float32) - 128.0) * 0.34
    # Distinct soft lower-pane foliage band + mid-horizon warm depth dip
    canopy = -34.0 * np.exp(-(((y_norm - 0.80) / 0.14) ** 2)) * (0.62 + 0.38 * np.sin(x_norm * 5.6 + 0.9))
    base[..., 0] += veil + canopy * 0.96
    base[..., 1] += veil + canopy * 0.62
    base[..., 2] += veil + canopy * 1.24

    # Subtle diffused horizontal Venetian-blind louver bands (soft architectural daylight modulation, zero flat card!)
    louver_phase = 2.0 * np.pi * (y_norm * 18.0)
    louver_env = 0.72 + 0.28 * np.clip(1.0 - y_norm, 0.0, 1.0)
    louver = (-10.5 * (0.5 - 0.5 * np.cos(louver_phase)) + 3.5 * np.sin(louver_phase)) * louver_env
    base += louver[..., None]

    # Subtle etched/frosted glass micro-grain
    grain = rng.normal(0.0, 3.0, size=(height, width, 1)).astype(np.float32)
    base += grain

    # Deeper architectural inner sash shadow vignette + crisp inner glazing-bead gasket shadow
    d_left = np.clip(x_norm / 0.11, 0.0, 1.0)
    d_right = np.clip((1.0 - x_norm) / 0.11, 0.0, 1.0)
    d_top = np.clip(y_norm / 0.13, 0.0, 1.0)
    d_bot = np.clip((1.0 - y_norm) / 0.10, 0.0, 1.0)
    edge_ao = (
        (0.56 + 0.44 * (d_left**0.52))
        * (0.56 + 0.44 * (d_right**0.52))
        * (0.50 + 0.50 * (d_top**0.48))
        * (0.60 + 0.40 * (d_bot**0.52))
    )
    # Soft diagonal frosted-glass daylight reflection bands
    sheen = 18.0 * np.exp(-(((x_norm * 0.82 + y_norm * 0.45 - 0.56) / 0.11) ** 2)) + 9.0 * np.exp(
        -(((x_norm * 0.82 + y_norm * 0.45 - 0.32) / 0.065) ** 2)
    )
    arr = np.clip(base * edge_ao[..., None] + sheen[..., None], 0.0, 248.0).astype(np.uint8)
    win_im = Image.fromarray(arr, mode="RGB")
    wdraw = ImageDraw.Draw(win_im)
    # Crisp inner rubber glazing gasket + recessed narrow aluminum sash lip
    wdraw.rectangle([0, 0, width - 1, height - 1], outline=(76, 82, 88), width=8)
    wdraw.rectangle([8, 8, width - 9, height - 9], outline=(146, 152, 158), width=3)
    # Subtle horizontal double-hung meeting-rail / transom bar across mid-height with cast drop shadow
    ty = int(round(0.49 * height))
    wdraw.rectangle([8, ty + 8, width - 9, ty + 14], fill=(132, 136, 138))
    wdraw.rectangle([8, ty - 8, width - 9, ty + 8], fill=(158, 160, 156))
    wdraw.line([(8, ty - 8), (width - 9, ty - 8)], fill=(202, 204, 200), width=2)
    wdraw.line([(8, ty + 8), (width - 9, ty + 8)], fill=(96, 100, 106), width=2)
    # Subtle centered brushed-chrome sash latch hint on meeting rail
    lcx = width // 2
    wdraw.rounded_rectangle([lcx - 18, ty - 4, lcx + 18, ty + 4], radius=2, fill=(116, 120, 126), outline=(72, 76, 82))
    return _atomic_save_pil_png(win_im, out_path)


def generate_book_spine_texture_png(
    out_path: Path,
    *,
    base_rgb_linear: tuple[float, float, float],
    title: str,
    subtitle: str = "",
    imprint: str = "",
    is_binder: bool = False,
    aspect_hw: float = 4.8,
    seed: int = 0,
    width: int = 512,
    height: int = 512,
) -> Path:
    """Render a cached 512x512 aspect-compensated cloth book/binder spine PNG with editorial typography & wear."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    clamped_aspect = max(2.4, min(7.2, float(aspect_hw)))
    cw = 224
    ch = int(round(cw * clamped_aspect))

    base_srgb = np.array(_linear_rgb_to_srgb_u8(base_rgb_linear), dtype=np.float32)
    base_luma = float(base_srgb[0] * 0.2126 + base_srgb[1] * 0.7152 + base_srgb[2] * 0.0722)
    is_light_cloth = base_luma >= 112.0

    yy = np.arange(ch, dtype=np.float32)[:, None]
    xx = np.arange(cw, dtype=np.float32)[None, :]
    u = xx / max(1.0, float(cw - 1))
    v = yy / max(1.0, float(ch - 1))

    # Woven buckram/linen warp-weft texture + subtle slub threads + organic dye mottling
    warp = np.sin(xx * (math.pi / 2.2) + rng.uniform(0.0, 6.28)) * 0.55
    weft = np.sin(yy * (math.pi / 2.6) + rng.uniform(0.0, 6.28)) * 0.55
    fine_noise = rng.normal(0.0, 1.0, size=(ch, cw)).astype(np.float32)
    row_slub = rng.normal(0.0, 0.55, size=(ch, 1)).astype(np.float32)
    col_slub = rng.normal(0.0, 0.45, size=(1, cw)).astype(np.float32)
    mottle_lo = rng.normal(0.0, 1.0, size=(14, 6)).astype(np.float32)
    mottle_img = Image.fromarray(np.clip(128.0 + mottle_lo * 38.0, 0, 255).astype(np.uint8), mode="L").resize(
        (cw, ch), resample=Image.Resampling.BICUBIC
    )
    mottle = (np.asarray(mottle_img, dtype=np.float32) - 128.0) / 128.0
    cloth_mod = 1.0 + 0.055 * (warp + weft) + 0.045 * fine_noise + 0.03 * (row_slub + col_slub) + 0.07 * mottle

    # Cylindrical spine rounding + crisp vertical French-groove hinge creases
    dx_c = (u - 0.5) * 2.0
    cyl_shade = 0.68 + 0.36 * np.sqrt(np.clip(1.0 - 0.78 * (dx_c**2), 0.05, 1.0))
    crown_hl = 1.0 + 0.07 * np.exp(-(((u - 0.43) / 0.16) ** 2))
    hinge_l = 1.0 - 0.28 * np.exp(-(((u - 0.085) / 0.016) ** 2))
    hinge_r = 1.0 - 0.28 * np.exp(-(((u - 0.915) / 0.016) ** 2))
    arr = base_srgb[None, None, :] * (cloth_mod * cyl_shade * crown_hl * hinge_l * hinge_r)[..., None]

    # Subtle edge/head/tail fiber wear & slight rubbing on hinge ridges
    edge_wear = (
        np.exp(-v / 0.022)
        + np.exp(-(1.0 - v) / 0.022)
        + 0.45 * np.exp(-(((u - 0.105) / 0.018) ** 2))
        + 0.45 * np.exp(-(((u - 0.895) / 0.018) ** 2))
    )
    wear_mask = np.clip(edge_wear * (0.45 + 0.55 * np.clip(fine_noise * 0.5 + 0.5, 0.0, 1.0)), 0.0, 1.0)
    wear_tint = (
        np.array([175.0, 166.0, 150.0], dtype=np.float32)
        if not is_light_cloth
        else np.array([120.0, 110.0, 96.0], dtype=np.float32)
    )
    arr = arr * (1.0 - 0.22 * wear_mask[..., None]) + wear_tint[None, None, :] * (0.22 * wear_mask[..., None])

    im = Image.fromarray(np.clip(arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(im)

    # Varied hardcover head/tailband caps (#345: avoids identical dotted checkerboard on every book!)
    cap_h = max(6, int(round(0.013 * ch))) if not is_binder else max(4, int(round(0.008 * ch)))
    if not is_binder:
        cap_style = int(seed) % 4
        if cap_style == 0:
            # Fine tonal woven headband (only 25% of books)
            cap_a = (188, 178, 156) if not is_light_cloth else (106, 98, 86)
            cap_b = tuple(int(max(18, c * 0.72)) for c in base_srgb)
            for y_cap0 in (0, ch - cap_h):
                for sx in range(0, cw, 6):
                    col_c = cap_a if ((sx // 6) % 2 == 0) else cap_b
                    draw.rectangle([sx, y_cap0, min(cw - 1, sx + 5), y_cap0 + cap_h - 1], fill=col_c)
                sy = y_cap0 + cap_h if y_cap0 == 0 else y_cap0 - 2
                draw.rectangle([0, max(0, sy), cw - 1, min(ch - 1, sy + 2)], fill=(26, 23, 20))
        elif cap_style in (1, 2):
            # Solid woven cloth cap with soft turn-in shadow crease (50% of books)
            cap_solid = tuple(int(max(16, c * 0.68)) for c in base_srgb)
            for y_cap0 in (0, ch - cap_h):
                draw.rectangle([0, y_cap0, cw - 1, y_cap0 + cap_h - 1], fill=cap_solid)
                sy = y_cap0 + cap_h if y_cap0 == 0 else y_cap0 - 1
                draw.rectangle([0, max(0, sy), cw - 1, min(ch - 1, sy + 1)], fill=(28, 25, 22))
        else:
            # Flush modern case-wrap top/bottom rub edge (25% of books)
            edge_soft = tuple(int(max(16, c * 0.78)) for c in base_srgb)
            draw.rectangle([0, 0, cw - 1, max(3, cap_h // 2)], fill=edge_soft)
            draw.rectangle([0, ch - max(3, cap_h // 2), cw - 1, ch - 1], fill=edge_soft)
    else:
        edge_col = tuple(int(max(10, c * 0.56)) for c in base_srgb)
        draw.rectangle([0, 0, cw - 1, cap_h - 1], fill=edge_col)
        draw.rectangle([0, ch - cap_h, cw - 1, ch - 1], fill=edge_col)

    ink_main = (40, 35, 30) if is_light_cloth else ((226, 206, 158) if (seed % 3 != 1) else (232, 228, 218))
    ink_sub = (74, 66, 56) if is_light_cloth else (196, 184, 154)
    band_hi = tuple(int(min(255, c * 1.24 + 10)) for c in base_srgb)
    band_lo = tuple(int(max(0, c * 0.52)) for c in base_srgb)
    x_in0, x_in1 = int(0.11 * cw), int(0.89 * cw)

    def _draw_raised_band(y_frac: float, *, with_rule: bool = True) -> None:
        yb = int(round(y_frac * ch))
        bh_px = max(5, int(round(0.008 * ch)))
        draw.rectangle([x_in0, yb - bh_px, x_in1, yb - bh_px + 2], fill=band_hi)
        draw.rectangle(
            [x_in0, yb - bh_px + 2, x_in1, yb + bh_px - 2], fill=tuple(int(min(255, c * 1.08)) for c in base_srgb)
        )
        draw.rectangle([x_in0, yb + bh_px - 2, x_in1, yb + bh_px + 1], fill=band_lo)
        if with_rule:
            draw.line([(x_in0 + 4, yb), (x_in1 - 4, yb)], fill=ink_sub, width=max(2, bh_px // 2))

    if is_binder:
        # Reinforced darker scuff guard along bottom 8% of arch-lever binder
        guard_y = int(round(0.915 * ch))
        guard_col = tuple(int(max(12, c * 0.62)) for c in base_srgb)
        draw.rectangle([0, guard_y, cw - 1, ch - cap_h - 1], fill=guard_col)
        draw.line([(0, guard_y), (cw - 1, guard_y)], fill=(148, 150, 154), width=3)

        # Printed cream/ivory paper spine pocket label (replaces blank sticker look!)
        ly0, ly1 = int(round(0.11 * ch)), int(round(0.56 * ch))
        lx0, lx1 = int(round(0.14 * cw)), int(round(0.86 * cw))
        # Dark outer plastic pocket lip + warm archival paper insert
        draw.rounded_rectangle(
            [lx0 - 5, ly0 - 5, lx1 + 5, ly1 + 5], radius=6, fill=(26, 25, 24), outline=band_hi, width=2
        )
        paper_tint = (232, 224, 206) if (seed % 2 == 0) else (225, 222, 212)
        draw.rectangle([lx0, ly0, lx1, ly1], fill=paper_tint, outline=(126, 118, 104), width=2)
        # Subtle colored editorial header stripe inside binder label
        stripe_h = max(14, int(round(0.065 * (ly1 - ly0))))
        stripe_col = (56, 78, 104) if (seed % 3 == 0) else ((124, 58, 52) if (seed % 3 == 1) else (58, 92, 72))
        draw.rectangle([lx0 + 4, ly0 + 4, lx1 - 4, ly0 + 4 + stripe_h], fill=stripe_col)
        # Fine index rule lines across lower third of paper label
        for rf in (0.72, 0.80, 0.88):
            ry = int(round(ly0 + rf * (ly1 - ly0)))
            draw.line([(lx0 + 12, ry), (lx1 - 12, ry)], fill=(168, 160, 144), width=2)

        # Printed bold vertical title centered inside upper-middle label cavity
        lbl_w = lx1 - lx0 - 16
        lbl_h = int(round((ly1 - ly0) * 0.58))
        title_layer = Image.new("RGBA", (lbl_h, lbl_w), (0, 0, 0, 0))
        td = ImageDraw.Draw(title_layer)
        t_sz = max(24, int(lbl_w * 0.44))
        while t_sz > 14:
            f_t = _load_editorial_font(t_sz, serif=False, bold=True)
            bb = td.textbbox((0, 0), title, font=f_t)
            if (bb[2] - bb[0]) <= lbl_h - 14 and (bb[3] - bb[1]) <= lbl_w - 8:
                break
            t_sz -= 2
        f_t = _load_editorial_font(t_sz, serif=False, bold=True)
        bb = td.textbbox((0, 0), title, font=f_t)
        tx = (lbl_h - (bb[2] - bb[0])) // 2 - bb[0]
        ty = (lbl_w - (bb[3] - bb[1])) // 2 - bb[1]
        td.text((tx, ty), title, font=f_t, fill=(32, 31, 30, 245))
        rot_t = title_layer.rotate(-90, expand=True)
        im.paste(rot_t, (lx0 + 8, ly0 + stripe_h + 10), rot_t)

        # Printed horizontal subtitle & code line in lower ruled area of label
        if subtitle:
            f_s = _load_editorial_font(max(15, int(lbl_w * 0.19)), serif=False, bold=True)
            sbb = draw.textbbox((0, 0), subtitle, font=f_s)
            sx = (lx0 + lx1 - (sbb[2] - sbb[0])) // 2 - sbb[0]
            sy = int(round(ly0 + 0.74 * (ly1 - ly0))) - (sbb[3] - sbb[1]) // 2 - sbb[1]
            draw.text((sx, sy), subtitle, font=f_s, fill=(68, 64, 58))
        if imprint:
            f_c = _load_editorial_font(max(16, int(lbl_w * 0.22)), serif=False, bold=True)
            cbb = draw.textbbox((0, 0), imprint, font=f_c)
            cx_i = (lx0 + lx1 - (cbb[2] - cbb[0])) // 2 - cbb[0]
            cy_i = int(round(ly0 + 0.84 * (ly1 - ly0))) - (cbb[3] - cbb[1]) // 2 - cbb[1]
            draw.text((cx_i, cy_i), imprint, font=f_c, fill=stripe_col)

        # Subtle metallic divider rule above finger-pull hole
        _draw_raised_band(0.64, with_rule=False)

        # Classic circular brushed-metal binder finger-pull ring hole (aspect-true on spine!)
        ring_cx = cw // 2
        ring_cy = int(round(0.79 * ch))
        r_out = int(round(0.285 * cw))
        r_in = int(round(0.195 * cw))
        # Outer shadow ring
        draw.ellipse(
            [ring_cx - r_out - 4, ring_cy - r_out - 2, ring_cx + r_out + 4, ring_cy + r_out + 5],
            fill=(16, 15, 14),
        )
        # Brushed brass / satin chrome grommet body
        metal_base = (176, 178, 180) if (seed % 2 == 0) else (186, 158, 98)
        metal_hl = (218, 220, 222) if (seed % 2 == 0) else (224, 198, 134)
        metal_sh = (98, 100, 104) if (seed % 2 == 0) else (112, 92, 52)
        draw.ellipse([ring_cx - r_out, ring_cy - r_out, ring_cx + r_out, ring_cy + r_out], fill=metal_base)
        draw.arc(
            [ring_cx - r_out + 2, ring_cy - r_out + 2, ring_cx + r_out - 2, ring_cy + r_out - 2],
            start=195,
            end=345,
            fill=metal_hl,
            width=max(4, (r_out - r_in) // 2),
        )
        draw.arc(
            [ring_cx - r_out + 2, ring_cy - r_out + 2, ring_cx + r_out - 2, ring_cy + r_out - 2],
            start=20,
            end=165,
            fill=metal_sh,
            width=max(4, (r_out - r_in) // 2),
        )
        # p4d (#359): Soft radial dark-charcoal-to-warm-interior shadow gradient inside binder finger-pull ring
        # (replaces solid flat-black sticker circle with natural overhanging top-rim AO & interior board depth!).
        ring_arr = np.asarray(im, dtype=np.float32)
        py_lo = max(0, ring_cy - r_in - 2)
        py_hi = min(ch, ring_cy + r_in + 3)
        px_lo = max(0, ring_cx - r_in - 2)
        px_hi = min(cw, ring_cx + r_in + 3)
        gy, gx = np.mgrid[py_lo:py_hi, px_lo:px_hi].astype(np.float32)
        dx_r = (gx - float(ring_cx)) / max(1.0, float(r_in))
        dy_r = (gy - float(ring_cy)) / max(1.0, float(r_in))
        dist_r = np.sqrt(dx_r * dx_r + dy_r * dy_r)
        # Smooth antialiased circular mask inside grommet inner lip
        cavity_mask = np.clip((1.02 - dist_r) / 0.08, 0.0, 1.0)
        # Shifted radial gradient: deepest soft charcoal near upper-rim overhang, warmer diffused grey-brown below
        dist_lit = np.sqrt((dx_r - 0.08) ** 2 + (dy_r - 0.36) ** 2)
        lit_t = np.clip(1.0 - dist_lit / 1.38, 0.0, 1.0) ** 1.35
        rim_ao = np.clip((1.0 - dist_r) / 0.24, 0.25, 1.0)
        top_sh = np.clip((dy_r + 0.72) / 1.35, 0.0, 1.0)
        cavity_rgb = (
            np.array([19.0, 18.0, 17.0], dtype=np.float32)[None, None, :] * (1.0 - lit_t * top_sh)[..., None]
            + np.array([62.0, 57.0, 51.0], dtype=np.float32)[None, None, :] * (lit_t * top_sh)[..., None]
        ) * (0.62 + 0.38 * rim_ao)[..., None]
        patch = ring_arr[py_lo:py_hi, px_lo:px_hi]
        ring_arr[py_lo:py_hi, px_lo:px_hi] = (
            patch * (1.0 - cavity_mask[..., None]) + cavity_rgb * cavity_mask[..., None]
        )
        im = Image.fromarray(np.clip(ring_arr, 0.0, 255.0).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(im)
        draw.arc(
            [ring_cx - r_in, ring_cy - r_in, ring_cx + r_in, ring_cy + r_in],
            start=25,
            end=155,
            fill=metal_hl,
            width=2,
        )
    else:
        # Classic editorial cloth hardcover spine: double raised bands + crisp vertical title + volume & imprint
        _draw_raised_band(0.115, with_rule=True)
        _draw_raised_band(0.165, with_rule=False)
        _draw_raised_band(0.825, with_rule=False)
        _draw_raised_band(0.870, with_rule=True)

        # Optional contrasting editorial inset panel on every 3rd book (adds genuine bookshelf variety!)
        if seed % 3 == 0:
            py0, py1 = int(round(0.20 * ch)), int(round(0.79 * ch))
            px0, px1 = int(round(0.17 * cw)), int(round(0.83 * cw))
            draw.rectangle([px0, py0, px1, py1], outline=ink_sub, width=2)

        # Horizontal volume label near head
        if subtitle:
            f_sub = _load_editorial_font(max(16, int(cw * 0.14)), serif=(seed % 2 == 0), bold=True)
            sbb = draw.textbbox((0, 0), subtitle, font=f_sub)
            if (sbb[2] - sbb[0]) <= (x_in1 - x_in0 - 6):
                sx = (cw - (sbb[2] - sbb[0])) // 2 - sbb[0]
                sy = int(round(0.068 * ch)) - (sbb[3] - sbb[1]) // 2 - sbb[1]
                draw.text((sx, sy), subtitle, font=f_sub, fill=ink_sub)

        # Crisp rotated 90 deg clockwise vertical title spanning spine belly (0.21..0.78 height)
        band_w = x_in1 - x_in0 - 14
        band_h = int(round(0.56 * ch))
        use_serif = (seed % 2) == 0
        title_layer = Image.new("RGBA", (band_h, band_w), (0, 0, 0, 0))
        td = ImageDraw.Draw(title_layer)
        t_sz = max(28, int(band_w * 0.56))
        while t_sz > 16:
            f_t = _load_editorial_font(t_sz, serif=use_serif, bold=True)
            bb = td.textbbox((0, 0), title, font=f_t)
            if (bb[2] - bb[0]) <= band_h - 24 and (bb[3] - bb[1]) <= band_w - 10:
                break
            t_sz -= 2
        f_t = _load_editorial_font(t_sz, serif=use_serif, bold=True)
        bb = td.textbbox((0, 0), title, font=f_t)
        tx = (band_h - (bb[2] - bb[0])) // 2 - bb[0]
        ty = (band_w - (bb[3] - bb[1])) // 2 - bb[1]
        # Subtle blind-deboss dark shadow beneath metallic/cream stamped ink
        td.text((tx + 2, ty + 2), title, font=f_t, fill=(14, 12, 10, 145))
        td.text((tx, ty), title, font=f_t, fill=(*ink_main, 245))
        rot_t = title_layer.rotate(-90, expand=True)
        im.paste(rot_t, (x_in0 + 7, int(round(0.215 * ch))), rot_t)

        # Compact publisher/author imprint near foot
        if imprint:
            imp_sz = max(13, int(cw * 0.115))
            while imp_sz > 10:
                f_imp = _load_editorial_font(imp_sz, serif=use_serif, bold=False)
                ibb = draw.textbbox((0, 0), imprint, font=f_imp)
                if (ibb[2] - ibb[0]) <= (x_in1 - x_in0 - 8):
                    break
                imp_sz -= 1
            f_imp = _load_editorial_font(imp_sz, serif=use_serif, bold=False)
            ibb = draw.textbbox((0, 0), imprint, font=f_imp)
            ix = (cw - (ibb[2] - ibb[0])) // 2 - ibb[0]
            iy = int(round(0.922 * ch)) - (ibb[3] - ibb[1]) // 2 - ibb[1]
            draw.text((ix, iy), imprint, font=f_imp, fill=ink_sub)

    im_out = im.resize((width, height), resample=Image.Resampling.LANCZOS)
    return _atomic_save_pil_png(im_out, out_path)


def generate_page_block_texture_png(
    out_path: Path,
    *,
    base_rgb_linear: tuple[float, float, float] = (0.56, 0.49, 0.37),
    seed: int = 0,
    width: int = 512,
    height: int = 512,
) -> Path:
    """Render a cached 512x512 fine horizontal paper-page edge striations PNG with warm cream signature shifts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    base_srgb = np.array(_linear_rgb_to_srgb_u8(base_rgb_linear), dtype=np.float32)

    yy = np.arange(height, dtype=np.float32)[:, None]
    xx = np.arange(width, dtype=np.float32)[None, :]
    # Soft multi-frequency warm paper-page edge striations (p4f #494: subtle cream ~178..222, zero harsh zebra B/W!).
    row_jitter = rng.uniform(-0.020, 0.020, size=(height, 1)).astype(np.float32)
    phase_wobble = 0.45 * np.sin(xx * 0.032 + rng.uniform(0.0, 6.28)) + 0.22 * np.sin(xx * 0.095)
    y_eff = yy + phase_wobble
    sheet_fine = np.sin(y_eff * (2.0 * math.pi / 6.4))
    sheet_med = np.sin(y_eff * (2.0 * math.pi / 14.5) + 1.1)
    # Gentle warm sepia-cream creases every ~42 px marking folded book signatures/gatherings
    sig_phase = (y_eff % 42.0) / 42.0
    sig_gap = -0.068 * np.exp(-((np.minimum(sig_phase, 1.0 - sig_phase) / 0.075) ** 2))
    # Subtle warm-ivory <-> aged-parchment tonal drift per signature block (correlated scalar, zero chromatic stripes!)
    sig_id = np.clip((yy[:, 0] // 42).astype(np.int32), 0, 31)
    sig_shift = rng.normal(0.0, 3.8, size=(32, 1)).astype(np.float32)
    sig_tints = sig_shift * np.array([1.0, 0.94, 0.82], dtype=np.float32)
    sig_tint_map = sig_tints[sig_id][:, None, :]

    # Delicate horizontal leaf striations + fine matte paper-fiber texture
    leaf_mod = 1.0 + 0.045 * sheet_fine + 0.022 * sheet_med + sig_gap + row_jitter
    fiber = rng.normal(0.0, 1.8, size=(height, width, 1)).astype(np.float32)
    # Gentle cover-contact AO along top & bottom edges of page block
    v = yy / max(1.0, float(height - 1))
    cover_ao = (0.89 + 0.11 * np.clip(v / 0.10, 0.0, 1.0)) * (0.89 + 0.11 * np.clip((1.0 - v) / 0.10, 0.0, 1.0))
    # Slight darker left/right corner handling smudge
    u = xx / max(1.0, float(width - 1))
    edge_ao = (0.95 + 0.05 * np.clip(u / 0.06, 0.0, 1.0)) * (0.95 + 0.05 * np.clip((1.0 - u) / 0.06, 0.0, 1.0))

    # Calibrate warm paper target lift toward soft natural cream (~184..220 sRGB) without clipping highlights
    warm_cream = np.clip(base_srgb * 0.55 + np.array([212.0, 206.0, 194.0], dtype=np.float32) * 0.45, 180.0, 224.0)
    arr = (warm_cream[None, None, :] + sig_tint_map) * (leaf_mod * cover_ao * edge_ao)[..., None] + fiber
    return _atomic_save_pil_png(Image.fromarray(np.clip(arr, 152.0, 232.0).astype(np.uint8), mode="RGB"), out_path)


def generate_soundbar_grille_texture_png(
    out_path: Path,
    *,
    width: int = 512,
    height: int = 512,
) -> Path:
    """Render a cached 512x512 matte-black micro-perforated desktop soundbar grille PNG with brushed metal trim."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    rng = np.random.default_rng(20260412)
    yy = np.arange(height, dtype=np.float32)[:, None]
    xx = np.arange(width, dtype=np.float32)[None, :]
    v = yy / max(1.0, float(height - 1))

    # Brushed matte-black anodized aluminum outer housing + soft horizontal curvature sheen
    brush = rng.normal(0.0, 1.4, size=(height, 1)).astype(np.float32) + rng.normal(
        0.0, 0.9, size=(height, width)
    ).astype(np.float32)
    housing_luma = 30.0 + 7.5 * np.sin(v * math.pi) + brush
    arr = np.stack([housing_luma * 0.96, housing_luma * 1.0, housing_luma * 1.06], axis=-1)

    # Top & bottom metallic anodized chamfer trim rails bordering recessed acoustic grille cavity
    gx0, gx1 = 22, width - 22
    gy0, gy1 = 56, height - 56
    # Subtle brushed cool-aluminum top bezel rim (reads crisply under monitor chin!)
    arr[44:51, 14 : width - 14] = (
        np.array([116.0, 122.0, 130.0], dtype=np.float32) + brush[44:51, 14 : width - 14, None]
    )
    arr[51:56, 16 : width - 16] = np.array([8.0, 9.0, 11.0], dtype=np.float32)
    # Lower recessed crease + subtle brushed dark-pewter trim strip resting above walnut riser
    arr[height - 56 : height - 51, 16 : width - 16] = np.array([8.0, 9.0, 11.0], dtype=np.float32)
    arr[height - 51 : height - 45, 14 : width - 14] = np.array([88.0, 92.0, 99.0], dtype=np.float32) + (
        brush[height - 51 : height - 45, 14 : width - 14, None] * 0.8
    )
    # Side recessed border grooves (leaving 0..18 as clean solid dark anodized aluminum end-cap)
    arr[50 : height - 50, 16:22] = np.array([10.0, 11.0, 13.0], dtype=np.float32)
    arr[50 : height - 50, width - 22 : width - 16] = np.array([10.0, 11.0, 13.0], dtype=np.float32)

    # Staggered hexagonal micro-perforated acoustic speaker grille mesh tuned to survive 64-SPP OIDN!
    sub_x = xx[:, gx0:gx1]
    sub_y = yy[gy0:gy1, :]
    pitch_x = 15.6
    pitch_y = 13.5
    row_i = np.floor(sub_y / pitch_y)
    ox = (row_i % 2.0) * (0.5 * pitch_x)
    dx_h = ((sub_x + ox) % pitch_x) - 0.5 * pitch_x
    dy_h = (sub_y % pitch_y) - 0.5 * pitch_y
    dist = np.sqrt(dx_h * dx_h + dy_h * dy_h)
    hole = np.clip((4.75 - dist) / 1.10, 0.0, 1.0)
    # Crisp lower-rim specular glint inside each stamped acoustic perforation
    rim_hl = np.clip((1.0 - np.abs(dist - 5.15) / 0.95), 0.0, 1.0) * np.clip(dy_h / 4.8, 0.0, 1.0)

    # Gentle cylindrical front-grille shading + subtle horizontal dual-driver backing shadow
    u_g = (sub_x - gx0) / max(1.0, float(gx1 - gx0))
    v_g = (sub_y - gy0) / max(1.0, float(gy1 - gy0))
    driver_shadow = 1.0 - 0.16 * np.exp(-(((u_g - 0.5) / 0.24) ** 2 + ((v_g - 0.5) / 0.34) ** 2))
    web_luma = (54.0 + 11.5 * np.sin(v_g * math.pi)) * driver_shadow
    hole_luma = 5.5 * driver_shadow
    grille_val = web_luma * (1.0 - hole) + hole_luma * hole + 24.0 * rim_hl
    # Perimeter cavity AO inside bezel lip
    pad_ao = (
        (0.68 + 0.32 * np.clip(u_g / 0.05, 0.0, 1.0))
        * (0.68 + 0.32 * np.clip((1.0 - u_g) / 0.05, 0.0, 1.0))
        * (0.64 + 0.36 * np.clip(v_g / 0.07, 0.0, 1.0))
        * (0.72 + 0.28 * np.clip((1.0 - v_g) / 0.07, 0.0, 1.0))
    )
    gv = grille_val * pad_ao + brush[gy0:gy1, gx0:gx1] * 0.45
    arr[gy0:gy1, gx0:gx1] = np.stack([gv * 0.95, gv * 0.99, gv * 1.06], axis=-1)

    return _atomic_save_pil_png(Image.fromarray(np.clip(arr, 4.0, 224.0).astype(np.uint8), mode="RGB"), out_path)


def generate_acoustic_felt_panel_png(
    out_path: Path,
    *,
    base_rgb_linear: tuple[float, float, float] = (0.050, 0.056, 0.064),
    with_seams: bool = True,
    width: int = 512,
    height: int = 512,
    seed: int = 0,
) -> Path:
    """Render a cached 512x512 OIDN-proof heathered acoustic woven-felt PNG with stitched vertical bay seams (#320)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    cw, ch = 1024, 384
    base_srgb = np.array(_linear_rgb_to_srgb_u8(base_rgb_linear), dtype=np.float32)

    yy = np.arange(ch, dtype=np.float32)[:, None]
    xx = np.arange(cw, dtype=np.float32)[None, :]
    u = xx / max(1.0, float(cw - 1))
    v = yy / max(1.0, float(ch - 1))

    # p4c (#345): Fine-grain heathered charcoal-slate wool micro-weave (eliminates blotchy grey marbling!).
    mottle_broad = _fbm_2d_field(rng, ch, cw, ((6, 16, 0.55), (14, 36, 0.45)))
    mottle_fine = _fbm_2d_field(rng, ch, cw, ((96, 256, 0.55), (192, 480, 0.45)))
    warp = np.sin(xx * (math.pi / 2.4) + rng.uniform(0.0, 6.28))
    weft = np.sin(yy * (math.pi / 2.4) + rng.uniform(0.0, 6.28))
    twill = np.sin((xx * 0.92 + yy * 0.88) + rng.uniform(0.0, 6.28))
    row_slub = rng.normal(0.0, 0.65, size=(ch, 1)).astype(np.float32)
    col_slub = rng.normal(0.0, 0.65, size=(1, cw)).astype(np.float32)

    # Fine pressed wool heather flecks (single-pixel scale before Lanczos -> crisp tactile weave, zero coarse blotches!)
    fleck = rng.random((ch, cw), dtype=np.float32)
    light_fleck = (fleck > 0.93).astype(np.float32) * 11.0
    dark_fleck = (fleck < 0.08).astype(np.float32) * -9.0

    mod = (
        1.0
        + 0.032 * mottle_broad
        + 0.055 * mottle_fine
        + 0.048 * (warp + weft)
        + 0.030 * twill
        + 0.022 * (row_slub + col_slub)
    )
    arr = base_srgb[None, None, :] * mod[..., None]
    arr += (light_fleck + dark_fleck)[..., None] * np.array([0.96, 1.0, 1.04], dtype=np.float32)
    # Subtle warm/cool merino heather chroma variation
    arr[..., 0] += mottle_fine * 1.8
    arr[..., 2] -= mottle_fine * 1.4

    if with_seams:
        # 4 gently contoured acoustic panel bays separated by subtle recessed tonal V-grooves (NO bright white dashes!)
        bay_u = (u * 4.0) % 1.0
        pillow = 0.96 + 0.05 * np.sqrt(np.clip(1.0 - ((bay_u - 0.5) * 1.92) ** 2, 0.12, 1.0))
        arr *= pillow[..., None]
        for su in (0.25, 0.50, 0.75):
            sx_dist = np.abs(u - su) * cw
            groove = 1.0 - 0.36 * np.exp(-((sx_dist / 2.2) ** 2))
            bevel_l = 1.0 + 0.055 * np.exp(-((((u - su) * cw + 4.0) / 1.8) ** 2))
            bevel_r = 1.0 - 0.045 * np.exp(-((((u - su) * cw - 3.8) / 1.8) ** 2))
            arr *= (groove * bevel_l * bevel_r)[..., None]

    # Perimeter recessed contact AO inside walnut top/side trim & satin anodized aluminum channel
    ao_x = (0.72 + 0.28 * np.clip(u / 0.035, 0.0, 1.0)) * (0.72 + 0.28 * np.clip((1.0 - u) / 0.035, 0.0, 1.0))
    ao_y = (0.68 + 0.32 * np.clip(v / 0.075, 0.0, 1.0)) * (0.74 + 0.26 * np.clip((1.0 - v) / 0.070, 0.0, 1.0))
    arr *= (ao_x * ao_y)[..., None]

    im = Image.fromarray(np.clip(arr, 10.0, 200.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(im)
    py_rng = random.Random(int(seed) ^ 0x51A7E)
    # Fine subtle tonal wool heather threads (low contrast so close-ups look genuinely woven, never scribbled!)
    for _ in range(1400):
        fx0 = py_rng.randint(0, cw - 1)
        fy0 = py_rng.randint(0, ch - 1)
        ang = py_rng.uniform(0.0, 2.0 * math.pi)
        flen = py_rng.uniform(2.5, 6.5)
        fx1 = int(fx0 + math.cos(ang) * flen)
        fy1 = int(fy0 + math.sin(ang) * flen)
        is_hi = py_rng.random() < 0.50
        col = (
            (int(min(175, base_srgb[0] + 15)), int(min(180, base_srgb[1] + 16)), int(min(186, base_srgb[2] + 18)))
            if is_hi
            else (int(max(14, base_srgb[0] - 13)), int(max(14, base_srgb[1] - 13)), int(max(16, base_srgb[2] - 12)))
        )
        draw.line([(fx0, fy0), (fx1, fy1)], fill=col, width=1)

    if with_seams:
        # Ultra-subtle recessed tonal seam lines flanking each V-groove (no distracting bright white dashed stitching!)
        seam_dark = (int(max(10, base_srgb[0] - 18)), int(max(10, base_srgb[1] - 18)), int(max(12, base_srgb[2] - 16)))
        for su in (0.25, 0.50, 0.75):
            sx = int(round(su * cw))
            draw.line([(sx, 10), (sx, ch - 10)], fill=seam_dark, width=2)

    return _atomic_save_pil_png(im.resize((width, height), resample=Image.Resampling.LANCZOS), out_path)


def generate_lcd_screen_reflection_png(
    out_path: Path,
    *,
    width: int = 512,
    height: int = 512,
    seed: int = 0,
) -> Path:
    """Render a cached 512x512 sleeping anti-glare IPS LCD panel map with subtle vertical room-reflection gradient (#320)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    y_norm = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x_norm = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    # Subtle cool ceiling/upper-wall reflection fading smoothly to deep dark-charcoal lower-desk bounce
    top_rgb = np.array([29.0, 34.0, 41.0], dtype=np.float32)
    mid_rgb = np.array([17.0, 20.0, 25.0], dtype=np.float32)
    bot_rgb = np.array([10.0, 11.0, 14.0], dtype=np.float32)
    t_hi = np.clip(y_norm / 0.55, 0.0, 1.0)[..., None]
    t_lo = np.clip((y_norm - 0.55) / 0.45, 0.0, 1.0)[..., None]
    base = np.where(
        y_norm[..., None] <= 0.55,
        top_rgb * (1.0 - t_hi) + mid_rgb * t_hi,
        mid_rgb * (1.0 - t_lo) + bot_rgb * t_lo,
    )
    base = np.broadcast_to(base, (height, width, 3)).copy()

    # p4c (#345): Ultra-smooth diffused upper-corner daylight wash (removes curved speckled reflection band!)
    side_shift = 0.18 if (int(seed) % 2 == 0) else 0.82
    soft_wash = np.exp(-(((x_norm - side_shift) / 0.68) ** 2 + (y_norm / 0.62) ** 2))
    base += (soft_wash * 10.0)[..., None] * np.array([0.90, 0.96, 1.06], dtype=np.float32)

    # Clean smooth dark inner bezel recess vignette (zero pixel speckle noise!)
    ao_x = (0.58 + 0.42 * np.clip(x_norm / 0.045, 0.0, 1.0)) * (
        0.58 + 0.42 * np.clip((1.0 - x_norm) / 0.045, 0.0, 1.0)
    )
    ao_y = (0.54 + 0.46 * np.clip(y_norm / 0.055, 0.0, 1.0)) * (
        0.58 + 0.42 * np.clip((1.0 - y_norm) / 0.055, 0.0, 1.0)
    )
    # Deterministic sub-LSB triangular dither prevents 8-bit banding without visible speckle!
    dither = (
        rng.random((height, width, 1)).astype(np.float32) - rng.random((height, width, 1)).astype(np.float32)
    ) * 0.45
    arr = np.clip(base * (ao_x * ao_y)[..., None] + dither, 4.0, 92.0).astype(np.uint8)
    return _atomic_save_pil_png(Image.fromarray(arr, mode="RGB"), out_path)


def generate_notebook_cover_texture_png(
    out_path: Path,
    *,
    base_rgb_linear: tuple[float, float, float] = (0.018, 0.044, 0.029),
    width: int = 512,
    height: int = 512,
    seed: int = 0,
) -> Path:
    """Render a cached 512x512 textured linen hardcover notebook cover PNG with blind-debossed border rule (#320)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    base_srgb = np.array(_linear_rgb_to_srgb_u8(base_rgb_linear), dtype=np.float32)
    yy = np.arange(height, dtype=np.float32)[:, None]
    xx = np.arange(width, dtype=np.float32)[None, :]
    u = xx / max(1.0, float(width - 1))
    v = yy / max(1.0, float(height - 1))

    warp = np.sin(xx * (math.pi / 2.8) + rng.uniform(0.0, 6.28))
    weft = np.sin(yy * (math.pi / 2.8) + rng.uniform(0.0, 6.28))
    mottle = _fbm_2d_field(rng, height, width, ((8, 8, 0.52), (24, 24, 0.30), (64, 64, 0.18)))
    slub_x = rng.normal(0.0, 0.55, size=(1, width)).astype(np.float32)
    slub_y = rng.normal(0.0, 0.55, size=(height, 1)).astype(np.float32)
    mod = 1.0 + 0.085 * (warp + weft) + 0.13 * mottle + 0.045 * (slub_x + slub_y)
    # Hinge crease near left spine edge + subtle edge wear rub
    hinge = 1.0 - 0.34 * np.exp(-(((u - 0.095) / 0.012) ** 2))
    edge_ao = (
        (0.78 + 0.22 * np.clip(u / 0.04, 0.0, 1.0))
        * (0.78 + 0.22 * np.clip((1.0 - u) / 0.04, 0.0, 1.0))
        * (0.78 + 0.22 * np.clip(v / 0.04, 0.0, 1.0))
        * (0.78 + 0.22 * np.clip((1.0 - v) / 0.04, 0.0, 1.0))
    )
    arr = np.clip(base_srgb[None, None, :] * (mod * hinge * edge_ao)[..., None], 6.0, 225.0).astype(np.uint8)
    im = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(im)
    rule_dark = tuple(int(max(6, c * 0.55)) for c in base_srgb)
    foil = (206, 186, 138) if (seed % 2 == 0) else (196, 198, 200)
    # Blind-debossed double editorial border & subtle centered bookplate foil frame
    draw.rectangle([62, 34, width - 34, height - 34], outline=rule_dark, width=4)
    draw.rectangle([66, 38, width - 38, height - 38], outline=foil, width=2)
    draw.rectangle([176, 164, 376, 260], outline=foil, width=3)
    draw.line([(204, 198), (348, 198)], fill=foil, width=4)
    draw.line([(228, 224), (324, 224)], fill=foil, width=2)
    return _atomic_save_pil_png(im, out_path)


def generate_outdoor_stucco_wall_png(
    out_path: Path,
    *,
    width: int = 512,
    height: int = 512,
    seed: int = 0,
) -> Path:
    """Render a cached 512x512 weathered warm courtyard stucco/concrete wall PNG with expansion joints & ground AO (#320)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    # Render aspect-compensated (1024x384 matches ~8.0x2.4 m outdoor courtyard wall) then resample to 512x512.
    cw, ch = 1024, 384
    y_norm = np.linspace(0.0, 1.0, ch, dtype=np.float32)[:, None]
    x_norm = np.linspace(0.0, 1.0, cw, dtype=np.float32)[None, :]

    # Warm limestone/travertine architectural courtyard stucco (avoids flat untextured void gray!)
    base = np.array([186.0, 180.0, 170.0], dtype=np.float32)[None, None, :]
    trowel_broad = _fbm_2d_field(rng, ch, cw, ((6, 16, 0.50), (14, 38, 0.30), (34, 88, 0.20)))
    stucco_tooth = _fbm_2d_field(rng, ch, cw, ((64, 168, 0.55), (128, 336, 0.45)))
    pebble = rng.normal(0.0, 4.2, size=(ch, cw, 1)).astype(np.float32)
    # Subtle vertical rainwater weathering streaks descending from coping
    streak_1d = _fbm_2d_field(rng, 16, cw, ((4, 32, 0.55), (8, 84, 0.45)))[8:9, :]
    rain_streak = streak_1d * (0.45 + 0.55 * (1.0 - y_norm)) * 8.5

    arr = base * (1.0 + 0.085 * trowel_broad + 0.055 * stucco_tooth)[..., None] + pebble - rain_streak[..., None]
    # Subtle warm/cool mineral variation
    arr[..., 0] += trowel_broad * 4.5
    arr[..., 2] -= trowel_broad * 4.0

    # Faint architectural horizontal precast/stucco reveal joints + staggered vertical panel seams
    for ry in (0.33, 0.67):
        dy = np.abs(y_norm - ry) * ch
        joint = 1.0 - 0.30 * np.exp(-((dy / 2.2) ** 2))
        lip = 1.0 + 0.07 * np.exp(-((((y_norm - ry) * ch - 3.2) / 1.8) ** 2))
        arr *= (joint * lip)[..., None]
    for rx in (0.167, 0.50, 0.833):
        dx = np.abs(x_norm - rx) * cw
        v_mask = ((y_norm < 0.33) | (y_norm >= 0.67)).astype(np.float32)
        arr *= (1.0 - 0.20 * v_mask * np.exp(-((dx / 2.0) ** 2)))[..., None]
    for rx in (0.333, 0.667):
        dx_mid = np.abs(x_norm - rx) * cw
        mid_mask = ((y_norm >= 0.33) & (y_norm < 0.67)).astype(np.float32)
        arr *= (1.0 - 0.20 * mid_mask * np.exp(-((dx_mid / 2.0) ** 2)))[..., None]

    # Subtle weathered damp/ground-contact AO along bottom 14% above courtyard plinth + soft top coping shadow
    bot_ao = 0.74 + 0.26 * np.clip((1.0 - y_norm) / 0.14, 0.0, 1.0)
    top_ao = 0.88 + 0.12 * np.clip(y_norm / 0.06, 0.0, 1.0)
    arr *= (bot_ao * top_ao)[..., None]

    return _atomic_save_pil_png(
        Image.fromarray(np.clip(arr, 24.0, 240.0).astype(np.uint8), mode="RGB").resize(
            (width, height), resample=Image.Resampling.LANCZOS
        ),
        out_path,
    )


def generate_chair_cushion_texture_png(
    out_path: Path,
    *,
    base_rgb_linear: tuple[float, float, float] = (0.365, 0.322, 0.258),
    width: int = 512,
    height: int = 512,
    seed: int = 0,
) -> Path:
    """Render a cached 512x512 OIDN-proof woven oatmeal-linen seat cushion PNG with perimeter seam shading (#338)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    base_srgb = np.array(_linear_rgb_to_srgb_u8(base_rgb_linear), dtype=np.float32)
    yy = np.arange(height, dtype=np.float32)[:, None]
    xx = np.arange(width, dtype=np.float32)[None, :]
    u = xx / max(1.0, float(width - 1))
    v = yy / max(1.0, float(height - 1))

    # Visible cross-woven linen slub texture + organic yarn mottling (survives OIDN denoising!)
    warp = np.sin(xx * (math.pi / 3.0) + rng.uniform(0.0, 6.28))
    weft = np.sin(yy * (math.pi / 3.0) + rng.uniform(0.0, 6.28))
    slub_x = rng.normal(0.0, 0.55, size=(1, width)).astype(np.float32)
    slub_y = rng.normal(0.0, 0.55, size=(height, 1)).astype(np.float32)
    mottle = _fbm_2d_field(rng, height, width, ((6, 6, 0.52), (18, 18, 0.30), (52, 52, 0.18)))
    # Gentle upholstery crown softening (slightly darker near piped edges, subtle organic center tension crease)
    r_edge = np.maximum(np.abs(u - 0.5), np.abs(v - 0.5)) * 2.0
    crown = 1.03 - 0.13 * np.clip((r_edge - 0.55) / 0.45, 0.0, 1.0) ** 1.7
    soft_fold = 0.022 * np.sin((u * 1.6 + v * 1.1) * math.pi + rng.uniform(0.0, 3.14))
    mod = (1.0 + 0.055 * (warp + weft) + 0.085 * mottle + 0.030 * (slub_x + slub_y) + soft_fold) * crown

    arr = np.clip(base_srgb[None, None, :] * mod[..., None], 18.0, 238.0).astype(np.float32)
    # Warm/cool natural flax fiber tint variation
    arr[..., 0] += mottle * 3.8
    arr[..., 2] -= mottle * 4.2
    im = Image.fromarray(np.clip(arr, 18.0, 238.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(im)
    seam_rgb = tuple(int(max(20, c * 0.72)) for c in base_srgb)
    hi_rgb = tuple(int(min(242, c * 1.06)) for c in base_srgb)
    pad = int(round(0.052 * min(width, height)))
    draw.rectangle([pad, pad, width - 1 - pad, height - 1 - pad], outline=seam_rgb, width=3)
    draw.rectangle([pad + 3, pad + 3, width - 4 - pad, height - 4 - pad], outline=hi_rgb, width=1)
    # Subtle dashed perimeter topstitching
    stitch_rgb = tuple(int(max(20, c * 0.62)) for c in base_srgb)
    step = 14
    for pos in range(pad + 8, width - pad - 8, step):
        draw.line([(pos, pad - 4), (pos + 6, pad - 4)], fill=stitch_rgb, width=2)
        draw.line([(pos, height - 1 - pad + 4), (pos + 6, height - 1 - pad + 4)], fill=stitch_rgb, width=2)
    for pos in range(pad + 8, height - pad - 8, step):
        draw.line([(pad - 4, pos), (pad - 4, pos + 6)], fill=stitch_rgb, width=2)
        draw.line([(width - 1 - pad + 4, pos), (width - 1 - pad + 4, pos + 6)], fill=stitch_rgb, width=2)
    return _atomic_save_pil_png(im, out_path)


def generate_outdoor_paver_floor_png(
    out_path: Path,
    *,
    width: int = 512,
    height: int = 512,
    seed: int = 0,
) -> Path:
    """Render a cached 512x512 tileable sunlit travertine/limestone courtyard paver floor PNG (#338)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and out_path.stat().st_size > 1024:
        return out_path
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    rows, cols = 4, 4
    yy = np.arange(height, dtype=np.float32)[:, None]
    xx = np.arange(width, dtype=np.float32)[None, :]
    row_h = float(height) / float(rows)
    col_w = float(width) / float(cols)
    row_idx = np.floor(yy / row_h).astype(np.int32) % rows
    x_shift = (xx + (row_idx % 2) * (0.5 * col_w)) % float(width)
    col_idx = np.floor(x_shift / col_w).astype(np.int32) % cols

    # Per-flagstone subtle warm limestone tonal & hue variation (tileable across edges!)
    tile_val = rng.uniform(0.91, 1.08, size=(rows, cols)).astype(np.float32)
    tile_warm = rng.uniform(-5.5, 5.5, size=(rows, cols)).astype(np.float32)
    val_map = tile_val[row_idx, col_idx]
    warm_map = tile_warm[row_idx, col_idx]

    broad = _fbm_2d_field(rng, height, width, ((8, 8, 0.50), (20, 20, 0.30), (56, 56, 0.20)))
    grain = _fbm_2d_field(rng, height, width, ((96, 96, 0.60), (192, 192, 0.40)))
    speck = rng.normal(0.0, 4.5, size=(height, width, 1)).astype(np.float32)
    base = np.array([162.0, 154.0, 141.0], dtype=np.float32)[None, None, :]
    arr = base * (val_map * (1.0 + 0.08 * broad + 0.05 * grain))[..., None] + speck
    arr[..., 0] += warm_map + broad * 3.5
    arr[..., 2] -= warm_map + broad * 3.0

    # Recessed running-bond mortar grout lines with soft chamfer lip
    dy_local = np.minimum(yy % row_h, row_h - (yy % row_h))
    dx_local = np.minimum(x_shift % col_w, col_w - (x_shift % col_w))
    d_edge = np.minimum(dy_local, dx_local)
    grout = np.clip((d_edge - 2.6) / 2.2, 0.0, 1.0)
    grout_rgb = np.array([96.0, 91.0, 84.0], dtype=np.float32)[None, None, :]
    chamfer = 1.0 + 0.045 * np.exp(-(((d_edge - 5.2) / 1.8) ** 2))
    arr = arr * chamfer[..., None] * grout[..., None] + grout_rgb * (1.0 - grout[..., None])
    return _atomic_save_pil_png(
        Image.fromarray(np.clip(arr, 28.0, 228.0).astype(np.uint8), mode="RGB"),
        out_path,
    )


def _blender_apply_planar_box_uvs(obj: Any, *, plane: Literal["xz", "xy", "yz"] = "xz") -> None:
    """Apply normalized [0, 1]^2 planar UV layer `TraceGrain` onto an axis-aligned box face (`xz`, `xy`, or `yz`)."""
    _blender_apply_scale(obj)
    mesh = getattr(obj, "data", None)
    if mesh is None:
        return
    uv_layers = getattr(mesh, "uv_layers", None)
    polys = getattr(mesh, "polygons", None)
    verts = getattr(mesh, "vertices", None)
    loops = getattr(mesh, "loops", None)
    if uv_layers is None or polys is None or verts is None or loops is None or not verts:
        return
    uv_layer = uv_layers.get(TRACE_GRAIN_UV_LAYER) if hasattr(uv_layers, "get") else None
    if uv_layer is None and hasattr(uv_layers, "new"):
        uv_layer = uv_layers.new(name=TRACE_GRAIN_UV_LAYER)
    if uv_layer is None:
        return
    with contextlib.suppress(AttributeError, TypeError):
        uv_layer.active = True
    with contextlib.suppress(AttributeError, TypeError):
        uv_layer.active_render = True

    xs = [float(v.co[0]) for v in verts]
    ys = [float(v.co[1]) for v in verts]
    zs = [float(v.co[2]) for v in verts]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    z0, z1 = min(zs), max(zs)
    dx = max(1.0e-5, x1 - x0)
    dy = max(1.0e-5, y1 - y0)
    dz = max(1.0e-5, z1 - z0)
    uv_data = uv_layer.data
    for poly in polys:
        for li in poly.loop_indices:
            co = verts[loops[li].vertex_index].co
            if plane == "yz":
                u = (float(co[1]) - y0) / dy
                v = (float(co[2]) - z0) / dz
            else:
                u = (float(co[0]) - x0) / dx
                v = ((float(co[2]) - z0) / dz) if plane == "xz" else ((float(co[1]) - y0) / dy)
            uv_data[li].uv = (u, v)


def _blender_apply_box_page_uvs(obj: Any, *, orientation: Literal["horizontal", "vertical"] = "horizontal") -> None:
    """Apply `TraceGrain` UVs so horizontal page-edge lines wrap cleanly across every exposed fore-edge face."""
    _blender_apply_scale(obj)
    mesh = getattr(obj, "data", None)
    if mesh is None:
        return
    uv_layers = getattr(mesh, "uv_layers", None)
    polys = getattr(mesh, "polygons", None)
    verts = getattr(mesh, "vertices", None)
    loops = getattr(mesh, "loops", None)
    if uv_layers is None or polys is None or verts is None or loops is None or not verts:
        return
    uv_layer = uv_layers.get(TRACE_GRAIN_UV_LAYER) if hasattr(uv_layers, "get") else None
    if uv_layer is None and hasattr(uv_layers, "new"):
        uv_layer = uv_layers.new(name=TRACE_GRAIN_UV_LAYER)
    if uv_layer is None:
        return
    with contextlib.suppress(AttributeError, TypeError):
        uv_layer.active = True
    with contextlib.suppress(AttributeError, TypeError):
        uv_layer.active_render = True
    xs = [float(v.co[0]) for v in verts]
    ys = [float(v.co[1]) for v in verts]
    zs = [float(v.co[2]) for v in verts]
    x0, dx = min(xs), max(1.0e-5, max(xs) - min(xs))
    y0, dy = min(ys), max(1.0e-5, max(ys) - min(ys))
    z0, dz = min(zs), max(1.0e-5, max(zs) - min(zs))
    uv_data = uv_layer.data
    for poly in polys:
        nx, ny, nz = abs(float(poly.normal[0])), abs(float(poly.normal[1])), abs(float(poly.normal[2]))
        for li in poly.loop_indices:
            co = verts[loops[li].vertex_index].co
            if orientation == "horizontal":
                if nx >= ny and nx >= nz:
                    u, v = (float(co[1]) - y0) / dy, (float(co[2]) - z0) / dz
                elif ny >= nx and ny >= nz:
                    u, v = (float(co[0]) - x0) / dx, (float(co[2]) - z0) / dz
                else:
                    u, v = (float(co[0]) - x0) / dx, 0.5
            else:
                if nz >= nx and nz >= ny:
                    u, v = (float(co[1]) - y0) / dy, (float(co[0]) - x0) / dx
                elif ny >= nx and ny >= nz:
                    u, v = (float(co[2]) - z0) / dz, (float(co[0]) - x0) / dx
                else:
                    u, v = (float(co[1]) - y0) / dy, 0.5
            uv_data[li].uv = (u, v)


def _blender_apply_soundbar_box_uvs(obj: Any) -> None:
    """Map micro-perforated grille on +/-Y faces and solid brushed anodized chassis border on +/-X, +/-Z faces."""
    _blender_apply_scale(obj)
    mesh = getattr(obj, "data", None)
    if mesh is None:
        return
    uv_layers = getattr(mesh, "uv_layers", None)
    polys = getattr(mesh, "polygons", None)
    verts = getattr(mesh, "vertices", None)
    loops = getattr(mesh, "loops", None)
    if uv_layers is None or polys is None or verts is None or loops is None or not verts:
        return
    uv_layer = uv_layers.get(TRACE_GRAIN_UV_LAYER) if hasattr(uv_layers, "get") else None
    if uv_layer is None and hasattr(uv_layers, "new"):
        uv_layer = uv_layers.new(name=TRACE_GRAIN_UV_LAYER)
    if uv_layer is None:
        return
    with contextlib.suppress(AttributeError, TypeError):
        uv_layer.active = True
    with contextlib.suppress(AttributeError, TypeError):
        uv_layer.active_render = True
    xs = [float(v.co[0]) for v in verts]
    ys = [float(v.co[1]) for v in verts]
    zs = [float(v.co[2]) for v in verts]
    x0, dx = min(xs), max(1.0e-5, max(xs) - min(xs))
    y0, dy = min(ys), max(1.0e-5, max(ys) - min(ys))
    z0, dz = min(zs), max(1.0e-5, max(zs) - min(zs))
    uv_data = uv_layer.data
    for poly in polys:
        nx, ny, nz = abs(float(poly.normal[0])), abs(float(poly.normal[1])), abs(float(poly.normal[2]))
        for li in poly.loop_indices:
            co = verts[loops[li].vertex_index].co
            if ny >= nx and ny >= nz:
                u = (float(co[0]) - x0) / dx
                v = (float(co[2]) - z0) / dz
            elif nx >= ny and nx >= nz:
                # Sample clean brushed dark anodized aluminum end-cap region [0.005, 0.025]
                u = 0.005 + 0.020 * ((float(co[1]) - y0) / dy)
                v = (float(co[2]) - z0) / dz
            else:
                # Sample clean solid dark top/bottom housing border [0.015, 0.065]
                u = (float(co[0]) - x0) / dx
                v = 0.015 + 0.050 * ((float(co[1]) - y0) / dy)
            uv_data[li].uv = (u, v)


def _blender_make_textured_image_material(
    name: str,
    image_path: Path,
    fallback_rgb: tuple[float, float, float],
    *,
    roughness: float = 0.42,
    specular_ior_level: float = 0.45,
    coat_weight: float = 0.10,
    coat_roughness: float = 0.28,
    bump_strength: float = 0.0,
    bump_distance: float = 0.0003,
    sheen_weight: float = 0.0,
) -> Any:
    """Build a crisp FLAT sRGB image material driven by `TraceGrain` planar UVs with optional luminance micro-bump."""
    if (
        bpy is None
        or not image_path.exists()
        or not hasattr(bpy.data, "images")
        or not hasattr(bpy.data.images, "load")
    ):
        return _blender_make_material(
            name,
            fallback_rgb,
            roughness=roughness,
            specular_ior_level=specular_ior_level,
            coat_weight=coat_weight,
            coat_roughness=coat_roughness if coat_weight > 0.0 else None,
            sheen_weight=sheen_weight,
        )
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None or not hasattr(nt.nodes, "new"):
        return mat
    uv_node = nt.nodes.new("ShaderNodeUVMap")
    if hasattr(uv_node, "uv_map"):
        uv_node.uv_map = TRACE_GRAIN_UV_LAYER
    img = bpy.data.images.load(str(image_path), check_existing=True)
    if hasattr(img, "colorspace_settings"):
        img.colorspace_settings.name = "sRGB"
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    if hasattr(tex, "projection"):
        tex.projection = "FLAT"
    nt.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior_level)
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = float(sheen_weight)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(coat_weight)
    if coat_weight > 0.0 and "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = float(coat_roughness)
    if bump_strength > 0.0 and "Normal" in bsdf.inputs:
        rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
        bump = nt.nodes.new("ShaderNodeBump")
        if hasattr(bump, "inputs"):
            if "Strength" in bump.inputs:
                bump.inputs["Strength"].default_value = float(bump_strength)
            if "Distance" in bump.inputs:
                bump.inputs["Distance"].default_value = float(bump_distance)
        nt.links.new(tex.outputs["Color"], rgb2bw.inputs["Color"])
        nt.links.new(rgb2bw.outputs["Val"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _blender_make_frosted_window_material(
    name: str,
    image_path: Path,
    *,
    emission_strength: float = 1.05,
) -> Any:
    """Soft frosted daylight glass shader: camera-ray-only sky glow + glass specular coat (zero Layer-O shadow drift!)."""
    fallback_rgb = (0.78, 0.82, 0.86)
    if (
        bpy is None
        or not image_path.exists()
        or not hasattr(bpy.data, "images")
        or not hasattr(bpy.data.images, "load")
    ):
        return _blender_make_material(
            name,
            fallback_rgb,
            roughness=0.18,
            specular_ior_level=0.55,
            coat_weight=0.38,
            coat_roughness=0.10,
        )
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None or not hasattr(nt.nodes, "new"):
        return mat
    uv_node = nt.nodes.new("ShaderNodeUVMap")
    if hasattr(uv_node, "uv_map"):
        uv_node.uv_map = TRACE_GRAIN_UV_LAYER
    img = bpy.data.images.load(str(image_path), check_existing=True)
    if hasattr(img, "colorspace_settings"):
        img.colorspace_settings.name = "sRGB"
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    if hasattr(tex, "projection"):
        tex.projection = "FLAT"
    nt.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.18
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.55
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.38
    if "Coat Roughness" in bsdf.inputs:
        bsdf.inputs["Coat Roughness"].default_value = 0.10
    em_col_key = (
        "Emission Color" if "Emission Color" in bsdf.inputs else ("Emission" if "Emission" in bsdf.inputs else None)
    )
    if em_col_key is not None:
        nt.links.new(tex.outputs["Color"], bsdf.inputs[em_col_key])
    if "Emission Strength" in bsdf.inputs:
        # Gate emission strictly to camera rays so Layer-O direct/indirect front-desk shadows are 100% invariant!
        lp = nt.nodes.new("ShaderNodeLightPath")
        mul = nt.nodes.new("ShaderNodeMath")
        if hasattr(mul, "operation"):
            mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = float(emission_strength)
        nt.links.new(lp.outputs["Is Camera Ray"], mul.inputs[0])
        nt.links.new(mul.outputs["Value"], bsdf.inputs["Emission Strength"])
    return mat


def plan_workstation_cluster_parts(
    blueprint: SceneBlueprint,
) -> list[tuple[str, str, AABB3D]]:
    """Plan a target-independent coherent workstation cluster strictly outside non-target obstacles & query region (#224).

    Monitor layouts place a `0.55 x 0.30 m x 2 mm` charcoal felt desk mat + `0.35 x 0.12 m` keyboard +
    `0.10 x 0.06 m` mouse when collision-free & referent-disjoint; non-monitor indoor layouts (or tight
    monitor fronts) place a neat matte notebook + coaster cluster. Strictly 0 target dependence & 0 penetrations!
    """
    if blueprint.environment not in ("indoor", "outdoor"):
        return []
    table_obj = next((o for o in blueprint.objects if o.category in ("desk", "table")), None)
    if table_obj is None:
        return []
    tbox = table_obj.aabb()
    z0 = float(tbox.z_max)
    tx0, tx1 = tbox.x_min + 0.04, tbox.x_max - 0.04
    ty0, ty1 = tbox.y_min + 0.03, tbox.y_max - 0.03

    # Build strictly target-independent protected referent keys and obstacle exclusion zones!
    non_target_objs = [o for o in blueprint.objects if not o.is_target and o.category not in ("desk", "table")]
    protected_keys: set[str] = set()
    protected_keys.update(_canonical_referent_keys(blueprint.target_category_noun, blueprint.target_referent))
    for o in non_target_objs:
        protected_keys.update(_canonical_referent_keys(o.category_noun or o.category, o.label))
        protected_keys.update(_canonical_referent_keys(o.category))

    occ_obj = next((o for o in non_target_objs if o.object_id == blueprint.occluder_object_id), None)
    is_monitor_layout = occ_obj is not None and occ_obj.category == "monitor"

    # Exclude all non-target objects (expanded 30 mm; 15 mm for side_cabinet so compact keyboard pad fits neatly!)
    # plus query search region + behind-occluder/sliver corridor!
    blocked: list[AABB3D] = [
        o.aabb().expanded(0.015 if o.category == "side_cabinet" else 0.030) for o in non_target_objs
    ]
    if blueprint.task_family != "T3":
        q_reg = blueprint.query.region
        blocked.append(
            AABB3D(
                q_reg.x_min - 0.04,
                q_reg.y_min - 0.04,
                z0 - 0.05,
                q_reg.x_max + 0.04,
                q_reg.y_max + 0.04,
                z0 + 0.35,
            )
        )
    if occ_obj is not None:
        ob = occ_obj.aabb()
        blocked.append(AABB3D(ob.x_min - 0.24, ob.y_max - 0.02, z0 - 0.05, ob.x_max + 0.24, ty1 + 0.05, z0 + 0.35))
    # Also exclude front target placement corridors strictly by task_family (NEVER branching on sub_bucket -> zero cue!)
    if blueprint.task_family == "T3":
        has_dir_anchor = any(o.object_id == "facing_anchor" for o in non_target_objs)
        sub_obj = next((o for o in non_target_objs if o.object_id == "subject_anchor"), None)
        if has_dir_anchor:
            # Exclude ALL possible directed-anchor target zones across facing_camera/facing_away/side_on!
            blocked.extend(
                [
                    AABB3D(-0.68, -0.18, z0 - 0.05, -0.24, 0.22, z0 + 0.35),
                    AABB3D(0.24, -0.18, z0 - 0.05, 0.68, 0.22, z0 + 0.35),
                    AABB3D(-0.20, -0.48, z0 - 0.05, 0.24, 0.48, z0 + 0.35),
                ]
            )
        elif sub_obj is not None and sub_obj.category == "chair":
            # Exclude ALL possible floor-chair target zones across facing_camera/facing_away/side_on!
            blocked.extend(
                [
                    AABB3D(-0.95, -0.48, z0 - 0.05, -0.44, 0.48, z0 + 0.35),
                    AABB3D(0.44, -0.48, z0 - 0.05, 0.95, -0.02, z0 + 0.35),
                ]
            )
        else:
            blocked.append(AABB3D(-0.82, -0.38, z0 - 0.05, 0.82, 0.44, z0 + 0.35))
    else:
        occ_cx_b = occ_obj.position_world[0] if occ_obj is not None else 0.0
        sign_b = _visible_target_side_sign(
            blueprint.hidden_archetype, occ_cx_b, tie_seed=_family_index_from_id(blueprint.family_id)
        )
        half_occ = 0.5 * occ_obj.width_m if occ_obj is not None else 0.18
        tx_est = max(tx0 + 0.12, min(tx1 - 0.12, occ_cx_b + sign_b * max(0.38, half_occ + 0.14)))
        blocked.append(AABB3D(tx_est - 0.18, -0.44, z0 - 0.05, tx_est + 0.18, -0.02, z0 + 0.35))
        if blueprint.hidden_archetype == "booth_flanks_open_rear":
            # Exclude open-side target & behind-flank sliver peeking zones for booth layouts (strictly sub_bucket-invariant).
            tx_booth = max(tx0 + 0.12, min(tx1 - 0.12, occ_cx_b + sign_b * (half_occ + 0.24)))
            blocked.append(AABB3D(tx_booth - 0.24, -0.46, z0 - 0.05, tx_booth + 0.24, 0.24, z0 + 0.35))
            for fl_obj in non_target_objs:
                if fl_obj.object_id in ("booth_flank_0", "booth_flank_1"):
                    fb = fl_obj.aabb()
                    blocked.append(
                        AABB3D(fb.x_min - 0.26, fb.y_max - 0.02, z0 - 0.05, fb.x_max + 0.26, ty1 + 0.05, z0 + 0.35)
                    )

    def _box_clear(box: AABB3D) -> bool:
        if box.x_min < tx0 or box.x_max > tx1 or box.y_min < ty0 or box.y_max > ty1:
            return False
        return not any(box.intersects(b, eps=0.0) for b in blocked)

    can_nb_coaster = not _referent_keys_overlap(
        _canonical_referent_keys("notebook", "book") | _canonical_referent_keys("coaster", "plate"), protected_keys
    )
    # p4d (#359): Blocky procedural keyboard + mouse cuboid bricks disabled (caused 3/3 unanimous QA20 misses);
    # prefer clean debossed linen hardcover notebook + walnut coaster, with flat felt desk-mat fallback!
    if can_nb_coaster:
        # Neat matte cloth notebook (0.18 x 0.24 x 0.014 m) + walnut/cork coaster (0.095 x 0.095 x 0.005 m)
        cand_nb_zones = [
            (-0.56, -0.26, 0.165, -0.02),
            (0.56, -0.26, -0.165, -0.02),
            (0.62, -0.30, 0.165, -0.02),
            (-0.62, -0.30, -0.165, -0.02),
            (0.68, -0.31, 0.165, -0.02),
            (-0.68, -0.31, -0.165, -0.02),
            (0.70, -0.32, 0.155, -0.02),
            (-0.70, -0.32, -0.155, -0.02),
            (-0.74, -0.26, 0.0, 0.21),
            (0.74, -0.26, 0.0, 0.21),
            (-0.76, -0.10, 0.0, -0.21),
            (0.76, -0.10, 0.0, -0.21),
            (-0.78, 0.12, 0.0, 0.20),
            (0.78, 0.12, 0.0, 0.20),
            (-0.34, -0.28, 0.165, -0.02),
            (0.34, -0.28, -0.165, -0.02),
            (0.0, -0.32, 0.165, -0.02),
            (0.66, 0.24, -0.165, 0.02),
            (-0.66, 0.24, 0.165, 0.02),
            (0.0, 0.26, 0.165, -0.01),
            (0.24, 0.26, -0.165, -0.01),
            (-0.24, 0.26, 0.165, -0.01),
            (0.42, -0.31, 0.155, -0.01),
            (-0.42, -0.31, -0.155, -0.01),
            (0.42, 0.31, 0.155, 0.01),
            (-0.42, 0.31, -0.155, 0.01),
        ]
        for nb_w, nb_d, co_s, zones in (
            (0.18, 0.24, 0.095, cand_nb_zones),
            (
                0.145,
                0.20,
                0.085,
                [
                    (0.82, 0.10, 0.0, 0.19),
                    (-0.82, 0.10, 0.0, 0.19),
                    (0.82, -0.06, 0.0, -0.19),
                    (-0.82, -0.06, 0.0, -0.19),
                    (-0.78, 0.11, 0.0, -0.19),
                    (0.78, 0.11, 0.0, -0.19),
                    (0.76, 0.24, -0.15, 0.02),
                    (-0.76, 0.24, 0.15, 0.02),
                    (0.76, -0.28, -0.15, 0.02),
                    (-0.76, -0.28, 0.15, 0.02),
                    (0.18, -0.28, -0.15, 0.0),
                    (-0.18, -0.28, 0.15, 0.0),
                    (0.18, 0.28, -0.15, 0.0),
                    (-0.18, 0.28, 0.15, 0.0),
                    (0.32, 0.0, -0.15, 0.0),
                    (-0.32, 0.0, 0.15, 0.0),
                ],
            ),
        ):
            for cx_n, cy_n, co_dx, co_dy in zones:
                nb_box_env = AABB3D.from_center_extents((cx_n, cy_n, z0 + 0.015), (nb_w, nb_d, 0.030))
                co_cx = cx_n + co_dx
                co_cy = cy_n + co_dy
                co_box_env = AABB3D.from_center_extents((co_cx, co_cy, z0 + 0.015), (co_s, co_s, 0.030))
                if not (_box_clear(nb_box_env) and _box_clear(co_box_env)):
                    continue
                cov_t = 0.0022
                pg_h = 0.0096
                nb_bot = AABB3D.from_center_extents((cx_n, cy_n, z0 + 0.5 * cov_t), (nb_w, nb_d, cov_t))
                nb_pg = AABB3D.from_center_extents(
                    (cx_n, cy_n, z0 + cov_t + 0.5 * pg_h), (nb_w - 0.006, nb_d - 0.006, pg_h)
                )
                nb_top = AABB3D.from_center_extents((cx_n, cy_n, z0 + cov_t + pg_h + 0.5 * cov_t), (nb_w, nb_d, cov_t))
                nb_band = AABB3D.from_center_extents(
                    (cx_n + 0.30 * nb_w, cy_n, z0 + 2.0 * cov_t + pg_h + 0.0005), (0.010, nb_d, 0.001)
                )
                coaster = AABB3D.from_center_extents((co_cx, co_cy, z0 + 0.0025), (co_s, co_s, 0.005))
                return [
                    ("ws_notebook_bot", "ws_notebook_cover", nb_bot),
                    ("ws_notebook_pages", "ws_paper", nb_pg),
                    ("ws_notebook_top", "ws_notebook_cover", nb_top),
                    ("ws_notebook_band", "ws_chassis", nb_band),
                    ("ws_coaster", "ws_coaster_wood", coaster),
                ]
    # p4e (#477): Bare 2 mm `ws_desk_mat` fallback disabled (OIDN denoises fine felt noise into a flat solid-grey
    # rectangle whenever a book/plate blocks `can_nb_coaster`); leave clean horizontal PBR wood desk instead.
    _ = is_monitor_layout
    return []


def _make_blender_render_fn(
    blueprint: SceneBlueprint,
    pass_root: Path,
    cuda_info_holder: dict[str, Any],
    *,
    allow_procedural_fallback: bool = False,
) -> Any:
    """Create the Cycles CUDA render callback used by both standard families and Bundles A–D."""
    art_cache_dir = _shared_prop_texture_cache_dir()
    ws_parts_plan = plan_workstation_cluster_parts(blueprint)

    def _populate_scene(objs: Any) -> dict[str, Any]:
        spawned_groups: list[tuple[ObjectPose3D, list[Any]]] = []
        measured_bounds: dict[str, AABB3D] = {}
        for obj in objs:
            parts = _blender_spawn_object(
                obj,
                allow_procedural_fallback=allow_procedural_fallback,
                measured_bounds_out=measured_bounds,
                surface_textures=blueprint.surface_textures,
                texture_cache_dir=art_cache_dir,
                partition=blueprint.partition,
            )
            spawned_groups.append((obj, parts))
        wall_objs: list[Any] = []
        if len(objs) > 1:
            # p4c (#345): Render ALL scenes (indoor & outdoor) inside crisp enclosed 2K PBR rooms with varied
            # interior matte wall paint & subtle floor finish tones (zero stretched 512x512 concrete backdrop!).
            wall_tex = blueprint.surface_textures.get("wall_plaster")
            floor_tex = blueprint.surface_textures.get("floor")
            wood_tex = blueprint.surface_textures.get("desk_wood")
            wall_rep = _texture_repeat_pair(wall_tex, (3.00, 3.00))
            floor_rep = _texture_repeat_pair(floor_tex, (1.90, 1.90))
            wood_rep = _texture_repeat_pair(wood_tex, (1.80, 1.80))
            _paint_name, wall_rgb_med, trim_rgb_med, floor_mul = select_indoor_room_palette(
                blueprint.partition, blueprint.seed, blueprint.family_id, blueprint.environment
            )
            floor_fb_rgb = (
                round(min(0.95, 0.24 * floor_mul[0]), 4),
                round(min(0.95, 0.19 * floor_mul[1]), 4),
                round(min(0.95, 0.15 * floor_mul[2]), 4),
            )
            eff_arch_bounds = blueprint.scaffold.room_bounds
            if blueprint.environment == "outdoor":
                # Keep outdoor rooms at realistic architectural study/sunroom proportions while enclosing all cameras!
                cam_xs = [c.position_world[0] for c in blueprint.cameras] or [0.0]
                cam_ys = [c.position_world[1] for c in blueprint.cameras] or [-1.2]
                cam_zs = [c.position_world[2] for c in blueprint.cameras] or [1.2]
                eff_arch_bounds = AABB3D(
                    max(float(eff_arch_bounds.x_min), min(-2.65, min(cam_xs) - 0.50)),
                    max(float(eff_arch_bounds.y_min), min(-2.65, min(cam_ys) - 0.50)),
                    0.0,
                    min(float(eff_arch_bounds.x_max), max(2.65, max(cam_xs) + 0.50)),
                    min(float(eff_arch_bounds.y_max), max(2.85, max(cam_ys) + 0.55))
                    if eff_arch_bounds.y_max > 1.20
                    else float(eff_arch_bounds.y_max),
                    max(2.75, max(cam_zs) + 0.65),
                )

            # P1 Plaster Wall (#224/#345): varied paint median, rough 0.74-0.92, Spec=0.35, tangent normal 0.20,
            # honoring true Poly Haven physical capture scale (3.0 m — NO 1.2 m override!).
            wall_mat = _blender_make_pbr_surface_material(
                "mat_room_wall_plaster",
                wall_tex,
                wall_rgb_med,
                fallback_roughness=0.84,
                min_roughness=0.74,
                max_roughness=0.92,
                repeat_size_m=wall_rep[0],
                bump_strength=0.20,
                override_repeat_size_m=False,
                target_linear_median=wall_rgb_med,
                specular_ior_level=0.35,
                coat_weight=0.0,
                allow_procedural_fallback=allow_procedural_fallback,
            )
            _add_subtle_drywall_stipple_to_material(wall_mat)
            floor_mat = _blender_make_pbr_surface_material(
                "mat_room_floor",
                floor_tex,
                floor_fb_rgb,
                fallback_roughness=0.62,
                min_roughness=0.42,
                max_roughness=0.78,
                repeat_size_m=floor_rep[0],
                is_wood=True,
                bump_strength=0.28,
                specular_ior_level=0.50,
                coat_weight=0.08,
                coat_roughness=0.32,
                allow_procedural_fallback=allow_procedural_fallback,
            )
            baseboard_mat = _blender_make_material(
                "mat_room_baseboard", trim_rgb_med, roughness=0.64, specular_ior_level=0.42
            )
            fixture_mat = _blender_make_material(
                "mat_room_fixture", (0.72, 0.72, 0.70), roughness=0.72, specular_ior_level=0.38
            )
            frame_mat = _blender_make_dark_walnut_pbr_material(
                "mat_room_wall_frame",
                blueprint.surface_textures,
                (0.080, 0.042, 0.022),
                value_scale=0.34,
                sat_scale=1.08,
                min_roughness=0.47,
                max_roughness=0.63,
                repeat_size_m=wood_rep[0],
                bump_strength=0.35,
                target_linear_median=(0.080, 0.042, 0.022),
                allow_procedural_fallback=allow_procedural_fallback,
            )
            art_mat = _blender_make_material(
                "mat_room_wall_art", (0.76, 0.74, 0.69), roughness=0.86, specular_ior_level=0.32
            )
            art_style = select_wall_art_style_for_scene(blueprint.partition, blueprint.seed, blueprint.family_id)
            art_png = generate_procedural_wall_art_png(art_style, art_cache_dir / f"{art_style}_{TEX_GEN_VERSION}.png")
            art_inner_mat = _blender_make_textured_image_material(
                f"mat_room_wall_art_print_{art_style}",
                art_png,
                (0.42, 0.44, 0.40),
                roughness=0.44,
                specular_ior_level=0.42,
                coat_weight=0.12,
                coat_roughness=0.34,
            )
            window_trim_mat = _blender_make_material(
                "mat_room_window_trim", trim_rgb_med, roughness=0.66, specular_ior_level=0.42
            )
            win_tag = "l" if blueprint.window_side < 0.0 else "r"
            win_seed = int(hashlib.sha256(f"{blueprint.partition}:window:{win_tag}".encode()).hexdigest()[:8], 16)
            window_png = generate_frosted_window_pane_png(
                art_cache_dir / f"frosted_window_{blueprint.partition}_{win_tag}_{TEX_GEN_VERSION}_512.png",
                seed=win_seed,
            )
            window_glass_mat = _blender_make_frosted_window_material(
                "mat_room_window_glass", window_png, emission_strength=1.05
            )
            outlet_plate_mat = _blender_make_material(
                "mat_room_outlet_plate", (0.66, 0.65, 0.62), roughness=0.56, specular_ior_level=0.42
            )
            outlet_recess_mat = _blender_make_material(
                "mat_room_outlet_recess", (0.09, 0.09, 0.10), roughness=0.72, specular_ior_level=0.35
            )
            role_mats = {
                "wall_plaster": (wall_mat, wall_rgb_med, 0.84),
                "floor": (floor_mat, floor_fb_rgb, 0.62),
                "baseboard": (baseboard_mat, trim_rgb_med, 0.64),
                "fixture": (fixture_mat, (0.72, 0.72, 0.70), 0.72),
                "wall_frame": (frame_mat, (0.080, 0.042, 0.022), 0.55),
                "wall_art": (art_mat, (0.76, 0.74, 0.69), 0.86),
                "wall_art_inner": (art_inner_mat, (0.42, 0.44, 0.40), 0.28),
                "window_trim": (window_trim_mat, trim_rgb_med, 0.66),
                "window_glass": (window_glass_mat, (0.82, 0.86, 0.90), 0.18),
                "outlet_plate": (outlet_plate_mat, (0.66, 0.65, 0.62), 0.56),
                "outlet_recess": (outlet_recess_mat, (0.09, 0.09, 0.10), 0.72),
            }
            wall_slug = str(((blueprint.surface_textures or {}).get("wall_plaster") or {}).get("source_slug") or "")
            skip_chair_rail = "concrete" in wall_slug.lower()
            for arch_name, arch_role, arch_box in build_indoor_room_architecture_boxes(
                eff_arch_bounds, window_side=blueprint.window_side
            ):
                if skip_chair_rail and arch_name.startswith("room_chair_rail_"):
                    continue
                rmat, rrgb, rrough = role_mats[arch_role]
                arch_obj = _blender_spawn_box(
                    arch_name,
                    arch_box.center,
                    arch_box.extents,
                    ROOM_ARCH_PASS_INDEX,
                    rrgb,
                    roughness=rrough,
                    material=rmat,
                )
                if arch_role == "wall_plaster":
                    w_axis = (0.0, 1.0, 0.0) if ("left" in arch_name or "right" in arch_name) else (1.0, 0.0, 0.0)
                    _blender_apply_metric_uv_layer(
                        arch_obj, grain_axis=w_axis, repeat_size_m=wall_rep, seed_key=arch_name
                    )
                elif arch_role == "floor":
                    _blender_apply_metric_uv_layer(
                        arch_obj, grain_axis=(1.0, 0.0, 0.0), repeat_size_m=floor_rep, seed_key=arch_name
                    )
                elif arch_role == "wall_frame":
                    f_axis = (0.0, 0.0, 1.0) if ("left" in arch_name or "right" in arch_name) else (1.0, 0.0, 0.0)
                    _blender_apply_metric_uv_layer(
                        arch_obj, grain_axis=f_axis, repeat_size_m=wood_rep, seed_key=arch_name
                    )
                    _blender_apply_box_bevel(arch_obj, width=0.002, segments=2)
                elif arch_role == "wall_art":
                    _blender_apply_box_bevel(arch_obj, width=0.002, segments=2)
                elif arch_role == "wall_art_inner":
                    _blender_apply_planar_box_uvs(arch_obj, plane="xz")
                elif arch_role == "window_glass":
                    _blender_apply_planar_box_uvs(arch_obj, plane="yz")
                elif arch_role in ("baseboard", "outlet_plate"):
                    _blender_apply_box_bevel(arch_obj, width=0.0015, segments=2)
                wall_objs.append(arch_obj)

            # Spawn coherent target-independent workstation cluster (desk mat + keyboard + mouse OR notebook + coaster)
            ws_spawned_objs: list[Any] = []
            if ws_parts_plan:
                ws_mat_seed = int(hashlib.sha256(f"{blueprint.partition}:ws_felt_mat".encode()).hexdigest()[:8], 16)
                ws_felt_png = generate_acoustic_felt_panel_png(
                    art_cache_dir / f"ws_felt_mat_{blueprint.partition}_{TEX_GEN_VERSION}_512.png",
                    base_rgb_linear=(0.036, 0.040, 0.046),
                    with_seams=False,
                    seed=ws_mat_seed,
                )
                ws_felt_mat = _blender_make_textured_image_material(
                    "mat_ws_felt_mat",
                    ws_felt_png,
                    (0.036, 0.040, 0.046),
                    roughness=0.86,
                    specular_ior_level=0.30,
                    coat_weight=0.0,
                    sheen_weight=0.20,
                    bump_strength=0.22,
                    bump_distance=0.0005,
                )
                ws_chassis_mat = _blender_make_material(
                    "mat_ws_chassis", (0.055, 0.060, 0.065), roughness=0.44, metallic=0.15, specular_ior_level=0.46
                )
                ws_metal_mat = _blender_make_material("mat_ws_metal", (0.48, 0.49, 0.51), roughness=0.36, metallic=1.0)
                kb_atlas_png = generate_keyboard_keycap_atlas_png(
                    art_cache_dir / f"keyboard_keycaps_{blueprint.partition}_{TEX_GEN_VERSION}.png",
                    partition=blueprint.partition,
                )
                ws_keycaps_mat = _blender_make_textured_image_material(
                    "mat_ws_keycaps",
                    kb_atlas_png,
                    (0.04, 0.042, 0.046),
                    roughness=0.56,
                    specular_ior_level=0.42,
                    coat_weight=0.0,
                )
                ws_nb_seed = int(hashlib.sha256(f"{blueprint.partition}:ws_nb_cover".encode()).hexdigest()[:8], 16)
                ws_nb_png = generate_notebook_cover_texture_png(
                    art_cache_dir / f"ws_nb_cover_{blueprint.partition}_{TEX_GEN_VERSION}_512.png",
                    base_rgb_linear=(0.014, 0.032, 0.068),
                    seed=ws_nb_seed,
                )
                ws_nb_mat = _blender_make_textured_image_material(
                    "mat_ws_nb_cover",
                    ws_nb_png,
                    (0.014, 0.032, 0.068),
                    roughness=0.80,
                    specular_ior_level=0.35,
                    coat_weight=0.0,
                    sheen_weight=0.18,
                    bump_strength=0.22,
                    bump_distance=0.0004,
                )
                ws_pg_seed = int(hashlib.sha256(f"{blueprint.partition}:ws_pages".encode()).hexdigest()[:8], 16)
                ws_pages_png = generate_page_block_texture_png(
                    art_cache_dir / f"ws_pages_{blueprint.partition}_{TEX_GEN_VERSION}_512.png",
                    base_rgb_linear=(0.565, 0.500, 0.388),
                    seed=ws_pg_seed,
                )
                ws_paper_mat = _blender_make_textured_image_material(
                    "mat_ws_paper",
                    ws_pages_png,
                    (0.565, 0.500, 0.388),
                    roughness=0.88,
                    specular_ior_level=0.28,
                    coat_weight=0.0,
                    bump_strength=0.18,
                    bump_distance=0.0003,
                )
                ws_coaster_mat = _blender_make_dark_walnut_pbr_material(
                    "mat_ws_coaster",
                    blueprint.surface_textures,
                    (0.295, 0.215, 0.132),
                    value_scale=0.60,
                    repeat_size_m=wood_rep[0],
                    target_linear_median=(0.295, 0.215, 0.132),
                    allow_procedural_fallback=allow_procedural_fallback,
                )
                ws_mat_map = {
                    "ws_felt_mat": (ws_felt_mat, (0.045, 0.050, 0.056), 0.82),
                    "ws_chassis": (ws_chassis_mat, (0.055, 0.060, 0.065), 0.44),
                    "ws_keycaps": (ws_keycaps_mat, (0.04, 0.042, 0.046), 0.56),
                    "ws_metal": (ws_metal_mat, (0.48, 0.49, 0.51), 0.36),
                    "ws_notebook_cover": (ws_nb_mat, (0.009, 0.023, 0.058), 0.80),
                    "ws_paper": (ws_paper_mat, (0.650, 0.570, 0.430), 0.86),
                    "ws_coaster_wood": (ws_coaster_mat, (0.120, 0.064, 0.034), 0.55),
                }
                for ws_name, ws_role, ws_box in ws_parts_plan:
                    wmat, wrgb, wrough = ws_mat_map[ws_role]
                    ws_obj = _blender_spawn_box(
                        ws_name,
                        ws_box.center,
                        ws_box.extents,
                        WORKSTATION_PASS_INDEX,
                        wrgb,
                        roughness=wrough,
                        material=wmat,
                    )
                    if ws_role in ("ws_keycaps", "ws_felt_mat"):
                        _blender_apply_planar_box_uvs(ws_obj, plane="xy")
                    elif ws_role == "ws_paper":
                        _blender_apply_box_page_uvs(ws_obj, orientation="horizontal")
                    elif ws_role == "ws_coaster_wood":
                        _blender_apply_metric_uv_layer(
                            ws_obj, grain_axis=(1.0, 0.0, 0.0), repeat_size_m=wood_rep, seed_key=ws_name
                        )
                        _blender_apply_box_bevel(ws_obj, width=0.001, segments=1)
                    elif ws_role == "ws_notebook_cover":
                        _blender_apply_planar_box_uvs(ws_obj, plane="xy")
                        _blender_apply_box_bevel(ws_obj, width=0.002, segments=2)
                    elif ws_role == "ws_chassis":
                        _blender_apply_box_bevel(ws_obj, width=0.002, segments=2)
                    else:
                        _blender_apply_scale(ws_obj)
                    wall_objs.append(ws_obj)
                    ws_spawned_objs.append(ws_obj)
            extra_colliders = [("workstation_cluster", ws_spawned_objs)] if ws_spawned_objs else None
            return _verify_scene_evaluated_physics(
                spawned_groups,
                wall_objs,
                max_tris=blueprint.render_config.max_tris,
                extra_collider_groups=extra_colliders,
            )
        return {"evaluated_tri_count": _evaluated_loop_triangles([p for _, ps in spawned_groups for p in ps])}

    def _cycles_render(
        objs: Any,
        cam: CameraSpec,
        tag: str,
        is_mask_only: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tag_pass_dir = pass_root / tag
        tag_pass_dir.mkdir(parents=True, exist_ok=True)
        needs_mask = is_mask_only or (
            not tag.endswith("_cf_world2") and not tag.endswith("_w2") and not tag.endswith("_beauty_only")
        )
        timings = cuda_info_holder.setdefault(
            "pass_timings", {"mask_passes": 0, "beauty_passes": 0, "mask_sec": 0.0, "beauty_sec": 0.0}
        )

        _blender_clear_scene()
        scene = bpy.context.scene
        phys_info = _populate_scene(objs)
        if blueprint.environment == "indoor":
            for obj in objs:
                if obj.category == "open_back_box":
                    _spawn_cubby_shelf_light(scene, obj.aabb())
        if len(objs) > 1:
            prev_phys = cuda_info_holder.get("physics") or {}
            prev_max = int(prev_phys.get("max_evaluated_tri_count", prev_phys.get("evaluated_tri_count", 0)))
            cur_tris = int(phys_info.get("evaluated_tri_count", 0))
            phys_info["max_evaluated_tri_count"] = max(prev_max, cur_tris)
            cuda_info_holder["physics"] = phys_info
        _blender_setup_camera_and_lighting(
            scene,
            cam,
            blueprint.environment,
            hdri_local_path=blueprint.hdri_local_path,
            hdri_yaw_deg=blueprint.hdri_yaw_deg,
            window_side=blueprint.window_side,
            allow_procedural_fallback=allow_procedural_fallback,
        )

        index_ob = np.zeros((blueprint.render_config.height_px, blueprint.render_config.width_px), dtype=np.float32)
        z_depth = np.zeros_like(index_ob)

        if needs_mask:
            t_m0 = time.perf_counter()
            mask_info = configure_cycles_cuda(scene, blueprint.render_config, is_mask_only=True)
            _blender_setup_pass_compositor(scene, tag_pass_dir, write_passes=True)
            mask_png = tag_pass_dir / "mask_rgb.png"
            scene.frame_set(1)
            scene.render.filepath = str(mask_png)
            bpy.ops.render.render(write_still=True)

            index_ob = _blender_load_single_channel_exr(tag_pass_dir / "index_ob_0001.exr")
            z_depth = _blender_load_single_channel_exr(tag_pass_dir / "depth_0001.exr")
            timings["mask_passes"] = int(timings["mask_passes"]) + 1
            timings["mask_sec"] = round(float(timings["mask_sec"]) + (time.perf_counter() - t_m0), 3)

            if is_mask_only:
                cuda_info_holder.setdefault("mask_pass", mask_info)
                dummy_rgb = np.zeros((index_ob.shape[0], index_ob.shape[1], 3), dtype=np.uint8)
                return dummy_rgb, index_ob, z_depth

        t_b0 = time.perf_counter()
        beauty_info = configure_cycles_cuda(scene, blueprint.render_config, is_mask_only=False)
        cuda_info_holder.update(beauty_info)
        _blender_setup_pass_compositor(scene, tag_pass_dir, write_passes=False)
        beauty_png = tag_pass_dir / "rgb.png"
        scene.frame_set(1)
        scene.render.filepath = str(beauty_png)
        bpy.ops.render.render(write_still=True)
        rgb_u8 = np.asarray(ImageOps.exif_transpose(Image.open(beauty_png)).convert("RGB"), dtype=np.uint8)
        timings["beauty_passes"] = int(timings["beauty_passes"]) + 1
        timings["beauty_sec"] = round(float(timings["beauty_sec"]) + (time.perf_counter() - t_b0), 3)
        return rgb_u8, index_ob, z_depth

    return _cycles_render


def rebuild_scaffold_with_measured_bounds(
    blueprint: SceneBlueprint,
    measured_bounds: dict[str, AABB3D],
) -> SceneBlueprint:
    """Persist post-grounding measured world AABBs into `SceneScaffold` BEFORE `next_view_label` (Spec 1.2.1).

    Preserves multi-wall slab geometry for hollow enclosures (`opaque_box`, `open_top_enclosure`,
    `open_back_enclosure`) so interior cavities are never collapsed into a solid box, while updating
    every solid non-target object (solid occluders, landmarks, clutter, support desk) with its exact
    measured post-grounding world `AABB3D`.
    """
    if not measured_bounds:
        return blueprint

    occ_id = blueprint.occluder_object_id or blueprint.scaffold.occluder_id
    occ_pose_bp = next((o for o in blueprint.objects if o.object_id == occ_id), None)
    is_opaque_crate_occ = blueprint.is_opaque_enclosure or (
        occ_pose_bp is not None and occ_pose_bp.category == "opaque_box"
    )
    is_hollow_box = is_opaque_crate_occ or blueprint.hidden_archetype in (
        "open_top_enclosure",
        "open_back_enclosure",
    )
    new_occ_box = measured_bounds.get(occ_id, blueprint.scaffold.occluder_box)

    enclosure_walls: tuple[AABB3D, ...] = ()
    if is_hollow_box:
        if is_opaque_crate_occ:
            enclosure_walls = sealed_enclosure_wall_boxes(new_occ_box, wall_thickness=ENCLOSURE_WALL_THICKNESS_M)
        elif blueprint.hidden_archetype == "open_top_enclosure":
            enclosure_walls = open_enclosure_wall_boxes(
                new_occ_box, open_face="top", wall_thickness=ENCLOSURE_WALL_THICKNESS_M
            )
        elif blueprint.hidden_archetype == "open_back_enclosure":
            enclosure_walls = open_enclosure_wall_boxes(
                new_occ_box, open_face="back", wall_thickness=ENCLOSURE_WALL_THICKNESS_M
            )

    solid_obstacles: list[AABB3D] = []
    for obj in blueprint.objects:
        if obj.is_target:
            continue
        if is_hollow_box and obj.object_id == occ_id:
            continue  # Never collapse a hollow enclosure's open cavity into a single solid box!
        if obj.category in ("desk", "table"):
            # Preserve 35 mm slab + apron + 4 legs colliders so under-desk space stays genuinely open!
            solid_obstacles.extend(part_box for _, part_box in desk_part_boxes(obj))
            continue
        solid_obstacles.append(measured_bounds.get(obj.object_id, obj.aabb()))

    new_scaffold = SceneScaffold(
        scene_id=blueprint.scaffold.scene_id,
        family_id=blueprint.scaffold.family_id,
        environment=blueprint.scaffold.environment,
        room_bounds=blueprint.scaffold.room_bounds,
        support_surfaces=blueprint.scaffold.support_surfaces,
        obstacles=enclosure_walls + tuple(solid_obstacles),
        occluder_id=blueprint.scaffold.occluder_id,
        occluder_box=new_occ_box,
        is_opaque_enclosure=blueprint.scaffold.is_opaque_enclosure,
        visible_walls=blueprint.scaffold.visible_walls,
    )
    new_query = (
        replace(blueprint.query, occluder_centroid=new_occ_box.center)
        if blueprint.query.occluder_centroid is not None
        else blueprint.query
    )
    return replace(blueprint, scaffold=new_scaffold, query=new_query)


def measure_non_target_world_bounds_blender(
    blueprint: SceneBlueprint,
    *,
    allow_procedural_fallback: bool = False,
) -> dict[str, AABB3D]:
    """Spawn target-deleted non-target scene objects in Blender and return exact post-grounding world AABBs."""
    if bpy is None:
        raise RuntimeError("measure_non_target_world_bounds_blender requires Blender's `bpy` runtime")
    _blender_clear_scene()
    measured_bounds: dict[str, AABB3D] = {}
    for obj in blueprint.objects:
        if obj.is_target:
            continue
        _blender_spawn_object(
            obj,
            allow_procedural_fallback=allow_procedural_fallback,
            measured_bounds_out=measured_bounds,
            surface_textures=blueprint.surface_textures,
            texture_cache_dir=_shared_prop_texture_cache_dir(),
            partition=blueprint.partition,
        )
        if obj.object_id not in measured_bounds:
            measured_bounds[obj.object_id] = obj.aabb()
    return measured_bounds


def render_blueprint_blender(
    blueprint: SceneBlueprint,
    output_root: Path,
    *,
    output_mode: OutputMode | None = None,
    include_abstention_option: bool | None = None,
    allow_procedural_fallback: bool = False,
    diagnose_t1_rejections: bool = False,
) -> dict[str, Any]:
    """Render a SceneBlueprint inside Headless Blender 4.2 Cycles CUDA and export certified records + certificates."""
    if bpy is None:
        raise RuntimeError("render_blueprint_blender requires Blender's `bpy` runtime")

    pass_root = Path(tempfile.gettempdir()) / "trace_passes" / blueprint.family_id
    pass_root.mkdir(parents=True, exist_ok=True)
    cuda_info_holder: dict[str, Any] = {}
    drop_info: dict[str, str] = {}
    rejected_pairs: list[dict[str, Any]] = []

    recs: list[FactorySampleRecord] = []
    try:
        try:
            # Persist target-free post-grounding world AABBs into SceneScaffold BEFORE next_view_label (Spec 1.2.1)!
            measured_bounds = measure_non_target_world_bounds_blender(
                blueprint, allow_procedural_fallback=allow_procedural_fallback
            )
            blueprint = rebuild_scaffold_with_measured_bounds(blueprint, measured_bounds)
            cuda_info_holder["measured_scaffold_objects"] = len(measured_bounds)

            cycles_render = _make_blender_render_fn(
                blueprint, pass_root, cuda_info_holder, allow_procedural_fallback=allow_procedural_fallback
            )
            recs = _certify_and_export_with_renderer(
                blueprint,
                output_root,
                cycles_render,
                output_mode=output_mode,
                include_abstention_option=include_abstention_option,
                drop_reason_out=drop_info,
                rejected_t1_pairs=rejected_pairs if diagnose_t1_rejections else None,
            )
        except ValueError as exc:
            # Grounding/stability/penetration/tri-budget failure fails closed and records explicit drop reason!
            drop_info["reason"] = f"physics_failed:{exc}"
    finally:
        shutil.rmtree(pass_root, ignore_errors=True)

    return {
        "family_id": blueprint.family_id,
        "scene_id": blueprint.scene_id,
        "partition": blueprint.partition,
        "hdri_id": blueprint.hdri_id,
        "n_records": len(recs),
        "drop_reason": drop_info.get("reason") if not recs else None,
        **({"rejected_t1_pairs": rejected_pairs} if rejected_pairs else {}),
        "cuda_info": cuda_info_holder,
    }


def render_bundle_blender(
    family_index: int,
    bundle_type: BundleType,
    output_root: Path,
    *,
    seed: int = 42,
    partition: PartitionName = "val",
    manifest: V5AssetManifest | None = None,
    output_mode: OutputMode = "inspect",
    include_abstention_option: bool | None = None,
    environment: EnvironmentKind | None = None,
    allow_procedural_fallback: bool = False,
) -> dict[str, Any]:
    """Render a complete TRACE-CF-Bench bundle (A–D) in Headless Blender 4.2 Cycles CUDA."""
    if bpy is None:
        raise RuntimeError("render_bundle_blender requires Blender's `bpy` runtime")

    fam_id = f"fam_{partition}_{bundle_type}_{family_index:05d}"
    pass_root = Path(tempfile.gettempdir()) / "trace_passes" / fam_id
    pass_root.mkdir(parents=True, exist_ok=True)
    cuda_info_holder: dict[str, Any] = {}
    drop_info: dict[str, str] = {}

    def _measure_scaffold(bp: SceneBlueprint) -> dict[str, AABB3D]:
        bounds = measure_non_target_world_bounds_blender(bp, allow_procedural_fallback=allow_procedural_fallback)
        cuda_info_holder["measured_scaffold_objects"] = len(bounds)
        return bounds

    recs: list[FactorySampleRecord] = []
    try:
        try:
            recs = _export_cf_bundle_with_renderer(
                family_index,
                bundle_type,
                output_root,
                lambda bp: _make_blender_render_fn(
                    bp, pass_root, cuda_info_holder, allow_procedural_fallback=allow_procedural_fallback
                ),
                seed=seed,
                partition=partition,
                manifest=manifest,
                output_mode=output_mode,
                include_abstention_option=include_abstention_option,
                environment=environment,
                drop_reason_out=drop_info,
                scaffold_measurer=_measure_scaffold,
            )
        except ValueError as exc:
            drop_info["reason"] = f"physics_failed:{exc}"
    finally:
        shutil.rmtree(pass_root, ignore_errors=True)

    diag_dir = output_root / "families" / fam_id / "bundle_d_failure_diag"
    return {
        "family_id": fam_id,
        "scene_id": fam_id,
        "bundle_type": bundle_type,
        "partition": partition,
        "n_records": len(recs),
        "drop_reason": drop_info.get("reason") if not recs else None,
        "diagnostics_dir": str(diag_dir) if diag_dir.exists() else None,
        "cuda_info": cuda_info_holder,
    }


def run_blender_gate2_geometry_regressions(
    asset_manifest_path: str | None = None,
) -> dict[str, Any]:
    """Execute Section 2 Gate 2 real Blender 4.2.3 geometry regressions (grounding, normals, decimation, BVH)."""
    if bpy is None:
        raise RuntimeError("run_blender_gate2_geometry_regressions requires Blender's `bpy` runtime")

    checks: dict[str, dict[str, Any]] = {}
    desk_z = 0.75

    # 1. Rotated parentless root (both direct Z-grounding AND full glTF spawn with 90-deg X rotated root)
    _blender_clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=0.20, location=(0.3, -0.2, 1.4))
    rot_cube = bpy.context.active_object
    rot_cube.rotation_euler = (0.5 * math.pi, 0.0, 0.75)
    box_rot = _ground_object_group_to_support(
        [rot_cube], [rot_cube], desk_z, object_id="gate2_rotated_root", check_stability=True
    )
    gap_rot = box_rot.z_min - desk_z
    checks["rotated_parentless_root"] = {"passed": 0.0 <= gap_rot <= MAX_GROUNDING_GAP_M, "gap_m": round(gap_rot, 7)}

    # 2. Nested nonuniform transforms (parent empty scaled (1.5, 0.7, 2.0) + rotated -> child empty -> mesh)
    _blender_clear_scene()
    p_empty = bpy.data.objects.new("nested_parent", None)
    bpy.context.scene.collection.objects.link(p_empty)
    p_empty.location = (0.1, 0.2, 1.2)
    p_empty.scale = (1.5, 0.7, 2.0)
    p_empty.rotation_euler = (0.0, 0.0, 0.6)
    c_empty = bpy.data.objects.new("nested_child", None)
    bpy.context.scene.collection.objects.link(c_empty)
    c_empty.location = (0.05, -0.04, 0.12)
    c_empty.parent = p_empty
    bpy.ops.mesh.primitive_cube_add(size=0.14, location=(0.0, 0.0, 0.0))
    nested_mesh = bpy.context.active_object
    nested_mesh.parent = c_empty
    box_nested = _ground_object_group_to_support(
        [p_empty], [nested_mesh], desk_z, object_id="gate2_nested_nonuniform", check_stability=True
    )
    gap_nested = box_nested.z_min - desk_z
    checks["nested_nonuniform_transforms"] = {
        "passed": 0.0 <= gap_nested <= MAX_GROUNDING_GAP_M,
        "gap_m": round(gap_nested, 7),
    }

    # 3. Multi-mesh asset post-decimation + flat-authored normals preservation
    _blender_clear_scene()
    decim_passed = False
    decim_detail: dict[str, Any] = {}
    if asset_manifest_path and Path(asset_manifest_path).exists():
        manifest = V5AssetManifest.load(Path(asset_manifest_path))
        decim_cands = [a for a in (*manifest.heroes, *manifest.clutter) if a.requires_decimation]
        if decim_cands:
            cand = decim_cands[0]
            full_p = str(Path(manifest.asset_root) / cand.local_path)
            cand_ext = _effective_mesh_extents(cand.asset_id, cand.bbox_extents_m)
            bounds_map: dict[str, AABB3D] = {}
            pose_dec = ObjectPose3D(
                object_id="gate2_decim_gltf",
                pass_index=2,
                asset_id=cand.asset_id,
                label=cand.referent,
                category=cand.category_noun,
                position_world=(0.0, 0.0, desk_z + 0.5 * cand_ext[2]),
                forward_world=(0.0, 1.0, 0.0),
                width_m=cand_ext[0],
                depth_m=cand_ext[1],
                height_m=cand_ext[2],
                mesh_local_path=full_p,
                requires_decimation=True,
                decimate_target_tris=HERO_DECIMATE_TRI_CAP,
                support_surface_z=desk_z,
            )
            spawned = _blender_spawn_gltf_asset(
                pose_dec, allow_procedural_fallback=False, measured_bounds_out=bounds_map
            )
            assert spawned is not None
            post_tris = _evaluated_loop_triangles(spawned)
            gap_d = bounds_map["gate2_decim_gltf"].z_min - desk_z
            # Align per-asset ceiling with non-tearing `MIN_SAFE_DECIMATE_RATIO = 0.18` floor (#183)!
            effective_cap = max(
                HERO_DECIMATE_TRI_CAP,
                int(math.ceil(float(cand.tri_count) * MIN_SAFE_DECIMATE_RATIO)) + 250,
            )
            decim_passed = (
                (0.0 <= gap_d <= MAX_GROUNDING_GAP_M) and (post_tris <= effective_cap) and (post_tris < MAX_SCENE_TRIS)
            )
            decim_detail = {
                "asset_id": cand.asset_id,
                "pre_tris": cand.tri_count,
                "post_tris": post_tris,
                "effective_cap": effective_cap,
                "gap_m": round(gap_d, 7),
            }
    if not decim_detail:
        # Synthetic high-poly 2-mesh asset post-decimation fallback
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=0.06, location=(0.0, 0.0, 1.0))
        m1 = bpy.context.active_object
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=5, radius=0.05, location=(0.08, 0.0, 1.0))
        m2 = bpy.context.active_object
        for mo in (m1, m2):
            dmod = mo.modifiers.new(name="TraceDecimate", type="DECIMATE")
            dmod.ratio = 0.05
        box_d = _ground_object_group_to_support(
            [m1, m2], [m1, m2], desk_z, object_id="gate2_decim_synth", check_stability=False
        )
        post_tris = _evaluated_loop_triangles([m1, m2])
        gap_d = box_d.z_min - desk_z
        decim_passed = (0.0 <= gap_d <= MAX_GROUNDING_GAP_M) and (post_tris <= HERO_DECIMATE_TRI_CAP)
        decim_detail = {"asset_id": "synthetic_2mesh_icosphere", "post_tris": post_tris, "gap_m": round(gap_d, 7)}
    checks["multi_mesh_post_decimation"] = {"passed": decim_passed, **decim_detail}

    # 4. Flat-authored normals preserved (verify glTF spawn path preserves flat corner normals & never forces smooth!)
    _blender_clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=0.14, location=(0.0, 0.0, 0.82))
    flat_cube = bpy.context.active_object
    for poly in flat_cube.data.polygons:
        poly.use_smooth = False
    tmp_gltf = Path(tempfile.gettempdir()) / "gate2_flat_cube.glb"
    flat_ok = True
    min_normal_dot = 1.0
    if hasattr(bpy.ops, "export_scene") and hasattr(bpy.ops.export_scene, "gltf"):
        bpy.ops.export_scene.gltf(filepath=str(tmp_gltf), export_format="GLB")
        _blender_clear_scene()
        pose_flat = ObjectPose3D(
            object_id="gate2_flat",
            pass_index=3,
            asset_id="gate2_flat",
            label="cube",
            category="box",
            position_world=(0.0, 0.0, desk_z + 0.07),
            forward_world=(0.0, 1.0, 0.0),
            width_m=0.14,
            depth_m=0.14,
            height_m=0.14,
            mesh_local_path=str(tmp_gltf),
            support_surface_z=desk_z,
        )
        flat_meshes = _blender_spawn_gltf_asset(pose_flat, allow_procedural_fallback=False)
        assert flat_meshes is not None
        deps = bpy.context.evaluated_depsgraph_get()
        for mo in flat_meshes:
            ev = mo.evaluated_get(deps)
            ev_mesh = ev.to_mesh()
            try:
                corner_norms = getattr(ev_mesh, "corner_normals", None)
                if corner_norms is not None and len(corner_norms) == len(ev_mesh.loops):
                    for poly in ev_mesh.polygons:
                        fn = poly.normal
                        for li in poly.loop_indices:
                            cn = corner_norms[li].vector
                            dot_v = float(fn.x * cn.x + fn.y * cn.y + fn.z * cn.z)
                            min_normal_dot = min(min_normal_dot, dot_v)
                else:
                    if any(poly.use_smooth for poly in ev_mesh.polygons):
                        flat_ok = False
            finally:
                ev.to_mesh_clear()
        flat_ok = flat_ok and (min_normal_dot >= 0.999)
        tmp_gltf.unlink(missing_ok=True)
    checks["flat_authored_normals_preserved"] = {"passed": flat_ok, "min_corner_face_dot": round(min_normal_dot, 6)}

    # 5. Procedural grounding & occupied-bounds parity (torso, chair, stapler, monitor)
    proc_cases = [
        ("person", "cc0_torso_articulated", (0.46, 0.26, 0.85), True),
        ("chair", "cc0_chair_oriented", (0.54, 0.50, 0.90), True),
        ("stapler", "cc0_stapler", (0.14, 0.09, 0.09), True),
        ("monitor", "cc0_monitor_27", (0.22, 0.07, 0.38), True),
    ]
    proc_results: dict[str, Any] = {}
    all_proc_ok = True
    for cat, aid, (pw, pd, ph), has_front in proc_cases:
        _blender_clear_scene()
        pose_p = ObjectPose3D(
            object_id=f"gate2_{cat}",
            pass_index=4,
            asset_id=aid,
            label=cat,
            category=cat,
            position_world=(0.0, 0.0, desk_z + 0.5 * ph),
            forward_world=(0.0, -1.0, 0.0),
            width_m=pw,
            depth_m=pd,
            height_m=ph,
            has_intrinsic_front=has_front,
            support_surface_z=desk_z,
        )
        mb: dict[str, AABB3D] = {}
        _blender_spawn_object(pose_p, allow_procedural_fallback=True, measured_bounds_out=mb)
        box_m = mb[pose_p.object_id]
        expected_box = pose_p.aabb()
        gap_p = box_m.z_min - desk_z
        within_xy = (
            box_m.x_min >= expected_box.x_min - 0.005
            and box_m.x_max <= expected_box.x_max + 0.005
            and box_m.y_min >= expected_box.y_min - 0.005
            and box_m.y_max <= expected_box.y_max + 0.005
        )
        ok_p = (0.0 <= gap_p <= MAX_GROUNDING_GAP_M) and within_xy
        all_proc_ok = all_proc_ok and ok_p
        proc_results[cat] = {"passed": ok_p, "gap_m": round(gap_p, 7), "within_xy_bounds": within_xy}
    checks["procedural_grounding_and_bounds"] = {"passed": all_proc_ok, "details": proc_results}

    # 6. Enclosure +0.02 m floor grounding + zero wall-slab penetration
    _blender_clear_scene()
    enc_inner_z = desk_z + ENCLOSURE_WALL_THICKNESS_M
    enc_pose = ObjectPose3D(
        object_id="gate2_enc",
        pass_index=4,
        asset_id="cc0_opaque_crate",
        label="opaque box",
        category="opaque_box",
        position_world=(0.0, 0.16, desk_z + 0.15),
        forward_world=(0.0, -1.0, 0.0),
        width_m=0.34,
        depth_m=0.32,
        height_m=0.30,
        is_occluder=True,
        support_surface_z=desk_z,
    )
    tgt_enc_pose = ObjectPose3D(
        object_id="gate2_enc_tgt",
        pass_index=5,
        asset_id="cc0_mug_ceramic",
        label="mug",
        category="mug",
        position_world=(0.0, 0.16, enc_inner_z + 0.055),
        forward_world=(0.0, 1.0, 0.0),
        width_m=0.10,
        depth_m=0.10,
        height_m=0.11,
        is_target=True,
        support_surface_z=enc_inner_z,
    )
    enc_bounds: dict[str, AABB3D] = {}
    enc_parts = _blender_spawn_object(enc_pose, allow_procedural_fallback=True, measured_bounds_out=enc_bounds)
    tgt_parts = _blender_spawn_object(tgt_enc_pose, allow_procedural_fallback=True, measured_bounds_out=enc_bounds)
    enc_phys = _verify_scene_evaluated_physics([(enc_pose, enc_parts), (tgt_enc_pose, tgt_parts)], [])
    gap_enc_tgt = enc_bounds["gate2_enc_tgt"].z_min - enc_inner_z
    checks["enclosure_plus_20mm_floor"] = {
        "passed": (0.0 <= gap_enc_tgt <= MAX_GROUNDING_GAP_M) and enc_phys["penetration_count"] == 0,
        "gap_m": round(gap_enc_tgt, 7),
        **enc_phys,
    }

    # 7. Target-independent scaffold bounds + full-scene tri budget & unique pass IDs
    loaded_m = (
        V5AssetManifest.load(Path(asset_manifest_path))
        if (asset_manifest_path and Path(asset_manifest_path).exists())
        else None
    )
    bp_full = generate_scene_blueprint(
        0, seed=42, task_family="T1", sub_bucket="hidden", environment="indoor", partition="val", manifest=loaded_m
    )
    _blender_clear_scene()
    b_with_t: dict[str, AABB3D] = {}
    grp_with_t = [
        (
            o,
            _blender_spawn_object(
                o,
                allow_procedural_fallback=(loaded_m is None),
                measured_bounds_out=b_with_t,
                surface_textures=bp_full.surface_textures,
            ),
        )
        for o in bp_full.objects
    ]
    full_phys = _verify_scene_evaluated_physics(grp_with_t, [], max_tris=MAX_SCENE_TRIS)

    _blender_clear_scene()
    b_no_t: dict[str, AABB3D] = {}
    for o in bp_full.objects:
        if not o.is_target:
            _blender_spawn_object(
                o,
                allow_procedural_fallback=(loaded_m is None),
                measured_bounds_out=b_no_t,
                surface_textures=bp_full.surface_textures,
            )
    non_target_ids = sorted(b_no_t.keys())
    bounds_identical = all(b_with_t[k] == b_no_t[k] for k in non_target_ids)
    checks["full_scene_invariants"] = {
        "passed": bounds_identical and full_phys["evaluated_tri_count"] < MAX_SCENE_TRIS,
        "target_independent_non_target_bounds": bounds_identical,
        **full_phys,
    }

    all_passed = all(bool(v["passed"]) for v in checks.values())
    return {"passed": all_passed, "checks": checks}


def run_blender_gate4_controls(
    output_root: Path,
    asset_manifest_path: str | None = None,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute Section 2 Gate 4 repeatability + known shadow-leak & reflection-leak negative controls on L4."""
    if bpy is None:
        raise RuntimeError("run_blender_gate4_controls requires Blender's `bpy` runtime")

    loaded_m = (
        V5AssetManifest.load(Path(asset_manifest_path))
        if (asset_manifest_path and Path(asset_manifest_path).exists())
        else None
    )
    allow_fb = loaded_m is None
    ctrl_dir = output_root / "gate4_controls"
    ctrl_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}

    # 1. Same-seed 64-SPP Cycles CUDA + OIDN repeatability measurement
    bp_rep = generate_scene_blueprint(
        0,
        seed=seed,
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype="side_blocker_right",
        partition="val",
        manifest=loaded_m,
    )
    cuda_a: dict[str, Any] = {}
    cuda_b: dict[str, Any] = {}
    rfn_a = _make_blender_render_fn(bp_rep, ctrl_dir / "rep_a", cuda_a, allow_procedural_fallback=allow_fb)
    rfn_b = _make_blender_render_fn(bp_rep, ctrl_dir / "rep_b", cuda_b, allow_procedural_fallback=allow_fb)
    rgb_a, _, _ = rfn_a(bp_rep.objects, bp_rep.cameras[0], "rep_a", False)
    rgb_b, _, _ = rfn_b(bp_rep.objects, bp_rep.cameras[0], "rep_b", False)
    _, sha_a, pre_a, dec_a = prepare_certified_observation(rgb_a)
    _, sha_b, pre_b, dec_b = prepare_certified_observation(rgb_b)
    vis_dummy = ObjectVisibilityStats("rep", 5, 0, 500, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0)
    rep_cert = certify_counterfactual_occlusion(
        dec_a,
        dec_b,
        vis_dummy,
        vis_dummy,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=pre_a,
        pre_encode_world2_u8=pre_b,
        structural_target_deleted=True,
        world1_pass_id="rep_a",
        world2_pass_id="rep_b",
    )
    results["same_seed_repeatability"] = {
        "passed": rep_cert.passed,
        "byte_identical_image": sha_a == sha_b,
        "image_format": CERTIFIED_IMAGE_FORMAT,
        "margins": rep_cert.margins,
        "color_management": {
            "display_device": cuda_a.get("display_device"),
            "view_transform": cuda_a.get("view_transform"),
            "look": cuda_a.get("look"),
            "gamma": cuda_a.get("gamma"),
            "sample_clamp_indirect": cuda_a.get("sample_clamp_indirect"),
            "dof_use_dof": cuda_a.get("dof_use_dof"),
        },
    }

    # 2. Known SHADOW-LEAK negative control (MUST be rejected by dual-stage Layer O!)
    cam_neg = CameraSpec("neg_cam", (0.0, -1.15, 1.05), (0.0, 0.05, 0.85), focal_length_mm_eq=32.0)
    cfg_neg = CyclesRenderConfig(compute_device="CUDA", spp=DEFAULT_SPP, use_adaptive_sampling=False, sobol_seed=777)

    def _render_neg_control(tag: str, include_target: bool, *, reflector: bool) -> tuple[np.ndarray, np.ndarray]:
        _blender_clear_scene()
        scene = bpy.context.scene
        _blender_spawn_box("desk", (0.0, 0.0, 0.375), (1.8, 0.96, 0.75), 1, (0.82, 0.80, 0.76), roughness=0.65)
        # Tall narrow blocker hides the target directly behind it (0 visible target pixels)
        _blender_spawn_box("blocker", (0.0, -0.10, 0.96), (0.30, 0.06, 0.42), 2, (0.20, 0.20, 0.22), roughness=0.70)
        if reflector:
            # Angled mirror slab placed to the right of the blocker reflecting the hidden bright target!
            # Mirror face normal at rotation_z=-0.84 rad is (-0.745, -0.667, 0), matching the exact halfway
            # vector between cam_neg (0, -1.15, 1.05) and hidden_tgt (0, 0.16, 0.84).
            _blender_spawn_box(
                "mirror_slab",
                (0.32, 0.20, 0.93),
                (0.32, 0.03, 0.36),
                3,
                (0.98, 0.98, 0.98),
                rotation_z=-0.84,
                roughness=0.01,
                metallic=1.0,
            )
        if include_target:
            # Bright red box directly behind blocker (0 visible direct pixels, strong shadow or reflection!)
            _blender_spawn_box(
                "hidden_tgt",
                (0.0, 0.16, 0.84),
                (0.14, 0.14, 0.18),
                5,
                (0.95, 0.08, 0.08),
                roughness=0.30,
            )
        _blender_setup_camera_and_lighting(
            scene, cam_neg, "indoor", hdri_local_path=None, allow_procedural_fallback=True
        )
        if not reflector:
            # Strong directional side light casts an unmistakable target shadow across the visible desk!
            side_l = bpy.data.lights.new(name="SideLeakLight", type="AREA")
            side_l.energy = 900.0
            side_l.size = 0.08
            side_obj = bpy.data.objects.new("SideLeakLight", side_l)
            scene.collection.objects.link(side_obj)
            side_obj.location = (-0.95, 0.16, 1.35)
            side_obj.rotation_euler = (0.0, -1.05, 0.0)
        else:
            # Overhead fill illuminates the bright red target cleanly into the angled mirror without casting a side shadow.
            top_l = bpy.data.lights.new(name="TopFillLight", type="AREA")
            top_l.energy = 350.0
            top_l.size = 0.60
            top_obj = bpy.data.objects.new("TopFillLight", top_l)
            scene.collection.objects.link(top_obj)
            top_obj.location = (0.0, 0.16, 1.85)
            top_obj.rotation_euler = (0.0, 0.0, 0.0)

        pdir = ctrl_dir / tag
        pdir.mkdir(parents=True, exist_ok=True)
        configure_cycles_cuda(scene, cfg_neg, is_mask_only=True)
        _blender_setup_pass_compositor(scene, pdir, write_passes=True)
        scene.frame_set(1)
        scene.render.filepath = str(pdir / "mask.png")
        bpy.ops.render.render(write_still=True)
        idx_arr = _blender_load_single_channel_exr(pdir / "index_ob_0001.exr")

        configure_cycles_cuda(scene, cfg_neg, is_mask_only=False)
        _blender_setup_pass_compositor(scene, pdir, write_passes=False)
        scene.frame_set(1)
        scene.render.filepath = str(pdir / "rgb.png")
        bpy.ops.render.render(write_still=True)
        rgb_arr = np.asarray(ImageOps.exif_transpose(Image.open(pdir / "rgb.png")).convert("RGB"), dtype=np.uint8)
        return rgb_arr, idx_arr

    for ctrl_name, is_refl in (("shadow_leak_negative_control", False), ("reflection_leak_negative_control", True)):
        rgb_w1, idx_w1 = _render_neg_control(f"{ctrl_name}_w1", True, reflector=is_refl)
        rgb_w2, _ = _render_neg_control(f"{ctrl_name}_w2", False, reflector=is_refl)
        _, _, pre_w1, dec_w1 = prepare_certified_observation(rgb_w1)
        _, _, pre_w2, dec_w2 = prepare_certified_observation(rgb_w2)
        vis_px = int((np.rint(idx_w1).astype(np.int32) == 5).sum())
        vis_ctrl = ObjectVisibilityStats(
            "hidden_tgt", 5, vis_px, 1000, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0
        )
        cert_neg = certify_counterfactual_occlusion(
            dec_w1,
            dec_w2,
            vis_ctrl,
            _zero_vis_like(vis_ctrl),
            "yes",
            "no",
            is_opaque_enclosure=False,
            pre_encode_world1_u8=pre_w1,
            pre_encode_world2_u8=pre_w2,
            structural_target_deleted=True,
            world1_pass_id=f"{ctrl_name}_w1",
            world2_pass_id=f"{ctrl_name}_w2",
        )
        # Negative control PASSES iff target had 0 visible pixels AND Layer O REJECTED the shadow/reflection leak!
        results[ctrl_name] = {
            "passed": (vis_px == 0) and (not cert_neg.passed),
            "target_visible_pixels": vis_px,
            "layer_o_rejected": not cert_neg.passed,
            "layer_o_reason": cert_neg.reason,
            "margins": cert_neg.margins,
        }

    shutil.rmtree(ctrl_dir, ignore_errors=True)
    return {"passed": all(bool(v["passed"]) for v in results.values()), "controls": results}


def _emit_worker_json(payload: dict[str, Any]) -> None:
    sys.stdout.write(f"{WORKER_JSON_PREFIX}{json.dumps(payload, ensure_ascii=False)}\n")
    sys.stdout.flush()


def run_blender_stdio_worker() -> None:
    """Persistent stdio worker loop launched once per Modal L4 GPU container."""
    _emit_worker_json({"event": "worker_ready", "bpy_available": bpy is not None})
    manifest_cache: dict[str, V5AssetManifest] = {}

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "shutdown":
            _emit_worker_json({"event": "worker_shutdown"})
            return
        if cmd == "gate2_geometry_check":
            res_g2 = run_blender_gate2_geometry_regressions(req.get("asset_manifest"))
            _emit_worker_json({"status": "ok", "cmd": "gate2_geometry_check", **res_g2})
            continue
        if cmd == "gate4_launch_controls":
            res_g4 = run_blender_gate4_controls(
                Path(req["output_root"]),
                req.get("asset_manifest"),
                seed=int(req.get("seed", 42)),
            )
            _emit_worker_json({"status": "ok", "cmd": "gate4_launch_controls", **res_g4})
            continue

        family_index = int(req["family_index"])
        seed = int(req.get("seed", 42))
        output_root = Path(req["output_root"])
        use_cpu_proxy = bool(req.get("cpu_proxy", bpy is None))
        allow_proc_fb = bool(req.get("allow_procedural_fallback", use_cpu_proxy))
        partition: PartitionName = req.get("partition", "train")
        bundle_type: BundleType | None = req.get("bundle_type")
        manifest_path_str: str | None = req.get("asset_manifest")
        output_mode: OutputMode | None = req.get("output_mode")
        include_abst: bool | None = req.get("include_abstention_option")

        loaded_manifest: V5AssetManifest | None = None
        if manifest_path_str:
            mp = Path(manifest_path_str)
            if mp.exists():
                if manifest_path_str not in manifest_cache:
                    manifest_cache[manifest_path_str] = V5AssetManifest.load(mp)
                loaded_manifest = manifest_cache[manifest_path_str]
            elif not allow_proc_fb:
                raise FileNotFoundError(
                    f"Missing required production asset manifest {manifest_path_str!r} "
                    "(pass allow_procedural_fallback=True to opt in to procedural mode)"
                )
        elif not allow_proc_fb:
            raise FileNotFoundError(
                "No asset_manifest provided in production mode (pass allow_procedural_fallback=True to opt in)"
            )

        if bundle_type is not None:
            if use_cpu_proxy:
                drop_info: dict[str, str] = {}
                recs = certify_and_export_bundle_cpu(
                    family_index,
                    bundle_type,
                    output_root,
                    seed=seed,
                    partition=partition,
                    manifest=loaded_manifest,
                    output_mode=output_mode or "inspect",
                    include_abstention_option=include_abst,
                    environment=req.get("environment"),
                    drop_reason_out=drop_info,
                )
                resp = {
                    "status": "ok",
                    "family_id": f"fam_{partition}_{bundle_type}_{family_index:05d}",
                    "bundle_type": bundle_type,
                    "partition": partition,
                    "n_records": len(recs),
                    "drop_reason": drop_info.get("reason") if not recs else None,
                    "mode": "cpu_proxy",
                }
            else:
                res = render_bundle_blender(
                    family_index,
                    bundle_type,
                    output_root,
                    seed=seed,
                    partition=partition,
                    manifest=loaded_manifest,
                    output_mode=output_mode or "inspect",
                    include_abstention_option=include_abst,
                    environment=req.get("environment"),
                    allow_procedural_fallback=allow_proc_fb,
                )
                resp = {"status": "ok", "mode": "blender_cycles_cuda", **res}
        else:
            bp = generate_scene_blueprint(
                family_index,
                seed=seed,
                task_family=req.get("task_family"),
                sub_bucket=req.get("sub_bucket"),
                environment=req.get("environment"),
                force_opaque_enclosure=req.get("force_opaque_enclosure"),
                force_hidden_archetype=req.get("force_hidden_archetype"),
                partition=partition,
                manifest=loaded_manifest,
            )
            if use_cpu_proxy:
                drop_info = {}
                recs = certify_and_export_blueprint_cpu(
                    bp,
                    output_root,
                    output_mode=output_mode,
                    include_abstention_option=include_abst,
                    drop_reason_out=drop_info,
                )
                resp = {
                    "status": "ok",
                    "family_id": bp.family_id,
                    "scene_id": bp.scene_id,
                    "partition": bp.partition,
                    "hdri_id": bp.hdri_id,
                    "n_records": len(recs),
                    "drop_reason": drop_info.get("reason") if not recs else None,
                    "mode": "cpu_proxy",
                }
            else:
                res = render_blueprint_blender(
                    bp,
                    output_root,
                    output_mode=output_mode,
                    include_abstention_option=include_abst,
                    allow_procedural_fallback=allow_proc_fb,
                    diagnose_t1_rejections=partition == "val" and bool(req.get("diagnose_t1_rejections")),
                )
                resp = {"status": "ok", "mode": "blender_cycles_cuda", **res}
        _emit_worker_json(resp)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint supporting both `--worker-stdio` and one-shot CPU dry-run generation."""
    raw_argv = argv if argv is not None else sys.argv[1:]
    if "--" in raw_argv:
        raw_argv = raw_argv[raw_argv.index("--") + 1 :]
    parser = argparse.ArgumentParser(description="TRACE-Factory v5 Blender Cycles CUDA scene worker.")
    parser.add_argument("--worker-stdio", action="store_true", help="Run persistent JSONL stdio worker loop.")
    parser.add_argument("--dry-run-families", type=int, default=0, help="Generate N families with CPU proxy.")
    parser.add_argument("--output-root", type=Path, default=Path("/mnt/halo/factory/dry_run"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--partition", choices=("train", "val", "sealed_test"), default="train")
    parser.add_argument("--asset-manifest", type=Path, default=None)
    parser.add_argument(
        "--allow-procedural-fallback",
        action="store_true",
        help="Explicitly allow procedural asset/HDRI fallback when production manifest is absent.",
    )
    args = parser.parse_args(raw_argv)

    if args.worker_stdio:
        run_blender_stdio_worker()
        return

    loaded_manifest: V5AssetManifest | None = None
    if args.asset_manifest is not None and args.asset_manifest.exists():
        loaded_manifest = V5AssetManifest.load(args.asset_manifest)
    elif args.asset_manifest is not None and not args.allow_procedural_fallback:
        raise FileNotFoundError(
            f"Missing production asset manifest {args.asset_manifest} (pass --allow-procedural-fallback to opt in)"
        )
    if args.dry_run_families > 0:
        all_recs: list[dict[str, Any]] = []
        for idx in range(args.dry_run_families):
            bp = generate_scene_blueprint(idx, seed=args.seed, partition=args.partition, manifest=loaded_manifest)
            recs = certify_and_export_blueprint_cpu(bp, args.output_root)
            all_recs.extend(r.to_dict() for r in recs)
        summary = {"generated_families": args.dry_run_families, "certified_records": len(all_recs)}
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
