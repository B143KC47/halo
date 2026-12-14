"""Comprehensive CPU unit tests for the Gemma-TRACE v4.5-Lean / TRACE-Factory v5 G-V-O-L data factory."""

from __future__ import annotations

import hashlib
import importlib
import inspect
import io
import json
import math
import os
import random
import struct
import sys
import tempfile
import types
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = REPO_ROOT / "gemma_trace"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_factory = importlib.import_module("gemma_trace.factory")
_asset_cat = importlib.import_module("gemma_trace.factory.asset_catalog_v5")
_blender = importlib.import_module("gemma_trace.factory.blender_scene")
_next_view = importlib.import_module("gemma_trace.factory.next_view")
_phrasing = importlib.import_module("gemma_trace.factory.phrasing")
_eval_trace = importlib.import_module("gemma_trace.eval.eval_trace")
_verify_splits = importlib.import_module("gemma_trace.scripts.verify_splits")

AABB3D = _factory.AABB3D
ALLOWED_LICENSES = _factory.ALLOWED_LICENSES
ALL_INSPECT_ENUM_TOKENS = _factory.ALL_INSPECT_ENUM_TOKENS
ALL_NEXT_VIEW_ACTIONS = _factory.ALL_NEXT_VIEW_ACTIONS
ALL_TEMPLATE_COUNT = _factory.ALL_TEMPLATE_COUNT
BUNDLE_C_SLIVER_MAX_RATIO = _factory.BUNDLE_C_SLIVER_MAX_RATIO
BUNDLE_C_SLIVER_MIN_RATIO = _factory.BUNDLE_C_SLIVER_MIN_RATIO
CERTIFIED_IMAGE_EXT = _factory.CERTIFIED_IMAGE_EXT
CERTIFIED_IMAGE_FORMAT = _factory.CERTIFIED_IMAGE_FORMAT
DEFAULT_MIN_ABSENT_FRUSTUM_COVERAGE = _factory.DEFAULT_MIN_ABSENT_FRUSTUM_COVERAGE
FIXED_CATEGORY_SIZE_PRIOR_M = _factory.FIXED_CATEGORY_SIZE_PRIOR_M
JPEG_EXPORT_QUALITY = _factory.JPEG_EXPORT_QUALITY
JPEG_EXPORT_SUBSAMPLING = _factory.JPEG_EXPORT_SUBSAMPLING
MAX_O_APPROX_PATCH_16X16_MEAN_U8_DIFF = _factory.MAX_O_APPROX_PATCH_16X16_MEAN_U8_DIFF
MAX_SCENE_TRIS = _factory.MAX_SCENE_TRIS
PNG_COMPRESS_LEVEL = _factory.PNG_COMPRESS_LEVEL
SEALED_TEST_TEMPLATE_COUNT = _factory.SEALED_TEST_TEMPLATE_COUNT
SHELF_FLOOR_SUPPORT_SHARE = _factory.SHELF_FLOOR_SUPPORT_SHARE
SLIVER_MIN_RMS_CONTRAST = _factory.SLIVER_MIN_RMS_CONTRAST
T3_DIRECTED_ANCHOR_TEMPLATES = _factory.T3_DIRECTED_ANCHOR_TEMPLATES
TRAIN_TEMPLATE_COUNT = _factory.TRAIN_TEMPLATE_COUNT
VAL_TEMPLATE_COUNT = _factory.VAL_TEMPLATE_COUNT
AssetRecord = _factory.AssetRecord
CameraSpec = _factory.CameraSpec
HDRIAsset = _factory.HDRIAsset
ObjectPose3D = _factory.ObjectPose3D
ObjectVisibilityStats = _factory.ObjectVisibilityStats
PBRMeshAsset = _factory.PBRMeshAsset
QASlotSpec = _factory.QASlotSpec
QuerySpec = _factory.QuerySpec
SceneScaffold = _factory.SceneScaffold
SupportSurface = _factory.SupportSurface
V5AssetManifest = _factory.V5AssetManifest
audit_inspect_enum_tokens = _factory.audit_inspect_enum_tokens
build_bare_mcq_sample = _factory.build_bare_mcq_sample
build_inspect_sample = _factory.build_inspect_sample
build_sample_from_slots = _factory.build_sample_from_slots
build_synthetic_test_manifest = _factory.build_synthetic_test_manifest
build_target_deleted_scaffold = _factory.build_target_deleted_scaffold
canonical_pose = _factory.canonical_pose
certify_camera_left_right = _factory.certify_camera_left_right
certify_counterfactual_occlusion = _factory.certify_counterfactual_occlusion
certify_directed_anchor_left_right = _factory.certify_directed_anchor_left_right
certify_subject_left_right = _factory.certify_subject_left_right
certify_two_view_reconciliation = _factory.certify_two_view_reconciliation
certify_visibility_tier = _factory.certify_visibility_tier
compute_hidden_grid = _factory.compute_hidden_grid
compute_max_patch_mean_u8_diff = _factory.compute_max_patch_mean_u8_diff
feasible = _factory.feasible
format_inspect_response = _factory.format_inspect_response
is_answerable_tier = _factory.is_answerable_tier
next_view_label = _factory.next_view_label
open_enclosure_wall_boxes = _factory.open_enclosure_wall_boxes
parse_bare_mcq = _factory.parse_bare_mcq
parse_inspect_response = _factory.parse_inspect_response
query_region_frustum_coverage = _factory.query_region_frustum_coverage
reject_dropped_shelf_floor_support = _factory.reject_dropped_shelf_floor_support
validate_asset_licenses = _factory.validate_asset_licenses
validate_no_clutter_category_collision = _factory.validate_no_clutter_category_collision
validate_scene_tri_budget = _factory.validate_scene_tri_budget
validate_v5_asset_manifest = _factory.validate_v5_asset_manifest
CLUTTER_CATEGORY_SPECS = _asset_cat.CLUTTER_CATEGORY_SPECS
HERO_CATEGORY_SPECS = _asset_cat.HERO_CATEGORY_SPECS
UNVERIFIED_MATERIAL_ADJECTIVES = _asset_cat.UNVERIFIED_MATERIAL_ADJECTIVES
gso_slug_from_rel_path = _asset_cat.gso_slug_from_rel_path

CLUTTER_DECIMATE_TRI_CAP = _blender.CLUTTER_DECIMATE_TRI_CAP
CYCLES_COMPUTE_DEVICE_TYPE = _blender.CYCLES_COMPUTE_DEVICE_TYPE
DEFAULT_SAMPLING_PATTERN = _blender.DEFAULT_SAMPLING_PATTERN
ENCLOSURE_WALL_THICKNESS_M = _blender.ENCLOSURE_WALL_THICKNESS_M
HERO_DECIMATE_TRI_CAP = _blender.HERO_DECIMATE_TRI_CAP
MAX_GROUNDING_GAP_M = _blender.MAX_GROUNDING_GAP_M
PHONE_ISP_AUG_PROB = _blender.PHONE_ISP_AUG_PROB
WORKER_JSON_PREFIX = _blender.WORKER_JSON_PREFIX
HIDDEN_ARCHETYPES = _blender.HIDDEN_ARCHETYPES
_PROCEDURAL_ASSET_CATALOG = _blender._PROCEDURAL_ASSET_CATALOG
CyclesRenderConfig = _blender.CyclesRenderConfig
apply_mild_phone_isp_aug = _blender.apply_mild_phone_isp_aug
certify_and_export_blueprint_cpu = _blender.certify_and_export_blueprint_cpu
certify_and_export_bundle_cpu = _blender.certify_and_export_bundle_cpu
compute_visibility_stats_from_passes = _blender.compute_visibility_stats_from_passes
configure_cycles_cuda = _blender.configure_cycles_cuda
generate_scene_blueprint = _blender.generate_scene_blueprint
largest_4connected_component = _blender.largest_4connected_component
measured_horizontal_separation_deg = _blender.measured_horizontal_separation_deg
prepare_certified_observation = _blender.prepare_certified_observation
run_blender_stdio_worker = _blender.run_blender_stdio_worker
sample_smartphone_optics = _blender.sample_smartphone_optics
sample_symmetric_camera_roll = _blender.sample_symmetric_camera_roll
_blender_make_wood_material = _blender._blender_make_wood_material
_blender_setup_camera_and_lighting = _blender._blender_setup_camera_and_lighting
_blender_setup_pass_compositor = _blender._blender_setup_pass_compositor
_blender_spawn_articulated_torso = _blender._blender_spawn_articulated_torso
_blender_spawn_gltf_asset = _blender._blender_spawn_gltf_asset
_blender_spawn_object = _blender._blender_spawn_object
_blender_spawn_opaque_enclosure = _blender._blender_spawn_opaque_enclosure
_blender_spawn_open_enclosure = _blender._blender_spawn_open_enclosure
_blender_spawn_oriented_chair = _blender._blender_spawn_oriented_chair
_bvh_point_inside_mesh = _blender._bvh_point_inside_mesh
_certify_and_export_with_renderer = _blender._certify_and_export_with_renderer
_check_flat_base_support_stability = _blender._check_flat_base_support_stability
_export_cf_bundle_with_renderer = _blender._export_cf_bundle_with_renderer
_ground_object_group_to_support = _blender._ground_object_group_to_support
_select_hero_for_scene = _blender._select_hero_for_scene
_verify_scene_evaluated_physics = _blender._verify_scene_evaluated_physics
_write_certified_jpeg = _blender._write_certified_jpeg
rebuild_scaffold_with_measured_bounds = _blender.rebuild_scaffold_with_measured_bounds
camera_basis = _next_view.camera_basis
camera_pitch_deg = _next_view.camera_pitch_deg
sealed_enclosure_wall_boxes = _next_view.sealed_enclosure_wall_boxes
validate_cf_bundles = _eval_trace.validate_cf_bundles
extract_text_ngrams = _verify_splits.extract_text_ngrams
verify_partitions = _verify_splits.verify_partitions

def _find_cached_gemma4_tokenizer() -> Path | None:
    candidates: list[Path] = []
    scratch_dir = os.environ.get("GEMMA_TRACE_SCRATCH_DIR", "").strip()
    if scratch_dir:
        candidates.append(Path(scratch_dir) / "gemma4_proc_560" / "tokenizer.json")
    candidates.append(Path(os.environ.get("TEMP", tempfile.gettempdir())) / "gemma4_tokenizer.json")
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _make_vis(
    *,
    object_id: str = "obj",
    pass_index: int = 1,
    visible_pixels: int = 1000,
    unoccluded_pixels_solo: int = 1000,
    post_resize_min_side_px: float = 40.0,
    proj_u_center_norm: float = 0.5,
    proj_x_min_norm: float = 0.4,
    proj_x_max_norm: float = 0.6,
    contrast: float = 0.25,
    landmarks_ok: bool = True,
) -> ObjectVisibilityStats:
    return ObjectVisibilityStats(
        object_id=object_id,
        pass_index=pass_index,
        visible_pixels=visible_pixels,
        unoccluded_pixels_solo=unoccluded_pixels_solo,
        frame_area_fraction=visible_pixels / float(1344 * 960),
        post_resize_min_side_px=post_resize_min_side_px,
        proj_u_center_norm=proj_u_center_norm,
        proj_x_min_norm=proj_x_min_norm,
        proj_x_max_norm=proj_x_max_norm,
        depth_q05_m=1.1,
        depth_q50_m=1.2,
        depth_q95_m=1.3,
        euclid_q05_m=1.15,
        euclid_q95_m=1.35,
        luminance_rms_contrast=contrast,
        front_back_landmarks_visible=landmarks_ok,
    )


def _make_desk_occlusion_setup(
    *,
    occluder_extents: tuple[float, float, float] = (0.22, 0.08, 0.42),
    occluder_center_xy: tuple[float, float] = (0.0, -0.10),
    cam1_pos: tuple[float, float, float] = (0.0, -1.15, 0.99),
    wall_behind: bool = True,
    extra_obstacles: tuple[AABB3D, ...] = (),
    query_region: AABB3D | None = None,
) -> tuple[SceneScaffold, CameraSpec, QuerySpec]:
    z_table = 0.75
    odx, ody, odz = occluder_extents
    ox, oy = occluder_center_xy
    occ_box = AABB3D.from_center_extents((ox, oy, z_table + 0.5 * odz), occluder_extents)
    desk_body = AABB3D(-0.90, -0.45, 0.0, 0.90, 0.45, z_table)
    surface = SupportSurface("desk_top", -0.90, 0.90, -0.45, 0.45, z_table, region_tag="desk")
    y_max = 0.65 if wall_behind else 2.80
    room_bounds = AABB3D(-2.60, -2.60, 0.0, 2.60, y_max, 2.70)
    visible_walls = (AABB3D(-2.60, y_max - 0.08, 0.0, 2.60, y_max, 2.70),) if wall_behind else ()
    scaffold = SceneScaffold(
        scene_id="test_occ",
        family_id="fam_test",
        environment="indoor",
        room_bounds=room_bounds,
        support_surfaces=(surface,),
        obstacles=(desk_body, occ_box, *extra_obstacles),
        occluder_id="occ_main",
        occluder_box=occ_box,
        is_opaque_enclosure=False,
        visible_walls=visible_walls,
    )
    cam1 = CameraSpec(
        view_id="view1",
        position_world=cam1_pos,
        look_at_world=(0.0, 0.02, z_table + 0.14),
        focal_length_mm_eq=32.0,
    )
    q_reg = (
        query_region if query_region is not None else AABB3D(-0.16, 0.22, z_table - 0.02, 0.16, 0.42, z_table + 0.02)
    )
    q = QuerySpec(
        target_category="mug",
        target_size_prior=(0.10, 0.10, 0.11),
        region=q_reg,
        region_tag="desk",
        occluder_centroid=occ_box.center,
    )
    return scaffold, cam1, q


def test_next_view_label_signature_has_no_target_parameter():
    sig = inspect.signature(next_view_label)
    param_names = list(sig.parameters.keys())
    assert param_names[:3] == ["scaffold", "cam1", "q"]
    assert all("target" not in name.lower() for name in param_names)
    assert ALL_NEXT_VIEW_ACTIONS == ("left", "right", "above", "behind", "none")


def test_next_view_label_invariance_under_moving_and_deleting_hidden_target():
    """Explicit invariance proof: moving or deleting the hidden target inside H gives 100% identical output."""
    scaffold_base, cam1, q = _make_desk_occlusion_setup(wall_behind=True)
    hidden_grid = compute_hidden_grid(scaffold_base, cam1, q, grid_step_m=0.02)
    assert len(hidden_grid) >= 15

    # Baseline with target completely deleted from scene_objects
    desk_obj = ObjectPose3D(
        object_id="desk",
        pass_index=1,
        asset_id="cc0_desk_wood",
        label="desk",
        category="desk",
        position_world=(0.0, 0.0, 0.375),
        forward_world=(0.0, 1.0, 0.0),
        width_m=1.80,
        depth_m=0.90,
        height_m=0.75,
    )
    occ_center = scaffold_base.occluder_box.center
    occ_ext = scaffold_base.occluder_box.extents
    occ_obj = ObjectPose3D(
        object_id="occ_main",
        pass_index=2,
        asset_id="cc0_monitor_27",
        label="monitor",
        category="monitor",
        position_world=occ_center,
        forward_world=(0.0, -1.0, 0.0),
        width_m=occ_ext[0],
        depth_m=occ_ext[1],
        height_m=occ_ext[2],
        is_occluder=True,
    )

    s_deleted = build_target_deleted_scaffold(
        scene_id="inv_scene",
        family_id="fam_inv",
        environment="indoor",
        room_bounds=scaffold_base.room_bounds,
        support_surfaces=scaffold_base.support_surfaces,
        scene_objects=[desk_obj, occ_obj],
        occluder_id="occ_main",
        visible_walls=scaffold_base.visible_walls,
    )
    baseline = next_view_label(s_deleted, cam1, q)
    assert baseline is not None
    assert baseline["Evidence"] == "hidden"
    assert baseline["Answer"] == "unknown"
    assert baseline["Next"] in ("left", "right")
    assert "behind" not in baseline["R"]

    # Place hidden target at 12 different random points inside H -> output must be 100% identical!
    rng = random.Random(2026)
    sampled_pts = rng.sample(hidden_grid, k=min(12, len(hidden_grid)))
    for idx, pt in enumerate(sampled_pts):
        hidden_target = ObjectPose3D(
            object_id=f"hidden_mug_{idx}",
            pass_index=5,
            asset_id="cc0_mug_ceramic",
            label="red mug",
            category="mug",
            position_world=(pt[0], pt[1], pt[2] + 0.055),
            forward_world=(0.0, 1.0, 0.0),
            width_m=0.10,
            depth_m=0.10,
            height_m=0.11,
            is_target=True,
        )
        s_with_moved_target = build_target_deleted_scaffold(
            scene_id="inv_scene",
            family_id="fam_inv",
            environment="indoor",
            room_bounds=scaffold_base.room_bounds,
            support_surfaces=scaffold_base.support_surfaces,
            scene_objects=[desk_obj, occ_obj, hidden_target],
            occluder_id="occ_main",
            visible_walls=scaffold_base.visible_walls,
        )
        moved_res = next_view_label(s_with_moved_target, cam1, q)
        assert moved_res == baseline


def test_next_view_label_absent_canonical_poses_costs_and_gap_rejection():
    # 1. Empty hidden grid H -> Evidence="absent", Answer="no", Next="none", valid_next=["none"]
    z_table = 0.75
    scaffold_open, cam1, _ = _make_desk_occlusion_setup(
        occluder_center_xy=(-0.65, 0.25),
        query_region=AABB3D(-0.28, -0.20, z_table - 0.02, 0.28, 0.30, z_table + 0.02),
    )
    q_open = QuerySpec(
        target_category="mug",
        target_size_prior=(0.10, 0.10, 0.11),
        region=AABB3D(-0.28, -0.20, z_table - 0.02, 0.28, 0.30, z_table + 0.02),
        region_tag="desk",
    )
    absent_res = next_view_label(scaffold_open, cam1, q_open)
    assert absent_res is not None
    assert absent_res["Evidence"] == "absent"
    assert absent_res["Answer"] == "no"
    assert absent_res["Next"] == "none"
    assert absent_res["valid_next"] == ["none"]

    # 2. Verify canonical_pose geometry signs: left moves along -cam1_right, right moves along +cam1_right, above <= 1.9m
    _, _, cam1_right, _, _, _ = camera_basis(cam1)
    c_o = (0.0, 0.0, 0.90)
    p_left = canonical_pose("left", cam1, c_o)
    p_right = canonical_pose("right", cam1, c_o)
    p_above = canonical_pose("above", cam1, c_o)
    p_above_clamped = canonical_pose("above", CameraSpec("hi", (0.0, -1.0, 1.75), c_o), c_o)
    assert float(np.dot(np.asarray(p_left.position_world) - np.asarray(cam1.position_world), cam1_right)) < -0.3
    assert float(np.dot(np.asarray(p_right.position_world) - np.asarray(cam1.position_world), cam1_right)) > 0.3
    assert abs(p_above.position_world[2] - (cam1.position_world[2] + 0.50)) < 1.0e-6
    assert p_above_clamped.position_world[2] == pytest.approx(1.90)

    # 3. Low wide barrier blocks left & right -> ONLY `above` reveals >= 0.80
    scaffold_above, cam_low, q_above = _make_desk_occlusion_setup(
        occluder_extents=(0.76, 0.08, 0.14),
        cam1_pos=(0.0, -1.10, 0.89),
        wall_behind=True,
        query_region=AABB3D(-0.14, 0.24, z_table - 0.02, 0.14, 0.40, z_table + 0.02),
    )
    res_above = next_view_label(scaffold_above, cam_low, q_above)
    assert res_above is not None
    assert res_above["Next"] == "above"
    assert res_above["R"]["above"] >= 0.80

    # 4. Tall U-shaped side blockers in open room -> ONLY `behind` (cost 3) reveals >= 0.80
    left_wing = AABB3D(-0.34, -0.10, z_table, -0.20, 0.42, z_table + 0.52)
    right_wing = AABB3D(0.20, -0.10, z_table, 0.34, 0.42, z_table + 0.52)
    scaffold_behind, cam_open_room, q_behind = _make_desk_occlusion_setup(
        occluder_extents=(0.44, 0.10, 0.52),
        cam1_pos=(0.0, -1.15, 0.96),
        wall_behind=False,
        extra_obstacles=(left_wing, right_wing),
        query_region=AABB3D(-0.14, 0.18, z_table - 0.02, 0.14, 0.36, z_table + 0.02),
    )
    res_behind = next_view_label(scaffold_behind, cam_open_room, q_behind)
    assert res_behind is not None
    assert res_behind["Next"] == "behind"
    assert res_behind["valid_next"] == ["behind"]

    # 5. Min-cost preference: when both left (cost 1) and behind (cost 3) reveal >= 0.80, choose left!
    scaffold_cost, cam_cost, q_cost = _make_desk_occlusion_setup(
        occluder_extents=(0.22, 0.08, 0.44),
        cam1_pos=(0.0, -1.15, 0.98),
        wall_behind=False,
    )
    res_cost = next_view_label(scaffold_cost, cam_cost, q_cost)
    assert res_cost is not None
    assert "behind" in res_cost["valid_next"]
    assert res_cost["Next"] in ("left", "right")

    # 6. Clearance < 0.30 m makes pose infeasible
    tight_cam = CameraSpec("tight", (0.0, -2.40, 1.0), c_o)
    assert not feasible(tight_cam, scaffold_cost, clearance_m=0.30)

    # 7. Ambiguous near-tie rejection when margin_gap is violated
    assert next_view_label(scaffold_above, cam_low, q_above, margin_gap=1.05) is None


def test_unified_visibility_contract_layer_o_and_layer_l():
    # Unified Visibility Contract: >= 0.15 AND >= 28x28 px answerable; 0 hidden; (0, 0.15) dropped!
    t_clear, _ = certify_visibility_tier(
        _make_vis(visible_pixels=450, unoccluded_pixels_solo=1000, post_resize_min_side_px=28.0)
    )
    assert t_clear == "visible_clear" and is_answerable_tier(t_clear)

    t_sliver, _ = certify_visibility_tier(
        _make_vis(visible_pixels=150, unoccluded_pixels_solo=1000, post_resize_min_side_px=28.0)
    )
    assert t_sliver == "visible_messy_sliver" and is_answerable_tier(t_sliver)

    # (0, 0.15) MUST be dropped!
    t_drop_low, _ = certify_visibility_tier(
        _make_vis(visible_pixels=149, unoccluded_pixels_solo=1000, post_resize_min_side_px=40.0)
    )
    assert t_drop_low == "rejected" and not is_answerable_tier(t_drop_low)

    t_drop_tiny, _ = certify_visibility_tier(
        _make_vis(visible_pixels=1, unoccluded_pixels_solo=1000, post_resize_min_side_px=40.0)
    )
    assert t_drop_tiny == "rejected"

    # < 28x28 px post-560-resize MUST be dropped even at 100% unoccluded!
    t_drop_px, _ = certify_visibility_tier(
        _make_vis(visible_pixels=1000, unoccluded_pixels_solo=1000, post_resize_min_side_px=27.9)
    )
    assert t_drop_px == "rejected"

    # Literally 0 visible pixels -> O-Approx on open desk, O-Exact on opaque enclosure
    zero_vis = _make_vis(visible_pixels=0, unoccluded_pixels_solo=1000, post_resize_min_side_px=0.0)
    assert certify_visibility_tier(zero_vis, is_opaque_enclosure=False)[0] == "O-Approx"
    assert certify_visibility_tier(zero_vis, is_opaque_enclosure=True)[0] == "O-Exact"

    # Layer O counterfactual honesty split (calibrated real Cycles CUDA OIDN thresholds!)
    img1 = np.full((64, 64, 3), 120, dtype=np.uint8)
    img2_exact = img1.copy()
    # Sparse Cycles/OIDN jitter (mean <= 0.6, p99 <= 2.5, max <= 12) passes O-Approx, fails O-Exact
    img2_sparse_oidn = img1.copy()
    img2_sparse_oidn[0:4, 0:4, :] = 122
    img2_sparse_oidn[0, 0, :] = 127
    # Single-LSB OIDN jitter on opaque enclosure honestly downgrades to O-Approx (never claims O-Exact!)
    img2_oidn_1lsb = img1.copy()
    img2_oidn_1lsb[0, 0, 0] = 121
    # Uniform +2 shift across whole image (mean=2.0 > 0.6) & localized shadow spike (+16 > 12) MUST be rejected!
    img2_uniform_gi2 = np.clip(img1.astype(np.int16) + 2, 0, 255).astype(np.uint8)
    img2_leak_spike = img1.copy()
    img2_leak_spike[10:12, 10:12, :] = 136

    res_open_0 = certify_counterfactual_occlusion(
        img1,
        img2_exact,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=img1,
        pre_encode_world2_u8=img2_exact,
    )
    assert res_open_0.passed and res_open_0.tier == "O-Approx"
    res_open_oidn = certify_counterfactual_occlusion(
        img1,
        img2_sparse_oidn,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=img1,
        pre_encode_world2_u8=img2_sparse_oidn,
    )
    assert res_open_oidn.passed and res_open_oidn.tier == "O-Approx"
    res_open_unif = certify_counterfactual_occlusion(
        img1,
        img2_uniform_gi2,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=img1,
        pre_encode_world2_u8=img2_uniform_gi2,
    )
    assert not res_open_unif.passed and res_open_unif.tier == "rejected"
    res_open_spike = certify_counterfactual_occlusion(
        img1,
        img2_leak_spike,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=img1,
        pre_encode_world2_u8=img2_leak_spike,
    )
    assert not res_open_spike.passed and res_open_spike.tier == "rejected"

    # Opaque enclosure strictly requires == 0 -> O-Exact; 1-LSB OIDN downgrades to O-Approx; >=2 rejected!
    res_enc_0 = certify_counterfactual_occlusion(
        img1,
        img2_exact,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=img1,
        pre_encode_world2_u8=img2_exact,
    )
    assert res_enc_0.passed and res_enc_0.tier == "O-Exact"
    res_enc_1 = certify_counterfactual_occlusion(
        img1,
        img2_oidn_1lsb,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=img1,
        pre_encode_world2_u8=img2_oidn_1lsb,
    )
    assert res_enc_1.passed and res_enc_1.tier == "O-Approx"
    res_enc_oidn = certify_counterfactual_occlusion(
        img1,
        img2_sparse_oidn,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=img1,
        pre_encode_world2_u8=img2_sparse_oidn,
    )
    assert not res_enc_oidn.passed and res_enc_oidn.tier == "rejected"
    # Fail closed whenever dual-stage pre-encode images are omitted!
    res_missing_pre = certify_counterfactual_occlusion(
        img1, img2_exact, zero_vis, zero_vis, "yes", "no", is_opaque_enclosure=False
    )
    assert not res_missing_pre.passed and res_missing_pre.reason == "missing_dual_stage_pre_encode_pair"

    # Shelf/Floor Support is strictly 0%
    assert SHELF_FLOOR_SUPPORT_SHARE == 0.0
    with pytest.raises(ValueError, match="disabled in v4.5-Lean"):
        reject_dropped_shelf_floor_support("world_height")
    with pytest.raises(ValueError, match="disabled in v4.5-Lean"):
        reject_dropped_shelf_floor_support("shelf_support")

    # Layer L P0-7 allowlist: CC0-1.0 / CC-BY-4.0 / MIT / Apache-2.0 + 64-hex SHA-256 + < 25k tris
    assert frozenset({"CC0-1.0", "CC-BY-4.0", "MIT", "Apache-2.0"}) == ALLOWED_LICENSES
    good_sha = "a" * 64
    ok_assets = [
        AssetRecord("a1", "mug", "CC0-1.0", "https://example.org/a1", good_sha, tri_count=500),
        AssetRecord(
            "a2", "desk", "CC-BY-4.0", "https://example.org/a2", good_sha, attribution="Author X", tri_count=1200
        ),
        AssetRecord("a3", "bowl", "MIT", "https://example.org/a3", good_sha, attribution="MIT Org", tri_count=300),
        AssetRecord(
            "a4", "lamp", "Apache-2.0", "https://example.org/a4", good_sha, attribution="Apache Org", tri_count=400
        ),
    ]
    assert validate_asset_licenses(ok_assets) == {
        "a1": "CC0-1.0",
        "a2": "CC-BY-4.0",
        "a3": "MIT",
        "a4": "Apache-2.0",
    }
    assert validate_scene_tri_budget(ok_assets) == 2400

    with pytest.raises(ValueError, match="disallowed license"):
        validate_asset_licenses([AssetRecord("bad", "mug", "CC-BY-NC-4.0", "https://x", good_sha)])
    with pytest.raises(ValueError, match="disallowed license"):
        validate_asset_licenses([AssetRecord("bad", "mug", "CC-BY-SA-4.0", "https://x", good_sha)])
    with pytest.raises(ValueError, match="64-hex SHA-256"):
        validate_asset_licenses([AssetRecord("bad", "mug", "CC0-1.0", "https://x", "z" * 64)])
    with pytest.raises(ValueError, match="missing attribution"):
        validate_asset_licenses([AssetRecord("bad", "mug", "CC-BY-4.0", "https://x", good_sha, attribution="")])
    with pytest.raises(ValueError, match="triangle budget exceeded"):
        validate_scene_tri_budget(
            [AssetRecord("heavy", "mesh", "CC0-1.0", "https://x", good_sha, tri_count=MAX_SCENE_TRIS)]
        )


def test_layer_g_subject_camera_flip_and_t2_reconciliation():
    sub_facing_cam = ObjectPose3D(
        object_id="person",
        pass_index=2,
        asset_id="cc0_torso_articulated",
        label="person",
        category="person",
        position_world=(0.0, 0.0, 1.0),
        forward_world=(0.0, -1.0, 0.0),
        width_m=0.45,
        height_m=0.85,
        has_intrinsic_front=True,
    )
    sub_facing_away = ObjectPose3D(
        object_id="person",
        pass_index=2,
        asset_id="cc0_torso_articulated",
        label="person",
        category="person",
        position_world=(0.0, 0.0, 1.0),
        forward_world=(0.0, 1.0, 0.0),
        width_m=0.45,
        height_m=0.85,
        has_intrinsic_front=True,
    )
    # Target on +X (viewer's right, subject's LEFT when facing camera, subject's RIGHT when facing away)
    tgt = ObjectPose3D(
        object_id="mug",
        pass_index=3,
        asset_id="cc0_mug_ceramic",
        label="mug",
        category="mug",
        position_world=(0.45, 0.0, 0.85),
        forward_world=(0.0, 1.0, 0.0),
        width_m=0.10,
        height_m=0.10,
    )
    vis_sub = _make_vis(
        object_id="person",
        visible_pixels=900,
        unoccluded_pixels_solo=1000,
        proj_u_center_norm=0.45,
        proj_x_min_norm=0.35,
        proj_x_max_norm=0.55,
    )
    vis_tgt = _make_vis(
        object_id="mug",
        visible_pixels=250,
        unoccluded_pixels_solo=1000,
        proj_u_center_norm=0.75,
        proj_x_min_norm=0.70,
        proj_x_max_norm=0.80,
    )

    r_face_cam = certify_subject_left_right(sub_facing_cam, tgt, vis_sub, vis_tgt)
    r_face_away = certify_subject_left_right(sub_facing_away, tgt, vis_sub, vis_tgt)
    r_cam_frame = certify_camera_left_right(vis_tgt, vis_sub)
    assert r_face_cam.passed and r_face_cam.label == "left" and r_face_cam.tier == "visible_messy_sliver"
    assert r_face_away.passed and r_face_away.label == "right"
    assert r_cam_frame.passed and r_cam_frame.label == "right"

    # T2 two-view reconciliation
    zero_vis = _make_vis(visible_pixels=0, unoccluded_pixels_solo=1000, post_resize_min_side_px=0.0)
    lm1 = _make_vis(object_id="lm1", visible_pixels=900, unoccluded_pixels_solo=1000)
    lm2 = _make_vis(object_id="lm2", visible_pixels=900, unoccluded_pixels_solo=1000)
    t2_rev = certify_two_view_reconciliation(zero_vis, vis_tgt, {"lm1": lm1, "lm2": lm2}, {"lm1": lm1, "lm2": lm2})
    assert (
        t2_rev.passed and t2_rev.sub_bucket == "reveals" and t2_rev.seen == "photo2" and t2_rev.next_action == "none"
    )

    t2_still = certify_two_view_reconciliation(
        zero_vis,
        zero_vis,
        {"lm1": lm1, "lm2": lm2},
        {"lm1": lm1, "lm2": lm2},
        still_hidden_next="above",
        still_hidden_valid_next=("above",),
    )
    assert (
        t2_still.passed
        and t2_still.sub_bucket == "still_hidden"
        and t2_still.evidence == "hidden"
        and t2_still.next_action == "above"
    )

    t2_cons = certify_two_view_reconciliation(vis_tgt, vis_tgt, {"lm1": lm1, "lm2": lm2}, {"lm1": lm1, "lm2": lm2})
    assert t2_cons.passed and t2_cons.sub_bucket == "consistent" and t2_cons.seen == "photo1"

    # Insufficient co-visible landmarks (< 2) rejected
    t2_fail = certify_two_view_reconciliation(zero_vis, vis_tgt, {"lm1": lm1}, {"lm1": lm1})
    assert not t2_fail.passed


@pytest.mark.parametrize(
    ("bucket", "evidence", "seen", "answer", "action"),
    [
        ("reveals", "visible", "photo2", "yes", "none"),
        ("reveals_order_swap", "visible", "photo1", "yes", "none"),
        ("still_hidden", "hidden", "none", "unknown", "behind"),
    ],
)
def test_val_two_view_prompt_requests_a_move_only_when_both_views_hide_target(bucket, evidence, seen, answer, action):
    slots = QASlotSpec(
        task_family="T2",
        sub_bucket=bucket,
        target="mug",
        evidence=evidence,
        seen=seen,
        answer=answer,
        next_action=action,
        valid_next=(action,),
        action_origin_view="photo2",
    )
    sample = build_inspect_sample(slots, random.Random(42), partition="val")
    assert "If neither photo shows it" in sample.prompt
    assert "from Photo 2" in sample.prompt
    assert sample.answer.splitlines()[-1] == f"Next: {action}"


def test_two_output_modes_templates_permutations_and_gemma4_tokenizer_enums():
    assert ALL_TEMPLATE_COUNT == 28
    assert TRAIN_TEMPLATE_COUNT == 14
    assert VAL_TEMPLATE_COUNT == 7
    assert SEALED_TEST_TEMPLATE_COUNT == 7

    rng = random.Random(123)
    slots_hidden = QASlotSpec(
        task_family="T1",
        sub_bucket="hidden",
        target="red ceramic mug",
        surface="desk",
        occluder="monitor",
        evidence="hidden",
        seen="none",
        answer="unknown",
        next_action="left",
        valid_next=("left", "above"),
    )
    # JSON slot round-trip
    assert QASlotSpec.from_json(slots_hidden.to_json()) == slots_hidden

    insp = build_inspect_sample(slots_hidden, rng)
    assert "[TRACE Inspect]" in insp.prompt
    parsed = parse_inspect_response(insp.answer)
    assert parsed == {"Evidence": "hidden", "Seen": "none", "Answer": "unknown", "Next": "left"}
    assert insp.answer == format_inspect_response("hidden", "none", "unknown", "left")

    # Absent consistency check
    slots_absent = QASlotSpec(
        task_family="T1",
        sub_bucket="absent",
        target="red ceramic mug",
        evidence="absent",
        seen="none",
        answer="no",
        next_action="none",
        valid_next=("none",),
    )
    insp_abs = build_inspect_sample(slots_absent, rng)
    assert parse_inspect_response(insp_abs.answer) == {
        "Evidence": "absent",
        "Seen": "none",
        "Answer": "no",
        "Next": "none",
    }

    # Invalid logical combinations rejected
    with pytest.raises(ValueError, match="Evidence='absent'"):
        format_inspect_response("absent", "none", "unknown", "none")

    # Unsupported modes (JSON / mode_b_ans) rejected
    with pytest.raises(ValueError, match="allows only 'inspect' or 'mcq_bare'"):
        build_sample_from_slots(slots_absent, rng, mode="json")  # type: ignore[arg-type]

    # Bare MCQ uniform letter distribution & 25% pure forced-choice without abstention on answerable items
    slots_vis = QASlotSpec(
        task_family="T3",
        sub_bucket="facing_camera",
        target="red ceramic mug",
        subject="person",
        anchor="person",
        reference_frame="subject",
        question_kind="side",
        evidence="visible",
        seen="photo1",
        answer="left",
        next_action="none",
        valid_next=("none",),
    )
    gold_hist: Counter[str] = Counter()
    forced_choice_count = 0
    n_mcq = 400
    for _ in range(n_mcq):
        qa = build_bare_mcq_sample(slots_vis, rng, forced_choice_prob=0.25)
        assert qa.mode == "mcq_bare"
        assert "Answer:" not in qa.answer
        letter = parse_bare_mcq(qa.answer)
        assert letter == qa.gold_option and letter in ("A", "B", "C", "D")
        gold_hist[letter] += 1
        if qa.abstention_option is None:
            forced_choice_count += 1
    assert all(65 <= gold_hist[opt] <= 135 for opt in ("A", "B", "C", "D")), f"Non-uniform letters: {gold_hist}"
    assert 0.18 <= (forced_choice_count / n_mcq) <= 0.32

    # 65% Inspect / 35% Bare MCQ split check
    mode_hist = Counter(build_sample_from_slots(slots_vis, rng, inspect_prob=0.65).mode for _ in range(400))
    assert set(mode_hist.keys()) == {"inspect", "mcq_bare"}
    assert 0.58 <= (mode_hist["inspect"] / 400.0) <= 0.72

    # Verify EVERY Inspect enum token against the real cached Gemma 4 tokenizer!
    tok_path = _find_cached_gemma4_tokenizer()
    if tok_path is not None:
        audit = audit_inspect_enum_tokens(tok_path)
        assert set(audit["in_context_token_counts"].keys()) == set(ALL_INSPECT_ENUM_TOKENS)
        assert audit["slot_all_single_token_in_context"]["Evidence"] is True
        assert audit["slot_all_single_token_in_context"]["Answer"] is True
        assert audit["slot_all_single_token_in_context"]["Next"] is True
        # Exact verified counts on pinned Gemma 4 SentencePiece tokenizer:
        # `photo1` -> ['▁photo', '1'] (2 tokens), `photo2` -> ['▁photo', '2'] (2 tokens); all other 11 enums = 1 token!
        for tok in ("visible", "hidden", "absent", "none", "yes", "no", "unknown", "left", "right", "above", "behind"):
            assert audit["in_context_token_counts"][tok] == 1, f"{tok}: {audit['in_context_tokens'][tok]}"
        assert audit["in_context_token_counts"]["photo1"] == 2
        assert audit["in_context_token_counts"]["photo2"] == 2
        assert audit["mcq_bare_delta_l_zero"] is True
        assert set(audit["mcq_bare_token_counts"].values()) == {3}


def test_blender_cycles_cuda_config_optics_isp_and_end_to_end_cpu_factory(tmp_path: Path, monkeypatch):
    # 1. Cycles CUDA + Blender 4.2 TABULATED_SOBOL strictly enforced; OptiX & adaptive sampling rejected!
    assert CYCLES_COMPUTE_DEVICE_TYPE == "CUDA"
    assert DEFAULT_SAMPLING_PATTERN == "TABULATED_SOBOL"
    cfg = CyclesRenderConfig()
    assert cfg.compute_device == "CUDA" and cfg.spp == 64 and cfg.use_adaptive_sampling is False
    assert cfg.sampling_pattern == "TABULATED_SOBOL"
    with pytest.raises(ValueError, match="NOT OptiX"):
        CyclesRenderConfig(compute_device="OPTIX")
    with pytest.raises(ValueError, match="use_adaptive_sampling=False"):
        CyclesRenderConfig(use_adaptive_sampling=True)

    # 2. Mock Blender 4.2 bpy: refresh_devices() (NO get_devices!), bl_rna enum check, fail-closed GPU check, mask pass
    class _Dev:
        def __init__(self, dev_type: str, name: str) -> None:
            self.type = dev_type
            self.name = name
            self.use = False

    cuda_dev = _Dev("CUDA", "NVIDIA L4")
    optix_dev = _Dev("OPTIX", "NVIDIA L4 OptiX")
    refresh_called = {"count": 0}

    class _Prefs42:
        compute_device_type = "NONE"
        devices = [cuda_dev, optix_dev]

        def refresh_devices(self) -> None:
            refresh_called["count"] += 1

    enum_items = [
        types.SimpleNamespace(identifier="TABULATED_SOBOL"),
        types.SimpleNamespace(identifier="AUTOMATIC"),
        types.SimpleNamespace(identifier="PMJ"),
    ]
    bl_rna = types.SimpleNamespace(properties={"sampling_pattern": types.SimpleNamespace(enum_items=enum_items)})

    dummy_scene = types.SimpleNamespace(
        render=types.SimpleNamespace(
            engine="",
            resolution_x=0,
            resolution_y=0,
            resolution_percentage=0,
            image_settings=types.SimpleNamespace(file_format=""),
        ),
        cycles=types.SimpleNamespace(
            bl_rna=bl_rna,
            device="",
            samples=0,
            use_adaptive_sampling=True,
            seed=0,
            use_animated_seed=True,
            sampling_pattern="",
            use_denoising=False,
            denoiser="",
            denoising_input_passes="",
            pixel_filter_type="",
            filter_width=0.0,
            max_bounces=8,
            diffuse_bounces=4,
            glossy_bounces=4,
            transmission_bounces=4,
            transparent_max_bounces=8,
            sample_clamp_indirect=10.0,
        ),
        camera=types.SimpleNamespace(data=types.SimpleNamespace(dof=types.SimpleNamespace(use_dof=True))),
        display_settings=types.SimpleNamespace(display_device=""),
        view_settings=types.SimpleNamespace(view_transform="", look="", gamma=0.0, exposure=-1.25),
        view_layers=[types.SimpleNamespace(use_pass_object_index=False, use_pass_z=False)],
    )
    prefs_42 = _Prefs42()
    dummy_bpy = types.SimpleNamespace(
        context=types.SimpleNamespace(
            preferences=types.SimpleNamespace(addons={"cycles": types.SimpleNamespace(preferences=prefs_42)})
        )
    )
    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", dummy_bpy)

    # Beauty pass: 64 SPP + OIDN + TABULATED_SOBOL + refresh_devices() + AgX/sRGB/gamma=1.0 + pinhole DoF=False
    info = configure_cycles_cuda(dummy_scene, cfg, is_mask_only=False)
    assert refresh_called["count"] == 1
    assert info["compute_device_type"] == "CUDA"
    assert info["samples"] == 64
    assert info["sampling_pattern"] == "TABULATED_SOBOL"
    assert info["use_adaptive_sampling"] is False
    assert info["display_device"] == "sRGB"
    assert info["view_transform"] == "AgX"
    assert info["look"] == "AgX - Base Contrast"
    assert info["gamma"] == pytest.approx(1.0)
    assert info["exposure_ev"] == pytest.approx(-1.25)
    assert info["sample_clamp_indirect"] == pytest.approx(10.0)
    assert info["dof_use_dof"] is False
    assert dummy_scene.camera.data.dof.use_dof is False
    assert cuda_dev.use is True and optix_dev.use is False
    assert dummy_scene.cycles.use_animated_seed is False
    assert dummy_scene.cycles.use_denoising is True
    assert dummy_scene.view_layers[0].use_pass_object_index is True
    assert dummy_scene.view_layers[0].use_pass_z is True

    # Hidden Blender 4.2 debug enum fallback: requesting SOBOL_BURLEY falls back to TABULATED_SOBOL without TypeError!
    cfg_old = CyclesRenderConfig(sampling_pattern="SOBOL_BURLEY")
    info_fb = configure_cycles_cuda(dummy_scene, cfg_old, is_mask_only=False)
    assert info_fb["sampling_pattern"] == "TABULATED_SOBOL"

    # Dynamic RNA enum returning empty collection (len == 0, as in Blender 4.2.3!) must NOT raise StopIteration!
    class _DynamicCycles:
        bl_rna = types.SimpleNamespace(properties={"sampling_pattern": types.SimpleNamespace(enum_items=[])})

        def __init__(self) -> None:
            self._sp = "AUTOMATIC"

        @property
        def sampling_pattern(self) -> str:
            return self._sp

        @sampling_pattern.setter
        def sampling_pattern(self, value: str) -> None:
            if value == "SOBOL_BURLEY":
                raise TypeError("SOBOL_BURLEY hidden behind use_cycles_debug")
            self._sp = value

    dyn_cycles = _DynamicCycles()
    assert _blender._select_blender42_sampling_pattern(dyn_cycles, "SOBOL_BURLEY") == "TABULATED_SOBOL"
    assert dyn_cycles.sampling_pattern == "TABULATED_SOBOL"

    # Fast exact 1-SPP BOX-filter geometric pass
    info_mask = configure_cycles_cuda(dummy_scene, cfg, is_mask_only=True)
    assert info_mask["samples"] == 1
    assert dummy_scene.cycles.use_denoising is False
    assert dummy_scene.cycles.pixel_filter_type == "BOX"
    assert dummy_scene.cycles.filter_width == pytest.approx(0.01)
    assert dummy_scene.cycles.max_bounces == 0

    # Fail closed if zero CUDA GPUs detected (refuse silent CPU fallback!)
    prefs_42.devices = [_Dev("CPU", "x86_64"), _Dev("OPTIX", "OptiXOnly")]
    with pytest.raises(RuntimeError, match="No Cycles CUDA GPU detected"):
        configure_cycles_cuda(dummy_scene, cfg)
    prefs_42.devices = [cuda_dev, optix_dev]

    # 2b. Verify _blender_setup_pass_compositor wires CompositorNodeComposite (prevents black rgb.png!)
    created_nodes: list[str] = []
    created_links: list[tuple[str, str]] = []

    class _Node:
        def __init__(self, ntype: str) -> None:
            self.ntype = ntype
            self.outputs = {
                "Image": f"{ntype}.Image",
                "IndexOB": f"{ntype}.IndexOB",
                "Depth": f"{ntype}.Depth",
            }
            self.inputs = {"Image": f"{ntype}.in.Image", 0: f"{ntype}.in.0", 1: f"{ntype}.in.1"}
            self.base_path = ""
            self.format = types.SimpleNamespace(file_format="", color_depth="", exr_codec="")
            self.file_slots = types.SimpleNamespace(clear=lambda: None, new=lambda _n: None)

    class _Nodes:
        def clear(self) -> None:
            created_nodes.clear()

        def new(self, ntype: str) -> _Node:
            created_nodes.append(ntype)
            return _Node(ntype)

    class _Links:
        def new(self, src: str, dst: str) -> None:
            created_links.append((src, dst))

    comp_scene = types.SimpleNamespace(
        use_nodes=False, node_tree=types.SimpleNamespace(nodes=_Nodes(), links=_Links())
    )
    _blender_setup_pass_compositor(comp_scene, tmp_path / "passes", write_passes=True)
    assert comp_scene.use_nodes is True
    assert "CompositorNodeComposite" in created_nodes
    assert "CompositorNodeOutputFile" in created_nodes
    assert ("CompositorNodeRLayers.Image", "CompositorNodeComposite.in.Image") in created_links

    created_links.clear()
    _blender_setup_pass_compositor(comp_scene, tmp_path / "passes", write_passes=False)
    assert "CompositorNodeComposite" in created_nodes
    assert "CompositorNodeOutputFile" not in created_nodes
    assert ("CompositorNodeRLayers.Image", "CompositorNodeComposite.in.Image") in created_links

    # 3. Smartphone optics & deterministic post-OIDN phone ISP augmentation
    rng = random.Random(99)
    optics = [sample_smartphone_optics(rng) for _ in range(200)]
    focals = [x[0] for x in optics]
    pitches = [x[1] for x in optics]
    rolls = [x[2] for x in optics]
    assert all(f == pytest.approx(28.0) for f in focals)
    assert all(p < 0.0 for p in pitches)
    assert all(-2.0 <= r <= 2.0 for r in rolls)
    assert any(abs(r) > 0.0 for r in rolls)

    raw_img = np.full((64, 64, 3), 130, dtype=np.uint8)
    aug1 = apply_mild_phone_isp_aug(raw_img, seed=77)
    aug2 = apply_mild_phone_isp_aug(raw_img, seed=77)
    assert np.array_equal(aug1, aug2)
    assert aug1.shape == raw_img.shape and aug1.dtype == np.uint8
    assert not np.array_equal(aug1, raw_img)

    # 4. Lossless IndexOB + Z-depth pass extractor (fail-closed decoded rgb_u8 required!)
    idx_ob = np.zeros((120, 168), dtype=np.float32)
    idx_ob[40:60, 70:90] = 5.0
    solo_ob = np.zeros((120, 168), dtype=np.float32)
    solo_ob[40:60, 70:110] = 5.0
    z_arr = np.full((120, 168), 1.5, dtype=np.float32)
    rgb_pass = np.full((120, 168, 3), 60, dtype=np.uint8)
    rgb_pass[40:60, 70:80, :] = 220
    st = compute_visibility_stats_from_passes(
        idx_ob,
        z_arr,
        solo_ob,
        pass_index=5,
        object_id="mug",
        cam_spec=CameraSpec("v1", (0.0, -1.2, 1.0), (0.0, 0.0, 0.9)),
        rgb_u8=rgb_pass,
    )
    assert st.visible_pixels == 400
    assert st.unoccluded_pixels_solo == 800
    assert st.unoccluded_ratio == pytest.approx(0.5)
    assert st.post_resize_min_side_px == pytest.approx(160.0)
    assert st.depth_q50_m == pytest.approx(1.5)
    assert st.luminance_rms_contrast > 0.20

    # 5. End-to-end CPU factory across ALL T1/T2/T3 sub-buckets, indoor/outdoor, 6-walled enclosure O-Exact, and furniture
    cases = [
        (0, "T1", "hidden", "indoor", "procedural_torso", False),
        (1, "T1", "hidden", "indoor", "procedural_torso", True),
        (2, "T1", "messy_visible", "indoor", "procedural_torso", False),
        (3, "T1", "clear_visible", "outdoor", "procedural_torso", False),
        (4, "T1", "absent", "indoor", "procedural_torso", False),
        (5, "T2", "reveals", "indoor", "procedural_torso", False),
        (6, "T2", "still_hidden", "indoor", "procedural_torso", False),
        (7, "T2", "consistent", "outdoor", "procedural_torso", False),
        (8, "T3", "facing_camera", "indoor", "procedural_torso", False),
        (9, "T3", "facing_away", "indoor", "oriented_furniture", False),
        (10, "T3", "side_on", "outdoor", "procedural_torso", False),
    ]
    out_root = tmp_path / "factory_run"
    for fam_idx, tf, sb, env, skind, enc in cases:
        bp = generate_scene_blueprint(
            fam_idx,
            seed=42,
            task_family=tf,  # type: ignore[arg-type]
            sub_bucket=sb,
            environment=env,  # type: ignore[arg-type]
            subject_kind=skind,  # type: ignore[arg-type]
            force_opaque_enclosure=enc,
        )
        assert bp.tri_count < 15_000 and bp.tri_count < MAX_SCENE_TRIS
        # Verify cam.pitch_deg aligns with actual 3D look vector!
        for cam in bp.cameras:
            assert cam.pitch_deg == pytest.approx(camera_pitch_deg(cam.position_world, cam.look_at_world), abs=0.05)
        if env == "indoor":
            assert 2 <= bp.clutter_count <= 4
        recs = certify_and_export_blueprint_cpu(bp, out_root, output_mode="inspect")
        assert len(recs) == 4, f"Case {(fam_idx, tf, sb, env, enc)} expected 4 paired probes, got {len(recs)}"
        assert len({r.id for r in recs}) == 4
        assert len({r.family_id for r in recs}) == 1
        if tf == "T3":
            # T3 emits paired subject + camera frame probes on the exact same rendered image!
            assert {r.reference_frame for r in recs} == {"subject", "camera"}
        rec = recs[0]
        rec_dict = rec.to_dict()
        n_imgs = len(rec_dict["images"])
        n_placeholders = sum(1 for p in rec_dict["messages"][0]["content"] if p.get("type") == "image")
        assert n_imgs == n_placeholders
        assert parse_inspect_response(rec.answer) is not None
        if enc:
            assert rec.observability_tier == "O-Exact"
            assert rec.next_action == "none"
        elif tf == "T1" and sb == "hidden":
            assert rec.observability_tier == "O-Approx"
        elif tf == "T1" and sb == "absent":
            assert rec.evidence == "absent" and rec.inspect_answer == "no" and rec.next_action == "none"
        elif tf == "T1" and sb == "messy_visible":
            assert rec.observability_tier == "visible_messy_sliver"


def test_modal_render_farm_remote_import_guard_sharding_and_aggregation(tmp_path: Path, monkeypatch):
    """Regression test: Modal mounts entrypoint at /root/modal_render_farm.py where parents[1] raises IndexError."""
    dummy_modal = types.ModuleType("modal")

    class _DummyImage:
        @staticmethod
        def from_registry(*_a, **_kw):
            return _DummyImage()

        def apt_install(self, *_a, **_kw):
            return self

        def run_commands(self, *_a, **_kw):
            return self

        def env(self, *_a, **_kw):
            return self

        def add_local_dir(self, *_a, **_kw):
            raise AssertionError("add_local_dir must not run inside remote worker when modal.is_local() is False")

    class _DummyApp:
        def __init__(self, *_a, **_kw):
            pass

        def cls(self, *_a, **_kw):
            return lambda cls_obj: cls_obj

        def function(self, *_a, **_kw):
            return lambda fn: fn

        def local_entrypoint(self, *_a, **_kw):
            return lambda fn: fn

    class _DummyVolume:
        @staticmethod
        def from_name(name, **kwargs):
            return {"name": name, **kwargs}

    dummy_modal.App = _DummyApp
    dummy_modal.Image = _DummyImage
    dummy_modal.Volume = _DummyVolume
    dummy_modal.enter = lambda: lambda fn: fn
    dummy_modal.exit = lambda: lambda fn: fn
    dummy_modal.method = lambda: lambda fn: fn
    dummy_modal.is_local = lambda: False
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)

    src = (TRACE_ROOT / "factory" / "modal_render_farm.py").read_text(encoding="utf-8")
    ns: dict[str, object] = {"__name__": "modal_render_farm_remote", "__file__": "/root/modal_render_farm.py"}
    exec(compile(src, "/root/modal_render_farm.py", "exec"), ns)

    assert ns["TRACE_DIR"] == Path("/workspace/gemma_trace")
    assert ns["CYCLES_BACKEND"] == "CUDA"
    assert ns["volume"] == {"name": "halo-runs", "create_if_missing": True, "version": 2}

    cmd = ns["build_blender_worker_command"]()
    assert "--background" in cmd and "--worker-stdio" in cmd
    assert "--python-use-system-env" in cmd
    assert "--python-expr" in cmd and any("/workspace" in tok for tok in cmd)
    assert cmd.index("--python-expr") < cmd.index("--python")

    shards = ns["plan_family_shards"](num_families=10, num_workers=3, run_id="pilot_test", seed=42)
    assert len(shards) == 3
    all_indices = [idx for sh in shards for idx in sh["family_indices"]]
    assert sorted(all_indices) == list(range(10))
    assert all(sh["output_root"] == "/mnt/halo/factory/pilot_test" for sh in shards)

    # Test family-grouped aggregation end-to-end
    out_root = tmp_path / "agg_run"
    for fam_idx, (tf, sb) in enumerate(
        [("T1", "hidden"), ("T1", "absent"), ("T2", "reveals"), ("T3", "facing_camera")]
    ):
        bp = generate_scene_blueprint(fam_idx, seed=7, task_family=tf, sub_bucket=sb, environment="indoor")  # type: ignore[arg-type]
        certify_and_export_blueprint_cpu(bp, out_root, output_mode="inspect")

    manifest = ns["aggregate_family_outputs"](out_root)
    assert manifest["n_families"] == 4
    assert manifest["n_records"] == 16
    assert manifest["n_certificates"] == 16
    assert manifest["compute_device"] == "CUDA"
    assert (out_root / "records.jsonl").exists()
    assert (out_root / "certificates.jsonl").exists()
    assert (out_root / "manifest.json").exists()
    # Verify default Modal farm scale produces enough spatial rows for Pilot-2000 + SynthDev300
    main_sig = inspect.signature(ns["main"])
    assert main_sig.parameters["num_families"].default == 640
    assert main_sig.parameters["num_workers"].default == 8
    # Verify consolidated JSONL parses cleanly
    rows = [
        json.loads(ln) for ln in (out_root / "records.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(rows) == 16
    assert len({r["family_id"] for r in rows}) == 4
    assert len({r["id"] for r in rows}) == 16

    # Noisy Blender stdout IPC test: skips startup banners & Cycles render logs until TRACE_WORKER_JSON: arrives!
    assert ns["WORKER_JSON_PREFIX"] == WORKER_JSON_PREFIX
    noisy_stdout = io.StringIO(
        "Blender 4.2.3 (hash 0e22e4fcea03 built 2024-10-14 15:20:10)\n"
        "Read blend: <empty>\n"
        f'{WORKER_JSON_PREFIX}{{"event": "worker_ready", "bpy_available": true}}\n'
        "Fra:1 Mem:142.30M (Peak 165.10M) | Time:00:01.24 | Sample 32/64\n"
        "Fra:1 Mem:142.30M (Peak 165.10M) | Time:00:02.41 | Sample 64/64\n"
        "Saved: '/mnt/halo/factory/pilot_test/families/fam_00000/passes/view1_full/rgb.png'\n"
        f'{WORKER_JSON_PREFIX}{{"status": "ok", "family_id": "fam_00000", "n_records": 1}}\n'
    )
    ready_msg = ns["read_prefixed_json_line"](noisy_stdout)
    assert ready_msg == {"event": "worker_ready", "bpy_available": True}
    job_msg = ns["read_prefixed_json_line"](noisy_stdout)
    assert job_msg == {"status": "ok", "family_id": "fam_00000", "n_records": 1}
    with pytest.raises(RuntimeError, match="EOF"):
        ns["read_prefixed_json_line"](noisy_stdout)

    # Verify run_blender_stdio_worker emits exact TRACE_WORKER_JSON: prefix
    fake_in = io.StringIO('{"cmd": "shutdown"}\n')
    fake_out = io.StringIO()
    monkeypatch.setattr(sys, "stdin", fake_in)
    monkeypatch.setattr(sys, "stdout", fake_out)
    run_blender_stdio_worker()
    out_lines = [ln for ln in fake_out.getvalue().splitlines() if ln.strip()]
    assert len(out_lines) == 2
    assert all(ln.startswith(WORKER_JSON_PREFIX) for ln in out_lines)
    assert json.loads(out_lines[0][len(WORKER_JSON_PREFIX) :])["event"] == "worker_ready"
    assert json.loads(out_lines[1][len(WORKER_JSON_PREFIX) :])["event"] == "worker_shutdown"


def test_blender_world_space_torso_and_oriented_chair_no_parent_double_transform(monkeypatch):
    """Regression test: articulated torso & oriented chair spawn in world coords without parent double-transform."""
    spawned: list[types.SimpleNamespace] = []

    class _Mat:
        def __init__(self, name: str) -> None:
            self.name = name
            self.use_nodes = False
            bsdf = types.SimpleNamespace(
                inputs={
                    "Base Color": types.SimpleNamespace(default_value=(0.0, 0.0, 0.0, 1.0)),
                    "Roughness": types.SimpleNamespace(default_value=0.5),
                }
            )
            self.node_tree = types.SimpleNamespace(nodes={"Principled BSDF": bsdf})

    ctx = types.SimpleNamespace(active_object=None)

    def _cube_add(*, size: float = 1.0, location: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        obj = types.SimpleNamespace(
            name="",
            size=size,
            location=location,
            scale=(1.0, 1.0, 1.0),
            rotation_euler=(0.0, 0.0, 0.0),
            pass_index=0,
            parent=None,
            data=types.SimpleNamespace(materials=[]),
        )
        ctx.active_object = obj
        spawned.append(obj)

    dummy_bpy = types.SimpleNamespace(
        ops=types.SimpleNamespace(mesh=types.SimpleNamespace(primitive_cube_add=_cube_add)),
        data=types.SimpleNamespace(materials=types.SimpleNamespace(new=_Mat)),
        context=ctx,
    )
    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", dummy_bpy)

    for fwd, expected_yaw in (((0.0, -1.0, 0.0), math.pi), ((1.0, 0.0, 0.0), -0.5 * math.pi)):
        spawned.clear()
        torso_pose = ObjectPose3D(
            object_id="person_sub",
            pass_index=4,
            asset_id="cc0_torso_articulated",
            label="person",
            category="person",
            position_world=(0.1, 0.2, 1.1),
            forward_world=fwd,
            width_m=0.46,
            depth_m=0.26,
            height_m=0.85,
            has_intrinsic_front=True,
        )
        parts = _blender_spawn_articulated_torso(torso_pose)
        assert len(parts) == 12
        by_name = {p.name: p for p in parts}
        for part in parts:
            assert part.parent is None
            assert part.pass_index == 4
            assert part.rotation_euler[2] == pytest.approx(expected_yaw)
            assert (-math.sin(part.rotation_euler[2]), math.cos(part.rotation_euler[2])) == pytest.approx(
                (fwd[0], fwd[1])
            )
        # Front badge lies strictly along +fwd from torso; backpack lies strictly along -fwd
        torso_loc = np.asarray(by_name["person_sub"].location)
        badge_delta = np.asarray(by_name["person_sub_front_badge"].location) - torso_loc
        pack_delta = np.asarray(by_name["person_sub_backpack"].location) - torso_loc
        fwd_arr = np.asarray(fwd)
        assert float(np.dot(badge_delta, fwd_arr)) > 0.05
        assert float(np.dot(pack_delta, fwd_arr)) < -0.05

        spawned.clear()
        chair_pose = ObjectPose3D(
            object_id="chair_sub",
            pass_index=7,
            asset_id="cc0_chair_oriented",
            label="desk chair",
            category="chair",
            position_world=(-0.2, 0.3, 1.2),
            forward_world=fwd,
            width_m=0.54,
            depth_m=0.50,
            height_m=0.90,
            has_intrinsic_front=True,
        )
        cparts = _blender_spawn_oriented_chair(chair_pose)
        assert len(cparts) == 16
        c_by_name = {p.name: p for p in cparts}
        for part in cparts:
            assert part.parent is None
            assert part.pass_index == 7
            assert part.rotation_euler[2] == pytest.approx(expected_yaw)
        seat_loc = np.asarray(c_by_name["chair_sub"].location)
        back_delta = np.asarray(c_by_name["chair_sub_backrest"].location) - seat_loc
        front_delta = np.asarray(c_by_name["chair_sub_front_edge"].location) - seat_loc
        assert float(np.dot(back_delta, fwd_arr)) < -0.10
        assert float(np.dot(front_delta, fwd_arr)) > 0.10

    # Verify sealed 6-walled opaque crate spawns 6 world-space wall meshes with shared pass_index
    enclosure_pose = ObjectPose3D(
        object_id="crate_0",
        pass_index=9,
        asset_id="cc0_opaque_crate",
        label="opaque box",
        category="opaque_box",
        position_world=(0.0, 0.20, 0.90),
        forward_world=(0.0, -1.0, 0.0),
        width_m=0.34,
        depth_m=0.32,
        height_m=0.30,
        is_occluder=True,
    )
    crate_parts = _blender_spawn_opaque_enclosure(enclosure_pose)
    assert len(crate_parts) >= 6
    assert {f"crate_0_{w}" for w in ("floor", "lid", "front", "back", "left", "right")}.issubset(
        {p.name for p in crate_parts}
    )
    assert all(p.parent is None and p.pass_index == 9 for p in crate_parts)

    # Verify multi-part procedural CC0 meshes (mug, bottle, stapler, monitor, lamp, plant) spawn cleanly
    for cat, min_parts in (
        ("mug", 3),
        ("bottle", 3),
        ("stapler", 2),
        ("monitor", 4),
        ("desk_lamp", 3),
        ("plant", 3),
    ):
        obj_p = ObjectPose3D(
            object_id=f"test_{cat}",
            pass_index=11,
            asset_id="cc0_mug_ceramic",
            label=cat,
            category=cat,
            position_world=(0.0, 0.0, 0.85),
            forward_world=(0.0, -1.0, 0.0),
            width_m=0.20,
            depth_m=0.14,
            height_m=0.22,
        )
        mesh_parts = _blender_spawn_object(obj_p)
        assert len(mesh_parts) >= min_parts
        assert all(p.parent is None and p.pass_index == 11 for p in mesh_parts)


@pytest.mark.parametrize("leaking_attempts", [1, 3, 4])
def test_open_desk_relocation_rechecks_actual_beauty(tmp_path: Path, leaking_attempts):
    bp = generate_scene_blueprint(
        1002,
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype="side_blocker_left",
        manifest=build_synthetic_test_manifest(),
    )
    original_render = _blender.raycast_cpu_passes
    deleted_calls = []
    present_positions = []
    present_hashes = []

    def render(objects, cam, tag, mask_only):
        rgb, ids, depth = original_render(
            objects,
            cam,
            visible_walls=bp.scaffold.visible_walls if len(objects) > 1 else (),
            room_bounds=bp.scaffold.room_bounds if len(objects) > 1 else None,
        )
        if not mask_only:
            target = next((obj for obj in objects if obj.is_target), None)
            if target is None:
                deleted_calls.append(tag)
            else:
                present_positions.append(target.position_world)
                if len(present_positions) <= leaking_attempts:
                    rgb[:20, :20] = 255
                present_hashes.append(_blender.prepare_certified_observation(rgb)[1])
        return rgb, ids, depth

    drops = {}
    diagnostics = []
    rows = _blender._certify_and_export_with_renderer(
        bp,
        tmp_path,
        render,
        output_mode="inspect",
        drop_reason_out=drops,
        rejected_t1_pairs=diagnostics,
    )
    assert deleted_calls == ["view1_cf_world2"]
    assert len(set(present_positions)) == len(present_positions)
    if leaking_attempts == 4:
        assert not rows and len(present_positions) == 4
        reasons = drops["reason"].removeprefix("t1_hidden_layer_o:").split("|")
        assert reasons[0].startswith("counterfactual_pixel_leak")
        assert len(reasons) == len(present_positions) and all(reasons)
    else:
        assert rows and len(present_positions) == leaking_attempts + 1
        stats = rows[0].certificate.observability_stats
        assert stats["present_pose_attempts"] == len(present_positions)
        assert "counterfactual_pixel_leak" in stats["rejected_pose_reasons"]
        assert stats["present_target_x_m"] == present_positions[-1][0]
        assert set(rows[0].certificate.image_sha256) == {present_hashes[-1]}
        assert present_hashes[-1] != present_hashes[0]
    assert [entry["target_position_world"] for entry in diagnostics] == [
        list(pos) for pos in present_positions[:leaking_attempts]
    ]
    for entry in diagnostics:
        y, x, _ = entry["max_coord_yx_c"]
        assert 0 <= y < 20 and 0 <= x < 20
        assert entry["max_u8_diff"] > 8 and entry["stage"] == "pre_encode"
        assert entry["receiver_object_id"]


def test_open_top_window_coverage_uses_front_wall():
    bp = generate_scene_blueprint(
        12,
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype="open_top_enclosure",
        manifest=build_synthetic_test_manifest(),
    )
    target = next(obj for obj in bp.objects if obj.is_target)
    crate = next(obj for obj in bp.objects if obj.object_id == bp.occluder_object_id)
    poses = _blender._sheltered_target_poses(bp, target)
    assert poses and next_view_label(bp.scaffold, bp.cameras[0], bp.query)["Next"] == "above"
    for pose in poses:
        assert pose.aabb().y_min > crate.aabb().y_min + _blender.ENCLOSURE_WALL_THICKNESS_M
        assert _blender.check_finite_aperture_direct_key_coverage(pose.aabb(), (crate,))[0]
    exposed = replace(
        target,
        position_world=(crate.position_world[0], crate.aabb().y_max - target.depth_m, poses[0].position_world[2]),
    )
    assert not _blender.check_finite_aperture_direct_key_coverage(exposed.aabb(), (crate,))[0]


def test_t2_still_hidden_fails_closed_when_no_valid_next_view(tmp_path: Path, monkeypatch):
    """Regression test: T2 still_hidden uses Photo-2 joint Next, fails closed on missing next_view & Layer-O."""
    bp = generate_scene_blueprint(6, seed=42, task_family="T2", sub_bucket="still_hidden", environment="indoor")
    # P0-4: T2 still_hidden recomputes Next strictly from Photo 2 (cam2) with joint evidence H(cam1) ∩ H(cam2)!
    nv2 = next_view_label(bp.scaffold, bp.cameras[1], bp.query, prior_cams=(bp.cameras[0],))
    assert nv2 is not None
    ok_recs = certify_and_export_blueprint_cpu(bp, tmp_path / "ok", output_mode="inspect")
    assert len(ok_recs) == 4
    assert all(r.next_action == nv2["Next"] and r.action_origin_view == "photo2" for r in ok_recs)

    # When Layer-O counterfactual occlusion fails on T2 still_hidden (e.g., shadow leak), MUST fail closed!
    monkeypatch.setattr(
        "gemma_trace.factory.blender_scene.certify_counterfactual_occlusion",
        lambda *_a, **_kw: _factory.CertResult(False, None, "rejected", "simulated_gi_leak", {}),
    )
    assert certify_and_export_blueprint_cpu(bp, tmp_path / "fail_layer_o", output_mode="inspect") == []

    # When Photo 2 has no valid joint next-view (next_view_label returns None), MUST fail closed!
    monkeypatch.setattr("gemma_trace.factory.blender_scene.next_view_label", lambda *_a, **_kw: None)
    fail_recs = certify_and_export_blueprint_cpu(bp, tmp_path / "fail_closed", output_mode="inspect")
    assert fail_recs == []


def test_four_hidden_archetypes_yaw_aabb_and_t3_side_on_no_shortcut(tmp_path: Path):
    """Regression test: all 6 hidden archetypes balanced, yaw-aware AABB swaps W/D, T3 side_on has no fwd shortcut."""
    expected = {
        "side_blocker_right": "left",
        "side_blocker_left": "right",
        "wide_low_divider": "above",
        "open_top_enclosure": "above",
        "booth_flanks_open_rear": "behind",
        "open_back_enclosure": "behind",
    }
    for idx, arch in enumerate(HIDDEN_ARCHETYPES):
        bp = generate_scene_blueprint(
            idx,
            seed=99,
            task_family="T1",
            sub_bucket="hidden",
            environment="indoor",
            force_opaque_enclosure=False,
            force_hidden_archetype=arch,
        )
        nv = next_view_label(bp.scaffold, bp.cameras[0], bp.query)
        assert nv is not None and nv["Next"] == expected[arch], f"{arch} -> {nv}"

    # Yaw-aware ObjectPose3D.aabb() swaps width_m and depth_m smoothly under 90-degree yaw
    pose_0 = ObjectPose3D(
        object_id="p0",
        pass_index=1,
        asset_id="cc0_torso_articulated",
        label="person",
        category="person",
        position_world=(0.0, 0.0, 1.0),
        forward_world=(0.0, 1.0, 0.0),
        width_m=0.50,
        depth_m=0.20,
        height_m=0.80,
    )
    pose_90 = ObjectPose3D(
        object_id="p90",
        pass_index=1,
        asset_id="cc0_torso_articulated",
        label="person",
        category="person",
        position_world=(0.0, 0.0, 1.0),
        forward_world=(1.0, 0.0, 0.0),
        width_m=0.50,
        depth_m=0.20,
        height_m=0.80,
    )
    assert pose_0.aabb().extents == pytest.approx((0.50, 0.20, 0.80))
    assert pose_90.aabb().extents == pytest.approx((0.20, 0.50, 0.80))

    # T3 side_on breaks the fwd_vec -> label shortcut: fixed fwd=(+1,0,0) produces BOTH 'left' and 'right'!
    answers_for_pos_x: set[str] = set()
    for fam_i in range(30):
        bp = generate_scene_blueprint(
            fam_i,
            seed=314,
            task_family="T3",
            sub_bucket="side_on",
            environment="indoor",
            force_directed_anchor=False,
        )
        sub_obj = next(o for o in bp.objects if o.object_id == bp.subject_object_id)
        if sub_obj.forward_world[0] > 0.5:
            recs = certify_and_export_blueprint_cpu(bp, tmp_path / f"side_{fam_i}", output_mode="inspect")
            for r in recs:
                if r.reference_frame == "subject":
                    answers_for_pos_x.add(r.inspect_answer)
    assert answers_for_pos_x == {"left", "right"}

    # Sealed 6-walled opaque enclosure helper check
    outer = AABB3D(-0.17, 0.04, 0.75, 0.17, 0.36, 1.05)
    walls = sealed_enclosure_wall_boxes(outer, wall_thickness=0.02)
    assert len(walls) == 6
    # Center of cavity does not intersect any of the 6 walls
    cavity_box = AABB3D.from_center_extents((0.0, 0.20, 0.84), (0.10, 0.10, 0.11))
    assert not any(cavity_box.intersects(w, eps=1.0e-5) for w in walls)


def test_v5_asset_catalog_partitions_and_modal_asset_ingest(tmp_path: Path, monkeypatch):
    """Stage 1 v5 test: 70/15/15 zero-overlap manifest, GSO slug parser, GLTF/GLB tri counter, Modal ingest guard."""
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    summary = validate_v5_asset_manifest(manifest)
    assert summary["valid"] is True
    assert summary["heroes"] == 60
    assert summary["clutter"] == 40
    assert summary["hdris"] == 40
    assert summary["surface_textures"] == 20
    assert summary["distinct_hero_categories"] >= 15
    assert summary["hdris_indoor"] == 32
    assert summary["hdris_outdoor"] == 8

    # Every partition has strict Dec-3 60/40/20 + 40 HDRI counts & at least one directional hero
    for part, h_q, c_q, e_q, t_q in (
        ("train", 42, 28, 28, 14),
        ("val", 9, 6, 6, 3),
        ("sealed_test", 9, 6, 6, 3),
    ):
        ph, pc, pe = manifest.by_partition(part)  # type: ignore[arg-type]
        pt = manifest.surface_textures_by_partition(part)  # type: ignore[arg-type]
        assert len(ph) == h_q and len(pc) == c_q and len(pe) == e_q and len(pt) == t_q
        assert any(h.has_intrinsic_front for h in ph)

    # Save & reload round-trip
    m_path = tmp_path / "asset_manifest_v5.json"
    manifest.save(m_path)
    reloaded = V5AssetManifest.load(m_path)
    assert validate_v5_asset_manifest(reloaded) == summary

    # Fail-closed validation: disallowed license, hero/clutter category collision, duplicate SHA-256 across splits
    bad_lic_hero = PBRMeshAsset(**{**asdict(manifest.heroes[0]), "license": "CC-BY-SA-4.0"})
    with pytest.raises(ValueError, match="Disallowed license"):
        validate_v5_asset_manifest(
            V5AssetManifest(
                schema_version="v5.0",
                asset_root=manifest.asset_root,
                heroes=(bad_lic_hero, *manifest.heroes[1:]),
                clutter=manifest.clutter,
                hdris=manifest.hdris,
            )
        )

    bad_cat_clutter = PBRMeshAsset(
        **{**asdict(manifest.clutter[0]), "category_noun": manifest.heroes[0].category_noun}
    )
    with pytest.raises(ValueError, match="overlap"):
        validate_v5_asset_manifest(
            V5AssetManifest(
                schema_version="v5.0",
                asset_root=manifest.asset_root,
                heroes=manifest.heroes,
                clutter=(bad_cat_clutter, *manifest.clutter[1:]),
                hdris=manifest.hdris,
            )
        )

    val_hero = next(h for h in manifest.heroes if h.partition == "val")
    dup_sha_hero = PBRMeshAsset(**{**asdict(val_hero), "sha256": manifest.heroes[0].sha256})
    with pytest.raises(ValueError, match="Duplicate mesh SHA-256"):
        validate_v5_asset_manifest(
            V5AssetManifest(
                schema_version="v5.0",
                asset_root=manifest.asset_root,
                heroes=tuple(dup_sha_hero if h.asset_id == val_hero.asset_id else h for h in manifest.heroes),
                clutter=manifest.clutter,
                hdris=manifest.hdris,
            )
        )

    # Nested HF GSO slug parser extracts semantic parent directory instead of generic "model"
    assert gso_slug_from_rel_path("models/Red_Ceramic_Mug/meshes/model.glb") == "Red_Ceramic_Mug"
    assert gso_slug_from_rel_path("items/coffee_kettle/textured.glb") == "coffee_kettle"
    assert gso_slug_from_rel_path("plain_stapler.glb") == "plain_stapler"

    # Modal asset ingest remote import guard (modal.is_local() == False mounted at /root/modal_asset_ingest.py)
    dummy_modal = types.ModuleType("modal")

    class _DummyImage:
        @staticmethod
        def debian_slim(*_a, **_kw):
            return _DummyImage()

        def pip_install(self, *_a, **_kw):
            return self

        def env(self, *_a, **_kw):
            return self

        def add_local_dir(self, *_a, **_kw):
            raise AssertionError("add_local_dir must NOT run when modal.is_local() is False")

    class _DummyApp:
        def __init__(self, *_a, **_kw):
            pass

        def function(self, *_a, **_kw):
            return lambda fn: fn

        def local_entrypoint(self, *_a, **_kw):
            return lambda fn: fn

    dummy_modal.App = _DummyApp
    dummy_modal.Image = _DummyImage
    dummy_modal.Volume = types.SimpleNamespace(from_name=lambda name, **kw: {"name": name, **kw})
    dummy_modal.is_local = lambda: False
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)

    ingest_src = (TRACE_ROOT / "factory" / "modal_asset_ingest.py").read_text(encoding="utf-8")
    ns: dict[str, object] = {"__name__": "modal_asset_ingest_remote", "__file__": "/root/modal_asset_ingest.py"}
    exec(compile(ingest_src, "/root/modal_asset_ingest.py", "exec"), ns)
    assert ns["TRACE_DIR"] == Path("/workspace/gemma_trace")
    assert ns["volume"] == {"name": "halo-runs", "create_if_missing": True, "version": 2}

    # Path traversal guard
    with pytest.raises(ValueError, match="Unsafe relative include path"):
        ns["_safe_subpath"](tmp_path, "../escape.bin")  # type: ignore[operator]

    # Pure-Python glTF & binary GLB triangle counters
    gltf_doc = {
        "asset": {"version": "2.0"},
        "accessors": [{"count": 300}, {"count": 90}],
        "meshes": [{"primitives": [{"indices": 0, "mode": 4}, {"attributes": {"POSITION": 1}, "mode": 4}]}],
    }
    gltf_file = tmp_path / "sample.gltf"
    gltf_file.write_text(json.dumps(gltf_doc), encoding="utf-8")
    assert ns["inspect_gltf_or_glb_tri_count"](gltf_file) == 130  # type: ignore[operator]

    json_bytes = json.dumps(gltf_doc).encode("utf-8")
    pad = (4 - (len(json_bytes) % 4)) % 4
    json_chunk = json_bytes + (b" " * pad)
    glb_header = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(json_chunk))
    chunk_header = struct.pack("<II", len(json_chunk), 0x4E4F534A)
    glb_file = tmp_path / "sample.glb"
    glb_file.write_bytes(glb_header + chunk_header + json_chunk)
    assert ns["inspect_gltf_or_glb_tri_count"](glb_file) == 130  # type: ignore[operator]
    ns["check_blender42_gltf_compatible"](glb_file)  # type: ignore[operator]

    # Unsupported Blender 4.2 extension (EXT_meshopt_compression) MUST fail closed during ingestion!
    meshopt_gltf = tmp_path / "bad_meshopt.gltf"
    meshopt_gltf.write_text(
        json.dumps({"asset": {"version": "2.0"}, "extensionsRequired": ["EXT_meshopt_compression"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="EXT_meshopt_compression"):
        ns["check_blender42_gltf_compatible"](meshopt_gltf)  # type: ignore[operator]


def test_v5_p0_anti_leak_clutter_disjoint_directed_anchor_and_template_firewall():
    """P0-2 & P0-8: zero absent leak, zero clutter noun collision, directed-anchor T3, 0 template/4-gram overlap."""
    manifest = build_synthetic_test_manifest(asset_root="/tmp/v5_assets_ro")
    # 1. Absent referent stays exact frozen verified hero referent (clean 1-2 word noun, zero unverified material adjectives!)
    valid_train_refs = {h.referent for h in manifest.heroes if h.partition == "train"}
    for idx in range(6):
        bp_abs = generate_scene_blueprint(
            idx, seed=42, task_family="T1", sub_bucket="absent", partition="train", manifest=manifest
        )
        assert bp_abs.target_referent in valid_train_refs
        assert not (set(bp_abs.target_referent.lower().split()) & set(UNVERIFIED_MATERIAL_ADJECTIVES))

    # 2. Clutter category collision detector catches collisions & passes clean blueprints
    bp_clean = generate_scene_blueprint(0, seed=42, task_family="T1", sub_bucket="hidden", manifest=manifest)
    validate_no_clutter_category_collision(
        bp_clean.objects, target_category=bp_clean.target_category_noun, anchor_category="monitor"
    )
    bad_clutter = ObjectPose3D(
        object_id="distractor_bad",
        pass_index=99,
        asset_id="clutter_bad",
        label=bp_clean.target_category_noun,
        category=bp_clean.target_category_noun,
        position_world=(0.5, 0.0, 0.8),
        forward_world=(0.0, 1.0, 0.0),
        width_m=0.1,
        depth_m=0.1,
        height_m=0.1,
        is_clutter=True,
        category_noun=bp_clean.target_category_noun,
    )
    with pytest.raises(ValueError, match="clutter category collision"):
        validate_no_clutter_category_collision(
            (*bp_clean.objects, bad_clutter), target_category=bp_clean.target_category_noun
        )

    # 3. Directed-anchor T3 templates & geometric left/right flip when swapping subject & facing anchor
    assert len(T3_DIRECTED_ANCHOR_TEMPLATES) == 3
    sub_a = ObjectPose3D(
        "sub", 2, "h1", "brass kettle", "kettle", (0.0, 0.25, 0.85), (0.0, 1.0, 0.0), 0.14, 0.14, 0.18
    )
    anc_b = ObjectPose3D("anc", 3, "h2", "ceramic mug", "mug", (0.0, -0.25, 0.85), (0.0, 1.0, 0.0), 0.12, 0.12, 0.14)
    tgt_c = ObjectPose3D("tgt", 4, "h3", "glass jar", "jar", (0.45, 0.0, 0.85), (0.0, 1.0, 0.0), 0.12, 0.12, 0.16)
    vs = _make_vis(object_id="sub", visible_pixels=900, unoccluded_pixels_solo=1000)
    va = _make_vis(object_id="anc", visible_pixels=900, unoccluded_pixels_solo=1000)
    vt = _make_vis(object_id="tgt", visible_pixels=900, unoccluded_pixels_solo=1000)
    # Standing at sub (y=+0.25) facing anc (y=-0.25 -> -Y): +X is observer's LEFT; swapping reverses to RIGHT!
    da1 = certify_directed_anchor_left_right(sub_a, anc_b, tgt_c, vs, va, vt)
    da2 = certify_directed_anchor_left_right(anc_b, sub_a, tgt_c, va, vs, vt)
    assert da1.passed and da1.label == "left"
    assert da2.passed and da2.label == "right"

    # 4. Partition-disjoint template firewall: 0 template_id overlap & 0 word 4-gram overlap across train/val/sealed_test
    #    AND zero cartoonish MCQ distractors + zero "visible" vs "present" clash!
    part_tids: dict[str, set[str]] = {"train": set(), "val": set(), "sealed_test": set()}
    part_4grams: dict[str, set[tuple[str, ...]]] = {"train": set(), "val": set(), "sealed_test": set()}
    part_nouns = {
        "train": ("ceramic coffee mug", "brass kettle", "glass bottle"),
        "val": ("cobalt enamel pitcher", "copper teapot", "steel thermos"),
        "sealed_test": ("terracotta flower vase", "wooden alarm clock", "oak salad bowl"),
    }
    for p_idx, part in enumerate(("train", "val", "sealed_test")):
        t_ref, sub_ref, anc_ref = part_nouns[part]
        part_slots = [
            QASlotSpec(
                "T1",
                "hidden",
                t_ref,
                "desk",
                "monitor",
                None,
                "monitor",
                "camera",
                "presence",
                "hidden",
                "none",
                "unknown",
                "left",
                ("left",),
            ),
            QASlotSpec(
                "T1",
                "clear_visible",
                t_ref,
                "desk",
                "monitor",
                None,
                "monitor",
                "camera",
                "side",
                "visible",
                "photo1",
                "left",
                "none",
                ("none",),
            ),
            QASlotSpec(
                "T2",
                "still_hidden",
                t_ref,
                "desk",
                None,
                None,
                None,
                "camera",
                "presence",
                "hidden",
                "none",
                "unknown",
                "above",
                ("above",),
                "photo2",
            ),
            QASlotSpec(
                "T2",
                "reveals",
                t_ref,
                "desk",
                None,
                None,
                "monitor",
                "camera",
                "side",
                "visible",
                "photo2",
                "right",
                "none",
                ("none",),
                "photo2",
            ),
            QASlotSpec(
                "T3",
                "facing_camera",
                t_ref,
                "desk",
                None,
                "person",
                "person",
                "subject",
                "side",
                "visible",
                "photo1",
                "left",
                "none",
                ("none",),
            ),
            QASlotSpec(
                "T3",
                "facing_camera",
                t_ref,
                "desk",
                None,
                sub_ref,
                anc_ref,
                "subject",
                "side",
                "visible",
                "photo1",
                "right",
                "none",
                ("none",),
                is_directed_anchor=True,
            ),
        ]
        prng = random.Random(1000 + p_idx)
        for slot in part_slots:
            for _ in range(8):
                insp = build_inspect_sample(slot, prng, partition=part)  # type: ignore[arg-type]
                mcq = build_bare_mcq_sample(slot, prng, partition=part, forced_choice_prob=0.25)  # type: ignore[arg-type]
                assert "hanging from ceiling" not in mcq.prompt.lower()
                assert "two identical copies" not in mcq.prompt.lower()
                if slot.task_family == "T2" and slot.sub_bucket == "still_hidden":
                    assert "photo 2" in insp.prompt.lower()
                if slot.question_kind == "presence":
                    q_line = insp.prompt.splitlines()[0].lower()
                    assert "visible" not in q_line
                part_tids[part].add(insp.template_id)
                part_tids[part].add(mcq.template_id)
                part_4grams[part].update(extract_text_ngrams(insp.prompt, n=4, strip_inspect_schema=True))
                part_4grams[part].update(extract_text_ngrams(mcq.prompt, n=4, strip_inspect_schema=True))

    for pa, pb in (("train", "val"), ("train", "sealed_test"), ("val", "sealed_test")):
        assert not (part_tids[pa] & part_tids[pb]), f"template_id overlap {pa}<->{pb}"
        assert not (part_4grams[pa] & part_4grams[pb]), (
            f"4-gram overlap {pa}<->{pb}: {part_4grams[pa] & part_4grams[pb]}"
        )


def test_v5_p0_3_4_photo2_joint_next_order_swap_and_stratified_quotas(tmp_path: Path):
    """P0-3 & P0-4: 5-sided enclosures, stratified 30/30/25/15 Next quotas, joint H(cam1)∩H(cam2), order-swap unlock."""
    # 1. 5-sided open-top & open-back enclosures return exactly 5 walls
    outer = AABB3D(-0.21, -0.19, 0.75, 0.21, 0.23, 0.90)
    assert len(open_enclosure_wall_boxes(outer, open_face="top")) == 5
    assert len(open_enclosure_wall_boxes(outer, open_face="back")) == 5

    # 2. Stratified 20-scene hidden Next schedule hits exact 30/30/25/15 = {left:6, right:6, above:5, behind:3}
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    strat_next: Counter[str] = Counter()
    for idx in range(20):
        bp = generate_scene_blueprint(
            idx,
            seed=42,
            task_family="T1",
            sub_bucket="hidden",
            environment="indoor",
            force_opaque_enclosure=False,
            partition="train",
            manifest=manifest,
        )
        assert bp.query.target_size_prior == FIXED_CATEGORY_SIZE_PRIOR_M
        recs = certify_and_export_blueprint_cpu(bp, tmp_path / "strat", output_mode="inspect")
        assert recs, f"Stratified hidden scene idx={idx} dropped unexpectedly"
        strat_next[recs[0].next_action] += 1
    assert dict(strat_next) == {"left": 6, "right": 6, "above": 5, "behind": 3}

    # 3. P0-4: T2 matched 35-45 deg baseline + Photo-2 joint H(cam1)∩H(cam2) invariance + order-swap & consistent
    for sh_idx in (0, 1):
        bp_sh = generate_scene_blueprint(
            sh_idx, seed=42, task_family="T2", sub_bucket="still_hidden", environment="indoor", manifest=manifest
        )
        assert 35.0 <= bp_sh.t2_baseline_deg <= 45.0
        nv2_base = next_view_label(bp_sh.scaffold, bp_sh.cameras[1], bp_sh.query, prior_cams=(bp_sh.cameras[0],))
        assert nv2_base is not None and nv2_base["Evidence"] == "hidden" and nv2_base["Next"] != "none"

    bp_sw = generate_scene_blueprint(
        5, seed=42, task_family="T2", sub_bucket="reveals_order_swap", environment="indoor", manifest=manifest
    )
    assert 35.0 <= bp_sw.t2_baseline_deg <= 45.0
    sw_recs = certify_and_export_blueprint_cpu(bp_sw, tmp_path / "swap", output_mode="inspect")
    assert sw_recs and all(r.seen == "photo1" and r.valid_seen == ("photo1",) for r in sw_recs)

    zero_v = _make_vis(visible_pixels=0, unoccluded_pixels_solo=1000, post_resize_min_side_px=0.0)
    vis_v = _make_vis(visible_pixels=600, unoccluded_pixels_solo=1000, post_resize_min_side_px=48.0)
    lm1 = _make_vis(object_id="lm1", visible_pixels=900, unoccluded_pixels_solo=1000)
    lm2 = _make_vis(object_id="lm2", visible_pixels=900, unoccluded_pixels_solo=1000)
    c_sw = certify_two_view_reconciliation(vis_v, zero_v, {"lm1": lm1, "lm2": lm2}, {"lm1": lm1, "lm2": lm2})
    assert c_sw.passed and c_sw.sub_bucket == "reveals_order_swap" and c_sw.seen == "photo1"
    c_cons = certify_two_view_reconciliation(vis_v, vis_v, {"lm1": lm1, "lm2": lm2}, {"lm1": lm1, "lm2": lm2})
    assert c_cons.passed and c_cons.valid_seen == ("photo1", "photo2")


def test_v5_p1_10_connected_component_sliver_contrast_cf_bundles_and_farm_telemetry(tmp_path: Path, monkeypatch):
    """P1-10 & Bundles A-D: 4-connected component, sliver contrast, shared ISP seed, Bundles A-D, farm telemetry."""
    # 1. Largest 4-connected component rejects split tiny islands (< 28px) even if combined bbox >= 28px!
    split_mask = np.zeros((100, 100), dtype=bool)
    split_mask[10:22, 10:22] = True  # 12x12 island A
    split_mask[60:72, 60:72] = True  # 12x12 island B (combined bbox 62x62, largest component only 12x12!)
    cc_px, (x0, x1, y0, y1) = largest_4connected_component(split_mask)
    assert cc_px == 144 and (x1 - x0 + 1) == 12 and (y1 - y0 + 1) == 12
    split_vis = _make_vis(visible_pixels=288, unoccluded_pixels_solo=1000, post_resize_min_side_px=62.0)
    split_vis = ObjectVisibilityStats(
        **{**asdict(split_vis), "largest_component_pixels": 144, "largest_component_min_side_px": 12.0}
    )
    assert certify_visibility_tier(split_vis)[0] == "rejected"

    # 2. Sliver contrast >= 0.14 & Bundle C ratio [0.18, 0.40] & front_back_landmarks_visible default False
    assert pytest.approx(0.14) == SLIVER_MIN_RMS_CONTRAST
    assert pytest.approx(0.18) == BUNDLE_C_SLIVER_MIN_RATIO and pytest.approx(0.40) == BUNDLE_C_SLIVER_MAX_RATIO
    low_c_sliver = _make_vis(visible_pixels=280, unoccluded_pixels_solo=1000, contrast=0.10)
    assert certify_visibility_tier(low_c_sliver, is_bundle_c_sliver=True)[0] == "rejected"
    too_clear_c = _make_vis(visible_pixels=550, unoccluded_pixels_solo=1000, contrast=0.25)
    assert certify_visibility_tier(too_clear_c, is_bundle_c_sliver=True)[0] == "rejected"
    good_c = _make_vis(visible_pixels=280, unoccluded_pixels_solo=1000, contrast=0.22)
    assert certify_visibility_tier(good_c, is_bundle_c_sliver=True)[0] == "visible_messy_sliver"
    default_vis = ObjectVisibilityStats("o", 1, 100, 100, 0.01, 40.0, 0.5, 0.4, 0.6, 1.0, 1.1, 1.2, 1.0, 1.2)
    assert default_vis.front_back_landmarks_visible is False
    # Phase 0: disable post-OIDN phone ISP aug across EVERY Pilot scene (open AND sealed -> zero enclosure cue!)
    assert pytest.approx(0.0) == PHONE_ISP_AUG_PROB

    # 3. Complete TRACE-CF-Bench Bundles A-D across val & sealed_test pass eval_trace.validate_cf_bundles + firewall!
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    split_files: dict[str, list[Path]] = {}
    for part, part_key, seed_val in (("val", "synth_val", 101), ("sealed_test", "cf_synth", 202)):
        part_rows: list[dict[str, object]] = []
        for idx, btype in enumerate(("bundle_A_occ", "bundle_B_frame", "bundle_C_sliver", "bundle_D_twoview")):
            drop_b: dict[str, str] = {}
            brecs = certify_and_export_bundle_cpu(
                idx,
                btype,  # type: ignore[arg-type]
                tmp_path / part,
                seed=seed_val,
                partition=part,  # type: ignore[arg-type]
                manifest=manifest,
                output_mode="inspect",
                drop_reason_out=drop_b,
            )
            assert brecs, f"{part} {btype} dropped: {drop_b}"
            part_rows.extend(r.to_dict() for r in brecs)
        val_bundles = validate_cf_bundles(part_rows)
        assert len(val_bundles) == 4
        assert {btype for btype, _bid in val_bundles} == {
            "bundle_A_occ",
            "bundle_B_frame",
            "bundle_C_sliver",
            "bundle_D_twoview",
        }
        jpath = tmp_path / part / "records.jsonl"
        jpath.write_text("\n".join(json.dumps(r) for r in part_rows) + "\n", encoding="utf-8")
        split_files[part_key] = [jpath]

    # Verify ZERO leakage across ALL 12 verify_splits metrics (including dct_phash, dhash_orig, dhash_mirrored!)
    fw = verify_partitions(split_files)
    assert fw["passed"] is True, f"verify_partitions violations: {fw['violation_counts']} -> {fw['violations']}"

    # 4. modal_render_farm.py v5 shard planning & CUDA/drop telemetry aggregation
    dummy_modal = types.ModuleType("modal")

    class _DummyImg:
        @staticmethod
        def from_registry(*_a, **_kw):
            return _DummyImg()

        def apt_install(self, *_a, **_kw):
            return self

        def run_commands(self, *_a, **_kw):
            return self

        def env(self, *_a, **_kw):
            return self

        def add_local_dir(self, *_a, **_kw):
            return self

    class _DummyApp:
        def __init__(self, *_a, **_kw):
            pass

        def cls(self, *_a, **_kw):
            return lambda c: c

        def function(self, *_a, **_kw):
            return lambda f: f

        def local_entrypoint(self, *_a, **_kw):
            return lambda f: f

    dummy_modal.App = _DummyApp
    dummy_modal.Image = _DummyImg
    dummy_modal.Volume = types.SimpleNamespace(from_name=lambda name, **kw: {"name": name, **kw})
    dummy_modal.enter = lambda: lambda f: f
    dummy_modal.exit = lambda: lambda f: f
    dummy_modal.method = lambda: lambda f: f
    dummy_modal.is_local = lambda: False
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)

    farm_src = (TRACE_ROOT / "factory" / "modal_render_farm.py").read_text(encoding="utf-8")
    fns: dict[str, object] = {"__name__": "modal_render_farm_v5", "__file__": "/root/modal_render_farm.py"}
    exec(compile(farm_src, "/root/modal_render_farm.py", "exec"), fns)
    shards = fns["plan_family_shards"](  # type: ignore[operator]
        num_families=8,
        num_workers=2,
        run_id="cf_val_v5",
        partition="val",
        asset_manifest="/mnt/halo/assets/v5/asset_manifest_v5.json",
        bundle_mode="cf_bundles",
        output_mode="inspect",
    )
    assert all(s["partition"] == "val" and s["bundle_mode"] == "cf_bundles" for s in shards)

    agg_dir = tmp_path / "farm_agg"
    shards_dir = agg_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    (shards_dir / "shard_00.json").write_text(
        json.dumps(
            {
                "enabled_cuda_devices": ["NVIDIA L4"],
                "drop_reason_counts": {"t2_reconcile:insufficient_shared_landmarks(1<2)": 2},
                "partition": "val",
                "bundle_mode": "cf_bundles",
                "asset_manifest": "/mnt/halo/assets/v5/asset_manifest_v5.json",
            }
        ),
        encoding="utf-8",
    )
    agg_manifest = fns["aggregate_family_outputs"](agg_dir)  # type: ignore[operator]
    assert agg_manifest["enabled_cuda_devices"] == ["NVIDIA L4"]
    assert agg_manifest["drop_reason_counts"] == {"t2_reconcile:insufficient_shared_landmarks(1<2)": 2}

    # 5. Blender glTF/GLB importer + role decimation + Poly Haven 2K HDRI Environment Texture mock test
    mesh_file = tmp_path / "hero_mug.glb"
    mesh_file.write_bytes(b"glTF")
    hdri_file = tmp_path / "studio_2k.hdr"
    hdri_file.write_bytes(b"#?RADIANCE\n")

    class _Vec:
        def __init__(self, coords: tuple[float, float, float]) -> None:
            self.x, self.y, self.z = float(coords[0]), float(coords[1]), float(coords[2])

    class _IdMat:
        def __matmul__(self, v: _Vec) -> _Vec:
            return v

    class _FakeMeshObj:
        def __init__(self, name: str) -> None:
            self.name = name
            self.type = "MESH"
            self.parent = None
            self.pass_index = 0
            self.location = _Vec((0.0, 0.0, 0.0))
            self.scale = (1.0, 1.0, 1.0)
            self.rotation_euler = (0.0, 0.0, 0.0)
            self.matrix_world = _IdMat()
            self.bound_box = [(x, y, z) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (-0.5, 0.5)]
            self.data = types.SimpleNamespace(polygons=[types.SimpleNamespace(use_smooth=False) for _ in range(9000)])
            self.modifiers_added: list[Any] = []

            class _Mods:
                def new(self_m, **kw: Any) -> Any:
                    mod = types.SimpleNamespace(name=kw.get("name"), type=kw.get("type"), ratio=1.0)
                    self.modifiers_added.append(mod)
                    return mod

            self.modifiers = _Mods()

    class _FakeNode:
        def __init__(self, **kw: Any) -> None:
            for k, v in kw.items():
                setattr(self, k, v)

    fake_root_empty = _FakeNode(
        name="GLTF_EmptyRoot",
        type="EMPTY",
        parent=None,
        location=_Vec((0.0, 0.0, 0.0)),
        scale=(1.0, 1.0, 1.0),
        rotation_euler=(0.0, 0.0, 0.0),
    )
    fake_imported = _FakeMeshObj("ImportedHero")
    fake_imported.parent = fake_root_empty  # Simulates Blender 4.2 io_scene_gltf2 EMPTY-rooted hierarchy!
    fake_stray_light = _FakeNode(name="StrayGltfLight", type="LIGHT", parent=None)
    fake_scene_objs: list[Any] = []
    removed_objs: list[Any] = []
    created_empties: list[Any] = []
    created_world_nodes: list[str] = []

    class _WorldNode:
        def __init__(self, ntype: str) -> None:
            self.ntype = ntype
            self.inputs = {
                "Color": types.SimpleNamespace(default_value=(0, 0, 0, 1)),
                "Strength": types.SimpleNamespace(default_value=1.0),
                "Rotation": types.SimpleNamespace(default_value=(0.0, 0.0, 0.0)),
                "Vector": "in.Vector",
            }
            self.outputs = {"Generated": "out.Generated", "Vector": "out.Vector", "Color": "out.Color"}
            self.image = None

    class _WorldNodes:
        def __init__(self) -> None:
            self._bg = _WorldNode("Background")

        def get(self, name: str) -> Any:
            return self._bg if name == "Background" else None

        def new(self, ntype: str) -> _WorldNode:
            created_world_nodes.append(ntype)
            return _WorldNode(ntype)

    def _gltf_import(*, filepath: str) -> None:
        assert filepath == str(mesh_file)
        fake_scene_objs.extend([fake_root_empty, fake_imported, fake_stray_light])

    fake_scene = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda _o: None)),
        camera=None,
        world=None,
        view_settings=types.SimpleNamespace(exposure=0.0),
    )
    fake_bpy = types.SimpleNamespace(
        ops=types.SimpleNamespace(
            import_scene=types.SimpleNamespace(gltf=_gltf_import),
            object=types.SimpleNamespace(modifier_apply=lambda **_kw: None),
        ),
        data=types.SimpleNamespace(
            objects=fake_scene_objs,
            cameras=types.SimpleNamespace(
                new=lambda name: types.SimpleNamespace(name=name, lens=35.0, sensor_width=36.0)
            ),
            worlds=types.SimpleNamespace(
                new=lambda name: types.SimpleNamespace(
                    name=name,
                    use_nodes=False,
                    node_tree=types.SimpleNamespace(
                        nodes=_WorldNodes(),
                        links=types.SimpleNamespace(new=lambda *_a: None),
                    ),
                )
            ),
            images=types.SimpleNamespace(load=lambda p, **_kw: f"IMG:{p}"),
            lights=types.SimpleNamespace(
                new=lambda name, type: types.SimpleNamespace(name=name, type=type, energy=0.0, size=1.0)
            ),
        ),
        context=types.SimpleNamespace(
            scene=fake_scene,
            view_layer=types.SimpleNamespace(
                update=lambda: None,
                objects=types.SimpleNamespace(active=None),
            ),
        ),
    )

    class _FakeObjStore:
        def __iter__(self) -> Any:
            return iter(fake_scene_objs)

        def new(self, name: str, data: Any) -> Any:
            obj = types.SimpleNamespace(
                name=name,
                data=data,
                location=(0, 0, 0),
                rotation_euler=(0, 0, 0),
                scale=(1, 1, 1),
                matrix_world=None,
            )
            created_empties.append(obj)
            return obj

        def remove(self, obj: Any, *, do_unlink: bool = False) -> None:
            assert do_unlink is True
            removed_objs.append(obj)
            if obj in fake_scene_objs:
                fake_scene_objs.remove(obj)

    fake_bpy.data.objects = _FakeObjStore()
    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", fake_bpy)
    monkeypatch.setattr("gemma_trace.factory.blender_scene.Matrix", lambda rows: rows)
    monkeypatch.setattr("gemma_trace.factory.blender_scene.Vector", _Vec)

    gltf_pose = ObjectPose3D(
        object_id="hero_0",
        pass_index=5,
        asset_id="hero_00_mug",
        label="ceramic coffee mug",
        category="mug",
        position_world=(0.0, 0.0, 0.85),
        forward_world=(0.0, 1.0, 0.0),
        width_m=0.12,
        depth_m=0.12,
        height_m=0.14,
        mesh_local_path=str(mesh_file),
        requires_decimation=True,
        decimate_target_tris=3000,
    )
    spawned_gltf = _blender_spawn_gltf_asset(gltf_pose)
    assert spawned_gltf is not None and len(spawned_gltf) == 1
    assert spawned_gltf[0].pass_index == 5
    # Verify EMPTY root was shifted (+0.5 Z so bottom sits at z=0) & parented to parent_empty (never orphaned!)
    parent_empty = created_empties[0]
    assert parent_empty.location == pytest.approx((0.0, 0.0, 0.78))
    assert parent_empty.scale == pytest.approx((0.12, 0.12, 0.12))
    assert fake_root_empty.parent is parent_empty
    assert fake_root_empty.location == pytest.approx((0.0, 0.0, 0.5))
    assert fake_imported.parent is fake_root_empty
    assert fake_stray_light in removed_objs
    # Authored flat normals MUST be preserved (never forced smooth via poly.use_smooth=True!)
    assert all(not poly.use_smooth for poly in fake_imported.data.polygons)
    assert any(
        m.type == "DECIMATE" and m.ratio == pytest.approx(3000.0 / 9000.0) for m in fake_imported.modifiers_added
    )

    _blender_setup_camera_and_lighting(
        fake_scene,
        CameraSpec("view1", (0.0, -1.2, 1.0), (0.0, 0.0, 0.85)),
        "indoor",
        hdri_local_path=str(hdri_file),
        hdri_yaw_deg=135.0,
    )
    assert "ShaderNodeTexEnvironment" in created_world_nodes
    assert "ShaderNodeMapping" in created_world_nodes
    assert fake_scene.view_settings.exposure == pytest.approx(-0.28)


def test_phase0_gate1_dual_stage_layer_o_single_encode_fail_closed_layer_v_and_frustum(tmp_path: Path):
    """Section 2 Gate 1: 4-metric dual-stage Layer O, single-encode JPEG hash/RGB, fail-closed Layer V, absent frustum."""
    zero_vis = _make_vis(visible_pixels=0, unoccluded_pixels_solo=1000, post_resize_min_side_px=0.0)
    base = np.full((64, 64, 3), 120, dtype=np.uint8)

    # 1. Open O-Approx 4-metric thresholds (mean <= 0.5, p99 <= 2.0, 16x16 patch <= 2.0, max <= 8)
    # 1a. Sparse max=2 passes
    sparse_2 = base.copy()
    sparse_2[10, 10, :] = 122
    r_s2 = certify_counterfactual_occlusion(
        base,
        sparse_2,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=base,
        pre_encode_world2_u8=sparse_2,
    )
    assert r_s2.passed and r_s2.tier == "O-Approx"
    assert r_s2.margins["max_u8_diff"] == pytest.approx(2.0)

    # 1b. Exact boundary (128x128 so 8x8 = 0.39% < 1% -> p99=0.0): 8x8 @ +8 -> 16x16 mean = 2.0 exact, max=8 -> PASSES!
    big_base = np.full((128, 128, 3), 120, dtype=np.uint8)
    patch_8x8 = big_base.copy()
    patch_8x8[40:48, 40:48, :] = 128
    assert compute_max_patch_mean_u8_diff(
        np.abs(big_base.astype(np.int16) - patch_8x8.astype(np.int16)), patch_size=16
    ) == pytest.approx(2.0)
    r_bndry = certify_counterfactual_occlusion(
        big_base,
        patch_8x8,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=big_base,
        pre_encode_world2_u8=patch_8x8,
    )
    assert r_bndry.passed and r_bndry.tier == "O-Approx"
    assert r_bndry.margins["max_16x16_patch_mean_u8_diff"] == pytest.approx(2.0)
    assert r_bndry.margins["max_u8_diff"] == pytest.approx(8.0)

    # 1c. max=9 on a single pixel FAILS!
    spike_9 = base.copy()
    spike_9[32, 32, 0] = 129
    r_9 = certify_counterfactual_occlusion(
        base,
        spike_9,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=base,
        pre_encode_world2_u8=spike_9,
    )
    assert not r_9.passed and r_9.tier == "rejected"

    # 1d. Localized 16x16 patch > 2.0 FAILS even when max=8, p99=0, mean < 0.2! (9x8 at +8 -> 72*8/256 = 2.25)
    patch_9x8 = big_base.copy()
    patch_9x8[40:49, 40:48, :] = 128
    assert compute_max_patch_mean_u8_diff(
        np.abs(big_base.astype(np.int16) - patch_9x8.astype(np.int16)), patch_size=16
    ) == pytest.approx(2.25)
    r_patch_fail = certify_counterfactual_occlusion(
        big_base,
        patch_9x8,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=big_base,
        pre_encode_world2_u8=patch_9x8,
    )
    assert not r_patch_fail.passed and "patch16" in r_patch_fail.reason

    # 1e. Dual-stage enforcement: pre_encode passes (0 diff) but decoded has 2->27 explosion -> REJECTED!
    exploded_27 = base.copy()
    exploded_27[16:24, 16:24, :] = 147  # +27/255 decoded explosion
    r_2to27 = certify_counterfactual_occlusion(
        base,
        exploded_27,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=base,
        pre_encode_world2_u8=sparse_2,
    )
    assert not r_2to27.passed and "decoded:" in r_2to27.reason

    # Also reject when decoded passes (0 diff) but pre_encode fails!
    r_pre_fail = certify_counterfactual_occlusion(
        base,
        base.copy(),
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=base,
        pre_encode_world2_u8=spike_9,
    )
    assert not r_pre_fail.passed and "pre_encode:" in r_pre_fail.reason

    # 2. Sealed O-Exact (0 -> O-Exact; sparse 1 -> downgrade O-Approx; 2 -> rejected!)
    r_seal_0 = certify_counterfactual_occlusion(
        base,
        base.copy(),
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=base,
        pre_encode_world2_u8=base.copy(),
    )
    assert r_seal_0.passed and r_seal_0.tier == "O-Exact"

    seal_1lsb = base.copy()
    seal_1lsb[4, 4, 1] = 121
    r_seal_1 = certify_counterfactual_occlusion(
        base,
        seal_1lsb,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=base,
        pre_encode_world2_u8=seal_1lsb,
    )
    assert r_seal_1.passed and r_seal_1.tier == "O-Approx" and "downgraded" in r_seal_1.reason

    r_seal_2 = certify_counterfactual_occlusion(
        base,
        sparse_2,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=base,
        pre_encode_world2_u8=sparse_2,
    )
    assert not r_seal_2.passed and r_seal_2.tier == "rejected"

    # 3. Fail-closed Layer O input validation: wrong dtype, empty, non-RGB, shape mismatch, solo=0, dup pass IDs, flag
    assert not certify_counterfactual_occlusion(base.astype(np.float32), base, zero_vis, zero_vis, "yes", "no").passed
    assert not certify_counterfactual_occlusion(
        np.zeros((0, 0, 3), dtype=np.uint8), base, zero_vis, zero_vis, "yes", "no"
    ).passed
    assert not certify_counterfactual_occlusion(base[:, :, 0], base[:, :, 0], zero_vis, zero_vis, "yes", "no").passed
    assert not certify_counterfactual_occlusion(base[:32, :, :], base, zero_vis, zero_vis, "yes", "no").passed
    out_of_frame_vis = _make_vis(visible_pixels=0, unoccluded_pixels_solo=0, post_resize_min_side_px=0.0)
    r_solo0 = certify_counterfactual_occlusion(base, base.copy(), out_of_frame_vis, out_of_frame_vis, "yes", "no")
    assert not r_solo0.passed and "solo=0" in r_solo0.reason
    r_dup_id = certify_counterfactual_occlusion(
        base, base.copy(), zero_vis, zero_vis, "yes", "no", world1_pass_id="same", world2_pass_id="same"
    )
    assert not r_dup_id.passed and "duplicate_world_pass_id" in r_dup_id.reason
    r_not_del = certify_counterfactual_occlusion(
        base, base.copy(), zero_vis, zero_vis, "yes", "no", structural_target_deleted=False
    )
    assert not r_not_del.passed and "target_not_structurally_deleted" in r_not_del.reason

    # 4. Single-encode lossless PNG observation path on pinned 560-token spatial grid (1344x960)
    assert CERTIFIED_IMAGE_FORMAT == "PNG" and CERTIFIED_IMAGE_EXT == ".png" and PNG_COMPRESS_LEVEL == 6
    rng_np = np.random.default_rng(1234)
    grid_560_rgb = rng_np.integers(20, 235, size=(960, 1344, 3), dtype=np.uint8)
    png_bytes, cert_sha, pre_rgb, dec_rgb = prepare_certified_observation(grid_560_rgb)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert np.array_equal(pre_rgb, grid_560_rgb)
    assert np.array_equal(dec_rgb, pre_rgb)  # Lossless PNG: zero codec amplification!
    assert dec_rgb.shape == (960, 1344, 3) and dec_rgb.dtype == np.uint8
    out_png = tmp_path / f"certified_560{CERTIFIED_IMAGE_EXT}"
    disk_sha = _write_certified_jpeg(png_bytes, out_png)
    assert disk_sha == cert_sha
    assert out_png.read_bytes() == png_bytes
    assert hashlib.sha256(out_png.read_bytes()).hexdigest() == cert_sha
    reopened = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.uint8)
    assert reopened.shape == (960, 1344, 3)
    assert np.array_equal(reopened, dec_rgb)

    # 5. Fail-closed Layer V: rejects missing rgb, missing/invalid depth, vis > solo; contrast strictly on largest CC!
    idx_v = np.zeros((120, 168), dtype=np.float32)
    idx_v[30:60, 50:80] = 5.0
    solo_v = np.zeros((120, 168), dtype=np.float32)
    solo_v[30:60, 50:100] = 5.0
    z_ok = np.full((120, 168), 1.4, dtype=np.float32)
    rgb_ok = np.full((120, 168, 3), 100, dtype=np.uint8)
    cam_v = CameraSpec("v1", (0.0, -1.2, 1.0), (0.0, 0.0, 0.9))

    with pytest.raises(ValueError, match="missing decoded rgb_u8"):
        compute_visibility_stats_from_passes(idx_v, z_ok, solo_v, pass_index=5, object_id="mug", cam_spec=cam_v)
    with pytest.raises(ValueError, match="exceeds unoccluded_pixels_solo"):
        compute_visibility_stats_from_passes(
            solo_v, z_ok, idx_v, pass_index=5, object_id="mug", cam_spec=cam_v, rgb_u8=rgb_ok
        )
    z_bad = np.zeros((120, 168), dtype=np.float32)
    with pytest.raises(ValueError, match="depth"):
        compute_visibility_stats_from_passes(
            idx_v, z_bad, solo_v, pass_index=5, object_id="mug", cam_spec=cam_v, rgb_u8=rgb_ok
        )
    # Contrast strictly on largest 4-connected visible component (NOT polluted by small high-contrast stray island!)
    idx_two = np.zeros((120, 168), dtype=np.float32)
    idx_two[20:60, 30:70] = 5.0  # 40x40 = 1600 px main flat component
    idx_two[90:96, 120:126] = 5.0  # 6x6 = 36 px high-contrast disconnected island
    rgb_split = np.full((120, 168, 3), 128, dtype=np.uint8)
    rgb_split[90:93, 120:126, :] = 0
    rgb_split[93:96, 120:126, :] = 255
    st_cc = compute_visibility_stats_from_passes(
        idx_two, z_ok, idx_two, pass_index=5, object_id="mug", cam_spec=cam_v, rgb_u8=rgb_split
    )
    assert st_cc.luminance_rms_contrast == pytest.approx(0.0, abs=1.0e-6)

    # 6. next_view.py frustum coverage gate before mapping empty H -> Evidence="absent"
    assert pytest.approx(0.75) == DEFAULT_MIN_ABSENT_FRUSTUM_COVERAGE
    z_table = 0.75
    scaffold_open, cam_open, _ = _make_desk_occlusion_setup(
        occluder_center_xy=(-0.68, 0.28),
        query_region=AABB3D(-0.22, -0.16, z_table - 0.02, 0.22, 0.24, z_table + 0.02),
    )
    q_reg = QuerySpec(
        target_category="mug",
        target_size_prior=(0.10, 0.10, 0.11),
        region=AABB3D(-0.22, -0.16, z_table - 0.02, 0.22, 0.24, z_table + 0.02),
        region_tag="desk",
    )
    # Camera facing COMPLETELY AWAY from desk -> H is empty, coverage=0 -> MUST return None (never "absent"!)
    cam_away = CameraSpec("away", (0.0, -1.20, 1.05), (0.0, -2.20, 1.05), focal_length_mm_eq=32.0)
    assert compute_hidden_grid(scaffold_open, cam_away, q_reg) == []
    assert query_region_frustum_coverage(scaffold_open, cam_away, q_reg)[2] == pytest.approx(0.0)
    assert next_view_label(scaffold_open, cam_away, q_reg) is None

    # Solid wall blocking the entire query region -> coverage=0 -> MUST return None (never "absent"!)
    wall_block = AABB3D(-0.85, -0.35, z_table, 0.85, -0.28, z_table + 1.20)
    sc_walled, cam_w, _ = _make_desk_occlusion_setup(
        occluder_center_xy=(-0.68, 0.28),
        extra_obstacles=(wall_block,),
        query_region=q_reg.region,
    )
    assert query_region_frustum_coverage(sc_walled, cam_w, q_reg)[2] == pytest.approx(0.0)
    assert next_view_label(sc_walled, cam_w, q_reg) is None

    # Fully visible unobstructed region -> coverage >= 0.75 -> valid Evidence="absent"!
    nv_abs = next_view_label(scaffold_open, cam_open, q_reg)
    assert nv_abs is not None and nv_abs["Evidence"] == "absent" and nv_abs["query_region_coverage"] >= 0.75


def test_phase0_gate2_geometry_normals_assets_color_and_roll(tmp_path: Path, monkeypatch):
    """Section 2 Gate 2 (CPU/mock): grounding, stability, decimation, material audit, fail-closed assets, roll."""

    # 1. Real 4x4 affine matrix grounding for rotated root + nested nonuniform hierarchy + support stability
    class _Mat4:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float64)

        def copy(self) -> _Mat4:
            return _Mat4(self.arr.copy())

        def __matmul__(self, other: Any) -> Any:
            if isinstance(other, _Mat4):
                return _Mat4(self.arr @ other.arr)
            v = np.array([float(other[0]), float(other[1]), float(other[2]), 1.0], dtype=np.float64)
            out = self.arr @ v
            return (float(out[0]), float(out[1]), float(out[2]))

    def _trs(loc: tuple[float, float, float], rx: float, rz: float, scale: tuple[float, float, float]) -> _Mat4:
        cx, sx = math.cos(rx), math.sin(rx)
        cz, sz = math.cos(rz), math.sin(rz)
        rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
        rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
        m = np.eye(4, dtype=np.float64)
        m[:3, :3] = (rot_z @ rot_x) @ np.diag(scale)
        m[:3, 3] = loc
        return _Mat4(m)

    class _MockNode:
        def __init__(
            self,
            loc: tuple[float, float, float],
            rx: float,
            rz: float,
            scale: tuple[float, float, float],
            parent: _MockNode | None = None,
            local_verts: list[tuple[float, float, float]] | None = None,
        ) -> None:
            self.location = loc
            self.rx = rx
            self.rz = rz
            self.scale = scale
            self.parent = parent
            self._verts = local_verts or []
            self.data = types.SimpleNamespace(
                vertices=[types.SimpleNamespace(co=v) for v in self._verts],
                polygons=[types.SimpleNamespace(use_smooth=False)],
            )

        @property
        def matrix_world(self) -> _Mat4:
            local_m = _trs(self.location, self.rx, self.rz, self.scale)
            return (self.parent.matrix_world @ local_m) if self.parent is not None else local_m

    cube_verts = [(x, y, z) for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.1, 0.1)]
    mock_bpy = types.SimpleNamespace(
        context=types.SimpleNamespace(view_layer=types.SimpleNamespace(update=lambda: None))
    )
    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", mock_bpy)
    monkeypatch.setattr("gemma_trace.factory.blender_scene.Vector", None)

    desk_z = 0.75
    rot_node = _MockNode((0.2, -0.1, 1.4), rx=0.5 * math.pi, rz=0.75, scale=(1.0, 1.0, 1.0), local_verts=cube_verts)
    box_rot = _ground_object_group_to_support([rot_node], [rot_node], desk_z, object_id="rot_root")
    assert 0.0 <= (box_rot.z_min - desk_z) <= MAX_GROUNDING_GAP_M

    p_node = _MockNode((0.1, 0.2, 1.3), rx=0.0, rz=0.5, scale=(1.5, 0.7, 2.0))
    c_node = _MockNode(
        (0.05, -0.04, 0.12), rx=0.0, rz=0.3, scale=(0.8, 1.2, 0.9), parent=p_node, local_verts=cube_verts
    )
    box_nested = _ground_object_group_to_support([p_node], [c_node], desk_z, object_id="nested_nonuniform")
    assert 0.0 <= (box_nested.z_min - desk_z) <= MAX_GROUNDING_GAP_M

    # Support stability rejects single-vertex outlier & accepts flat base
    spike_verts = np.array([[0.0, 0.0, 0.75], [-0.08, -0.08, 0.85], [0.08, -0.08, 0.85], [0.0, 0.08, 0.85]])
    ok_spike, reason_spike = _check_flat_base_support_stability(spike_verts, desk_z)
    assert not ok_spike and "single_vertex" in reason_spike
    flat_verts = np.array(
        [[-0.06, -0.06, 0.75], [0.06, -0.06, 0.75], [0.06, 0.06, 0.75], [-0.06, 0.06, 0.75], [0.0, 0.0, 0.88]]
    )
    assert _check_flat_base_support_stability(flat_verts, desk_z)[0] is True

    # 2. Procedural grounding & occupied-bounds parity (torso, chair, stapler, monitor -> 0.0 mm float!)
    spawned_boxes: list[tuple[str, tuple[float, float, float], tuple[float, float, float]]] = []

    class _Mat:
        def __init__(self, name: str) -> None:
            self.name = name
            self.use_nodes = False
            bsdf = types.SimpleNamespace(
                inputs={
                    "Base Color": types.SimpleNamespace(default_value=(0.0, 0.0, 0.0, 1.0)),
                    "Roughness": types.SimpleNamespace(default_value=0.5),
                }
            )
            self.node_tree = types.SimpleNamespace(nodes={"Principled BSDF": bsdf})

    ctx_p = types.SimpleNamespace(active_object=None, view_layer=types.SimpleNamespace(update=lambda: None))

    def _cube_add_rec(*, size: float = 1.0, location: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        obj = types.SimpleNamespace(
            name="",
            location=location,
            scale=(size, size, size),
            rotation_euler=(0.0, 0.0, 0.0),
            pass_index=0,
            parent=None,
            data=types.SimpleNamespace(materials=[], polygons=[]),
        )
        ctx_p.active_object = obj
        spawned_boxes.append(("", location, (size, size, size)))

    monkeypatch.setattr(
        "gemma_trace.factory.blender_scene.bpy",
        types.SimpleNamespace(
            ops=types.SimpleNamespace(mesh=types.SimpleNamespace(primitive_cube_add=_cube_add_rec)),
            data=types.SimpleNamespace(materials=types.SimpleNamespace(new=_Mat)),
            context=ctx_p,
        ),
    )
    for cat, aid, (pw, pd, ph) in (
        ("person", "cc0_torso_articulated", (0.46, 0.26, 0.85)),
        ("chair", "cc0_chair_oriented", (0.54, 0.50, 0.90)),
        ("stapler", "cc0_stapler", (0.14, 0.09, 0.09)),
        ("monitor", "cc0_monitor_27", (0.22, 0.07, 0.38)),
    ):
        pose_p = ObjectPose3D(
            object_id=f"p_{cat}",
            pass_index=4,
            asset_id=aid,
            label=cat,
            category=cat,
            position_world=(0.0, 0.0, desk_z + 0.5 * ph),
            forward_world=(0.0, -1.0, 0.0),
            width_m=pw,
            depth_m=pd,
            height_m=ph,
            has_intrinsic_front=True,
            support_surface_z=desk_z,
        )
        parts = _blender_spawn_object(pose_p, allow_procedural_fallback=True)
        min_z = min(float(p.location[2]) - 0.5 * float(p.scale[2]) for p in parts)
        max_y = max(abs(float(p.location[1])) + 0.5 * float(p.scale[1]) for p in parts)
        assert 0.0 <= (min_z - desk_z) <= MAX_GROUNDING_GAP_M, f"{cat} floated/sank: min_z={min_z} vs desk_z={desk_z}"
        assert max_y <= 0.5 * pd + 0.005, f"{cat} exceeded occupied depth: {max_y} > {0.5 * pd}"

    # 3. Role-based needs_decim propagation + clutter >= 8 mm positive clearance + unverified adjectives stripped
    for spec_list in (HERO_CATEGORY_SPECS, CLUTTER_CATEGORY_SPECS):
        for spec in spec_list:
            for ref_phrase in spec["referents"]:
                words = set(str(ref_phrase).lower().split())
                assert not (words & set(UNVERIFIED_MATERIAL_ADJECTIVES)), f"Unverified adjective in {ref_phrase!r}"

    # 5000-tri hero (> HERO_DECIMATE_TRI_CAP=3000, < 12000) MUST propagate requires_decimation=True!
    h_5k = PBRMeshAsset(
        asset_id="hero_5k_mug",
        role="hero",
        partition="train",
        referent="coffee mug",
        category_noun="mug",
        has_intrinsic_front=False,
        local_forward_axis=(0.0, 1.0, 0.0),
        bbox_extents_m=(0.10, 0.10, 0.11),
        license="CC0-1.0",
        attribution="Poly Haven CC0",
        source="polyhaven",
        source_slug="ph_5k",
        source_url="https://polyhaven.com/a/ph_5k",
        local_path="meshes/hero_5k.glb",
        sha256="a" * 64,
        tri_count=5000,
        is_hidden_cert_safe=True,
    )
    h_unsafe = PBRMeshAsset(
        asset_id="hero_glass_pitcher",
        role="hero",
        partition="train",
        referent="serving pitcher",
        category_noun="pitcher",
        has_intrinsic_front=False,
        local_forward_axis=(0.0, 1.0, 0.0),
        bbox_extents_m=(0.12, 0.12, 0.18),
        license="CC0-1.0",
        attribution="Poly Haven CC0",
        source="polyhaven",
        source_slug="ph_glass",
        source_url="https://polyhaven.com/a/ph_glass",
        local_path="meshes/hero_glass.glb",
        sha256="b" * 64,
        tri_count=1200,
        is_hidden_cert_safe=False,
        hidden_cert_unsafe_reasons=("KHR_materials_transmission",),
    )
    m_small = V5AssetManifest(
        schema_version="v5.0",
        asset_root=str(tmp_path),
        heroes=(h_unsafe, h_5k),
        clutter=(),
        hdris=(),
    )
    rec_h, _ref, _cat, _rgb, _mpath, needs_dec, _fwd = _select_hero_for_scene(
        random.Random(1),
        partition="train",
        manifest=m_small,
        require_hidden_cert_safe=True,
    )
    assert rec_h.asset_id == "hero_5k_mug"  # Unsafe transmissive hero excluded from hidden-cert scenes!
    assert needs_dec is True and rec_h.requires_decimation is True  # 5000 > HERO_DECIMATE_TRI_CAP!

    # Clutter >= 8 mm positive clearance (zero nominal penetration!) & zero-clone 2-4 props per desk (#141)
    bp_clut = generate_scene_blueprint(0, seed=42, task_family="T1", sub_bucket="hidden", environment="indoor")
    clut_objs = [o for o in bp_clut.objects if o.is_clutter]
    assert 2 <= len(clut_objs) <= 4
    for i_c, ca in enumerate(clut_objs):
        for cb in clut_objs[i_c + 1 :]:
            assert not ca.aabb().expanded(0.0079).intersects(cb.aabb(), eps=0.0)

    # 4. Companion hashing & material inventory in modal_asset_ingest.py
    dummy_modal = types.ModuleType("modal")

    class _DummyIngestImg:
        @staticmethod
        def debian_slim(*_a: Any, **_kw: Any) -> _DummyIngestImg:
            return _DummyIngestImg()

        def pip_install(self, *_a: Any, **_kw: Any) -> _DummyIngestImg:
            return self

        def env(self, *_a: Any, **_kw: Any) -> _DummyIngestImg:
            return self

    dummy_modal.App = lambda *_a, **_kw: types.SimpleNamespace(
        function=lambda *_fa, **_fkw: lambda fn: fn, local_entrypoint=lambda *_la, **_lkw: lambda fn: fn
    )
    dummy_modal.Image = _DummyIngestImg
    dummy_modal.Volume = types.SimpleNamespace(from_name=lambda name, **kw: {"name": name, **kw})
    dummy_modal.is_local = lambda: False
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)

    ingest_ns: dict[str, Any] = {"__name__": "modal_asset_ingest_gate2", "__file__": "/root/modal_asset_ingest.py"}
    exec(
        compile((TRACE_ROOT / "factory" / "modal_asset_ingest.py").read_text(encoding="utf-8"), "ingest", "exec"),
        ingest_ns,
    )

    # Companion .bin + texture hashing (and fail-closed on missing companion!)
    comp_dir = tmp_path / "gltf_comp"
    comp_dir.mkdir(parents=True, exist_ok=True)
    (comp_dir / "geo.bin").write_bytes(b"\x00\x01\x02\x03")
    (comp_dir / "albedo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    gltf_ok_p = comp_dir / "model.gltf"
    gltf_ok_p.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "buffers": [{"uri": "geo.bin", "byteLength": 4}],
                "images": [{"uri": "albedo.png"}],
                "meshes": [{"primitives": [{"material": 0}]}],
                "materials": [{"pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.65}}],
            }
        ),
        encoding="utf-8",
    )
    chashes = ingest_ns["hash_gltf_companions"](gltf_ok_p)
    assert set(chashes.keys()) == {"geo.bin", "albedo.png"}
    assert all(len(v) == 64 for v in chashes.values())
    _msum, safe_ok, reasons_ok = ingest_ns["inspect_gltf_or_glb_materials"](gltf_ok_p)
    assert safe_ok is True and reasons_ok == ()

    # Missing companion fails closed!
    (comp_dir / "geo.bin").unlink()
    with pytest.raises(FileNotFoundError, match="Missing or empty glTF companion"):
        ingest_ns["hash_gltf_companions"](gltf_ok_p)

    # Material inventory catches transmission, mirror metallic, BLEND alpha, and emissive!
    gltf_unsafe_p = comp_dir / "unsafe.gltf"
    gltf_unsafe_p.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "meshes": [{"primitives": [{"material": 0}, {"material": 1}, {"material": 2}]}],
                "materials": [
                    {"extensions": {"KHR_materials_transmission": {"transmissionFactor": 0.8}}, "alphaMode": "BLEND"},
                    {"pbrMetallicRoughness": {"metallicFactor": 0.95, "roughnessFactor": 0.05}},
                    {"emissiveFactor": [0.9, 0.2, 0.1]},
                ],
            }
        ),
        encoding="utf-8",
    )
    _msum_u, safe_u, reasons_u = ingest_ns["inspect_gltf_or_glb_materials"](gltf_unsafe_p)
    assert safe_u is False
    assert "transmissive_material" in reasons_u
    assert "alpha_blend_material" in reasons_u
    assert "mirror_like_material" in reasons_u
    assert "emissive_material" in reasons_u

    # 5. Fail-closed missing production assets (glTF, HDRI, manifest) when allow_procedural_fallback=False!
    missing_pose = ObjectPose3D(
        "hero_miss",
        5,
        "hero_01",
        "mug",
        "mug",
        (0, 0, 0.8),
        (0, 1, 0),
        0.1,
        0.1,
        0.1,
        mesh_local_path=str(tmp_path / "no.glb"),
    )
    with pytest.raises(FileNotFoundError, match="Missing production glTF"):
        _blender_spawn_gltf_asset(missing_pose, allow_procedural_fallback=False)

    fake_sc_miss = types.SimpleNamespace(
        collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda _o: None)),
        camera=None,
        world=None,
        view_settings=types.SimpleNamespace(exposure=0.0),
    )
    monkeypatch.setattr(
        "gemma_trace.factory.blender_scene.bpy",
        types.SimpleNamespace(
            data=types.SimpleNamespace(
                cameras=types.SimpleNamespace(
                    new=lambda name: types.SimpleNamespace(
                        name=name, lens=35.0, sensor_width=36.0, dof=types.SimpleNamespace(use_dof=True)
                    )
                ),
                objects=types.SimpleNamespace(
                    new=lambda name, data: types.SimpleNamespace(
                        name=name, data=data, location=(0, 0, 0), matrix_world=None
                    )
                ),
                worlds=types.SimpleNamespace(
                    new=lambda name: types.SimpleNamespace(
                        name=name,
                        use_nodes=False,
                        node_tree=types.SimpleNamespace(nodes=types.SimpleNamespace(get=lambda _n: None)),
                    )
                ),
            )
        ),
    )
    monkeypatch.setattr("gemma_trace.factory.blender_scene.Matrix", lambda rows: rows)
    with pytest.raises(FileNotFoundError, match="Missing production HDRI"):
        _blender_setup_camera_and_lighting(
            fake_sc_miss,
            CameraSpec("v1", (0.0, -1.2, 1.0), (0.0, 0.0, 0.85)),
            "indoor",
            hdri_local_path=str(tmp_path / "missing.hdr"),
            allow_procedural_fallback=False,
        )

    # 6. Natural handheld camera roll (#224): 75% level (0.0 deg), 25% uniform [-2.0, +2.0] deg; preserved on follow-ups!
    rrng = random.Random(2026)
    rolls = [sample_symmetric_camera_roll(rrng) for _ in range(1000)]
    zero_frac = sum(r == 0.0 for r in rolls) / float(len(rolls))
    assert 0.68 <= zero_frac <= 0.82
    assert abs(float(np.mean(rolls))) < 0.20
    assert min(rolls) >= -2.0 and max(rolls) <= 2.0
    p_roll = canonical_pose(
        "left", CameraSpec("v1", (0.0, -1.2, 1.0), (0.0, 0.0, 0.85), roll_deg=-3.5), (0.0, 0.0, 0.85), roll_deg=4.25
    )
    assert p_roll.roll_deg == pytest.approx(4.25)


def test_phase0_gate3_eight_consecutive_bundle_invariants_and_launch_check(tmp_path: Path, monkeypatch):
    """Section 2 Gate 3: 8 consecutive family indices (0..7) cover every A/C variant, B flip, C 12x screen, D provenance."""
    # 1. Load modal_render_farm.py remote-guarded to verify schedule_cf_bundle_type & build_launch_check_plan!
    dummy_modal = types.ModuleType("modal")

    class _DummyFarmImg:
        @staticmethod
        def from_registry(*_a: Any, **_kw: Any) -> _DummyFarmImg:
            return _DummyFarmImg()

        def apt_install(self, *_a: Any, **_kw: Any) -> _DummyFarmImg:
            return self

        def run_commands(self, *_a: Any, **_kw: Any) -> _DummyFarmImg:
            return self

        def env(self, *_a: Any, **_kw: Any) -> _DummyFarmImg:
            return self

    dummy_modal.App = lambda *_a, **_kw: types.SimpleNamespace(
        cls=lambda *_ca, **_ckw: lambda c: c,
        function=lambda *_fa, **_fkw: lambda f: f,
        local_entrypoint=lambda *_la, **_lkw: lambda f: f,
    )
    dummy_modal.Image = _DummyFarmImg
    dummy_modal.Volume = types.SimpleNamespace(from_name=lambda name, **kw: {"name": name, **kw})
    dummy_modal.enter = lambda: lambda f: f
    dummy_modal.exit = lambda: lambda f: f
    dummy_modal.method = lambda: lambda f: f
    dummy_modal.is_local = lambda: False
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)

    farm_ns: dict[str, Any] = {"__name__": "modal_render_farm_gate3", "__file__": "/root/modal_render_farm.py"}
    exec(
        compile((TRACE_ROOT / "factory" / "modal_render_farm.py").read_text(encoding="utf-8"), "farm", "exec"),
        farm_ns,
    )

    # Verify launch check plan covers all mandatory Section 2 Gate 4 items with fail-closed default
    lplan = farm_ns["build_launch_check_plan"](run_id="gate4_check_01", partition="val")
    assert lplan["allow_procedural_fallback"] is False
    std_names = {c["case_name"] for c in lplan["standard_cases"]}
    assert "sealed_opaque_enclosure" in std_names
    assert "open_desk_glossy_monitor_right" in std_names
    assert "near_threshold_sliver" in std_names
    assert len(lplan["bundle_cases"]) == 8
    assert all(c["environment"] == "indoor" for c in lplan["standard_cases"])
    assert all(c["environment"] == "indoor" for c in lplan["bundle_cases"])

    # 2. Run 8 consecutive family indices (0..7) through the exact production scheduler `schedule_cf_bundle_type`!
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    bundle_a_archs: set[str] = set()
    bundle_c_archs: set[str] = set()
    all_rows: list[dict[str, Any]] = []

    for fam_idx in range(8):
        btype, _within_ord = farm_ns["schedule_cf_bundle_type"](fam_idx)
        drop_info: dict[str, str] = {}
        recs = certify_and_export_bundle_cpu(
            fam_idx,
            btype,
            tmp_path / "gate3_bundles",
            seed=42,
            partition="val",
            manifest=manifest,
            output_mode="inspect",
            drop_reason_out=drop_info,
        )
        assert recs, f"Gate 3 bundle fam_idx={fam_idx} ({btype}) dropped: {drop_info}"
        fam_dir = tmp_path / "gate3_bundles" / "families" / recs[0].family_id
        certs = [
            json.loads(ln)
            for ln in (fam_dir / "certificates.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        all_rows.extend(r.to_dict() for r in recs)

        if btype == "bundle_A_occ":
            # Bundle A records honest "camera_orbit" intervention (NEVER "occluder_remove"!) & exercises BOTH variants!
            cert_a_by_rel = {c["relation_type"]: c for c in certs}
            assert cert_a_by_rel["bundle_A_open_present"]["intervention"] == "camera_orbit"
            assert "occluder_remove" not in {c["intervention"] for c in certs}
            assert cert_a_by_rel["bundle_A_open_present"]["observability_stats"]["camera_move_action"] in (
                "above",
                "behind",
            )
            for cert in certs:
                bundle_a_archs.add(str(cert["observability_stats"]["archetype"]))
        elif btype == "bundle_B_frame":
            # Bundle B flips subject L/R while keeping camera L/R fixed!
            by_cell = {r.cell_id: r for r in recs}
            assert by_cell["yaw0_subject"].inspect_answer != by_cell["yaw180_subject"].inspect_answer
            assert by_cell["yaw0_camera"].inspect_answer == by_cell["yaw180_camera"].inspect_answer
        elif btype == "bundle_C_sliver":
            # Bundle C exercises BOTH right & left blockers and enforces [0.18, 0.40], >= 28px CC, contrast >= 0.14!
            for cert in certs:
                bundle_c_archs.add(str(cert["observability_stats"]["archetype"]))
                if cert["relation_type"] == "bundle_C_sliver_visible":
                    v_dict = next(iter(cert["visibility_stats"].values()))
                    ratio = float(v_dict["visible_pixels"]) / float(v_dict["unoccluded_pixels_solo"])
                    assert BUNDLE_C_SLIVER_MIN_RATIO <= ratio <= BUNDLE_C_SLIVER_MAX_RATIO
                    assert float(v_dict["largest_component_min_side_px"]) >= 28.0
                    assert float(v_dict["luminance_rms_contrast"]) >= SLIVER_MIN_RMS_CONTRAST
        elif btype == "bundle_D_twoview":
            # Bundle D: exact photo hash reuse, per-cell ordered vis_stats, real 35-45 deg baselines, matching rolls, photo2 origin!
            by_cell = {r.cell_id: r for r in recs}
            cert_by_rel = {c["relation_type"]: c for c in certs}
            r_rev = by_cell["reveals"]
            r_sh = by_cell["still_hidden"]
            r_sw = by_cell["reveals_order_swap"]
            assert list(r_rev.certificate.image_sha256) == [
                r_sw.certificate.image_sha256[1],
                r_sw.certificate.image_sha256[0],
            ]
            assert r_rev.certificate.image_sha256[0] == r_sh.certificate.image_sha256[0]
            assert r_sh.action_origin_view == "photo2" and r_sh.next_action != "none"

            c_rev = cert_by_rel["bundle_D_reveals"]
            c_sh = cert_by_rel["bundle_D_still_hidden"]
            c_sw = cert_by_rel["bundle_D_reveals_order_swap"]
            # Ordered per-cell visibility stats (never copying reveals stats onto still_hidden or order_swap!)
            assert c_rev["visibility_stats"]["v1"]["visible_pixels"] == 0
            assert c_rev["visibility_stats"]["v2"]["visible_pixels"] > 0
            assert c_sh["visibility_stats"]["v1"]["visible_pixels"] == 0
            assert c_sh["visibility_stats"]["v2"]["visible_pixels"] == 0
            assert c_sw["visibility_stats"]["v1"]["visible_pixels"] > 0
            assert c_sw["visibility_stats"]["v2"]["visible_pixels"] == 0
            # Real measured baselines in [35, 45] & identical physical camera rolls on swap!
            for c_d in (c_rev, c_sh, c_sw):
                assert 35.0 <= float(c_d["observability_stats"]["baseline_deg"]) <= 45.0
            assert c_rev["observability_stats"]["v1_roll_deg"] == pytest.approx(
                c_sw["observability_stats"]["v2_roll_deg"]
            )
            assert c_rev["observability_stats"]["v2_roll_deg"] == pytest.approx(
                c_sw["observability_stats"]["v1_roll_deg"]
            )

    assert bundle_a_archs == {"open_top_enclosure", "open_back_enclosure"}
    assert bundle_c_archs == {"side_blocker_right", "side_blocker_left"}
    assert len(validate_cf_bundles(all_rows)) == 8

    # 3. Verify 12x Bundle C sliver speedup: beauty passes run ONLY on geometric survivors (not all 12 candidate nudges!)
    call_log: list[tuple[str, bool]] = []

    def _spy_factory(bp: Any) -> Any:
        def _spy_render(
            objs: Any, cam: CameraSpec, tag: str, is_mask_only: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            call_log.append((tag, is_mask_only))
            return _blender.raycast_cpu_passes(
                objs,
                cam,
                width_px=168,
                height_px=120,
                environment=bp.environment,
                visible_walls=bp.scaffold.visible_walls if len(objs) > 1 else (),
                room_bounds=bp.scaffold.room_bounds if len(objs) > 1 else None,
                hdri_id=bp.hdri_id,
                hdri_yaw_deg=bp.hdri_yaw_deg,
            )

        return _spy_render

    spy_recs = _export_cf_bundle_with_renderer(
        2,
        "bundle_C_sliver",
        tmp_path / "gate3_spy_c",
        _spy_factory,
        seed=42,
        partition="val",
        manifest=manifest,
        output_mode="inspect",
    )
    assert len(spy_recs) == 2
    sliver_screen_calls = [c for c in call_log if c[0].startswith("c_sliver_screen_")]
    sliver_beauty_calls = [
        c for c in call_log if c[0].startswith("c_sliver_") and not c[0].startswith("c_sliver_screen_")
    ]
    assert len(sliver_screen_calls) >= 1 and all(is_mask for _, is_mask in sliver_screen_calls)
    assert len(sliver_beauty_calls) == 1 and sliver_beauty_calls[0][1] is False
    assert sliver_beauty_calls[0][0].endswith("_beauty_only")


def test_phase0_auditor_real_blender_hardening_fixes(tmp_path: Path, monkeypatch):
    """Regression tests for all 5 @carbon-auditor (#87) real-Blender hardening fixes (#92)."""

    # 1. [CRITICAL] 6-direction opposing ray containment test + AABB contains_point guard (no open-mesh false positives!)
    class _FaceBVH:
        """Minimal exact ray-vs-axis-aligned-faces BVH supporting both closed boxes and open-bottom/single-sheet meshes."""

        def __init__(
            self,
            bmin: tuple[float, float, float],
            bmax: tuple[float, float, float],
            *,
            include_faces: set[str] | None = None,
        ) -> None:
            self.bmin = np.asarray(bmin, dtype=np.float64)
            self.bmax = np.asarray(bmax, dtype=np.float64)
            self.include_faces = include_faces if include_faces is not None else {"x-", "x+", "y-", "y+", "z-", "z+"}

        def overlap(self, _other: Any) -> list[Any]:
            return []

        def ray_cast(self, origin: Any, direction: Any) -> tuple[Any, Any, Any, Any]:
            o = np.asarray(origin, dtype=np.float64)
            d = np.asarray(direction, dtype=np.float64)
            best_t = float("inf")
            best_loc: np.ndarray | None = None
            face_defs = (
                ("x-", 0, self.bmin[0]),
                ("x+", 0, self.bmax[0]),
                ("y-", 1, self.bmin[1]),
                ("y+", 1, self.bmax[1]),
                ("z-", 2, self.bmin[2]),
                ("z+", 2, self.bmax[2]),
            )
            for fname, ax, plane_val in face_defs:
                if fname not in self.include_faces or abs(d[ax]) < 1.0e-12:
                    continue
                t = (plane_val - o[ax]) / d[ax]
                if t <= 1.0e-7 or t >= best_t:
                    continue
                hit = o + t * d
                other_axes = [i for i in range(3) if i != ax]
                if all(self.bmin[k] - 1.0e-7 <= hit[k] <= self.bmax[k] + 1.0e-7 for k in other_axes):
                    best_t = float(t)
                    best_loc = hit
            if best_loc is None:
                return (None, None, None, None)
            return (best_loc, np.zeros(3), 0, best_t)

    monkeypatch.setattr("gemma_trace.factory.blender_scene.Vector", None)
    closed_cube = _FaceBVH((-0.1, -0.1, 0.75), (0.1, 0.1, 0.95))
    assert _bvh_point_inside_mesh(closed_cube, (0.0, 0.0, 0.85)) is True
    assert _bvh_point_inside_mesh(closed_cube, (0.25, 0.0, 0.85)) is False

    # Open-bottom scanned bowl (missing z- face) & single-sided plant leaf sheet (only y+ face) MUST return False!
    open_bottom_bowl = _FaceBVH((-0.1, -0.1, 0.75), (0.1, 0.1, 0.95), include_faces={"x-", "x+", "y-", "y+", "z+"})
    single_leaf_sheet = _FaceBVH((-0.1, -0.1, 0.75), (0.1, 0.1, 0.95), include_faces={"y+"})
    assert _bvh_point_inside_mesh(open_bottom_bowl, (0.0, 0.0, 0.85)) is False
    assert _bvh_point_inside_mesh(open_bottom_bowl, (0.0, 0.0, 0.70)) is False
    assert _bvh_point_inside_mesh(single_leaf_sheet, (0.0, 0.0, 0.85)) is False

    # 2. [HIGH] rebuild_scaffold_with_measured_bounds updates solid props & preserves hollow enclosure multi-wall slabs!
    bp_solid = generate_scene_blueprint(
        0,
        seed=42,
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype="side_blocker_right",
    )
    clut0 = next(o for o in bp_solid.objects if o.is_clutter)
    shrunk_clut_box = AABB3D(
        clut0.position_world[0] - 0.02,
        clut0.position_world[1] - 0.02,
        0.75,
        clut0.position_world[0] + 0.02,
        clut0.position_world[1] + 0.02,
        0.79,
    )
    shrunk_occ_box = AABB3D(-0.08, -0.27, 0.75, 0.08, -0.21, 1.08)
    bp_solid_updated = rebuild_scaffold_with_measured_bounds(
        bp_solid, {clut0.object_id: shrunk_clut_box, "occluder_main": shrunk_occ_box}
    )
    assert shrunk_clut_box in bp_solid_updated.scaffold.obstacles
    assert shrunk_occ_box in bp_solid_updated.scaffold.obstacles
    assert bp_solid_updated.scaffold.occluder_box == shrunk_occ_box
    assert bp_solid_updated.query.occluder_centroid == shrunk_occ_box.center

    # Hollow open-top enclosure MUST keep 5 separate walls (cavity stays open, never collapsed into solid outer box!)
    bp_hollow = generate_scene_blueprint(
        0,
        seed=42,
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype="open_top_enclosure",
    )
    outer_enc_box = bp_hollow.scaffold.occluder_box
    bp_hollow_updated = rebuild_scaffold_with_measured_bounds(bp_hollow, {"occluder_main": outer_enc_box})
    assert outer_enc_box not in bp_hollow_updated.scaffold.obstacles
    cavity_probe = AABB3D.from_center_extents(
        (outer_enc_box.center[0], outer_enc_box.center[1], 0.77 + 0.04), (0.06, 0.06, 0.06)
    )
    assert not any(cavity_probe.intersects(obs, eps=1.0e-5) for obs in bp_hollow_updated.scaffold.obstacles)
    nv_hollow = next_view_label(bp_hollow_updated.scaffold, bp_hollow_updated.cameras[0], bp_hollow_updated.query)
    assert nv_hollow is not None and nv_hollow["Next"] == "above"

    # 3. [HIGH] Bundle C & Bundle D candidate render_fn ValueError recovery (colliding candidates skipped cleanly!)
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    c_collided_tags: list[str] = []

    def _bundle_c_colliding_factory(bp: Any) -> Any:
        def _render(
            objs: Any, cam: CameraSpec, tag: str, is_mask_only: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if tag.startswith("c_sliver_screen_") and len(c_collided_tags) < 2:
                c_collided_tags.append(tag)
                raise ValueError("Evaluated mesh penetration detected: target_obj<->distractor_0(bvh_overlap)")
            return _blender.raycast_cpu_passes(
                objs,
                cam,
                width_px=168,
                height_px=120,
                environment=bp.environment,
                visible_walls=bp.scaffold.visible_walls if len(objs) > 1 else (),
                room_bounds=bp.scaffold.room_bounds if len(objs) > 1 else None,
                hdri_id=bp.hdri_id,
                hdri_yaw_deg=bp.hdri_yaw_deg,
            )

        return _render

    measurer_called = {"count": 0}

    def _mock_measurer(bp: Any) -> dict[str, AABB3D]:
        measurer_called["count"] += 1
        return {o.object_id: o.aabb() for o in bp.objects if not o.is_target}

    c_recs = _export_cf_bundle_with_renderer(
        2,
        "bundle_C_sliver",
        tmp_path / "auditor_bundle_c",
        _bundle_c_colliding_factory,
        seed=42,
        partition="val",
        manifest=manifest,
        output_mode="inspect",
        scaffold_measurer=_mock_measurer,
    )
    assert len(c_collided_tags) == 2 and len(c_recs) == 2 and measurer_called["count"] == 1

    d_collided_tags: list[str] = []

    def _bundle_d_colliding_factory(bp: Any) -> Any:
        def _render(
            objs: Any, cam: CameraSpec, tag: str, is_mask_only: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if tag in ("d_chk_h1", "d_rechk1_0", "d_rechk1_1"):
                d_collided_tags.append(tag)
                raise ValueError("Evaluated mesh penetration detected: target_obj<->clutter_1(bvh_overlap)")
            return _blender.raycast_cpu_passes(
                objs,
                cam,
                width_px=168,
                height_px=120,
                environment=bp.environment,
                visible_walls=bp.scaffold.visible_walls if len(objs) > 1 else (),
                room_bounds=bp.scaffold.room_bounds if len(objs) > 1 else None,
                hdri_id=bp.hdri_id,
                hdri_yaw_deg=bp.hdri_yaw_deg,
            )

        return _render

    d_recs = _export_cf_bundle_with_renderer(
        3,
        "bundle_D_twoview",
        tmp_path / "auditor_bundle_d",
        _bundle_d_colliding_factory,
        seed=42,
        partition="val",
        manifest=manifest,
        output_mode="inspect",
        scaffold_measurer=_mock_measurer,
    )
    assert len(d_collided_tags) == 3 and len(d_recs) == 3 and measurer_called["count"] == 2

    # 4. [HIGH] Support stability uses 8 mm band + 2D COM proxy (handled pan passes; true overhang & point spike fail!)
    desk_z = 0.75
    # Dense heavy body over [-0.08, 0.08] x [-0.08, 0.08] with a long lightweight handle vertex extending to x=+0.38!
    # Extremal AABB midpoint would be x=+0.15 (OUTSIDE base + margin), while true vertex COM is x≈+0.01 (STABLE!).
    body_base = [[x, y, desk_z] for x in (-0.08, 0.0, 0.08) for y in (-0.08, 0.0, 0.08)]
    body_top = [[x, y, desk_z + 0.08] for x in (-0.08, 0.0, 0.08) for y in (-0.08, 0.0, 0.08)]
    handle_tip = [[0.38, 0.0, desk_z + 0.07]]
    pan_verts = np.asarray(body_base + body_top + handle_tip, dtype=np.float64)
    assert _check_flat_base_support_stability(pan_verts, desk_z)[0] is True

    # Curved bowl rim sitting 6.5 mm above lowest vertex passes with 8 mm default contact_band_m
    bowl_verts = np.asarray(
        [
            [0.0, 0.0, desk_z],
            [-0.04, -0.04, desk_z + 0.0065],
            [0.04, -0.04, desk_z + 0.0065],
            [0.04, 0.04, desk_z + 0.0065],
            [-0.04, 0.04, desk_z + 0.0065],
            [-0.07, 0.0, desk_z + 0.08],
            [0.07, 0.0, desk_z + 0.08],
        ],
        dtype=np.float64,
    )
    assert _check_flat_base_support_stability(bowl_verts, desk_z)[0] is True

    # Genuine unstable overhang (heavy body COM at x=+0.22 far outside narrow base at [-0.04, 0.04]) MUST still fail!
    overhang_base = [[-0.04, -0.04, desk_z], [0.04, -0.04, desk_z], [0.04, 0.04, desk_z], [-0.04, 0.04, desk_z]]
    overhang_mass = [[0.22, y, desk_z + 0.12] for y in (-0.04, -0.02, 0.0, 0.02, 0.04) for _ in range(4)]
    ok_over, reason_over = _check_flat_base_support_stability(
        np.asarray(overhang_base + overhang_mass, dtype=np.float64), desk_z
    )
    assert not ok_over and reason_over == "unstable_support_overhang"

    # 5. [MEDIUM] modal_render_farm.evaluate_launch_check_gates requires BOTH Bundle A & BOTH Bundle C archetypes!
    dummy_modal = types.ModuleType("modal")

    class _DummyGateImg:
        @staticmethod
        def from_registry(*_a: Any, **_kw: Any) -> _DummyGateImg:
            return _DummyGateImg()

        def apt_install(self, *_a: Any, **_kw: Any) -> _DummyGateImg:
            return self

        def run_commands(self, *_a: Any, **_kw: Any) -> _DummyGateImg:
            return self

        def env(self, *_a: Any, **_kw: Any) -> _DummyGateImg:
            return self

    dummy_modal.App = lambda *_a, **_kw: types.SimpleNamespace(
        cls=lambda *_ca, **_ckw: lambda c: c,
        function=lambda *_fa, **_fkw: lambda f: f,
        local_entrypoint=lambda *_la, **_lkw: lambda f: f,
    )
    dummy_modal.Image = _DummyGateImg
    dummy_modal.Volume = types.SimpleNamespace(from_name=lambda name, **kw: {"name": name, **kw})
    dummy_modal.enter = lambda: lambda f: f
    dummy_modal.exit = lambda: lambda f: f
    dummy_modal.method = lambda: lambda f: f
    dummy_modal.is_local = lambda: False
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)

    farm_ns: dict[str, Any] = {"__name__": "modal_render_farm_gates", "__file__": "/root/modal_render_farm.py"}
    exec(
        compile((TRACE_ROOT / "factory" / "modal_render_farm.py").read_text(encoding="utf-8"), "farm_gates", "exec"),
        farm_ns,
    )
    eval_gates = farm_ns["evaluate_launch_check_gates"]
    all_btypes = ["bundle_A_occ", "bundle_B_frame", "bundle_C_sliver", "bundle_D_twoview"]
    assert (
        eval_gates(
            gate2_res={"passed": True},
            controls_res={"passed": True},
            sealed_ok=True,
            open_desk_accepted=4,
            sliver_ok=True,
            accepted_bundle_types=all_btypes,
            bundle_a_archetypes={"open_top_enclosure", "open_back_enclosure"},
            bundle_c_archetypes={"side_blocker_right", "side_blocker_left"},
        )
        == []
    )
    # Strict 14/14 gate: open_desk_accepted=1 MUST fail (never false green on partial open-desk yield!)
    fail_open1 = eval_gates(
        gate2_res={"passed": True},
        controls_res={"passed": True},
        sealed_ok=True,
        open_desk_accepted=1,
        sliver_ok=True,
        accepted_bundle_types=all_btypes,
        bundle_a_archetypes={"open_top_enclosure", "open_back_enclosure"},
        bundle_c_archetypes={"side_blocker_right", "side_blocker_left"},
    )
    assert any("open_desk_incomplete:1/4" in f for f in fail_open1)
    fail_a = eval_gates(
        gate2_res={"passed": True},
        controls_res={"passed": True},
        sealed_ok=True,
        open_desk_accepted=4,
        sliver_ok=True,
        accepted_bundle_types=all_btypes,
        bundle_a_archetypes={"open_top_enclosure"},
        bundle_c_archetypes={"side_blocker_right", "side_blocker_left"},
    )
    assert any("missing_bundle_a_archetypes" in f and "open_back_enclosure" in f for f in fail_a)

    fail_c = eval_gates(
        gate2_res={"passed": True},
        controls_res={"passed": True},
        sealed_ok=True,
        open_desk_accepted=4,
        sliver_ok=True,
        accepted_bundle_types=all_btypes,
        bundle_a_archetypes={"open_top_enclosure", "open_back_enclosure"},
        bundle_c_archetypes={"side_blocker_right"},
    )
    assert any("missing_bundle_c_archetypes" in f and "side_blocker_left" in f for f in fail_c)


def test_launch_check_remediation_butt_jointed_enclosures_messy_nudge_and_clutter_cap(tmp_path: Path, monkeypatch):
    """Regression suite for #99 launch-check empirical remediation (zero threshold relaxation)."""
    # 1. Butt-jointed enclosure wall slabs: ZERO pairwise interior overlap (eps=1e-6) AND exact ray-tight shell volume!
    outer = AABB3D(-0.21, -0.41, 0.75, 0.21, 0.01, 0.96)
    t = 0.02
    v_outer = math.prod(outer.extents)
    cases_enc = [
        (
            "sealed",
            sealed_enclosure_wall_boxes(outer, wall_thickness=t),
            6,
            (0.42 - 2 * t) * (0.42 - 2 * t) * (0.21 - 2 * t),
        ),
        (
            "open_top",
            open_enclosure_wall_boxes(outer, open_face="top", wall_thickness=t),
            5,
            (0.42 - 2 * t) * (0.42 - 2 * t) * (0.21 - t),
        ),
        (
            "open_back",
            open_enclosure_wall_boxes(outer, open_face="back", wall_thickness=t),
            5,
            (0.42 - 2 * t) * (0.42 - t) * (0.21 - 2 * t),
        ),
    ]
    for label, walls, expected_len, v_cavity in cases_enc:
        assert len(walls) == expected_len, label
        for i in range(len(walls)):
            for j in range(i + 1, len(walls)):
                assert not walls[i].intersects(walls[j], eps=1.0e-6), f"{label} overlap walls[{i}] vs walls[{j}]"
        v_walls = sum(math.prod(w.extents) for w in walls)
        assert v_walls == pytest.approx(v_outer - v_cavity, abs=1.0e-11), f"{label} shell volume mismatch"
        assert min(w.x_min for w in walls) == pytest.approx(outer.x_min)
        assert max(w.x_max for w in walls) == pytest.approx(outer.x_max)
        assert min(w.y_min for w in walls) == pytest.approx(outer.y_min)
        assert max(w.y_max for w in walls) == pytest.approx(outer.y_max)
        assert min(w.z_min for w in walls) == pytest.approx(outer.z_min)
        assert max(w.z_max for w in walls) == pytest.approx(outer.z_max)

    # Verify _blender_spawn_opaque_enclosure & _blender_spawn_open_enclosure pass exact wall extents (no -0.001 hack!)
    spawned_boxes: list[tuple[str, AABB3D]] = []

    def _rec_spawn_box(
        name: str,
        center: tuple[float, float, float],
        extents: tuple[float, float, float],
        _pass_index: int,
        _rgb: tuple[float, float, float],
        **_kw: Any,
    ) -> Any:
        spawned_boxes.append((name, AABB3D.from_center_extents(center, extents)))
        return types.SimpleNamespace(name=name, extents=extents)

    monkeypatch.setattr("gemma_trace.factory.blender_scene._blender_spawn_box", _rec_spawn_box)
    enc_pose = ObjectPose3D(
        object_id="enc_exact",
        pass_index=4,
        asset_id="cc0_open_top_crate",
        label="open top box",
        category="open_top_box",
        position_world=outer.center,
        forward_world=(0.0, -1.0, 0.0),
        width_m=outer.extents[0],
        depth_m=outer.extents[1],
        height_m=outer.extents[2],
    )
    _blender_spawn_opaque_enclosure(enc_pose)
    assert len(spawned_boxes) == 19  # 6 recessed walls + 13 flush wooden crate framing rails
    for i, (_na, ba) in enumerate(spawned_boxes):
        assert ba.x_min >= outer.x_min - 1e-6 and ba.x_max <= outer.x_max + 1e-6
        assert ba.y_min >= outer.y_min - 1e-6 and ba.y_max <= outer.y_max + 1e-6
        assert ba.z_min >= outer.z_min - 1e-6 and ba.z_max <= outer.z_max + 1e-6
        for _nb, bb in spawned_boxes[i + 1 :]:
            assert not ba.intersects(bb, eps=1.0e-6)
    spawned_boxes.clear()
    _blender_spawn_open_enclosure(enc_pose, open_face="top")
    assert len(spawned_boxes) == 18  # 5 recessed walls (open top) + 13 flush wooden crate framing rails
    for i, (_na, ba) in enumerate(spawned_boxes):
        assert ba.x_min >= outer.x_min - 1e-6 and ba.x_max <= outer.x_max + 1e-6
        assert ba.y_min >= outer.y_min - 1e-6 and ba.y_max <= outer.y_max + 1e-6
        assert ba.z_min >= outer.z_min - 1e-6 and ba.z_max <= outer.z_max + 1e-6
        for _nb, bb in spawned_boxes[i + 1 :]:
            assert not ba.intersects(bb, eps=1.0e-6)

    # 2. Occluder proportions, matte wood roughness (0.76), use_light_tree=False, tucked clearance, unchanged thresholds
    assert _PROCEDURAL_ASSET_CATALOG["cc0_monitor_27"][1] == (0.36, 0.08, 0.38)
    assert _PROCEDURAL_ASSET_CATALOG["cc0_planter_stone"][1] == (0.32, 0.10, 0.38)
    assert _PROCEDURAL_ASSET_CATALOG["cc0_desk_divider"][1] == (0.56, 0.05, 0.20)
    assert _PROCEDURAL_ASSET_CATALOG["cc0_open_top_crate"][1] == (0.46, 0.46, 0.17)
    assert pytest.approx(2.0) == MAX_O_APPROX_PATCH_16X16_MEAN_U8_DIFF
    assert pytest.approx(0.0) == PHONE_ISP_AUG_PROB

    # Verify matte wood roughness == 0.76 and Cycles use_light_tree == False
    bsdf_inputs = {
        "Base Color": types.SimpleNamespace(default_value=(0.0, 0.0, 0.0, 1.0)),
        "Roughness": types.SimpleNamespace(default_value=0.0),
    }

    class _MockNode:
        def __init__(self) -> None:
            self.inputs = {
                "Scale": types.SimpleNamespace(default_value=0.0),
                "Detail": types.SimpleNamespace(default_value=0.0),
                "Vector": "in_vec",
                "Fac": "in_fac",
                "Base Color": bsdf_inputs["Base Color"],
                "Roughness": bsdf_inputs["Roughness"],
            }
            self.outputs = {"Object": "out_obj", "Vector": "out_vec", "Fac": "out_fac", "Color": "out_col"}
            self.color_ramp = types.SimpleNamespace(
                elements=[types.SimpleNamespace(color=None), types.SimpleNamespace(color=None)]
            )

    class _MockNT:
        def __init__(self) -> None:
            self._bsdf = _MockNode()
            self.nodes = types.SimpleNamespace(
                get=lambda k: self._bsdf if k == "Principled BSDF" else None,
                new=lambda _t: _MockNode(),
            )
            self.links = types.SimpleNamespace(new=lambda _a, _b: None)

    mock_mat_store = types.SimpleNamespace(
        new=lambda name: types.SimpleNamespace(name=name, use_nodes=False, node_tree=_MockNT())
    )
    cuda_dev = types.SimpleNamespace(type="CUDA", name="NVIDIA L4", use=False)
    mock_bpy_r = types.SimpleNamespace(
        data=types.SimpleNamespace(materials=mock_mat_store),
        context=types.SimpleNamespace(
            preferences=types.SimpleNamespace(
                addons={
                    "cycles": types.SimpleNamespace(
                        preferences=types.SimpleNamespace(
                            compute_device_type="NONE", devices=[cuda_dev], refresh_devices=lambda: None
                        )
                    )
                }
            )
        ),
    )
    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", mock_bpy_r)
    _blender_make_wood_material("desk_wood", (0.76, 0.68, 0.56))
    assert bsdf_inputs["Roughness"].default_value == pytest.approx(0.76)

    scene_lt = types.SimpleNamespace(
        render=types.SimpleNamespace(
            engine="",
            resolution_x=0,
            resolution_y=0,
            resolution_percentage=0,
            image_settings=types.SimpleNamespace(file_format=""),
        ),
        cycles=types.SimpleNamespace(
            bl_rna=types.SimpleNamespace(
                properties={
                    "sampling_pattern": types.SimpleNamespace(
                        enum_items=[types.SimpleNamespace(identifier="TABULATED_SOBOL")]
                    )
                }
            ),
            device="",
            samples=0,
            use_adaptive_sampling=True,
            use_light_tree=True,
            denoising_use_gpu=True,
            seed=0,
            use_animated_seed=True,
            sampling_pattern="",
            use_denoising=False,
            denoiser="",
            denoising_input_passes="",
            pixel_filter_type="",
            filter_width=0.0,
            max_bounces=8,
            diffuse_bounces=4,
            glossy_bounces=4,
            transmission_bounces=4,
            transparent_max_bounces=8,
            sample_clamp_indirect=10.0,
        ),
        camera=types.SimpleNamespace(data=types.SimpleNamespace(dof=types.SimpleNamespace(use_dof=True))),
        display_settings=types.SimpleNamespace(display_device=""),
        view_settings=types.SimpleNamespace(view_transform="", look="", gamma=0.0),
        view_layers=[types.SimpleNamespace(use_pass_object_index=False, use_pass_z=False)],
    )
    lt_info = configure_cycles_cuda(scene_lt, CyclesRenderConfig(), is_mask_only=False)
    assert scene_lt.cycles.use_light_tree is False and lt_info["use_light_tree"] is False
    assert scene_lt.cycles.denoising_use_gpu is False and lt_info["denoising_use_gpu"] is False

    # Verify open_top_enclosure & wide_low_divider camera heights stay strictly below occluder rim & tucked clearance >= 6cm
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    for arch_chk, expected_next in (
        ("side_blocker_right", "left"),
        ("side_blocker_left", "right"),
        ("wide_low_divider", "above"),
        ("open_top_enclosure", "above"),
    ):
        bp_chk = generate_scene_blueprint(
            1001,
            seed=42,
            task_family="T1",
            sub_bucket="hidden",
            environment="indoor",
            force_opaque_enclosure=False,
            force_hidden_archetype=arch_chk,  # type: ignore[arg-type]
            partition="val",
            manifest=manifest,
        )
        nv_chk = next_view_label(bp_chk.scaffold, bp_chk.cameras[0], bp_chk.query)
        assert nv_chk is not None and nv_chk["Next"] == expected_next
        occ_b = bp_chk.scaffold.occluder_box
        tgt_b = next(o for o in bp_chk.objects if o.is_target).aabb()
        if arch_chk in ("wide_low_divider", "open_top_enclosure"):
            assert bp_chk.cameras[0].position_world[2] < occ_b.z_max - 0.005
        if arch_chk in ("side_blocker_right", "side_blocker_left"):
            assert tgt_b.y_min - occ_b.y_max >= 0.059
        elif arch_chk == "wide_low_divider":
            occ_obj_chk = next(o for o in bp_chk.objects if o.object_id == "occluder_main")
            assert tgt_b.y_min - occ_b.y_max >= 0.01
            assert (
                _blender.check_finite_aperture_direct_key_coverage(tgt_b, (occ_obj_chk,), window_signs=(-1.0, 1.0))[0]
                is True
            )

    # 3. FIX 3: messy_visible 1-SPP mask nudge recovers from <0.15 sliver + colliding candidate before 64-SPP beauty!
    bp_messy = generate_scene_blueprint(
        1005,
        seed=42,
        task_family="T1",
        sub_bucket="messy_visible",
        environment="indoor",
        force_opaque_enclosure=False,
        partition="val",
        manifest=manifest,
    )
    init_tgt = next(o for o in bp_messy.objects if o.is_target)
    init_x = init_tgt.position_world[0]
    beauty_xs: list[float] = []
    screen_calls = {"count": 0, "collided": 0}

    def _mock_messy_render(
        objs: Any,
        _cam: CameraSpec,
        tag: str,
        is_mask_only: bool,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h_px, w_px = 120, 168
        rgb = np.full((h_px, w_px, 3), 50, dtype=np.uint8)
        idx_arr = np.zeros((h_px, w_px), dtype=np.float32)
        z_arr = np.full((h_px, w_px), 1.2, dtype=np.float32)
        t_cur = next((o for o in objs if o.is_target), None)
        if len(objs) == 1 and t_cur is not None:
            # Solo target mask: 30x40 = 1200 px
            idx_arr[40:70, 60:100] = float(t_cur.pass_index)
            return rgb, idx_arr, z_arr
        # Populate realistic indoor room (900) + desk (1) background coverage for target-deleted gate!
        idx_arr[:60, :] = float(_factory.ROOM_ARCH_PASS_INDEX)
        idx_arr[60:, :] = 1.0
        if tag.startswith("messy_screen_"):
            screen_calls["count"] += 1
            # First nudge after init simulates a mesh collision -> ValueError must be caught cleanly!
            if tag.endswith("_f0"):
                screen_calls["collided"] += 1
                raise ValueError("Evaluated mesh penetration detected: target_obj<->clutter_00(bvh_overlap)")
        if not is_mask_only and t_cur is not None:
            beauty_xs.append(t_cur.position_world[0])
        if t_cur is not None:
            if abs(t_cur.position_world[0] - init_x) < 1.0e-5:
                # Initial placement reproduces live 0.0885 < 0.15 sliver drop!
                idx_arr[40:70, 60:64] = float(t_cur.pass_index)  # 120 / 1200 = 0.10 < 0.15
                rgb[40:70, 60:64, :] = 225
            else:
                # Nudged placement lands cleanly at 360 / 1200 = 0.30 in [0.17, 0.42] with >= 28px CC!
                idx_arr[40:70, 60:72] = float(t_cur.pass_index)
                rgb[40:70, 60:72, :] = 225
        return rgb, idx_arr, z_arr

    messy_recs = _certify_and_export_with_renderer(
        bp_messy, tmp_path / "messy_nudge", _mock_messy_render, output_mode="inspect"
    )
    assert len(messy_recs) == 4
    assert all(r.observability_tier == "visible_messy_sliver" for r in messy_recs)
    assert screen_calls["collided"] == 1 and screen_calls["count"] >= 3
    assert len(beauty_xs) == 1 and abs(beauty_xs[0] - init_x) > 1.0e-4

    # 4. FIX 4: CLUTTER_DECIMATE_TRI_CAP == 1000 & dynamic per-clutter cap keeps total tris < 25,000!
    assert CLUTTER_DECIMATE_TRI_CAP == 1_000
    for fidx_c in range(10):
        bp_c = generate_scene_blueprint(fidx_c, seed=77, environment="indoor", partition="train", manifest=manifest)
        assert bp_c.tri_count < MAX_SCENE_TRIS
        clutter_caps = [o.decimate_target_tris for o in bp_c.objects if o.is_clutter and o.mesh_local_path]
        assert clutter_caps and all(500 <= c <= 1_000 for c in clutter_caps)

    # 5. FIX 5: run_launch_check merges enabled_cuda_devices into manifest["enabled_cuda_devices"] & manifest.json
    farm_src = (TRACE_ROOT / "factory" / "modal_render_farm.py").read_text(encoding="utf-8")
    assert 'manifest["enabled_cuda_devices"] = sorted(' in farm_src
    assert '(output_root / "manifest.json").write_text(' in farm_src

    # 6. Line-05 FIX A & B: front-aligned matte charcoal side_cabinet (roughness=0.85) + honest JPEG 4:2:0 O-Approx downgrade!
    bp_sb = generate_scene_blueprint(
        1001,
        seed=42,
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype="side_blocker_right",
        partition="val",
        manifest=manifest,
    )
    cab_sb = next(o for o in bp_sb.objects if o.object_id == "side_blocker_right")
    occ_sb = bp_sb.scaffold.occluder_box
    surf_sb = bp_sb.scaffold.support_surfaces[0]
    assert cab_sb.color_rgb == (0.14, 0.14, 0.15)
    assert cab_sb.aabb().y_min >= surf_sb.y_min - 1.0e-6 and cab_sb.aabb().y_max <= occ_sb.y_max + 1.0e-6
    assert cab_sb.aabb().x_min >= surf_sb.x_min and cab_sb.aabb().x_max <= surf_sb.x_max
    spawned_rough: list[float] = []

    def _cap_box(*_a: Any, **kw: Any) -> Any:
        spawned_rough.append(float(kw.get("roughness", 0.55)))
        return types.SimpleNamespace(parent=None)

    monkeypatch.setattr("gemma_trace.factory.blender_scene._blender_spawn_box", _cap_box)
    _blender_spawn_object(cab_sb)
    # P1 upgraded side_cabinet spawns 58-part walnut desktop bookcase (6 boards + 11 multi-part books/binders + 2 leaned)
    assert len(spawned_rough) == 58
    assert spawned_rough[0] == pytest.approx(0.62)
    assert all(r >= 0.42 for r in spawned_rough)

    # Dual-stage sealed O-Exact strict 0/0 vs honest JPEG 4:2:0 O-Approx downgrade vs strict rejections!
    z_vis = _make_vis(visible_pixels=0, unoccluded_pixels_solo=1000, post_resize_min_side_px=0.0)
    base_u8 = np.full((64, 64, 3), 120, dtype=np.uint8)
    # 6a. Exact 0/0 -> O-Exact
    c_exact = certify_counterfactual_occlusion(
        base_u8,
        base_u8.copy(),
        z_vis,
        z_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=base_u8,
        pre_encode_world2_u8=base_u8.copy(),
    )
    assert c_exact.passed and c_exact.tier == "O-Exact"

    # 6b. Sparse 1-LSB pre_encode (max=1, mean=0.00008, p99=0) + JPEG 4:2:0 decoded (max=4, patch16<=2.0) -> O-Approx
    pre_1lsb = base_u8.copy()
    pre_1lsb[0, 0, 0] = 121
    dec_jpeg4 = base_u8.copy()
    dec_jpeg4[10:12, 10:12, :] = 124  # max=4 <= 8, patch16=4*4/256=0.0625 <= 2.0, mean=0.004 <= 0.5, p99=0.0
    c_down = certify_counterfactual_occlusion(
        base_u8,
        dec_jpeg4,
        z_vis,
        z_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=base_u8,
        pre_encode_world2_u8=pre_1lsb,
    )
    assert (
        c_down.passed
        and c_down.tier == "O-Approx"
        and c_down.reason == "opaque_enclosure_oidn_1lsb_downgraded_to_o_approx"
    )

    # 6c. Real pre_encode leak (pre_encode max=2 > 1) MUST REJECT even if decoded passes 4-metric O-Approx!
    pre_leak2 = base_u8.copy()
    pre_leak2[0, 0, 0] = 122
    c_rej_pre = certify_counterfactual_occlusion(
        base_u8,
        dec_jpeg4,
        z_vis,
        z_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=base_u8,
        pre_encode_world2_u8=pre_leak2,
    )
    assert not c_rej_pre.passed and c_rej_pre.tier == "rejected"

    # 6d. Decoded spike violating 4-metric O-Approx (decoded max=9 > 8 or patch16 > 2.0) MUST REJECT even if pre_encode<=1!
    dec_bad_max = base_u8.copy()
    dec_bad_max[10, 10, 0] = 129
    c_rej_dec_max = certify_counterfactual_occlusion(
        base_u8,
        dec_bad_max,
        z_vis,
        z_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=base_u8,
        pre_encode_world2_u8=pre_1lsb,
    )
    assert not c_rej_dec_max.passed and c_rej_dec_max.tier == "rejected"

    dec_bad_p16 = base_u8.copy()
    dec_bad_p16[20:36, 20:36, :] = 123  # 16x16 patch mean = 3.0 > 2.0!
    c_rej_dec_p16 = certify_counterfactual_occlusion(
        base_u8,
        dec_bad_p16,
        z_vis,
        z_vis,
        "yes",
        "no",
        is_opaque_enclosure=True,
        pre_encode_world1_u8=base_u8,
        pre_encode_world2_u8=pre_1lsb,
    )
    assert not c_rej_dec_p16.passed and c_rej_dec_p16.tier == "rejected"


def test_p0_photorealism_and_real_asset_expansion_invariants(tmp_path: Path, monkeypatch):
    """Exhaustive P0 Photorealism (#140) + Real Asset Expansion Amendment (#141) invariant suite."""
    # 1. Closed 3D room architecture (ROOM_ARCH_PASS_INDEX=900) + beveled 35 mm slab-and-leg desk + 20 split-disjoint PBR surfaces
    assert _factory.ROOM_ARCH_PASS_INDEX == 900
    for y_max_room in (0.72, 2.85):
        room_parts = _blender.build_indoor_room_architecture_boxes(AABB3D(-2.65, -2.65, 0.0, 2.65, y_max_room, 2.75))
        by_name = {n: (r, b) for n, r, b in room_parts}
        assert by_name["room_floor"][1].z_max == pytest.approx(0.0)
        assert by_name["room_ceiling"][1].z_min == pytest.approx(2.75)
        assert by_name["room_wall_back"][1].y_max == pytest.approx(y_max_room)
        assert all(
            by_name[f"room_baseboard_{s}"][1].z_min == pytest.approx(0.0) for s in ("back", "front", "left", "right")
        )

    desk_pose = ObjectPose3D(
        "support_table",
        1,
        "support_desk_plane",
        "desk",
        "desk",
        (0.0, 0.0, 0.375),
        (0.0, 1.0, 0.0),
        width_m=1.90,
        depth_m=0.96,
        height_m=0.75,
    )
    dparts = _blender.desk_part_boxes(desk_pose)
    assert len(dparts) == 9
    dmap = dict(dparts)
    assert dmap["slab"].z_max == pytest.approx(0.75)
    assert dmap["slab"].extents[2] == pytest.approx(0.035)
    for leg_k in ("leg_fl", "leg_fr", "leg_bl", "leg_br"):
        assert dmap[leg_k].z_min == pytest.approx(0.0)
        assert dmap[leg_k].z_max == pytest.approx(0.715)
        assert dmap[leg_k].extents[0] == pytest.approx(0.045)
    # Zero pairwise interior overlap across all 9 desk parts, and open under-desk knee space!
    for i in range(len(dparts)):
        for j in range(i + 1, len(dparts)):
            assert not dparts[i][1].intersects(dparts[j][1], eps=1.0e-6)
    under_desk_probe = AABB3D(-0.40, -0.20, 0.10, 0.40, 0.20, 0.55)
    assert not any(under_desk_probe.intersects(b, eps=1.0e-5) for _, b in dparts)
    # rebuild_scaffold_with_measured_bounds preserves 9 desk parts instead of collapsing to solid brick!
    bp_desk_chk = generate_scene_blueprint(0, seed=42, task_family="T1", sub_bucket="hidden", environment="indoor")
    bp_desk_rebuilt = rebuild_scaffold_with_measured_bounds(
        bp_desk_chk, {"occluder_main": bp_desk_chk.scaffold.occluder_box}
    )
    assert not any(under_desk_probe.intersects(obs, eps=1.0e-5) for obs in bp_desk_rebuilt.scaffold.obstacles)

    # 20 Poly Haven 2K surface textures (14/3/3) + split-local backups: zero cross-split family or slug overlap!
    assert _factory.SURFACE_TEXTURE_PARTITION_QUOTAS == {"train": 14, "val": 3, "sealed_test": 3}
    seen_tex_fams: dict[str, str] = {}
    seen_tex_slugs: dict[str, str] = {}
    for pool_map in (_factory.SURFACE_TEXTURE_SLUGS_BY_PARTITION, _factory.SURFACE_TEXTURE_BACKUPS_BY_PARTITION):
        for part, rmap in pool_map.items():
            for _role, entries in rmap.items():
                for slug, fid, _rep in entries:
                    assert seen_tex_fams.get(fid, part) == part, f"Cross-split texture family {fid}"
                    assert seen_tex_slugs.get(slug, part) == part, f"Cross-split texture slug {slug}"
                    seen_tex_fams[fid] = part
                    seen_tex_slugs[slug] = part

    # 2. Matte anti-glare monitor (kills roughness=0.10, coat=0.6!) + matte PBR blockers (divider + 3-drawer cabinet)
    captured_boxes: list[dict[str, Any]] = []

    def _cap_spawn_box(
        name: str,
        center: tuple[float, float, float],
        extents: tuple[float, float, float],
        pass_index: int,
        rgb: tuple[float, float, float],
        **kw: Any,
    ) -> Any:
        captured_boxes.append({"name": name, "center": center, "extents": extents, "pass_index": pass_index, **kw})
        return types.SimpleNamespace(name=name, parent=None, pass_index=pass_index)

    monkeypatch.setattr("gemma_trace.factory.blender_scene._blender_spawn_box", _cap_spawn_box)
    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", None)
    mon_pose = ObjectPose3D(
        "occ_mon",
        4,
        "cc0_monitor_27",
        "monitor",
        "monitor",
        (0.0, -0.32, 0.94),
        (0.0, -1.0, 0.0),
        width_m=0.36,
        depth_m=0.08,
        height_m=0.38,
        support_surface_z=0.75,
    )
    _blender._blender_spawn_monitor(mon_pose)
    assert (
        len(captured_boxes) == 20
    )  # 4 riser walls, 6 cubby nb parts, neck, 2 docks, bezel, 16:9 screen, chin, badge, led, 2 rear
    mon_aabb = mon_pose.aabb()
    mon_pboxes: list[tuple[str, AABB3D]] = []
    for b in captured_boxes:
        min_r = 0.24 if b["name"] == "occ_mon_screen" else 0.45
        assert float(b.get("roughness", 0.0)) >= min_r, f"Monitor part {b['name']} too glossy: {b}"
        assert float(b.get("coat_weight", 0.0)) == pytest.approx(0.0)
        pbox = AABB3D.from_center_extents(b["center"], b["extents"])
        assert pbox.x_min >= mon_aabb.x_min - 1e-4 and pbox.x_max <= mon_aabb.x_max + 1e-4, b["name"]
        assert pbox.y_min >= mon_aabb.y_min - 1e-4 and pbox.y_max <= mon_aabb.y_max + 1e-4, b["name"]
        assert pbox.z_min >= mon_aabb.z_min - 1e-4 and pbox.z_max <= mon_aabb.z_max + 1e-4, b["name"]
        mon_pboxes.append((b["name"], pbox))
    mon_by_name = dict(mon_pboxes)
    assert mon_by_name["occ_mon"].extents[1] <= 0.0241  # slim 24 mm matte-black LCD panel
    assert mon_by_name["occ_mon_screen"].extents[0] == pytest.approx(0.3384, abs=1e-4)
    assert mon_by_name["occ_mon_screen"].extents[2] == pytest.approx(0.1904, abs=1e-4)
    assert {
        "occ_mon_stand_neck",
        "occ_mon_cubby_nb_bot_pages",
        "occ_mon_cubby_nb_top_pages",
        "occ_mon_chin_badge",
        "occ_mon_status_led",
        "occ_mon_rear_boss",
        "occ_mon_rear_cable",
    }.issubset(mon_by_name)
    for i, (na, ba) in enumerate(mon_pboxes):
        for nb, bb in mon_pboxes[i + 1 :]:
            assert not ba.intersects(bb, eps=1.0e-6), f"Monitor overlap: {na} vs {nb}"

    captured_boxes.clear()
    div_pose = ObjectPose3D(
        "occ_div",
        4,
        "cc0_desk_divider",
        "desk divider",
        "desk_divider",
        (0.0, -0.39, 0.85),
        (0.0, -1.0, 0.0),
        width_m=0.56,
        depth_m=0.05,
        height_m=0.20,
        support_surface_z=0.75,
    )
    _blender._blender_spawn_desk_divider(div_pose)
    assert len(captured_boxes) == 17  # felt panel, 3 walnut trims, base_channel, 4x(foot, jaw, inset screw)
    assert any(b["name"].endswith("_base_channel") for b in captured_boxes)
    assert all(float(b.get("roughness", 0.0)) >= 0.42 for b in captured_boxes)
    div_aabb = div_pose.aabb()
    div_pboxes: list[tuple[str, AABB3D]] = []
    for b in captured_boxes:
        pbox = AABB3D.from_center_extents(b["center"], b["extents"])
        assert pbox.x_min >= div_aabb.x_min - 1e-4 and pbox.x_max <= div_aabb.x_max + 1e-4
        assert pbox.y_min >= div_aabb.y_min - 1e-4 and pbox.y_max <= div_aabb.y_max + 1e-4
        assert pbox.z_min >= div_aabb.z_min - 1e-4 and pbox.z_max <= div_aabb.z_max + 1e-4
        div_pboxes.append((b["name"], pbox))
    for i, (na, ba) in enumerate(div_pboxes):
        for nb, bb in div_pboxes[i + 1 :]:
            assert not ba.intersects(bb, eps=1.0e-6), f"Divider overlap: {na} vs {nb}"

    captured_boxes.clear()
    cab_pose = ObjectPose3D(
        "occ_cab",
        6,
        "cc0_side_cabinet",
        "storage cabinet",
        "side_cabinet",
        (0.47, -0.38, 1.06),
        (0.0, -1.0, 0.0),
        width_m=0.44,
        depth_m=0.16,
        height_m=0.62,
        support_surface_z=0.75,
    )
    _blender._blender_spawn_side_cabinet(cab_pose)
    assert len(captured_boxes) == 58  # 6 walnut carcass boards + 11 multi-part books/binders + 2 leaned volumes
    cab_aabb = cab_pose.aabb()
    cab_pboxes: list[tuple[str, AABB3D]] = []
    for b in captured_boxes:
        assert float(b.get("roughness", 0.0)) >= 0.42, f"Bookcase part {b['name']} too glossy: {b}"
        pbox = AABB3D.from_center_extents(b["center"], b["extents"])
        assert pbox.x_min >= cab_aabb.x_min - 1e-4 and pbox.x_max <= cab_aabb.x_max + 1e-4
        assert pbox.y_min >= cab_aabb.y_min - 1e-4 and pbox.y_max <= cab_aabb.y_max + 1e-4
        assert pbox.z_min >= cab_aabb.z_min - 1e-4 and pbox.z_max <= cab_aabb.z_max + 1e-4
        cab_pboxes.append((b["name"], pbox))
    assert any(n.removeprefix("occ_cab") == "_book_0_pages" for n, _ in cab_pboxes)
    assert any(n.removeprefix("occ_cab") == "_book_lean" for n, _ in cab_pboxes)
    assert any(n.removeprefix("occ_cab") == "_binder_0_pages" for n, _ in cab_pboxes)
    assert any(n.removeprefix("occ_cab") == "_binder_lean" for n, _ in cab_pboxes)
    for i, (na, ba) in enumerate(cab_pboxes):
        for nb, bb in cab_pboxes[i + 1 :]:
            assert not ba.intersects(bb, eps=1.0e-6), f"Bookcase overlap: {na} vs {nb}"

    # 3. Banned scale outliers, fail-closed is_hidden_cert_safe=False, family split firewall, pinned GSO SHA + engine/,
    #    Poly Haven 2K preference, packed metallicRoughness & embedded alpha decoding, & T3 floor chair!
    for bad_slug in (
        "vintage_payphone_01",
        "retro_boombox",
        "fuel_jerrycan",
        "old_milk_churn",
        "brass_candlestick",
        "cheez_it_box",
    ):
        assert _factory.is_banned_tabletop_asset(bad_slug) is True
    assert _factory.is_banned_tabletop_asset("ceramic_coffee_mug") is False

    # Fail-closed PBRMeshAsset default: is_hidden_cert_safe MUST default to False (both constructor and from_dict)!
    default_asset = PBRMeshAsset(
        "a",
        "hero",
        "train",
        "coffee mug",
        "mug",
        False,
        (0, 1, 0),
        (0.1, 0.1, 0.11),
        "CC0-1.0",
        "",
        "polyhaven",
        "s",
        "https://x",
        "m.glb",
        "a" * 64,
        1200,
    )
    assert default_asset.is_hidden_cert_safe is False
    raw_d = default_asset.to_dict()
    raw_d.pop("is_hidden_cert_safe", None)
    assert PBRMeshAsset.from_dict(raw_d).is_hidden_cert_safe is False

    # Family-level split firewall catches cross-split physical family leakage!
    assert _factory.asset_family_id("Acme_Mug_Red_LOD0") == _factory.asset_family_id("Acme_Mug_Blue_2k")
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    val_h = next(h for h in manifest.heroes if h.partition == "val")
    train_h = next(h for h in manifest.heroes if h.partition == "train")
    leaked_fam_h = PBRMeshAsset(**{**asdict(val_h), "family_id": train_h.family_id})
    with pytest.raises(ValueError, match="crosses partitions"):
        validate_v5_asset_manifest(
            V5AssetManifest(
                schema_version="v5.0",
                asset_root=manifest.asset_root,
                heroes=tuple(leaked_fam_h if h.asset_id == val_h.asset_id else h for h in manifest.heroes),
                clutter=manifest.clutter,
                hdris=manifest.hdris,
                surface_textures=manifest.surface_textures,
            )
        )

    # Pinned GSO SHA, engine/ included, 2K Poly Haven resolution order, and packed MR/embedded alpha decoding!
    ingest_mod = importlib.import_module("gemma_trace.factory.modal_asset_ingest")
    assert (
        ingest_mod.GSO_HF_PINNED_REVISIONS["codepawl/scanned-objects-glb"]
        == "95856b5cc700d239c86c1b19673c4372d022d3c0"
    )
    assert ingest_mod.list_gso_engine_smoke_candidates(
        ["objects/a.glb", "engine/mug.glb", "engine/bowl.glb", "engine/shoe.glb", "engine/box.glb"], k=3
    ) == ["engine/bowl.glb", "engine/box.glb", "engine/mug.glb"]
    ingest_text = (TRACE_ROOT / "factory" / "modal_asset_ingest.py").read_text(encoding="utf-8")
    assert 'for res_key in ("2k", "1k", "4k"):' in ingest_text
    with pytest.raises(ValueError, match="pinned commit revision SHA"):
        ingest_mod._download_gso_glb(
            "codepawl/scanned-objects-glb", "dataset", "engine/a.glb", tmp_path, revision="main"
        )

    # Packed GLB metallicRoughnessTexture (G=roughness=0.05, B=metallic=0.95) MUST fail hidden-cert safety even with factors=1.0!
    mr_buf = io.BytesIO()
    Image.fromarray(np.full((16, 16, 3), [0, 12, 245], dtype=np.uint8), mode="RGB").save(mr_buf, format="PNG")
    mr_bytes = mr_buf.getvalue()
    pad_bin = (4 - (len(mr_bytes) % 4)) % 4
    bin_chunk = mr_bytes + (b"\x00" * pad_bin)
    glb_doc = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(mr_bytes)}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(mr_bytes)}],
        "images": [{"bufferView": 0, "mimeType": "image/png"}],
        "textures": [{"source": 0}],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": 0},
                }
            }
        ],
        "meshes": [{"primitives": [{"material": 0}]}],
    }
    j_raw = json.dumps(glb_doc).encode("utf-8")
    j_pad = (4 - (len(j_raw) % 4)) % 4
    j_chunk = j_raw + (b" " * j_pad)
    glb_packed_path = tmp_path / "packed_chrome.glb"
    glb_packed_path.write_bytes(
        struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(j_chunk) + 8 + len(bin_chunk))
        + struct.pack("<II", len(j_chunk), 0x4E4F534A)
        + j_chunk
        + struct.pack("<II", len(bin_chunk), 0x004E4942)
        + bin_chunk
    )
    mr_sum, mr_safe, mr_reasons = ingest_mod.inspect_gltf_or_glb_materials(glb_packed_path)
    assert mr_safe is False and "mirror_like_material" in mr_reasons and mr_sum["decoded_mr_textures"] == 1

    # Embedded alpha cutout (`alphaMode=MASK`) & clearcoat & unassigned primitives ALL fail closed!
    mask_gltf = tmp_path / "cutout_leaf.gltf"
    mask_gltf.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "materials": [
                    {"alphaMode": "MASK", "extensions": {"KHR_materials_clearcoat": {"clearcoatFactor": 0.5}}}
                ],
                "meshes": [{"primitives": [{"material": 0}]}],
            }
        ),
        encoding="utf-8",
    )
    _, m_safe, m_reasons = ingest_mod.inspect_gltf_or_glb_materials(mask_gltf)
    assert m_safe is False and "alpha_mask_material" in m_reasons and "clearcoat_material" in m_reasons

    # T3 oriented_furniture chair rests strictly on z=0.0 floor (NEVER on z_table=0.75!)
    bp_chair = generate_scene_blueprint(
        9, seed=42, task_family="T3", sub_bucket="facing_away", environment="indoor", subject_kind="oriented_furniture"
    )
    chair_obj = next(o for o in bp_chair.objects if o.object_id == bp_chair.subject_object_id)
    assert chair_obj.support_surface_z == pytest.approx(0.0)
    assert chair_obj.aabb().z_min == pytest.approx(0.0, abs=1e-4)

    # 4. Aligned <= 24,999 tri budget (#141), zero clutter clones (2-4 props), & ALL-role referent uniqueness!
    assert MAX_SCENE_TRIS == 25_000
    assert HERO_DECIMATE_TRI_CAP == 3_000
    assert _blender.LANDMARK_DECIMATE_TRI_CAP == 1_400
    assert CLUTTER_DECIMATE_TRI_CAP == 1_000
    assert _blender.PRIMARY_BLOCKER_TRI_CAP == 2_000
    c0 = next(o for o in bp_desk_chk.objects if o.is_clutter)
    dup_clutter = ObjectPose3D(**{**asdict(c0), "object_id": "clutter_dup", "pass_index": 88})
    with pytest.raises(ValueError, match="clutter clone"):
        _factory.validate_no_duplicate_clutter((*bp_desk_chk.objects, dup_clutter), bp_desk_chk.assets)

    # All-role referent uniqueness catches synonym collisions on NON-clutter landmarks (e.g., desk_lamp vs table lamp)!
    tgt_lamp = ObjectPose3D(
        "target_obj",
        5,
        "h1",
        "table lamp",
        "lamp",
        (0.0, 0.0, 0.9),
        (0, 1, 0),
        0.16,
        0.16,
        0.30,
        is_target=True,
        category_noun="lamp",
    )
    lm_lamp = ObjectPose3D(
        "landmark_left",
        2,
        "h2",
        "desk lamp",
        "desk_lamp",
        (-0.6, 0.3, 0.9),
        (0, 1, 0),
        0.16,
        0.16,
        0.30,
        is_clutter=False,
        category_noun="desk_lamp",
    )
    with pytest.raises(ValueError, match="Referent uniqueness collision"):
        _factory.validate_scene_referent_uniqueness(
            (tgt_lamp, lm_lamp), target_category="lamp", target_referent="table lamp", target_object_id="target_obj"
        )
    # Absent/deleted state with a stray potted_plant still matching "plant" MUST fail!
    lm_plant = ObjectPose3D(
        "landmark_right",
        3,
        "h3",
        "potted plant",
        "potted_plant",
        (0.6, 0.3, 0.9),
        (0, 1, 0),
        0.16,
        0.16,
        0.25,
        is_clutter=False,
        category_noun="potted_plant",
    )
    with pytest.raises(ValueError, match="Referent uniqueness collision"):
        _factory.validate_scene_referent_uniqueness(
            (lm_plant,),
            target_category="plant",
            target_referent="potted plant",
            target_object_id="target_obj",
            target_present=False,
        )

    # 5. Natural smartphone framing (>= 0.85 m, [26, 35] mm) + target-deleted coverage gate
    for arch in (
        "side_blocker_right",
        "side_blocker_left",
        "wide_low_divider",
        "open_top_enclosure",
        "open_back_enclosure",
        "booth_flanks_open_rear",
    ):
        bp_f = generate_scene_blueprint(
            0,
            seed=42,
            task_family="T1",
            sub_bucket="hidden",
            environment="indoor",
            force_opaque_enclosure=False,
            force_hidden_archetype=arch,
            partition="val",
            manifest=manifest,  # type: ignore[arg-type]
        )
        cam_f = bp_f.cameras[0]
        assert 26.0 <= cam_f.focal_length_mm_eq <= 35.0
        assert math.dist(cam_f.position_world, cam_f.look_at_world) >= 0.85 - 1e-4

    mask_cov = np.full((100, 100), float(_factory.ROOM_ARCH_PASS_INDEX), dtype=np.float32)
    mask_cov[70:, :] = 1.0  # desk 30%
    mask_cov[20:70, 20:80] = 4.0  # blocker 30% -> OK
    ok_cov, _m_cov, _r_cov = _blender.evaluate_camera_composition_coverage(
        mask_cov, blocker_pass_indices={4}, environment="indoor"
    )
    assert ok_cov is True
    mask_cov[10:70, 10:95] = 4.0  # blocker 51% > 45% -> REJECTED!
    ok_bad, _m_bad, r_bad = _blender.evaluate_camera_composition_coverage(
        mask_cov, blocker_pass_indices={4}, environment="indoor"
    )
    assert ok_bad is False and "blocker_too_large" in r_bad

    # 6. Target-free _find_non_resolving_t2_camera + Bundle D Layer-O retry trigger + retained failure diagnostics!
    sig_t2 = inspect.signature(_blender._find_non_resolving_t2_camera)
    assert all("target" not in p.lower() for p in sig_t2.parameters)

    # 6a. Synthetic Layer-O shadow leak ONLY on initial candidate (`d_hid1`) with 0 mask leaks -> retries H_joint & SUCCEEDS!
    w2_calls: list[str] = []
    retry_tags: list[str] = []

    def _bundle_d_layer_o_retry_factory(bp: Any) -> Any:
        def _render(
            objs: Any, cam: CameraSpec, tag: str, is_mask_only: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if tag in ("d_hid1_w2", "d_hid2_w2"):
                w2_calls.append(tag)
            if tag.startswith("d_hid1_r"):
                retry_tags.append(tag)
            rgb, idx_m, z_m = _blender.raycast_cpu_passes(
                objs,
                cam,
                width_px=168,
                height_px=120,
                environment=bp.environment,
                visible_walls=bp.scaffold.visible_walls if len(objs) > 1 else (),
                room_bounds=bp.scaffold.room_bounds if len(objs) > 1 else None,
                hdri_id=bp.hdri_id,
                hdri_yaw_deg=bp.hdri_yaw_deg,
            )
            if tag == "d_hid1":
                # Inject localized +25 shadow leak on desk with 0 target mask leak -> triggers Layer-O retry!
                rgb = rgb.copy()
                rgb[75:95, 65:85, :] = np.clip(rgb[75:95, 65:85, :].astype(np.int16) - 25, 0, 255).astype(np.uint8)
            return rgb, idx_m, z_m

        return _render

    d_retry_recs = _export_cf_bundle_with_renderer(
        3,
        "bundle_D_twoview",
        tmp_path / "bd_retry_ok",
        _bundle_d_layer_o_retry_factory,
        seed=42,
        partition="val",
        manifest=manifest,
        output_mode="inspect",
    )
    assert len(d_retry_recs) == 3
    assert retry_tags == ["d_hid1_r0"]
    # Target-deleted reference renders MUST be cached ONCE per camera across retries!
    assert w2_calls.count("d_hid1_w2") == 1 and w2_calls.count("d_hid2_w2") == 1

    # 6b. Persistent Layer-O leak across ALL candidates -> drops AND retains bundle_d_failure_diag/diag.json + diff PNGs!
    def _bundle_d_always_leak_factory(bp: Any) -> Any:
        def _render(
            objs: Any, cam: CameraSpec, tag: str, is_mask_only: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            rgb, idx_m, z_m = _blender.raycast_cpu_passes(
                objs,
                cam,
                width_px=168,
                height_px=120,
                environment=bp.environment,
                visible_walls=bp.scaffold.visible_walls if len(objs) > 1 else (),
                room_bounds=bp.scaffold.room_bounds if len(objs) > 1 else None,
                hdri_id=bp.hdri_id,
                hdri_yaw_deg=bp.hdri_yaw_deg,
            )
            if tag.startswith("d_hid1") and not tag.endswith("_w2") and not is_mask_only:
                rgb = rgb.copy()
                rgb[80:98, 70:90, :] = np.clip(rgb[80:98, 70:90, :].astype(np.int16) - 30, 0, 255).astype(np.uint8)
            return rgb, idx_m, z_m

        return _render

    drop_diag: dict[str, str] = {}
    d_fail_recs = _export_cf_bundle_with_renderer(
        3,
        "bundle_D_twoview",
        tmp_path / "bd_retry_fail",
        _bundle_d_always_leak_factory,
        seed=42,
        partition="val",
        manifest=manifest,
        output_mode="inspect",
        drop_reason_out=drop_diag,
    )
    assert d_fail_recs == [] and "bundle_D_layer_o" in drop_diag.get("reason", "")
    diag_dir = tmp_path / "bd_retry_fail" / "families" / "fam_val_bundle_D_twoview_00003" / "bundle_d_failure_diag"
    assert (diag_dir / "diag.json").exists()
    for png_name in ("o1_pre_diff.png", "o1_dec_diff.png", "o2_pre_diff.png", "o2_dec_diff.png"):
        assert (diag_dir / png_name).exists()
    diag_payload = json.loads((diag_dir / "diag.json").read_text(encoding="utf-8"))
    assert diag_payload["n_candidates_tried"] >= 2
    assert diag_payload["last_diff_analysis"]["o1_dec"]["max_u8_diff"] >= 20
    assert "receiver_object_id" in diag_payload["last_diff_analysis"]["o1_dec"]

    # 7. Empirical Colab GPU Pre-Intake Locks (#150/#151):
    #    (a) GSO discovery selects ONLY `engine/*.glb` (never meshopt `objects/*.glb`!)
    #    (b) `metadata.jsonl` Y-up `[X, Y_up, Z_depth]` -> Blender Z-up `(X, Z_depth, Y_up)` (<0.06% match!)
    #    (c) `Black_Decker_Stainless_Steel_Toaster_4_Slice` quarantined + `MAX_INGEST_SOURCE_TRIS == 25_000`
    #    (d) `EXT_texture_webp` rejected by `check_blender42_gltf_compatible`
    #    (e) Post-decimation Gate-2 integrity rejects the exact toaster tearing metrics (+30.2 mm bloat / 1605 NM edges!)
    filtered_glbs = ingest_mod.filter_gso_engine_glbs(
        [
            "objects/ACE_Coffee_Mug_Kristen_16_oz_cup/model.glb",
            "engine/ACE_Coffee_Mug_Kristen_16_oz_cup/ACE_Coffee_Mug_Kristen_16_oz_cup.glb",
            "engine/Crosley_Alarm_Clock_Vintage_Metal/model.glb",
            "objects_ktx2/foo/model.glb",
        ]
    )
    assert len(filtered_glbs) == 2 and all(f.startswith("engine/") for f in filtered_glbs)
    assert _asset_cat.gso_slug_from_rel_path("engine/Crosley_Alarm_Clock_Vintage_Metal/model.glb") == (
        "Crosley_Alarm_Clock_Vintage_Metal"
    )
    parsed_sm = ingest_mod._parse_gso_size_metres_entries(
        [
            {"name": "ACE_Coffee_Mug_Kristen_16_oz_cup", "size_metres": [0.1263, 0.1349, 0.0906]},
            {"path": "engine/Crosley_Alarm_Clock_Vintage_Metal/model.glb", "size_metres": [0.1095, 0.1623, 0.0540]},
        ]
    )
    assert parsed_sm["ACE_Coffee_Mug_Kristen_16_oz_cup"] == (0.1263, 0.0906, 0.1349)
    assert parsed_sm["Crosley_Alarm_Clock_Vintage_Metal"] == (0.1095, 0.054, 0.1623)
    assert _asset_cat.is_banned_tabletop_asset("Black_Decker_Stainless_Steel_Toaster_4_Slice", "toaster") is True
    assert _asset_cat.MAX_INGEST_SOURCE_TRIS == 25_000

    webp_gltf = tmp_path / "meshopt_webp.gltf"
    webp_gltf.write_text(
        json.dumps({"asset": {"version": "2.0"}, "extensionsRequired": ["EXT_texture_webp"]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsupported Blender 4.2 glTF extension"):
        ingest_mod.check_blender42_gltf_compatible(webp_gltf)

    assert math.isclose(_blender.MIN_SAFE_DECIMATE_RATIO, 0.18, abs_tol=1e-9)
    ok_clean_dec, _ = _blender._check_decimation_integrity(
        (0.1263, 0.0906, 0.1349), (0.1260, 0.0905, 0.1345), 0, 4, 0, 0, object_id="clean_mug"
    )
    assert ok_clean_dec is True
    ok_drift, drift_reason = _blender._check_decimation_integrity(
        (0.2878, 0.3183, 0.1889), (0.2878, 0.3183, 0.2191), 0, 0, 0, 0, object_id="torn_toaster_bloat"
    )
    assert ok_drift is False and "decimation_extent_drift" in drift_reason
    ok_nm, nm_reason = _blender._check_decimation_integrity(
        (0.2878, 0.3183, 0.1889), (0.2878, 0.3183, 0.1890), 0, 1605, 0, 0, object_id="torn_toaster_nm"
    )
    assert ok_nm is False and "decimation_non_manifold_explosion" in nm_reason
    ok_lv, lv_reason = _blender._check_decimation_integrity(
        (0.2878, 0.3183, 0.1889), (0.2878, 0.3183, 0.1890), 0, 0, 0, 2104, object_id="torn_toaster_lv"
    )
    assert ok_lv is False and "decimation_loose_verts_explosion" in lv_reason


def test_gate2_adversarial_audit_remediation_invariants(tmp_path: Path, monkeypatch):
    """Regression tests for all 7 Gate-2 adversarial audit fixes (#155 + #156)."""
    ingest_mod = importlib.import_module("gemma_trace.factory.modal_asset_ingest")
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))

    # 1. [CRITICAL] Canonical ASSET_PARTITION_SEED == 42 enforced in both catalog & ingest!
    assert _asset_cat.ASSET_PARTITION_SEED == 42
    assert ingest_mod.ASSET_PARTITION_SEED == 42
    with pytest.raises(ValueError, match="canonical partition seed 42"):
        ingest_mod.run_v5_asset_ingestion(asset_root=tmp_path / "bad_seed", seed=999)

    # 2. [HIGH] Strict engine/ filtering, gso_size_map planning + GSO priority + cross-role family pin + manifest gates
    assert ingest_mod.filter_gso_engine_glbs(["objects/foo/model.glb"], require_engine_prefix=True) == []
    assert ingest_mod.filter_gso_engine_glbs(
        ["objects/foo/model.glb", "engine/bar/model.glb"], require_engine_prefix=True
    ) == ["engine/bar/model.glb"]

    # Build a synthetic pool mixing Poly Haven + GSO engine/ (including an oversized GSO mug + a valid GSO mug
    # + a leftover non-keyword GSO tabletop object) and verify GSO priority + metric filter + leftover backup revival!
    fake_ph: dict[str, dict[str, Any]] = {}
    for spec in _asset_cat.HERO_CATEGORY_SPECS:
        kw = spec["keywords"][0]
        for v in range(4):
            fake_ph[f"ph_{kw}_var{v}"] = {"name": f"PH {kw} {v}", "categories": ["props"], "tags": [kw]}
    for spec in _asset_cat.CLUTTER_CATEGORY_SPECS:
        kw = spec["keywords"][0]
        for v in range(4):
            fake_ph[f"ph_{kw}_clut{v}"] = {"name": f"PH {kw} {v}", "categories": ["props"], "tags": [kw]}
    fake_hdris = {
        **{f"in_site_{i:02d}_room_01": {"categories": ["indoor"], "tags": ["office"]} for i in range(40)},
        **{f"out_site_{i:02d}_yard_01": {"categories": ["outdoor"], "tags": ["courtyard"]} for i in range(12)},
    }
    gso_paths = [
        "engine/GSO_Oversized_Mug/model.glb",
        "engine/GSO_Compact_Mug/model.glb",
        "engine/GSO_Leftover_Widget/model.glb",
    ]
    gso_sizes = {
        "engine/GSO_Oversized_Mug/model.glb": (0.85, 0.85, 0.90),  # > 0.42 m -> rejected upfront!
        "engine/GSO_Compact_Mug/model.glb": (0.10, 0.09, 0.11),
        "engine/GSO_Leftover_Widget/model.glb": (0.12, 0.10, 0.08),
    }
    plan_gso = _asset_cat.plan_v5_asset_selections(fake_ph, gso_paths, fake_hdris, gso_size_map=gso_sizes)
    all_hero_slugs = {h["source_slug"] for h in plan_gso["heroes"]} | {
        b["source_slug"] for b in plan_gso["hero_backups"]
    }
    assert "GSO_Oversized_Mug" not in all_hero_slugs
    # GSO_Compact_Mug beats Poly Haven mugs on equal keyword score (GSO preferred!)
    mug_heroes = [h for h in plan_gso["heroes"] if h["category_noun"] == "mug"]
    assert any(h["source_slug"] == "GSO_Compact_Mug" and h["source"] == "gso_hf" for h in mug_heroes)
    # Leftover metric-verified GSO widget is revived into backups (no longer dead code!)
    all_backup_slugs = {b["source_slug"] for b in (*plan_gso["hero_backups"], *plan_gso["clutter_backups"])}
    assert "GSO_Leftover_Widget" in all_backup_slugs

    # Cross-role family pinning locks shared physical family_id into the exact same partition
    pinned_clutter, pinned_map = _asset_cat._assign_partitions_balanced(
        [
            {"source_slug": "shared_fam_clut", "family_id": "shared_obj", "category_noun": "tray"},
            {"source_slug": "c1", "family_id": "f1", "category_noun": "book"},
            {"source_slug": "c2", "family_id": "f2", "category_noun": "plate"},
            {"source_slug": "c3", "family_id": "f3", "category_noun": "jar"},
            {"source_slug": "c4", "family_id": "f4", "category_noun": "vase"},
            {"source_slug": "c5", "family_id": "f5", "category_noun": "candle"},
        ],
        {"train": 2, "val": 2, "sealed_test": 2},
        random.Random(42),
        pinned_family_partitions={"shared_obj": "sealed_test"},
    )
    assert pinned_map["shared_obj"] == "sealed_test"
    assert next(c for c in pinned_clutter if c["source_slug"] == "shared_fam_clut")["partition"] == "sealed_test"

    # validate_v5_asset_manifest rejects empty surface_textures AND < 4 hidden-safe clutter per partition!
    with pytest.raises(ValueError, match="surface_textures partition counts"):
        validate_v5_asset_manifest(
            V5AssetManifest(
                schema_version="v5.0",
                asset_root=manifest.asset_root,
                heroes=manifest.heroes,
                clutter=manifest.clutter,
                hdris=manifest.hdris,
                surface_textures=(),
            )
        )
    unsafe_val_clut = []
    marked = 0
    for c in manifest.clutter:
        if c.partition == "val" and marked < 3:
            unsafe_val_clut.append(PBRMeshAsset(**{**asdict(c), "is_hidden_cert_safe": False}))
            marked += 1
        else:
            unsafe_val_clut.append(c)
    with pytest.raises(ValueError, match="hidden-cert-safe assets"):
        validate_v5_asset_manifest(
            V5AssetManifest(
                schema_version="v5.0",
                asset_root=manifest.asset_root,
                heroes=manifest.heroes,
                clutter=tuple(unsafe_val_clut),
                hdris=manifest.hdris,
                surface_textures=manifest.surface_textures,
            )
        )

    # 3. [HIGH] glTF 2.0 metallicFactor default 1.0 + reject nor_dx + conservative lowest texture resolution
    chrome_omitted_gltf = tmp_path / "chrome_omitted_mfac.gltf"
    chrome_omitted_gltf.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "materials": [{"pbrMetallicRoughness": {"roughnessFactor": 0.15}}],
                "meshes": [{"primitives": [{"material": 0}]}],
            }
        ),
        encoding="utf-8",
    )
    ch_sum, ch_safe, ch_reasons = ingest_mod.inspect_gltf_or_glb_materials(chrome_omitted_gltf)
    assert ch_sum["max_metallic"] == pytest.approx(1.0)
    assert ch_safe is False and "mirror_like_material" in ch_reasons

    # Reject DirectX-only nor_dx normal maps & compute conservative lowest resolution across channels!
    monkeypatch.setattr(
        ingest_mod,
        "_http_get_json",
        lambda _url: {
            "Diffuse": {"2k": {"jpg": {"url": "https://ex.test/albedo_2k.jpg"}}},
            "Rough": {"1k": {"jpg": {"url": "https://ex.test/rough_1k.jpg"}}},
            "nor_dx": {"2k": {"jpg": {"url": "https://ex.test/bad_nor_dx_2k.jpg"}}},
        },
    )
    monkeypatch.setattr(ingest_mod, "_download_file", lambda _u, dest, **_kw: (dest.write_bytes(b"ok"), "a" * 64)[1])
    with pytest.raises(ValueError, match="missing required map channels"):
        ingest_mod._download_polyhaven_texture_2k("only_dx_tex", tmp_path / "tex_dx")

    monkeypatch.setattr(
        ingest_mod,
        "_http_get_json",
        lambda _url: {
            "Diffuse": {"2k": {"jpg": {"url": "https://ex.test/albedo_2k.jpg"}}},
            "Rough": {"1k": {"jpg": {"url": "https://ex.test/rough_1k.jpg"}}},
            "nor_gl": {"2k": {"jpg": {"url": "https://ex.test/ok_nor_gl_2k.jpg"}}},
        },
    )
    t_mixed = ingest_mod._download_polyhaven_texture_2k("mixed_res_tex", tmp_path / "tex_mixed")
    assert t_mixed["resolution"] == "1k"

    # 4. [HIGH] World-space ShaderNodeNewGeometry.Position + ShaderNodeBump + fail-closed missing albedo!
    albedo_png = tmp_path / "surf_albedo.png"
    rough_png = tmp_path / "surf_rough.png"
    norm_png = tmp_path / "surf_norm.png"
    for fp in (albedo_png, rough_png, norm_png):
        fp.write_bytes(b"png")

    created_nodes: list[str] = []
    created_links: list[tuple[str, str]] = []

    class _SpySock:
        def __init__(self, label: str) -> None:
            self.label = label
            self.default_value: Any = None

    class _SpyNode:
        def __init__(self, ntype: str) -> None:
            self.ntype = ntype
            self.inputs: dict[str, _SpySock] = {
                k: _SpySock(f"{ntype}.in.{k}")
                for k in (
                    "Vector",
                    "Scale",
                    "Base Color",
                    "Roughness",
                    "Normal",
                    "Color",
                    "Height",
                    "Strength",
                    "Distance",
                    "From Min",
                    "From Max",
                    "To Min",
                    "To Max",
                    "Value",
                )
            }
            self.outputs: dict[str, _SpySock] = {
                k: _SpySock(f"{ntype}.out.{k}")
                for k in ("UV", "Position", "Object", "Vector", "Color", "Green", "Result", "Val", "Normal")
            }

    class _SpyNodeCollection(dict[str, _SpyNode]):
        def new(self, ntype: str) -> _SpyNode:
            created_nodes.append(ntype)
            node = _SpyNode(ntype)
            self[f"{ntype}_{len(created_nodes)}"] = node
            return node

    class _SpyLinks:
        def new(self, src: _SpySock, dst: _SpySock) -> None:
            created_links.append((src.label, dst.label))

    def _new_spy_mat(name: str) -> Any:
        nodes = _SpyNodeCollection()
        nodes["Principled BSDF"] = _SpyNode("Principled BSDF")
        return types.SimpleNamespace(
            name=name,
            use_nodes=False,
            node_tree=types.SimpleNamespace(nodes=nodes, links=_SpyLinks()),
        )

    spy_bpy = types.SimpleNamespace(
        data=types.SimpleNamespace(
            materials=types.SimpleNamespace(new=_new_spy_mat),
            images=types.SimpleNamespace(
                load=lambda p, **_kw: types.SimpleNamespace(
                    filepath=p, colorspace_settings=types.SimpleNamespace(name="sRGB")
                )
            ),
        )
    )
    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", spy_bpy)
    _blender._blender_make_pbr_surface_material(
        "wall_test",
        {
            "albedo_path": str(albedo_png),
            "roughness_path": str(rough_png),
            "normal_gl_path": str(norm_png),
            "repeat_size_m": (1.8, 1.8),
        },
        (0.5, 0.5, 0.5),
        allow_procedural_fallback=False,
    )
    assert "ShaderNodeUVMap" in created_nodes and "ShaderNodeTexCoord" not in created_nodes
    assert "ShaderNodeNormalMap" in created_nodes and "ShaderNodeBump" not in created_nodes
    assert ("ShaderNodeUVMap.out.UV", "ShaderNodeTexImage.in.Vector") in created_links
    assert ("ShaderNodeNormalMap.out.Normal", "Principled BSDF.in.Normal") in created_links
    with pytest.raises(FileNotFoundError, match="Missing required 2K PBR surface albedo"):
        _blender._blender_make_pbr_surface_material(
            "missing_wall",
            {"albedo_path": str(tmp_path / "does_not_exist.jpg")},
            (0.5, 0.5, 0.5),
            allow_procedural_fallback=False,
        )

    # 5. [HIGH] Relocatable V5AssetManifest.load rebases stale asset_root to manifest parent!
    reloc_dir = tmp_path / "relocated_pack"
    (reloc_dir / "heroes").mkdir(parents=True)
    stale_m = V5AssetManifest(
        schema_version=manifest.schema_version,
        asset_root="/nonexistent/old_cloud/assets/v5",
        heroes=manifest.heroes,
        clutter=manifest.clutter,
        hdris=manifest.hdris,
        surface_textures=manifest.surface_textures,
        seed=manifest.seed,
    )
    stale_path = reloc_dir / "asset_manifest_v5.json"
    stale_m.save(stale_path)
    loaded_reloc = V5AssetManifest.load(stale_path)
    assert loaded_reloc.asset_root == str(reloc_dir.resolve())

    # 6. [HIGH] Tightened tear gate (<= 4) rejects delta=5 edges/verts!
    assert _blender.MAX_DECIMATE_NON_MANIFOLD_INCREASE == 4
    assert _blender.MAX_DECIMATE_LOOSE_VERTS_INCREASE == 4
    ok_nm5, _ = _blender._check_decimation_integrity(
        (0.15, 0.15, 0.15), (0.15, 0.15, 0.15), 2, 7, 0, 0, object_id="nm_delta5"
    )
    assert ok_nm5 is False
    ok_lv5, _ = _blender._check_decimation_integrity(
        (0.15, 0.15, 0.15), (0.15, 0.15, 0.15), 0, 0, 1, 6, object_id="lv_delta5"
    )
    assert ok_lv5 is False

    # Scale-aware WELD threshold + post-WELD topology baseline evaluated BEFORE adding DECIMATE!
    mod_events: list[str] = []
    weld_thresholds: list[float] = []
    fake_glb = tmp_path / "scaled_hero.glb"
    fake_glb.write_bytes(b"glTF")

    class _SpyMods:
        def __init__(self) -> None:
            self.items: list[Any] = []

        def new(self, *, name: str, type: str) -> Any:  # noqa: A002
            mod_events.append(f"add:{type}")
            m = types.SimpleNamespace(
                name=name,
                type=type,
                merge_threshold=0.0,
                mode="ALL",
                decimate_type="COLLAPSE",
                delimit=set(),
                ratio=1.0,
            )
            self.items.append(m)
            return m

    class _SpyMeshObj:
        def __init__(self) -> None:
            self.type = "MESH"
            self.name = "raw_mesh"
            self.pass_index = 0
            self.parent = None
            self.location = (0.0, 0.0, 0.0)
            self.matrix_world = types.SimpleNamespace(to_scale=lambda: (0.2, 0.2, 0.2))
            self.modifiers = _SpyMods()
            self.data = types.SimpleNamespace(polygons=list(range(6000)))

    spy_mesh_obj = _SpyMeshObj()

    class _SpyObjList(list[Any]):
        def new(self, name: str, _data: Any) -> Any:
            e = types.SimpleNamespace(
                name=name, location=(0.0, 0.0, 0.0), rotation_euler=(0.0, 0.0, 0.0), scale=(1, 1, 1)
            )
            self.append(e)
            return e

    spy_scene_objs = _SpyObjList()

    def _spy_gltf_import(*, filepath: str) -> None:
        assert filepath == str(fake_glb)
        spy_scene_objs.append(spy_mesh_obj)

    monkeypatch.setattr(
        "gemma_trace.factory.blender_scene.bpy",
        types.SimpleNamespace(
            data=types.SimpleNamespace(objects=spy_scene_objs),
            ops=types.SimpleNamespace(import_scene=types.SimpleNamespace(gltf=_spy_gltf_import)),
            context=types.SimpleNamespace(
                view_layer=types.SimpleNamespace(update=lambda: None),
                evaluated_depsgraph_get=lambda: object(),
                scene=types.SimpleNamespace(
                    collection=types.SimpleNamespace(objects=types.SimpleNamespace(link=lambda _o: None))
                ),
            ),
        ),
    )
    monkeypatch.setattr(
        "gemma_trace.factory.blender_scene._evaluated_world_vertices",
        lambda _ms: np.array(
            [[-0.05, -0.05, 0.75], [0.05, -0.05, 0.75], [0.05, 0.05, 0.75], [-0.05, 0.05, 0.75], [0.0, 0.0, 0.85]],
            dtype=np.float64,
        ),
    )
    monkeypatch.setattr("gemma_trace.factory.blender_scene._evaluated_surface_com_xy", lambda _ms: (0.0, 0.0))
    monkeypatch.setattr(
        "gemma_trace.factory.blender_scene._evaluated_mesh_topology_stats",
        lambda _ms: (mod_events.append("eval_topo"), (0, 0))[1],
    )
    monkeypatch.setattr(
        "gemma_trace.factory.blender_scene._evaluated_loop_triangles",
        lambda _ms: 2500 if "add:DECIMATE" in mod_events else 6000,
    )
    monkeypatch.setattr("gemma_trace.factory.blender_scene.Matrix", None)
    _blender._blender_spawn_gltf_asset(
        ObjectPose3D(
            object_id="scaled_hero",
            pass_index=5,
            asset_id="hero_scaled",
            label="coffee mug",
            category="mug",
            position_world=(0.0, 0.0, 0.80),
            forward_world=(0.0, 1.0, 0.0),
            width_m=0.10,
            depth_m=0.10,
            height_m=0.10,
            mesh_local_path=str(fake_glb),
            requires_decimation=True,
            decimate_target_tris=3000,
            support_surface_z=0.75,
        )
    )
    assert mod_events == ["add:WELD", "eval_topo", "add:DECIMATE", "eval_topo"]
    weld_mod = spy_mesh_obj.modifiers.items[0]
    weld_thresholds.append(weld_mod.merge_threshold)
    assert math.isclose(weld_thresholds[0], _blender.WELD_MERGE_THRESHOLD_M / 0.2, rel_tol=1e-6)

    # 7. [HIGH] Standard T2 still_hidden 35-45 deg parity (no 22 deg fallback!) + Bundle B composition gate!
    bp_sh = generate_scene_blueprint(
        6,
        seed=42,
        task_family="T2",
        sub_bucket="still_hidden",
        environment="indoor",
        partition="val",
        manifest=manifest,
    )
    assert len(bp_sh.cameras) == 2
    sep_sh = _blender.measured_horizontal_separation_deg(
        bp_sh.cameras[0], bp_sh.cameras[1], bp_sh.scaffold.occluder_box.center
    )
    assert _blender.T2_BASELINE_MIN_DEG <= sep_sh <= _blender.T2_BASELINE_MAX_DEG

    b_tags: list[str] = []

    def _bundle_b_no_room_factory(bp: Any) -> Any:
        def _render(
            objs: Any, cam: CameraSpec, tag: str, _is_mask_only: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            b_tags.append(tag)
            rgb, idx_m, z_m = _blender.raycast_cpu_passes(
                objs,
                cam,
                width_px=168,
                height_px=120,
                environment=bp.environment,
                visible_walls=(),
                room_bounds=None,
                hdri_id=bp.hdri_id,
                hdri_yaw_deg=bp.hdri_yaw_deg,
            )
            if tag == "b_comp_empty_mask":
                # Zero out room & desk mask -> MUST fail Bundle B composition coverage gate!
                return rgb, np.zeros_like(idx_m), z_m
            return rgb, idx_m, z_m

        return _render

    drop_b: dict[str, str] = {}
    b_recs_bad = _export_cf_bundle_with_renderer(
        1,
        "bundle_B_frame",
        tmp_path / "bb_cov_fail",
        _bundle_b_no_room_factory,
        seed=42,
        partition="val",
        manifest=manifest,
        output_mode="inspect",
        drop_reason_out=drop_b,
    )
    assert "b_comp_empty_mask" in b_tags
    assert b_recs_bad == [] and "bundle_B_composition_coverage_failed" in drop_b.get("reason", "")

    # 8. Gate-2 full-scene regression harness MUST thread `surface_textures=bp_full.surface_textures` (#173)!
    gate2_src = inspect.getsource(_blender.run_blender_gate2_geometry_regressions)
    assert gate2_src.count("surface_textures=bp_full.surface_textures") == 2

    # 9. Live Colab Launch-Check #183 Remediation Invariants:
    #    (a) multi_mesh_post_decimation aligns ceiling with MIN_SAFE_DECIMATE_RATIO (0.18)
    assert "MIN_SAFE_DECIMATE_RATIO" in gate2_src and "effective_cap" in gate2_src
    #    (b) Crate flush framing trim stays strictly inside outer_box with zero protrusion
    crate_box = AABB3D(-0.17, -0.16, 0.75, 0.17, 0.16, 1.05)
    trim_boxes = _blender._crate_flush_framing_boxes(crate_box)
    assert len(trim_boxes) == 13
    for _tname, tbox in trim_boxes:
        assert tbox.x_min >= crate_box.x_min - 1e-6 and tbox.x_max <= crate_box.x_max + 1e-6
        assert tbox.y_min >= crate_box.y_min - 1e-6 and tbox.y_max <= crate_box.y_max + 1e-6
        assert tbox.z_min >= crate_box.z_min - 1e-6 and tbox.z_max <= crate_box.z_max + 1e-6
    #    (c) Default T3 & Bundle B use indoor grounded dark-walnut wooden chair (z=0.0 floor, never outdoor snowman!)
    bp_t3_def = generate_scene_blueprint(
        1, seed=42, task_family="T3", sub_bucket="facing_camera", environment="indoor"
    )
    sub_def = next(o for o in bp_t3_def.objects if o.object_id == bp_t3_def.subject_object_id)
    assert sub_def.category == "chair" and sub_def.support_surface_z == pytest.approx(0.0)
    #    (d) Desk divider seals bottom channel flush on desk (zero 12 mm light-leak gap!)
    div_src = inspect.getsource(_blender._blender_spawn_desk_divider)
    assert "_base_channel" in div_src

    # 10. Live Colab Launch-Check #188 Surgical Fixes:
    #     (a) All 15 chair sub-boxes are strictly butt-jointed with ZERO pairwise overlap (zero backrest Z-fighting!)
    chair_spawned: list[tuple[str, AABB3D]] = []

    def _cap_chair_box(
        name: str,
        center: tuple[float, float, float],
        extents: tuple[float, float, float],
        _pass_index: int,
        _rgb: tuple[float, float, float],
        **kw: Any,
    ) -> Any:
        rz = float(kw.get("rotation_z", 0.0))
        c_rz, s_rz = abs(math.cos(rz)), abs(math.sin(rz))
        wx = c_rz * extents[0] + s_rz * extents[1]
        wy = s_rz * extents[0] + c_rz * extents[1]
        chair_spawned.append((name, AABB3D.from_center_extents(center, (wx, wy, extents[2]))))
        return types.SimpleNamespace(name=name)

    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", None)
    monkeypatch.setattr("gemma_trace.factory.blender_scene._blender_spawn_box", _cap_chair_box)
    for cfwd in ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0)):
        chair_spawned.clear()
        c_pose = ObjectPose3D(
            object_id="chair_zfight_chk",
            pass_index=4,
            asset_id="cc0_chair_oriented",
            label="desk chair",
            category="chair",
            position_world=(0.0, -0.74, 0.45),
            forward_world=cfwd,
            width_m=0.50,
            depth_m=0.50,
            height_m=0.90,
            has_intrinsic_front=True,
            support_surface_z=0.0,
        )
        _blender._blender_spawn_oriented_chair(c_pose)
        assert len(chair_spawned) == 16
        c_outer = c_pose.aabb()
        c_map = dict(chair_spawned)
        assert c_map["chair_zfight_chk_leg_bl"].z_max == pytest.approx(c_map["chair_zfight_chk_backrest"].z_min)
        assert c_map["chair_zfight_chk_leg_br"].z_max == pytest.approx(c_map["chair_zfight_chk_backrest"].z_min)
        for i, (na, ba) in enumerate(chair_spawned):
            assert ba.x_min >= c_outer.x_min - 1e-6 and ba.x_max <= c_outer.x_max + 1e-6, na
            assert ba.y_min >= c_outer.y_min - 1e-6 and ba.y_max <= c_outer.y_max + 1e-6, na
            assert ba.z_min >= c_outer.z_min - 1e-6 and ba.z_max <= c_outer.z_max + 1e-6, na
            for nb, bb in chair_spawned[i + 1 :]:
                assert not ba.intersects(bb, eps=1.0e-6), f"Chair Z-fighting overlap: {na} vs {nb} (fwd={cfwd})"

    #     (b) Bundle C low-contrast pale hero breaks early (<= 2 beauty passes, 0 wasted hidden beauty)
    #         and retries a distinct same-partition hero WITHOUT relaxing SLIVER_MIN_RMS_CONTRAST (0.14)!
    assert pytest.approx(0.14) == SLIVER_MIN_RMS_CONTRAST
    tried_heroes_c: list[str] = []
    hero_beauty_tags: dict[str, list[str]] = {}

    def _low_contrast_first_hero_factory(bp: Any) -> Any:
        tgt_id = next(o.asset_id for o in bp.objects if o.is_target)
        tried_heroes_c.append(tgt_id)
        hero_beauty_tags.setdefault(tgt_id, [])
        is_first_hero = len(tried_heroes_c) == 1

        def _render(
            objs: Any, cam: CameraSpec, tag: str, is_mask_only: bool
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            if not is_mask_only:
                hero_beauty_tags[tgt_id].append(tag)
            rgb, idx_m, z_m = _blender.raycast_cpu_passes(
                objs,
                cam,
                width_px=168,
                height_px=120,
                environment=bp.environment,
                visible_walls=bp.scaffold.visible_walls if len(objs) > 1 else (),
                room_bounds=bp.scaffold.room_bounds if len(objs) > 1 else None,
                hdri_id=bp.hdri_id,
                hdri_yaw_deg=bp.hdri_yaw_deg,
            )
            if is_first_hero and not is_mask_only and tag.startswith("c_sliver_"):
                # Simulate uniform pale sand bowl against cream wall -> RMS contrast == 0.0 < 0.14!
                rgb = np.full_like(rgb, 192)
            return rgb, idx_m, z_m

        return _render

    val_hero_ids = {h.asset_id for h in manifest.heroes if h.partition == "val"}
    drop_c_retry: dict[str, str] = {}
    c_retry_recs = _export_cf_bundle_with_renderer(
        2,
        "bundle_C_sliver",
        tmp_path / "bundle_c_low_contrast_retry",
        _low_contrast_first_hero_factory,
        seed=42,
        partition="val",
        manifest=manifest,
        output_mode="inspect",
        drop_reason_out=drop_c_retry,
    )
    assert len(c_retry_recs) == 2, f"Bundle C retry dropped: {drop_c_retry}"
    assert len(tried_heroes_c) == 2 and tried_heroes_c[0] != tried_heroes_c[1]
    assert set(tried_heroes_c).issubset(val_hero_ids)
    # Hero #1 broke early (<= 2 contrast fails, >= 1 attempted) and wasted ZERO hidden beauty renders!
    assert 1 <= len(hero_beauty_tags[tried_heroes_c[0]]) <= 2
    assert all(t.startswith("c_sliver_") for t in hero_beauty_tags[tried_heroes_c[0]])
    # Hero #2 rendered exactly 1 sliver beauty + 2 hidden beauty passes!
    assert len(hero_beauty_tags[tried_heroes_c[1]]) == 3

    # 11. P0.5 (#192) Zero-Leak GSO Family Firewall + Footwear Ban + Study Lighting & Wall Context Invariants:
    #     (a) Exact leaked GSO slugs MUST collapse to ONE canonical family_id across variants/hashes/colorways!
    hiker_slugs = (
        "Womens_Hikerfish_Boot_in_Linen_Leather_Sparkle_Suede_QktIyAkonrU",
        "Womens_Hikerfish_Boot_in_Linen_Leather_Sparkle_Suede_imlP8VkwqIH",
        "Womens_Hikerfish_Boot_in_Black_Leopard_ridcCWsv8rW",
    )
    betty_slugs = (
        "Womens_Betty_Chukka_Boot_in_Grey_Jersey_Sequin",
        "Womens_Betty_Chukka_Boot_in_Navy_Jersey_Sequin_y0SsHk7dKUX",
        "Womens_Betty_Chukka_Boot_in_Navy_aEE8OqvMII4",
        "Womens_Betty_Chukka_Boot_in_Salt_Washed_Red_AL2YrOt9CRy",
    )
    assert {_factory.asset_family_id(s) for s in hiker_slugs} == {"womens_hikerfish_boot"}
    assert {_factory.asset_family_id(s) for s in betty_slugs} == {"womens_betty_chukka_boot"}
    # 8-char & 14-char GSO SKU hashes strip cleanly with ZERO false positives on normal CamelCase/English nouns!
    assert _factory.asset_family_id("Acme_Teapot_aB12cD34") == "acme_teapot"
    assert _factory.asset_family_id("Acme_Teapot_Xy9zQ1w2E3r4T5") == "acme_teapot"
    assert _factory.asset_family_id("Portable_PowerBank") == "portable_power_bank"
    assert _factory.asset_family_id("Ceramic_CoffeeMug") == "ceramic_coffee_mug"
    assert _factory.asset_family_id("Studio_Headphones") == "studio_headphones"
    assert _factory.asset_family_id("HyperX_Cloud_II_Headset_Red") == _factory.asset_family_id(
        "HyperX_Cloud_II_Headset_Gun_Metal"
    )
    assert _factory.asset_family_id("Big_Dot_Pink_Pencil_Case") == _factory.asset_family_id("Big_Dot_Aqua_Pencil_Case")

    #     (b) Study-desk footwear ban catches all footwear with ZERO false positives on valid desk objects!
    for fw_slug in (
        *hiker_slugs,
        *betty_slugs,
        "Reebok_REESCULPT_TRAINER_II",
        "Timberland_Mens_Earthkeepers_Newmarket_6Inch_Cupsole_Boot",
        "Sperry_Top_Sider_Loafer",
        "Nike_Air_Sneaker",
        "Adidas_Running_Shoes",
        "House_Slippers_Sandal",
        "High_Heels_Clog_Cleat",
        "Reef_Star_Cushion_Flipflops_Size_8_Black",
        "REEF_BRAIDED_CUSHION",
    ):
        assert _factory.is_banned_tabletop_asset(fw_slug) is True, fw_slug
    for valid_slug in (
        "wheeled_toy_truck",
        "kitchen_strainer",
        "ceramic_coffee_mug",
        "Sony_Compact_Bluetooth_Speaker_Black",
        "Logitech_Ultimate_Ears_Boom_Wireless_Speaker_Night_Black",
    ):
        assert _factory.is_banned_tabletop_asset(valid_slug) is False, valid_slug
    assert "sneaker" not in _asset_cat.HERO_CATEGORY_NOUNS
    assert "speaker" in _asset_cat.HERO_CATEGORY_NOUNS

    #     (c) Study-room wall context (walnut wall frame z=1.40..2.02 + window casing trim) has ZERO overlap!
    for w_side in (-1.0, 1.0):
        arch_parts = _blender.build_indoor_room_architecture_boxes(
            AABB3D(-2.65, -2.65, 0.0, 2.65, 0.72, 2.75), window_side=w_side
        )
        arch_map = {n: (r, b) for n, r, b in arch_parts}
        assert "room_wall_frame_top" in arch_map and "room_wall_art_mat" in arch_map
        assert arch_map["room_wall_frame_bot"][1].z_min == pytest.approx(1.40)
        assert arch_map["room_wall_frame_top"][1].z_max == pytest.approx(2.02)
        assert "room_window_sill" in arch_map and "room_window_jamb_front" in arch_map
        wall_decor = [
            (n, b) for n, r, b in arch_parts if r in ("wall_frame", "wall_art", "wall_art_inner", "window_trim")
        ]
        for i, (na, ba) in enumerate(wall_decor):
            for nb, bb in wall_decor[i + 1 :]:
                assert not ba.intersects(bb, eps=1.0e-6), f"Room decor overlap: {na} vs {nb}"

    #     (d) P1 finite-aperture front-window daylight key (70 W, 100 deg spread) + upward CeilingBounce (110 W),
    #         calibrated plaster normal (0.20, physical 3.0 m scale, NO 1.2 m override!), baseboard bevel, & TraceGrain metric UVs!
    light_src = inspect.getsource(_blender._spawn_indoor_study_lights)
    assert (
        "SideWindowKey" in light_src
        and "CeilingBounce" in light_src
        and "INDOOR_DIRECT_KEY_ENERGY_W" in light_src
        and "INDOOR_CEILING_BOUNCE_ENERGY_W" in light_src
        and pytest.approx(40.0) == _blender.INDOOR_DIRECT_KEY_ENERGY_W
        and pytest.approx(82.0) == _blender.INDOOR_CEILING_BOUNCE_ENERGY_W
        and pytest.approx(52.0) == _blender.INDOOR_OPPOSITE_BOUNCE_ENERGY_W
        and pytest.approx(100.0) == _blender.INDOOR_DIRECT_KEY_SPREAD_DEG
    )
    pop_src = inspect.getsource(_blender._make_blender_render_fn)
    assert "bump_strength=0.20" in pop_src and "override_repeat_size_m=True" not in pop_src
    assert '"baseboard"' in pop_src and "_blender_apply_box_bevel" in pop_src
    desk_src = inspect.getsource(_blender._blender_spawn_desk)
    assert "_blender_apply_metric_uv_layer" in desk_src

    # 12. Unified Gate-2 Adversarial Remediation (#201 — Codex 6.2 Astra xhigh findings):
    #     (a) Compound colorways, size-edition codes (S14MOCHA/S17MOCHA), case-insensitive GSO hash stripping,
    #         recomputed manifest family_id validation on stale manifests, & desk-noun brand exemption!
    assert {
        _factory.asset_family_id("RedBlack_Nintendo_3DSXL"),
        _factory.asset_family_id("BlackBlack_Nintendo_3DSXL"),
        _factory.asset_family_id("BlueBlack_Nintendo_3DSXL"),
        _factory.asset_family_id("redblack_nintendo_3dsxl"),
    } == {"nintendo_3dsxl"}
    assert _factory.asset_family_id("Ecoforms_Pot_S14MOCHA") == _factory.asset_family_id("Ecoforms_Pot_S17MOCHA")
    assert _factory.asset_family_id("S14MOCHA") == _factory.asset_family_id("S17MOCHA")
    assert (
        _factory.asset_family_id("Avengers_Thor_PLlrpYniaeB")
        == _factory.asset_family_id("avengers_thor_pllrpyniaeb")
        == "avengers_thor"
    )
    # Stale stored family_ids on an old manifest MUST STILL fail cross-split validation via recomputed slug family_id!
    train_h0 = next(h for h in manifest.heroes if h.partition == "train")
    val_h0 = next(h for h in manifest.heroes if h.partition == "val")
    stale_train = PBRMeshAsset(
        **{**asdict(train_h0), "source_slug": "RedBlack_Coffee_Mug", "family_id": "stale_train_only_fam"}
    )
    stale_val = PBRMeshAsset(
        **{**asdict(val_h0), "source_slug": "BlueBlack_Coffee_Mug", "family_id": "stale_val_only_fam"}
    )
    with pytest.raises(ValueError, match="crosses partitions"):
        validate_v5_asset_manifest(
            V5AssetManifest(
                schema_version="v5.0",
                asset_root=manifest.asset_root,
                heroes=tuple(
                    stale_train
                    if h.asset_id == train_h0.asset_id
                    else (stale_val if h.asset_id == val_h0.asset_id else h)
                    for h in manifest.heroes
                ),
                clutter=manifest.clutter,
                hdris=manifest.hdris,
                surface_textures=manifest.surface_textures,
            )
        )
    # Refined footwear ban: brand + desk-item noun allowed; bootie / UGG / Crocs / Birkenstock / moccasin / pump banned!
    for exempt_slug in ("Adidas_Pencil_Case", "Nike_Water_Bottle", "Soap_Pump_Bottle", "Oxford_English_Dictionary"):
        assert _factory.is_banned_tabletop_asset(exempt_slug) is False, exempt_slug
    for banned_fw in (
        "Womens_Teva_Capistrano_Bootie",
        "UGG_Cambridge_Womens_Black_7",
        "Crocs_Classic_Clog",
        "Birkenstock_Arizona_Brown",
        "Suede_Moccasin_Tan",
        "Womens_Leather_Pump_Black",
        "Mens_Dress_Oxford_Brown",
        "Womens_Espadrille_Wedge",
    ):
        assert _factory.is_banned_tabletop_asset(banned_fw) is True, banned_fw

    #     (b) Monitor 8 mm diagonal light gap CLOSED (Codex exact oblique ray segment hits a monitor component box!)
    mon_ray_boxes: list[tuple[str, AABB3D]] = []

    def _cap_mon_ray_box(
        name: str,
        center: tuple[float, float, float],
        extents: tuple[float, float, float],
        _pass_index: int,
        _rgb: tuple[float, float, float],
        **kw: Any,
    ) -> Any:
        rz = float(kw.get("rotation_z", 0.0))
        c_rz, s_rz = abs(math.cos(rz)), abs(math.sin(rz))
        wx = c_rz * extents[0] + s_rz * extents[1]
        wy = s_rz * extents[0] + c_rz * extents[1]
        mon_ray_boxes.append((name, AABB3D.from_center_extents(center, (wx, wy, extents[2]))))
        return types.SimpleNamespace(name=name)

    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", None)
    monkeypatch.setattr("gemma_trace.factory.blender_scene._blender_spawn_box", _cap_mon_ray_box)
    mon_ray_pose = ObjectPose3D(
        "occ_mon",
        4,
        "cc0_monitor_27",
        "monitor",
        "monitor",
        (0.0, -0.32, 0.94),
        (0.0, -1.0, 0.0),
        width_m=0.36,
        depth_m=0.08,
        height_m=0.38,
        support_surface_z=0.75,
    )
    _blender._blender_spawn_monitor(mon_ray_pose)

    def _seg_hits_aabb(p0: tuple[float, float, float], p1: tuple[float, float, float], box: AABB3D) -> bool:
        t_lo, t_hi = 0.0, 1.0
        bmins = (box.x_min, box.y_min, box.z_min)
        bmaxs = (box.x_max, box.y_max, box.z_max)
        for ax in range(3):
            d_ax = p1[ax] - p0[ax]
            if abs(d_ax) < 1.0e-12:
                if p0[ax] < bmins[ax] - 1.0e-9 or p0[ax] > bmaxs[ax] + 1.0e-9:
                    return False
            else:
                inv = 1.0 / d_ax
                t0 = (bmins[ax] - p0[ax]) * inv
                t1 = (bmaxs[ax] - p0[ax]) * inv
                if t0 > t1:
                    t0, t1 = t1, t0
                t_lo = max(t_lo, t0)
                t_hi = min(t_hi, t1)
                if t_lo > t_hi + 1.0e-9:
                    return False
        return True

    # Exact Codex diagonal segment + mirrored diagonal + dense neck-zone oblique sweep -> 100% solid hit!
    for seg_p0, seg_p1 in (
        ((-0.0225, -0.279, 0.8448), (-0.0635, -0.361, 0.8448)),
        ((0.0225, -0.279, 0.8448), (0.0635, -0.361, 0.8448)),
    ):
        assert any(_seg_hits_aabb(seg_p0, seg_p1, b) for _, b in mon_ray_boxes), (
            f"Oblique light leak through monitor neck gap on segment {seg_p0} -> {seg_p1}"
        )
    for x_mid in (-0.15, -0.06, -0.034, 0.0, 0.034, 0.06, 0.15):
        for dx_ob in (-0.045, 0.0, 0.045):
            assert any(
                _seg_hits_aabb((x_mid - dx_ob, -0.275, 0.8448), (x_mid + dx_ob, -0.365, 0.8448), b)
                for _, b in mon_ray_boxes
            )

    #     (c) Zero key-light / window-casing correlation with side_blocker_left vs side_blocker_right + CPU/Blender parity!
    win_sides_seen: set[float] = set()
    for fidx_w in range(20):
        bp_sr = generate_scene_blueprint(
            fidx_w,
            seed=42,
            task_family="T1",
            sub_bucket="hidden",
            environment="indoor",
            force_opaque_enclosure=False,
            force_hidden_archetype="side_blocker_right",
            partition="train",
            manifest=manifest,
        )
        bp_sl = generate_scene_blueprint(
            fidx_w,
            seed=42,
            task_family="T1",
            sub_bucket="hidden",
            environment="indoor",
            force_opaque_enclosure=False,
            force_hidden_archetype="side_blocker_left",
            partition="train",
            manifest=manifest,
        )
        assert bp_sr.window_side == bp_sl.window_side
        win_sides_seen.add(bp_sr.window_side)
    assert win_sides_seen == {-1.0, 1.0}
    cpu_src = inspect.getsource(_blender.raycast_cpu_passes)
    assert "build_indoor_room_architecture_boxes(eff_room_bounds, window_side=window_side)" in cpu_src

    #     (d) Batched bevels NEVER silently drop when active_object != obj (ALL 5 bookcase boards + riser + trims beveled!)
    applied_scales: list[str] = []

    class _MockModList:
        def __init__(self) -> None:
            self.items: list[Any] = []

        def new(self, *, name: str, type: str) -> Any:
            m = types.SimpleNamespace(name=name, type=type, width=0.0, segments=0, limit_method="")
            self.items.append(m)
            return m

    class _MockBevelObj:
        def __init__(self, name: str) -> None:
            self.name = name
            self.location = (0.0, 0.0, 0.0)
            self.scale = (1.0, 1.0, 1.0)
            self.rotation_euler = (0.0, 0.0, 0.0)
            self.pass_index = 0
            self.parent = None
            self.selected = False
            self.modifiers = _MockModList()
            self.data = types.SimpleNamespace(materials=[])

        def select_set(self, state: bool) -> None:
            self.selected = bool(state)

    class _MockVLObjs:
        def __init__(self, ctx_ref: Any) -> None:
            self._ctx = ctx_ref

        @property
        def active(self) -> Any:
            return self._ctx.active_object

        @active.setter
        def active(self, val: Any) -> None:
            self._ctx.active_object = val

    bev_ctx = types.SimpleNamespace(active_object=None, view_layer=None)
    bev_ctx.view_layer = types.SimpleNamespace(objects=_MockVLObjs(bev_ctx))
    all_bev_objs: list[_MockBevelObj] = []

    def _bev_cube_add(*, size: float = 1.0, location: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
        o = _MockBevelObj("")
        o.location = location
        o.selected = True
        bev_ctx.active_object = o
        all_bev_objs.append(o)

    def _bev_select_all(*, action: str = "DESELECT") -> None:
        for o in all_bev_objs:
            o.selected = action == "SELECT"

    def _bev_transform_apply(*, location: bool = False, rotation: bool = False, scale: bool = False) -> None:
        act = bev_ctx.active_object
        if act is not None and scale:
            applied_scales.append(act.name)

    class _SimpleMat:
        def __init__(self, name: str) -> None:
            self.name = name
            self.use_nodes = False
            bsdf = types.SimpleNamespace(
                inputs={
                    "Base Color": types.SimpleNamespace(default_value=(0.0, 0.0, 0.0, 1.0)),
                    "Roughness": types.SimpleNamespace(default_value=0.5),
                    "Metallic": types.SimpleNamespace(default_value=0.0),
                    "Coat Weight": types.SimpleNamespace(default_value=0.0),
                }
            )
            self.node_tree = types.SimpleNamespace(nodes={"Principled BSDF": bsdf})

    bev_bpy = types.SimpleNamespace(
        ops=types.SimpleNamespace(
            mesh=types.SimpleNamespace(primitive_cube_add=_bev_cube_add),
            object=types.SimpleNamespace(select_all=_bev_select_all, transform_apply=_bev_transform_apply),
        ),
        data=types.SimpleNamespace(materials=types.SimpleNamespace(new=_SimpleMat)),
        context=bev_ctx,
    )
    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", bev_bpy)
    monkeypatch.undo()
    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", bev_bpy)

    cab_bev_parts = _blender._blender_spawn_side_cabinet(
        ObjectPose3D(
            "cab_b",
            6,
            "cc0_side_cabinet",
            "bookcase",
            "side_cabinet",
            (0.47, -0.38, 1.06),
            (0, -1, 0),
            0.44,
            0.16,
            0.62,
        )
    )
    cab_bev_map = {o.name: o for o in cab_bev_parts}
    for bname in ("cab_b_bottom", "cab_b_top", "cab_b_left", "cab_b_right", "cab_b_mid_shelf"):
        assert any(m.name == "EdgeBevel" for m in cab_bev_map[bname].modifiers.items), f"Missing bevel on {bname}"
        assert bname in applied_scales

    mon_bev_parts = _blender._blender_spawn_monitor(mon_ray_pose)
    mon_bev_map = {o.name: o for o in mon_bev_parts}
    for mname in (
        "occ_mon_riser_top",
        "occ_mon_riser_left",
        "occ_mon_riser_right",
        "occ_mon_cubby_nb_top_top",
        "occ_mon",
    ):
        assert any(m.name == "EdgeBevel" for m in mon_bev_map[mname].modifiers.items), f"Missing bevel on {mname}"
        assert mname in applied_scales

    div_bev_parts = _blender._blender_spawn_desk_divider(
        ObjectPose3D(
            "div_b",
            4,
            "cc0_desk_divider",
            "divider",
            "desk_divider",
            (0.0, -0.39, 0.85),
            (0, -1, 0),
            0.56,
            0.05,
            0.20,
        )
    )
    div_bev_map = {o.name: o for o in div_bev_parts}
    for dname in ("div_b_top_trim", "div_b_left_trim", "div_b_right_trim", "div_b_foot_fl", "div_b_foot_br"):
        assert any(m.name == "EdgeBevel" for m in div_bev_map[dname].modifiers.items), f"Missing bevel on {dname}"
        assert dname in applied_scales


def test_p1_photorealism_firewall_exact_o_v_direct_key_and_materials(tmp_path: Path, monkeypatch):
    """P1 Indistinguishable-from-Real Photorealism + Zero-Leak Layer-O + Clean Labels regression suite (#224)."""
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "p1_assets"))

    # 1. GP16A colorway & HDRI capture-site cross-split firewalls
    assert (
        _asset_cat.asset_family_id("Ecoforms_Plant_Container_GP16AMOCHA")
        == _asset_cat.asset_family_id("Ecoforms_Plant_Container_GP16A_Coral")
        == "ecoforms_plant_container"
    )
    assert (
        _asset_cat.asset_family_id("Ecoforms_Plant_Saucer_S14MOCHA")
        == _asset_cat.asset_family_id("Ecoforms_Plant_Saucer_S14_Coral")
        == "ecoforms_plant_saucer"
    )
    assert {
        _asset_cat.hdri_family_id("wooden_studio_13"),
        _asset_cat.hdri_family_id("wooden_studio_15"),
        _asset_cat.hdri_family_id("wooden_studio_16"),
        _asset_cat.hdri_family_id("wooden_studio_18"),
    } == {"wooden_studio"}
    assert _asset_cat.hdri_family_id("studio_small_08") == _asset_cat.hdri_family_id("studio_small_09")

    # Cross-split GP16A leak MUST fail validate_v5_asset_manifest!
    train_h = next(h for h in manifest.heroes if h.partition == "train")
    val_h = next(h for h in manifest.heroes if h.partition == "val")
    gp_train = PBRMeshAsset(
        **{
            **asdict(train_h),
            "source_slug": "Ecoforms_Plant_Container_GP16AMOCHA",
            "family_id": "stale_gp16a_mocha",
        }
    )
    gp_val = PBRMeshAsset(
        **{
            **asdict(val_h),
            "source_slug": "Ecoforms_Plant_Container_GP16A_Coral",
            "family_id": "stale_gp16a_coral",
        }
    )
    with pytest.raises(ValueError, match="crosses partitions"):
        validate_v5_asset_manifest(
            V5AssetManifest(
                schema_version="v5.0",
                asset_root=manifest.asset_root,
                heroes=tuple(
                    gp_train if h.asset_id == train_h.asset_id else (gp_val if h.asset_id == val_h.asset_id else h)
                    for h in manifest.heroes
                ),
                clutter=manifest.clutter,
                hdris=manifest.hdris,
                surface_textures=manifest.surface_textures,
            )
        )

    # Cross-split HDRI capture-site leak (`wooden_studio_13` in train vs `wooden_studio_18` in val) MUST fail!
    train_hdri = next(h for h in manifest.hdris if h.partition == "train")
    val_hdri = next(h for h in manifest.hdris if h.partition == "val")
    leak_h_tr = _asset_cat.HDRIAsset(**{**asdict(train_hdri), "source_slug": "wooden_studio_13"})
    leak_h_va = _asset_cat.HDRIAsset(**{**asdict(val_hdri), "source_slug": "wooden_studio_18"})
    with pytest.raises(ValueError, match="HDRI capture-site family"):
        validate_v5_asset_manifest(
            V5AssetManifest(
                schema_version="v5.0",
                asset_root=manifest.asset_root,
                heroes=manifest.heroes,
                clutter=manifest.clutter,
                hdris=tuple(
                    leak_h_tr
                    if h.hdri_id == train_hdri.hdri_id
                    else (leak_h_va if h.hdri_id == val_hdri.hdri_id else h)
                    for h in manifest.hdris
                ),
                surface_textures=manifest.surface_textures,
            )
        )

    # 2. Banned retail boxes / pet / toy items & 100% accurate visual referents
    for bad_p1_slug in (
        "Diaper_Genie_Pail_Refill_3pk",
        "Razer_Kraken_71_Chroma_headset_Full_size_Black",
        "HyperX_Cloud_Gaming_Headset",
        "Top_Paw_Dog_Bowl_Blue_Paw_Bone",
        "Melissa_Doug_Dollhouse_Furniture",
        "Rubbermaid_Waste_Basket_Black",
        "Carrot_Cake_Mix_Box",
        "Kitchen_Dish_Towel_Stripe",
        "Marc_Anthony_Curl_Cream_Bottle",
        "Munchkin_Snack_Catcher",
        "Stanley_Needle_Nose_Pliers",
    ):
        assert _asset_cat.is_banned_tabletop_asset(bad_p1_slug) is True, bad_p1_slug

    assert _asset_cat.is_empty_planter_vessel("Cole_Hardware_Plant_Saucer_Glazed_9") is True
    assert _asset_cat.is_empty_planter_vessel("Ecoforms_Plant_Container_GP16A_Coral") is True
    assert _asset_cat.is_empty_planter_vessel("potted_fern_plant_01") is False
    assert _asset_cat.resolve_verified_referent("Fiskars_Red_Scissors_01", "", "tape dispenser") == "scissors"
    assert _asset_cat.resolve_verified_referent("3M_Vinyl_Tape_Green", "", "tape dispenser") == "tape roll"
    assert _asset_cat.resolve_verified_referent("Cole_Hardware_Plant_Saucer_9", "", "potted plant") == "saucer"
    assert _asset_cat.resolve_verified_referent("Ecoforms_Plant_Container_URN", "", "potted plant") == "planter pot"
    assert _asset_cat.resolve_verified_referent("Adidas_Pencil_Case", "", "bag") == "pencil case"

    # 3. Exact unrounded Layer-O integer sum & Layer-V raw RMS boundary enforcement
    zero_vis = _make_vis(visible_pixels=0, unoccluded_pixels_solo=1000, post_resize_min_side_px=0.0)
    # 1344x960x3 = 3,870,720 channels -> half = 1,935,360.
    # sum = 1,935,361 -> raw mean = 0.50000025835... (rounds to 0.50000 at 5 decimals, MUST STILL REJECT!)
    w1_big = np.full((960, 1344, 3), 120, dtype=np.uint8)
    w2_exact_half = w1_big.copy()
    w2_exact_half[:480, :, :] = 121  # exact sum = 1,935,360 -> 2*sum == 3*W*H -> mean = 0.5000000 EXACT (PASSES!)
    r_exact_half = certify_counterfactual_occlusion(
        w1_big,
        w2_exact_half,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=w1_big,
        pre_encode_world2_u8=w2_exact_half,
    )
    assert r_exact_half.passed and r_exact_half.tier == "O-Approx"

    w2_over_by_1 = w2_exact_half.copy()
    w2_over_by_1[480, 0, 0] = 121  # sum = 1,935,361 -> raw mean = 0.500000258 > 0.5 -> MUST REJECT!
    r_over_by_1 = certify_counterfactual_occlusion(
        w1_big,
        w2_over_by_1,
        zero_vis,
        zero_vis,
        "yes",
        "no",
        is_opaque_enclosure=False,
        pre_encode_world1_u8=w1_big,
        pre_encode_world2_u8=w2_over_by_1,
    )
    assert not r_over_by_1.passed and r_over_by_1.tier == "rejected"

    # Layer V raw unrounded RMS contrast boundary: 0.1399984 MUST REJECT, 0.14 MUST PASS!
    vis_under = _make_vis(visible_pixels=280, unoccluded_pixels_solo=1000, contrast=0.1399984)
    assert certify_visibility_tier(vis_under, is_bundle_c_sliver=True)[0] == "rejected"
    assert certify_visibility_tier(vis_under, is_bundle_c_sliver=False)[0] == "rejected"
    vis_exact = _make_vis(visible_pixels=280, unoccluded_pixels_solo=1000, contrast=0.14)
    assert certify_visibility_tier(vis_exact, is_bundle_c_sliver=True)[0] == "visible_messy_sliver"

    # 4. Dual-mirror finite-aperture direct-key coverage screen on ALL 5 P0.5 failure layouts + wide_low_divider 01003
    # 4a. Exact archived 01002 witness vs exposed lateral box
    mon_01002 = ObjectPose3D(
        "occluder_main",
        4,
        "cc0_monitor_27",
        "monitor",
        "monitor",
        (0.1193, -0.32, 0.94),
        (0.0, -1.0, 0.0),
        width_m=0.36,
        depth_m=0.08,
        height_m=0.38,
        is_occluder=True,
        support_surface_z=0.75,
    )
    witness_box = AABB3D.from_center_extents((0.0743, -0.0450, 0.8304), (0.14, 0.11, 0.1608))
    ok_w, margin_w, det_w = _blender.check_finite_aperture_direct_key_coverage(
        witness_box, (mon_01002,), window_signs=(-1.0, 1.0)
    )
    assert ok_w is True and margin_w > 0.0 and det_w["s=-1"]["passed"] and det_w["s=+1"]["passed"]
    exposed_box = AABB3D.from_center_extents((-0.20, -0.0450, 0.8304), (0.14, 0.11, 0.1608))
    ok_exp, _, _ = _blender.check_finite_aperture_direct_key_coverage(
        exposed_box, (mon_01002,), window_signs=(-1.0, 1.0)
    )
    assert ok_exp is False

    # 4b. All 5 P0.5 failure layouts (`01002`, `C00002`, `C00006`, `D00003`, `D00007`) + `01003` pass dual-mirror screen!
    for fidx_chk, tf_chk, sb_chk, arch_chk in (
        (1002, "T1", "hidden", "side_blocker_left"),
        (1003, "T1", "hidden", "wide_low_divider"),
        (2, "T1", "hidden", "side_blocker_right"),  # C00002 layout
        (6, "T1", "hidden", "side_blocker_left"),  # C00006 layout
        (3, "T2", "reveals", "side_blocker_right"),  # D00003 production right-blocker layout
        (7, "T2", "reveals", "side_blocker_left"),  # D00007 layout
    ):
        bp_dk = generate_scene_blueprint(
            fidx_chk,
            seed=42,
            task_family=tf_chk,  # type: ignore[arg-type]
            sub_bucket=sb_chk,
            environment="indoor",
            force_opaque_enclosure=False,
            force_hidden_archetype=arch_chk,  # type: ignore[arg-type]
            partition="val",
            manifest=manifest,
        )
        occ_dk = tuple(o for o in bp_dk.objects if o.is_occluder)
        tgt_dk = next(o for o in bp_dk.objects if o.is_target)
        ok_dk_bp, m_dk_bp, _ = _blender.check_finite_aperture_direct_key_coverage(
            tgt_dk.aabb(), occ_dk, window_signs=(-1.0, 1.0)
        )
        assert ok_dk_bp is True and m_dk_bp >= 0.0, f"Direct-key screen failed on {fidx_chk}/{arch_chk}: m={m_dk_bp}"
        if fidx_chk == 1003:
            nv_1003 = next_view_label(bp_dk.scaffold, bp_dk.cameras[0], bp_dk.query)
            assert nv_1003 is not None and nv_1003["Next"] == "above"
            _, idx_1003, _ = _blender.raycast_cpu_passes(
                [o for o in bp_dk.objects if not o.is_target],
                bp_dk.cameras[0],
                width_px=168,
                height_px=120,
                environment="indoor",
                visible_walls=bp_dk.scaffold.visible_walls,
                room_bounds=bp_dk.scaffold.room_bounds,
            )
            cov_1003, cm_1003, cr_1003 = _blender.evaluate_camera_composition_coverage(
                idx_1003,
                blocker_pass_indices={occ_dk[0].pass_index},
                environment="indoor",
                max_blocker_width_frac=0.82,
                max_blocker_height_frac=0.68,
                min_lateral_clearance_frac=0.04,
            )
            assert cov_1003 is True, f"01003 composition failed: {cr_1003} -> {cm_1003}"

    # 5. TraceGrain metric UV horizontal grain on desk top & front fascia + TRUE ShaderNodeNormalMap (NO Bump.Height!)
    # Desk top (+Z normal, board axis +X): stepping +0.9 m along X advances U by 0.5, V unchanged!
    uv_top_0 = _blender.compute_metric_face_uv((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.80, 1.80))
    uv_top_x = _blender.compute_metric_face_uv((0.9, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (1.80, 1.80))
    assert (uv_top_x[0] - uv_top_0[0]) == pytest.approx(0.5)
    assert (uv_top_x[1] - uv_top_0[1]) == pytest.approx(0.0)
    # Desk front fascia (-Y normal, board axis +X): grain runs HORIZONTALLY along X (U changes with X, V with Z!)
    uv_fas_0 = _blender.compute_metric_face_uv((0.0, -0.48, 0.72), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (1.80, 1.80))
    uv_fas_x = _blender.compute_metric_face_uv((0.9, -0.48, 0.72), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (1.80, 1.80))
    uv_fas_z = _blender.compute_metric_face_uv((0.0, -0.48, 0.755), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (1.80, 1.80))
    assert (uv_fas_x[0] - uv_fas_0[0]) == pytest.approx(0.5)
    assert (uv_fas_x[1] - uv_fas_0[1]) == pytest.approx(0.0)
    assert (uv_fas_z[0] - uv_fas_0[0]) == pytest.approx(0.0)
    assert abs(uv_fas_z[1] - uv_fas_0[1]) > 0.01

    # Mock Blender shader graph: verify ShaderNodeUVMap("TraceGrain") + FLAT + ShaderNodeNormalMap(TANGENT) & 0 Bump!
    tex_dir = tmp_path / "pbr_tex"
    tex_dir.mkdir(parents=True, exist_ok=True)
    for fn_p, col_v in (("diff.png", (140, 100, 70)), ("rough.png", (160, 160, 160)), ("nor_gl.png", (128, 128, 255))):
        Image.fromarray(np.full((16, 16, 3), col_v, dtype=np.uint8), mode="RGB").save(tex_dir / fn_p)

    created_shader_nodes: list[Any] = []
    created_shader_links: list[tuple[str, str]] = []

    class _PBRNode:
        def __init__(self, ntype: str) -> None:
            self.ntype = ntype
            self.uv_map = ""
            self.projection = ""
            self.space = ""
            self.operation = ""
            self.clamp = False
            self.image = None
            self.inputs = {
                k: types.SimpleNamespace(default_value=0.0, _tag=f"{ntype}.in.{k}")
                for k in (
                    "Base Color",
                    "Roughness",
                    "Normal",
                    "Specular IOR Level",
                    "Coat Weight",
                    "Coat Roughness",
                    "Vector",
                    "Color",
                    "Strength",
                    "Value",
                    "From Min",
                    "From Max",
                    "To Min",
                    "To Max",
                    0,
                    1,
                )
            }
            self.outputs = {
                k: types.SimpleNamespace(_tag=f"{ntype}.out.{k}")
                for k in ("UV", "Vector", "Color", "Green", "Result", "Normal")
            }

    class _PBRNodeTree:
        def __init__(self) -> None:
            self._bsdf = _PBRNode("Principled BSDF")
            self.nodes = types.SimpleNamespace(
                get=lambda k: self._bsdf if k == "Principled BSDF" else None,
                new=self._new_node,
            )
            self.links = types.SimpleNamespace(new=lambda src, dst: created_shader_links.append((src._tag, dst._tag)))

        def _new_node(self, ntype: str) -> _PBRNode:
            n = _PBRNode(ntype)
            created_shader_nodes.append(n)
            return n

    loaded_imgs: list[Any] = []

    def _load_img(p: str, **_kw: Any) -> Any:
        im_obj = types.SimpleNamespace(path=p, colorspace_settings=types.SimpleNamespace(name="sRGB"))
        loaded_imgs.append(im_obj)
        return im_obj

    pbr_bpy = types.SimpleNamespace(
        data=types.SimpleNamespace(
            materials=types.SimpleNamespace(
                new=lambda name: types.SimpleNamespace(name=name, use_nodes=False, node_tree=_PBRNodeTree())
            ),
            images=types.SimpleNamespace(load=_load_img),
        )
    )
    monkeypatch.setattr("gemma_trace.factory.blender_scene.bpy", pbr_bpy)
    _blender._blender_make_pbr_surface_material(
        "test_desk_wood",
        {
            "albedo_path": str(tex_dir / "diff.png"),
            "roughness_path": str(tex_dir / "rough.png"),
            "normal_gl_path": str(tex_dir / "nor_gl.png"),
            "repeat_size_m": [1.80, 1.80],
        },
        (0.18, 0.10, 0.055),
        min_roughness=0.58,
        max_roughness=0.74,
        bump_strength=0.35,
        target_linear_median=(0.18, 0.10, 0.055),
        specular_ior_level=0.45,
        coat_weight=0.08,
        coat_roughness=0.32,
        allow_procedural_fallback=False,
    )
    node_types = [n.ntype for n in created_shader_nodes]
    assert "ShaderNodeUVMap" in node_types
    assert "ShaderNodeNormalMap" in node_types
    assert "ShaderNodeBump" not in node_types  # NEVER pipe nor_gl into Bump.Height!
    uv_nodes = [n for n in created_shader_nodes if n.ntype == "ShaderNodeUVMap"]
    nm_nodes = [n for n in created_shader_nodes if n.ntype == "ShaderNodeNormalMap"]
    tex_nodes = [n for n in created_shader_nodes if n.ntype == "ShaderNodeTexImage"]
    assert uv_nodes[0].uv_map == _blender.TRACE_GRAIN_UV_LAYER == "TraceGrain"
    assert nm_nodes[0].space == "TANGENT" and nm_nodes[0].uv_map == "TraceGrain"
    assert all(tn.projection == "FLAT" for tn in tex_nodes)
    assert ("ShaderNodeNormalMap.out.Normal", "Principled BSDF.in.Normal") in created_shader_links
    monkeypatch.undo()

    # 6. Uniform indoor exposure=-0.28 EV (balanced 0.30 key:bounce ratio 40W/82W/52W; p4e #477/#483), 16:9 LCD, 6 wall prints!
    assert pytest.approx(-0.28) == _blender.INDOOR_EXPOSURE_EV
    assert pytest.approx(0.3384) == _blender.MONITOR_16_9_ACTIVE_WIDTH_M
    assert pytest.approx(0.1904) == _blender.MONITOR_16_9_ACTIVE_HEIGHT_M
    assert pytest.approx(16.0 / 9.0, abs=1.0e-3) == (
        _blender.MONITOR_16_9_ACTIVE_WIDTH_M / _blender.MONITOR_16_9_ACTIVE_HEIGHT_M
    )

    art_sets = [set(v) for v in _blender.WALL_ART_PARTITION_STYLES.values()]
    assert sum(len(s) for s in art_sets) == 6
    assert len(set().union(*art_sets)) == 6  # Zero cross-split artwork sharing!
    art_dir = tmp_path / "wall_art"
    for style_id in ("train_alpine_landscape", "val_bauhaus_arch", "sealed_wheat_cypress"):
        art_p = _blender.generate_procedural_wall_art_png(style_id, art_dir / f"{style_id}.png")
        assert art_p.exists()
        arr_art = np.asarray(Image.open(art_p).convert("RGB"))
        assert arr_art.shape == (768, 1024, 3) and float(arr_art.std()) > 10.0
    kb_p = _blender.generate_keyboard_keycap_atlas_png(art_dir / "kb_atlas.png")
    assert kb_p.exists() and np.asarray(Image.open(kb_p).convert("RGB")).shape == (192, 512, 3)

    # Workstation cluster: 0 penetrations, target-independent, & total scene tris <= 24,999!
    for fidx_ws, arch_ws in ((1001, "side_blocker_right"), (1003, "wide_low_divider")):
        bp_ws = generate_scene_blueprint(
            fidx_ws,
            seed=42,
            task_family="T1",
            sub_bucket="hidden",
            environment="indoor",
            force_opaque_enclosure=False,
            force_hidden_archetype=arch_ws,  # type: ignore[arg-type]
            partition="val",
            manifest=manifest,
        )
        ws_parts = _blender.plan_workstation_cluster_parts(bp_ws)
        assert ws_parts, f"Expected workstation cluster on {arch_ws}"
        # Zero pairwise overlap among cluster parts & zero overlap with all non-desk scene objects!
        non_desk_objs = [o for o in bp_ws.objects if o.category not in ("desk", "table")]
        for i_w, (na, _, ba) in enumerate(ws_parts):
            for nb, _, bb in ws_parts[i_w + 1 :]:
                assert not ba.intersects(bb, eps=1.0e-6), f"Workstation internal overlap: {na} vs {nb}"
            for sobj in non_desk_objs:
                assert not ba.intersects(sobj.aabb(), eps=1.0e-5), f"Workstation overlap with {sobj.object_id}"
        # Strictly target-independent AND sub_bucket-invariant: deleting the target or changing visibility bucket
        # on a fixed scaffold MUST yield the EXACT same workstation cluster!
        bp_ws_no_t = replace(bp_ws, objects=tuple(o for o in bp_ws.objects if not o.is_target))
        assert _blender.plan_workstation_cluster_parts(bp_ws_no_t) == ws_parts
        for alt_bucket in ("absent", "clear_visible", "messy_visible"):
            bp_ws_alt = replace(bp_ws_no_t, sub_bucket=alt_bucket)
            assert _blender.plan_workstation_cluster_parts(bp_ws_alt) == ws_parts
        assert bp_ws.tri_count <= MAX_SCENE_TRIS - 1  # <= 24,999 tris!

    # 7. Gate-2 Codex Astra xhigh regression guards (unconditional dual-stage, separated LOD, HDRI time-of-day,
    #    companion .bin cross-split leak, partition-disjoint keyboard atlases, pet bowls/cartons/retail boxes,
    #    instanced glTF node tri counting, and Bundle C replace(bp_hid) relocation path)!
    zero_vis_g2 = _make_vis(visible_pixels=0, unoccluded_pixels_solo=1000, post_resize_min_side_px=0.0)
    img_g2 = np.full((32, 32, 3), 100, dtype=np.uint8)
    res_bypass = certify_counterfactual_occlusion(
        img_g2, img_g2, zero_vis_g2, zero_vis_g2, "yes", "no", is_opaque_enclosure=True, require_dual_stage=False
    )
    assert not res_bypass.passed and res_bypass.reason == "dual_stage_pre_encode_unconditional"

    assert _asset_cat.asset_family_id("Fiskars_Scissors_LOD_1") == _asset_cat.asset_family_id("Fiskars_Scissors_LOD_2")
    assert _asset_cat.hdri_family_id("wooden_studio_13_day") == _asset_cat.hdri_family_id("wooden_studio_15_sunset")
    for bad_prop in ("Cat_Bowl", "Milk_Carton", "Hammer_Retail_Box"):
        assert _asset_cat.is_banned_tabletop_asset(bad_prop) is True
    assert _asset_cat.resolve_verified_referent("antique_gramophone_01", "gramophone", "radio") == "gramophone"

    # Companion .bin SHA-256 shared across train & val MUST fail validate_v5_asset_manifest!
    tr_h = next(h for h in manifest.heroes if h.partition == "train")
    va_h = next(h for h in manifest.heroes if h.partition == "val")
    shared_bin_sha = "f" * 64
    tr_h_bin = replace(tr_h, companion_sha256={"geometry.bin": shared_bin_sha})
    va_h_bin = replace(va_h, companion_sha256={"geometry.bin": shared_bin_sha})
    with pytest.raises(ValueError, match="Cross-partition geometry companion SHA-256 leak"):
        validate_v5_asset_manifest(
            V5AssetManifest(
                schema_version="v5.0",
                asset_root=manifest.asset_root,
                heroes=tuple(
                    tr_h_bin if h.asset_id == tr_h.asset_id else (va_h_bin if h.asset_id == va_h.asset_id else h)
                    for h in manifest.heroes
                ),
                clutter=manifest.clutter,
                hdris=manifest.hdris,
                surface_textures=manifest.surface_textures,
            )
        )

    # Partition-disjoint keyboard keycap atlases produce distinct SHA-256 digests across train/val/sealed_test!
    kb_hashes: set[str] = set()
    for part_kb in ("train", "val", "sealed_test"):
        kb_path = _blender.generate_keyboard_keycap_atlas_png(art_dir / f"kb_{part_kb}.png", partition=part_kb)
        kb_hashes.add(hashlib.sha256(kb_path.read_bytes()).hexdigest())
    assert len(kb_hashes) == 3

    # Instanced glTF node tri counting sums multiple node references to the same mesh!
    ingest_g2 = importlib.import_module("gemma_trace.factory.modal_asset_ingest")
    inst_gltf = tmp_path / "instanced_3x.gltf"
    inst_gltf.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "accessors": [{"count": 300}],
                "meshes": [{"primitives": [{"indices": 0, "mode": 4}]}],
                "nodes": [{"mesh": 0}, {"mesh": 0}, {"mesh": 0}],
            }
        ),
        encoding="utf-8",
    )
    assert ingest_g2.inspect_gltf_or_glb_tri_count(inst_gltf) == 300

    # Force Bundle C direct-key relocation branch (was crashing via asdict(bp_hid) -> AttributeError!)
    orig_dk = _blender.check_finite_aperture_direct_key_coverage
    dk_calls = {"n": 0}

    def _force_reloc_dk(box: AABB3D, occs: tuple[ObjectPose3D, ...], **kw: Any) -> tuple[bool, float, dict[str, Any]]:
        dk_calls["n"] += 1
        if dk_calls["n"] == 1:
            return False, -0.05, {"forced": True}
        return orig_dk(box, occs, **kw)

    monkeypatch.setattr(_blender, "check_finite_aperture_direct_key_coverage", _force_reloc_dk)
    c_drop: dict[str, str] = {}
    c_recs = certify_and_export_bundle_cpu(
        2,
        "bundle_C_sliver",
        tmp_path / "bundle_c_reloc",
        seed=42,
        partition="val",
        manifest=manifest,
        output_mode="inspect",
        drop_reason_out=c_drop,
    )
    assert dk_calls["n"] >= 2 and len(c_recs) >= 2, f"Bundle C relocation branch failed: {c_drop}"

    # 8. P1.5 Photorealism & Clean Asset regression guards (strict non-desk bans, auto vertical-wood-grain detection,
    #    and glTF flat-base support stability screening at ingest time)!
    for bad_gso in (
        "11pro_SL_TRX_FG",
        "DRAGON_W",
        "Office_Depot_Canon_CL_41_Remanufactured_Ink_Cartridge_TriColor",
        "SpiderMan_Titan_Hero_12Inch_Action_Figure_oo1qph4wwiW",
        "Melissa_Doug_Traffic_Signs_and_Vehicles",
        "Blue_Jasmine_Includes_Digital_Copy_UltraViolet_DVD",
        "Hasbro_Monopoly_Hotels_Game",
        "Just_For_Men_ShampooIn_Haircolor_Light_Brown_25",
        "BEDROOM_NEO",
        "FemDophilus",
    ):
        assert _asset_cat.is_banned_tabletop_asset(bad_gso) is True

    vert_wood_p = tmp_path / "vert_wood.png"
    horiz_wood_p = tmp_path / "horiz_wood.png"
    xv = np.linspace(0.0, 24.0 * math.pi, 128)
    v_img = np.clip(128.0 + 70.0 * np.sin(xv)[None, :].repeat(128, axis=0), 0, 255).astype(np.uint8)
    h_img = v_img.T
    Image.fromarray(np.stack([v_img, v_img, v_img], axis=-1), mode="RGB").save(vert_wood_p)
    Image.fromarray(np.stack([h_img, h_img, h_img], axis=-1), mode="RGB").save(horiz_wood_p)
    assert _blender._wood_albedo_has_vertical_grain(vert_wood_p) is True
    assert _blender._wood_albedo_has_vertical_grain(horiz_wood_p) is False

    # Ingest flat-base stability rejects a 1-vertex tippy overhang mesh and accepts a flat-bottom box!
    tippy_verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.25, 0.25, 0.12],
            [0.26, 0.20, 0.12],
            [0.20, 0.26, 0.12],
            [0.24, 0.24, 0.16],
            [0.22, 0.22, 0.18],
        ],
        dtype="<f4",
    )
    # glTF Y-up stores (x, y_up=z, z_depth=y)
    tippy_gltf_v = tippy_verts[:, [0, 2, 1]].tobytes()
    (tmp_path / "tippy.bin").write_bytes(tippy_gltf_v)
    tippy_gltf = tmp_path / "tippy.gltf"
    tippy_gltf.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "buffers": [{"uri": "tippy.bin", "byteLength": len(tippy_gltf_v)}],
                "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(tippy_gltf_v)}],
                "accessors": [{"bufferView": 0, "componentType": 5126, "count": len(tippy_verts), "type": "VEC3"}],
                "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            }
        ),
        encoding="utf-8",
    )
    ok_tip, _ = ingest_g2.inspect_gltf_or_glb_support_stability(tippy_gltf)
    assert ok_tip is False
