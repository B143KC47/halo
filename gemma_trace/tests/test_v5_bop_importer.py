"""Comprehensive CPU unit tests for Engine B BOP Real-3D importer and Modal cloud ingestion."""

from __future__ import annotations

import importlib.util
import json
import math
import random
import struct
import sys
import types
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gemma_trace.bop.bop_importer import (  # noqa: E402
    BOP_DATASET_ATTRIBUTION,
    HB_OBJECT_CATEGORIES,
    MOVE_ACTIONS,
    TLESS_COARSE_SHAPE_CLASSES,
    TLESS_DEFAULT_COARSE_SHAPE,
    TLESS_FINE_MORPHOLOGY,
    TLESS_FINE_MORPHOLOGY_CLASSES,
    TLESS_OBJECT_DESCRIPTIONS,
    YCBV_OBJECT_NAMES,
    BopFrame,
    BopGtInstance,
    _eval_observer_side,
    build_hb_lm_train_anchor,
    build_hb_lm_train_v2_true2view,
    build_tless_real_val,
    build_ycbv_sealed_cf_real,
    census_bop_visibility,
    certify_bop_real_occlusion,
    certify_directed_anchor_t3,
    check_tless_referent_disambiguation,
    classify_instance_visibility,
    classify_tless_coarse_shape,
    classify_tless_fine_morphology,
    compute_camera_baseline_deg,
    evaluate_real_val_qualification,
    get_bop_component_attribution,
    load_bop_scenes,
    load_ply_mesh,
    load_upright_rgb,
    summarize_bop_bundle_licenses,
)
from gemma_trace.eval.general_check import build_general_check_items  # noqa: E402
from gemma_trace.factory.phrasing import (  # noqa: E402
    QASlotSpec,
    build_bare_mcq_sample,
    build_inspect_sample,
)
from gemma_trace.scripts.verify_splits import extract_text_ngrams, verify_partitions  # noqa: E402

# ---------------------------------------------------------------------------
# Synthetic Mini-BOP Fixture Builders (100% Offline, Tiny Disk Footprint)
# ---------------------------------------------------------------------------

DEFAULT_CAM_K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _write_ascii_box_ply(path: Path, half_x: float = 50.0, half_y: float = 50.0, half_z: float = 50.0) -> None:
    """Write a watertight 8-vertex, 12-triangle ASCII `.ply` box mesh in BOP millimeters."""
    verts = [
        (-half_x, -half_y, -half_z),
        (+half_x, -half_y, -half_z),
        (+half_x, +half_y, -half_z),
        (-half_x, +half_y, -half_z),
        (-half_x, -half_y, +half_z),
        (+half_x, -half_y, +half_z),
        (+half_x, +half_y, +half_z),
        (-half_x, +half_y, +half_z),
    ]
    faces = [
        (0, 1, 2),
        (0, 2, 3),
        (4, 6, 5),
        (4, 7, 6),
        (0, 4, 5),
        (0, 5, 1),
        (2, 6, 7),
        (2, 7, 3),
        (0, 3, 7),
        (0, 7, 4),
        (1, 5, 6),
        (1, 6, 2),
    ]
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(verts)}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
    ]
    lines.extend(f"{x:.3f} {y:.3f} {z:.3f}" for x, y, z in verts)
    lines.extend(f"3 {a} {b} {c}" for a, b, c in faces)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_binary_le_box_ply(path: Path, half_size: float = 45.0) -> None:
    """Write a binary little-endian `.ply` box mesh with extra color properties."""
    h = half_size
    verts = [
        (-h, -h, -h),
        (+h, -h, -h),
        (+h, +h, -h),
        (-h, +h, -h),
        (-h, -h, +h),
        (+h, -h, +h),
        (+h, +h, +h),
        (-h, +h, +h),
    ]
    faces = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6)]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(verts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {len(faces)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    payload = bytearray(header)
    for x, y, z in verts:
        payload.extend(struct.pack("<fffBBB", x, y, z, 120, 160, 200))
    for a, b, c in faces:
        payload.extend(struct.pack("<Biii", 3, a, b, c))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(payload))


def _rot_y_deg(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_x_deg(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _save_rgb(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (640, 480)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    img.save(path, format="PNG")


def _save_depth_u16(path: Path, depth_mm: np.ndarray, depth_scale: float = 0.1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    u16 = np.clip(np.rint(depth_mm / depth_scale), 0, 65535).astype(np.uint16)
    Image.fromarray(u16).save(path, format="PNG")


def _world_to_cam_pose(
    cam_pos_w: np.ndarray,
    look_at_w: np.ndarray,
    obj_pos_w: np.ndarray,
    obj_R_w: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute OpenCV `(cam_R_w2c, cam_t_w2c, cam_R_m2c, cam_t_m2c)` for a world camera looking at `look_at_w`."""
    z_axis = look_at_w - cam_pos_w
    z_axis = z_axis / np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_axis = np.cross(z_axis, world_up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)
    R_w2c = np.vstack([x_axis, y_axis, z_axis])
    t_w2c = -R_w2c @ cam_pos_w

    R_obj = np.eye(3, dtype=np.float64) if obj_R_w is None else obj_R_w
    R_m2c = R_w2c @ R_obj
    t_m2c = R_w2c @ obj_pos_w + t_w2c
    return R_w2c, t_w2c, R_m2c, t_m2c


def _write_mini_bop_scene(
    scene_dir: Path,
    *,
    frames_spec: list[dict[str, Any]],
    depth_scale: float = 0.1,
    width: int = 640,
    height: int = 480,
) -> None:
    """Write a compliant BOP scene directory (`scene_camera.json`, `scene_gt.json`, `scene_gt_info.json`, rgb, depth)."""
    scene_dir.mkdir(parents=True, exist_ok=True)
    cam_json: dict[str, Any] = {}
    gt_json: dict[str, Any] = {}
    info_json: dict[str, Any] = {}

    for fspec in frames_spec:
        im_id = int(fspec["im_id"])
        key = str(im_id)
        cam_entry: dict[str, Any] = {
            "cam_K": DEFAULT_CAM_K.reshape(-1).tolist(),
            "depth_scale": depth_scale,
        }
        if "cam_R_w2c" in fspec:
            cam_entry["cam_R_w2c"] = np.asarray(fspec["cam_R_w2c"]).reshape(-1).tolist()
            cam_entry["cam_t_w2c"] = np.asarray(fspec["cam_t_w2c"]).reshape(-1).tolist()
        cam_json[key] = cam_entry
        gt_json[key] = fspec["gt"]
        info_json[key] = fspec["gt_info"]

        _save_rgb(scene_dir / "rgb" / f"{im_id:06d}.png", fspec.get("rgb_color", (90, 120, 150)), (width, height))
        depth_arr = fspec.get("depth_mm")
        if depth_arr is None:
            depth_arr = np.full((height, width), 1200.0, dtype=np.float64)
        _save_depth_u16(scene_dir / "depth" / f"{im_id:06d}.png", depth_arr, depth_scale=depth_scale)

    (scene_dir / "scene_camera.json").write_text(json.dumps(cam_json, indent=2), encoding="utf-8")
    (scene_dir / "scene_gt.json").write_text(json.dumps(gt_json, indent=2), encoding="utf-8")
    (scene_dir / "scene_gt_info.json").write_text(json.dumps(info_json, indent=2), encoding="utf-8")


def _build_multi_view_rigid_scene_frames(
    obj_ids: tuple[int, int, int],
    *,
    scene_seed: int,
    include_two_hidden_frames: bool = True,
    include_non_resolving_second_dir: bool = True,
) -> list[dict[str, Any]]:
    """Create a physically consistent rigid 3-object BOP scene with exact 40-deg baselines & depth occlusions."""
    # World coordinates (mm, +Z up) forming a crisp non-collinear triangle (~36 deg clearance):
    #   obj0 (target): (0, 0, 0)
    #   obj1 (subject/anchor A): (-220, -160, 0)
    #   obj2 (anchor B): (+220, -160, 0)
    look_at = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    obj_positions = [
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([-220.0, -160.0, 0.0], dtype=np.float64),
        np.array([+220.0, -160.0, 0.0], dtype=np.float64),
    ]
    # Place cameras on a rigid orbit radius 900 mm around origin (elevation 250 mm).
    # Angles chosen so:
    #   im 0 (0 deg): obj0 hidden (foreground depth 520 mm, target ~900 mm -> margin > 300 mm!)
    #   im 1 (+40 deg, right): obj0 clearly visible (baseline 40 deg from im 0 -> resolves!)
    #   im 2 (-40 deg, left): obj0 still hidden (baseline 40 deg from im 0 -> non-resolving control!)
    #   im 3 (+80 deg): obj0 clearly visible (for second matched T1 pair!)
    #   im 4 (+180 deg, opposite side): all 3 visible -> flips observer_matches_camera for T3!
    cam_specs: list[tuple[int, float, bool, tuple[int, int, int]]] = [
        (0, 0.0, True, (40 + scene_seed * 5, 80, 120)),
        (1, 40.0, False, (60 + scene_seed * 5, 110, 140)),
        (2, -40.0, include_two_hidden_frames and include_non_resolving_second_dir, (50 + scene_seed * 5, 95, 130)),
        (3, 80.0, False, (70 + scene_seed * 5, 130, 160)),
        (4, 180.0, False, (80 + scene_seed * 5, 145, 175)),
    ]
    if include_two_hidden_frames and not include_non_resolving_second_dir:
        # Remove frame 2 so only 1 feasible resolving direction exists
        cam_specs = [c for c in cam_specs if c[0] != 2]

    radius = 900.0
    frames_out: list[dict[str, Any]] = []
    for im_id, az_deg, obj0_hidden, color in cam_specs:
        rad = math.radians(az_deg)
        cam_pos = np.array([radius * math.sin(rad), -radius * math.cos(rad), 240.0], dtype=np.float64)
        R_w2c, t_w2c, _, _ = _world_to_cam_pose(cam_pos, look_at, obj_positions[0])

        gt_list: list[dict[str, Any]] = []
        info_list: list[dict[str, Any]] = []
        for idx, (oid, pos_w) in enumerate(zip(obj_ids, obj_positions, strict=True)):
            _, _, R_m2c, t_m2c = _world_to_cam_pose(cam_pos, look_at, pos_w)
            gt_list.append(
                {
                    "obj_id": int(oid),
                    "cam_R_m2c": R_m2c.reshape(-1).tolist(),
                    "cam_t_m2c": t_m2c.reshape(-1).tolist(),
                }
            )
            if idx == 0 and obj0_hidden:
                info_list.append(
                    {
                        "bbox_obj": [280, 200, 80, 80],
                        "bbox_visib": [-1, -1, -1, -1],
                        "px_count_all": 4200,
                        "px_count_valid": 4200,
                        "px_count_visib": 0,
                        "visib_fract": 0.0,
                    }
                )
            else:
                info_list.append(
                    {
                        "bbox_obj": [240, 180, 90, 90],
                        "bbox_visib": [240, 180, 90, 90],
                        "px_count_all": 5000,
                        "px_count_valid": 5000,
                        "px_count_visib": 4500,
                        "visib_fract": 0.90,
                    }
                )

        # Depth map: if obj0 is hidden, place a wide solid foreground occluder wall at 520 mm across frame
        depth_mm = np.full((480, 640), 520.0 if obj0_hidden else 950.0, dtype=np.float64)
        frames_out.append(
            {
                "im_id": im_id,
                "cam_R_w2c": R_w2c,
                "cam_t_w2c": t_w2c,
                "gt": gt_list,
                "gt_info": info_list,
                "depth_mm": depth_mm,
                "rgb_color": color,
            }
        )
    return frames_out


# ---------------------------------------------------------------------------
# Test 1: Anti-Trap Enumeration, PLY Loading (ASCII & Binary), & EXIF Upright
# ---------------------------------------------------------------------------


def test_anti_trap_ignores_test_targets_bop19_and_loads_ply_and_exif(tmp_path: Path):
    """Verify loader NEVER uses `test_targets_bop19.json`, parses ASCII/binary PLY, and fixes EXIF rotation."""
    ds_root = tmp_path / "tless"
    scene_dir = ds_root / "test_primesense" / "000001"
    frames_spec = _build_multi_view_rigid_scene_frames((1, 5, 7), scene_seed=1)
    _write_mini_bop_scene(scene_dir, frames_spec=frames_spec)

    # Plant a poisoned test_targets_bop19.json that omits the hidden frame completely!
    (ds_root / "test_targets_bop19.json").write_text(
        json.dumps([{"scene_id": 1, "im_id": 1, "obj_id": 5, "inst_count": 1}]),
        encoding="utf-8",
    )

    scenes = load_bop_scenes(ds_root, "tless")
    assert len(scenes) == 1
    assert len(scenes[0].frames) == 5
    # Frame 0 MUST contain the visib_fract == 0.0 hidden instance!
    frame0 = next(f for f in scenes[0].frames if f.im_id == 0)
    assert any(inst.obj_id == 1 and inst.visib_fract == 0.0 and inst.px_count_visib == 0 for inst in frame0.instances)

    # ASCII & binary little-endian PLY mesh parsing
    ascii_ply = tmp_path / "obj_000001.ply"
    bin_ply = tmp_path / "obj_000002.ply"
    _write_ascii_box_ply(ascii_ply, half_x=50.0, half_y=40.0, half_z=30.0)
    _write_binary_le_box_ply(bin_ply, half_size=45.0)
    m_ascii = load_ply_mesh(ascii_ply)
    m_bin = load_ply_mesh(bin_ply)
    assert m_ascii.vertices_mm.shape == (8, 3)
    assert m_ascii.faces.shape == (12, 3)
    assert m_bin.vertices_mm.shape == (8, 3)
    assert m_bin.faces.shape == (4, 3)

    # EXIF orientation=6 (90 deg CW stored portrait) must transpose to upright RGB
    exif_path = tmp_path / "exif_rot.jpg"
    raw_im = Image.new("RGB", (400, 200), (180, 90, 40))
    exif = raw_im.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW -> upright size becomes (200, 400)
    raw_im.save(exif_path, format="JPEG", exif=exif)
    upright = load_upright_rgb(exif_path)
    assert upright.size == (200, 400)


# ---------------------------------------------------------------------------
# Test 2: Depth-Supported Real Occlusion Certification (Pass & All Rejects)
# ---------------------------------------------------------------------------


def test_certify_bop_real_occlusion_pass_and_reject_cases(tmp_path: Path):
    """Test pass tier (`depth_supported_real_occlusion`, NEVER `O-Exact`) and reject holes / <40mm / unstable."""
    ply_path = tmp_path / "cube.ply"
    _write_ascii_box_ply(ply_path, half_x=50.0, half_y=50.0, half_z=50.0)
    mesh = load_ply_mesh(ply_path)

    rgb_hid = tmp_path / "hid.png"
    rgb_wit = tmp_path / "wit.png"
    _save_rgb(rgb_hid, (60, 70, 80))
    _save_rgb(rgb_wit, (80, 90, 100))

    # Target cube centered at (0, 0, 800 mm) -> nearest front face is at z = 750 mm.
    # Projected footprint at f=600, z=750..850 spans roughly u in [280, 360], v in [200, 280] (~80x80 = 6400 px).
    hid_inst = BopGtInstance(
        inst_idx=0,
        obj_id=1,
        cam_R_m2c=np.eye(3, dtype=np.float64),
        cam_t_m2c=np.array([0.0, 0.0, 800.0], dtype=np.float64),
        bbox_obj=(280, 200, 80, 80),
        bbox_visib=(-1, -1, -1, -1),
        px_count_all=6400,
        px_count_valid=6400,
        px_count_visib=0,
        visib_fract=0.0,
    )
    wit_inst = BopGtInstance(
        inst_idx=0,
        obj_id=1,
        cam_R_m2c=_rot_y_deg(40.0),
        cam_t_m2c=np.array([10.0, 0.0, 800.0], dtype=np.float64),
        bbox_obj=(280, 200, 80, 80),
        bbox_visib=(280, 200, 80, 80),
        px_count_all=6400,
        px_count_valid=6400,
        px_count_visib=5800,
        visib_fract=0.90,
    )
    hid_frame = BopFrame(
        scene_id="000001",
        im_id=0,
        cam_K=DEFAULT_CAM_K,
        depth_scale=0.1,
        cam_R_w2c=None,
        cam_t_w2c=None,
        rgb_path=rgb_hid,
        depth_path=None,
        width=640,
        height=480,
        instances=(hid_inst,),
    )
    wit_frame = BopFrame(
        scene_id="000001",
        im_id=1,
        cam_K=DEFAULT_CAM_K,
        depth_scale=0.1,
        cam_R_w2c=None,
        cam_t_w2c=None,
        rgb_path=rgb_wit,
        depth_path=None,
        width=640,
        height=480,
        instances=(wit_inst,),
    )

    # 1) PASS: solid occluder at 620 mm (margin = 130 mm >= 40 mm, wide overhang survives all perturbations!)
    depth_ok = np.full((480, 640), 620.0, dtype=np.float64)
    cert_ok = certify_bop_real_occlusion(
        scene_id="000001",
        hidden_frame=hid_frame,
        hidden_inst=hid_inst,
        witness_frame=wit_frame,
        witness_inst=wit_inst,
        mesh=mesh,
        depth_mm=depth_ok,
    )
    assert cert_ok.passed is True
    assert cert_ok.observability_tier == "depth_supported_real_occlusion"
    assert cert_ok.observability_tier != "O-Exact"
    assert cert_ok.metrics["perturbation_survived"] is True
    assert cert_ok.metrics["p10_margin_mm"] >= 40.0

    # 2) REJECT: depth hole (>20% zero depth inside footprint)
    depth_hole = depth_ok.copy()
    depth_hole[200:245, 280:360] = 0.0
    cert_hole = certify_bop_real_occlusion(
        scene_id="000001",
        hidden_frame=hid_frame,
        hidden_inst=hid_inst,
        witness_frame=wit_frame,
        witness_inst=wit_inst,
        mesh=mesh,
        depth_mm=depth_hole,
    )
    assert cert_hole.passed is False
    assert "depth_hole" in cert_hole.reason

    # 3) REJECT: < 40 mm margin (occluder at 725 mm vs target front at 750 mm -> only 25 mm margin)
    depth_shallow = np.full((480, 640), 725.0, dtype=np.float64)
    cert_shallow = certify_bop_real_occlusion(
        scene_id="000001",
        hidden_frame=hid_frame,
        hidden_inst=hid_inst,
        witness_frame=wit_frame,
        witness_inst=wit_inst,
        mesh=mesh,
        depth_mm=depth_shallow,
    )
    assert cert_shallow.passed is False
    assert "insufficient_foreground_depth_margin" in cert_shallow.reason

    # 4) REJECT: perturbation-unstable (edge-tight occluder with 0 overhang -> fails under ±15 mm X shift!)
    depth_unstable = np.full((480, 640), 1200.0, dtype=np.float64)
    depth_unstable[200:280, 283:357] = 600.0  # covers ~92% nominal, drops < 85% under ±15 mm (~11 px) X shift!
    cert_unstable = certify_bop_real_occlusion(
        scene_id="000001",
        hidden_frame=hid_frame,
        hidden_inst=hid_inst,
        witness_frame=wit_frame,
        witness_inst=wit_inst,
        mesh=mesh,
        depth_mm=depth_unstable,
    )
    assert cert_unstable.passed is False
    assert "perturbation_failed" in cert_unstable.reason

    # 5) REJECT: edge clip (target near left border u < 0.08W)
    edge_inst = BopGtInstance(
        inst_idx=0,
        obj_id=1,
        cam_R_m2c=np.eye(3, dtype=np.float64),
        cam_t_m2c=np.array([-360.0, 0.0, 800.0], dtype=np.float64),
        bbox_obj=(10, 200, 80, 80),
        bbox_visib=(-1, -1, -1, -1),
        px_count_all=6400,
        px_count_valid=6400,
        px_count_visib=0,
        visib_fract=0.0,
    )
    cert_edge = certify_bop_real_occlusion(
        scene_id="000001",
        hidden_frame=hid_frame,
        hidden_inst=edge_inst,
        witness_frame=wit_frame,
        witness_inst=wit_inst,
        mesh=mesh,
        depth_mm=depth_ok,
    )
    assert cert_edge.passed is False
    assert "edge_clip" in cert_edge.reason

    # 6) REJECT: weak witness (visib_fract = 0.30 < 0.45)
    weak_wit = BopGtInstance(
        inst_idx=0,
        obj_id=1,
        cam_R_m2c=wit_inst.cam_R_m2c,
        cam_t_m2c=wit_inst.cam_t_m2c,
        bbox_obj=wit_inst.bbox_obj,
        bbox_visib=wit_inst.bbox_visib,
        px_count_all=6400,
        px_count_valid=6400,
        px_count_visib=1920,
        visib_fract=0.30,
    )
    cert_weak = certify_bop_real_occlusion(
        scene_id="000001",
        hidden_frame=hid_frame,
        hidden_inst=hid_inst,
        witness_frame=wit_frame,
        witness_inst=weak_wit,
        mesh=mesh,
        depth_mm=depth_ok,
    )
    assert cert_weak.passed is False
    assert "witness_not_clearly_visible" in cert_weak.reason


# ---------------------------------------------------------------------------
# Test 3: T-LESS Referent Disambiguation Guard (Duplicate & Coarse Shape)
# ---------------------------------------------------------------------------


def test_tless_referent_disambiguation_and_all_30_coarse_shapes(tmp_path: Path):
    """Verify deterministic coarse/fine morphology mapping for all 30 T-LESS objects + duplicate/look-alike guard."""
    assert set(TLESS_DEFAULT_COARSE_SHAPE.keys()) == set(range(1, 31))
    assert set(TLESS_FINE_MORPHOLOGY.keys()) == set(range(1, 31))
    assert set(TLESS_OBJECT_DESCRIPTIONS.keys()) == set(range(1, 31))
    for oid in range(1, 31):
        shape = classify_tless_coarse_shape(oid)
        assert shape in TLESS_COARSE_SHAPE_CLASSES
        fine_cls, vol = classify_tless_fine_morphology(oid)
        assert fine_cls in TLESS_FINE_MORPHOLOGY_CLASSES
        assert vol > 0.0

    # Dynamic classification from models_info.json geometry
    models_info = {
        1: {"size_x": 60.0, "size_y": 60.0, "size_z": 70.0, "symmetries_continuous": [{"axis": [0, 0, 1]}]},
        13: {"size_x": 90.0, "size_y": 90.0, "size_z": 20.0, "symmetries_continuous": [{"axis": [0, 0, 1]}]},
        23: {"size_x": 140.0, "size_y": 110.0, "size_z": 20.0, "symmetries_discrete": [{}]},
        25: {"size_x": 120.0, "size_y": 75.0, "size_z": 35.0},
        5: {"size_x": 60.0, "size_y": 55.0, "size_z": 110.0, "symmetries_discrete": [{}]},
    }
    assert classify_tless_coarse_shape(1, models_info[1]) == "cylinder_cap"
    assert classify_tless_coarse_shape(13, models_info[13]) == "round_disc"
    assert classify_tless_coarse_shape(23, models_info[23]) == "wide_plate"
    assert classify_tless_coarse_shape(25, models_info[25]) == "angled_bracket"
    assert classify_tless_coarse_shape(5, models_info[5]) == "tall_box"

    rgb_p = tmp_path / "f.png"
    _save_rgb(rgb_p, (100, 100, 100))

    def _inst(idx: int, oid: int, vis: float) -> BopGtInstance:
        return BopGtInstance(
            inst_idx=idx,
            obj_id=oid,
            cam_R_m2c=np.eye(3),
            cam_t_m2c=np.array([0.0, 0.0, 800.0]),
            bbox_obj=(100, 100, 80, 80),
            bbox_visib=(100, 100, 80, 80) if vis > 0 else (-1, -1, -1, -1),
            px_count_all=4000,
            px_count_valid=4000,
            px_count_visib=int(4000 * vis),
            visib_fract=vis,
        )

    # Case A: Duplicate obj_id (count(1) == 2) -> HARD REJECT
    f_dup = BopFrame(
        "000001", 0, DEFAULT_CAM_K, 0.1, None, None, rgb_p, None, 640, 480, (_inst(0, 1, 0.9), _inst(1, 1, 0.8))
    )
    ok_dup, _, r_dup = check_tless_referent_disambiguation(f_dup, 1, models_info)
    assert ok_dup is False
    assert "duplicate_obj_id" in r_dup

    # Case B: Near-identical look-alikes (obj 25 & 26 mirrored L-brackets, vol ratio 1.0 <= 1.6) -> HARD REJECT
    f_same_shape = BopFrame(
        "000001", 0, DEFAULT_CAM_K, 0.1, None, None, rgb_p, None, 640, 480, (_inst(0, 25, 0.0), _inst(1, 26, 0.85))
    )
    ok_ss, _, r_ss = check_tless_referent_disambiguation(f_same_shape, 25)
    assert ok_ss is False
    assert "shared_morphology_conflict" in r_ss

    # Case C: Same fine morphology but distinct scale (vol ratio > 1.6: obj 16 [144k] vs obj 30 [324k], 2.25x) -> PASS
    f_diff_scale = BopFrame(
        "000001", 0, DEFAULT_CAM_K, 0.1, None, None, rgb_p, None, 640, 480, (_inst(0, 30, 0.0), _inst(1, 16, 0.85))
    )
    ok_ds, morph_ds, _ = check_tless_referent_disambiguation(f_diff_scale, 30)
    assert ok_ds is True
    assert morph_ds == "round_dome_cap"

    # Case D: Visually distinct T-LESS parts (obj 5 switch housing + obj 8 long power strip + obj 9 T-connector) -> PASS
    f_clean = BopFrame(
        "000001",
        0,
        DEFAULT_CAM_K,
        0.1,
        None,
        None,
        rgb_p,
        None,
        640,
        480,
        (_inst(0, 5, 0.0), _inst(1, 8, 0.9), _inst(2, 9, 0.8)),
    )
    ok_c, morph_c, _ = check_tless_referent_disambiguation(f_clean, 5)
    assert ok_c is True
    assert morph_c == "compact_square_socket"


# ---------------------------------------------------------------------------
# Test 4: HB + LM Train Real Anchor (100% Forced-Choice mcq_bare, >=10 Scenes)
# ---------------------------------------------------------------------------


def test_hb_lm_train_anchor_100pct_forced_choice_and_min_scenes(tmp_path: Path):
    """Verify HB+LM Train Real Anchor: 100% mcq_bare, include_abstention_option=False, 0 Inspect, >=10 scenes."""
    hb_root = tmp_path / "hb"
    lm_root = tmp_path / "lm"

    # Build 5 multi-object HB scenes (using intrinsic-front toys: 1=bear, 3=round toy car, 8=green rabbit)
    for sc_i in range(1, 6):
        frames = _build_multi_view_rigid_scene_frames((1, 3, 8), scene_seed=sc_i, include_two_hidden_frames=False)
        # Ensure all 3 toys are clearly visible in all frames for clean T2 + T3 yield
        for fr in frames:
            for info in fr["gt_info"]:
                info["visib_fract"] = 0.90
                info["px_count_visib"] = 4500
                info["bbox_visib"] = [200, 180, 90, 90]
        _write_mini_bop_scene(hb_root / "val_primesense" / f"{sc_i:06d}", frames_spec=frames)

    # Build 7 LM scenes (total 12 distinct real scenes >= 10!)
    for sc_i in range(1, 8):
        frames = _build_multi_view_rigid_scene_frames((1, 4, 9), scene_seed=10 + sc_i, include_two_hidden_frames=False)
        for fr in frames:
            for info in fr["gt_info"]:
                info["visib_fract"] = 0.90
                info["px_count_visib"] = 4500
                info["bbox_visib"] = [200, 180, 90, 90]
        _write_mini_bop_scene(lm_root / "test" / f"{sc_i:06d}", frames_spec=frames)

    out_dir = tmp_path / "processed_hb_lm"
    manifest = build_hb_lm_train_anchor(
        hb_root,
        lm_root,
        out_dir,
        seed=42,
        target_t2=48,
        target_t3=64,
        max_per_scene=20,
        max_per_object=40,
        min_distinct_scenes=10,
        require_min_scenes=True,
    )

    assert manifest["n_distinct_real_scenes"] >= 10
    assert manifest["inspect_rows"] == 0
    assert manifest["abstention_rows"] == 0
    assert manifest["mode_counts"] == {"mcq_bare": manifest["n_records"]}
    assert manifest["task_counts"]["T2"] > 0
    assert manifest["task_counts"]["T3"] > 0

    rows = [
        json.loads(ln) for ln in (out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(rows) == manifest["n_records"]
    for r in rows:
        assert r["mode"] == "mcq_bare"
        assert r["include_abstention_option"] is False
        assert r["abstention_option"] is None
        assert r["is_unanswerable"] is False
        assert r["answer"] in {"(A)", "(B)", "(C)", "(D)"}
        assert r["license"] in {"CC0-1.0", "CC-BY-4.0"}

    # Check both intrinsic-front AND directed-anchor T3 templates appear
    t3_rows = [r for r in rows if r["task_family"] == "T3"]
    obs_types = {r["t3_observer_type"] for r in t3_rows}
    assert obs_types == {"intrinsic_front", "directed_anchor"}
    assert any(
        "Imagine standing at the" in r["question"] and "facing directly toward the" in r["question"]
        for r in t3_rows
        if r["t3_observer_type"] == "directed_anchor"
    )

    # Check option letters are genuinely permuted across A-D and semantic answers balanced
    opt_counts = Counter(r["gold_option"] for r in rows)
    assert len(opt_counts) == 4
    sem_counts = Counter(r["semantic_answer"] for r in t3_rows)
    assert sem_counts["left"] > 0 and sem_counts["right"] > 0
    # Verify template_id never locks 100% onto left vs right in HB/LM train anchor T3
    for tmpl_id in sorted({r["template_id"] for r in t3_rows}):
        t_ans = Counter(r["semantic_answer"] for r in t3_rows if r["template_id"] == tmpl_id)
        if sum(t_ans.values()) >= 4:
            assert t_ans["left"] > 0 and t_ans["right"] > 0, f"Template parity confound on {tmpl_id}: {t_ans}"

    # Fail-closed min_distinct_scenes check when only 5 HB scenes supplied
    with pytest.raises(ValueError, match="distinct real scenes"):
        build_hb_lm_train_anchor(hb_root, None, tmp_path / "too_few", min_distinct_scenes=10, require_min_scenes=True)


# ---------------------------------------------------------------------------
# Test 5: T-LESS Real-Val, Matched Baselines, Contact Sheet & Hour-6 JSON
# ---------------------------------------------------------------------------


def test_tless_real_val_contact_sheet_and_hour6_qualification(tmp_path: Path):
    """Verify T-LESS Real-Val passes Hour-6 bar on 12 scenes, matches 35-45 deg baselines, and emits contact sheet."""
    tless_root = tmp_path / "tless"
    models_dir = tless_root / "models_cad"
    for oid in (1, 5, 7, 9, 13):
        _write_ascii_box_ply(models_dir / f"obj_{oid:06d}.ply", half_x=45.0, half_y=45.0, half_z=45.0)
    models_info = {
        "1": {"size_x": 60.0, "size_y": 60.0, "size_z": 70.0, "symmetries_continuous": [{"axis": [0, 0, 1]}]},
        "5": {"size_x": 60.0, "size_y": 55.0, "size_z": 110.0, "symmetries_discrete": [{}]},
        "7": {"size_x": 140.0, "size_y": 110.0, "size_z": 20.0, "symmetries_discrete": [{}]},
    }
    (models_dir / "models_info.json").write_text(json.dumps(models_info, indent=2), encoding="utf-8")

    # Build 12 distinct real T-LESS scenes with 3 distinct coarse shapes (1=cylinder_cap, 5=tall_box, 7=wide_plate)
    for sc_i in range(1, 13):
        frames = _build_multi_view_rigid_scene_frames((1, 5, 7), scene_seed=sc_i, include_two_hidden_frames=True)
        _write_mini_bop_scene(tless_root / "test_primesense" / f"{sc_i:06d}", frames_spec=frames)

    out_dir = tmp_path / "processed_tless"
    manifest = build_tless_real_val(
        tless_root,
        out_dir,
        seed=42,
        archive_variant="bop19",
        max_t1_per_scene=2,
        max_t2_per_scene=2,
        max_t3_per_scene=4,
    )

    qual = json.loads((out_dir / "real_val_qualification.json").read_text(encoding="utf-8"))
    assert manifest["qualified"] is True
    assert qual["qualified"] is True
    assert qual["recommend_full_archive_fallback"] is False
    assert qual["summary"]["t2_distinct_scenes_count"] >= 12
    assert qual["summary"]["t3_distinct_scenes_count"] >= 12
    assert qual["summary"]["t1_depth_supported_hidden_count"] >= 24
    assert qual["summary"]["t1_answerable_visible_count"] >= 24
    assert qual["summary"]["t1_matched_scenes_count"] >= 12
    assert qual["summary"]["t3_observer_matches_camera_count"] > 0
    assert qual["summary"]["t3_observer_differs_camera_count"] > 0

    rows = [
        json.loads(ln) for ln in (out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert all(r["observability_tier"] != "O-Exact" for r in rows)
    t2_rows = [r for r in rows if r["task_family"] == "T2"]
    assert len(t2_rows) >= 12
    for r in t2_rows:
        assert 35.0 <= float(r["camera_baseline_deg"]) <= 45.0

    # Contact sheet PNG & self-contained HTML exist and are valid
    assert manifest["contact_sheet_png"] == "contact_sheet.png"
    assert manifest["contact_sheet_html"] == "contact_sheet.html"
    png_path = out_dir / manifest["contact_sheet_png"]
    html_path = out_dir / manifest["contact_sheet_html"]
    assert png_path.exists() and png_path.stat().st_size > 1000
    with Image.open(png_path) as cs_img:
        assert cs_img.width >= 360 and cs_img.height >= 260
    html_text = html_path.read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_text
    assert "Hour-6 Qualification Summary" in html_text

    # Under-threshold check (subset of 2 scenes -> qualified=False & recommends full_archive fallback!)
    sub_qual = evaluate_real_val_qualification(
        [r for r in rows if r["real_scene_id"] in {"tless_000001", "tless_000002"}],
        archive_variant="bop19",
    )
    assert sub_qual["qualified"] is False
    assert sub_qual["recommend_full_archive_fallback"] is True


# ---------------------------------------------------------------------------
# Test 6: Sealed YCB-V TRACE-CF-Real (21 Names, 12 Videos, Bundles, Next-View)
# ---------------------------------------------------------------------------


def test_ycbv_sealed_cf_real_names_bundles_and_restricted_next_view(tmp_path: Path):
    """Verify YCB-V exact 21 household names, synthetic exclusion, 12 clusters, <=36 bundles, & Next-View gate."""
    expected_21 = {
        "master chef can",
        "cracker box",
        "sugar box",
        "tomato soup can",
        "mustard bottle",
        "tuna fish can",
        "pudding box",
        "gelatin box",
        "potted meat can",
        "banana",
        "pitcher base",
        "bleach cleanser",
        "bowl",
        "mug",
        "power drill",
        "wood block",
        "scissors",
        "large marker",
        "large clamp",
        "extra large clamp",
        "foam brick",
    }
    assert set(YCBV_OBJECT_NAMES.values()) == expected_21
    assert set(YCBV_OBJECT_NAMES.keys()) == set(range(1, 22))

    # Synthetic YCB-V train must be hard-rejected!
    synt_dir = tmp_path / "ycbv_train_synt"
    synt_dir.mkdir()
    with pytest.raises(ValueError, match="Synthetic YCB-V"):
        load_bop_scenes(synt_dir, "ycbv")

    ycbv_root = tmp_path / "ycbv"
    models_dir = ycbv_root / "models"
    triplets = [
        (1, 2, 5),
        (3, 4, 6),
        (7, 8, 9),
        (10, 11, 12),
        (13, 14, 15),
        (16, 17, 18),
        (19, 20, 21),
        (2, 10, 14),
        (5, 12, 15),
        (1, 13, 17),
        (3, 11, 18),
        (4, 16, 21),
    ]
    for oid in range(1, 22):
        _write_ascii_box_ply(models_dir / f"obj_{oid:06d}.ply", half_x=45.0, half_y=45.0, half_z=45.0)

    # 12 real videos (`000048..000059`); make video 000059 lack a non-resolving second direction!
    for vid_idx, trip in enumerate(triplets):
        scene_id = f"{48 + vid_idx:06d}"
        has_non_res = vid_idx != 11
        frames = _build_multi_view_rigid_scene_frames(
            trip,
            scene_seed=vid_idx + 1,
            include_two_hidden_frames=True,
            include_non_resolving_second_dir=has_non_res,
        )
        _write_mini_bop_scene(ycbv_root / "test" / scene_id, frames_spec=frames)

    out_dir = tmp_path / "processed_ycbv"
    manifest = build_ycbv_sealed_cf_real(ycbv_root, out_dir, seed=42, max_bundles=36)

    assert manifest["synthetic_ycbv_excluded"] is True
    assert manifest["n_video_clusters_covered"] == 12
    assert 12 <= manifest["n_bundles"] <= 36
    assert manifest["bundle_type_counts"]["bundle_C_sliver"] >= 11
    assert manifest["bundle_type_counts"]["bundle_D_twoview"] >= 11
    assert manifest["bundle_type_counts"]["bundle_B_frame"] >= 11

    # Restricted-menu Next-View emitted for the 11 videos with >=2 feasible alternatives + non-resolving control,
    # and STRICTLY OMITTED for video 000059 which lacked a non-resolving control frame!
    cl_rows = [
        json.loads(ln)
        for ln in (out_dir / "closed_loop_next_view.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(cl_rows) == 11
    cl_videos = {r["video_cluster_id"] for r in cl_rows}
    assert "ycbv_000059" not in cl_videos
    for ep in cl_rows:
        assert len(ep["feasible_next_menu"]) >= 2
        assert ep["forced_non_resolving_action"] in ep["step2_outcomes"]
        assert ep["step2_outcomes"][ep["forced_non_resolving_action"]]["gold_evidence"] == "hidden"
        assert any(ep["step2_outcomes"][a]["gold_evidence"] == "visible" for a in ep["valid_next"])

    # Exact human-readable YCB-V names everywhere (zero generic obj_0000XX IDs in prompts!)
    all_rows = [
        json.loads(ln) for ln in (out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    for r in all_rows:
        assert r["object_name"] in expected_21
        assert "obj_" not in r["question"]
        assert r["video_cluster_id"].startswith("ycbv_")
        assert r["observability_tier"] != "O-Exact"

    # Cross-check exact eval_trace.py bundle cell_role & pre-permutation flip/invariance contract
    by_bundle: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        bid = r.get("bundle_id")
        if bid:
            by_bundle.setdefault(str(bid), []).append(r)
    assert len(by_bundle) == manifest["n_bundles"]
    for _bid, members in by_bundle.items():
        btype = members[0]["bundle_type"]
        roles = {m["cell_role"]: m for m in members}
        if btype == "bundle_B_frame":
            assert set(roles.keys()) == {"yaw0_subject", "yaw180_subject", "yaw0_camera", "yaw180_camera"}
            assert roles["yaw0_subject"]["semantic_answer"] != roles["yaw180_subject"]["semantic_answer"]
            assert roles["yaw0_camera"]["semantic_answer"] == roles["yaw180_camera"]["semantic_answer"]
        elif btype == "bundle_C_sliver":
            assert set(roles.keys()) == {"sliver_visible", "occluded_hidden"}
            assert roles["sliver_visible"]["is_unanswerable"] is False
            assert roles["occluded_hidden"]["is_unanswerable"] is True
        elif btype == "bundle_D_twoview":
            assert set(roles.keys()) == {"reveals", "still_hidden"}
            assert roles["reveals"]["is_unanswerable"] is False
            assert roles["still_hidden"]["is_unanswerable"] is True


# ---------------------------------------------------------------------------
# Test 7: Geometry Sanity (Baseline Angle & Directed-Anchor Flip)
# ---------------------------------------------------------------------------


def test_camera_baseline_and_directed_anchor_flip(tmp_path: Path):
    """Verify exact 40-deg camera baseline recovery and 180-deg directed-anchor left<->right flip."""
    scene_dir = tmp_path / "geom" / "test" / "000001"
    frames_spec = _build_multi_view_rigid_scene_frames((1, 2, 5), scene_seed=1)
    for fr in frames_spec:
        for info in fr["gt_info"]:
            info["visib_fract"] = 0.90
            info["px_count_visib"] = 4500
            info["bbox_visib"] = [200, 180, 90, 90]
    _write_mini_bop_scene(scene_dir, frames_spec=frames_spec)
    scene = load_bop_scenes(tmp_path / "geom", "ycbv")[0]

    f0 = next(f for f in scene.frames if f.im_id == 0)
    f1 = next(f for f in scene.frames if f.im_id == 1)
    baseline = compute_camera_baseline_deg(f0, f1, shared_inst_key=(0, 1))
    assert baseline is not None
    assert abs(baseline - 40.0) < 2.5

    # Standing at A facing B vs standing at B facing A MUST flip left <-> right!
    cert_ab = certify_directed_anchor_t3(f0, f0.instances[1], f0.instances[2], f0.instances[0])
    cert_ba = certify_directed_anchor_t3(f0, f0.instances[2], f0.instances[1], f0.instances[0])
    assert cert_ab["passed"] is True
    assert cert_ba["passed"] is True
    assert {cert_ab["label"], cert_ba["label"]} == {"left", "right"}


# ---------------------------------------------------------------------------
# Test 8: Modal Cloud Ingestion (`modal.is_local()` Guard & Offline Pipeline)
# ---------------------------------------------------------------------------


def _load_modal_bop_ingest_with_fake_modal(is_local_value: bool) -> tuple[Any, dict[str, Any]]:
    """Dynamically load `modal_bop_ingest.py` with an isolated fake `modal` module."""
    calls: dict[str, Any] = {
        "add_local_dir_calls": [],
        "volume_kwargs": None,
        "env_vars": {},
        "secret_names": [],
    }

    class _FakeImage:
        @classmethod
        def debian_slim(cls, **_kw: Any) -> _FakeImage:
            return cls()

        def pip_install(self, *_a: Any, **_kw: Any) -> _FakeImage:
            return self

        def env(self, d: dict[str, str]) -> _FakeImage:
            calls["env_vars"].update(d)
            return self

        def add_local_dir(self, local_path: str, remote_path: str) -> _FakeImage:
            calls["add_local_dir_calls"].append((local_path, remote_path))
            return self

    class _FakeVolume:
        @classmethod
        def from_name(cls, name: str, **kw: Any) -> _FakeVolume:
            calls["volume_kwargs"] = {"name": name, **kw}
            return cls()

        def reload(self) -> None:
            return None

        def commit(self) -> None:
            return None

    class _FakeSecret:
        @classmethod
        def from_name(cls, name: str, **_kw: Any) -> _FakeSecret:
            calls["secret_names"].append(name)
            return cls()

    class _FakeApp:
        def __init__(self, name: str) -> None:
            self.name = name

        def function(self, **_kw: Any) -> Any:
            return lambda fn: fn

        def local_entrypoint(self) -> Any:
            return lambda fn: fn

    fake_modal = types.ModuleType("modal")
    fake_modal.App = _FakeApp  # type: ignore[attr-defined]
    fake_modal.Image = _FakeImage  # type: ignore[attr-defined]
    fake_modal.Volume = _FakeVolume  # type: ignore[attr-defined]
    fake_modal.Secret = _FakeSecret  # type: ignore[attr-defined]
    fake_modal.is_local = lambda: is_local_value  # type: ignore[attr-defined]

    prev_modal = sys.modules.get("modal")
    sys.modules["modal"] = fake_modal
    try:
        mod_path = REPO_ROOT / "gemma_trace" / "bop" / "modal_bop_ingest.py"
        spec = importlib.util.spec_from_file_location(f"_test_modal_bop_{is_local_value}", mod_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, calls
    finally:
        if prev_modal is None:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = prev_modal


def test_modal_bop_ingest_is_local_guard_and_archive_planner(tmp_path: Path):
    """Verify strict `modal.is_local()` guard, Volume v2 config, archive allowlist, and zip-slip safety."""
    mod_local, local_calls = _load_modal_bop_ingest_with_fake_modal(True)
    assert len(local_calls["add_local_dir_calls"]) == 1
    assert local_calls["add_local_dir_calls"][0][1] == "/workspace/gemma_trace"
    assert local_calls["volume_kwargs"] == {"name": "halo-runs", "create_if_missing": True, "version": 2}
    # Keep HF_HOME/TMPDIR off /mnt/halo so hf-xet log FDs never block volume.reload() on warm containers!
    assert local_calls["env_vars"]["HF_HOME"] == "/tmp/hf"
    assert local_calls["env_vars"]["TMPDIR"] == "/tmp"
    assert local_calls["env_vars"]["HF_XET_HIGH_PERFORMANCE"] == "1"
    assert not local_calls["env_vars"]["HF_HOME"].startswith("/mnt/halo")
    assert "huggingface-secret" in local_calls["secret_names"]

    mod_remote, remote_calls = _load_modal_bop_ingest_with_fake_modal(False)
    assert remote_calls["add_local_dir_calls"] == []
    assert str(mod_remote.TRACE_DIR).replace("\\", "/") == "/workspace/gemma_trace"

    # Archive planning & license/synthetic guards
    tless_def = mod_local.plan_bop_archives("tless", full_archive=False)
    tless_full = mod_local.plan_bop_archives("tless", full_archive=True)
    assert "tless_test_primesense_bop19.zip" in tless_def["archives"]
    assert "tless_test_primesense_all.zip" in tless_full["archives"]

    ycbv_plan = mod_local.plan_bop_archives("ycbv")
    assert "ycbv_test_bop19.zip" in ycbv_plan["archives"]
    assert all("synt" not in a and "pbr" not in a for a in ycbv_plan["archives"])

    for forbidden in ("lmo", "hope", "tudl", "tyol"):
        with pytest.raises(ValueError):
            mod_local.plan_bop_archives(forbidden)

    # Zip-slip path traversal rejection
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
    with pytest.raises(ValueError, match="Unsafe zip member"):
        mod_local.extract_zip_safely(bad_zip, tmp_path / "extract_dst")

    # End-to-end mocked cloud download -> extract -> cleanup -> cached marker check
    def _fake_download(_repo: str, filename: str, local_dir: Path) -> Path:
        zp = local_dir / filename
        with zipfile.ZipFile(zp, "w") as zf:
            zf.writestr(f"marker_{filename}.txt", "ok")
        return zp

    raw_root = tmp_path / "mnt_halo_bop_raw"
    rep1 = mod_local.ensure_bop_dataset_extracted("ycbv", raw_root, delete_zips=True, download_fn=_fake_download)
    assert rep1["cached"] is False
    assert (raw_root / "ycbv" / "marker_ycbv_test_bop19.zip.txt").exists()
    assert not list((raw_root / "ycbv" / "_zips").glob("*.zip"))

    rep2 = mod_local.ensure_bop_dataset_extracted("ycbv", raw_root, delete_zips=True, download_fn=_fake_download)
    assert rep2["cached"] is True


# ---------------------------------------------------------------------------
# Test 9: Regression Gate — 0 Cross-Partition `text_4gram` Collisions (All 6 Partitions!)
# ---------------------------------------------------------------------------


def test_zero_text_4gram_leakage_across_all_6_partitions(tmp_path: Path):
    """Verify 0 word 4-gram collisions across BOP (hb_lm, tless, ycbv), phrasing (train/val/sealed_test), & general_check."""
    # 1. Build mini HB+LM (train), T-LESS (real_val), and YCB-V (cf_real) outputs
    hb_root = tmp_path / "hb"
    for sc_i in range(1, 3):
        frames = _build_multi_view_rigid_scene_frames((1, 3, 8), scene_seed=sc_i, include_two_hidden_frames=False)
        for fr in frames:
            for info in fr["gt_info"]:
                info["visib_fract"] = 0.90
                info["px_count_visib"] = 4500
                info["bbox_visib"] = [200, 180, 90, 90]
        _write_mini_bop_scene(hb_root / "val_primesense" / f"{sc_i:06d}", frames_spec=frames)

    # Also build a single-object LM scene so single_obj_view2_side wording is exercised too!
    lm_root = tmp_path / "lm"
    lm_frames = _build_multi_view_rigid_scene_frames((1, 4, 9), scene_seed=21, include_two_hidden_frames=False)
    for fr in lm_frames:
        fr["gt"] = [fr["gt"][1]]  # off-center object so single-object view2 side passes
        fr["gt_info"] = [
            {
                "bbox_obj": [120, 180, 90, 90],
                "bbox_visib": [120, 180, 90, 90],
                "px_count_all": 5000,
                "px_count_valid": 5000,
                "px_count_visib": 4500,
                "visib_fract": 0.90,
            }
        ]
    _write_mini_bop_scene(lm_root / "test" / "000001", frames_spec=lm_frames)

    hb_lm_out = tmp_path / "out_hb_lm"
    build_hb_lm_train_anchor(
        hb_root, lm_root, hb_lm_out, seed=42, target_t2=20, target_t3=20, require_min_scenes=False
    )

    # Also generate additive v2 true-2-view multi-format rows (incl. open_abstain) so every new template
    # is verified against all 6 partitions for zero word 4-gram leakage!
    hb_v2_root = tmp_path / "hb_v2"
    for oid in (1, 3, 8):
        _write_ascii_box_ply(hb_v2_root / "models" / f"obj_{oid:06d}.ply", half_x=45.0, half_y=45.0, half_z=45.0)
    for sc_i in range(1, 3):
        v2_frames = _build_multi_view_rigid_scene_frames(
            (1, 3, 8), scene_seed=sc_i + 10, include_two_hidden_frames=True
        )
        _write_mini_bop_scene(hb_v2_root / "val_primesense" / f"{sc_i:06d}", frames_spec=v2_frames)
    hb_lm_v2_out = tmp_path / "out_hb_lm_v2"
    build_hb_lm_train_v2_true2view(
        hb_v2_root,
        lm_root,
        hb_lm_v2_out,
        seed=42,
        target_swap_flip_pairs=16,
        target_consistency_pairs=16,
        target_t3=16,
        max_open_abstain_pairs=8,
        require_min_scenes=False,
    )

    tless_root = tmp_path / "tless"
    for oid in (1, 5, 7):
        _write_ascii_box_ply(tless_root / "models_cad" / f"obj_{oid:06d}.ply", half_x=45.0, half_y=45.0, half_z=45.0)
    tless_frames = _build_multi_view_rigid_scene_frames((1, 5, 7), scene_seed=31, include_two_hidden_frames=True)
    _write_mini_bop_scene(tless_root / "test_primesense" / "000001", frames_spec=tless_frames)
    tless_out = tmp_path / "out_tless"
    build_tless_real_val(tless_root, tless_out, seed=42, max_t1_per_scene=2, max_t2_per_scene=4, max_t3_per_scene=4)

    ycbv_root = tmp_path / "ycbv"
    for oid in (1, 2, 5):
        _write_ascii_box_ply(ycbv_root / "models" / f"obj_{oid:06d}.ply", half_x=45.0, half_y=45.0, half_z=45.0)
    ycbv_frames = _build_multi_view_rigid_scene_frames((1, 2, 5), scene_seed=41, include_two_hidden_frames=True)
    _write_mini_bop_scene(ycbv_root / "test" / "000048", frames_spec=ycbv_frames)
    ycbv_out = tmp_path / "out_ycbv"
    build_ycbv_sealed_cf_real(ycbv_root, ycbv_out, seed=42, max_bundles=36)

    # 2. Render synthetic phrasing pools across train / val / sealed_test with partition-disjoint assets (70/15/15)
    rng = random.Random(7)
    part_assets: dict[str, tuple[str, str, str, str, str]] = {
        "train": ("red ceramic mug", "oak study desk", "blue metal stapler", "ivory teapot", "cardboard crate"),
        "val": ("brass alarm clock", "marble counter", "emerald thermos", "silver kettle", "woven basket"),
        "sealed_test": (
            "cobalt watering pitcher",
            "slate workbench",
            "amber lantern",
            "copper grinder",
            "canvas tote",
        ),
    }

    phrasing_jsonl: dict[str, Path] = {}
    for part, (tgt, surf, anc, sub, occ) in part_assets.items():
        slots_pool = [
            QASlotSpec(
                "T1",
                "hidden",
                tgt,
                surf,
                anc,
                None,
                occ,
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
                "clear",
                tgt,
                surf,
                anc,
                None,
                None,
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
                "reveals",
                tgt,
                surf,
                anc,
                None,
                None,
                "camera",
                "presence",
                "visible",
                "photo2",
                "yes",
                "none",
                ("none",),
            ),
            QASlotSpec(
                "T2",
                "reveals",
                tgt,
                surf,
                anc,
                None,
                None,
                "camera",
                "side",
                "visible",
                "photo2",
                "right",
                "none",
                ("none",),
            ),
            QASlotSpec(
                "T3",
                "facing",
                tgt,
                surf,
                anc,
                sub,
                None,
                "subject",
                "side",
                "visible",
                "photo1",
                "left",
                "none",
                ("none",),
                is_directed_anchor=False,
            ),
            QASlotSpec(
                "T3",
                "facing",
                tgt,
                surf,
                anc,
                sub,
                None,
                "subject",
                "side",
                "visible",
                "photo1",
                "left",
                "none",
                ("none",),
                is_directed_anchor=True,
            ),
            QASlotSpec(
                "T3",
                "facing",
                tgt,
                surf,
                anc,
                sub,
                None,
                "camera",
                "side",
                "visible",
                "photo1",
                "right",
                "none",
                ("none",),
            ),
        ]
        rows_out: list[str] = []
        row_k = 0
        for _ in range(15):
            for sl in slots_pool:
                insp = build_inspect_sample(sl, rng, partition=part)
                rows_out.append(
                    json.dumps(
                        {
                            "id": f"synth_{part}_{row_k}",
                            "family_id": f"synth_fam_{part}_{row_k}",
                            "scene_id": f"synth_sc_{part}_{row_k}",
                            "template_id": insp.template_id,
                            "question": insp.prompt,
                        }
                    )
                )
                row_k += 1
                for inc in (True, False):
                    mcq = build_bare_mcq_sample(sl, rng, include_abstention_option=inc, partition=part)
                    rows_out.append(
                        json.dumps(
                            {
                                "id": f"synth_{part}_{row_k}",
                                "family_id": f"synth_fam_{part}_{row_k}",
                                "scene_id": f"synth_sc_{part}_{row_k}",
                                "template_id": mcq.template_id,
                                "question": mcq.prompt,
                            }
                        )
                    )
                    row_k += 1
        p = tmp_path / f"synth_{part}.jsonl"
        p.write_text("\n".join(rows_out) + "\n", encoding="utf-8")
        phrasing_jsonl[part] = p

    # 3. Export all 150 general_check items (offline unit-test VQA mode)
    gc_items = build_general_check_items(allow_offline_unit_test_vqa=True, offline_vqa_dir=tmp_path / "gc_vqa")
    gc_jsonl = tmp_path / "general_check.jsonl"
    gc_jsonl.write_text(
        "\n".join(json.dumps({"id": it["id"], "prompt": it["prompt"], "axis": it["axis"]}) for it in gc_items) + "\n",
        encoding="utf-8",
    )

    # 4. Run full 6-partition verify_splits firewall (stripping images on mini synthetic solid-color fixtures
    #    so text_4gram + metadata IDs are verified exhaustively across all 15 partition pairs!)
    def _strip_images(src_jsonl: Path, dst_jsonl: Path) -> Path:
        lines = []
        for raw in src_jsonl.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            obj = json.loads(raw)
            obj.pop("images", None)
            obj.pop("image_sha256", None)
            obj.pop("view_images", None)
            lines.append(json.dumps(obj, ensure_ascii=False))
        dst_jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return dst_jsonl

    report = verify_partitions(
        {
            "train": [
                phrasing_jsonl["train"],
                _strip_images(hb_lm_out / "records.jsonl", tmp_path / "hb_lm_txt.jsonl"),
                _strip_images(hb_lm_v2_out / "records.jsonl", tmp_path / "hb_lm_v2_txt.jsonl"),
            ],
            "synth_val": [phrasing_jsonl["val"]],
            "real_val": [_strip_images(tless_out / "records.jsonl", tmp_path / "tless_txt.jsonl")],
            "cf_synth": [phrasing_jsonl["sealed_test"]],
            "cf_real": [_strip_images(ycbv_out / "records.jsonl", tmp_path / "ycbv_txt.jsonl")],
            "general_check": [gc_jsonl],
        }
    )
    assert report["violations"]["text_4gram"] == [], (
        f"Found text_4gram collisions: {report['violations']['text_4gram']}"
    )
    assert report["passed"] is True, f"verify_partitions failed: {report['violations']}"

    # 5. Also verify real_val (tless) <-> cf_real (ycbv) have 0 shared 4-grams with each other!
    tless_ngs: set[tuple[str, ...]] = set()
    for ln in (tless_out / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            tless_ngs |= extract_text_ngrams(json.loads(ln)["question"], strip_inspect_schema=True)
    ycbv_ngs: set[tuple[str, ...]] = set()
    for ln in (ycbv_out / "records.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            ycbv_ngs |= extract_text_ngrams(json.loads(ln)["question"], strip_inspect_schema=True)
    assert (tless_ngs & ycbv_ngs) == set(), f"tless <-> ycbv 4-gram overlap: {sorted(tless_ngs & ycbv_ngs)}"


# ---------------------------------------------------------------------------
# Test 10: T-LESS T3/T2 Mode-to-Answer Orthogonality & 3D Cross-Product Sign
# ---------------------------------------------------------------------------


def test_tless_t3_and_t2_mode_answer_orthogonality_and_3d_cross_product_sign(tmp_path: Path):
    """Verify OpenCV right-hand cross-product sign AND zero (mode, answer)/(mode, seen) lockstep parity."""
    # 1. Analytical 3D right-hand rule check in OpenCV camera coords (+X right, +Y down, +Z forward, up=(0,-1,0))
    origin = np.array([0.0, 0.0, 1000.0], dtype=np.float64)
    up_cam = np.array([0.0, -1.0, 0.0], dtype=np.float64)

    # Facing +Z (away from camera, observer == camera): +X is right, -X is left
    side_pos_x, clr_pos_x, lat_pos_x = _eval_observer_side(
        origin, np.array([0.0, 0.0, 1.0]), np.array([200.0, 0.0, 1000.0]), up_cam
    )
    assert side_pos_x == "right" and lat_pos_x > 0.0 and clr_pos_x > 80.0
    side_neg_x, _, lat_neg_x = _eval_observer_side(
        origin, np.array([0.0, 0.0, 1.0]), np.array([-200.0, 0.0, 1000.0]), up_cam
    )
    assert side_neg_x == "left" and lat_neg_x < 0.0

    # Facing -Z (toward camera, observer != camera): +X (viewer-right) is observer's LEFT, -X is observer's RIGHT!
    side_face_cam_pos_x, _, lat_fc_px = _eval_observer_side(
        origin, np.array([0.0, 0.0, -1.0]), np.array([200.0, 0.0, 1000.0]), up_cam
    )
    assert side_face_cam_pos_x == "left" and lat_fc_px < 0.0
    side_face_cam_neg_x, _, lat_fc_nx = _eval_observer_side(
        origin, np.array([0.0, 0.0, -1.0]), np.array([-200.0, 0.0, 1000.0]), up_cam
    )
    assert side_face_cam_neg_x == "right" and lat_fc_nx > 0.0

    # Facing +X (viewer-right): closer to camera (-Z) is observer's RIGHT, farther (+Z) is observer's LEFT
    side_east_near, _, _ = _eval_observer_side(origin, np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 800.0]), up_cam)
    assert side_east_near == "right"
    side_east_far, _, _ = _eval_observer_side(origin, np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1200.0]), up_cam)
    assert side_east_far == "left"

    # 2. Build 13 T-LESS scenes (matching production 13-scene T3 count = 52 items) and verify exact 8-cell balance!
    tless_root = tmp_path / "tless_ortho"
    models_dir = tless_root / "models_cad"
    for oid in (1, 5, 7):
        _write_ascii_box_ply(models_dir / f"obj_{oid:06d}.ply", half_x=45.0, half_y=45.0, half_z=45.0)
    models_info = {
        "1": {"size_x": 60.0, "size_y": 60.0, "size_z": 70.0, "symmetries_continuous": [{"axis": [0, 0, 1]}]},
        "5": {"size_x": 60.0, "size_y": 55.0, "size_z": 110.0, "symmetries_discrete": [{}]},
        "7": {"size_x": 140.0, "size_y": 110.0, "size_z": 20.0, "symmetries_discrete": [{}]},
    }
    (models_dir / "models_info.json").write_text(json.dumps(models_info, indent=2), encoding="utf-8")

    for sc_i in range(1, 14):
        # Mix occluded and clear-only scenes so T2 tests both reveals AND consistent sub-buckets
        frames = _build_multi_view_rigid_scene_frames(
            (1, 5, 7), scene_seed=sc_i, include_two_hidden_frames=(sc_i <= 6)
        )
        _write_mini_bop_scene(tless_root / "test_primesense" / f"{sc_i:06d}", frames_spec=frames)

    out_dir = tmp_path / "processed_tless_ortho"
    build_tless_real_val(
        tless_root,
        out_dir,
        seed=42,
        archive_variant="full_archive",
        max_t1_per_scene=2,
        max_t2_per_scene=4,
        max_t3_per_scene=4,
    )
    rows = [
        json.loads(ln) for ln in (out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]

    # T3 8-cell orthogonality: (mode, observer_matches_camera, semantic_answer) must ALL be populated & balanced!
    t3_rows = [r for r in rows if r["task_family"] == "T3"]
    assert len(t3_rows) == 52
    t3_crosstab = Counter((r["mode"], bool(r["observer_matches_camera"]), r["semantic_answer"]) for r in t3_rows)
    for mode in ("inspect", "mcq_bare"):
        for obs_eq in (False, True):
            for ans in ("left", "right"):
                cnt = t3_crosstab[(mode, obs_eq, ans)]
                assert 6 <= cnt <= 7, f"Unbalanced T3 cell ({mode}, {obs_eq}, {ans})={cnt}; full={dict(t3_crosstab)}"

    # Mode-level marginals must be EXACT 13/13 left/right inside BOTH inspect AND mcq_bare!
    for mode in ("inspect", "mcq_bare"):
        m_ans = Counter(r["semantic_answer"] for r in t3_rows if r["mode"] == mode)
        assert m_ans == {"left": 13, "right": 13}, f"Mode-answer confound in T3 {mode}: {m_ans}"

    # T3 template_id must never lock onto left vs right!
    for tmpl_id in sorted({r["template_id"] for r in t3_rows}):
        t_ans = Counter(r["semantic_answer"] for r in t3_rows if r["template_id"] == tmpl_id)
        assert t_ans["left"] > 0 and t_ans["right"] > 0, f"T3 template parity confound on {tmpl_id}: {t_ans}"

    # T2 consistent must have BOTH left & right inside BOTH inspect AND mcq_bare!
    t2_cons = [r for r in rows if r["task_family"] == "T2" and r["sub_bucket"] == "consistent"]
    assert len(t2_cons) >= 8
    for mode in ("inspect", "mcq_bare"):
        m_ans = Counter(r["semantic_answer"] for r in t2_cons if r["mode"] == mode)
        assert m_ans["left"] > 0 and m_ans["right"] > 0, f"T2 consistent mode-answer confound in {mode}: {m_ans}"

    # T2 reveals must have BOTH photo1 & photo2 witness orders inside BOTH inspect AND mcq_bare!
    t2_rev = [r for r in rows if r["task_family"] == "T2" and r["sub_bucket"] == "reveals"]
    assert len(t2_rev) >= 8
    for mode in ("inspect", "mcq_bare"):
        m_seen = Counter(r["gold_seen"] for r in t2_rev if r["mode"] == mode)
        assert m_seen["photo1"] > 0 and m_seen["photo2"] > 0, f"T2 reveals (mode, seen) confound in {mode}: {m_seen}"


# ---------------------------------------------------------------------------
# Test 11: Missing `scene_gt_info` Fields Never Zero-Filled & Disjoint Census
# ---------------------------------------------------------------------------


def test_missing_gt_info_fields_never_zero_filled_and_census_buckets(tmp_path: Path):
    """Verify missing GT-info metadata never becomes hidden=0 and census buckets strictly partition GT."""
    hb_root = tmp_path / "hb_census"
    _write_ascii_box_ply(hb_root / "models" / "obj_000001.ply", half_x=45.0, half_y=45.0, half_z=45.0)
    mesh = load_ply_mesh(hb_root / "models" / "obj_000001.ply")

    look_at = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    obj_pos = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    R_w2c, t_w2c, R_m2c, t_m2c = _world_to_cam_pose(np.array([0.0, -900.0, 200.0]), look_at, obj_pos)
    gt_entry = {"obj_id": 1, "cam_R_m2c": R_m2c.reshape(-1).tolist(), "cam_t_m2c": t_m2c.reshape(-1).tolist()}

    def _info(vf: float | None, px_vis: int | None, px_all: int = 5000, omit: tuple[str, ...] = ()) -> dict[str, Any]:
        d: dict[str, Any] = {
            "bbox_obj": [275, 195, 90, 90],
            "bbox_visib": [275, 195, 90, 90] if (px_vis or 0) > 0 else [-1, -1, -1, -1],
            "px_count_all": px_all,
            "px_count_valid": px_all,
            "px_count_visib": px_vis,
            "visib_fract": vf,
        }
        for k in omit:
            d.pop(k, None)
        return d

    # Scene 000001: exercises every single non-missing-file bucket!
    sc1_frames: list[dict[str, Any]] = [
        # im 0: clear witness (>= 0.45)
        {"im_id": 0, "gt": [gt_entry], "gt_info": [_info(0.92, 4600)], "cam_R_w2c": R_w2c, "cam_t_w2c": t_w2c},
        # im 1: true depth-certified 0-px in-frame hidden (foreground depth 500 mm << ~900 mm target)
        {
            "im_id": 1,
            "gt": [gt_entry],
            "gt_info": [_info(0.0, 0, px_all=5000)],
            "depth_mm": np.full((480, 640), 500.0, dtype=np.float64),
            "cam_R_w2c": R_w2c,
            "cam_t_w2c": t_w2c,
        },
        # im 2: depth-rejected 0-px in-frame hidden (background depth 1200 mm -> not occluded!)
        {
            "im_id": 2,
            "gt": [gt_entry],
            "gt_info": [_info(0.0, 0, px_all=5000)],
            "depth_mm": np.full((480, 640), 1200.0, dtype=np.float64),
            "cam_R_w2c": R_w2c,
            "cam_t_w2c": t_w2c,
        },
        # im 3: out-of-FOV (px_count_all == 0)
        {"im_id": 3, "gt": [gt_entry], "gt_info": [_info(0.0, 0, px_all=0)], "cam_R_w2c": R_w2c, "cam_t_w2c": t_w2c},
        # im 4: ultra-sliver (0 < vf < 0.05)
        {"im_id": 4, "gt": [gt_entry], "gt_info": [_info(0.02, 100)], "cam_R_w2c": R_w2c, "cam_t_w2c": t_w2c},
        # im 5: rounded float vf==0.0 with px_count_visib > 0 -> MUST be ultra-sliver, NEVER zero-visible hidden!
        {"im_id": 5, "gt": [gt_entry], "gt_info": [_info(0.0, 3)], "cam_R_w2c": R_w2c, "cam_t_w2c": t_w2c},
        # im 6: partial [0.05, 0.15)
        {"im_id": 6, "gt": [gt_entry], "gt_info": [_info(0.10, 500)], "cam_R_w2c": R_w2c, "cam_t_w2c": t_w2c},
        # im 7: sliver [0.15, 0.45)
        {"im_id": 7, "gt": [gt_entry], "gt_info": [_info(0.30, 1500)], "cam_R_w2c": R_w2c, "cam_t_w2c": t_w2c},
        # im 8: missing/null visib_fract field
        {
            "im_id": 8,
            "gt": [gt_entry],
            "gt_info": [_info(None, 0, omit=("visib_fract",))],
            "cam_R_w2c": R_w2c,
            "cam_t_w2c": t_w2c,
        },
        # im 9: inconsistent px_vis==0 but vf>0
        {"im_id": 9, "gt": [gt_entry], "gt_info": [_info(0.12, 0)], "cam_R_w2c": R_w2c, "cam_t_w2c": t_w2c},
        # im 10: missing instance entry (2 GT items, only 1 info entry)
        {
            "im_id": 10,
            "gt": [gt_entry, gt_entry],
            "gt_info": [_info(0.85, 4250)],
            "cam_R_w2c": R_w2c,
            "cam_t_w2c": t_w2c,
        },
        # im 11: missing frame entry (removed from scene_gt_info.json below)
        {"im_id": 11, "gt": [gt_entry], "gt_info": [_info(0.80, 4000)], "cam_R_w2c": R_w2c, "cam_t_w2c": t_w2c},
    ]
    sc1_dir = hb_root / "val_primesense" / "000001"
    _write_mini_bop_scene(sc1_dir, frames_spec=sc1_frames)
    info1 = json.loads((sc1_dir / "scene_gt_info.json").read_text(encoding="utf-8"))
    info1.pop("11")
    (sc1_dir / "scene_gt_info.json").write_text(json.dumps(info1, indent=2), encoding="utf-8")

    # Scene 000002: entire `scene_gt_info.json` file missing!
    sc2_dir = hb_root / "val_primesense" / "000002"
    _write_mini_bop_scene(
        sc2_dir,
        frames_spec=[
            {"im_id": 0, "gt": [gt_entry], "gt_info": [_info(0.9, 4500)], "cam_R_w2c": R_w2c, "cam_t_w2c": t_w2c}
        ],
    )
    (sc2_dir / "scene_gt_info.json").unlink()

    # Check direct loader + classify_instance_visibility + certify_bop_real_occlusion contracts
    scenes = load_bop_scenes(hb_root, "hb", require_rgb=False)
    sc1 = next(s for s in scenes if s.scene_id == "000001")
    f_wit = next(f for f in sc1.frames if f.im_id == 0)
    f_rounded = next(f for f in sc1.frames if f.im_id == 5)
    f_miss_field = next(f for f in sc1.frames if f.im_id == 8)

    assert f_miss_field.instances[0].has_gt_info is False
    assert "visib_fract" in f_miss_field.instances[0].missing_info_fields
    assert classify_instance_visibility(f_miss_field.instances[0], f_miss_field, use_mask=False)[0] == "missing_info"
    # Rounded vf==0.0 with px_count_visib=3 MUST NOT be zero_visible!
    assert classify_instance_visibility(f_rounded.instances[0], f_rounded, use_mask=False)[0] != "zero_visible"

    cert_miss = certify_bop_real_occlusion(
        scene_id="000001",
        hidden_frame=f_miss_field,
        hidden_inst=f_miss_field.instances[0],
        witness_frame=f_wit,
        witness_inst=f_wit.instances[0],
        mesh=mesh,
        depth_mm=np.full((480, 640), 500.0, dtype=np.float64),
    )
    assert cert_miss.passed is False
    assert "missing" in cert_miss.reason.lower()

    # Exhaustive census with depth certification ON
    out_json = tmp_path / "census.json"
    rep = census_bop_visibility(hb_root, "hb", require_rgb=False, certify_depth=True, output_json=out_json)
    assert out_json.exists()
    b = rep["buckets"]
    assert rep["n_scenes"] == 2
    assert rep["n_total_frames"] == 13
    assert rep["n_total_gt_instances"] == 14
    assert sum(b.values()) == 14
    assert b["missing_gt_info_file"] == 1
    assert b["missing_frame_gt_info"] == 1
    assert b["missing_instance_gt_info"] == 1
    assert b["missing_visibility_fields"] == 1
    assert rep["total_missing_gt_info"] == 4
    assert b["inconsistent_zero_px_nonzero_vf"] == 1
    assert b["out_of_fov_zero_px"] == 1
    assert b["zero_visib_in_frame_depth_certified"] == 1
    assert b["zero_visib_in_frame_depth_rejected"] == 1
    assert b["zero_visib_in_frame_unverified"] == 0
    assert b["ultra_sliver_0_to_005"] == 2  # im 4 (vf=0.02) + im 5 (rounded vf=0.0, px_vis=3)
    assert b["partial_005_to_015"] == 1
    assert b["sliver_015_to_045"] == 1
    assert b["visible_clear_ge_045"] == 2  # im 0 + im 10 inst 0

    # With certify_depth=False, in-frame 0-px instances stay unverified (never silently certified!)
    rep_meta = census_bop_visibility(hb_root, "hb", require_rgb=False, certify_depth=False)
    assert rep_meta["buckets"]["zero_visib_in_frame_unverified"] == 2
    assert rep_meta["buckets"]["zero_visib_in_frame_depth_certified"] == 0


# ---------------------------------------------------------------------------
# Test 12: Additive `hb_lm_train_v2_true2view` Atomic Flip Pairs & Licenses
# ---------------------------------------------------------------------------


def test_hb_lm_train_v2_true2view_atomic_flip_pairs_multiformat_and_licenses(tmp_path: Path):
    """Verify atomic Photo-1 swap flip pairs, 50/50 cross-view consistency, open_abstain, & per-component licenses."""
    assert set(HB_OBJECT_CATEGORIES.keys()) == set(range(1, 34))
    assert Counter(HB_OBJECT_CATEGORIES.values()) == {"toy": 17, "household": 8, "industry": 8}
    assert BOP_DATASET_ATTRIBUTION["hb"]["spdx_license"] == "CC0-1.0"
    assert BOP_DATASET_ATTRIBUTION["hb"]["attribution_required"] is False
    assert BOP_DATASET_ATTRIBUTION["lm"]["spdx_license"] == "CC-BY-4.0"
    assert BOP_DATASET_ATTRIBUTION["lm"]["attribution_required"] is True

    def _orbit_frames(obj_ids: tuple[int, int, int], seed_off: int, *, include_hidden: bool) -> list[dict[str, Any]]:
        look_at = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        obj_positions = [
            np.array([0.0, 0.0, 0.0], dtype=np.float64),
            np.array([-220.0, -140.0, 0.0], dtype=np.float64),
            np.array([+220.0, -140.0, 0.0], dtype=np.float64),
        ]
        angles = [0.0, 40.0, -40.0, 85.0, 140.0, 180.0, -140.0, -85.0]
        specs: list[dict[str, Any]] = []
        for im_id, deg in enumerate(angles):
            rad = math.radians(deg)
            cam_pos = np.array([900.0 * math.sin(rad), -900.0 * math.cos(rad), 240.0], dtype=np.float64)
            is_hid = include_hidden and im_id == 0
            gt_list: list[dict[str, Any]] = []
            info_list: list[dict[str, Any]] = []
            R_w2c_ref = np.eye(3)
            t_w2c_ref = np.zeros(3)
            for k, (oid, opos) in enumerate(zip(obj_ids, obj_positions, strict=True)):
                R_w2c, t_w2c, R_m2c, t_m2c = _world_to_cam_pose(cam_pos, look_at, opos)
                R_w2c_ref, t_w2c_ref = R_w2c, t_w2c
                gt_list.append(
                    {"obj_id": oid, "cam_R_m2c": R_m2c.reshape(-1).tolist(), "cam_t_m2c": t_m2c.reshape(-1).tolist()}
                )
                u_px = int(round(600.0 * (t_m2c[0] / t_m2c[2]) + 320.0))
                v_px = int(round(600.0 * (t_m2c[1] / t_m2c[2]) + 240.0))
                bx = max(10, min(530, u_px - 45))
                by = max(10, min(370, v_px - 45))
                if is_hid and k == 0:
                    info_list.append(
                        {
                            "bbox_obj": [bx, by, 90, 90],
                            "bbox_visib": [-1, -1, -1, -1],
                            "px_count_all": 5000,
                            "px_count_valid": 5000,
                            "px_count_visib": 0,
                            "visib_fract": 0.0,
                        }
                    )
                else:
                    info_list.append(
                        {
                            "bbox_obj": [bx, by, 90, 90],
                            "bbox_visib": [bx, by, 90, 90],
                            "px_count_all": 5000,
                            "px_count_valid": 5000,
                            "px_count_visib": 4600,
                            "visib_fract": 0.92,
                        }
                    )
            depth_arr = np.full((480, 640), 500.0 if is_hid else 1200.0, dtype=np.float64)
            specs.append(
                {
                    "im_id": im_id,
                    "gt": gt_list,
                    "gt_info": info_list,
                    "depth_mm": depth_arr,
                    "cam_R_w2c": R_w2c_ref,
                    "cam_t_w2c": t_w2c_ref,
                    "rgb_color": ((30 + seed_off * 13 + im_id * 17) % 250, (70 + im_id * 19) % 250, 140),
                }
            )
        return specs

    hb_root = tmp_path / "hb"
    for oid in (1, 2, 3, 4, 6, 7, 8, 10, 18, 25):
        _write_ascii_box_ply(hb_root / "models" / f"obj_{oid:06d}.ply", half_x=45.0, half_y=45.0, half_z=45.0)
    hb_trips = [(1, 2, 3), (4, 6, 7), (8, 10, 18), (1, 8, 25), (3, 6, 18), (2, 7, 25)]
    for sc_i, trip in enumerate(hb_trips, start=1):
        _write_mini_bop_scene(
            hb_root / "val_primesense" / f"{sc_i:06d}",
            frames_spec=_orbit_frames(trip, sc_i, include_hidden=(sc_i <= 4)),
        )

    lm_root = tmp_path / "lm"
    for sc_i, oid in enumerate((1, 4, 5, 6, 8, 9), start=1):
        full_frames = _orbit_frames((oid, 10, 11), sc_i + 20, include_hidden=False)
        for fr in full_frames:
            # Keep off-center instance (k=1) reassigned to single LM object so u_norm crosses image center!
            g = dict(fr["gt"][1])
            g["obj_id"] = oid
            fr["gt"] = [g]
            fr["gt_info"] = [fr["gt_info"][1]]
        _write_mini_bop_scene(lm_root / "test" / f"{sc_i:06d}", frames_spec=full_frames)

    out_v2 = tmp_path / "hb_lm_train_v2_true2view"
    manifest = build_hb_lm_train_v2_true2view(
        hb_root,
        lm_root,
        out_v2,
        seed=42,
        target_swap_flip_pairs=18,
        target_consistency_pairs=24,
        target_t3=24,
        max_open_abstain_pairs=8,
        min_distinct_scenes=10,
        require_min_scenes=True,
    )
    assert manifest["additive_replaces_baseline_hb_lm"] is False
    assert manifest["no_o_exact_label_leak"] is True
    assert manifest["n_distinct_real_scenes"] >= 10
    assert manifest["n_swap_flip_pairs"] >= 6
    assert manifest["n_consistency_paired_groups"] >= 6
    assert manifest["n_open_abstain_pairs"] == 4
    assert (out_v2 / "census.json").exists()
    published = json.loads((out_v2 / "manifest.json").read_text(encoding="utf-8"))
    assert published["records_jsonl"] == "records.jsonl"
    assert published["census_json"] == "census.json"

    rows = [json.loads(ln) for ln in (out_v2 / "records.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == manifest["n_records"]

    # 1. Atomic pair_group_id checks
    by_pg: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        assert r["observability_tier"] != "O-Exact"
        pg = r.get("pair_group_id")
        if pg is not None:
            assert r["group_id"] == pg
            by_pg.setdefault(pg, []).append(r)
    assert len(by_pg) >= 16

    swap_groups = [ms for ms in by_pg.values() if ms[0]["sub_bucket"] == "photo1_anchor_swap_flip"]
    assert len(swap_groups) == manifest["n_swap_flip_pairs"]
    for m0, m1 in swap_groups:
        assert m0["images"][1] == m1["images"][1]
        assert m0["image_sha256"][1] == m1["image_sha256"][1]
        assert m0["images"][0] != m1["images"][0]
        assert m0["prompt_stem"] == m1["prompt_stem"]
        assert m0["mode"] == m1["mode"]
        assert m0["template_id"] == m1["template_id"]
        assert {m0["semantic_answer"], m1["semantic_answer"]} == {"left", "right"}

    # 2. Exact 50/50 cross-view relative left/right stays-same vs flips balance across multi-format modes
    cons_rows = [r for r in rows if r["sub_bucket"] == "cross_view_side_consistency"]
    cons_counts = Counter(r["consistency_label"] for r in cons_rows)
    assert cons_counts["same"] == cons_counts["flipped"] and cons_counts["same"] >= 6
    assert {"mcq_bare", "yes_no", "short_answer"}.issubset({r["mode"] for r in cons_rows})
    assert {"hb", "lm"}.issubset({r["dataset"] for r in cons_rows})
    for ms in [ms for ms in by_pg.values() if ms[0]["sub_bucket"] == "cross_view_side_consistency"]:
        assert len(ms) == 2
        assert ms[0]["images"][1] == ms[1]["images"][1]
        assert ms[0]["prompt_stem"] == ms[1]["prompt_stem"]
        assert {ms[0]["consistency_label"], ms[1]["consistency_label"]} == {"same", "flipped"}

    # 3. Depth-certified open_abstain rows matched 1:1 with visible yes_no in same pair_group_id
    occ_abstain = [r for r in rows if r["mode"] == "open_abstain"]
    assert len(occ_abstain) == 4
    for r in occ_abstain:
        assert r["observability_tier"] == "depth_supported_real_occlusion"
        assert r["gold_next"] in MOVE_ACTIONS
        assert len(r["valid_next"]) >= 1
        mates = by_pg[r["pair_group_id"]]
        assert len(mates) == 2
        other = mates[0] if mates[1]["id"] == r["id"] else mates[1]
        assert other["mode"] == "yes_no" and other["semantic_answer"] == "yes"

    # 4. Exact per-component HB (CC0-1.0) vs LM (CC-BY-4.0) attribution metadata on every row
    for r in rows:
        attr = r["attribution"]
        if r["dataset"] == "hb":
            assert r["license"] == "CC0-1.0"
            assert r["attribution_required"] is False
            assert attr["spdx_license"] == "CC0-1.0"
        else:
            assert r["dataset"] == "lm"
            assert r["license"] == "CC-BY-4.0"
            assert r["attribution_required"] is True
            assert attr["spdx_license"] == "CC-BY-4.0"
    summary_lic = summarize_bop_bundle_licenses(rows)
    assert summary_lic["share_alike_present"] is False
    assert summary_lic["non_commercial_present"] is False
    assert summary_lic["composite_attribution_required"] is True
    assert set(summary_lic["component_spdx_licenses"]) == {"CC0-1.0", "CC-BY-4.0"}
    hb_attr_sample = get_bop_component_attribution("hb", [2, 10])
    assert hb_attr_sample["spdx_license"] == "CC0-1.0"

    # 5. Modal ingest additive target mapping preserves baseline `hb_lm` -> `hb_lm_train_anchor`
    mod_local, _ = _load_modal_bop_ingest_with_fake_modal(True)
    assert mod_local.PROCESSED_SUBDIRS["hb_lm"] == "hb_lm_train_anchor"
    assert mod_local.PROCESSED_SUBDIRS["hb_lm_v2"] == "hb_lm_train_v2_true2view"

    # 6. Baseline builder stays backward-compatible & 100% forced-choice mcq_bare
    out_base = tmp_path / "hb_lm_train_anchor"
    m_base = build_hb_lm_train_anchor(hb_root, lm_root, out_base, seed=42, target_t2=20, target_t3=20)
    assert m_base["inspect_rows"] == 0 and m_base["abstention_rows"] == 0


# ---------------------------------------------------------------------------
# Test 13: Gate 2 Regression — Orthogonal Swap-Flip Factorial, Shared MCQ, Negative Visib
# ---------------------------------------------------------------------------


def test_gate2_swap_flip_orthogonal_factorial_shared_mcq_and_negative_visib_reject(tmp_path: Path):
    """Verify Gate 2 fixes: zero (t_i, obj_a==left_in_f2)/(mode, selector) aliasing, shared MCQ layout,
    50/50 (_a/_b, answer) balance, unified T1 template_id, and negative visib_fract/px_count rejection."""
    # 1. Negative `visib_fract` and negative `px_count_visib` MUST be rejected (never clamped to 0!)
    neg_root = tmp_path / "hb_neg"
    _write_ascii_box_ply(neg_root / "models" / "obj_000001.ply", half_x=45.0, half_y=45.0, half_z=45.0)
    mesh = load_ply_mesh(neg_root / "models" / "obj_000001.ply")
    R_w2c, t_w2c, R_m2c, t_m2c = _world_to_cam_pose(np.array([0.0, -900.0, 200.0]), np.zeros(3), np.zeros(3))
    gt_e = {"obj_id": 1, "cam_R_m2c": R_m2c.reshape(-1).tolist(), "cam_t_m2c": t_m2c.reshape(-1).tolist()}
    _write_mini_bop_scene(
        neg_root / "val_primesense" / "000001",
        frames_spec=[
            {
                "im_id": 0,
                "gt": [gt_e],
                "gt_info": [
                    {
                        "bbox_obj": [275, 195, 90, 90],
                        "bbox_visib": [275, 195, 90, 90],
                        "px_count_all": 5000,
                        "px_count_valid": 5000,
                        "px_count_visib": 4600,
                        "visib_fract": 0.92,
                    }
                ],
                "cam_R_w2c": R_w2c,
                "cam_t_w2c": t_w2c,
            },
            {
                "im_id": 1,
                "gt": [gt_e],
                "gt_info": [
                    {
                        "bbox_obj": [275, 195, 90, 90],
                        "bbox_visib": [-1, -1, -1, -1],
                        "px_count_all": 5000,
                        "px_count_valid": 5000,
                        "px_count_visib": 0,
                        "visib_fract": -0.25,
                    }
                ],
                "depth_mm": np.full((480, 640), 500.0, dtype=np.float64),
                "cam_R_w2c": R_w2c,
                "cam_t_w2c": t_w2c,
            },
            {
                "im_id": 2,
                "gt": [gt_e],
                "gt_info": [
                    {
                        "bbox_obj": [275, 195, 90, 90],
                        "bbox_visib": [-1, -1, -1, -1],
                        "px_count_all": 5000,
                        "px_count_valid": 5000,
                        "px_count_visib": -5,
                        "visib_fract": 0.0,
                    }
                ],
                "depth_mm": np.full((480, 640), 500.0, dtype=np.float64),
                "cam_R_w2c": R_w2c,
                "cam_t_w2c": t_w2c,
            },
        ],
    )
    sc_neg = load_bop_scenes(neg_root, "hb", require_rgb=False)[0]
    f_ok, f_neg_vf, f_neg_px = sc_neg.frames[0], sc_neg.frames[1], sc_neg.frames[2]
    assert f_neg_vf.instances[0].has_gt_info is False
    assert "visib_fract" in f_neg_vf.instances[0].missing_info_fields
    assert classify_instance_visibility(f_neg_vf.instances[0], f_neg_vf, use_mask=False)[0] == "missing_info"
    assert f_neg_px.instances[0].has_gt_info is False
    assert "px_count_visib" in f_neg_px.instances[0].missing_info_fields
    assert f_neg_px.instances[0].px_count_visib == -1
    cert_nvf = certify_bop_real_occlusion(
        scene_id="000001",
        hidden_frame=f_neg_vf,
        hidden_inst=f_neg_vf.instances[0],
        witness_frame=f_ok,
        witness_inst=f_ok.instances[0],
        mesh=mesh,
        depth_mm=np.full((480, 640), 500.0, dtype=np.float64),
    )
    assert cert_nvf.passed is False
    neg_census = census_bop_visibility(neg_root, "hb", require_rgb=False, certify_depth=True)
    assert neg_census["buckets"]["missing_visibility_fields"] == 2
    assert neg_census["buckets"]["zero_visib_in_frame_depth_certified"] == 0

    # 2. Build 4 rich 3-obj rigid HB scenes yielding >= 32 swap-flip pairs (exact 2x full 16-cell factorial!)
    hb_root = tmp_path / "hb_fact"
    for oid in (1, 2, 3, 4, 6, 7):
        _write_ascii_box_ply(hb_root / "models" / f"obj_{oid:06d}.ply", half_x=45.0, half_y=45.0, half_z=45.0)
    angles = [float(d) for d in range(0, 360, 30)]  # 12 orbit angles -> abundant swap-flip pairs
    obj_positions = [
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([-220.0, -140.0, 0.0], dtype=np.float64),
        np.array([+220.0, -140.0, 0.0], dtype=np.float64),
    ]
    for sc_i, trip in enumerate(
        ((1, 2, 3), (4, 6, 7), (1, 4, 7), (2, 3, 6), (1, 2, 6), (3, 4, 7), (1, 3, 7), (2, 4, 6)), start=1
    ):
        specs: list[dict[str, Any]] = []
        for im_id, deg in enumerate(angles):
            rad = math.radians(deg)
            cam_pos = np.array([900.0 * math.sin(rad), -900.0 * math.cos(rad), 240.0], dtype=np.float64)
            is_hid = sc_i <= 2 and im_id == 0
            gt_l, info_l = [], []
            rw_ref, tw_ref = np.eye(3), np.zeros(3)
            for k, (oid, opos) in enumerate(zip(trip, obj_positions, strict=True)):
                rw, tw, rm, tm = _world_to_cam_pose(cam_pos, np.zeros(3), opos)
                rw_ref, tw_ref = rw, tw
                gt_l.append(
                    {"obj_id": oid, "cam_R_m2c": rm.reshape(-1).tolist(), "cam_t_m2c": tm.reshape(-1).tolist()}
                )
                u_px = max(10, min(530, int(round(600.0 * (tm[0] / tm[2]) + 320.0)) - 45))
                v_px = max(10, min(370, int(round(600.0 * (tm[1] / tm[2]) + 240.0)) - 45))
                if is_hid and k == 0:
                    info_l.append(
                        {
                            "bbox_obj": [u_px, v_px, 90, 90],
                            "bbox_visib": [-1, -1, -1, -1],
                            "px_count_all": 5000,
                            "px_count_valid": 5000,
                            "px_count_visib": 0,
                            "visib_fract": 0.0,
                        }
                    )
                else:
                    info_l.append(
                        {
                            "bbox_obj": [u_px, v_px, 90, 90],
                            "bbox_visib": [u_px, v_px, 90, 90],
                            "px_count_all": 5000,
                            "px_count_valid": 5000,
                            "px_count_visib": 4600,
                            "visib_fract": 0.92,
                        }
                    )
            specs.append(
                {
                    "im_id": im_id,
                    "gt": gt_l,
                    "gt_info": info_l,
                    "depth_mm": np.full((480, 640), 500.0 if is_hid else 1200.0, dtype=np.float64),
                    "cam_R_w2c": rw_ref,
                    "cam_t_w2c": tw_ref,
                    "rgb_color": ((40 + sc_i * 23 + im_id * 11) % 250, (80 + im_id * 13) % 250, 150),
                }
            )
        _write_mini_bop_scene(hb_root / "val_primesense" / f"{sc_i:06d}", frames_spec=specs)

    out_dir = tmp_path / "out_fact"
    manifest = build_hb_lm_train_v2_true2view(
        hb_root,
        None,
        out_dir,
        seed=42,
        target_swap_flip_pairs=32,
        target_consistency_pairs=18,
        target_t3=16,
        max_open_abstain_pairs=4,
        max_pairs_per_scene=16,
        max_per_object=128,
        require_min_scenes=False,
    )
    assert manifest["n_swap_flip_pairs"] == 32
    rows = [
        json.loads(ln) for ln in (out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]

    # Exact 16-cell full-factorial orthogonality: 32 pairs = EXACT 2 per `(mode, t_i, selector, obj_a_is_left_in_f2)`!
    fact = manifest["swap_flip_factorial_crosstab"]
    assert len(fact) == 16, f"Missing factorial cells: {fact}"
    assert all(v == 2 for v in fact.values()), f"Aliased swap-flip factorial cell counts: {fact}"

    # Exact 50/50 `(_a/_b, semantic_answer)` balance within EVERY `(mode, t_i)`!
    swap_rows = [r for r in rows if r["sub_bucket"] == "photo1_anchor_swap_flip"]
    role_ct = Counter((r["mode"], r["template_id"], r["pair_role"], r["semantic_answer"]) for r in swap_rows)
    for mode in ("mcq_bare", "short_answer"):
        for ti in (0, 1):
            tid = f"bop_v2_t2_swap_flip_{mode}_{ti}"
            for role in ("flip_a", "flip_b"):
                assert role_ct[(mode, tid, role, "left")] == 4
                assert role_ct[(mode, tid, role, "right")] == 4

    # Byte-identical full `question` text (incl. shared A-D MCQ options!) across ALL T2 atomic pairs!
    by_pg: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        pg = r.get("pair_group_id")
        if pg:
            by_pg.setdefault(pg, []).append(r)
    for ms in by_pg.values():
        assert len(ms) == 2
        if ms[0]["task_family"] == "T2":
            assert ms[0]["question"] == ms[1]["question"]
            if ms[0]["mode"] == "mcq_bare":
                assert ms[0]["options"] == ms[1]["options"]
                assert ms[0]["gold_option"] != ms[1]["gold_option"]
        elif ms[0]["task_family"] == "T1":
            # Unified T1 presence template_id across hidden open_abstain & visible yes_no mates!
            assert ms[0]["template_id"] == ms[1]["template_id"]
            assert ms[0]["template_id"].startswith("bop_v2_t1_presence_")
