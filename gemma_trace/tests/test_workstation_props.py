"""Regression checks for workstation prop materials and geometry."""

import random
import re
from dataclasses import asdict, replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from gemma_trace.factory import blender_scene as scene
from gemma_trace.factory import colab_render_farm, phrasing
from gemma_trace.factory.asset_catalog_v5 import (
    PBRMeshAsset,
    PBRSurfaceTexture,
    V5AssetManifest,
    build_synthetic_test_manifest,
    resolve_verified_referent,
)
from gemma_trace.factory.gvol_certifier import (
    SLIVER_MIN_RMS_CONTRAST,
    _canonical_referent_keys,
    _referent_keys_overlap,
    validate_scene_referent_uniqueness,
)
from gemma_trace.factory.next_view import camera_basis, next_view_label
from gemma_trace.factory.schema import AABB3D, ObjectPose3D, ObjectVisibilityStats
from gemma_trace.scripts.verify_splits import extract_text_ngrams


@pytest.fixture
def prop_boxes(monkeypatch):
    boxes = {}

    def capture(name, center, extents, pass_index, rgb, **kwargs):
        part = SimpleNamespace(bounds=AABB3D.from_center_extents(center, extents), **kwargs)
        boxes[name] = part
        return part

    def tagged_material(name, *args, **kwargs):
        return (name, kwargs)

    monkeypatch.setattr(scene, "bpy", object())
    monkeypatch.setattr(scene, "_blender_spawn_box", capture)
    for shader in (
        "_blender_make_material",
        "_blender_make_dark_walnut_pbr_material",
        "_blender_make_pbr_surface_material",
        "_blender_make_woven_cloth_material",
        "_blender_make_textured_image_material",
    ):
        monkeypatch.setattr(scene, shader, tagged_material)
    monkeypatch.setattr(scene, "_blender_apply_scale", lambda *a, **kw: None)
    monkeypatch.setattr(scene, "_blender_apply_metric_uv_layer", lambda *a, **kw: None)
    monkeypatch.setattr(scene, "_blender_apply_planar_box_uvs", lambda *a, **kw: None)
    monkeypatch.setattr(scene, "_blender_apply_box_page_uvs", lambda *a, **kw: None)
    monkeypatch.setattr(scene, "_blender_apply_soundbar_box_uvs", lambda *a, **kw: None)
    monkeypatch.setattr(scene, "_blender_apply_box_bevel", lambda *a, **kw: None)
    return boxes


def test_monitor_dock_seal_and_supported_notebook_stack(prop_boxes):
    pose = ObjectPose3D(
        "m",
        4,
        "cc0_monitor_27",
        "monitor",
        "monitor",
        (0.0, 0.0, 0.19),
        (0.0, -1.0, 0.0),
        0.36,
        0.08,
        0.38,
        support_surface_z=0.0,
    )
    scene._blender_spawn_monitor(pose)
    neck = prop_boxes["m_stand_neck"]
    wings = sorted((prop_boxes["m_dock_left"], prop_boxes["m_dock_right"]), key=lambda p: p.bounds.x_min)
    assert neck.material[1]["roughness"] >= 0.55
    assert neck.material[1]["metallic"] == 0.0
    assert wings[0].material == wings[1].material
    assert wings[0].material[1]["fabric_kind"] == "linen"
    assert wings[0].material != prop_boxes["m_rear_boss"].material
    assert wings[0].bounds.x_min == pytest.approx(pose.aabb().x_min)
    assert wings[0].bounds.x_max == pytest.approx(neck.bounds.x_min)
    assert wings[1].bounds.x_min == pytest.approx(neck.bounds.x_max)
    assert wings[1].bounds.x_max == pytest.approx(pose.aabb().x_max)
    for wing in wings:
        assert wing.bounds.z_min == pytest.approx(prop_boxes["m_riser_top"].bounds.z_max)
        assert wing.bounds.z_max == pytest.approx(prop_boxes["m"].bounds.z_min)

    lower = prop_boxes["m_cubby_nb_bot_top"].bounds
    upper = prop_boxes["m_cubby_nb_top_bot"].bounds
    assert lower.z_max == pytest.approx(upper.z_min)
    assert lower.x_min < upper.x_min < upper.x_max < lower.x_max
    assert lower.y_min <= upper.y_min and upper.y_max <= lower.y_max + 1e-8
    assert prop_boxes["m_cubby_nb_top_top"].bounds.z_max < prop_boxes["m_riser_top"].bounds.z_min


def test_shelf_bindings_are_distinct_and_supported(prop_boxes):
    pose = ObjectPose3D(
        "s",
        6,
        "cc0_side_cabinet",
        "bookcase",
        "side_cabinet",
        (0.0, 0.0, 0.31),
        (0.0, -1.0, 0.0),
        0.44,
        0.16,
        0.62,
        support_surface_z=0.0,
    )
    scene._blender_spawn_side_cabinet(pose)
    for tier, shelf in (("book", "s_bottom"), ("binder", "s_mid_shelf")):
        spines = [
            p.bounds for name, p in prop_boxes.items() if name.startswith(f"s_{tier}_") and name.endswith("_spine")
        ]
        assert all(p.z_min == pytest.approx(prop_boxes[shelf].bounds.z_max) for p in spines)
        assert all(a.x_max < b.x_min for a, b in pairwise(spines))
        marks = []
        for name, part in prop_boxes.items():
            if name.startswith(f"s_{tier}_") and name.endswith("_foil"):
                spine = prop_boxes[name.removesuffix("_foil") + "_spine"].bounds
                mark = part.bounds
                assert mark.y_max == pytest.approx(spine.y_min)
                assert spine.x_min < mark.x_min < mark.x_max < spine.x_max
                marks.append(round((mark.center[2] - spine.z_min) / spine.extents[2], 2))
        assert len(set(marks)) == 3


def test_monitor_soundbar_and_shelf_textured_spines_wire_cached_pngs(prop_boxes, tmp_path):
    mon_pose = ObjectPose3D(
        "m",
        4,
        "cc0_monitor_27",
        "monitor",
        "monitor",
        (0.0, 0.0, 0.19),
        (0.0, -1.0, 0.0),
        0.36,
        0.08,
        0.38,
        support_surface_z=0.0,
    )
    scene._blender_spawn_monitor(mon_pose, texture_cache_dir=tmp_path, partition="val")
    assert prop_boxes["m_dock_left"].material == prop_boxes["m_dock_right"].material
    assert prop_boxes["m_dock_left"].material[0] == "mat_m_soundbar_grille"
    assert prop_boxes["m_dock_left"].material[1]["bump_strength"] > 0.0
    assert (tmp_path / f"soundbar_grille_{scene.TEX_GEN_VERSION}_512.png").exists()
    assert (tmp_path / f"riser_pages_val_{scene.TEX_GEN_VERSION}_512.png").exists()
    # Rear seal plane flush at monitor outer rear (+y_max when forward=(0,-1,0)) and deeper solid soundbar housing.
    assert prop_boxes["m_dock_left"].bounds.y_max == pytest.approx(mon_pose.aabb().y_max)
    assert prop_boxes["m_dock_left"].bounds.extents[1] >= 0.048

    prop_boxes.clear()
    cab_pose = ObjectPose3D(
        "s",
        6,
        "cc0_side_cabinet",
        "bookcase",
        "side_cabinet",
        (0.0, 0.0, 0.31),
        (0.0, -1.0, 0.0),
        0.44,
        0.16,
        0.62,
        support_surface_z=0.0,
    )
    scene._blender_spawn_side_cabinet(cab_pose, texture_cache_dir=tmp_path, partition="val")
    spine_mats = {p.material[0] for name, p in prop_boxes.items() if name.endswith("_spine") or name.endswith("_lean")}
    assert len(spine_mats) == 13
    assert len(list(tmp_path.glob("spine_val_*.png"))) == 13
    assert (tmp_path / f"shelf_pages_val_{scene.TEX_GEN_VERSION}_512.png").exists()


@pytest.mark.parametrize("window_side", [-1.0, 1.0])
def test_window_glass_panes_recessed_and_non_overlapping(window_side, tmp_path):
    rb = AABB3D(-2.65, -2.65, 0.0, 2.65, 2.85, 2.75)
    parts = scene.build_indoor_room_architecture_boxes(rb, window_side=window_side)
    by_name = {n: (r, b) for n, r, b in parts}
    for pname in ("room_window_pane_front", "room_window_pane_back"):
        role, box = by_name[pname]
        assert role == "window_glass"
        assert box.extents[0] == pytest.approx(0.004)
        assert box.z_min == pytest.approx(0.95) and box.z_max == pytest.approx(2.35)
        sill = by_name["room_window_sill"][1]
        if window_side < 0.0:
            assert box.x_min == pytest.approx(rb.x_min)
            assert box.x_max < sill.x_max - 0.010
        else:
            assert box.x_max == pytest.approx(rb.x_max)
            assert box.x_min > sill.x_min + 0.010
    for i, (na, _, ba) in enumerate(parts):
        for nb, _, bb in parts[i + 1 :]:
            assert not ba.intersects(bb, eps=1.0e-6), f"Room arch overlap: {na} vs {nb}"

    win_png = scene.generate_frosted_window_pane_png(tmp_path / "win.png", seed=7)
    arr = np.asarray(Image.open(win_png).convert("RGB"), dtype=np.float32)
    assert arr.shape == (512, 512, 3)
    # Cool sky top (blue > red) transitioning to warm lower horizon (red > blue) with softer darker perimeter AO.
    assert arr[40:100, 180:330, 2].mean() > arr[40:100, 180:330, 0].mean()
    assert arr[410:470, 180:330, 0].mean() > arr[410:470, 180:330, 2].mean()
    assert arr[200:312, 200:312].mean() > arr[:16, :].mean() + 15.0


def test_procedural_spine_page_and_soundbar_pngs_partition_disjoint(tmp_path):
    all_titles: dict[str, str] = {}
    for part, tiers in scene.BOOK_SPINE_CATALOG_BY_PARTITION.items():
        for entries in tiers.values():
            for title, _, _ in entries:
                assert all_titles.get(title, part) == part, f"Cross-split spine title leak: {title}"
                all_titles[title] = part

    book_p = scene.generate_book_spine_texture_png(
        tmp_path / "book.png",
        base_rgb_linear=(0.009, 0.023, 0.058),
        title="ACOUSTICS",
        subtitle="VOL. II",
        imprint="S. GRANT",
        is_binder=False,
        seed=11,
    )
    binder_p = scene.generate_book_spine_texture_png(
        tmp_path / "binder.png",
        base_rgb_linear=(0.038, 0.040, 0.045),
        title="ARCHIVE II",
        subtitle="RECORDS",
        imprint="A2",
        is_binder=True,
        seed=12,
    )
    page_p = scene.generate_page_block_texture_png(tmp_path / "pages.png", seed=13)
    sb_p = scene.generate_soundbar_grille_texture_png(tmp_path / "sb.png")

    for p in (book_p, binder_p, page_p, sb_p):
        arr = np.asarray(Image.open(p).convert("RGB"), dtype=np.float32)
        assert arr.shape == (512, 512, 3)
        assert float(arr.std()) > 10.0

    # Binder pull-ring hole center (~79% down) is dark recessed cavity, paper label (~33% down) is bright ivory.
    b_arr = np.asarray(Image.open(binder_p).convert("RGB"), dtype=np.float32)
    assert b_arr[int(0.79 * 512), 256].mean() < 45.0
    assert b_arr[int(0.24 * 512) : int(0.42 * 512), 180:332].mean() > 130.0

    # Stacked page block has dominant horizontal line striations (vertical row diff >> horizontal col diff).
    pg_arr = np.asarray(Image.open(page_p).convert("RGB"), dtype=np.float32).mean(axis=2)
    assert float(np.abs(np.diff(pg_arr, axis=0)).mean()) > 2.0 * float(np.abs(np.diff(pg_arr, axis=1)).mean())

    # Soundbar top metallic trim rail is visibly brighter than recessed micro-perforated holes.
    sb_arr = np.asarray(Image.open(sb_p).convert("RGB"), dtype=np.float32).mean(axis=2)
    assert float(sb_arr[45:49, 100:400].mean()) > float(sb_arr[120:380, 100:400].mean()) + 35.0


def test_desk_leg_rubber_glides_and_contrasting_wood_tones(prop_boxes):
    desk_pose = ObjectPose3D(
        "desk", 1, "support_desk_plane", "desk", "desk", (0.0, 0.0, 0.375), (0.0, 1.0, 0.0), 1.90, 0.96, 0.75
    )
    scene._blender_spawn_desk(desk_pose)
    for leg_k in ("leg_fl", "leg_fr", "leg_bl", "leg_br"):
        glide = prop_boxes[f"desk_{leg_k}_glide"].bounds
        collar = prop_boxes[f"desk_{leg_k}_collar"].bounds
        shaft = prop_boxes[f"desk_{leg_k}"].bounds
        assert glide.z_min == pytest.approx(0.0)
        assert glide.z_max == pytest.approx(collar.z_min)
        assert collar.z_max == pytest.approx(shaft.z_min)
        assert glide.extents[0] > shaft.extents[0] > collar.extents[0]
        assert prop_boxes[f"desk_{leg_k}_glide"].material[1]["roughness"] >= 0.88
    all_parts = list(prop_boxes.items())
    for i, (na, pa) in enumerate(all_parts):
        for nb, pb in all_parts[i + 1 :]:
            assert not pa.bounds.intersects(pb.bounds, eps=1.0e-6), f"Desk overlap: {na} vs {nb}"

    desk_rgb = prop_boxes["desk"].material[1]["target_linear_median"]
    prop_boxes.clear()
    crate_pose = ObjectPose3D(
        "box",
        2,
        "cc0_crate",
        "box",
        "opaque_box",
        (0.0, 0.0, 0.90),
        (0.0, -1.0, 0.0),
        0.34,
        0.32,
        0.30,
        support_surface_z=0.75,
    )
    scene._blender_spawn_opaque_enclosure(crate_pose)
    crate_rgb = prop_boxes["box_front"].material[1]["target_linear_median"]
    prop_boxes.clear()
    chair_pose = ObjectPose3D(
        "chair",
        3,
        "cc0_chair",
        "chair",
        "chair",
        (0.0, -0.7, 0.45),
        (0.0, 1.0, 0.0),
        0.50,
        0.50,
        0.90,
        has_intrinsic_front=True,
        support_surface_z=0.0,
    )
    scene._blender_spawn_oriented_chair(chair_pose)
    chair_rgb = prop_boxes["chair_backrest"].material[1]["target_linear_median"]
    assert chair_rgb[0] < desk_rgb[0] - 0.08
    assert crate_rgb[0] > desk_rgb[0] + 0.08
    assert prop_boxes["chair"].material[1]["bump_strength"] >= 0.24


def test_frosted_window_shader_gates_emission_to_camera_rays(monkeypatch, tmp_path):
    win_png = scene.generate_frosted_window_pane_png(tmp_path / "win.png", seed=3)
    links: list[tuple[str, str]] = []
    nodes_created: list[str] = []

    class _FakeSocket:
        def __init__(self, label: str) -> None:
            self.label = label
            self.default_value = 0.0

    class _FakeNode:
        def __init__(self, ntype: str) -> None:
            self.ntype = ntype
            self.uv_map = ""
            self.projection = ""
            self.operation = ""
            self.image = None
            self.inputs = {
                k: _FakeSocket(f"{ntype}.in.{k}")
                for k in (
                    "Base Color",
                    "Roughness",
                    "Specular IOR Level",
                    "Coat Weight",
                    "Coat Roughness",
                    "Emission Color",
                    "Emission Strength",
                    "Vector",
                    0,
                    1,
                )
            }
            self.outputs = {k: _FakeSocket(f"{ntype}.out.{k}") for k in ("UV", "Color", "Is Camera Ray", "Value")}

    bsdf = _FakeNode("Principled BSDF")

    class _FakeNodeList:
        def get(self, name: str):
            return bsdf if name == "Principled BSDF" else None

        def new(self, ntype: str):
            nodes_created.append(ntype)
            return _FakeNode(ntype)

    fake_mat = SimpleNamespace(
        use_nodes=False,
        node_tree=SimpleNamespace(
            nodes=_FakeNodeList(),
            links=SimpleNamespace(new=lambda src, dst: links.append((src.label, dst.label))),
        ),
    )
    fake_bpy = SimpleNamespace(
        data=SimpleNamespace(
            materials=SimpleNamespace(new=lambda name: fake_mat),
            images=SimpleNamespace(
                load=lambda path, check_existing=True: SimpleNamespace(colorspace_settings=SimpleNamespace(name=""))
            ),
        )
    )
    monkeypatch.setattr(scene, "bpy", fake_bpy)
    scene._blender_make_frosted_window_material("mat_win", win_png, emission_strength=1.65)
    assert "ShaderNodeLightPath" in nodes_created
    assert ("ShaderNodeLightPath.out.Is Camera Ray", "ShaderNodeMath.in.0") in links
    assert ("ShaderNodeMath.out.Value", "Principled BSDF.in.Emission Strength") in links


def test_bundle_c_rejects_shadow_crushed_sliver_below_min_luma(tmp_path):
    solo = np.zeros((120, 168), dtype=bool)
    solo[20:90, 32:92] = True
    partial = solo.copy()
    partial[:, 52:] = False  # 20/60 = 0.333 in [0.25, 0.40]
    beauty_calls = []

    def renderer(bp):
        def render(objs, cam, tag, mask_only):
            if tag.startswith(("c_sliver_screen_", "c_solo_s_", "c_sliver_")):
                tgt = next(o for o in objs if o.is_target)
                mask = solo if tag.startswith("c_solo_s_") else partial
                rgb = np.full((*solo.shape, 3), 185, dtype=np.uint8)
                if not mask_only:
                    beauty_calls.append(tag)
                # First beauty mimics deep crushed shadow walnut RGB [20, 7, 2]; second is lit & readable.
                rgb[mask] = (20, 7, 2) if len(beauty_calls) <= 1 else (112, 74, 52)
                return rgb, mask.astype(np.int32) * tgt.pass_index, np.ones(solo.shape, dtype=np.float32)
            return scene.raycast_cpu_passes(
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

        return render

    rows = scene._export_cf_bundle_with_renderer(
        2,
        "bundle_C_sliver",
        tmp_path / "c_luma",
        renderer,
        seed=42,
        partition="val",
        manifest=build_synthetic_test_manifest(asset_root=str(tmp_path / "assets")),
        output_mode="inspect",
    )
    assert len(rows) == 2
    assert len(beauty_calls) == 2
    assert rows[0].certificate.geometry_margins["visible_mean_luma_u8"] >= scene.BUNDLE_C_MIN_VISIBLE_LUMA_U8


@pytest.mark.parametrize("depth_m", [0.06, 0.08, 0.12])
def test_monitor_soundbar_depth_matches_direct_key_coverage_screen(prop_boxes, depth_m):
    pose = ObjectPose3D(
        "m",
        4,
        "cc0_monitor_27",
        "monitor",
        "monitor",
        (0.0, -0.32, 0.94),
        (0.0, -1.0, 0.0),
        width_m=0.36,
        depth_m=depth_m,
        height_m=0.38,
        is_occluder=True,
        support_surface_z=0.75,
    )
    assert pose.depth_m == pytest.approx(depth_m)
    scene._blender_spawn_monitor(pose)
    expected_d = scene._monitor_soundbar_depth_m(pose.depth_m)
    planes = scene._occluder_direct_key_plane_specs(pose)
    y_dock_front = planes[1][0]
    for side in ("m_dock_left", "m_dock_right"):
        wing = prop_boxes[side].bounds
        assert wing.extents[1] == pytest.approx(expected_d)
        assert wing.y_min == pytest.approx(y_dock_front)
        assert wing.y_max == pytest.approx(pose.aabb().y_max)


@pytest.mark.parametrize(
    ("archetype", "tags"),
    [
        ("open_back_enclosure", ("a_closed_present", "a_closed_deleted", "a_open_present", "a_open_deleted")),
        ("side_blocker_right", ("d_hid1", "d_hid1_w2", "d_hid2", "d_hid2_w2", "d_rev")),
    ],
)
def test_bundle_sibling_views_share_identical_scene_lighting(monkeypatch, tmp_path, archetype, tags):
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    bp = scene.generate_scene_blueprint(
        4 if archetype == "open_back_enclosure" else 3,
        seed=42,
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype=archetype,
        partition="val",
        manifest=manifest,
    )
    current_lights: list[tuple[str, Any]] = []
    render_calls: dict[str, int] = {}
    active_tag = {"val": ""}

    class _FakeSocket:
        def __init__(self) -> None:
            self.default_value: Any = None

    class _FakeBg:
        def __init__(self) -> None:
            self.inputs = {"Color": _FakeSocket(), "Strength": _FakeSocket()}

    class _FakeScene:
        def __init__(self) -> None:
            self.linked: list[Any] = []
            self.collection = SimpleNamespace(objects=SimpleNamespace(link=self.linked.append))
            self.render = SimpleNamespace(filepath="")
            self.view_settings = SimpleNamespace(exposure=0.0)
            self.camera = None
            self.world = None

        def frame_set(self, _frame: int) -> None:
            pass

    active_scene = {"obj": _FakeScene()}

    def _new_light(*, name: str, type: str):
        lamp = SimpleNamespace(
            name=name, type=type, shape="", size=0.0, size_y=0.0, energy=0.0, spread=0.0, color=None
        )
        current_lights.append((name, lamp))
        return lamp

    def _new_obj(name: str, data: Any):
        return SimpleNamespace(name=name, data=data, location=None, rotation_euler=None, matrix_world=None)

    def _fake_render(*, write_still: bool = False):
        render_calls[active_tag["val"]] = render_calls.get(active_tag["val"], 0) + 1
        fp = active_scene["obj"].render.filepath
        if write_still and fp:
            # Deliberately emit a dark frame (mean luma 40 < 80) to prove d_rev never triggers a conditional fill!
            Image.fromarray(np.full((8, 8, 3), 40, dtype=np.uint8), mode="RGB").save(fp, format="PNG")

    fake_bpy = SimpleNamespace(
        context=SimpleNamespace(scene=active_scene["obj"]),
        data=SimpleNamespace(
            cameras=SimpleNamespace(new=lambda name: SimpleNamespace(name=name, lens=0.0, sensor_width=0.0, dof=None)),
            lights=SimpleNamespace(new=_new_light),
            objects=SimpleNamespace(new=_new_obj),
            worlds=SimpleNamespace(
                new=lambda name: SimpleNamespace(
                    name=name,
                    use_nodes=False,
                    node_tree=SimpleNamespace(
                        nodes={"Background": _FakeBg()}, links=SimpleNamespace(new=lambda *a: None)
                    ),
                )
            ),
        ),
        ops=SimpleNamespace(render=SimpleNamespace(render=_fake_render)),
    )
    monkeypatch.setattr(scene, "bpy", fake_bpy)
    monkeypatch.setattr(scene, "Matrix", lambda rows: tuple(tuple(round(float(x), 6) for x in r) for r in rows))
    monkeypatch.setattr(scene, "_blender_clear_scene", lambda: (current_lights.clear(), _reset_scene()))
    monkeypatch.setattr(scene, "_blender_spawn_object", lambda *a, **kw: [])
    monkeypatch.setattr(scene, "_blender_spawn_box", lambda name, *a, **kw: SimpleNamespace(name=name))
    for fn_name in (
        "_blender_make_material",
        "_blender_make_pbr_surface_material",
        "_blender_make_dark_walnut_pbr_material",
        "_blender_make_woven_cloth_material",
        "_blender_make_textured_image_material",
        "_blender_make_frosted_window_material",
    ):
        monkeypatch.setattr(scene, fn_name, lambda name, *a, **kw: name)
    for fn_name in (
        "_blender_apply_scale",
        "_blender_apply_metric_uv_layer",
        "_blender_apply_planar_box_uvs",
        "_blender_apply_box_page_uvs",
        "_blender_apply_soundbar_box_uvs",
        "_blender_apply_box_bevel",
        "_blender_setup_pass_compositor",
    ):
        monkeypatch.setattr(scene, fn_name, lambda *a, **kw: None)
    monkeypatch.setattr(scene, "configure_cycles_cuda", lambda *a, **kw: {})
    monkeypatch.setattr(scene, "_verify_scene_evaluated_physics", lambda *a, **kw: {"evaluated_tri_count": 100})
    monkeypatch.setattr(
        scene,
        "_blender_load_single_channel_exr",
        lambda _p: np.zeros((bp.render_config.height_px, bp.render_config.width_px), dtype=np.float32),
    )

    def _reset_scene():
        sc = _FakeScene()
        active_scene["obj"] = sc
        fake_bpy.context.scene = sc

    render_fn = scene._make_blender_render_fn(bp, tmp_path / "passes", {}, allow_procedural_fallback=True)
    cam_front = bp.cameras[0]
    cam_rear = scene.CameraSpec(
        view_id="view_rear",
        position_world=(0.0, 1.35, 1.18),
        look_at_world=cam_front.look_at_world,
        focal_length_mm_eq=cam_front.focal_length_mm_eq,
        pitch_deg=cam_front.pitch_deg,
        roll_deg=0.0,
        width_px=cam_front.width_px,
        height_px=cam_front.height_px,
    )
    objs_present = bp.objects
    objs_deleted = tuple(o for o in bp.objects if not o.is_target)

    light_sigs: dict[str, tuple[Any, ...]] = {}
    for tag in tags:
        active_tag["val"] = tag
        use_rear = "open" in tag or tag == "d_rev"
        use_objs = objs_deleted if ("deleted" in tag or tag.endswith("_w2")) else objs_present
        render_fn(use_objs, cam_rear if use_rear else cam_front, tag, False)
        obj_by_data = {id(o.data): o for o in active_scene["obj"].linked}
        sig = tuple(
            sorted(
                (
                    lname,
                    lamp.type,
                    lamp.shape,
                    round(float(lamp.size), 6),
                    round(float(lamp.size_y), 6),
                    round(float(lamp.energy), 6),
                    round(float(lamp.spread), 6),
                    obj_by_data[id(lamp)].location,
                    obj_by_data[id(lamp)].rotation_euler,
                    obj_by_data[id(lamp)].matrix_world,
                )
                for lname, lamp in current_lights
            )
        )
        assert not any(name in ("RearRoomSoftBounce", "RevealSoftBounce") for name, _ in current_lights)
        light_sigs[tag] = sig

    assert len(set(light_sigs.values())) == 1, f"Lighting varied across sibling views: {light_sigs}"
    if "d_rev" in render_calls:
        # Exactly 1 mask render + 1 beauty render (no conditional dark-frame re-render).
        assert render_calls["d_rev"] == 2


def test_cubby_shelf_light_direct_cone_strictly_inside_rear_mouth(monkeypatch):
    lamp = SimpleNamespace(name="lamp")
    obj = SimpleNamespace()
    data = SimpleNamespace(
        lights=SimpleNamespace(new=lambda **kw: lamp),
        objects=SimpleNamespace(new=lambda name, data: obj),
    )
    monkeypatch.setattr(scene, "bpy", SimpleNamespace(data=data))
    box = AABB3D(-0.17, 0.0, 0.75, 0.17, 0.32, 1.05)
    sc = SimpleNamespace(collection=SimpleNamespace(objects=SimpleNamespace(link=lambda _o: None)))
    scene._spawn_cubby_shelf_light(sc, box)
    rx = float(obj.rotation_euler[0])
    half_spread = 0.5 * float(lamp.spread)
    # Rear-most cone ray angle relative to straight down (-Z): <= 0 guarantees 0 direct rays exit past y_max!
    rear_angle_rad = rx + half_spread
    assert rear_angle_rad <= 0.0
    rear_strip_edge_y = float(obj.location[1]) + 0.5 * float(lamp.size_y) * float(np.cos(rx))
    assert rear_strip_edge_y < box.y_max - 0.01
    floor_hit_y = rear_strip_edge_y + (float(obj.location[2]) - box.z_min) * float(np.tan(rear_angle_rad))
    assert floor_hit_y < box.y_max - 0.01
    assert lamp.energy <= 0.35


def test_p4_procedural_textures_and_exposure_lock(tmp_path):
    assert pytest.approx(-0.28) == scene.INDOOR_EXPOSURE_EV
    felt_seamed = np.asarray(
        Image.open(scene.generate_acoustic_felt_panel_png(tmp_path / "felt.png", with_seams=True, seed=42)).convert(
            "RGB"
        ),
        dtype=np.float32,
    )
    felt_plain = np.asarray(
        Image.open(scene.generate_acoustic_felt_panel_png(tmp_path / "mat.png", with_seams=False, seed=42)).convert(
            "RGB"
        ),
        dtype=np.float32,
    )
    assert felt_seamed.shape == (512, 512, 3) and felt_seamed.std() >= 6.0
    assert felt_plain.shape == (512, 512, 3) and felt_plain.std() >= 4.0
    assert float(felt_seamed[:, 128].mean()) < float(felt_seamed[:, 64].mean()) - 6.0  # crisp recessed vertical seam

    lcd = np.asarray(
        Image.open(scene.generate_lcd_screen_reflection_png(tmp_path / "lcd.png", seed=11)).convert("RGB"),
        dtype=np.float32,
    )
    assert lcd.shape == (512, 512, 3) and 4.0 <= lcd.std() <= 25.0 and lcd.mean() <= 50.0
    assert float(lcd[64:140, :].mean()) > float(lcd[372:448, :].mean()) + 5.0  # subtle vertical room gradient

    nb_cov = np.asarray(
        Image.open(scene.generate_notebook_cover_texture_png(tmp_path / "nb.png", seed=5)).convert("RGB"),
        dtype=np.float32,
    )
    assert nb_cov.shape == (512, 512, 3) and nb_cov.std() >= 12.0

    stucco = np.asarray(
        Image.open(scene.generate_outdoor_stucco_wall_png(tmp_path / "stucco.png", seed=13)).convert("RGB"),
        dtype=np.float32,
    )
    assert stucco.shape == (512, 512, 3) and stucco.std() >= 10.0

    pages = np.asarray(
        Image.open(scene.generate_page_block_texture_png(tmp_path / "pages.png", seed=3)).convert("RGB"),
        dtype=np.float32,
    )
    assert pages.shape == (512, 512, 3) and 10.0 <= pages.std() <= 20.0 and float(pages.min()) >= 150.0

    grille = np.asarray(
        Image.open(scene.generate_soundbar_grille_texture_png(tmp_path / "sb.png")).convert("RGB"),
        dtype=np.float32,
    )
    assert grille.shape == (512, 512, 3) and grille.std() >= 18.0

    for style_id in ("val_coastal_horizon", "val_bauhaus_arch", "train_alpine_landscape", "sealed_wheat_cypress"):
        art = np.asarray(
            Image.open(scene.generate_procedural_wall_art_png(style_id, tmp_path / f"{style_id}.png")).convert("RGB"),
            dtype=np.float32,
        )
        assert art.shape == (768, 1024, 3) and art.std() > 15.0


def test_desk_divider_uses_acoustic_felt_texture_and_dark_oxide_screws(monkeypatch, tmp_path):
    spawned: dict[str, tuple[tuple[float, float, float], dict[str, Any]]] = {}
    tex_calls: list[str] = []

    def capture(name, center, extents, pass_index, rgb, **kwargs):
        spawned[name] = (rgb, {"bounds": AABB3D.from_center_extents(center, extents), **kwargs})
        return SimpleNamespace(name=name)

    monkeypatch.setattr(scene, "bpy", object())
    monkeypatch.setattr(scene, "_blender_spawn_box", capture)
    for fn in (
        "_blender_make_material",
        "_blender_make_dark_walnut_pbr_material",
        "_blender_make_woven_cloth_material",
    ):
        monkeypatch.setattr(scene, fn, lambda name, *a, **kw: name)
    monkeypatch.setattr(
        scene,
        "_blender_make_textured_image_material",
        lambda name, image_path, *a, **kw: (tex_calls.append(str(image_path)), name)[1],
    )
    for fn in (
        "_blender_apply_scale",
        "_blender_apply_metric_uv_layer",
        "_blender_apply_planar_box_uvs",
        "_blender_apply_box_bevel",
    ):
        monkeypatch.setattr(scene, fn, lambda *a, **kw: None)

    pose = ObjectPose3D(
        "div",
        4,
        "cc0_desk_divider",
        "desk divider",
        "desk_divider",
        (0.0, -0.39, 0.85),
        (0.0, 1.0, 0.0),
        width_m=0.56,
        depth_m=0.06,
        height_m=0.20,
        is_occluder=True,
        support_surface_z=0.75,
    )
    parts = scene._blender_spawn_desk_divider(pose, texture_cache_dir=tmp_path, partition="val")
    assert len(parts) == 17
    assert any(f"acoustic_felt_val_{scene.TEX_GEN_VERSION}_512.png" in p for p in tex_calls)
    for tag in ("fl", "fr", "bl", "br"):
        s_rgb, s_meta = spawned[f"div_screw_{tag}"]
        assert max(s_rgb) <= 0.12  # dark black-oxide screws, not bright grey squares
        assert s_meta["roughness"] >= 0.42


def test_monitor_uses_standby_led_and_lcd_reflection_material(monkeypatch, tmp_path):
    spawned_rgb: dict[str, tuple[float, float, float]] = {}
    tex_calls: list[str] = []
    lcd_png_seen: list[Any] = []

    monkeypatch.setattr(scene, "bpy", SimpleNamespace(data=SimpleNamespace(materials=object())))
    monkeypatch.setattr(
        scene,
        "_blender_spawn_box",
        lambda name, center, extents, pass_index, rgb, **kw: (
            spawned_rgb.__setitem__(name, rgb),
            SimpleNamespace(name=name),
        )[1],
    )
    for fn in (
        "_blender_make_material",
        "_blender_make_dark_walnut_pbr_material",
        "_blender_make_woven_cloth_material",
    ):
        monkeypatch.setattr(scene, fn, lambda name, *a, **kw: name)
    monkeypatch.setattr(
        scene,
        "_blender_make_lcd_screen_material",
        lambda name, rgb, *, reflection_png=None: (lcd_png_seen.append(reflection_png), name)[1],
    )
    monkeypatch.setattr(
        scene,
        "_blender_make_textured_image_material",
        lambda name, image_path, *a, **kw: (tex_calls.append(str(image_path)), name)[1],
    )
    for fn in (
        "_blender_apply_scale",
        "_blender_apply_metric_uv_layer",
        "_blender_apply_planar_box_uvs",
        "_blender_apply_box_page_uvs",
        "_blender_apply_soundbar_box_uvs",
        "_blender_apply_box_bevel",
    ):
        monkeypatch.setattr(scene, fn, lambda *a, **kw: None)

    pose = ObjectPose3D(
        "mon",
        4,
        "cc0_monitor_27",
        "monitor",
        "monitor",
        (0.0, -0.32, 0.94),
        (0.0, -1.0, 0.0),
        width_m=0.36,
        depth_m=0.08,
        height_m=0.38,
        is_occluder=True,
        support_surface_z=0.75,
    )
    parts = scene._blender_spawn_monitor(pose, texture_cache_dir=tmp_path, partition="val")
    assert len(parts) == 20
    assert lcd_png_seen and lcd_png_seen[0] is not None and lcd_png_seen[0].exists()
    assert f"_{scene.TEX_GEN_VERSION}_" in lcd_png_seen[0].name
    assert any(f"riser_cover_val_nb_bot_{scene.TEX_GEN_VERSION}_512.png" in p for p in tex_calls)
    assert any(f"riser_cover_val_nb_top_{scene.TEX_GEN_VERSION}_512.png" in p for p in tex_calls)
    led_r, led_g, led_b = spawned_rgb["mon_status_led"]
    assert max(led_r, led_g, led_b) <= 0.10 and led_r >= led_g  # dim standby amber, never bright green


def test_sliver_reference_edge_x_takes_extreme_corner_projection():
    occ = ObjectPose3D(
        "occ",
        4,
        "cc0_open_top_crate",
        "open top box",
        "open_top_box",
        (0.0, -0.16, 0.85),
        (0.0, 1.0, 0.0),
        width_m=0.40,
        depth_m=0.36,
        height_m=0.20,
        is_occluder=True,
        support_surface_z=0.75,
    )
    # Camera left of right edge (x=-0.30 < +0.20): front-right corner (y=-0.34) projects farther +X than rear-right (y=+0.02)!
    cam_left = scene.CameraSpec(
        view_id="v1",
        position_world=(-0.30, -1.40, 1.05),
        look_at_world=(0.0, 0.0, 0.82),
        focal_length_mm_eq=30.0,
        pitch_deg=-10.0,
        roll_deg=0.0,
        width_px=168,
        height_px=120,
    )
    proj_r = scene._sliver_reference_edge_x(occ, (occ,), cam_left, "open_top_enclosure", 1.0, 0.25)
    front_proj = -0.30 + (0.20 - (-0.30)) * ((0.25 - (-1.40)) / (-0.34 - (-1.40)))
    rear_proj = -0.30 + (0.20 - (-0.30)) * ((0.25 - (-1.40)) / (0.02 - (-1.40)))
    assert front_proj > rear_proj
    assert proj_r == pytest.approx(front_proj)

    # Camera right of right edge (x=+0.50 > +0.20): rear-right corner projects farther +X than front-right!
    cam_right = scene.CameraSpec(
        view_id="v1",
        position_world=(0.50, -1.40, 1.05),
        look_at_world=(0.0, 0.0, 0.82),
        focal_length_mm_eq=30.0,
        pitch_deg=-10.0,
        roll_deg=0.0,
        width_px=168,
        height_px=120,
    )
    proj_r2 = scene._sliver_reference_edge_x(occ, (occ,), cam_right, "open_top_enclosure", 1.0, 0.25)
    rear_proj2 = 0.50 + (0.20 - 0.50) * ((0.25 - (-1.40)) / (0.02 - (-1.40)))
    assert proj_r2 == pytest.approx(rear_proj2)


def test_balanced_archetypes_eliminate_visible_vs_hidden_divider_shortcut(tmp_path):
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    vis_archs: set[str | None] = set()
    vis_occ_labels: set[str] = set()
    for fi in range(60):
        bp = scene.generate_scene_blueprint(
            fi,
            seed=4301,
            task_family="T1",
            sub_bucket="clear_visible",
            environment="indoor",
            partition="val",
            manifest=manifest,
        )
        vis_archs.add(bp.hidden_archetype)
        occ = next((o for o in bp.objects if o.object_id == bp.occluder_object_id), None)
        if occ is not None:
            vis_occ_labels.add(occ.label)
            assert not bp.is_opaque_enclosure
    assert {
        "wide_low_divider",
        "open_top_enclosure",
        "open_back_enclosure",
        "side_blocker_right",
        "side_blocker_left",
    } <= vis_archs
    assert "desk divider" in vis_occ_labels

    t2_cons_archs = {
        scene.generate_scene_blueprint(
            fi,
            seed=4301,
            task_family="T2",
            sub_bucket="consistent",
            environment="indoor",
            partition="val",
            manifest=manifest,
        ).hidden_archetype
        for fi in range(20)
    }
    assert {"side_blocker_left", "side_blocker_right"} == t2_cons_archs


def test_t2_reveal_rejects_dark_and_headless_elephant_slivers(tmp_path):
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    bp = scene.generate_scene_blueprint(
        7,
        seed=4301,
        task_family="T2",
        sub_bucket="reveals",
        environment="indoor",
        force_hidden_archetype="side_blocker_right",
        partition="val",
        manifest=manifest,
    )
    tgt = next(o for o in bp.objects if o.is_target)
    el_assets = tuple(
        replace(a, sha256=scene.CARVED_ELEPHANT_GLTF_SHA256) if a.asset_id == tgt.asset_id else a for a in bp.assets
    )
    # Orient elephant head to camera-left (yaw=0 -> head at local -X = world -X)
    el_tgt = replace(tgt, forward_world=(0.0, 1.0, 0.0), local_forward_axis=(0.0, 1.0, 0.0))
    bp_el = replace(bp, assets=el_assets, objects=tuple(el_tgt if o.is_target else o for o in bp.objects))
    cam = scene.CameraSpec(
        view_id="v2",
        position_world=(0.0, -1.4, 1.05),
        look_at_world=(0.0, 0.0, 0.85),
        focal_length_mm_eq=30.0,
        pitch_deg=-10.0,
        roll_deg=0.0,
        width_px=168,
        height_px=120,
    )

    solo = np.zeros((120, 168), dtype=np.int32)
    solo[30:90, 40:100] = el_tgt.pass_index
    vis_hind = np.zeros_like(solo)
    vis_hind[30:90, 70:100] = el_tgt.pass_index  # right half only -> left head completely occluded!
    vis_head = np.zeros_like(solo)
    vis_head[30:90, 40:70] = el_tgt.pass_index  # left half -> head 100% visible!

    def _stats(ratio: float) -> ObjectVisibilityStats:
        vis_px = int(round(3600 * ratio))
        return ObjectVisibilityStats(
            object_id=el_tgt.object_id,
            pass_index=el_tgt.pass_index,
            visible_pixels=vis_px,
            unoccluded_pixels_solo=3600,
            frame_area_fraction=vis_px / (168.0 * 120.0),
            post_resize_min_side_px=30.0,
            proj_u_center_norm=0.42,
            proj_x_min_norm=0.24,
            proj_x_max_norm=0.60,
            depth_q05_m=1.35,
            depth_q50_m=1.40,
            depth_q95_m=1.45,
            euclid_q05_m=1.35,
            euclid_q95_m=1.45,
            luminance_rms_contrast=0.22,
            front_back_landmarks_visible=True,
            largest_component_pixels=vis_px,
            largest_component_min_side_px=30.0,
        )

    xs = np.arange(168)[None, :]
    lit_rgb = np.full((120, 168, 3), 140, dtype=np.uint8)
    lit_rgb[:, :] = np.where((xs % 4 < 2)[..., None], (118, 86, 62), (68, 48, 36)).astype(np.uint8)
    dark_rgb = np.full((120, 168, 3), 26, dtype=np.uint8)

    assert "reveal_low_unoccluded_ratio" in (
        scene._visible_target_recognizability_error(
            bp_el, el_tgt, cam, vis_head, solo, lit_rgb, _stats(0.25), min_unoccluded_ratio=0.40
        )
        or ""
    )
    assert "visible_low_luma" in (
        scene._visible_target_recognizability_error(
            bp_el, el_tgt, cam, vis_head, solo, dark_rgb, _stats(0.50), min_unoccluded_ratio=0.40
        )
        or ""
    )
    assert "elephant_head_occluded" in (
        scene._visible_target_recognizability_error(
            bp_el, el_tgt, cam, vis_hind, solo, lit_rgb, _stats(0.50), min_unoccluded_ratio=0.40
        )
        or ""
    )
    assert (
        scene._visible_target_recognizability_error(
            bp_el, el_tgt, cam, vis_head, solo, lit_rgb, _stats(0.50), min_unoccluded_ratio=0.40
        )
        is None
    )


def test_indoor_off_theme_prop_filter_excludes_bunsen_and_cigarette_without_exhaustion(tmp_path):
    base_m = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    val_heroes = [h for h in base_m.heroes if h.partition == "val"]
    val_clutter = [c for c in base_m.clutter if c.partition == "val"]
    bad_hero = replace(val_heroes[0], asset_id="hero_99_bunsen_burner", referent="lab burner")
    bad_clutter = replace(val_clutter[0], asset_id="clutter_99_cigarette_pack", referent="kentucky box")
    patched_m = replace(base_m, heroes=(*base_m.heroes, bad_hero), clutter=(*base_m.clutter, bad_clutter))
    rng = random.Random(123)
    for _ in range(40):
        rec, ref, *_ = scene._select_hero_for_scene(rng, partition="val", manifest=patched_m, environment="indoor")
        assert "bunsen" not in rec.asset_id.lower() and "burner" not in ref.lower()
    surf = scene.SupportSurface("desk_top", -0.95, 0.95, -0.48, 0.48, 0.75)
    for _ in range(20):
        _, c_assets = scene._non_overlapping_distractors(
            rng,
            environment="indoor",
            surface=surf,
            reserved_boxes=[],
            start_pass_index=10,
            partition="val",
            manifest_clutter=(bad_clutter, *val_clutter),
            asset_root=patched_m.asset_root,
        )
        assert all("cigarette" not in a.asset_id.lower() for a in c_assets)
    # Graceful non-exhausting fallback if pool contains ONLY off-theme items
    only_bad = replace(base_m, heroes=(bad_hero,))
    rec_fb, *_ = scene._select_hero_for_scene(rng, partition="val", manifest=only_bad, environment="indoor")
    assert rec_fb.asset_id == bad_hero.asset_id


def test_t2_presence_bare_mcq_uses_status_stem_with_zero_4gram_overlap():
    def _ngrams4(txt: str) -> set[tuple[str, ...]]:
        txt = txt.replace(phrasing.INSPECT_FORMAT_INSTRUCTION, "")
        toks = re.findall(r"[a-z0-9]+", txt.lower())
        return {tuple(toks[i : i + 4]) for i in range(len(toks) - 3)}

    nouns = {
        "train": "ceramic coffee mug",
        "val": "cobalt enamel pitcher",
        "sealed_test": "terracotta flower vase",
    }
    tids: dict[str, set[str]] = {"train": set(), "val": set(), "sealed_test": set()}
    grams: dict[str, set[tuple[str, ...]]] = {"train": set(), "val": set(), "sealed_test": set()}
    for pi, part in enumerate(("train", "val", "sealed_test")):
        rng = random.Random(200 + pi)
        for ev, seen, ans, nxt, sb in (
            ("visible", "photo2", "yes", "none", "reveals"),
            ("hidden", "none", "unknown", "left", "still_hidden"),
        ):
            slot = phrasing.QASlotSpec(
                "T2",
                sb,
                nouns[part],
                "desk",
                None,
                None,
                "monitor",
                "camera",
                "presence",
                ev,
                seen,
                ans,
                nxt,
                (nxt,),
                "photo2",
            )
            for _ in range(8):
                mcq = phrasing.build_bare_mcq_sample(slot, rng, partition=part)  # type: ignore[arg-type]
                ins = phrasing.build_inspect_sample(slot, rng, partition=part)  # type: ignore[arg-type]
                first_line = mcq.prompt.splitlines()[0].lower()
                assert "which photo" not in first_line
                assert "where should the camera move" not in first_line
                assert "photo 2" in ins.prompt.lower()
                if part == "val":
                    assert first_line.startswith("based on both photos, what is the status for")
                tids[part].update((mcq.template_id, ins.template_id))
                grams[part].update(_ngrams4(mcq.prompt))
                grams[part].update(_ngrams4(ins.prompt))
    for pa, pb in (("train", "val"), ("train", "sealed_test"), ("val", "sealed_test")):
        assert not (tids[pa] & tids[pb])
        assert not (grams[pa] & grams[pb])


def test_outdoor_visible_walls_receive_stucco_texture_and_base_plinth(monkeypatch, tmp_path):
    """#345: outdoor-tagged scenes now render inside crisp enclosed 2K PBR rooms (zero stretched concrete backdrop!)."""
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    bp = scene.generate_scene_blueprint(
        10, seed=4301, task_family="T1", sub_bucket="hidden", environment="outdoor", partition="val", manifest=manifest
    )
    spawned_names: list[str] = []
    tex_paths: list[str] = []

    monkeypatch.setattr(
        scene,
        "bpy",
        SimpleNamespace(
            context=SimpleNamespace(
                scene=SimpleNamespace(render=SimpleNamespace(filepath=""), frame_set=lambda _f: None)
            ),
            ops=SimpleNamespace(render=SimpleNamespace(render=lambda **_kw: None)),
        ),
    )
    monkeypatch.setattr(scene, "_blender_clear_scene", lambda: None)
    monkeypatch.setattr(scene, "_blender_spawn_object", lambda *a, **kw: [])
    monkeypatch.setattr(
        scene,
        "_blender_spawn_box",
        lambda name, *a, **kw: (spawned_names.append(name), SimpleNamespace(name=name))[1],
    )
    monkeypatch.setattr(
        scene,
        "_blender_make_textured_image_material",
        lambda name, image_path, *a, **kw: (tex_paths.append(str(image_path)), name)[1],
    )
    monkeypatch.setattr(
        scene,
        "_blender_make_frosted_window_material",
        lambda name, image_path, *a, **kw: (tex_paths.append(str(image_path)), name)[1],
    )
    for fn in (
        "_blender_make_material",
        "_blender_make_pbr_surface_material",
        "_blender_make_dark_walnut_pbr_material",
    ):
        monkeypatch.setattr(scene, fn, lambda name, *a, **kw: name)
    for fn in (
        "_add_subtle_drywall_stipple_to_material",
        "_blender_apply_metric_uv_layer",
        "_blender_apply_box_page_uvs",
        "_blender_apply_planar_box_uvs",
        "_blender_apply_box_bevel",
        "_blender_apply_scale",
        "_blender_setup_camera_and_lighting",
        "_blender_setup_pass_compositor",
    ):
        monkeypatch.setattr(scene, fn, lambda *a, **kw: None)
    monkeypatch.setattr(scene, "configure_cycles_cuda", lambda *a, **kw: {})
    monkeypatch.setattr(scene, "_verify_scene_evaluated_physics", lambda *a, **kw: {"evaluated_tri_count": 100})
    monkeypatch.setattr(scene, "_blender_load_single_channel_exr", lambda _p: np.zeros((8, 8), dtype=np.float32))

    rfn = scene._make_blender_render_fn(bp, tmp_path / "passes", {}, allow_procedural_fallback=True)
    rfn(bp.objects, bp.cameras[0], "out_mask", True)
    assert {"room_floor", "room_wall_back", "room_baseboard_back", "room_chair_rail_back"} <= set(spawned_names)
    assert "visible_wall_0" not in spawned_names
    assert any("frosted_window_val_" in p and f"_{scene.TEX_GEN_VERSION}_512.png" in p for p in tex_paths)


def test_gate2_codex_1_t1_side_blocker_suppresses_side_uniformly_and_balances_symmetric(tmp_path):
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    # Side-blocker layouts suppress side probes identically across visible, hidden, and absent (0 blocker->side leak!).
    for sb in ("clear_visible", "messy_visible", "hidden", "absent"):
        for arch in ("side_blocker_right", "side_blocker_left"):
            bp = scene.generate_scene_blueprint(
                4,
                seed=42,
                task_family="T1",
                sub_bucket=sb,
                environment="indoor",
                force_opaque_enclosure=False,
                force_hidden_archetype=arch,
                partition="val",
                manifest=manifest,
            )
            recs = scene.certify_and_export_blueprint_cpu(bp, tmp_path / f"{sb}_{arch}")
            if recs:
                assert all(not r.id.endswith("_side") and r.inspect_answer not in ("left", "right") for r in recs)
    # Symmetric layouts vary sign independently of small occ_x shift.
    signs_pos_occ = {scene._visible_target_side_sign("wide_low_divider", 0.08, tie_seed=s) for s in range(8)}
    signs_neg_occ = {scene._visible_target_side_sign("wide_low_divider", -0.08, tie_seed=s) for s in range(8)}
    assert signs_pos_occ == {-1.0, 1.0} and signs_neg_occ == {-1.0, 1.0}


def test_gate2_codex_2_t2_shares_signed_orbit_direction_across_sub_buckets():
    def _signed_delta_az(bp: scene.SceneBlueprint) -> float:
        cx, cy, _ = bp.scaffold.occluder_box.center
        c1, c2 = bp.cameras[0], bp.cameras[1]
        a1 = float(np.degrees(np.arctan2(c1.position_world[0] - cx, -(c1.position_world[1] - cy))))
        a2 = float(np.degrees(np.arctan2(c2.position_world[0] - cx, -(c2.position_world[1] - cy))))
        return a2 - a1

    by_bucket: dict[str, list[float]] = {}
    for sb in ("reveals", "reveals_order_swap", "still_hidden", "consistent"):
        deltas = []
        for fi in range(8):
            bp = scene.generate_scene_blueprint(fi, seed=42, task_family="T2", sub_bucket=sb, environment="indoor")
            deltas.append(_signed_delta_az(bp))
        by_bucket[sb] = deltas
        assert any(d > 0.0 for d in deltas) and any(d < 0.0 for d in deltas), f"{sb}: {deltas}"
    # Every sub-bucket shares the exact same camera-pair sign schedule across fi=0..7!
    for fi in range(8):
        signs = {np.sign(by_bucket[sb][fi]) for sb in ("reveals", "reveals_order_swap", "still_hidden", "consistent")}
        assert len(signs) == 1, f"fi={fi} orbit signs diverged: { {sb: by_bucket[sb][fi] for sb in by_bucket} }"


def test_gate2_codex_3_mcq_abstention_parity_and_cf_sibling_prompt_freeze(tmp_path):
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    # Standard T2 train Bare MCQs MUST keep include_abstention_option=True on visible rows (no 0.90 omission cue!).
    bp_vis = scene.generate_scene_blueprint(
        3, seed=42, task_family="T2", sub_bucket="reveals", environment="indoor", partition="train", manifest=manifest
    )
    recs_vis = scene.certify_and_export_blueprint_cpu(bp_vis, tmp_path / "std_t2", output_mode="mcq_bare")
    assert len(recs_vis) == 4
    assert all(r.include_abstention_option is True for r in recs_vis)
    assert all(r.certificate.extra.get("mcq_cohort") == "abstention_enabled" for r in recs_vis)

    # CF Bundle D train Bare MCQs freeze prompt, template_id, option set & (A)-(D) permutation across all 3 siblings!
    d_rows = scene.certify_and_export_bundle_cpu(
        3,
        "bundle_D_twoview",
        tmp_path / "bnd_d",
        seed=42,
        partition="train",
        manifest=manifest,
        output_mode="mcq_bare",
    )
    assert len(d_rows) == 3
    by_cell = {r.cell_id: r for r in d_rows}
    assert by_cell["reveals"].question == by_cell["reveals_order_swap"].question == by_cell["still_hidden"].question
    tids = {r.certificate.extra["template_id"] for r in d_rows}
    assert len(tids) == 1
    assert by_cell["reveals"].answer == by_cell["reveals_order_swap"].answer
    assert by_cell["still_hidden"].answer != by_cell["reveals"].answer


def test_gate2_codex_4_8_t2_mcqs_zero_4gram_on_shared_manifest_referents_and_explicit_partition(tmp_path):
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    grams: dict[str, set[tuple[str, ...]]] = {"train": set(), "val": set(), "sealed_test": set()}
    for pi, part in enumerate(("train", "val", "sealed_test")):
        rng = random.Random(900 + pi)
        # Include shared multi-word referents like "coffee grinder" and "flower pot" explicitly!
        refs = sorted({h.referent for h in manifest.heroes if h.partition == part} | {"coffee grinder", "flower pot"})
        for tr in refs:
            for qkind, ans in (("presence", "yes"), ("side", "left")):
                for ev, seen, nxt, sb in (
                    ("visible", "photo2", "none", "reveals"),
                    ("hidden", "none", "left", "still_hidden"),
                ):
                    slot = phrasing.QASlotSpec(
                        "T2",
                        sb,
                        tr,
                        "desk",
                        "monitor",
                        None,
                        "monitor",
                        "camera",
                        qkind,
                        ev,
                        seen,
                        "unknown" if ev == "hidden" else ans,
                        nxt,
                        (nxt,),
                        "photo2",
                    )
                    for _ in range(4):
                        mcq = phrasing.build_bare_mcq_sample(slot, rng, partition=part)  # type: ignore[arg-type]
                        ins = phrasing.build_inspect_sample(slot, rng, partition=part)  # type: ignore[arg-type]
                        qline = mcq.prompt.splitlines()[0].lower()
                        assert not any(
                            tok in qline
                            for tok in ("next:", "next from", "pick next", "give next", "camera move", "camera step")
                        )
                        grams[part].update(extract_text_ngrams(mcq.prompt, n=4, strip_inspect_schema=True))
                        if qkind == "presence":
                            grams[part].update(extract_text_ngrams(ins.prompt, n=4, strip_inspect_schema=True))
    assert ("the", "coffee", "grinder", "on") not in (grams["train"] & grams["val"])
    for pa, pb in (("train", "val"), ("train", "sealed_test"), ("val", "sealed_test")):
        assert not (grams[pa] & grams[pb]), f"{pa}<->{pb}: {sorted(grams[pa] & grams[pb])[:6]}"

    slot_p = phrasing.QASlotSpec(
        "T2",
        "reveals",
        "mug",
        "desk",
        None,
        None,
        "monitor",
        "camera",
        "presence",
        "visible",
        "photo2",
        "yes",
        "none",
        ("none",),
        "photo2",
    )
    with pytest.raises(ValueError, match="Explicit partition"):
        phrasing.build_bare_mcq_sample(slot_p, random.Random(1), partition=None)


def test_gate2_codex_5_strict_luma_no_max_channel_escape_and_elephant_head_at_080(tmp_path):
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    bp = scene.generate_scene_blueprint(
        7, seed=4301, task_family="T2", sub_bucket="reveals", environment="indoor", partition="val", manifest=manifest
    )
    tgt = next(o for o in bp.objects if o.is_target)
    el_assets = tuple(
        replace(a, sha256=scene.CARVED_ELEPHANT_GLTF_SHA256) if a.asset_id == tgt.asset_id else a for a in bp.assets
    )
    el_tgt = replace(tgt, forward_world=(0.0, 1.0, 0.0), local_forward_axis=(0.0, 1.0, 0.0))
    bp_el = replace(bp, assets=el_assets, objects=tuple(el_tgt if o.is_target else o for o in bp.objects))
    cam = scene.CameraSpec(
        view_id="v2",
        position_world=(0.0, -1.4, 1.05),
        look_at_world=(0.0, 0.0, 0.85),
        focal_length_mm_eq=30.0,
        pitch_deg=-10.0,
        roll_deg=0.0,
        width_px=168,
        height_px=120,
    )
    solo = np.zeros((120, 168), dtype=np.int32)
    solo[30:90, 40:100] = el_tgt.pass_index  # 60x60 = 3600 px
    # Pure dark red (100, 0, 0) has Rec.709 luma 21.26 < 38.0 even though peak channel 100 > 58 -> MUST reject!
    dark_red = np.zeros((120, 168, 3), dtype=np.uint8)
    dark_red[:, :, 0] = 100
    full_stats = ObjectVisibilityStats(
        el_tgt.object_id,
        el_tgt.pass_index,
        3600,
        3600,
        0.18,
        60.0,
        0.42,
        0.24,
        0.60,
        1.3,
        1.4,
        1.5,
        1.3,
        1.5,
        0.25,
        True,
        3600,
        60.0,
    )
    err_red = scene._visible_target_recognizability_error(bp_el, el_tgt, cam, solo, solo, dark_red, full_stats)
    assert err_red is not None and err_red.startswith("visible_low_luma:")

    # Hide ONLY the upper-left head third (36x20 = 720 px) -> 2880/3600 = 0.80 whole-body visible -> MUST reject!
    vis_no_head = solo.copy()
    vis_no_head[30:66, 40:60] = 0
    lit_rgb = np.full((120, 168, 3), 140, dtype=np.uint8)
    stats_80 = ObjectVisibilityStats(
        el_tgt.object_id,
        el_tgt.pass_index,
        2880,
        3600,
        0.14,
        60.0,
        0.45,
        0.24,
        0.60,
        1.3,
        1.4,
        1.5,
        1.3,
        1.5,
        0.25,
        True,
        2880,
        60.0,
    )
    err_head = scene._visible_target_recognizability_error(bp_el, el_tgt, cam, vis_no_head, solo, lit_rgb, stats_80)
    assert err_head is not None and err_head.startswith("elephant_head_occluded:")


def test_gate2_opus_1_hidden_solo_luma_and_bucket_reject_counts(tmp_path):
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    bp = scene.generate_scene_blueprint(
        0, seed=42, task_family="T1", sub_bucket="hidden", environment="indoor", partition="val", manifest=manifest
    )

    def dark_solo_render(objs, cam, tag, mask_only):
        rgb, idx, z = scene.raycast_cpu_passes(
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
        if len(objs) == 1 and objs[0].is_target:
            rgb = np.full_like(rgb, 140)
            rgb[np.rint(idx).astype(np.int32) == objs[0].pass_index] = (18, 16, 15)
        return rgb, idx, z

    reason: dict[str, str] = {}
    counts: dict[str, int] = {}
    rows = scene._certify_and_export_with_renderer(
        bp, tmp_path / "hid_dark", dark_solo_render, drop_reason_out=reason, reject_counts_out=counts
    )
    assert rows == []
    assert reason["reason"].startswith("t1_hidden_recognizability:solo_low_luma:")
    assert reason["bucket"] == "T1:hidden"
    assert counts.get("T1:hidden:t1_hidden_recognizability") == 1


def test_gate2_codex_6_7_and_carbon_elephant_profile_and_atomic_png(tmp_path):
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    # Codex #6 + Opus #5/LOW: force_opaque_enclosure=True on visible buckets exports is_opaque_enclosure=False & desk query region!
    for sb in ("clear_visible", "messy_visible"):
        bp_v = scene.generate_scene_blueprint(
            9,
            seed=42,
            task_family="T1",
            sub_bucket=sb,
            environment="indoor",
            force_opaque_enclosure=True,
            manifest=manifest,
        )
        assert bp_v.is_opaque_enclosure is False
        assert len(bp_v.scaffold.support_surfaces) == 1
        assert bp_v.scaffold.support_surfaces[0].region_tag == "desk"
        occ_b = next(o for o in bp_v.objects if o.object_id == bp_v.occluder_object_id).aabb()
        tgt_b = next(o for o in bp_v.objects if o.is_target).aabb()
        assert not tgt_b.intersects(occ_b, eps=-0.01)
        assert bp_v.query.region.z_min < occ_b.z_min + scene.ENCLOSURE_WALL_THICKNESS_M - 0.01
    bp_h = scene.generate_scene_blueprint(
        9,
        seed=42,
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=True,
        manifest=manifest,
    )
    assert bp_h.is_opaque_enclosure is True

    # Codex #7: indoor off-theme filter inspects `source_slug` and `local_path` (even with opaque asset_id/referent!).
    sample_c = manifest.clutter[0]
    opaque_cig = replace(
        sample_c,
        asset_id="clutter_99_opaque",
        referent="pocket case",
        category_noun="jar",
        source_slug="kentucky_cigarette_case",
    )
    opaque_path = replace(
        sample_c,
        asset_id="clutter_98_opaque",
        referent="metal stand",
        category_noun="jar",
        source_slug="lab_item",
        local_path="meshes/bunsen_burner/model.glb",
    )
    assert scene._is_indoor_off_theme_asset(opaque_cig) is True
    assert scene._is_indoor_off_theme_asset(opaque_path) is True

    # AGY Carbon: carved elephant rotates into lateral profile even if local_forward_axis=(1, 0, 0), identically across buckets!
    el_val_heroes = [
        replace(
            h,
            sha256=scene.CARVED_ELEPHANT_GLTF_SHA256,
            local_forward_axis=(1.0, 0.0, 0.0),
            is_hidden_cert_safe=True,
        )
        for h in manifest.heroes
        if h.partition == "val"
    ]
    el_m = replace(manifest, heroes=(*el_val_heroes, *[h for h in manifest.heroes if h.partition != "val"]))
    yaws = []
    for sb in ("hidden", "clear_visible", "messy_visible"):
        bpe = scene.generate_scene_blueprint(
            1,
            seed=42,
            task_family="T1",
            sub_bucket=sb,
            environment="indoor",
            force_hidden_archetype="side_blocker_right",
            partition="val",
            manifest=el_m,
        )
        t_el = next(o for o in bpe.objects if o.is_target)
        yaw = scene._horizontal_forward_and_yaw(t_el.forward_world, t_el.local_forward_axis)[-1]
        assert -np.cos(yaw) < -0.95  # head faces left (-X), open side of side_blocker_right!
        yaws.append(round(yaw, 5))
    assert len(set(yaws)) == 1

    # Opus MEDIUM: atomic PNG write leaves zero .tmp files.
    out_png = tmp_path / "atomic_test.png"
    scene._atomic_save_pil_png(Image.new("RGB", (16, 16), (120, 130, 140)), out_png)
    assert out_png.exists() and not list(tmp_path.glob("*.tmp"))


def test_p4b_qa11_outdoor_courtyard_floor_planter_and_no_flat_cuboid(monkeypatch, tmp_path):
    """#338 item 1: outdoor scenes never pick raw cc0_planter_stone cuboid & always spawn solid patio floor + walls."""
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    for fi in range(12):
        bp = scene.generate_scene_blueprint(
            fi,
            seed=42,
            task_family="T1",
            sub_bucket="clear_visible",
            environment="outdoor",
            partition="val",
            manifest=manifest,
        )
        assert not any("planter" in o.asset_id for o in bp.objects if o.is_occluder)

    # Even if a planter ObjectPose3D is spawned explicitly, _blender_spawn_object builds sculpted rim + soil (not 1 raw box).
    planter_names: list[str] = []
    monkeypatch.setattr(scene, "bpy", SimpleNamespace(context=SimpleNamespace(), data=SimpleNamespace()))
    monkeypatch.setattr(
        scene,
        "_blender_spawn_box",
        lambda name, *a, **kw: (planter_names.append(name), SimpleNamespace(name=name))[1],
    )
    monkeypatch.setattr(scene, "_blender_make_material", lambda name, *a, **kw: name)
    for fn in ("_blender_apply_planar_box_uvs", "_blender_apply_box_bevel", "_blender_apply_scale"):
        monkeypatch.setattr(scene, fn, lambda *a, **kw: None)
    p_pose = ObjectPose3D(
        "occ_planter",
        4,
        "cc0_planter_stone",
        "planter",
        "planter",
        (0.0, -0.32, 0.94),
        (0.0, -1.0, 0.0),
        width_m=0.32,
        depth_m=0.10,
        height_m=0.38,
        is_occluder=True,
        support_surface_z=0.75,
    )
    parts = scene._blender_spawn_object(p_pose, texture_cache_dir=tmp_path, partition="val")
    assert len(parts) == 7
    assert "occ_planter_soil" in planter_names and "occ_planter_plinth" in planter_names

    # Outdoor T3 without visible_walls spawns crisp enclosed 2K PBR interior room (zero blurry patio backdrop, #345).
    bp_out = scene.generate_scene_blueprint(
        31,
        seed=42,
        task_family="T3",
        sub_bucket="facing_camera",
        environment="outdoor",
        partition="val",
        manifest=manifest,
    )
    spawned: list[str] = []
    pbr_mats: list[str] = []
    monkeypatch.setattr(
        scene,
        "bpy",
        SimpleNamespace(
            context=SimpleNamespace(
                scene=SimpleNamespace(render=SimpleNamespace(filepath=""), frame_set=lambda _f: None)
            ),
            ops=SimpleNamespace(render=SimpleNamespace(render=lambda **_kw: None)),
        ),
    )
    monkeypatch.setattr(scene, "_blender_clear_scene", lambda: None)
    monkeypatch.setattr(scene, "_blender_spawn_object", lambda *a, **kw: [])
    monkeypatch.setattr(
        scene,
        "_blender_spawn_box",
        lambda name, *a, **kw: (spawned.append(name), SimpleNamespace(name=name))[1],
    )
    monkeypatch.setattr(
        scene,
        "_blender_make_pbr_surface_material",
        lambda name, *a, **kw: (pbr_mats.append(name), name)[1],
    )
    for fn in (
        "_blender_make_textured_image_material",
        "_blender_make_dark_walnut_pbr_material",
        "_blender_make_frosted_window_material",
    ):
        monkeypatch.setattr(scene, fn, lambda name, *a, **kw: name)
    for fn in (
        "_add_subtle_drywall_stipple_to_material",
        "_blender_apply_metric_uv_layer",
        "_blender_apply_box_page_uvs",
        "_blender_setup_camera_and_lighting",
        "_blender_setup_pass_compositor",
    ):
        monkeypatch.setattr(scene, fn, lambda *a, **kw: None)
    monkeypatch.setattr(scene, "configure_cycles_cuda", lambda *a, **kw: {})
    monkeypatch.setattr(scene, "_verify_scene_evaluated_physics", lambda *a, **kw: {"evaluated_tri_count": 100})
    monkeypatch.setattr(scene, "_blender_load_single_channel_exr", lambda _p: np.zeros((8, 8), dtype=np.float32))
    rfn = scene._make_blender_render_fn(bp_out, tmp_path / "p", {}, allow_procedural_fallback=True)
    rfn(bp_out.objects, bp_out.cameras[0], "out_t3", True)
    assert {"room_floor", "room_wall_left", "room_wall_right", "room_wall_front", "room_wall_back"} <= set(spawned)
    assert "outdoor_patio_floor" not in spawned
    assert {"mat_room_wall_plaster", "mat_room_floor"} <= set(pbr_mats)


def test_p4b_qa11_t3_desk_context_chair_cushion_chair_rail_and_phrasing(monkeypatch, tmp_path):
    """#338 items 2 & 3: T3 target-free accessories, textured chair cushion, chair-rail molding, & natural phrasing."""
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    # Room chair-rail molding has strictly zero pairwise overlaps across both room depths and window sides.
    for ym in (0.72, 2.85):
        for ws in (-1.0, 1.0):
            rparts = scene.build_indoor_room_architecture_boxes(
                AABB3D(-2.65, -2.65, 0.0, 2.65, ym, 2.75), window_side=ws
            )
            assert any(n == "room_chair_rail_back" for n, _, _ in rparts)
            for i, (na, _, ba) in enumerate(rparts):
                for nb, _, bb in rparts[i + 1 :]:
                    assert not ba.intersects(bb, eps=1.0e-6), f"{na} overlaps {nb}"

    # Chair cushion generator + paver generator produce rich 512x512 OIDN-proof textures.
    c_png = scene.generate_chair_cushion_texture_png(tmp_path / "cushion.png", seed=42)
    p_png = scene.generate_outdoor_paver_floor_png(tmp_path / "paver.png", seed=42)
    for p in (c_png, p_png):
        arr = np.asarray(Image.open(p).convert("RGB"))
        assert arr.shape == (512, 512, 3) and float(arr.std()) > 10.0

    # Chair spawns exact 16 boxes and wires chair_cushion PNG when bpy.data.images is present.
    chair_tex: list[str] = []
    chair_boxes: list[str] = []
    monkeypatch.setattr(scene, "bpy", SimpleNamespace(data=SimpleNamespace(images=SimpleNamespace())))
    monkeypatch.setattr(scene, "_blender_make_dark_walnut_pbr_material", lambda name, *a, **kw: name)
    monkeypatch.setattr(scene, "_blender_make_woven_cloth_material", lambda name, *a, **kw: name)
    monkeypatch.setattr(
        scene,
        "_blender_make_textured_image_material",
        lambda name, image_path, *a, **kw: (chair_tex.append(str(image_path)), name)[1],
    )
    monkeypatch.setattr(
        scene,
        "_blender_spawn_box",
        lambda name, *a, **kw: (chair_boxes.append(name), SimpleNamespace(name=name))[1],
    )
    for fn in (
        "_blender_apply_metric_uv_layer",
        "_blender_apply_planar_box_uvs",
        "_blender_apply_box_bevel",
        "_blender_apply_scale",
    ):
        monkeypatch.setattr(scene, fn, lambda *a, **kw: None)
    c_pose = ObjectPose3D(
        "chair_test",
        4,
        "cc0_chair_oriented",
        "desk chair",
        "chair",
        (0.0, -0.78, 0.45),
        (0.0, 1.0, 0.0),
        width_m=0.50,
        depth_m=0.50,
        height_m=0.90,
        has_intrinsic_front=True,
        support_surface_z=0.0,
    )
    scene._blender_spawn_oriented_chair(c_pose, texture_cache_dir=tmp_path, partition="val")
    assert len(chair_boxes) == 16
    assert any(f"chair_cushion_val_{scene.TEX_GEN_VERSION}_512.png" in p for p in chair_tex)
    monkeypatch.undo()

    # T3 indoor floor-chair scenes populate target-independent desk accessories with 0 target overlaps!
    t3_nonempty = 0
    for fi in range(12):
        bp_t3 = scene.generate_scene_blueprint(
            fi,
            seed=42,
            task_family="T3",
            sub_bucket="facing_away",
            environment="indoor",
            partition="val",
            manifest=manifest,
        )
        ws = scene.plan_workstation_cluster_parts(bp_t3)
        bp_no_t = replace(bp_t3, objects=tuple(o for o in bp_t3.objects if not o.is_target))
        assert scene.plan_workstation_cluster_parts(bp_no_t) == ws
        if ws:
            t3_nonempty += 1
        for wn, _, wb in ws:
            for o in bp_t3.objects:
                if o.category not in ("desk", "table"):
                    assert not wb.intersects(o.aabb(), eps=1.0e-5), f"fi={fi} {wn} vs {o.object_id}"
    assert t3_nonempty >= 6

    # Phrasing polish: no awkward inverted verbs ("lies the", "sits the", "falls the") & witnessing-photo clarity on T2 side.
    for tpl in (
        *phrasing.T3_DIRECTED_ANCHOR_TEMPLATES,
        *phrasing.T1_SIDE_TEMPLATES,
        *phrasing.T3_CAMERA_LR_TEMPLATES,
    ):
        low = tpl.lower()
        assert "lies the " not in low and "sits the " not in low and "falls the " not in low, tpl
    for tpl in phrasing.T2_RECONCILE_TEMPLATES[4:]:
        low = tpl.lower()
        assert any(
            k in low
            for k in ("whichever shot shows it", "revealing capture", "witnessing photo", "frame displaying it")
        ), tpl
        assert "in photo 2" not in low, tpl


def test_p4c_realism_polish_global_filter_cables_chair_gap_orbit_and_landmarks(monkeypatch, tmp_path):
    """#345 p4c polish: global off-theme filter, room palettes, softened key/bounce, cables, chair gap, orbit export, landmarks."""
    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))

    # 1. Global off-theme filter excludes cigarette/kentucky/bunsen even when environment="outdoor"!
    val_c = [c for c in manifest.clutter if c.partition == "val"]
    bad_cig = replace(val_c[0], asset_id="clutter_30_cigarette_case", source_slug="kentucky_ace_pack", referent="box")
    bad_m = replace(manifest, clutter=(bad_cig, *manifest.clutter))
    for fi in range(10):
        bp_o = scene.generate_scene_blueprint(
            fi,
            seed=42,
            task_family="T3",
            sub_bucket="facing_away",
            environment="outdoor",
            partition="val",
            manifest=bad_m,
        )
        assert not any("cigarette" in o.asset_id or "kentucky" in o.asset_id for o in bp_o.objects)

    # 2. Varied interior wall paint palettes across families (deterministic & target/sub_bucket independent).
    paints = {scene.select_indoor_room_palette("val", 42, f"fam_val_{i:05d}")[0] for i in range(25)}
    assert len(paints) >= 4
    assert scene.TEX_GEN_VERSION == "p4v6"

    # 3. Balanced directional key:bounce ratio (0.30 vs 0.16 in p4c/p4d; exact same sheltered aperture; p4e #477/#483).
    assert pytest.approx(40.0) == scene.INDOOR_DIRECT_KEY_ENERGY_W
    assert pytest.approx(82.0) == scene.INDOOR_CEILING_BOUNCE_ENERGY_W
    assert pytest.approx(52.0) == scene.INDOOR_OPPOSITE_BOUNCE_ENERGY_W

    # 4. Monitor rear curved cables spawn cleanly when bpy.data.curves exists without changing the 20-box invariant!
    box_names: list[str] = []
    curve_names: list[str] = []

    class _FakeCurvePoints(list):
        def add(self, n: int) -> None:
            self.extend(SimpleNamespace(co=(0.0, 0.0, 0.0, 1.0)) for _ in range(n))

    def _new_curve(*, name: str, type: str):
        curve_names.append(name)
        return SimpleNamespace(
            name=name,
            type=type,
            dimensions="",
            bevel_depth=0.0,
            bevel_resolution=0,
            resolution_u=0,
            materials=[],
            splines=SimpleNamespace(new=lambda _k: SimpleNamespace(points=_FakeCurvePoints([SimpleNamespace(co=())]))),
        )

    fake_linked: list[Any] = []
    monkeypatch.setattr(
        scene,
        "bpy",
        SimpleNamespace(
            data=SimpleNamespace(
                curves=SimpleNamespace(new=_new_curve),
                objects=SimpleNamespace(new=lambda name, data: SimpleNamespace(name=name, data=data, pass_index=0)),
            ),
            context=SimpleNamespace(
                scene=SimpleNamespace(collection=SimpleNamespace(objects=SimpleNamespace(link=fake_linked.append)))
            ),
        ),
    )
    monkeypatch.setattr(
        scene, "_blender_spawn_box", lambda name, *a, **kw: (box_names.append(name), SimpleNamespace(name=name))[1]
    )
    for fn in (
        "_blender_make_material",
        "_blender_make_dark_walnut_pbr_material",
        "_blender_make_woven_cloth_material",
        "_blender_make_textured_image_material",
        "_blender_make_lcd_screen_material",
    ):
        monkeypatch.setattr(scene, fn, lambda name, *a, **kw: name)
    for fn in (
        "_blender_apply_scale",
        "_blender_apply_metric_uv_layer",
        "_blender_apply_planar_box_uvs",
        "_blender_apply_box_page_uvs",
        "_blender_apply_box_bevel",
    ):
        monkeypatch.setattr(scene, fn, lambda *a, **kw: None)
    mon_pose = ObjectPose3D(
        "mon_c",
        4,
        "cc0_monitor_27",
        "monitor",
        "monitor",
        (0.0, -0.32, 0.94),
        (0.0, -1.0, 0.0),
        0.36,
        0.08,
        0.38,
        is_occluder=True,
        support_surface_z=0.75,
    )
    mparts = scene._blender_spawn_monitor(mon_pose, texture_cache_dir=tmp_path, partition="val")
    assert len(box_names) == 20
    assert curve_names == ["mon_c_cable_power", "mon_c_cable_hdmi"]
    assert len(mparts) == 22
    monkeypatch.undo()

    # 5. T3 floor chair spacing pulled clearer of desk edge (~15 cm front / ~12 cm side gap).
    bp_fc = scene.generate_scene_blueprint(
        1,
        seed=42,
        task_family="T3",
        sub_bucket="facing_away",
        environment="indoor",
        partition="val",
        manifest=manifest,
    )
    ch_fc = next(o for o in bp_fc.objects if o.object_id == "subject_anchor")
    assert ch_fc.position_world[1] == pytest.approx(-0.88)
    bp_so = scene.generate_scene_blueprint(
        1, seed=42, task_family="T3", sub_bucket="side_on", environment="indoor", partition="val", manifest=manifest
    )
    ch_so = next(o for o in bp_so.objects if o.object_id == "subject_anchor")
    assert ch_so.position_world[0] == pytest.approx(-1.32)

    # 6. T2 certificate.extra exports signed_orbit_deg & t2_flip_pair; landmark_left stays clear of occluder_main on absent!
    bp_t2 = scene.generate_scene_blueprint(
        5, seed=42, task_family="T2", sub_bucket="reveals", environment="indoor", partition="val", manifest=manifest
    )
    t2_recs = scene.certify_and_export_blueprint_cpu(bp_t2, tmp_path / "t2_orb", output_mode="inspect")
    assert t2_recs
    for r in t2_recs:
        assert isinstance(r.certificate.extra.get("signed_orbit_deg"), float)
        assert abs(r.certificate.extra["signed_orbit_deg"]) == pytest.approx(
            r.certificate.extra["t2_baseline_deg"], abs=0.15
        )
        assert isinstance(r.certificate.extra.get("t2_flip_pair"), bool)

    for fi in range(20):
        bp_abs = scene.generate_scene_blueprint(
            fi,
            seed=42,
            task_family="T1",
            sub_bucket="absent",
            environment="indoor",
            partition="val",
            manifest=manifest,
        )
        occ_b = [o.aabb().expanded(0.05) for o in bp_abs.objects if o.is_occluder]
        for lm in (o for o in bp_abs.objects if o.object_id in ("landmark_left", "landmark_right")):
            assert not any(lm.aabb().intersects(ob, eps=1.0e-4) for ob in occ_b), (
                f"fi={fi} {lm.object_id} overlaps occ"
            )

    # 7. p4d (#359): No blocky procedural keyboard/mouse cuboid bricks; staggered spine Y depths & smooth radial pull ring!
    for fi in range(16):
        bp_m = scene.generate_scene_blueprint(
            fi,
            seed=42,
            task_family="T1",
            sub_bucket="hidden",
            environment="indoor",
            force_hidden_archetype="side_blocker_right",
            partition="val",
            manifest=manifest,
        )
        ws_names = {n for n, _, _ in scene.plan_workstation_cluster_parts(bp_m)}
        assert not (ws_names & {"ws_keyboard_body", "ws_keyboard_keys", "ws_mouse_body", "ws_mouse_wheel"})
    spine_ymins: dict[str, list[float]] = {"book": [], "binder": []}
    monkeypatch.setattr(scene, "bpy", None)
    monkeypatch.setattr(
        scene,
        "_blender_spawn_box",
        lambda name, center, extents, *a, **kw: (
            spine_ymins["book"].append(round(center[1] - 0.5 * extents[1], 5))
            if ("_book_" in name and name.endswith("_spine"))
            else (
                spine_ymins["binder"].append(round(center[1] - 0.5 * extents[1], 5))
                if ("_binder_" in name and name.endswith("_spine"))
                else None
            ),
            SimpleNamespace(name=name),
        )[1],
    )
    cab_pose = ObjectPose3D(
        "cab_jit",
        6,
        "cc0_side_cabinet",
        "bookcase",
        "side_cabinet",
        (0.0, 0.0, 0.31),
        (0.0, -1.0, 0.0),
        0.44,
        0.16,
        0.62,
        support_surface_z=0.0,
    )
    scene._blender_spawn_side_cabinet(cab_pose, partition="val")
    assert all(abs(a - b) >= 0.0015 for a, b in pairwise(spine_ymins["book"]))
    assert all(abs(a - b) >= 0.0015 for a, b in pairwise(spine_ymins["binder"]))
    monkeypatch.undo()
    b_png = scene.generate_book_spine_texture_png(
        tmp_path / "binder_ring.png",
        base_rgb_linear=(0.038, 0.040, 0.045),
        title="ARCHIVE",
        subtitle="A1",
        imprint="01",
        is_binder=True,
        seed=42,
    )
    b_arr = np.asarray(Image.open(b_png).convert("RGB"), dtype=np.float32)
    h_b, w_b = b_arr.shape[:2]
    ring_patch = b_arr[int(0.76 * h_b) : int(0.82 * h_b), int(0.42 * w_b) : int(0.58 * w_b)]
    assert float(ring_patch.min()) >= 11.0  # soft shadowed cavity, never solid flat-black (5,5,5)!
    assert float(ring_patch.std()) >= 3.5  # smooth radial gradient inside finger-pull hole!


def test_p4e_surface_pbr_pool_and_asset_denylist(tmp_path):
    """p4e #477 items 1 & 3: train-only PBR exclusions (>=3 woods, >=4 walls, disjoint) & hero/clutter denylist."""
    base = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    sample_tex = base.surface_textures[0]

    def _mk_tex(part: str, role: str, slug: str, idx: int) -> PBRSurfaceTexture:
        return replace(
            sample_tex,
            texture_id=f"tex_{part}_{role}_{idx}_{slug}",
            family_id=f"fam_{slug}",
            partition=part,  # type: ignore[arg-type]
            surface_role=role,  # type: ignore[arg-type]
            source_slug=slug,
        )

    all_tex = (
        tuple(
            _mk_tex("train", "desk_wood", s, i)
            for i, s in enumerate(
                ("oak_veneer_01", "wood_table_001", "fine_grained_wood", "wood_planks", "kitchen_wood")
            )
        )
        + tuple(
            _mk_tex("train", "wall_plaster", s, i)
            for i, s in enumerate(
                ("white_plaster_02", "plastered_wall", "painted_plaster_wall", "beige_wall_002", "concrete_wall_008")
            )
        )
        + (_mk_tex("val", "desk_wood", "walnut_veneer", 0), _mk_tex("val", "wall_plaster", "beige_wall_001", 0))
        + (
            _mk_tex("sealed_test", "desk_wood", "dark_wood", 0),
            _mk_tex("sealed_test", "wall_plaster", "rough_plaster_03", 0),
        )
    )
    m_pbr = replace(base, surface_textures=all_tex)
    tr_woods = {t.source_slug for t in scene._active_surface_texture_pool(m_pbr, "train", "desk_wood")}
    tr_walls = {t.source_slug for t in scene._active_surface_texture_pool(m_pbr, "train", "wall_plaster")}
    assert tr_woods == {"fine_grained_wood", "kitchen_wood", "oak_veneer_01"} and len(tr_woods) >= 3
    assert tr_walls == {"white_plaster_02", "plastered_wall", "painted_plaster_wall", "concrete_wall_008"}
    assert not (tr_woods & {"wood_planks", "wood_table_001", "walnut_veneer", "dark_wood"})
    assert not (tr_walls & {"beige_wall_002", "beige_wall_001", "rough_plaster_03"})
    for s in range(30):
        sel = scene._select_surface_textures_for_scene(random.Random(s), partition="train", manifest=m_pbr)
        assert sel["desk_wood"]["source_slug"] in tr_woods
        assert sel["wall_plaster"]["source_slug"] in tr_walls
    assert scene._active_surface_texture_pool(m_pbr, "val", "desk_wood")[0].source_slug == "walnut_veneer"

    # Train denylist excludes broken meshes & sealed retail boxes on train, leaving val untouched.
    tr_heroes = [h for h in base.heroes if h.partition == "train"]
    tr_clut = [c for c in base.clutter if c.partition == "train"]
    denied_h = [
        PBRMeshAsset(
            **(asdict(tr_heroes[0]) | {"asset_id": aid, "sha256": f"{i + 1:064x}", "is_hidden_cert_safe": True})
        )
        for i, aid in enumerate(sorted(scene.TRAIN_EXCLUDED_HERO_ASSET_IDS))
    ]
    denied_c = [
        PBRMeshAsset(
            **(asdict(tr_clut[0]) | {"asset_id": aid, "sha256": f"{i + 99:064x}", "is_hidden_cert_safe": True})
        )
        for i, aid in enumerate(sorted(scene.TRAIN_EXCLUDED_CLUTTER_ASSET_IDS))
    ]
    m_deny = replace(base, heroes=base.heroes + tuple(denied_h), clutter=base.clutter + tuple(denied_c))
    for fi in range(25):
        bp = scene.generate_scene_blueprint(fi, seed=5531, partition="train", manifest=m_deny)
        aids = {o.asset_id for o in bp.objects}
        assert not (aids & scene.TRAIN_EXCLUDED_HERO_ASSET_IDS)
        assert not (aids & scene.TRAIN_EXCLUDED_CLUTTER_ASSET_IDS)

    # If the real materialized manifest exists locally, verify its train pools too.
    real_m_path = Path("out/v5_p16_launch_check_10/asset_manifest_v5.json")
    if real_m_path.exists():
        real_m = V5AssetManifest.load(real_m_path)
        rw = {t.source_slug for t in scene._active_surface_texture_pool(real_m, "train", "desk_wood")}
        rp = {t.source_slug for t in scene._active_surface_texture_pool(real_m, "train", "wall_plaster")}
        assert len(rw) == 3 and not (rw & {"wood_planks", "wood_table_001"})
        assert len(rp) == 4 and "beige_wall_002" not in rp
        bell = next(h for h in real_m.heroes if h.asset_id == "hero_12_Cole_Hardware_School_Bell_Solid_Brass_38")
        assert (bell.referent, bell.category_noun) == ("brass handbell", "handbell")
        for cid in ("clutter_06_Olive_Kids_Game_On_Lunch_Box", "clutter_07_Paul_Frank_Dot_Lunch_Box"):
            cl = next(c for c in real_m.clutter if c.asset_id == cid)
            assert (cl.referent, cl.category_noun) == ("lunch bag", "lunch_bag")


def test_p4e_booth_flank_assembly_exact_aabb_light_tight_and_tri_budget(monkeypatch, tmp_path):
    """p4e #477 item 2: `_blender_spawn_booth_flank` exact AABB, 0 internal overlap, light-tight core, <= 120 tris."""
    spawned: list[tuple[str, AABB3D]] = []
    beveled: list[tuple[str, int]] = []
    tex_paths: list[str] = []

    monkeypatch.setattr(
        scene,
        "bpy",
        SimpleNamespace(
            data=SimpleNamespace(images=SimpleNamespace(load=lambda p, **kw: SimpleNamespace(name=p))),
            context=SimpleNamespace(),
        ),
    )
    monkeypatch.setattr(
        scene,
        "_blender_spawn_box",
        lambda name, center, extents, *a, **kw: (
            spawned.append((name, AABB3D.from_center_extents(center, extents))),
            SimpleNamespace(name=name),
        )[1],
    )
    for fn in (
        "_blender_make_material",
        "_blender_make_dark_walnut_pbr_material",
        "_blender_make_woven_cloth_material",
    ):
        monkeypatch.setattr(scene, fn, lambda name, *a, **kw: name)
    monkeypatch.setattr(
        scene,
        "_blender_make_textured_image_material",
        lambda name, img_path, *a, **kw: (tex_paths.append(str(img_path)), name)[1],
    )
    for fn in ("_blender_apply_scale", "_blender_apply_metric_uv_layer", "_blender_apply_planar_box_uvs"):
        monkeypatch.setattr(scene, fn, lambda *a, **kw: None)
    monkeypatch.setattr(
        scene,
        "_blender_apply_box_bevel",
        lambda obj, width=0.003, segments=2: beveled.append((obj.name, int(segments))),
    )

    flank = ObjectPose3D(
        object_id="booth_flank_0",
        pass_index=6,
        asset_id="cc0_booth_flank",
        label="desk partition",
        category="booth_flank",
        position_world=(-0.34, 0.14, 0.75 + 0.27),
        forward_world=(0.0, -1.0, 0.0),
        width_m=0.16,
        depth_m=0.56,
        height_m=0.54,
        is_occluder=True,
        support_surface_z=0.75,
    )
    parts = scene._blender_spawn_object(flank, texture_cache_dir=tmp_path, partition="train")
    assert len(parts) == 7 and len(spawned) == 7
    assert any(f"booth_flank_felt_train_{scene.TEX_GEN_VERSION}_512.png" in p for p in tex_paths)

    # Exact outer AABB matches ObjectPose3D.aabb()
    union_min = tuple(min(getattr(b, k) for _, b in spawned) for k in ("x_min", "y_min", "z_min"))
    union_max = tuple(max(getattr(b, k) for _, b in spawned) for k in ("x_max", "y_max", "z_max"))
    exp = flank.aabb()
    assert union_min == pytest.approx((exp.x_min, exp.y_min, exp.z_min), abs=1.0e-6)
    assert union_max == pytest.approx((exp.x_max, exp.y_max, exp.z_max), abs=1.0e-6)

    # Zero pairwise internal box overlaps
    for i, (na, ba) in enumerate(spawned):
        for nb, bb in spawned[i + 1 :]:
            assert not ba.intersects(bb, eps=1.0e-6), f"Internal overlap: {na} vs {nb}"

    # Evaluated triangle budget: 12 tris/unbeveled cube, 44 tris/1-segment beveled cube -> <= 120 tris!
    bev_map = dict(beveled)
    est_tris = sum(44 if bev_map.get(n) == 1 else (108 if bev_map.get(n, 0) >= 2 else 12) for n, _ in spawned)
    assert est_tris == 116 <= scene._PROCEDURAL_ASSET_CATALOG["cc0_booth_flank"][2] == 120


def test_p4e_lunch_synonym_and_visual_label_corrections():
    """p4e #477/#483 items 3, 4 & HIGH-3: school_bell -> brass handbell, SHA-pinned train lunch_box, sealed_test isolated."""
    assert resolve_verified_referent("Cole_Hardware_School_Bell_Solid_Brass_38", "", "bell") == "brass handbell"
    # HIGH-3: global lunch_box rule reverted so sealed_test Birdie_Lunch_Box & unverified meshes remain untouched!
    assert resolve_verified_referent("Olive_Kids_Birdie_Lunch_Box", "", "storage box") == "storage box"
    assert resolve_verified_referent("Paul_Frank_Dot_Lunch_Box", "", "storage box") == "storage box"
    assert _referent_keys_overlap(
        _canonical_referent_keys("toolbox", "lunch bag"),
        _canonical_referent_keys("lunch_bag", "lunch bag"),
    )
    assert _referent_keys_overlap(
        _canonical_referent_keys("lunch_bag", ""),
        _canonical_referent_keys("lunch_box", ""),
    )

    m = build_synthetic_test_manifest()
    lb_old = asdict(m.clutter[0]) | {
        "asset_id": "clutter_07_Paul_Frank_Dot_Lunch_Box",
        "source": "gso_hf",
        "source_slug": "Paul_Frank_Dot_Lunch_Box",
        "sha256": "30d59de0d66f69c268dfab45cec73981180c4720c3878ede360e08e6f4ac37c9",
        "referent": "storage box",
        "category_noun": "cardboard_box",
    }
    lb_fixed = PBRMeshAsset(**lb_old)
    assert (lb_fixed.referent, lb_fixed.category_noun) == ("lunch bag", "lunch_bag")

    clut_obj = ObjectPose3D(
        object_id="clutter_00",
        pass_index=10,
        asset_id=lb_fixed.asset_id,
        label=lb_fixed.referent,
        category=lb_fixed.category_noun,
        position_world=(0.3, 0.0, 0.85),
        forward_world=(0.0, 1.0, 0.0),
        width_m=0.26,
        depth_m=0.11,
        height_m=0.23,
        is_clutter=True,
        category_noun=lb_fixed.category_noun,
    )
    with pytest.raises(ValueError, match="Referent uniqueness collision"):
        validate_scene_referent_uniqueness(
            (clut_obj,),
            target_category="toolbox",
            target_referent="lunch bag",
            target_present=False,
        )


def test_p4e_lay_flat_extents_visibility_gates_absent_framing_and_props(tmp_path):
    """p4e #477 items 5, 6, 7, 8: lay-flat poses, sliver/reveal gates, uncropped absent monitor, window/desk-mat/cubby."""
    # 5. Lay-flat puts smallest extent on Z for pocket watches, Seagate drives, and paperback book.
    assert scene._lay_flat_rotation_and_extents((0.061, 0.014, 0.080)) == ("X", (0.061, 0.080, 0.014))
    assert scene._lay_flat_rotation_and_extents((0.016, 0.082, 0.124)) == ("Y", (0.124, 0.082, 0.016))
    assert scene._lay_flat_rotation_and_extents((0.141, 0.051, 0.210)) == ("X", (0.141, 0.210, 0.051))
    assert scene._lay_flat_rotation_and_extents((0.20, 0.18, 0.03)) == (None, (0.20, 0.18, 0.03))
    for aid, raw_ext in (
        ("hero_00_vintage_pocket_watch", (0.061, 0.014, 0.080)),
        ("hero_27_Seagate_1TB_Backup_Plus_portable_drive_for_Mac", (0.016, 0.082, 0.124)),
        (
            "clutter_05_Eat_to_Live_The_Amazing_NutrientRich_Program_for_Fast_and_Sustained_Weight_Loss_Revised_Edition_Book",
            (0.141, 0.051, 0.210),
        ),
    ):
        fx, fy, fz = scene._effective_mesh_extents(aid, raw_ext)
        assert fz == min(raw_ext) and sorted((fx, fy, fz)) == sorted(raw_ext)

    # 6. Median row width + unchanged SLIVER_MIN_RMS_CONTRAST + flattened solo >= 4,500 px + clear >= 0.75.
    assert pytest.approx(0.14) == SLIVER_MIN_RMS_CONTRAST
    strip = np.zeros((200, 200), dtype=bool)
    strip[20:180, 40:60] = True  # 20 px wide vertical slice (like hero_14 flashlight)
    assert scene._mask_median_row_width_px(strip) == pytest.approx(20.0)
    assert scene._mask_median_row_width_px(strip) < scene.BUNDLE_C_MIN_MEDIAN_ROW_WIDTH_PX

    manifest = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))
    bp_v = scene.generate_scene_blueprint(
        3,
        seed=42,
        task_family="T1",
        sub_bucket="clear_visible",
        environment="indoor",
        partition="val",
        manifest=manifest,
    )
    tgt_flat = replace(
        next(o for o in bp_v.objects if o.is_target),
        asset_id="hero_27_Seagate_1TB_Backup_Plus_portable_drive_for_Mac",
    )
    idx_small = np.zeros((960, 1344), dtype=np.int32)
    idx_small[400:440, 500:580] = tgt_flat.pass_index  # 3,200 px < 4,500 flattened floor
    z_small = np.full((960, 1344), 1.1, dtype=np.float32)
    rgb_bright = np.full((960, 1344, 3), 160, dtype=np.uint8)
    rgb_bright[400:440, 500:540] = 60
    vs_ok = scene.compute_visibility_stats_from_passes(
        idx_small.astype(np.float32),
        z_small,
        idx_small.astype(np.float32),
        pass_index=tgt_flat.pass_index,
        object_id=tgt_flat.object_id,
        cam_spec=bp_v.cameras[0],
        rgb_u8=rgb_bright,
    )
    err_vis = scene._visible_target_recognizability_error(
        bp_v, tgt_flat, bp_v.cameras[0], idx_small, idx_small, rgb_bright, vs_ok
    )
    assert err_vis is not None and err_vis.startswith("target_small_solo_px:")
    err_hid = scene._solo_target_luma_error(
        bp_v, tgt_flat, bp_v.cameras[0], idx_small, rgb_bright, lambda *a, **kw: None, "t"
    )
    assert err_hid is not None and err_hid.startswith("solo_small_px:")
    vs_mid = replace(vs_ok, visible_pixels=1920, unoccluded_pixels_solo=3200)
    err_clr = scene._visible_target_recognizability_error(
        bp_v,
        next(o for o in bp_v.objects if o.is_target),
        bp_v.cameras[0],
        idx_small,
        idx_small,
        rgb_bright,
        vs_mid,
        min_unoccluded_ratio=scene.CLEAR_VISIBLE_MIN_UNOCCLUDED_RATIO,
    )
    assert err_clr is not None and err_clr.startswith("reveal_low_unoccluded_ratio:")

    # 7. T1 absent: flush-rear monitor (1.5 cm gap -> 0 rear hidden pocket) + all 8 corners uncropped across 32 seeds!
    absent_nv_ok = 0
    for fi in range(32):
        bp_a = scene.generate_scene_blueprint(
            fi,
            seed=5531,
            task_family="T1",
            sub_bucket="absent",
            environment="indoor",
            partition="val",
            manifest=manifest,
        )
        surf = bp_a.scaffold.support_surfaces[0]
        occ = next(o for o in bp_a.objects if o.object_id == bp_a.occluder_object_id)
        ob = occ.aabb()
        assert surf.y_max - ob.y_max == pytest.approx(0.015, abs=0.002)
        cam = bp_a.cameras[0]
        eye, fwd, right, up, fx_px, fy_px = camera_basis(cam)
        for cx in (ob.x_min, ob.x_max):
            for cy in (ob.y_min, ob.y_max):
                for cz in (ob.z_min, ob.z_max):
                    rel = np.array([cx, cy, cz]) - eye
                    zc = float(np.dot(rel, fwd))
                    assert zc > 0.2
                    u = 0.5 * cam.width_px + fx_px * float(np.dot(rel, right)) / zc
                    v = 0.5 * cam.height_px - fy_px * float(np.dot(rel, up)) / zc
                    assert 0.0 <= u <= cam.width_px and 0.0 <= v <= cam.height_px, (
                        f"fi={fi} monitor corner cropped: u={u:.1f}, v={v:.1f}"
                    )
        nv = next_view_label(bp_a.scaffold, cam, bp_a.query)
        if nv is not None and nv["Evidence"] == "absent":
            absent_nv_ok += 1
        else:
            # No hidden point may sit behind the flush-parked rear monitor!
            for hx, hy, _ in scene.compute_hidden_grid(bp_a.scaffold, cam, bp_a.query):
                assert not (ob.x_min <= hx <= ob.x_max and hy >= ob.y_min), (
                    f"fi={fi} hidden pocket behind absent monitor at ({hx}, {hy})"
                )
    assert absent_nv_ok >= 20, f"Too few T1 absent views cleared hidden grid: {absent_nv_ok}/32"

    # 8. Bare ws_desk_mat fallback disabled when book blocks notebook+coaster; cubby energy=0.18; window contrast >= 25.
    bp_blk = scene.generate_scene_blueprint(
        1,
        seed=42,
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_hidden_archetype="side_blocker_right",
        partition="val",
        manifest=manifest,
    )
    book_clut = ObjectPose3D(
        object_id="clutter_book_block",
        pass_index=19,
        asset_id="cc0_book_hardcover",
        label="book",
        category="book",
        position_world=(0.6, 0.0, 0.77),
        forward_world=(0.0, 1.0, 0.0),
        width_m=0.18,
        depth_m=0.24,
        height_m=0.04,
        is_clutter=True,
        category_noun="book",
    )
    bp_with_book = replace(bp_blk, objects=bp_blk.objects + (book_clut,))
    assert scene.plan_workstation_cluster_parts(bp_with_book) == []
    assert pytest.approx(0.18) == scene.CUBBY_LIGHT_ENERGY_W
    win_arr = np.asarray(
        Image.open(scene.generate_frosted_window_pane_png(tmp_path / "win_p4e.png", seed=7)).convert("RGB"),
        dtype=np.float32,
    )
    assert float(win_arr.std()) >= 25.0


@pytest.mark.parametrize(
    ("asset_id", "raw_ext", "exp_axis"),
    [
        ("hero_00_vintage_pocket_watch", (0.061, 0.014, 0.080), "X"),
        ("hero_27_Seagate_1TB_Backup_Plus_portable_drive_for_Mac", (0.016, 0.082, 0.124), "Y"),
    ],
)
def test_p4e_gltf_lay_flat_matrix_right_handed_and_grounded(monkeypatch, tmp_path, asset_id, raw_ext, exp_axis):
    """Verify `_blender_spawn_gltf_asset` applies exact right-handed -90 deg rotation & grounds min_z to 0."""
    fake_glb = tmp_path / f"{asset_id}.glb"
    fake_glb.write_bytes(b"glTF")

    class _FakeMat:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float64)

        def copy(self) -> "_FakeMat":
            return _FakeMat(self.arr.copy())

        def __matmul__(self, other: "_FakeMat") -> "_FakeMat":
            return _FakeMat(self.arr @ other.arr)

        @staticmethod
        def Identity(n: int) -> "_FakeMat":
            return _FakeMat(np.eye(n, dtype=np.float64))

        @staticmethod
        def Translation(v: tuple[float, float, float]) -> "_FakeMat":
            m = np.eye(4, dtype=np.float64)
            m[:3, 3] = v
            return _FakeMat(m)

        @staticmethod
        def Rotation(angle: float, size: int, axis: str) -> "_FakeMat":
            c, s = float(np.cos(angle)), float(np.sin(angle))
            m = np.eye(size, dtype=np.float64)
            if axis == "X":
                m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
            elif axis == "Y":
                m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
            return _FakeMat(m)

    class _FakeObj:
        def __init__(self, **kw: Any) -> None:
            self.__dict__.update(kw)

    dx, dy, dz = raw_ext
    corners = np.array(
        [[sx * dx, sy * dy, sz * dz] for sx in (-0.5, 0.5) for sy in (-0.5, 0.5) for sz in (0.0, 1.0)],
        dtype=np.float64,
    )
    imported_mesh = _FakeObj(
        name="mesh0",
        type="MESH",
        parent=None,
        matrix_world=_FakeMat.Identity(4),
        matrix_basis=_FakeMat.Identity(4),
        matrix_parent_inverse=_FakeMat.Identity(4),
        pass_index=0,
        location=(0.0, 0.0, 0.0),
        rotation_euler=(0.0, 0.0, 0.0),
    )

    class _ObjList(list):
        def new(self, name: str, data: Any) -> _FakeObj:
            o = _FakeObj(
                name=name,
                type="EMPTY" if data is None else "MESH",
                parent=None,
                location=(0.0, 0.0, 0.0),
                rotation_euler=(0.0, 0.0, 0.0),
                scale=(1.0, 1.0, 1.0),
            )
            self.append(o)
            return o

    objs = _ObjList()
    monkeypatch.setattr(scene, "Matrix", _FakeMat)
    monkeypatch.setattr(
        scene,
        "bpy",
        SimpleNamespace(
            data=SimpleNamespace(objects=objs),
            ops=SimpleNamespace(import_scene=SimpleNamespace(gltf=lambda filepath: objs.append(imported_mesh))),
            context=SimpleNamespace(
                view_layer=SimpleNamespace(update=lambda: None),
                scene=SimpleNamespace(collection=SimpleNamespace(objects=SimpleNamespace(link=lambda _o: None))),
            ),
        ),
    )
    monkeypatch.setattr(scene, "_evaluated_world_vertices", lambda _m: corners)
    monkeypatch.setattr(scene, "_evaluated_loop_triangles", lambda _m: 200)

    axis_got, flat_ext = scene._lay_flat_rotation_and_extents(raw_ext)
    assert axis_got == exp_axis
    pose = ObjectPose3D(
        object_id="tgt",
        pass_index=5,
        asset_id=asset_id,
        label="test",
        category="test",
        position_world=(0.1, 0.2, 0.75 + 0.5 * flat_ext[2]),
        forward_world=(0.0, 1.0, 0.0),
        width_m=flat_ext[0],
        depth_m=flat_ext[1],
        height_m=flat_ext[2],
        mesh_local_path=str(fake_glb),
        support_surface_z=0.75,
    )
    scene._blender_spawn_gltf_asset(pose)
    mb = imported_mesh.matrix_basis.arr
    assert float(np.linalg.det(mb[:3, :3])) == pytest.approx(1.0, abs=1.0e-6)
    hom = np.hstack([corners, np.ones((corners.shape[0], 1))])
    xformed = (hom @ mb.T)[:, :3]
    span = xformed.max(axis=0) - xformed.min(axis=0)
    assert float(xformed[:, 2].min()) == pytest.approx(0.0, abs=1.0e-6)
    assert float(span[2]) == pytest.approx(min(raw_ext), abs=1.0e-6)
    assert tuple(span) == pytest.approx(flat_ext, abs=1.0e-6)


def test_p4e_gate2_shortcut_eliminations_and_fail_closed_pools(tmp_path):
    """Gate-2 #483 regressions: CRIT-1 target exclusion/fwd axis, CRIT-2 absent symmetry, HIGH-1/2/3 & MEDIUM."""
    base = build_synthetic_test_manifest(asset_root=str(tmp_path / "assets"))

    # CRIT-1: exact asset_id matching only (no wildcard substring fallback).
    assert scene._should_lay_mesh_flat("hero_00_vintage_pocket_watch")
    assert not scene._should_lay_mesh_flat("hero_99_pocket_watch")
    assert not scene._should_lay_mesh_flat("hero_99_Seagate_1TB_custom")

    # CRIT-1: asset_record_from_pbr_mesh rotates local_forward_axis & clears has_intrinsic_front when rotated onto +-Z.
    h0 = next(h for h in base.heroes if h.partition == "train")
    watch_m = PBRMeshAsset(
        **(
            asdict(h0)
            | {
                "asset_id": "hero_00_vintage_pocket_watch",
                "bbox_extents_m": (0.061, 0.014, 0.080),
                "has_intrinsic_front": True,
                "local_forward_axis": (0.0, -1.0, 0.0),
            }
        )
    )
    w_rec = scene.asset_record_from_pbr_mesh(watch_m, str(tmp_path / "assets"))
    assert w_rec.bbox_extents_m == pytest.approx((0.061, 0.080, 0.014))
    assert not w_rec.has_intrinsic_front and w_rec.local_forward_axis == (0.0, 1.0, 0.0)

    # CRIT-1: TRAIN_EXCLUDED_TARGET_HERO_IDS never chosen as target across all train sub-buckets (incl. T1 absent!).
    excl_target_meshes = tuple(
        PBRMeshAsset(
            **(
                asdict(h0)
                | {
                    "asset_id": aid,
                    "sha256": f"{i + 500:064x}",
                    "is_hidden_cert_safe": True,
                    "bbox_extents_m": (0.016, 0.082, 0.124),
                }
            )
        )
        for i, aid in enumerate(sorted(scene.TRAIN_EXCLUDED_TARGET_HERO_IDS))
    )
    m_tgt = replace(base, heroes=base.heroes + excl_target_meshes)
    for sb in ("absent", "hidden", "clear_visible", "messy_visible"):
        for fi in range(12):
            bp = scene.generate_scene_blueprint(
                fi, seed=5531, task_family="T1", sub_bucket=sb, environment="indoor", partition="train", manifest=m_tgt
            )
            tgt_id = bp.assets[1].asset_id  # index 1 is always target_asset (even on absent!)
            assert tgt_id not in scene.TRAIN_EXCLUDED_TARGET_HERO_IDS

    # CRIT-2: T1 absent randomizes both left/right sides with |x| in [0.36, 0.50], AND ~40% of T1 clear_visible
    # monitor scenes match the exact same flush-rear monitor placement & centered orbit (zero absent shortcut!).
    abs_sides: set[float] = set()
    abs_mags: list[float] = []
    for fi in range(24):
        bp_a = scene.generate_scene_blueprint(
            fi, seed=5531, task_family="T1", sub_bucket="absent", environment="indoor", partition="val", manifest=base
        )
        occ_a = next(o for o in bp_a.objects if o.object_id == bp_a.occluder_object_id)
        ox = occ_a.position_world[0]
        abs_sides.add(-1.0 if ox < 0.0 else 1.0)
        abs_mags.append(abs(ox))
        assert 0.36 - 1e-4 <= abs(ox) <= 0.50 + 1e-4
        assert -22.5 <= bp_a.cameras[0].pitch_deg <= -13.5
    assert abs_sides == {-1.0, 1.0} and (max(abs_mags) - min(abs_mags)) > 0.05

    rear_cv_hits = 0
    for fi in range(26):
        bp_cv = scene.generate_scene_blueprint(
            fi,
            seed=5531,
            task_family="T1",
            sub_bucket="clear_visible",
            environment="indoor",
            force_opaque_enclosure=False,
            partition="val",
            manifest=base,
        )
        occ_cv = next(o for o in bp_cv.objects if o.object_id == bp_cv.occluder_object_id)
        surf_cv = bp_cv.scaffold.support_surfaces[0]
        if occ_cv.category == "monitor" and abs((surf_cv.y_max - occ_cv.aabb().y_max) - 0.015) < 0.002:
            rear_cv_hits += 1
            assert bp_cv.hidden_archetype is None
            assert 0.36 - 1e-4 <= abs(occ_cv.position_world[0]) <= 0.50 + 1e-4
            cam = bp_cv.cameras[0]
            eye, fwd, right, up, fx_px, fy_px = camera_basis(cam)
            ob = occ_cv.aabb()
            for cx in (ob.x_min, ob.x_max):
                for cy in (ob.y_min, ob.y_max):
                    for cz in (ob.z_min, ob.z_max):
                        rel = np.array([cx, cy, cz]) - eye
                        zc = float(np.dot(rel, fwd))
                        u = 0.5 * cam.width_px + fx_px * float(np.dot(rel, right)) / zc
                        v = 0.5 * cam.height_px - fy_px * float(np.dot(rel, up)) / zc
                        assert 0.0 <= u <= cam.width_px and 0.0 <= v <= cam.height_px
    assert rear_cv_hits >= 5  # ~40% of scheduled monitor scenes (9/13 * 26 = 18 -> ~7 rear-parked)

    # HIGH-1 & HIGH-2: symmetric solo floors, pre-dial solo check, & feasible bundle_C threshold ratio inside [0.25, 0.40].
    assert scene.MESSY_VISIBLE_MIN_VISIBLE_PIXELS == 2_200 and scene.MESSY_VISIBLE_MIN_CC_SIDE_PX == 34.0
    assert scene.T1_HIDDEN_MIN_SOLO_PIXELS == 2_800 and scene.T2_HIDDEN_MIN_SOLO_PIXELS == 3_500
    assert scene.BUNDLE_C_MIN_VISIBLE_PIXELS == 2_800 and scene.BUNDLE_C_MIN_SOLO_PIXELS == 9_500
    assert scene.BUNDLE_C_MIN_CC_SIDE_PX == 40.0 and scene.BUNDLE_C_MIN_MEDIAN_ROW_WIDTH_PX == 30.0
    min_ratio_implied = scene.BUNDLE_C_MIN_VISIBLE_PIXELS / scene.BUNDLE_C_MIN_SOLO_PIXELS
    assert scene.BUNDLE_C_SCREEN_MIN_RATIO < min_ratio_implied < scene.BUNDLE_C_SLIVER_MAX_RATIO

    bp_clk = scene.generate_scene_blueprint(
        0, seed=42, task_family="T1", sub_bucket="hidden", environment="indoor", partition="val", manifest=base
    )
    t_clk = next(o for o in bp_clk.objects if o.is_target)
    bp_clk = replace(
        bp_clk,
        assets=tuple(
            replace(a, sha256=scene.ALARM_CLOCK_GLTF_SHA256) if a.asset_id == t_clk.asset_id else a
            for a in bp_clk.assets
        ),
    )
    idx_tiny = np.zeros((960, 1344), dtype=np.int32)
    idx_tiny[100:130, 100:130] = t_clk.pass_index  # 900 px < 2,800
    err_clk = scene._solo_target_luma_error(
        bp_clk,
        t_clk,
        bp_clk.cameras[0],
        idx_tiny,
        np.zeros((960, 1344, 3), dtype=np.uint8),
        lambda *a, **kw: None,
        "clk",
        min_solo_pixels=scene.T1_HIDDEN_MIN_SOLO_PIXELS,
    )
    assert err_clk is not None and err_clk.startswith("solo_small_px:")

    # MEDIUM: fail-closed empty train PBR pool + unconditional heldout overlap assertion even on 1-texture pools.
    st0 = base.surface_textures[0]
    m_all_bad = replace(
        base,
        surface_textures=(replace(st0, partition="train", surface_role="desk_wood", source_slug="wood_planks"),),
    )
    with pytest.raises(ValueError, match="empty after applying exclusions"):
        scene._active_surface_texture_pool(m_all_bad, "train", "desk_wood")
    m_leak = replace(
        base,
        surface_textures=(
            replace(st0, texture_id="t1", partition="train", surface_role="desk_wood", source_slug="shared_oak"),
            replace(st0, texture_id="t2", partition="val", surface_role="desk_wood", source_slug="shared_oak"),
        ),
    )
    with pytest.raises(ValueError, match="overlaps heldout split slugs"):
        scene._active_surface_texture_pool(m_leak, "train", "desk_wood")


def test_p4f_micro_patch_exclusions_wood_contrast_lcd_and_shutdown(tmp_path, monkeypatch):
    """p4f (#494): hero exclusions, max_c_hero_tries=4, distinct wood roles, LCD specular, soft page edges, pipe guard."""
    # 1. Excluded multi-piece TEA_SET & smooth-shading Victor bookend, keeping >= 13 bundle_C train heroes if manifest present.
    assert "hero_36_TEA_SET" in scene.TRAIN_EXCLUDED_HERO_ASSET_IDS
    assert "hero_33_Victor_Reversible_Bookend" in scene.TRAIN_EXCLUDED_HERO_ASSET_IDS
    local_manifest = Path("out/v5_p16_launch_check_10/asset_manifest_v5.json")
    if local_manifest.is_file():
        m_real = V5AssetManifest.load(local_manifest)
        train_heroes = [
            a
            for a in m_real.heroes
            if a.partition == "train" and a.asset_id not in scene.TRAIN_EXCLUDED_HERO_ASSET_IDS
        ]
        train_targets = [a for a in train_heroes if a.asset_id not in scene.TRAIN_EXCLUDED_TARGET_HERO_IDS]
        assert not any(a.asset_id in {"hero_36_TEA_SET", "hero_33_Victor_Reversible_Bookend"} for a in train_heroes)
        assert len(train_targets) >= 30
        bundle_c_pool = [
            a
            for a in train_targets
            if a.asset_id not in scene.BUNDLE_C_EXCLUDED_TRAIN_HERO_IDS
            and float(a.bbox_extents_m[2]) <= scene.BUNDLE_C_COMPACT_MAX_HEIGHT_M + 1e-6
            and max(float(a.bbox_extents_m[0]), float(a.bbox_extents_m[1])) <= scene.BUNDLE_C_COMPACT_MAX_XY_M + 1e-6
        ]
        assert len(bundle_c_pool) >= 13

    # 2. 2x cf speedup: max_c_hero_tries dialed 8 -> 4.
    src_scene = Path(scene.__file__).read_text(encoding="utf-8")
    assert "max_c_hero_tries = 4" in src_scene
    assert "max_c_hero_tries = 8" not in src_scene

    # 3. Distinct same-partition wood slugs for desktop bookcase & monitor riser when >= 2 desk woods exist (0 RNG shift).
    base = build_synthetic_test_manifest(asset_root=str(tmp_path / "m_p4f"))
    st0 = base.surface_textures[0]
    m_3w = replace(
        base,
        surface_textures=(
            replace(st0, texture_id="w1", partition="train", surface_role="desk_wood", source_slug="oak_alpha"),
            replace(st0, texture_id="w2", partition="train", surface_role="desk_wood", source_slug="walnut_beta"),
            replace(st0, texture_id="w3", partition="train", surface_role="desk_wood", source_slug="birch_gamma"),
        ),
    )
    rng_a = random.Random(17)
    chosen_3 = scene._select_surface_textures_for_scene(rng_a, partition="train", manifest=m_3w)
    assert (
        len(
            {
                chosen_3["desk_wood"]["source_slug"],
                chosen_3["bookcase_wood"]["source_slug"],
                chosen_3["riser_wood"]["source_slug"],
            }
        )
        == 3
    )
    assert chosen_3["bookcase_wood"]["partition"] == "train" and chosen_3["riser_wood"]["partition"] == "train"
    # Zero extra RNG draws beyond the single rng.choice(pool).
    rng_ref = random.Random(17)
    _ = rng_ref.choice(scene._active_surface_texture_pool(m_3w, "train", "desk_wood"))
    assert rng_a.getstate() == rng_ref.getstate()

    m_2w = replace(base, surface_textures=m_3w.surface_textures[:2])
    chosen_2 = scene._select_surface_textures_for_scene(random.Random(17), partition="train", manifest=m_2w)
    assert chosen_2["bookcase_wood"]["source_slug"] != chosen_2["desk_wood"]["source_slug"]
    assert chosen_2["riser_wood"]["source_slug"] != chosen_2["desk_wood"]["source_slug"]

    m_1w = replace(base, surface_textures=m_3w.surface_textures[:1])
    chosen_1 = scene._select_surface_textures_for_scene(random.Random(17), partition="train", manifest=m_1w)
    assert "bookcase_wood" not in chosen_1 and "riser_wood" not in chosen_1

    # 4. Monitor LCD anti-glare satin glass shader parameters (both fallback and Principled BSDF paths).
    captured_fb: dict[str, Any] = {}
    monkeypatch.setattr(
        scene,
        "bpy",
        SimpleNamespace(
            data=SimpleNamespace(
                materials=SimpleNamespace(new=lambda name: SimpleNamespace(name=name, use_nodes=False, node_tree=None))
            )
        ),
    )
    monkeypatch.setattr(scene, "_blender_make_material", lambda name, rgb, **kw: captured_fb.update(kw) or name)
    scene._blender_make_lcd_screen_material("lcd_fb", (0.015, 0.017, 0.022))
    assert captured_fb["roughness"] == pytest.approx(0.18)
    assert captured_fb["specular_ior_level"] == pytest.approx(0.50)
    assert captured_fb["coat_weight"] == pytest.approx(0.34)
    assert captured_fb["coat_roughness"] == pytest.approx(0.12)

    bsdf_inputs = {
        k: SimpleNamespace(default_value=0.0)
        for k in ("Base Color", "Roughness", "Metallic", "IOR", "Specular IOR Level", "Coat Weight", "Coat Roughness")
    }
    bsdf_node = SimpleNamespace(inputs=bsdf_inputs)

    class _FakeNodes:
        def get(self, key: str):
            return bsdf_node if key == "Principled BSDF" else None

        def new(self, kind: str):
            if kind == "ShaderNodeLayerWeight":
                return SimpleNamespace(inputs={"Blend": SimpleNamespace(default_value=0.0)}, outputs={"Facing": "fac"})
            if kind == "ShaderNodeValToRGB":
                elems = [SimpleNamespace(color=None), SimpleNamespace(color=None)]
                return SimpleNamespace(
                    color_ramp=SimpleNamespace(elements=elems),
                    inputs={"Fac": "ramp_fac"},
                    outputs={"Color": "ramp_col"},
                )
            raise AssertionError(f"Unexpected shader node {kind}")

    fake_nt = SimpleNamespace(nodes=_FakeNodes(), links=SimpleNamespace(new=lambda _a, _b: None))
    monkeypatch.setattr(
        scene,
        "bpy",
        SimpleNamespace(
            data=SimpleNamespace(
                materials=SimpleNamespace(
                    new=lambda name: SimpleNamespace(name=name, use_nodes=False, node_tree=fake_nt)
                )
            )
        ),
    )
    scene._blender_make_lcd_screen_material("lcd_bsdf", (0.015, 0.017, 0.022))
    assert bsdf_inputs["Roughness"].default_value == pytest.approx(0.18)
    assert bsdf_inputs["Specular IOR Level"].default_value == pytest.approx(0.50)
    assert bsdf_inputs["Coat Weight"].default_value == pytest.approx(0.34)
    assert bsdf_inputs["Coat Roughness"].default_value == pytest.approx(0.12)

    # 5. Soft warm cream page-edge striations (no harsh < 150 B/W zebra bands).
    pg = np.asarray(
        Image.open(scene.generate_page_block_texture_png(tmp_path / "pg_p4f.png", seed=42)).convert("RGB"),
        dtype=np.float32,
    )
    assert float(pg.min()) >= 150.0 and float(pg.max()) <= 235.0
    assert 10.0 <= float(pg.std()) <= 20.0
    pg_g = pg.mean(axis=2)
    assert float(np.abs(np.diff(pg_g, axis=0)).mean()) > 2.0 * float(np.abs(np.diff(pg_g, axis=1)).mean())

    # 6. Colab remote render scripts guard finally: shutdown against BrokenPipeError so BLENDER_STDERR_TAIL survives.
    shard_script = colab_render_farm._build_remote_render_shard_script(
        {"shard_index": 0, "seed": 42, "partition": "train", "family_indices": [0]},
        remote_shard_tar="/tmp/s0.tar.gz",
    )
    launch_script = colab_render_farm._build_remote_launch_check_script(
        run_id="r0",
        seed=42,
        partition="val",
        allow_procedural_fallback=True,
        cpu_proxy=True,
    )
    for script_txt in (shard_script, launch_script):
        assert "import contextlib," in script_txt
        assert "with contextlib.suppress(BrokenPipeError, OSError, subprocess.TimeoutExpired):" in script_txt
        compile(script_txt, "<colab_remote_script>", "exec")


def test_booth_flanks_register_landmarks_without_relocation_unbound_local(monkeypatch):
    """Guard regression where booth_flank landmark append fell inside the landmark relocation loop."""
    manifest = build_synthetic_test_manifest()
    booth_bp = scene.generate_scene_blueprint(
        0,
        seed=5541,
        partition="train",
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype="booth_flanks_open_rear",
        manifest=manifest,
    )
    assert "booth_flank_0" in booth_bp.landmark_ids
    assert "booth_flank_1" in booth_bp.landmark_ids

    # Force a non-booth landmark relocation check to reject the first slot_ys row (0.34);
    # previously falling past `if placed_lm: break` raised UnboundLocalError on `flank_obj`.
    orig_intersects = AABB3D.intersects

    def _reject_top_row(self, other, eps=0.0):
        if abs(self.center[1] - 0.34) < 0.02 and abs(eps - 1.0e-4) < 1.0e-9:
            return True
        return orig_intersects(self, other, eps=eps)

    monkeypatch.setattr(AABB3D, "intersects", _reject_top_row)
    non_booth_bp = scene.generate_scene_blueprint(
        0,
        seed=5541,
        partition="train",
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype="side_blocker_right",
        manifest=manifest,
    )
    assert "side_blocker_right" in non_booth_bp.landmark_ids
    assert "booth_flank_0" not in non_booth_bp.landmark_ids
