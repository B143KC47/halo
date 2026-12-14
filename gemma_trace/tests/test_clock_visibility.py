"""A dark clock edge against a light surface does not identify a dial."""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gemma_trace.factory import blender_scene as scene


@pytest.mark.parametrize("dial_detail", [False, True])
def test_visible_clock_needs_detail_inside_its_silhouette(tmp_path, monkeypatch, dial_detail):
    blueprint = scene.generate_scene_blueprint(
        2, seed=42, task_family="T1", sub_bucket="clear_visible", environment="indoor"
    )
    blueprint = replace(
        blueprint,
        target_referent="alarm clock",
        objects=tuple(replace(obj, category_noun="clock") if obj.is_target else obj for obj in blueprint.objects),
    )
    raycast = scene.raycast_cpu_passes

    def render(objects, camera, **kwargs):
        rgb, index, depth = raycast(objects, camera, **kwargs)
        target = next((obj for obj in objects if obj.is_target), None)
        if target and len(objects) > 1:
            region = index == target.pass_index
            rgb[:] = 185
            rgb[region] = 12
            if dial_detail:
                ys, xs = np.nonzero(region)
                rgb[ys, xs] = np.where((xs % 4 < 2)[:, None], 180, 12)
        return rgb, index, depth

    monkeypatch.setattr(scene, "raycast_cpu_passes", render)
    reason = {}
    rows = scene.certify_and_export_blueprint_cpu(blueprint, tmp_path, drop_reason_out=reason)
    if dial_detail:
        assert rows and all(row.evidence == "visible" for row in rows)
    else:
        assert not rows
        assert reason["reason"].startswith("t1_visible_tier:clock_interior_low_detail")
        assert not list(tmp_path.rglob("*.png"))


def _use_authored_alarm_clock(monkeypatch):
    select = scene._select_hero_for_scene

    def select_clock(*args, **kwargs):
        rec, referent, category, rgb, mesh, decimate, axis = select(*args, **kwargs)
        if not kwargs.get("exclude_asset_ids"):
            rec = replace(rec, sha256=scene.ALARM_CLOCK_GLTF_SHA256, category="clock")
            return rec, "alarm clock", "clock", rgb, mesh, decimate, (0.0, 1.0, 0.0)
        return rec, referent, category, rgb, mesh, decimate, axis

    monkeypatch.setattr(scene, "_select_hero_for_scene", select_clock)


@pytest.mark.parametrize(("task", "bucket"), [("T1", "messy_visible"), ("T3", "facing_camera"), ("T1", "hidden")])
def test_authored_alarm_dial_faces_observer_in_initial_pose(monkeypatch, task, bucket):
    _use_authored_alarm_clock(monkeypatch)
    bp = scene.generate_scene_blueprint(2, task_family=task, sub_bucket=bucket, environment="indoor")
    target = next(o for o in bp.objects if o.is_target)
    yaw = scene._horizontal_forward_and_yaw(target.forward_world, target.local_forward_axis)[-1]
    # In Blender coordinates the cream dial is on -Y and the battery door is on +Y.
    dial_normal = np.array([np.sin(yaw), -np.cos(yaw)])
    sightline = np.subtract(bp.cameras[0].position_world[:2], target.position_world[:2])
    assert np.dot(dial_normal, sightline) > 0

    index = np.full((50, 50), target.pass_index)
    textured = np.full((50, 50, 3), 180, dtype=np.uint8)
    textured[:, 2::4] = 12
    assert scene._clock_detail_error(target, index, textured, index, calibrated_view=bp.cameras[0]) is None
    turned = scene._turn_target_around((target,))[0]
    assert (
        scene._clock_detail_error(turned, index, textured, index, calibrated_view=bp.cameras[0])
        == "clock_dial_facing_away"
    )


@pytest.mark.parametrize("readable_retry", [True, False])
def test_clock_sliver_retries_with_dial_facing_camera_or_drops(tmp_path, monkeypatch, readable_retry):
    _use_authored_alarm_clock(monkeypatch)
    bp = scene.generate_scene_blueprint(2, task_family="T1", sub_bucket="messy_visible", environment="indoor")
    target = next(o for o in bp.objects if o.is_target)
    solo = np.zeros((120, 168), dtype=int)
    solo[20:100, 30:130] = target.pass_index
    sliver = solo.copy()
    sliver[:, :92] = 0
    attempts = []

    def render(objects, cam, tag, mask_only):
        if tag == "comp_empty_mask" or tag.startswith("solo_anc"):
            return scene.raycast_cpu_passes(objects, cam, width_px=168, height_px=120, environment=bp.environment)
        pose = next(o for o in objects if o.is_target)
        index = solo if len(objects) == 1 else sliver
        rgb = np.full((*index.shape, 3), 185, dtype=np.uint8)
        rgb[index != 0] = 18
        if not mask_only:
            yaw = scene._horizontal_forward_and_yaw(pose.forward_world, pose.local_forward_axis)[-1]
            assert np.cos(yaw) > 0, "A patterned battery door can pass the photometric detail gate"
            attempts.append(pose.position_world)
            if readable_retry and len(attempts) > 1:
                for y in (43, 54, 65):
                    rgb[y : y + 4, 97:108] = 170
        return rgb, index, np.ones(index.shape, np.float32)

    reason = {}
    rows = scene._certify_and_export_with_renderer(bp, tmp_path, render, output_mode="inspect", drop_reason_out=reason)
    assert len(set(attempts)) == len(attempts) >= 2
    if readable_retry:
        assert len(rows) == 4, reason
        assert all(r.observability_tier == "visible_messy_sliver" for r in rows)
        assert all(r.certificate.image_sha256 == rows[0].certificate.image_sha256 for r in rows)
    else:
        assert not rows and reason["reason"].startswith("t1_visible_tier:clock_interior_low_detail")
        assert not list(tmp_path.rglob("*.png"))


def test_smooth_glass_reflection_does_not_identify_a_clock():
    blueprint = scene.generate_scene_blueprint(2, task_family="T1", sub_bucket="clear_visible")
    clock = replace(next(obj for obj in blueprint.objects if obj.is_target), category_noun="clock")
    index = np.zeros((70, 90), dtype=np.int32)
    index[10:60, 10:80] = clock.pass_index
    rgb = np.full((70, 90, 3), 190, dtype=np.uint8)
    rgb[10:60, 10:80] = np.arange(5, 75, dtype=np.uint8)[None, :, None]
    assert scene._clock_detail_error(clock, index, rgb, index).startswith("clock_interior_low_detail")
    rgb[24:48, 33:37] = 160
    rgb[44:48, 33:57] = 160
    assert scene._clock_detail_error(clock, index, rgb, index) is None


@pytest.mark.parametrize("defect", ["rim", "backplate", "speckles"])
def test_clock_face_requires_visible_body_and_coherent_high_contrast_marks(defect):
    bp = scene.generate_scene_blueprint(2, task_family="T1", sub_bucket="clear_visible")
    clock = replace(next(obj for obj in bp.objects if obj.is_target), category_noun="clock")
    solo = np.zeros((84, 100), dtype=int)
    solo[12:72, 10:90] = clock.pass_index
    index = solo.copy()
    rgb = np.full((84, 100, 3), 45, dtype=np.uint8)
    if defect == "rim":
        index[:, :73] = 0
        rgb[:, 73:] = np.where((np.arange(27) % 4 < 2)[None, :, None], 210, 45)
    elif defect == "backplate":
        rgb[20:64:4, 20:80] = 59
    else:
        rgb[13:72:3, 10:90:3] = 205
    assert scene._clock_detail_error(clock, index, rgb, solo) is not None


def test_partial_clock_with_visible_hour_marks_passes():
    bp = scene.generate_scene_blueprint(2, task_family="T1", sub_bucket="messy_visible")
    clock = replace(next(obj for obj in bp.objects if obj.is_target), category_noun="clock")
    solo = np.zeros((100, 100), dtype=int)
    solo[10:90, 10:90] = clock.pass_index
    index = solo.copy()
    index[:, :59] = 0
    rgb = np.full((100, 100, 3), 178, dtype=np.uint8)
    for y in (35, 48, 61):
        rgb[y : y + 3, 62:71] = 25
    assert scene._clock_detail_error(clock, index, rgb, solo) is None


def test_verified_clock_repairs_only_the_authored_glass_slot(tmp_path, monkeypatch):
    mesh_path = tmp_path / "fixture.gltf"
    mesh_path.write_text('{"materials":[{"name":"Alarm_Glass","alphaMode":"BLEND"},{"name":"Body"}]}')
    glass = SimpleNamespace(material=SimpleNamespace(name="Alarm_Glass.002"))
    body_material = SimpleNamespace(name="Body")
    body = SimpleNamespace(material=body_material)
    other_material = SimpleNamespace(name="OtherGlass")
    other = SimpleNamespace(material=other_material)
    meshes = [SimpleNamespace(material_slots=[body, glass, other])]
    make_lens = Mock()
    monkeypatch.setattr(scene, "_blender_make_clock_cover", make_lens)
    scene._restore_clock_cover(mesh_path, meshes)
    make_lens.assert_not_called()
    monkeypatch.setattr(scene, "ALARM_CLOCK_GLTF_SHA256", sha256(mesh_path.read_bytes()).hexdigest())
    scene._restore_clock_cover(mesh_path, meshes)
    make_lens.assert_called_once()
    assert glass.material is make_lens.return_value
    assert body.material is body_material
    assert other.material is other_material


@pytest.mark.parametrize(("readable_after_turn", "calibrated"), [(True, False), (False, False), (True, True)])
def test_chair_siblings_use_one_readable_clock_pose(tmp_path, monkeypatch, readable_after_turn, calibrated):
    if calibrated:
        _use_authored_alarm_clock(monkeypatch)
    generate = scene.generate_scene_blueprint
    initial_facing = []

    def blueprint(*args, **kwargs):
        bp = generate(*args, **kwargs)
        original = next(o for o in bp.objects if o.is_target)
        initial_facing.append(original.forward_world)
        return replace(
            bp,
            target_referent="alarm clock",
            objects=tuple(replace(o, category_noun="clock") if o.is_target else o for o in bp.objects),
        )

    monkeypatch.setattr(scene, "generate_scene_blueprint", blueprint)
    render = scene.raycast_cpu_passes
    attempts = []

    def clock_render(objects, camera, **kwargs):
        rgb, index, depth = render(objects, camera, **kwargs)
        clock = next((o for o in objects if o.is_target), None)
        if clock and len(objects) > 1:
            attempts.append(clock.forward_world)
            ys, xs = np.nonzero(index == clock.pass_index)
            rgb[ys, xs] = 8
            if readable_after_turn and clock.forward_world != initial_facing[0]:
                rgb[ys, xs] = np.where((xs % 4 < 2)[:, None], 180, 12)
        return rgb, index, depth

    monkeypatch.setattr(scene, "raycast_cpu_passes", clock_render)
    reason = {}
    rows = scene.certify_and_export_bundle_cpu(
        1, "bundle_B_frame", tmp_path, environment="indoor", drop_reason_out=reason
    )
    if calibrated:
        assert attempts == initial_facing
    if readable_after_turn and not calibrated:
        assert len(rows) == 4, reason
        assert attempts[0] != attempts[1] == attempts[2]
        assert {row.cell_id for row in rows} == {"yaw0_subject", "yaw0_camera", "yaw180_subject", "yaw180_camera"}
        assert rows[0].certificate.label != rows[2].certificate.label
        assert rows[1].certificate.label == rows[3].certificate.label
    else:
        assert not rows and reason["reason"].startswith("bundle_B_target:clock_interior_low_detail")
        assert not list(tmp_path.rglob("*.png"))
