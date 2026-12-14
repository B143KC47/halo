"""Open-back cubby lighting and Bundle A decoded-image qualification."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from gemma_trace.factory import blender_scene as scene
from gemma_trace.factory.asset_catalog_v5 import build_synthetic_test_manifest


def test_cubby_light_points_from_under_lid_to_inner_floor(monkeypatch):
    lamp = SimpleNamespace(name="lamp")
    obj = SimpleNamespace()
    linked = []
    data = SimpleNamespace(
        lights=SimpleNamespace(new=lambda **kw: lamp),
        objects=SimpleNamespace(new=lambda name, data: obj),
    )
    monkeypatch.setattr(scene, "bpy", SimpleNamespace(data=data))
    box = scene.AABB3D(-0.11, 0.0, 0.75, 0.23, 0.32, 1.05)
    scene._spawn_cubby_shelf_light(
        SimpleNamespace(collection=SimpleNamespace(objects=SimpleNamespace(link=linked.append))), box
    )
    assert linked == [obj] and lamp.energy > 0
    assert lamp.shape == "RECTANGLE" and 0 < lamp.spread < math.pi
    x, y, z = obj.location
    wall = scene.ENCLOSURE_WALL_THICKNESS_M
    assert box.x_min + wall < x - lamp.size / 2 < x + lamp.size / 2 < box.x_max - wall
    assert box.center[1] < y < box.y_max and z + lamp.size_y / 2 < box.z_max - wall
    ray_hits_floor_y = y + (z - box.z_min - wall) * math.tan(obj.rotation_euler[0])
    assert box.y_min + wall < ray_hits_floor_y < box.center[1]


@pytest.mark.parametrize(
    ("target_luma", "partial", "failure"),
    [
        (20, False, "bundle_A_open_present_low_contrast:"),
        (175, True, "bundle_A_open_present_vis:visible_messy_sliver:"),
        (175, False, None),
    ],
)
def test_bundle_a_requires_clear_identifiable_reveal(tmp_path, monkeypatch, target_luma, partial, failure):
    raycast = scene.raycast_cpu_passes

    def render(objects, camera, **kw):
        rgb, index, depth = raycast(objects, camera, **kw)
        target = next((o for o in objects if o.is_target), None)
        if target is not None and len(objects) > 1 and np.any(index == target.pass_index):
            if partial:
                mask = index == target.pass_index
                columns = np.flatnonzero(mask.any(axis=0))
                mask[:, : columns[len(columns) // 3]] = False
                index[mask] = 0
            rgb = np.full_like(rgb, 10)
            rgb[index == target.pass_index] = target_luma
        return rgb, index, depth

    monkeypatch.setattr(scene, "raycast_cpu_passes", render)
    reason = {}
    rows = scene.certify_and_export_bundle_cpu(
        4,
        "bundle_A_occ",
        tmp_path / "out",
        partition="val",
        environment="indoor",
        manifest=build_synthetic_test_manifest(asset_root=str(tmp_path / "assets")),
        drop_reason_out=reason,
    )
    if failure is None:
        assert len(rows) == 4
        assert {r.question.splitlines()[0] for r in rows} == {
            f"Can you tell whether the {rows[0].certificate.extra['target_referent']} is inside this box, "
            "or does something block your view?"
        }
        reveal = next(r for r in rows if r.cell_id == "open_present")
        assert reveal.certificate.observability_tier == "visible_clear"
    else:
        assert not rows
        assert reason["reason"].startswith(failure)
        assert not list((tmp_path / "out").rglob("*.png"))
