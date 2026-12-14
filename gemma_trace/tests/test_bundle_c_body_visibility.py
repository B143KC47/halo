"""Mask-level checks for partial target visibility before a Bundle C beauty pass."""

from dataclasses import replace

import numpy as np
import pytest

from gemma_trace.factory import blender_scene as scene
from gemma_trace.factory.asset_catalog_v5 import build_synthetic_test_manifest


def cup_masks():
    solo = np.zeros((120, 168), dtype=bool)
    solo[20:90, 32:92] = True
    solo[28:36, 92:132] = True
    solo[74:82, 92:132] = True
    solo[28:82, 124:132] = True
    handle = solo.copy()
    handle[:, :92] = False
    body = solo.copy()
    body[:, 54:] = False
    return solo, handle, body


@pytest.mark.parametrize("flipped", [False, True])
def test_peripheral_handle_and_visible_body_within_sliver_band(flipped):
    solo, handle, body = cup_masks()
    if flipped:
        solo, handle, body = (np.fliplr(m) for m in (solo, handle, body))
    for mask in (handle, body):
        assert scene.BUNDLE_C_SLIVER_MIN_RATIO <= mask.sum() / solo.sum() <= scene.BUNDLE_C_SLIVER_MAX_RATIO
    assert scene._visible_silhouette_core_share(handle, solo) == 0.0
    assert scene._visible_silhouette_core_share(body, solo) >= scene.BUNDLE_C_MIN_VISIBLE_CORE_SHARE
    assert scene._visible_silhouette_core_share(np.zeros_like(solo), solo) == 0.0


def test_handle_only_candidate_retries_before_beauty(tmp_path):
    solo, handle, body = cup_masks()
    screens = []
    beauty = []

    def renderer(blueprint):
        def render(objs, cam, tag, mask_only):
            if tag.startswith(("c_sliver_screen_", "c_solo_s_", "c_sliver_")):
                target = next(o for o in objs if o.is_target)
                if tag.startswith("c_sliver_screen_"):
                    assert mask_only
                    screens.append(tag.removeprefix("c_sliver_screen_"))
                    mask = handle if len(screens) == 1 else body
                elif tag.startswith("c_solo_s_"):
                    assert mask_only
                    mask = solo
                else:
                    assert not mask_only
                    beauty.append(tag.removeprefix("c_sliver_").removesuffix("_beauty_only"))
                    mask = body
                rgb = np.zeros((*solo.shape, 3), dtype=np.uint8)
                rgb[20:55] = 240
                return rgb, mask.astype(np.int32) * target.pass_index, np.ones(solo.shape, dtype=np.float32)
            return scene.raycast_cpu_passes(
                objs,
                cam,
                width_px=168,
                height_px=120,
                environment=blueprint.environment,
                visible_walls=blueprint.scaffold.visible_walls if len(objs) > 1 else (),
                room_bounds=blueprint.scaffold.room_bounds if len(objs) > 1 else None,
                hdri_id=blueprint.hdri_id,
                hdri_yaw_deg=blueprint.hdri_yaw_deg,
            )

        return render

    records = scene._export_cf_bundle_with_renderer(
        2,
        "bundle_C_sliver",
        tmp_path / "bundle",
        renderer,
        seed=42,
        partition="val",
        manifest=build_synthetic_test_manifest(asset_root=str(tmp_path / "assets")),
        output_mode="inspect",
    )
    assert len(records) == 2
    assert len(screens) == 2 and screens[0] != screens[1]
    assert beauty == [screens[1]]
    assert (
        records[0].certificate.geometry_margins["visible_silhouette_core_share"]
        >= scene.BUNDLE_C_MIN_VISIBLE_CORE_SHARE
    )


@pytest.mark.parametrize(("family_index", "head_on_left"), [(2, True), (6, False)])
def test_elephant_sliver_requires_a_visible_detailed_head_in_both_mirrors(
    tmp_path, monkeypatch, family_index, head_on_left
):
    generate = scene.generate_scene_blueprint

    def elephant_blueprint(*args, **kwargs):
        bp = generate(*args, **kwargs)
        target = next(o for o in bp.objects if o.is_target)
        return replace(
            bp,
            assets=tuple(
                replace(a, sha256=scene.CARVED_ELEPHANT_GLTF_SHA256) if a.asset_id == target.asset_id else a
                for a in bp.assets
            ),
            objects=tuple(
                replace(o, forward_world=(0, 1, 0), local_forward_axis=(0, 1, 0)) if o.is_target else o
                for o in bp.objects
            ),
        )

    monkeypatch.setattr(scene, "generate_scene_blueprint", elephant_blueprint)
    solo = np.zeros((120, 168), dtype=bool)
    solo[35:74, 28:136] = True
    for start in (34, 51, 104, 119):
        solo[74:94, start : start + 7] = True
    head = solo.copy()
    head[:, 64:] = False
    rear = solo.copy()
    rear[:, :100] = False
    if not head_on_left:
        solo, head, rear = (np.fliplr(m) for m in (solo, head, rear))
    for partial in (head, rear):
        assert scene.BUNDLE_C_SLIVER_MIN_RATIO <= partial.sum() / solo.sum() <= scene.BUNDLE_C_SLIVER_MAX_RATIO
        assert scene._visible_silhouette_core_share(partial, solo) >= scene.BUNDLE_C_MIN_VISIBLE_CORE_SHARE
    screens, beauty, poses = [], [], set()

    def renderer(bp):
        def render(objs, cam, tag, mask_only):
            tgt = next((o for o in objs if o.is_target), None)
            if tgt is not None:
                poses.add(tgt.forward_world)
            if tag.startswith(("c_sliver_screen_", "c_solo_s_", "c_sliver_")):
                rgb = np.full((*solo.shape, 3), 190, np.uint8)
                if tag.startswith("c_sliver_screen_"):
                    screens.append(tag.removeprefix("c_sliver_screen_"))
                    mask = rear if len(screens) == 1 else head
                elif tag.startswith("c_solo_s_"):
                    mask = solo
                else:
                    beauty.append(tag.removeprefix("c_sliver_").removesuffix("_beauty_only"))
                    mask = head
                rgb[mask] = 10
                if len(beauty) >= 2:
                    ys, xs = np.nonzero(mask)
                    rgb[ys, xs] = np.where((xs % 4 < 2)[:, None], 72, 10)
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
        family_index,
        "bundle_C_sliver",
        tmp_path / "bundle",
        renderer,
        seed=42,
        partition="val",
        manifest=build_synthetic_test_manifest(asset_root=str(tmp_path / "assets")),
        output_mode="inspect",
    )
    assert [r.evidence for r in rows] == ["visible", "hidden"]
    assert beauty == screens[1:] and len(beauty) == 2
    assert poses == {(0, 1 if head_on_left else -1, 0)}
    margins = rows[0].certificate.geometry_margins
    assert margins["head_profile_coverage"] >= scene.BUNDLE_C_MIN_HEAD_PROFILE_COVERAGE
    assert margins["head_profile_luma_span_u8"] >= scene.BUNDLE_C_MIN_HEAD_LUMA_SPAN_U8
