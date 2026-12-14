from dataclasses import replace

import pytest

from gemma_trace.factory import blender_scene, build_synthetic_test_manifest


@pytest.mark.parametrize("archetype", ["side_blocker_left", "side_blocker_right"])
def test_monitor_rescreens_initial_pose_for_oblique_light(monkeypatch, archetype):
    scene = blender_scene.generate_scene_blueprint(
        1002,
        partition="val",
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype=archetype,
        manifest=build_synthetic_test_manifest(),
    )
    monitor = next(obj for obj in scene.objects if obj.object_id == scene.occluder_object_id)
    blocker = monitor.aabb()
    cup = replace(
        next(obj for obj in scene.objects if obj.is_target),
        width_m=0.1263,
        depth_m=0.0906,
        height_m=0.1349,
    )
    surface = scene.scaffold.support_surfaces[0].z_surface
    x = monitor.position_world[0]
    near_y = blocker.y_max + 0.5 * cup.depth_m + 0.015
    far_y = near_y + 0.15
    near = replace(cup, position_world=(x, near_y, round(surface + 0.5 * cup.height_m, 4)))
    far = replace(near, position_world=(x, far_y, near.position_world[2]))
    monkeypatch.setattr(blender_scene, "compute_hidden_grid", lambda *_: [(x, near_y, surface)])

    for pose in (near, far):
        assert blender_scene.check_finite_aperture_direct_key_coverage(pose.aabb(), (monitor,))[0]
        assert blender_scene.vis_frac(pose.aabb().expanded(0.012), scene.cameras[0], scene.scaffold) == 0
    # A horizontal ray from the far corner escapes around the riser from the original pose.
    # From the nearer pose even the front edge of the monitor remains between that ray and the room.
    assert far.aabb().x_max + 0.6 * (far.aabb().y_max - blocker.y_max) > blocker.x_max
    assert near.aabb().x_max + 0.6 * (near.aabb().y_max - blocker.y_min) < blocker.x_max
    assert blender_scene._sheltered_target_poses(scene, far) == [near, far]
