from dataclasses import replace

import pytest

from gemma_trace.factory import blender_scene, build_synthetic_test_manifest


@pytest.mark.parametrize("archetype", ["side_blocker_left", "side_blocker_right"])
def test_monitor_retains_screened_generated_pose_after_diversifying_retries(archetype):
    scene = blender_scene.generate_scene_blueprint(
        12,
        partition="val",
        task_family="T1",
        sub_bucket="hidden",
        environment="indoor",
        force_opaque_enclosure=False,
        force_hidden_archetype=archetype,
        manifest=build_synthetic_test_manifest(),
    )
    monitor = next(obj for obj in scene.objects if obj.object_id == scene.occluder_object_id)
    x, y, _ = monitor.position_world
    surface = monitor.support_surface_z
    generated = replace(
        next(obj for obj in scene.objects if obj.is_target),
        width_m=0.1092,
        depth_m=0.0576,
        height_m=0.0962,
        position_world=(round(x - 0.025, 4), round(y + 0.155, 4), round(surface + 0.0481, 4)),
        support_surface_z=surface,
    )
    poses = blender_scene._sheltered_target_poses(scene, generated)

    assert len(poses) == 4
    assert poses[-1] == generated
    assert len({pose.position_world for pose in poses}) == 4
    assert abs(poses[1].position_world[0] - generated.position_world[0]) == pytest.approx(0.02)
    assert poses[1].position_world[1:] == generated.position_world[1:]
    assert blender_scene._sheltered_target_poses(scene, poses[0]) == poses[:3]

    colliding = replace(generated, position_world=(x, y, generated.position_world[2]))
    assert blender_scene._sheltered_target_poses(scene, colliding) == poses[:3]
