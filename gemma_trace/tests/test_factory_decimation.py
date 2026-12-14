"""Disconnected surfaces must survive the same decimation budget as an ordinary landmark."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from gemma_trace.factory import blender_scene as scene


def _triangle(index, vertices, area):
    edges = [tuple(sorted((vertices[i - 1], vertices[i]))) for i in range(3)]
    return SimpleNamespace(index=index, vertices=vertices, area=area, edge_keys=edges)


def test_decimation_pins_a_face_per_island():
    faces = [_triangle(0, (0, 1, 2), 1), _triangle(1, (1, 2, 3), 2), _triangle(2, (4, 5, 6), 0.001)]
    mesh = Mock()
    mesh.data.polygons = faces
    group = mesh.vertex_groups.new.return_value
    group.name = "TraceSurfaceAnchors.001"
    modifier = SimpleNamespace(ratio=0.18)

    scene._pin_decimation_islands(mesh, modifier)

    group.add.assert_called_once_with([1, 2, 3, 4, 5, 6], 1.0, "REPLACE")
    assert (modifier.vertex_group, modifier.invert_vertex_group, modifier.vertex_group_factor) == (
        group.name,
        True,
        1.0,
    )
    assert modifier.ratio == 0.18


def test_stranded_patch_protects_incident_source_faces_and_their_seam_copies(monkeypatch):
    vertices = [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 0),
        (0, -1, 0),
        (1, 0, 0),
        (2, 0, 0),
        (2, 1, 0),
        (2, -1, 0),
        (10, 0, 0),
    ]
    source = SimpleNamespace(
        vertices=[SimpleNamespace(co=point) for point in vertices],
        polygons=[SimpleNamespace(vertices=face) for face in [(0, 1, 2), (3, 4, 1), (5, 6, 7), (7, 6, 8)]],
    )
    reduced = SimpleNamespace(
        vertices=[SimpleNamespace(index=i, co=point) for i, point in enumerate([(0.02, 0, 0), *vertices[6:]])],
        polygons=[SimpleNamespace(vertices=(1, 2, 3))],
    )
    mesh = Mock(data=source)
    group = Mock()
    mesh.vertex_groups = {"anchors": group}
    evaluated = mesh.evaluated_get.return_value
    evaluated.to_mesh.return_value = reduced
    monkeypatch.setattr(scene, "bpy", Mock())

    scene._pin_stranded_surfaces(mesh, SimpleNamespace(vertex_group="anchors"))

    group.add.assert_called_once_with([0, 1, 2, 3, 4, 5], 1.0, "REPLACE")
    evaluated.to_mesh_clear.assert_called_once_with()


@pytest.mark.parametrize(
    ("topology", "triangles", "error", "islands", "strands"),
    [
        ([(0, 0)], [], None, 0, 0),
        ([(0, 7), (0, 0)], [1500, 1500], None, 1, 0),
        ([(0, 7), (0, 5), (0, 0)], [1500, 1498, 1500], None, 1, 1),
        ([(0, 7), (0, 5), (0, 5)], [1500, 1500, 1500], "loose_verts_explosion", 1, 1),
        ([(0, 7), (6, 0)], [1500, 1500], "non_manifold_explosion", 1, 0),
        ([(0, 7)], [1500, 1501], "triangle budget", 1, 0),
        ([(0, 7), (0, 5)], [1500, 1498, 1501], "triangle budget", 1, 1),
        ([(6, 0)], [], "non_manifold_explosion", 0, 0),
    ],
)
def test_decimation_retry_verifies_welded_baseline(monkeypatch, topology, triangles, error, islands, strands):
    mesh, modifier = object(), object()
    island_protection, strand_protection = Mock(), Mock()
    topology_stats = Mock(side_effect=topology)
    monkeypatch.setattr(scene, "_pin_decimation_islands", island_protection)
    monkeypatch.setattr(scene, "_pin_stranded_surfaces", strand_protection)
    monkeypatch.setattr(scene, "_evaluated_world_vertices", lambda _: np.array([[0, 0, 0], [1, 1, 1]]))
    monkeypatch.setattr(scene, "_evaluated_mesh_topology_stats", topology_stats)
    monkeypatch.setattr(scene, "_evaluated_loop_triangles", Mock(side_effect=triangles))
    pose = SimpleNamespace(asset_id="test_asset", object_id="landmark_left")
    args = ([mesh], [(mesh, modifier)], (1.0, 1.0, 1.0), 0, 0, pose, 1400)

    if error:
        with pytest.raises(ValueError, match=error):
            scene._verify_decimated_asset(*args)
    else:
        scene._verify_decimated_asset(*args)
    assert topology_stats.call_count == len(topology)
    for protection, calls in ((island_protection, islands), (strand_protection, strands)):
        assert protection.call_count == calls
        if calls:
            protection.assert_called_once_with(mesh, modifier)
