import json
from pathlib import Path

from gemma_trace.factory import blender_scene, build_synthetic_test_manifest


def test_bundle_d_exports_measured_margins_in_photo_order(tmp_path, monkeypatch):
    raycast = blender_scene.raycast_cpu_passes
    certify = blender_scene.certify_counterfactual_occlusion
    measured = {}

    def render(objects, cam, **kwargs):
        rgb, indices, depth = raycast(objects, cam, **kwargs)
        if len(objects) > 1:
            increment = 4 if cam.view_id == "view1" else 2
            rgb[1, 1, 0] = 100 + (increment if any(obj.is_target for obj in objects) else 0)
        return rgb, indices, depth

    def capture(*args, **kwargs):
        result = certify(*args, **kwargs)
        if result.passed:
            measured[kwargs["world2_pass_id"]] = result.margins
        return result

    monkeypatch.setattr(blender_scene, "raycast_cpu_passes", render)
    monkeypatch.setattr(blender_scene, "certify_counterfactual_occlusion", capture)
    rows = blender_scene.certify_and_export_bundle_cpu(
        3, "bundle_D_twoview", tmp_path, manifest=build_synthetic_test_manifest()
    )
    assert {row.cell_id for row in rows} == {"reveals", "still_hidden", "reveals_order_swap"}
    assert measured["d_hid1_w2"]["max_u8_diff"] != measured["d_hid2_w2"]["max_u8_diff"]
    expected = {"view_hid1": measured["d_hid1_w2"], "view_hid2": measured["d_hid2_w2"]}
    directory = tmp_path / "families" / rows[0].family_id
    certificates = [json.loads(line) for line in (directory / "certificates.jsonl").read_text().splitlines()]
    baselines = {row.cell_id: row.certificate.observability_stats["baseline_deg"] for row in rows}
    assert baselines["still_hidden"] != baselines["reveals"]
    assert baselines["reveals_order_swap"] == baselines["reveals"]
    for row, certificate in zip(rows, certificates, strict=True):
        stats = certificate["observability_stats"]
        assert stats == row.certificate.observability_stats
        assert certificate["extra"]["t2_baseline_deg"] == stats["baseline_deg"]
        assert row.certificate.extra["t2_baseline_deg"] == stats["baseline_deg"]
        for photo, image in enumerate(row.images, start=1):
            prefix = f"v{photo}_"
            actual = {key.removeprefix(prefix): value for key, value in stats.items() if key.startswith(prefix)}
            assert isinstance(actual.pop("roll_deg"), float)
            name = Path(image).stem
            if name == "view_rev":
                assert actual == {"max_u8_diff": 0.0}  # Historical visible-view placeholder.
            else:
                assert actual.pop("patch16_u8_diff") == expected[name]["max_16x16_patch_mean_u8_diff"]
                assert actual == expected[name]
