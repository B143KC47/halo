"""Visual label corrections apply to identified meshes during ingestion and legacy manifest loading."""

import json
from dataclasses import asdict

import pytest

from gemma_trace.factory.asset_catalog_v5 import PBRMeshAsset, V5AssetManifest, build_synthetic_test_manifest
from gemma_trace.factory.blender_scene import asset_record_from_pbr_mesh


def test_categorical_correction_survives_manifest_roundtrip():
    slug = "Calphalon_Kitchen_Essentials_12_Cast_Iron_Fry_Pan_Black"
    manifest = build_synthetic_test_manifest()
    old = asdict(manifest.heroes[0]) | {
        "asset_id": f"hero_48_{slug}",
        "partition": "val",
        "source": "gso_hf",
        "source_slug": slug,
        "sha256": "31264a8333f6c6ed4be591f65d0d04b51768154feab5a756f6d33855c195bc77",
        "referent": "frying pan",
        "category_noun": "pan",
        "has_intrinsic_front": True,
    }
    fresh = PBRMeshAsset(**old)
    legacy = manifest.to_dict() | {"heroes": [old]}
    loaded = V5AssetManifest.from_dict(json.loads(json.dumps(legacy))).heroes[0]
    assert loaded == fresh
    assert asdict(fresh) == old | {"referent": "bowl", "category_noun": "bowl", "has_intrinsic_front": False}
    assert PBRMeshAsset.from_dict(fresh.to_dict()) == fresh
    scene_asset = asset_record_from_pbr_mesh(loaded, "assets")
    assert (scene_asset.category, scene_asset.has_intrinsic_front) == ("bowl", False)


@pytest.mark.parametrize(
    ("source", "slug", "digest"),
    [
        ("gso_hf", "Chefmate_8_Frypan", "31264a8333f6c6ed4be591f65d0d04b51768154feab5a756f6d33855c195bc77"),
        ("gso_hf", "Calphalon_Kitchen_Essentials_12_Cast_Iron_Fry_Pan_Black", "0" * 64),
        (
            "polyhaven",
            "Calphalon_Kitchen_Essentials_12_Cast_Iron_Fry_Pan_Black",
            "31264a8333f6c6ed4be591f65d0d04b51768154feab5a756f6d33855c195bc77",
        ),
    ],
)
def test_unverified_mesh_retains_its_own_pan_labels(source, slug, digest):
    row = asdict(build_synthetic_test_manifest().heroes[0]) | {
        "source": source,
        "source_slug": slug,
        "sha256": digest,
        "category_noun": "pan",
        "referent": "frying pan",
        "has_intrinsic_front": True,
    }
    assert asdict(PBRMeshAsset(**row)) == row
