"""Regressions for preparing only the reviewed BOP rows and pixels for release."""

import hashlib
import io
import json
import tarfile

import pytest
from PIL import Image

from gemma_trace.scripts import package_public_bop as packages


def _source(tmp_path, root, files, monkeypatch):
    source = tmp_path / "original.tar.gz"
    with tarfile.open(source, "w:gz") as tar:
        for name, raw in files.items():
            member = tarfile.TarInfo(f"{root}/{name}")
            member.size = len(raw)
            tar.addfile(member, io.BytesIO(raw))
    with source.open("rb") as raw:
        monkeypatch.setitem(packages._AUDITED_INPUTS, packages._source_fingerprint(raw), root)
    return source


def _load(path, root):
    with tarfile.open(path) as tar:
        return {member.name.removeprefix(root + "/"): tar.extractfile(member).read() for member in tar}


@pytest.mark.parametrize("root", [packages._V2, packages._V3B])
def test_public_pack_uses_only_reviewed_rows_and_referenced_images(tmp_path, monkeypatch, root):
    name = "images/hb_000001_000001.jpg"
    image = b"reviewed source bytes"
    row = {
        "id": "hb-training-example",
        "dataset": "hb",
        "source": "bop_hb",
        "license": "CC0-1.0",
        "attribution": {"dataset": "hb"},
        "certificate": {"bop_dataset": "hb"},
        "images": [name],
        "image_sha256": ["a" * 64],
        "real_scene_id": "hb_000001",
        "task_family": "T1",
        "mode": "yes_no",
        "sub_bucket": "visible",
        "semantic_answer": "yes",
        "partition": "train",
    }
    kept = (json.dumps(row) + "\n").encode()
    data = b'{"dataset":"lm","id":"excluded"}\n' + kept
    files = dict.fromkeys(packages._INDICES[root], data)
    files.update(
        {
            name: image,
            "images/hb_000001_000002.jpg": b"unused",
            "images/lm_000001_000001.jpg": b"excluded",
            "contact_sheet.html": b"unreviewed",
            "manifest.json": b'{"n_records":99}',
        }
    )
    if root == packages._V2:
        files["census.json"] = b'{"hb":{"dataset":"hb"},"lm":{"dataset":"lm"}}'
    checksums = f"{hashlib.sha256(image).hexdigest()}  {name}\n".encode()
    monkeypatch.setitem(packages._REVIEWED_IMAGE_CHECKSUM_FILES, root, hashlib.sha256(checksums).hexdigest())
    source = _source(tmp_path, root, files, monkeypatch)
    output = tmp_path / "release.tar.gz"
    packages.package_public_bop(source, output)
    release = _load(output, root)
    expected = {*packages._INDICES[root], name, "manifest.json", "images.sha256"}
    if root == packages._V2:
        expected.add("census.json")
        assert set(json.loads(release["census.json"])) == {"hb"}
    assert set(release) == expected
    assert all(release[n] == kept for n in packages._INDICES[root])
    assert release[name] == image and release["images.sha256"] == checksums
    assert json.loads(release["manifest.json"])["dataset_row_counts"] == {"hb": 1}
    prior = output.read_bytes()
    packages.package_public_bop(source, output)
    assert output.read_bytes() == prior
    source.write_bytes(source.read_bytes() + b"unknown input")
    with pytest.raises(ValueError, match="not been reviewed"):
        packages.package_public_bop(source, output)
    assert output.read_bytes() == prior


def test_mask_changes_only_rectangle_and_replaces_every_image_reference(tmp_path, monkeypatch):
    root = packages._KINECT
    old = "images/hb_kinect_000002_000001.jpg"
    updated = old.replace(".jpg", ".png")
    raw = io.BytesIO()
    Image.new("RGB", (15, 12), (52, 141, 210)).save(raw, format="JPEG")
    original = raw.getvalue()
    record = {"id": "scene-row", "images": [old], "image_sha256": ["e" * 64], "answer": "yes"}
    lines = (json.dumps(record) + "\n").encode()
    files = {old: original, "records.jsonl": lines, "subset.jsonl": lines, "manifest.json": b"{}"}
    monkeypatch.setitem(packages._BACKGROUND_BOXES, root, {old: (9, 0, 15, 3)})
    source = _source(tmp_path, root, files, monkeypatch)
    output = tmp_path / "release.tar.gz"
    packages.package_public_bop(source, output)
    release = _load(output, root)
    assert old not in release
    with Image.open(io.BytesIO(original)) as before, Image.open(io.BytesIO(release[updated])) as after:
        expected = before.convert("RGB")
        expected.paste((0, 0, 0), (9, 0, 15, 3))
        assert expected.tobytes() == after.convert("RGB").tobytes()
    for name in ("records.jsonl", "subset.jsonl"):
        row = json.loads(release[name])
        assert row == {**record, "images": [updated], "image_sha256": [packages.compute_image_pixel_sha256(expected)]}
    manifest = json.loads(release["manifest.json"])["privacy_masks"]
    assert manifest["n_images"] == manifest["n_records"] == 1
