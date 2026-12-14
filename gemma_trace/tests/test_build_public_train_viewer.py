import hashlib
import io
import json
import tarfile
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from PIL import Image, PngImagePlugin

from gemma_trace.scripts import build_public_train_viewer as viewer


def _archive(root, path, index, rows, files):
    dst = root / path
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst, "w:gz") as archive:
        for name, raw in {index: b"".join(json.dumps(r).encode() + b"\n" for r in rows), **files}.items():
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            archive.addfile(info, io.BytesIO(raw))
    return hashlib.sha256(dst.read_bytes()).hexdigest()


def _row(refs):
    return {
        "dataset": "hb",
        "images": refs,
        "messages": [
            {"role": "user", "content": [{"type": "image"} for _ in refs] + [{"type": "text", "text": "Question"}]},
            {"role": "assistant", "content": [{"type": "text", "text": "Answer"}]},
        ],
        "internal_field": "Excluded from the public projection",
    }


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    root = tmp_path / "source"
    images = {}
    for name, color in [("masked", (32, 32, 32)), ("object", (185, 42, 84))]:
        image = Image.new("RGB", (400, 300), color)
        extra = PngImagePlugin.PngInfo()
        extra.add_text("private_fixture_metadata", "check removal")
        buf = io.BytesIO()
        image.save(buf, format="PNG", pnginfo=extra)
        images[f"bundle/images/{name}.png"] = buf.getvalue()
    index = "bundle/records.jsonl"
    path = "inputs/bop/reviewed.tar.gz"
    image_rows = [_row(["images/object.png", "images/masked.png"])]
    first = viewer.Source(path, _archive(root, path, index, image_rows, images), index, 1, 2)
    replay = "inputs/v5_vqa/replay.tar.gz"
    second = viewer.Source(replay, _archive(root, replay, index, [_row([])], {}), index, 1, 0, 2)
    monkeypatch.setattr(viewer, "SOURCES", (first, second))
    return root, tmp_path / "exports" / "viewer"


def test_published_pins_and_counts():
    assert len(viewer.SOURCES) == len({s.sha256 for s in viewer.SOURCES}) == 6
    assert [s.rows for s in viewer.SOURCES] == [2660, 952, 382, 272, 870, 320]
    assert sum(s.rows * s.repetitions for s in viewer.SOURCES) == 5776
    assert sum(s.views for s in viewer.SOURCES) == 6526


def test_order_schema_masked_previews_and_text_replay(inputs):
    root, dest = inputs
    viewer.build_public_train_viewer(root, dest)
    files = sorted(dest.iterdir())
    assert [p.name for p in files] == ["train-00000-of-00002.parquet", "train-00001-of-00002.parquet"]
    table = pq.ParquetFile(files[0]).read()
    assert table.schema.names == [
        "images",
        "question",
        "answer",
        "source_archive",
        "source_row",
        "training_repetitions",
        "preview_status",
    ]
    features = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]
    assert features["images"] == {"feature": {"_type": "Image"}, "_type": "List"}
    row = table.to_pylist()[0]
    assert (row["question"], row["answer"], row["source_row"], row["preview_status"]) == (
        "Question",
        "Answer",
        1,
        "Available",
    )
    assert [v["path"] for v in row["images"]] == ["view.jpg", "view.jpg"]
    for item, color in zip(row["images"], ((185, 42, 84), (32, 32, 32)), strict=True):
        with Image.open(io.BytesIO(item["bytes"])) as preview:
            assert preview.format == "JPEG" and preview.size == (384, 288)
            assert [label for label, _ in preview.applist] == ["APP0"]
            assert max(abs(a - b) for a, b in zip(preview.getpixel((4, 4)), color, strict=True)) <= 2
    replay = pq.ParquetFile(files[1]).read().to_pylist()[0]
    assert replay["images"] == [] and replay["training_repetitions"] == 2


def test_unreviewed_archive_preserves_all_previous_shards(inputs):
    root, dest = inputs
    viewer.build_public_train_viewer(root, dest)
    before = {p.name: p.read_bytes() for p in dest.iterdir()}
    (root / viewer.SOURCES[1].archive).write_bytes(b"an unreviewed archive with the expected filename")
    with pytest.raises(ValueError, match="reviewed public release"):
        viewer.build_public_train_viewer(root, dest)
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before
    assert list(dest.parent.iterdir()) == [dest]


def test_input_changed_after_preflight_cannot_publish(inputs, monkeypatch):
    root, dest = inputs
    replay = viewer.SOURCES[-1]
    altered = _row([])
    altered["messages"][-1]["content"][0]["text"] = "Changed completion"
    _archive(root, "replacement.tar.gz", replay.records, [altered], {})
    replacement = (root / "replacement.tar.gz").read_bytes()
    original = hashlib.file_digest

    def change_after_hash(stream, algorithm):
        result = original(stream, algorithm)
        if algorithm == "sha256" and Path(stream.name) == root / replay.archive:
            (root / replay.archive).write_bytes(replacement)
        return result

    monkeypatch.setattr(hashlib, "file_digest", change_after_hash)
    with pytest.raises(ValueError, match="Archive changed during the build"):
        viewer.build_public_train_viewer(root, dest)
    assert not dest.exists()


def test_failed_directory_install_restores_previous_release(inputs, monkeypatch):
    root, dest = inputs
    viewer.build_public_train_viewer(root, dest)
    before = {p.name: p.read_bytes() for p in dest.iterdir()}
    rename = Path.rename

    def failed_install(path, target):
        if target == dest and path.parent.name.startswith(".viewer-build-"):
            raise OSError("simulated install failure")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", failed_install)
    with pytest.raises(OSError, match="simulated install failure"):
        viewer.build_public_train_viewer(root, dest)
    assert {p.name: p.read_bytes() for p in dest.iterdir()} == before
