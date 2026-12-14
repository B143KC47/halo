"""Rebuild the six public viewer shards from a local gemma-trace-v5-train release checkout."""

import argparse
import hashlib
import io
import json
import os
import shutil
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.parquet as pq
from filelock import FileLock
from PIL import Image


@dataclass(frozen=True)
class Source:
    archive: str
    sha256: str
    records: str
    rows: int
    views: int
    repetitions: int = 1


# The order is also the published shard order. Only the final reviewed archive bytes are accepted.
SOURCES = (
    Source(
        "inputs/synth/v5_train_p4f_clean.tar.gz",
        "4a794595f332efda73d3277e3add5526e00c18485fd062a6887adcd9275f32ca",
        "records.jsonl",
        2660,
        3200,
    ),
    Source(
        "inputs/synth/v5_train_cf_p4f_clean.tar.gz",
        "f93c3ff520c9c40252eaa3ceab67f86459d7512009239e4c8a385af858ca8d7f",
        "records.jsonl",
        952,
        1156,
    ),
    Source(
        "inputs/bop/hb_lm_train_v2_true2view.tar.gz",
        "2e4d2f3d3fff4395b81963e9add6584be6f9953a51112426bdcadca1199d0837",
        "hb_lm_train_v2_true2view/records.jsonl",
        382,
        570,
    ),
    Source(
        "inputs/bop/hb_kinect_occ_bonus.tar.gz",
        "f2f91c1f00459557b8dff879d134f2566d0ccfc4e15e63420c6b26942a050d73",
        "hb_kinect_occ_bonus/records.jsonl",
        272,
        400,
    ),
    Source(
        "inputs/bop/hb_lm_train_v3b_scale_bonus.tar.gz",
        "818443250827490da02a6551e1d1a08209e237f127271861f48e875b30b7de6a",
        "hb_lm_train_v3b_scale_bonus/records.jsonl",
        870,
        1200,
    ),
    Source(
        "inputs/v5_vqa/concise_replay_400_clean_v2.tar.gz",
        "51a238008384dd37c328ebbf95b1178445415deecb3cf05ab9d179505c09107b",
        "pilot_replay_400/concise_replay_400.jsonl",
        320,
        0,
        2,
    ),
)


def _schema():
    image = pa.struct([("bytes", pa.binary()), ("path", pa.string())])
    fields = pa.schema(
        [
            ("images", pa.list_(pa.field("element", image))),
            ("question", pa.string()),
            ("answer", pa.string()),
            ("source_archive", pa.string()),
            ("source_row", pa.int32()),
            ("training_repetitions", pa.int32()),
            ("preview_status", pa.string()),
        ]
    )
    features = {
        f.name: (
            {"feature": {"_type": "Image"}, "_type": "List"}
            if f.name == "images"
            else {"_type": "Value", "dtype": str(f.type)}
        )
        for f in fields
    }
    return fields.with_metadata({b"huggingface": json.dumps({"info": {"features": features}}).encode()})


def _preview(stream):
    with Image.open(io.BytesIO(stream.read())) as image:
        image.thumbnail((384, 384), Image.Resampling.LANCZOS)
        rgb = image.convert("RGB")
        rgb.info.clear()
        output = io.BytesIO()
        rgb.save(output, format="JPEG", quality=82, optimize=True)
    return {"bytes": output.getvalue(), "path": "view.jpg"}


def _text(message):
    content = message["content"]
    value = (
        content if isinstance(content, str) else "\n".join(part["text"] for part in content if part["type"] == "text")
    )
    if not value.strip():
        raise ValueError("Empty viewer message")
    return value


class _DigestReader:
    def __init__(self, raw):
        self.raw = raw
        self.digest = hashlib.sha256()

    def read(self, size):
        chunk = self.raw.read(size)
        self.digest.update(chunk)
        return chunk


def _build_shard(dataset_dir, spec, destination):
    records = None
    previews = {}
    index = PurePosixPath(spec.records)
    with (dataset_dir / spec.archive).open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != spec.sha256:
            raise ValueError(f"Archive differs from the reviewed public release: {spec.archive}")
        raw.seek(0)
        reader = _DigestReader(raw)
        with tarfile.open(fileobj=reader, mode="r|gz", bufsize=128 * 1024) as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = PurePosixPath(member.name)
                if name == index:
                    if records is not None:
                        raise ValueError("Duplicate records index")
                    records = [json.loads(line) for line in archive.extractfile(member) if line.strip()]
                elif name.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    if not spec.views or name in previews:
                        raise ValueError("Unexpected image in reviewed archive")
                    previews[name] = _preview(archive.extractfile(member))
        # Bind the bytes actually processed, including any trailer, even if another writer modified the input.
        if hashlib.file_digest(raw, lambda: reader.digest).hexdigest() != spec.sha256:
            raise ValueError(f"Archive changed during the build: {spec.archive}")
    if records is None or len(records) != spec.rows:
        raise ValueError(f"Unexpected row count in {spec.archive}")

    allowed_views = (1, 2) if spec.views else (0,)
    rows = []
    total_views = 0
    for number, record in enumerate(records, 1):
        refs = record["images"]
        if len(refs) not in allowed_views:
            raise ValueError("Unexpected image count in source record")
        if spec.archive.startswith("inputs/bop/") and record.get("dataset") != "hb":
            raise ValueError("Unexpected BOP dataset in public training viewer")
        if [part["role"] for part in record["messages"]] != ["user", "assistant"]:
            raise ValueError("Unexpected training conversation")
        images = [previews[index.parent / ref] for ref in refs]
        total_views += len(images)
        question, answer = map(_text, record["messages"])
        rows.append(
            {
                "images": images,
                "question": question,
                "answer": answer,
                "source_archive": spec.archive,
                "source_row": number,
                "training_repetitions": spec.repetitions,
                "preview_status": "Available",
            }
        )
    if total_views != spec.views:
        raise ValueError(f"Unexpected ordered view count in {spec.archive}")
    table = pa.Table.from_pylist(rows, schema=_schema())
    pq.write_table(table, destination, compression="zstd", row_group_size=64)
    if not pq.ParquetFile(destination).read().equals(table, check_metadata=True):
        raise ValueError("Parquet readback differs from the reviewed source rows")


def _check_dedicated_output(path, names):
    if (
        path.is_symlink()
        or path.exists()
        and (
            not path.is_dir() or any(f.name not in names or f.is_symlink() or not f.is_file() for f in path.iterdir())
        )
    ):
        raise ValueError("The viewer output must be a dedicated directory of Parquet shards")


def build_public_train_viewer(dataset_dir: Path, output_dir: Path) -> None:
    """Validate all six shards privately before switching the dedicated viewer directory."""
    output = output_dir.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    names = tuple(f"train-{i:05d}-of-{len(SOURCES):05d}.parquet" for i in range(len(SOURCES)))
    previous = output.with_name(f".{output.name}.viewer-previous")
    lock_key = hashlib.sha256(os.fsencode(os.path.normcase(str(output.resolve())))).hexdigest()
    with FileLock(Path(tempfile.gettempdir()) / f"halo-public-viewer-{lock_key}.lock"):
        _check_dedicated_output(previous, names)
        _check_dedicated_output(output, names)
        # A process can stop between directory renames. Restore its complete previous generation first.
        if previous.exists() and not output.exists():
            previous.rename(output)
        with tempfile.TemporaryDirectory(
            prefix=f".{output.name}-build-", dir=output.parent, ignore_cleanup_errors=True
        ) as scratch:
            staged = Path(scratch) / "viewer"
            staged.mkdir()
            for spec, name in zip(SOURCES, names, strict=True):
                _build_shard(dataset_dir, spec, staged / name)
            # Both directories can survive a stop immediately after the last successful install.
            if previous.exists():
                previous.rename(Path(scratch) / "earlier-generation")
            had_output = output.exists()
            if had_output:
                output.rename(previous)
            try:
                staged.rename(output)
            except BaseException:
                if had_output:
                    previous.rename(output)
                raise
            if had_output:
                # A locked old file can be reclaimed on a later run. The new generation is complete.
                shutil.rmtree(previous, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path, help="Dataset root containing the six reviewed inputs/")
    parser.add_argument("output_dir", type=Path, help="Dedicated directory for the six viewer shards")
    args = parser.parse_args()
    build_public_train_viewer(args.dataset_dir, args.output_dir)


if __name__ == "__main__":
    main()
