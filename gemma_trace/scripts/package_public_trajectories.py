"""Export ordered event metadata from a Halo trajectory archive for public release."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
import tempfile
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

from gemma_trace.scripts.sanitize_trajectories import (
    _public_event,
    _write_deterministic_tar_gz,
    _write_public_manifest,
    _write_public_session,
    _write_trajectory_tar,
)


def stage_verified_public_trajectories(archive: Path, stage: Path) -> dict[str, int]:
    """Reconstruct only allowed public fields and verify the entire tar payload before external scanning."""
    session_numbers: set[int] = set()
    event_count = 0
    manifest_bytes = None
    stage.mkdir()
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            if not member.isfile():
                raise ValueError("Expected regular files in the public archive")
            stream = source.extractfile(member)
            if stream is None:
                raise ValueError("Unreadable public archive member")
            with stream:
                if member.name == "trajectories/manifest.json":
                    if manifest_bytes is not None or member.size > 256:
                        raise ValueError("Invalid public manifest")
                    manifest_bytes = stream.read()
                    continue
                match = re.fullmatch(r"trajectories/session-([0-9]{4,})\.jsonl", member.name)
                if not match:
                    raise ValueError("Unexpected public session filename")
                index = int(match[1])
                filename = f"session-{index:04d}.jsonl"
                if member.name != "trajectories/" + filename or index in session_numbers:
                    raise ValueError("Invalid public session number")
                session_numbers.add(index)
                ordinal = 0
                with (stage / filename).open("wb") as output:
                    for raw_line in stream:
                        ordinal += 1
                        try:
                            row = json.loads(raw_line)
                        except ValueError:
                            raise ValueError("Invalid public event encoding") from None
                        canonical = _public_event(row, ordinal, require_metadata=True)
                        output.write((json.dumps(canonical, separators=(",", ":")) + "\n").encode())
                if ordinal == 0:
                    raise ValueError("Empty public session")
                event_count += ordinal
    if not session_numbers or session_numbers != set(range(1, len(session_numbers) + 1)):
        raise ValueError("Missing public session")
    manifest = _write_public_manifest(stage, len(session_numbers), event_count)
    if manifest_bytes != (stage / "manifest.json").read_bytes():
        raise ValueError("Public manifest does not match recorded events")
    # Compare uncompressed bytes to cover metadata, duplicate JSON keys, padding and trailing content
    # while accepting different gzip compression levels.
    with tempfile.TemporaryFile() as expected, archive.open("rb") as raw:
        with tarfile.open(fileobj=expected, mode="w", format=tarfile.PAX_FORMAT) as tf:
            _write_trajectory_tar(stage, tf)
        expected.seek(0)
        if raw.read(8) != b"\x1f\x8b\x08\x00\x00\x00\x00\x00":
            raise ValueError("Unexpected public gzip header")
        raw.seek(0)
        decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
        for chunk in iter(lambda: raw.read(8192), b""):
            data = decoder.decompress(chunk)
            if decoder.unused_data or data != expected.read(len(data)):
                raise ValueError("Public archive contains additional or noncanonical content")
        if not decoder.eof or expected.read(1):
            raise ValueError("Incomplete public archive")
    return manifest


def package_public_trajectories(source_archive: BinaryIO, output_tar: Path) -> dict[str, int]:
    """Project source sessions onto a closed schema and atomically publish the local archive."""
    session_count = 0
    event_count = 0
    seen: set[str] = set()
    with tempfile.TemporaryDirectory(prefix="halo_public_trajectory_") as tmp:
        stage = Path(tmp)
        with tarfile.open(fileobj=source_archive, mode="r|gz") as source:
            for member in source:
                if member.isdir() and member.name == "trajectories":
                    continue
                if not member.isfile() or member.name in seen:
                    raise ValueError("Unexpected or duplicate source archive member")
                seen.add(member.name)
                if member.name == "trajectories/manifest.json":
                    continue
                parts = member.name.split("/")
                if len(parts) != 2 or parts[0] != "trajectories" or not parts[1].endswith(".jsonl"):
                    raise ValueError("Unexpected source archive member")
                session_count += 1
                target = stage / f"session-{session_count:04d}.jsonl"
                stream = source.extractfile(member)
                if stream is None:
                    raise ValueError("Unreadable source session")
                with stream:
                    event_count += _write_public_session(stream, target)
        if not session_count:
            raise ValueError("Source archive contains no sessions")
        manifest = _write_public_manifest(stage, session_count, event_count)
        _write_deterministic_tar_gz(stage, output_tar)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_archive", type=Path)
    parser.add_argument("output_tar", type=Path)
    args = parser.parse_args(argv)
    if args.source_archive.resolve() == args.output_tar.resolve():
        parser.error("Choose a separate output archive")
    with args.source_archive.open("rb") as source:
        manifest = package_public_trajectories(source, args.output_tar)
    sys.stdout.write(json.dumps(manifest) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
