"""Exercise the public trajectory boundary with synthetic, non-sensitive content."""

from __future__ import annotations

import gzip
import io
import json
import tarfile
from pathlib import Path

import pytest

from gemma_trace.scripts import package_public_trajectories as public
from gemma_trace.scripts import sanitize_trajectories as sanitizer
from gemma_trace.scripts.audit_release_secrets import audit_trajectories_archive


def _source(members: list[tuple[str, bytes]]) -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as archive:
        for name, data in members:
            member = tarfile.TarInfo("trajectories/" + name)
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    buf.seek(0)
    return buf


def test_only_enumerated_event_evidence_reaches_release(tmp_path: Path) -> None:
    target = tmp_path / "public.tar.gz"
    expected = [
        {"ordinal": 1, "type": "USER_INPUT", "status": "DONE", "tool_call_count": 0},
        {"ordinal": 2, "type": "PLANNER_RESPONSE", "status": "RUNNING", "tool_call_count": 2},
    ]
    releases = []
    for marker in ("sensitive-fixture-one", "unrelated-fixture-two"):
        events = [
            {
                "type": "USER_INPUT",
                "status": "DONE",
                "content": marker,
                "source": marker,
                "step_index": 832,
                "model": marker,
                "created_at": marker,
                "future_field": {marker: marker},
            },
            {
                "type": "PLANNER_RESPONSE",
                "status": "RUNNING",
                "thinking": marker,
                "ordinal": marker,
                "tool_calls": [{"name": marker, "arguments": [marker], "result": marker}, marker],
            },
        ]
        raw = "\n".join(json.dumps(e) for e in events).encode()
        source = _source(
            [
                (marker + ".jsonl", raw),
                ("another-" + marker + ".jsonl", b'{"type":"GENERIC","status":"ERROR"}\n'),
                ("manifest.json", json.dumps({"private_hash": marker}).encode()),
            ]
        )
        assert public.package_public_trajectories(source, target) == {
            "schema_version": 1,
            "session_count": 2,
            "event_count": 3,
        }
        releases.append(target.read_bytes())
        assert marker.encode() not in gzip.decompress(releases[-1])
    assert releases[0] == releases[1]
    with tarfile.open(target) as out:
        assert out.getnames() == [
            "trajectories/manifest.json",
            "trajectories/session-0001.jsonl",
            "trajectories/session-0002.jsonl",
        ]
        assert all(m.isfile() and (m.uid, m.gid, m.uname, m.gname, m.mtime) == (0, 0, "", "", 0) for m in out)
        assert [json.loads(b) for b in out.extractfile(out.getmembers()[1])] == expected
        assert json.load(out.extractfile(out.getmembers()[2])) == {
            "ordinal": 1,
            "type": "GENERIC",
            "status": "ERROR",
            "tool_call_count": 0,
        }


@pytest.mark.parametrize(
    "bad",
    [
        b"unstructured private text",
        b"null",
        b'{"type":"untrusted-type","status":"DONE"}',
        b'{"type":"GENERIC","status":{"private":"text"}}',
        b'{"type":"GENERIC","status":"DONE","tool_calls":"untrusted content"}',
        b"",
    ],
)
def test_invalid_event_preserves_prior_release(tmp_path: Path, bad: bytes) -> None:
    target = tmp_path / "public.tar.gz"
    target.write_bytes(b"previous release")
    source = _source([("a.jsonl", b'{"type":"GENERIC","status":"DONE"}'), ("b.jsonl", bad)])
    with pytest.raises(ValueError):
        public.package_public_trajectories(source, target)
    assert target.read_bytes() == b"previous release"


def test_public_cli_runs_and_rejects_ambiguous_archives(tmp_path: Path) -> None:
    source = tmp_path / "input.tar.gz"
    target = tmp_path / "output.tar.gz"
    event = b'{"type":"CHECKPOINT","status":"INVALID"}'
    source.write_bytes(_source([("private.jsonl", event)]).getvalue())
    assert public.main([str(source), str(target)]) == 0
    with pytest.raises(SystemExit):
        public.main([str(source), str(source)])
    with pytest.raises(ValueError, match="duplicate"):
        public.package_public_trajectories(_source([("a.jsonl", event), ("a.jsonl", event)]), target)
    with pytest.raises(ValueError, match="Unexpected"):
        public.package_public_trajectories(_source([("../untrusted.jsonl", event)]), target)


def test_colon_separated_token_is_removed_from_structured_and_embedded_json(tmp_path: Path) -> None:
    composite = "fixture-component" + ":" + "second-component"
    payload = {"token": composite, "eos_token": "<end_of_turn>"}
    src = tmp_path / "input.jsonl"
    dst = tmp_path / "clean.jsonl"
    src.write_text(json.dumps({"structured": payload, "embedded": json.dumps(payload)}) + "\n", encoding="utf-8")
    with pytest.raises(sanitizer.SecretLeakError, match="json_kv_secret"):
        sanitizer.scan_text_for_secrets(json.dumps(payload))
    sanitizer.sanitize_jsonl_file(src, dst)
    raw = dst.read_text(encoding="utf-8")
    assert composite not in raw
    row = json.loads(raw)
    assert row["structured"]["token"] == json.loads(row["embedded"])["token"] == "<REDACTED_JSON_SECRET>"
    assert row["structured"]["eos_token"] == "<end_of_turn>"


def test_normal_cli_and_release_verifier_accept_only_public_metadata(tmp_path: Path) -> None:
    session = tmp_path / "private-source-name.jsonl"
    session.write_text(
        json.dumps({"type": "PLANNER_RESPONSE", "status": "DONE", "tool_calls": ["private-detail"]}) + "\n",
        encoding="utf-8",
    )
    archive = tmp_path / "release.tar.gz"
    assert sanitizer.main(["--inputs", str(session), "--output-tar", str(archive)]) == 0
    stage = tmp_path / "verified"
    assert public.stage_verified_public_trajectories(archive, stage) == {
        "schema_version": 1,
        "session_count": 1,
        "event_count": 1,
    }
    assert json.loads((stage / "session-0001.jsonl").read_bytes()) == {
        "ordinal": 1,
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "tool_call_count": 1,
    }
    repacked = tmp_path / "repacked.tar.gz"
    with archive.open("rb") as stream:
        public.package_public_trajectories(stream, repacked)
    assert repacked.read_bytes() == archive.read_bytes()
    assert sanitizer.main(["--inputs", str(session), "--output-tar", str(archive), "--private-redacted"]) == 0
    report = audit_trajectories_archive(
        trajectories_tar=archive,
        resolved_th={"kind": "native", "cmd_prefix": ["synthetic-tool"]},
        runner=lambda _: pytest.fail("Unexpected external scan of a private transcript"),
    )
    assert report["passed"] is False
    assert report["archive_hygiene"]["public_event_schema"] == "failed"


@pytest.mark.parametrize(
    "row",
    [
        {"ordinal": 1, "type": "GENERIC", "status": "DONE", "tool_call_count": 0, "new_field": "private"},
        {"ordinal": True, "type": "GENERIC", "status": "DONE", "tool_call_count": 0},
        {"ordinal": 1, "type": "GENERIC", "status": "DONE", "tool_call_count": -1},
    ],
)
def test_audit_rejects_extra_or_ambiguous_fields(tmp_path: Path, row: dict) -> None:
    archive = tmp_path / "release.tar.gz"
    archive.write_bytes(
        _source(
            [
                ("manifest.json", b'{"schema_version": 1, "session_count": 1, "event_count": 1}\n'),
                ("session-0001.jsonl", json.dumps(row).encode() + b"\n"),
            ]
        ).getvalue()
    )
    with pytest.raises(ValueError):
        public.stage_verified_public_trajectories(archive, tmp_path / "checked")
