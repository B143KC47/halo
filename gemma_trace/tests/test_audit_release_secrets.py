#!/usr/bin/env python3
"""Unit tests for the two-pass git-history and trajectory TruffleHog release auditor."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from gemma_trace.scripts import audit_release_secrets as ars
from gemma_trace.scripts.sanitize_trajectories import package_trajectories


def _make_clean_trajectories_tar(tar_path: Path) -> Path:
    session = tar_path.parent / "synthetic-session.jsonl"
    session.write_text('{"type":"GENERIC","status":"DONE"}\n', encoding="utf-8")
    package_trajectories([session], tar_path)
    return tar_path


def _th_line(detector: str, *, raw: str, verified: bool, file_path: str, line: int, commit: str | None = None) -> str:
    data: dict[str, Any] = {}
    if commit is not None:
        data["Git"] = {"file": file_path, "line": line, "commit": commit}
    else:
        data["Filesystem"] = {"file": file_path, "line": line}
    return json.dumps(
        {
            "DetectorName": detector,
            "Verified": verified,
            "Raw": raw,
            "SourceMetadata": {"Data": data},
        }
    )


def test_git_and_trajectory_audit_pass_when_all_unverified_are_classified_fps_and_zero_raw_emitted(
    tmp_path: Path,
) -> None:
    tar_path = _make_clean_trajectories_tar(tmp_path / "trajectories.tar.gz")
    fake_sha = "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
    fake_uuid = "-".join(("a" * 8, "b" * 4, "4ccc", "8ddd", "e" * 12))
    fake_banner = "E" * 32
    resolved = {"kind": "native", "cmd_prefix": ["trufflehog"], "redacted_id": "native:trufflehog"}

    def fake_runner(cmd: list[str]) -> tuple[int, str, str]:
        if "git" in cmd:
            if "--only-verified" in cmd:
                return 0, "", ""
            lines = [
                _th_line(
                    "Circle",
                    raw=fake_sha,
                    verified=False,
                    file_path="competition/submission.yaml",
                    line=112,
                    commit="c50731cf8b00",
                ),
                _th_line(
                    "Github",
                    raw="synthetic_unit_test_string_do_not_leak",
                    verified=False,
                    file_path="gemma_trace/tests/test_sanitize_trajectories.py",
                    line=44,
                    commit="cff268181400",
                ),
            ]
            return 183, "\n".join(lines) + "\n", ""
        if "--only-verified" in cmd:
            return 0, "", ""
        if any(arg.startswith("--exclude-detectors=") for arg in cmd):
            return 0, "", ""
        lines = [
            _th_line("Circle", raw=fake_sha, verified=False, file_path="/tmp/trajectories/transcript.jsonl", line=10),
            _th_line("Coda", raw=fake_uuid, verified=False, file_path="/tmp/trajectories/transcript.jsonl", line=20),
            _th_line("Shortcut", raw=fake_uuid, verified=False, file_path="/tmp/trajectories/transcript.jsonl", line=30),
            _th_line("Wit", raw=fake_banner, verified=False, file_path="/tmp/trajectories/transcript.jsonl", line=40),
        ]
        return 183, "\n".join(lines) + "\n", ""

    git_res = ars.audit_git_history(
        repo_dir=tmp_path,
        branch="work",
        since_commit=fake_sha,
        resolved_th=resolved,
        runner=fake_runner,
    )
    traj_res = ars.audit_trajectories_archive(
        trajectories_tar=tar_path,
        resolved_th=resolved,
        runner=fake_runner,
    )

    assert git_res["passed"] is True
    assert git_res["verified_pass"]["verified_secret_count"] == 0
    assert git_res["unverified_pass"]["unclassified_count"] == 0
    assert git_res["unverified_pass"]["counts_by_detector_and_class"] == {
        "Circle:whitecircle_git_sha_false_positive": 1,
        "Github:unit_test_secret_fixture": 1,
    }

    assert traj_res["passed"] is True
    assert traj_res["archive_hygiene"]["passed"] is True
    assert traj_res["verified_pass"]["verified_secret_count"] == 0
    assert traj_res["unverified_pass"]["unclassified_count"] == 0
    assert traj_res["unverified_excluding_known_fp_pass"]["passed"] is True

    # Ensure ZERO raw values appear anywhere in serialized output
    serialized = json.dumps({"git": git_res, "traj": traj_res})
    assert "synthetic_unit_test_string_do_not_leak" not in serialized
    assert fake_uuid not in serialized
    assert fake_banner not in serialized


def test_fails_closed_on_unclassified_prod_hit_or_verified_secret(tmp_path: Path) -> None:
    tar_path = _make_clean_trajectories_tar(tmp_path / "trajectories.tar.gz")
    resolved = {"kind": "native", "cmd_prefix": ["trufflehog"], "redacted_id": "native:trufflehog"}

    def bad_git_runner(cmd: list[str]) -> tuple[int, str, str]:
        if "--only-verified" in cmd:
            return 0, "", ""
        # Unverified non-SHA hit in a production script -> MUST fail closed!
        line = _th_line(
            "HuggingFace",
            raw="non_sha_token_value_1234567890",
            verified=False,
            file_path="gemma_trace/train/run_halo_sft_repro.py",
            line=99,
            commit="deadbeef1234",
        )
        return 183, line + "\n", ""

    git_res = ars.audit_git_history(
        repo_dir=tmp_path,
        branch="work",
        since_commit="",
        resolved_th=resolved,
        runner=bad_git_runner,
    )
    assert git_res["passed"] is False
    assert git_res["unverified_pass"]["unclassified_count"] == 1

    def bad_traj_runner(cmd: list[str]) -> tuple[int, str, str]:
        if "--only-verified" in cmd:
            return 183, _th_line("GitHub", raw="real_secret_placeholder", verified=True, file_path="/tmp/t.jsonl", line=1), ""
        return 0, "", ""

    traj_res = ars.audit_trajectories_archive(
        trajectories_tar=tar_path,
        resolved_th=resolved,
        runner=bad_traj_runner,
    )
    assert traj_res["passed"] is False
    assert traj_res["verified_pass"]["passed"] is False


def _git_audit(tmp_path, output="", rc=0):
    return ars.audit_git_history(
        repo_dir=tmp_path,
        branch="work",
        since_commit="",
        resolved_th={"kind": "native", "cmd_prefix": ["trufflehog"]},
        runner=lambda cmd: (0, "", "") if "--only-verified" in cmd else (rc, output, ""),
    )


@pytest.mark.parametrize("broken", ['{"Raw":"CANARY"', "invalid", "[]", "{}", '{"DetectorName":"Github"}'])
def test_malformed_detector_output_fails_closed(tmp_path, broken):
    result = _git_audit(tmp_path, broken)
    assert not result["passed"]
    assert result["malformed_line_count"] == result["unverified_pass"]["malformed_line_count"] == 1
    assert "CANARY" not in json.dumps(result)


def test_malformed_output_fails_all_archive_passes(tmp_path):
    result = ars.audit_trajectories_archive(
        trajectories_tar=_make_clean_trajectories_tar(tmp_path / "trajectories.tar.gz"),
        resolved_th={"kind": "native", "cmd_prefix": ["trufflehog"]},
        runner=lambda _: (0, "{", ""),
    )
    assert not result["passed"]
    assert result["malformed_line_count"] == 3
    for key in ("verified_pass", "unverified_pass", "unverified_excluding_known_fp_pass"):
        assert result[key]["malformed_line_count"] == 1
        assert not result[key]["passed"]


@pytest.mark.parametrize(
    ("file", "detector", "line", "count"),
    [
        ("test_sanitize_trajectories.py", "UnexpectedDetector", 44, 1),
        ("test_audit_release_secrets.py", "UnexpectedDetector", 44, 1),
        ("test_sanitize_trajectories.py", "Github", 45, 1),
        ("test_sanitize_trajectories.py", "Github", 44, 2),
    ],
)
def test_unreviewed_test_finding_fails_closed(tmp_path, file, detector, line, count):
    record = _th_line(
        detector, raw="CANARY", verified=False, file_path=f"gemma_trace/tests/{file}", line=line, commit="a" * 40
    )
    result = _git_audit(tmp_path, (record + "\n") * count, 183)
    assert not result["passed"]
    assert result["unverified_pass"]["unclassified_count"] == 1
    assert result["unverified_pass"]["unclassified_findings"][0]["classification"] == "unclassified_unverified_finding"
    assert "CANARY" not in json.dumps(result)


def test_git_receipt_records_full_stable_branch_commit(tmp_path, monkeypatch):
    head = "abcd" * 10

    def resolve(cmd, *, cwd, **kwargs):
        assert cmd[:2] == ["git", "rev-parse"]
        assert cmd[-1] == "work^{commit}"
        assert cwd == tmp_path
        return subprocess.CompletedProcess(cmd, 0, head + "\n", "")

    monkeypatch.setattr(ars.subprocess, "run", resolve)
    result = _git_audit(tmp_path)
    assert result["passed"]
    assert result["git_head_sha"] == head
    revisions = iter([head, "e" * 40])
    monkeypatch.setattr(ars, "_resolve_git_head", lambda *_: next(revisions))
    assert not _git_audit(tmp_path)["passed"]
