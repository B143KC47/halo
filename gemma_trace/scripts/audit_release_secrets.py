#!/usr/bin/env python3
"""Deterministic two-pass TruffleHog git-history & trajectory archive auditor for Clause 5.

Produces a strictly redacted, machine-verifiable JSON receipt (ZERO raw secret strings ever
stored or printed) across BOTH release artifacts:

  1. Git history (`--branch <branch> --since-commit <base_commit>`):
     - Pass 1 (`--only-verified --fail`): asserts 0 verified secrets across ALL detectors.
     - Pass 2 (`--no-verification --fail`): classifies every unverified regex hit and FAILS
       CLOSED if any hit falls outside:
         * `whitecircle_git_sha_false_positive`: `Circle` detector matching a 40-hex commit SHA;
         * `unit_test_secret_fixture`: synthetic redactor fixtures strictly inside designated
           secret-sanitizer unit-test files (`gemma_trace/tests/test_sanitize_trajectories.py`,
           `gemma_trace/tests/test_audit_release_secrets.py`).

  2. Sanitized trajectories archive (`trajectories.tar.gz`):
     - Archive hygiene: `uid=gid=0`, `uname=gname=""`, `tarinfo.mtime=0`, `gzip mtime=0`, and
       100% SHA-256 parity against `trajectories/manifest.json`.
     - Pass 1 (`--only-verified --fail`): asserts 0 verified secrets across ALL detectors.
     - Pass 2 (`--no-verification --fail`): classifies every unverified regex hit and FAILS
       CLOSED if any hit falls outside audited non-secret structural classes:
         * `whitecircle_git_sha_false_positive` (`Circle` on 40-hex git commit SHA);
         * `conversation_uuid_false_positive` (`Coda`/`Shortcut` on RFC-4122 session UUID);
         * `pytest_repeated_char_banner` (`Wit` on single-character repeated banner >=16 chars).
     - Pass 3 (`--no-verification --exclude-detectors=Circle,Coda,Shortcut,Wit --fail`):
       asserts 0 unverified findings across all remaining TruffleHog detectors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zlib
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from gemma_trace.scripts.package_public_trajectories import stage_verified_public_trajectories
from gemma_trace.scripts.sanitize_trajectories import (
    _probe_trufflehog_version,
    _win_to_wsl_path,
    resolve_trufflehog,
)

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
UUID_V4_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
KNOWN_TRAJECTORY_FP_DETECTORS: tuple[str, ...] = ("Circle", "Coda", "Shortcut", "Wit")
# Reviewed with TruffleHog 3.100.1. The audit test itself had no detector hits.
_SANITIZER_TEST = "gemma_trace/tests/test_sanitize_trajectories.py"
_REVIEWED_FIXTURE_LINES = {
    (_SANITIZER_TEST, "Github"): (44,),
    (_SANITIZER_TEST, "GoogleOauth2"): (904,),
    (_SANITIZER_TEST, "MongoDB"): (747,),
    (_SANITIZER_TEST, "Postgres"): (745,),
    (_SANITIZER_TEST, "URI"): (222, 741, 743, 744),
}
_FIXTURE_LIMITS = {key: len(lines) for key, lines in _REVIEWED_FIXTURE_LINES.items()}
_TRUFFLEHOG_TIMEOUT_SEC = 600


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate scanner field")
    return fields


def _reject_constant(_value: str) -> None:
    raise ValueError("Non-finite scanner number")


def _parse_trufflehog_stdout(stdout: str) -> tuple[list[dict[str, Any]], int]:
    """Retain only redacted metadata and count every unreadable nonblank line."""
    records: list[dict[str, Any]] = []
    malformed = 0
    for line in stdout.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line, object_pairs_hook=_unique_fields, parse_constant=_reject_constant)
            det = obj["DetectorName"]
            verified = obj["Verified"]
            raw_secret = obj["Raw"]
            data = obj["SourceMetadata"]["Data"]
            (source,) = (name for name in ("Git", "Filesystem") if name in data)
            loc = data[source]
            raw_file = loc["file"]
            safe_line = loc["line"]
            raw_commit = loc["commit"] if source == "Git" else ""
            if (
                "\ufffd" in line
                or not isinstance(det, str) or not det.strip()
                or type(verified) is not bool
                or not isinstance(raw_secret, str) or not raw_secret
                or not isinstance(raw_file, str) or not raw_file
                or type(safe_line) is not int or safe_line < 0
                or (source == "Git" and not re.fullmatch(r"[0-9a-f]{7,40}", raw_commit))
            ):
                raise ValueError("Malformed scanner record")
        except (KeyError, TypeError, ValueError, RecursionError):
            malformed += 1
            continue
        raw_file = raw_file.replace("\\", "/")
        records.append(
            {
                "detector": str(det),
                "verified": verified,
                "file": raw_file,
                "basename": Path(raw_file).name if raw_file else None,
                "line": safe_line,
                "commit": raw_commit[:12] if raw_commit else None,
                "raw_is_hex40": bool(HEX40_RE.match(raw_secret)),
                "raw_is_uuid": bool(UUID_V4_RE.match(raw_secret)),
                "raw_is_single_char_repeat": len(raw_secret) >= 16 and len(set(raw_secret)) == 1,
                "raw_length": len(raw_secret),
            }
        )
    return records, malformed


def classify_trajectory_finding(rec: dict[str, Any]) -> str:
    """Classify one unverified trajectory finding without exposing any raw string."""
    if rec.get("verified"):
        return "verified_secret"
    det = str(rec.get("detector") or "")
    if det == "Circle" and rec.get("raw_is_hex40"):
        return "whitecircle_git_sha_false_positive"
    if det in {"Coda", "Shortcut"} and rec.get("raw_is_uuid"):
        return "conversation_uuid_false_positive"
    if det == "Wit" and rec.get("raw_is_single_char_repeat"):
        return "pytest_repeated_char_banner"
    return "unclassified_unverified_finding"


def classify_git_finding(rec: dict[str, Any]) -> str:
    """Classify one unverified git-history finding without exposing any raw string."""
    if rec.get("verified"):
        return "verified_secret"
    det = str(rec.get("detector") or "")
    rel_file = str(rec.get("file") or "").removeprefix("./")
    if rel_file == "competition/submission.yaml" and det == "Circle" and rec.get("raw_is_hex40"):
        return "whitecircle_git_sha_false_positive"
    if rec.get("line") in _REVIEWED_FIXTURE_LINES.get((rel_file, det), ()):
        return "unit_test_secret_fixture"
    return "unclassified_unverified_finding"


def _summarize_classifications(records: Sequence[dict[str, Any]], classifier: Callable[[dict[str, Any]], str]) -> tuple[
    dict[str, int], list[dict[str, Any]], list[dict[str, Any]]
]:
    counts: Counter[str] = Counter()
    classified: list[dict[str, Any]] = []
    unclassified: list[dict[str, Any]] = []
    fixture_counts: Counter[tuple[str, str]] = Counter()
    seen_lines: set[tuple[str, str, int]] = set()
    for rec in records:
        cls = classifier(rec)
        if cls == "unit_test_secret_fixture":
            key = (rec["file"].removeprefix("./"), rec["detector"])
            fixture_counts[key] += 1
            location = (*key, rec["line"])
            if fixture_counts[key] > _FIXTURE_LIMITS[key] or location in seen_lines:
                cls = "unclassified_unverified_finding"
            seen_lines.add(location)
        counts[f"{rec['detector']}:{cls}"] += 1
        entry = {
            "detector": rec["detector"],
            "verified": rec["verified"],
            "file": rec["file"] if rec.get("commit") else rec["basename"],
            "line": rec["line"],
            "commit": rec["commit"],
            "classification": cls,
        }
        classified.append(entry)
        if cls in {"verified_secret", "unclassified_unverified_finding"}:
            unclassified.append(entry)
    return dict(sorted(counts.items())), classified, unclassified


def _default_run_trufflehog(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=_TRUFFLEHOG_TIMEOUT_SEC,
        check=False,
    )
    return int(proc.returncode), proc.stdout or "", proc.stderr or ""


def _resolve_target_path(path: Path, resolved_th: dict[str, Any]) -> str:
    if resolved_th["kind"] == "wsl":
        return _win_to_wsl_path(path, distro=resolved_th.get("distro"))
    return path.resolve().as_posix()


def _resolve_git_head(repo_dir: Path, branch: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "--end-of-options", f"{branch or 'HEAD'}^{{commit}}"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and HEX40_RE.fullmatch(sha) else None


def audit_git_history(
    *,
    repo_dir: Path,
    branch: str,
    since_commit: str,
    resolved_th: dict[str, Any],
    runner: Callable[[list[str]], tuple[int, str, str]] = _default_run_trufflehog,
) -> dict[str, Any]:
    """Run two-pass TruffleHog git-history audit on `<branch>` since `<since_commit>`."""
    head = _resolve_git_head(repo_dir, branch)
    repo_uri = f"file://{_resolve_target_path(repo_dir, resolved_th)}"
    common = [*resolved_th["cmd_prefix"], "git", "--json", "--no-update", "--fail"]
    if branch:
        common.extend(["--branch", branch])
    if since_commit:
        common.extend(["--since-commit", since_commit])

    rc_v, out_v, _ = runner([*common, "--only-verified", repo_uri])
    verified_recs, malformed_v = _parse_trufflehog_stdout(out_v)
    verified_clean = rc_v == 0 and not malformed_v and len(verified_recs) == 0

    rc_u, out_u, _ = runner([*common, "--no-verification", repo_uri])
    unverified_recs, malformed_u = _parse_trufflehog_stdout(out_u)
    counts, classified, bad = _summarize_classifications(unverified_recs, classify_git_finding)
    unverified_tool_ok = rc_u in (0, 183) and not malformed_u
    unverified_clean = unverified_tool_ok and len(bad) == 0 and not (rc_u == 183 and len(unverified_recs) == 0)

    head_stable = head is not None and head == _resolve_git_head(repo_dir, branch)
    # An injected scanner can exercise the parser outside a Git checkout.
    bound = head_stable or (head is None and runner is not _default_run_trufflehog)
    passed = verified_clean and unverified_clean and bound
    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "git_head_sha": head,
        "malformed_line_count": malformed_v + malformed_u,
        "branch": branch,
        "since_commit": since_commit,
        "verified_pass": {
            "returncode": rc_v,
            "malformed_line_count": malformed_v,
            "verified_secret_count": len(verified_recs),
            "passed": verified_clean,
        },
        "unverified_pass": {
            "returncode": rc_u,
            "malformed_line_count": malformed_u,
            "total_findings": len(unverified_recs),
            "unclassified_count": len(bad),
            "counts_by_detector_and_class": counts,
            "classified_findings": classified,
            "unclassified_findings": bad,
            "passed": unverified_clean,
        },
    }


def audit_trajectories_archive(
    *,
    trajectories_tar: Path,
    resolved_th: dict[str, Any],
    exclude_detectors: Sequence[str] = KNOWN_TRAJECTORY_FP_DETECTORS,
    runner: Callable[[list[str]], tuple[int, str, str]] = _default_run_trufflehog,
) -> dict[str, Any]:
    """Run archive-hygiene + three-pass TruffleHog verification on `trajectories.tar.gz`."""
    if not trajectories_tar.is_file():
        raise FileNotFoundError(f"Trajectories archive not found: {trajectories_tar}")

    stage = Path(tempfile.mkdtemp(prefix="audit_rel_traj_"))
    try:
        try:
            manifest = stage_verified_public_trajectories(trajectories_tar, stage / "trajectories")
        except (ValueError, tarfile.TarError, OSError, EOFError, zlib.error):
            return {
                "status": "failed",
                "passed": False,
                "archive_hygiene": {"passed": False, "public_event_schema": "failed"},
            }

        target = _resolve_target_path(stage, resolved_th)
        base_fs = [*resolved_th["cmd_prefix"], "filesystem", "--json", "--no-update", "--fail"]

        rc_v, out_v, _ = runner([*base_fs, "--only-verified", target])
        v_recs, malformed_v = _parse_trufflehog_stdout(out_v)
        verified_clean = rc_v == 0 and not malformed_v and len(v_recs) == 0

        rc_u, out_u, _ = runner([*base_fs, "--no-verification", target])
        u_recs, malformed_u = _parse_trufflehog_stdout(out_u)
        counts, classified, bad = _summarize_classifications(u_recs, classify_trajectory_finding)
        unverified_clean = (
            rc_u in (0, 183) and not malformed_u and len(bad) == 0 and not (rc_u == 183 and len(u_recs) == 0)
        )

        excl_csv = ",".join(dict.fromkeys(str(d).strip() for d in exclude_detectors if str(d).strip()))
        rc_ex, out_ex, _ = runner([*base_fs, "--no-verification", f"--exclude-detectors={excl_csv}", target])
        ex_recs, malformed_ex = _parse_trufflehog_stdout(out_ex)
        excluded_clean = rc_ex == 0 and not malformed_ex and len(ex_recs) == 0

        passed = verified_clean and unverified_clean and excluded_clean
        return {
            "status": "passed" if passed else "failed",
            "passed": passed,
            "malformed_line_count": malformed_v + malformed_u + malformed_ex,
            "tar_sha256": _sha256_file(trajectories_tar),
            "tar_size_bytes": trajectories_tar.stat().st_size,
            "session_file_count": manifest["session_count"],
            "event_count": manifest["event_count"],
            "archive_hygiene": {"passed": True, "public_event_schema": "verified"},
            "verified_pass": {
                "returncode": rc_v,
                "malformed_line_count": malformed_v,
                "verified_secret_count": len(v_recs),
                "passed": verified_clean,
            },
            "unverified_pass": {
                "returncode": rc_u,
                "malformed_line_count": malformed_u,
                "total_findings": len(u_recs),
                "unclassified_count": len(bad),
                "counts_by_detector_and_class": counts,
                "classified_findings": classified,
                "unclassified_findings": bad,
                "passed": unverified_clean,
            },
            "unverified_excluding_known_fp_pass": {
                "excluded_detectors": list(exclude_detectors),
                "returncode": rc_ex,
                "malformed_line_count": malformed_ex,
                "finding_count": len(ex_recs),
                "passed": excluded_clean,
            },
        }
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def run_release_secret_audit(
    *,
    repo_dir: Path,
    branch: str = "work",
    since_commit: str = "",
    trajectories_tar: Path | None = None,
    trufflehog_bin: str | None = None,
    runner: Callable[[list[str]], tuple[int, str, str]] = _default_run_trufflehog,
) -> dict[str, Any]:
    resolved_th = resolve_trufflehog(trufflehog_bin)
    if resolved_th is None:
        raise RuntimeError("trufflehog binary is required but was not found on PATH, --trufflehog-bin, or WSL.")
    th_version = _probe_trufflehog_version(resolved_th)

    git_res = audit_git_history(
        repo_dir=repo_dir,
        branch=branch,
        since_commit=since_commit,
        resolved_th=resolved_th,
        runner=runner,
    )
    traj_res: dict[str, Any] | None = None
    if trajectories_tar is not None:
        traj_res = audit_trajectories_archive(
            trajectories_tar=trajectories_tar,
            resolved_th=resolved_th,
            runner=runner,
        )

    passed = bool(git_res["passed"]) and (True if traj_res is None else bool(traj_res["passed"]))
    return {
        "schema_version": "lucidgemma-release-secret-audit-v1",
        "passed": passed,
        "trufflehog_bin": resolved_th.get("redacted_id") or resolved_th["kind"],
        "trufflehog_version": th_version,
        "git_secret_audit": git_res,
        "trajectory_secret_audit": traj_res,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run strictly redacted two-pass TruffleHog git-history and trajectories.tar.gz audits."
    )
    parser.add_argument("--repo-dir", type=Path, default=Path("."))
    parser.add_argument("--branch", default="work")
    parser.add_argument("--since-commit", default="e4048dd7cbbfbc71dacf58281fa0f9063675af9f")
    parser.add_argument("--trajectories-tar", type=Path, default=None)
    parser.add_argument("--trufflehog-bin", default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_release_secret_audit(
        repo_dir=args.repo_dir.resolve(),
        branch=str(args.branch or "").strip(),
        since_commit=str(args.since_commit or "").strip(),
        trajectories_tar=args.trajectories_tar.resolve() if args.trajectories_tar else None,
        trufflehog_bin=args.trufflehog_bin,
    )
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
