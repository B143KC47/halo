"""CPU unit tests for `gemma_trace/scripts/sanitize_trajectories.py` (pure synthetic fixtures)."""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import tarfile
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from gemma_trace.scripts import sanitize_trajectories as st

_package_private_transcripts = partial(st.package_trajectories, private_redacted=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_sanitize_text_redacts_all_credential_and_pii_patterns_and_preserves_handles() -> None:
    """Every required secret, email, and OS home-path pattern is deterministically redacted while @handles survive."""
    pem_block = (
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEA7fakeKeyPayloadLine000111222333444555666\n"
        "SECONDLINEFAKEBASE64PAYLOAD99988877766655544433322211100\n"
        "-----END RSA PRIVATE KEY-----"
    )
    jwt_fake = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV"
    raw = "\n".join(
        [
            "HF token: hf_AbCdEfGhIjKlMnOpQrStUvWxYz",
            "HF oauth: hf_oauth_ZyXwVuTsRqPoNmLkJiHgFeDcBa",
            "Modal id: ak-Ab12Cd34Ef56Gh78Ij90Kl and secret: as-Zy98Xw76Vu54Ts32Rq10Po",
            "OpenAI key: sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz012345",
            "Anthropic key: sk-ant-api03-FakeAnthropicKeyValue9876543210",
            "Google API key: AIzaSyDummyGoogleApiKey1234567890abcdefg",
            "GitHub classic: ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
            "GitHub oauth: gho_ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210",
            "GitHub fine-grained: github_pat_11ABCDEFG0123456789_xyzXYZ0123456789abc",
            "Slack token: xoxb" + "-123456789012-123456789012-AbCdEfGhIjKlMnOpQrStUvWx",
            "AWS key: AKIAIOSFODNN7EXAMPLE",
            f"JWT: {jwt_fake}",
            "Header1: Authorization: Bearer superSecretHeaderToken987654321",
            "Header2: Authorization: Basic dXNlcjpzdXBlcnNlY3JldHBhc3M=",
            "Standalone Bearer superSecretStandaloneBearerToken12345",
            "CLI env: hf jobs run --env HF_TOKEN=hf_InlineEnvToken9876543210 --flavor h200",
            "Shell assign: export OPENAI_API_KEY=sk-proj-ShellExportSecret9876543210",
            f"PEM:\n{pem_block}",
            "Emails: alice.smith+ops@example.com and bob@sub.domain.co.uk",
            "Handles: @B143KC47 @coordinator @verifier @eval-bench (and module gemma_trace.train.hf_jobs_train_eval)",
            "Normal English hyphenated phrases: as-configured and as-documented stay untouched",
            r"Win path: C:\Users\alice_win\Desktop\repo\run.py and C:\Users\alice_win",
            "Win forward: C:/Users/bob_win/work/file.jsonl",
            "WSL path: /mnt/c/Users/carol_wsl/project/data.json",
            "macOS path: /Users/dave_mac/Documents/notes.txt",
            "Linux path: /home/eve_linux/.config/tool.json",
        ]
    )

    sanitized, counts = st.sanitize_text_with_report(raw)

    # Zero secret substrings or PII identifiers survive.
    forbidden_substrings = [
        "hf_AbCdEfGhIjKlMnOpQrStUvWxYz",
        "hf_oauth_ZyXwVuTsRqPoNmLkJiHgFeDcBa",
        "ak-Ab12Cd34Ef56Gh78Ij90Kl",
        "as-Zy98Xw76Vu54Ts32Rq10Po",
        "sk-proj-AbCdEfGhIjKlMnOpQrStUvWxYz012345",
        "sk-ant-api03-FakeAnthropicKeyValue9876543210",
        "AIzaSyDummyGoogleApiKey1234567890abcdefg",
        "ghp_AbCdEfGhIjKlMnOpQrStUvWxYz0123456789",
        "gho_ZyXwVuTsRqPoNmLkJiHgFeDcBa9876543210",
        "github_pat_11ABCDEFG0123456789_xyzXYZ0123456789abc",
        "xoxb" + "-123456789012-123456789012-AbCdEfGhIjKlMnOpQrStUvWx",
        "AKIAIOSFODNN7EXAMPLE",
        jwt_fake,
        "superSecretHeaderToken987654321",
        "dXNlcjpzdXBlcnNlY3JldHBhc3M=",
        "superSecretStandaloneBearerToken12345",
        "hf_InlineEnvToken9876543210",
        "sk-proj-ShellExportSecret9876543210",
        "MIIEowIBAAKCAQEA7fakeKeyPayload",
        "BEGIN RSA PRIVATE KEY",
        "alice.smith+ops@example.com",
        "bob@sub.domain.co.uk",
        "alice_win",
        "bob_win",
        "carol_wsl",
        "dave_mac",
        "eve_linux",
    ]
    for secret in forbidden_substrings:
        assert secret not in sanitized, f"Secret/PII survived redaction: {secret}"

    # Expected placeholders and non-secret preservation.
    assert "<REDACTED_HF_TOKEN>" in sanitized
    assert "<REDACTED_HF_OAUTH_TOKEN>" in sanitized
    assert "<REDACTED_MODAL_TOKEN_ID>" in sanitized
    assert "<REDACTED_MODAL_TOKEN_SECRET>" in sanitized
    assert "<REDACTED_API_KEY>" in sanitized
    assert "<REDACTED_GOOGLE_API_KEY>" in sanitized
    assert "<REDACTED_GITHUB_TOKEN>" in sanitized
    assert "<REDACTED_SLACK_TOKEN>" in sanitized
    assert "<REDACTED_AWS_ACCESS_KEY>" in sanitized
    assert "<REDACTED_JWT>" in sanitized
    assert "<REDACTED_AUTH_HEADER>" in sanitized
    assert "<REDACTED_BEARER_TOKEN>" in sanitized
    assert "--env HF_TOKEN=<REDACTED_ENV_SECRET>" in sanitized
    assert "<REDACTED_PRIVATE_KEY>" in sanitized
    assert "<REDACTED_EMAIL>" in sanitized
    assert "<USER_HOME>/Desktop\\repo\\run.py" in sanitized
    assert "<USER_HOME>/work/file.jsonl" in sanitized
    assert "<USER_HOME>/project/data.json" in sanitized
    assert "<USER_HOME>/Documents/notes.txt" in sanitized
    assert "<USER_HOME>/.config/tool.json" in sanitized

    # Handles, repo module names, and ordinary hyphenated English words survive intact.
    assert "@B143KC47" in sanitized
    assert "@coordinator" in sanitized
    assert "@verifier" in sanitized
    assert "@eval-bench" in sanitized
    assert "gemma_trace.train.hf_jobs_train_eval" in sanitized
    assert "as-configured" in sanitized
    assert "as-documented" in sanitized

    # Redaction counts recorded and deterministic across repeated passes (idempotent).
    assert counts["hf_token"] >= 1
    assert counts["hf_oauth_token"] == 1
    assert counts["modal_token_id"] == 1
    assert counts["modal_token_secret"] == 1
    assert counts["google_api_key"] == 1
    assert counts["github_pat"] == 1
    assert counts["github_token"] == 2
    assert counts["slack_token"] == 1
    assert counts["private_key_block"] == 1
    assert counts["email_address"] == 2
    assert counts["local_home_path"] == 6

    second_pass, second_counts = st.sanitize_text_with_report(sanitized)
    assert second_pass == sanitized
    assert second_counts == {}

    # Fail-closed post-redaction audit passes on sanitized output.
    assert st.scan_text_for_secrets(sanitized, raise_on_finding=True) == []


def test_scan_text_for_secrets_fails_closed_without_leaking_raw_secret() -> None:
    """`scan_text_for_secrets` raises `SecretLeakError` on any surviving secret without echoing raw tokens."""
    samples = [
        ("hf_token", "leaked hf_SuperSecretToken9876543210 here"),
        ("hf_oauth_token", "leaked hf_oauth_SuperSecretOAuth12345 here"),
        ("modal_token_id", "token ak-ModalKeyId1234567890"),
        ("modal_token_secret", "secret as-ModalSecret1234567890"),
        ("google_api_key", "key AIzaSyLeakedGoogleKey1234567890abcdef"),
        ("github_token", "ghp_LeakedGitHubToken1234567890abcdef"),
        ("bearer_token", "Bearer rawUnredactedBearerToken987654"),
        ("cli_env_secret", "cmd --env HF_TOKEN=raw_secret_value_123"),
        ("private_key_header", "truncated -----BEGIN EC PRIVATE KEY-----\nMHcCAQEE..."),
    ]
    for expected_rule, text in samples:
        with pytest.raises(st.SecretLeakError) as exc_info:
            st.scan_text_for_secrets(text, raise_on_finding=True, source="fixture.jsonl")
        err_msg = str(exc_info.value)
        assert expected_rule in err_msg
        # Raw secret token must NEVER appear in the exception message or findings metadata.
        for raw_token in ("SuperSecret", "ModalKeyId", "ModalSecret", "LeakedGoogle", "LeakedGitHub", "rawUnredacted"):
            assert raw_token not in err_msg
            for finding in exc_info.value.findings:
                assert raw_token not in json.dumps(finding)
                assert len(finding["match_sha256_prefix"]) == 16


def test_sanitize_jsonl_file_handles_json_escapes_and_non_json_fallback(tmp_path: Path) -> None:
    """JSONL sanitizer decodes JSON escapes (Windows backslashes, PEM newlines) and fails closed if scan detects leaks."""
    src = tmp_path / "raw_session.jsonl"
    dst = tmp_path / "clean_session.jsonl"
    rows = [
        json.dumps(
            {
                "role": "assistant",
                "mention": "@coordinator",
                "cmd": "hf jobs run --env HF_TOKEN=hf_SecretInJsonValue123456",
                "path": r"C:\Users\secretuser\Desktop\Competition\file.py",
                "email": "private.owner@example.org",
                "pem": "-----BEGIN PRIVATE KEY-----\nMIIBVQIBADANBgkqhkiG9w0BAQEF\n-----END PRIVATE KEY-----",
            }
        ),
        "",
        "plain fallback line with Bearer fallbackBearerToken123456789 and /home/linuxuser/work",
    ]
    src.write_text("\n".join(rows) + "\n", encoding="utf-8")

    stats = st.sanitize_jsonl_file(src, dst)
    assert stats["line_count"] == 2
    assert stats["json_lines"] == 1
    assert stats["non_json_lines"] == 1
    assert stats["blank_lines_skipped"] == 1
    assert stats["sha256"] == _sha256_bytes(dst.read_bytes())

    out_lines = dst.read_text(encoding="utf-8").splitlines()
    assert len(out_lines) == 2
    parsed = json.loads(out_lines[0])
    assert parsed["mention"] == "@coordinator"
    assert parsed["cmd"] == "hf jobs run --env HF_TOKEN=<REDACTED_ENV_SECRET>"
    assert parsed["path"] == "<USER_HOME>/Desktop\\Competition\\file.py"
    assert parsed["email"] == "<REDACTED_EMAIL>"
    assert parsed["pem"] == "<REDACTED_PRIVATE_KEY>"
    assert "<REDACTED_BEARER_TOKEN>" in out_lines[1]
    assert "<USER_HOME>/work" in out_lines[1]
    assert "secretuser" not in dst.read_text(encoding="utf-8")
    assert "linuxuser" not in dst.read_text(encoding="utf-8")


def test_package_trajectories_tar_gz_manifest_checksums_and_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Packaging creates clean `trajectories.tar.gz`, verifies manifest SHA-256s, strips tar UID/uname, and cleans staging."""
    session_dir = tmp_path / "session_alpha"
    session_dir.mkdir()
    (session_dir / "transcript.jsonl").write_text(
        json.dumps(
            {
                "agent": "@verifier",
                "note": "Checked token ghp_AlphaSecretToken1234567890abcd for user@company.io",
                "home": "/Users/macdev/repo",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    standalone_jsonl = tmp_path / "session_beta.jsonl"
    standalone_jsonl.write_text(
        json.dumps(
            {
                "agent": "@B143KC47",
                "note": "Slack xoxp" + "-111111111111-222222222222-AbCdEfGhIjKlMnOp and AIzaSyTestKey1234567890abcdefghi",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    out_tar = tmp_path / "out" / "trajectories.tar.gz"
    monkeypatch.setattr(st.shutil, "which", lambda _cmd: None)

    created_stage_dirs: list[Path] = []
    real_mkdtemp = st.tempfile.mkdtemp

    def _tracking_mkdtemp(*args: Any, **kwargs: Any) -> str:
        d = real_mkdtemp(*args, **kwargs)
        created_stage_dirs.append(Path(d))
        return d

    monkeypatch.setattr(st.tempfile, "mkdtemp", _tracking_mkdtemp)

    report = _package_private_transcripts(
        inputs=[session_dir, standalone_jsonl],
        output_tar=out_tar,
        run_trufflehog=True,
        dry_run=False,
    )

    assert out_tar.is_file()
    assert report["file_count"] == 2
    assert report["post_redaction_secret_scan"] == "passed"
    assert report["trufflehog_requested"] is True
    assert report["trufflehog_available"] is False
    assert report["trufflehog_status"] == "skipped_not_installed"
    assert report["output_tar_written"] is True
    assert report["output_tar_sha256"] == _sha256_bytes(out_tar.read_bytes())
    assert created_stage_dirs and all(not d.exists() for d in created_stage_dirs)

    # Extract archive cleanly and verify every checksum, zero raw secrets, and stripped tar identity.
    extract_dir = tmp_path / "extracted"
    with tarfile.open(out_tar, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        assert names == sorted(names)
        assert "trajectories/manifest.json" in names
        assert "trajectories/session_alpha.jsonl" in names
        assert "trajectories/session_beta.jsonl" in names
        for member in members:
            assert member.uid == 0
            assert member.gid == 0
            assert member.uname == ""
            assert member.gname == ""
        tf.extractall(extract_dir, filter="data")

    manifest_path = extract_dir / "trajectories" / "manifest.json"
    manifest_raw = manifest_path.read_text(encoding="utf-8")
    assert st.scan_text_for_secrets(manifest_raw, raise_on_finding=True) == []
    assert "macdev" not in manifest_raw
    assert str(tmp_path) not in manifest_raw

    manifest = json.loads(manifest_raw)
    assert manifest["file_count"] == 2
    assert manifest["trufflehog_available"] is False
    for entry in manifest["files"]:
        extracted_file = extract_dir / entry["archive_path"]
        assert extracted_file.is_file()
        raw_bytes = extracted_file.read_bytes()
        assert _sha256_bytes(raw_bytes) == entry["sha256"]
        assert len(raw_bytes) == entry["size_bytes"]
        assert st.scan_text_for_secrets(raw_bytes.decode("utf-8"), raise_on_finding=True) == []


def test_trufflehog_available_pass_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When `trufflehog` is on PATH, rc=0 passes and rc!=0 fails closed without writing output tar."""
    inp = tmp_path / "clean_run.jsonl"
    inp.write_text(json.dumps({"msg": "Hello @coordinator hf_TokenWillBeRedacted12345"}) + "\n", encoding="utf-8")
    out_tar = tmp_path / "trajectories.tar.gz"

    # Case 1: trufflehog installed and fails (rc=183) -> fail closed, no tar written.
    monkeypatch.setattr(st.shutil, "which", lambda cmd: "/usr/bin/trufflehog" if cmd == "trufflehog" else None)
    monkeypatch.setattr(
        st.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, returncode=183, stdout="", stderr="verified secret"),
    )
    with pytest.raises(st.SecretLeakError, match="trufflehog filesystem scan failed closed"):
        _package_private_transcripts([inp], out_tar, run_trufflehog=True)
    assert not out_tar.exists()

    # Case 2: trufflehog installed and passes (rc=0) -> passes and writes tar.
    monkeypatch.setattr(
        st.subprocess,
        "run",
        lambda cmd, **kwargs: subprocess.CompletedProcess(cmd, returncode=0, stdout="", stderr=""),
    )
    ok_report = _package_private_transcripts([inp], out_tar, run_trufflehog=True)
    assert ok_report["trufflehog_available"] is True
    assert ok_report["trufflehog_bin"] == "native:trufflehog"
    assert ok_report["trufflehog_status"] == "passed"
    assert ok_report["trufflehog_returncode"] == 0
    assert out_tar.is_file()


def test_cli_dry_run_help_pure_stdlib_and_duplicate_label_dedup(tmp_path: Path) -> None:
    """CLI `--help` & `--dry-run` work end-to-end, module is 100% pure stdlib, and duplicate session names dedup cleanly."""
    # Verify sanitize_trajectories.py uses ONLY Python stdlib imports.
    src_path = Path(st.__file__)
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in sys.stdlib_module_names, f"Non-stdlib import: {top}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top in sys.stdlib_module_names, f"Non-stdlib from-import: {top}"

    # Verify CLI --help succeeds cleanly.
    help_proc = subprocess.run(
        [sys.executable, "-m", "gemma_trace.scripts.sanitize_trajectories", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--inputs" in help_proc.stdout
    assert "--output-tar" in help_proc.stdout
    assert "--run-trufflehog" in help_proc.stdout
    assert "--dry-run" in help_proc.stdout

    # Verify duplicate filenames across different dirs deduplicate cleanly without overwriting.
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()
    file_a = dir_a / "session.jsonl"
    file_b = dir_b / "session.jsonl"
    file_a.write_text(json.dumps({"msg": "Hello @coordinator hf_TokenWillBeRedacted12345"}) + "\n", encoding="utf-8")
    file_b.write_text(json.dumps({"msg": "Second session /home/devuser/work"}) + "\n", encoding="utf-8")

    dry_tar = tmp_path / "dry_only.tar.gz"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gemma_trace.scripts.sanitize_trajectories",
            "--inputs",
            str(file_a),
            str(file_b),
            "--output-tar",
            str(dry_tar),
            "--dry-run",
            "--private-redacted",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert not dry_tar.exists()
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["output_tar_written"] is False
    assert payload["file_count"] == 2
    assert [f["session_label"] for f in payload["files"]] == ["session", "session__2"]
    assert payload["redactions_by_rule"]["hf_token"] == 1
    assert payload["redactions_by_rule"]["local_home_path"] == 1


def test_extended_credential_patterns_json_kv_url_userinfo_and_extra_literal(tmp_path: Path) -> None:
    """Redacts Kaggle, Google OAuth ya29/1//, JSON KV, URL userinfo, new CLI flags, & bare literal usernames."""
    raw = "\n".join(
        [
            "Kaggle env: export KAGGLE_KEY=a1b2c3d4e5f60718293a4b5c6d7e8f90",
            "Kaggle tok: KGAT_0123456789abcdefABCDEF012345",
            "Google access: ya29.a0AfB_byC1234567890abcdefghijklmnop",
            "Google refresh: 1//04xYzAbCdEfGhIjKlMnOpQrStUvWxYz0123",
            'Embedded JSON: {"access_token": "rawAccTok9999", "kaggle_key": "rawKagKey9999", "token": "longBareSecretTok99"}',
            'Tokenizer benign: {"token": "(A)"}',
            "URL cred: https://deploy_user:s3cr3tPass!@proxy.internal.example/api/v1",
            "CLI flags: tool --hf-jobs-token hfJobsVal999 --token bareCliTok999 --password myCliPass999 --dry-run",
            "Bare OS username outside path: owned by SecretHostUser99 in prompt note.",
        ]
    )
    sanitized, counts = st.sanitize_text_with_report(raw, extra_literals=("SecretHostUser99",))
    for leaked in (
        "a1b2c3d4e5f60718293a4b5c6d7e8f90",
        "KGAT_0123456789abcdefABCDEF012345",
        "ya29.a0AfB_byC1234567890abcdefghijklmnop",
        "1//04xYzAbCdEfGhIjKlMnOpQrStUvWxYz0123",
        "rawAccTok9999",
        "rawKagKey9999",
        "longBareSecretTok99",
        "deploy_user:s3cr3tPass!",
        "hfJobsVal999",
        "bareCliTok999",
        "myCliPass999",
        "SecretHostUser99",
    ):
        assert leaked not in sanitized, f"Leaked: {leaked}"

    assert "https://<REDACTED_URL_CREDENTIALS>@proxy.internal.example/api/v1" in sanitized
    assert '"token": "(A)"' in sanitized
    assert "<REDACTED_KAGGLE_TOKEN>" in sanitized
    assert "<REDACTED_GOOGLE_OAUTH_TOKEN>" in sanitized
    assert "<REDACTED_GOOGLE_REFRESH_TOKEN>" in sanitized
    assert "<REDACTED_LITERAL>" in sanitized
    assert "--dry-run" in sanitized
    assert counts["extra_literal"] == 1
    assert counts["url_userinfo_secret"] == 1

    # Idempotent second pass & clean post-scan.
    again, counts2 = st.sanitize_text_with_report(sanitized, extra_literals=("SecretHostUser99",))
    assert again == sanitized
    assert counts2 == {}
    assert st.scan_text_for_secrets(sanitized, raise_on_finding=True, extra_literals=("SecretHostUser99",)) == []

    # Parsed JSON dict keys inside .jsonl are redacted even when key/value are separated by json.loads!
    src = tmp_path / "kv.jsonl"
    dst = tmp_path / "kv_clean.jsonl"
    src.write_text(
        json.dumps(
            {
                "access_token": "dictSecretAccess99",
                "refresh_token": "dictSecretRefresh99",
                "password": "dictPassword99",
                "token": "dictLongBareToken9999",
                "short_tok": {"token": "(B)"},
                "note": "by secrethostuser99",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    st.sanitize_jsonl_file(src, dst, extra_literals=("SecretHostUser99",))
    out_obj = json.loads(dst.read_text(encoding="utf-8").strip())
    assert out_obj["access_token"] == "<REDACTED_JSON_SECRET>"
    assert out_obj["refresh_token"] == "<REDACTED_JSON_SECRET>"
    assert out_obj["password"] == "<REDACTED_JSON_SECRET>"
    assert out_obj["token"] == "<REDACTED_JSON_SECRET>"
    assert out_obj["short_tok"]["token"] == "(B)"
    assert out_obj["note"] == "by <REDACTED_LITERAL>"


def test_byte_deterministic_tar_gz_and_mtime_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two archives produced at different file mtimes are bit-for-bit identical with zero tar & gzip mtimes."""
    import os  # noqa: PLC0415

    monkeypatch.setattr(st.shutil, "which", lambda _cmd: None)
    inp = tmp_path / "s1.jsonl"
    inp.write_text(json.dumps({"msg": "deterministic payload @B143KC47"}) + "\n", encoding="utf-8")
    os.utime(inp, (1_700_000_000, 1_700_000_000))
    tar1 = tmp_path / "t1.tar.gz"
    r1 = _package_private_transcripts([inp], tar1)

    os.utime(inp, (1_800_000_000, 1_800_000_000))
    tar2 = tmp_path / "t2.tar.gz"
    r2 = _package_private_transcripts([inp], tar2)

    assert r1["output_tar_sha256"] == r2["output_tar_sha256"]
    b1 = tar1.read_bytes()
    assert b1 == tar2.read_bytes()
    assert b1[4:8] == b"\x00\x00\x00\x00"  # gzip header MTIME == 0
    with tarfile.open(tar1, "r:gz") as tf:
        for m in tf.getmembers():
            assert m.mtime == 0
            assert m.uid == 0 and m.gid == 0 and m.uname == "" and m.gname == ""


def test_trufflehog_wsl_fallback_require_flag_and_json_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolves WSL `Ubuntu-Colab` trufflehog, honors `--require-trufflehog`, and strips `Raw` from JSON findings."""
    inp = tmp_path / "sess.jsonl"
    inp.write_text(json.dumps({"msg": "clean log"}) + "\n", encoding="utf-8")
    out_tar = tmp_path / "traj.tar.gz"

    # --require-trufflehog fails closed when neither native nor WSL exists.
    monkeypatch.setattr(st.shutil, "which", lambda _cmd: None)
    with pytest.raises(st.SecretLeakError, match="--require-trufflehog"):
        _package_private_transcripts([inp], out_tar, require_trufflehog=True)
    assert not out_tar.exists()

    # WSL fallback finds Ubuntu-Colab:/usr/local/bin/trufflehog; --json failure never leaks Raw secret!
    monkeypatch.setattr(st.shutil, "which", lambda cmd: "C:/Windows/System32/wsl.exe" if cmd == "wsl" else None)
    fake_th_json = json.dumps(
        {
            "DetectorName": "HuggingFace",
            "Raw": "hf_SUPER_SECRET_RAW_MUST_NOT_APPEAR_99999",
            "SourceMetadata": {"Data": {"Filesystem": {"file": "/mnt/c/tmp/sess.jsonl", "line": 7}}},
        }
    )

    def _fake_wsl_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "/bin/sh" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="/usr/local/bin/trufflehog\n", stderr="")
        assert "--json" in cmd
        return subprocess.CompletedProcess(cmd, 183, stdout=fake_th_json + "\n", stderr="")

    monkeypatch.setattr(st.subprocess, "run", _fake_wsl_run)
    with pytest.raises(st.SecretLeakError) as exc_info:
        _package_private_transcripts([inp], out_tar, require_trufflehog=True)
    assert "SUPER_SECRET_RAW" not in str(exc_info.value)
    assert "SUPER_SECRET_RAW" not in json.dumps(exc_info.value.findings)
    assert exc_info.value.findings == [{"DetectorName": "HuggingFace", "file": "sess.jsonl", "line": 7}]
    assert not out_tar.exists()

    # Streaming post-scan failure leaves NO partial output file at dst.
    bad_src = tmp_path / "bad_postscan.jsonl"
    bad_dst = tmp_path / "bad_out.jsonl"
    bad_src.write_text('{"msg": "clean line"}\n', encoding="utf-8")

    def _fail_postscan(*_args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        raise st.SecretLeakError("simulated surviving secret finding")

    monkeypatch.setattr(st, "scan_text_for_secrets", _fail_postscan)
    with pytest.raises(st.SecretLeakError, match="simulated surviving secret finding"):
        st.sanitize_jsonl_file(bad_src, bad_dst)
    assert not bad_dst.exists()


def test_manifest_never_leaks_host_trufflehog_path_or_probes_when_unrequested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When unrequested, `resolve_trufflehog` is never called; when run, only redacted ID + semver go in manifest."""
    inp = tmp_path / "clean.jsonl"
    inp.write_text(json.dumps({"msg": "ok @coordinator"}) + "\n", encoding="utf-8")
    out_tar = tmp_path / "t_unreq.tar.gz"

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("resolve_trufflehog() must NOT be called when run_trufflehog=False!")

    monkeypatch.setattr(st, "resolve_trufflehog", _boom)
    rep_unreq = _package_private_transcripts([inp], out_tar, run_trufflehog=False, trufflehog_bin="C:/nonexistent/th.exe")
    assert rep_unreq["trufflehog_requested"] is False
    assert rep_unreq["trufflehog_available"] is None
    assert rep_unreq["trufflehog_bin"] is None
    assert rep_unreq["trufflehog_version"] is None
    assert rep_unreq["trufflehog_status"] == "not_requested"

    # Now restore resolve_trufflehog and simulate a user-scoped Windows install containing a secret OS username.
    monkeypatch.undo()
    monkeypatch.setattr(
        st.shutil,
        "which",
        lambda cmd: r"C:\Users\SecretWinOwner\scoop\shims\trufflehog.exe" if cmd == "trufflehog" else None,
    )

    def _fake_ok_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs.get("encoding") == "utf-8"
        assert kwargs.get("errors") == "replace"
        assert kwargs.get("timeout") is not None
        if "--version" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="trufflehog 3.100.1\n", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(st.subprocess, "run", _fake_ok_run)
    out_tar2 = tmp_path / "t_req.tar.gz"
    rep_req = _package_private_transcripts([inp], out_tar2, run_trufflehog=True)
    assert rep_req["trufflehog_bin"] == "native:trufflehog"
    assert rep_req["trufflehog_version"] == "3.100.1"
    with tarfile.open(out_tar2, "r:gz") as tf:
        mf_raw = tf.extractfile("trajectories/manifest.json").read().decode("utf-8")  # type: ignore[union-attr]
    assert "SecretWinOwner" not in mf_raw
    assert "scoop" not in mf_raw
    assert st._HOME_PATH_RE.search(mf_raw) is None
    assert st._EMAIL_RE.search(mf_raw) is None

    # Manifest PII assertion fails closed if a host path or email ever sneaks into manifest fields.
    monkeypatch.setattr(
        st,
        "_run_optional_trufflehog",
        lambda *_a, **_kw: {
            "trufflehog_requested": True,
            "trufflehog_available": True,
            "trufflehog_bin": "/home/leaked_user/bin/trufflehog",
            "trufflehog_version": None,
            "trufflehog_status": "passed",
            "trufflehog_returncode": 0,
        },
    )
    out_tar_bad = tmp_path / "t_bad.tar.gz"
    with pytest.raises(st.SecretLeakError, match="local_home_path"):
        _package_private_transcripts([inp], out_tar_bad, run_trufflehog=True)
    assert not out_tar_bad.exists()


def test_suffix_camel_kaggle_escaped_quotes_headers_spaces_and_l2_roundtrip(tmp_path: Path) -> None:
    """Covers suffix/camelCase/kaggle.json/header/escaped & single-quote JSON KV, spaced quoted CLI/env, & L2."""
    raw = "\n".join(
        [
            '{"AWS_SECRET_ACCESS_KEY": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "WANDB_API_KEY": "0123456789abcdef0123456789abcdef01234567"}',
            '{"accessToken": "camelAccTok9999", "clientSecret": "camelSec9999", "privateKey": "camelPriv9999"}',
            '{"x-api-key": "hdrJsonKey9999", "X-Goog-Api-Key": "googJsonKey9999", "cookie": "sid=rawCookie9999"}',
            '{"username": "kaggler", "key": "a1b2c3d4e5f60718293a4b5c6d7e8f90"}',
            '{"username": "kaggler", "key": "nonHexKaggleTok123456"}',
            '{"max_tokens": "4096", "eos_token": "<end_of_turn>", "image_token": "<|image|>", "key": "dct_phash"}',
            r"Double-encoded: {\"access_token\": \"dblEncSecret9999\", \"password\": \"dblEncPass9999\"}",
            "Python repr: {'password': 'pyReprSecret99', 'client_secret': 'pyReprClient99'}",
            "Headers:\nX-Api-Key: rawHdrApiKey9999\nX-Goog-Api-Key: rawGoogHdr9999\nX-Colab-Runtime-Proxy-Token: colabProxy9999\nSet-Cookie: session_id=cookieSecret9999; HttpOnly",
            "Spaced env: export MY_PASSWORD=\"correct horse battery\" and export PASSWORD='s p a c e d'",
            'Spaced CLI: cli --password "my secret pass" --env DB_PASSWORD="two words" --dry-run',
            'Dollar/pct secrets: {"password": "$up3rS3cret"} and export MY_SECRET="%40adminSecret"',
            'Real env placeholders: export HF_TOKEN="$HF_TOKEN" and export API_KEY="${API_KEY}" and export KAGGLE_KEY=%KAGGLE_KEY%',
        ]
    )
    sanitized, _counts = st.sanitize_text_with_report(raw)
    for secret in (
        "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        "0123456789abcdef0123456789abcdef01234567",
        "camelAccTok9999",
        "camelSec9999",
        "camelPriv9999",
        "hdrJsonKey9999",
        "googJsonKey9999",
        "rawCookie9999",
        "a1b2c3d4e5f60718293a4b5c6d7e8f90",
        "nonHexKaggleTok123456",
        "dblEncSecret9999",
        "dblEncPass9999",
        "pyReprSecret99",
        "pyReprClient99",
        "rawHdrApiKey9999",
        "rawGoogHdr9999",
        "colabProxy9999",
        "cookieSecret9999",
        "correct horse battery",
        "s p a c e d",
        "my secret pass",
        "two words",
        "$up3rS3cret",
        "%40adminSecret",
    ):
        assert secret not in sanitized, f"Secret survived redaction: {secret}"

    # Benign keys & strict uppercase env-var placeholders survive untouched!
    assert '"max_tokens": "4096"' in sanitized
    assert '"eos_token": "<end_of_turn>"' in sanitized
    assert '"image_token": "<|image|>"' in sanitized
    assert '"key": "dct_phash"' in sanitized
    assert 'export HF_TOKEN="$HF_TOKEN"' in sanitized
    assert 'export API_KEY="${API_KEY}"' in sanitized
    assert "export KAGGLE_KEY=%KAGGLE_KEY%" in sanitized
    assert "--dry-run" in sanitized
    assert st.scan_text_for_secrets(sanitized, raise_on_finding=True) == []

    # Post-dump scan catches escaped JSON-KV & single-quoted secrets directly!
    with pytest.raises(st.SecretLeakError, match="json_kv_secret"):
        st.scan_text_for_secrets(r'{"tool": "{\"access_token\": \"escapedLeak9999\"}"}')
    with pytest.raises(st.SecretLeakError, match="json_kv_secret"):
        st.scan_text_for_secrets("{'password': 'singleQuoteLeak99'}")
    with pytest.raises(st.SecretLeakError, match="json_kv_secret"):
        st.scan_text_for_secrets('{"password": "$up3rS3cret"}')

    # JSONL round-trip: parsed dicts + Opus L2 (`export HF_TOKEN="x"` inside JSON string) MUST NOT false-trigger!
    src = tmp_path / "l2_and_dict.jsonl"
    dst = tmp_path / "l2_and_dict_clean.jsonl"
    src.write_text(
        json.dumps(
            {
                "cmd": 'export HF_TOKEN="x" && export MY_PASSWORD="a b c"',
                "env": {
                    "AWS_SECRET_ACCESS_KEY": "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                    "WANDB_API_KEY": "0123456789abcdef0123456789abcdef01234567",
                    "accessToken": "dictCamelTok9999",
                    "max_tokens": "2048",
                    "eos_token": "<eos>",
                },
                "kaggle": {"username": "alice", "key": "a1b2c3d4e5f60718293a4b5c6d7e8f90"},
                "kaggle_nonhex": {"username": "alice", "key": "nonHexDictTok12345"},
                "benign": {"key": "dct_phash"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    st.sanitize_jsonl_file(src, dst, verify_post_scan=True)
    cleaned = json.loads(dst.read_text(encoding="utf-8").strip())
    assert cleaned["cmd"] == 'export HF_TOKEN="<REDACTED_ENV_SECRET>" && export MY_PASSWORD="<REDACTED_ENV_SECRET>"'
    assert cleaned["env"]["AWS_SECRET_ACCESS_KEY"] == "<REDACTED_JSON_SECRET>"
    assert cleaned["env"]["WANDB_API_KEY"] == "<REDACTED_JSON_SECRET>"
    assert cleaned["env"]["accessToken"] == "<REDACTED_JSON_SECRET>"
    assert cleaned["env"]["max_tokens"] == "2048"
    assert cleaned["env"]["eos_token"] == "<eos>"
    assert cleaned["kaggle"]["key"] == "<REDACTED_JSON_SECRET>"
    assert cleaned["kaggle_nonhex"]["key"] == "<REDACTED_JSON_SECRET>"
    assert cleaned["benign"]["key"] == "dct_phash"


def test_extra_literal_protects_markers_and_keeps_dollar_literals_and_wide_urls() -> None:
    """`--extra-literal-redact` keeps `$ecret`/`user`/`lit` without corrupting markers; wide URL schemes covered."""
    text = (
        "Path /home/alice/user_lit_dir has $ecret and red marker note.\n"
        "URLs:\n"
        "  https://:emptyUserPat99@10.0.0.5/repo.git\n"
        "  https://singleTokenPat99@internal-host/api\n"
        "  https://%40admin:s3cr3t@proxy.example.com/v1\n"
        "  git+https://oauth2:gitTok99@gitlab.example.com/org/repo.git\n"
        "  postgres://dbuser:dbPass99@db.internal:5432/prod\n"
        "  redis://:redisPass99@127.0.0.1:6379/0\n"
        "  mongodb+srv://app:mongoPass99@cluster0.example.net/db\n"
        "  ssh://git@github.com/org/repo.git\n"
    )
    lits = ("$ecret", "user", "lit", "red", "none", "")
    sanitized, _ = st.sanitize_text_with_report(text, extra_literals=lits)
    assert "<USER_HOME>/" in sanitized
    assert "<<REDACTED_LITERAL>" not in sanitized
    assert "$ecret" not in sanitized
    for secret in (
        "emptyUserPat99",
        "singleTokenPat99",
        "%40admin:s3cr3t",
        "gitTok99",
        "dbPass99",
        "redisPass99",
        "mongoPass99",
    ):
        assert secret not in sanitized, f"URL secret survived: {secret}"
    # Benign SSH login preserved; idempotent second pass & clean post-scan!
    assert "ssh://git@github.com/org/repo.git" in sanitized
    again, counts2 = st.sanitize_text_with_report(sanitized, extra_literals=lits)
    assert again == sanitized
    assert counts2 == {}
    assert st.scan_text_for_secrets(sanitized, raise_on_finding=True, extra_literals=lits) == []


def test_trufflehog_tool_error_rc0_findings_timeout_and_win_to_wsl_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Distinguishes rc=183 vs tool error (sanitized stderr tail), rc=0 JSON findings, timeout, & `\\\\?\\`/UNC."""
    inp = tmp_path / "sess.jsonl"
    inp.write_text(json.dumps({"msg": "ok"}) + "\n", encoding="utf-8")
    out_tar = tmp_path / "out.tar.gz"
    monkeypatch.setattr(st.shutil, "which", lambda cmd: "/usr/bin/trufflehog" if cmd == "trufflehog" else None)

    # 1. Tool error (rc=2) reports sanitized stderr tail (never leaks raw token or home path!).
    monkeypatch.setattr(
        st.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, 2, stdout="", stderr="fatal: cannot open /home/secretdev/bad hf_RawStderrToken12345678"
        ),
    )
    with pytest.raises(st.SecretLeakError, match="tool error") as exc_err:
        _package_private_transcripts([inp], out_tar, run_trufflehog=True)
    assert "secretdev" not in str(exc_err.value)
    assert "RawStderrToken" not in str(exc_err.value)
    assert "<USER_HOME>" in str(exc_err.value)
    assert not out_tar.exists()

    # 2. JSON findings emitted even when rc == 0 -> STILL fails closed!
    rc0_finding = json.dumps(
        {
            "DetectorName": "AWS",
            "Raw": "AKIAIOSFODNN7EXAMPLE",
            "SourceMetadata": {"Data": {"Filesystem": {"file": "/tmp/sess.jsonl", "line": 1}}},
        }
    )
    monkeypatch.setattr(
        st.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout=rc0_finding + "\n", stderr=""),
    )
    with pytest.raises(st.SecretLeakError, match="findings=1") as exc_rc0:
        _package_private_transcripts([inp], out_tar, run_trufflehog=True)
    assert "AKIAIOSFODNN7EXAMPLE" not in str(exc_rc0.value)
    assert exc_rc0.value.findings == [{"DetectorName": "AWS", "file": "sess.jsonl", "line": 1}]
    assert not out_tar.exists()

    # 3. Subprocess timeout -> fail closed as SecretLeakError.
    def _timeout_run(cmd: list[str], **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=300)

    monkeypatch.setattr(st.subprocess, "run", _timeout_run)
    with pytest.raises(st.SecretLeakError, match="timed out"):
        _package_private_transcripts([inp], out_tar, run_trufflehog=True)
    assert not out_tar.exists()

    # 4. `_win_to_wsl_path` normalizes `\\?\C:\...`, rejects UNC without wslpath, and uses `wslpath -a` when given.
    assert st._win_to_wsl_path(r"\\?\C:\Users\alice\work\file.jsonl") == "/mnt/c/Users/alice/work/file.jsonl"
    with pytest.raises(ValueError, match="UNC"):
        st._win_to_wsl_path(r"\\wsl.localhost\Ubuntu\home\alice\file.jsonl")
    monkeypatch.setattr(
        st.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout="/home/alice/file.jsonl\n", stderr=""),
    )
    assert st._win_to_wsl_path(r"\\wsl.localhost\Ubuntu\home\alice\file.jsonl", distro="Ubuntu") == (
        "/home/alice/file.jsonl"
    )


def test_hardened_jwt_url_query_encoded_email_and_home_path_redaction() -> None:
    """Covers #578 gaps: non-eyJ JWT/JWE, trailing '-', HF_OIDC_RESOURCE, URL query, %40, %3A, 4-backslash, PII audit."""
    jwt_non_eyj = "eyJhbGciOiJSUzI1NiJ9.eyAiYSI6MX0.sigPartEnd-"
    jwe_5part = "eyJhbGciOiJkaXIifQ.encKey123.ivPart123.cipherText999.authTag999-"
    raw = "\n".join(
        [
            "OAuth trailing dash: hf_oauth_AbCdEfGh123456-",
            f"JWT non-eyJ payload: {jwt_non_eyj}",
            f"JWE 5-part: {jwe_5part}",
            "OIDC env: --env HF_OIDC_RESOURCE=oidcSecretVal123456789",
            "Query URL: https://api.example.invalid/dl?access_token=tokQuerySecret98765&foo=1&token=anotherSecret87654",
            "Encoded email: https://acct.example.invalid/u?e=ops.user%40gmail.com",
            "Encoded URI home: file:///c%3A/Users/alice_enc/work/report.md",
            r"Double-escaped JSON home: C:\\\\Users\\\\bob_json\\\\repo\\\\x.py",
        ]
    )

    sanitized, counts = st.sanitize_text_with_report(raw)

    for leaked in (
        "hf_oauth_AbCdEfGh123456-",
        "sigPartEnd-",
        "authTag999-",
        "oidcSecretVal123456789",
        "tokQuerySecret98765",
        "anotherSecret87654",
        "ops.user%40gmail.com",
        "alice_enc",
        "bob_json",
    ):
        assert leaked not in sanitized, f"Leaked: {leaked}"

    assert "<REDACTED_HF_OAUTH_TOKEN>-" not in sanitized
    assert "<REDACTED_JWT>-" not in sanitized
    assert "--env HF_OIDC_RESOURCE=<REDACTED_ENV_SECRET>" in sanitized
    assert "?access_token=<REDACTED_URL_SECRET>&foo=1&token=<REDACTED_URL_SECRET>" in sanitized
    assert "e=<REDACTED_EMAIL>" in sanitized
    assert "file:///<USER_HOME>/work/report.md" in sanitized
    assert r"<USER_HOME>/repo\\\\x.py" in sanitized
    assert counts["jwt_token"] == 2
    assert counts["url_query_secret"] == 2
    assert st.scan_text_for_secrets(sanitized, raise_on_finding=True) == []

    # Fail-closed per-line PII audit catches surviving emails, home paths, and URL query tokens.
    with pytest.raises(st.SecretLeakError, match="email_address"):
        st.scan_text_for_secrets("contact ops.user%40gmail.com now")
    with pytest.raises(st.SecretLeakError, match="local_home_path"):
        st.scan_text_for_secrets("file:///c%3A/Users/alice_enc/file.txt")
    with pytest.raises(st.SecretLeakError, match="url_query_secret"):
        st.scan_text_for_secrets("https://example.invalid/x?token=rawQueryToken123456")
    with pytest.raises(st.SecretLeakError, match="jwt_token"):
        st.scan_text_for_secrets(f"leak {jwt_non_eyj}")


def test_live_dryrun_regression_guards_json_escapes_pem_header_short_ya29_and_th_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Covers #593 live-transcript findings: decoded JSON post-scan, truncated PEM header, 18-char ya29, & th flags."""
    inp = tmp_path / "live_like.jsonl"
    rows = [
        {"code": "def f():\n@app.function()\n@pytest.mark.slow\npass"},
        {"check": 'if s.startswith("--token="):\n    HF_TOKEN=$env:HF_TOKEN\n    pass'},
        {"truncated_pem": "fixture quotes -----BEGIN RSA PRIVATE KEY----- without footer"},
        {"short_ya29": "oauth ya29.ShortTok1234567890"},
    ]
    inp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_jsonl = tmp_path / "sanitized.jsonl"
    stats = st.sanitize_jsonl_file(inp, out_jsonl, verify_post_scan=True)
    text = out_jsonl.read_text(encoding="utf-8")
    assert "BEGIN RSA PRIVATE KEY" not in text
    assert "ShortTok1234567890" not in text
    assert "<REDACTED_PRIVATE_KEY>" in text
    assert "<REDACTED_GOOGLE_OAUTH_TOKEN>" in text
    assert "@app.function()" in text
    assert stats["redactions_by_rule"]["private_key_header"] == 1
    assert stats["redactions_by_rule"]["google_oauth_access_token"] == 1

    # Verify --trufflehog-exclude-detectors & --trufflehog-only-verified wire cleanly into subprocess args.
    captured_cmds: list[list[str]] = []
    monkeypatch.setattr(st.shutil, "which", lambda cmd: "/usr/bin/trufflehog" if cmd == "trufflehog" else None)

    def _fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(list(cmd))
        return subprocess.CompletedProcess(cmd, 0, stdout="trufflehog 3.100.1\n" if "--version" in cmd else "", stderr="")

    monkeypatch.setattr(st.subprocess, "run", _fake_run)
    out_tar = tmp_path / "traj.tar.gz"
    rep = _package_private_transcripts(
        [inp],
        out_tar,
        run_trufflehog=True,
        trufflehog_exclude_detectors=("Circle,Wit", "Shortcut"),
        trufflehog_only_verified=True,
    )
    assert rep["trufflehog_status"] == "passed"
    assert rep["trufflehog_exclude_detectors"] == ["Circle", "Wit", "Shortcut"]
    assert rep["trufflehog_only_verified"] is True
    fs_cmd = next(c for c in captured_cmds if "filesystem" in c)
    assert "--exclude-detectors=Circle,Wit,Shortcut" in fs_cmd
    assert "--only-verified" in fs_cmd
    assert "--no-verification" not in fs_cmd
