"""CPU unit tests for the HF Jobs (`rtx-pro-6000` / `h200` / `a100-large`) Halo 1.3.0 Training & Eval runner."""

from __future__ import annotations

import ast
import io
import json
import os
import subprocess
import sys
import tarfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import yaml
from PIL import Image

from gemma_trace.train import hf_jobs_train_eval as hfje

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_dummy_gate_dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    base_dir = tmp_path / "base_reports"
    arm_s_dir = tmp_path / "arm_s_reports"
    arm_h_dir = tmp_path / "arm_h_reports"
    for d in (base_dir, arm_s_dir, arm_h_dir):
        d.mkdir(parents=True, exist_ok=True)
    (base_dir / "09_eval_base_general_check.json").write_text("{}\n", encoding="utf-8")
    for prof in ("P0", "P1", "P1_think"):
        (base_dir / f"09_eval_base_{prof}_synth_val.json").write_text("{}\n", encoding="utf-8")
        (base_dir / f"09_eval_base_{prof}_real_val.json").write_text("{}\n", encoding="utf-8")
    for arm, d in (("S", arm_s_dir), ("H", arm_h_dir)):
        (d / f"best_arm_{arm}_synth_val.json").write_text("{}\n", encoding="utf-8")
        (d / f"best_arm_{arm}_real_val.json").write_text("{}\n", encoding="utf-8")
        (d / f"best_arm_{arm}_general_check.json").write_text("{}\n", encoding="utf-8")
    return base_dir, arm_s_dir, arm_h_dir


def _real_5axis_general_report(acc_by_axis: dict[str, float]) -> dict[str, Any]:
    axes = {k: {"accuracy_pct": float(v)} for k, v in acc_by_axis.items()}
    return {
        "schema_version": "v5-general-check-5axis",
        "mean_accuracy_pct": round(sum(acc_by_axis.values()) / len(acc_by_axis), 3),
        "axes": axes,
    }


def _make_private_bucket_api(*, public_buckets: set[str] | None = None) -> Any:
    public = set(public_buckets or ())
    created: list[tuple[str, bool]] = []

    class _FakeBucketApi:
        def __init__(self, token: str | None = None) -> None:
            self.token = token
            self.created = created

        def create_bucket(self, bucket_id: str, *, private: bool = False, exist_ok: bool = True) -> None:
            created.append((bucket_id, bool(private)))

        def bucket_info(self, bucket_id: str) -> Any:
            return SimpleNamespace(private=(bucket_id not in public))

    return _FakeBucketApi, created


def test_dry_run_smoke_probe_pilot_arm_and_pilot_gate_zero_subprocess_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_dir, arm_s_dir, arm_h_dir = _make_dummy_gate_dirs(tmp_path)

    with mock.patch("subprocess.run", side_effect=AssertionError("subprocess.run must NOT be called in --dry-run")):
        # 1. smoke-probe on default rtx-pro-6000 (Blackwell 96 GB)
        rc_probe = hfje.main(["--mode", "smoke-probe", "--run-id", "probe_01", "--dry-run"])
        assert rc_probe == 0
        probe_out = json.loads(capsys.readouterr().out)
        assert probe_out["mode"] == "smoke-probe"
        assert probe_out["dry_run"] is True
        assert probe_out["flavor"] == "rtx-pro-6000"
        assert probe_out["image"] == hfje.DEFAULT_HALO_BLACKWELL_IMAGE
        assert probe_out["artifact_repo_private"] is True
        assert probe_out["inherited_hf_token_stripped"] is True
        assert probe_out["auth_mode"] == "stored_hf_oauth"
        assert probe_out["command_chars"] < 4000
        assert "--timeout" in probe_out["command_preview"]
        t_idx = probe_out["command_preview"].index("--timeout")
        assert probe_out["command_preview"][t_idx + 1] == "8h"
        assert probe_out["remote_spec"]["min_disk_gb"] == 220.0
        assert any("gemma_trace.train.hf_jobs_train_eval" in tok for tok in probe_out["command_preview"])
        assert "<REDACTED_SECRET>" not in " ".join(probe_out["command_preview"])

        # 2. pilot-arm S on h200 (141 GB, Hopper 1.3.0, eff batch 2*8=16)
        rc_s = hfje.main(
            [
                "--mode",
                "pilot-arm",
                "--flavor",
                "h200",
                "--arm",
                "S",
                "--run-id",
                "arm_s_h200_01",
                "--bucket",
                "halo-runs",
                "--spatial-train",
                "/outputs/data/spatial_train.jsonl",
                "--synth-val",
                "/outputs/data/synth_val.jsonl",
                "--real-val",
                "/outputs/data/tless_real_val.jsonl",
                "--artifact-repo-id",
                "BlackCat1337/gemma-trace-v5-private",
                "--dry-run",
            ]
        )
        assert rc_s == 0
        s_out = json.loads(capsys.readouterr().out)
        assert s_out["flavor"] == "h200"
        assert s_out["image"] == hfje.DEFAULT_HALO_HOPPER_IMAGE
        assert s_out["remote_spec"]["per_device_train_batch_size"] == 2
        assert s_out["remote_spec"]["gradient_accumulation_steps"] == 8
        assert s_out["remote_spec"]["base_profiles"] == ["P0", "P1", "P1_think"]
        assert s_out["remote_spec"]["lambdas"] == [0.7, 0.85, 1.0]
        assert "hf://buckets/BlackCat1337/halo-runs:/outputs" in s_out["command_preview"]
        assert "./gemma_trace:/trace_mount:ro" in s_out["command_preview"]

        # 3. pilot-arm H on a100-large defaults to blackwell-1.3.0 (matching Halo docs)
        rc_h = hfje.main(
            [
                "--mode",
                "pilot-arm",
                "--flavor",
                "a100-large",
                "--arm",
                "H",
                "--run-id",
                "arm_h_a100_01",
                "--spatial-train-gdrive-id",
                "sp_id",
                "--real-anchor-gdrive-id",
                "hb_lm_id",
                "--real-val-gdrive-id",
                "tless_id",
                "--arm-s-results",
                "hf://datasets/BlackCat1337/gemma-trace-v5-private/runs/arm_s/",
                "--dry-run",
            ]
        )
        assert rc_h == 0
        h_out = json.loads(capsys.readouterr().out)
        assert h_out["flavor"] == "a100-large"
        assert h_out["image"] == hfje.DEFAULT_HALO_BLACKWELL_IMAGE
        assert h_out["remote_spec"]["per_device_train_batch_size"] == 1
        assert h_out["remote_spec"]["gradient_accumulation_steps"] == 16

        # 4. Offline --mode pilot-gate --dry-run
        rc_gate = hfje.main(
            [
                "--mode",
                "pilot-gate",
                "--run-id",
                "gate_01",
                "--base-results-dir",
                str(base_dir),
                "--arm-s-results-dir",
                str(arm_s_dir),
                "--arm-h-results-dir",
                str(arm_h_dir),
                "--output-dir",
                str(tmp_path / "gate_out"),
                "--dry-run",
            ]
        )
        assert rc_gate == 0
        gate_out = json.loads(capsys.readouterr().out)
        assert gate_out["mode"] == "pilot-gate"
        assert gate_out["paired_arm_h"] is True
        assert gate_out["base_profiles"] == ["P0", "P1", "P1_think"]

    # Fail-closed validation checks
    with pytest.raises(ValueError, match="requires --spatial-train"):
        hfje.main(["--mode", "pilot-arm", "--arm", "S", "--dry-run"])

    with pytest.raises(ValueError, match="requires --real-val"):
        hfje.main(["--mode", "pilot-arm", "--arm", "S", "--spatial-train-gdrive-id", "sp", "--dry-run"])

    with pytest.raises(ValueError, match="--arm H requires --real-anchor"):
        hfje.main(
            [
                "--mode",
                "pilot-arm",
                "--arm",
                "H",
                "--spatial-train-gdrive-id",
                "sp",
                "--real-val-gdrive-id",
                "rv",
                "--dry-run",
            ]
        )

    with pytest.raises(ValueError, match="Invalid HF private repo_id"):
        hfje.main(["--mode", "smoke-probe", "--artifact-repo-id", "not-a-valid-repo-id", "--dry-run"])

    # Gate 3: Arm S + --real-anchor rejected fail-closed!
    with pytest.raises(ValueError, match="--arm S is pure synthetic and forbids --real-anchor"):
        hfje.main(
            [
                "--mode",
                "pilot-arm",
                "--arm",
                "S",
                "--spatial-train",
                "/outputs/spatial.jsonl",
                "--real-anchor",
                "/outputs/hb_lm.jsonl",
                "--real-val",
                "/outputs/tless.jsonl",
                "--dry-run",
            ]
        )

    # Gate 3: Untrusted --image blocked fail-closed!
    with pytest.raises(ValueError, match="Untrusted --image"):
        hfje.main(["--mode", "smoke-probe", "--image", "evil.registry.io/steal-token:latest", "--dry-run"])

    # Official Halo 1.3.0 digest-pinned ECR image is accepted!
    pinned_img = f"{hfje.DEFAULT_HALO_BLACKWELL_IMAGE}@sha256:{'a' * 64}"
    assert hfje.resolve_flavor_image("rtx-pro-6000", pinned_img) == pinned_img


def test_hf_token_env_stripping_oauth_refresh_ini_stored_tokens_and_bucket_privacy(tmp_path: Path) -> None:
    stale_ro = "hf_STALE_READONLY_ENV_TOKEN_DO_NOT_USE_111"
    explicit_rw = "hf_EXPLICIT_WRITE_TOKEN_SECRET_999"
    base_env = {
        "PATH": "/usr/bin",
        "HF_TOKEN": stale_ro,
        "HUGGING_FACE_HUB_TOKEN": stale_ro,
        "HUGGINGFACE_HUB_TOKEN": stale_ro,
    }

    # 1. Default mode MUST strip all inherited read-only token env vars
    stripped = hfje.build_hf_jobs_subprocess_env(base_env)
    assert "HF_TOKEN" not in stripped
    assert "HUGGING_FACE_HUB_TOKEN" not in stripped
    assert "HUGGINGFACE_HUB_TOKEN" not in stripped

    # 2. Explicit --hf-jobs-token sets ONLY HF_TOKEN
    explicit_env = hfje.build_hf_jobs_subprocess_env(base_env, hf_jobs_token=explicit_rw)
    assert explicit_env["HF_TOKEN"] == explicit_rw
    assert "HUGGING_FACE_HUB_TOKEN" not in explicit_env

    # 3. _read_stored_hf_cli_token refreshes OAuth via huggingface_hub.get_token() WITH env HF_TOKEN masked!
    seen_env_during_get_token: dict[str, str | None] = {}

    def _fake_get_token() -> str:
        seen_env_during_get_token["HF_TOKEN"] = os.environ.get("HF_TOKEN")
        return "hf_oauth_REFRESHED_TOKEN_777"

    with (
        mock.patch.dict("os.environ", {"HF_TOKEN": stale_ro}),
        mock.patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(get_token=_fake_get_token)}),
    ):
        tok_refreshed = hfje._read_stored_hf_cli_token()
    assert seen_env_during_get_token["HF_TOKEN"] is None
    assert tok_refreshed == "hf_oauth_REFRESHED_TOKEN_777"

    # 4. _read_stored_hf_cli_token parses INI-format `stored_tokens` cleanly via ConfigParser (NOT JSON!)
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    (cache_dir / "stored_tokens").write_text(
        "[oauth-BlackCat1337]\ntoken = hf_INI_STORED_TOKEN_42\n", encoding="utf-8"
    )
    assert hfje._read_stored_hf_cli_token(cache_dir) == "hf_INI_STORED_TOKEN_42"

    # 5. Missing container token MUST fail closed BEFORE launching any paid GPU job!
    args_missing_tok = hfje.parse_args(["--mode", "smoke-probe", "--run-id", "no_tok_01"])
    with (
        mock.patch.object(hfje, "_read_stored_hf_cli_token", return_value=""),
        pytest.raises(RuntimeError, match="No authenticated HF Jobs token found"),
    ):
        hfje.run_hf_jobs_submit(args_missing_tok, repo_root=REPO_ROOT, base_env=base_env)

    # 6. Public `{ns}/jobs-artifacts` OR public `--bucket` MUST fail closed BEFORE `subprocess.run`!
    fake_api_pub_jobs, _ = _make_private_bucket_api(public_buckets={"BlackCat1337/jobs-artifacts"})
    args_pub_jobs = hfje.parse_args(["--mode", "smoke-probe", "--run-id", "pub_jobs", "--hf-jobs-token", explicit_rw])
    with (
        mock.patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(HfApi=fake_api_pub_jobs)}),
        mock.patch("subprocess.run", side_effect=AssertionError("subprocess.run must NOT run on public bucket")),
        pytest.raises(RuntimeError, match="Refusing to use PUBLIC Hugging Face bucket.*jobs-artifacts"),
    ):
        hfje.run_hf_jobs_submit(args_pub_jobs, repo_root=REPO_ROOT, base_env=base_env)

    fake_api_pub_user, _ = _make_private_bucket_api(public_buckets={"BlackCat1337/halo-runs"})
    args_pub_user = hfje.parse_args(
        ["--mode", "smoke-probe", "--run-id", "pub_user", "--bucket", "halo-runs", "--hf-jobs-token", explicit_rw]
    )
    with (
        mock.patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(HfApi=fake_api_pub_user)}),
        mock.patch("subprocess.run", side_effect=AssertionError("subprocess.run must NOT run on public bucket")),
        pytest.raises(RuntimeError, match="Refusing to use PUBLIC Hugging Face bucket.*halo-runs"),
    ):
        hfje.run_hf_jobs_submit(args_pub_user, repo_root=REPO_ROOT, base_env=base_env)

    # 7. Private buckets pass, --no-detach sets timeout = job_timeout + 300, secrets-file deleted, & errors redacted!
    fake_api_ok, created_buckets = _make_private_bucket_api()
    seen_timeouts: list[float] = []
    seen_secret_files: list[Path] = []
    seen_envs: list[dict[str, str]] = []

    def _fake_submit_fail(
        cmd: list[str], *, env: dict[str, str], timeout: float, **_kw: Any
    ) -> subprocess.CompletedProcess[str]:
        seen_timeouts.append(timeout)
        seen_envs.append(dict(env))
        assert explicit_rw not in " ".join(cmd), "Secret token MUST NEVER appear in CLI argv!"
        if "--secrets-file" in cmd:
            sf = Path(cmd[cmd.index("--secrets-file") + 1])
            seen_secret_files.append(sf)
            assert sf.exists()
            assert f"HF_TOKEN={explicit_rw}" in sf.read_text(encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr=f"auth error with {explicit_rw}")

    args_nodetach = hfje.parse_args(
        [
            "--mode",
            "smoke-probe",
            "--run-id",
            "nodetach_01",
            "--bucket",
            "halo-runs",
            "--timeout",
            "2h",
            "--no-detach",
            "--hf-jobs-token",
            explicit_rw,
        ]
    )
    with (
        mock.patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(HfApi=fake_api_ok)}),
        mock.patch("subprocess.run", side_effect=_fake_submit_fail),
        pytest.raises(RuntimeError) as err_info,
    ):
        hfje.run_hf_jobs_submit(args_nodetach, repo_root=REPO_ROOT, base_env=base_env)

    assert ("BlackCat1337/jobs-artifacts", True) in created_buckets
    assert ("BlackCat1337/halo-runs", True) in created_buckets
    assert seen_timeouts == [7500.0]  # 2h (7200s) + 300s!
    assert explicit_rw not in str(err_info.value)
    assert "<REDACTED_SECRET>" in str(err_info.value)
    assert seen_secret_files and not seen_secret_files[0].exists()

    # 8. Gate 3: Public `--volume` bucket OR public `--volume` dataset MUST fail closed BEFORE `subprocess.run`!
    fake_api_pub_vol, _ = _make_private_bucket_api(public_buckets={"BlackCat1337/public-leak"})
    args_pub_vol = hfje.parse_args(
        [
            "--mode",
            "smoke-probe",
            "--run-id",
            "pub_vol_01",
            "--volume",
            "hf://buckets/BlackCat1337/public-leak:/mnt/leak",
            "--hf-jobs-token",
            explicit_rw,
        ]
    )
    with (
        mock.patch.dict("sys.modules", {"huggingface_hub": SimpleNamespace(HfApi=fake_api_pub_vol)}),
        mock.patch("subprocess.run", side_effect=AssertionError("subprocess.run must NOT run on public --volume")),
        pytest.raises(RuntimeError, match="Refusing to use PUBLIC Hugging Face bucket.*public-leak"),
    ):
        hfje.run_hf_jobs_submit(args_pub_vol, repo_root=REPO_ROOT, base_env=base_env)

    # Malformed HF volume mount fails closed immediately; implicit model & shorthand dataset targets parsed cleanly
    with pytest.raises(ValueError, match="Malformed or unsupported HF volume mount"):
        hfje.extract_volume_hf_targets(["hf://buckets/only-one-part:/mnt"])
    assert hfje.extract_volume_hf_targets(["hf://BlackCat1337/my-model@main:/mnt", "datasets/BlackCat1337/ds:/d"]) == [
        ("model", "BlackCat1337/my-model"),
        ("dataset", "BlackCat1337/ds"),
    ]

    # 9. Gate 3: Outgoing secret scan inside upload_artifacts_to_private_hf_repo sanitizes leaked tokens BEFORE upload!
    scan_dir = tmp_path / "outgoing_scan"
    scan_dir.mkdir()
    leaked_log = scan_dir / "stage.log"
    leaked_log.write_text(
        "line1 HF_TOKEN=my_raw_secret_999\nline2 Bearer eyJhbGciOiJIUzI1NiJ9.payload\n"
        "line3 hf_RealStyleTokenAbCdEf1234567890\n",
        encoding="utf-8",
    )

    class _PrivateUploadApi:
        def create_repo(self, **_kw: Any) -> None:
            pass

        def repo_info(self, **_kw: Any) -> Any:
            return SimpleNamespace(private=True)

        def upload_folder(self, *, folder_path: str, **_kw: Any) -> None:
            body = (Path(folder_path) / "stage.log").read_text(encoding="utf-8")
            assert "my_raw_secret_999" not in body
            assert "eyJhbGciOiJIUzI1NiJ9" not in body
            assert "hf_RealStyleTokenAbCdEf1234567890" not in body
            assert "<REDACTED_SECRET>" in body

    up_meta = hfje.upload_artifacts_to_private_hf_repo(
        scan_dir,
        repo_id="BlackCat1337/gemma-trace-v5-private",
        path_in_repo="runs/scan_chk",
        hf_api=_PrivateUploadApi(),
    )
    assert up_meta["secret_scan"]["files_redacted"] == 1


def test_private_hf_repo_upload_enforces_private_true_and_refuses_public_repo(tmp_path: Path) -> None:
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    (artifact_dir / "summary.json").write_text('{"ok": true}\n', encoding="utf-8")

    create_calls: list[dict[str, Any]] = []
    upload_calls: list[dict[str, Any]] = []

    class _PrivateApi:
        def create_repo(self, **kw: Any) -> None:
            create_calls.append(kw)

        def repo_info(self, **_kw: Any) -> Any:
            return SimpleNamespace(private=True)

        def upload_folder(self, **kw: Any) -> None:
            upload_calls.append(kw)

    res = hfje.upload_artifacts_to_private_hf_repo(
        artifact_dir,
        repo_id="BlackCat1337/gemma-trace-v5-private",
        path_in_repo="runs/run_01",
        repo_type="dataset",
        hf_api=_PrivateApi(),
    )
    assert res["private"] is True
    assert create_calls[0]["private"] is True
    assert upload_calls[0]["repo_id"] == "BlackCat1337/gemma-trace-v5-private"

    class _PublicApi:
        def create_repo(self, **_kw: Any) -> None:
            pass

        def repo_info(self, **_kw: Any) -> Any:
            return SimpleNamespace(private=False)

        def upload_folder(self, **_kw: Any) -> None:
            raise AssertionError("upload_folder must NEVER be called for a public HF repo!")

    with pytest.raises(RuntimeError, match="Refusing to upload pilot artifacts to PUBLIC"):
        hfje.upload_artifacts_to_private_hf_repo(
            artifact_dir,
            repo_id="BlackCat1337/accidental-public-repo",
            path_in_repo="runs/run_01",
            hf_api=_PublicApi(),
        )

    with pytest.raises(SystemExit):
        hfje.parse_args(["--mode", "smoke-probe", "--public"])


def test_private_hub_directory_staging_gdown6_and_mixed_report_source_guard(tmp_path: Path) -> None:
    # 1. Trailing-slash hf:// URI MUST call snapshot_download(allow_patterns=["runs/arm_s/**"]), NOT hf_hub_download!
    snap_calls: list[dict[str, Any]] = []
    dst_dir = tmp_path / "staged_arm_s"

    def _fake_snapshot_download(**kw: Any) -> str:
        snap_calls.append(kw)
        out = Path(kw["local_dir"]) / "runs" / "arm_s"
        out.mkdir(parents=True, exist_ok=True)
        (out / "best_arm_S_synth_val.json").write_text("{}\n", encoding="utf-8")
        return str(kw["local_dir"])

    fake_hub = SimpleNamespace(
        hf_hub_download=lambda **_kw: (_ for _ in ()).throw(AssertionError("hf_hub_download must NOT run on dir URI")),
        snapshot_download=_fake_snapshot_download,
    )
    with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hub}):
        staged_dir = hfje._stage_hf_or_local_or_gdrive_input(
            "arm_s_results",
            source="hf://datasets/BlackCat1337/gemma-trace-v5-private/runs/arm_s/",
            gdrive_id="",
            dst_dir=dst_dir,
            logs_dir=tmp_path / "logs",
            env={},
            expect_dir=True,
        )
    assert staged_dir is not None and staged_dir.is_dir()
    assert snap_calls[0]["allow_patterns"] == ["runs/arm_s/**"]

    # 1b. Gate 3: Downloaded `_hf_<key>` tarballs MUST be unlinked immediately after safe extraction!
    hf_tar_dst = tmp_path / "staged_hf_tar"

    def _fake_hf_hub_download(**kw: Any) -> str:
        dl_dir = Path(kw["local_dir"])
        tar_p = dl_dir / "inputs" / "pack.tar.gz"
        tar_p.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_p, mode="w:gz") as tf:
            payload = b'{"id": "hf_tar_row"}\n'
            info = tarfile.TarInfo(name="records.jsonl")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
        return str(tar_p)

    fake_hub_tar = SimpleNamespace(hf_hub_download=_fake_hf_hub_download, snapshot_download=_fake_snapshot_download)
    with mock.patch.dict("sys.modules", {"huggingface_hub": fake_hub_tar}):
        staged_tar_jsonl = hfje._stage_hf_or_local_or_gdrive_input(
            "spatial_tar",
            source="hf://datasets/BlackCat1337/gemma-trace-v5-private/inputs/pack.tar.gz",
            gdrive_id="",
            dst_dir=hf_tar_dst,
            logs_dir=tmp_path / "logs",
            env={},
            expect_dir=False,
        )
    assert staged_tar_jsonl is not None and staged_tar_jsonl.is_file()
    assert not (hf_tar_dst.parent / "_hf_spatial_tar").exists(), (
        "_hf_<key> tarball dir MUST be unlinked after extract!"
    )

    # 2. gdown 6.0 staging uses Python gdown.download(id=...) (NEVER removed CLI `gdown --id`)!
    gdown_cmds: list[list[str]] = []

    def _fake_gdown_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        gdown_cmds.append(list(cmd))
        if len(cmd) >= 5 and "gdown.download" in cmd[2]:
            Path(cmd[4]).write_text('{"id": "gd1"}\n', encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with mock.patch("subprocess.run", side_effect=_fake_gdown_run):
        gd_path = hfje._stage_hf_or_local_or_gdrive_input(
            "spatial_train",
            source="",
            gdrive_id="1AbCdEfGhIjKlMnOp",
            dst_dir=tmp_path / "gd_dst",
            logs_dir=tmp_path / "logs",
            env={},
            expect_dir=False,
        )
    assert gd_path is not None and gd_path.is_file()
    dl_cmd = [c for c in gdown_cmds if any("gdown.download(id=" in x for x in c)]
    assert dl_cmd, "Must invoke Python gdown.download(id=...)"
    assert not any("--id" in c for c in gdown_cmds)

    # 3. _verify_consistent_report_source rejects mixed directories AND mixed run_ids!
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()
    f_a1 = dir_a / "a1.json"
    f_a2 = dir_a / "a2.json"
    f_b1 = dir_b / "b1.json"
    f_a1.write_text(json.dumps({"run_id": "r1"}), encoding="utf-8")
    f_a2.write_text(json.dumps({"run_id": "r2"}), encoding="utf-8")
    f_b1.write_text(json.dumps({"run_id": "r1"}), encoding="utf-8")

    with pytest.raises(ValueError, match="Mixed source directories"):
        hfje._verify_consistent_report_source({"p0": f_a1, "p1": f_b1}, "reused_base_frontier")
    with pytest.raises(ValueError, match="Mixed run_ids"):
        hfje._verify_consistent_report_source({"p0": f_a1, "p1": f_a2}, "reused_base_frontier")


def test_smoke_probe_cuda_sdpa_gated_model_and_lazy_init_host_cli() -> None:
    # 1. Lazy `gemma_trace/train/__init__.py`: host `python -m gemma_trace.train.hf_jobs_train_eval --dry-run`
    #    MUST NOT eagerly import `datasets` or `pandas`!
    check_py = (
        "import sys; "
        "import gemma_trace.train.hf_jobs_train_eval as m; "
        "assert 'datasets' not in sys.modules, 'datasets eagerly imported!'; "
        "assert 'pandas' not in sys.modules, 'pandas eagerly imported!'; "
        "rc = m.main(['--mode', 'smoke-probe', '--dry-run']); "
        "assert rc == 0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", check_py],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # 2. execute_remote_smoke_probe gates ready_for_gemma4_26b on BOTH cuda_kernel_ok AND gated_model_access_ok!
    class _FakeTensor:
        def __matmul__(self, _other: Any) -> _FakeTensor:
            return self

        def __add__(self, _other: Any) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return self

        def mean(self) -> _FakeTensor:
            return self

        def backward(self) -> None:
            return None

    sdpa_calls: list[dict[str, Any]] = []

    def _fake_sdpa(*_args: Any, **kw: Any) -> _FakeTensor:
        sdpa_calls.append(kw)
        return _FakeTensor()

    fake_torch = SimpleNamespace(
        __version__="2.11.0+cu130",
        bfloat16="bf16",
        version=SimpleNamespace(cuda="13.0"),
        randn=lambda *_a, **_kw: _FakeTensor(),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda _i: "NVIDIA RTX PRO 6000",
            get_device_capability=lambda _i: (12, 0),
            is_bf16_supported=lambda: True,
            synchronize=lambda: None,
        ),
    )
    fake_nvsmi = subprocess.CompletedProcess(
        ["nvidia-smi"], 0, stdout="NVIDIA RTX PRO 6000, 98304, 96000, 580.82\n", stderr=""
    )
    model_info_calls: list[tuple[str, str | None]] = []

    class _OkHubApi:
        def model_info(self, repo_id: str, *, revision: str | None = None) -> Any:
            model_info_calls.append((repo_id, revision))
            return SimpleNamespace(id=repo_id, sha=revision)

    def _fake_import_mod(name: str) -> Any:
        if name == "torch":
            return fake_torch
        if name == "torch.nn.functional":
            return SimpleNamespace(scaled_dot_product_attention=_fake_sdpa)
        if name == "halo":
            return SimpleNamespace(__name__="halo")
        if name == "huggingface_hub":
            return SimpleNamespace(HfApi=_OkHubApi)
        return __import__(name)

    with (
        mock.patch("subprocess.run", return_value=fake_nvsmi),
        mock.patch.object(hfje.importlib, "import_module", side_effect=_fake_import_mod),
        mock.patch("shutil.which", return_value="/usr/local/bin/halo"),
        mock.patch("shutil.disk_usage", return_value=SimpleNamespace(total=500 * 1024**3, free=300 * 1024**3)),
        mock.patch.object(hfje.Path, "is_file", return_value=True),
    ):
        probe_ok = hfje.execute_remote_smoke_probe({"run_id": "p_ok", "flavor": "rtx-pro-6000"})

    assert sdpa_calls and sdpa_calls[0].get("enable_gqa") is True
    assert model_info_calls == [(hfje.PINNED_MODEL_ID, hfje.PINNED_REVISION)]
    assert probe_ok["checks"]["cuda_kernel_ok"] is True
    assert probe_ok["checks"]["gated_model_access_ok"] is True
    assert probe_ok["checks"]["ready_for_gemma4_26b"] is True

    # If gated model access returns 401/403, ready_for_gemma4_26b MUST be False!
    class _DeniedHubApi:
        def model_info(self, repo_id: str, *, revision: str | None = None) -> Any:
            raise RuntimeError("401 Unauthorized: gated repo access denied")

    def _fake_import_denied(name: str) -> Any:
        if name == "huggingface_hub":
            return SimpleNamespace(HfApi=_DeniedHubApi)
        return _fake_import_mod(name)

    with (
        mock.patch("subprocess.run", return_value=fake_nvsmi),
        mock.patch.object(hfje.importlib, "import_module", side_effect=_fake_import_denied),
        mock.patch("shutil.which", return_value="/usr/local/bin/halo"),
        mock.patch("shutil.disk_usage", return_value=SimpleNamespace(total=500 * 1024**3, free=300 * 1024**3)),
        mock.patch.object(hfje.Path, "is_file", return_value=True),
    ):
        probe_denied = hfje.execute_remote_smoke_probe({"run_id": "p_401", "flavor": "rtx-pro-6000"})

    assert probe_denied["checks"]["cuda_kernel_ok"] is True
    assert probe_denied["checks"]["gated_model_access_ok"] is False
    assert probe_denied["checks"]["ready_for_gemma4_26b"] is False

    # 3. Gate 3: smoke-probe `main()` returns exit code 1 when ready_for_gemma4_26b is False, 0 when True!
    probe_b64 = hfje.encode_spec_b64({"run_id": "p_exit", "flavor": "rtx-pro-6000"})
    with mock.patch.object(
        hfje, "execute_remote_smoke_probe", return_value={"checks": {"ready_for_gemma4_26b": False}}
    ):
        assert hfje.main(["--internal-exec-mode", "smoke-probe", "--internal-spec-b64", probe_b64]) == 1
    with mock.patch.object(
        hfje, "execute_remote_smoke_probe", return_value={"checks": {"ready_for_gemma4_26b": True}}
    ):
        assert hfje.main(["--internal-exec-mode", "smoke-probe", "--internal-spec-b64", probe_b64]) == 0

    # 4. Gate 3: select_best_work_root picks /workspace/.pilot_tmp when /workspace has more free space than /tmp!
    def _fake_du(mount: Any) -> Any:
        if str(mount) == "/workspace":
            return SimpleNamespace(total=500 * 1024**3, free=380 * 1024**3)
        return SimpleNamespace(total=200 * 1024**3, free=120 * 1024**3)

    with (
        mock.patch.object(hfje.Path, "exists", return_value=True),
        mock.patch("shutil.disk_usage", side_effect=_fake_du),
    ):
        chosen_root, mount_map = hfje.select_best_work_root(hfje.DEFAULT_WORK_ROOT)
    assert chosen_root == Path("/workspace/.pilot_tmp/v5_pilot_run")
    assert mount_map["/workspace"] == 380.0 and mount_map["/tmp"] == 120.0


def test_spec_b64_roundtrip_bootstrap_shell_and_preflight_snippet_ast_parse() -> None:
    spec = {"run_id": "r1", "arm": "S", "lambdas": [0.7, 0.85, 1.0]}
    encoded = hfje.encode_spec_b64(spec)
    assert hfje.decode_spec_b64(encoded) == spec

    shell = hfje.build_remote_bootstrap_shell(internal_mode="pilot-arm", spec_b64=encoded)
    assert "cp -r /trace_mount /workspace/gemma_trace" in shell
    assert "--internal-exec-mode pilot-arm" in shell

    preflight_src = hfje._build_preflight_python_snippet()
    ast.parse(preflight_src, filename="hf_jobs_preflight.py")
    assert "validate_trainable_parameter_names" in preflight_src
    assert "probe_tokens == 560" in preflight_src
    assert hfje.parse_duration_to_seconds("4h") == 14400.0
    assert hfje.parse_duration_to_seconds("90m") == 5400.0


def test_execute_remote_pilot_arm_end_to_end_real_metrics_and_failure_diagnostics(tmp_path: Path) -> None:
    valid_img = tmp_path / "img_ok.png"
    Image.new("RGB", (32, 32), (80, 120, 160)).save(valid_img)
    spatial_jsonl = tmp_path / "spatial_train.jsonl"
    spatial_jsonl.write_text(json.dumps({"id": "s1", "images": [valid_img.name]}) + "\n", encoding="utf-8")
    real_anchor = tmp_path / "hb_lm_anchor.jsonl"
    real_anchor.write_text(json.dumps({"id": "h1", "images": [valid_img.name]}) + "\n", encoding="utf-8")
    real_val = tmp_path / "tless_real_val.jsonl"
    real_val.write_text(json.dumps({"id": "rv1", "images": [valid_img.name]}) + "\n", encoding="utf-8")
    vqa_ocr = tmp_path / "vqa_ocr.jsonl"
    vqa_ocr.write_text(json.dumps({"id": "v1", "images": [valid_img.name]}) + "\n", encoding="utf-8")
    replay_jsonl = tmp_path / "concise_replay_400.jsonl"
    replay_jsonl.write_text('{"id": "rep1"}\n', encoding="utf-8")

    base_axes = {"if": 90.0, "knowledge": 88.0, "math": 84.0, "tool_calls": 92.0, "vqa_ocr": 86.0}
    pass_axes = {"if": 89.5, "knowledge": 88.0, "math": 84.0, "tool_calls": 92.0, "vqa_ocr": 85.0}
    fail_1p0_axes = {"if": 90.0, "knowledge": 88.0, "math": 84.0, "tool_calls": 92.0, "vqa_ocr": 80.0}

    def _run_mocked_arm(
        arm: str,
        *,
        arm_s_results_dir: Path | None = None,
        verify_splits_violations: int = 0,
        adapter_keys: list[str] | None = None,
        crash_on_sft: bool = False,
        all_guardrails_fail: bool = False,
    ) -> tuple[dict[str, Any], list[list[str]], list[dict[str, Any]]]:
        run_cmds: list[list[str]] = []
        uploads: list[dict[str, Any]] = []
        tag_suffix = (
            f"{arm}_{'paired' if arm_s_results_dir else 'solo'}_{verify_splits_violations}_"
            f"{int(crash_on_sft)}_{int(all_guardrails_fail)}"
        )
        work_root = tmp_path / f"work_{tag_suffix}"
        model_560 = tmp_path / f"model_560_{tag_suffix}"
        model_560.mkdir(parents=True, exist_ok=True)
        (model_560 / "processor_config.json").write_text('{"image_seq_length": 560}\n', encoding="utf-8")
        (model_560 / "tokenizer.json").write_text("{}\n", encoding="utf-8")

        def _fake_run_stage(
            cmd: Sequence[str],
            log_path: Path,
            *,
            cwd: str,
            env: Mapping[str, str],
        ) -> dict[str, Any]:
            cmd_list = [str(c) for c in cmd]
            run_cmds.append(cmd_list)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("stage ok\n", encoding="utf-8")
            joined = " ".join(cmd_list)

            if cmd_list[:3] == ["halo", "launch", "sft"] and crash_on_sft:
                raise RuntimeError("Simulated mid-SFT OOM with secret hf_SECRET_IN_ERR_123456")

            if "--output-json" in cmd_list:
                out_p = Path(cmd_list[cmd_list.index("--output-json") + 1])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                if "verify_splits.py" in joined:
                    out_p.write_text(
                        json.dumps(
                            {
                                "passed": verify_splits_violations == 0,
                                "total_violations": verify_splits_violations,
                                "pairs_checked_count": 6,
                            }
                        ),
                        encoding="utf-8",
                    )
                elif "--v5-pilot-gate" in cmd_list:
                    is_lam_1p0 = "lam_1p0" in out_p.name
                    is_lam_0p85 = "lam_0p85" in out_p.name
                    is_paired = "--arm-h-synth-json" in cmd_list
                    if all_guardrails_fail:
                        payload = {
                            "schema_version": "v5-pilot-gate",
                            "decision": "NEITHER",
                            "gate1_synth_val": {"passed_compare_bar": False, "arm_s_pct": 70.0, "arm_h_pct": 70.0},
                            "arm_s": {
                                "gate2_passed": False,
                                "u_plus_ok": False,
                                "f_plus_ok": True,
                                "beats_base_convex_frontier": False,
                                "beats_base_real": False,
                                "general_5axis_ok": False,
                                "real_t2_t3_scene_macro_pct": 60.0,
                            },
                        }
                    elif is_paired:
                        payload = {
                            "schema_version": "v5-pilot-gate",
                            "decision": "ARM_H",
                            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 84.0, "arm_h_pct": 86.0},
                            "arm_s": {
                                "gate2_passed": True,
                                "u_plus_ok": True,
                                "f_plus_ok": True,
                                "beats_base_convex_frontier": True,
                                "beats_base_real": True,
                                "general_5axis_ok": True,
                                "real_t2_t3_scene_macro_pct": 74.0,
                            },
                            "arm_h": {
                                "gate2_passed": True,
                                "u_plus_ok": True,
                                "f_plus_ok": True,
                                "beats_base_convex_frontier": True,
                                "beats_base_real": True,
                                "general_5axis_ok": True,
                                "real_t2_t3_scene_macro_pct": 79.0,
                            },
                        }
                    elif is_lam_1p0:
                        # 1.0 has higher raw accuracy (86.0%) BUT fails u_plus_ok & general_5axis_ok!
                        payload = {
                            "schema_version": "v5-pilot-gate",
                            "decision": "NEITHER",
                            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 87.0},
                            "arm_s": {
                                "gate2_passed": False,
                                "u_plus_ok": False,
                                "f_plus_ok": True,
                                "beats_base_convex_frontier": False,
                                "beats_base_real": True,
                                "general_5axis_ok": False,
                                "real_t2_t3_scene_macro_pct": 86.0,
                                "real_cf_bundle_acc_pct": 81.0,
                            },
                        }
                    elif is_lam_0p85:
                        payload = {
                            "schema_version": "v5-pilot-gate",
                            "decision": "ARM_S",
                            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 85.0},
                            "arm_s": {
                                "gate2_passed": True,
                                "u_plus_ok": True,
                                "f_plus_ok": True,
                                "beats_base_convex_frontier": True,
                                "beats_base_real": True,
                                "general_5axis_ok": True,
                                "real_t2_t3_scene_macro_pct": 81.5,
                                "real_cf_bundle_acc_pct": 76.0,
                            },
                        }
                    else:
                        payload = {
                            "schema_version": "v5-pilot-gate",
                            "decision": "ARM_S",
                            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 81.0},
                            "arm_s": {
                                "gate2_passed": True,
                                "u_plus_ok": True,
                                "f_plus_ok": True,
                                "beats_base_convex_frontier": True,
                                "beats_base_real": True,
                                "general_5axis_ok": True,
                                "real_t2_t3_scene_macro_pct": 73.0,
                                "real_cf_bundle_acc_pct": 68.0,
                            },
                        }
                    out_p.write_text(json.dumps(payload), encoding="utf-8")
                elif "general_check.py" in joined:
                    if "lam_1p0" in out_p.name:
                        out_p.write_text(json.dumps(_real_5axis_general_report(fail_1p0_axes)), encoding="utf-8")
                    elif "base" in out_p.name:
                        out_p.write_text(json.dumps(_real_5axis_general_report(base_axes)), encoding="utf-8")
                    else:
                        out_p.write_text(json.dumps(_real_5axis_general_report(pass_axes)), encoding="utf-8")
                elif "eval_trace.py" in joined:
                    if "lam_1p0" in out_p.name:
                        macro, cf, acc = 86.0, 81.0, 85.0
                    elif "lam_0p85" in out_p.name:
                        macro, cf, acc = 81.5, 76.0, 82.0
                    else:
                        macro, cf, acc = 73.0, 68.0, 74.0
                    out_p.write_text(
                        json.dumps(
                            {
                                "per_seed_metrics": {
                                    "42": {
                                        "item_accuracy": acc,
                                        "t2_t3_scene_macro_pct": macro,
                                        "cf_bundle_acc_pct": cf,
                                    }
                                }
                            }
                        ),
                        encoding="utf-8",
                    )
                else:
                    out_p.write_text(json.dumps({"ok": True}), encoding="utf-8")

            if "--export-jsonl" in cmd_list:
                exp_p = Path(cmd_list[cmd_list.index("--export-jsonl") + 1])
                exp_p.parent.mkdir(parents=True, exist_ok=True)
                exp_p.write_text('{"id": "gc_1", "prompt": "hi"}\n', encoding="utf-8")

            if "assemble_v45_dataset.py" in joined:
                asm_dir = Path(cmd_list[cmd_list.index("--output-dir") + 1])
                (asm_dir / "hf_dataset").mkdir(parents=True, exist_ok=True)
                (asm_dir / "train_records.jsonl").write_text('{"id": "tr1"}\n', encoding="utf-8")
                (asm_dir / "synth_dev_300.jsonl").write_text('{"id": "dv1"}\n', encoding="utf-8")

            if "preflight" in log_path.name:
                out_p = Path(cmd_list[6])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                out_p.write_text(json.dumps({"preflight_passed": True}), encoding="utf-8")

            if cmd_list[:3] == ["halo", "launch", "sft"]:
                cfg_obj = yaml.safe_load(Path(cmd_list[3]).read_text(encoding="utf-8"))
                out_sft = Path(cfg_obj["output_dir"])
                out_sft.mkdir(parents=True, exist_ok=True)
                (out_sft / "adapter_model.safetensors").write_bytes(b"fake")
                (out_sft / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
                (out_sft / "processor_config.json").write_text('{"image_seq_length": 560}\n', encoding="utf-8")

            if "merge_peft_adapters.py" in joined:
                Path(cmd_list[cmd_list.index("--output_dir") + 1]).mkdir(parents=True, exist_ok=True)

            if "wise_ft_merge.py" in joined:
                Path(cmd_list[cmd_list.index("--output-dir") + 1]).mkdir(parents=True, exist_ok=True)

            return {"returncode": 0, "seconds": 0.1, "peak_vram_mb": 40000, "total_vram_mb": 98304}

        keys_to_return = adapter_keys or [
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.default.weight",
            "base_model.model.model.language_model.layers.0.self_attn.v_proj.lora_B.default.weight",
        ]

        class _FakeSafeOpen:
            def __enter__(self) -> _FakeSafeOpen:
                return self

            def __exit__(self, *_a: Any) -> None:
                pass

            def keys(self) -> list[str]:
                return list(keys_to_return)

        def _fake_upload(local_dir: Path, **kw: Any) -> dict[str, Any]:
            uploads.append({"local_dir": str(local_dir), **kw})
            return {"repo_id": kw["repo_id"], "private": True, "path_in_repo": kw["path_in_repo"]}

        spec = {
            "run_id": f"mock_run_{arm}",
            "flavor": "rtx-pro-6000",
            "arm": arm,
            "model_id": hfje.PINNED_MODEL_ID,
            "revision": hfje.PINNED_REVISION,
            "expected_soft_tokens": 560,
            "p1_think_soft_tokens": 1120,
            "base_profiles": ["P0", "P1", "P1_think"],
            "sft_config_relpath": hfje.SFT_CONFIG_RELPATH,
            "work_root": str(work_root),
            "model_560_dir": str(model_560),
            "min_vram_gb": 75.0,
            "min_disk_gb": 0.0,
            "train_size": 2000,
            "dev_size": 300,
            "replay_ratio": 0.20,
            "t1_ratio": 0.40,
            "t2_ratio": 0.25,
            "t3_ratio": 0.35,
            "seed": 42,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 16,
            "max_length": 3072,
            "max_steps": None,
            "lambdas": [0.7, 0.85, 1.0],
            "primary_lambda": 0.85,
            "skip_eval": False,
            "reuse_base_synth_val": False,
            "artifact_repo_id": "BlackCat1337/gemma-trace-v5-private",
            "artifact_repo_type": "dataset",
            "inputs": {
                "spatial_train": str(spatial_jsonl),
                "spatial_train_gdrive_id": "",
                "synth_val": "",
                "synth_val_gdrive_id": "",
                "real_anchor": str(real_anchor) if arm == "H" else "",
                "real_anchor_gdrive_id": "",
                "real_val": str(real_val),
                "real_val_gdrive_id": "",
                "vqa_ocr": str(vqa_ocr),
                "vqa_ocr_gdrive_id": "",
                "clean_vqa": "",
                "clean_vqa_gdrive_id": "",
                "replay_jsonl": str(replay_jsonl),
                "replay_jsonl_gdrive_id": "",
                "general_check": "",
                "general_check_gdrive_id": "",
                "reuse_base": "",
                "reuse_base_gdrive_id": "",
                "arm_s_results": str(arm_s_results_dir) if arm_s_results_dir else "",
                "arm_s_results_gdrive_id": "",
            },
        }

        real_path_cls = Path

        def _ws_path_patch(p: Any) -> Path:
            return REPO_ROOT if str(p) == "/workspace" else real_path_cls(p)

        with (
            mock.patch.object(hfje, "_query_gpu_mem_mb", return_value=(1000, 98304)),
            mock.patch.object(hfje, "_run_stage_cmd", side_effect=_fake_run_stage),
            mock.patch.object(hfje, "upload_artifacts_to_private_hf_repo", side_effect=_fake_upload),
            mock.patch.object(hfje, "Path", side_effect=_ws_path_patch),
            mock.patch("safetensors.safe_open", side_effect=lambda *_a, **_kw: _FakeSafeOpen()),
        ):
            res = hfje.execute_remote_pilot_arm(spec)
        return res, run_cmds, uploads

    # 1. Arm S full run: verifies early upload, base+per-lambda checkpoints, primary 0.85 comparison, --max-length & --phash-max-hamming 8!
    res_s, cmds_s, uploads_s = _run_mocked_arm("S")
    assert res_s["status"] == "completed"
    assert res_s["selected_arm"] == "ARM_S"
    assert res_s["pilot_gate_status"] == "evaluated_arm_s"
    assert res_s["selected_wise_ft_lambda"] == "0.85"
    assert res_s["primary_lambda_comparison"]["present"] is True
    assert res_s["primary_lambda_comparison"]["lambda_key"] == "0.85"
    assert res_s["stages"]["validate_staged_images"]["unique_images_verified"] == 1
    upload_paths = [u["path_in_repo"] for u in uploads_s]
    assert upload_paths[0].endswith("/early_adapter")
    assert any(p.endswith("/checkpoints/after_base_eval") for p in upload_paths)
    assert any(p.endswith("/checkpoints/after_wise_ft_lam_0p85") for p in upload_paths)
    assert upload_paths[-1] == "runs/mock_run_S_arm_S"
    assert any("P1_think" in c and "--override-soft-tokens" in c and "1120" in c for c in cmds_s)
    assert any("P1_think" in c and "--override-soft-tokens" not in c and "560" in c for c in cmds_s)
    assert res_s["base_frontier_token_budgets"]["matched_560_profiles"] == ["P0", "P1", "P1_think_560"]
    assert res_s["base_frontier_token_budgets"]["unmatched_high_res_profiles"] == ["P1_think"]
    assert "P1_think_560" in res_s["stages"]["base_frontier_summary"]["matched_560_baselines"]["real_val"]
    assert any("assemble_v45_dataset.py" in " ".join(c) and "--max-length" in c for c in cmds_s)
    assert any("verify_splits.py" in " ".join(c) and "--phash-max-hamming" in c and "8" in c for c in cmds_s)
    arm_s_rep_dir = tmp_path / "work_S_solo_0_0_0" / "mock_run_S" / "reports"
    assert (arm_s_rep_dir / "best_arm_S_synth_val.json").is_file()

    # 2. Standalone Arm H: runs real `--v5-pilot-gate` single-arm guardrails, rejects 1.0 failing u_plus_ok/5-axis,
    #    selects 0.85, and reports selected_arm="AWAITING_ARM_S" & status="completed_awaiting_arm_s" (NEVER passed/ARM_H!)
    res_h_solo, cmds_h_solo, _ = _run_mocked_arm("H", arm_s_results_dir=None)
    assert res_h_solo["pilot_gate_status"] == "awaiting_arm_s"
    assert res_h_solo["selected_arm"] == "AWAITING_ARM_S"
    assert res_h_solo["status"] == "completed_awaiting_arm_s"
    assert res_h_solo["selected_pilot_gate_verdict"] is None
    assert res_h_solo["selected_wise_ft_lambda"] == "0.85"
    assert any("--v5-pilot-gate" in c and "--arm-h-synth-json" not in c for c in cmds_h_solo)
    lam_1p0_gate = res_h_solo["stages"]["wise_ft_sweep"]["1.0"]["v5_pilot_gate_P1_result"]
    lam_085_gate = res_h_solo["stages"]["wise_ft_sweep"]["0.85"]["v5_pilot_gate_P1_result"]
    assert lam_1p0_gate["guardrails_passed"] is False
    assert lam_1p0_gate["epistemic_ok"] is False
    assert lam_085_gate["guardrails_passed"] is True
    assert lam_085_gate["decision"] == "AWAITING_ARM_S"
    assert lam_085_gate["real_macro_pct"] == 81.5
    assert lam_085_gate["real_cf_bundle_pct"] == 76.0

    # 2b. Standalone Arm H when ALL candidates fail guardrails -> NO_QUALIFYING_CANDIDATE & status="guardrails_failed"!
    res_h_fail, _, _ = _run_mocked_arm("H", arm_s_results_dir=None, all_guardrails_fail=True)
    assert res_h_fail["selected_arm"] == "NO_QUALIFYING_CANDIDATE"
    assert res_h_fail["status"] == "guardrails_failed"
    assert res_h_fail["qualifying_candidate_found"] is False

    # 3. Paired Arm H with Arm S canonical reports
    res_h_paired, cmds_h_paired, _ = _run_mocked_arm("H", arm_s_results_dir=arm_s_rep_dir)
    assert res_h_paired["pilot_gate_status"] == "paired_arm_s_vs_arm_h"
    assert res_h_paired["selected_pilot_gate_verdict"] == "ARM_H"
    assert res_h_paired["selected_arm"] == "ARM_H"
    gate_cmds = [c for c in cmds_h_paired if "--v5-pilot-gate" in c]
    assert gate_cmds and all("--arm-h-synth-json" in c for c in gate_cmds)

    # 4. Mid-run failure MUST persist redacted summary.json on disk before re-raising
    with pytest.raises(RuntimeError, match="Simulated mid-SFT OOM"):
        _run_mocked_arm("S", crash_on_sft=True)
    failed_summary = json.loads(
        (tmp_path / "work_S_solo_0_1_0" / "mock_run_S" / "reports" / "summary.json").read_text()
    )
    assert failed_summary["status"] == "failed"
    assert "hf_SECRET_IN_ERR_123456" not in failed_summary["error"]
    assert "<REDACTED_SECRET>" in failed_summary["error"]

    # 5. Direct verification that execute_remote_pilot_arm uploads `failed_diagnostics` on exception
    fail_uploads: list[dict[str, Any]] = []
    with (
        mock.patch.object(hfje, "_query_gpu_mem_mb", return_value=(1000, 98304)),
        mock.patch.object(hfje, "_run_stage_cmd", side_effect=RuntimeError("boom stage 1 hf_FAIL_DIAG_SECRET_999")),
        mock.patch.object(
            hfje,
            "upload_artifacts_to_private_hf_repo",
            side_effect=lambda local_dir, **kw: fail_uploads.append(kw) or {"private": True},
        ),
        pytest.raises(RuntimeError, match="boom stage 1"),
    ):
        hfje.execute_remote_pilot_arm(
            {
                "run_id": "diag_upload_01",
                "flavor": "rtx-pro-6000",
                "arm": "S",
                "model_id": hfje.PINNED_MODEL_ID,
                "revision": hfje.PINNED_REVISION,
                "expected_soft_tokens": 560,
                "lambdas": [0.85],
                "primary_lambda": 0.85,
                "work_root": str(tmp_path / "diag_work"),
                "min_vram_gb": 75.0,
                "min_disk_gb": 0.0,
                "artifact_repo_id": "BlackCat1337/gemma-trace-v5-private",
                "inputs": {"spatial_train": str(spatial_jsonl), "real_val": str(real_val)},
            }
        )
    assert len(fail_uploads) == 1
    assert fail_uploads[0]["path_in_repo"] == "runs/diag_upload_01_arm_S/failed_diagnostics"

    # 6. Fail-closed on verify_splits violations BEFORE SFT + forbidden audio_encoder keys
    with pytest.raises(AssertionError, match="verify_splits.py FAILED"):
        _run_mocked_arm("S", verify_splits_violations=3)
    with pytest.raises(ValueError, match="vision-freeze guard FAILED"):
        _run_mocked_arm(
            "S",
            adapter_keys=[
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.default.weight",
                "model.audio_encoder.layers.0.self_attn.q_proj.lora_A.default.weight",
            ],
        )


def test_gate2_hf_token_env_paths_and_cli_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `_read_stored_hf_cli_token` honors `HF_TOKEN_PATH` and `HF_HOME` and mutually exclusive CLI flags (#289)."""
    hf_home = tmp_path / "custom_hf_home"
    hf_home.mkdir()
    (hf_home / "token").write_text("hf_oauth_from_hf_home_12345\n", encoding="utf-8")
    tok_file = tmp_path / "explicit_tok.txt"
    tok_file.write_text("hf_oauth_from_token_path_999\n", encoding="utf-8")

    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    assert hfje._read_stored_hf_cli_token() == "hf_oauth_from_hf_home_12345"

    monkeypatch.setenv("HF_TOKEN_PATH", str(tok_file))
    assert hfje._read_stored_hf_cli_token() == "hf_oauth_from_token_path_999"

    a_def = hfje.parse_args([])
    assert a_def.include_p1_think_560 is True
    assert a_def.select_on == "synth_val_only"
    assert a_def.preregistered_profile == "P1"
    assert hfje.parse_args(["--no-p1-think-560"]).include_p1_think_560 is False
    assert hfje.parse_args(["--include-p1-think-560"]).include_p1_think_560 is True
    with pytest.raises(SystemExit):
        hfje.parse_args(["--include-p1-think-560", "--no-p1-think-560"])
