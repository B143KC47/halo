"""CPU unit tests for the Colab GPU (H100/A100/G4) Halo 1.3.0 Pilot Training & Eval fallback runner."""

from __future__ import annotations

import ast
import hashlib
import importlib
import io
import json
import subprocess
import tarfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from gemma_trace.train import colab_train_eval as cte

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_dummy_artifact_tar(dst_tar: Path, run_id: str) -> Path:
    dst_tar.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dst_tar, mode="w:gz") as tf:
        for rel, payload in (
            (f"{run_id}/reports/summary.json", json.dumps({"status": "completed", "run_id": run_id}).encode("utf-8")),
            (
                f"{run_id}/adapter/adapter_config.json",
                json.dumps({"r": 16, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}).encode("utf-8"),
            ),
        ):
            info = tarfile.TarInfo(name=rel)
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    return dst_tar


def _make_dummy_gate_dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    base_dir = tmp_path / "base_reports"
    arm_s_dir = tmp_path / "arm_s_reports"
    arm_h_dir = tmp_path / "arm_h_reports"
    for d in (base_dir, arm_s_dir, arm_h_dir):
        d.mkdir(parents=True, exist_ok=True)

    (base_dir / "09_eval_base_general_check.json").write_text("{}\n", encoding="utf-8")
    for prof in ("P0", "P1", "P1_think"):
        fname_sv = f"09_eval_base_{prof}_synthdev300.json" if prof == "P0" else f"09_eval_base_{prof}_synth_val.json"
        (base_dir / fname_sv).write_text("{}\n", encoding="utf-8")
        (base_dir / f"09_eval_base_{prof}_real_val.json").write_text("{}\n", encoding="utf-8")

    for arm, d in (("S", arm_s_dir), ("H", arm_h_dir)):
        (d / f"best_arm_{arm}_synth_val.json").write_text("{}\n", encoding="utf-8")
        (d / f"best_arm_{arm}_real_val.json").write_text("{}\n", encoding="utf-8")
        (d / f"best_arm_{arm}_general_check.json").write_text("{}\n", encoding="utf-8")
    return base_dir, arm_s_dir, arm_h_dir


def test_dry_run_probe_gpu_pilot_arm_and_offline_pilot_gate_zero_colab_calls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base_dir, arm_s_dir, arm_h_dir = _make_dummy_gate_dirs(tmp_path)

    with mock.patch("subprocess.run", side_effect=AssertionError("subprocess.run must NOT be called in --dry-run")):
        # 1. probe-gpu --dry-run
        rc_probe = cte.main(
            [
                "--mode",
                "probe-gpu",
                "--run-id",
                "probe_dry_01",
                "--gpu-order",
                "H100,A100,G4",
                "--check-halo-install",
                "--dry-run",
                "--scratch-dir",
                str(tmp_path / "scratch"),
            ]
        )
        assert rc_probe == 0
        probe_out = json.loads(capsys.readouterr().out)
        assert probe_out["mode"] == "probe-gpu"
        assert probe_out["dry_run"] is True
        assert probe_out["gpu_fallback_order"] == ["H100", "A100", "G4"]
        assert probe_out["min_disk_gb"] == 220.0
        assert probe_out["pytorch_index_url"] == cte.PYTORCH_CU130_INDEX_URL
        assert probe_out["script_ast_valid"] is True

        # 2. pilot-arm S --dry-run (with mandatory --real-val-gdrive-id when eval enabled)
        rc_s = cte.main(
            [
                "--mode",
                "pilot-arm",
                "--arm",
                "S",
                "--run-id",
                "arm_s_dry_01",
                "--spatial-train-gdrive-id",
                "drive_spatial_train_id",
                "--synth-val-gdrive-id",
                "drive_synth_val_id",
                "--real-val-gdrive-id",
                "drive_tless_val_id",
                "--lambdas",
                "0.7,0.85,1.0",
                "--primary-lambda",
                "0.85",
                "--dry-run",
                "--scratch-dir",
                str(tmp_path / "scratch"),
            ]
        )
        assert rc_s == 0
        arm_s_out = json.loads(capsys.readouterr().out)
        assert arm_s_out["mode"] == "pilot-arm"
        assert arm_s_out["arm"] == "S"
        assert arm_s_out["base_frontier_profiles"] == ["P0", "P1", "P1_think"]
        assert arm_s_out["min_disk_gb"] == 220.0
        assert arm_s_out["lambdas"] == [0.7, 0.85, 1.0]
        assert arm_s_out["effective_batch_size"] == 16
        assert arm_s_out["script_ast_valid"] is True

        # 3. pilot-arm H --dry-run paired with --arm-s-results-gdrive-id
        rc_h = cte.main(
            [
                "--mode",
                "pilot-arm",
                "--arm",
                "H",
                "--run-id",
                "arm_h_dry_01",
                "--spatial-train-gdrive-id",
                "drive_spatial_train_id",
                "--real-anchor-gdrive-id",
                "drive_hb_lm_anchor_id",
                "--real-val-gdrive-id",
                "drive_tless_val_id",
                "--arm-s-results-gdrive-id",
                "drive_arm_s_res_id",
                "--dry-run",
                "--scratch-dir",
                str(tmp_path / "scratch"),
            ]
        )
        assert rc_h == 0
        arm_h_out = json.loads(capsys.readouterr().out)
        assert arm_h_out["arm"] == "H"
        assert arm_h_out["paired_arm_h_gate_ready"] is True
        assert arm_h_out["script_ast_valid"] is True

        # 4. --skip-eval explicitly permits omitting --real-val-* for training-only smoke
        rc_smoke = cte.main(
            [
                "--mode",
                "pilot-arm",
                "--arm",
                "S",
                "--spatial-train-gdrive-id",
                "drive_spatial_train_id",
                "--skip-eval",
                "--dry-run",
            ]
        )
        assert rc_smoke == 0
        capsys.readouterr()

        # 5. Offline --mode pilot-gate --dry-run with full 3-point Base frontier + Arm S + Arm H
        rc_gate = cte.main(
            [
                "--mode",
                "pilot-gate",
                "--run-id",
                "gate_dry_01",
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
        cmd_str = " ".join(gate_out["command"])
        assert "--v5-pilot-gate" in cmd_str
        assert "--arm-s-synth-json" in cmd_str
        assert "--arm-h-synth-json" in cmd_str
        assert "09_eval_base_P1_think_real_val.json" in cmd_str

    # Fail-closed checks: missing spatial-train, missing real-val when eval enabled, missing Arm H real-anchor
    with pytest.raises(ValueError, match="requires --spatial-train-path or --spatial-train-gdrive-id"):
        cte.main(["--mode", "pilot-arm", "--arm", "S", "--dry-run"])

    with pytest.raises(ValueError, match="requires --real-val-path or --real-val-gdrive-id"):
        cte.main(["--mode", "pilot-arm", "--arm", "S", "--spatial-train-gdrive-id", "sid", "--dry-run"])

    with pytest.raises(ValueError, match="--arm H requires --real-anchor-path or --real-anchor-gdrive-id"):
        cte.main(
            [
                "--mode",
                "pilot-arm",
                "--arm",
                "H",
                "--spatial-train-gdrive-id",
                "sid",
                "--real-val-gdrive-id",
                "rid",
                "--dry-run",
            ]
        )

    with pytest.raises(FileNotFoundError, match="does not exist"):
        cte.main(
            [
                "--mode",
                "pilot-arm",
                "--arm",
                "S",
                "--spatial-train-path",
                str(tmp_path / "nonexistent.tar.gz"),
                "--real-val-gdrive-id",
                "rid",
                "--dry-run",
            ]
        )


def test_remote_scripts_ast_parse_3point_base_frontier_disk_guard_and_safety_invariants() -> None:
    probe_src = cte.build_remote_probe_gpu_script(min_vram_gb=75.0, min_disk_gb=165.0, check_halo_install=True)
    ast.parse(probe_src, filename="probe_gpu_remote.py")
    assert "import shutil" in probe_src
    assert "stderr=sys.stderr" not in probe_src
    assert cte.COLAB_PROBE_MARKER in probe_src
    assert cte.PYTORCH_CU130_INDEX_URL in probe_src
    assert "py_ge_312" in probe_src
    assert "halo_install_ok" in probe_src
    assert '"min_disk_gb": 165.0' in probe_src

    spec = {
        "run_id": "test_ast_run",
        "arm": "H",
        "model_id": cte.PINNED_MODEL_ID,
        "revision": cte.PINNED_REVISION,
        "expected_soft_tokens": 560,
        "p1_think_soft_tokens": 1120,
        "base_profiles": ["P0", "P1", "P1_think"],
        "sft_config_relpath": cte.SFT_CONFIG_RELPATH,
        "whitehalo_spec": cte.WHITEHALO_PIN,
        "pytorch_index_url": cte.PYTORCH_CU130_INDEX_URL,
        "remote_workspace": "/content/workspace",
        "remote_bundle_tar": "/content/gemma_trace_bundle.tar.gz",
        "remote_work_root": "/content/v5_pilot_run",
        "remote_model_560": "/tmp/gemma-4-26B-A4B-it-560",
        "remote_output_tar": "/content/test_ast_run_arm_H_artifacts.tar.gz",
        "remote_adapter_tar": "/content/test_ast_run_arm_H_adapter_early.tar.gz",
        "min_vram_gb": 75.0,
        "min_disk_gb": 165.0,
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
        "skip_pip_bootstrap": False,
        "reuse_base_synth_val": False,
        "inputs": {
            "spatial_train_remote": "",
            "spatial_train_gdrive_id": "id_spatial",
            "synth_val_remote": "",
            "synth_val_gdrive_id": "id_synth_val",
            "real_anchor_remote": "",
            "real_anchor_gdrive_id": "id_real_anchor",
            "real_val_remote": "",
            "real_val_gdrive_id": "id_real_val",
            "vqa_ocr_remote": "",
            "vqa_ocr_gdrive_id": "",
            "clean_vqa_remote": "",
            "clean_vqa_gdrive_id": "",
            "replay_jsonl_remote": "",
            "replay_jsonl_gdrive_id": "",
            "general_check_remote": "",
            "general_check_gdrive_id": "",
            "reuse_base_remote": "",
            "reuse_base_gdrive_id": "",
            "arm_s_results_remote": "",
            "arm_s_results_gdrive_id": "",
        },
        "marker": cte.COLAB_PILOT_MARKER,
    }
    pilot_src = cte.build_remote_pilot_arm_script(spec)
    parsed = ast.parse(pilot_src, filename="pilot_arm_remote.py")

    # Verify nested inline Python scripts (`preflight_py` and `merge_py`) ALSO compile cleanly via ast.parse!
    nested_found: dict[str, str] = {}
    for node in ast.walk(parsed):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            target_name = node.targets[0].id
            if target_name in ("preflight_py", "merge_py") and isinstance(node.value, ast.Constant):
                assert isinstance(node.value.value, str)
                nested_found[target_name] = node.value.value
    assert set(nested_found) == {"preflight_py", "merge_py"}
    for name, src in nested_found.items():
        ast.parse(src, filename=f"{name}.py")

    # Verify all Gate-2 critical invariants exist inside generated remote script
    for required_snippet in (
        "import shutil",
        "sys.modules.pop(mod_name, None)",
        'content_free_gb < float(SPEC["min_disk_gb"])',
        "00_bootstrap_pip_fallback.log",
        "general_check_150_canonical.jsonl",
        "_general_check_item_signature",
        "gemma_trace/scripts/verify_splits.py",
        r"language_model\.layers\.\d+\.self_attn",
        "audio_encoder",
        "early_adapter_archive",
        "_deduplicate_merged_shards",
        'if prof == "P1_think":',
        "--override-soft-tokens",
        "09_eval_base_{prof}_synth_val.json",
        "09_eval_base_{prof}_synthdev300.json",
        "select_best_wise_ft_candidate",
        "wrap_standalone_arm_h_gate_report",
        "extract_primary_lambda_comparison",
        "validate_staged_jsonl_images",
        "gdown.download(id=",
        "best_arm_{arm}_synth_val.json",
        "awaiting_arm_s",
        "--arm-h-synth-json",
        "_sanitize_log_file",
        "shutil.rmtree(lam_dir)",
    ):
        assert required_snippet in pilot_src, f"Missing required snippet in remote pilot script: {required_snippet!r}"
    assert '"--id"' not in pilot_src
    assert "stderr=sys.stderr" not in pilot_src


def test_gpu_fallback_vram_guard_persistent_config_and_reuse_session_teardown() -> None:
    calls: list[tuple[list[str], str | None]] = []

    def fake_run_cmd(
        colab_args: list[str],
        *,
        config_path: str | None = None,
        timeout_sec: float | None = None,
        check: bool = True,
        stream_output: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        calls.append((list(colab_args), config_path))
        if colab_args[0] == "new":
            gpu = colab_args[colab_args.index("--gpu") + 1]
            if gpu == "H100":
                raise RuntimeError("Colab CLI exited 1: 503 Service Unavailable - H100 capacity exhausted")
            if gpu in ("A100", "G4"):
                return subprocess.CompletedProcess(colab_args, 0, stdout=f"allocated {gpu}", stderr="")
        return subprocess.CompletedProcess(colab_args, 0, stdout="", stderr="")

    def fake_probe_vram(sess: cte.ColabSession) -> float:
        # Simulate Colab silently downgrading A100 tier to a 24 GB GPU -> must stop and fall back to G4!
        return 24.0 if sess.gpu == "A100" else 96.0

    client = cte.ColabCLIClient(use_wsl=False)
    with (
        mock.patch.object(client, "run_cmd", side_effect=fake_run_cmd),
        mock.patch("gemma_trace.factory.colab_render_farm.time.sleep"),
    ):
        # 1. H100 (503) -> A100 (24 GB < 75 GB, stopped!) -> G4 (96 GB >= 75 GB, allocated & stopped on exit)
        with cte.open_colab_gpu_session_with_fallback(
            client,
            run_id="vram_fallback_01",
            gpu_order=("H100", "A100", "G4"),
            min_vram_gb=75.0,
            probe_vram_fn=fake_probe_vram,
            provision_retries=1,
            provision_backoff_sec=0.0,
        ) as (sess, allocated_gpu, attempts):
            assert allocated_gpu == "G4"
            assert [a["gpu"] for a in attempts] == ["H100", "A100", "G4"]
            assert [a["status"] for a in attempts] == ["failed", "undersized_vram", "allocated"]
            g4_session = sess.session_name

        # Persistent isolated config dir under existing ~/.config/colab-cli/ (NEVER /tmp/)
        for _args, cfg in calls:
            assert cfg is not None
            assert "/.config/colab-cli/colab_cfg_" in cfg
            assert not cfg.startswith("/tmp/")

        stopped = [args[2] for args, _ in calls if args[:2] == ["stop", "-s"]]
        assert g4_session in stopped
        assert any("a100" in s for s in stopped), "Undersized A100 VM MUST be stopped before falling back to G4"

        # 2. --reuse-session with keep_on_exit=False MUST call `colab stop` on exit (never leak VM!)
        calls.clear()
        with cte.open_colab_gpu_session_with_fallback(
            client,
            run_id="reuse_stop_02",
            reuse_existing_session="prewarmed-h100",
            keep_on_exit=False,
        ) as (reused_sess, reused_gpu, _att):
            assert reused_gpu == "reused"
            assert reused_sess.session_name == "prewarmed-h100"
        assert any(args == ["stop", "-s", "prewarmed-h100"] for args, _ in calls)

        # 3. --reuse-session with keep_on_exit=True keeps VM running
        calls.clear()
        with cte.open_colab_gpu_session_with_fallback(
            client,
            run_id="reuse_keep_03",
            reuse_existing_session="prewarmed-h100",
            keep_on_exit=True,
        ):
            pass
        assert not any(args[:2] == ["stop", "-s"] for args, _ in calls)

        # 4. Exception inside active session MUST still execute `colab stop` in finally!
        calls.clear()
        with (
            pytest.raises(RuntimeError, match="remote training exploded"),
            cte.open_colab_gpu_session_with_fallback(
                client,
                run_id="fallback_exc_04",
                gpu_order=("G4",),
                provision_retries=1,
                provision_backoff_sec=0.0,
            ) as (sess2, gpu2, _attempts2),
        ):
            assert gpu2 == "G4"
            exc_session_name = sess2.session_name
            raise RuntimeError("remote training exploded")
        assert any(args == ["stop", "-s", exc_session_name] for args, _ in calls)

    # 5. All 3 GPU tiers unavailable -> informative RuntimeError listing every attempted tier
    def all_503(*_a: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
        if _a and _a[0][0] == "stop":
            return subprocess.CompletedProcess(_a[0], 0, stdout="", stderr="")
        raise RuntimeError("503 Service Unavailable: no backend capacity")

    with (
        mock.patch.object(client, "run_cmd", side_effect=all_503),
        mock.patch("gemma_trace.factory.colab_render_farm.time.sleep"),
        pytest.raises(RuntimeError, match="All Colab GPU tiers failed.*H100, A100, G4"),
        cte.open_colab_gpu_session_with_fallback(
            client,
            run_id="all_fail_05",
            gpu_order=("H100", "A100", "G4"),
            provision_retries=1,
            provision_backoff_sec=0.0,
        ),
    ):
        pass


def test_early_adapter_rescue_download_on_late_eval_failure(tmp_path: Path) -> None:
    downloaded: list[tuple[str, Path]] = []

    class _CrashingLateSession:
        session_name = "gt-arms-rescue"

        def upload(self, local_path: str | Path, remote_path: str, *, timeout_sec: float = 600.0) -> None:
            pass

        def exec_file(
            self, local_script: str | Path, *, timeout_sec: float = 3600.0, env: dict[str, str] | None = None
        ) -> str:
            raise RuntimeError("Eval stage crashed after SFT + adapter-check already finished")

        def download(self, remote_path: str, local_path: str | Path, *, timeout_sec: float = 900.0) -> None:
            dst = Path(local_path)
            downloaded.append((remote_path, dst))
            _make_dummy_artifact_tar(dst, "rescue_run")

    @contextmanager
    def _fake_ctx(*_a: Any, **_kw: Any):
        yield _CrashingLateSession(), "H100", [{"gpu": "H100", "status": "allocated"}]

    client = cte.ColabCLIClient(use_wsl=False)
    out_dir = tmp_path / "out"
    scratch_dir = tmp_path / "scratch"
    args = cte.parse_args(
        [
            "--mode",
            "pilot-arm",
            "--arm",
            "S",
            "--run-id",
            "rescue_run",
            "--spatial-train-gdrive-id",
            "sp_id",
            "--real-val-gdrive-id",
            "rv_id",
            "--output-dir",
            str(out_dir),
            "--scratch-dir",
            str(scratch_dir),
        ]
    )
    with (
        mock.patch.object(cte, "open_colab_gpu_session_with_fallback", side_effect=_fake_ctx),
        pytest.raises(RuntimeError, match="Eval stage crashed"),
    ):
        cte.run_pilot_arm_mode(args, client=client, repo_root=REPO_ROOT, scratch_dir=scratch_dir)

    assert len(downloaded) == 1
    assert downloaded[0][0].endswith("_adapter_early.tar.gz")
    assert downloaded[0][1].exists()
    assert downloaded[0][1].name == "rescue_run_arm_S_adapter_early_rescued.tar.gz"


def test_drive_upload_error_preserves_local_tar_and_success_cleans_up(tmp_path: Path) -> None:
    class _FakeSession:
        def __init__(self, run_id: str) -> None:
            self.session_name = f"gt-arms-{run_id}"
            self.run_id = run_id

        def upload(self, local_path: str | Path, remote_path: str, *, timeout_sec: float = 600.0) -> None:
            pass

        def exec_file(
            self, local_script: str | Path, *, timeout_sec: float = 3600.0, env: dict[str, str] | None = None
        ) -> str:
            ast.parse(Path(local_script).read_text(encoding="utf-8"))
            payload = {"status": "completed", "run_id": self.run_id, "arm": "S"}
            return f"{cte.COLAB_PILOT_MARKER}{json.dumps(payload)}\n"

        def download(self, remote_path: str, local_path: str | Path, *, timeout_sec: float = 900.0) -> None:
            _make_dummy_artifact_tar(Path(local_path), self.run_id)

    def _make_fake_ctx(run_id: str):
        @contextmanager
        def _ctx(*_a: Any, **_kw: Any):
            yield _FakeSession(run_id), "H100", [{"gpu": "H100", "status": "allocated"}]

        return _ctx

    client = cte.ColabCLIClient(use_wsl=False)
    out_dir = tmp_path / "outputs"
    scratch_dir = tmp_path / "scratch"

    # Case 1: Drive upload FAILS with --cleanup-local-tar -> local tarball MUST remain intact on disk!
    args_fail = cte.parse_args(
        [
            "--mode",
            "pilot-arm",
            "--arm",
            "S",
            "--run-id",
            "drive_fail_run",
            "--spatial-train-gdrive-id",
            "sp_id",
            "--real-val-gdrive-id",
            "rv_id",
            "--output-dir",
            str(out_dir),
            "--scratch-dir",
            str(scratch_dir),
            "--upload-drive",
            "--cleanup-local-tar",
        ]
    )
    with (
        mock.patch.object(cte, "open_colab_gpu_session_with_fallback", side_effect=_make_fake_ctx("drive_fail_run")),
        mock.patch.object(cte, "upload_file_to_gdrive", side_effect=RuntimeError("403 rateLimitExceeded")),
        pytest.raises(RuntimeError, match="403 rateLimitExceeded"),
    ):
        cte.run_pilot_arm_mode(args_fail, client=client, repo_root=REPO_ROOT, scratch_dir=scratch_dir)

    preserved_tar = out_dir / "drive_fail_run_arm_S_artifacts.tar.gz"
    assert preserved_tar.exists(), "Local tarball MUST be preserved when Google Drive upload fails!"
    assert preserved_tar.stat().st_size > 0

    # Case 2: Drive upload SUCCEEDS with --cleanup-local-tar -> local tarball deleted AFTER upload!
    args_ok = cte.parse_args(
        [
            "--mode",
            "pilot-arm",
            "--arm",
            "S",
            "--run-id",
            "drive_ok_run",
            "--spatial-train-gdrive-id",
            "sp_id",
            "--real-val-gdrive-id",
            "rv_id",
            "--output-dir",
            str(out_dir),
            "--scratch-dir",
            str(scratch_dir),
            "--upload-drive",
            "--cleanup-local-tar",
        ]
    )
    with (
        mock.patch.object(cte, "open_colab_gpu_session_with_fallback", side_effect=_make_fake_ctx("drive_ok_run")),
        mock.patch.object(
            cte,
            "upload_file_to_gdrive",
            return_value={"file": "drive_ok_run_arm_S_artifacts.tar.gz", "drive_id": "drv_12345", "bytes": 420},
        ),
    ):
        res_ok = cte.run_pilot_arm_mode(args_ok, client=client, repo_root=REPO_ROOT, scratch_dir=scratch_dir)

    assert not (out_dir / "drive_ok_run_arm_S_artifacts.tar.gz").exists()
    assert res_ok["local_tar_deleted_after_upload"] is True
    assert res_ok["drive_upload"]["drive_id"] == "drv_12345"

    # Case 3: Drive upload SUCCEEDS WITHOUT --cleanup-local-tar -> local tarball kept!
    args_keep = cte.parse_args(
        [
            "--mode",
            "pilot-arm",
            "--arm",
            "S",
            "--run-id",
            "drive_keep_run",
            "--spatial-train-gdrive-id",
            "sp_id",
            "--real-val-gdrive-id",
            "rv_id",
            "--output-dir",
            str(out_dir),
            "--scratch-dir",
            str(scratch_dir),
            "--upload-drive",
        ]
    )
    with (
        mock.patch.object(cte, "open_colab_gpu_session_with_fallback", side_effect=_make_fake_ctx("drive_keep_run")),
        mock.patch.object(
            cte,
            "upload_file_to_gdrive",
            return_value={"file": "drive_keep_run_arm_S_artifacts.tar.gz", "drive_id": "drv_99999", "bytes": 420},
        ),
    ):
        res_keep = cte.run_pilot_arm_mode(args_keep, client=client, repo_root=REPO_ROOT, scratch_dir=scratch_dir)

    assert (out_dir / "drive_keep_run_arm_S_artifacts.tar.gz").exists()
    assert res_keep["local_tar_deleted_after_upload"] is False


def test_trainable_param_strict_lm_only_lora_guard_rejects_audio_encoder_and_vision() -> None:
    valid_lm_params = [
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.default.weight",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.default.weight",
        "base_model.model.model.language_model.layers.0.self_attn.k_proj.lora_A.default.weight",
        "base_model.model.model.language_model.layers.0.self_attn.v_proj.lora_B.default.weight",
        "model.language_model.layers.29.self_attn.o_proj.lora_A.weight",
        "model.language_model.layers.29.self_attn.o_proj.lora_B.weight",
    ]
    verdict = cte.validate_trainable_parameter_names(valid_lm_params)
    assert verdict["passed"] is True
    assert verdict["trainable_param_count"] == len(valid_lm_params)
    assert verdict["forbidden_hits"] == []
    assert verdict["adapted_projections"] == ["k_proj", "o_proj", "q_proj", "v_proj"]

    forbidden_cases = [
        "model.audio_encoder.layers.0.self_attn.q_proj.lora_A.default.weight",
        "base_model.model.model.vision_tower.encoder.layers.0.self_attn.q_proj.lora_A.default.weight",
        "model.embed_vision.patch_embedding.weight",
        "model.multi_modal_projector.linear.lora_A.weight",
        "model.mm_projector.q_proj.lora_A.weight",
        "model.vision_model.encoder.q_proj.lora_A.weight",
        "model.visual.blocks.0.attn.q_proj.lora_A.weight",
        "model.audio_tower.layers.0.self_attn.q_proj.lora_A.weight",
        "model.embed_audio.weight",
        "model.media_wrapper.proj.q_proj.lora_A.weight",
        "model.siglip.encoder.layers.0.q_proj.lora_A.weight",
    ]
    for bad_param in forbidden_cases:
        with pytest.raises(ValueError, match="vision-freeze guard FAILED"):
            cte.validate_trainable_parameter_names([*valid_lm_params, bad_param])

    # Reject non-language-model encoder attention, MLP LoRA, unfrozen base weights, and empty list
    for scope_bad in (
        "model.encoder.layers.0.self_attn.q_proj.lora_A.default.weight",
        "model.language_model.layers.0.mlp.gate_proj.lora_A.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
    ):
        with pytest.raises(ValueError, match="scope guard FAILED"):
            cte.validate_trainable_parameter_names([*valid_lm_params, scope_bad])

    with pytest.raises(ValueError, match="empty"):
        cte.validate_trainable_parameter_names([])


def test_select_best_wise_ft_candidate_arm_s_and_arm_h_and_offline_pilot_gate(tmp_path: Path) -> None:
    # Arm S delegates to run_pilot_2k_modal.select_best_wise_ft_lambda
    arm_s_reports = {
        "0.7": {
            "schema_version": "v5-pilot-gate",
            "decision": "HOLD",
            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 81.0},
            "arm_s": {
                "gate2_passed": False,
                "beats_base_real": True,
                "general_5axis_ok": True,
                "real_t2_t3_scene_macro_pct": 66.0,
            },
        },
        "0.85": {
            "schema_version": "v5-pilot-gate",
            "decision": "ARM_S",
            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 84.5},
            "arm_s": {
                "gate2_passed": True,
                "beats_base_real": True,
                "general_5axis_ok": True,
                "real_t2_t3_scene_macro_pct": 74.2,
            },
        },
    }
    assert cte.select_best_wise_ft_candidate(arm_s_reports, arm="S") == "0.85"

    # Paired Arm H ranks strictly on arm_h metrics (NOT arm_s!)
    arm_h_paired = {
        "0.7": {
            "schema_version": "v5-pilot-gate",
            "decision": "ARM_S",
            "gate1_synth_val": {"arm_s_pct": 84.5, "arm_h_pct": 80.0},
            "arm_h": {
                "gate2_passed": False,
                "beats_base_real": False,
                "general_5axis_ok": True,
                "real_t2_t3_scene_macro_pct": 68.0,
            },
        },
        "0.85": {
            "schema_version": "v5-pilot-gate",
            "decision": "ARM_H",
            "gate1_synth_val": {"arm_s_pct": 84.5, "arm_h_pct": 85.0},
            "arm_h": {
                "gate2_passed": True,
                "beats_base_real": True,
                "general_5axis_ok": True,
                "real_t2_t3_scene_macro_pct": 79.1,
            },
        },
    }
    assert cte.select_best_wise_ft_candidate(arm_h_paired, arm="H") == "0.85"

    # Standalone Arm H (awaiting Arm S) ranks on real_macro + general_5axis_ok + synth_acc
    arm_h_standalone = {
        "0.7": {
            "pilot_gate_status": "awaiting_arm_s",
            "general_5axis_ok": True,
            "real_macro_pct": 70.0,
            "synth_acc_pct": 82.0,
        },
        "0.85": {
            "pilot_gate_status": "awaiting_arm_s",
            "general_5axis_ok": True,
            "real_macro_pct": 76.5,
            "synth_acc_pct": 83.0,
        },
    }
    assert cte.select_best_wise_ft_candidate(arm_h_standalone, arm="H") == "0.85"

    # Offline --mode pilot-gate execution path invokes eval_trace.py --v5-pilot-gate cleanly
    base_dir, arm_s_dir, arm_h_dir = _make_dummy_gate_dirs(tmp_path)
    out_dir = tmp_path / "gate_exec_out"
    seen_cmd: list[str] = []

    def _fake_gate_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        seen_cmd.extend(cmd)
        out_idx = cmd.index("--output-json") + 1
        Path(cmd[out_idx]).write_text(
            json.dumps({"decision": "ARM_H", "schema_version": "v5-pilot-gate"}), encoding="utf-8"
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="{}", stderr="")

    args = cte.parse_args(
        [
            "--mode",
            "pilot-gate",
            "--run-id",
            "gate_exec_01",
            "--base-results-dir",
            str(base_dir),
            "--arm-s-results-dir",
            str(arm_s_dir),
            "--arm-h-results-dir",
            str(arm_h_dir),
            "--output-dir",
            str(out_dir),
        ]
    )
    with mock.patch("subprocess.run", side_effect=_fake_gate_run):
        res = cte.run_pilot_gate_mode(args, repo_root=REPO_ROOT)

    assert res["gate_result"]["decision"] == "ARM_H"
    assert "--v5-pilot-gate" in seen_cmd
    assert "--arm-s-synth-json" in seen_cmd
    assert "--arm-h-synth-json" in seen_cmd
    assert any("P1_think" in tok for tok in seen_cmd)


def test_hf_token_redaction_cli_and_log_text_and_shell_free_wsl() -> None:
    secret = "hf_SUPER_SECRET_TOKEN_DO_NOT_LEAK_987654"
    redacted = cte._redact_cli_args(
        ["exec", "-s", "s1", "--env", f"HF_TOKEN={secret}", f"--env=HUGGING_FACE_HUB_TOKEN={secret}"]
    )
    assert secret not in " ".join(redacted)
    assert "HF_TOKEN=<REDACTED>" in redacted
    assert "--env=HUGGING_FACE_HUB_TOKEN=<REDACTED>" in redacted

    # Log text redaction helper
    dirty_log = f"Downloading model with HF_TOKEN={secret} failed (Bearer {secret})"
    clean_log = cte.redact_secrets_in_text(dirty_log, [secret])
    assert secret not in clean_log
    assert clean_log.count("<REDACTED_SECRET>") == 2

    # Shell-free WSL command builder must use `wsl -d ... --exec /usr/bin/env ...` (never sh -c / bash -c)
    wsl_cmd = cte.build_colab_wsl_command(["usage"], use_wsl=True)
    assert wsl_cmd[:4] == ["wsl", "-d", cte.DEFAULT_WSL_DISTRO, "--exec"]
    assert "sh" not in wsl_cmd and "bash" not in wsl_cmd

    client = cte.ColabCLIClient(use_wsl=False)

    def _raise_timeout(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=10.0)

    with (
        mock.patch("subprocess.run", side_effect=_raise_timeout),
        pytest.raises(subprocess.TimeoutExpired) as exc_info,
    ):
        client.run_cmd(["exec", "-s", "s1", "--env", f"HF_TOKEN={secret}"], timeout_sec=10.0)
    assert secret not in " ".join(str(x) for x in exc_info.value.cmd)
    assert "HF_TOKEN=<REDACTED>" in [str(x) for x in exc_info.value.cmd]

    with (
        mock.patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(["colab"], 1, stdout="", stderr="failed"),
        ),
        pytest.raises(RuntimeError) as err_info,
    ):
        client.run_cmd(["exec", "-s", "s1", "--env", f"HF_TOKEN={secret}"])
    assert secret not in str(err_info.value)
    assert "HF_TOKEN=<REDACTED>" in str(err_info.value)


def test_pack_train_workspace_bundle_includes_halo_and_medium_helpers(tmp_path: Path) -> None:
    # 1. Workspace bundle includes gemma_trace/, halo/**/*.py, and Halo SFT/merge scripts
    out_tar = tmp_path / "workspace_bundle.tar.gz"
    meta = cte.pack_train_workspace_bundle(REPO_ROOT, out_tar)
    assert out_tar.exists()
    assert meta["halo_file_count"] > 100
    assert meta["bytes"] < 4 * 1024 * 1024
    with tarfile.open(out_tar, mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "gemma_trace/train/colab_train_eval.py" in names
    assert "gemma_trace/configs/v45_lean_pilot2k_sft.yaml" in names
    assert "halo/cli.py" in names
    assert "halo/checkpoint/tools/adapter_merge.py" in names
    assert "scripts/training/sft.py" in names
    assert "scripts/after_training/merge_peft_adapters.py" in names

    # 2. Collision-free lambda tags
    assert cte.format_lambda_tag(0.7) == "0p7"
    assert cte.format_lambda_tag(0.85) == "0p85"
    assert cte.format_lambda_tag(0.851) == "0p851"
    assert cte.format_lambda_tag(0.85) != cte.format_lambda_tag(0.851)
    assert cte.format_lambda_tag(1.0) == "1p0"

    # 3. _find_jsonl_in_dir / select_jsonl_in_dir ignores larger certificates/manifests/diags
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    (shard_dir / "shard_000_certificates.jsonl").write_text("x" * 10000 + "\n", encoding="utf-8")
    (shard_dir / "shard_000_manifest.jsonl").write_text("y" * 8000 + "\n", encoding="utf-8")
    (shard_dir / "shard_000_diag.jsonl").write_text("z" * 6000 + "\n", encoding="utf-8")
    (shard_dir / "shard_000_records.jsonl").write_text('{"id": "r1"}\n', encoding="utf-8")
    picked = cte.select_jsonl_in_dir(shard_dir)
    assert picked.name == "shard_000_records.jsonl"

    # 4. GPU order & lambda parsers
    assert cte.parse_gpu_fallback_order("h100, a100, g4, H100") == ("H100", "A100", "G4")
    with pytest.raises(ValueError, match="Unsupported GPU tier"):
        cte.parse_gpu_fallback_order("B200")

    assert cte.parse_wise_ft_lambdas("0.7,1.0", primary=0.85) == (0.7, 0.85, 1.0)
    with pytest.raises(ValueError, match="WiSE-FT lambda"):
        cte.parse_wise_ft_lambdas("0.0,0.85")


def _make_5axis_general_check(
    *,
    if_acc: float = 90.0,
    knowledge: float = 90.0,
    math: float = 90.0,
    tool_calls: float = 90.0,
    vqa_ocr: float = 90.0,
) -> dict[str, Any]:
    axes = {
        "if": {"accuracy_pct": if_acc},
        "knowledge": {"accuracy_pct": knowledge},
        "math": {"accuracy_pct": math},
        "tool_calls": {"accuracy_pct": tool_calls},
        "vqa_ocr": {"accuracy_pct": vqa_ocr},
    }
    mean_acc = round(sum(v["accuracy_pct"] for v in axes.values()) / 5.0, 2)
    return {"axes": axes, "mean_accuracy_pct": mean_acc}


def test_standalone_arm_h_real_eval_trace_metrics_and_5axis_max_drop_gate() -> None:
    """Verify standalone Arm H uses real `eval_trace` keys & `compute_general_check_deltas` 5-axis gate."""
    base_gen = _make_5axis_general_check()

    # 1. lam=0.7: passes 5-axis gate cleanly, moderate real_macro=72.0
    cand_07 = cte.build_standalone_arm_h_candidate(
        base_gen,
        _make_5axis_general_check(),
        {
            "per_seed_metrics": {
                "42": {"t2_t3_scene_macro_pct": 81.0, "cf_bundle_acc_pct": 70.0, "item_accuracy": 82.0}
            }
        },
        {
            "per_seed_metrics": {
                "42": {"t2_t3_scene_macro_pct": 72.0, "cf_bundle_acc_pct": 65.0, "item_accuracy": 74.0}
            }
        },
    )
    assert cand_07["general_5axis_ok"] is True
    assert cand_07["real_macro_pct"] == 72.0
    assert cand_07["real_cf_bundle_pct"] == 65.0
    assert cand_07["synth_acc_pct"] == 81.0

    # 2. lam=0.85: passes 5-axis gate (mean drop 0.8pp <= 3.0, max axis drop 2.0pp <= 5.0), strong real_macro=81.5
    cand_085 = cte.build_standalone_arm_h_candidate(
        base_gen,
        _make_5axis_general_check(knowledge=88.0, vqa_ocr=88.0),
        {
            "per_seed_metrics": {
                "42": {"t2_t3_scene_macro_pct": 85.0, "cf_bundle_acc_pct": 76.0, "item_accuracy": 86.0}
            }
        },
        {
            "per_seed_metrics": {
                "42": {"t2_t3_scene_macro_pct": 81.5, "cf_bundle_acc_pct": 74.0, "item_accuracy": 82.5}
            }
        },
    )
    assert cand_085["general_5axis_ok"] is True
    assert cand_085["general_mean_drop_pp"] == pytest.approx(0.8, abs=1e-2)
    assert cand_085["general_max_axis_drop_pp"] == pytest.approx(2.0, abs=1e-2)

    # 3. lam=1.0: higher real_macro=84.0 and mean drop ONLY 1.2pp (<= 3.0), BUT vqa_ocr drops 6.0pp (> 5.0)!
    # MUST fail 5-axis gate via real compute_general_check_deltas and lose to lam=0.85!
    cand_10 = cte.build_standalone_arm_h_candidate(
        base_gen,
        _make_5axis_general_check(vqa_ocr=84.0),
        {
            "per_seed_metrics": {
                "42": {"t2_t3_scene_macro_pct": 87.0, "cf_bundle_acc_pct": 80.0, "item_accuracy": 88.0}
            }
        },
        {
            "per_seed_metrics": {
                "42": {"t2_t3_scene_macro_pct": 84.0, "cf_bundle_acc_pct": 79.0, "item_accuracy": 85.0}
            }
        },
    )
    assert cand_10["general_5axis_ok"] is False
    assert cand_10["general_mean_drop_pp"] == pytest.approx(1.2, abs=1e-2)
    assert cand_10["general_max_axis_drop_pp"] == pytest.approx(6.0, abs=1e-2)

    best = cte.select_best_wise_ft_candidate({"0.7": cand_07, "0.85": cand_085, "1.0": cand_10}, arm="H")
    assert best == "0.85"

    # 4. Fallback to item_accuracy when t2_t3_scene_macro_pct is None/absent (already in percentage [0..100])
    cand_fallback = cte.build_standalone_arm_h_candidate(
        base_gen,
        _make_5axis_general_check(),
        {"per_seed_metrics": {"42": {"t2_t3_scene_macro_pct": None, "item_accuracy": 77.5}}},
        {"per_seed_metrics": {"42": {"item_accuracy": 68.5}, "123": {"item_accuracy": 71.5}}},
    )
    assert cand_fallback["real_macro_pct"] == 70.0
    assert cand_fallback["synth_acc_pct"] == 77.5

    # 5. Also confirm gdown 6.0 Python API (NOT removed `gdown --id`) & real standalone Arm H helper in Colab script
    pilot_src = cte.build_remote_pilot_arm_script(
        {
            "run_id": "gdown_chk",
            "arm": "S",
            "model_id": cte.PINNED_MODEL_ID,
            "revision": cte.PINNED_REVISION,
            "expected_soft_tokens": 560,
            "p1_think_soft_tokens": 1120,
            "base_profiles": ["P0", "P1", "P1_think"],
            "sft_config_relpath": cte.SFT_CONFIG_RELPATH,
            "whitehalo_spec": cte.WHITEHALO_PIN,
            "pytorch_index_url": cte.PYTORCH_CU130_INDEX_URL,
            "remote_workspace": "/content/workspace",
            "remote_bundle_tar": "/content/gemma_trace_bundle.tar.gz",
            "remote_work_root": "/content/v5_pilot_run",
            "remote_model_560": "/tmp/gemma-4-26B-A4B-it-560",
            "remote_output_tar": "/content/out.tar.gz",
            "remote_adapter_tar": "/content/early.tar.gz",
            "min_vram_gb": 75.0,
            "min_disk_gb": 165.0,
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
            "skip_pip_bootstrap": False,
            "reuse_base_synth_val": False,
            "inputs": {},
            "marker": cte.COLAB_PILOT_MARKER,
        }
    )
    assert "gdown.download(id=" in pilot_src
    assert '"--id"' not in pilot_src
    assert "wrap_standalone_arm_h_gate_report" in pilot_src
    assert "extract_primary_lambda_comparison" in pilot_src
    assert "validate_staged_jsonl_images" in pilot_src
    assert '"--max-length"' in pilot_src
    assert '"--phash-max-hamming"' in pilot_src
    assert "overall_acc_pct" not in pilot_src


def test_gate3_colab_arm_s_real_anchor_block_standalone_guardrails_and_staged_image_check(tmp_path: Path) -> None:
    """Verify Gate 3 Colab fixes: DEFAULT_MIN_DISK_GB==220, Arm S real-anchor rejection, standalone Arm H guardrails, & PIL check."""
    assert cte.DEFAULT_MIN_DISK_GB == 220.0
    assert cte.DEFAULT_PHASH_MAX_HAMMING == 8

    # 1. --arm S MUST fail closed if --real-anchor-gdrive-id or --real-anchor-path is supplied!
    with pytest.raises(ValueError, match="--arm S is pure synthetic and forbids --real-anchor"):
        cte.main(
            [
                "--mode",
                "pilot-arm",
                "--arm",
                "S",
                "--spatial-train-gdrive-id",
                "sp_id",
                "--real-anchor-gdrive-id",
                "hb_lm_id",
                "--real-val-gdrive-id",
                "rv_id",
                "--dry-run",
            ]
        )

    # 2. wrap_standalone_arm_h_gate_report enforces epistemic_ok (U+/F+/convex-hull), gate2, 5-axis & synth headroom
    #    and NEVER returns decision ARM_S or ARM_H without paired Arm S comparison!
    pass_raw = {
        "schema_version": "v5-pilot-gate",
        "decision": "ARM_S",
        "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 84.5},
        "arm_s": {
            "gate2_passed": True,
            "u_plus_ok": True,
            "f_plus_ok": True,
            "beats_base_convex_frontier": True,
            "general_5axis_ok": True,
            "beats_base_real": True,
            "real_t2_t3_scene_macro_pct": 78.2,
            "real_cf_bundle_acc_pct": 72.0,
        },
    }
    fail_u_plus_raw = {
        "schema_version": "v5-pilot-gate",
        "decision": "NEITHER",
        "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 89.0},
        "arm_s": {
            "gate2_passed": False,
            "u_plus_ok": False,
            "f_plus_ok": True,
            "beats_base_convex_frontier": True,
            "general_5axis_ok": True,
            "beats_base_real": True,
            "real_t2_t3_scene_macro_pct": 86.0,
            "real_cf_bundle_acc_pct": 80.0,
        },
    }
    wrapped_ok = cte.wrap_standalone_arm_h_gate_report(pass_raw)
    wrapped_fail = cte.wrap_standalone_arm_h_gate_report(fail_u_plus_raw)
    assert wrapped_ok["decision"] == "AWAITING_ARM_S"
    assert wrapped_ok["guardrails_passed"] is True
    assert cte.is_qualifying_wise_ft_candidate(wrapped_ok, arm="H") is True
    assert wrapped_fail["decision"] == "NO_QUALIFYING_CANDIDATE"
    assert wrapped_fail["epistemic_ok"] is False
    assert wrapped_fail["guardrails_passed"] is False
    assert cte.is_qualifying_wise_ft_candidate(wrapped_fail, arm="H") is False

    # Higher real_macro (86.0%) failing U+ epistemic guardrail MUST lose to passing 0.85 (78.2%) under diagnostic real_val_gate!
    assert (
        cte.select_best_wise_ft_candidate(
            {"0.85": wrapped_ok, "1.0": wrapped_fail}, arm="H", select_on="real_val_gate"
        )
        == "0.85"
    )
    # Default select_on="synth_val_only" (#289 HIGH #4) refuses to peek at T-LESS u_plus_ok/real_t2_t3_scene_macro_pct:
    assert cte.select_best_wise_ft_candidate({"0.85": wrapped_ok, "1.0": wrapped_fail}, arm="H") in ("0.85", "1.0")
    # Even when 1.0 has lower synth accuracy (80% vs 91%) and much higher T-LESS real macro (92% vs 70%),
    # default synth_val_only MUST choose 0.85 (zero T-LESS cherry-picking!), while failing general_5axis_ok loses.
    h_synth_hi = cte.wrap_standalone_arm_h_gate_report(
        {
            "schema_version": "v5-pilot-gate",
            "decision": "ARM_S",
            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 91.0},
            "arm_s": {
                "gate2_passed": False,
                "general_5axis_ok": True,
                "u_plus_ok": False,
                "f_plus_ok": True,
                "real_t2_t3_scene_macro_pct": 70.0,
            },
        }
    )
    h_real_hi = cte.wrap_standalone_arm_h_gate_report(
        {
            "schema_version": "v5-pilot-gate",
            "decision": "ARM_S",
            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 80.0},
            "arm_s": {
                "gate2_passed": True,
                "general_5axis_ok": True,
                "u_plus_ok": True,
                "f_plus_ok": True,
                "real_t2_t3_scene_macro_pct": 92.0,
            },
        }
    )
    h_gen_bad = cte.wrap_standalone_arm_h_gate_report(
        {
            "schema_version": "v5-pilot-gate",
            "decision": "NEITHER",
            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 99.0},
            "arm_s": {
                "gate2_passed": False,
                "general_5axis_ok": False,
                "u_plus_ok": True,
                "f_plus_ok": True,
                "real_t2_t3_scene_macro_pct": 95.0,
            },
        }
    )
    assert (
        cte.select_best_wise_ft_candidate({"0.85": h_synth_hi, "1.0": h_real_hi, "0.7": h_gen_bad}, arm="H") == "0.85"
    )
    assert (
        cte.select_best_wise_ft_candidate(
            {"0.85": h_synth_hi, "1.0": h_real_hi, "0.7": h_gen_bad}, arm="H", select_on="real_val_gate"
        )
        == "1.0"
    )

    # _verify_reused_eval_item_parity fails closed on stale/mismatched cached Base eval reports (#289)
    act_jsonl = tmp_path / "active_eval.jsonl"
    act_jsonl.write_text('{"id":"ev_1"}\n{"id":"ev_2"}\n', encoding="utf-8")
    good_rep = tmp_path / "good_rep.json"
    good_rep.write_text(json.dumps({"records": [{"id": "ev_1"}, {"id": "ev_2"}]}), encoding="utf-8")
    bad_rep = tmp_path / "bad_rep.json"
    bad_rep.write_text(json.dumps({"per_seed_records": {"42": [{"id": "ev_1"}, {"id": "ev_999"}]}}), encoding="utf-8")
    cte._verify_reused_eval_item_parity(good_rep, act_jsonl, "general_check")
    with pytest.raises(ValueError, match="Stale cached Base eval report"):
        cte._verify_reused_eval_item_parity(bad_rep, act_jsonl, "real_val_P1")

    # Mutually exclusive --include-p1-think-560 / --no-p1-think-560 flags + default select_on/preregistered_profile (#289)
    a_def = cte.parse_args(["--mode", "pilot-arm"])
    assert a_def.include_p1_think_560 is True
    assert a_def.select_on == "synth_val_only"
    assert a_def.preregistered_profile == "P1"
    assert cte.parse_args(["--mode", "pilot-arm", "--no-p1-think-560"]).include_p1_think_560 is False
    assert cte.parse_args(["--mode", "pilot-arm", "--include-p1-think-560"]).include_p1_think_560 is True
    with pytest.raises(SystemExit):
        cte.parse_args(["--mode", "pilot-arm", "--include-p1-think-560", "--no-p1-think-560"])

    # 3. extract_primary_lambda_comparison reports predeclared 0.85 matched P0/P1 profiles explicitly
    primary_cmp = cte.extract_primary_lambda_comparison(
        {
            "1.0": {"selected_prompt_profile": "P1", "v5_pilot_gate_P0_result": {"x": 1}},
            "0.85": {
                "selected_prompt_profile": "P1",
                "v5_pilot_gate_P0_result": {"profile": "P0", "decision": "AWAITING_ARM_S"},
                "v5_pilot_gate_P1_result": {"profile": "P1", "decision": "AWAITING_ARM_S"},
            },
        },
        primary_lambda=0.85,
    )
    assert primary_cmp["present"] is True
    assert primary_cmp["lambda_key"] == "0.85"
    assert set(primary_cmp["matched_profiles"]) == {"P0", "P1"}

    # 4. validate_staged_jsonl_images fails closed BEFORE SFT when an image is missing or corrupt!
    bad_jsonl = tmp_path / "missing_img.jsonl"
    bad_jsonl.write_text(json.dumps({"id": "m1", "images": ["images/does_not_exist.png"]}) + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="references missing image"):
        cte.validate_staged_jsonl_images([bad_jsonl])

    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not a real png")
    corrupt_jsonl = tmp_path / "corrupt_img.jsonl"
    corrupt_jsonl.write_text(json.dumps({"id": "c1", "images": [corrupt_img.name]}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="references unreadable image"):
        cte.validate_staged_jsonl_images([corrupt_jsonl])

    # 5. Matched 560-soft-token Base frontier manifest clearly separates matched vs 1120 high-res ceiling
    bm = cte.build_base_frontier_soft_token_manifest(("P0", "P1", "P1_think"))
    assert bm["ft_soft_tokens"] == 560
    assert bm["matched_560_profiles"] == ["P0", "P1", "P1_think_560"]
    assert bm["unmatched_high_res_profiles"] == ["P1_think"]
    assert bm["profiles"]["P1_think_560"]["matched_to_ft_budget"] is True
    assert bm["profiles"]["P1_think_560"]["override_soft_tokens"] is False
    assert bm["profiles"]["P1_think"]["matched_to_ft_budget"] is False
    assert bm["profiles"]["P1_think"]["soft_tokens"] == 1120


def test_open_colab_gpu_session_omits_high_mem_for_single_shape_gpus(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Colab G4 (96 GB) and H100 (80 GB) reject `--high-mem`, while A100 requires `--high-mem` for 80 GB."""
    recorded: list[tuple[str, bool]] = []

    class _FakeSession:
        def __init__(self, _client, *, session_name: str, gpu: str, high_mem: bool, **_kw):
            self.session_name = session_name
            self.gpu = gpu
            self.high_mem = high_mem
            recorded.append((gpu, high_mem))

        def __enter__(self):
            if self.gpu in ("A100", "G4"):
                raise RuntimeError("503 Service Unavailable")
            return self

        def __exit__(self, *_a):
            return None

    monkeypatch.setattr(cte, "ColabSession", _FakeSession)
    client = cte.ColabCLIClient(use_wsl=False)
    with cte.open_colab_gpu_session_with_fallback(
        client,
        run_id="hm_chk",
        session_prefix="tp",
        gpu_order=("A100", "G4", "H100"),
        high_mem=True,
        min_vram_gb=None,
        scratch_dir=tmp_path,
    ) as (sess, allocated_gpu, _attempts):
        assert allocated_gpu == "H100"
        assert sess.high_mem is False
    assert recorded == [("A100", True), ("G4", False), ("H100", False)]

    # Verify ColabSession itself omits `--high-mem` for single-shape GPUs (L4/G4/H100) and keeps it for A100,
    # and _filter_colab_update_chatter strips headless colab-cli 0.8.1 OS keyring warnings.
    crf = importlib.import_module("gemma_trace.factory.colab_render_farm")
    issued_cmds: list[list[str]] = []

    class _CaptureClient(crf.ColabCLIClient):
        def run_cmd(self, colab_args, **_kw):
            issued_cmds.append(list(colab_args))
            return subprocess.CompletedProcess(list(colab_args), 0, stdout="", stderr="")

    cap_client = _CaptureClient(use_wsl=False)
    for gpu_tier in ("A100", "G4", "H100", "L4"):
        s = crf.ColabSession(
            cap_client,
            session_name=f"hm_{gpu_tier.lower()}",
            gpu=gpu_tier,
            high_mem=True,
            config_path=str(tmp_path / f"{gpu_tier}.json"),
            keep_on_exit=True,
            provision_retries=1,
            provision_backoff_sec=0.0,
        )
        with s:
            pass
    assert ("--high-mem" in issued_cmds[0]) is True
    assert ("--high-mem" in issued_cmds[1]) is False
    assert ("--high-mem" in issued_cmds[2]) is False
    assert ("--high-mem" in issued_cmds[3]) is False

    noisy = (
        "Warning: Could not read the OAuth token from the OS keyring (No recommended backend).\n"
        "Warning: Could not save the OAuth token to the OS keyring (No recommended backend).\n"
        "Current balance: 547.08 compute units\n"
    )
    assert crf._filter_colab_update_chatter(noisy) == "Current balance: 547.08 compute units"

    # Verify _resolve_exec_env prefers stored CLI OAuth token over stale env HF_TOKEN (#281)
    hf_mod = importlib.import_module("gemma_trace.train.hf_jobs_train_eval")
    monkeypatch.setenv("HF_TOKEN", "hf_stale_readonly_env_tok_123456")
    monkeypatch.setattr(hf_mod, "_read_stored_hf_cli_token", lambda: "hf_oauth_stored_write_tok_987654")
    assert cte._resolve_exec_env("") == {"HF_TOKEN": "hf_oauth_stored_write_tok_987654"}
    assert cte._resolve_exec_env("hf_explicit_override_123456") == {"HF_TOKEN": "hf_explicit_override_123456"}
    monkeypatch.setattr(hf_mod, "_read_stored_hf_cli_token", lambda: "")
    assert cte._resolve_exec_env("") == {"HF_TOKEN": "hf_stale_readonly_env_tok_123456"}


def test_periodic_adapter_uploader_and_retry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Periodic LoRA uploader enforces private repo, adapter_config + JSON check, redaction, & stop() race guard."""
    v5_mod = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    th_mod = importlib.import_module("threading")
    sft_out = tmp_path / "sft_adapter"
    work_root = tmp_path / "work"
    model_560 = tmp_path / "model_560"
    for d in (sft_out, work_root, model_560):
        d.mkdir(parents=True)
    (model_560 / "processor_config.json").write_text('{"image_seq_length": 560}\n', encoding="utf-8")

    # Malformed repo ID must be rejected immediately via validate_private_repo_id().
    with pytest.raises(ValueError, match="Invalid HF private repo_id"):
        v5_mod._PeriodicAdapterUploader(
            sft_out=sft_out,
            work_root=work_root,
            model_560=model_560,
            repo_id="not-a-valid-repo-id",
            repo_type="dataset",
            repo_prefix="runs/v5_test",
            run_id="v5_test",
        )

    # Incomplete checkpoint (missing adapter_config.json & trainer_state.json) must be skipped.
    c40 = sft_out / "checkpoint-40"
    c40.mkdir()
    (c40 / "adapter_model.safetensors").write_bytes(b"weights-40")

    calls: list[tuple[str, bool]] = []
    fail_once = {"armed": True}
    custom_hub_tok = "custom_hub_secret_987654321"
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", custom_hub_tok)

    def _fake_upload(stage_dir: Path, *, repo_id: str, path_in_repo: str, repo_type: str, commit_message: str):
        assert repo_id == "BlackCat1337/gemma-trace-v5-private"
        assert repo_type == "dataset"
        assert commit_message
        has_proc = (stage_dir / "processor_config.json").is_file()
        if fail_once["armed"] and path_in_repo.endswith("checkpoint-40"):
            fail_once["armed"] = False
            raise RuntimeError(f"transient 502 with hf_AbCdEf1234567890XyZ99 and {custom_hub_tok}")
        calls.append((path_in_repo, has_proc))
        return {"ok": True, "path": path_in_repo}

    up = v5_mod._PeriodicAdapterUploader(
        sft_out=sft_out,
        work_root=work_root,
        model_560=model_560,
        repo_id="BlackCat1337/gemma-trace-v5-private",
        repo_type="dataset",
        repo_prefix="runs/v5_test",
        run_id="v5_test",
        poll_sec=0.05,
        stable_sec=0.0,
        upload_fn=_fake_upload,
    )
    assert up.scan_once() == []
    # Add trainer_state.json but still missing adapter_config.json -> skipped.
    (c40 / "trainer_state.json").write_text('{"global_step": 40}\n', encoding="utf-8")
    assert up.scan_once() == []
    # Corrupt trainer_state.json with adapter_config.json -> records warning, no upload.
    (c40 / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
    (c40 / "trainer_state.json").write_text("{bad json", encoding="utf-8")
    assert up.scan_once() == []
    assert len(up.warnings) == 1 and "JSONDecodeError" in up.warnings[0]
    # Valid JSON -> first upload hits transient error (both secrets redacted!), second succeeds, third is idempotent.
    (c40 / "trainer_state.json").write_text('{"global_step": 40}\n', encoding="utf-8")
    assert up.scan_once() == []
    assert len(up.warnings) == 2
    assert "hf_AbCdEf1234567890XyZ99" not in up.warnings[-1]
    assert custom_hub_tok not in up.warnings[-1]
    assert up.scan_once() == ["checkpoint-40"]
    assert up.scan_once() == []

    # Add checkpoint-80 and verify stop() flushes it when worker is not stuck.
    c80 = sft_out / "checkpoint-80"
    c80.mkdir()
    (c80 / "adapter_model.safetensors").write_bytes(b"weights-80-bytes")
    (c80 / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
    (c80 / "trainer_state.json").write_text('{"global_step": 80}\n', encoding="utf-8")
    summary = up.stop()
    assert [c["step"] for c in summary["uploaded_checkpoints"]] == [40, 80]
    assert calls == [
        ("runs/v5_test/ckpts/checkpoint-40", True),
        ("runs/v5_test/ckpts/checkpoint-80", True),
    ]

    # If background thread is still alive after join timeout, stop() warns & skips main-thread scan_once().
    release_ev = th_mod.Event()
    started_ev = th_mod.Event()
    main_calls: list[str] = []

    def _blocking_upload(stage_dir: Path, **kw):
        started_ev.set()
        release_ev.wait(timeout=5.0)
        main_calls.append(kw["path_in_repo"])
        return {"ok": True}

    c120 = sft_out / "checkpoint-120"
    c120.mkdir()
    (c120 / "adapter_model.safetensors").write_bytes(b"weights-120")
    (c120 / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
    (c120 / "trainer_state.json").write_text('{"global_step": 120}\n', encoding="utf-8")
    up2 = v5_mod._PeriodicAdapterUploader(
        sft_out=sft_out,
        work_root=work_root,
        model_560=model_560,
        repo_id="BlackCat1337/gemma-trace-v5-private",
        repo_type="dataset",
        repo_prefix="runs/v5_test2",
        run_id="v5_test2",
        poll_sec=0.05,
        stable_sec=0.0,
        upload_fn=_blocking_upload,
    )
    up2.start()
    assert started_ev.wait(timeout=3.0)
    res_stuck = up2.stop(join_timeout_sec=0.05)
    assert any("skipping main-thread final scan_once" in w for w in res_stuck["warnings"])
    release_ev.set()


def test_parse_named_uris_strict_resume_and_smoke_diagnostics(tmp_path: Path) -> None:
    """Verify --synth-val-uris, strict --resume-from-hf validators, non-finite loss tracking, & 0/1/2 preflight."""
    v5_mod = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    smk_mod = importlib.import_module("gemma_trace.train.smoke_32_multimodal")

    assert v5_mod._parse_named_uris("a=hf://x/a.tar.gz, b=hf://x/b.tar.gz") == [
        ("a", "hf://x/a.tar.gz"),
        ("b", "hf://x/b.tar.gz"),
    ]
    with pytest.raises(ValueError, match="Expected name=uri"):
        v5_mod._parse_named_uris("missing_equals")
    with pytest.raises(ValueError, match="Duplicate"):
        v5_mod._parse_named_uris("dup=hf://a,dup=hf://b")

    assert v5_mod._validate_skip_profiles(["P0", "P1"]) == {"P0", "P1"}
    with pytest.raises(ValueError, match="Unknown --skip-profiles"):
        v5_mod._validate_skip_profiles(["P0", "P99"])

    # Strict T-LESS resume validator checks exact seed set, profile, soft-tokens, do_sample, n_items, & records.
    valid_tl = {
        "prompt_profile": "P1",
        "expected_soft_tokens": 560,
        "processor_max_soft_tokens": 560,
        "do_sample": False,
        "per_seed_metrics": {"42": {"n_items": 2, "item_accuracy": 50.0}},
        "per_seed_records": {"42": [{"id": "a"}, {"id": "b"}]},
    }
    met = v5_mod._extract_tless_metrics(
        valid_tl,
        expected_seeds=[42],
        expected_item_ids={"a", "b"},
        strict_seed_set=True,
        expected_prompt_profile="P1",
        expected_soft_tokens=560,
        expected_do_sample=False,
        require_per_seed_records=True,
    )
    assert met["prompt_profile"] == "P1"
    with pytest.raises(ValueError, match="unexpected extra seeds"):
        bad = {**valid_tl, "per_seed_metrics": {"42": {"n_items": 2}, "43": {"n_items": 2}}}
        v5_mod._extract_tless_metrics(bad, expected_seeds=[42], strict_seed_set=True)
    with pytest.raises(ValueError, match="prompt_profile mismatch"):
        v5_mod._extract_tless_metrics(valid_tl, expected_seeds=[42], expected_prompt_profile="P0")
    with pytest.raises(ValueError, match="soft-token mismatch"):
        v5_mod._extract_tless_metrics(
            {**valid_tl, "processor_max_soft_tokens": 1120}, expected_seeds=[42], expected_soft_tokens=560
        )
    with pytest.raises(ValueError, match="do_sample mismatch"):
        v5_mod._extract_tless_metrics(valid_tl, expected_seeds=[42], expected_do_sample=True)
    with pytest.raises(ValueError, match="missing non-empty `per_seed_records`"):
        no_rec = {k: v for k, v in valid_tl.items() if k != "per_seed_records"}
        v5_mod._extract_tless_metrics(
            no_rec, expected_seeds=[42], expected_item_ids={"a", "b"}, require_per_seed_records=True
        )

    # Strict General-Check validator checks seed, n_items, soft_tokens, do_sample, & base adapter=None.
    valid_gc = {
        "seed": 42,
        "adapter": None,
        "n_items": 150,
        "n_correct": 120,
        "mean_accuracy_pct": 80.0,
        "axes": {k: {"accuracy_pct": 80.0} for k in ("if", "kn", "math", "tool_calls", "vqa_ocr")},
    }
    v5_mod._extract_general_metrics(
        valid_gc,
        expected_seed=42,
        expected_n_items=150,
        expected_soft_tokens=560,
        expected_do_sample=False,
        expect_base_no_adapter=True,
    )
    with pytest.raises(ValueError, match="seed mismatch"):
        v5_mod._extract_general_metrics(valid_gc, expected_seed=43)
    with pytest.raises(ValueError, match="n_items mismatch"):
        v5_mod._extract_general_metrics({**valid_gc, "n_items": 120}, expected_n_items=150)
    with pytest.raises(ValueError, match="soft_tokens mismatch"):
        v5_mod._extract_general_metrics({**valid_gc, "soft_tokens": 1120}, expected_soft_tokens=560)
    with pytest.raises(ValueError, match="adapter"):
        v5_mod._extract_general_metrics({**valid_gc, "adapter": "/tmp/lora"}, expect_base_no_adapter=True)

    # Quoted floats + non-finite nan/inf/-infinity handling.
    log_p = tmp_path / "sft.log"
    log_p.write_text(
        "{'loss': '10.41', 'grad_norm': '58.54', 'mean_token_accuracy': '0.2857', 'entropy': '1.347', "
        "'num_unmasked_output_tokens_seen': 28}\n"
        "{'loss': '6.726', 'grad_norm': 'inf', 'mean_token_accuracy': '0.6279', 'entropy': '0.6261', "
        "'num_unmasked_output_tokens_seen': 1068}\n"
        "{'loss': 'nan', 'grad_norm': '-Infinity', 'num_unmasked_output_tokens_seen': 'nan'}\n",
        encoding="utf-8",
    )
    ls = smk_mod._extract_sft_loss_summary(tmp_path / "missing_adapter", log_p)
    assert ls["logged_loss_count"] == 2
    assert ls["non_finite_loss_count"] == 1
    assert ls["non_finite_grad_norm_count"] == 2
    assert ls["last_raw_loss_finite"] is False
    assert ls["first_loss"] == 10.41
    assert ls["last_loss"] == 6.726
    assert ls["min_loss"] == 6.726
    assert ls["max_grad_norm"] == 58.54
    assert ls["last_token_acc"] == 0.6279
    assert ls["num_unmasked_output_tokens_seen"] == 1068

    preds = smk_mod._extract_sample_predictions(
        {"per_seed_records": {"42": [{"id": "i1", "task_family": "T1", "mode": "inspect", "raw_reply": "ok"}]}},
        limit=2,
    )
    assert len(preds) == 1 and preds[0]["id"] == "i1"

    snippet = smk_mod._build_multimodal_012_preflight_snippet()
    compile(snippet, "<preflight_012>", "exec")
    assert "_bucket_idxs" in snippet and "decoded_supervised_012" in snippet
    assert "_exp_counts_012" in snippet and "_img_counts_012 == _exp_counts_012" in snippet
    assert "_unmasked_img_012" in snippet and "_ni <= 2" in snippet
    assert "b012_inference_prefix_match" in snippet and "non_assistant_channel_close_hits" in snippet


def test_reset_colab_session_kernel_safety_contract(tmp_path: Path) -> None:
    """reset_colab_session_kernel skips busy kernels, never clears on 5xx/network error, & clears on 204/404."""
    http_srv = importlib.import_module("http.server")
    th_mod = importlib.import_module("threading")
    secret_tok = "colab_proxy_secret_tok_999"
    state = {"get_code": 200, "exec_state": "busy", "del_code": 204, "seen_toks": [], "del_count": 0}

    class _Handler(http_srv.BaseHTTPRequestHandler):
        def do_GET(self):
            state["seen_toks"].append(self.headers.get("X-Colab-Runtime-Proxy-Token"))
            self.send_response(state["get_code"])
            self.end_headers()
            if state["get_code"] == 200:
                self.wfile.write(json.dumps({"execution_state": state["exec_state"]}).encode("utf-8"))

        def do_DELETE(self):
            state["del_count"] += 1
            state["seen_toks"].append(self.headers.get("X-Colab-Runtime-Proxy-Token"))
            self.send_response(state["del_code"])
            self.end_headers()

        def log_message(self, *_a):
            return None

    srv = http_srv.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = th_mod.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    client = cte.ColabCLIClient(use_wsl=False)
    cfg_p = tmp_path / "colab_cfg_demo.json"

    def _seed_cfg(url: str, kid: str = "kid-1") -> None:
        cfg_p.write_text(
            json.dumps(
                {
                    "demo-a100": {
                        "url": url,
                        "token": secret_tok,
                        "kernel_id": kid,
                        "session_id": "sid-1",
                        "running": "exec(old.py)",
                    }
                }
            ),
            encoding="utf-8",
        )

    try:
        base_url = f"http://127.0.0.1:{port}"
        # 1. Busy kernel -> skipped, NOT deleted, NOT cleared.
        _seed_cfg(base_url)
        info_busy = cte.reset_colab_session_kernel(client, config_path=str(cfg_p), session_name="demo-a100")
        assert info_busy["skipped_busy"] is True and info_busy["cleared"] is False and state["del_count"] == 0
        assert json.loads(cfg_p.read_text(encoding="utf-8"))["demo-a100"]["kernel_id"] == "kid-1"

        # 2. Idle kernel + DELETE 500 -> NOT cleared (prevents orphaning live kernel!).
        state["exec_state"] = "idle"
        state["del_code"] = 500
        info_500 = cte.reset_colab_session_kernel(client, config_path=str(cfg_p), session_name="demo-a100")
        assert info_500["http_status"] == 500 and info_500["cleared"] is False and state["del_count"] == 1
        assert json.loads(cfg_p.read_text(encoding="utf-8"))["demo-a100"]["kernel_id"] == "kid-1"

        # 3. Idle kernel + DELETE 204 -> deleted & cleared atomically, proxy token never leaked.
        state["del_code"] = 204
        info_204 = cte.reset_colab_session_kernel(client, config_path=str(cfg_p), session_name="demo-a100")
        assert info_204["deleted_kernel"] is True and info_204["cleared"] is True and info_204["http_status"] == 204
        assert secret_tok not in json.dumps(info_204)
        after = json.loads(cfg_p.read_text(encoding="utf-8"))["demo-a100"]
        assert after["kernel_id"] is None and after["session_id"] is None and after["running"] is None
        assert after["token"] == secret_tok

        # 4. GET 404 (kernel already gone) -> cleared cleanly without DELETE.
        _seed_cfg(base_url, "kid-gone")
        state["get_code"] = 404
        prev_del = state["del_count"]
        info_404 = cte.reset_colab_session_kernel(client, config_path=str(cfg_p), session_name="demo-a100")
        assert info_404["http_status"] == 404 and info_404["cleared"] is True and state["del_count"] == prev_del

        # 5. Unreachable host -> NOT cleared!
        _seed_cfg("http://127.0.0.1:1", "kid-net")
        info_err = cte.reset_colab_session_kernel(
            client, config_path=str(cfg_p), session_name="demo-a100", timeout_sec=0.5
        )
        assert info_err["cleared"] is False
        assert json.loads(cfg_p.read_text(encoding="utf-8"))["demo-a100"]["kernel_id"] == "kid-net"
        assert all(tok == secret_tok for tok in state["seen_toks"])
    finally:
        srv.shutdown()
        srv.server_close()


def _minimal_gemma4_jinja() -> str:
    """Faithful minimal Gemma 4 chat template carrying exact upstream anchors for unit tests."""
    return (
        "{%- set ns = namespace(prev_non_tool_role=None, prev_message_type=None) -%}\n"
        "{%- set ns_turn = namespace(last_user_idx=-1) -%}\n"
        "{%- for i in range(messages | length) -%}\n"
        "    {%- if messages[i]['role'] == 'user' -%}{%- set ns_turn.last_user_idx = i -%}{%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- for message in messages -%}\n"
        "    {%- if message['role'] != 'tool' -%}\n"
        "        {%- set ns.prev_message_type = None -%}\n"
        "        {%- set role = 'model' if message['role'] == 'assistant' else message['role'] -%}\n"
        "        {%- set continue_same_model_turn = (role == 'model' and ns.prev_non_tool_role == 'assistant') -%}\n"
        "        {%- if not continue_same_model_turn -%}{{- '<|turn>' + role + '\\n' -}}{%- endif -%}\n"
        "        {%- set thinking_text = message.get('reasoning') or message.get('reasoning_content') -%}\n"
        "        {%- set thinking_gate = (loop.index0 > ns_turn.last_user_idx) or (preserve_thinking and message.get('tool_calls')) -%}\n"
        + cte.GEMMA4_EMPTY_THOUGHT_ANCHOR
        + "\n"
        "        {%- if message.get('tool_calls') -%}\n"
        "            {%- for tc in message['tool_calls'] -%}\n"
        "                {{- '<|tool_call>call:' + tc['function']['name'] + '{}<tool_call|>' -}}\n"
        "            {%- endfor -%}\n"
        "            {%- set ns.prev_message_type = 'tool_call' -%}\n"
        "        {%- endif -%}\n"
        "        {%- if message.get('content') -%}{{- message['content'] -}}{%- endif -%}\n"
        "        {%- set ns.prev_non_tool_role = message['role'] -%}\n"
        "        {%- if ns.prev_message_type != 'tool_call' -%}{{- '<turn|>\\n' -}}{%- endif -%}\n"
        "    {%- else -%}\n"
        "        {{- '<|tool_response>' + message['content'] + '<tool_response|>' -}}\n"
        "        {%- set ns.prev_message_type = 'tool_response' -%}\n"
        "    {%- endif -%}\n"
        "{%- endfor -%}\n"
        "{%- if add_generation_prompt -%}\n"
        "    {%- if ns.prev_message_type != 'tool_response' and ns.prev_message_type != 'tool_call' -%}\n"
        "        {{- '<|turn>model\\n' -}}\n"
        "        {%- if not enable_thinking -%}\n"
        "            {{- '<|channel>thought\\n<channel|>' -}}\n"
        "        {%- endif -%}\n"
        "    {%- elif ns.prev_message_type == 'tool_response' and enable_thinking -%}\n"
        "        {{- '<|channel>thought\\n' -}}\n"
        "    {%- endif -%}\n"
        "{%- endif -%}\n"
    )


def test_prepare_gemma4_sft_template_dir_and_restore_metadata(tmp_path: Path) -> None:
    """B2 empty-thought template patching covers single/multi-turn/tool_calls, isolates upstream, and restores metadata."""
    jinja2_mod = pytest.importorskip("jinja2")
    raw_jinja = _minimal_gemma4_jinja()
    patched_jinja = cte.patch_gemma4_chat_template_for_sft(raw_jinja)
    assert patched_jinja != raw_jinja
    assert cte.GEMMA4_EMPTY_THOUGHT_REPLACEMENT in patched_jinja

    env = jinja2_mod.Environment()
    t_pat = env.from_string(patched_jinja)
    t_orig = env.from_string(raw_jinja)

    # Single-turn, multi-turn, tool_calls model turn, tool continuation (continue_same_model_turn=True), reasoning turns
    cases: list[tuple[str, list[dict[str, Any]], bool, int]] = [
        ("single", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "(A)"}], False, 1),
        (
            "multi",
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "a1"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "a2"},
            ],
            False,
            2,
        ),
        (
            "tool_call",
            [
                {"role": "user", "content": "move"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "look", "arguments": {}}}]},
            ],
            False,
            1,
        ),
        (
            "tool_cont",
            [
                {"role": "user", "content": "move"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "look", "arguments": {}}}]},
                {"role": "tool", "content": "ok"},
                {"role": "assistant", "content": "done"},
            ],
            False,
            1,
        ),
        (
            "think_true",
            [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "plan", "content": "ans"}],
            True,
            1,
        ),
        (
            "think_false_reasoning",
            [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning": "plan", "content": "ans"}],
            False,
            1,
        ),
    ]
    for name, msgs, enable_thinking, exp_ch in cases:
        full = t_pat.render(messages=msgs, add_generation_prompt=False, enable_thinking=enable_thinking)
        pref = t_pat.render(messages=msgs[:-1], add_generation_prompt=True, enable_thinking=enable_thinking)
        assert full.count("<channel|>") == exp_ch, f"{name}: {full!r}"
        if name == "think_true" or name == "think_false_reasoning":
            assert "<|channel>thought\nplan\n<channel|>ans" in full
        else:
            assert full.startswith(pref), f"{name}: full={full!r} pref={pref!r}"
            if name in ("single", "tool_call"):
                # Upstream inference prefix matches patched training prefix bit-for-bit!
                orig_pref = t_orig.render(messages=msgs[:-1], add_generation_prompt=True, enable_thinking=False)
                assert full.startswith(orig_pref), f"{name}: mismatch vs upstream inference prompt"
                assert not t_orig.render(messages=msgs, add_generation_prompt=False, enable_thinking=False).startswith(
                    orig_pref
                )
        if name == "tool_cont":
            assert "<tool_response|>done<turn|>" in full

    # Default omitted enable_thinking renders identical to enable_thinking=False
    assert t_pat.render(messages=cases[0][1], add_generation_prompt=False) == t_pat.render(
        messages=cases[0][1], add_generation_prompt=False, enable_thinking=False
    )

    # Anchor validation rejects missing, duplicate, already-patched, and missing generation-prompt anchors
    with pytest.raises(ValueError, match="GEMMA4_EMPTY_THOUGHT_ANCHOR"):
        cte.patch_gemma4_chat_template_for_sft("no anchor here")
    with pytest.raises(ValueError, match="GEMMA4_EMPTY_THOUGHT_ANCHOR"):
        cte.patch_gemma4_chat_template_for_sft(raw_jinja + "\n" + cte.GEMMA4_EMPTY_THOUGHT_ANCHOR)
    with pytest.raises(ValueError, match="GEMMA4_EMPTY_THOUGHT_ANCHOR"):
        cte.patch_gemma4_chat_template_for_sft(patched_jinja)
    with pytest.raises(ValueError, match="_GEMMA4_INFERENCE_GEN_ANCHOR"):
        cte.patch_gemma4_chat_template_for_sft(raw_jinja.replace("{{- '<|channel>thought\\n<channel|>' -}}", "x"))

    # prepare_gemma4_sft_template_dir isolates inline tokenizer_config + preserves upstream SHA-256
    base_dir = tmp_path / "base_560"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    (base_dir / "chat_template.jinja").write_bytes(raw_jinja.encode("utf-8"))
    orig_tok_cfg = {"bos_token": "<bos>", "chat_template": raw_jinja}
    (base_dir / "tokenizer_config.json").write_text(json.dumps(orig_tok_cfg), encoding="utf-8")
    (base_dir / "processor_config.json").write_text(json.dumps({"max_soft_tokens": 560}), encoding="utf-8")
    (base_dir / "model-00001.safetensors").write_bytes(b"FAKE_SHARD_BYTES")
    orig_jinja_sha = hashlib.sha256((base_dir / "chat_template.jinja").read_bytes()).hexdigest()
    orig_tok_sha = hashlib.sha256((base_dir / "tokenizer_config.json").read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="in-place"):
        cte.prepare_gemma4_sft_template_dir(base_dir, base_dir)
    # Also reject parent/child overlapping paths (#378 Gate 2 minor note #2)
    with pytest.raises(ValueError, match="overlapping"):
        cte.prepare_gemma4_sft_template_dir(base_dir, base_dir / "child_tmpl")
    with pytest.raises(ValueError, match="overlapping"):
        cte.prepare_gemma4_sft_template_dir(base_dir, base_dir.parent)

    dst_dir = tmp_path / "_gemma4_sft_tmpl"
    info = cte.prepare_gemma4_sft_template_dir(base_dir, dst_dir)
    assert info["assistant_message_template"] == "<channel|>"
    assert info["upstream_chat_template_sha256"] == orig_jinja_sha
    assert info["patched_chat_template_sha256"] != orig_jinja_sha
    assert info["patched_inline_tokenizer_config"] is True
    assert info["upstream_sha256_preserved"] is True
    assert info["symlinked_entries"] + info["hardlink_fallbacks"] >= 3
    assert (dst_dir / "chat_template.jinja").read_text(encoding="utf-8") == patched_jinja
    assert (
        json.loads((dst_dir / "tokenizer_config.json").read_text(encoding="utf-8"))["chat_template"] == patched_jinja
    )
    assert hashlib.sha256((base_dir / "chat_template.jinja").read_bytes()).hexdigest() == orig_jinja_sha
    assert hashlib.sha256((base_dir / "tokenizer_config.json").read_bytes()).hexdigest() == orig_tok_sha

    # resolve_sft_model_and_template: fail-closed when config.json exists without chat_template.jinja
    broken_dir = tmp_path / "broken_gemma4"
    broken_dir.mkdir()
    (broken_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="chat_template.jinja"):
        cte.resolve_sft_model_and_template(broken_dir, tmp_path / "out_broken")

    # Minimal mock dir lacking both config.json and chat_template.jinja falls back cleanly
    mock_dir = tmp_path / "mock_min"
    mock_dir.mkdir()
    r_path, r_marker, r_info = cte.resolve_sft_model_and_template(mock_dir, tmp_path / "out_mock")
    assert r_path == mock_dir and r_marker is None and r_info is None

    # Full Gemma 4 snapshot resolves to patched mirror + "<channel|>"
    r_path2, r_marker2, r_info2 = cte.resolve_sft_model_and_template(base_dir, dst_dir)
    assert r_path2 == dst_dir and r_marker2 == "<channel|>" and r_info2 is not None

    # restore_upstream_adapter_metadata rewrites adapter_config, restores upstream template & tokenizer_config, copies processor_config
    adapter_dir = tmp_path / "final_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": dst_dir.as_posix(), "r": 16}), encoding="utf-8"
    )
    (adapter_dir / "chat_template.jinja").write_text(patched_jinja, encoding="utf-8")
    (adapter_dir / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<bos>", "chat_template": patched_jinja}), encoding="utf-8"
    )
    rest = cte.restore_upstream_adapter_metadata(adapter_dir, base_dir)
    assert rest["rewrote_base_model_name_or_path"] is True
    assert rest["restored_chat_template_sha256"] == orig_jinja_sha
    assert rest["restored_tokenizer_config"] is True
    assert rest["copied_processor_config"] is True
    assert (
        json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))["base_model_name_or_path"]
        == base_dir.as_posix()
    )
    assert hashlib.sha256((adapter_dir / "chat_template.jinja").read_bytes()).hexdigest() == orig_jinja_sha
    assert hashlib.sha256((adapter_dir / "tokenizer_config.json").read_bytes()).hexdigest() == orig_tok_sha
    assert (adapter_dir / "processor_config.json").is_file()

    # _PeriodicAdapterUploader restores upstream metadata before uploading staged checkpoint-40
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    sft_out = tmp_path / "sft_out"
    ckpt40 = sft_out / "checkpoint-40"
    ckpt40.mkdir(parents=True)
    (ckpt40 / "adapter_model.safetensors").write_bytes(b"WEIGHTS")
    (ckpt40 / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": dst_dir.as_posix(), "r": 16}), encoding="utf-8"
    )
    (ckpt40 / "trainer_state.json").write_text(json.dumps({"global_step": 40}), encoding="utf-8")
    (ckpt40 / "chat_template.jinja").write_text(patched_jinja, encoding="utf-8")
    captured: list[dict[str, Any]] = []

    def _fake_upload(stage_root: Path, *, repo_id: str, path_in_repo: str, **_kw: Any) -> dict[str, Any]:
        ac = json.loads((stage_root / "adapter_config.json").read_text(encoding="utf-8"))
        ct_sha = hashlib.sha256((stage_root / "chat_template.jinja").read_bytes()).hexdigest()
        captured.append({"base": ac["base_model_name_or_path"], "ct_sha": ct_sha, "remote": path_in_repo})
        return {"ok": True, "repo_id": repo_id, "remote_path": path_in_repo}

    uploader = rvj._PeriodicAdapterUploader(
        sft_out=sft_out,
        work_root=tmp_path / "work",
        model_560=base_dir,
        repo_id="BlackCat1337/gemma-trace-v5-private",
        repo_type="dataset",
        repo_prefix="runs/test_b2",
        run_id="test_b2",
        stable_sec=0.0,
        upload_fn=_fake_upload,
    )
    uploader.scan_once()
    assert len(captured) == 1, f"warnings={uploader.warnings}"
    assert captured[0]["base"] == base_dir.as_posix()
    assert captured[0]["ct_sha"] == orig_jinja_sha
    assert captured[0]["remote"] == "runs/test_b2/ckpts/checkpoint-40"

    # Cleanup symlink mirror without ever disturbing base_dir files
    cte._remove_dir_without_following_symlinks(dst_dir)
    assert not dst_dir.exists()
    assert (base_dir / "model-00001.safetensors").read_bytes() == b"FAKE_SHARD_BYTES"
    assert hashlib.sha256((base_dir / "chat_template.jinja").read_bytes()).hexdigest() == orig_jinja_sha


def test_b2_minor_notes_mcq_fallback_modal_yaml_and_arm_s_dry_run(tmp_path: Path) -> None:
    """Verify #378 minor Gate 2 notes: MCQ gold/pred option fallback, Modal resolved YAML override, and arm-s CLI."""
    smk = importlib.import_module("gemma_trace.train.smoke_32_multimodal")
    samples = smk._extract_sample_predictions(
        {
            "records": [
                {
                    "id": "m1",
                    "task_family": "T2",
                    "mode": "mcq",
                    "gold_option": "A",
                    "pred_option": "B",
                    "parse_ok": True,
                    "item_correct": False,
                    "raw_reply": "(B)<turn|>",
                },
                {
                    "id": "i1",
                    "task_family": "T1",
                    "mode": "inspect",
                    "gold_answer": "yes",
                    "pred_answer": "no",
                    "parse_ok": True,
                    "item_correct": False,
                    "raw_reply": "Answer: no<turn|>",
                },
            ]
        },
        limit=4,
    )
    assert samples[0]["gold_answer"] == "A" and samples[0]["pred_answer"] == "B"
    assert samples[1]["gold_answer"] == "yes" and samples[1]["pred_answer"] == "no"

    snippet = smk._build_multimodal_012_preflight_snippet()
    assert "len(_sup) >= 3" in snippet and "b012_upstream_prefix_match" in snippet
    hfj = importlib.import_module("gemma_trace.train.hf_jobs_train_eval")
    assert "non_assistant_channel_close_hits" in hfj._build_preflight_python_snippet()
    assert "len(_sup) >= 3" in hfj._build_preflight_python_snippet()

    cte._load_select_best_wise_ft_lambda()
    rpm = importlib.import_module("gemma_trace.train.run_pilot_2k_modal")
    out_yaml = tmp_path / "resolved.yaml"
    rpm.write_resolved_sft_config(
        REPO_ROOT / cte.SFT_CONFIG_RELPATH,
        out_yaml,
        hf_dataset_dir=tmp_path / "ds",
        output_dir=tmp_path / "out",
        model_dir=tmp_path / "_gemma4_sft_tmpl",
        assistant_message_template="<channel|>",
        seed=42,
    )
    txt = out_yaml.read_text(encoding="utf-8")
    assert "assistant_message_template: <channel|>" in txt or 'assistant_message_template: "<channel|>"' in txt

    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    args = rvj.parse_args(["--job", "arm-s", "--run-id", "unit_arms", "--dry-run", "--save-steps", "40"])
    res = rvj.launch_v5_job_colab(args, repo_root=REPO_ROOT)
    assert res["dry_run"] is True and res["job"] == "arm-s"
    assert res["spec"]["train_size"] == 2000 and res["spec"]["select_on"] == "synth_val_only"
    assert len(res["spec"]["inputs"]["spatial_train_uris"]) == 2
    assert "v5_synth_val_p4d.tar.gz" in res["spec"]["inputs"]["synth_val"]
    boot = rvj.build_colab_job_bootstrap_script(res["spec"], job="arm-s")
    ast.parse(boot)
    assert "execute_arm_r_remote" in boot

    # #386 Gate 2 HIGH #2: arm-s refuses select_on != synth_val_only & defaults synth_val_seeds to --seeds under --do-sample
    with pytest.raises(ValueError, match="synth_val_only"):
        bad_args = rvj.parse_args(["--job", "arm-s", "--select-on", "real_val_gate", "--dry-run"])
        rvj.launch_v5_job_colab(bad_args, repo_root=REPO_ROOT)
    samp_args = rvj.parse_args(["--job", "arm-s", "--do-sample", "--seeds", "11,22,33", "--dry-run"])
    samp_res = rvj.launch_v5_job_colab(samp_args, repo_root=REPO_ROOT)
    assert samp_res["spec"]["synth_val_seeds"] == [11, 22, 33]

    # Guardrailed lambda selector prefers compliant lambda over higher-macro violating lambda, never masks missing macro
    sweep = {
        "1.0": {
            "synth_val": {
                "P1": {
                    "metrics": {
                        "per_seed": {"42": {"t2_t3_scene_macro_pct": 88.0, "item_accuracy": 85.0, "F_plus_pct": 28.0}}
                    }
                }
            },
            "general_check_mean_accuracy_pct": 99.3333,
        },
        "0.85": {
            "synth_val": {
                "P1": {
                    "metrics": {
                        "per_seed": {"42": {"t2_t3_scene_macro_pct": 76.0, "item_accuracy": 74.0, "F_plus_pct": 12.0}}
                    }
                }
            },
            "general_check_mean_accuracy_pct": 99.3333,
        },
        "0.7": {
            "synth_val": {
                "P1": {
                    "metrics": {
                        "per_seed": {"42": {"t2_t3_scene_macro_pct": 82.0, "item_accuracy": 80.0, "F_plus_pct": 10.0}}
                    }
                }
            },
            "general_check_mean_accuracy_pct": 96.0,
        },
    }
    sel_lk, sel_basis, _gr, meets = rvj._select_arm_s_wise_ft_lambda(
        sweep, primary_prof="P1", prim_lam=0.85, prim_key="0.85"
    )
    assert sel_lk == "0.85" and sel_basis == "synth_val_guardrailed_t2_t3_scene_macro_pct" and meets is True

    empty_sweep = {
        "0.85": {"synth_val": {"P1": {"metrics": {"per_seed": {"42": {}}}}}, "general_check_mean_accuracy_pct": 99.33},
        "1.0": {"synth_val": {"P1": {"metrics": {"per_seed": {"42": {}}}}}, "general_check_mean_accuracy_pct": 99.33},
    }
    fb_lk, fb_basis, _, fb_meets = rvj._select_arm_s_wise_ft_lambda(
        empty_sweep, primary_prof="P1", prim_lam=0.85, prim_key="0.85"
    )
    assert fb_lk == "0.85" and fb_basis == "fallback_preregistered_missing_synth_val_macro" and fb_meets is False

    # #386 Gate 2 MED #3: verify_splits audit allows benign spatial 4-grams, fails closed on replay/GC & hard keys
    ok_vs = rvj._audit_arm_s_verify_splits_payload(
        {
            "passed": False,
            "total_violations": 2,
            "pairs_checked_count": 3,
            "violation_counts": {"text_4gram": 2, "dct_phash": 0},
            "violations": {
                "text_4gram": [
                    {"pair": "train_vs_synth_val", "scope": "train_vs_eval", "ngram": "mug left or right"},
                    {"pair": "train_vs_real_val", "scope": "train_vs_eval", "ngram": "choose one letter a"},
                ],
                "dct_phash": [],
            },
        }
    )
    assert (
        ok_vs["passed"] is True and ok_vs["hard_violations"] == 0 and ok_vs["diagnostic_spatial_text_4gram_count"] == 2
    )
    with pytest.raises(AssertionError, match="text_4gram_replay_or_general_check"):
        rvj._audit_arm_s_verify_splits_payload(
            {
                "violations": {
                    "text_4gram": [
                        {
                            "pair": "train_vs_general_check",
                            "scope": "replay_vs_general_check",
                            "ngram": "capital of france is",
                        }
                    ]
                }
            }
        )
    with pytest.raises(AssertionError, match="dct_phash"):
        rvj._audit_arm_s_verify_splits_payload({"violations": {"dct_phash": [{"hamming": 4}]}})

    # #386 Gate 2 HIGH #1: synthetic CF bundle_id atomicity (P0/P1 profiles, taint drop, exact take) + replay system prompt
    asm = importlib.import_module("gemma_trace.train.assemble_v45_dataset")
    b_rows = [
        {
            "id": f"cf_b1_{i}",
            "task_family": "T1",
            "mode": "inspect",
            "domain": "synthetic",
            "slot_stratum": "T1_inspect",
            "user_text": f"Q{i}",
            "assistant_text": "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
            "pil_images": [],
            "messages": [],
            "expanded_tokens": 20,
            "completion_tokens": 10,
            "provenance_meta": {"bundle_id": "bundle_A_001"},
        }
        for i in range(4)
    ] + [
        {
            "id": f"cf_b2_{i}",
            "task_family": "T1",
            "mode": "inspect",
            "domain": "synthetic",
            "slot_stratum": "T1_inspect",
            "user_text": f"R{i}",
            "assistant_text": "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left",
            "pil_images": [],
            "messages": [],
            "expanded_tokens": 20,
            "completion_tokens": 10,
            "provenance_meta": {"bundle_id": "bundle_A_002"},
        }
        for i in range(4)
    ]
    prof_rep = asm._apply_spatial_prompt_profiles(
        b_rows, p1_ratio=0.5, tokenizer=None, soft_tokens_per_image=560, seed=42
    )
    assert prof_rep["pair_group_id_profile_splits"] == 0
    assert len({r["prompt_profile"] for r in b_rows[:4]}) == 1
    assert len({r["prompt_profile"] for r in b_rows[4:]}) == 1
    assert b_rows[0]["prompt_profile"] != b_rows[4]["prompt_profile"]
    kept_b, dropped_b = asm._drop_incomplete_pair_groups(b_rows[1:], {"bundle:bundle_A_001"})
    assert dropped_b == 3 and len(kept_b) == 4
    with pytest.raises(ValueError):
        asm._take_exact_atomic_pairs(b_rows, 2, "T1_inspect", seed=42)
    taken_b = asm._take_exact_atomic_pairs(b_rows, 4, "T1_inspect", seed=42)
    assert len({r["provenance_meta"]["bundle_id"] for r in taken_b}) == 1

    rep_norm = asm._normalize_replay_record(
        {
            "id": "rep_tool_1",
            "replay_slice": "inline_tool_calls",
            "messages": [
                {"role": "system", "content": "Available tools: calc(expr)."},
                {"role": "user", "content": "Compute 2+2."},
                {"role": "assistant", "content": "call:calc{expr:2+2}"},
            ],
        },
        base_dir=None,
        tokenizer=None,
        soft_tokens_per_image=560,
        max_replay_completion_tokens=32,
        fallback_idx=0,
    )
    assert rep_norm["messages"][0]["role"] == "system"
    assert "calc(expr)" in rep_norm["messages"][0]["content"][0]["text"]

    # #386 Gate 2 MED #4: preflight snippets enforce upstream chat_template.jinja via argv[5]
    assert "assert _upstream_jinja_str is not None" in snippet
    assert "assert _upstream_jinja_str is not None" in hfj._build_preflight_python_snippet()
    modal_cmd = rpm.build_container_preflight_cmd(
        tmp_path / "tmpl", tmp_path / "ds", out_yaml, tmp_path / "pf.json", upstream_model_dir=tmp_path / "base"
    )
    assert modal_cmd[-1] == str(tmp_path / "base")
    assert "assert _upstream_jinja_str is not None" in modal_cmd[2]


def test_to_hf_dataset_streams_memory_mapped_with_png_passthrough(tmp_path: Path) -> None:
    """_to_hf_dataset uses disk-backed MemoryMappedTable (avoids 2 GiB Arrow combine_chunks overflow) & PNG passthrough."""
    gc_mod = importlib.import_module("gc")
    pil_img_mod = importlib.import_module("PIL.Image")
    ds_mod = importlib.import_module("datasets")
    asm = importlib.import_module("gemma_trace.train.assemble_v45_dataset")

    png_path = tmp_path / "upright.png"
    img = pil_img_mod.new("RGB", (32, 24), (40, 80, 120))
    img.save(png_path, format="PNG")
    raw_png_bytes = png_path.read_bytes()
    cache_flags: dict[str, bool] = {}
    enc = asm._encode_image_for_hf(img, str(png_path), cache_flags)
    assert cache_flags[str(png_path)] is True and enc["bytes"] == raw_png_bytes

    rows = [
        {
            "id": "s0",
            "family_id": "f0",
            "scene_id": "sc0",
            "task_family": "T1",
            "sub_bucket": "clear_visible",
            "mode": "inspect",
            "domain": "synthetic",
            "slot_stratum": "T1_inspect",
            "replay_slice": "none",
            "prompt_profile": "P0",
            "completion_tokens": 5,
            "expanded_tokens": 600,
            "pil_images": [img],
            "source_image_paths": [str(png_path)],
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Visible?"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "yes"}]},
            ],
        },
        {
            "id": "r0",
            "family_id": "fr0",
            "scene_id": "sr0",
            "task_family": "replay",
            "sub_bucket": "inline_tool_calls",
            "mode": "replay",
            "domain": "replay",
            "slot_stratum": "replay",
            "replay_slice": "inline_tool_calls",
            "prompt_profile": "replay",
            "completion_tokens": 4,
            "expanded_tokens": 32,
            "pil_images": [],
            "source_image_paths": [],
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "Tools: ping()"}]},
                {"role": "user", "content": [{"type": "text", "text": "Ping."}]},
                {"role": "assistant", "content": [{"type": "text", "text": "call:ping{}"}]},
            ],
        },
    ]
    cdir = tmp_path / "_tmp_hf_cache"
    ds = asm._to_hf_dataset(rows, cache_dir=cdir, split_name="train", writer_batch_size=1)
    assert type(ds.data).__name__ == "MemoryMappedTable"
    assert len(ds) == 2 and ds[0]["images"][0].size == (32, 24) and ds[1]["images"] == []
    saved = tmp_path / "hf_saved"
    ds.save_to_disk(str(saved), max_shard_size="256MB")
    del ds
    gc_mod.collect()
    reloaded = ds_mod.load_from_disk(str(saved))
    assert len(reloaded) == 2 and reloaded[1]["messages"][0]["role"] == "system"
    del reloaded
    gc_mod.collect()


def test_smpo_script_bundled_and_general_axes_knowledge_fix(tmp_path: Path) -> None:
    """`smpo.py` is bundled in `_OPTIONAL_HALO_SCRIPTS` and `_extract_general_metrics` matches canonical `knowledge`."""
    assert "scripts/training/preference/smpo.py" in cte._OPTIONAL_HALO_SCRIPTS
    tar_path = tmp_path / "bundle.tar.gz"
    meta = cte.pack_train_workspace_bundle(REPO_ROOT, tar_path)
    assert "scripts/training/preference/smpo.py" in meta["bundled_halo_scripts"]
    with tarfile.open(tar_path, "r:gz") as tf:
        assert "scripts/training/preference/smpo.py" in set(tf.getnames())

    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    assert "knowledge" in rvj._REQUIRED_GENERAL_AXES and "kn" not in rvj._REQUIRED_GENERAL_AXES
    canon_payload = {
        "seed": 42,
        "n_items": 150,
        "n_correct": 148,
        "mean_accuracy_pct": 98.667,
        "axes": {
            "if": {"n": 30, "n_correct": 30, "accuracy_pct": 100.0},
            "knowledge": {"n": 30, "n_correct": 30, "accuracy_pct": 100.0},
            "math": {"n": 30, "n_correct": 29, "accuracy_pct": 96.667},
            "vqa_ocr": {"n": 30, "n_correct": 30, "accuracy_pct": 100.0},
            "tool_calls": {"n": 30, "n_correct": 29, "accuracy_pct": 96.667},
        },
    }
    ext = rvj._extract_general_metrics(canon_payload, expected_seed=42, expected_n_items=150)
    assert ext["n_correct"] == 148 and "knowledge" in ext["axes"]

    legacy_payload = {
        **canon_payload,
        "axes": {("kn" if k == "knowledge" else k): v for k, v in canon_payload["axes"].items()},
    }
    ext_leg = rvj._extract_general_metrics(legacy_payload)
    assert ext_leg["n_correct"] == 148 and "kn" in ext_leg["axes"]

    with pytest.raises(ValueError, match="colliding axes"):
        rvj._extract_general_metrics(
            {**canon_payload, "axes": {**canon_payload["axes"], "kn": {"n": 30, "n_correct": 30}}}
        )

    with pytest.raises(ValueError, match="knowledge"):
        rvj._extract_general_metrics(
            {**canon_payload, "axes": {k: v for k, v in canon_payload["axes"].items() if k != "knowledge"}}
        )


def test_base_general_axes_zero_drop_and_verify_splits_v2(tmp_path: Path) -> None:
    """WiSE-FT selection enforces >=148/150 AND per-axis delta_items >= 0 on all seeds, strictly on Synth-Val."""
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    base_axes = {"if": 30, "knowledge": 30, "math": 29, "vqa_ocr": 30, "tool_calls": 29}
    assert rvj._load_base_general_axes_spec(json.dumps(base_axes)) == base_axes

    single_rep = tmp_path / "base_gc_s42.json"
    single_rep.write_text(
        json.dumps({"axes": {k: {"n": 30, "n_correct": v, "accuracy_pct": v / 0.3} for k, v in base_axes.items()}}),
        encoding="utf-8",
    )
    assert rvj._load_base_general_axes_spec(str(single_rep)) == base_axes

    multi_summary = {
        "metrics_summary": {
            "general_check_150": {
                "42": {"axes": {k: {"n": 30, "n_correct": v} for k, v in base_axes.items()}},
                "43": {"axes": {k: {"n": 30, "n_correct": (30 if k == "math" else v)} for k, v in base_axes.items()}},
            }
        }
    }
    assert rvj._load_base_general_axes_spec(multi_summary)["math"] == 30

    with pytest.raises(ValueError, match="int"):
        rvj._load_base_general_axes_spec({**base_axes, "math": True})
    with pytest.raises(ValueError, match="missing required"):
        rvj._load_base_general_axes_spec({"if": 30, "math": 29})

    def _mk_gc_seed(counts: dict[str, int]) -> dict[str, Any]:
        tot = sum(counts.values())
        return {
            "metrics": {
                "n_items": 150,
                "n_correct": tot,
                "mean_accuracy_pct": round(tot / 1.5, 4),
                "axes": {k: {"n": 30, "n_correct": v, "accuracy_pct": round(v / 0.3, 3)} for k, v in counts.items()},
            }
        }

    # 1.0: highest Synth-Val & T-LESS AND 148/150 total, BUT math drops 29->28 (-1) compensated by tool_calls 29->30!
    # 0.7: passes 0-drop on seed 42, BUT fails 147/150 on seed 43!
    # 0.85: passes >=148/150 AND per-axis delta >= 0 on ALL seeds + F+ <= 20% -> MUST be selected!
    sweep = {
        "1.0": {
            "synth_val": {
                "P1": {
                    "metrics": {
                        "per_seed": {"42": {"t2_t3_scene_macro_pct": 91.0, "item_accuracy": 90.0, "F_plus_pct": 8.0}}
                    }
                }
            },
            "tless": {"P1": {"metrics": {"per_seed": {"42": {"t2_t3_scene_macro_pct": 99.0}}}}},
            "general_check_mean_accuracy_pct": 98.6667,
            "general_check_by_seed": {
                "42": _mk_gc_seed({"if": 30, "knowledge": 30, "math": 28, "vqa_ocr": 30, "tool_calls": 30}),
                "43": _mk_gc_seed({"if": 30, "knowledge": 30, "math": 29, "vqa_ocr": 30, "tool_calls": 29}),
            },
        },
        "0.7": {
            "synth_val": {
                "P1": {
                    "metrics": {
                        "per_seed": {"42": {"t2_t3_scene_macro_pct": 85.0, "item_accuracy": 84.0, "F_plus_pct": 9.0}}
                    }
                }
            },
            "tless": {"P1": {"metrics": {"per_seed": {"42": {"t2_t3_scene_macro_pct": 95.0}}}}},
            "general_check_mean_accuracy_pct": 98.6667,
            "general_check_by_seed": {
                "42": _mk_gc_seed({"if": 30, "knowledge": 30, "math": 30, "vqa_ocr": 30, "tool_calls": 29}),
                "43": _mk_gc_seed({"if": 29, "knowledge": 30, "math": 29, "vqa_ocr": 30, "tool_calls": 29}),
            },
        },
        "0.85": {
            "synth_val": {
                "P1": {
                    "metrics": {
                        "per_seed": {"42": {"t2_t3_scene_macro_pct": 79.0, "item_accuracy": 78.0, "F_plus_pct": 11.0}}
                    }
                }
            },
            "tless": {"P1": {"metrics": {"per_seed": {"42": {"t2_t3_scene_macro_pct": 60.0}}}}},
            "general_check_mean_accuracy_pct": 99.0,
            "general_check_by_seed": {
                "42": _mk_gc_seed({"if": 30, "knowledge": 30, "math": 29, "vqa_ocr": 30, "tool_calls": 30}),
                "43": _mk_gc_seed({"if": 30, "knowledge": 30, "math": 29, "vqa_ocr": 30, "tool_calls": 29}),
            },
        },
    }
    sel_lk, sel_basis, gr_map, meets = rvj._select_arm_s_wise_ft_lambda(
        sweep,
        primary_prof="P1",
        prim_lam=0.85,
        prim_key="0.85",
        base_general_axes=base_axes,
        require_all_seeds_general=True,
    )
    assert sel_lk == "0.85" and meets is True and sel_basis == "synth_val_guardrailed_t2_t3_scene_macro_pct"
    assert gr_map["1.0"]["general_zero_drop_ok"] is False and gr_map["1.0"]["general_worst_axis_delta_items"] == -1
    assert gr_map["0.7"]["general_total_correct_ok"] is False
    assert gr_map["0.85"]["general_zero_drop_ok"] is True and gr_map["0.85"]["general_worst_axis_delta_items"] == 0

    # Synth-Val-CF tie-breaks exact Synth-Val macro ties
    tie_sweep = {
        "0.7": {
            **sweep["0.85"],
            "synth_val_cf": {"P1": {"metrics": {"per_seed": {"42": {"cf_bundle_acc_pct": 64.0}}}}},
        },
        "0.85": {
            **sweep["0.85"],
            "synth_val_cf": {"P1": {"metrics": {"per_seed": {"42": {"cf_bundle_acc_pct": 78.0}}}}},
        },
    }
    tie_lk, _, _, tie_ok = rvj._select_arm_s_wise_ft_lambda(
        tie_sweep,
        primary_prof="P1",
        prim_lam=0.7,
        prim_key="0.7",
        base_general_axes=base_axes,
        require_all_seeds_general=True,
    )
    assert tie_lk == "0.85" and tie_ok is True

    # verify_splits v2 audit surfaces diagnostic_synth_studio_lowfreq_count & rejects truncated text_4gram payloads
    ok_v2 = rvj._audit_verify_splits_payload(
        {
            "passed": True,
            "total_violations": 0,
            "pairs_checked_count": 6,
            "thresholds": {"synth_secondary_check": True},
            "partitions": {"train": {"domain_image_counts": {"synthetic": 10, "real": 4, "replay": 1}}},
            "diagnostic_synth_studio_lowfreq_count": 3,
            "violation_counts": {"text_4gram": 0},
            "violations": {"text_4gram": []},
        },
        label="Arm H",
    )
    assert ok_v2["diagnostic_synth_studio_lowfreq_count"] == 3 and ok_v2["synth_secondary_check"] is True
    assert ok_v2["domain_image_counts"]["train"]["synthetic"] == 10
    with pytest.raises(AssertionError, match="text_4gram_replay_or_general_check"):
        rvj._audit_verify_splits_payload(
            {
                "violation_counts": {"text_4gram": 5},
                "violations": {
                    "text_4gram": [{"pair": "train_vs_synth_val", "scope": "train_vs_eval", "ngram": "a b c d"}]
                },
            },
            label="Arm H",
        )
    with pytest.raises(AssertionError, match="candidate_explosion_exceeded_cap"):
        rvj._audit_verify_splits_payload(
            {"violations": {"candidate_explosion_exceeded_cap": [{"count": 999999}]}},
            label="Arm H",
        )


def test_build_arm_h_hybrid_dataset_streaming_atomic_and_firewall(tmp_path: Path) -> None:
    """`build_arm_h_hybrid_dataset` streams memory-mapped PNGs, keeps atomic bundles/pairs, and blocks sealed data."""
    gc_mod = importlib.import_module("gc")
    ds_mod = importlib.import_module("datasets")
    pil_mod = importlib.import_module("PIL.Image")
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    vs_mod = importlib.import_module("gemma_trace.scripts.verify_splits")

    s_dir = tmp_path / "synth"
    r_dir = tmp_path / "real"
    rep_dir = tmp_path / "replay"
    ev_dir = tmp_path / "eval_sv"
    for d in (s_dir, r_dir, rep_dir, ev_dir):
        d.mkdir(parents=True)

    def _mk_png(path: Path, seed_rgb: tuple[int, int, int], *, exif_rot: bool = False) -> Path:
        img = pil_mod.new("RGB", (32, 24), seed_rgb)
        for x in range(32):
            for y in range(24):
                img.putpixel(
                    (x, y), ((seed_rgb[0] + x * 7) % 256, (seed_rgb[1] + y * 11) % 256, (seed_rgb[2] + x * y) % 256)
                )
        if exif_rot:
            ex = img.getexif()
            ex[274] = 6
            img.save(path, format="PNG", exif=ex)
        else:
            img.save(path, format="PNG")
        return path

    _mk_png(s_dir / "s1.png", (10, 20, 30))
    _mk_png(s_dir / "s2.png", (60, 120, 40))
    _mk_png(s_dir / "s3.png", (150, 30, 90))
    _mk_png(s_dir / "s4.png", (200, 180, 10))
    _mk_png(r_dir / "r1.png", (25, 200, 140), exif_rot=True)
    _mk_png(r_dir / "r2.png", (90, 40, 210))
    _mk_png(r_dir / "r3.png", (180, 90, 60))
    _mk_png(r_dir / "r4.png", (15, 75, 195))
    _mk_png(rep_dir / "vqa.png", (120, 120, 10))
    _mk_png(ev_dir / "ev.png", (240, 20, 200))

    synth_rows = [
        {
            "id": "s_b1_a",
            "family_id": "fam_s1",
            "scene_id": "sc_s1",
            "bundle_id": "bnd_1",
            "task_family": "T1",
            "mode": "inspect",
            "domain": "synthetic",
            "asset_ids": ["hero_01"],
            "asset_family_ids": ["mug"],
            "hdri_id": "hdri_01",
            "template_id": "tpl_01",
            "images": ["s1.png"],
            "question": "Is the mug visible on the table?",
            "gold_text": "evidence: visible\nseen_in: photo1\nanswer: yes\nnext_view: none",
        },
        {
            "id": "s_b1_b",
            "family_id": "fam_s1",
            "scene_id": "sc_s1",
            "bundle_id": "bnd_1",
            "task_family": "T1",
            "mode": "inspect",
            "domain": "synthetic",
            "asset_ids": ["hero_01"],
            "asset_family_ids": ["mug"],
            "hdri_id": "hdri_01",
            "template_id": "tpl_01",
            "images": ["s2.png"],
            "question": "Is the mug hidden behind the box?",
            "gold_text": "evidence: hidden\nseen_in: none\nanswer: unknown\nnext_view: move_right",
        },
        {
            "id": "s_b2_a",
            "family_id": "fam_s2",
            "scene_id": "sc_s2",
            "bundle_id": "bnd_2",
            "task_family": "T2",
            "mode": "inspect",
            "domain": "synthetic",
            "asset_ids": ["hero_02"],
            "asset_family_ids": ["bowl"],
            "hdri_id": "hdri_02",
            "template_id": "tpl_02",
            "images": ["s3.png", "s4.png"],
            "question": "After moving right, is the bowl revealed?",
            "gold_text": "evidence: visible\nseen_in: photo2\nanswer: yes\nnext_view: none",
        },
        # Tainted atomic bundle: member b matches eval family_id -> BOTH a & b must be dropped!
        {
            "id": "s_taint_a",
            "family_id": "fam_ok_taint",
            "scene_id": "sc_ok_taint",
            "bundle_id": "bnd_taint",
            "task_family": "T3",
            "mode": "mcq_bare",
            "domain": "synthetic",
            "asset_ids": ["hero_03"],
            "asset_family_ids": ["cup"],
            "hdri_id": "hdri_03",
            "template_id": "tpl_03",
            "images": ["s1.png"],
            "question": "Left or right? (A) left (B) right",
            "gold_text": "A",
        },
        {
            "id": "s_taint_b",
            "family_id": "fam_eval_holdout",
            "scene_id": "sc_eval_holdout",
            "bundle_id": "bnd_taint",
            "task_family": "T3",
            "mode": "mcq_bare",
            "domain": "synthetic",
            "asset_ids": ["hero_03"],
            "asset_family_ids": ["cup"],
            "hdri_id": "hdri_03",
            "template_id": "tpl_03",
            "images": ["s2.png"],
            "question": "Left or right? (A) left (B) right",
            "gold_text": "B",
        },
    ]
    real_rows = [
        {
            "id": "r_p1_a",
            "task_family": "T1",
            "mode": "yes_no",
            "pair_group_id": "pg_nl_1",
            "pair_partner_id": "r_p1_b",
            "real_scene_id": "hb_0001",
            "images": ["r1.png"],
            "question": "Is the yellow drill clearly visible?",
            "gold_text": "Yes, it is visible.",
        },
        {
            "id": "r_p1_b",
            "task_family": "T1",
            "mode": "open_abstain",
            "pair_group_id": "pg_nl_1",
            "pair_partner_id": "r_p1_a",
            "real_scene_id": "hb_0001",
            "images": ["r2.png"],
            "question": "Is the occluded bolt visible?",
            "gold_text": "Cannot determine; occluded from this view.",
        },
        {
            "id": "r_p2_a",
            "task_family": "T3",
            "mode": "mcq_bare",
            "pair_group_id": "pg_mcq_2",
            "pair_partner_id": "r_p2_b",
            "real_scene_id": "hb_0002",
            "images": ["r3.png", "r4.png"],
            "question": "Which side? (A) left (B) right",
            "gold_text": "A",
        },
        {
            "id": "r_p2_b",
            "task_family": "T3",
            "mode": "mcq_bare",
            "pair_group_id": "pg_mcq_2",
            "pair_partner_id": "r_p2_a",
            "real_scene_id": "hb_0002",
            "images": ["r4.png", "r3.png"],
            "question": "Which side? (A) left (B) right",
            "gold_text": "B",
        },
    ]
    replay_rows = [
        {
            "id": "rep_tool",
            "slice": "inline_tool_calls",
            "images": [],
            "messages": [
                {"role": "system", "content": "Available tool: ping()"},
                {"role": "user", "content": "Ping host."},
                {"role": "assistant", "content": "call:ping{}"},
            ],
        },
        {
            "id": "rep_vqa",
            "slice": "vqa_ocr",
            "images": ["vqa.png"],
            "question": "What code is printed?",
            "gold_text": "42",
        },
    ]
    eval_rows = [
        {
            "id": "ev_0",
            "family_id": "fam_eval_holdout",
            "scene_id": "sc_eval_holdout",
            "domain": "synthetic",
            "asset_ids": ["hero_99"],
            "asset_family_ids": ["lamp"],
            "hdri_id": "hdri_99",
            "template_id": "tpl_99",
            "images": ["ev.png"],
            "question": "Distinct holdout question text alpha beta.",
            "gold_text": "yes",
        }
    ]
    s_jsonl = s_dir / "records.jsonl"
    r_jsonl = r_dir / "records.jsonl"
    rep_jsonl = rep_dir / "concise_replay_400.jsonl"
    ev_jsonl = ev_dir / "records.jsonl"
    for p, items in ((s_jsonl, synth_rows), (r_jsonl, real_rows), (rep_jsonl, replay_rows), (ev_jsonl, eval_rows)):
        p.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    out_dir = tmp_path / "arm_h_pack"
    man = rvj.build_arm_h_hybrid_dataset(
        spatial_jsonls=[s_jsonl],
        real_jsonls=[r_jsonl],
        replay_jsonl=rep_jsonl,
        output_dir=out_dir,
        eval_dedup_jsonls=[ev_jsonl],
        allow_nl_modes=True,
        min_spatial_token_share=0.50,
        max_replay_token_share=0.50,
        seed=42,
    )
    sc = man["split_counts"]
    assert sc["train_synthetic"] == 3 and sc["train_real"] == 4 and sc["train_replay"] == 2
    assert sc["train_total"] == 9
    assert man["skipped_counts"]["synthetic_eval_id_overlap"] == 1
    assert man["skipped_counts"]["synthetic_tainted_atomic_group"] == 1
    assert man["image_encoding_stats"]["png_passthrough"] >= 1
    assert man["image_encoding_stats"]["reencoded_png"] >= 1
    assert man["disjointness_verified"]["atomic_group_splits"] == 0
    assert man["disjointness_verified"]["atomic_group_profile_splits"] == 0

    reloaded = ds_mod.load_from_disk(man["hf_dataset_dir"])
    assert len(reloaded["train"]) == 9 and len(reloaded["test"]) == 1
    assert reloaded["test"][0]["id"] == rvj.PLACEHOLDER_TEST_ROW_ID
    tool_row = next(r for r in reloaded["train"] if r["id"] == "rep_tool")
    assert tool_row["messages"][0]["role"] == "system"
    # EXIF orient=6 rotates 32x24 -> 24x32!
    r1_row = next(r for r in reloaded["train"] if r["id"] == "r_p1_a")
    assert r1_row["images"][0].size == (24, 32)
    del reloaded
    gc_mod.collect()

    # Live verify_splits v2 check passes 0 hard violations & preserves explicit domains
    vs_rep = vs_mod.verify_partitions({"train": [Path(man["train_records_jsonl"])], "synth_val": [ev_jsonl]})
    audit = rvj._audit_verify_splits_payload(vs_rep, label="Arm H")
    assert audit["passed"] is True and audit["hard_violations"] == 0
    assert audit["domain_image_counts"]["train"]["synthetic"] == 4
    assert audit["domain_image_counts"]["train"]["real"] == 6

    # allow_nl_modes=False filters NL real pair cleanly
    man_no_nl = rvj.build_arm_h_hybrid_dataset(
        spatial_jsonls=[s_jsonl],
        real_jsonls=[r_jsonl],
        replay_jsonl=rep_jsonl,
        output_dir=tmp_path / "arm_h_no_nl",
        eval_dedup_jsonls=[ev_jsonl],
        allow_nl_modes=False,
        min_spatial_token_share=0.50,
        max_replay_token_share=0.50,
        seed=42,
    )
    assert man_no_nl["split_counts"]["train_real"] == 2

    # Corrupt PNG fails closed
    bad_png = s_dir / "corrupt.png"
    bad_png.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRtruncated")
    with pytest.raises((OSError, SyntaxError, ValueError)):
        rvj._probe_and_encode_image_path(bad_png, png_cache={})

    # Sealed firewall blocks nested sealed record & sealed paths
    with pytest.raises(ValueError, match="Sealed-benchmark firewall"):
        rvj._assert_not_sealed_record({"partition": "train", "extra": {"split": "sealed_test_v2"}}, role="test")
    with pytest.raises(ValueError, match="Sealed-benchmark firewall"):
        rvj._assert_not_sealed_uri_or_path("hf://datasets/org/repo/inputs/synth/v5_cf_synth_p4d.tar.gz", role="test")
    with pytest.raises(ValueError, match="Eval-in-train firewall"):
        rvj._assert_not_sealed_uri_or_path("hf://datasets/org/repo/inputs/synth/v5_synth_val_p4d.tar.gz", role="test")


def test_arm_h_and_smpo_stage2_cli_dry_run_and_guards(tmp_path: Path) -> None:
    """Verify `--job arm-h` and `--job smpo-stage2` defaults, dry-run specs, AST bootstrap, and fail-closed guards."""
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    base_axes = {"if": 30, "knowledge": 30, "math": 29, "vqa_ocr": 30, "tool_calls": 29}
    axes_file = tmp_path / "base_axes.json"
    axes_file.write_text(json.dumps(base_axes), encoding="utf-8")

    # 1. arm-h dry-run + defaults + optional flags
    ah_args = rvj.parse_args(
        [
            "--job",
            "arm-h",
            "--include-kinect",
            "--include-v3b",
            "--synth-val-cf-uri",
            rvj.DEFAULT_HF_SYNTH_VAL_CF_P4D_URI,
            "--base-general-axes-json",
            str(axes_file),
            "--lora-r",
            "32",
            "--lora-alpha",
            "64",
            "--lora-dropout",
            "0.1",
            "--warmup-ratio",
            "0.08",
            "--weight-decay",
            "0.02",
            "--init-adapter-uri",
            "hf://datasets/BlackCat1337/gemma-trace-v5-private/runs/prev/ckpts/checkpoint-40",
            "--dry-run",
        ]
    )
    ah_res = rvj.launch_v5_job_colab(ah_args, repo_root=REPO_ROOT)
    assert ah_res["job"] == "arm-h" and ah_res["dry_run"] is True
    ah_spec = ah_res["spec"]
    assert ah_spec["allow_nl_modes"] is True and ah_spec["train_size"] == 0
    assert ah_spec["lora_r"] == 32 and ah_spec["lora_alpha"] == 64 and ah_spec["weight_decay"] == 0.02
    assert ah_spec["base_general_axes"] == base_axes
    assert "v5_train_p4d.tar.gz" in ah_spec["inputs"]["spatial_train_uris"][0]
    assert len(ah_spec["inputs"]["extra_real_uris"]) == 2
    assert "v5_synth_val_cf_p4d.tar.gz" in ah_spec["inputs"]["synth_val_cf"]
    boot_h = rvj.build_colab_job_bootstrap_script(ah_spec, job="arm-h")
    ast.parse(boot_h)
    assert "execute_arm_r_remote" in boot_h

    with pytest.raises(ValueError, match="synth_val_only"):
        rvj.launch_v5_job_colab(
            rvj.parse_args(["--job", "arm-h", "--select-on", "real_val_gate", "--dry-run"]), repo_root=REPO_ROOT
        )
    with pytest.raises(ValueError, match="init-adapter-uri"):
        rvj.launch_v5_job_colab(
            rvj.parse_args(["--job", "arm-h", "--init-adapter-eval-only", "--dry-run"]), repo_root=REPO_ROOT
        )
    with pytest.raises(ValueError, match="Sealed-benchmark firewall"):
        rvj.launch_v5_job_colab(
            rvj.parse_args(
                [
                    "--job",
                    "arm-h",
                    "--spatial-train-uris",
                    "hf://datasets/BlackCat1337/gemma-trace-v5-private/inputs/synth/v5_cf_synth_p4d.tar.gz",
                    "--dry-run",
                ]
            ),
            repo_root=REPO_ROOT,
        )
    with pytest.raises(ValueError, match="Sealed-benchmark firewall"):
        rvj.launch_v5_job_colab(
            rvj.parse_args(
                [
                    "--job",
                    "arm-h",
                    "--synth-val-uri",
                    "hf://datasets/BlackCat1337/gemma-trace-v5-private/inputs/bop/ycbv_sealed_cf_real.tar.gz",
                    "--dry-run",
                ]
            ),
            repo_root=REPO_ROOT,
        )

    # 2. smpo-stage2 dry-run + mandatory chosen_sft_ratio == 1.0 + XOR Stage-1 input guards
    sm_args = rvj.parse_args(
        [
            "--job",
            "smpo-stage2",
            "--stage1-adapter-uri",
            "hf://datasets/BlackCat1337/gemma-trace-v5-private/runs/v5_full_arm_h_p4d_01/adapter",
            "--stage1-lambda",
            "0.85",
            "--include-kinect",
            "--base-general-axes-json",
            str(axes_file),
            "--dry-run",
        ]
    )
    sm_res = rvj.launch_v5_job_colab(sm_args, repo_root=REPO_ROOT)
    sm_spec = sm_res["spec"]
    assert sm_res["job"] == "smpo-stage2" and sm_spec["chosen_sft_ratio"] == 1.0
    assert sm_spec["learning_rate"] == 5.0e-6 and sm_spec["max_length"] == 4096 and sm_spec["num_train_epochs"] == 1.0
    assert (
        sm_spec["smpo_beta"] == 1.0
        and sm_spec["smpo_initial_margin"] == 0.15
        and sm_spec["smpo_target_margin"] == 0.35
    )
    boot_sm = rvj.build_colab_job_bootstrap_script(sm_spec, job="smpo-stage2")
    ast.parse(boot_sm)
    assert "execute_smpo_stage2_remote" in boot_sm
    ast.parse(rvj._build_smpo_b2_preflight_snippet())
    sm_cmd = rvj._resolve_smpo_cmd(REPO_ROOT, tmp_path / "cfg.yaml")
    assert any("smpo" in part for part in sm_cmd)

    # XOR Stage-1 checks
    with pytest.raises(ValueError, match="EXACTLY ONE"):
        rvj.launch_v5_job_colab(rvj.parse_args(["--job", "smpo-stage2", "--dry-run"]), repo_root=REPO_ROOT)
    with pytest.raises(ValueError, match="EXACTLY ONE"):
        rvj.launch_v5_job_colab(
            rvj.parse_args(
                ["--job", "smpo-stage2", "--stage1-model-uri", "/m", "--stage1-adapter-uri", "/a", "--dry-run"]
            ),
            repo_root=REPO_ROOT,
        )
    # chosen_sft_ratio != 1.0 MUST fail closed!
    with pytest.raises(ValueError, match="chosen_sft_ratio == 1.0"):
        rvj.launch_v5_job_colab(
            rvj.parse_args(
                ["--job", "smpo-stage2", "--stage1-model-uri", "/m", "--smpo-chosen-sft-ratio", "0.75", "--dry-run"]
            ),
            repo_root=REPO_ROOT,
        )
    with pytest.raises(ValueError, match="initial_margin"):
        rvj.launch_v5_job_colab(
            rvj.parse_args(
                [
                    "--job",
                    "smpo-stage2",
                    "--stage1-model-uri",
                    "/m",
                    "--smpo-initial-margin",
                    "0.4",
                    "--smpo-target-margin",
                    "0.35",
                    "--dry-run",
                ]
            ),
            repo_root=REPO_ROOT,
        )
    with pytest.raises(ValueError, match="length budget"):
        rvj.launch_v5_job_colab(
            rvj.parse_args(
                [
                    "--job",
                    "smpo-stage2",
                    "--stage1-model-uri",
                    "/m",
                    "--max-length",
                    "3072",
                    "--max-prompt-length",
                    "3072",
                    "--max-completion-length",
                    "512",
                    "--dry-run",
                ]
            ),
            repo_root=REPO_ROOT,
        )

    valid_cfg = {
        "chosen_sft_ratio": 1.0,
        "padding_free": False,
        "dataloader_num_workers": 0,
        "eval_strategy": "no",
        "generate_eval_examples": False,
        "use_peft": True,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "beta": 1.0,
        "loss_type": "smooth_lower_bound",
        "use_margin_schedule": True,
        "initial_margin": 0.15,
        "target_margin": 0.35,
        "max_length": 4096,
        "max_prompt_length": 3072,
        "max_completion_length": 1024,
    }
    rvj._validate_smpo_config(valid_cfg)
    for bad_patch, err_pat in (
        ({"chosen_sft_ratio": True}, "chosen_sft_ratio"),
        ({"chosen_sft_ratio": 0.8}, "chosen_sft_ratio"),
        ({"resume_from_checkpoint": "/tmp/ckpt-40"}, "resume_from_checkpoint"),
        ({"padding_free": True}, "padding_free"),
        ({"dataloader_num_workers": 2}, "dataloader_num_workers"),
        ({"images_field": "images"}, "SFT-only"),
        ({"assistant_message_template": "<channel|>"}, "SFT-only"),
    ):
        with pytest.raises(ValueError, match=err_pat):
            rvj._validate_smpo_config({**valid_cfg, **bad_patch})

    # _validate_smpo_pair_summary guards
    good_sum = {
        "dry_run": False,
        "include_margin": False,
        "dataset_columns": ["images", "prompt", "chosen", "rejected"],
        "roundtrip_row0_verified": True,
        "split_counts": {"train": 120},
        "test_is_placeholder": False,
        "privilege_free_audit": {"verified": True, "all_hidden_chosen_are_abstentions": True},
    }
    assert rvj._validate_smpo_pair_summary(good_sum)["train_pairs"] == 120
    for bad_sum, pat in (
        ({**good_sum, "include_margin": True}, "include_margin"),
        ({**good_sum, "dataset_columns": ["images", "prompt", "chosen", "rejected", "margin"]}, "dataset_columns"),
        ({**good_sum, "roundtrip_row0_verified": False}, "roundtrip_row0_verified"),
        ({**good_sum, "split_counts": {"train": 10, "test": 1}, "test_is_placeholder": True}, "placeholder"),
        (
            {**good_sum, "privilege_free_audit": {"verified": False, "all_hidden_chosen_are_abstentions": False}},
            "privilege_free_audit",
        ),
    ):
        with pytest.raises(AssertionError, match=pat):
            rvj._validate_smpo_pair_summary(bad_sum)

    # _stage_dir_or_tar_artifact extracts local tar.gz safely and rejects missing marker
    ad_src = tmp_path / "ad_src" / "adapter"
    ad_src.mkdir(parents=True)
    (ad_src / "adapter_model.safetensors").write_bytes(b"fake")
    ad_tar = tmp_path / "ad.tar.gz"
    with tarfile.open(ad_tar, "w:gz") as tf:
        tf.add(ad_src, arcname="nested/adapter")
    located = rvj._stage_dir_or_tar_artifact(
        "test_ad",
        uri=str(ad_tar),
        dst_dir=tmp_path / "ad_out",
        logs_dir=tmp_path,
        env={},
        required_filename="adapter_model.safetensors",
    )
    assert (located / "adapter_model.safetensors").is_file()
    with pytest.raises(FileNotFoundError, match="missing_file.bin"):
        rvj._stage_dir_or_tar_artifact(
            "test_bad",
            uri=str(located),
            dst_dir=tmp_path / "ad_out2",
            logs_dir=tmp_path,
            env={},
            required_filename="missing_file.bin",
        )


def _ast_dataclass_field_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    names.add(stmt.target.id)
    return names


def test_resolved_sft_and_smpo_configs_pass_strict_hf_argument_parser(tmp_path: Path) -> None:
    """Gate-2 C1/M3: resolved SFT & SMPO YAMLs pass strict `HfArgumentParser.parse_dict` with `warmup_ratio` removed."""
    dc_mod = importlib.import_module("dataclasses")
    yaml_mod = importlib.import_module("yaml")
    tf_mod = importlib.import_module("transformers")
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")

    ta_fields = {f.name for f in dc_mod.fields(tf_mod.TrainingArguments)}
    # Simulate Transformers 5.24+ / Halo 1.3.0 removal of `warmup_ratio` even when running on older local transformers!
    ta_fields.discard("warmup_ratio")
    shared_trl_fields = {
        "model_name_or_path",
        "attn_implementation",
        "max_length",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
    }
    common_halo = _ast_dataclass_field_names(
        REPO_ROOT / "halo/configs/script_arguments.py"
    ) | _ast_dataclass_field_names(REPO_ROOT / "halo/configs/parallelism_arguments.py")
    sft_allowed = sorted(
        ta_fields
        | shared_trl_fields
        | {"packing"}
        | common_halo
        | _ast_dataclass_field_names(REPO_ROOT / "halo/configs/sft.py")
    )
    smpo_allowed = sorted(
        ta_fields
        | shared_trl_fields
        | common_halo
        | _ast_dataclass_field_names(REPO_ROOT / "halo/configs/preference.py")
    )
    assert "warmup_ratio" not in sft_allowed and "warmup_ratio" not in smpo_allowed
    sft_dc = dc_mod.make_dataclass("StrictHalo130SFTArgs", [(k, Any, None) for k in sft_allowed])
    smpo_dc = dc_mod.make_dataclass("StrictHalo130SMPOArgs", [(k, Any, None) for k in smpo_allowed])
    sft_parser = tf_mod.HfArgumentParser((sft_dc,))
    smpo_parser = tf_mod.HfArgumentParser((smpo_dc,))

    base_sft = yaml_mod.safe_load((REPO_ROOT / rvj.SFT_CONFIG_RELPATH).read_text(encoding="utf-8"))
    for job_nm in ("arm-r", "arm-s", "arm-h"):
        args_def = rvj.parse_args(["--job", job_nm, "--dry-run"])
        assert args_def.warmup_ratio is None and args_def.weight_decay is None
        spec_def = rvj.launch_v5_job_colab(args_def, repo_root=REPO_ROOT)["spec"]
        cfg_def = rvj._build_resolved_sft_config(
            base_sft,
            spec=spec_def,
            model_dir=tmp_path / "model_560",
            marker_override="<channel|>",
            dataset_dir=tmp_path / "ds",
            output_dir=tmp_path / "out",
            lora_r=spec_def["lora_r"],
            lora_alpha=spec_def["lora_alpha"],
            lora_dropout=spec_def["lora_dropout"],
            learning_rate=spec_def["learning_rate"],
            warmup_ratio=spec_def["warmup_ratio"],
            weight_decay=spec_def["weight_decay"],
            seed=42,
        )
        assert "warmup_ratio" not in cfg_def
        assert cfg_def["warmup_steps"] == 0.05
        assert "weight_decay" not in cfg_def
        sft_parser.parse_dict(cfg_def, allow_extra_keys=False)

        # Explicit overrides map --warmup-ratio -> fractional warmup_steps & set weight_decay only when supplied.
        args_ovr = rvj.parse_args(
            ["--job", job_nm, "--warmup-ratio", "0.08", "--weight-decay", "0.02", "--max-steps", "100", "--dry-run"]
        )
        spec_ovr = rvj.launch_v5_job_colab(args_ovr, repo_root=REPO_ROOT)["spec"]
        cfg_ovr = rvj._build_resolved_sft_config(
            base_sft,
            spec=spec_ovr,
            model_dir=tmp_path / "model_560",
            marker_override="<channel|>",
            dataset_dir=tmp_path / "ds",
            output_dir=tmp_path / "out",
            lora_r=spec_ovr["lora_r"],
            lora_alpha=spec_ovr["lora_alpha"],
            lora_dropout=spec_ovr["lora_dropout"],
            learning_rate=spec_ovr["learning_rate"],
            warmup_ratio=spec_ovr["warmup_ratio"],
            weight_decay=spec_ovr["weight_decay"],
            seed=42,
        )
        assert "warmup_ratio" not in cfg_ovr and cfg_ovr["warmup_steps"] == 0.08 and cfg_ovr["weight_decay"] == 0.02
        sft_parser.parse_dict(cfg_ovr, allow_extra_keys=False)

    # Confirm removed `warmup_ratio` fails BOTH our validator AND strict HfArgumentParser!
    with pytest.raises(ValueError, match="warmup_ratio"):
        rvj._validate_placeholder_test_sft_config({**base_sft, "warmup_ratio": 0.05})
    with pytest.raises(ValueError, match="warmup_ratio"):
        sft_parser.parse_dict({**cfg_def, "warmup_ratio": 0.05}, allow_extra_keys=False)

    base_smpo = yaml_mod.safe_load((REPO_ROOT / rvj.SMPO_CONFIG_RELPATH).read_text(encoding="utf-8"))
    for extra_cli, exp_wr, exp_wd, exp_has_init in (
        ([], 0.05, None, True),
        (
            ["--no-margin-schedule", "--warmup-ratio", "0.10", "--weight-decay", "0.01", "--max-steps", "20"],
            0.10,
            0.01,
            False,
        ),
    ):
        sm_args = rvj.parse_args(["--job", "smpo-stage2", "--stage1-model-uri", "/m", *extra_cli, "--dry-run"])
        sm_spec = rvj.launch_v5_job_colab(sm_args, repo_root=REPO_ROOT)["spec"]
        sm_cfg = rvj._build_resolved_smpo_config(
            base_smpo,
            spec=sm_spec,
            model_dir=tmp_path / "smpo_model",
            dataset_dir=tmp_path / "smpo_ds",
            output_dir=tmp_path / "smpo_out",
            lora_r=sm_spec["lora_r"],
            lora_alpha=sm_spec["lora_alpha"],
            lora_dropout=sm_spec["lora_dropout"],
            learning_rate=sm_spec["learning_rate"],
            warmup_ratio=sm_spec["warmup_ratio"],
            weight_decay=sm_spec["weight_decay"],
            max_length=sm_spec["max_length"],
            max_prompt_length=sm_spec["max_prompt_length"],
            max_completion_length=sm_spec["max_completion_length"],
            seed=42,
        )
        assert (
            "warmup_ratio" not in sm_cfg and "overwrite_output_dir" not in sm_cfg and sm_cfg["warmup_steps"] == exp_wr
        )
        assert isinstance(sm_cfg["dataset"], list) and len(sm_cfg["dataset"]) == 1
        assert ("weight_decay" in sm_cfg) == (exp_wd is not None)
        if exp_wd is not None:
            assert sm_cfg["weight_decay"] == exp_wd
        assert ("initial_margin" in sm_cfg) is exp_has_init
        smpo_parser.parse_dict(sm_cfg, allow_extra_keys=False)

    with pytest.raises(ValueError, match="warmup_ratio"):
        rvj._validate_smpo_config({**sm_cfg, "warmup_ratio": 0.05})
    with pytest.raises(ValueError, match="warmup_ratio"):
        smpo_parser.parse_dict({**sm_cfg, "warmup_ratio": 0.05}, allow_extra_keys=False)


def test_smpo_b2_preflight_snippet_executes_real_halo_render_and_all_row_lengths(tmp_path: Path) -> None:
    """Gate-2 C2/M6: run `_build_smpo_b2_preflight_snippet()` end-to-end against real Halo render fns + stub processor."""
    ds_mod = importlib.import_module("datasets")
    pil_mod = importlib.import_module("PIL.Image")
    sub_mod = importlib.import_module("subprocess")
    sys_mod = importlib.import_module("sys")
    yaml_mod = importlib.import_module("yaml")
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")

    tmpl_dir = tmp_path / "tmpl"
    up_dir = tmp_path / "upstream"
    tmpl_dir.mkdir()
    up_dir.mkdir()
    pc_json = json.dumps({"image_processor": {"max_soft_tokens": 560}})
    (tmpl_dir / "processor_config.json").write_text(pc_json, encoding="utf-8")
    (up_dir / "processor_config.json").write_text(pc_json, encoding="utf-8")
    (tmpl_dir / "chat_template.jinja").write_text("{% if not continue_same_model_turn %}{% endif %}", encoding="utf-8")
    (up_dir / "chat_template.jinja").write_text("{% if true %}{% endif %}", encoding="utf-8")

    def _mk_rows(long_last_row: bool = False) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        im = pil_mod.new("RGB", (24, 24), (12, 34, 56))
        for i in range(36):
            n_im = 1 + (i % 2)
            q = ("tok " * 2200) if (long_last_row and i == 35) else f"spatial question row {i}"
            parts = [{"type": "image", "text": None} for _ in range(n_im)] + [{"type": "text", "text": q}]
            rows.append(
                {
                    "images": [im.copy() for _ in range(n_im)],
                    "prompt": [{"role": "user", "content": parts}],
                    "chosen": [{"role": "assistant", "content": [{"type": "text", "text": "A"}]}],
                    "rejected": [{"role": "assistant", "content": [{"type": "text", "text": "B"}]}],
                }
            )
        return rows

    def _save_ds(dst: Path, rows: list[dict[str, Any]]) -> None:
        msg_feat = [
            {
                "role": ds_mod.Value("string"),
                "content": [{"type": ds_mod.Value("string"), "text": ds_mod.Value("string")}],
            }
        ]
        feats = ds_mod.Features(
            {
                "images": ds_mod.Sequence(ds_mod.Image()),
                "prompt": msg_feat,
                "chosen": msg_feat,
                "rejected": msg_feat,
            }
        )
        tr = ds_mod.Dataset.from_list(rows, features=feats)
        ds_mod.DatasetDict({"train": tr}).save_to_disk(str(dst))

    ds_ok = tmp_path / "ds_ok"
    ds_long = tmp_path / "ds_long"
    _save_ds(ds_ok, _mk_rows(long_last_row=False))
    _save_ds(ds_long, _mk_rows(long_last_row=True))

    cfg_ok = tmp_path / "smpo_ok.yaml"
    cfg_dict = {
        "chosen_sft_ratio": 1.0,
        "padding_free": False,
        "dataloader_num_workers": 0,
        "max_prompt_length": 2048,
        "max_completion_length": 256,
        "max_length": 2304,
        "bf16": False,
        "use_cpu": True,
        "output_dir": str(tmp_path / "out_smpo"),
    }
    cfg_ok.write_text(yaml_mod.safe_dump(cfg_dict), encoding="utf-8")

    snippet = rvj._build_smpo_b2_preflight_snippet()
    runner = (
        "import dataclasses, os, sys, types\n"
        "from typing import Any\n"
        "import torch\n"
        "import transformers\n"
        "transformers.TrainingArguments._setup_devices = property(lambda self: torch.device('cpu'))\n"
        "import yaml as _y\n"
        "if 'ruamel.yaml' not in sys.modules:\n"
        "    _rm = types.ModuleType('ruamel')\n"
        "    _ry = types.ModuleType('ruamel.yaml')\n"
        "    class _YAML:\n"
        "        def __init__(self, *a, **kw): pass\n"
        "        def load(self, stream): return _y.safe_load(stream.read_text(encoding='utf-8') if hasattr(stream, 'read_text') else stream)\n"
        "    _ry.YAML = _YAML\n"
        "    _rm.yaml = _ry\n"
        "    sys.modules['ruamel'] = _rm\n"
        "    sys.modules['ruamel.yaml'] = _ry\n"
        "if 'halo.models.introspection.unwrapping' not in sys.modules:\n"
        "    _unw = types.ModuleType('halo.models.introspection.unwrapping')\n"
        "    _unw.base_transformers_model = lambda m: m\n"
        "    _unw.plain_module_name = lambda m: type(m).__name__\n"
        "    _unw.unwrap_framework_wrappers = lambda m: m\n"
        "    sys.modules['halo.models.introspection.unwrapping'] = _unw\n"
        "sys.modules.setdefault('halo.kernels', types.ModuleType('halo.kernels'))\n"
        "sys.modules.setdefault('halo.kernels.hub_kernel_dispatch', types.ModuleType('halo.kernels.hub_kernel_dispatch'))\n"
        "if 'trl' not in sys.modules:\n"
        "    _trl = types.ModuleType('trl')\n"
        "    @dataclasses.dataclass\n"
        "    class ModelConfig:\n"
        "        model_name_or_path: str | None = None\n"
        "        attn_implementation: str | None = None\n"
        "        use_peft: bool = False\n"
        "        lora_r: int = 16\n"
        "        lora_alpha: int = 32\n"
        "        lora_dropout: float = 0.05\n"
        "        lora_target_modules: Any = None\n"
        "        def __post_init__(self): pass\n"
        "    _trl.ModelConfig = ModelConfig\n"
        "    sys.modules['trl'] = _trl\n"
        "if 'halo.configs.parallelism_arguments' not in sys.modules:\n"
        "    _pa = types.ModuleType('halo.configs.parallelism_arguments')\n"
        "    @dataclasses.dataclass\n"
        "    class ParallelismArguments:\n"
        "        expert_parallel_size: int = 1\n"
        "        fp32_experts: bool = False\n"
        "        moe_balancing: str = 'none'\n"
        "    _pa.ParallelismArguments = ParallelismArguments\n"
        "    sys.modules['halo.configs.parallelism_arguments'] = _pa\n"
        "omit_marker = os.environ.get('STUB_OMIT_MARKER') == '1'\n"
        "IMG_ID = 258880\n"
        "class _StubTok:\n"
        "    image_token_id = IMG_ID\n"
        "    def __call__(self, text, add_special_tokens=False):\n"
        "        toks = [1 if t != '<|image|>' else IMG_ID for t in text.split()]\n"
        "        return {'input_ids': toks}\n"
        "class _StubProc:\n"
        "    def __init__(self, is_up):\n"
        "        self.is_up = is_up\n"
        "        self.tokenizer = _StubTok()\n"
        "    def apply_chat_template(self, conv, tokenize=False, add_generation_prompt=False, enable_thinking=False, **kw):\n"
        "        out = ['<bos>']\n"
        "        for m in conv:\n"
        "            role = 'model' if m['role'] == 'assistant' else m['role']\n"
        "            c = m['content']\n"
        "            body = c if isinstance(c, str) else ' '.join('<|image|>' if p['type'] == 'image' else p['text'] for p in c)\n"
        "            if role == 'model':\n"
        "                lead = '' if (omit_marker and not self.is_up) else '<|channel>thought\\n<channel|>'\n"
        "                out.append(f'<|turn>model\\n{lead}{body}<turn|>\\n')\n"
        "            else:\n"
        "                out.append(f'<|turn>{role}\\n{body}<turn|>\\n')\n"
        "        if add_generation_prompt:\n"
        "            out.append('<|turn>model\\n<|channel>thought\\n<channel|>')\n"
        "        return ''.join(out)\n"
        "    def __call__(self, text, images=None, return_tensors=None):\n"
        "        raw = self.tokenizer(text, add_special_tokens=False)['input_ids']\n"
        "        ids = []\n"
        "        for t in raw:\n"
        "            if t == IMG_ID and images:\n"
        "                ids.extend([IMG_ID] * 560)\n"
        "            else:\n"
        "                ids.append(t)\n"
        "        return {'input_ids': [ids]}\n"
        "transformers.AutoProcessor.from_pretrained = classmethod(lambda cls, p, **kw: _StubProc('upstream' in str(p)))\n"
        "code = open(sys.argv.pop(1), encoding='utf-8').read()\n"
        "exec(compile(code, 'smpo_b2_preflight.py', 'exec'), {'__name__': '__main__'})\n"
    )
    snip_file = tmp_path / "snip.py"
    snip_file.write_text(snippet, encoding="utf-8")
    os_mod = importlib.import_module("os")
    env = {**os_mod.environ, "PYTHONPATH": str(REPO_ROOT)}

    def _run(ds_p: Path, cfg_p: Path, out_p: Path, *, extra_env: dict[str, str] | None = None) -> Any:
        run_env = {**env, **(extra_env or {})}
        return sub_mod.run(
            [
                sys_mod.executable,
                "-c",
                runner,
                str(snip_file),
                str(tmpl_dir),
                str(ds_p),
                str(cfg_p),
                str(out_p),
                str(up_dir),
            ],
            capture_output=True,
            text=True,
            env=run_env,
            check=False,
        )

    out_ok = tmp_path / "pf_ok.json"
    p_ok = _run(ds_ok, cfg_ok, out_ok)
    assert p_ok.returncode == 0, f"Preflight failed:\nSTDOUT:{p_ok.stdout}\nSTDERR:{p_ok.stderr}"
    res = json.loads(out_ok.read_text(encoding="utf-8"))
    assert res["preflight_passed"] is True and res["all_rows_checked"] == 36 and res["channel_close_hits"] == 0
    assert res["max_observed_prompt_tokens"] > 1120
    assert {c["n_images"] for c in res["sample_checks"]} == {1, 2}
    assert all(c["upstream_prefix_match"] for c in res["sample_checks"])

    # M6 negative: row 35 (far beyond first 3 sample rows!) exceeds max_prompt_length -> fails closed!
    p_long = _run(ds_long, cfg_ok, tmp_path / "pf_long.json")
    assert p_long.returncode != 0 and "Row 35 prompt len" in p_long.stderr

    # C2 negative: missing (B2) empty-thought marker in completion suffix -> fails closed!
    p_nomark = _run(ds_ok, cfg_ok, tmp_path / "pf_nomark.json", extra_env={"STUB_OMIT_MARKER": "1"})
    assert p_nomark.returncode != 0 and "missing B2 marker" in p_nomark.stderr

    # C1/C3 negative: removed warmup_ratio, overwrite_output_dir, undeclared key, or over-long completion -> fail closed!
    cfg_bad = tmp_path / "smpo_bad.yaml"
    cfg_bad.write_text(yaml_mod.safe_dump({**cfg_dict, "warmup_ratio": 0.05}), encoding="utf-8")
    p_wr = _run(ds_ok, cfg_bad, tmp_path / "pf_wr.json")
    assert p_wr.returncode != 0 and "warmup_ratio" in p_wr.stderr

    cfg_od = tmp_path / "smpo_od.yaml"
    cfg_od.write_text(yaml_mod.safe_dump({**cfg_dict, "overwrite_output_dir": True}), encoding="utf-8")
    p_od = _run(ds_ok, cfg_od, tmp_path / "pf_od.json")
    assert p_od.returncode != 0 and "overwrite_output_dir" in p_od.stderr

    cfg_unk = tmp_path / "smpo_unk.yaml"
    cfg_unk.write_text(yaml_mod.safe_dump({**cfg_dict, "bogus_undeclared_key": 123}), encoding="utf-8")
    p_unk = _run(ds_ok, cfg_unk, tmp_path / "pf_unk.json")
    assert p_unk.returncode != 0 and "bogus_undeclared_key" in p_unk.stderr

    cfg_short_c = tmp_path / "smpo_short_c.yaml"
    cfg_short_c.write_text(yaml_mod.safe_dump({**cfg_dict, "max_completion_length": 1}), encoding="utf-8")
    p_sc = _run(ds_ok, cfg_short_c, tmp_path / "pf_sc.json")
    assert p_sc.returncode != 0 and "chosen len" in p_sc.stderr


def test_arm_h_nested_provenance_bundle_id_and_domain_namespaced_pairs(tmp_path: Path) -> None:
    """Gate-2 H2/M7: nested `provenance_meta.bundle_id` / `pair_group_id` grouped atomically & namespaced by domain."""
    gc_mod = importlib.import_module("gc")
    ds_mod = importlib.import_module("datasets")
    pil_mod = importlib.import_module("PIL.Image")
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")

    s_dir, r_dir, rep_dir, ev_dir = (tmp_path / n for n in ("s", "r", "rep", "ev"))
    for d in (s_dir, r_dir, rep_dir, ev_dir):
        d.mkdir()
    for p, rgb in (
        (s_dir / "im1.png", (10, 40, 80)),
        (s_dir / "im2.png", (90, 20, 140)),
        (r_dir / "rim1.png", (20, 180, 60)),
        (r_dir / "rim2.png", (210, 70, 30)),
        (rep_dir / "v.png", (50, 50, 50)),
        (ev_dir / "e.png", (240, 240, 10)),
    ):
        pil_mod.new("RGB", (16, 16), rgb).save(p, format="PNG")

    synth_rows = [
        # Clean bundle #1: bundle_id ONLY inside provenance_meta!
        {
            "id": "sb1_a",
            "family_id": "fb1",
            "scene_id": "sb1",
            "task_family": "T2",
            "mode": "mcq_bare",
            "images": ["im1.png"],
            "question": "Is part A left of B?",
            "gold_text": "A",
            "provenance_meta": {"bundle_id": "bnd_nested_1"},
        },
        {
            "id": "sb1_b",
            "family_id": "fb1",
            "scene_id": "sb1",
            "task_family": "T2",
            "mode": "mcq_bare",
            "images": ["im2.png"],
            "question": "Is part B hidden now?",
            "gold_text": "B",
            "provenance_meta": {"bundle_id": "bnd_nested_1"},
        },
        # Clean bundle #2: bundle_id ONLY inside provenance_meta!
        {
            "id": "sb2_a",
            "family_id": "fb2",
            "scene_id": "sb2",
            "task_family": "T3",
            "mode": "mcq_bare",
            "images": ["im1.png"],
            "question": "Where is block C?",
            "gold_text": "C",
            "provenance_meta": {"bundle_id": "bnd_nested_2"},
        },
        {
            "id": "sb2_b",
            "family_id": "fb2",
            "scene_id": "sb2",
            "task_family": "T3",
            "mode": "mcq_bare",
            "images": ["im2.png"],
            "question": "Where is block D?",
            "gold_text": "A",
            "provenance_meta": {"bundle_id": "bnd_nested_2"},
        },
        # Tainted bundle: ONLY row a overlaps eval family_id -> row b MUST be dropped too!
        {
            "id": "sbt_a",
            "family_id": "fam_ev",
            "scene_id": "sbt",
            "task_family": "T2",
            "mode": "mcq_bare",
            "images": ["im1.png"],
            "question": "Tainted row A?",
            "gold_text": "A",
            "provenance_meta": {"bundle_id": "bnd_tainted"},
        },
        {
            "id": "sbt_b",
            "family_id": "fbt_ok",
            "scene_id": "sbt",
            "task_family": "T2",
            "mode": "mcq_bare",
            "images": ["im2.png"],
            "question": "Tainted mate B?",
            "gold_text": "B",
            "provenance_meta": {"bundle_id": "bnd_tainted"},
        },
        # Synthetic pair sharing local pair_group_id='shared_pg_1' with real pair below (must NOT collide!)
        {
            "id": "sp_a",
            "family_id": "fsp",
            "scene_id": "ssp",
            "task_family": "T1",
            "mode": "mcq_bare",
            "images": ["im1.png", "im2.png"],
            "question": "Synth pair A?",
            "gold_text": "A",
            "partner_id": "sp_b",
            "provenance_meta": {"pair_group_id": "shared_pg_1"},
        },
        {
            "id": "sp_b",
            "family_id": "fsp",
            "scene_id": "ssp",
            "task_family": "T1",
            "mode": "mcq_bare",
            "images": ["im2.png", "im1.png"],
            "question": "Synth pair B?",
            "gold_text": "B",
            "partner_id": "sp_a",
            "provenance_meta": {"pair_group_id": "shared_pg_1"},
        },
        # Sentinel bundle_id='none' must be ignored (not form an atomic group)
        {
            "id": "ssent",
            "family_id": "fsent",
            "scene_id": "ssent",
            "task_family": "T1",
            "mode": "mcq_bare",
            "images": ["im1.png"],
            "question": "Sentinel solo?",
            "gold_text": "A",
            "provenance_meta": {"bundle_id": "none"},
        },
    ]
    real_rows = [
        {
            "id": "rp_a",
            "family_id": "frp",
            "scene_id": "srp",
            "task_family": "T2",
            "mode": "mcq_bare",
            "images": ["rim1.png", "rim2.png"],
            "question": "Real pair A?",
            "gold_text": "A",
            "pair_group_id": "shared_pg_1",
            "partner_id": "rp_b",
        },
        {
            "id": "rp_b",
            "family_id": "frp",
            "scene_id": "srp",
            "task_family": "T2",
            "mode": "mcq_bare",
            "images": ["rim2.png", "rim1.png"],
            "question": "Real pair B?",
            "gold_text": "B",
            "pair_group_id": "shared_pg_1",
            "partner_id": "rp_a",
        },
    ]
    replay_rows = [
        {"id": "rep0", "slice": "math", "images": [], "question": "2+2?", "gold_text": "4"},
        {"id": "rep1", "slice": "vqa_ocr", "images": ["v.png"], "question": "Code?", "gold_text": "7"},
    ]
    eval_rows = [
        {
            "id": "ev0",
            "family_id": "fam_ev",
            "scene_id": "sev",
            "images": ["e.png"],
            "question": "Holdout?",
            "gold_text": "yes",
        }
    ]

    s_j, r_j, rep_j, ev_j = (
        s_dir / "records.jsonl",
        r_dir / "records.jsonl",
        rep_dir / "rep.jsonl",
        ev_dir / "ev.jsonl",
    )
    for p, items in ((s_j, synth_rows), (r_j, real_rows), (rep_j, replay_rows), (ev_j, eval_rows)):
        p.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    man = rvj.build_arm_h_hybrid_dataset(
        spatial_jsonls=[s_j],
        real_jsonls=[r_j],
        replay_jsonl=rep_j,
        output_dir=tmp_path / "out",
        eval_dedup_jsonls=[ev_j],
        allow_nl_modes=True,
        min_spatial_token_share=0.50,
        max_replay_token_share=0.50,
        seed=42,
    )
    assert man["comparison_design"] == "full_corpus_hybrid_nl"
    assert man["t1_t2_t3_ratios_applied"] is False
    assert man["skipped_counts"]["synthetic_eval_id_overlap"] == 1
    assert man["skipped_counts"]["synthetic_tainted_atomic_group"] == 1
    assert man["split_counts"]["train_synthetic"] == 7 and man["split_counts"]["train_real"] == 2
    assert man["disjointness_verified"]["atomic_groups_count"] == 4
    assert man["disjointness_verified"]["atomic_group_splits"] == 0
    assert man["disjointness_verified"]["atomic_group_profile_splits"] == 0

    reloaded = ds_mod.load_from_disk(man["hf_dataset_dir"])
    prof_by_id = {r["id"]: r["prompt_profile"] for r in reloaded["train"]}
    assert "sbt_a" not in prof_by_id and "sbt_b" not in prof_by_id
    assert prof_by_id["sb1_a"] == prof_by_id["sb1_b"]
    assert prof_by_id["sb2_a"] == prof_by_id["sb2_b"]
    assert prof_by_id["sp_a"] == prof_by_id["sp_b"]
    assert prof_by_id["rp_a"] == prof_by_id["rp_b"]
    del reloaded
    gc_mod.collect()

    # Broken synthetic pair cardinality (singleton) must fail closed!
    bad_s_j = s_dir / "bad_card.jsonl"
    bad_s_j.write_text(
        json.dumps(
            {
                "id": "solo_pg",
                "family_id": "f1",
                "scene_id": "s1",
                "task_family": "T1",
                "mode": "mcq_bare",
                "images": ["im1.png"],
                "question": "Q?",
                "gold_text": "A",
                "provenance_meta": {"pair_group_id": "lonely"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid synthetic pair_group_id cardinality"):
        rvj.build_arm_h_hybrid_dataset(
            spatial_jsonls=[bad_s_j], real_jsonls=[r_j], replay_jsonl=rep_j, output_dir=tmp_path / "out_bad", seed=42
        )

    # Non-reciprocal synthetic partner_id must fail closed!
    bad_rec_j = s_dir / "bad_rec.jsonl"
    bad_rec_j.write_text(
        "\n".join(
            json.dumps(x)
            for x in (
                {
                    "id": "x_a",
                    "family_id": "fx",
                    "scene_id": "sx",
                    "task_family": "T1",
                    "mode": "mcq_bare",
                    "images": ["im1.png"],
                    "question": "Q1?",
                    "gold_text": "A",
                    "pair_group_id": "pgx",
                    "partner_id": "x_b",
                },
                {
                    "id": "x_b",
                    "family_id": "fx",
                    "scene_id": "sx",
                    "task_family": "T1",
                    "mode": "mcq_bare",
                    "images": ["im2.png"],
                    "question": "Q2?",
                    "gold_text": "B",
                    "pair_group_id": "pgx",
                    "partner_id": "wrong_id",
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-reciprocal synthetic partner IDs"):
        rvj.build_arm_h_hybrid_dataset(
            spatial_jsonls=[bad_rec_j], real_jsonls=[r_j], replay_jsonl=rep_j, output_dir=tmp_path / "out_rec", seed=42
        )


def test_gate2_h1_h3_m1_m4_m8_and_low_guards(tmp_path: Path) -> None:
    """Gate-2 H1/H3/M1/M4/M8/LOW: un-truncated 4-grams, adapter lineage, min_correct override, eval-only lambda, strict ints."""
    pil_mod = importlib.import_module("PIL.Image")
    hfj = importlib.import_module("gemma_trace.train.hf_jobs_train_eval")
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")

    # H1 + M8: un-truncated text_4gram_per_scope_counts catches hidden replay leak past 25-item slice!
    preview_25 = [{"pair": "train <-> synth_val", "scope": "train_vs_eval", "ngram": f"a{i} b c d"} for i in range(25)]
    hidden_leak = {
        "total_violations": 25,
        "full_total_violations": 31,
        "violation_counts": {"text_4gram": 25},
        "full_violation_counts": {"text_4gram": 31},
        "text_4gram_total_count": 31,
        "text_4gram_per_scope_counts": {
            "replay_vs_general_check": 1,
            "train_non_replay_vs_general_check": 0,
            "train_vs_eval": 30,
            "total_shared": 31,
        },
        "violations": {"text_4gram": preview_25},
    }
    with pytest.raises(AssertionError, match="text_4gram_replay_or_general_check"):
        rvj._audit_verify_splits_payload(hidden_leak, label="Arm H", allow_spatial_vs_gc_4grams=True)

    clean_30_with_gc_nl = {
        "total_violations": 25,
        "full_total_violations": 30,
        "violation_counts": {"text_4gram": 25},
        "full_violation_counts": {"text_4gram": 30},
        "text_4gram_total_count": 30,
        "text_4gram_per_scope_counts": {
            "replay_vs_general_check": 0,
            "train_non_replay_vs_general_check": 2,
            "train_vs_eval": 30,
            "total_shared": 30,
        },
        "violations": {"text_4gram": preview_25},
    }
    with pytest.raises(AssertionError, match="text_4gram_replay_or_general_check"):
        rvj._audit_verify_splits_payload(clean_30_with_gc_nl, label="Arm S", allow_spatial_vs_gc_4grams=False)
    ok_nl = rvj._audit_verify_splits_payload(clean_30_with_gc_nl, label="Arm H", allow_spatial_vs_gc_4grams=True)
    assert ok_nl["untruncated_scope_audit"] is True
    assert ok_nl["diagnostic_spatial_text_4gram_count"] == 30
    assert ok_nl["diagnostic_spatial_vs_general_check_text_4gram_count"] == 2

    # Live verify_splits.py integration with >25 spatial 4-grams + 1 replay leak sorting AFTER index 25 (#424 H1!)
    vs_mod = importlib.import_module("gemma_trace.scripts.verify_splits")
    vs_dir = tmp_path / "vs_live"
    vs_dir.mkdir()
    shared_prompts = [f"alpha{i:02d} beta{i:02d} gamma{i:02d} delta{i:02d}" for i in range(30)]
    tr_live = vs_dir / "tr.jsonl"
    sv_live = vs_dir / "sv.jsonl"
    gc_live = vs_dir / "gc.jsonl"
    tr_live.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": f"sp_{i}",
                        "family_id": f"fs_{i}",
                        "scene_id": f"ss_{i}",
                        "domain": "synthetic",
                        "question": p,
                    }
                )
                for i, p in enumerate(shared_prompts)
            ]
            + [
                json.dumps(
                    {"id": "rep_leak", "domain": "replay", "task_family": "replay", "question": "zzz1 zzz2 zzz3 zzz4"}
                )
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sv_live.write_text(
        "\n".join(
            json.dumps(
                {"id": f"ev_{i}", "family_id": f"fe_{i}", "scene_id": f"se_{i}", "domain": "synthetic", "question": p}
            )
            for i, p in enumerate(shared_prompts)
        )
        + "\n",
        encoding="utf-8",
    )
    gc_live.write_text(
        json.dumps({"id": "gc_0", "question": "zzz1 zzz2 zzz3 zzz4"}) + "\n",
        encoding="utf-8",
    )
    live_rep = vs_mod.verify_partitions({"train": [tr_live], "synth_val": [sv_live], "general_check": [gc_live]})
    assert live_rep["text_4gram_per_scope_counts"]["replay_vs_general_check"] == 1
    assert live_rep["text_4gram_per_scope_counts"]["train_vs_eval"] == 30
    with pytest.raises(AssertionError, match="text_4gram_replay_or_general_check"):
        rvj._audit_verify_splits_payload(live_rep, label="Arm H", allow_spatial_vs_gc_4grams=True)

    # Legacy payload at cap (25 items) without text_4gram_per_scope_counts MUST fail closed!
    with pytest.raises(AssertionError, match="text_4gram_missing_untruncated_scope_counts"):
        rvj._audit_verify_splits_payload(
            {"violation_counts": {"text_4gram": 25}, "violations": {"text_4gram": preview_25}}
        )

    # H3: adapter_lineage.json refusal + legacy _tmp_init_merged refusal + compact staging + periodic uploader!
    ad_ok = tmp_path / "ad_ok"
    ad_ok.mkdir()
    (ad_ok / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/tmp/gemma-4-26B-A4B-it-560"}))
    (ad_ok / rvj.ADAPTER_LINEAGE_FILENAME).write_text(json.dumps({"standalone_on_pinned_base": True}))
    assert rvj._assert_standalone_base_adapter(ad_ok, consumer="test")["standalone_on_pinned_base"] is True

    ad_cont = tmp_path / "ad_cont"
    ad_cont.mkdir()
    (ad_cont / rvj.ADAPTER_LINEAGE_FILENAME).write_text(
        json.dumps(
            {"standalone_on_pinned_base": False, "requires_base_type": "merged_init_adapter", "source_run_id": "r1"}
        )
    )
    with pytest.raises(ValueError, match="non-standalone adapter"):
        rvj._assert_standalone_base_adapter(ad_cont, consumer="smpo-stage2")

    ad_legacy = tmp_path / "ad_legacy"
    ad_legacy.mkdir()
    (ad_legacy / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "/content/x/_tmp_init_merged"})
    )
    with pytest.raises(ValueError, match="_tmp_init_merged"):
        rvj._assert_standalone_base_adapter(ad_legacy, consumer="smpo-stage2")

    (ad_cont / "adapter_model.safetensors").write_bytes(b"ok")
    staged = hfj._stage_compact_upload_dir(
        tmp_path / "stg", final_adapter=ad_cont, reports_dir=tmp_path / "no_r", logs_dir=tmp_path / "no_l"
    )
    assert (staged / "adapter" / rvj.ADAPTER_LINEAGE_FILENAME).is_file()

    # Periodic uploader embeds adapter_lineage.json in staged checkpoint-N
    sft_out = tmp_path / "sft_out"
    ck40 = sft_out / "checkpoint-40"
    ck40.mkdir(parents=True)
    (ck40 / "adapter_model.safetensors").write_bytes(b"w")
    (ck40 / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "/tmp/m"}))
    (ck40 / "trainer_state.json").write_text(
        json.dumps({"log_history": [{"rewards/margins": 0.25, "sft_loss/chosen": 0.4}]})
    )
    base_m = tmp_path / "base_m"
    base_m.mkdir()
    captured_lin: list[dict[str, Any]] = []

    def _fake_up(stage_dir: Path, **_kw: Any) -> dict[str, Any]:
        captured_lin.append(json.loads((stage_dir / rvj.ADAPTER_LINEAGE_FILENAME).read_text(encoding="utf-8")))
        return {"ok": True}

    up = rvj._PeriodicAdapterUploader(
        sft_out=sft_out,
        work_root=tmp_path / "wk",
        model_560=base_m,
        repo_id="BlackCat1337/gemma-trace-v5-private",
        repo_type="dataset",
        repo_prefix="runs/r1",
        run_id="r1",
        stable_sec=0.0,
        lineage_payload={"standalone_on_pinned_base": False, "requires_base_type": "stage1_merged_model"},
        upload_fn=_fake_up,
    )
    assert up.scan_once() == ["checkpoint-40"]
    assert captured_lin == [{"standalone_on_pinned_base": False, "requires_base_type": "stage1_merged_model"}]

    # LOW: _preserve_latest_trainer_state keeps SMPO margins when final_adapter is output root
    rvj._preserve_latest_trainer_state(sft_out, sft_out)
    sm_met = rvj._extract_smpo_metrics_summary(sft_out, tmp_path / "missing.log")
    assert sm_met["last_reward_margin"] == 0.25 and sm_met["last_chosen_sft_loss"] == 0.4

    # M4: --init-adapter-eval-only rejects --init-adapter-lambda != 1.0
    for jnm in ("arm-r", "arm-s", "arm-h"):
        with pytest.raises(ValueError, match="init-adapter-lambda"):
            rvj.launch_v5_job_colab(
                rvj.parse_args(
                    [
                        "--job",
                        jnm,
                        "--init-adapter-uri",
                        "/ad",
                        "--init-adapter-eval-only",
                        "--init-adapter-lambda",
                        "0.85",
                        "--dry-run",
                    ]
                ),
                repo_root=REPO_ROOT,
            )

    # M1: explicit base_general_acc_pct can both relax (146/150) and tighten (149/150) per-seed min_correct
    def _mk_sw(nc: int) -> dict[str, Any]:
        return {
            "0.85": {
                "synth_val": {
                    "P1": {
                        "metrics": {
                            "per_seed": {
                                "42": {"t2_t3_scene_macro_pct": 80.0, "item_accuracy": 80.0, "F_plus_pct": 5.0}
                            }
                        }
                    }
                },
                "general_check_mean_accuracy_pct": round(nc / 1.5, 4),
                "general_check_by_seed": {"42": {"metrics": {"n_items": 150, "n_correct": nc}}},
            }
        }

    # M1 / HIGH-4: default clamps floor at 148/150; allow_below_default_floor=True explicitly permits relaxation
    _, _, gr_clamp, ok_clamp = rvj._select_arm_s_wise_ft_lambda(
        _mk_sw(146), primary_prof="P1", prim_lam=0.85, prim_key="0.85", base_general_acc_pct=97.3333
    )
    assert ok_clamp is False and gr_clamp["0.85"]["general_check_min_correct"] == 148
    _, _, gr_relax, ok_relax = rvj._select_arm_s_wise_ft_lambda(
        _mk_sw(146),
        primary_prof="P1",
        prim_lam=0.85,
        prim_key="0.85",
        base_general_acc_pct=97.3333,
        allow_below_default_floor=True,
    )
    assert ok_relax is True and gr_relax["0.85"]["general_check_min_correct"] == 146
    _, _, gr_tight, ok_tight = rvj._select_arm_s_wise_ft_lambda(
        _mk_sw(148), primary_prof="P1", prim_lam=0.85, prim_key="0.85", base_general_acc_pct=99.3333
    )
    assert ok_tight is False and gr_tight["0.85"]["general_check_min_correct"] == 149

    # LOW: float lora_r/lora_alpha rejected; case-insensitive axis collisions rejected; cf_synth regex; icc_profile; missing eval JSONL
    with pytest.raises(ValueError, match="lora_r"):
        rvj._validate_lora_and_optim_hparams(
            lora_r=8.7, lora_alpha=16, lora_dropout=0.05, warmup_ratio=0.05, weight_decay=None, learning_rate=2e-5
        )
    with pytest.raises(ValueError, match="lora_alpha"):
        rvj._validate_lora_and_optim_hparams(
            lora_r=8, lora_alpha=16.5, lora_dropout=0.05, warmup_ratio=0.05, weight_decay=None, learning_rate=2e-5
        )
    with pytest.raises(ValueError, match="Ambiguous"):
        rvj._extract_axes_correct_counts(
            {"IF": 30, "if": 29, "knowledge": 30, "math": 30, "vqa_ocr": 30, "tool_calls": 30}
        )
    with pytest.raises(ValueError, match="colliding axes"):
        rvj._extract_general_metrics(
            {
                "n_items": 150,
                "n_correct": 148,
                "mean_accuracy_pct": 98.667,
                "axes": {
                    "Kn": {"n": 30, "n_correct": 30},
                    "knowledge": {"n": 30, "n_correct": 29},
                    "if": {"n": 30, "n_correct": 30},
                    "math": {"n": 30, "n_correct": 30},
                    "vqa_ocr": {"n": 30, "n_correct": 30},
                    "tool_calls": {"n": 30, "n_correct": 29},
                },
            }
        )
    rvj._assert_not_sealed_record({"id": "train_cf_synthetic_001", "source": "cf_synthetic_p4d"}, role="test")
    with pytest.raises(ValueError, match="Sealed-benchmark firewall"):
        rvj._assert_not_sealed_uri_or_path("hf://datasets/org/repo/inputs/synth/v5_cf_synth_p4d.tar.gz", role="test")
    icc_bytes = b"dummy-icc-profile-payload"
    icc_png = tmp_path / "rot_icc.png"
    im_icc = pil_mod.new("RGB", (20, 10), (10, 20, 30))
    ex = im_icc.getexif()
    ex[274] = 6
    im_icc.save(icc_png, format="PNG", exif=ex, icc_profile=icc_bytes)
    enc_icc = rvj._probe_and_encode_image_path(icc_png, png_cache={})
    with pil_mod.open(importlib.import_module("io").BytesIO(enc_icc["bytes"])) as re_im:
        assert re_im.size == (10, 20) and re_im.info.get("icc_profile") == icc_bytes
    with pytest.raises(FileNotFoundError, match="Eval holdout JSONL"):
        rvj._load_eval_holdout_index([tmp_path / "does_not_exist.jsonl"], sha_cache={})


def test_carbon_gate2_union_find_merge_wrapper_symlink_and_firewalls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Gate-2 Carbon CRITICAL-1/2/3, HIGH-1/4/5/6, MEDIUM-3, and M7/LOW regression suite."""
    gc_mod = importlib.import_module("gc")
    os_mod = importlib.import_module("os")
    shutil_mod = importlib.import_module("shutil")
    ds_mod = importlib.import_module("datasets")
    pil_mod = importlib.import_module("PIL.Image")
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")

    # 1. CRITICAL-1: union-find links multi-pair CF bundle across T1/T2/T3 + cross-mode open_abstain/yes_no pair!
    s_dir, r_dir, rep_dir, ev_dir = (tmp_path / n for n in ("s", "r", "rep", "ev"))
    for d in (s_dir, r_dir, rep_dir, ev_dir):
        d.mkdir()
    for p, rgb in (
        (s_dir / "a.png", (10, 20, 30)),
        (s_dir / "b.png", (40, 50, 60)),
        (r_dir / "ra.png", (70, 80, 90)),
        (r_dir / "rb.png", (100, 110, 120)),
        (rep_dir / "v.png", (130, 140, 150)),
        (ev_dir / "e.png", (200, 210, 220)),
    ):
        pil_mod.new("RGB", (16, 16), rgb).save(p, format="PNG")

    synth_rows = [
        # Single bundle_id spanning TWO pair_group_ids + T1/T2/T3 + open_abstain/yes_no!
        {
            "id": "mp_1a",
            "family_id": "fmp",
            "scene_id": "none",
            "real_scene_id": "null",
            "task_family": "T1",
            "mode": "yes_no",
            "images": ["a.png"],
            "question": "Is part visible?",
            "gold_text": "yes",
            "pair_group_id": "pg_mp_1",
            "bundle_id": "bnd_multi_1",
            "certificate": {"hdri_ids": ["hdri_01", "none"], "scene_id": "sc_nested_cert"},
        },
        {
            "id": "mp_1b",
            "family_id": "fmp",
            "scene_id": "sc_nested_cert",
            "task_family": "T1",
            "mode": "open_abstain",
            "images": ["b.png"],
            "question": "Is part visible behind wall?",
            "gold_text": "cannot determine because occluded",
            "pair_group_id": "pg_mp_1",
            # Partial bundle_id: intentionally omitted on mp_1b to verify union-find bridges via pg_mp_1!
        },
        {
            "id": "mp_2a",
            "family_id": "fmp",
            "scene_id": "sc_nested_cert",
            "task_family": "T2",
            "mode": "mcq_bare",
            "images": ["a.png", "b.png"],
            "question": "Which side is block?",
            "gold_text": "A",
            "pair_group_id": "pg_mp_2",
            "provenance_meta": {"bundle_id": "bnd_multi_1"},
        },
        {
            "id": "mp_2b",
            "family_id": "fmp",
            "scene_id": "sc_nested_cert",
            "task_family": "T3",
            "mode": "short_answer",
            "images": ["b.png", "a.png"],
            "question": "What moved closer?",
            "gold_text": "blue block",
            "pair_group_id": "pg_mp_2",
            "meta": {"bundle_id": "bnd_multi_1"},
        },
        # Tainted multi-pair bundle: taint on pg_t_1 MUST drop pg_t_2 bridged via bnd_taint_multi!
        {
            "id": "tm_1a",
            "family_id": "fam_ev",
            "scene_id": "stm",
            "task_family": "T2",
            "mode": "mcq_bare",
            "images": ["a.png"],
            "question": "Tainted 1a?",
            "gold_text": "A",
            "pair_group_id": "pg_t_1",
            "bundle_id": "bnd_taint_multi",
        },
        {
            "id": "tm_1b",
            "family_id": "ftm_ok",
            "scene_id": "stm",
            "task_family": "T2",
            "mode": "mcq_bare",
            "images": ["b.png"],
            "question": "Tainted 1b?",
            "gold_text": "B",
            "pair_group_id": "pg_t_1",
        },
        {
            "id": "tm_2a",
            "family_id": "ftm_ok",
            "scene_id": "stm",
            "task_family": "T3",
            "mode": "mcq_bare",
            "images": ["a.png"],
            "question": "Tainted 2a?",
            "gold_text": "C",
            "pair_group_id": "pg_t_2",
            "bundle_id": "bnd_taint_multi",
        },
        {
            "id": "tm_2b",
            "family_id": "ftm_ok",
            "scene_id": "stm",
            "task_family": "T3",
            "mode": "mcq_bare",
            "images": ["b.png"],
            "question": "Tainted 2b?",
            "gold_text": "A",
            "pair_group_id": "pg_t_2",
        },
    ]
    real_rows = [
        # Cross-mode open_abstain + yes_no real pair
        {
            "id": "r_yn",
            "family_id": "fr1",
            "scene_id": "sr1",
            "task_family": "T1",
            "mode": "yes_no",
            "images": ["ra.png", "rb.png"],
            "question": "Is bracket upright?",
            "gold_text": "yes",
            "pair_group_id": "rpg_1",
        },
        {
            "id": "r_oa",
            "family_id": "fr1",
            "scene_id": "sr1",
            "task_family": "T1",
            "mode": "open_abstain",
            "images": ["rb.png", "ra.png"],
            "question": "Is hidden bolt tight?",
            "gold_text": "cannot tell hidden",
            "pair_group_id": "rpg_1",
        },
    ]
    replay_rows = [
        {"id": "rep_0", "slice": "math", "images": [], "question": "3+5?", "gold_text": "8"},
        {"id": "rep_1", "slice": "vqa_ocr", "images": ["v.png"], "question": "Label?", "gold_text": "X"},
    ]
    eval_rows = [
        {
            "id": "ev0",
            "family_id": "fam_ev",
            "scene_id": "sev",
            "images": ["e.png"],
            "question": "Eval?",
            "gold_text": "A",
        }
    ]
    sj, rj, repj, evj = s_dir / "records.jsonl", r_dir / "records.jsonl", rep_dir / "rep.jsonl", ev_dir / "ev.jsonl"
    for p, items in ((sj, synth_rows), (rj, real_rows), (repj, replay_rows), (evj, eval_rows)):
        p.write_text("\n".join(json.dumps(x) for x in items) + "\n", encoding="utf-8")

    for sd in (1, 7, 42, 99):
        man = rvj.build_arm_h_hybrid_dataset(
            spatial_jsonls=[sj],
            real_jsonls=[rj],
            replay_jsonl=repj,
            output_dir=tmp_path / f"ah_{sd}",
            eval_dedup_jsonls=[evj],
            allow_nl_modes=True,
            min_spatial_token_share=0.50,
            max_replay_token_share=0.50,
            seed=sd,
        )
        assert man["split_counts"]["train_synthetic"] == 4
        assert man["skipped_counts"]["synthetic_tainted_atomic_group"] == 3
        dv = man["disjointness_verified"]
        assert dv["atomic_groups_count"] == 2  # 1 unified 4-row synth component + 1 cross-mode real pair!
        assert dv["bundle_groups_count"] == 1 and dv["pair_groups_count"] == 3
        assert dv["bundle_group_splits"] == 0 and dv["bundle_group_profile_splits"] == 0
        assert dv["pair_group_splits"] == 0 and dv["pair_group_profile_splits"] == 0
        ds = ds_mod.load_from_disk(man["hf_dataset_dir"])
        profs = {r["id"]: r["prompt_profile"] for r in ds["train"]}
        assert len({profs["mp_1a"], profs["mp_1b"], profs["mp_2a"], profs["mp_2b"]}) == 1
        assert profs["r_yn"] == profs["r_oa"]
        del ds
        gc_mod.collect()

    # Check sentinel sanitization & nested certificate extraction on train_records.jsonl (HIGH-5!)
    tr_recs = [
        json.loads(line)
        for line in (tmp_path / "ah_42" / "train_records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    mp1a = next(r for r in tr_recs if r["id"] == "mp_1a")
    assert mp1a["scene_id"] == "sc_nested_cert"
    assert mp1a["hdri_ids"] == ["hdri_01"]
    assert "real_scene_id" not in mp1a

    # M7: train_size too small for min atomic unit raises clear ValueError instead of empty domain!
    with pytest.raises(ValueError, match="leaving 0"):
        rvj.build_arm_h_hybrid_dataset(
            spatial_jsonls=[sj],
            real_jsonls=[rj],
            replay_jsonl=repj,
            output_dir=tmp_path / "ah_tiny",
            eval_dedup_jsonls=[evj],
            train_size=3,
            seed=42,
        )

    # 2. CRITICAL-2: _merge_adapter_with_vision_check stages temp wrapper pinned to base_dir.resolve() & cleans up!
    ad_dir = tmp_path / "stale_adapter"
    base_dir = tmp_path / "explicit_stage1_base"
    out_merged = tmp_path / "merged_out"
    rep_out = tmp_path / "reps"
    log_out = tmp_path / "logs"
    for d in (ad_dir, base_dir, rep_out, log_out):
        d.mkdir()
    orig_acfg = {"r": 16, "base_model_name_or_path": rvj.PINNED_MODEL_ID}
    (ad_dir / "adapter_config.json").write_text(json.dumps(orig_acfg), encoding="utf-8")
    (ad_dir / "adapter_model.safetensors").write_bytes(b"weights")
    (base_dir / "config.json").write_text("{}", encoding="utf-8")
    seen_wrapper_paths: list[Path] = []
    seen_wrapper_base: list[str] = []

    def _fake_stage_cmd(cmd: list[str], _log: Path, **_kw: Any) -> dict[str, Any]:
        if "merge_peft_adapters.py" in cmd[1]:
            w_dir = Path(cmd[cmd.index("--adapter_dir") + 1])
            seen_wrapper_paths.append(w_dir)
            seen_wrapper_base.append(
                json.loads((w_dir / "adapter_config.json").read_text(encoding="utf-8"))["base_model_name_or_path"]
            )
            assert (w_dir / "adapter_model.safetensors").read_bytes() == b"weights"
            out_merged.mkdir(parents=True, exist_ok=True)
            (out_merged / "model.safetensors").write_bytes(b"merged")
        elif "verify_pilot_artifacts.py" in cmd[1]:
            oj = Path(cmd[cmd.index("--output-json") + 1])
            oj.write_text(
                json.dumps(
                    {
                        "base_manifest_sha256": "abc",
                        "merged_manifest_sha256": "abc",
                        "vision_frozen_verified": True,
                        "matched": True,
                    }
                ),
                encoding="utf-8",
            )
        return {"returncode": 0, "seconds": 0.01}

    monkeypatch.setattr(rvj, "_run_stage_cmd", _fake_stage_cmd)
    rvj._merge_adapter_with_vision_check(
        ws=tmp_path,
        adapter_dir=ad_dir,
        base_dir=base_dir,
        vision_ref_dir=base_dir,
        output_dir=out_merged,
        reports_dir=rep_out,
        logs_dir=log_out,
        child_env={},
        tag="t_wrap",
    )
    assert seen_wrapper_base == [base_dir.resolve().as_posix()]
    assert not seen_wrapper_paths[0].exists()
    assert (
        json.loads((ad_dir / "adapter_config.json").read_text(encoding="utf-8"))["base_model_name_or_path"]
        == rvj.PINNED_MODEL_ID
    )

    # 3. HIGH-1: _assert_no_symlinks_under allows links to model_560 & rejects links into train_base_dir / dangling!
    m560 = tmp_path / "m560"
    tbase = tmp_path / "tbase"
    md = tmp_path / "md"
    for d in (m560, tbase, md):
        d.mkdir()
    (m560 / "v.safetensors").write_bytes(b"vis")
    (tbase / "lm.safetensors").write_bytes(b"lm")
    try:
        os_mod.symlink((m560 / "v.safetensors").resolve(), md / "v.safetensors")
        symlinks_supported = True
    except OSError:
        symlinks_supported = False
    if symlinks_supported:
        rvj._assert_no_symlinks_under(md, tbase, label="md")
        os_mod.symlink((tbase / "lm.safetensors").resolve(), md / "lm.safetensors")
        with pytest.raises(RuntimeError, match="dependent symlink"):
            rvj._assert_no_symlinks_under(md, tbase, label="md")
        (md / "lm.safetensors").unlink()
        shutil_mod.rmtree(tbase)
        assert (md / "v.safetensors").read_bytes() == b"vis"

    # 4. HIGH-4: inline JSON string base_general_axes + base-3seed seed completeness check!
    with pytest.raises(ValueError, match="status='running'"):
        rvj._load_base_general_axes_spec(
            {
                "status": "running",
                "seeds": [42, 43],
                "metrics_summary": {
                    "general_check_150": {
                        "42": {"axes": {"if": 30, "knowledge": 30, "math": 29, "vqa_ocr": 30, "tool_calls": 29}}
                    }
                },
            }
        )
    with pytest.raises(ValueError, match="missing seeds \\['43'\\]"):
        rvj._load_base_general_axes_spec(
            {
                "status": "passed",
                "seeds": [42, 43],
                "metrics_summary": {
                    "general_check_150": {
                        "42": {"axes": {"if": 30, "knowledge": 30, "math": 29, "vqa_ocr": 30, "tool_calls": 29}}
                    }
                },
            }
        )
    sw_str = {
        "0.85": {
            "synth_val": {
                "P1": {
                    "metrics": {
                        "per_seed": {"42": {"t2_t3_scene_macro_pct": 80.0, "item_accuracy": 80.0, "F_plus_pct": 5.0}}
                    }
                }
            },
            "general_check_mean_accuracy_pct": 98.6667,
            "general_check_by_seed": {
                "42": {
                    "metrics": {
                        "n_items": 150,
                        "n_correct": 148,
                        "axes": {"if": 30, "knowledge": 30, "math": 28, "vqa_ocr": 30, "tool_calls": 30},
                    }
                }
            },
        }
    }
    _, _, gr_s, ok_s = rvj._select_arm_s_wise_ft_lambda(
        sw_str,
        primary_prof="P1",
        prim_lam=0.85,
        prim_key="0.85",
        base_general_axes='{"if":30,"knowledge":30,"math":29,"vqa_ocr":30,"tool_calls":29}',
    )
    assert ok_s is False and gr_s["0.85"]["general_zero_drop_enforced"] is True

    # 5. HIGH-5 & HIGH-6: missing eval image fails closed, unknown train domain rejected, regex tightening, 8-gram GC guard!
    bad_ev = tmp_path / "bad_ev.jsonl"
    bad_ev.write_text(json.dumps({"id": "e1", "images": ["missing_img.png"]}) + "\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Eval holdout image"):
        rvj._load_eval_holdout_index([bad_ev], sha_cache={})
    with pytest.raises(AssertionError, match="unknown"):
        rvj._audit_verify_splits_payload(
            {"violations": {}, "partitions": {"train": {"domain_image_counts": {"synthetic": 5, "unknown": 2}}}},
            label="Arm H",
            require_no_unknown_train_domain=True,
        )
    for bad_uri in ("hf://datasets/o/r/ycbv_test.tar.gz", "hf://datasets/o/r/ycb_v/records.jsonl"):
        with pytest.raises(ValueError, match="Sealed-benchmark firewall"):
            rvj._assert_not_sealed_uri_or_path(bad_uri, role="test")
    for bad_ev_uri in (
        "hf://datasets/o/r/tless_val.tar.gz",
        "hf://datasets/o/r/synth_val.tar.gz",
        "hf://datasets/o/r/vqa_ocr.jsonl",
    ):
        with pytest.raises(ValueError, match="Eval-in-train firewall"):
            rvj._assert_not_sealed_uri_or_path(bad_ev_uri, role="test", block_eval_val=True)
    with pytest.raises(ValueError, match="Eval-in-train firewall"):
        rvj._assert_not_sealed_record({"id": "x1", "dataset": "tless_val"}, role="test")

    gc_j = tmp_path / "gc_150.jsonl"
    tr_ok = tmp_path / "tr_ok.jsonl"
    tr_8g = tmp_path / "tr_8g.jsonl"
    gc_j.write_text(
        json.dumps({"id": "g1", "question": "What is the exact capital city of ancient Macedonia in history?"}) + "\n",
        encoding="utf-8",
    )
    tr_ok.write_text(
        json.dumps({"id": "t1", "question": "What is the exact color of the cube?"}) + "\n", encoding="utf-8"
    )
    tr_8g.write_text(
        json.dumps({"id": "t2", "question": "Tell me what is the exact capital city of ancient Macedonia now"}) + "\n",
        encoding="utf-8",
    )
    assert rvj._assert_no_gc_exact_or_8gram_overlap([tr_ok], gc_j, label="Arm H")["ngram8_hits"] == 0
    with pytest.raises(AssertionError, match="8-gram"):
        rvj._assert_no_gc_exact_or_8gram_overlap([tr_8g], gc_j, label="Arm H")

    # 6. MEDIUM-3 + bool pre-cast guard + overwrite_output_dir validator
    sm_ns = rvj.parse_args(["--job", "smpo-stage2", "--stage1-model-uri", "/m", "--dry-run"])
    assert sm_ns.lambdas == "0.5,0.75,1.0" and sm_ns.primary_lambda == 0.75
    sm_dry = rvj.launch_v5_job_colab(sm_ns, repo_root=REPO_ROOT)["spec"]
    assert sorted(sm_dry["lambdas"]) == [0.5, 0.75, 1.0] and sm_dry["primary_lambda"] == 0.75
    ah_ns = rvj.parse_args(["--job", "arm-h", "--dry-run"])
    assert ah_ns.lambdas == "0.7,0.85,1.0" and ah_ns.primary_lambda == 0.85
    custom_ns = rvj.parse_args(["--job", "arm-h", "--lambdas", "0.5,0.6,1.0", "--dry-run"])
    assert custom_ns.primary_lambda == 0.6
    sm_ns.smpo_chosen_sft_ratio = True
    with pytest.raises(ValueError, match="chosen_sft_ratio == 1.0"):
        rvj.launch_v5_job_colab(sm_ns, repo_root=REPO_ROOT)
    with pytest.raises(ValueError, match="overwrite_output_dir"):
        rvj._validate_smpo_config({"overwrite_output_dir": True, "chosen_sft_ratio": 1.0})


def test_assemble_phash_max_hamming_option_a_validation_and_forwarding() -> None:
    """Option (A) `#490`: default stays 8, `-1` accepted/validated, invalid rejected, verify_splits stays fail-closed."""
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    avd = importlib.import_module("gemma_trace.train.assemble_v45_dataset")

    ns_def = rvj.parse_args(["--job", "arm-s", "--dry-run"])
    assert ns_def.assemble_phash_max_hamming == rvj.DEFAULT_PHASH_MAX_HAMMING == 8
    spec_def = rvj.launch_v5_job_colab(ns_def, repo_root=REPO_ROOT)["spec"]
    assert spec_def["assemble_phash_max_hamming"] == 8

    ns_skip = rvj.parse_args(["--job", "arm-s", "--assemble-phash-max-hamming", "-1", "--dry-run"])
    assert ns_skip.assemble_phash_max_hamming == -1
    spec_skip = rvj.launch_v5_job_colab(ns_skip, repo_root=REPO_ROOT)["spec"]
    assert spec_skip["assemble_phash_max_hamming"] == -1

    for bad in (-2, 65, True, False, 1.5, "-1"):
        with pytest.raises(ValueError, match="assemble_phash_max_hamming"):
            rvj._validate_assemble_phash_max_hamming(bad)

    ns_bad = rvj.parse_args(["--job", "arm-s", "--assemble-phash-max-hamming", "-2", "--dry-run"])
    with pytest.raises(ValueError, match="assemble_phash_max_hamming"):
        rvj.launch_v5_job_colab(ns_bad, repo_root=REPO_ROOT)

    src = (REPO_ROOT / "gemma_trace" / "train" / "run_v5_colab_jobs.py").read_text(encoding="utf-8")
    assert '"--phash-max-hamming",\n                            str(assemble_phash),' in src
    assert 'vs_rep.get("synth_secondary_check") is not True' in src

    assert (
        avd._image_matches_index(["sha_a"], [0], {"sha_a"}, [0], -1, img_dct_phashes=[0], ref_dct_phashes=[0])
        == "sha256"
    )
    assert (
        avd._image_matches_index(["sha_a"], [0], {"sha_b"}, [0], -1, img_dct_phashes=[0], ref_dct_phashes=[0]) is None
    )
    assert (
        avd._image_matches_index(["sha_a"], [0], {"sha_b"}, [0], 8, img_dct_phashes=[0], ref_dct_phashes=[0])
        == "phash"
    )


def test_smpo_clip_overrides_answer_only_pretokenize_and_dry_run(tmp_path: Path) -> None:
    """Verify SMPO Bug A+B zero-`halo/**`-edit fix: clip overrides, answer-only split, PNG SHA preservation, CLI."""
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    yaml_mod = importlib.import_module("yaml")
    ds_mod = importlib.import_module("datasets")
    pil_img = importlib.import_module("PIL.Image")

    # 1. `_parse_optional_smpo_clip_arg` parsing & bounds.
    assert rvj._parse_optional_smpo_clip_arg("", flag_name="--smpo-min-log-prob", kind="min_log_prob") == (False, None)
    assert rvj._parse_optional_smpo_clip_arg(None, flag_name="--smpo-min-log-prob", kind="min_log_prob") == (
        False,
        None,
    )
    assert rvj._parse_optional_smpo_clip_arg("none", flag_name="--smpo-min-log-prob", kind="min_log_prob") == (
        True,
        None,
    )
    assert rvj._parse_optional_smpo_clip_arg(
        "NULL", flag_name="--smpo-lower-clip-percentile", kind="lower_clip_percentile"
    ) == (
        True,
        None,
    )
    assert rvj._parse_optional_smpo_clip_arg("-12.0", flag_name="--smpo-min-log-prob", kind="min_log_prob") == (
        True,
        -12.0,
    )
    assert rvj._parse_optional_smpo_clip_arg(
        "0.05", flag_name="--smpo-lower-clip-percentile", kind="lower_clip_percentile"
    ) == (
        True,
        0.05,
    )
    for bad_mlp in ("0.0", "1.5", True, "nan", "abc"):
        with pytest.raises(ValueError, match="smpo-min-log-prob"):
            rvj._parse_optional_smpo_clip_arg(bad_mlp, flag_name="--smpo-min-log-prob", kind="min_log_prob")
    for bad_lcp in ("0.0", "-0.1", "0.6", False, "inf"):
        with pytest.raises(ValueError, match="smpo-lower-clip-percentile"):
            rvj._parse_optional_smpo_clip_arg(
                bad_lcp, flag_name="--smpo-lower-clip-percentile", kind="lower_clip_percentile"
            )

    # 2. `_build_resolved_smpo_config` omits clip keys by default and emits explicit YAML null when disabled.
    base_cfg = yaml_mod.safe_load((REPO_ROOT / rvj.SMPO_CONFIG_RELPATH).read_text(encoding="utf-8"))
    common_kw: dict[str, Any] = {
        "model_dir": Path("/tmp/m"),
        "dataset_dir": Path("/tmp/d"),
        "output_dir": Path("/tmp/o"),
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "learning_rate": 4e-6,
        "warmup_ratio": 0.1,
        "weight_decay": 0.0,
        "max_length": 3072,
        "max_prompt_length": 2816,
        "max_completion_length": 256,
        "seed": 42,
    }
    cfg_def = rvj._build_resolved_smpo_config(base_cfg, spec={"smpo_loss_type": "sigmoid"}, **common_kw)
    assert "min_log_prob" not in cfg_def and "lower_clip_percentile" not in cfg_def

    cfg_null = rvj._build_resolved_smpo_config(
        base_cfg,
        spec={"smpo_loss_type": "sigmoid", "smpo_min_log_prob": None, "smpo_lower_clip_percentile": None},
        **common_kw,
    )
    assert "min_log_prob" in cfg_null and cfg_null["min_log_prob"] is None
    assert "lower_clip_percentile" in cfg_null and cfg_null["lower_clip_percentile"] is None
    dumped = yaml_mod.safe_dump(cfg_null, sort_keys=False)
    assert "min_log_prob: null" in dumped and "lower_clip_percentile: null" in dumped
    assert yaml_mod.safe_load(dumped)["min_log_prob"] is None

    with pytest.raises(ValueError, match="min_log_prob"):
        rvj._validate_smpo_config({**cfg_def, "min_log_prob": 0.0})
    with pytest.raises(ValueError, match="lower_clip_percentile"):
        rvj._validate_smpo_config({**cfg_def, "lower_clip_percentile": 0.75})

    # 3. Answer-only text extraction & token-ID invariants.
    p_base = "<|turn>user\nQ<turn|>\n"
    m = rvj.SMPO_B2_MARKER
    c_suf = f"{m}A<turn|>\n"
    r_suf = f"{m}C<turn|>\n"
    ptxt, c_ans, r_ans = rvj._extract_answer_only_smpo_texts(
        p_base, c_suf, r_suf, full_chosen=p_base + c_suf, full_rejected=p_base + r_suf, row_index=0
    )
    assert ptxt == p_base + m and c_ans == "A<turn|>" and r_ans == "C<turn|>"

    ins_c = f"{m}evidence: absent\nseen: none\nanswer: no\nnext: none<turn|>\n"
    ins_r = f"{m}evidence: hidden\nseen: none\nanswer: unknown\nnext: left<turn|>\n"
    _, ic, ir = rvj._extract_answer_only_smpo_texts(
        p_base, ins_c, ins_r, full_chosen=p_base + ins_c, full_rejected=p_base + ins_r, row_index=1
    )
    assert ic.endswith("<turn|>") and not ic.endswith("\n") and ir.endswith("<turn|>")

    with pytest.raises(AssertionError, match="missing exact \\(B2\\) marker"):
        rvj._extract_answer_only_smpo_texts(
            p_base, "A<turn|>\n", r_suf, full_chosen=p_base + "A<turn|>\n", full_rejected=p_base + r_suf
        )
    with pytest.raises(AssertionError, match="does not end with"):
        rvj._extract_answer_only_smpo_texts(
            p_base, f"{m}A<turn|>\n\n", r_suf, full_chosen=p_base + f"{m}A<turn|>\n\n", full_rejected=p_base + r_suf
        )
    with pytest.raises(AssertionError, match="answer body .* is empty"):
        rvj._extract_answer_only_smpo_texts(
            p_base, f"{m}<turn|>\n", r_suf, full_chosen=p_base + f"{m}<turn|>\n", full_rejected=p_base + r_suf
        )

    rvj._validate_answer_only_smpo_token_ids(
        [236776, 106], [236778, 106], turn_close_id=106, max_completion_length=256
    )
    for bad_c, bad_r, pat in (
        ([106], [236778, 106], "len >= 2"),
        ([236776, 106], [236776, 106], "chosen_input_ids == rejected_input_ids"),
        ([236776, 107], [236778, 106], "turn_close_id=106"),
        ([101, 236776, 106], [236778, 106], "forbidden header/channel"),
        ([236776, 106], [105, 236778, 106], "forbidden header/channel"),
    ):
        with pytest.raises(AssertionError, match=pat):
            rvj._validate_answer_only_smpo_token_ids(bad_c, bad_r, turn_close_id=106, max_completion_length=256)

    # 4. Syntax-compile both remote snippets cleanly.
    compile(rvj._build_smpo_answer_only_pretokenize_snippet(), "<smpo_pretok>", "exec")
    compile(rvj._build_smpo_b2_preflight_snippet(), "<smpo_preflight>", "exec")

    # 5. Real HF `datasets` `Image(decode=False)` -> `cast(VLM_SMPO_FEATURES)` round-trip preserves exact PNG bytes.
    buf = io.BytesIO()
    pil_img.new("RGB", (16, 16), (17, 133, 211)).save(buf, format="PNG")
    raw_png = buf.getvalue()
    raw_sha = hashlib.sha256(raw_png).hexdigest()
    raw_feats = ds_mod.Features(
        {
            "images": ds_mod.Sequence(ds_mod.Image(decode=False)),
            "prompt": ds_mod.Value("string"),
            "chosen": ds_mod.Value("string"),
            "rejected": ds_mod.Value("string"),
        }
    )
    raw_ds = ds_mod.Dataset.from_dict(
        {"images": [[{"bytes": raw_png, "path": "x.png"}]], "prompt": ["p"], "chosen": ["c"], "rejected": ["r"]},
        features=raw_feats,
    )
    vlm_feats = ds_mod.Features(
        {
            "prompt_text": ds_mod.Value("string"),
            "prompt_overlap": ds_mod.Value("int64"),
            "images": ds_mod.Sequence(ds_mod.Image()),
            "chosen_input_ids": ds_mod.Sequence(ds_mod.Value("int64")),
            "rejected_input_ids": ds_mod.Sequence(ds_mod.Value("int64")),
        }
    )
    prep = (
        raw_ds.remove_columns(["prompt", "chosen", "rejected"])
        .add_column("prompt_text", [ptxt])
        .add_column("prompt_overlap", [0])
        .add_column("chosen_input_ids", [[236776, 106]])
        .add_column("rejected_input_ids", [[236778, 106]])
        .select_columns(list(vlm_feats.keys()))
        .cast(vlm_feats)
    )
    save_dir = tmp_path / "vlm_smpo_ansonly"
    ds_mod.DatasetDict({"train": prep}).save_to_disk(str(save_dir))
    reloaded = ds_mod.load_from_disk(str(save_dir))["train"]
    assert list(reloaded.column_names) == list(vlm_feats.keys())
    re_bytes = reloaded.cast_column("images", ds_mod.Sequence(ds_mod.Image(decode=False)))[0]["images"][0]["bytes"]
    assert hashlib.sha256(re_bytes).hexdigest() == raw_sha

    # 6. CLI `parse_args` + `--dry-run` wiring & invalid repeat rejection.
    ns = rvj.parse_args(
        [
            "--job",
            "smpo-stage2",
            "--stage1-model-uri",
            "/m",
            "--smpo-loss-type",
            "sigmoid",
            "--smpo-min-log-prob",
            "none",
            "--smpo-lower-clip-percentile",
            "none",
            "--smpo-pretokenize-answer-only",
            "--absent-false-abstention-repeat",
            "3",
            "--dry-run",
        ]
    )
    dry_spec = rvj.launch_v5_job_colab(ns, repo_root=REPO_ROOT)["spec"]
    assert dry_spec["smpo_min_log_prob"] is None and "smpo_min_log_prob" in dry_spec
    assert dry_spec["smpo_lower_clip_percentile"] is None and "smpo_lower_clip_percentile" in dry_spec
    assert dry_spec["smpo_pretokenize_answer_only"] is True
    assert dry_spec["absent_false_abstention_repeat"] == 3

    ns_bad = rvj.parse_args(
        ["--job", "smpo-stage2", "--stage1-model-uri", "/m", "--absent-false-abstention-repeat", "0", "--dry-run"]
    )
    with pytest.raises(ValueError, match="absent-false-abstention-repeat"):
        rvj.launch_v5_job_colab(ns_bad, repo_root=REPO_ROOT)


def test_init_child_env_disables_halo_flex_sliding_on_sm120_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """SM120 (Colab G4 / RTX PRO 6000) sets HALO_FLEX_SLIDING=0 while A100/H100/B200 stay untouched."""
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    monkeypatch.delenv("HALO_FLEX_SLIDING", raising=False)

    monkeypatch.setattr(
        rvj.subprocess, "run", lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout="12.0\n", stderr="")
    )
    assert rvj._gpu_needs_disable_flex_sliding() is True
    env_g4 = rvj._init_child_env({}, tmp_path)
    assert env_g4.get("HALO_FLEX_SLIDING") == "0"

    for cap in ("8.0\n", "9.0\n", "10.0\n"):
        monkeypatch.setattr(
            rvj.subprocess, "run", lambda *_a, _c=cap, **_kw: subprocess.CompletedProcess([], 0, stdout=_c, stderr="")
        )
        assert rvj._gpu_needs_disable_flex_sliding() is False
        assert "HALO_FLEX_SLIDING" not in rvj._init_child_env({}, tmp_path)

    # Explicit user env override is preserved even on SM120.
    monkeypatch.setattr(
        rvj.subprocess, "run", lambda *_a, **_kw: subprocess.CompletedProcess([], 0, stdout="12.0\n", stderr="")
    )
    monkeypatch.setenv("HALO_FLEX_SLIDING", "1")
    assert rvj._init_child_env({}, tmp_path).get("HALO_FLEX_SLIDING") == "1"


def test_smpo_stage2_accepts_null_stage1_init_lambda(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """When stage1_init_adapter_uri is omitted, spec carries stage1_init_lambda=None and must not crash float()."""
    rvj = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    monkeypatch.setattr(rvj, "_query_gpu_mem_mb", lambda: None)
    spec = {
        "job": "smpo-stage2",
        "run_id": "smpo_null_init_lam",
        "work_root": str(tmp_path),
        "stage1_adapter_uri": "/tmp/fake_stage1_adapter",
        "stage1_init_adapter_uri": None,
        "stage1_init_lambda": None,
        "stage1_anchor": None,
        "stage1_lambda": 1.0,
        "chosen_sft_ratio": 1.0,
        "select_on": "synth_val_only",
        "inputs": {},
    }
    # Passes stage1_init_lambda validation and reaches the GPU hardware check instead of raising TypeError.
    with pytest.raises(RuntimeError, match="nvidia-smi detected no GPU"):
        rvj.execute_smpo_stage2_remote(spec)


def test_prepare_gemma4_sft_template_dir_cross_os_copy_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When os.symlink and os.link fail (Windows without Dev Mode / cross-drive / dirs), fall back cleanly to copy."""
    cte = importlib.import_module("gemma_trace.train.colab_train_eval")
    base_dir = tmp_path / "base_snap"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"model_type": "gemma4"}\n', encoding="utf-8")
    (base_dir / "chat_template.jinja").write_bytes(
        f"{cte.GEMMA4_EMPTY_THOUGHT_ANCHOR}\n{cte._GEMMA4_INFERENCE_GEN_ANCHOR}\n".encode()
    )
    (base_dir / "tokenizer_config.json").write_text('{"bos_token": "<bos>"}\n', encoding="utf-8")
    sub = base_dir / "assets"
    sub.mkdir()
    (sub / "chart.png").write_bytes(b"pngdata")

    def _fail_os(*_a, **_kw):
        raise OSError(1314, "privilege not held")

    monkeypatch.setattr(cte.os, "symlink", _fail_os)
    monkeypatch.setattr(cte.os, "link", _fail_os)

    dst_dir = tmp_path / "sft_copy_fallback"
    info = cte.prepare_gemma4_sft_template_dir(base_dir, dst_dir)
    assert info["symlinked_entries"] == 0
    assert info["hardlink_fallbacks"] == 0
    assert info["copy_fallbacks"] >= 3
    assert (dst_dir / "config.json").is_file()
    assert (dst_dir / "assets" / "chart.png").read_bytes() == b"pngdata"
    assert (dst_dir / "chat_template.jinja").is_file()
