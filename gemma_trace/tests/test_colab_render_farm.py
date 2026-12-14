#!/usr/bin/env python3
"""Unit tests for `gemma_trace/factory/colab_render_farm.py` safety and audit invariants."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import gemma_trace.factory.colab_render_farm as crf  # noqa: E402


def test_build_colab_wsl_command_shell_free_preserves_special_chars() -> None:
    secret_env = 'HF_TOKEN=hf_$HOME"quote`tick space'
    cmd = crf.build_colab_wsl_command(
        ["exec", "-s", "demo", "--env", secret_env, "-f", "/tmp/a b.py"],
        config_path="/tmp/cfg.json",
        use_wsl=True,
    )
    assert cmd[:5] == ["wsl", "-d", crf.DEFAULT_WSL_DISTRO, "--exec", "/usr/bin/env"]
    assert "sh" not in cmd
    assert "-c" not in cmd
    assert f"HOME={crf.DEFAULT_COLAB_HOME}" in cmd
    assert secret_env in cmd
    assert "/tmp/a b.py" in cmd

    redacted = crf._redact_cli_args(["exec", "--env", secret_env, "--env=OTHER=abc$1"])
    assert "hf_$HOME" not in " ".join(redacted)
    assert "abc$1" not in " ".join(redacted)
    assert "HF_TOKEN=<REDACTED>" in redacted
    assert "--env=OTHER=<REDACTED>" in redacted


def test_colab_session_timeout_expired_stops_vm_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(crf.time, "sleep", lambda _s: None)
    calls: list[list[str]] = []

    class TimeoutThenSuccessClient(crf.ColabCLIClient):
        def __init__(self) -> None:
            super().__init__(use_wsl=False)
            self.new_calls = 0

        def run_cmd(self, colab_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            args_list = list(colab_args)
            calls.append(args_list)
            if args_list[0] == "new":
                self.new_calls += 1
                if self.new_calls == 1:
                    raise subprocess.TimeoutExpired(cmd=args_list, timeout=300)
            return subprocess.CompletedProcess(args_list, 0, stdout="", stderr="")

    client = TimeoutThenSuccessClient()
    with crf.ColabSession(
        client,
        session_name="s-timeout",
        gpu="L4",
        config_path="/tmp/cfg_t.json",
        provision_retries=2,
        provision_backoff_sec=0.0,
    ):
        pass

    assert [c[0] for c in calls] == ["new", "stop", "new", "stop"]

    # Also verify persistent TimeoutExpired still issues `colab stop` before raising!
    calls.clear()

    class AlwaysTimeoutClient(crf.ColabCLIClient):
        def __init__(self) -> None:
            super().__init__(use_wsl=False)

        def run_cmd(self, colab_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            args_list = list(colab_args)
            calls.append(args_list)
            if args_list[0] == "new":
                raise subprocess.TimeoutExpired(cmd=args_list, timeout=300)
            return subprocess.CompletedProcess(args_list, 0, stdout="", stderr="")

    with (
        pytest.raises(subprocess.TimeoutExpired),
        crf.ColabSession(
            AlwaysTimeoutClient(),
            session_name="s-orphan-guard",
            gpu="L4",
            config_path="/tmp/cfg_o.json",
            provision_retries=2,
            provision_backoff_sec=0.0,
        ),
    ):
        pass

    assert [c[0] for c in calls if c[0] == "stop"]
    assert any(c == ["stop", "-s", "s-orphan-guard"] for c in calls)


def test_upload_file_to_gdrive_resolves_binary_via_which(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "report.json"
    target.write_text('{"ok": true}\n', encoding="utf-8")
    seen_cmd: list[str] = []

    monkeypatch.setattr(crf.shutil, "which", lambda name: r"C:\tools\gdrive.CMD" if name == "gdrive" else None)

    def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        seen_cmd.extend(cmd)
        return subprocess.CompletedProcess(
            cmd, 0, stdout="Uploaded: report.json (ID: 1AbCdEfGhIjKlMnOpQrStUv)", stderr=""
        )

    monkeypatch.setattr(crf.subprocess, "run", _fake_run)
    res = crf.upload_file_to_gdrive(target, parent_folder_id="1tyOq4L_Lv_wRAYhG6qZ7CTMng45wKjta")
    assert seen_cmd[0] == r"C:\tools\gdrive.CMD"
    assert res["drive_id"] == "1AbCdEfGhIjKlMnOpQrStUv"


def test_success_without_drive_id_keeps_the_file_and_does_not_repeat_upload(tmp_path: Path, monkeypatch):
    target = tmp_path / "report.json"
    target.write_text("{}", encoding="utf-8")
    calls = []

    def no_receipt(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="Completed", stderr="")

    monkeypatch.setattr(crf.subprocess, "run", no_receipt)
    with pytest.raises(RuntimeError, match="no file ID"):
        crf.upload_file_to_gdrive(target, parent_folder_id="test-parent")
    assert len(calls) == 1
    assert target.read_text(encoding="utf-8") == "{}"


@pytest.mark.parametrize("cleanup,upload_succeeds", [(True, True), (False, True), (True, False)])
def test_bootstrap_cleans_only_its_successfully_uploaded_source_bundle(tmp_path, cleanup, upload_succeeds):
    trace = tmp_path / "gemma_trace"
    (trace / "factory").mkdir(parents=True)
    (trace / "factory" / "module.py").write_text("value = 1\n", encoding="utf-8")
    session = Mock(spec=crf.ColabSession)
    session.session_name = "repeat"
    assets = tmp_path / "gemma_trace_repeat.tar.gz"
    assets.write_bytes(b"user-owned assets")
    session.exec_file.return_value = 'COLAB_BOOTSTRAP_JSON:{"status":"ready"}'
    options = {"trace_dir": trace, "scratch_dir": tmp_path, "install_blender": False, "assets_tar": str(assets)}

    if upload_succeeds:
        receipt = crf._sync_and_bootstrap_session(session, cleanup_local_tar=cleanup, **options)
        assert receipt["bundle"]["local_retained"] == (not cleanup)
        assert session.upload.call_args_list[1].args[0] == assets
    else:
        session.upload.side_effect = RuntimeError("source upload failed")
        with pytest.raises(RuntimeError, match="source upload failed"):
            crf._sync_and_bootstrap_session(session, cleanup_local_tar=cleanup, **options)

    source_bundle = session.upload.call_args_list[0].args[0]
    assert source_bundle != assets
    assert source_bundle.exists() == (not cleanup or not upload_succeeds)
    assert assets.read_bytes() == b"user-owned assets"


def test_failed_drive_upload_preserves_local_tarball_in_shard_and_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_dir = Path(__file__).resolve().parents[1]
    local_out = tmp_path / "run_out"
    scratch_dir = tmp_path / "scratch"

    class FakeSession:
        def __init__(self, *_a: Any, session_name: str, **_kw: Any) -> None:
            self.session_name = session_name

        def __enter__(self) -> FakeSession:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def upload(self, *_a: Any, **_kw: Any) -> None:
            return None

        def download(self, remote_path: str, local_path: str | Path, **_kw: Any) -> None:
            p = Path(local_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            if remote_path.endswith(".tar.gz"):
                p.write_bytes(b"FAKE_TAR_BYTES")
            elif remote_path.endswith(".json"):
                p.write_text("{}\n", encoding="utf-8")
            else:
                p.write_text("", encoding="utf-8")

        def exec_file(self, script_path: str | Path, **_kw: Any) -> str:
            name = Path(script_path).name
            if name.startswith("bootstrap_"):
                return 'COLAB_BOOTSTRAP_JSON:{"status":"ready"}'
            if name.startswith("ingest_"):
                return (
                    'COLAB_INGEST_JSON:{"status":"passed","manifest_path":"/content/assets/v5/asset_manifest_v5.json",'
                    '"summary_path":"/content/assets/v5/ingest_summary.json","summary":{},"tar_info":{"remote_tar":"/content/assets_v5.tar.gz","bytes":14}}'
                )
            return 'COLAB_SHARD_JSON:{"shard_index":0,"n_families":1,"n_certified_families":1}'

    monkeypatch.setattr(crf, "ColabSession", FakeSession)

    # Case 1: upload fails -> local shard tarball MUST be preserved!
    def _fail_upload(local_path: Path, **_kw: Any) -> dict[str, Any]:
        if local_path.name.endswith(".tar.gz"):
            raise RuntimeError("simulated Drive outage")
        return {"file": local_path.name, "drive_id": "1OkId123456789012345"}

    monkeypatch.setattr(crf, "upload_file_to_gdrive", _fail_upload)
    shard_args = argparse.Namespace(
        run_id="v5_train_pilot_03",
        gpu="L4",
        high_mem=False,
        resume=False,
        timeout_sec=600.0,
        download_shard_tars=False,
        upload_drive=True,
        cleanup_local_tar=True,
        gdrive_shards_parent="1c3ZjJHccg8pAulgdxE_IB-Zpf-siNRXk",
        gdrive_account=crf.DEFAULT_GDRIVE_ACCOUNT,
        stagger_sec=0.0,
        provision_retries=1,
        provision_backoff_sec=0.0,
        assets_tar="",
        assets_gdrive_id="",
        hf_token="",
    )
    shard_spec = {
        "run_id": "v5_train_pilot_03",
        "shard_index": 0,
        "seed": 42,
        "output_root": "/content/factory/v5_train_pilot_03",
        "family_indices": [0],
    }
    with pytest.raises(RuntimeError, match="simulated Drive outage"):
        crf._run_single_colab_shard(
            shard_spec,
            args=shard_args,
            client=crf.ColabCLIClient(use_wsl=False),
            trace_dir=trace_dir,
            local_out_dir=local_out,
            scratch_dir=scratch_dir,
        )
    preserved_shard_tar = local_out / "shards" / "v5_train_pilot_03_shard_000.tar.gz"
    assert preserved_shard_tar.exists(), "Failed Drive upload must NOT delete local shard tarball!"

    # Case 2: ingest upload fails -> local assets tarball MUST be preserved!
    ingest_args = argparse.Namespace(
        run_id="v5_p0_assets",
        gpu="",
        high_mem=False,
        seed=42,
        session_name="",
        reuse_session=False,
        keep_session=False,
        timeout_sec=600.0,
        pack_assets_tar=True,
        upload_drive=True,
        cleanup_local_tar=True,
        gdrive_reports_parent=crf.GDRIVE_FOLDER_REPORTS,
        gdrive_assets_parent=crf.GDRIVE_FOLDER_PILOT_DATASETS,
        gdrive_account=crf.DEFAULT_GDRIVE_ACCOUNT,
        provision_retries=1,
        provision_backoff_sec=0.0,
        hf_token="",
    )
    ingest_out = tmp_path / "ingest_out"
    with pytest.raises(RuntimeError, match="simulated Drive outage"):
        crf.run_ingest_assets_mode(
            ingest_args,
            client=crf.ColabCLIClient(use_wsl=False),
            trace_dir=trace_dir,
            local_out_dir=ingest_out,
            scratch_dir=scratch_dir,
        )
    preserved_assets_tar = ingest_out / "v5_p0_assets_assets_v5.tar.gz"
    assert preserved_assets_tar.exists(), "Failed Drive upload must NOT delete local assets tarball!"

    # Case 3: upload succeeds -> cleanup_local_tar=True deletes the temp tarball cleanly!
    monkeypatch.setattr(
        crf,
        "upload_file_to_gdrive",
        lambda local_path, **_kw: {"file": local_path.name, "drive_id": "1OkId123456789012345"},
    )
    res_ok = crf._run_single_colab_shard(
        shard_spec,
        args=shard_args,
        client=crf.ColabCLIClient(use_wsl=False),
        trace_dir=trace_dir,
        local_out_dir=tmp_path / "run_ok",
        scratch_dir=scratch_dir,
    )
    assert res_ok["drive_tar_upload"]["drive_id"] == "1OkId123456789012345"
    assert not (tmp_path / "run_ok" / "shards" / "v5_train_pilot_03_shard_000.tar.gz").exists()


def test_remote_scripts_compile_evict_sys_modules_and_avoid_sys_stderr_popen() -> None:
    scripts = {
        "bootstrap": crf._build_remote_bootstrap_script(
            install_blender=True,
            remote_assets_tar="/content/assets_v5_uploaded.tar.gz",
            assets_gdrive_id="1FakeDriveId123456789",
        ),
        "ingest": crf._build_remote_ingest_script(seed=42, pack_assets_tar=True),
        "launch_check": crf._build_remote_launch_check_script(
            run_id="lc_01",
            seed=42,
            partition="val",
            allow_procedural_fallback=False,
            cpu_proxy=False,
        ),
        "render_shard": crf._build_remote_render_shard_script(
            {
                "run_id": "r1",
                "shard_index": 0,
                "seed": 42,
                "output_root": "/content/factory/r1",
                "family_indices": [0, 1],
            },
            remote_shard_tar="/content/shard_000.tar.gz",
        ),
    }
    for name, src in scripts.items():
        compile(src, f"<remote_{name}>", "exec")
        assert "stderr=sys.stderr" not in src, f"Remote script {name} must not pass stderr=sys.stderr to Popen!"
        assert 'startswith("gemma_trace.")' in src, f"Remote script {name} must evict cached gemma_trace.* modules!"
    for name in ("launch_check", "render_shard"):
        assert "stderr=stderr_fh" in scripts[name]
        assert "stderr_fh.close()" in scripts[name]
        assert "BLENDER_STDERR_TAIL:" in scripts[name]
        assert "flush=True" in scripts[name]
    assert "[launch-check] case " in scripts["launch_check"]
    assert "[render-shard " in scripts["render_shard"]


def test_review_archive_covers_every_record_view_and_respects_cap(tmp_path: Path) -> None:
    records = []
    for family, views in {
        "bundle_A": ["closed_deleted", "closed_present", "open_deleted", "open_present"],
        "bundle_D": ["view_hid1", "view_hid2", "view_rev"],
    }.items():
        family_dir = tmp_path / "families" / family
        family_dir.mkdir(parents=True)
        images = []
        for view in views:
            path = family_dir / f"{view}.png"
            path.touch()
            images.append(path.relative_to(tmp_path).as_posix())
        records.extend([{"family_id": family, "images": images}, {"family_id": family, "images": images[::-1]}])
    (tmp_path / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    (tmp_path / "families/bundle_D/unreferenced.png").touch()
    (tmp_path / "leak_diff.png").touch()

    all_names = [name for _, name in crf.select_launch_check_review_pngs(tmp_path, max_pngs=8)]
    assert all_names == [
        "review_pngs/bundle_A__closed_deleted.png",
        "review_pngs/bundle_D__view_hid1.png",
        "review_pngs/bundle_A__closed_present.png",
        "review_pngs/bundle_D__view_hid2.png",
        "review_pngs/bundle_A__open_deleted.png",
        "review_pngs/bundle_D__view_rev.png",
        "review_pngs/bundle_A__open_present.png",
        "failure_diffs/leak_diff.png",
    ]
    assert len(crf.select_launch_check_review_pngs(tmp_path, max_pngs=2)) == 2
    (tmp_path / "families/bundle_D/view_rev.png").unlink()
    with pytest.raises(ValueError, match="view_rev.png"):
        crf.select_launch_check_review_pngs(tmp_path)


def test_gallery_matches_only_the_same_family_and_view(tmp_path: Path) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    common = "fam_val_bundle_A_occ_00000__closed_present.png"
    old_color, new_color = (153, 25, 80), (34, 164, 119)
    Image.new("RGB", (8, 8), old_color).save(old / common)
    (old / f"previous_{common}").write_bytes((old / common).read_bytes())
    raw_family = old / "fam_val_bundle_A_occ_00000"
    raw_family.mkdir()
    (raw_family / "closed_present.png").write_bytes((old / common).read_bytes())
    Image.new("RGB", (8, 8), new_color).save(new / f"current_{common}")
    Image.new("RGB", (8, 8), "red").save(old / "fam_val_01001__view1.png")
    Image.new("RGB", (8, 8), "blue").save(new / "fam_val_01002__view1.png")
    Image.new("RGB", (8, 8), "yellow").save(new / "fam_val_bundle_A_occ_00000__closed_deleted.png")
    gallery = tmp_path / "comparison.png"

    result = crf.build_old_vs_new_gallery(old, new, gallery, thumb_width=8)
    assert result is not None and result["n_pairs"] == 1
    with Image.open(gallery) as image:
        assert image.getpixel((10, 38)) == old_color
        assert image.getpixel((28, 38)) == new_color

    Image.new("RGB", (8, 8), "white").save(new / common)
    with pytest.raises(ValueError, match="Conflicting review images"):
        crf.build_old_vs_new_gallery(old, new, gallery)
    (new / common).unlink()
    (new / f"current_{common}").unlink()
    assert crf.build_old_vs_new_gallery(old, new, tmp_path / "missing.png") is None
    assert not (tmp_path / "missing.png").exists()


def test_unique_session_names_gallery_and_shard_consolidation(tmp_path: Path) -> None:
    s1 = crf.make_unique_session_name("sh", "v5_train_pilot_03", suffix="w00")
    s2 = crf.make_unique_session_name("sh", "v5_train_pilot_04", suffix="w00")
    assert s1 != s2
    assert len(s1) <= 32
    cfg_p = crf.make_isolated_config_path(crf.ColabCLIClient(use_wsl=True), s1)
    assert not cfg_p.startswith("/tmp/"), "Isolated Colab configs must not live in volatile WSL /tmp/"
    assert "/.config/colab-cli/colab_cfg_" in cfg_p

    # Gallery builder smoke
    old_d, new_d = tmp_path / "old", tmp_path / "new"
    old_d.mkdir()
    new_d.mkdir()
    Image.new("RGB", (64, 48), (120, 40, 40)).save(old_d / "open_desk_left.png")
    Image.new("RGB", (64, 48), (40, 120, 40)).save(new_d / "open_desk_left.png")
    gal = crf.build_old_vs_new_gallery(old_d, new_d, tmp_path / "gal.png")
    assert gal is not None and gal["n_pairs"] == 1 and Path(gal["gallery_png"]).exists()

    # Shard consolidation
    sdir = tmp_path / "shards"
    sdir.mkdir()
    (sdir / "shard_000.json").write_text(
        json.dumps({"enabled_cuda_devices": ["NVIDIA L4"], "drop_reason_counts": {}}), encoding="utf-8"
    )
    (sdir / "shard_000_records.jsonl").write_text(
        json.dumps(
            {
                "id": "r0",
                "family_id": "f0",
                "task_family": "T1",
                "sub_bucket": "hidden",
                "environment": "indoor",
                "mode": "inspect",
                "observability_tier": "O-Approx",
                "evidence": "hidden",
                "next_action": "left",
                "partition": "val",
                "hdri_id": "h0",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (sdir / "shard_000_certificates.jsonl").write_text(json.dumps({"family_id": "f0"}) + "\n", encoding="utf-8")
    manifest = crf.consolidate_colab_shards(tmp_path)
    assert (
        manifest["n_families"] == 1
        and manifest["n_records"] == 1
        and manifest["enabled_cuda_devices"] == ["NVIDIA L4"]
    )


def test_cli_dry_run_all_modes() -> None:
    repo = Path(__file__).resolve().parents[2]
    script = repo / "gemma_trace" / "factory" / "colab_render_farm.py"
    for mode_args in (
        ["--mode", "ingest-assets", "--dry-run"],
        ["--mode", "launch-check", "--gpu", "L4", "--partition", "val", "--dry-run"],
        ["--mode", "render-shards", "--gpu", "L4", "--num-families", "16", "--num-workers", "2", "--dry-run"],
    ):
        res = subprocess.run([sys.executable, str(script), *mode_args], text=True, capture_output=True, check=True)
        payload = json.loads(res.stdout)
        assert payload["dry_run"] is True


def test_canonical_asset_partition_seed_and_manifest_rebasing() -> None:
    assert crf.ASSET_PARTITION_SEED == 42
    ingest_src = crf._build_remote_ingest_script(seed=999, pack_assets_tar=False)
    lc_src = crf._build_remote_launch_check_script(
        run_id="lc_seed_test",
        seed=999,
        partition="val",
        allow_procedural_fallback=False,
        cpu_proxy=False,
    )
    shard_src = crf._build_remote_render_shard_script(
        {
            "run_id": "r_seed",
            "shard_index": 0,
            "seed": 999,
            "output_root": "/content/factory/r_seed",
            "family_indices": [0],
        },
        remote_shard_tar="/content/shard_000.tar.gz",
    )
    for name, src in (("ingest", ingest_src), ("launch_check", lc_src), ("render_shard", shard_src)):
        assert "run_v5_asset_ingestion(asset_root=asset_root, seed=42)" in src, f"{name} must lock asset seed to 42"
        assert 'seed=int(shard_spec["seed"])' not in src
        assert "run_v5_asset_ingestion(asset_root=asset_root, seed=999)" not in src

    boot_src = crf._build_remote_bootstrap_script(install_blender=False, remote_assets_tar="/content/assets.tar.gz")
    assert 'mdata["asset_root"] = str(asset_root)' in boot_src
    assert "bundle_d_failure_diag" in lc_src


def test_timeout_expired_redacts_hf_token(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "hf_super_secret_token_999"

    def _raise_timeout(cmd: list[str], **_kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=12.0)

    monkeypatch.setattr(crf.subprocess, "run", _raise_timeout)
    client = crf.ColabCLIClient(use_wsl=True)
    for stream_flag in (False, True):
        with pytest.raises(subprocess.TimeoutExpired) as exc_info:
            client.run_cmd(
                ["exec", "-s", "demo", "--env", f"HF_TOKEN={secret}", "-f", "/tmp/job.py"],
                timeout_sec=12.0,
                stream_output=stream_flag,
            )
        assert secret not in str(exc_info.value)
        assert secret not in " ".join(str(x) for x in exc_info.value.cmd)
        assert "HF_TOKEN=<REDACTED>" in exc_info.value.cmd


def test_render_shards_fails_fast_against_stranded_pngs() -> None:
    with pytest.raises(SystemExit) as exc_info:
        crf.parse_args(["--mode", "render-shards", "--num-families", "8", "--num-workers", "2"])
    assert exc_info.value.code == 2

    # Valid persistence modes and --dry-run must succeed
    for extra in (["--dry-run"], ["--upload-drive"], ["--download-shard-tars"], ["--keep-session"]):
        parsed = crf.parse_args(["--mode", "render-shards", "--num-families", "8", "--num-workers", "2", *extra])
        assert parsed.mode == "render-shards"


def test_launch_check_failure_exits_nonzero_and_preserves_tar_on_drive_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_dir = Path(__file__).resolve().parents[1]
    local_out = tmp_path / "lc_out"
    scratch_dir = tmp_path / "scratch"

    class FakeLCSession:
        def __init__(self, *_a: Any, session_name: str, **_kw: Any) -> None:
            self.session_name = session_name

        def __enter__(self) -> FakeLCSession:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def upload(self, *_a: Any, **_kw: Any) -> None:
            return None

        def download(self, _remote: str, local_path: str | Path, **_kw: Any) -> None:
            p = Path(local_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            rep = tmp_path / "launch_check_report.json"
            rep.write_text(json.dumps({"passed": False, "gate_failures": ["demo_fail"]}), encoding="utf-8")
            with tarfile.open(p, "w:gz") as tf:
                tf.add(rep, arcname="launch_check_report.json")

        def exec_file(self, script_path: str | Path, **_kw: Any) -> str:
            if Path(script_path).name.startswith("bootstrap_"):
                return 'COLAB_BOOTSTRAP_JSON:{"status":"ready"}'
            return 'COLAB_LAUNCH_CHECK_JSON:{"run_id":"lc_fail","passed":false,"gate_failures":["demo_fail"]}'

    monkeypatch.setattr(crf, "ColabSession", FakeLCSession)
    monkeypatch.setattr(
        crf, "upload_file_to_gdrive", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("drive fail"))
    )

    # Failed Drive upload must preserve local launch-check tar
    args_err = crf.parse_args(
        ["--mode", "launch-check", "--run-id", "lc_fail", "--output-dir", str(local_out), "--upload-drive"]
    )
    with pytest.raises(RuntimeError, match="drive fail"):
        crf.run_launch_check_mode(
            args_err,
            client=crf.ColabCLIClient(use_wsl=False),
            trace_dir=trace_dir,
            local_out_dir=local_out,
            scratch_dir=scratch_dir,
        )
    assert (local_out / "lc_fail_launch_check_artifacts.tar.gz").exists()

    # Successful upload cleans up tar, AND main() returns non-zero exit code 1 when passed=False
    monkeypatch.setattr(
        crf,
        "upload_file_to_gdrive",
        lambda local_path, **_kw: {"file": local_path.name, "drive_id": "1OkReportId123456789"},
    )
    out2 = tmp_path / "lc_out2"
    rc = crf.main(["--mode", "launch-check", "--run-id", "lc_fail2", "--output-dir", str(out2), "--upload-drive"])
    assert rc == 1
    assert (out2 / "launch_check_report.json").exists()
    assert not (out2 / "lc_fail2_launch_check_artifacts.tar.gz").exists()


def test_atomic_resume_marker_blocks_partial_shard_and_resumes_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_dir = Path(__file__).resolve().parents[1]
    local_out = tmp_path / "resume_out"
    scratch_dir = tmp_path / "scratch"
    shards_dir = local_out / "shards"
    shards_dir.mkdir(parents=True)

    # Pre-seed ONLY shard_000.json (simulating crash before records/tar/Drive finished -> NO done marker!)
    (shards_dir / "shard_000.json").write_text(json.dumps({"shard_index": 0, "stale": True}), encoding="utf-8")

    session_starts = 0

    class CountingSession:
        def __init__(self, *_a: Any, session_name: str, **_kw: Any) -> None:
            self.session_name = session_name

        def __enter__(self) -> CountingSession:
            nonlocal session_starts
            session_starts += 1
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def upload(self, *_a: Any, **_kw: Any) -> None:
            return None

        def download(self, remote_path: str, local_path: str | Path, **_kw: Any) -> None:
            p = Path(local_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            if remote_path.endswith(".tar.gz"):
                p.write_bytes(b"TAR")
            elif remote_path.endswith(".json"):
                p.write_text(json.dumps({"shard_index": 0, "stale": False}), encoding="utf-8")
            else:
                p.write_text("", encoding="utf-8")

        def exec_file(self, script_path: str | Path, **_kw: Any) -> str:
            if Path(script_path).name.startswith("bootstrap_"):
                return 'COLAB_BOOTSTRAP_JSON:{"status":"ready"}'
            return 'COLAB_SHARD_JSON:{"shard_index":0,"n_families":1,"n_certified_families":1}'

    monkeypatch.setattr(crf, "ColabSession", CountingSession)
    monkeypatch.setattr(
        crf,
        "upload_file_to_gdrive",
        lambda local_path, **_kw: {"file": local_path.name, "drive_id": "1ShardDoneId123456789"},
    )

    shard_args = crf.parse_args(
        ["--mode", "render-shards", "--run-id", "r_res", "--resume", "--upload-drive", "--output-dir", str(local_out)]
    )
    shard_spec = {
        "run_id": "r_res",
        "shard_index": 0,
        "seed": 42,
        "output_root": "/content/factory/r_res",
        "family_indices": [0],
    }

    # First call: no shard_000_done.json -> MUST NOT skip!
    r1 = crf._run_single_colab_shard(
        shard_spec,
        args=shard_args,
        client=crf.ColabCLIClient(use_wsl=False),
        trace_dir=trace_dir,
        local_out_dir=local_out,
        scratch_dir=scratch_dir,
    )
    assert r1["resumed"] is False
    assert session_starts == 1
    assert (shards_dir / "shard_000_done.json").exists()

    # Second call: shard_000_done.json + metadata exist -> MUST skip without provisioning a VM!
    r2 = crf._run_single_colab_shard(
        shard_spec,
        args=shard_args,
        client=crf.ColabCLIClient(use_wsl=False),
        trace_dir=trace_dir,
        local_out_dir=local_out,
        scratch_dir=scratch_dir,
    )
    assert r2["resumed"] is True
    assert session_starts == 1
    assert r2["drive_tar_upload"]["drive_id"] == "1ShardDoneId123456789"


def test_plan_family_shards_fixes_mod4_straggler_and_preserves_global_indices() -> None:
    mrf = crf._load_modal_render_farm()

    # Exact multiples of 4 AND non-multiples across cf_bundles: EVERY shard gets balanced A/B/C/D!
    for num_families, num_workers, start_idx in (
        (8, 2, 0),
        (16, 4, 0),
        (32, 8, 0),
        (64, 16, 100),
        (64, 12, 0),
        (26, 4, 5),
    ):
        shards = mrf.plan_family_shards(
            num_families=num_families,
            num_workers=num_workers,
            run_id="cf_bal_test",
            partition="val",
            bundle_mode="cf_bundles",
            start_family_index=start_idx,
        )
        assert len(shards) == min(num_families, num_workers)
        flat = [idx for sh in shards for idx in sh["family_indices"]]
        assert sorted(flat) == list(range(start_idx, start_idx + num_families))
        assert len(set(flat)) == num_families

        per_type_counts = {bt: [] for bt in mrf.CF_BUNDLE_TYPES}
        heavy_cd_counts: list[int] = []
        for sh in shards:
            c = dict.fromkeys(mrf.CF_BUNDLE_TYPES, 0)
            for idx in sh["family_indices"]:
                btype, _ord = mrf.schedule_cf_bundle_type(idx)
                c[btype] += 1
            for bt in mrf.CF_BUNDLE_TYPES:
                per_type_counts[bt].append(c[bt])
            heavy_cd_counts.append(c["bundle_C_sliver"] + c["bundle_D_twoview"])
            # Global family_index preserved sorted inside each shard
            assert sh["family_indices"] == sorted(sh["family_indices"])

        for bt, vals in per_type_counts.items():
            assert max(vals) - min(vals) <= 1, f"{bt} imbalanced for ({num_families},{num_workers}): {vals}"
        assert max(heavy_cd_counts) - min(heavy_cd_counts) <= 1, (
            f"Heavy C+D straggler imbalance for ({num_families},{num_workers}): {heavy_cd_counts}"
        )

    # Verify max_families_per_shard creates balanced micro-batches
    micro = mrf.plan_family_shards(
        num_families=32,
        num_workers=2,
        max_families_per_shard=8,
        run_id="cf_micro",
        partition="val",
        bundle_mode="cf_bundles",
    )
    assert len(micro) == 4
    assert all(len(sh["family_indices"]) == 8 for sh in micro)
    assert all(sh["planned_bundle_counts"][bt] == 2 for sh in micro for bt in mrf.CF_BUNDLE_TYPES)

    # Standard mode: phase-rotated stride breaks % 4 aliasing while preserving exact global index set
    std_shards = mrf.plan_family_shards(num_families=32, num_workers=8, run_id="std_bal", bundle_mode="standard")
    assert sorted(i for sh in std_shards for i in sh["family_indices"]) == list(range(32))
    for sh in std_shards:
        mods = {i % 4 for i in sh["family_indices"]}
        assert len(mods) == 4, f"Standard shard {sh['shard_index']} aliased on % 4: {sh['family_indices']}"


def test_unique_attempt_dirs_and_fail_closed_reducers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mrf = crf._load_modal_render_farm()

    out_root = tmp_path / "modal_run"
    aid1, aroot1 = mrf.make_shard_attempt_dir(out_root, 0)
    aid2, aroot2 = mrf.make_shard_attempt_dir(out_root, 0)
    assert aid1 != aid2 and aroot1 != aroot2

    # Populate attempt 1 (stale/partial) and attempt 2 (complete), verify atomic publish replaces cleanly
    fam_stale = aroot1 / "families" / "fam_val_00000"
    fam_stale.mkdir(parents=True)
    (fam_stale / "stale_orphan.png").write_bytes(b"OLD")
    (fam_stale / "record.jsonl").write_text(
        json.dumps(
            {
                "id": "r0",
                "family_id": "fam_val_00000",
                "task_family": "T1",
                "environment": "indoor",
                "mode": "inspect",
                "observability_tier": "O-Approx",
                "evidence": "hidden",
                "images": ["families/fam_val_00000/view.png"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (fam_stale / "certificates.jsonl").write_text(json.dumps({"family_id": "fam_val_00000"}) + "\n", encoding="utf-8")
    mrf.publish_attempt_families(aroot1, out_root)
    assert (out_root / "families" / "fam_val_00000" / "stale_orphan.png").exists()

    fam_fresh = aroot2 / "families" / "fam_val_00000"
    fam_fresh.mkdir(parents=True)
    (fam_fresh / "view.png").write_bytes(b"PNG_DATA")
    (fam_fresh / "record.jsonl").write_text(
        (out_root / "families" / "fam_val_00000" / "record.jsonl").read_text(), encoding="utf-8"
    )
    (fam_fresh / "certificates.jsonl").write_text(json.dumps({"family_id": "fam_val_00000"}) + "\n", encoding="utf-8")
    mrf.publish_attempt_families(aroot2, out_root)
    assert not (out_root / "families" / "fam_val_00000" / "stale_orphan.png").exists()
    assert (out_root / "families" / "fam_val_00000" / "view.png").exists()

    # Fail-closed modal aggregate_family_outputs: missing shard & failed shard raise ValueError
    sdir = out_root / "shards"
    sdir.mkdir(parents=True, exist_ok=True)
    mrf.write_json_atomic(
        sdir / "shard_000.json",
        {"status": "ok", "shard_index": 0, "n_families": 1, "expected_family_indices": [0]},
    )
    with pytest.raises(ValueError, match="missing expected shard"):
        mrf.aggregate_family_outputs(out_root, expected_shards=2, require_all_shards_ok=True)

    mrf.write_json_atomic(sdir / "shard_001_failed_abc.json", {"status": "failed", "shard_index": 1, "error": "boom"})
    with pytest.raises(ValueError, match="failed shard"):
        mrf.aggregate_family_outputs(out_root)
    (sdir / "shard_001_failed_abc.json").unlink()

    ok_manifest = mrf.aggregate_family_outputs(
        out_root, expected_shards=[0], require_all_shards_ok=True, verify_images=True
    )
    assert ok_manifest["n_records"] == 1 and ok_manifest["n_certificates"] == 1

    # Fail-closed colab consolidate_colab_shards + non-zero CLI exit when shard fails
    c_root = tmp_path / "colab_fail"
    (c_root / "shards").mkdir(parents=True)
    (c_root / "shards" / "shard_000_failed_1.json").write_text(
        json.dumps({"status": "failed", "shard_index": 0, "error": "worker_crash"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="failed shard"):
        crf.consolidate_colab_shards(c_root)

    monkeypatch.setattr(
        crf,
        "_run_single_colab_shard",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("simulated shard fail")),
    )
    rc = crf.main(
        [
            "--mode",
            "render-shards",
            "--run-id",
            "fail_run",
            "--num-families",
            "4",
            "--num-workers",
            "2",
            "--download-shard-tars",
            "--output-dir",
            str(tmp_path / "cli_fail_out"),
        ]
    )
    assert rc == 1


def test_scoped_endpoint_teardown_never_touches_sibling_sessions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "colab_cfg_mine.json"
    cfg_file.write_text(
        json.dumps(
            {
                "my-session": {"endpoint": "gpu-t4-s-mine-111"},
                "sibling-train-session": {"endpoint": "gpu-a100-s-sibling-999"},
            }
        ),
        encoding="utf-8",
    )
    client = crf.ColabCLIClient(use_wsl=False)
    assert crf.read_isolated_session_endpoint(client, str(cfg_file), "my-session") == "gpu-t4-s-mine-111"
    assert crf.read_isolated_session_endpoint(client, str(cfg_file), "other-missing") is None

    unassigned: list[str] = []
    monkeypatch.setattr(crf, "unassign_scoped_endpoint", lambda _c, ep: unassigned.append(ep) or True)

    class FailStopClient(crf.ColabCLIClient):
        def __init__(self) -> None:
            super().__init__(use_wsl=False)

        def run_cmd(self, colab_args: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
            al = list(colab_args)
            rc = 1 if al[0] == "stop" else 0
            return subprocess.CompletedProcess(al, rc, stdout="", stderr="stop failed" if rc else "")

    with crf.ColabSession(
        FailStopClient(),
        session_name="my-session",
        gpu="T4",
        config_path=str(cfg_file),
    ):
        pass

    # Strictly ONLY `my-session`'s own endpoint was unassigned — sibling session untouched!
    assert unassigned == ["gpu-t4-s-mine-111"]


def test_private_hf_uri_parsing_remote_scripts_and_persistence_flag() -> None:
    assert crf.parse_hf_dataset_uri("hf://datasets/BlackCat1337/gemma-trace-v5-private/inputs/assets/a.tar.gz") == (
        "BlackCat1337/gemma-trace-v5-private",
        "inputs/assets/a.tar.gz",
    )
    with pytest.raises(ValueError):
        crf.parse_hf_dataset_uri("https://example.com/a.tar.gz")

    boot_hf = crf._build_remote_bootstrap_script(
        install_blender=False,
        assets_hf_uri="hf://datasets/BlackCat1337/gemma-trace-v5-private/inputs/assets/v5.tar.gz",
    )
    compile(boot_hf, "<boot_hf>", "exec")
    assert "hf_hub_download" in boot_hf
    assert "--id" not in boot_hf  # gdown 6.0 safe!

    shard_hf = crf._build_remote_render_shard_script(
        {
            "run_id": "r_hf",
            "shard_index": 0,
            "seed": 42,
            "output_root": "/content/factory/r_hf",
            "family_indices": [0],
        },
        remote_shard_tar="/content/r_hf_shard_000.tar.gz",
        upload_hf_repo="BlackCat1337/gemma-trace-v5-private",
        hf_tar_path_in_repo="outputs/step_b/r_hf/shards/r_hf_shard_000.tar.gz",
    )
    compile(shard_hf, "<shard_hf>", "exec")
    assert "private=True" in shard_hf and "REFUSED upload" in shard_hf
    assert "make_shard_attempt_dir" in shard_hf and "publish_attempt_families" in shard_hf

    # --upload-hf-repo is accepted as a valid persistence mode
    parsed = crf.parse_args(
        ["--mode", "render-shards", "--num-families", "8", "--num-workers", "2", "--upload-hf-repo", "owner/priv"]
    )
    assert parsed.upload_hf_repo == "owner/priv"


def test_session_name_random_nonce_collision_free_and_bounded() -> None:
    s1 = crf.make_unique_session_name("sh", "v5_train_pilot_03", suffix="w00")
    s2 = crf.make_unique_session_name("sh", "v5_train_pilot_03", suffix="w00")
    assert s1 != s2, "Repeated calls for identical run_id/suffix must get distinct random nonces"
    assert len(s1) <= 32 and len(s2) <= 32
    assert s1.endswith("-w00") and s2.endswith("-w00")

    for prefix, run_id, suffix in (
        ("lc", "v5_p05_launch_check_03", ""),
        ("ingest", "v5_p05_assets_02", ""),
        ("stepb", "acc1_v5_train_pilot_p2_abcd", "s00-abcd"),
    ):
        a = crf.make_unique_session_name(prefix, run_id, suffix=suffix)
        b = crf.make_unique_session_name(prefix, run_id, suffix=suffix)
        assert a != b
        assert len(a) <= 32 and len(b) <= 32
        if suffix:
            assert a.endswith(f"-{suffix}")

    pinned = crf.make_unique_session_name("sh", "v5_train_pilot_03", suffix="w01", nonce="ab12cd")
    assert "-ab12cd-w01" in pinned and len(pinned) <= 32


def test_already_exists_never_stops_or_unassigns_sibling_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "colab_cfg_collision.json"
    cfg_file.write_text(json.dumps({"shared-sess": {"endpoint": "gpu-l4-s-sibling-777"}}), encoding="utf-8")

    calls: list[list[str]] = []
    unassigned: list[str] = []
    monkeypatch.setattr(crf, "unassign_scoped_endpoint", lambda _c, ep: unassigned.append(ep) or True)

    class AlreadyExistsClient(crf.ColabCLIClient):
        def __init__(self, msg: str) -> None:
            super().__init__(use_wsl=False)
            self._msg = msg

        def run_cmd(self, colab_args: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
            al = list(colab_args)
            calls.append(al)
            if al[0] == "new":
                raise RuntimeError(self._msg)
            return subprocess.CompletedProcess(al, 0, stdout="", stderr="")

    for err_text in ("Session 'shared-sess' already exists", "ERROR: session ALREADY EXISTS on backend"):
        calls.clear()
        unassigned.clear()
        sess = crf.ColabSession(
            AlreadyExistsClient(err_text),
            session_name="shared-sess",
            gpu="L4",
            config_path=str(cfg_file),
            provision_retries=3,
            provision_backoff_sec=0.0,
        )
        with pytest.raises(RuntimeError, match="(?i)already exists"):
            sess.__enter__()
        assert sess._created_by_self is False
        assert sess._active is False
        sess.__exit__(None, None, None)
        assert [c[0] for c in calls] == ["new"], f"Must never call stop on already-exists collision: {calls}"
        assert unassigned == [], f"Must never unassign sibling endpoint on already-exists collision: {unassigned}"


def test_keep_session_cleans_up_failed_provision_and_keeps_succeeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(crf.time, "sleep", lambda _s: None)
    cfg_file = tmp_path / "colab_cfg_keep.json"
    cfg_file.write_text(json.dumps({"keep-sess": {"endpoint": "gpu-l4-s-partial-321"}}), encoding="utf-8")

    calls: list[list[str]] = []
    unassigned: list[str] = []
    monkeypatch.setattr(crf, "unassign_scoped_endpoint", lambda _c, ep: unassigned.append(ep) or True)

    class FailProvisionAndStopClient(crf.ColabCLIClient):
        def __init__(self) -> None:
            super().__init__(use_wsl=False)

        def run_cmd(self, colab_args: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
            al = list(colab_args)
            calls.append(al)
            if al[0] == "new":
                raise subprocess.TimeoutExpired(cmd=al, timeout=300)
            return subprocess.CompletedProcess(al, 1, stdout="", stderr="stop transient error")

    failed_sess = crf.ColabSession(
        FailProvisionAndStopClient(),
        session_name="keep-sess",
        gpu="L4",
        config_path=str(cfg_file),
        keep_on_exit=True,
        provision_retries=1,
        provision_backoff_sec=0.0,
    )
    with pytest.raises(subprocess.TimeoutExpired):
        failed_sess.__enter__()
    assert failed_sess._active is False
    assert failed_sess._created_by_self is False
    assert [c[0] for c in calls] == ["new", "stop"]
    assert unassigned == ["gpu-l4-s-partial-321"]

    # Successful provision with keep_on_exit=True still keeps the VM running on normal exit.
    calls.clear()
    unassigned.clear()

    class OkClient(crf.ColabCLIClient):
        def __init__(self) -> None:
            super().__init__(use_wsl=False)

        def run_cmd(self, colab_args: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
            al = list(colab_args)
            calls.append(al)
            return subprocess.CompletedProcess(al, 0, stdout="", stderr="")

    with crf.ColabSession(
        OkClient(),
        session_name="keep-sess",
        gpu="L4",
        config_path=str(cfg_file),
        keep_on_exit=True,
    ) as ok_sess:
        assert ok_sess._active is True
        assert ok_sess._created_by_self is True
    assert [c[0] for c in calls] == ["new"]
    assert unassigned == []


def test_unconfirmed_teardown_unassign_failure_logs_explicit_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_file = tmp_path / "colab_cfg_warn.json"
    cfg_file.write_text(json.dumps({"warn-sess": {"endpoint": "gpu-t4-s-stuck-555"}}), encoding="utf-8")

    class FailStopClient(crf.ColabCLIClient):
        def __init__(self) -> None:
            super().__init__(use_wsl=False)

        def run_cmd(self, colab_args: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
            al = list(colab_args)
            rc = 1 if al[0] == "stop" else 0
            return subprocess.CompletedProcess(al, rc, stdout="", stderr="rpc timeout" if rc else "")

    # Case 1: unassign_scoped_endpoint returns False
    monkeypatch.setattr(crf, "unassign_scoped_endpoint", lambda _c, _ep: False)
    with crf.ColabSession(FailStopClient(), session_name="warn-sess", gpu="T4", config_path=str(cfg_file)) as s1:
        pass
    err1 = capsys.readouterr().err
    assert "WARNING" in err1 and "unconfirmed teardown" in err1 and "gpu-t4-s-stuck-555" in err1
    assert any("unconfirmed teardown" in w for w in s1.teardown_warnings)

    # Case 2: unassign_scoped_endpoint raises an exception
    def _boom(_c: Any, _ep: str) -> bool:
        raise RuntimeError("unassign network error")

    monkeypatch.setattr(crf, "unassign_scoped_endpoint", _boom)
    with crf.ColabSession(FailStopClient(), session_name="warn-sess", gpu="T4", config_path=str(cfg_file)) as s2:
        pass
    err2 = capsys.readouterr().err
    assert "unconfirmed teardown" in err2 and "unassign network error" in err2
    assert any("unassign network error" in w for w in s2.teardown_warnings)


def test_atomic_download_preserves_existing_file_on_failure_and_replaces_on_success(tmp_path: Path) -> None:
    dst = tmp_path / "shard_000.tar.gz"
    dst.write_bytes(b"ORIGINAL_GOOD_DATA")

    class ScriptedDownloadClient(crf.ColabCLIClient):
        def __init__(self, mode: str) -> None:
            super().__init__(use_wsl=False)
            self.mode = mode
            self.seen_dsts: list[Path] = []

        def run_cmd(self, colab_args: Any, **_kw: Any) -> subprocess.CompletedProcess[str]:
            al = list(colab_args)
            if al[0] == "download":
                target = Path(al[4])
                self.seen_dsts.append(target)
                if self.mode == "partial_fail":
                    target.write_bytes(b"TRUNCATED")
                    raise RuntimeError("websocket dropped mid-transfer")
                if self.mode == "silent_missing":
                    return subprocess.CompletedProcess(al, 0, stdout="", stderr="")
                target.write_bytes(b"NEW_COMPLETE_DATA")
            return subprocess.CompletedProcess(al, 0, stdout="", stderr="")

    # Failure mid-transfer leaves existing file intact and removes .part file
    c_fail = ScriptedDownloadClient("partial_fail")
    sess_fail = crf.ColabSession(c_fail, session_name="dl-1", config_path=str(tmp_path / "c.json"))
    with pytest.raises(RuntimeError, match="websocket dropped"):
        sess_fail.download("/content/shard_000.tar.gz", dst)
    assert c_fail.seen_dsts[0] != dst and c_fail.seen_dsts[0].name.endswith(".part")
    assert dst.read_bytes() == b"ORIGINAL_GOOD_DATA"
    assert not list(tmp_path.glob("*.part"))

    # Silent rc=0 without producing temp file fails closed and preserves existing file
    c_miss = ScriptedDownloadClient("silent_missing")
    sess_miss = crf.ColabSession(c_miss, session_name="dl-2", config_path=str(tmp_path / "c.json"))
    with pytest.raises(RuntimeError, match="temporary file is missing"):
        sess_miss.download("/content/shard_000.tar.gz", dst)
    assert dst.read_bytes() == b"ORIGINAL_GOOD_DATA"

    # Successful download atomically replaces dst and leaves zero .part files
    c_ok = ScriptedDownloadClient("ok")
    sess_ok = crf.ColabSession(c_ok, session_name="dl-3", config_path=str(tmp_path / "c.json"))
    sess_ok.download("/content/shard_000.tar.gz", dst)
    assert dst.read_bytes() == b"NEW_COMPLETE_DATA"
    assert not list(tmp_path.glob("*.part"))


def test_resume_and_consolidation_enforce_plan_digest_hf_target_and_clear_stale_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trace_dir = Path(__file__).resolve().parents[1]
    local_out = tmp_path / "hf_resume_out"
    scratch_dir = tmp_path / "scratch"
    shards_dir = local_out / "shards"
    shards_dir.mkdir(parents=True)
    session_starts = 0

    hf_repo = "BlackCat1337/gemma-trace-v5-private"
    hf_prefix = "outputs/step_b/r_plan"
    hf_tar_path = f"{hf_prefix}/shards/r_plan_shard_000.tar.gz"

    sample_rec = {
        "id": "r0",
        "family_id": "fam_val_00000",
        "task_family": "T1",
        "sub_bucket": "hidden",
        "environment": "indoor",
        "mode": "inspect",
        "observability_tier": "O-Approx",
        "evidence": "hidden",
        "next_action": "left",
        "partition": "val",
        "hdri_id": "h0",
    }

    class FakeHFSession:
        def __init__(self, *_a: Any, session_name: str, **_kw: Any) -> None:
            self.session_name = session_name

        def __enter__(self) -> FakeHFSession:
            nonlocal session_starts
            session_starts += 1
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def upload(self, *_a: Any, **_kw: Any) -> None:
            return None

        def download(self, remote_path: str, local_path: str | Path, **_kw: Any) -> None:
            p = Path(local_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            if remote_path.endswith("shard_000.json"):
                p.write_text(
                    json.dumps(
                        {
                            "status": "ok",
                            "shard_index": 0,
                            "n_families": 2,
                            "expected_family_indices": [0, 2],
                            "enabled_cuda_devices": ["NVIDIA L4"],
                            "drop_reason_counts": {},
                        }
                    ),
                    encoding="utf-8",
                )
            elif remote_path.endswith("_records.jsonl"):
                p.write_text(json.dumps(sample_rec) + "\n", encoding="utf-8")
            elif remote_path.endswith("_certificates.jsonl"):
                p.write_text(json.dumps({"family_id": "fam_val_00000"}) + "\n", encoding="utf-8")

        def exec_file(self, script_path: str | Path, **_kw: Any) -> str:
            if Path(script_path).name.startswith("bootstrap_"):
                return 'COLAB_BOOTSTRAP_JSON:{"status":"ready"}'
            return "COLAB_SHARD_JSON:" + json.dumps(
                {
                    "status": "ok",
                    "shard_index": 0,
                    "n_families": 2,
                    "n_certified_families": 1,
                    "n_records": 1,
                    "n_certificates": 1,
                    "hf_tar_upload": {
                        "repo_id": hf_repo,
                        "path_in_repo": hf_tar_path,
                        "private_verified": True,
                    },
                }
            )

    monkeypatch.setattr(crf, "ColabSession", FakeHFSession)
    monkeypatch.setattr(crf, "resolve_stored_hf_token", lambda **_kw: "hf_dummy_token")

    # Pre-seed stale failure receipt before first fresh success -> must be cleared!
    stale_fresh = shards_dir / "shard_000_failed_100.json"
    stale_fresh.write_text(json.dumps({"status": "failed", "error": "old_oom"}), encoding="utf-8")

    shard_args = crf.parse_args(
        [
            "--mode",
            "render-shards",
            "--run-id",
            "r_plan",
            "--resume",
            "--upload-hf-repo",
            hf_repo,
            "--hf-path-prefix",
            hf_prefix,
            "--output-dir",
            str(local_out),
        ]
    )
    shard_spec = {
        "run_id": "r_plan",
        "shard_index": 0,
        "seed": 42,
        "partition": "val",
        "bundle_mode": "standard",
        "output_mode": None,
        "output_root": "/content/factory/r_plan",
        "family_indices": [0, 2],
    }
    res1 = crf._run_single_colab_shard(
        shard_spec,
        args=shard_args,
        client=crf.ColabCLIClient(use_wsl=False),
        trace_dir=trace_dir,
        local_out_dir=local_out,
        scratch_dir=scratch_dir,
    )
    assert res1["resumed"] is False and session_starts == 1
    assert not stale_fresh.exists()

    done_path = shards_dir / "shard_000_done.json"
    done_obj = json.loads(done_path.read_text(encoding="utf-8"))
    expected_digest = crf.compute_shard_plan_digest(shard_spec)
    assert done_obj["family_indices"] == [0, 2]
    assert done_obj["plan_digest"] == expected_digest
    assert done_obj["upload_hf_repo"] == hf_repo
    assert done_obj["hf_path_prefix"] == hf_prefix

    # Exact-match resume succeeds without spinning a VM AND clears any leftover stale _failed_ receipt!
    stale_resume = shards_dir / "shard_000_failed_200.json"
    stale_resume.write_text(json.dumps({"status": "failed", "error": "retry_transient"}), encoding="utf-8")
    res2 = crf._run_single_colab_shard(
        shard_spec,
        args=shard_args,
        client=crf.ColabCLIClient(use_wsl=False),
        trace_dir=trace_dir,
        local_out_dir=local_out,
        scratch_dir=scratch_dir,
    )
    assert res2["resumed"] is True and session_starts == 1
    assert not stale_resume.exists()

    # Mismatched family_indices / seed / bundle_mode MUST fail closed on --resume
    for bad_patch in (
        {"family_indices": [0, 3]},
        {"seed": 99},
        {"bundle_mode": "cf_bundles"},
    ):
        with pytest.raises(ValueError, match="plan mismatch"):
            crf._run_single_colab_shard(
                {**shard_spec, **bad_patch},
                args=shard_args,
                client=crf.ColabCLIClient(use_wsl=False),
                trace_dir=trace_dir,
                local_out_dir=local_out,
                scratch_dir=scratch_dir,
            )

    # Mismatched (upload_hf_repo, hf_path_prefix) MUST fail closed on --resume
    for bad_repo, bad_prefix in (
        ("BlackCat1337/other-private-repo", hf_prefix),
        (hf_repo, "outputs/step_b/different_prefix"),
    ):
        bad_args = crf.parse_args(
            [
                "--mode",
                "render-shards",
                "--run-id",
                "r_plan",
                "--resume",
                "--upload-hf-repo",
                bad_repo,
                "--hf-path-prefix",
                bad_prefix,
                "--output-dir",
                str(local_out),
            ]
        )
        with pytest.raises(ValueError, match="HF upload target mismatch"):
            crf._run_single_colab_shard(
                shard_spec,
                args=bad_args,
                client=crf.ColabCLIClient(use_wsl=False),
                trace_dir=trace_dir,
                local_out_dir=local_out,
                scratch_dir=scratch_dir,
            )
    assert session_starts == 1

    # Consolidation enforces exact plan_digest, family_indices, and HF target
    ok_manifest = crf.consolidate_colab_shards(
        local_out,
        expected_plan=[shard_spec],
        expected_hf_repo=hf_repo,
        expected_hf_prefix=hf_prefix,
        require_all_shards_ok=True,
    )
    assert ok_manifest["n_records"] == 1 and ok_manifest["n_certificates"] == 1

    with pytest.raises(ValueError, match="plan mismatch"):
        crf.consolidate_colab_shards(
            local_out,
            expected_plan=[{**shard_spec, "family_indices": [0, 4]}],
            require_all_shards_ok=True,
        )
    with pytest.raises(ValueError, match="HF target mismatch"):
        crf.consolidate_colab_shards(
            local_out,
            expected_plan=[shard_spec],
            expected_hf_repo=hf_repo,
            expected_hf_prefix="outputs/step_b/wrong_prefix",
            require_all_shards_ok=True,
        )

    # Legacy done marker without plan_digest fails closed on both --resume and consolidate
    done_path.write_text(json.dumps({"status": "ok", "shard_index": 0}), encoding="utf-8")
    with pytest.raises(ValueError, match="plan mismatch"):
        crf._run_single_colab_shard(
            shard_spec,
            args=shard_args,
            client=crf.ColabCLIClient(use_wsl=False),
            trace_dir=trace_dir,
            local_out_dir=local_out,
            scratch_dir=scratch_dir,
        )
    with pytest.raises(ValueError, match="plan mismatch"):
        crf.consolidate_colab_shards(local_out, expected_plan=[shard_spec], require_all_shards_ok=True)


def test_zero_records_and_zero_certificates_fails_closed_colab_and_modal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Colab consolidation rejects 0 records + 0 certificates when require_all_shards_ok=True
    c_dir = tmp_path / "colab_empty"
    sdir = c_dir / "shards"
    sdir.mkdir(parents=True)
    (sdir / "shard_000.json").write_text(
        json.dumps({"status": "ok", "shard_index": 0, "n_families": 1, "expected_family_indices": [0]}),
        encoding="utf-8",
    )
    (sdir / "shard_000_records.jsonl").write_text("", encoding="utf-8")
    (sdir / "shard_000_certificates.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="zero records and zero certificates"):
        crf.consolidate_colab_shards(c_dir, expected_shards=[0], require_all_shards_ok=True)

    # 2. Colab partial subset run_render_shards_mode returns passed=False (and main() returns 1) on 0/0!
    partial_dir = tmp_path / "colab_partial_empty"

    def _fake_empty_shard(spec: dict[str, Any], *, local_out_dir: Path, **_kw: Any) -> dict[str, Any]:
        idx = int(spec["shard_index"])
        sd = local_out_dir / "shards"
        sd.mkdir(parents=True, exist_ok=True)
        (sd / f"shard_{idx:03d}_records.jsonl").write_text("", encoding="utf-8")
        (sd / f"shard_{idx:03d}_certificates.jsonl").write_text("", encoding="utf-8")
        return {"status": "ok", "shard_index": idx, "n_records": 0, "n_certificates": 0}

    monkeypatch.setattr(crf, "_run_single_colab_shard", _fake_empty_shard)
    p_args = crf.parse_args(
        [
            "--mode",
            "render-shards",
            "--run-id",
            "empty_sub",
            "--num-families",
            "4",
            "--num-workers",
            "2",
            "--shard-indices",
            "0",
            "--download-shard-tars",
            "--output-dir",
            str(partial_dir),
        ]
    )
    p_res = crf.run_render_shards_mode(
        p_args,
        client=crf.ColabCLIClient(use_wsl=False),
        trace_dir=Path(__file__).resolve().parents[1],
        local_out_dir=partial_dir,
        scratch_dir=tmp_path / "sc",
    )
    assert p_res["passed"] is False
    assert p_res["failure_reason"] == "zero_records_and_certificates"
    assert (
        crf.main(
            [
                "--mode",
                "render-shards",
                "--run-id",
                "empty_sub",
                "--num-families",
                "4",
                "--num-workers",
                "2",
                "--shard-indices",
                "0",
                "--download-shard-tars",
                "--output-dir",
                str(tmp_path / "colab_partial_empty_cli"),
            ]
        )
        == 1
    )

    # 3. Modal aggregate_family_outputs rejects 0 records + 0 certificates when require_all_shards_ok=True
    mrf = crf._load_modal_render_farm()
    m_dir = tmp_path / "modal_empty"
    (m_dir / "families").mkdir(parents=True)
    mrf.write_json_atomic(
        m_dir / "shards" / "shard_000.json",
        {
            "status": "ok",
            "shard_index": 0,
            "n_families": 1,
            "n_certified_families": 0,
            "expected_family_indices": [0],
            "published_families": [],
        },
    )
    with pytest.raises(ValueError, match="zero records and zero certificates"):
        mrf.aggregate_family_outputs(m_dir, expected_shards=[0], require_all_shards_ok=True)


def test_modal_retry_purges_stale_dropped_family_and_aggregates_only_current_attempt(tmp_path: Path) -> None:
    mrf = crf._load_modal_render_farm()
    out_root = tmp_path / "modal_retry"
    outside_guard = tmp_path / "do_not_delete"
    outside_guard.mkdir()

    def _write_fam(base_root: Path, fam_id: str, rec_id: str) -> None:
        fdir = base_root / "families" / fam_id
        fdir.mkdir(parents=True, exist_ok=True)
        (fdir / "view.png").write_bytes(b"PNG")
        (fdir / "record.jsonl").write_text(
            json.dumps(
                {
                    "id": rec_id,
                    "family_id": fam_id,
                    "task_family": "T1",
                    "environment": "indoor",
                    "mode": "inspect",
                    "observability_tier": "O-Approx",
                    "evidence": "hidden",
                    "images": [f"families/{fam_id}/view.png"],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (fdir / "certificates.jsonl").write_text(json.dumps({"family_id": fam_id}) + "\n", encoding="utf-8")

    # Attempt 1 certifies BOTH fam_val_00000 and fam_val_00001
    _aid1, aroot1 = mrf.make_shard_attempt_dir(out_root, 0, "att1")
    _write_fam(aroot1, "fam_val_00000", "r0_old")
    _write_fam(aroot1, "fam_val_00001", "r1_stale_dropped")
    pub1 = mrf.publish_attempt_families(
        aroot1,
        out_root,
        certified_family_ids={"fam_val_00000", "fam_val_00001"},
        stale_family_ids={"fam_val_00000", "fam_val_00001"},
    )
    assert pub1 == ["fam_val_00000", "fam_val_00001"]
    assert (out_root / "families" / "fam_val_00001").is_dir()

    # Attempt 2 certifies ONLY fam_val_00000; fam_val_00001 is dropped (plus uncertified leftover in attempt dir)
    _aid2, aroot2 = mrf.make_shard_attempt_dir(out_root, 0, "att2")
    _write_fam(aroot2, "fam_val_00000", "r0_fresh")
    _write_fam(aroot2, "fam_val_00001", "r1_uncertified_should_not_promote")
    pub2 = mrf.publish_attempt_families(
        aroot2,
        out_root,
        certified_family_ids={"fam_val_00000"},
        stale_family_ids={"fam_val_00000", "fam_val_00001", "../do_not_delete"},
    )
    assert pub2 == ["fam_val_00000"]
    assert not (out_root / "families" / "fam_val_00001").exists(), "Dropped prior-attempt family must be purged!"
    assert outside_guard.is_dir(), "Path traversal in stale_family_ids must never escape families/"

    # Even if an unscheduled orphan family dir sits on disk, aggregate ONLY shard_000's published_families!
    _write_fam(out_root, "fam_val_99999", "r99_orphan")
    mrf.write_json_atomic(
        out_root / "shards" / "shard_000.json",
        {
            "status": "ok",
            "shard_index": 0,
            "attempt_id": "att2",
            "expected_family_indices": [0, 1],
            "n_families": 2,
            "n_certified_families": 1,
            "published_families": ["fam_val_00000"],
        },
    )
    manifest = mrf.aggregate_family_outputs(
        out_root, expected_shards=[0], require_all_shards_ok=True, verify_images=True
    )
    assert manifest["n_families"] == 1
    assert manifest["n_records"] == 1
    assert manifest["ignored_stale_family_dirs"] == ["fam_val_99999"]
    rec_text = (out_root / "records.jsonl").read_text(encoding="utf-8")
    assert "r0_fresh" in rec_text and "r99_orphan" not in rec_text and "r1_stale_dropped" not in rec_text

    # Missing published family directory must fail closed under require_all_shards_ok=True
    mrf.write_json_atomic(
        out_root / "shards" / "shard_000.json",
        {
            "status": "ok",
            "shard_index": 0,
            "expected_family_indices": [0, 1],
            "n_families": 2,
            "n_certified_families": 2,
            "published_families": ["fam_val_00000", "fam_val_missing"],
        },
    )
    with pytest.raises(ValueError, match="missing published certified family dir"):
        mrf.aggregate_family_outputs(out_root, expected_shards=[0], require_all_shards_ok=True)
