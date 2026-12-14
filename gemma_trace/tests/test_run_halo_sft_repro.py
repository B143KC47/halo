#!/usr/bin/env python3
"""Unit tests for the standalone zero-credential Halo 1.3.0 SFT + WiSE-FT repro driver."""

from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path
from typing import Any

import pytest
import safetensors
import yaml

from gemma_trace.train import run_halo_sft_repro as repro


def _make_tar_gz(tar_path: Path, members: dict[str, bytes]) -> Path:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, payload in members.items():
            src = tar_path.parent / ("_tmp_" + name.replace("/", "_"))
            src.write_bytes(payload)
            tf.add(src, arcname=name)
            src.unlink()
    return tar_path


def test_dry_run_matches_locked_rc1_sft_config_and_strips_ambient_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "ambient-token-for-zero-cred-test-1")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "ambient-token-for-zero-cred-test-2")

    out_json = tmp_path / "plan.json"
    rc = repro.main(
        [
            "--base-model",
            "google/gemma-4-26B-A4B-it",
            "--base-revision",
            "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
            "--train-repo",
            "BlackCat1337/gemma-trace-v5-train",
            "--train-repo-revision",
            "1" * 40,  # Synthetic training fixture revision.
            "--eval-repo",
            "BlackCat1337/gemma-trace-v5-eval",
            "--eval-repo-revision",
            "2" * 40,  # Synthetic evaluation fixture revision.
            "--base-config",
            "gemma_trace/configs/v45_lean_pilot2k_sft.yaml",
            "--lora-r",
            "32",
            "--lora-alpha",
            "64",
            "--lora-dropout",
            "0.05",
            "--learning-rate",
            "1.5e-5",
            "--per-device-train-batch-size",
            "1",
            "--gradient-accumulation-steps",
            "16",
            "--num-train-epochs",
            "1.0",
            "--max-length",
            "3072",
            "--replay-repeat",
            "2",
            "--allow-nl-modes",
            "--seed",
            "43",
            "--wise-ft-lambda",
            "0.70",
            "--expected-soft-tokens",
            "560",
            "--report_to=none",
            "--output-dir",
            str(tmp_path / "out_model"),
            "--work-dir",
            str(tmp_path / "work"),
            "--output-json",
            str(out_json),
            "--dry-run",
        ]
    )
    assert rc == 0
    plan = json.loads(out_json.read_text(encoding="utf-8"))
    assert plan["dry_run"] is True
    assert plan["zero_credential_mode"] is True
    assert plan["runtime_env"]["implicit_token_disabled"] is True
    assert plan["runtime_env"]["ambient_token_stripped"] is True
    assert plan["runtime_env"]["telemetry_disabled"] is True
    assert plan["report_to"] == "none"
    assert plan["base_revision_pinned_sha40"] is True

    cfg = plan["halo_sft_config"]
    assert cfg["assistant_message_template"] == "<channel|>"
    assert cfg["lora_r"] == 32
    assert cfg["lora_alpha"] == 64
    assert cfg["lora_dropout"] == pytest.approx(0.05)
    assert cfg["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert cfg["learning_rate"] == pytest.approx(1.5e-5)
    assert cfg["per_device_train_batch_size"] == 1
    assert cfg["gradient_accumulation_steps"] == 16
    assert cfg["num_train_epochs"] == pytest.approx(1.0)
    assert cfg["max_length"] == 3072
    assert cfg["seed"] == 43
    assert cfg["report_to"] == "none"
    assert cfg["save_strategy"] == "epoch"
    assert cfg["dataloader_num_workers"] == 0
    assert "warmup_ratio" not in cfg
    assert plan["wise_ft_export"]["lambda"] == pytest.approx(0.70)
    assert plan["wise_ft_export"]["anchor"] == "base"
    # Restores ambient env cleanly after context exit
    assert os.environ.get("HF_TOKEN") == "ambient-token-for-zero-cred-test-1"


def test_external_export_uses_private_sibling_work_directory(tmp_path: Path) -> None:
    export = tmp_path.resolve() / "model"
    parser = repro.build_arg_parser()
    argv = ["--output-dir", str(export), "--dry-run", "--report_to=none"]
    plan = repro.run_halo_sft_repro(parser.parse_args(argv))
    assert Path(plan["wise_ft_export"]["output_dir"]) == export
    assert Path(plan["halo_sft_config"]["output_dir"]).is_relative_to(export.parent / "_model_work")
    for unsafe in (export, export / "work"):
        with pytest.raises(ValueError, match="private work directory must be outside"):
            repro.run_halo_sft_repro(parser.parse_args([*argv, "--work-dir", str(unsafe)]))


def test_rejects_nonzero_report_to_and_sealed_inputs(tmp_path: Path) -> None:
    parser = repro.build_arg_parser()
    bad_report = parser.parse_args(["--report_to=wandb", "--dry-run", "--output-dir", str(tmp_path / "m")])
    with pytest.raises(ValueError, match="report_to=none"):
        repro.run_halo_sft_repro(bad_report)

    bad_sealed = parser.parse_args(
        [
            "--spatial-train-files",
            "inputs/bop/ycbv_sealed_cf_real.tar.gz",
            "--dry-run",
            "--output-dir",
            str(tmp_path / "m"),
        ]
    )
    with pytest.raises(ValueError, match="sealed"):
        repro.run_halo_sft_repro(bad_sealed)


def test_safe_extract_rejects_path_traversal(tmp_path: Path) -> None:
    evil_tar = tmp_path / "evil.tar.gz"
    src = tmp_path / "payload.txt"
    src.write_text("boom", encoding="utf-8")
    with tarfile.open(evil_tar, "w:gz") as tf:
        info = tf.gettarinfo(str(src), arcname="../escape.txt")
        with src.open("rb") as fh:
            tf.addfile(info, fh)
    with pytest.raises(ValueError, match="path traversal"):
        repro._safe_extract_tar_archive(evil_tar, tmp_path / "extract")


@pytest.mark.parametrize("omit_ocr", [False, True])
def test_end_to_end_orchestration_wires_all_six_stages_zero_cred(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    omit_ocr: bool,
) -> None:
    # Stage fake public local train & eval repos with minimal valid tarballs
    train_repo = tmp_path / "train_repo"
    eval_repo = tmp_path / "eval_repo"
    for rel in (
        *repro.DEFAULT_SPATIAL_TRAIN_FILES,
        *repro.DEFAULT_REAL_TRAIN_FILES,
        *repro.DEFAULT_SYNTH_VAL_FILES,
    ):
        _make_tar_gz(train_repo / rel, {"records.jsonl": b'{"id":"row1"}\n'})
    _make_tar_gz(train_repo / repro.DEFAULT_REPLAY_FILE, {"concise_replay_400.jsonl": b'{"id":"rep1"}\n'})
    _make_tar_gz(eval_repo / repro.DEFAULT_OPEN_EVAL_TLESS_FILE, {"records.jsonl": b'{"id":"tless1"}\n'})
    ocr = {"vqa_ocr_30.jsonl": b'{"id":"vqa1"}\n'}
    if omit_ocr:
        ocr = {
            "general_check_vqa_ocr/vqa_ocr.jsonl": b"",
            "general_check_vqa_ocr/vqa_ocr_manifest.jsonl": b"",
            "general_check_vqa_ocr/OMISSION.json": json.dumps(
                {"component": "vqa_ocr", "status": "omitted", "scorable": False, "original_rows": 30, "released_rows": 0}
            ).encode(),
        }
    _make_tar_gz(eval_repo / repro.DEFAULT_OPEN_EVAL_VQA_OCR_FILE, ocr)

    base_560 = tmp_path / "base_560"
    base_560.mkdir()
    (base_560 / "tokenizer.json").write_text("{}", encoding="utf-8")
    (base_560 / "processor_config.json").write_text(
        json.dumps({"image_seq_length": 560, "image_processor": {"max_soft_tokens": 560}}),
        encoding="utf-8",
    )
    (base_560 / "chat_template.jinja").write_text(
        "{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}{%- endif -%}"
        "{%- if message['role'] == 'assistant' -%}{{- '<|turn>model\\n' -}}{%- endif -%}",
        encoding="utf-8",
    )

    monkeypatch.setenv("HF_TOKEN", "ambient-token-should-be-stripped")
    recorded_cmds: list[tuple[list[str], dict[str, str]]] = []
    exported_calls: list[dict[str, Any]] = []

    def fake_stage_cmd(cmd: list[str], log_path: Path, *, cwd: str, env: dict[str, str]) -> dict[str, Any]:
        recorded_cmds.append((list(cmd), dict(env)))
        assert "HF_TOKEN" not in env
        assert env.get("HF_HUB_DISABLE_IMPLICIT_TOKEN") == "1"
        assert env.get("WANDB_MODE") == "disabled"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("ok\n", encoding="utf-8")
        # Simulate general_check export
        if "general_check.py" in " ".join(cmd):
            assert ("--vqa-ocr-jsonl" in cmd) == (not omit_ocr)
            if omit_ocr:
                assert cmd[cmd.index("--axes") + 1] == "if,knowledge,math,tool_calls"
            idx = cmd.index("--export-jsonl") + 1
            Path(cmd[idx]).write_text('{"id":"gc1"}\n', encoding="utf-8")
        # Simulate Halo SFT writing checkpoint-381 adapter
        if any(c.endswith(".yaml") for c in cmd):
            cfg_file = Path(next(c for c in cmd if c.endswith(".yaml")))
            loaded_cfg = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
            assert loaded_cfg["report_to"] == "none"
            assert loaded_cfg["lora_r"] == 32
            assert loaded_cfg["seed"] == 43
            ckpt = Path(loaded_cfg["output_dir"]) / "checkpoint-381"
            ckpt.mkdir(parents=True, exist_ok=True)
            (ckpt / "adapter_config.json").write_text(
                json.dumps({"r": 32, "base_model_name_or_path": str(base_560)}), encoding="utf-8"
            )
            (ckpt / "adapter_model.safetensors").write_bytes(b"stub")
        return {"returncode": 0, "seconds": 0.01}

    def fake_assemble(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["allow_nl_modes"] is True
        assert all(p.stat().st_size > 0 for p in kwargs["eval_dedup_jsonls"])
        assert kwargs["replay_repeat"] == 2
        assert kwargs["seed"] == 43
        assert len(kwargs["spatial_jsonls"]) == 2
        assert len(kwargs["real_jsonls"]) == 3
        out_dir = Path(kwargs["output_dir"])
        hf_dir = out_dir / "hf_dataset"
        hf_dir.mkdir(parents=True, exist_ok=True)
        rec = out_dir / "train_records.jsonl"
        rec.write_text('{"id":"train1"}\n', encoding="utf-8")
        return {
            "hf_dataset_dir": str(hf_dir),
            "train_records_jsonl": str(rec),
            "split_counts": {"train_total": 6094},
        }

    def fake_verify_splits(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["require_no_unknown_train_domain"] is True
        return {"returncode": 0, "report": {"passed": True, "hard_violations": 0}}

    def fake_export(**kwargs: Any) -> dict[str, Any]:
        exported_calls.append(kwargs)
        assert len(kwargs["stages"]) == 1
        assert kwargs["stages"][0].lam == pytest.approx(0.70)
        assert kwargs["stages"][0].anchor == "base"
        assert kwargs["expected_soft_tokens"] == 560
        Path(kwargs["output_dir"]).mkdir(parents=True, exist_ok=True)
        return {"vision_frozen_verified": True, "symlink_count": 0}

    class _FakeSafeOpen:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _FakeSafeOpen:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

        def keys(self) -> list[str]:
            return [
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
            ]

    monkeypatch.setattr(
        repro,
        "resolve_sft_model_and_template",
        lambda base_dir, tmpl_dir, model_id: (base_dir, "<channel|>", None),
    )
    monkeypatch.setattr(repro, "restore_upstream_adapter_metadata", lambda *_a, **_kw: {"restored": True})
    monkeypatch.setattr(safetensors, "safe_open", _FakeSafeOpen)

    args = repro.build_arg_parser().parse_args(
        [
            "--base-model-dir",
            str(base_560),
            "--train-repo",
            str(train_repo),
            "--eval-repo",
            str(eval_repo),
            "--report_to=none",
            "--output-dir",
            str(tmp_path / "final_model"),
            "--work-dir",
            str(tmp_path / "work"),
        ]
    )
    summary = repro.run_halo_sft_repro(
        args,
        stage_runner=fake_stage_cmd,
        assemble_fn=fake_assemble,
        verify_splits_fn=fake_verify_splits,
        export_fn=fake_export,
    )
    assert summary["dry_run"] is False
    assert summary["stages"]["general_check_firewall_scope"] == {"items": 120 if omit_ocr else 150, "ocr_omitted": omit_ocr}
    assert summary["stages"]["assemble_dataset"]["split_counts"]["train_total"] == 6094
    assert summary["stages"]["verify_splits"]["report"]["hard_violations"] == 0
    assert summary["stages"]["export_merged_model"]["vision_frozen_verified"] is True
    assert len(exported_calls) == 1
    assert any("general_check.py" in " ".join(c) for c, _ in recorded_cmds)
    assert any("sft" in " ".join(c) for c, _ in recorded_cmds)
    assert any("adapter-check" in " ".join(c) for c, _ in recorded_cmds)


@pytest.mark.parametrize(
    "filename",
    [repro.DEFAULT_REPLAY_FILE, *repro.DEFAULT_REAL_TRAIN_FILES],
)
def test_public_input_rejects_unapproved_payload_before_extraction(tmp_path: Path, filename: str) -> None:
    candidate = _make_tar_gz(tmp_path / "replay.tar.gz", {"records.jsonl": b'{"id":"old"}\n'})
    destination = tmp_path / "staged"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        repro._download_and_stage_public_archive(
            repo_id=repro.DEFAULT_TRAIN_REPO,
            revision=repro.DEFAULT_TRAIN_REPO_REVISION,
            filename=filename,
            dst_dir=destination,
            preferred_names=("records.jsonl",),
            allow_hf_token=False,
            download_fn=lambda **_kwargs: candidate,
        )
    assert not destination.exists()
