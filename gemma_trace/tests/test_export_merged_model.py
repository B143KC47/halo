"""CPU unit tests for `gemma_trace/train/export_merged_model.py` and warm-start `smpo-stage2` CLI guards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from gemma_trace.train import export_merged_model as em
from gemma_trace.train import run_halo_sft_repro as repro
from gemma_trace.train import run_v5_colab_jobs as jobs


def _make_synthetic_base_model(base_dir: Path, *, soft_tokens: int = 560) -> None:
    base_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        "model.language_model.layers.0.self_attn.q_proj.weight": torch.full((4, 4), 1.0, dtype=torch.bfloat16),
        "model.language_model.layers.0.self_attn.v_proj.weight": torch.full((4, 4), 2.0, dtype=torch.bfloat16),
        "vision_tower.encoder.layer0.weight": torch.arange(16, dtype=torch.bfloat16).reshape(4, 4),
        "multi_modal_projector.linear.weight": torch.full((4, 4), 0.5, dtype=torch.bfloat16),
    }
    save_file(tensors, str(base_dir / "model.safetensors"))
    (base_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}) + "\n", encoding="utf-8")
    (base_dir / "processor_config.json").write_text(
        json.dumps({"image_seq_length": soft_tokens, "image_processor": {"max_soft_tokens": soft_tokens}}) + "\n",
        encoding="utf-8",
    )


def _make_synthetic_adapter(adapter_dir: Path, *, delta_q: float, delta_v: float, bad_vision: bool = False) -> None:
    adapter_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.full(
            (1, 4), delta_q, dtype=torch.float32
        ),
        "base_model.model.model.language_model.layers.0.self_attn.v_proj.lora_A.weight": torch.full(
            (1, 4), delta_v, dtype=torch.float32
        ),
    }
    if bad_vision:
        tensors["base_model.model.vision_tower.encoder.layer0.lora_A.weight"] = torch.ones((1, 4), dtype=torch.float32)
    save_file(tensors, str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": 16, "lora_alpha": 32, "base_model_name_or_path": "/placeholder"}) + "\n",
        encoding="utf-8",
    )


def _synthetic_merge_fn(wrapper_dir: Path, out_dir: Path) -> None:
    """Deterministic streaming-merge stand-in adding adapter delta_q/delta_v onto wrapped base."""
    acfg = json.loads((wrapper_dir / "adapter_config.json").read_text(encoding="utf-8"))
    base_dir = Path(acfg["base_model_name_or_path"])
    with safe_open(str(wrapper_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as af:
        dq = float(af.get_tensor("base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight")[0, 0])
        dv = float(af.get_tensor("base_model.model.model.language_model.layers.0.self_attn.v_proj.lora_A.weight")[0, 0])
    out_tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(base_dir / "model.safetensors"), framework="pt", device="cpu") as bf:
        for k in list(bf.keys()):
            t = bf.get_tensor(k)
            if k.endswith("q_proj.weight"):
                t = (t.float() + dq).to(t.dtype)
            elif k.endswith("v_proj.weight"):
                t = (t.float() + dv).to(t.dtype)
            out_tensors[k] = t.contiguous()
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(out_dir / "model.safetensors"))
    (out_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}) + "\n", encoding="utf-8")
    # Deliberately write wrong soft tokens to prove exporter restores & verifies base 560 processor_config!
    (out_dir / "processor_config.json").write_text(
        json.dumps({"image_seq_length": 280, "image_processor": {"max_soft_tokens": 280}}) + "\n",
        encoding="utf-8",
    )


def test_parse_stage_spec_handles_windows_drive_paths_and_rejects_bad_inputs() -> None:
    spec = em.parse_stage_spec(r"C:\models\sft_ckpt:0.85:base")
    assert spec.adapter_dir == Path(r"C:\models\sft_ckpt")
    assert spec.lam == pytest.approx(0.85)
    assert spec.anchor == "base"

    for bad in ("no_colons", "dir:0.0:prev", "dir:1.5:prev", "dir:0.5:wrong", ":0.5:prev"):
        with pytest.raises(ValueError):
            em.parse_stage_spec(bad)


def test_export_merged_model_2stage_and_3stage_compounded_vs_uncompounded(tmp_path: Path) -> None:
    """Verifies exact bf16 math for 2-stage and 3-stage (compounded vs uncompounded), zero symlinks, and 560/vision."""
    base_dir = tmp_path / "base_560"
    _make_synthetic_base_model(base_dir)
    a_init = tmp_path / "a_init"
    a_sft = tmp_path / "a_sft"
    a_smpo = tmp_path / "a_smpo"
    _make_synthetic_adapter(a_init, delta_q=4.0, delta_v=0.0)
    _make_synthetic_adapter(a_sft, delta_q=2.0, delta_v=4.0)
    _make_synthetic_adapter(a_smpo, delta_q=0.0, delta_v=2.0)

    # Case 1: 2-stage (SFT @ 1.0:prev + SMPO @ 0.5:prev) -> q = 1 + 2 = 3.0, v = 2 + 4 + 0.5*2 = 7.0
    out_2s = tmp_path / "out_2stage"
    m2 = em.export_merged_model(
        base_dir=base_dir,
        stages=[
            em.ExportStageSpec(a_sft, 1.0, "prev"),
            em.ExportStageSpec(a_smpo, 0.5, "prev"),
        ],
        output_dir=out_2s,
        merge_fn=_synthetic_merge_fn,
    )
    assert m2["vision_frozen_verified"] is True
    assert m2["symlink_count"] == 0
    assert m2["processor_max_soft_tokens"] == 560
    assert (out_2s / "export_manifest.json").is_file()
    with safe_open(str(out_2s / "model.safetensors"), framework="pt", device="cpu") as f:
        assert float(f.get_tensor("model.language_model.layers.0.self_attn.q_proj.weight")[0, 0]) == pytest.approx(3.0)
        assert float(f.get_tensor("model.language_model.layers.0.self_attn.v_proj.weight")[0, 0]) == pytest.approx(7.0)

    # Case 2: 3-stage compounded (init @ 0.5:base -> q=1+2=3; sft @ 0.5:base -> q=1+0.5*(3+2-1)=3, v=2+0.5*4=4; smpo @ 0.5:prev -> v=5)
    out_3c = tmp_path / "out_3stage_compounded"
    m3c = em.export_merged_model(
        base_dir=base_dir,
        stages=[
            em.ExportStageSpec(a_init, 0.5, "base"),
            em.ExportStageSpec(a_sft, 0.5, "base"),
            em.ExportStageSpec(a_smpo, 0.5, "prev"),
        ],
        output_dir=out_3c,
        merge_fn=_synthetic_merge_fn,
    )
    assert m3c["vision_frozen_verified"] is True
    with safe_open(str(out_3c / "model.safetensors"), framework="pt", device="cpu") as f:
        assert float(f.get_tensor("model.language_model.layers.0.self_attn.q_proj.weight")[0, 0]) == pytest.approx(3.0)
        assert float(f.get_tensor("model.language_model.layers.0.self_attn.v_proj.weight")[0, 0]) == pytest.approx(5.0)

    # Case 3: 3-stage uncompounded (init @ 0.5:base -> q=3; sft @ 0.5:prev -> q=3+0.5*2=4, v=2+0.5*4=4; smpo @ 0.5:prev -> v=5)
    out_3u = tmp_path / "out_3stage_uncompounded"
    em.export_merged_model(
        base_dir=base_dir,
        stages=[
            em.ExportStageSpec(a_init, 0.5, "base"),
            em.ExportStageSpec(a_sft, 0.5, "prev"),
            em.ExportStageSpec(a_smpo, 0.5, "prev"),
        ],
        output_dir=out_3u,
        merge_fn=_synthetic_merge_fn,
    )
    with safe_open(str(out_3u / "model.safetensors"), framework="pt", device="cpu") as f:
        assert float(f.get_tensor("model.language_model.layers.0.self_attn.q_proj.weight")[0, 0]) == pytest.approx(4.0)
        assert float(f.get_tensor("model.language_model.layers.0.self_attn.v_proj.weight")[0, 0]) == pytest.approx(5.0)


def test_export_merged_model_rejects_vision_adapter_and_supports_cli_dry_run(tmp_path: Path) -> None:
    base_dir = tmp_path / "base_560"
    _make_synthetic_base_model(base_dir)
    bad = tmp_path / "bad_vis_adapter"
    _make_synthetic_adapter(bad, delta_q=1.0, delta_v=1.0, bad_vision=True)
    with pytest.raises(ValueError, match="vision"):
        em.export_merged_model(
            base_dir=base_dir,
            stages=[em.ExportStageSpec(bad, 1.0, "prev")],
            output_dir=tmp_path / "out_bad",
            dry_run=True,
        )

    good = tmp_path / "good_adapter"
    _make_synthetic_adapter(good, delta_q=1.0, delta_v=1.0)
    out_j = tmp_path / "dry.json"
    rc = em.main(
        [
            "--base-dir",
            str(base_dir),
            "--output-dir",
            str(tmp_path / "out_dry"),
            "--stage",
            f"{good}:0.75:prev",
            "--output-json",
            str(out_j),
            "--dry-run",
        ]
    )
    assert rc == 0
    payload = json.loads(out_j.read_text(encoding="utf-8"))
    assert payload["dry_run"] is True
    assert len(payload["stages"]) == 1


def test_smpo_stage2_warm_start_init_adapter_cli_validation(tmp_path: Path) -> None:
    """`smpo-stage2` accepts `--stage1-init-adapter-uri` + `--stage1-init-lambda` + `--stage1-anchor` & validates XOR."""
    out_dir = tmp_path / "smpo_dry"
    rc = jobs.main(
        [
            "--job",
            "smpo-stage2",
            "--run-id",
            "dry_warm_smpo",
            "--stage1-adapter-uri",
            "hf://datasets/BlackCat1337/gemma-trace-v5-private/runs/flag2/ckpts/checkpoint-200",
            "--stage1-init-adapter-uri",
            "hf://datasets/BlackCat1337/gemma-trace-v5-private/runs/v5_arm_r_full_v3b_01/ckpts/checkpoint-120",
            "--stage1-init-lambda",
            "0.85",
            "--stage1-anchor",
            "base",
            "--stage1-lambda",
            "0.85",
            "--smpo-loss-type",
            "sigmoid",
            "--smpo-min-log-prob",
            "none",
            "--smpo-lower-clip-percentile",
            "none",
            "--smpo-pretokenize-answer-only",
            "--output-dir",
            str(out_dir),
            "--dry-run",
        ]
    )
    assert rc == 0

    with pytest.raises(ValueError, match="--stage1-init-adapter-uri requires --stage1-adapter-uri"):
        jobs.main(
            [
                "--job",
                "smpo-stage2",
                "--run-id",
                "dry_bad_xor",
                "--stage1-model-uri",
                "hf://datasets/BlackCat1337/gemma-trace-v5-private/runs/premerged",
                "--stage1-init-adapter-uri",
                "hf://datasets/BlackCat1337/gemma-trace-v5-private/runs/v5_arm_r_full_v3b_01/ckpts/checkpoint-120",
                "--dry-run",
            ]
        )


def test_export_publishes_portable_metadata_and_preserves_private_inputs(tmp_path: Path) -> None:
    base = tmp_path / "operator-workspace" / "base"
    adapter = tmp_path / "operator-workspace" / "adapter"
    output = tmp_path / "published"
    _make_synthetic_base_model(base)
    _make_synthetic_adapter(adapter, delta_q=2.0, delta_v=0.0)
    source = "google/gemma-4-26B-A4B-it"
    private_location = str(tmp_path / "operator-workspace" / "cache")
    processor_path = base / "processor_config.json"
    processor = json.loads(processor_path.read_text(encoding="utf-8"))
    processor["_name_or_path"] = private_location
    processor_path.write_text(json.dumps(processor), encoding="utf-8")
    private_processor_hash = hashlib.sha256(processor_path.read_bytes()).hexdigest()
    receipt = {
        "source_model_id": source, "cached_snapshot_dir": private_location, "output_dir": str(base),
        "processor_config_sha256": private_processor_hash,
    }
    (base / "trace_processor_manifest.json").write_text(json.dumps(receipt), encoding="utf-8")
    diagnostic = {"source_checkout": private_location}
    (base / "training_provenance.json").write_text(json.dumps(diagnostic), encoding="utf-8")

    def merge(wrapper: Path, result: Path) -> None:
        _synthetic_merge_fn(wrapper, result)
        config_dir = result / "original_adapter_config"
        config_dir.mkdir()
        config = (wrapper / "adapter_config.json").read_bytes()
        (config_dir / "adapter_config.json").write_bytes(config)

    result = em.export_merged_model(
        base_dir=base,
        stages=[em.ExportStageSpec(adapter, 0.5, "base")],
        output_dir=output,
        merge_fn=merge,
    )
    for artifact in output.rglob("*.json"):
        assert "operator-workspace" not in artifact.read_text(encoding="utf-8")
    assert result["base_dir"] == source
    assert result["stages"][0]["adapter_sha256"] is None
    public_processor_hash = hashlib.sha256((output / "processor_config.json").read_bytes()).hexdigest()
    assert result["processor_config_sha256"] == public_processor_hash != private_processor_hash
    assert result["stages"][0]["processor_config_sha256"] is None
    for filename in ("trace_processor_manifest.json", "wise_ft_manifest.json"):
        assert json.loads((output / filename).read_text(encoding="utf-8"))["processor_config_sha256"] == public_processor_hash
    published = json.loads((output / "original_adapter_config/adapter_config.json").read_text(encoding="utf-8"))
    assert published["base_model_name_or_path"] == source
    assert not (output / "training_provenance.json").exists()
    assert json.loads((base / "training_provenance.json").read_text(encoding="utf-8")) == diagnostic
    assert json.loads((base / "trace_processor_manifest.json").read_text(encoding="utf-8")) == receipt


def test_export_rejects_work_files_before_replacing_release(tmp_path: Path) -> None:
    base, adapter, output = tmp_path / "base", tmp_path / "adapter", tmp_path / "published"
    _make_synthetic_base_model(base)
    _make_synthetic_adapter(adapter, delta_q=1.0, delta_v=0.0)
    (base / "evaluation_notes.json").write_text('{"internal": true}', encoding="utf-8")
    output.mkdir()
    previous = output / "README.md"
    previous.write_text("Previous release\n", encoding="utf-8")
    with pytest.raises(ValueError, match="standalone model files"):
        em.export_merged_model(
            base_dir=base,
            stages=[em.ExportStageSpec(adapter, 1.0)],
            output_dir=output,
            merge_fn=_synthetic_merge_fn,
        )
    assert previous.read_text(encoding="utf-8") == "Previous release\n"
    assert not (output / "evaluation_notes.json").exists()


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("README.md", "The job ran in /workspace/fixture-user/work."),
        ("README.md", "The source remote is https://github.com/example/fixture-private."),
        ("config.json", '{"details": {"summary": "Built under /home/fixture-user/checkpoint"}}'),
        ("original_adapter_config/adapter_config.json", '{"auth": {"apiKey": "synthetic-test-value"}}'),
        ("original_adapter_config/adapter_config.json", '{"grading_notes": [{"score": 2}]}'),
        ("README.md", "Source data came from hf://datasets/example/fixture-private."),
        ("tokenizer.json", '{"model": {"vocab": {"hello": 1}}, "metadata": {"token": "fixture"}}'),
    ],
)
def test_export_refuses_embedded_private_inputs(tmp_path: Path, name: str, payload: str) -> None:
    base, adapter, output = tmp_path / "base", tmp_path / "adapter", tmp_path / "published"
    _make_synthetic_base_model(base)
    _make_synthetic_adapter(adapter, delta_q=1.0, delta_v=0.0)

    def merge(wrapper: Path, result: Path) -> None:
        _synthetic_merge_fn(wrapper, result)
        fixture = result / name
        fixture.parent.mkdir(parents=True, exist_ok=True)
        fixture.write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError, match="Private metadata"):
        em.export_merged_model(
            base_dir=base,
            stages=[em.ExportStageSpec(adapter, 1.0)],
            output_dir=output,
            merge_fn=merge,
        )
    assert not output.exists()


def test_unknown_source_receipt_keeps_only_public_processor_measurements(tmp_path: Path) -> None:
    _make_synthetic_base_model(tmp_path)
    receipt = tmp_path / "trace_processor_manifest.json"
    receipt.write_text(json.dumps({
        "source_model_id": "example/fixture-private", "resolved_snapshot_commit": "c" * 40,
        "pinned_revision": "fixture-local", "max_soft_tokens": 560, "internal_field": "fixture observation",
    }), encoding="utf-8")
    public_base = em._public_base(tmp_path, None)
    em._prepare_public_files(tmp_path, public_base, public_base, None)
    result = json.loads(receipt.read_text(encoding="utf-8"))
    assert result["source_model_id"] == em.LOCAL_BASE
    assert result["pinned_revision"] is None and result["resolved_snapshot_commit"] is None
    assert result["max_soft_tokens"] == 560 and "internal_field" not in result
    # Vocabulary items are language data. A path-like lexical item is not work metadata.
    tokenizer = tmp_path / "tokenizer.json"
    tokens = {"model": {"vocab": {"/home/fixture-user": 7}}, "version": "1.0"}
    tokenizer.write_text(json.dumps(tokens), encoding="utf-8")
    index = {"weight_map": {"model.weight": "model.safetensors-00001-of-00004.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    em._prepare_public_files(tmp_path, public_base, public_base, None)
    assert json.loads(tokenizer.read_text(encoding="utf-8")) == tokens


@pytest.mark.parametrize(
    ("flag", "relative_path", "reason"),
    [("--work-dir", "work", "private work directory"), ("--output-json", "report.json", "private report")],
)
def test_sft_driver_keeps_private_diagnostics_outside_release(
    tmp_path: Path, flag: str, relative_path: str, reason: str
) -> None:
    output = tmp_path / "published"
    with pytest.raises(ValueError, match=reason):
        repro.main(["--output-dir", str(output), flag, str(output / relative_path), "--dry-run"])
    assert not output.exists()
