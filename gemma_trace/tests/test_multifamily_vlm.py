"""Unit tests for multi-family VLM support (Qwen3.5-9B and Ministral-3) across train, WiSE-FT, export, and eval."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from gemma_trace.eval import eval_trace as et
from gemma_trace.eval import freeform_real_eval as ff
from gemma_trace.eval import general_check as gc_mod
from gemma_trace.scripts.verify_pilot_artifacts import check_adapter, hash_frozen_vision_shards
from gemma_trace.train.colab_train_eval import validate_trainable_parameter_names
from gemma_trace.train.export_merged_model import ExportStageSpec, export_merged_model
from gemma_trace.train.run_halo_sft_repro import build_arg_parser, run_halo_sft_repro
from gemma_trace.train.wise_ft_merge import hash_frozen_vision_tensors, wise_ft_interpolate


def test_lm_only_guard_accepts_qwen35_and_ministral3_and_rejects_vision() -> None:
    qwen_keys = [
        "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",
        "base_model.model.model.language_model.layers.0.linear_attn.in_proj_qkv.lora_B.weight",
        "base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight",
        "base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_B.weight",
        "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight",
        "base_model.model.model.language_model.layers.3.mlp.gate_proj.lora_A.weight",
        "base_model.model.model.language_model.layers.3.mlp.gate_proj.lora_B.weight",
    ]
    with pytest.raises(ValueError, match="scope guard FAILED"):
        validate_trainable_parameter_names(qwen_keys)
    res_q = validate_trainable_parameter_names(qwen_keys, allow_mlp=True)
    assert res_q["passed"] is True
    assert set(res_q["adapted_projections"]) == {"gate_proj", "in_proj_qkv", "out_proj", "q_proj"}

    ministral_keys = [
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
        "base_model.model.model.language_model.layers.39.mlp.down_proj.lora_A.weight",
        "base_model.model.model.language_model.layers.39.mlp.down_proj.lora_B.weight",
    ]
    with pytest.raises(ValueError, match="scope guard FAILED"):
        validate_trainable_parameter_names(ministral_keys)
    res_m = validate_trainable_parameter_names(ministral_keys, allow_mlp=True)
    assert res_m["passed"] is True
    assert set(res_m["adapted_projections"]) == {"down_proj", "q_proj"}

    for bad in (
        "base_model.model.model.visual.blocks.0.attn.qkv.lora_A.weight",
        "base_model.model.vision_tower.transformer.layers.0.attention.q_proj.lora_A.weight",
        "base_model.model.multi_modal_projector.linear_1.lora_A.weight",
        "base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight",
    ):
        for allow_mlp in (False, True):
            with pytest.raises(ValueError, match="vision-freeze guard FAILED"):
                validate_trainable_parameter_names([bad], allow_mlp=allow_mlp)


def test_wise_ft_and_export_preserve_qwen35_visual_and_ministral3_vision(tmp_path: Path) -> None:
    # Qwen3.5 layout: model.visual.* + preprocessor_config.json (no processor_config.json)
    q_base = tmp_path / "q_base"
    q_merged = tmp_path / "q_merged"
    q_out = tmp_path / "q_out"
    q_base.mkdir()
    q_merged.mkdir()
    (q_base / "preprocessor_config.json").write_text('{"size": {"longest_edge": 589824}}\n', encoding="utf-8")
    (q_base / "config.json").write_text('{"model_type": "qwen3_5"}\n', encoding="utf-8")
    w_vis = torch.ones((4, 4), dtype=torch.bfloat16)
    w_lm0 = torch.zeros((4, 4), dtype=torch.bfloat16)
    w_lm1 = torch.ones((4, 4), dtype=torch.bfloat16) * 2.0
    save_file(
        {"model.visual.blocks.0.attn.qkv.weight": w_vis, "model.language_model.layers.3.self_attn.q_proj.weight": w_lm0},
        str(q_base / "model.safetensors"),
    )
    save_file(
        {"model.visual.blocks.0.attn.qkv.weight": w_vis, "model.language_model.layers.3.self_attn.q_proj.weight": w_lm1},
        str(q_merged / "model.safetensors"),
    )
    vh_base = hash_frozen_vision_tensors(q_base)
    vh_verify = hash_frozen_vision_shards(q_base)
    assert vh_base["vision_tensor_count"] == 1
    assert vh_base["manifest_sha256"] == vh_verify["manifest_sha256"]

    rep = wise_ft_interpolate(
        q_base,
        q_merged,
        q_out,
        0.5,
        expected_soft_tokens=None,
        require_processor_config=False,
        verify_vision_hash=True,
    )
    assert rep["vision_frozen_verified"] is True
    assert (q_out / "preprocessor_config.json").is_file()

    # Check export_merged_model with regex adapter and expected_soft_tokens=None
    adapter_dir = tmp_path / "q_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "r": 4,
                "lora_alpha": 8,
                "target_modules": r".*language_model\.layers\.\d+\.self_attn\.q_proj",
                "base_model_name_or_path": str(q_base),
            }
        ),
        encoding="utf-8",
    )
    save_file(
        {
            "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight": torch.ones((4, 4)),
            "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight": torch.ones((4, 4)),
        },
        str(adapter_dir / "adapter_model.safetensors"),
    )
    ac = check_adapter(adapter_dir, expected_soft_tokens=0, expected_rank=4, base_dir=q_base, require_trained=True)
    assert ac["forbidden_hits"] == 0
    assert ac["num_adapted_modules"] == 1

    def _fake_merge(_wrap: Path, dst: Path) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        save_file(
            {
                "model.visual.blocks.0.attn.qkv.weight": w_vis,
                "model.language_model.layers.3.self_attn.q_proj.weight": w_lm1,
            },
            str(dst / "model.safetensors"),
        )

    exp_dir = tmp_path / "q_export"
    manifest = export_merged_model(
        base_dir=q_base,
        stages=[ExportStageSpec(adapter_dir=adapter_dir, lam=0.7, anchor="base")],
        output_dir=exp_dir,
        expected_soft_tokens=None,
        require_processor_config=False,
        merge_fn=_fake_merge,
    )
    assert manifest["vision_frozen_verified"] is True
    assert manifest["symlink_count"] == 0
    assert (exp_dir / "preprocessor_config.json").is_file()


def test_multifamily_special_stripping_and_ministral3_deterministic_system() -> None:
    # Qwen3.5 <think>...</think> + <|im_end|>
    q_raw = "<think>\nchecking occluder\n</think>\n\nEvidence: hidden\nSeen: none\nAnswer: unknown\nNext: right<|im_end|>"
    parsed_q = et.parse_inspect_prediction(q_raw)
    assert parsed_q["parse_ok"] is True
    assert parsed_q["evidence"] == "hidden"
    assert parsed_q["answer"] == "unknown"

    # Ministral-3 </s>
    m_raw = "Evidence: visible\nSeen: photo1\nAnswer: left\nNext: none</s>"
    parsed_m = et.parse_inspect_prediction(m_raw)
    assert parsed_m["parse_ok"] is True
    assert parsed_m["answer"] == "left"

    # General check strips <|im_end|> / </s> while preserving Gemma-4 tool call tokens
    tc_raw = '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|><|im_end|>'
    assert gc_mod.strip_thinking_preserve_tools(tc_raw) == '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>'

    # Freeform strips <think>...</think> and </s>
    ff_clean, ff_th = ff.strip_thinking_and_specials("<think>check</think>Cannot tell because it is hidden.</s>")
    assert ff_clean == "Cannot tell because it is hidden."
    assert ff_th == "check"

    # Deterministic system message fires ONLY when strftime_now is in template
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Hi"}]}]
    p_ministral = SimpleNamespace(chat_template='{% set today = strftime_now("%Y-%m-%d") %}', tokenizer=SimpleNamespace())
    out_m = et.ensure_deterministic_system_message(p_ministral, msgs)
    assert out_m[0]["role"] == "system"
    assert out_m[1]["role"] == "user"

    p_qwen = SimpleNamespace(chat_template="{{ messages }}", tokenizer=SimpleNamespace())
    out_q = et.ensure_deterministic_system_message(p_qwen, msgs)
    assert out_q == msgs


def test_resolve_processor_image_token_handles_none_tokenizer_attr() -> None:
    class _Tok:
        image_token = None

        def convert_tokens_to_ids(self, tok: str) -> int | None:
            return {"<|image_pad|>": 248056, "[IMG]": 10}.get(tok)

    p_qwen = SimpleNamespace(image_token="<|image_pad|>", tokenizer=_Tok())
    assert et.resolve_processor_image_token(p_qwen) == ("<|image_pad|>", 248056)
    p_min = SimpleNamespace(image_token="[IMG]", tokenizer=_Tok())
    assert et.resolve_processor_image_token(p_min) == ("[IMG]", 10)


def test_run_halo_sft_repro_dry_run_preserves_qwen35_regex(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg_path = repo_root / "gemma_trace" / "configs" / "qwen35_9b_trace_sft.yaml"
    if not cfg_path.is_file():
        pytest.skip("qwen35 config only present on ft-hf-qwen branch")
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--base-model",
            "Qwen/Qwen3.5-9B",
            "--base-revision",
            "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
            "--base-config",
            str(cfg_path),
            "--expected-soft-tokens",
            "0",
            "--max-length",
            "4096",
            "--report_to=none",
            "--output-dir",
            str(tmp_path / "out_qwen"),
            "--dry-run",
        ]
    )
    plan = run_halo_sft_repro(args, repo_root=repo_root)
    assert plan["report_to"] == "none"
    assert isinstance(plan["halo_sft_config"]["lora_target_modules"], str)
    assert "language_model" in plan["halo_sft_config"]["lora_target_modules"]
    assert plan["halo_sft_config"]["assistant_message_template"] == "<|im_start|>assistant\n"
    assert plan["wise_ft_export"]["expected_soft_tokens"] is None


def test_run_halo_sft_repro_dry_run_preserves_ministral3_regex(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    cfg_path = repo_root / "gemma_trace" / "configs" / "ministral3_14b_trace_sft.yaml"
    if not cfg_path.is_file():
        pytest.skip("ministral3 config only present on ft-mistral branch")
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--base-model",
            "mistralai/Ministral-3-14B-Instruct-2512-BF16",
            "--base-revision",
            "e4cc03482199411cf0051723b3303e2c6a93c8b6",
            "--base-config",
            str(cfg_path),
            "--expected-soft-tokens",
            "0",
            "--max-length",
            "8192",
            "--default-system-prompt",
            "You are a helpful and accurate visual assistant.",
            "--report_to=none",
            "--output-dir",
            str(tmp_path / "out_ministral"),
            "--dry-run",
        ]
    )
    plan = run_halo_sft_repro(args, repo_root=repo_root)
    assert plan["report_to"] == "none"
    assert isinstance(plan["halo_sft_config"]["lora_target_modules"], str)
    assert r"language_model\.layers" in plan["halo_sft_config"]["lora_target_modules"]
    assert plan["halo_sft_config"]["assistant_message_template"] == "[/INST]"
    assert plan["halo_sft_config"]["use_liger_kernel"] is False
    assert plan["halo_sft_config"]["packing"] is False
    assert plan["default_system_prompt"] == "You are a helpful and accurate visual assistant."
    assert plan["wise_ft_export"]["expected_soft_tokens"] is None


def test_configure_processor_image_bounds_enables_pixtral_do_pad() -> None:
    class PixtralImageProcessor:
        def __init__(self) -> None:
            self.size = {"longest_edge": 1540}
            self.do_pad = None

    class Qwen2VLImageProcessor:
        def __init__(self) -> None:
            self.max_pixels = 1000000
            self.do_pad = False

    p_pix = SimpleNamespace(image_processor=PixtralImageProcessor())
    et.configure_processor_image_bounds(p_pix, max_image_edge=728)
    assert p_pix.image_processor.size["longest_edge"] == 728
    assert p_pix.image_processor.do_pad is True

    p_qw = SimpleNamespace(image_processor=Qwen2VLImageProcessor())
    et.configure_processor_image_bounds(p_qw, max_image_pixels=589824)
    assert p_qw.image_processor.max_pixels == 589824
    assert p_qw.image_processor.do_pad is False
