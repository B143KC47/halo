"""CPU-only unit tests for Day-1 Gemma-TRACE v4.5 pilots, evaluator, and Halo 1.3.0 invariants."""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import py_compile
import sys
import tempfile
import types
from pathlib import Path

import pytest
import torch
import yaml
from PIL import Image
from safetensors.torch import save_file
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = REPO_ROOT / "gemma_trace"

if str(TRACE_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(TRACE_ROOT / "scripts"))
if str(TRACE_ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(TRACE_ROOT / "eval"))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_gemma_trace_python_files_compile():
    py_files = sorted(TRACE_ROOT.rglob("*.py"))
    assert len(py_files) >= 7
    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)


def test_modal_worker_remote_import_path_does_not_index_error(monkeypatch):
    """Regression test: Modal mounts entrypoint at /root/run_pilots_modal.py where parents[2] raises IndexError."""
    dummy_modal = types.ModuleType("modal")

    class _DummyImage:
        @staticmethod
        def from_registry(*_a, **_kw):
            return _DummyImage()

        def entrypoint(self, *_a, **_kw):
            return self

        def run_commands(self, *_a, **_kw):
            return self

        def env(self, *_a, **_kw):
            return self

        def add_local_dir(self, *_a, **_kw):
            raise AssertionError("add_local_dir must not run inside remote worker when modal.is_local() is False")

    class _DummyApp:
        def __init__(self, *_a, **_kw):
            pass

        def function(self, *_a, **_kw):
            return lambda fn: fn

        def local_entrypoint(self, *_a, **_kw):
            return lambda fn: fn

    class _DummyVolume:
        @staticmethod
        def from_name(*_a, **_kw):
            return object()

    class _DummySecret:
        @staticmethod
        def from_name(*_a, **_kw):
            return object()

    dummy_modal.App = _DummyApp
    dummy_modal.Image = _DummyImage
    dummy_modal.Volume = _DummyVolume
    dummy_modal.Secret = _DummySecret
    dummy_modal.is_local = lambda: False
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)

    src = (TRACE_ROOT / "scripts" / "run_pilots_modal.py").read_text(encoding="utf-8")
    ns: dict[str, object] = {"__name__": "run_pilots_modal_remote", "__file__": "/root/run_pilots_modal.py"}
    exec(compile(src, "/root/run_pilots_modal.py", "exec"), ns)
    assert ns["TRACE_DIR"] == Path("/workspace/gemma_trace")


def test_patch_processor_config_overlap_and_probe_geometry(tmp_path: Path):
    mod = _load_module("prepare_model_560_test", TRACE_ROOT / "scripts" / "prepare_model_560.py")
    assert mod.DEFAULT_REVISION == "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"

    # Overlapping source/destination paths must be rejected before deleting anything
    src_dir = tmp_path / "cached_snap"
    src_dir.mkdir()
    with pytest.raises(ValueError, match="overlapping"):
        mod._reject_overlapping_paths(src_dir, src_dir)
    with pytest.raises(ValueError, match="overlapping"):
        mod._reject_overlapping_paths(src_dir, src_dir / "nested")

    src_cfg = {
        "image_seq_length": 280,
        "processor_class": "Gemma4Processor",
        "image_processor": {
            "image_processor_type": "Gemma4ImageProcessor",
            "max_soft_tokens": 280,
            "image_seq_length": 280,
            "patch_size": 16,
            "pooling_kernel_size": 3,
        },
        "video_processor": {"max_soft_tokens": 70},
    }
    src = tmp_path / "src_processor_config.json"
    dst = tmp_path / "dst_processor_config.json"
    src.write_text(json.dumps(src_cfg), encoding="utf-8")

    sha1 = mod.patch_processor_config(src, dst, 560)
    sha2 = mod.patch_processor_config(src, dst, 560)
    assert sha1 == sha2 and len(sha1) == 64

    patched = json.loads(dst.read_text(encoding="utf-8"))
    assert patched["image_seq_length"] == 560
    assert patched["image_processor"]["max_soft_tokens"] == 560
    assert patched["image_processor"]["image_seq_length"] == 560
    assert patched["video_processor"]["max_soft_tokens"] == 70

    with pytest.raises(ValueError, match="max_soft_tokens must be one of"):
        mod.patch_processor_config(src, dst, 300)

    side_mult = 16 * 3
    for expected_tokens, (w, h) in mod.EXACT_PROBE_SIZE_BY_TOKENS.items():
        assert w % side_mult == 0 and h % side_mult == 0
        assert (w // side_mult) * (h // side_mult) == expected_tokens


def test_eval_trace_exif_parser_and_conflict_rejection(tmp_path: Path):
    mod = _load_module("eval_trace_test", TRACE_ROOT / "eval" / "eval_trace.py")

    raw = Image.new("RGB", (80, 40), (0, 0, 255))
    for x in range(40):
        for y in range(40):
            raw.putpixel((x, y), (255, 0, 0))
    exif = raw.getexif()
    exif[0x0112] = 6  # Rotate 90 CW
    jpg_path = tmp_path / "rotated_portrait.jpg"
    raw.save(jpg_path, format="JPEG", exif=exif.tobytes(), quality=95)

    upright = mod.load_upright_rgb(jpg_path)
    assert upright.size == (40, 80)
    top_r, _, top_b = upright.getpixel((20, 10))
    bot_r, _, bot_b = upright.getpixel((20, 70))
    assert top_r > 200 and top_b < 50
    assert bot_b > 200 and bot_r < 50

    assert mod.parse_prediction("Frame: subject | Evidence: clear\nAnswer: (B)") == {
        "frame": "subject",
        "evidence": "clear",
        "option": "B",
        "action": None,
    }
    assert mod.parse_prediction("Answer: (C)")["option"] == "C"
    assert mod.parse_prediction("  (D)\n")["option"] == "D"
    assert mod.parse_prediction("Options: (A) Red (B) Blue (C) Cannot be determined.")["option"] is None
    assert mod.parse_prediction("Clearly the answer is (B).")["option"] == "B"

    # Conflicting explicit answers MUST be rejected!
    assert mod.parse_prediction("Answer: (A)\nCorrection. Answer: (B)")["option"] is None

    # TRACE Inspect v4.5 next-view action parsing
    insp = mod.parse_prediction("Evidence: blocked by monitor.\nAnswer: (C)\nNext Action: MOVE_LEFT")
    assert insp["option"] == "C"
    assert insp["action"] == "MOVE_LEFT"


def test_eval_trace_metrics_anti_gaming_paired_smb_far_and_v45_inspect():
    mod = _load_module("eval_trace_metrics_test", TRACE_ROOT / "eval" / "eval_trace.py")

    # 1. Incomplete singleton bundles MUST raise ValueError (never award S_TRACE=100!)
    singleton_recs = [
        {"id": "1", "probe_type": "allo_cf", "group_id": "g1", "gold_option": "A", "pred_option": "A"},
        {"id": "2", "probe_type": "ego_flip", "group_id": "g2", "gold_option": "A", "pred_option": "A"},
        {"id": "3", "probe_type": "occ_triplet", "group_id": "g3", "gold_option": "A", "pred_option": "A"},
    ]
    with pytest.raises(ValueError, match="Malformed allo_cf bundle"):
        mod.compute_trace_metrics(singleton_recs)

    # 2. Non-counterfactual bundle (all 4 members have same gold 'A') MUST raise ValueError!
    non_cf_recs = [
        {"id": f"nc_{i}", "probe_type": "allo_cf", "group_id": "g1", "gold_option": "A", "pred_option": "A"}
        for i in range(4)
    ]
    with pytest.raises(ValueError, match="Non-counterfactual allo_cf bundle"):
        mod.compute_trace_metrics(non_cf_recs)

    # 3. Non-boolean is_unanswerable (e.g. string "false") MUST raise ValueError!
    with pytest.raises(ValueError, match="JSON boolean"):
        mod.compute_trace_metrics([{"id": "b1", "gold_option": "A", "pred_option": "A", "is_unanswerable": "false"}])

    # 4. Paired Delta_SMB_pp must compare strictly on the same paired image rows!
    mixed_smb = [
        {"id": "txt", "gold_option": "A", "pred_option": "A", "blind_correct": None},
        {"id": "img", "gold_option": "A", "pred_option": "B", "blind_correct": False},
    ]
    m_smb = mod.compute_trace_metrics(mixed_smb)
    assert m_smb["Delta_SMB_pp"] == 0.0
    assert m_smb["n_blind_paired"] == 1
    assert m_smb["FAR_pct"] is None and m_smb["n_far_eligible"] == 0

    # 5. Full valid counterfactual bundle using integer group_id=0 + normalized "(C)" + TRACE Inspect episode
    template_items = [
        {
            "id": "a0",
            "probe_type": "allo_cf",
            "group_id": 0,
            "gold_option": "A",
            "abstention_option": "(C)",
            "is_unanswerable": False,
        },
        {
            "id": "a1",
            "probe_type": "allo_cf",
            "group_id": 0,
            "gold_option": "A",
            "abstention_option": "(C)",
            "is_unanswerable": False,
        },
        {
            "id": "a2",
            "probe_type": "allo_cf",
            "group_id": 0,
            "gold_option": "B",
            "abstention_option": "(C)",
            "is_unanswerable": False,
        },
        {
            "id": "a3",
            "probe_type": "allo_cf",
            "group_id": 0,
            "gold_option": "B",
            "abstention_option": "(C)",
            "is_unanswerable": False,
        },
        {
            "id": "e0",
            "probe_type": "ego_flip",
            "group_id": 0,
            "gold_option": "A",
            "abstention_option": "C",
            "is_unanswerable": False,
        },
        {
            "id": "e1",
            "probe_type": "ego_flip",
            "group_id": 0,
            "gold_option": "B",
            "abstention_option": "C",
            "is_unanswerable": False,
        },
        {
            "id": "o0",
            "probe_type": "occ_triplet",
            "group_id": 0,
            "gold_option": "C",
            "abstention_option": "C",
            "is_unanswerable": True,
            "valid_actions": ["MOVE_LEFT", "VIEW_BEHIND"],
        },
        {
            "id": "o1",
            "probe_type": "occ_triplet",
            "group_id": 0,
            "gold_option": "A",
            "abstention_option": "C",
            "is_unanswerable": False,
        },
        {
            "id": "o2",
            "probe_type": "occ_triplet",
            "group_id": 0,
            "gold_option": "B",
            "abstention_option": "C",
            "is_unanswerable": False,
        },
        {
            "id": "f0",
            "probe_type": "frame_switch",
            "group_id": 0,
            "gold_option": "A",
            "abstention_option": "C",
            "is_unanswerable": False,
        },
        {
            "id": "f1",
            "probe_type": "frame_switch",
            "group_id": 0,
            "gold_option": "B",
            "abstention_option": "C",
            "is_unanswerable": False,
        },
        {
            "id": "ep0",
            "probe_type": "inspect_episode",
            "group_id": 0,
            "gold_option": "C",
            "abstention_option": "C",
            "is_unanswerable": True,
            "valid_actions": ["MOVE_RIGHT", "RAISE_CAMERA"],
        },
        {
            "id": "ep1",
            "probe_type": "inspect_episode",
            "group_id": 0,
            "gold_option": "A",
            "abstention_option": "C",
            "is_unanswerable": False,
            "valid_actions": ["STOP"],
        },
    ]

    for const_opt in ("A", "B", "C", "D"):
        recs = [
            {
                **item,
                "pred_option": const_opt,
                "pred_action": "STOP",
                "blind_correct": const_opt == item["gold_option"],
            }
            for item in template_items
        ]
        m = mod.compute_trace_metrics(recs)
        assert m["n_allo_groups"] == 1  # group_id=0 was NOT dropped!
        assert m["S_TRACE"] == 0.0
        assert m["FSD_pct"] == 0.0
        assert m["Delta_SMB_pp"] == 0.0
        if const_opt == "C":
            assert m["FAR_pct"] == 100.0
            assert m["unsupported_assertion_rate_pct"] == 0.0
        else:
            assert m["unsupported_assertion_rate_pct"] == 100.0

    perf_recs = [
        {
            **item,
            "pred_option": item["gold_option"],
            "pred_action": item["valid_actions"][-1] if item.get("valid_actions") else None,
            "blind_correct": idx % 4 == 0,
        }
        for idx, item in enumerate(template_items)
    ]
    m_perf = mod.compute_trace_metrics(perf_recs)
    assert m_perf["S_TRACE"] == 100.0
    assert m_perf["FSD_pct"] == 100.0
    assert m_perf["FAR_pct"] == 0.0
    assert m_perf["unsupported_assertion_rate_pct"] == 0.0
    assert m_perf["guidance_success_pct"] == 100.0
    assert m_perf["episode_success_pct"] == 100.0
    assert m_perf["Delta_SMB_pp"] > 60.0


def test_verify_pilot_artifacts_strict_adapter_and_shard_invariant_vision_hash(tmp_path: Path):
    mod = _load_module("verify_pilot_artifacts_test", TRACE_ROOT / "scripts" / "verify_pilot_artifacts.py")

    # Mock base checkpoint with 2 language attention modules + 2 vision tensors
    base_dir = tmp_path / "base_model"
    base_dir.mkdir()
    v_tensor = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
    v_scalar = torch.tensor(1.5, dtype=torch.bfloat16)
    lm_q = torch.ones((32, 32), dtype=torch.bfloat16)
    lm_k = torch.ones((32, 32), dtype=torch.bfloat16)
    save_file(
        {
            "model.vision_tower.patch_embed.weight": v_tensor,
            "model.embed_vision.scale": v_scalar,
            "model.language_model.layers.0.self_attn.q_proj.weight": lm_q,
            "model.language_model.layers.0.self_attn.k_proj.weight": lm_k,
        },
        str(base_dir / "model.safetensors"),
    )

    good_ad = tmp_path / "good_adapter"
    good_ad.mkdir()
    save_file(
        {
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight": torch.randn(
                (16, 32), dtype=torch.bfloat16
            ),
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight": torch.ones(
                (32, 16), dtype=torch.bfloat16
            )
            * 0.01,
            "base_model.model.model.language_model.layers.0.self_attn.k_proj.lora_A.weight": torch.randn(
                (16, 32), dtype=torch.bfloat16
            ),
            "base_model.model.model.language_model.layers.0.self_attn.k_proj.lora_B.weight": torch.ones(
                (32, 16), dtype=torch.bfloat16
            )
            * 0.01,
        },
        str(good_ad / "adapter_model.safetensors"),
    )
    # Test full resolved module path targets (as Halo's resolve_lora_target_modules writes on MoE!)
    (good_ad / "adapter_config.json").write_text(
        json.dumps(
            {
                "r": 16,
                "lora_alpha": 32,
                "target_modules": [
                    "model.language_model.layers.0.self_attn.q_proj",
                    "model.language_model.layers.0.self_attn.k_proj",
                ],
            }
        ),
        encoding="utf-8",
    )
    (good_ad / "trainer_state.json").write_text(json.dumps({"global_step": 20}), encoding="utf-8")
    (good_ad / "processor_config.json").write_text(
        json.dumps({"image_seq_length": 560, "image_processor": {"max_soft_tokens": 560}}), encoding="utf-8"
    )

    res = mod.check_adapter(
        good_ad, expected_soft_tokens=560, expected_step=20, base_dir=base_dir, require_trained=True
    )
    assert res["forbidden_hits"] == 0
    assert res["num_adapted_modules"] == 2
    assert res["global_step"] == 20
    assert res["lora_b_l2_norm"] > 0

    # Missing processor_config.json MUST fail
    (good_ad / "processor_config.json").unlink()
    with pytest.raises(AssertionError, match="Required processor_config.json missing"):
        mod.check_adapter(good_ad, expected_soft_tokens=560)

    # Shard-layout-independent vision hash: 1 shard vs 2 repartitioned shards MUST match identically!
    repart_dir = tmp_path / "repartitioned_merged"
    repart_dir.mkdir()
    save_file({"model.embed_vision.scale": v_scalar.clone()}, str(repart_dir / "model-00001-of-00002.safetensors"))
    save_file(
        {
            "model.vision_tower.patch_embed.weight": v_tensor.clone(),
            "model.language_model.layers.0.self_attn.q_proj.weight": lm_q * 2,
        },
        str(repart_dir / "model-00002-of-00002.safetensors"),
    )
    (repart_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_vision.scale": "model-00001-of-00002.safetensors",
                    "model.vision_tower.patch_embed.weight": "model-00002-of-00002.safetensors",
                    "model.language_model.layers.0.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
                }
            }
        ),
        encoding="utf-8",
    )
    h_base = mod.hash_frozen_vision_shards(base_dir)
    h_repart = mod.hash_frozen_vision_shards(repart_dir)
    assert h_base["manifest_sha256"] == h_repart["manifest_sha256"]

    # Metadata-only shape change (4x4 -> 2x8 with identical raw bytes!) MUST change hash!
    save_file(
        {"model.vision_tower.patch_embed.weight": v_tensor.clone().reshape(2, 8)},
        str(repart_dir / "model-00002-of-00002.safetensors"),
    )
    assert mod.hash_frozen_vision_shards(repart_dir)["manifest_sha256"] != h_base["manifest_sha256"]


def test_build_pilot_dataset_and_gemma4_tokenizer_parity():
    pytest.importorskip("datasets")
    mod = _load_module("build_pilot_dataset_test", TRACE_ROOT / "scripts" / "build_pilot_dataset.py")

    cached_tok = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "gemma4_tokenizer.json"
    tk = None
    if cached_tok.exists():
        parity = mod.verify_tokenizer_parity(cached_tok)
        assert parity == {"mode_a_tokens": 13, "mode_b_bare_tokens": 3, "mode_b_ans_tokens": 5}
        tk = Tokenizer.from_file(str(cached_tok))

    p0 = mod.build_p0_sft_1img(n_train=12, n_test=4)
    p1 = mod.build_p1_sft_mixed(n_train=15, n_test=5)
    p2 = mod.build_p2_smpo_vlm(n_train=10, n_test=5)

    for name, dd in (("p0", p0), ("p1", p1), ("p2", p2)):
        assert not (set(dd["train"]["scene_id"]) & set(dd["test"]["scene_id"])), f"{name} scene leakage"

    for name, dd in (("p0", p0), ("p1", p1)):
        for split in ("train", "test"):
            for row in dd[split]:
                n_imgs = len(row["images"])
                n_placeholders = sum(
                    1 for m in row["messages"] for part in m["content"] if part.get("type") == "image"
                )
                assert n_imgs == n_placeholders, f"{name}/{split} mismatch: {n_imgs} != {n_placeholders}"

    assert {len(r["images"]) for r in p1["train"]} == {0, 1, 2}
    assert sum(1 for r in p2["train"] if len(r["images"]) == 2) == 4
    for split in ("train", "test"):
        for row in p2[split]:
            n_imgs = len(row["images"])
            n_placeholders = sum(1 for part in row["prompt"][0]["content"] if part.get("type") == "image")
            assert n_imgs == n_placeholders
            prompt_txt = [p["text"] for p in row["prompt"][0]["content"] if p.get("type") == "text"][0]
            chosen_txt = row["chosen"][0]["content"][0]["text"]
            rejected_txt = row["rejected"][0]["content"][0]["text"]
            assert chosen_txt != rejected_txt
            for opt in ("(A)", "(B)", "(C)", "(D)"):
                assert opt in prompt_txt
            if tk is not None:
                c_len = len(tk.encode(chosen_txt, add_special_tokens=False).ids)
                r_len = len(tk.encode(rejected_txt, add_special_tokens=False).ids)
                assert c_len == r_len


def _ast_dataclass_fields(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    names.add(stmt.target.id)
    return names


def test_pilot_yaml_configs_against_halo_130_invariants():
    halo_fields: set[str] = set()
    for rel in (
        "halo/configs/sft.py",
        "halo/configs/preference.py",
        "halo/configs/script_arguments.py",
        "halo/configs/parallelism_arguments.py",
    ):
        halo_fields |= _ast_dataclass_fields(REPO_ROOT / rel)

    known_trl_hf_keys = {
        "model_name_or_path",
        "attn_implementation",
        "packing",
        "max_length",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "max_steps",
        "learning_rate",
        "lr_scheduler_type",
        "warmup_steps",
        "gradient_checkpointing",
        "bf16",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
        "output_dir",
        "overwrite_output_dir",
        "eval_strategy",
        "save_strategy",
        "save_steps",
        "save_only_model",
        "logging_steps",
        "logging_first_step",
        "report_to",
        "remove_unused_columns",
        "dataloader_num_workers",
        "seed",
    }
    allowed_all = halo_fields | known_trl_hf_keys
    forbidden_global = {"max_soft_tokens", "min_pixels", "max_pixels", "tools_field", "resume_from_checkpoint"}

    p0 = yaml.safe_load((TRACE_ROOT / "configs" / "pilot_p0_sft_1img.yaml").read_text(encoding="utf-8"))
    p1 = yaml.safe_load((TRACE_ROOT / "configs" / "pilot_p1_sft_mixed.yaml").read_text(encoding="utf-8"))
    p2 = yaml.safe_load((TRACE_ROOT / "configs" / "pilot_p2_smpo_vlm.yaml").read_text(encoding="utf-8"))

    for name, cfg in (("p0", p0), ("p1", p1), ("p2", p2)):
        assert not (set(cfg) - allowed_all), f"{name} undeclared keys: {set(cfg) - allowed_all}"
        assert not (set(cfg) & forbidden_global), f"{name} forbidden keys: {set(cfg) & forbidden_global}"
        assert cfg.get("freeze_vision_tower", False) is False
        assert cfg["expert_parallel_size"] == 1
        assert cfg["fp32_experts"] is False
        assert cfg["attn_implementation"] == "sdpa"
        assert cfg["moe_balancing"] == "none"
        assert cfg["use_peft"] is True
        assert cfg["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
        assert cfg["pad_token"] == "<pad>"

    for cfg in (p0, p1):
        assert cfg["assistant_message_template"] == "<|turn>model\n"
        assert cfg["train_on_completions_only"] is True
        assert cfg["packing"] is False
        assert cfg["images_field"] == "images"
        assert "test_size" not in cfg

    assert p1["per_device_train_batch_size"] >= 2
    assert "images_field" not in p2
    assert "num_eval_examples" not in p2
    assert p2["generate_eval_examples"] is False
    assert p2["chosen_sft_ratio"] == 1.0
    assert p2["padding_free"] is False
    assert p2["max_prompt_length"] + p2["max_completion_length"] <= p2["max_length"]
    assert p2["initial_margin"] < p2["target_margin"]
    assert p2["remove_unused_columns"] is False


def test_run_pilots_hf_flavor_map_and_remote_shell():
    mod = _load_module("run_pilots_hf_test", TRACE_ROOT / "scripts" / "run_pilots_hf.py")
    assert mod.FLAVOR_TO_IMAGE["h200"].endswith(":hopper-1.3.0")
    assert mod.FLAVOR_TO_IMAGE["rtx-pro-6000"].endswith(":blackwell-1.3.0")
    sh = mod.build_remote_shell("/outputs", run_id="h200_test", flavor="h200")
    assert "preflight_halo_container.py" in sh
    assert "--expected-step 20" in sh
    assert "--require-trained" in sh
    assert "10_p3_vram_summary.json" in sh
    assert "DAY1_HF_PILOTS_COMPLETED flavor=h200 run_id=h200_test" in sh
