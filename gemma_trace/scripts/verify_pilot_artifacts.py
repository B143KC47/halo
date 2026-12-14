#!/usr/bin/env python3
"""Verify Day-1 Pilot P0/P1/P2/P4 invariants inside the Halo 1.3.0 container.

Checks:
  1. adapter-check:  PEFT adapter matches exact language-attention modules (respecting Gemma 4 attention_k_eq_v),
                     contains ZERO vision/projector/audio weights, has valid rank-16 adapter_config.json,
                     finite weights, optional nonzero post-training delta, and required 560-token processor_config.json.
  2. vision-hash:    Shard-layout-independent manifest of (shape, dtype, sha256) for every vision/projector tensor
                     matches bit-for-bit before and after streaming merge.
  3. reload-parity:  Loads PEFT and merged processors independently (asserting identical 560-token encoded inputs),
                     verifies finite logits on both sides, asserts exact generated token-ID parity (including stop tokens),
                     and probes both standard (add_generation_prompt=True) and train-aligned (<|turn>model\\n) prefixes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from safetensors import safe_open
from transformers import AutoModelForImageTextToText, AutoProcessor

try:
    from peft import PeftModel
    from peft.utils import get_peft_model_state_dict
except ImportError:
    PeftModel = None
    get_peft_model_state_dict = None

FORBIDDEN_ADAPTER_SUBSTRINGS = (
    "vision_tower",
    "vision_model",
    "embed_vision",
    "multi_modal_projector",
    "model.visual.",
    ".visual.",
    "patch_conv",
    "patch_merger",
    "audio_tower",
    "embed_audio",
    "mtp.",
)
EXPECTED_LORA_SUFFIXES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)
VISION_TENSOR_TOKENS = (
    "vision_tower",
    "embed_vision",
    "multi_modal_projector",
    "model.visual.",
    "visual.blocks",
    "visual.merger",
    "visual.patch_embed",
    "visual.pos_embed",
)


def _resolve_adapter_dir(adapter_dir: Path, expected_step: int | None = None) -> Path:
    sf_path = adapter_dir / "adapter_model.safetensors"
    if sf_path.exists():
        return adapter_dir
    if expected_step is not None:
        target = adapter_dir / f"checkpoint-{expected_step}"
        if not (target / "adapter_model.safetensors").exists():
            raise FileNotFoundError(f"Expected checkpoint-{expected_step} adapter in {adapter_dir}")
        return target
    ckpts = sorted(adapter_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    if not ckpts:
        raise FileNotFoundError(f"No adapter_model.safetensors in {adapter_dir}")
    return ckpts[-1]


def _canonical_lm_module(path: str) -> str:
    """Normalize wrapper prefixes ('base_model.model.', leading 'model.') for exact module-set comparison."""
    p = path.removeprefix("base_model.model.")
    while p.startswith("model."):
        p = p.removeprefix("model.")
    return p


def _expected_lm_attention_modules(base_dir: Path) -> set[str]:
    """Derive exact language-model attention module paths from base safetensors index (handles Gemma 4 k_eq_v)."""
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.exists():
        all_keys = list(json.loads(index_path.read_text(encoding="utf-8"))["weight_map"].keys())
    else:
        single = base_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors or index in {base_dir}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            all_keys = list(f.keys())

    modules: set[str] = set()
    for k in all_keys:
        if not k.endswith(".weight"):
            continue
        if any(bad in k for bad in FORBIDDEN_ADAPTER_SUBSTRINGS):
            continue
        if "language_model" not in k:
            continue
        mod_path = k[: -len(".weight")]
        if mod_path.rsplit(".", 1)[-1] in EXPECTED_LORA_SUFFIXES:
            modules.add(_canonical_lm_module(mod_path))
    return modules


def check_adapter(
    adapter_dir: Path,
    expected_soft_tokens: int = 560,
    *,
    expected_rank: int = 16,
    expected_step: int | None = None,
    base_dir: Path | None = None,
    require_trained: bool = False,
) -> dict[str, object]:
    adapter_dir = _resolve_adapter_dir(adapter_dir, expected_step=expected_step)
    sf_path = adapter_dir / "adapter_model.safetensors"
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing required adapter_config.json in {adapter_dir}")
    ad_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if ad_cfg.get("r") != expected_rank:
        raise AssertionError(f"Expected adapter rank r={expected_rank}, got {ad_cfg.get('r')}")
    raw_targets = ad_cfg.get("target_modules")
    is_regex_target = isinstance(raw_targets, str) and any(ch in raw_targets for ch in ".*+?[]()|\\^$")
    target_list = [raw_targets] if isinstance(raw_targets, str) else list(raw_targets or [])
    if not target_list:
        raise AssertionError("adapter_config.json has empty target_modules")
    if is_regex_target:
        if any(bad in str(raw_targets) for bad in FORBIDDEN_ADAPTER_SUBSTRINGS):
            raise AssertionError(f"Forbidden vision/projector/audio pattern in regex target_modules: {raw_targets!r}")
    else:
        bad_targets = [
            t
            for t in target_list
            if t.rsplit(".", 1)[-1] not in EXPECTED_LORA_SUFFIXES
            or any(bad in t for bad in FORBIDDEN_ADAPTER_SUBSTRINGS)
        ]
        if bad_targets:
            raise AssertionError(f"Unexpected target_modules in adapter_config.json: {bad_targets[:10]}")

    trainer_step = None
    if expected_step is not None:
        ts_path = adapter_dir / "trainer_state.json"
        if not ts_path.exists():
            raise FileNotFoundError(
                f"Missing trainer_state.json in {adapter_dir} to verify global_step={expected_step}"
            )
        trainer_step = json.loads(ts_path.read_text(encoding="utf-8")).get("global_step")
        if trainer_step != expected_step:
            raise AssertionError(f"Expected trainer_state.json global_step={expected_step}, got {trainer_step}")

    keys: list[str] = []
    forbidden_hits: list[str] = []
    lora_a_modules: set[str] = set()
    lora_b_modules: set[str] = set()
    lora_b_l2_sq = 0.0
    nonfinite_keys: list[str] = []
    bad_rank_keys: list[str] = []

    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        for k in list(f.keys()):
            keys.append(k)
            if any(bad in k for bad in FORBIDDEN_ADAPTER_SUBSTRINGS):
                forbidden_hits.append(k)
            t = f.get_tensor(k)
            if not torch.isfinite(t).all():
                nonfinite_keys.append(k)
            if ".lora_A." in k:
                if t.ndim != 2 or t.shape[0] != expected_rank:
                    bad_rank_keys.append(f"{k}:{tuple(t.shape)}")
                mod = _canonical_lm_module(k.partition(".lora_A.")[0])
                lora_a_modules.add(mod)
            elif ".lora_B." in k:
                if t.ndim != 2 or t.shape[1] != expected_rank:
                    bad_rank_keys.append(f"{k}:{tuple(t.shape)}")
                lora_b_l2_sq += float(t.float().pow(2).sum().item())
                mod = _canonical_lm_module(k.partition(".lora_B.")[0])
                lora_b_modules.add(mod)

    if not keys:
        raise AssertionError(f"Adapter {sf_path} has zero tensors!")
    if forbidden_hits:
        raise AssertionError(f"Adapter touched forbidden vision/projector/audio modules: {forbidden_hits[:10]}")
    if nonfinite_keys:
        raise AssertionError(f"Adapter has non-finite tensors: {nonfinite_keys[:10]}")
    if bad_rank_keys:
        raise AssertionError(f"Adapter rank-{expected_rank} shape mismatch: {bad_rank_keys[:10]}")

    missing_lora_a = sorted(lora_b_modules - lora_a_modules)
    missing_lora_b = sorted(lora_a_modules - lora_b_modules)
    if missing_lora_a or missing_lora_b:
        raise AssertionError(
            f"Incomplete LoRA A/B pairs in {sf_path}: "
            f"missing_lora_A={missing_lora_a[:5]} ({len(missing_lora_a)}), "
            f"missing_lora_B={missing_lora_b[:5]} ({len(missing_lora_b)})"
        )
    adapted_modules = lora_a_modules & lora_b_modules
    if not adapted_modules:
        raise AssertionError(f"Adapter {sf_path} has zero complete (lora_A, lora_B) module pairs!")

    present_suffixes = {m.rsplit(".", 1)[-1] for m in adapted_modules}
    bad_adapted = [
        m for m in sorted(adapted_modules) if m.rsplit(".", 1)[-1] not in EXPECTED_LORA_SUFFIXES or "language_model" not in m
    ]
    if bad_adapted:
        raise AssertionError(f"Adapter {sf_path} adapted non-LM or unexpected modules: {bad_adapted[:10]}")
    if not is_regex_target:
        expected_suffixes = {t.rsplit(".", 1)[-1] for t in target_list}
        missing_suffixes = sorted(expected_suffixes - present_suffixes)
        if missing_suffixes:
            raise AssertionError(
                f"Adapter {sf_path} missing complete (lora_A, lora_B) tensors for configured projections: {missing_suffixes}"
            )

    if require_trained and lora_b_l2_sq <= 0.0:
        raise AssertionError(f"Adapter {sf_path} has zero lora_B norm (untrained or zeroed update)!")

    if base_dir is not None and not is_regex_target:
        expected_mods = _expected_lm_attention_modules(base_dir)
        # Filter expected_mods to the suffixes configured in target_list (supports q/k/v/o or q/k/v/o+mlp).
        cfg_suffixes = {t.rsplit(".", 1)[-1] for t in target_list}
        expected_mods = {m for m in expected_mods if m.rsplit(".", 1)[-1] in cfg_suffixes}
        if not expected_mods:
            raise AssertionError(f"Derived zero language attention modules from {base_dir}")
        missing = sorted(expected_mods - adapted_modules)
        extra = sorted(adapted_modules - expected_mods)
        if missing or extra:
            raise AssertionError(
                f"Adapted module set mismatch vs base {base_dir}: missing={missing[:5]} ({len(missing)}), "
                f"extra={extra[:5]} ({len(extra)})"
            )

    proc_tokens = None
    proc_cfg = adapter_dir / "processor_config.json"
    if expected_soft_tokens > 0:
        if not proc_cfg.exists():
            raise AssertionError(f"Required processor_config.json missing from adapter dir {adapter_dir}")
        cfg = json.loads(proc_cfg.read_text(encoding="utf-8"))
        proc_tokens = cfg.get("image_processor", {}).get("max_soft_tokens")
        top_seq_len = cfg.get("image_seq_length")
        if proc_tokens != expected_soft_tokens or top_seq_len != expected_soft_tokens:
            raise AssertionError(
                f"Saved processor_config.json mismatch: max_soft_tokens={proc_tokens}, image_seq_length={top_seq_len}, "
                f"expected {expected_soft_tokens}"
            )

    return {
        "adapter_dir": str(adapter_dir),
        "global_step": trainer_step,
        "num_adapter_tensors": len(keys),
        "num_adapted_modules": len(adapted_modules),
        "num_lora_a_modules": len(lora_a_modules),
        "num_lora_b_modules": len(lora_b_modules),
        "forbidden_hits": 0,
        "lora_b_l2_norm": round(lora_b_l2_sq**0.5, 6),
        "saved_processor_config_present": proc_cfg.exists() or (adapter_dir / "preprocessor_config.json").exists(),
        "saved_max_soft_tokens": proc_tokens,
    }


def hash_frozen_vision_shards(model_dir: Path) -> dict[str, object]:
    """Compute a shard-layout-independent manifest of (shape, dtype, sha256) for every vision/projector tensor."""
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_to_keys: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            if any(tok in k for tok in VISION_TENSOR_TOKENS):
                shard_to_keys.setdefault(shard, []).append(k)
    else:
        single = model_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors or index in {model_dir}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            shard_to_keys = {
                "model.safetensors": [k for k in list(f.keys()) if any(tok in k for tok in VISION_TENSOR_TOKENS)]
            }

    tensor_entries: dict[str, dict[str, object]] = {}
    for shard in sorted(shard_to_keys):
        with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
            for k in sorted(shard_to_keys[shard]):
                t = f.get_tensor(k)
                raw_bytes = t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
                tensor_entries[k] = {
                    "shape": list(t.shape),
                    "dtype": str(t.dtype),
                    "sha256": hashlib.sha256(raw_bytes).hexdigest(),
                }
    if not tensor_entries:
        raise AssertionError(
            f"No vision_tower/embed_vision/multi_modal_projector/visual tensors found in {model_dir}"
        )

    # Deterministic aggregate hash strictly sorted by tensor key (completely invariant to shard layout!)
    canonical = json.dumps(tensor_entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "model_dir": str(model_dir),
        "vision_tensor_count": len(tensor_entries),
        "manifest_sha256": hashlib.sha256(canonical).hexdigest(),
        "tensors": tensor_entries,
    }


def _build_train_aligned_prompt(processor, messages: list[dict[str, object]]) -> str:
    """Derive exact training assistant-turn prefix (<|turn>model\\n) by probing a sentinel completion."""
    sentinel = "__TRACE_PROMPT_SENTINEL__"
    full = processor.apply_chat_template(
        [*messages, {"role": "assistant", "content": [{"type": "text", "text": sentinel}]}],
        tokenize=False,
        add_generation_prompt=False,
    )
    if sentinel not in full:
        raise ValueError("Sentinel missing from training chat template render")
    return full.split(sentinel, 1)[0]


def check_reload_parity(
    base_dir: Path,
    adapter_dir: Path,
    merged_dir: Path,
    *,
    max_logit_diff_tol: float = 0.25,
    require_identical_tokens: bool = True,
) -> dict[str, object]:
    if PeftModel is None or get_peft_model_state_dict is None:
        raise ImportError("peft is required for check_reload_parity")

    adapter_dir = _resolve_adapter_dir(adapter_dir)
    peft_processor = AutoProcessor.from_pretrained(str(adapter_dir), trust_remote_code=False)
    merged_processor = AutoProcessor.from_pretrained(str(merged_dir), trust_remote_code=False)

    img = Image.new("RGB", (1344, 960), (140, 110, 90))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {
                    "type": "text",
                    "text": (
                        "In this smoke-test image (subject frame), which object is on the left side? "
                        "Respond strictly as `Frame: <subject|camera|world> | Evidence: <clear|blocked>\\nAnswer: (<X>)`.\n"
                        "(A) Red square  (B) Blue circle  (C) Cannot be determined  (D) Neither"
                    ),
                },
            ],
        }
    ]

    prompts = {
        "standard_gen_prompt": (
            peft_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
            merged_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
        ),
        "train_aligned_prompt": (
            _build_train_aligned_prompt(peft_processor, messages),
            _build_train_aligned_prompt(merged_processor, messages),
        ),
    }

    encoded_by_mode: dict[str, dict[str, object]] = {}
    image_token_id = merged_processor.tokenizer.convert_tokens_to_ids(
        getattr(merged_processor.tokenizer, "image_token", "<|image|>")
    )
    for mode_name, (p_peft, p_merged) in prompts.items():
        if p_peft != p_merged:
            raise AssertionError(f"Processor template mismatch on {mode_name}: {p_peft!r} vs {p_merged!r}")
        enc_peft = peft_processor(text=[p_peft], images=[[img]], return_tensors="pt", add_special_tokens=False)
        enc_merged = merged_processor(text=[p_merged], images=[[img]], return_tensors="pt", add_special_tokens=False)
        if not torch.equal(enc_peft["input_ids"], enc_merged["input_ids"]):
            raise AssertionError(f"PEFT vs merged processor input_ids diverged on {mode_name}")
        if not torch.equal(enc_peft["pixel_values"], enc_merged["pixel_values"]):
            raise AssertionError(f"PEFT vs merged processor pixel_values diverged on {mode_name}")
        expanded = int((enc_merged["input_ids"][0] == image_token_id).sum().item())
        if expanded != 560:
            raise AssertionError(f"Processor expanded {expanded} <|image|> tokens on {mode_name}, expected 560")
        encoded_by_mode[mode_name] = {"prompt_tail": p_merged[-80:], "peft": enc_peft, "merged": enc_merged}

    def run_once(model_obj, encoded_inputs, tokenizer) -> tuple[torch.Tensor, list[int], str, str]:
        dev = model_obj.get_input_embeddings().weight.device
        batch = {
            k: (v.to(dev, dtype=torch.bfloat16) if k == "pixel_values" else v.to(dev)) if torch.is_tensor(v) else v
            for k, v in encoded_inputs.items()
        }
        with torch.inference_mode():
            logits = model_obj(**batch).logits[:, -1, :].float().cpu()
            gen = model_obj.generate(**batch, max_new_tokens=24, do_sample=False)
        gen_ids = gen[0, batch["input_ids"].shape[-1] :].cpu().tolist()
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True)
        reply_raw = tokenizer.decode(gen_ids, skip_special_tokens=False)
        return logits, gen_ids, reply, reply_raw

    saved_adapter: dict[str, torch.Tensor] = {}
    with safe_open(str(adapter_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
        for k in list(f.keys()):
            saved_adapter[k] = f.get_tensor(k)

    base_model = AutoModelForImageTextToText.from_pretrained(
        str(base_dir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0"
    )
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir)).eval()

    live_peft = get_peft_model_state_dict(peft_model)
    unmatched = sorted(set(saved_adapter) - set(live_peft))
    differ_loaded = sorted(
        k
        for k in saved_adapter
        if k in live_peft and not torch.equal(saved_adapter[k], live_peft[k].detach().cpu().to(saved_adapter[k].dtype))
    )
    if unmatched or differ_loaded:
        raise AssertionError(
            f"PeftModel.from_pretrained missed/altered adapter keys: unmatched={unmatched[:5]} ({len(unmatched)}), "
            f"differ={differ_loaded[:5]} ({len(differ_loaded)})"
        )

    unmerged_runs = {
        mode: run_once(peft_model, pack["peft"], peft_processor.tokenizer) for mode, pack in encoded_by_mode.items()
    }
    inmem_merged = peft_model.merge_and_unload().eval()
    adapted_weight_names = sorted(
        {k.removeprefix("base_model.model.").partition(".lora_")[0] + ".weight" for k in saved_adapter}
    )
    inmem_weights = {k: inmem_merged.get_parameter(k).detach().cpu().clone() for k in adapted_weight_names}
    inmem_runs = {
        mode: run_once(inmem_merged, pack["peft"], peft_processor.tokenizer) for mode, pack in encoded_by_mode.items()
    }
    del inmem_merged, peft_model, base_model
    torch.cuda.empty_cache()

    merged_model = AutoModelForImageTextToText.from_pretrained(
        str(merged_dir), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda:0"
    ).eval()
    max_weight_diff = 0.0
    nonzero_weight_diffs = 0
    for k in adapted_weight_names:
        dw = float(
            (inmem_weights[k].float() - merged_model.get_parameter(k).detach().cpu().float()).abs().max().item()
        )
        if dw > 0.0:
            nonzero_weight_diffs += 1
        max_weight_diff = max(max_weight_diff, dw)

    merged_runs = {
        mode: run_once(merged_model, pack["merged"], merged_processor.tokenizer)
        for mode, pack in encoded_by_mode.items()
    }
    del merged_model, inmem_weights
    torch.cuda.empty_cache()

    modes_report: dict[str, object] = {}
    failures: list[str] = []
    if max_weight_diff > 0.0:
        failures.append(
            f"Streaming merge weights diverged from PEFT merge_and_unload(): "
            f"max_weight_diff={max_weight_diff:.6f} ({nonzero_weight_diffs}/{len(adapted_weight_names)} tensors)"
        )

    for mode in encoded_by_mode:
        u_logits, u_ids, u_reply, u_raw = unmerged_runs[mode]
        p_logits, p_ids, p_reply, p_raw = inmem_runs[mode]
        m_logits, m_ids, m_reply, m_raw = merged_runs[mode]
        if not torch.isfinite(u_logits).all():
            failures.append(f"Non-finite unmerged PEFT logits on {mode}!")
        if not torch.isfinite(p_logits).all():
            failures.append(f"Non-finite in-memory merged PEFT logits on {mode}!")
        if not torch.isfinite(m_logits).all():
            failures.append(f"Non-finite streaming merged logits on {mode}!")

        # Exact reload parity: PEFT in-memory merge_and_unload() vs disk --streaming merged checkpoint.
        diff = (p_logits - m_logits).abs()
        max_diff = float(diff.max().item())
        mean_diff = float(diff.mean().item())

        # Diagnostic comparison: unmerged fp32-LoRA branch vs bf16-folded merged weights.
        u_diff = (u_logits - m_logits).abs()
        u_max_diff = float(u_diff.max().item())
        u_mean_diff = float(u_diff.mean().item())
        u_top1 = int(u_logits.argmax().item())
        m_top1 = int(m_logits.argmax().item())

        entry = {
            "prompt_tail": encoded_by_mode[mode]["prompt_tail"],
            "inmem_merged_token_ids": p_ids,
            "merged_token_ids": m_ids,
            "token_ids_identical": p_ids == m_ids,
            "inmem_merged_reply": p_reply,
            "merged_reply": m_reply,
            "inmem_merged_reply_raw": p_raw,
            "merged_reply_raw": m_raw,
            "max_next_token_logit_diff": round(max_diff, 5),
            "mean_next_token_logit_diff": round(mean_diff, 5),
            "unmerged_peft_top1_matches_merged": u_top1 == m_top1,
            "unmerged_peft_token_ids": u_ids,
            "unmerged_peft_reply": u_reply,
            "unmerged_peft_reply_raw": u_raw,
            "unmerged_vs_merged_max_logit_diff": round(u_max_diff, 5),
            "unmerged_vs_merged_mean_logit_diff": round(u_mean_diff, 5),
        }
        modes_report[mode] = entry
        if not (max_diff <= max_logit_diff_tol):
            failures.append(f"Reload parity failed on {mode}: max_diff={max_diff:.5f} > tol={max_logit_diff_tol}")
        if require_identical_tokens and p_ids != m_ids:
            failures.append(f"Reload parity failed on {mode}: token IDs differ: {p_ids} vs {m_ids}")
        if u_top1 != m_top1:
            failures.append(f"Unmerged PEFT vs merged next-token top-1 diverged on {mode}: {u_top1} vs {m_top1}")

    result: dict[str, object] = {
        "expanded_image_tokens": 560,
        "processors_identical": True,
        "adapter_tensors_verified": len(saved_adapter),
        "adapted_weight_count": len(adapted_weight_names),
        "inmem_vs_streaming_max_weight_diff": round(max_weight_diff, 8),
        "inmem_vs_streaming_nonzero_weight_diffs": nonzero_weight_diffs,
        "modes": modes_report,
    }
    if failures:
        sys.stderr.write(json.dumps(result, indent=2) + "\n")
        raise AssertionError("; ".join(failures))
    return result


def _emit_json(obj: dict[str, object], output_json: Path | None) -> None:
    rendered = json.dumps(obj, indent=2) + "\n"
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Gemma-TRACE Day-1 Pilot invariants.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ad = sub.add_parser("adapter-check")
    p_ad.add_argument("--adapter-dir", required=True, type=Path)
    p_ad.add_argument("--expected-soft-tokens", type=int, default=560)
    p_ad.add_argument("--expected-rank", type=int, default=16)
    p_ad.add_argument("--expected-step", type=int, default=None)
    p_ad.add_argument("--base-dir", type=Path, default=None)
    p_ad.add_argument("--require-trained", action="store_true")
    p_ad.add_argument("--output-json", type=Path, default=None)

    p_vh = sub.add_parser("vision-hash")
    p_vh.add_argument("--base-dir", required=True, type=Path)
    p_vh.add_argument("--merged-dir", required=True, type=Path)
    p_vh.add_argument("--output-json", type=Path, default=None)

    p_rp = sub.add_parser("reload-parity")
    p_rp.add_argument("--base-dir", required=True, type=Path)
    p_rp.add_argument("--adapter-dir", required=True, type=Path)
    p_rp.add_argument("--merged-dir", required=True, type=Path)
    p_rp.add_argument("--max-logit-diff-tol", type=float, default=0.25)
    p_rp.add_argument("--output-json", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "adapter-check":
        res = check_adapter(
            args.adapter_dir,
            args.expected_soft_tokens,
            expected_rank=args.expected_rank,
            expected_step=args.expected_step,
            base_dir=args.base_dir,
            require_trained=args.require_trained,
        )
    elif args.cmd == "vision-hash":
        base_h = hash_frozen_vision_shards(args.base_dir)
        merged_h = hash_frozen_vision_shards(args.merged_dir)
        if base_h["manifest_sha256"] != merged_h["manifest_sha256"]:
            raise AssertionError(
                f"Vision tower manifest drifted after merge! base={base_h['manifest_sha256']} "
                f"merged={merged_h['manifest_sha256']}"
            )
        res = {
            "vision_frozen_verified": True,
            "vision_tensor_count": base_h["vision_tensor_count"],
            "base_manifest_sha256": base_h["manifest_sha256"],
            "merged_manifest_sha256": merged_h["manifest_sha256"],
        }
    else:
        res = check_reload_parity(
            args.base_dir,
            args.adapter_dir,
            args.merged_dir,
            max_logit_diff_tol=args.max_logit_diff_tol,
        )
    _emit_json(res, args.output_json)


if __name__ == "__main__":
    main()
