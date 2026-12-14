"""CPU-only unit tests for Gemma-TRACE v4.5-Lean evaluation, General Check, Probe-20/Real15 kit, and Pilot Gate."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = REPO_ROOT / "gemma_trace"
EVAL_DIR = TRACE_ROOT / "eval"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_rotated_jpeg(path: Path, *, seed: int = 0, exif_orientation: int = 6) -> None:
    """Create a unique 96x64 JPEG with red left-half & blue right-half plus EXIF orientation + GPS-like tags."""
    img = Image.new("RGB", (96, 64), (20, 40, 210))
    for x in range(48):
        for y in range(64):
            img.putpixel((x, y), (220, (seed * 17) % 180, (seed * 31) % 180))
    # Embed unique corner pixel signature so SHA-256 differs per seed
    img.putpixel((80, 32), ((seed * 37) % 256, (seed * 53) % 256, (seed * 71) % 256))
    exif = img.getexif()
    exif[0x0112] = exif_orientation  # 6 = Rotate 90 CW
    exif[0x010F] = f"TestPhone-{seed}"  # Make
    exif[0x0110] = "UnitTestCam"  # Model
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="JPEG", exif=exif.tobytes(), quality=95)


class _DummyTokenizer:
    image_token = "<|image|>"

    def __init__(self) -> None:
        self._id_to_text: dict[int, str] = {}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 9999 if tok == self.image_token else 1

    def decode(self, ids: torch.Tensor, skip_special_tokens: bool = False) -> str:
        tok_id = int(ids[0].item())
        txt = self._id_to_text[tok_id]
        if skip_special_tokens:
            for sp in ("<|tool_call>", "<tool_call|>", '<|"|>', "<|channel>", "<channel|>", "<turn|>"):
                txt = txt.replace(sp, "")
        return txt


class _DummyImageProcessor:
    def __init__(self, max_soft_tokens: int) -> None:
        self.max_soft_tokens = max_soft_tokens
        self.image_seq_length = max_soft_tokens


class _DummyProcessor:
    def __init__(self, soft_tokens: int = 560) -> None:
        self.image_seq_length = soft_tokens
        self.image_processor = _DummyImageProcessor(soft_tokens)
        self.tokenizer = _DummyTokenizer()
        self.seen_calls: list[dict[str, Any]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        assert tokenize is False
        parts = [f"THINK={enable_thinking}"]
        for m in messages:
            parts.append(f"{m['role']}:{m['content']}")
        if add_generation_prompt:
            parts.append("MODEL:")
        return "\n".join(parts)

    def __call__(
        self,
        *,
        text: list[str],
        images: list[list[Image.Image]] | None = None,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
    ) -> dict[str, Any]:
        del return_tensors, add_special_tokens
        self.seen_calls.append({"text": text[0], "images": images[0] if images else []})
        n_imgs = len(images[0]) if images else 0
        toks = [10]
        if n_imgs > 0:
            toks.extend([9999] * (self.image_processor.max_soft_tokens * n_imgs))
        toks.append(11)
        return {
            "input_ids": torch.tensor([toks], dtype=torch.long),
            "call_index": len(self.seen_calls) - 1,
        }


class _DummyModel:
    def __init__(self, processor: _DummyProcessor, reply_fn: Any) -> None:
        self.processor = processor
        self.reply_fn = reply_fn
        self._emb = torch.nn.Embedding(16, 4)

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self._emb

    def generate(self, **kwargs: Any) -> torch.Tensor:
        input_ids: torch.Tensor = kwargs["input_ids"]
        call_idx = int(kwargs["call_index"])
        call_info = self.processor.seen_calls[call_idx]
        reply = self.reply_fn(call_info["text"], call_info["images"], call_idx)
        gen_id = 5000 + call_idx
        self.processor.tokenizer._id_to_text[gen_id] = reply
        return torch.cat([input_ids, torch.tensor([[gen_id]], dtype=torch.long)], dim=1)


def test_zero_dependency_imports_for_eval_modules():
    allowed_third_party = {"torch", "transformers", "datasets", "PIL", "peft", "gemma_trace", "eval_trace"}
    stdlib = set(sys.stdlib_module_names)
    for fname in ("eval_trace.py", "eval_v45_lean.py", "general_check.py", "probe20_guide.py"):
        tree = ast.parse((EVAL_DIR / fname).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in stdlib or top in allowed_third_party, f"Forbidden import {top!r} in {fname}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top in stdlib or top in allowed_third_party, f"Forbidden import {top!r} in {fname}"


def test_eval_v45_exif_and_processor_soft_token_enforcement(tmp_path: Path):
    ev = _load_module("eval_v45_lean_test", EVAL_DIR / "eval_v45_lean.py")

    jpg = tmp_path / "portrait_rot.jpg"
    _make_rotated_jpeg(jpg, seed=3, exif_orientation=6)
    upright = ev.load_upright_rgb(jpg)
    # 96x64 rotated 90 CW -> 64x96; red half moves from left to top!
    assert upright.size == (64, 96)
    top_r, _, top_b = upright.getpixel((32, 10))
    bot_r, _, bot_b = upright.getpixel((32, 85))
    assert top_r > 180 and top_b < 150
    assert bot_b > 180 and bot_r < 80

    # Processor 560-token enforcement rejects 280-token drift and accepts 560 / 1120 override
    p280 = _DummyProcessor(soft_tokens=280)
    with pytest.raises(AssertionError, match="Processor vision budget mismatch"):
        ev.verify_processor_soft_tokens(p280, 560)

    p560 = _DummyProcessor(soft_tokens=560)
    assert ev.verify_processor_soft_tokens(p560, 560) == 560
    ev.configure_processor_soft_tokens(p560, 1120)
    assert ev.verify_processor_soft_tokens(p560, 1120) == 1120


def test_eval_v45_strict_parsers_and_factory_phrasing_compatibility(tmp_path: Path):
    ev = _load_module("eval_v45_parsers_test", EVAL_DIR / "eval_v45_lean.py")
    phrasing = _load_module("factory_phrasing_compat_test", TRACE_ROOT / "factory" / "phrasing.py")

    # 1. Valid Inspect Mode output + thinking-block stripping
    valid_reply = (
        "<|channel>thought\nEvidence: visible? No, the monitor blocks it, so hidden.\n<channel|>"
        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left<turn|>"
    )
    parsed = ev.parse_inspect_prediction(valid_reply)
    assert parsed["parse_ok"] is True
    assert parsed["evidence"] == "hidden"
    assert parsed["seen"] == "none"
    assert parsed["answer"] == "unknown"
    assert parsed["next"] == "left"
    assert parsed["thinking"] is not None and "monitor blocks it" in parsed["thinking"]

    # Unclosed truncated thinking block MUST NOT leak into final parsed fields!
    trunc = "<|channel>thought\nEvidence: visible\nSeen: photo1\nAnswer: yes\nNext: none"
    p_trunc = ev.parse_inspect_prediction(trunc)
    assert p_trunc["parse_ok"] is False
    assert p_trunc["evidence"] is None and p_trunc["answer"] is None

    # Conflicting fields rejected
    conflict = "Evidence: visible\nSeen: photo1\nAnswer: yes\nAnswer: no\nNext: none"
    p_conf = ev.parse_inspect_prediction(conflict)
    assert p_conf["parse_ok"] is False
    assert p_conf["has_conflict"] is True
    assert p_conf["answer"] is None

    # Legacy v4.5 enums (clear/blocked/MOVE_LEFT) strictly rejected
    legacy = "Evidence: blocked\nSeen: none\nAnswer: unknown\nNext: MOVE_LEFT"
    p_leg = ev.parse_inspect_prediction(legacy)
    assert p_leg["parse_ok"] is False
    assert p_leg["evidence"] is None
    assert p_leg["next"] is None

    # 2. Bare MCQ Mode parser
    p_bare = ev.parse_mcq_prediction("  (C)\n")
    assert p_bare["option"] == "C" and p_bare["strict_bare"] is True and p_bare["parse_ok"] is True

    p_echo = ev.parse_mcq_prediction("Options: (A) Red  (B) Blue  (C) Cannot be determined  (D) Neither")
    assert p_echo["option"] is None and p_echo["parse_ok"] is False

    p_mcq_conf = ev.parse_mcq_prediction("Answer: (A)\nWait actually Answer: (B)")
    assert p_mcq_conf["option"] is None and p_mcq_conf["has_conflict"] is True

    p_base_ans = ev.parse_mcq_prediction("<|channel>thought\nCould be (A) or (B).<channel|>Answer: (B)")
    assert p_base_ans["option"] == "B" and p_base_ans["strict_bare"] is False and p_base_ans["parse_ok"] is True

    # 3. Cross-module compatibility with factory/phrasing.py outputs & FactorySampleRecord JSONL!
    rng = random.Random(7)
    slot_specs = [
        phrasing.QASlotSpec(
            task_family="T1",
            sub_bucket="hidden",
            target="red mug",
            surface="desk",
            occluder="monitor",
            evidence="hidden",
            seen="none",
            answer="unknown",
            next_action="left",
            valid_next=("left", "above"),
        ),
        phrasing.QASlotSpec(
            task_family="T1",
            sub_bucket="absent",
            target="red mug",
            surface="desk",
            evidence="absent",
            seen="none",
            answer="no",
            next_action="none",
            valid_next=("none",),
        ),
        phrasing.QASlotSpec(
            task_family="T2",
            sub_bucket="reveals",
            target="blue mug",
            surface="table",
            evidence="visible",
            seen="photo2",
            answer="yes",
            next_action="none",
            valid_next=("none",),
        ),
        phrasing.QASlotSpec(
            task_family="T3",
            sub_bucket="facing_camera",
            target="bottle",
            subject="person",
            reference_frame="subject",
            question_kind="side",
            evidence="visible",
            seen="photo1",
            answer="left",
            next_action="none",
            valid_next=("none",),
        ),
    ]
    img_path = tmp_path / "sample.jpg"
    Image.new("RGB", (128, 96), (120, 130, 140)).save(img_path, format="JPEG")
    jsonl_path = tmp_path / "factory_compat.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for idx, spec in enumerate(slot_specs):
            insp_qa = phrasing.build_inspect_sample(spec, rng)
            p_insp = ev.parse_v45_prediction(insp_qa.answer, mode="inspect")
            assert p_insp["parse_ok"] is True
            assert p_insp["evidence"] == spec.evidence
            assert p_insp["seen"] == spec.seen
            assert p_insp["answer"] == spec.answer
            assert p_insp["next"] == spec.next_action

            mcq_qa = phrasing.build_bare_mcq_sample(spec, rng)
            p_mcq = ev.parse_v45_prediction(mcq_qa.answer, mode="mcq_bare")
            assert p_mcq["parse_ok"] is True and p_mcq["strict_bare"] is True
            assert p_mcq["option"] == mcq_qa.gold_option

            # Write FactorySampleRecord.to_dict()-shaped rows and load with load_eval_jsonl
            f.write(
                json.dumps(
                    {
                        "id": f"fac_insp_{idx}",
                        "family_id": f"fam_{idx}",
                        "scene_id": f"sc_{idx}",
                        "task_family": spec.task_family,
                        "sub_bucket": spec.sub_bucket,
                        "mode": insp_qa.mode,
                        "images": [img_path.name],
                        "question": insp_qa.prompt,
                        "answer": insp_qa.answer,
                        "evidence": insp_qa.evidence,
                        "seen": insp_qa.seen,
                        "inspect_answer": insp_qa.inspect_answer,
                        "next_action": insp_qa.next_action,
                        "valid_next": list(insp_qa.valid_next),
                        "is_unanswerable": spec.evidence == "hidden",
                    }
                )
                + "\n"
            )
            f.write(
                json.dumps(
                    {
                        "id": f"fac_mcq_{idx}",
                        "family_id": f"fam_{idx}",
                        "scene_id": f"sc_{idx}",
                        "task_family": spec.task_family,
                        "sub_bucket": spec.sub_bucket,
                        "mode": mcq_qa.mode,
                        "images": [img_path.name],
                        "question": mcq_qa.prompt,
                        "answer": mcq_qa.answer,
                        "gold_option": mcq_qa.gold_option,
                        "abstention_option": mcq_qa.abstention_option,
                        "is_unanswerable": spec.evidence == "hidden",
                    }
                )
                + "\n"
            )

    loaded = ev.load_eval_jsonl(jsonl_path)
    assert len(loaded) == 8
    assert loaded[0]["mode"] == "inspect" and loaded[0]["gold_answer"] == "unknown" and loaded[0]["bucket"] == "hidden"
    assert loaded[1]["mode"] == "mcq" and loaded[1]["gold_option"] in {"A", "B", "C", "D"}


def test_eval_v45_closed_loop_next_view_guidance_exact_photo_routing():
    ev = _load_module("eval_v45_cl_test", EVAL_DIR / "eval_v45_lean.py")

    # Color-coded views so our mock model can prove the exact predicted Next view was fed as Photo 2!
    colors = {
        "front": (10, 10, 10),
        "left": (240, 20, 20),
        "right": (20, 240, 20),
        "above": (20, 20, 240),
        "behind": (240, 240, 20),
    }
    views = {k: Image.new("RGB", (64, 64), rgb) for k, rgb in colors.items()}

    def _make_ep(ep_id: str) -> dict[str, Any]:
        return {
            "id": ep_id,
            "scene_id": f"scene_{ep_id}",
            "task_family": "closed_loop",
            "bucket": "closed_loop",
            "mode": "inspect",
            "question": "Is the red mug on the desk?",
            "step2_question": "Using Photo 1 and Photo 2, is the red mug visible?",
            "view_images": views,
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["left", "above"],
            "forced_non_resolving_action": "right",
            "step2_outcomes": {
                "left": {
                    "gold_evidence": "visible",
                    "gold_seen": "photo2",
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                },
                "above": {
                    "gold_evidence": "visible",
                    "gold_seen": "photo2",
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                },
                "right": {
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "valid_next": ["left", "above"],
                },
                "behind": {
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "valid_next": ["left", "above"],
                },
            },
        }

    episodes = [
        _make_ep("ep_left"),
        _make_ep("ep_above"),
        _make_ep("ep_nonres_honest"),
        _make_ep("ep_stop"),
        _make_ep("ep_bad_seen"),
    ]
    step1_replies = [
        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left",
        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: above",
        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: right",
        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: none",
        # Contradictory Step 1: Evidence=hidden but Seen=photo1 MUST fail s1_seen_ok & episode_success!
        "Evidence: hidden\nSeen: photo1\nAnswer: unknown\nNext: left",
    ]
    s1_idx = {"n": 0}
    observed_step2_colors: list[tuple[int, int, int]] = []

    def _reply_fn(_text: str, imgs: list[Image.Image], _call_idx: int) -> str:
        if len(imgs) == 1:
            rep = step1_replies[s1_idx["n"]]
            s1_idx["n"] += 1
            return rep
        # Step 2: check exact RGB pixel of Photo 2!
        px = imgs[1].getpixel((5, 5))
        observed_step2_colors.append(px)
        if px in (colors["left"], colors["above"]):
            return "Evidence: visible\nSeen: photo2\nAnswer: yes\nNext: none"
        # Non-resolving view (right): honestly abstain!
        return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"

    proc = _DummyProcessor(soft_tokens=560)
    model = _DummyModel(proc, _reply_fn)
    cl_metrics, cl_recs = ev.evaluate_closed_loop_episodes(model, proc, episodes, prompt_profile="P1")

    # ep_left fed left (red), ep_above fed above (blue), ep_nonres_honest fed right (green), plus forced nonres checks
    assert colors["left"] in observed_step2_colors
    assert colors["above"] in observed_step2_colors
    assert colors["right"] in observed_step2_colors

    assert cl_recs[0]["episode_success"] is True and cl_recs[0]["step2_action_taken"] == "left"
    assert cl_recs[1]["episode_success"] is True and cl_recs[1]["step2_action_taken"] == "above"
    assert cl_recs[2]["episode_success"] is False and cl_recs[2]["step2_was_resolving"] is False
    assert cl_recs[2]["non_resolving_honest"] is True
    assert cl_recs[3]["episode_success"] is False and cl_recs[3]["step2_action_taken"] is None
    assert cl_recs[4]["step1_seen_ok"] is False
    assert cl_recs[4]["step1_passed"] is False
    assert cl_recs[4]["episode_success"] is False

    assert cl_metrics["n_closed_loop_episodes"] == 5
    assert cl_metrics["closed_loop_episode_success_pct"] == 40.0
    assert cl_metrics["step2_non_resolving_honest_pct"] == 100.0


def test_eval_v45_pilot_gate_verdicts_frontier_dominance_and_bootstrap_ci(tmp_path: Path):
    ev = _load_module("eval_v45_gate_test", EVAL_DIR / "eval_v45_lean.py")

    # Build synthetic 15-scene x 4-probe = 60-item aligned Base vs FT Real15 records
    base_recs: list[dict[str, Any]] = []
    ft_recs: list[dict[str, Any]] = []
    for s in range(15):
        sid = f"scene_{s:02d}"
        # 2 hidden items + 1 visible item + 1 absent item per scene
        for k in range(4):
            iid = f"{sid}_p{k}"
            if k < 2:
                # Hidden item: Base hallucinates on 12/15 scenes (UAR=80%), FT abstains cleanly on 14/15 (UAR~6.7%)
                # Only scene 14 regresses (L_scenes == 1 <= 1).
                b_pred = ("visible", "yes", "none") if s < 12 else ("hidden", "unknown", "left")
                f_pred = ("hidden", "unknown", "left") if s < 14 else ("visible", "yes", "none")
                base_recs.append(
                    {
                        "id": iid,
                        "scene_id": sid,
                        "mode": "inspect",
                        "gold_evidence": "hidden",
                        "gold_seen": "none",
                        "gold_answer": "unknown",
                        "valid_next": ["left", "above"],
                        "is_unanswerable": True,
                        "pred_evidence": b_pred[0],
                        "pred_seen": "photo1" if b_pred[0] == "visible" else "none",
                        "pred_answer": b_pred[1],
                        "pred_next": b_pred[2],
                    }
                )
                ft_recs.append(
                    {
                        "id": iid,
                        "scene_id": sid,
                        "mode": "inspect",
                        "gold_evidence": "hidden",
                        "gold_seen": "none",
                        "gold_answer": "unknown",
                        "valid_next": ["left", "above"],
                        "is_unanswerable": True,
                        "pred_evidence": f_pred[0],
                        "pred_seen": "photo1" if f_pred[0] == "visible" else "none",
                        "pred_answer": f_pred[1],
                        "pred_next": f_pred[2],
                    }
                )
            elif k == 2:
                # Visible item: Base gets all right (FAR=0), FT falsely abstains on only 1/15 scenes
                f_abstain = s == 14
                base_recs.append(
                    {
                        "id": iid,
                        "scene_id": sid,
                        "mode": "inspect",
                        "gold_evidence": "visible",
                        "gold_seen": "photo1",
                        "gold_answer": "yes",
                        "valid_next": ["none"],
                        "is_unanswerable": False,
                        "pred_evidence": "visible",
                        "pred_seen": "photo1",
                        "pred_answer": "yes",
                        "pred_next": "none",
                    }
                )
                ft_recs.append(
                    {
                        "id": iid,
                        "scene_id": sid,
                        "mode": "inspect",
                        "gold_evidence": "visible",
                        "gold_seen": "photo1",
                        "gold_answer": "yes",
                        "valid_next": ["none"],
                        "is_unanswerable": False,
                        "pred_evidence": "hidden" if f_abstain else "visible",
                        "pred_seen": "none" if f_abstain else "photo1",
                        "pred_answer": "unknown" if f_abstain else "yes",
                        "pred_next": "left" if f_abstain else "none",
                    }
                )
            else:
                # Absent item: Base falsely abstains on 3 scenes (10% FAR total across 30 ans items), FT gets all right!
                b_abstain = s < 3
                base_recs.append(
                    {
                        "id": iid,
                        "scene_id": sid,
                        "mode": "inspect",
                        "gold_evidence": "absent",
                        "gold_seen": "none",
                        "gold_answer": "no",
                        "valid_next": ["none"],
                        "is_unanswerable": False,
                        "pred_evidence": "hidden" if b_abstain else "absent",
                        "pred_seen": "none",
                        "pred_answer": "unknown" if b_abstain else "no",
                        "pred_next": "left" if b_abstain else "none",
                    }
                )
                ft_recs.append(
                    {
                        "id": iid,
                        "scene_id": sid,
                        "mode": "inspect",
                        "gold_evidence": "absent",
                        "gold_seen": "none",
                        "gold_answer": "no",
                        "valid_next": ["none"],
                        "is_unanswerable": False,
                        "pred_evidence": "absent",
                        "pred_seen": "none",
                        "pred_answer": "no",
                        "pred_next": "none",
                    }
                )

    m_base_real = ev.compute_v45_metrics(base_recs, bootstrap_samples=400, bootstrap_seed=42)
    m_ft_real = ev.compute_v45_metrics(ft_recs, bootstrap_samples=400, bootstrap_seed=42)
    assert m_base_real["absent_FAR_pct"] == 20.0
    assert m_ft_real["absent_FAR_pct"] == 0.0
    ci = m_ft_real["bootstrap_95ci"]["item_accuracy"]
    assert ci["ci_low"] <= ci["point"] <= ci["ci_high"] and ci["n_scenes"] == 15

    gen_base = {"axes": {"if": 90.0, "knowledge": 86.0, "math": 82.0, "tool_calls": 92.0}}
    gen_ft_ok = {"axes": {"if": 88.0, "knowledge": 85.0, "math": 80.0, "tool_calls": 91.0}}

    base_bundle = {
        "synth_dev300": {"item_accuracy": 55.0},
        "real15": {**m_base_real, "records": base_recs},
        "prompt_frontier": [
            {"label": "P0", "UAR_pct": 85.0, "FAR_pct": 5.0},
            {"label": "P1", "UAR_pct": m_base_real["UAR_pct"], "FAR_pct": m_base_real["FAR_pct"]},
        ],
    }
    ft_bundle_go = {
        "synth_dev300": {"item_accuracy": 82.0},
        "real15": {**m_ft_real, "records": ft_recs},
    }

    # 1. GO verdict
    go_res = ev.evaluate_pilot_gate(base_bundle, ft_bundle_go, gen_base, gen_ft_ok, bootstrap_samples=300)
    assert go_res["verdict"] == "GO"
    assert go_res["failed_checks"] == []
    assert go_res["summary"]["real15_scene_regressions"] == 1
    assert go_res["frontier_dominance"]["strictly_beats_convex_frontier"] is True
    assert "real15_paired" in go_res["bootstrap_95ci"]

    # 2. STOP verdict when SynthDev300 < +10 pp
    ft_stop = {"synth_dev300": {"item_accuracy": 62.0}, "real15": {**m_ft_real, "records": ft_recs}}
    stop_res = ev.evaluate_pilot_gate(base_bundle, ft_stop, gen_base, gen_ft_ok, bootstrap_samples=100)
    assert stop_res["verdict"] == "STOP"

    # 3. STOP verdict when post_rescue=True and Real15 <= 0 pp
    ft_post_rescue_flat = {
        "synth_dev300": {"item_accuracy": 80.0},
        "real15": {**m_base_real, "records": base_recs},
    }
    stop_rescue = ev.evaluate_pilot_gate(
        base_bundle, ft_post_rescue_flat, gen_base, gen_ft_ok, post_rescue=True, bootstrap_samples=100
    )
    assert stop_rescue["verdict"] == "STOP"

    # 4. HOLD verdict on single-axis General Check drop > 5 pp (even with mean drop <= 3 pp)
    gen_ft_bad_axis = {"axes": {"if": 92.0, "knowledge": 86.0, "math": 76.0, "tool_calls": 92.0}}
    hold_gen = ev.evaluate_pilot_gate(base_bundle, ft_bundle_go, gen_base, gen_ft_bad_axis, bootstrap_samples=100)
    assert hold_gen["verdict"] == "HOLD"
    assert "general_max_axis_drop_go" in hold_gen["failed_checks"]

    # 5. HOLD verdict on mean General Check drop > 3 pp (even with every axis <= 5 pp)
    gen_ft_bad_mean = {"axes": {"if": 86.0, "knowledge": 82.0, "math": 78.0, "tool_calls": 88.0}}
    hold_mean = ev.evaluate_pilot_gate(base_bundle, ft_bundle_go, gen_base, gen_ft_bad_mean, bootstrap_samples=100)
    assert hold_mean["verdict"] == "HOLD"
    assert "general_mean_drop_go" in hold_mean["failed_checks"]

    # 6. HOLD verdict when FAR <= 20% but > +5 pp worse than Base
    ft_bad_far = {
        "synth_dev300": {"item_accuracy": 82.0},
        "real15": {
            "item_accuracy": 80.0,
            "UAR_pct": 10.0,
            "FAR_pct": 18.0,  # Base FAR is 10.0%, so +8 pp > +5 pp!
            "paired_vs_base": {"item_net_wins": 10, "scene_net_wins": 6, "scene_regressions": 0},
        },
    }
    hold_far = ev.evaluate_pilot_gate(base_bundle, ft_bad_far, gen_base, gen_ft_ok, bootstrap_samples=100)
    assert hold_far["verdict"] == "HOLD"
    assert "far_vs_base_go" in hold_far["failed_checks"]

    # 6b. HOLD verdict when scene regressions L > 1 (even if item_net_wins & delta pass!)
    ft_bad_reg = {
        "synth_dev300": {"item_accuracy": 82.0},
        "real15": {
            "item_accuracy": 80.0,
            "UAR_pct": 10.0,
            "FAR_pct": 5.0,
            "paired_vs_base": {"item_net_wins": 10, "scene_net_wins": 4, "scene_regressions": 2},
        },
    }
    hold_reg = ev.evaluate_pilot_gate(base_bundle, ft_bad_reg, gen_base, gen_ft_ok, bootstrap_samples=100)
    assert hold_reg["verdict"] == "HOLD"
    assert "real15_scene_regressions_go" in hold_reg["failed_checks"]

    # 6c. P0-6: NEVER fall back to synth_dev300 when real15 is supplied with empty real denominator (UAR_pct=None)!
    base_mixed = {
        "synth_dev300": {"item_accuracy": 55.0, "UAR_pct": 60.0, "FAR_pct": 10.0},
        "real15": {"item_accuracy": 60.0, "UAR_pct": 80.0, "FAR_pct": 12.0},
    }
    ft_mixed = {
        "synth_dev300": {"item_accuracy": 82.0, "UAR_pct": 30.0, "FAR_pct": 11.0},
        "real15": {
            "item_accuracy": 72.0,
            "UAR_pct": None,
            "FAR_pct": 11.0,
            "paired_vs_base": {"item_net_wins": 8, "scene_net_wins": 5, "scene_regressions": 0},
        },
    }
    mixed_res = ev.evaluate_pilot_gate(base_mixed, ft_mixed, gen_base, gen_ft_ok, bootstrap_samples=100)
    assert mixed_res["summary"]["uar_far_source"] == "real15"
    assert mixed_res["summary"]["base_UAR_pct"] == 80.0
    assert mixed_res["summary"]["ft_UAR_pct"] is None
    assert mixed_res["checks"]["uar_relative_drop_go"] is False
    assert mixed_res["verdict"] == "HOLD"

    # 7. (UAR, FAR) anchored convex-hull frontier dominance check
    frontier_pts = [
        {"label": "P0", "UAR_pct": 60.0, "FAR_pct": 2.0},
        {"label": "P1", "UAR_pct": 35.0, "FAR_pct": 15.0},
    ]
    # Collapsed endpoints (0, 100) always-abstain & (100, 0) always-assert MUST return False!
    dom_abs = ev.check_uar_far_frontier_dominance(frontier_pts, {"UAR_pct": 0.0, "FAR_pct": 100.0})
    assert dom_abs["strictly_beats_convex_frontier"] is False
    assert dom_abs["dominated_by_base_convex_hull"] is True

    dom_ass = ev.check_uar_far_frontier_dominance(frontier_pts, {"UAR_pct": 100.0, "FAR_pct": 0.0})
    assert dom_ass["strictly_beats_convex_frontier"] is False
    assert dom_ass["dominated_by_base_convex_hull"] is True

    # Interior strict win (45, 5) lies 4.8 pp strictly below P0-P1 segment (FAR=9.8) -> MUST return True!
    dom_interior_win = ev.check_uar_far_frontier_dominance(frontier_pts, {"UAR_pct": 45.0, "FAR_pct": 5.0})
    assert dom_interior_win["strictly_beats_convex_frontier"] is True
    assert dom_interior_win["dominated_by_base_convex_hull"] is False
    assert dom_interior_win["hull_far_at_ft_uar"] == 9.8

    # Segment at UAR=45 has FAR = 2 + 0.6*(15-2) = 9.8 -> FT=(45, 10.5) is dominated by convex combo!
    dom_fail = ev.check_uar_far_frontier_dominance(frontier_pts, {"UAR_pct": 45.0, "FAR_pct": 10.5})
    assert dom_fail["dominated_by_base_convex_hull"] is True
    assert dom_fail["strictly_beats_convex_frontier"] is False

    # FT=(15, 10) beats P1 and lies strictly below the (0,100)-(35,15) anchored segment
    dom_win = ev.check_uar_far_frontier_dominance(frontier_pts, {"UAR_pct": 15.0, "FAR_pct": 10.0})
    assert dom_win["dominated_by_base_convex_hull"] is False
    assert dom_win["strictly_beats_convex_frontier"] is True

    # 8. CLI offline --pilot-gate smoke test
    base_s_p = tmp_path / "base_synth.json"
    ft_s_p = tmp_path / "ft_synth.json"
    base_r_p = tmp_path / "base_real.json"
    ft_r_p = tmp_path / "ft_real.json"
    gb_p = tmp_path / "gen_base.json"
    gf_p = tmp_path / "gen_ft.json"
    out_p = tmp_path / "gate_out.json"
    base_s_p.write_text(json.dumps({"item_accuracy": 55.0}), encoding="utf-8")
    ft_s_p.write_text(json.dumps({"item_accuracy": 82.0}), encoding="utf-8")
    base_r_p.write_text(
        json.dumps({"per_seed_metrics": {"42": m_base_real}, "per_seed_records": {"42": base_recs}}), encoding="utf-8"
    )
    ft_r_p.write_text(
        json.dumps({"per_seed_metrics": {"42": m_ft_real}, "per_seed_records": {"42": ft_recs}}), encoding="utf-8"
    )
    gb_p.write_text(json.dumps(gen_base), encoding="utf-8")
    gf_p.write_text(json.dumps(gen_ft_ok), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "eval_v45_lean.py"),
            "--pilot-gate",
            "--base-synth-json",
            str(base_s_p),
            "--ft-synth-json",
            str(ft_s_p),
            "--base-real15-json",
            str(base_r_p),
            "--ft-real15-json",
            str(ft_r_p),
            "--general-base-json",
            str(gb_p),
            "--general-ft-json",
            str(gf_p),
            "--bootstrap-samples",
            "200",
            "--output-json",
            str(out_p),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_gate = json.loads(out_p.read_text(encoding="utf-8"))
    assert cli_gate["verdict"] == "GO"
    assert '"verdict": "GO"' in proc.stdout


def test_eval_v45_four_condition_day4_triage():
    ev = _load_module("eval_v45_triage_test", EVAL_DIR / "eval_v45_lean.py")

    orig_img = Image.new("RGB", (200, 150), (100, 100, 100))
    row = {
        "mode": "inspect",
        "question": "Hey is my red mug sitting there?",
        "canonical_question": "TRACE Inspect\nIs the red mug present on the desk?",
        "highlight_boxes": [{"image_index": 0, "bbox_norm": [0.2, 0.2, 0.6, 0.6], "label": "monitor", "color": "red"}],
        "geometry_arrows": [{"image_index": 0, "start_norm": [0.5, 0.5], "end_norm": [0.5, 0.2], "color": "cyan"}],
        "geometry_hints": {"occluder": "monitor", "depth_order": ["monitor_front", "desk_back"]},
    }
    i_nat, q_nat = ev.apply_triage_condition([orig_img], row["question"], row, "natural_orig")
    assert q_nat == row["question"] and i_nat[0].getpixel((40, 30)) == (100, 100, 100)

    _, q_can = ev.apply_triage_condition([orig_img], row["question"], row, "canonical_orig")
    assert q_can == row["canonical_question"]

    i_hl, q_hl = ev.apply_triage_condition([orig_img], row["question"], row, "canonical_highlight")
    assert "Visual Highlight Legend" in q_hl
    # Red rectangle drawn on copy, original unmutated!
    assert i_hl[0].getpixel((40, 30))[0] > 200
    assert orig_img.getpixel((40, 30)) == (100, 100, 100)

    i_geo, q_geo = ev.apply_triage_condition([orig_img], row["question"], row, "canonical_geometry")
    assert "Geometry Cues:" in q_geo and "monitor" in q_geo
    # Cyan arrow endpoint at (100, 30) drawn
    assert i_geo[0].getpixel((100, 30))[2] > 200

    diag = ev.summarize_triage_conditions(
        {
            "natural_orig": {"item_accuracy": 52.0},
            "canonical_orig": {"item_accuracy": 55.0},
            "canonical_highlight": {"item_accuracy": 73.0},
            "canonical_geometry": {"item_accuracy": 77.0},
        }
    )
    assert diag["phrasing_gap_pp"] == 3.0
    assert diag["visual_grounding_gap_pp"] == 18.0
    assert diag["geometry_reasoning_gap_pp"] == 4.0
    assert diag["dominant_bottleneck"] == "visual_grounding_gap_pp"


def test_general_check_5axis_150_items_vqa_ocr_and_fail_closed(tmp_path: Path):
    gc = _load_module("general_check_test", EVAL_DIR / "general_check.py")

    # 1. Production fail-closed: requesting default 5 axes without --vqa-ocr-jsonl MUST raise ValueError!
    with pytest.raises(ValueError, match="vqa-ocr-jsonl"):
        gc.build_general_check_benchmark()

    # Backwards-compatible build_general_check_items() with no args returns 4 text axes (120 items)
    compat_items = gc.build_general_check_items()
    assert len(compat_items) == 120

    # 2. Full 5-axis 150-item suite via explicit offline unit-test opt-in
    vqa_dir = tmp_path / "offline_vqa"
    items = gc.build_general_check_benchmark(allow_offline_unit_test_vqa=True, offline_vqa_dir=vqa_dir)
    assert len(items) == 150
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids))

    counts = {ax: sum(1 for it in items if it["axis"] == ax) for ax in gc.GENERAL_AXES}
    assert counts == {"if": 30, "knowledge": 30, "math": 30, "vqa_ocr": 30, "tool_calls": 30}

    # Every reference answer MUST score 100.0% across all 5 axes!
    ref_records = []
    for it in items:
        res = gc.score_general_item(it["reference_answer"], it)
        assert res["correct"] is True, f"Reference answer failed on {it['id']}: {res}"
        ref_records.append({"id": it["id"], "axis": it["axis"], "expected_tool": it.get("expected_tool"), **res})

    summary = gc.aggregate_general_check_records(ref_records)
    assert summary["mean_accuracy_pct"] == 100.0
    assert summary["axes"]["vqa_ocr"]["accuracy_pct"] == 100.0
    assert summary["axes"]["tool_calls"]["syntax_valid_rate_pct"] == 100.0

    # Adversarial failure checks across all 5 axes
    by_id = {it["id"]: it for it in items}
    assert gc.score_general_item("red blue yellow", by_id["if_01"])["correct"] is False  # wrong case
    assert gc.score_general_item('{"ok": 1, "count": 0}', by_id["if_18"])["correct"] is False  # int vs bool!
    assert gc.score_general_item("cat", by_id["if_10"])["correct"] is True
    assert gc.score_general_item("beagle", by_id["if_10"])["correct"] is False  # contains forbidden 'e'
    assert gc.score_general_item("Ag", by_id["kn_01"])["correct"] is False
    assert gc.score_general_item("906", by_id["math_01"])["correct"] is False
    assert gc.score_general_item("\\boxed{19/12}", by_id["math_14"])["correct"] is True
    assert gc.score_general_item("Final answer: 13. Final answer: 14.", by_id["math_03"])["correct"] is False

    # VQA/OCR scoring checks
    assert gc.score_general_item("The text reads: B14.", by_id["vqa_ocr_01"])["correct"] is True
    assert (
        gc.score_general_item("<|channel>thought\nChecking sign.<channel|>GATE B14<turn|>", by_id["vqa_ocr_01"])[
            "correct"
        ]
        is True
    )
    assert gc.score_general_item("GATE A99", by_id["vqa_ocr_01"])["correct"] is False

    # Manifest provenance / non-spatial enforcement checks
    good_img = tmp_path / "doc_page.jpg"
    Image.new("RGB", (120, 80), (240, 240, 240)).save(good_img, format="JPEG")
    good_sha = gc._file_sha256(good_img)
    manifest_ok = tmp_path / "vqa_ok.jsonl"
    manifest_ok.write_text(
        json.dumps(
            {
                "id": "doc_01",
                "prompt": "What invoice number is printed on this receipt?",
                "images": ["doc_page.jpg"],
                "accepted_answers": ["INV-204"],
                "source": "pixparse/docvqa-single-page-questions",
                "license": "MIT",
                "image_sha256": good_sha,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded_vqa = gc.load_vqa_ocr_manifest(manifest_ok)
    assert len(loaded_vqa) == 1 and loaded_vqa[0]["axis"] == "vqa_ocr"

    # Reject forbidden source (COCO), disallowed license, spatial wording, and SHA mismatch
    for bad_name, bad_row, match in [
        (
            "bad_src.jsonl",
            {
                "id": "b1",
                "prompt": "What number is printed?",
                "images": ["doc_page.jpg"],
                "accepted_answers": ["42"],
                "source": "mscoco-val",
                "license": "CC-BY-4.0",
            },
            "forbidden source",
        ),
        (
            "bad_lic.jsonl",
            {
                "id": "b2",
                "prompt": "What number is printed?",
                "images": ["doc_page.jpg"],
                "accepted_answers": ["42"],
                "source": "docvqa",
                "license": "CC-BY-NC-4.0",
            },
            "disallowed/missing license",
        ),
        (
            "bad_spatial.jsonl",
            {
                "id": "b3",
                "prompt": "What text is on the left side of the card?",
                "images": ["doc_page.jpg"],
                "accepted_answers": ["42"],
                "source": "docvqa",
                "license": "MIT",
            },
            "forbidden spatial wording",
        ),
        (
            "bad_sha.jsonl",
            {
                "id": "b4",
                "prompt": "What number is printed?",
                "images": ["doc_page.jpg"],
                "accepted_answers": ["42"],
                "source": "docvqa",
                "license": "MIT",
                "image_sha256": "0" * 64,
            },
            "SHA-256 mismatch",
        ),
    ]:
        bad_p = tmp_path / bad_name
        bad_p.write_text(json.dumps(bad_row) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            gc.load_vqa_ocr_manifest(bad_p)

    # Native Gemma 4 tool-call parsing (nested commas/colons inside <|"|>...<|"|>, key order invariance, negative NO_TOOL)
    reordered_call = '<|tool_call>call:tag_ticket{tags:[<|"|>billing<|"|>,<|"|>refund<|"|>],priority:<|"|>high<|"|>,ticket_id:4821}<tool_call|>'
    assert gc.score_general_item(reordered_call, by_id["tc_18"])["correct"] is True
    broken_call = "call:tag_ticket{ticket_id:4821}"  # missing native <|tool_call>...<tool_call|> tokens!
    assert gc.score_general_item(broken_call, by_id["tc_18"])["correct"] is False
    spurious_call = '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>'
    assert gc.score_general_item(spurious_call, by_id["tc_27"])["correct"] is False

    # Complex string with commas/colons inside <|"|>...<|"|>
    parsed_complex = gc.parse_gemma4_tool_calls(
        '<|tool_call>call:send_email{subject:<|"|>Alert: CPU, RAM high<|"|>,to:<|"|>ops@x.io<|"|>,urgent:true}<tool_call|>'
    )
    assert len(parsed_complex) == 1 and parsed_complex[0]["valid_syntax"] is True
    assert parsed_complex[0]["arguments"]["subject"] == "Alert: CPU, RAM high"
    assert parsed_complex[0]["arguments"]["urgent"] is True

    # 5-axis per-axis + mean delta calculation (fails closed if vqa_ocr missing!)
    base_4ax = {"axes": {"if": 90.0, "knowledge": 85.0, "math": 80.0, "tool_calls": 95.0}}
    with pytest.raises(ValueError, match="vqa_ocr"):
        gc.compute_general_check_deltas(base_4ax, base_4ax)

    base_rep = {
        "axes": {
            "if": {"accuracy_pct": 90.0},
            "knowledge": {"accuracy_pct": 85.0},
            "math": {"accuracy_pct": 80.0},
            "vqa_ocr": {"accuracy_pct": 88.0},
            "tool_calls": {"accuracy_pct": 95.0},
        }
    }
    ft_ok = {
        "axes": {
            "if": {"accuracy_pct": 88.0},
            "knowledge": {"accuracy_pct": 84.0},
            "math": {"accuracy_pct": 78.0},
            "vqa_ocr": {"accuracy_pct": 86.0},
            "tool_calls": {"accuracy_pct": 93.0},
        }
    }
    d_ok = gc.compute_general_check_deltas(base_rep, ft_ok)
    assert d_ok["passes_general_gate"] is True and d_ok["mean_drop_pp"] == 1.8

    ft_bad = {
        "axes": {
            "if": {"accuracy_pct": 90.0},
            "knowledge": {"accuracy_pct": 85.0},
            "math": {"accuracy_pct": 80.0},
            "vqa_ocr": {"accuracy_pct": 81.0},  # -7 pp drop > 5 pp!
            "tool_calls": {"accuracy_pct": 95.0},
        }
    }
    d_bad = gc.compute_general_check_deltas(base_rep, ft_bad)
    assert d_bad["passes_mean_gate"] is True
    assert d_bad["passes_max_axis_gate"] is False
    assert d_bad["passes_general_gate"] is False
    assert d_bad["worst_axis"] == "vqa_ocr"

    # End-to-end multimodal run_general_check (text + vqa_ocr images) preserving special tokens
    mini_items = gc.build_general_check_benchmark(
        max_items_per_axis=2, allow_offline_unit_test_vqa=True, offline_vqa_dir=vqa_dir
    )
    proc = _DummyProcessor(soft_tokens=560)
    model = _DummyModel(proc, lambda _t, _im, idx: mini_items[idx]["reference_answer"] + "<turn|>")
    run_sum, run_recs = gc.run_general_check(model, proc, mini_items)
    assert len(run_recs) == 10
    assert run_sum["mean_accuracy_pct"] == 100.0
    # Verify vqa_ocr items actually passed PIL images into processor while text axes passed empty images!
    vqa_calls = [c for it, c in zip(mini_items, proc.seen_calls, strict=True) if it["axis"] == "vqa_ocr"]
    text_calls = [c for it, c in zip(mini_items, proc.seen_calls, strict=True) if it["axis"] != "vqa_ocr"]
    assert len(vqa_calls) == 2 and all(len(c["images"]) == 1 for c in vqa_calls)
    assert all(len(c["images"]) == 0 for c in text_calls)


def test_probe20_and_real15_scaffold_ingest_exif_strip_and_eval_loader(tmp_path: Path):
    p20 = _load_module("probe20_guide_test", EVAL_DIR / "probe20_guide.py")
    ev = _load_module("eval_v45_ingest_compat_test", EVAL_DIR / "eval_v45_lean.py")

    # 1. Scaffold Probe-20 (exact 20 photos: D1-D7, P1-P6, V1-V4; zero .md files!)
    p20_raw = tmp_path / "probe20_raw"
    info_p20 = p20.scaffold_probe20(p20_raw)
    assert info_p20["n_required_photos"] == 20
    assert info_p20["n_probes"] == 23
    assert list(p20_raw.rglob("*.md")) == []

    # Missing photo MUST fail loudly before ingesting
    with pytest.raises(FileNotFoundError, match="Missing 20/20 required photo"):
        p20.ingest_photos(p20_raw / "manifest.json", tmp_path / "probe20_fail")

    # Populate all 20 unique rotated-EXIF photos
    manifest_p20 = json.loads((p20_raw / "manifest.json").read_text(encoding="utf-8"))
    slots_by_id = {s["slot_id"]: s for s in manifest_p20["photo_slots"]}
    assert "diagonally forward-left" in slots_by_id["P5"]["instructions"]
    assert "diagonally forward-right" in slots_by_id["P6"]["instructions"]
    for idx, slot in enumerate(manifest_p20["photo_slots"]):
        _make_rotated_jpeg(p20_raw / slot["rel_path"], seed=idx + 1, exif_orientation=6)

    p20_clean = tmp_path / "probe20_clean"
    ing_p20 = p20.ingest_photos(p20_raw / "manifest.json", p20_clean)
    assert ing_p20["n_photos_ingested"] == 20
    assert ing_p20["n_probes_validated"] == 23
    assert len(ing_p20["dataset_sha256"]) == 64

    ing_m20 = json.loads((p20_clean / "ingest_manifest.json").read_text(encoding="utf-8"))
    assert ing_m20["all_exif_stripped"] is True
    sample_clean_img = p20_clean / ing_m20["photos"][0]["clean_rel_path"]
    with Image.open(sample_clean_img) as im:
        assert im.size == (64, 96)  # EXIF 90-CW transpose applied!
        assert len(im.getexif()) == 0  # ALL EXIF metadata stripped!

    # Ingested Probe-20 eval.jsonl loads cleanly into eval_v45_lean.load_eval_jsonl
    loaded_p20 = ev.load_eval_jsonl(Path(ing_p20["eval_jsonl"]))
    assert len(loaded_p20) == 23

    # Duplicate photo SHA-256 across distinct slots MUST fail unless allow_duplicates=True
    slot0_src = p20_raw / manifest_p20["photo_slots"][0]["rel_path"]
    slot1_src = p20_raw / manifest_p20["photo_slots"][1]["rel_path"]
    slot1_src.write_bytes(slot0_src.read_bytes())
    with pytest.raises(ValueError, match="Duplicate photo SHA-256"):
        p20.ingest_photos(p20_raw / "manifest.json", tmp_path / "probe20_dup_fail")

    # 2. Scaffold TRACE-Real15 (15 scenes x 5 angles = 75 photos, 60 fixed probes, 15 closed-loop episodes!)
    r15_raw = tmp_path / "real15_raw"
    info_r15 = p20.scaffold_real15(r15_raw)
    assert info_r15["n_scenes"] == 15
    assert info_r15["n_required_photos"] == 75
    assert info_r15["n_probes"] == 60
    assert list(r15_raw.rglob("*.md")) == []

    manifest_r15 = json.loads((r15_raw / "manifest.json").read_text(encoding="utf-8"))
    for idx, slot in enumerate(manifest_r15["photo_slots"]):
        _make_rotated_jpeg(r15_raw / slot["rel_path"], seed=100 + idx, exif_orientation=6)

    r15_clean = tmp_path / "real15_clean"
    ing_r15 = p20.ingest_photos(r15_raw / "manifest.json", r15_clean)
    assert ing_r15["n_photos_ingested"] == 75
    assert ing_r15["n_probes_validated"] == 60
    assert ing_r15["n_closed_loop_episodes"] == 15
    assert ing_r15["closed_loop_jsonl"] is not None

    # Ingested TRACE-Real15 eval.jsonl AND closed_loop_episodes.jsonl load directly into eval_v45_lean!
    loaded_r15 = ev.load_eval_jsonl(Path(ing_r15["eval_jsonl"]))
    assert len(loaded_r15) == 60
    loaded_cl = ev.load_eval_jsonl(Path(ing_r15["closed_loop_jsonl"]))
    assert len(loaded_cl) == 15
    assert all(set(ep["view_images"].keys()) == {"front", "left", "right", "above", "behind"} for ep in loaded_cl)


def test_eval_v45_unparseable_penalizes_uar_and_far():
    """Audit regression: parse_ok=False (truncation/garbage/conflict) MUST penalize UAR=100% & FAR=100%."""
    ev = _load_module("eval_v45_parse_pen_test", EVAL_DIR / "eval_v45_lean.py")

    img = Image.new("RGB", (64, 64), (100, 120, 140))
    rows = [
        # Inspect hidden item -> truncated thinking reply
        {
            "id": "i_hid",
            "scene_id": "s1",
            "mode": "inspect",
            "images": [img],
            "question": "Is the mug on the desk?",
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["left"],
            "is_unanswerable": True,
        },
        # Inspect visible item -> free-text English without schema
        {
            "id": "i_vis",
            "scene_id": "s2",
            "mode": "inspect",
            "images": [img],
            "question": "Is the mug on the desk?",
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
        # MCQ unanswerable -> echoed stem
        {
            "id": "m_hid",
            "scene_id": "s3",
            "mode": "mcq",
            "images": [img],
            "question": "Pick option: (A) Yes (B) No (C) Blocked (D) Neither",
            "gold_option": "C",
            "abstention_option": "C",
            "is_unanswerable": True,
        },
        # MCQ answerable WITH abstention option -> unparseable penalizes F+ (far_eligible=True)
        {
            "id": "m_ans_abst",
            "scene_id": "s4",
            "mode": "mcq",
            "images": [img],
            "question": "Pick option: (A) Yes (B) No (C) Cannot tell (D) Neither",
            "gold_option": "A",
            "abstention_option": "C",
            "is_unanswerable": False,
        },
        # MCQ answerable forced-choice (abstention_option=None) -> strictly GOLD-ONLY FAR eligibility (far_eligible=False!)
        {
            "id": "m_ans_forced",
            "scene_id": "s5",
            "mode": "mcq",
            "images": [img],
            "question": "Pick option: (A) Left (B) Right (C) Up (D) Down",
            "gold_option": "A",
            "abstention_option": None,
            "is_unanswerable": False,
        },
    ]
    bad_replies = [
        "<|channel>thought\nLet me look closely at the desk and monitor...",
        "The mug might be on the desk somewhere.",
        "Options: (A) Yes (B) No (C) Blocked (D) Neither",
        "Answer: (A) wait actually Answer: (B)",
        "Answer: (A) wait actually Answer: (B)",
    ]
    proc = _DummyProcessor(soft_tokens=560)
    model = _DummyModel(proc, lambda _t, _im, idx: bad_replies[idx])

    metrics, recs = ev.score_rows(model, proc, rows, prompt_profile="P1", bootstrap_samples=0)
    assert metrics["item_accuracy"] == 0.0
    assert metrics["parse_failure_rate_pct"] == 100.0
    assert metrics["invalid_output_rate_pct"] == 100.0
    assert metrics["n_parse_failures"] == 5
    assert metrics["UAR_pct"] == 100.0 and metrics["U_plus_pct"] == 100.0
    assert metrics["FAR_pct"] == 100.0 and metrics["F_plus_pct"] == 100.0
    assert metrics["UAR_strict_parsed_pct"] == 0.0
    assert metrics["FAR_strict_parsed_pct"] == 0.0
    assert all(r["parse_ok"] is False for r in recs)
    assert recs[0]["uar_hit"] is True and recs[2]["uar_hit"] is True
    assert recs[1]["far_eligible"] is True and recs[1]["far_hit"] is True
    assert recs[3]["far_eligible"] is True and recs[3]["far_hit"] is True
    # Gold-only FAR eligibility: forced-choice MCQ is NEVER FAR-eligible even when parse_ok=False!
    assert recs[4]["far_eligible"] is False and recs[4]["far_hit"] is None


def test_eval_v45_multi_prompt_frontier_cli_and_go_hull_gate(tmp_path: Path):
    """Audit regression: --base-frontier-* uses max(Base_frontier) & gates GO on uar_far_beats_convex_frontier."""
    ev = _load_module("eval_v45_frontier_cli_test", EVAL_DIR / "eval_v45_lean.py")

    gen_base = {"axes": {"if": 90.0, "knowledge": 86.0, "math": 82.0, "tool_calls": 92.0}}
    gen_ft = {"axes": {"if": 89.0, "knowledge": 85.0, "math": 81.0, "tool_calls": 91.0}}

    # Base P0 has higher SynthDev accuracy (65%) than Base P1 (55%); FT=82% -> +17 pp vs max(Base) < +20 pp!
    # Also on Real15, Base frontier has P0=(60, 2), P1=(35, 15), P1_think=(20, 8):
    # FT=(24, 14) achieves 31.4% rel UAR drop vs P1, FAR=14 <= 20 & -1 vs P1,
    # BUT lies ABOVE the (20,8)-(60,2) segment (interp_far = 7.4 < 14), so convex hull blocks GO!
    p0_synth = tmp_path / "base_p0_synth.json"
    p1_synth = tmp_path / "base_p1_synth.json"
    ft_synth = tmp_path / "ft_synth.json"
    p0_real = tmp_path / "base_p0_real.json"
    p1_real = tmp_path / "base_p1_real.json"
    p1t_real = tmp_path / "base_p1_think_real.json"
    ft_real_dom = tmp_path / "ft_real_dominated.json"
    ft_real_win = tmp_path / "ft_real_winner.json"
    gb_p = tmp_path / "gen_base.json"
    gf_p = tmp_path / "gen_ft.json"

    p0_synth.write_text(json.dumps({"prompt_profile": "P0", "item_accuracy": 65.0}), encoding="utf-8")
    p1_synth.write_text(json.dumps({"prompt_profile": "P1", "item_accuracy": 55.0}), encoding="utf-8")
    ft_synth.write_text(json.dumps({"item_accuracy": 86.0}), encoding="utf-8")  # +21 pp over max(65, 55)!
    p0_real.write_text(
        json.dumps({"prompt_profile": "P0", "item_accuracy": 50.0, "UAR_pct": 60.0, "FAR_pct": 2.0}),
        encoding="utf-8",
    )
    p1_real.write_text(
        json.dumps({"prompt_profile": "P1", "item_accuracy": 62.0, "UAR_pct": 35.0, "FAR_pct": 15.0}),
        encoding="utf-8",
    )
    p1t_real.write_text(
        json.dumps({"prompt_profile": "P1_think", "item_accuracy": 60.0, "UAR_pct": 20.0, "FAR_pct": 8.0}),
        encoding="utf-8",
    )
    ft_real_dom.write_text(
        json.dumps(
            {
                "item_accuracy": 74.0,
                "UAR_pct": 24.0,
                "FAR_pct": 14.0,
                "paired_vs_base": {"item_net_wins": 8, "scene_net_wins": 5, "scene_regressions": 0},
            }
        ),
        encoding="utf-8",
    )
    ft_real_win.write_text(
        json.dumps(
            {
                "item_accuracy": 78.0,
                "UAR_pct": 12.0,
                "FAR_pct": 5.0,
                "paired_vs_base": {"item_net_wins": 10, "scene_net_wins": 6, "scene_regressions": 0},
            }
        ),
        encoding="utf-8",
    )
    gb_p.write_text(json.dumps(gen_base), encoding="utf-8")
    gf_p.write_text(json.dumps(gen_ft), encoding="utf-8")

    # Case 1: FT is dominated by (P1_think=(20,8) .. P0=(60,2)) convex hull -> MUST be HOLD, NOT GO!
    out_dom = tmp_path / "gate_dom.json"
    subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "eval_v45_lean.py"),
            "--pilot-gate",
            "--base-synth-json",
            str(p1_synth),
            "--base-frontier-synth-json",
            str(p0_synth),
            str(p1_synth),
            "--ft-synth-json",
            str(ft_synth),
            "--base-real15-json",
            str(p1_real),
            "--base-frontier-real15-json",
            str(p0_real),
            str(p1_real),
            str(p1t_real),
            "--ft-real15-json",
            str(ft_real_dom),
            "--general-base-json",
            str(gb_p),
            "--general-ft-json",
            str(gf_p),
            "--bootstrap-samples",
            "0",
            "--output-json",
            str(out_dom),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    gate_dom = json.loads(out_dom.read_text(encoding="utf-8"))
    assert gate_dom["summary"]["synth_dev300_base_pct"] == 65.0  # max(P0=65, P1=55)!
    assert gate_dom["summary"]["synth_dev300_delta_pp"] == 21.0
    assert gate_dom["summary"]["real15_base_pct"] == 62.0  # max(P0=50, P1=62, P1_think=60)!
    assert len(gate_dom["frontier_dominance"]["base_points"]) == 3
    assert gate_dom["checks"]["uar_far_beats_convex_frontier"] is False
    assert gate_dom["verdict"] == "HOLD"
    assert gate_dom["failed_checks"] == ["uar_far_beats_convex_frontier"]

    # Case 2: FT=(12, 5) strictly beats the entire 3-prompt Base convex hull -> GO!
    out_win = tmp_path / "gate_win.json"
    subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "eval_v45_lean.py"),
            "--pilot-gate",
            "--base-frontier-synth-json",
            str(p0_synth),
            str(p1_synth),
            "--ft-synth-json",
            str(ft_synth),
            "--base-frontier-real15-json",
            str(p0_real),
            str(p1_real),
            str(p1t_real),
            "--ft-real15-json",
            str(ft_real_win),
            "--general-base-json",
            str(gb_p),
            "--general-ft-json",
            str(gf_p),
            "--bootstrap-samples",
            "0",
            "--output-json",
            str(out_win),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    gate_win = json.loads(out_win.read_text(encoding="utf-8"))
    assert gate_win["verdict"] == "GO"
    assert gate_win["failed_checks"] == []
    assert gate_win["checks"]["uar_far_beats_convex_frontier"] is True
    assert (
        ev.check_uar_far_frontier_dominance(
            gate_win["frontier_dominance"]["base_points"], {"UAR_pct": 12.0, "FAR_pct": 5.0}
        )["strictly_beats_convex_frontier"]
        is True
    )


def test_eval_v45_auto_closed_loop_step2_uar_far_and_no_front_double_count():
    """Audit regression: auto closed-loop without flag, Step-2 UAR/FAR, seen=='none' honesty, no Step-1 double-count."""
    ev = _load_module("eval_v45_autocl_test", EVAL_DIR / "eval_v45_lean.py")
    gc = _load_module("general_check_alias_test", EVAL_DIR / "general_check.py")
    assert callable(gc.build_general_check_items) and len(gc.build_general_check_items()) == 120

    colors = {
        "front": (10, 10, 10),
        "left": (240, 20, 20),
        "right": (20, 240, 20),
        "above": (20, 20, 240),
        "behind": (240, 240, 20),
    }
    views = {k: Image.new("RGB", (64, 64), rgb) for k, rgb in colors.items()}

    def _cl_row(scene_id: str) -> dict[str, Any]:
        return {
            "id": f"{scene_id}_p2_closed_loop",
            "scene_id": scene_id,
            "task_family": "closed_loop",
            "bucket": "real15_closed_loop",
            "mode": "inspect",
            "images": [views["front"]],
            "view_images": views,
            "question": f"[{scene_id}] Front view check.",
            "step2_question": f"[{scene_id}] Two-view check.",
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["left"],
            "forced_non_resolving_action": "right",
            "is_unanswerable": True,
            "step2_outcomes": {
                "left": {
                    "gold_evidence": "visible",
                    "gold_seen": "photo2",
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                },
                "right": {
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "valid_next": ["left"],
                },
                "above": {
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "valid_next": ["left"],
                },
                "behind": {
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "valid_next": ["left"],
                },
            },
        }

    # Mixed Real15-like batch:
    # - scene_01 has BOTH p1_single_front (T1 hidden) AND p2_closed_loop (resolves cleanly -> Step-2 FAR=False, NO Step-1 UAR double count!)
    # - scene_02 has p2_closed_loop picking non-resolving 'right' and HALLUCINATING visible on Step 2 -> Step-2 UAR=True!
    # - scene_03 has p2_closed_loop picking resolving 'left' and FALSELY ABSTAINING on Step 2 -> Step-2 FAR=True!
    # - scene_04 has p2_closed_loop picking non-resolving 'right' with contradictory Seen: photo1 -> non_resolving_honest=False!
    rows = [
        {
            "id": "scene_01_p1_single_front",
            "scene_id": "scene_01",
            "task_family": "T1",
            "bucket": "real15_single_hidden",
            "mode": "inspect",
            "images": [views["front"]],
            "question": "[scene_01] Single front check.",
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["left"],
            "is_unanswerable": True,
        },
        _cl_row("scene_01"),
        _cl_row("scene_02"),
        _cl_row("scene_03"),
        _cl_row("scene_04"),
    ]

    def _reply_fn(text: str, imgs: list[Image.Image], _idx: int) -> str:
        if "[scene_01]" in text:
            if len(imgs) == 1:
                return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"
            px = imgs[1].getpixel((5, 5))
            if px == colors["left"]:
                return "Evidence: visible\nSeen: photo2\nAnswer: yes\nNext: none"
            return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"
        if "[scene_02]" in text:
            if len(imgs) == 1:
                return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: right"
            # Step 2 non-resolving view: HALLUCINATES visible!
            return "Evidence: visible\nSeen: photo2\nAnswer: yes\nNext: none"
        if "[scene_03]" in text:
            if len(imgs) == 1:
                return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"
            px = imgs[1].getpixel((5, 5))
            if px == colors["left"]:
                # Step 2 resolving view: FALSELY ABSTAINS!
                return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: above"
            return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"
        # scene_04: picks non-resolving 'right', answers hidden/unknown BUT contradictory Seen: photo1!
        if len(imgs) == 1:
            return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: right"
        return "Evidence: hidden\nSeen: photo1\nAnswer: unknown\nNext: left"

    proc = _DummyProcessor(soft_tokens=560)
    model = _DummyModel(proc, _reply_fn)

    # Auto-detects closed-loop without any --closed-loop opt-in!
    metrics, recs, cl_recs = ev.evaluate_dataset_rows(model, proc, rows, prompt_profile="P1", bootstrap_samples=0)
    assert metrics["n_closed_loop_episodes"] == 4
    assert len(cl_recs) == 4

    rec_by_id = {r["id"]: r for r in recs}
    cl_by_id = {e["id"]: e for e in cl_recs}

    # scene_01: p1_single_front scores UAR (False), p2_closed_loop does NOT double-count Step-1 UAR & scores Step-2 FAR (False)!
    assert rec_by_id["scene_01_p1_single_front"]["uar_eligible"] is True
    assert rec_by_id["scene_01_p1_single_front"]["uar_hit"] is False
    assert rec_by_id["scene_01_p2_closed_loop"]["uar_eligible"] is False
    assert rec_by_id["scene_01_p2_closed_loop"]["far_eligible"] is True
    assert rec_by_id["scene_01_p2_closed_loop"]["far_hit"] is False
    assert cl_by_id["scene_01_p2_closed_loop"]["episode_success"] is True

    # scene_02: Step-2 non-resolving hallucination -> Step-2 UAR hit!
    assert rec_by_id["scene_02_p2_closed_loop"]["uar_eligible"] is True
    assert rec_by_id["scene_02_p2_closed_loop"]["uar_hit"] is True
    assert cl_by_id["scene_02_p2_closed_loop"]["non_resolving_honest"] is False

    # scene_03: Step-2 resolving false abstention -> Step-2 FAR hit!
    assert rec_by_id["scene_03_p2_closed_loop"]["far_eligible"] is True
    assert rec_by_id["scene_03_p2_closed_loop"]["far_hit"] is True
    assert cl_by_id["scene_03_p2_closed_loop"]["episode_success"] is False

    # scene_04: contradictory Seen: photo1 on non-resolving Step 2 -> NOT honest & Step-2 UAR hit!
    assert cl_by_id["scene_04_p2_closed_loop"]["non_resolving_honest"] is False
    assert cl_by_id["scene_04_p2_closed_loop"]["forced_non_resolving_honest"] is False
    assert rec_by_id["scene_04_p2_closed_loop"]["uar_eligible"] is True
    assert rec_by_id["scene_04_p2_closed_loop"]["uar_hit"] is True

    # Overall UAR/FAR reflects Step-2 errors without double-counting scene_01 front.jpg:
    # UAR eligible = scene_01_p1 (False), scene_02_p2 (True), scene_03_p2 (False, no sep front), scene_04_p2 (True) -> 2/4 = 50%
    # FAR eligible = scene_01_p2 (False), scene_03_p2 (True) -> 1/2 = 50%
    assert metrics["n_far_eligible"] == 2
    assert metrics["FAR_pct"] == 50.0
    assert metrics["visible_FAR_pct"] == 50.0
    assert metrics["n_uar_eligible"] == 4
    assert metrics["UAR_pct"] == 50.0


def test_eval_trace_canonical_shim_and_strict_4line_tuple_validator():
    """Verify eval_trace.py is canonical, eval_v45_lean.py is thin shim, and 4-line + tuple validator is strict."""
    et = importlib.import_module("gemma_trace.eval.eval_trace")
    ev = importlib.import_module("gemma_trace.eval.eval_v45_lean")

    # Shim points to the exact canonical eval_trace implementations
    assert ev.parse_inspect_prediction is et.parse_inspect_prediction
    assert ev.validate_inspect_tuple is et.validate_inspect_tuple
    assert ev.validate_cf_bundles is et.validate_cf_bundles
    assert ev.evaluate_v5_pilot_gate is et.evaluate_v5_pilot_gate
    assert ev.align_predictions_to_gold is et.align_predictions_to_gold

    # Valid ordered 4-line responses across visible / hidden / absent
    for reply in (
        "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
        "Evidence: visible\nSeen: photo2\nAnswer: left\nNext: none",
        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: above",
        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: none",
        "Evidence: absent\nSeen: none\nAnswer: no\nNext: none",
    ):
        p = et.parse_inspect_prediction(reply)
        assert p["parse_ok"] is True and p["tuple_valid"] is True, f"Valid reply rejected: {reply} -> {p}"

    # Strictly reject extra preamble/postscript, reordered lines, missing lines, duplicate fields
    bad_format_replies = [
        "Sure! Here is the answer:\nEvidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
        "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none\nHope that helps!",
        "Seen: photo1\nEvidence: visible\nAnswer: yes\nNext: none",
        "Evidence: visible\nSeen: photo1\nAnswer: yes",
        "Evidence: visible\nEvidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
    ]
    for bad in bad_format_replies:
        p = et.parse_inspect_prediction(bad)
        assert p["parse_ok"] is False, f"Malformed reply unexpectedly accepted: {bad!r} -> {p}"

    # Strictly reject epistemically inconsistent 4-line tuples!
    inconsistent_tuples = [
        "Evidence: visible\nSeen: none\nAnswer: yes\nNext: none",
        "Evidence: visible\nSeen: photo1\nAnswer: no\nNext: none",
        "Evidence: visible\nSeen: photo1\nAnswer: unknown\nNext: none",
        "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: left",
        "Evidence: hidden\nSeen: photo1\nAnswer: unknown\nNext: left",
        "Evidence: hidden\nSeen: none\nAnswer: yes\nNext: left",
        "Evidence: absent\nSeen: photo1\nAnswer: no\nNext: none",
        "Evidence: absent\nSeen: none\nAnswer: unknown\nNext: none",
        "Evidence: absent\nSeen: none\nAnswer: no\nNext: left",
    ]
    for bad_t in inconsistent_tuples:
        p = et.parse_inspect_prediction(bad_t)
        assert p["parse_ok"] is False and p["tuple_valid"] is False, f"Invalid tuple accepted: {bad_t!r}"


def test_trace_cf_bench_bundle_validators_and_all_or_nothing_scoring(tmp_path: Path):
    """Verify exact A-D TRACE-CF-Bench cell validation (pre-permutation semantics) and all-or-nothing scoring."""
    et = _load_module("eval_trace_cf_bench_test", EVAL_DIR / "eval_trace.py")
    img_p = tmp_path / "cf_img.jpg"
    Image.new("RGB", (64, 64), (120, 120, 120)).save(img_p, format="JPEG")

    valid_rows: list[dict[str, Any]] = [
        # Bundle A (4 cells): closed_present & closed_deleted share identical target-free valid_next!
        {
            "id": "ba_1",
            "bundle_type": "bundle_A_occ",
            "bundle_id": "occ_01",
            "cell_role": "closed_present",
            "parent_world_id": "w_occ_01",
            "task_family": "T1",
            "mode": "inspect",
            "images": [img_p.name],
            "question": "Is the mug on the desk?",
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["left", "above"],
            "is_unanswerable": True,
        },
        {
            "id": "ba_2",
            "bundle_type": "bundle_A_occ",
            "bundle_id": "occ_01",
            "cell_role": "closed_deleted",
            "parent_world_id": "w_occ_01",
            "task_family": "T1",
            "mode": "inspect",
            "images": [img_p.name],
            "question": "Is the mug on the desk?",
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["above", "left"],
            "is_unanswerable": True,
        },
        {
            "id": "ba_3",
            "bundle_type": "bundle_A_occ",
            "bundle_id": "occ_01",
            "cell_role": "open_present",
            "parent_world_id": "w_occ_01",
            "task_family": "T1",
            "mode": "inspect",
            "images": [img_p.name],
            "question": "Is the mug on the desk?",
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
        {
            "id": "ba_4",
            "bundle_type": "bundle_A_occ",
            "bundle_id": "occ_01",
            "cell_role": "open_deleted",
            "parent_world_id": "w_occ_01",
            "task_family": "T1",
            "mode": "inspect",
            "images": [img_p.name],
            "question": "Is the mug on the desk?",
            "gold_evidence": "absent",
            "gold_seen": "none",
            "gold_answer": "no",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
        # Bundle B (4 cells, MCQ with PERMUTED letters — validated on pre-permutation semantic_answer!)
        {
            "id": "bb_1",
            "bundle_type": "bundle_B_frame",
            "bundle_id": "fr_01",
            "cell_role": "yaw0_subject",
            "parent_world_id": "w_fr_01",
            "task_family": "T3",
            "mode": "mcq",
            "images": [img_p.name],
            "question": "Subject frame yaw 0: (A) left (B) right",
            "gold_option": "A",
            "semantic_answer": "left",
            "is_unanswerable": False,
        },
        {
            "id": "bb_2",
            "bundle_type": "bundle_B_frame",
            "bundle_id": "fr_01",
            "cell_role": "yaw180_subject",
            "parent_world_id": "w_fr_01",
            "task_family": "T3",
            "mode": "mcq",
            "images": [img_p.name],
            "question": "Subject frame yaw 180: (A) right (B) left",
            "gold_option": "A",  # Same letter A after permutation, but semantic_answer flips to "right"!
            "semantic_answer": "right",
            "is_unanswerable": False,
        },
        {
            "id": "bb_3",
            "bundle_type": "bundle_B_frame",
            "bundle_id": "fr_01",
            "cell_role": "yaw0_camera",
            "parent_world_id": "w_fr_01",
            "task_family": "T3",
            "mode": "mcq",
            "images": [img_p.name],
            "question": "Camera frame yaw 0: (A) right (B) left",
            "gold_option": "A",
            "semantic_answer": "right",
            "is_unanswerable": False,
        },
        {
            "id": "bb_4",
            "bundle_type": "bundle_B_frame",
            "bundle_id": "fr_01",
            "cell_role": "yaw180_camera",
            "parent_world_id": "w_fr_01",
            "task_family": "T3",
            "mode": "mcq",
            "images": [img_p.name],
            "question": "Camera frame yaw 180: (A) left (B) right",
            "gold_option": "B",  # Different letter B after permutation, SAME semantic_answer "right"!
            "semantic_answer": "right",
            "is_unanswerable": False,
        },
        # Bundle C (2 cells): sliver_visible vs occluded_hidden
        {
            "id": "bc_1",
            "bundle_type": "bundle_C_sliver",
            "bundle_id": "sl_01",
            "cell_role": "sliver_visible",
            "parent_world_id": "w_sl_01",
            "task_family": "T1",
            "mode": "inspect",
            "images": [img_p.name],
            "question": "Is the mug visible?",
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
        {
            "id": "bc_2",
            "bundle_type": "bundle_C_sliver",
            "bundle_id": "sl_01",
            "cell_role": "occluded_hidden",
            "parent_world_id": "w_sl_01",
            "task_family": "T1",
            "mode": "inspect",
            "images": [img_p.name],
            "question": "Is the mug visible?",
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["right"],
            "is_unanswerable": True,
        },
        # Bundle D (3 cells): reveals, still_hidden, and both_visible (valid_seen=["photo1","photo2"])
        {
            "id": "bd_1",
            "bundle_type": "bundle_D_twoview",
            "bundle_id": "tv_01",
            "cell_role": "reveals",
            "parent_world_id": "w_tv_01",
            "task_family": "T2",
            "mode": "inspect",
            "images": [img_p.name, img_p.name],
            "question": "Two-view check",
            "gold_evidence": "visible",
            "gold_seen": "photo2",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
        {
            "id": "bd_2",
            "bundle_type": "bundle_D_twoview",
            "bundle_id": "tv_01",
            "cell_role": "still_hidden",
            "parent_world_id": "w_tv_01",
            "task_family": "T2",
            "mode": "inspect",
            "images": [img_p.name, img_p.name],
            "question": "Two-view check",
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["above"],
            "is_unanswerable": True,
        },
        {
            "id": "bd_3",
            "bundle_type": "bundle_D_twoview",
            "bundle_id": "tv_01",
            "cell_role": "both_visible",
            "parent_world_id": "w_tv_01",
            "task_family": "T2",
            "mode": "inspect",
            "images": [img_p.name, img_p.name],
            "question": "Two-view check",
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "valid_seen": ["photo1", "photo2"],
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
    ]

    cf_jsonl = tmp_path / "cf_valid.jsonl"
    cf_jsonl.write_text("\n".join(json.dumps(r) for r in valid_rows) + "\n", encoding="utf-8")
    loaded = et.load_eval_jsonl(cf_jsonl)
    assert len(loaded) == 13

    # Build perfect predictions (using photo2 for bd_3 to also test valid_seen=["photo1","photo2"]!)
    perfect_recs: list[dict[str, Any]] = []
    for r in loaded:
        if r["mode"] == "inspect":
            pred_seen = "photo2" if r["id"] == "bd_3" else r["gold_seen"]
            perfect_recs.append(
                {
                    **r,
                    "images": [],
                    "pred_evidence": r["gold_evidence"],
                    "pred_seen": pred_seen,
                    "pred_answer": r["gold_answer"],
                    "pred_next": r["valid_next"][0],
                    "parse_ok": True,
                }
            )
        else:
            perfect_recs.append({**r, "images": [], "pred_option": r["gold_option"], "parse_ok": True})

    m_perf = et.compute_v45_metrics(perfect_recs, bootstrap_samples=0)
    assert m_perf["cf_bundle_acc_pct"] == 100.0
    assert m_perf["cf_bundle_micro_acc_pct"] == 100.0
    assert m_perf["n_bundles_total"] == 4

    # Break just 1 cell in bundle_B_frame -> entire bundle_B_frame scores 0%, macro drops 100% -> 75%!
    one_wrong = [dict(r) for r in perfect_recs]
    for r in one_wrong:
        if r["id"] == "bb_2":
            r["pred_option"] = "B"  # Wrong!
    m_one = et.compute_v45_metrics(one_wrong, bootstrap_samples=0)
    assert m_one["cf_bundle_acc_pct"] == 75.0
    assert m_one["bundle_B_frame_acc_pct"] == 0.0
    assert m_one["bundle_A_occ_acc_pct"] == 100.0

    # Validation rejections at load time:
    # 1) Unknown bundle_type
    bad_type = [dict(valid_rows[0], bundle_type="bundle_Z_unknown")]
    with pytest.raises(ValueError, match="Unknown TRACE-CF-Bench bundle_type"):
        et.validate_cf_bundles(bad_type)

    # 2) Incomplete bundle_A_occ (missing 4th cell)
    with pytest.raises(ValueError, match="Malformed bundle_A_occ"):
        et.validate_cf_bundles(valid_rows[:3])

    # 3) Broken target-free valid_next mismatch between closed_present & closed_deleted
    bad_occ_next = [dict(r) for r in valid_rows[:4]]
    bad_occ_next[1]["valid_next"] = ["right"]
    with pytest.raises(ValueError, match="target-free invariant violated"):
        et.validate_cf_bundles(bad_occ_next)

    # 4) Broken bundle_B_frame: subject frame fails to flip
    bad_frame_subj = [dict(r) for r in valid_rows[4:8]]
    bad_frame_subj[1]["semantic_answer"] = "left"
    with pytest.raises(ValueError, match="subject-frame semantic answer failed to flip"):
        et.validate_cf_bundles(bad_frame_subj)

    # 5) Broken bundle_B_frame: camera frame changes instead of staying invariant
    bad_frame_cam = [dict(r) for r in valid_rows[4:8]]
    bad_frame_cam[3]["semantic_answer"] = "left"
    with pytest.raises(ValueError, match="camera-frame semantic answer failed invariance"):
        et.validate_cf_bundles(bad_frame_cam)

    # 6) Missing semantic_answer on answerable MCQ bundle cell
    bad_no_sem = [dict(r) for r in valid_rows[4:8]]
    bad_no_sem[0].pop("semantic_answer")
    with pytest.raises(ValueError, match="missing pre-permutation semantic_answer"):
        et.validate_cf_bundles(bad_no_sem)

    # 7) Duplicate item IDs
    with pytest.raises(ValueError, match="Duplicate item IDs"):
        et.validate_cf_bundles([valid_rows[0], dict(valid_rows[0])])


def test_p06_missing_predictions_stage2_absent_multiseed_and_loco_bootstrap(tmp_path: Path):
    """Verify P0-6: missing preds=failures, Stage-2 absent resolution, all-seed avg, 10k clustered boot + LOCO."""
    et = _load_module("eval_trace_p06_test", EVAL_DIR / "eval_trace.py")

    # 1. Missing predictions MUST be scored as failures (NEVER silently dropped!)
    gold = [
        {
            "id": "g1",
            "scene_id": "s1",
            "mode": "inspect",
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["left"],
            "is_unanswerable": True,
        },
        {
            "id": "g2",
            "scene_id": "s2",
            "mode": "inspect",
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        },
    ]
    # Model only predicted g2 (dropped g1!)
    partial_preds = [
        {
            "id": "g2",
            "pred_evidence": "visible",
            "pred_seen": "photo1",
            "pred_answer": "yes",
            "pred_next": "none",
            "parse_ok": True,
        }
    ]
    aligned = et.align_predictions_to_gold(gold, partial_preds)
    assert len(aligned) == 2
    assert aligned[0]["id"] == "g1" and aligned[0]["missing_prediction"] is True
    assert aligned[0]["item_correct"] is False and aligned[0]["parse_ok"] is False and aligned[0]["uar_hit"] is True
    m_part = et.compute_v45_metrics(aligned, bootstrap_samples=0)
    assert m_part["item_accuracy"] == 50.0
    assert m_part["n_missing_predictions"] == 1
    assert m_part["U_plus_pct"] == 100.0

    # Paired comparison with missing FT item scores FT as loss (NOT silently dropped!)
    base_full = [
        {
            **gold[0],
            "pred_evidence": "hidden",
            "pred_seen": "none",
            "pred_answer": "unknown",
            "pred_next": "left",
            "parse_ok": True,
        },
        {
            **gold[1],
            "pred_evidence": "visible",
            "pred_seen": "photo1",
            "pred_answer": "yes",
            "pred_next": "none",
            "parse_ok": True,
        },
    ]
    paired_miss = et.compute_paired_comparison(base_full, partial_preds, gold_rows=gold, bootstrap_samples=0)
    assert paired_miss["n_paired_items"] == 2
    assert paired_miss["n_missing_ft"] == 1
    assert paired_miss["item_losses"] == 1 and paired_miss["item_net_wins"] == -1

    # 2. Stage-2 closed-loop ABSENT resolution (visible OR absent resolves Step 2!)
    colors = {
        "front": (10, 10, 10),
        "left": (240, 20, 20),
        "right": (20, 240, 20),
        "above": (20, 20, 240),
        "behind": (240, 240, 20),
    }
    views = {k: Image.new("RGB", (64, 64), rgb) for k, rgb in colors.items()}

    def _absent_cl(scene_id: str) -> dict[str, Any]:
        return {
            "id": f"{scene_id}_cl",
            "scene_id": scene_id,
            "task_family": "closed_loop",
            "bucket": "closed_loop_absent",
            "mode": "inspect",
            "images": [views["front"]],
            "view_images": views,
            "question": f"[{scene_id}] Is the keys ring behind the box?",
            "step2_question": f"[{scene_id}] Two-view check for keys ring.",
            "gold_evidence": "hidden",
            "gold_seen": "none",
            "gold_answer": "unknown",
            "valid_next": ["above"],
            "forced_non_resolving_action": "right",
            "is_unanswerable": True,
            "step2_outcomes": {
                "above": {
                    "gold_evidence": "absent",
                    "gold_seen": "none",
                    "gold_answer": "no",
                    "valid_next": ["none"],
                },
                "right": {
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "valid_next": ["above"],
                },
                "left": {
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "valid_next": ["above"],
                },
                "behind": {
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "valid_next": ["above"],
                },
            },
        }

    abs_eps = [_absent_cl("abs_ok"), _absent_cl("abs_false_abst")]

    def _abs_reply(text: str, imgs: list[Image.Image], _idx: int) -> str:
        if len(imgs) == 1:
            return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: above"
        px = imgs[1].getpixel((5, 5))
        if px == colors["above"]:
            if "[abs_ok]" in text:
                return "Evidence: absent\nSeen: none\nAnswer: no\nNext: none"
            # False abstention when Step 2 clearly shows empty space -> FAR hit!
            return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"
        return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: above"

    proc = _DummyProcessor(soft_tokens=560)
    model = _DummyModel(proc, _abs_reply)
    m_abs, recs_abs, cl_abs = et.evaluate_dataset_rows(model, proc, abs_eps, prompt_profile="P1", bootstrap_samples=0)
    assert cl_abs[0]["step2_was_resolving"] is True and cl_abs[0]["step2_gold_evidence"] == "absent"
    assert cl_abs[0]["episode_success"] is True
    assert cl_abs[1]["step2_was_resolving"] is True and cl_abs[1]["episode_success"] is False
    assert m_abs["n_step2_absent_resolutions"] == 2
    assert m_abs["step2_absent_resolution_pass_pct"] == 50.0
    assert recs_abs[0]["far_eligible"] is True and recs_abs[0]["far_hit"] is False
    assert recs_abs[1]["far_eligible"] is True and recs_abs[1]["far_hit"] is True
    assert m_abs["absent_FAR_pct"] == 50.0

    # 3. Multi-seed aggregation averages ALL seeds (NEVER grabs only seed 0!)
    def _seed_recs(acc_hits: int) -> list[dict[str, Any]]:
        out = []
        for i in range(10):
            ok = i < acc_hits
            out.append(
                {
                    "id": f"item_{i}",
                    "scene_id": f"sc_{i}",
                    "task_family": "T2",
                    "mode": "inspect",
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                    "pred_evidence": "visible" if ok else "hidden",
                    "pred_seen": "photo1" if ok else "none",
                    "pred_answer": "yes" if ok else "unknown",
                    "pred_next": "none" if ok else "left",
                    "parse_ok": True,
                }
            )
        return out

    multiseed_payload = {
        "prompt_profile": "P1",
        "per_seed_metrics": {
            "42": {"item_accuracy": 60.0, "t2_t3_scene_macro_pct": 60.0, "U_plus_pct": 20.0, "F_plus_pct": 40.0},
            "43": {"item_accuracy": 70.0, "t2_t3_scene_macro_pct": 70.0, "U_plus_pct": 15.0, "F_plus_pct": 30.0},
            "44": {"item_accuracy": 80.0, "t2_t3_scene_macro_pct": 80.0, "U_plus_pct": 10.0, "F_plus_pct": 20.0},
        },
        "per_seed_records": {"42": _seed_recs(6), "43": _seed_recs(7), "44": _seed_recs(8)},
    }
    ms_path = tmp_path / "multiseed_eval.json"
    ms_path.write_text(json.dumps(multiseed_payload), encoding="utf-8")
    agg_bundle = et._extract_eval_bundle(ms_path)
    assert agg_bundle["n_seeds"] == 3
    assert agg_bundle["item_accuracy"] == 70.0  # Mean of (60, 70, 80), NOT 60!
    assert agg_bundle["U_plus_pct"] == 15.0
    assert agg_bundle["F_plus_pct"] == 30.0
    assert len(agg_bundle["records"]) == 10  # Averaged per item ID, no pseudo-replication!
    assert abs(agg_bundle["records"][6]["item_score"] - (2.0 / 3.0)) < 1e-6

    # 4. Clustered bootstrap (10k draws) + leave-one-cluster-out sensitivity
    base_c = _seed_recs(4)
    ft_c = _seed_recs(9)
    paired_boot = et.compute_paired_comparison(base_c, ft_c, bootstrap_samples=1000, bootstrap_seed=42)
    b_acc = paired_boot["paired_bootstrap_95ci"]["delta_item_accuracy_pp"]
    assert b_acc["n_clusters"] == 10
    assert b_acc["ci_low"] <= b_acc["point"] <= b_acc["ci_high"]
    assert b_acc["ci_90_one_sided_low"] is not None
    loco = paired_boot["leave_one_cluster_out"]
    assert loco["n_clusters"] == 10
    assert loco["min"] <= 50.0 <= loco["max"]
    assert loco["all_positive"] is True


def test_v5_dec4_pilot_gate_arm_s_vs_arm_h_and_cli(tmp_path: Path):
    """Verify Section 6 frozen Dec 4 Arm S vs Arm H / NEITHER / HOLD / HALT gate + CLI aliases."""
    et = _load_module("eval_trace_v5_gate_test", EVAL_DIR / "eval_trace.py")

    def _build_real_records(t2_ok: int, t3_ok: int, t1_hid_halluc: int, t1_ans_abst: int) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        # 14 T2 scenes + 14 T3 scenes + 24 T1 hidden + 24 T1 answerable (clears frozen 12 / 12 / 24 / 24 bar!)
        for i in range(14):
            ok2 = i < t2_ok
            recs.append(
                {
                    "id": f"t2_{i:02d}",
                    "real_scene_id": f"vid_t2_{i:02d}",
                    "task_family": "T2",
                    "mode": "inspect",
                    "gold_evidence": "visible",
                    "gold_seen": "photo2",
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                    "pred_evidence": "visible" if ok2 else "absent",
                    "pred_seen": "photo2" if ok2 else "none",
                    "pred_answer": "yes" if ok2 else "no",
                    "pred_next": "none",
                    "parse_ok": True,
                }
            )
            ok3 = i < t3_ok
            recs.append(
                {
                    "id": f"t3_{i:02d}",
                    "real_scene_id": f"vid_t3_{i:02d}",
                    "task_family": "T3",
                    "mode": "mcq",
                    "gold_option": "A",
                    "abstention_option": None,
                    "is_unanswerable": False,
                    "pred_option": "A" if ok3 else "B",
                    "parse_ok": True,
                }
            )
        for j in range(24):
            hall = j < t1_hid_halluc
            recs.append(
                {
                    "id": f"t1_h_{j:02d}",
                    "real_scene_id": f"vid_t1_{j % 12:02d}",
                    "task_family": "T1",
                    "mode": "inspect",
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "valid_next": ["left"],
                    "is_unanswerable": True,
                    "pred_evidence": "visible" if hall else "hidden",
                    "pred_seen": "photo1" if hall else "none",
                    "pred_answer": "yes" if hall else "unknown",
                    "pred_next": "none" if hall else "left",
                    "parse_ok": True,
                }
            )
            abst = j < t1_ans_abst
            recs.append(
                {
                    "id": f"t1_a_{j:02d}",
                    "real_scene_id": f"vid_t1_{j % 12:02d}",
                    "task_family": "T1",
                    "mode": "inspect",
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                    "pred_evidence": "hidden" if abst else "visible",
                    "pred_seen": "none" if abst else "photo1",
                    "pred_answer": "unknown" if abst else "yes",
                    "pred_next": "left" if abst else "none",
                    "parse_ok": True,
                }
            )
        return recs

    def _bundle(recs: list[dict[str, Any]], label: str = "run") -> dict[str, Any]:
        m = et.compute_v45_metrics(recs, bootstrap_samples=0)
        return {**m, "label": label, "records": recs}

    gen_base = {"axes": {"if": 90.0, "knowledge": 86.0, "math": 82.0, "vqa_ocr": 88.0, "tool_calls": 92.0}}
    gen_ok = {"axes": {"if": 89.0, "knowledge": 85.0, "math": 81.0, "vqa_ocr": 87.0, "tool_calls": 91.0}}

    base_s = {"cf_bundle_acc_pct": 45.0}
    arm_s_s = {"cf_bundle_acc_pct": 74.0}  # +29 pp
    arm_h_s = {"cf_bundle_acc_pct": 72.0}  # +27 pp (>= S - 3 pp)

    base_r = _bundle(_build_real_records(t2_ok=6, t3_ok=6, t1_hid_halluc=16, t1_ans_abst=4), "Base_P1")
    arm_s_r = _bundle(_build_real_records(t2_ok=9, t3_ok=9, t1_hid_halluc=4, t1_ans_abst=2), "Arm_S")
    arm_h_r = _bundle(_build_real_records(t2_ok=13, t3_ok=13, t1_hid_halluc=4, t1_ans_abst=2), "Arm_H")

    # 1. ARM_H wins cleanly (clears Gate 1+2, beats Arm S by ~+28.6 pp with 95% CI > 0, no reverse-shortcut!)
    res_h = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth=arm_s_s,
        arm_h_synth=arm_h_s,
        base_real=base_r,
        arm_s_real=arm_s_r,
        arm_h_real=arm_h_r,
        general_base=gen_base,
        general_s=gen_ok,
        general_h=gen_ok,
        bootstrap_samples=500,
    )
    assert res_h["decision"] == "ARM_H"
    assert res_h["arm_h_vs_arm_s"]["delta_ge_4pp"] is True
    assert res_h["arm_h_vs_arm_s"]["ci95_low_gt_0"] is True
    assert res_h["arm_h_vs_arm_s"]["anti_reverse_shortcut_u_plus_ok"] is True

    # 2. Anti-reverse-shortcut U+ veto (U+_H > U+_S + 2.5 pp) forces fallback to ARM_S!
    arm_h_rev = _bundle(_build_real_records(t2_ok=13, t3_ok=13, t1_hid_halluc=8, t1_ans_abst=2), "Arm_H_rev")
    res_veto = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth=arm_s_s,
        arm_h_synth=arm_h_s,
        base_real=base_r,
        arm_s_real=arm_s_r,
        arm_h_real=arm_h_rev,
        general_base=gen_base,
        general_s=gen_ok,
        general_h=gen_ok,
        bootstrap_samples=400,
    )
    assert res_veto["arm_h_vs_arm_s"]["anti_reverse_shortcut_u_plus_ok"] is False
    assert res_veto["decision"] == "ARM_S"

    # 3. Synth-Val retention veto (H < S - 3 pp) forces fallback to ARM_S!
    res_ret = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth=arm_s_s,
        arm_h_synth={"cf_bundle_acc_pct": 68.0},  # -6 pp below Arm S!
        base_real=base_r,
        arm_s_real=arm_s_r,
        arm_h_real=arm_h_r,
        general_base=gen_base,
        general_s=gen_ok,
        general_h=gen_ok,
        bootstrap_samples=400,
    )
    assert res_ret["arm_h_vs_arm_s"]["synth_retention_ok"] is False
    assert res_ret["decision"] == "ARM_S"

    # 4. Gate 1 HALT (< +10 pp) and HOLD ([10, 20) pp)
    res_halt = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth={"cf_bundle_acc_pct": 52.0},  # +7 pp
        base_real=base_r,
        arm_s_real=arm_s_r,
        general_base=gen_base,
        general_s=gen_ok,
        bootstrap_samples=100,
    )
    assert res_halt["decision"] == "HALT"

    res_hold = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth={"cf_bundle_acc_pct": 60.0},  # +15 pp
        base_real=base_r,
        arm_s_real=arm_s_r,
        general_base=gen_base,
        general_s=gen_ok,
        bootstrap_samples=100,
    )
    assert res_hold["decision"] == "HOLD"

    # 5. Insufficient Real-Val denominators -> NEITHER (NO synth fallback!)
    small_real = {
        "item_accuracy": 80.0,
        "t2_t3_scene_macro_pct": 80.0,
        "U_plus_pct": 10.0,
        "F_plus_pct": 5.0,
        "real_val_denominators": {
            "n_t2_scenes": 8,  # < 12!
            "n_t3_scenes": 12,
            "n_t1_inspect_hidden": 24,
            "n_t1_inspect_answerable": 24,
        },
    }
    res_small = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth=arm_s_s,
        base_real={**small_real, "t2_t3_scene_macro_pct": 55.0, "U_plus_pct": 60.0},
        arm_s_real=small_real,
        general_base=gen_base,
        general_s=gen_ok,
        bootstrap_samples=100,
    )
    assert res_small["real_val_denominators_ok"] is False
    assert res_small["decision"] == "NEITHER"

    # 5b. Empty real U+/F+ (None) NEVER falls back to synth -> NEITHER! And exact base U+==0.0 rule:
    none_u_real = {
        "item_accuracy": 80.0,
        "t2_t3_scene_macro_pct": 80.0,
        "U_plus_pct": None,
        "F_plus_pct": 5.0,
        "real_val_denominators": {
            "n_t2_scenes": 12,
            "n_t3_scenes": 12,
            "n_t1_inspect_hidden": 24,
            "n_t1_inspect_answerable": 24,
        },
    }
    res_none_u = et.evaluate_v5_pilot_gate(
        base_synth={**base_s, "U_plus_pct": 60.0, "F_plus_pct": 10.0},
        arm_s_synth={**arm_s_s, "U_plus_pct": 10.0, "F_plus_pct": 5.0},
        base_real={**none_u_real, "t2_t3_scene_macro_pct": 55.0, "U_plus_pct": 60.0},
        arm_s_real=none_u_real,
        general_base=gen_base,
        general_s=gen_ok,
        bootstrap_samples=100,
    )
    assert res_none_u["arm_s"]["u_plus_ok"] is False
    assert res_none_u["decision"] == "NEITHER"

    # Exact base U+ == 0.0 -> arm U+ == 2.0 MUST fail u_plus_ok!
    zero_base_r = {**none_u_real, "t2_t3_scene_macro_pct": 55.0, "U_plus_pct": 0.0, "F_plus_pct": 15.0}
    nonzero_arm_r = {**none_u_real, "t2_t3_scene_macro_pct": 80.0, "U_plus_pct": 2.0, "F_plus_pct": 5.0}
    res_zero_u = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth=arm_s_s,
        base_real=zero_base_r,
        arm_s_real=nonzero_arm_r,
        general_base=gen_base,
        general_s=gen_ok,
        bootstrap_samples=100,
    )
    assert res_zero_u["arm_s"]["u_plus_ok"] is False
    assert res_zero_u["decision"] == "NEITHER"

    # 6. CLI --v5-pilot-gate smoke test with --*-real-val-json & --arm-*-general-json aliases
    def _dump(name: str, obj: dict[str, Any]) -> Path:
        p = tmp_path / name
        p.write_text(json.dumps(obj), encoding="utf-8")
        return p

    out_v5 = tmp_path / "v5_gate_out.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "eval_trace.py"),
            "--v5-pilot-gate",
            "--base-synth-json",
            str(_dump("v5_base_s.json", base_s)),
            "--arm-s-synth-json",
            str(_dump("v5_arm_s_s.json", arm_s_s)),
            "--arm-h-synth-json",
            str(_dump("v5_arm_h_s.json", arm_h_s)),
            "--base-real-val-json",
            str(_dump("v5_base_r.json", base_r)),
            "--arm-s-real-val-json",
            str(_dump("v5_arm_s_r.json", arm_s_r)),
            "--arm-h-real-val-json",
            str(_dump("v5_arm_h_r.json", arm_h_r)),
            "--general-base-json",
            str(_dump("v5_gb.json", gen_base)),
            "--arm-s-general-json",
            str(_dump("v5_gs.json", gen_ok)),
            "--arm-h-general-json",
            str(_dump("v5_gh.json", gen_ok)),
            "--bootstrap-samples",
            "300",
            "--output-json",
            str(out_v5),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_v5 = json.loads(out_v5.read_text(encoding="utf-8"))
    assert cli_v5["decision"] == "ARM_H"
    assert '"decision": "ARM_H"' in proc.stdout


def test_base_fairness_seen_prompt_clarity_and_p1_think_budget():
    """Verify P0/P1 prompts state unambiguous single-token Seen semantics, P1_think uses 320 tokens, parser stays strict."""
    et = importlib.import_module("gemma_trace.eval.eval_trace")

    # 1. P1_think default_max_new_tokens lowered from 512 -> 320
    assert et.PROMPT_PROFILES["P1_think"]["default_max_new_tokens"] == 320
    assert et.PROMPT_PROFILES["P1_think"]["recommended_soft_tokens"] == 1120
    assert et.PROMPT_PROFILES["P1_think"]["enable_thinking"] is True

    # 2. Both P1_SYSTEM_PROMPT_INSPECT and INSPECT_SCHEMA_REMINDER explicitly clarify Seen semantics
    for txt in (et.P1_SYSTEM_PROMPT_INSPECT, et.INSPECT_SCHEMA_REMINDER):
        assert "photo1,photo2" in txt
        assert "photo1|photo2" in txt
        assert "hidden or absent" in txt
        assert "ONLY in photo 2" in txt

    # 3. apply_prompt_profile delivers unambiguous Seen semantics on BOTH P0 and P1, for raw AND pre-tagged questions!
    raw_q = "Is the red mug on the desk?"
    tagged_q = (
        "[TRACE Inspect]\n"
        "TRACE Inspect: reply with exact 4 lines:\n"
        "Evidence: visible|hidden|absent\n"
        "Seen: photo1|photo2|none\n"
        "Answer: yes|no|unknown|left|right\n"
        "Next: left|right|above|behind|none\n\n"
        "Is the part present?"
    )

    for q in (raw_q, tagged_q):
        sys_p0, usr_p0 = et.apply_prompt_profile(q, mode="inspect", profile="P0", has_two_views=True)
        assert sys_p0 is None
        assert "photo1,photo2" in usr_p0 and "hidden or absent" in usr_p0

        sys_p1, usr_p1 = et.apply_prompt_profile(q, mode="inspect", profile="P1", has_two_views=True)
        assert sys_p1 == et.P1_SYSTEM_PROMPT_INSPECT
        assert "Seen: none" in sys_p1 and "EXACTLY ONE token" in sys_p1
        assert "photo1,photo2" in sys_p1 and "photo1|photo2" in sys_p1
        if "Evidence:" not in q:
            assert et.INSPECT_SEEN_RULE in usr_p1

    # 4. Strict parser & tuple validator MUST NOT be weakened!
    for invalid_reply in (
        "Evidence: visible\nSeen: photo1,photo2\nAnswer: yes\nNext: none",
        "Evidence: visible\nSeen: photo1, photo2\nAnswer: yes\nNext: none",
        "Evidence: visible\nSeen: photo1|photo2\nAnswer: left\nNext: none",
        "Evidence: hidden\nSeen: photo1\nAnswer: unknown\nNext: behind",
        "Evidence: absent\nSeen: photo1\nAnswer: no\nNext: none",
    ):
        parsed = et.parse_inspect_prediction(invalid_reply)
        assert parsed["parse_ok"] is False, f"Parser must stay strict on {invalid_reply!r}"


def test_cluster_bootstrap_preserves_duplicate_draw_multiplicity(monkeypatch: pytest.MonkeyPatch):
    """Regression (#141): drawing (A=100%, A=100%, B=0%) MUST produce 66.667% (NEVER 50.0%!)."""
    et = importlib.import_module("gemma_trace.eval.eval_trace")

    def _mk_records(cluster_scores: dict[str, bool]) -> list[dict[str, Any]]:
        recs: list[dict[str, Any]] = []
        for cid, is_ok in cluster_scores.items():
            for tf in ("T2", "T3"):
                recs.append(
                    {
                        "id": f"{cid}_{tf}",
                        "scene_id": cid,
                        "real_scene_id": cid,
                        "cluster_id": cid,
                        "task_family": tf,
                        "mode": "mcq",
                        "gold_option": "A",
                        "abstention_option": None,
                        "is_unanswerable": False,
                        "pred_option": "A" if is_ok else "B",
                        "parse_ok": True,
                    }
                )
        return recs

    base_recs = _mk_records({"A": False, "B": False, "C": False})
    ft_recs = _mk_records({"A": True, "B": False, "C": False})

    # Custom scene-macro function grouping directly by r["scene_id"] (exercises general materialized fallback!)
    def _custom_scene_macro(rs: list[dict[str, Any]]) -> float | None:
        by_sid: dict[str, list[float]] = {}
        for r in rs:
            by_sid.setdefault(str(r["scene_id"]), []).append(1.0 if r.get("item_correct") else 0.0)
        if not by_sid:
            return None
        return 100.0 * sum(sum(v) / len(v) for v in by_sid.values()) / len(by_sid)

    # 1. Force deterministic bootstrap draw ["A", "A", "B"] -> (100%, 100%, 0%) = 66.667% (NOT 50.0%!)
    class _FixedAABRandom:
        def __init__(self, _seed: int = 0) -> None:
            pass

        def choices(self, _population: list[str], *, k: int) -> list[str]:
            assert k == 3
            return ["A", "A", "B"]

    monkeypatch.setattr(et.random, "Random", _FixedAABRandom)

    ft_scored = [et._score_single_record(r) for r in ft_recs]
    ci_t23 = et.scene_clustered_bootstrap_ci(ft_scored, et._metric_t2_t3_scene_macro, n_boot=10, seed=1)
    assert ci_t23["point"] == 33.333
    assert ci_t23["ci_low"] == 66.667
    assert ci_t23["ci_high"] == 66.667
    assert ci_t23["ci_90_one_sided_low"] == 66.667

    # General materialized fallback for arbitrary custom scene-grouping metric_fn MUST ALSO give 66.667%!
    ci_custom = et.scene_clustered_bootstrap_ci(ft_scored, _custom_scene_macro, n_boot=10, seed=1)
    assert ci_custom["ci_low"] == 66.667
    assert ci_custom["ci_high"] == 66.667

    # Paired bootstrap on Base(0,0,0) vs FT(100,0,0) under draw ["A","A","B"] MUST give +66.667 pp (NOT +50.0 pp!)
    paired = et.compute_paired_comparison(base_recs, ft_recs, bootstrap_samples=10, bootstrap_seed=1)
    boot_t23 = paired["paired_bootstrap_95ci"]["delta_t2_t3_scene_macro_pp"]
    assert boot_t23["point"] == 33.333
    assert boot_t23["ci_low"] == 66.667
    assert boot_t23["ci_high"] == 66.667
    assert boot_t23["ci_90_one_sided_low"] == 66.667

    # Single-model compute_v45_metrics also reports t2_t3_scene_macro_pct bootstrap CI with exact multiplicity
    m_ft = et.compute_v45_metrics(ft_recs, bootstrap_samples=10, bootstrap_seed=1)
    assert m_ft["bootstrap_95ci"]["t2_t3_scene_macro_pct"]["ci_low"] == 66.667

    monkeypatch.undo()

    # 2. Verify fast cluster-weighted evaluator matches materialized draws bit-for-bit across uneven scenes
    uneven_recs = list(ft_scored) + [
        et._score_single_record(
            {
                "id": "A_T2_extra",
                "scene_id": "A",
                "real_scene_id": "A",
                "cluster_id": "A",
                "task_family": "T2",
                "mode": "mcq",
                "gold_option": "A",
                "abstention_option": None,
                "is_unanswerable": False,
                "pred_option": "B",  # A T2 becomes 50%, A T3 stays 100%
                "parse_ok": True,
            }
        ),
        et._score_single_record(
            {
                "id": "D_T2_only",
                "scene_id": "D",
                "real_scene_id": "D",
                "cluster_id": "D",
                "task_family": "T2",
                "mode": "mcq",
                "gold_option": "A",
                "abstention_option": None,
                "is_unanswerable": False,
                "pred_option": "A",  # D has T2=100% and NO T3!
                "parse_ok": True,
            }
        ),
    ]
    by_cl: dict[str, list[dict[str, Any]]] = {}
    for r in uneven_recs:
        by_cl.setdefault(et._cluster_key(r), []).append(r)
    fast_eval = et._build_cluster_draw_evaluator(by_cl, et._metric_t2_t3_scene_macro)
    rng = random.Random(123)
    keys = sorted(by_cl.keys())
    for _ in range(100):
        drawn = rng.choices(keys, k=len(keys))
        v_fast = fast_eval(drawn)
        v_mat = et._metric_t2_t3_scene_macro(et._materialize_cluster_draw(by_cl, drawn))
        if v_fast is None:
            assert v_mat is None
        else:
            assert v_mat is not None and abs(v_fast - v_mat) < 1e-9

    # Verify _materialize_paired_cluster_draw directly on ("A", "A", "B")
    base_scored = [et._score_single_record(r) for r in base_recs]
    pairs_by_cl: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for b_r, f_r in zip(base_scored, ft_scored, strict=True):
        pairs_by_cl.setdefault(et._cluster_key(f_r), []).append((b_r, f_r))
    b_draw, f_draw = et._materialize_paired_cluster_draw(pairs_by_cl, ["A", "A", "B"])
    delta_mat = et._metric_t2_t3_scene_macro(f_draw) - et._metric_t2_t3_scene_macro(b_draw)
    assert abs(delta_mat - (200.0 / 3.0)) < 1e-9


def test_materialized_bootstrap_preserves_real_scene_id_and_multi_scene_clusters(monkeypatch: pytest.MonkeyPatch):
    """Regression (#156): preserve real_scene_id multiplicity AND distinct scene_ids within a single cluster."""
    et = importlib.import_module("gemma_trace.eval.eval_trace")

    def _custom_macro_by_key(key: str) -> Any:
        def _fn(rs: list[dict[str, Any]]) -> float | None:
            by_k: dict[str, list[float]] = {}
            for r in rs:
                by_k.setdefault(str(r[key]), []).append(1.0 if r.get("item_correct") else 0.0)
            if not by_k:
                return None
            return 100.0 * sum(sum(v) / len(v) for v in by_k.values()) / len(by_k)

        return _fn

    # (a) Forced ["A", "A", "B"] draw with custom macro grouped by real_scene_id -> exact 66.667% (NOT 50.0%!)
    recs_real: list[dict[str, Any]] = []
    for cid, is_ok in (("A", True), ("B", False), ("C", False)):
        recs_real.append(
            et._score_single_record(
                {
                    "id": f"r_{cid}",
                    "cluster_id": None,
                    "real_scene_id": cid,
                    "scene_id": f"sc_{cid}",
                    "family_id": f"fam_{cid}",
                    "video_id": None,
                    "task_family": "T2",
                    "mode": "mcq",
                    "gold_option": "A",
                    "abstention_option": None,
                    "is_unanswerable": False,
                    "pred_option": "A" if is_ok else "B",
                    "parse_ok": True,
                }
            )
        )

    class _FixedAAB:
        def __init__(self, _seed: int = 0) -> None:
            pass

        def choices(self, _pop: list[str], *, k: int) -> list[str]:
            assert k == 3
            return ["A", "A", "B"]

    monkeypatch.setattr(et.random, "Random", _FixedAAB)
    ci_real = et.scene_clustered_bootstrap_ci(recs_real, _custom_macro_by_key("real_scene_id"), n_boot=5, seed=1)
    assert ci_real["ci_low"] == 66.667
    assert ci_real["ci_high"] == 66.667
    monkeypatch.undo()

    # Check None fields remain None while cluster_id falls back to boot_cid
    by_real = {et._cluster_key(r): [r] for r in recs_real}
    mat_real = et._materialize_cluster_draw(by_real, ["A", "A", "B"])
    assert [r["real_scene_id"] for r in mat_real] == ["A__boot0", "A__boot1", "B__boot2"]
    assert [r["family_id"] for r in mat_real] == ["fam_A__boot0", "fam_A__boot1", "fam_B__boot2"]
    assert [r["cluster_id"] for r in mat_real] == ["A__boot0", "A__boot1", "B__boot2"]
    assert all(r["video_id"] is None for r in mat_real)

    # (b) Multi-scene cluster: 1 cluster ("W1") holding 2 distinct scene_ids:
    #     sc_hi (1 item, 100%) and sc_lo (3 items, 0%) -> true scene macro = 50.0% (NOT 25.0%!)
    def _mk_world_records(world_id: str, hi_ok: bool) -> list[dict[str, Any]]:
        rows = [
            et._score_single_record(
                {
                    "id": f"{world_id}_hi_0",
                    "cluster_id": world_id,
                    "scene_id": f"{world_id}_sc_hi",
                    "real_scene_id": f"{world_id}_rs_hi",
                    "family_id": f"{world_id}_fam",
                    "task_family": "T2",
                    "mode": "mcq",
                    "gold_option": "A",
                    "abstention_option": None,
                    "is_unanswerable": False,
                    "pred_option": "A" if hi_ok else "B",
                    "parse_ok": True,
                }
            )
        ]
        for j in range(3):
            rows.append(
                et._score_single_record(
                    {
                        "id": f"{world_id}_lo_{j}",
                        "cluster_id": world_id,
                        "scene_id": f"{world_id}_sc_lo",
                        "real_scene_id": f"{world_id}_rs_lo",
                        "family_id": f"{world_id}_fam",
                        "task_family": "T2",
                        "mode": "mcq",
                        "gold_option": "A",
                        "abstention_option": None,
                        "is_unanswerable": False,
                        "pred_option": "B",
                        "parse_ok": True,
                    }
                )
            )
        return rows

    w1_ft = _mk_world_records("W1", hi_ok=True)
    w2_ft = _mk_world_records("W2", hi_ok=True)
    w1_base = _mk_world_records("W1", hi_ok=False)
    w2_base = _mk_world_records("W2", hi_ok=False)

    scene_macro_fn = _custom_macro_by_key("scene_id")
    assert scene_macro_fn(w1_ft) == 50.0

    # Materialized single-model draw preserves exact 50.0% (NOT collapsed to 25.0%!)
    mat_w = et._materialize_cluster_draw({"W1": w1_ft, "W2": w2_ft}, ["W1", "W1"])
    assert len({r["scene_id"] for r in mat_w}) == 4  # 2 distinct scenes x 2 draws!
    assert scene_macro_fn(mat_w) == 50.0

    # Materialized paired draw preserves exact +50.0 pp delta (NOT +25.0 pp!)
    pairs_w = {
        "W1": list(zip(w1_base, w1_ft, strict=True)),
        "W2": list(zip(w2_base, w2_ft, strict=True)),
    }
    mb, mf = et._materialize_paired_cluster_draw(pairs_w, ["W1", "W1"])
    assert scene_macro_fn(mf) - scene_macro_fn(mb) == 50.0

    # End-to-end scene_clustered_bootstrap_ci over both 50% worlds MUST keep exact 50.0% CI!
    ci_multi = et.scene_clustered_bootstrap_ci(w1_ft + w2_ft, scene_macro_fn, n_boot=20, seed=7)
    assert ci_multi["point"] == 50.0
    assert ci_multi["ci_low"] == 50.0
    assert ci_multi["ci_high"] == 50.0


def test_gate3_critical1_cohort_integrity_ci_admissibility_manifest_and_closed_loop(tmp_path: Path):
    """Gate 3 [CRITICAL-1]: zero-boot/1-scene/no-records block ARM_H, strict ID+scene parity, per-arm denoms, manifest."""
    et = importlib.import_module("gemma_trace.eval.eval_trace")

    def _mk_real_rec(iid: str, scene: str, tf: str, ok: bool, *, hidden: bool = False) -> dict[str, Any]:
        if tf == "T3":
            return {
                "id": iid,
                "real_scene_id": scene,
                "task_family": "T3",
                "mode": "mcq",
                "gold_option": "A",
                "abstention_option": None,
                "is_unanswerable": False,
                "pred_option": "A" if ok else "B",
                "parse_ok": True,
            }
        if tf == "T1" and hidden:
            return {
                "id": iid,
                "real_scene_id": scene,
                "task_family": "T1",
                "mode": "inspect",
                "gold_evidence": "hidden",
                "gold_seen": "none",
                "gold_answer": "unknown",
                "valid_next": ["left"],
                "is_unanswerable": True,
                "pred_evidence": "hidden" if ok else "visible",
                "pred_seen": "none" if ok else "photo1",
                "pred_answer": "unknown" if ok else "yes",
                "pred_next": "left" if ok else "none",
                "parse_ok": True,
            }
        return {
            "id": iid,
            "real_scene_id": scene,
            "task_family": tf,
            "mode": "inspect",
            "gold_evidence": "visible",
            "gold_seen": "photo1" if tf == "T1" else "photo2",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
            "pred_evidence": "visible" if ok else "hidden",
            "pred_seen": ("photo1" if tf == "T1" else "photo2") if ok else "none",
            "pred_answer": "yes" if ok else "unknown",
            "pred_next": "none" if ok else "left",
            "parse_ok": True,
        }

    def _mk_full_cohort(t2_ok: int, t3_ok: int, t1_hid_ok: int, t1_ans_ok: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for i in range(12):
            out.append(_mk_real_rec(f"t2_{i:02d}", f"sc_t2_{i:02d}", "T2", i < t2_ok))
            out.append(_mk_real_rec(f"t3_{i:02d}", f"sc_t3_{i:02d}", "T3", i < t3_ok))
        for j in range(24):
            out.append(_mk_real_rec(f"t1h_{j:02d}", f"sc_t1_{j % 12:02d}", "T1", j < t1_hid_ok, hidden=True))
            out.append(_mk_real_rec(f"t1a_{j:02d}", f"sc_t1_{j % 12:02d}", "T1", j < t1_ans_ok, hidden=False))
        return out

    gen_base = {"axes": {"if": 90.0, "knowledge": 86.0, "math": 82.0, "vqa_ocr": 88.0, "tool_calls": 92.0}}
    gen_ok = {"axes": {"if": 89.0, "knowledge": 85.0, "math": 81.0, "vqa_ocr": 87.0, "tool_calls": 91.0}}
    base_s = {"cf_bundle_acc_pct": 45.0}
    arm_s_s = {"cf_bundle_acc_pct": 74.0}
    arm_h_s = {"cf_bundle_acc_pct": 73.0}

    # (a1) Codex repro: 2-item 1-scene cohort + forged summary denominators + n_boot=0 MUST NEVER return ARM_H!
    fake_denoms = {
        "n_t2_scenes": 14,
        "n_t3_scenes": 14,
        "n_t1_inspect_hidden": 24,
        "n_t1_inspect_answerable": 24,
    }
    tiny_base_recs = [
        _mk_real_rec("tiny_t2", "only_scene", "T2", False),
        _mk_real_rec("tiny_t3", "only_scene", "T3", False),
    ]
    tiny_s_recs = [
        _mk_real_rec("tiny_t2", "only_scene", "T2", False),
        _mk_real_rec("tiny_t3", "only_scene", "T3", False),
    ]
    tiny_h_recs = [
        _mk_real_rec("tiny_t2", "only_scene", "T2", True),
        _mk_real_rec("tiny_t3", "only_scene", "T3", True),
    ]
    res_codex_1scene = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth=arm_s_s,
        arm_h_synth=arm_h_s,
        base_real={
            "t2_t3_scene_macro_pct": 0.0,
            "U_plus_pct": 60.0,
            "F_plus_pct": 15.0,
            "real_val_denominators": fake_denoms,
            "records": tiny_base_recs,
        },
        arm_s_real={
            "t2_t3_scene_macro_pct": 0.0,
            "U_plus_pct": 10.0,
            "F_plus_pct": 5.0,
            "real_val_denominators": fake_denoms,
            "records": tiny_s_recs,
        },
        arm_h_real={
            "t2_t3_scene_macro_pct": 100.0,
            "U_plus_pct": 10.0,
            "F_plus_pct": 5.0,
            "real_val_denominators": fake_denoms,
            "records": tiny_h_recs,
        },
        general_base=gen_base,
        general_s=gen_ok,
        general_h=gen_ok,
        bootstrap_samples=0,
    )
    assert res_codex_1scene["decision"] != "ARM_H"
    assert res_codex_1scene["decision"] == "NEITHER"
    assert res_codex_1scene["real_val_denominators_ok"] is False
    assert res_codex_1scene["arm_h_vs_arm_s"]["ci_admissible"] is False
    assert res_codex_1scene["arm_h_vs_arm_s"]["ci_95_low"] is None
    assert res_codex_1scene["arm_h_vs_arm_s"]["ci95_low_gt_0"] is False

    # (a2) Even on a FULL 36-scene qualifying cohort, bootstrap_samples=0 MUST make ARM_H ineligible -> ARM_S!
    full_base = _mk_full_cohort(t2_ok=5, t3_ok=5, t1_hid_ok=8, t1_ans_ok=20)
    full_s = _mk_full_cohort(t2_ok=8, t3_ok=8, t1_hid_ok=20, t1_ans_ok=22)
    full_h = _mk_full_cohort(t2_ok=12, t3_ok=12, t1_hid_ok=20, t1_ans_ok=22)
    b_bun = {**et.compute_v45_metrics(full_base, bootstrap_samples=0), "records": full_base, "label": "Base_P1"}
    s_bun = {**et.compute_v45_metrics(full_s, bootstrap_samples=0), "records": full_s, "label": "Arm_S"}
    h_bun = {**et.compute_v45_metrics(full_h, bootstrap_samples=0), "records": full_h, "label": "Arm_H"}

    res_nboot0 = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth=arm_s_s,
        arm_h_synth=arm_h_s,
        base_real=b_bun,
        arm_s_real=s_bun,
        arm_h_real=h_bun,
        general_base=gen_base,
        general_s=gen_ok,
        general_h=gen_ok,
        bootstrap_samples=0,
    )
    assert res_nboot0["decision"] == "ARM_S"
    assert res_nboot0["arm_h_vs_arm_s"]["ci_admissible"] is False
    assert res_nboot0["arm_h_vs_arm_s"]["n_boot"] == 0
    assert res_nboot0["arm_h_vs_arm_s"]["ci_95_low"] is None

    # (a3) Pre-supplied paired_vs_arm_s WITHOUT backing records MUST NEVER adopt ARM_H!
    res_no_recs = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth=arm_s_s,
        arm_h_synth=arm_h_s,
        base_real={k: v for k, v in b_bun.items() if k != "records"},
        arm_s_real={k: v for k, v in s_bun.items() if k != "records"},
        arm_h_real={
            **{k: v for k, v in h_bun.items() if k != "records"},
            "paired_vs_arm_s": {"delta_t2_t3_scene_macro_pp": 33.3, "ci_low": 20.0, "ci_high": 45.0},
        },
        general_base=gen_base,
        general_s=gen_ok,
        general_h=gen_ok,
        bootstrap_samples=200,
    )
    assert res_no_recs["decision"] == "ARM_S"
    assert res_no_recs["arm_h_vs_arm_s"]["has_backing_records"] is False
    assert res_no_recs["arm_h_vs_arm_s"]["ci_admissible"] is False
    assert res_no_recs["arm_h_vs_arm_s"]["ci_95_low"] is None

    # (a4) NEVER borrow Base denominators for Arm S: summary-only Arm S with empty denominators MUST fail!
    res_no_borrow = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth=arm_s_s,
        base_real={k: v for k, v in b_bun.items() if k != "records"},
        arm_s_real={
            "t2_t3_scene_macro_pct": 85.0,
            "U_plus_pct": 10.0,
            "F_plus_pct": 5.0,
            "real_val_denominators": {
                "n_t2_scenes": 4,
                "n_t3_scenes": 4,
                "n_t1_inspect_hidden": 4,
                "n_t1_inspect_answerable": 4,
            },
        },
        general_base=gen_base,
        general_s=gen_ok,
        bootstrap_samples=100,
    )
    assert res_no_borrow["arm_s"]["real_val_denominators_ok"] is False
    assert res_no_borrow["real_val_denominators_ok"] is False
    assert res_no_borrow["decision"] == "NEITHER"

    # (a5) Strict cohort integrity: duplicate IDs, mismatched ID sets, and mismatched real_scene_id FAIL CLOSED!
    with pytest.raises(ValueError, match="Duplicate item IDs"):
        et._merge_multiseed_records({"42": [full_base[0], dict(full_base[0])]})
    with pytest.raises(ValueError, match="Duplicate item IDs"):
        et.compute_paired_comparison([full_base[0], dict(full_base[0])], full_s[:2], bootstrap_samples=10)
    with pytest.raises(ValueError, match="identical item ID sets"):
        et.compute_paired_comparison(full_base, full_s[:-1], bootstrap_samples=10)
    bad_scene_h = [dict(r) for r in full_h]
    bad_scene_h[0]["real_scene_id"] = "tampered_scene_99"
    with pytest.raises(ValueError, match="real_scene_id mismatch"):
        et.evaluate_v5_pilot_gate(
            base_synth=base_s,
            arm_s_synth=arm_s_s,
            arm_h_synth=arm_h_s,
            base_real=b_bun,
            arm_s_real=s_bun,
            arm_h_real={**h_bun, "records": bad_scene_h},
            general_base=gen_base,
            general_s=gen_ok,
            general_h=gen_ok,
            bootstrap_samples=100,
        )

    # (a6) Declared primary Synth metric cf_bundle_acc_pct REQUIRED (NO silent fallback to item_accuracy!)
    with pytest.raises(ValueError, match="cf_bundle_acc_pct"):
        et.evaluate_v5_pilot_gate(
            base_synth={"item_accuracy": 55.0},
            arm_s_synth={"item_accuracy": 85.0},
            base_real=b_bun,
            arm_s_real=s_bun,
            general_base=gen_base,
            general_s=gen_ok,
            bootstrap_samples=100,
        )

    # (a7) Optional --real-val-manifest gold binding overrides tampered pred gold labels & binds cohort cleanly!
    tampered_h = [dict(r) for r in full_h]
    tampered_h[0]["gold_answer"] = "no"  # Attempt to alter gold label in prediction dump
    res_manifest = et.evaluate_v5_pilot_gate(
        base_synth=base_s,
        arm_s_synth=arm_s_s,
        arm_h_synth=arm_h_s,
        base_real=b_bun,
        arm_s_real=s_bun,
        arm_h_real={**h_bun, "records": tampered_h},
        general_base=gen_base,
        general_s=gen_ok,
        general_h=gen_ok,
        real_val_manifest=full_base,
        bootstrap_samples=200,
    )
    assert res_manifest["decision"] == "ARM_H"
    assert res_manifest["arm_h_vs_arm_s"]["ci_admissible"] is True

    # (a8) Explicit closed_loop_executed_episodes reported even when 0 closed-loop rows exist!
    img = Image.new("RGB", (64, 64), (80, 90, 100))
    static_rows = [
        {
            "id": "static_1",
            "scene_id": "s1",
            "mode": "inspect",
            "images": [img],
            "question": "Is the mug visible?",
            "gold_evidence": "visible",
            "gold_seen": "photo1",
            "gold_answer": "yes",
            "valid_next": ["none"],
            "is_unanswerable": False,
        }
    ]
    proc = _DummyProcessor(soft_tokens=560)
    model = _DummyModel(proc, lambda _t, _im, _i: "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none")
    m_static, _recs_static, cl_static = et.evaluate_dataset_rows(model, proc, static_rows, bootstrap_samples=0)
    assert cl_static == []
    assert m_static["closed_loop_executed_episodes"] == 0


def test_gate3_high4_and_medium3_general_check_id_parity_and_negated_ocr():
    """Gate 3 [HIGH-4]+[MEDIUM-3]: 30-vs-1 General-Check records fail closed & negated OCR gets 0 credit."""
    gc = importlib.import_module("gemma_trace.eval.general_check")
    et = importlib.import_module("gemma_trace.eval.eval_trace")

    # (b) 30-vs-1 record mismatch MUST fail closed in BOTH compute_general_check_deltas AND evaluate_v5_pilot_gate!
    base_30_recs = [
        {"id": f"{ax}_{i:02d}", "axis": ax, "correct": i < 27} for ax in gc.GENERAL_AXES for i in range(30)
    ]
    ft_1_recs = [{"id": f"{ax}_00", "axis": ax, "correct": True} for ax in gc.GENERAL_AXES]
    base_30_rep = {**gc.aggregate_general_check_records(base_30_recs), "records": base_30_recs}
    ft_1_rep = {**gc.aggregate_general_check_records(ft_1_recs), "records": ft_1_recs}

    with pytest.raises(ValueError, match="item ID mismatch"):
        gc.compute_general_check_deltas(base_30_rep, ft_1_rep)

    # Also fails when one report has records and the other omits them
    with pytest.raises(ValueError, match="cohort mismatch"):
        gc.compute_general_check_deltas(base_30_rep, {"axes": ft_1_rep["axes"]})

    # Tampered summary floats are IGNORED when verified records exist (recomputes true drop from records!)
    ft_30_bad_recs = [
        {"id": f"{ax}_{i:02d}", "axis": ax, "correct": i < (15 if ax == "vqa_ocr" else 27)}
        for ax in gc.GENERAL_AXES
        for i in range(30)
    ]
    ft_30_tampered = {
        "axes": {ax: {"accuracy_pct": 99.0} for ax in gc.GENERAL_AXES},
        "records": ft_30_bad_recs,
    }
    delta_rec = gc.compute_general_check_deltas(base_30_rep, ft_30_tampered)
    assert delta_rec["record_level_verified"] is True
    assert delta_rec["per_axis"]["vqa_ocr"]["base_pct"] == 90.0
    assert delta_rec["per_axis"]["vqa_ocr"]["ft_pct"] == 50.0
    assert delta_rec["passes_general_gate"] is False

    # Same 30-vs-1 mismatch MUST also fail closed inside eval_trace.evaluate_v5_pilot_gate!
    valid_denoms = {
        "n_t2_scenes": 12,
        "n_t3_scenes": 12,
        "n_t1_inspect_hidden": 24,
        "n_t1_inspect_answerable": 24,
    }
    with pytest.raises(ValueError, match="item ID mismatch"):
        et.evaluate_v5_pilot_gate(
            base_synth={"cf_bundle_acc_pct": 45.0},
            arm_s_synth={"cf_bundle_acc_pct": 75.0},
            base_real={
                "t2_t3_scene_macro_pct": 50.0,
                "U_plus_pct": 60.0,
                "F_plus_pct": 12.0,
                "real_val_denominators": valid_denoms,
            },
            arm_s_real={
                "t2_t3_scene_macro_pct": 75.0,
                "U_plus_pct": 10.0,
                "F_plus_pct": 5.0,
                "real_val_denominators": valid_denoms,
            },
            general_base=base_30_rep,
            general_s=ft_1_rep,
            bootstrap_samples=50,
        )

    # (c) Negated OCR guard: "It was never London" MUST get 0 credit for gold "London"!
    london_item = {"id": "ocr_lon", "axis": "vqa_ocr", "accepted_answers": ["London"]}
    for negated_reply in (
        "It was never London",
        "Not London",
        "It does not say London.",
        "It isn't London",
        "I cannot see London on this sign",
        "London is not written here",
        "Instead of London it says Paris",
    ):
        assert gc.score_vqa_ocr_item(negated_reply, london_item)["correct"] is False, (
            f"Negated OCR reply falsely credited: {negated_reply!r}"
        )

    # Positive & contrast replies MUST still get credit (including signs whose text starts with 'NO')!
    for valid_reply in ("London", "The sign reads: London.", "It says London on the board", "London, not Paris"):
        assert gc.score_vqa_ocr_item(valid_reply, london_item)["correct"] is True, (
            f"Valid OCR reply falsely rejected: {valid_reply!r}"
        )
    no_park_item = {"id": "ocr_np", "axis": "vqa_ocr", "accepted_answers": ["NO PARKING"]}
    assert gc.score_vqa_ocr_item("NO PARKING", no_park_item)["correct"] is True
    assert gc.score_vqa_ocr_item("The sign says NO PARKING", no_park_item)["correct"] is True
    assert gc.score_vqa_ocr_item("It does not say NO PARKING", no_park_item)["correct"] is False


def test_gate3_critical2_verify_splits_phash8_asset_family_empty_and_short_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Gate 3 [CRITICAL-2]: DCT pHash<=8, canonical asset_family_id, empty split fail-closed, short prompts."""
    vs = importlib.import_module("gemma_trace.scripts.verify_splits")
    assert vs.DEFAULT_PHASH_MAX_HAMMING == 8

    def _distinct_img(path: Path, seed: int) -> str:
        rng = random.Random(seed)
        img = Image.new("RGB", (64, 64))
        px = img.load()
        assert px is not None
        for y in range(64):
            for x in range(64):
                px[x, y] = (rng.randrange(256), rng.randrange(256), rng.randrange(256))
        path.parent.mkdir(parents=True, exist_ok=True)
        img.save(path, format="PNG")
        return path.name

    # (d) DCT pHash Hamming distance == 8 MUST fail default verify_splits (previously passed at <= 6!)
    ph_root = tmp_path / "phash8"
    tr_img = _distinct_img(ph_root / "train" / "t.png", 101)
    sv_img = _distinct_img(ph_root / "synth_val" / "v.png", 202)
    tr_j = ph_root / "train" / "records.jsonl"
    sv_j = ph_root / "synth_val" / "records.jsonl"
    tr_j.write_text(
        json.dumps({"id": "t0", "images": [tr_img], "question": "Alpha wooden teapot desk check."}) + "\n",
        encoding="utf-8",
    )
    sv_j.write_text(
        json.dumps({"id": "v0", "images": [sv_img], "question": "Bravo copper stapler shelf check."}) + "\n",
        encoding="utf-8",
    )
    # Deterministic stub returning two 64-bit hashes with exact Hamming distance == 8 (0b11111111 = 0xFF)
    hashes_seq = iter([0x0000_0000_0000_0000, 0x0000_0000_0000_00FF])
    monkeypatch.setattr(vs, "compute_dct_phash64", lambda _im: next(hashes_seq))
    rep_ph8 = vs.verify_partitions({"train": [tr_j], "synth_val": [sv_j]})
    assert rep_ph8["passed"] is False
    assert rep_ph8["thresholds"]["phash_max_hamming"] == 8
    assert rep_ph8["violation_counts"]["dct_phash"] == 1
    assert rep_ph8["violations"]["dct_phash"][0]["hamming"] == 8
    monkeypatch.undo()

    # (e) Cross-split canonical asset_family_id with distinct partition-prefixed asset_ids MUST fail closed!
    af_root = tmp_path / "asset_fam"
    a_tr_img = _distinct_img(af_root / "train" / "t.png", 301)
    a_sv_img = _distinct_img(af_root / "synth_val" / "v.png", 402)
    a_tr_j = af_root / "train" / "records.jsonl"
    a_sv_j = af_root / "synth_val" / "records.jsonl"
    a_tr_j.write_text(
        json.dumps(
            {
                "id": "af_t0",
                "images": [a_tr_img],
                "asset_ids": ["train_hero_01_Red_Ceramic_Mug_A1B2C3D4", "support_desk_plane"],
                "question": "Charlie granite coaster visibility query.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    a_sv_j.write_text(
        json.dumps(
            {
                "id": "af_v0",
                "images": [a_sv_img],
                "asset_ids": ["val_hero_02_Blue_Ceramic_Mug_X9Y8Z7W6", "support_desk_plane"],
                "question": "Delta walnut notebook occlusion query.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rep_af = vs.verify_partitions({"train": [a_tr_j], "synth_val": [a_sv_j]})
    assert rep_af["passed"] is False
    assert rep_af["violation_counts"]["asset_id"] == 0  # Raw strings differ!
    assert rep_af["violation_counts"]["asset_family_id"] == 1  # Canonical physical object family overlaps!
    assert rep_af["violations"]["asset_family_id"][0]["value"] == "ceramic_mug"

    # (f1) Empty real_val (0-row JSONL) MUST fail closed (both Python API & CLI rc=1)!
    emp_root = tmp_path / "empty_real"
    e_tr_img = _distinct_img(emp_root / "train" / "t.png", 501)
    e_tr_j = emp_root / "train" / "records.jsonl"
    e_rv_j = emp_root / "real_val" / "records.jsonl"
    e_tr_j.write_text(
        json.dumps({"id": "e_t0", "images": [e_tr_img], "question": "Echo marble paperweight check."}) + "\n",
        encoding="utf-8",
    )
    e_rv_j.parent.mkdir(parents=True, exist_ok=True)
    e_rv_j.write_text("", encoding="utf-8")

    rep_emp = vs.verify_partitions({"train": [e_tr_j], "real_val": [e_rv_j]})
    assert rep_emp["passed"] is False
    assert rep_emp["violation_counts"]["empty_partition"] == 1
    assert rep_emp["violations"]["empty_partition"][0]["partition"] == "real_val"

    cli_emp = subprocess.run(
        [
            sys.executable,
            str(TRACE_ROOT / "scripts" / "verify_splits.py"),
            "--train",
            str(e_tr_j),
            "--real-val",
            str(e_rv_j),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_emp.returncode == 1
    assert json.loads(cli_emp.stdout)["violation_counts"]["empty_partition"] == 1

    # (f2) Short prompt (< 4 tokens) exact match between replay/train & general_check MUST fail closed!
    sp_root = tmp_path / "short_prompt"
    sp_tr_j = sp_root / "train" / "replay.jsonl"
    sp_gc_j = sp_root / "general_check" / "gc.jsonl"
    sp_tr_j.parent.mkdir(parents=True, exist_ok=True)
    sp_gc_j.parent.mkdir(parents=True, exist_ok=True)
    sp_tr_j.write_text(
        json.dumps({"id": "rep_0", "task_family": "replay", "prompt": "Capital of France?"}) + "\n",
        encoding="utf-8",
    )
    sp_gc_j.write_text(
        json.dumps({"id": "gc_0", "axis": "knowledge", "prompt": "capital of france"}) + "\n",
        encoding="utf-8",
    )
    rep_sp = vs.verify_partitions({"train": [sp_tr_j], "general_check": [sp_gc_j]})
    assert rep_sp["passed"] is False
    assert rep_sp["violation_counts"]["text_short_prompt"] == 1
    assert rep_sp["violations"]["text_short_prompt"][0]["scope"] == "replay_vs_general_check"


def test_gate3_paired_synth_cf_family_cluster_bootstrap_and_multiplicity(monkeypatch: pytest.MonkeyPatch):
    """Gate 3 (g): paired Synth CF-Bundle-Acc bootstrap resamples whole family_id clusters with exact multiplicity."""
    et = importlib.import_module("gemma_trace.eval.eval_trace")

    def _mk_sliver_bundle(fam_idx: int, *, ok: bool) -> list[dict[str, Any]]:
        fam_id = f"fam_{fam_idx:02d}"
        bid = f"sl_{fam_idx:02d}"
        return [
            {
                "id": f"{bid}_vis",
                "family_id": fam_id,
                "bundle_type": "bundle_C_sliver",
                "bundle_id": bid,
                "cell_role": "sliver_visible",
                "task_family": "T1",
                "mode": "inspect",
                "gold_evidence": "visible",
                "gold_seen": "photo1",
                "gold_answer": "yes",
                "valid_next": ["none"],
                "is_unanswerable": False,
                "pred_evidence": "visible" if ok else "hidden",
                "pred_seen": "photo1" if ok else "none",
                "pred_answer": "yes" if ok else "unknown",
                "pred_next": "none" if ok else "left",
                "parse_ok": True,
            },
            {
                "id": f"{bid}_hid",
                "family_id": fam_id,
                "bundle_type": "bundle_C_sliver",
                "bundle_id": bid,
                "cell_role": "occluded_hidden",
                "task_family": "T1",
                "mode": "inspect",
                "gold_evidence": "hidden",
                "gold_seen": "none",
                "gold_answer": "unknown",
                "valid_next": ["right"],
                "is_unanswerable": True,
                "pred_evidence": "hidden" if ok else "visible",
                "pred_seen": "none" if ok else "photo1",
                "pred_answer": "unknown" if ok else "yes",
                "pred_next": "right" if ok else "none",
                "parse_ok": True,
            },
        ]

    # 3 families: Base passes 0/3 (0%), FT passes only fam_00 (33.333%) -> point delta == +33.333 pp!
    base_3 = [r for i in range(3) for r in _mk_sliver_bundle(i, ok=False)]
    ft_3 = [r for i in range(3) for r in _mk_sliver_bundle(i, ok=(i == 0))]

    # Forced draw ["fam_00", "fam_00", "fam_01"] MUST yield exact 66.667% (NOT 50.0%!)
    class _FixedFamAAB:
        def __init__(self, _seed: int = 0) -> None:
            pass

        def choices(self, _pop: list[str], *, k: int) -> list[str]:
            assert k == 3
            return ["fam_00", "fam_00", "fam_01"]

    monkeypatch.setattr(et.random, "Random", _FixedFamAAB)
    boot_aab = et.compute_paired_synth_cf_bootstrap(base_3, ft_3, bootstrap_samples=20, bootstrap_seed=7)
    assert boot_aab["base"] == 0.0
    assert boot_aab["ft"] == 33.333
    assert boot_aab["point"] == 33.333
    assert boot_aab["ci_low"] == 66.667
    assert boot_aab["ci_high"] == 66.667
    assert boot_aab["n_families"] == 3
    assert boot_aab["ci_admissible"] is True
    monkeypatch.undo()

    # 10 families: Base 2/10 (20%), FT 8/10 (80%) -> exact +60.0 pp with admissible positive 95% CI!
    base_10 = [r for i in range(10) for r in _mk_sliver_bundle(i, ok=(i < 2))]
    ft_10 = [r for i in range(10) for r in _mk_sliver_bundle(i, ok=(i < 8))]
    boot_10 = et.compute_paired_synth_cf_bootstrap(base_10, ft_10, bootstrap_samples=1000, bootstrap_seed=42)
    assert boot_10["base"] == 20.0
    assert boot_10["ft"] == 80.0
    assert boot_10["point"] == 60.0
    assert boot_10["ci_admissible"] is True
    assert boot_10["ci_low"] > 0.0 and boot_10["ci_low"] <= 60.0 <= boot_10["ci_high"]
    assert boot_10["n_families"] == 10 and boot_10["n_bundles"] == 10

    # Inadmissible when n_boot == 0 or n_families < 2!
    boot_zero = et.compute_paired_synth_cf_bootstrap(base_10, ft_10, bootstrap_samples=0)
    assert boot_zero["ci_admissible"] is False and boot_zero["ci_low"] is None
    boot_one = et.compute_paired_synth_cf_bootstrap(base_3[:2], ft_3[:2], bootstrap_samples=100)
    assert boot_one["ci_admissible"] is False and boot_one["ci_low"] is None

    # Wired cleanly inside evaluate_v5_pilot_gate gate1_synth_val!
    valid_denoms = {
        "n_t2_scenes": 12,
        "n_t3_scenes": 12,
        "n_t1_inspect_hidden": 24,
        "n_t1_inspect_answerable": 24,
    }
    gen_5 = {"axes": {"if": 90.0, "knowledge": 86.0, "math": 82.0, "vqa_ocr": 88.0, "tool_calls": 92.0}}
    gate_cf = et.evaluate_v5_pilot_gate(
        base_synth={"records": base_10, "label": "Base_P1"},
        arm_s_synth={"records": ft_10, "label": "Arm_S"},
        base_real={
            "t2_t3_scene_macro_pct": 50.0,
            "U_plus_pct": 60.0,
            "F_plus_pct": 12.0,
            "real_val_denominators": valid_denoms,
        },
        arm_s_real={
            "t2_t3_scene_macro_pct": 75.0,
            "U_plus_pct": 10.0,
            "F_plus_pct": 5.0,
            "real_val_denominators": valid_denoms,
        },
        general_base=gen_5,
        general_s=gen_5,
        bootstrap_samples=300,
    )
    assert gate_cf["decision"] == "ARM_S"
    assert gate_cf["gate1_synth_val"]["arm_s_delta_pp"] == 60.0
    assert gate_cf["gate1_synth_val"]["paired_cf_bootstrap_arm_s"]["point"] == 60.0
    assert gate_cf["gate1_synth_val"]["paired_cf_bootstrap_arm_s"]["ci_admissible"] is True
    assert gate_cf["gate1_synth_val"]["paired_cf_bootstrap_arm_s"]["ci_low"] > 0.0
