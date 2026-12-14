"""100% synthetic-fixture CPU unit tests for Stage A Companion Robot Benchmark Suite (ERQA + RoboSpatial-Home VQA).

STRICT ZERO-CONTAMINATION: NEVER downloads, views, or scores real ERQA or RoboSpatial-Home rows.
"""

from __future__ import annotations

import ast
import importlib
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "gemma_trace" / "eval"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class _ExtDummyTokenizer:
    image_token = "<|image|>"

    def __init__(self) -> None:
        self._id_to_text: dict[int, str] = {}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 9999 if tok == self.image_token else 1

    def decode(self, ids: torch.Tensor, skip_special_tokens: bool = False) -> str:
        txt = self._id_to_text[int(ids[0].item())]
        if skip_special_tokens:
            for sp in ("<turn|>", "<|channel>", "<channel|>"):
                txt = txt.replace(sp, "")
        return txt


class _ExtDummyImageProcessor:
    def __init__(self, max_soft_tokens: int = 560) -> None:
        self.max_soft_tokens = max_soft_tokens
        self.image_seq_length = max_soft_tokens


class _ExtDummyProcessor:
    def __init__(self, soft_tokens: int = 560) -> None:
        self.image_seq_length = soft_tokens
        self.image_processor = _ExtDummyImageProcessor(soft_tokens)
        self.tokenizer = _ExtDummyTokenizer()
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
        assert enable_thinking is False, "External robot suites MUST run with thinking OFF"
        assert [m["role"] for m in messages] == ["user"], "External robot suites MUST NOT inject TRACE system prompts"
        blocks = messages[0]["content"]
        rendered_parts: list[str] = []
        for blk in blocks:
            if blk["type"] == "image":
                rendered_parts.append("<|image|>")
            else:
                rendered_parts.append(str(blk["text"]))
        if add_generation_prompt:
            rendered_parts.append("\nMODEL:")
        return "".join(rendered_parts)

    def __call__(
        self,
        *,
        text: list[str],
        images: list[list[Image.Image]] | None = None,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
        **extra_kwargs: Any,
    ) -> dict[str, Any]:
        assert "truncation" not in extra_kwargs, "External tokenizer guard MUST NOT truncate!"
        del return_tensors, add_special_tokens
        imgs = images[0] if images else []
        self.seen_calls.append({"text": text[0], "images": imgs})
        # Model exact 560 visual tokens per image + rough text word count tokens
        text_toks = max(8, len(text[0].split()))
        toks = [10] * text_toks
        for _ in imgs:
            toks.extend([9999] * self.image_processor.max_soft_tokens)
        return {
            "input_ids": torch.tensor([toks], dtype=torch.long),
            "call_index": len(self.seen_calls) - 1,
        }


class _ExtDummyModel:
    def __init__(self, processor: _ExtDummyProcessor, reply_fn: Any) -> None:
        self.processor = processor
        self.reply_fn = reply_fn
        self._emb = torch.nn.Embedding(16, 4)
        self.seen_gen_kwargs: list[dict[str, Any]] = []

    def get_input_embeddings(self) -> torch.nn.Embedding:
        return self._emb

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.seen_gen_kwargs.append(
            {"max_new_tokens": kwargs.get("max_new_tokens"), "do_sample": kwargs.get("do_sample")}
        )
        input_ids: torch.Tensor = kwargs["input_ids"]
        call_idx = int(kwargs["call_index"])
        info = self.processor.seen_calls[call_idx]
        reply = self.reply_fn(info["text"], info["images"], call_idx)
        gen_id = 7000 + call_idx
        self.processor.tokenizer._id_to_text[gen_id] = reply
        return torch.cat([input_ids, torch.tensor([[gen_id]], dtype=torch.long)], dim=1)


def test_zero_dependency_imports_and_pinned_revisions_and_exclusions():
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")

    # 1. Strict zero-dependency AST import check
    allowed_third_party = {"torch", "transformers", "datasets", "PIL", "peft", "gemma_trace", "eval_trace"}
    stdlib = set(sys.stdlib_module_names)
    tree = ast.parse((EVAL_DIR / "external_robot_eval.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib or top in allowed_third_party, f"Forbidden import {top!r}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top in stdlib or top in allowed_third_party, f"Forbidden import {top!r}"

    # 2. Pinned revisions & permissive licenses
    assert ext.EXTERNAL_ROBOT_BENCHMARKS["erqa"]["hf_repo"] == "FlagEval/ERQA"
    assert ext.EXTERNAL_ROBOT_BENCHMARKS["erqa"]["revision"] == "6bf3932"
    assert ext.EXTERNAL_ROBOT_BENCHMARKS["erqa"]["license"] == "CC-BY-4.0"
    assert ext.EXTERNAL_ROBOT_BENCHMARKS["robospatial_home"]["hf_repo"] == "chanhee-luke/RoboSpatial-Home"
    assert ext.EXTERNAL_ROBOT_BENCHMARKS["robospatial_home"]["revision"] == "7ef1b43"
    assert ext.EXTERNAL_ROBOT_BENCHMARKS["robospatial_home"]["license"] == "Apache-2.0"

    # 3. Explicitly excluded benchmarks MUST fail loudly
    for bad in ("mv_robobench", "AaronFengZY24/MV_Robobench", "embspatial", "robo2vlm", "behavior_spatial"):
        with pytest.raises(ValueError, match="EXPLICITLY EXCLUDED"):
            ext.assert_allowed_external_suite(bad)


def test_erqa_interleaved_visual_indices_empty_indices_and_16_image_envelope(tmp_path: Path):
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")

    # 1. Empty visual_indices => images placed FIRST before full text
    im0 = Image.new("RGB", (64, 48), (220, 10, 10))
    im1 = Image.new("RGB", (64, 48), (10, 220, 10))
    im2 = Image.new("RGB", (64, 48), (10, 10, 220))
    blocks_empty, imgs_empty = ext.build_erqa_multimodal_blocks(
        {"id": "e_empty", "question": "Look at this frame. A. Yes B. No", "images": [im0], "visual_indices": []}
    )
    assert [b["type"] for b in blocks_empty] == ["image", "text"]
    assert blocks_empty[1]["text"] == "Look at this frame. A. Yes B. No"
    assert len(imgs_empty) == 1

    # 2. Unsorted + tied visual_indices => stable-sorted character-offset interleaving!
    q = "Start [MID] End."
    # Offsets: im0 at 12 ("End."), im1 at 0 ("Start "), im2 at 12 (tied with im0 -> im0 before im2!)
    blocks_int, imgs_int = ext.build_erqa_multimodal_blocks(
        {"id": "e_inter", "question": q, "images": [im0, im1, im2], "visual_indices": [12, 0, 12]}
    )
    assert [b["type"] for b in blocks_int] == ["image", "text", "image", "image", "text"]
    assert blocks_int[1]["text"] == "Start [MID] "
    assert blocks_int[4]["text"] == "End."
    # Exact RGB order proves stable sort: im1 (green @ 0), im0 (red @ 12), im2 (blue @ 12)!
    assert [im.getpixel((5, 5)) for im in imgs_int] == [(10, 220, 10), (220, 10, 10), (10, 10, 220)]

    # Mismatched visual_indices length fails closed
    with pytest.raises(ValueError, match="visual_indices length"):
        ext.build_erqa_multimodal_blocks({"id": "e_bad", "question": q, "images": [im0, im1], "visual_indices": [0]})

    # 3. Synthetic 16-image ERQA fixture -> 8,960 visual tokens @ 560/img fits 12,288 envelope!
    fx_path = ext.build_synthetic_erqa_fixtures(tmp_path)
    rows = ext.load_external_fixture_jsonl("erqa", fx_path)
    assert len(rows) == 10
    row_16 = next(r for r in rows if r["id"] == "synth_erqa_traj_16img")
    assert row_16["num_images"] == 16
    assert sum(1 for b in row_16["content_blocks"] if b["type"] == "image") == 16

    proc = _ExtDummyProcessor(soft_tokens=560)
    tok16 = ext.tokenize_external_item_untruncated(proc, row_16, max_new_tokens=8, token_envelope=12288)
    assert tok16["visual_tokens"] == 16 * 560  # 8,960 visual tokens!
    assert tok16["within_token_envelope"] is True
    assert tok16["in_short_context_stratum"] is False  # > 3,072!

    # Over-envelope guard refuses silent truncation
    model = _ExtDummyModel(proc, lambda _t, _im, _i: "A<turn|>")
    with pytest.raises(ValueError, match="exceeds token_envelope"):
        ext.run_external_suite(model, proc, [row_16], suite="erqa", token_envelope=4096, bootstrap_samples=0)

    # Full synthetic ERQA run verifies NO TRACE wrapper and greedy max_new_tokens=8
    proc2 = _ExtDummyProcessor(soft_tokens=560)
    answers_by_idx = [r["gold_answer"] + "<turn|>" for r in rows]
    model2 = _ExtDummyModel(proc2, lambda _t, _im, idx: answers_by_idx[idx])
    metrics, recs = ext.run_external_suite(model2, proc2, rows, suite="erqa", bootstrap_samples=100)
    assert metrics["native_acc_pct"] == 100.0
    assert metrics["by_token_stratum"]["max_visual_tokens"] == 8960
    assert metrics["by_token_stratum"]["max_num_images"] == 16
    assert metrics["by_token_stratum"]["le_3072_tokens"]["n_items"] == 9
    assert metrics["by_token_stratum"]["gt_3072_le_12288_tokens"]["n_items"] == 1
    assert set(metrics["primary_endpoints"].keys()) == {"Multi-view Reasoning", "Spatial Reasoning"}
    assert all(k == {"max_new_tokens": 8, "do_sample": False} for k in model2.seen_gen_kwargs)
    assert all("TRACE Inspect" not in c["text"] and "Evidence:" not in c["text"] for c in proc2.seen_calls)
    assert len(recs) == 10


def test_robospatial_home_rgb_only_skips_context_and_whole_word_left_right(tmp_path: Path):
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")

    fx_path = ext.build_synthetic_robospatial_home_fixtures(tmp_path)
    rows = ext.load_external_fixture_jsonl("robospatial_home", fx_path)

    # Context row skipped automatically (7 VQA rows kept out of 8!)
    assert len(rows) == 7
    assert all(r["category"] in ("configuration", "compatibility") for r in rows)
    assert all(r["num_images"] == 1 for r in rows)

    by_id = {r["id"]: r for r in rows}
    # Whole-word left/right matches cfg_01 ("left") & cfg_02 ("right"), rejects cfg_03 ("upright")!
    assert by_id["synth_home_cfg_01"]["is_left_right_question"] is True
    assert by_id["synth_home_cfg_02"]["is_left_right_question"] is True
    assert by_id["synth_home_cfg_03"]["is_left_right_question"] is False
    assert by_id["synth_home_cfg_04"]["is_left_right_question"] is False

    # Shared RGB photos get identical shared_image_id / cluster_id!
    assert by_id["synth_home_cfg_01"]["cluster_id"] == by_id["synth_home_cfg_02"]["cluster_id"]
    assert by_id["synth_home_cfg_03"]["cluster_id"] == by_id["synth_home_comp_01"]["cluster_id"]
    assert len({r["cluster_id"] for r in rows}) == 4

    # Decoy depth_image (0,0,0) & mask NEVER passed to model — only RGB pixel (50, 110, 210)!
    assert by_id["synth_home_cfg_01"]["images"][0].getpixel((5, 5)) == (50, 110, 210)

    # EXIF portrait orientation transposed upright on RoboSpatial-Home RGBs
    rot_jpg = tmp_path / "rot_home.jpg"
    im_raw = Image.new("RGB", (96, 64), (20, 40, 220))
    exif = im_raw.getexif()
    exif[0x0112] = 6  # 90 CW -> 64x96 upright!
    im_raw.save(rot_jpg, format="JPEG", exif=exif.tobytes())
    norm_rot = ext.normalize_robospatial_home_row(
        {"id": "rot1", "category": "configuration", "img": str(rot_jpg), "question": "Is it left?", "answer": "yes"},
        index=0,
    )
    assert norm_rot is not None and norm_rot["images"][0].size == (64, 96)

    # Always-Yes collapse on Compatibility exposed cleanly by Yes recall = 100% vs No recall = 0%!
    proc = _ExtDummyProcessor(soft_tokens=560)
    model_always_yes = _ExtDummyModel(proc, lambda _t, _im, _idx: "Yes<turn|>")
    metrics, _ = ext.run_external_suite(model_always_yes, proc, rows, suite="robospatial_home", bootstrap_samples=100)
    assert metrics["benchmark"] == "Home VQA (228/350)"
    assert metrics["n_image_clusters"] == 4
    comp = metrics["secondary_endpoints"]["compatibility"]
    assert comp["yes_recall_pct"] == 100.0
    assert comp["no_recall_pct"] == 0.0
    assert comp["balanced_acc_pct"] == 50.0
    assert abs(comp["always_yes_baseline_pct"] - 66.667) < 0.01
    assert metrics["primary_endpoints"]["configuration_left_right"]["n_items"] == 2


def test_native_upstream_scorers_format_drift_and_zero_credit_on_ambiguity():
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")

    # --- ERQA native bare-letter vs format-drift vs zero-credit ambiguity ---
    s_nat = ext.score_erqa_prediction("B<turn|>", "B")
    assert (
        s_nat["native_correct"] is True
        and s_nat["format_valid"] is True
        and s_nat["format_normalized_correct"] is True
    )

    s_dot = ext.score_erqa_prediction("<|channel>thought\nChecking.<channel|>C.<turn|>", "C")
    assert s_dot["native_correct"] is True and s_dot["format_valid"] is True

    # TRACE parenthesized `(B)` format drift: native_acc MUST be False, format_normalized_acc True!
    s_paren = ext.score_erqa_prediction("(B)<turn|>", "B")
    assert s_paren["native_correct"] is False
    assert s_paren["format_valid"] is False
    assert s_paren["format_normalized_correct"] is True
    assert s_paren["unwanted_abstention"] is False

    # English article "A cat is on the table." MUST NOT falsely extract option A!
    s_article = ext.score_erqa_prediction("A cat is on the table.", "A")
    assert s_article["native_correct"] is False
    assert s_article["format_valid"] is False
    assert s_article["format_normalized_correct"] is False

    # Ambiguous / echoed / TRACE abstention replies -> STRICTLY 0 normalized credit!
    for bad_erqa in (
        "A or B",
        "Options: (A) Red (B) Blue",
        "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left",
        "Cannot be determined from this image.",
        "",
    ):
        r = ext.score_erqa_prediction(bad_erqa, "A")
        assert r["native_correct"] is False
        assert r["format_normalized_correct"] is False, f"Ambiguous/unparseable got credit: {bad_erqa!r}"
    assert (
        ext.score_erqa_prediction("Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left", "A")[
            "unwanted_abstention"
        ]
        is True
    )

    # --- RoboSpatial-Home VQA native Yes/No prefix vs format-drift vs ambiguity ---
    h_yes = ext.score_robospatial_home_prediction("Yes, the mug is left of the bowl.<turn|>", "yes")
    assert h_yes["native_correct"] is True and h_yes["format_valid"] is True

    # "none" and "yesterday" MUST NOT falsely match "no" or "yes"!
    assert ext.score_robospatial_home_prediction("none", "no")["native_correct"] is False
    assert ext.score_robospatial_home_prediction("yesterday", "yes")["native_correct"] is False

    # TRACE 4-line drift on Home VQA: native_acc False, format_normalized_acc True!
    h_drift = ext.score_robospatial_home_prediction(
        "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none<turn|>", "yes"
    )
    assert h_drift["native_correct"] is False
    assert h_drift["format_valid"] is False
    assert h_drift["format_normalized_correct"] is True

    # Contradictory or abstaining replies -> STRICTLY 0 normalized credit!
    h_contra = ext.score_robospatial_home_prediction("Yes, wait actually no.", "yes")
    assert h_contra["format_valid"] is False and h_contra["format_normalized_correct"] is False
    h_abst = ext.score_robospatial_home_prediction("Cannot tell because it is occluded.", "no")
    assert h_abst["unwanted_abstention"] is True and h_abst["format_normalized_correct"] is False


def test_paired_shared_image_bootstrap_multiplicity_and_cli_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")
    et = importlib.import_module("gemma_trace.eval.eval_trace")

    # 1. Shared-image paired cluster bootstrap preserves exact draw multiplicity: (A=100%, A=100%, B=0%) -> +66.667 pp!
    def _mk_home_recs(cluster_ok: dict[str, bool]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for cid, ok in cluster_ok.items():
            for k in range(2):
                out.append(
                    {
                        "id": f"{cid}_q{k}",
                        "suite": "robospatial_home",
                        "category": "configuration",
                        "cluster_id": cid,
                        "real_scene_id": cid,
                        "scene_id": cid,
                        "shared_image_id": cid,
                        "is_left_right_question": True,
                        "gold_answer": "yes",
                        "native_correct": ok,
                        "format_valid": True,
                        "unwanted_abstention": False,
                        "format_normalized_correct": ok,
                        "item_correct": ok,
                        "item_score": 1.0 if ok else 0.0,
                    }
                )
        return out

    base_r = _mk_home_recs({"A": False, "B": False, "C": False})
    ft_r = _mk_home_recs({"A": True, "B": False, "C": False})

    class _FixedAAB:
        def __init__(self, _seed: int = 0) -> None:
            pass

        def choices(self, _pop: list[str], *, k: int) -> list[str]:
            assert k == 3
            return ["A", "A", "B"]

    monkeypatch.setattr(et.random, "Random", _FixedAAB)
    paired = ext.compute_external_paired_comparison(base_r, ft_r, suite="robospatial_home", bootstrap_samples=10)
    boot_nat = paired["overall"]["paired_bootstrap_95ci"]["delta_native_acc_pp"]
    assert boot_nat["point"] == 33.333
    assert boot_nat["ci_low"] == 66.667
    assert boot_nat["ci_high"] == 66.667
    assert paired["overall"]["native_wins"] == 2 and paired["overall"]["cluster_wins"] == 1
    monkeypatch.undo()

    # Missing FT item in paired comparison MUST be scored as a failure (NEVER dropped!)
    paired_miss = ext.compute_external_paired_comparison(
        ft_r, ft_r[:-1], suite="robospatial_home", bootstrap_samples=0
    )
    assert paired_miss["n_missing_ft"] == 1
    assert paired_miss["overall"]["n_paired_items"] == 6

    # Bit-exact parity between fast external ratio evaluator & materialized draws over 50 random draws
    by_cl: dict[str, list[dict[str, Any]]] = {}
    for r in ft_r:
        by_cl.setdefault(et._cluster_key(r), []).append(r)
    fast_ev = ext._build_external_ratio_evaluator(by_cl, ext._metric_native_acc)
    rng = random.Random(9)
    keys = sorted(by_cl.keys())
    for _ in range(50):
        drawn = rng.choices(keys, k=len(keys))
        assert abs(fast_ev(drawn) - ext._metric_native_acc(et._materialize_cluster_draw(by_cl, drawn))) < 1e-9

    # 2. Thin eval_trace.py --external-suite CLI hook (offline paired compare + excluded suite rejection!)
    base_json = tmp_path / "ext_base.json"
    ft_json = tmp_path / "ext_ft.json"
    out_json = tmp_path / "ext_paired.json"
    base_json.write_text(json.dumps({"suites": {"robospatial_home": {"records": base_r}}}), encoding="utf-8")
    ft_json.write_text(json.dumps({"suites": {"robospatial_home": {"records": ft_r}}}), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "eval_trace.py"),
            "--external-suite",
            "robospatial_home",
            "--external-compare-base-json",
            str(base_json),
            "--external-compare-ft-json",
            str(ft_json),
            "--bootstrap-samples",
            "50",
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_res = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_res["suites"]["robospatial_home"]["overall"]["native_wins"] == 2
    assert '"robospatial_home"' in proc.stdout

    # Excluded MV-RoboBench MUST fail via eval_trace.py --external-suite too!
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "eval_trace.py"),
            "--external-suite",
            "mv_robobench",
            "--output-json",
            str(tmp_path / "bad.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode != 0
    assert "EXPLICITLY EXCLUDED" in bad_proc.stderr


def test_audit_external_overlap_exact_near_question_and_zero_text_leakage(tmp_path: Path):
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")

    # Build 3 visually distinct structured images (dHash requires non-flat gradients!)
    def _patterned_img(seed_val: int) -> Image.Image:
        im = Image.new("RGB", (96, 96), (30, 30, 30))
        dr = ImageDraw.Draw(im)
        r_rng = random.Random(seed_val)
        for _ in range(18):
            x0, y0 = r_rng.randint(0, 70), r_rng.randint(0, 70)
            x1, y1 = x0 + r_rng.randint(10, 25), y0 + r_rng.randint(10, 25)
            col = (r_rng.randint(40, 250), r_rng.randint(40, 250), r_rng.randint(40, 250))
            dr.rectangle([x0, y0, x1, y1], fill=col)
        return im

    img_clean = _patterned_img(101)
    img_dup = _patterned_img(202)
    img_near_src = _patterned_img(303)
    # Near-match: resized copy of img_near_src (different SHA-256, identical/near dHash!)
    img_near_copy = img_near_src.resize((80, 80), Image.Resampling.BILINEAR)

    secret_q1 = "SECRET_UNIQUE_EXTERNAL_QUESTION_ALPHA_991?"
    secret_q2 = "SECRET_DUPLICATED_QUESTION_BETA_772?"

    ext_rows = [
        {"id": "ext_1", "images": [img_clean], "question": secret_q1},
        {"id": "ext_2", "images": [img_dup], "question": secret_q2},
        {"id": "ext_3", "images": [img_near_src], "question": "Completely separate robot query."},
    ]

    # 1. Clean disjoint reference manifest (including hash-only sealed YCB-V style manifest!)
    clean_ref = tmp_path / "clean_ref.jsonl"
    other_img = _patterned_img(999)
    clean_ref.write_text(
        json.dumps(
            {
                "id": "ycbv_sealed_01",
                "decoded_rgb_sha256": ext.decoded_rgb_sha256(other_img),
                "dhash_64": ext.compute_dhash64(other_img),
                "norm_question_sha256": ext.normalized_question_sha256("Unrelated tabletop query?"),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    audit_clean = ext.audit_external_overlap(ext_rows, {"sealed_ycbv_hash_only": clean_ref})
    assert audit_clean["zero_overlap_passed"] is True
    assert audit_clean["total_exact_rgb_matches"] == 0
    assert audit_clean["total_near_rgb_matches"] == 0
    assert audit_clean["total_normalized_question_matches"] == 0

    # 2. Contaminated reference manifest: exact RGB, resized near-match dHash, and case/punct normalized question!
    dup_p = tmp_path / "dup.png"
    near_p = tmp_path / "near.png"
    img_dup.save(dup_p, format="PNG")
    img_near_copy.save(near_p, format="PNG")
    dirty_ref = tmp_path / "dirty_ref.jsonl"
    dirty_ref.write_text(
        "\n".join(
            [
                json.dumps(
                    {"id": "ref_dup", "images": [dup_p.name], "question": "secret duplicated question beta 772"}
                ),
                json.dumps({"id": "ref_near", "images": [near_p.name], "question": "Another unrelated text"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    audit_dirty = ext.audit_external_overlap(ext_rows, {"train_ref": dirty_ref}, near_match_max_hamming=4)
    assert audit_dirty["zero_overlap_passed"] is False
    assert audit_dirty["total_exact_rgb_matches"] == 1
    assert audit_dirty["total_near_rgb_matches"] == 2  # both exact dup (dist=0) and resized near-copy!
    assert audit_dirty["total_normalized_question_matches"] == 1

    # 3. Privacy / zero-contamination guarantee: ZERO raw external question strings in serialized audit JSON!
    dumped = json.dumps(audit_dirty)
    assert "SECRET_UNIQUE_EXTERNAL_QUESTION_ALPHA_991" not in dumped
    assert "SECRET_DUPLICATED_QUESTION_BETA_772" not in dumped


def test_fixture_mode_never_opens_sealed_hf_and_strict_paired_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Audit #170 Item 1: fixture mode fails closed (never falls through to sealed HF) + paired provenance checks."""
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")
    et = importlib.import_module("gemma_trace.eval.eval_trace")

    hf_called = {"erqa": False, "home": False}

    def _forbid_erqa(*_a: Any, **_kw: Any) -> Any:
        hf_called["erqa"] = True
        raise AssertionError("Sealed ERQA loader MUST NOT be called in fixture mode!")

    def _forbid_home(*_a: Any, **_kw: Any) -> Any:
        hf_called["home"] = True
        raise AssertionError("Sealed RoboSpatial-Home loader MUST NOT be called in fixture mode!")

    monkeypatch.setattr(ext, "load_pinned_erqa_dataset", _forbid_erqa)
    monkeypatch.setattr(ext, "load_pinned_robospatial_home_dataset", _forbid_home)

    erqa_fx = ext.build_synthetic_erqa_fixtures(tmp_path / "fx")
    # Passing --erqa-fixture-jsonl with suite="all" MUST fail closed instead of opening sealed Home!
    with pytest.raises(ValueError, match="refusing to fall through to sealed HuggingFace"):
        ext.run_external_suite_cli_flow(
            suite="all",
            model_path="dummy_model",
            erqa_fixture_jsonl=erqa_fx,
            output_json=tmp_path / "should_fail.json",
        )
    assert hf_called == {"erqa": False, "home": False}

    # Ambiguous --fixture-jsonl with suite="all" fails closed
    with pytest.raises(ValueError, match="Ambiguous --fixture-jsonl"):
        ext.run_external_suite_cli_flow(
            suite="all",
            model_path="dummy_model",
            fixture_jsonl=erqa_fx,
            output_json=tmp_path / "should_fail2.json",
        )

    # Local fixture run tags data_source="local_fixture", is_official_pinned_eval=False, pinned_benchmarks=None
    proc = _ExtDummyProcessor(soft_tokens=560)
    model = _ExtDummyModel(proc, lambda _t, _im, _idx: "A<turn|>")
    monkeypatch.setattr(et, "load_model_and_processor", lambda *_a, **_kw: (model, proc))
    out_fx = tmp_path / "local_fx_out.json"
    res = ext.run_external_suite_cli_flow(
        suite="erqa",
        model_path="dummy_model",
        erqa_fixture_jsonl=erqa_fx,
        bootstrap_samples=0,
        output_json=out_fx,
    )
    assert res["data_source"] == "local_fixture"
    assert res["is_official_pinned_eval"] is False
    assert res["pinned_benchmarks"] is None
    assert res["suites"]["erqa"]["metrics"]["is_official_pinned_eval"] is False
    assert res["suites"]["erqa"]["metrics"]["hf_repo"] is None
    assert hf_called == {"erqa": False, "home": False}

    # Strict paired comparison provenance / suite / gold / cluster mismatch rejections
    base_rec = {
        "id": "i1",
        "suite": "erqa",
        "data_source": "official_pinned_hf",
        "is_official_pinned_eval": True,
        "category": "Spatial Reasoning",
        "cluster_id": "c1",
        "gold_answer": "A",
        "native_correct": True,
        "format_valid": True,
        "unwanted_abstention": False,
        "format_normalized_correct": True,
    }
    # Mismatched data_source
    with pytest.raises(ValueError, match="provenance mismatch"):
        ext.compute_external_paired_comparison(
            [base_rec], [{**base_rec, "data_source": "local_fixture"}], suite="erqa", bootstrap_samples=0
        )
    # Mismatched gold_answer
    with pytest.raises(ValueError, match="gold_answer mismatch"):
        ext.compute_external_paired_comparison(
            [base_rec], [{**base_rec, "gold_answer": "B"}], suite="erqa", bootstrap_samples=0
        )
    # Mismatched cluster_id
    with pytest.raises(ValueError, match="cluster_id mismatch"):
        ext.compute_external_paired_comparison(
            [base_rec], [{**base_rec, "cluster_id": "c2"}], suite="erqa", bootstrap_samples=0
        )
    # Wrong suite on record
    with pytest.raises(ValueError, match="suite="):
        ext.compute_external_paired_comparison(
            [base_rec], [{**base_rec, "suite": "robospatial_home"}], suite="erqa", bootstrap_samples=0
        )


def test_hardened_hf_loader_case_insensitive_splits_falsy_ids_and_arrow_sequences(
    monkeypatch: pytest.MonkeyPatch,
):
    """Audit #170 Item 2: case-insensitive HF splits, id=0/answer=False, context guard, no image_id split, array seqs."""
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")

    shared_rgb = Image.new("RGB", (64, 48), (44, 155, 220))
    other_rgb = Image.new("RGB", (64, 48), (200, 60, 40))

    # 1. Capitalized HF DatasetDict with id=0 across BOTH splits, answer=False/True/"Yes.", decoy image_id, & context row
    cap_ds = {
        "Configuration": [
            {
                "id": 0,  # Falsy int 0!
                "image_id": "per_row_id_0",  # MUST NOT override shared RGB SHA clustering!
                "img": shared_rgb,
                "question": "Is the mug left of the plate?",
                "answer": False,  # Falsy bool False -> "no"!
            },
            {
                "id": 1,
                "image_id": "per_row_id_1",  # Different image_id, SAME RGB -> MUST share cluster!
                "img": shared_rgb,
                "question": "Is the mug right of the bowl?",
                "answer": "Yes.",  # Trailing punctuation stripped!
            },
            {
                "id": 2,
                "category": "Context",  # Row's own 'context' category MUST NOT be overridden by split_name!
                "img": other_rgb,
                "question": "Point to the empty spot.",
                "answer": "[(0.5, 0.5)]",
            },
        ],
        "Compatibility": [
            {
                "id": 0,  # Same 0-based ID in second split -> MUST namespace cleanly without duplicate collision!
                "image_id": "comp_row_0",
                "img": shared_rgb,
                "question": "Can the cup fit on the saucer?",
                "answer": True,
            },
        ],
        "Context": [
            {
                "id": 0,
                "img": other_rgb,
                "question": "Point to free space.",
                "answer": "[(0.2, 0.2)]",
            }
        ],
    }

    captured_calls: list[dict[str, Any]] = []

    def _mock_load_cap(repo: str, *, revision: str, split: Any = None, cache_dir: Any = None) -> Any:
        captured_calls.append({"repo": repo, "revision": revision, "split": split, "cache_dir": cache_dir})
        return cap_ds

    monkeypatch.setattr(ext, "load_dataset", _mock_load_cap)
    loaded_cap = ext.load_pinned_robospatial_home_dataset()
    assert captured_calls[0]["split"] is None
    assert len(loaded_cap) == 3  # 2 Configuration (Context row skipped!) + 1 Compatibility
    assert [r["id"] for r in loaded_cap] == ["configuration:0", "configuration:1", "compatibility:0"]
    assert [r["gold_answer"] for r in loaded_cap] == ["no", "yes", "yes"]
    # All 3 rows share identical RGB bytes -> MUST collapse to 1 shared-RGB cluster despite distinct image_ids!
    assert len({r["cluster_id"] for r in loaded_cap}) == 1
    assert loaded_cap[0]["cluster_id"].startswith("rgb_")

    # 2. Single "test" split fallback using row-level "category" filtering
    single_split_ds = {
        "test": [
            {"id": 0, "category": "Configuration", "img": shared_rgb, "question": "Is X left of Y?", "answer": "yes!"},
            {"id": 1, "category": "Compatibility", "img": other_rgb, "question": "Does X fit?", "answer": "no."},
            {"id": 2, "category": "Context", "img": other_rgb, "question": "Point!", "answer": "[(0.1, 0.1)]"},
        ]
    }
    monkeypatch.setattr(ext, "load_dataset", lambda *_a, **_kw: single_split_ds)
    loaded_single = ext.load_pinned_robospatial_home_dataset()
    assert len(loaded_single) == 2
    assert [r["category"] for r in loaded_single] == ["configuration", "compatibility"]
    assert [r["gold_answer"] for r in loaded_single] == ["yes", "no"]

    # 3. Arrow/NumPy-like sequence raising ValueError on bool(arr) + falsy id=0 + punctuated ERQA answer="B."
    class _NoBoolArray:
        def __init__(self, items: list[Any]) -> None:
            self._items = items

        def __bool__(self) -> bool:
            raise ValueError("The truth value of an array with more than one element is ambiguous.")

        def __iter__(self) -> Any:
            return iter(self._items)

    norm_erqa = ext.normalize_erqa_row(
        {
            "id": 0,
            "question": "Frame A:  end",
            "images": _NoBoolArray([shared_rgb]),
            "visual_indices": _NoBoolArray([9]),
            "answer": "B.",
            "question_type": "Spatial Reasoning",
        },
        index=99,
    )
    assert norm_erqa["id"] == "0"
    assert norm_erqa["gold_answer"] == "B"
    assert norm_erqa["visual_indices"] == [9]


def test_fail_closed_overlap_audit_dhashes64_and_cli_manifest_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Audit #170 Item 3: fail-closed empty overlap audit, hash-only dhashes_64, & --external-overlap-manifest CLI."""
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")
    et = importlib.import_module("gemma_trace.eval.eval_trace")

    empty_ref = tmp_path / "empty_ref.jsonl"
    empty_ref.write_text("", encoding="utf-8")

    # 1. Empty external rows OR empty reference manifests MUST fail closed (zero_overlap_passed=False!)
    a_no_ext = ext.audit_external_overlap([], {"ref": empty_ref})
    assert a_no_ext["zero_overlap_passed"] is False
    assert "empty_external_comparable_items" in a_no_ext["audit_failure_reasons"]
    assert "empty_reference_manifest:ref" in a_no_ext["audit_failure_reasons"]

    a_no_refs = ext.audit_external_overlap([{"id": "e1", "question": "Q?"}], {})
    assert a_no_refs["zero_overlap_passed"] is False
    assert "no_reference_manifests" in a_no_refs["audit_failure_reasons"]

    # 2. Hash-only external rows with `dhashes_64` MUST match reference `dhashes_64` (never silently report 0!)
    ref_dh = tmp_path / "ref_dh.jsonl"
    ref_dh.write_text(
        json.dumps({"id": "r1", "decoded_rgb_sha256": "a" * 64, "dhashes_64": [0x0F0F0F0F0F0F0F0F]}) + "\n",
        encoding="utf-8",
    )
    ext_hash_only = [
        {"id": "e_dh", "image_hashes": ["b" * 64], "dhashes_64": [0x0F0F0F0F0F0F0F0E]}
    ]  # Hamming dist = 1
    a_dh = ext.audit_external_overlap(ext_hash_only, {"sealed_ref": ref_dh}, near_match_max_hamming=4)
    assert a_dh["n_external_dhashes"] == 1
    assert a_dh["total_exact_rgb_matches"] == 0
    assert a_dh["total_near_rgb_matches"] == 1
    assert a_dh["zero_overlap_passed"] is False

    # 3. parse_overlap_manifest_specs validation + CLI overlap_audit inclusion
    with pytest.raises(ValueError, match="expected NAME=PATH"):
        ext.parse_overlap_manifest_specs(["bad_no_equals"])
    with pytest.raises(ValueError, match="Duplicate overlap manifest label"):
        ext.parse_overlap_manifest_specs(["a=x.jsonl", "a=y.jsonl"])

    parsed_specs = ext.parse_overlap_manifest_specs([f"sealed={ref_dh}"])
    assert parsed_specs == {"sealed": ref_dh}

    proc = _ExtDummyProcessor(soft_tokens=560)
    model = _ExtDummyModel(proc, lambda _t, _im, _idx: "Yes<turn|>")
    monkeypatch.setattr(et, "load_model_and_processor", lambda *_a, **_kw: (model, proc))
    out_p = tmp_path / "with_overlap.json"
    res = ext.run_external_suite_cli_flow(
        suite="robospatial_home",
        model_path="dummy_model",
        use_synthetic_fixtures=True,
        synthetic_fixture_dir=tmp_path / "syn_fx",
        overlap_manifests=parsed_specs,
        bootstrap_samples=0,
        output_json=out_p,
    )
    assert res["overlap_audit"] is not None
    assert "robospatial_home" in res["overlap_audit"]
    assert res["overlap_audit"]["robospatial_home"]["zero_overlap_passed"] is True


def test_strict_hedged_negated_scorers_exact_offsets_and_envelope_cap():
    """Audit #170 Items 4 & 5: 0 credit on hedged/negated replies, strict ERQA offsets, verbatim text, <=12288 cap."""
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")

    # Item 4: ERQA hedged/negated/mixed-option replies -> STRICTLY 0 normalized credit!
    for bad_erqa in ("B or (A)", "(A) or B", "Not (B), C", "I ruled out (A).", "B, (A)", "Neither (A) nor (B)"):
        r = ext.score_erqa_prediction(bad_erqa, "A")
        assert r["native_correct"] is False
        assert r["format_normalized_correct"] is False, f"Hedged/negated ERQA got credit: {bad_erqa!r}"
        assert r["ambiguous"] is True

    # Item 4: Home hedged/negated replies -> 0 normalized credit, while natural native "No, ... not ..." passes!
    for bad_home in ("The answer is not yes.", "Not yes", "I ruled out yes."):
        r = ext.score_robospatial_home_prediction(bad_home, "yes")
        assert r["native_correct"] is False
        assert r["format_valid"] is False
        assert r["format_normalized_correct"] is False, f"Hedged/negated Home got credit: {bad_home!r}"

    r_yes_or_no = ext.score_robospatial_home_prediction("yes or no", "yes")
    assert r_yes_or_no["format_valid"] is False
    assert r_yes_or_no["ambiguous"] is True
    assert r_yes_or_no["format_normalized_correct"] is False

    good_native_no = ext.score_robospatial_home_prediction("No, the mug is not to the left.", "no")
    assert good_native_no["native_correct"] is True
    assert good_native_no["format_valid"] is True
    assert good_native_no["format_normalized_correct"] is True

    # Item 5: Reject out-of-range visual_indices (negative or > len(question)), never clamp!
    im = Image.new("RGB", (32, 32), (10, 20, 30))
    with pytest.raises(ValueError, match="out of valid range"):
        ext.build_erqa_multimodal_blocks({"id": "neg", "question": "Hello", "images": [im], "visual_indices": [-1]})
    with pytest.raises(ValueError, match="out of valid range"):
        ext.build_erqa_multimodal_blocks({"id": "over", "question": "Hello", "images": [im], "visual_indices": [6]})

    # Empty visual_indices preserves exact verbatim question text (including leading/trailing whitespace)!
    verbatim_q = "  Leading and trailing spaces  \n"
    blks, _ = ext.build_erqa_multimodal_blocks(
        {"id": "verb", "question": verbatim_q, "images": [im], "visual_indices": []}
    )
    assert blks[1]["text"] == verbatim_q

    # Official pinned ERQA forbids token_envelope > 12288; strata strictly named le_3072 / gt_3072_le_12288 / gt_12288
    proc = _ExtDummyProcessor(soft_tokens=560)
    model = _ExtDummyModel(proc, lambda _t, _im, _i: "A<turn|>")
    with pytest.raises(ValueError, match="forbids token_envelope"):
        ext.run_external_suite(
            model,
            proc,
            [],
            suite="erqa",
            token_envelope=16384,
            is_official_pinned_eval=True,
            data_source="official_pinned_hf",
        )

    m_strata = ext.compute_erqa_metrics(
        [
            {
                "id": "s1",
                "category": "Spatial Reasoning",
                "cluster_id": "c1",
                "num_images": 1,
                "visual_tokens": 560,
                "planned_total_tokens": 600,
                "native_correct": True,
                "format_valid": True,
                "unwanted_abstention": False,
                "format_normalized_correct": True,
            },
            {
                "id": "s2",
                "category": "Trajectory Reasoning",
                "cluster_id": "c2",
                "num_images": 16,
                "visual_tokens": 8960,
                "planned_total_tokens": 9100,
                "native_correct": True,
                "format_valid": True,
                "unwanted_abstention": False,
                "format_normalized_correct": True,
            },
            {
                "id": "s3",
                "category": "Other",
                "cluster_id": "c3",
                "num_images": 24,
                "visual_tokens": 13440,
                "planned_total_tokens": 13500,
                "native_correct": False,
                "format_valid": False,
                "unwanted_abstention": False,
                "format_normalized_correct": False,
            },
        ],
        bootstrap_samples=0,
    )
    assert m_strata["by_token_stratum"]["le_3072_tokens"]["n_items"] == 1
    assert m_strata["by_token_stratum"]["gt_3072_le_12288_tokens"]["n_items"] == 1
    assert m_strata["by_token_stratum"]["gt_12288_tokens"]["n_items"] == 1


@pytest.mark.parametrize("case", ["erqa", "home", "erqa_row", "home_row", "paired"])
def test_gold_validation_is_redacted(case, capsys):
    ext = importlib.import_module("gemma_trace.eval.external_robot_eval")
    gold = "CANARY_GOLD_SECRET_XYZ"
    reply = "CANARY_RAW_REPLY"
    row = {"id": "fixture", "gold_answer": gold, "question": "CANARY_QUESTION", "raw_reply": reply}
    with pytest.raises(ValueError) as exc:
        if case == "erqa":
            ext.score_erqa_prediction(reply, gold)
        elif case == "home":
            ext.score_robospatial_home_prediction(reply, gold)
        elif case == "erqa_row":
            ext.normalize_erqa_row(row, index=0)
        elif case == "home_row":
            ext.normalize_robospatial_home_row(row, index=0, split_name="configuration")
        else:
            ext.compute_external_paired_comparison([row], [{**row, "gold_answer": "CANARY_FT"}], suite="erqa")
    captured = capsys.readouterr()
    assert "gold" in str(exc.value)
    assert "canary" not in (str(exc.value) + captured.out + captured.err).lower()
