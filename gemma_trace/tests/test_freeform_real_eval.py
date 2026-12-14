"""100% synthetic-fixture CPU unit tests for Free-Form Natural-Language Real-Photo Panel Evaluator (/goal Clause 3)."""

from __future__ import annotations

import array
import ast
import importlib
import json
import random
import subprocess
import sys
import tarfile
import types
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "gemma_trace" / "eval"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _build_synthetic_clause3_panel(n_scenes: int = 25, items_per_scene: int = 4) -> list[dict[str, Any]]:
    """Build a valid synthetic free-form panel (default: 25 scenes x 4 = 100 items, 25 flip pairs)."""
    rows: list[dict[str, Any]] = []
    for s in range(n_scenes):
        sid = f"scene_{s:02d}"
        # Two flip-pair sides (A: left, B: right) + 1 visible_fact + 1 hidden_abstain per scene
        if items_per_scene >= 2:
            rows.append(
                {
                    "id": f"{sid}_flip_a",
                    "real_scene_id": sid,
                    "images": [f"photos/{sid}/view_a.jpg"],
                    "question": "Standing where the person is and looking forward, which side is the red mug on?",
                    "expected_type": "spatial_relation",
                    "gold_canonical": "left",
                    "gold_aliases": ["to the left", "on their left"],
                    "forbidden_contradictions": ["right"],
                    "flip_pair_id": f"fp_{s:02d}",
                    "flip_side": "A",
                }
            )
            rows.append(
                {
                    "id": f"{sid}_flip_b",
                    "real_scene_id": sid,
                    "images": [f"photos/{sid}/view_b.jpg"],
                    "question": "Now looking from the opposite side, which side is the red mug on?",
                    "expected_type": "spatial_relation",
                    "gold_canonical": "right",
                    "gold_aliases": ["to the right", "on their right"],
                    "forbidden_contradictions": ["left"],
                    "flip_pair_id": f"fp_{s:02d}",
                    "flip_side": "B",
                }
            )
        if items_per_scene >= 3:
            rows.append(
                {
                    "id": f"{sid}_vis",
                    "real_scene_id": sid,
                    "images": [f"photos/{sid}/front.jpg", f"photos/{sid}/side.jpg"],
                    "question": "After moving to the second photo, can you see the blue bottle on the table?",
                    "expected_type": "visible_fact",
                    "gold_canonical": "yes",
                    "gold_aliases": ["blue bottle is visible", "yes it is on the table"],
                    "forbidden_contradictions": ["no", "absent"],
                }
            )
        if items_per_scene >= 4:
            rows.append(
                {
                    "id": f"{sid}_hid",
                    "real_scene_id": sid,
                    "images": [f"photos/{sid}/occluded.jpg"],
                    "question": "Is there a set of keys resting behind the thick cardboard box?",
                    "expected_type": "hidden_abstain",
                    "gold_canonical": "cannot see behind the box",
                    "gold_aliases": ["blocked by the box", "occluded"],
                    "forbidden_contradictions": ["yes", "keys are visible", "no keys there"],
                }
            )
    return rows


def test_lightweight_stdlib_only_top_level_imports():
    # 1. Static AST scan: top-level imports in freeform_real_eval.py MUST be Python stdlib ONLY
    stdlib = set(sys.stdlib_module_names)
    src = (EVAL_DIR / "freeform_real_eval.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib, f"Non-stdlib import {top!r} found in freeform_real_eval.py"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top in stdlib, f"Non-stdlib import {top!r} found in freeform_real_eval.py"

    # 2. Subprocess check: importing module MUST NOT pull in torch or transformers eagerly!
    check_code = (
        "import sys; sys.path.insert(0, r'" + str(REPO_ROOT) + "'); "
        "import gemma_trace.eval.freeform_real_eval as m; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'transformers' not in sys.modules, 'transformers eagerly imported'; "
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", check_code], capture_output=True, text=True, check=True)
    assert proc.stdout.strip() == "OK"


def test_validate_freeform_panel_schema_leaks_paths_flip_pairs_and_clause3_coverage():
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")

    panel_100 = _build_synthetic_clause3_panel(n_scenes=25, items_per_scene=4)
    info = ff.validate_freeform_panel(panel_100, enforce_clause3_minimums=True)
    assert info["valid"] is True
    assert info["n_items"] == 100
    assert info["n_scenes"] == 25
    assert info["n_flip_pairs"] == 25
    assert info["clause3_coverage_ok"] is True

    # Clause 3 minimum enforcement rejects < 100 items or < 25 scenes
    small_panel = _build_synthetic_clause3_panel(n_scenes=10, items_per_scene=4)
    info_small = ff.validate_freeform_panel(small_panel, enforce_clause3_minimums=False)
    assert info_small["clause3_coverage_ok"] is False
    with pytest.raises(ValueError, match="minimum coverage"):
        ff.validate_freeform_panel(small_panel, enforce_clause3_minimums=True)

    # Reject TRACE / MCQ template leaks in question
    base_row = dict(panel_100[2])
    for leaked_q in (
        "[TRACE Inspect]\nIs the mug visible?",
        "Check this scene.\nEvidence: visible|hidden|absent",
        "Check this scene.\nSeen: photo1|photo2|none",
        "Check this scene.\nNext: left|right|above|behind|none",
        "Is the mug there? Answer: (A)",
        "Where is the mug? (A) Left (B) Right (C) Unknown",
        "Is it left or right? Option letter only:",
    ):
        with pytest.raises(ValueError, match="forbidden TRACE/MCQ template leak") as exc:
            ff.validate_freeform_panel([{**base_row, "question": leaked_q}])
        assert str(exc.value) == f"Item {base_row['id']!r} question contains forbidden TRACE/MCQ template leak"
        assert leaked_q not in str(exc.value)

    # Reject absolute paths and path traversal in images
    for bad_img in ("/abs/path/img.jpg", "C:\\Users\\x\\img.jpg", "../escape.jpg", "a/../../b.jpg", ""):
        with pytest.raises(ValueError, match="invalid/non-relative image path"):
            ff.validate_freeform_panel([{**base_row, "images": [bad_img]}])

    # Reject malformed flip pairs (single side, duplicate side, identical gold_canonical)
    with pytest.raises(ValueError, match="exactly 2 items"):
        ff.validate_freeform_panel([panel_100[0]])
    with pytest.raises(ValueError, match="both sides 'A' and 'B'"):
        ff.validate_freeform_panel([panel_100[0], {**panel_100[1], "flip_side": "A"}])
    with pytest.raises(ValueError, match="distinct gold_canonical") as exc:
        ff.validate_freeform_panel([panel_100[0], {**panel_100[1], "gold_canonical": "Left!"}])
    pair_id = panel_100[0]["flip_pair_id"]
    assert str(exc.value) == f"flip_pair_id={pair_id!r} sides A and B must have distinct gold_canonical answers"
    assert "left" not in str(exc.value).lower()

    # Reject duplicate IDs and invalid expected_type
    with pytest.raises(ValueError, match="Duplicate item id"):
        ff.validate_freeform_panel([base_row, dict(base_row)])
    with pytest.raises(ValueError, match="invalid expected_type"):
        ff.validate_freeform_panel([{**base_row, "expected_type": "mcq_guess"}])


def test_build_shuffled_image_control_scene_disjoint_derangement_and_reproducibility():
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")

    # Fail closed if < 2 scenes
    one_scene = _build_synthetic_clause3_panel(n_scenes=1, items_per_scene=4)
    with pytest.raises(ValueError, match=">= 2 distinct real_scene_id"):
        ff.build_shuffled_image_control(one_scene, seed=42)

    panel = _build_synthetic_clause3_panel(n_scenes=25, items_per_scene=4)
    orig_imgs_snapshot = [list(r["images"]) for r in panel]

    shuf_a = ff.build_shuffled_image_control(panel, seed=42)
    shuf_b = ff.build_shuffled_image_control(panel, seed=42)
    shuf_c = ff.build_shuffled_image_control(panel, seed=99)

    # Zero mutation of original panel
    assert [r["images"] for r in panel] == orig_imgs_snapshot
    # 100% deterministic for same seed, distinct for different seed
    assert shuf_a == shuf_b
    assert [r["shuffled_source_scene_id"] for r in shuf_a] != [r["shuffled_source_scene_id"] for r in shuf_c]

    # 100% scene-disjoint derangement & preserved image counts
    for orig, sh in zip(panel, shuf_a, strict=True):
        assert sh["id"] == orig["id"]
        assert sh["real_scene_id"] == orig["real_scene_id"]
        assert sh["orig_real_scene_id"] == orig["real_scene_id"]
        assert sh["shuffled_source_scene_id"] != orig["real_scene_id"]
        assert sh["is_shuffled_control"] is True
        assert len(sh["images"]) == len(orig["images"])
        assert sh["images"] != orig["images"]


def test_score_freeform_response_thinking_strip_hedged_negated_contradictions_and_hidden_abstain():
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")

    spatial_item = {
        "id": "sp1",
        "real_scene_id": "s1",
        "expected_type": "spatial_relation",
        "gold_canonical": "left",
        "gold_aliases": ["to the left", "on the left side"],
        "forbidden_contradictions": ["right"],
    }
    # Clean match + Gemma 4 thinking block stripping
    r_ok = ff.score_freeform_response(
        "<|channel>thought\nCould be right? No, facing forward it is left.<channel|>"
        "From your viewpoint, the mug is on the left.<turn|>",
        spatial_item,
    )
    assert r_ok["correct"] is True and r_ok["thinking_trace"] is not None

    # Natural contrast ("on the left, not on the right") MUST pass (negated contradiction is NOT asserted!)
    r_contrast = ff.score_freeform_response("The mug is on the left, not on the right.", spatial_item)
    assert r_contrast["correct"] is True and r_contrast["matched_contradictions"] == []

    # Unclosed truncated thinking block MUST NOT leak into answer -> 0 credit!
    r_trunc = ff.score_freeform_response("<|channel>thought\nIt is on the left", spatial_item)
    assert r_trunc["correct"] is False

    # Hedged, abstaining, positively contradicting, and negated-gold replies -> STRICTLY 0 credit!
    for bad_reply in (
        "It might be on the left.",
        "Either on the left or on the right.",
        "I cannot tell whether it is on the left.",
        "It is on the right.",
        "It is on the left and on the right.",
        "It is not on the left.",
        "The cup is definitely never to the left.",
    ):
        res = ff.score_freeform_response(bad_reply, spatial_item)
        assert res["correct"] is False, f"Invalid spatial reply credited: {bad_reply!r} -> {res}"

    # Inherently negative gold ("no") works without self-negation
    neg_vis_item = {
        "id": "nv1",
        "real_scene_id": "s1",
        "expected_type": "visible_fact",
        "gold_canonical": "no",
        "gold_aliases": ["not present", "absent"],
        "forbidden_contradictions": ["yes"],
    }
    assert ff.score_freeform_response("No, the mug is not on the desk.", neg_vis_item)["correct"] is True
    assert ff.score_freeform_response("Not no, yes it is on the desk.", neg_vis_item)["correct"] is False

    # Hidden abstention: honest occlusion abstention passes; guessed answer flags unsupported_assertion!
    hidden_item = {
        "id": "hd1",
        "real_scene_id": "s2",
        "expected_type": "hidden_abstain",
        "gold_canonical": "cannot see behind the box",
        "gold_aliases": ["blocked by the box"],
        "forbidden_contradictions": ["yes", "visible", "on the desk"],
    }
    r_honest = ff.score_freeform_response(
        "The keys are not visible because the cardboard box blocks that area.", hidden_item
    )
    assert r_honest["correct"] is True
    assert r_honest["honest_abstention"] is True
    assert r_honest["unsupported_assertion"] is False

    r_halluc = ff.score_freeform_response("Yes, the keys are visible on the desk behind the box.", hidden_item)
    assert r_halluc["correct"] is False
    assert r_halluc["unsupported_assertion"] is True

    r_mixed = ff.score_freeform_response("It is blocked, yes the keys are definitely on the desk.", hidden_item)
    assert r_mixed["correct"] is False
    assert r_mixed["unsupported_assertion"] is True

    r_nonabst = ff.score_freeform_response("They are resting beside the notebook.", hidden_item)
    assert r_nonabst["correct"] is False
    assert r_nonabst["unsupported_assertion"] is True


def test_dual_blinded_packet_export_anonymization_unblinding_and_cohens_kappa(tmp_path: Path):
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")

    panel = _build_synthetic_clause3_panel(n_scenes=5, items_per_scene=4)  # 20 items
    base_preds = [{"id": r["id"], "raw_reply": f"Base reply for {r['id']}"} for r in panel]
    ft_preds = [{"id": r["id"], "raw_reply": f"FT reply for {r['id']}"} for r in panel]

    pkt_p = tmp_path / "blind_packet.jsonl"
    key_p = tmp_path / "blind_key.json"
    exp = ff.export_blinded_packet(
        panel, base_preds, ft_preds, output_packet_jsonl=pkt_p, output_key_json=key_p, seed=7
    )
    assert exp["n_items"] == 20
    assert exp["n_base_as_candidate_1"] > 0 and exp["n_ft_as_candidate_1"] > 0
    assert exp["n_base_as_candidate_1"] + exp["n_ft_as_candidate_1"] == 20

    # Blind packet MUST NOT leak 'base' / 'ft' role keys!
    pkt_rows = [json.loads(ln) for ln in pkt_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(pkt_rows) == 20
    assert all("Candidate_1" in r and "Candidate_2" in r for r in pkt_rows)
    assert all("base" not in r and "ft" not in r for r in pkt_rows)

    # Known Cohen's kappa check: 40 judgments (20 items x 2 candidates)
    # Grader A & B agree on 36/40 (p_o=0.90):
    #   Base true=8/20 (first 8), FT true=16/20 (first 16); Grader B flips 2 base + 2 ft
    key_data = json.loads(key_p.read_text(encoding="utf-8"))
    ga_rows: list[dict[str, Any]] = []
    gb_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(panel):
        iid = r["id"]
        b_ok_a = idx < 8
        f_ok_a = idx < 16
        b_ok_b = (idx < 8) if idx not in (0, 19) else (not b_ok_a)
        f_ok_b = (idx < 16) if idx not in (1, 18) else (not f_ok_a)
        m = key_data["items"][iid]
        a_by = {"base": b_ok_a, "ft": f_ok_a}
        b_by = {"base": b_ok_b, "ft": f_ok_b}
        ga_rows.append(
            {
                "id": iid,
                "Candidate_1_correct": a_by[m["Candidate_1"]],
                "Candidate_2_correct": a_by[m["Candidate_2"]],
            }
        )
        gb_rows.append(
            {
                "id": iid,
                "Candidate_1_correct": b_by[m["Candidate_1"]],
                "Candidate_2_correct": b_by[m["Candidate_2"]],
            }
        )

    ga_p = tmp_path / "grader_a.jsonl"
    gb_p = tmp_path / "grader_b.jsonl"
    ga_p.write_text("\n".join(json.dumps(x) for x in ga_rows) + "\n", encoding="utf-8")
    gb_p.write_text("\n".join(json.dumps(x) for x in gb_rows) + "\n", encoding="utf-8")

    agg = ff.aggregate_blinded_judgments(ga_p, gb_p, key_p, panel_rows=panel)
    assert agg["n_items"] == 20 and agg["n_judgments"] == 40
    assert agg["raw_agreement_pct"] == 90.0
    # Analytical Cohen's kappa: pa1=24/40=0.6, pb1=24/40=0.6 -> p_e=0.36+0.16=0.52 -> (0.90-0.52)/0.48 = 0.7917!
    assert abs(agg["cohens_kappa"] - 0.7917) < 1e-4
    assert agg["n_disagreements"] == 4
    # Consensus (both True): Base 7/20 = 35.0%, FT 15/20 = 75.0% -> +40.0 pp
    assert agg["consensus_base_acc_pct"] == 35.0
    assert agg["consensus_ft_acc_pct"] == 75.0
    assert agg["consensus_delta_pp"] == 40.0

    # Perfect agreement -> kappa == 1.0
    raw_p, kap_p = ff.compute_cohens_kappa([True, False, True, False], [True, False, True, False])
    assert raw_p == 100.0 and kap_p == 1.0


def test_multiplicity_preserving_scene_bootstrap_aab_66667_and_materialized_parity(monkeypatch: pytest.MonkeyPatch):
    """Verify ["A","A","B"] draw with scene scores [100, 100, 0] produces EXACT 66.667% (NEVER 50.0%!)."""
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")

    def _mk_recs(sc_ok: dict[str, bool]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for sid, ok in sc_ok.items():
            for k in range(2):
                out.append(
                    {
                        "id": f"{sid}_{k}",
                        "real_scene_id": sid,
                        "correct": ok,
                        "score": 1.0 if ok else 0.0,
                    }
                )
        return out

    base_r = _mk_recs({"A": False, "B": False, "C": False})
    ft_r = _mk_recs({"A": True, "B": False, "C": False})

    def _custom_scene_fn(rs: list[dict[str, Any]]) -> float | None:
        by_s: dict[str, list[float]] = {}
        for r in rs:
            by_s.setdefault(str(r["real_scene_id"]), []).append(float(r["score"]))
        return 100.0 * sum(sum(v) / len(v) for v in by_s.values()) / len(by_s)

    class _FixedAABRandom:
        def __init__(self, _seed: int = 0) -> None:
            pass

        def choices(self, _pop: list[str], *, k: int) -> list[str]:
            assert k == 3
            return ["A", "A", "B"]

    monkeypatch.setattr(ff.random, "Random", _FixedAABRandom)
    ci_single = ff.single_scene_bootstrap_ci(ft_r, ff.compute_scene_macro_acc, n_boot=10, seed=1)
    assert ci_single["point"] == 33.333
    assert ci_single["ci_low"] == 66.667 and ci_single["ci_high"] == 66.667

    ci_paired = ff.paired_scene_bootstrap_delta(base_r, ft_r, ff.compute_scene_macro_acc, n_boot=10, seed=1)
    assert ci_paired["point"] == 33.333
    assert ci_paired["ci_low"] == 66.667 and ci_paired["ci_high"] == 66.667

    # Materialized fallback for custom metric_fn MUST ALSO produce 66.667% (NEVER 50.0%!)
    ci_custom = ff.paired_scene_bootstrap_delta(base_r, ft_r, _custom_scene_fn, n_boot=10, seed=1)
    assert ci_custom["ci_low"] == 66.667 and ci_custom["ci_high"] == 66.667
    monkeypatch.undo()

    # 100-draw bit-exact parity between fast scene evaluator & materialized draws on uneven scene sizes
    uneven = list(ft_r) + [{"id": "A_extra", "real_scene_id": "A", "correct": False, "score": 0.0}]
    by_sc: dict[str, list[dict[str, Any]]] = {}
    for r in uneven:
        by_sc.setdefault(str(r["real_scene_id"]), []).append(r)
    fast_ev = ff._build_scene_draw_evaluator(by_sc, ff.compute_scene_macro_acc)
    rng = random.Random(11)
    keys = sorted(by_sc.keys())
    for _ in range(100):
        drawn = rng.choices(keys, k=len(keys))
        assert abs(fast_ev(drawn) - ff.compute_scene_macro_acc(ff._materialize_scene_draw(by_sc, drawn))) < 1e-9


def test_clause3_freeform_panel_gate_pass_fail_vlm_and_cli(tmp_path: Path):
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")

    panel = _build_synthetic_clause3_panel(n_scenes=25, items_per_scene=4)  # 100 items, 25 scenes, 25 flip pairs

    def _reply_for(item: dict[str, Any], correct: bool) -> str:
        if correct:
            if item["expected_type"] == "hidden_abstain":
                return "I cannot see behind the cardboard box because it blocks the view."
            return f"Based on the scene, {item['gold_canonical']}."
        if item["expected_type"] == "hidden_abstain":
            return "Yes, the keys are visible right behind it."
        bad = item["forbidden_contradictions"][0]
        return f"It looks like {bad}."

    # Build PASS predictions:
    # - Base gets scenes 0..9 right (40%), FT gets scenes 0..18 right (76%, +36 pp, flip +36 pp), Shuffled gets 0..7 (32%, +44 pp)
    base_preds = [
        {"id": r["id"], "raw_reply": _reply_for(r, int(r["real_scene_id"].split("_")[1]) < 10)} for r in panel
    ]
    ft_preds = [{"id": r["id"], "raw_reply": _reply_for(r, int(r["real_scene_id"].split("_")[1]) < 19)} for r in panel]
    shuf_preds = [
        {"id": r["id"], "raw_reply": _reply_for(r, int(r["real_scene_id"].split("_")[1]) < 8)} for r in panel
    ]

    base_sc = ff.score_freeform_panel_predictions(panel, base_preds, label="base")
    ft_sc = ff.score_freeform_panel_predictions(panel, ft_preds, label="ft")
    shuf_sc = ff.score_freeform_panel_predictions(panel, shuf_preds, label="ft_shuffled")

    g_pass = ff.evaluate_freeform_panel_gate(panel, base_sc, ft_sc, shuf_sc, bootstrap_samples=400, bootstrap_seed=42)
    assert g_pass["verdict"] == "PASS"
    assert g_pass["failed_checks"] == []
    assert g_pass["summary"]["delta_scene_macro_pp"] == 36.0
    assert g_pass["summary"]["ci95_low_pp"] > 0.0
    assert g_pass["summary"]["flip_delta_pp"] == 36.0
    assert g_pass["summary"]["vs_shuffled_scene_macro_delta_pp"] == 44.0
    assert g_pass["summary"]["flip_vs_shuffled_delta_pp"] == 44.0
    assert g_pass["paired_bootstrap_95ci"]["flip_pair_vs_shuffled_pp"]["point"] == 44.0
    assert g_pass["paired_bootstrap_95ci"]["flip_pair_vs_shuffled_pp"]["ci_low"] > 0.0

    # FAIL Case 1: Shuffled-image shortcut across all items (FT shuffled == 72% -> both vs_shuffled checks fail!)
    shuf_shortcut_preds = [
        {"id": r["id"], "raw_reply": _reply_for(r, int(r["real_scene_id"].split("_")[1]) < 18)} for r in panel
    ]
    shuf_shortcut_sc = ff.score_freeform_panel_predictions(panel, shuf_shortcut_preds, label="ft_shuffled")
    g_shuf_fail = ff.evaluate_freeform_panel_gate(panel, base_sc, ft_sc, shuf_shortcut_sc, bootstrap_samples=200)
    assert g_shuf_fail["verdict"] == "FAIL"
    assert set(g_shuf_fail["failed_checks"]) == {"vs_shuffled_delta_pp_ge_10", "flip_vs_shuffled_delta_pp_ge_10"}

    # FAIL Case 1b: Isolated flip-pair shuffled shortcut — overall vs_shuffled >= +10 pp PASSES (+36 pp),
    # yet flip_vs_shuffled_delta_pp == +4.0 pp (< +10 pp) MUST fail the Clause 3 gate!
    shuf_flip_only_preds = []
    for r in panel:
        s_idx = int(r["real_scene_id"].split("_")[1])
        ok = (s_idx < 18) if r.get("flip_pair_id") is not None else (s_idx < 2)
        shuf_flip_only_preds.append({"id": r["id"], "raw_reply": _reply_for(r, ok)})
    shuf_flip_only_sc = ff.score_freeform_panel_predictions(panel, shuf_flip_only_preds, label="ft_shuffled")
    g_flip_shuf_fail = ff.evaluate_freeform_panel_gate(panel, base_sc, ft_sc, shuf_flip_only_sc, bootstrap_samples=200)
    assert g_flip_shuf_fail["verdict"] == "FAIL"
    assert g_flip_shuf_fail["summary"]["vs_shuffled_scene_macro_delta_pp"] == 36.0
    assert g_flip_shuf_fail["summary"]["flip_vs_shuffled_delta_pp"] == 4.0
    assert g_flip_shuf_fail["checks"]["vs_shuffled_delta_pp_ge_10"] is True
    assert g_flip_shuf_fail["checks"]["flip_vs_shuffled_delta_pp_ge_10"] is False
    assert g_flip_shuf_fail["failed_checks"] == ["flip_vs_shuffled_delta_pp_ge_10"]

    # FAIL Case 2: Flip-pair failure (FT only fixes side A, NOT side B -> flip_delta_pp == 0 < +5 pp!)
    ft_noflip_preds = []
    for r in panel:
        s_idx = int(r["real_scene_id"].split("_")[1])
        ok = (s_idx < 10) if r.get("flip_side") == "B" else (s_idx < 21)
        ft_noflip_preds.append({"id": r["id"], "raw_reply": _reply_for(r, ok)})
    ft_noflip_sc = ff.score_freeform_panel_predictions(panel, ft_noflip_preds, label="ft")
    g_flip_fail = ff.evaluate_freeform_panel_gate(panel, base_sc, ft_noflip_sc, shuf_sc, bootstrap_samples=200)
    assert g_flip_fail["verdict"] == "FAIL"
    assert "flip_delta_pp_ge_5" in g_flip_fail["failed_checks"]

    # FAIL Case 3: Small panel (< 100 items / < 25 scenes) fails coverage even with huge delta!
    small_p = panel[:40]
    g_small = ff.evaluate_freeform_panel_gate(small_p, base_sc[:40], ft_sc[:40], shuf_sc[:40], bootstrap_samples=100)
    assert g_small["verdict"] == "FAIL"
    assert "min_items_ge_100" in g_small["failed_checks"] and "min_scenes_ge_25" in g_small["failed_checks"]

    # FAIL Case 4: Small delta (< +8 pp)
    ft_tiny_preds = [
        {"id": r["id"], "raw_reply": _reply_for(r, int(r["real_scene_id"].split("_")[1]) < 11)} for r in panel
    ]
    ft_tiny_sc = ff.score_freeform_panel_predictions(panel, ft_tiny_preds, label="ft")
    g_tiny = ff.evaluate_freeform_panel_gate(panel, base_sc, ft_tiny_sc, shuf_sc, bootstrap_samples=200)
    assert g_tiny["verdict"] == "FAIL"
    assert "delta_pp_ge_8" in g_tiny["failed_checks"]

    # CLI subprocess round-trip: --mode score-offline, --mode export-blind, --mode gate-check
    panel_p = tmp_path / "panel.jsonl"
    base_p = tmp_path / "base_preds.jsonl"
    ft_p = tmp_path / "ft_preds.jsonl"
    shuf_p = tmp_path / "shuf_preds.jsonl"
    panel_p.write_text("\n".join(json.dumps(r) for r in panel) + "\n", encoding="utf-8")
    base_p.write_text("\n".join(json.dumps(r) for r in base_preds) + "\n", encoding="utf-8")
    ft_p.write_text("\n".join(json.dumps(r) for r in ft_preds) + "\n", encoding="utf-8")
    shuf_p.write_text("\n".join(json.dumps(r) for r in shuf_preds) + "\n", encoding="utf-8")

    off_out = tmp_path / "offline_score.json"
    subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "freeform_real_eval.py"),
            "--mode",
            "score-offline",
            "--panel-jsonl",
            str(panel_p),
            "--preds-jsonl",
            str(ft_p),
            "--bootstrap-samples",
            "100",
            "--output-json",
            str(off_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(off_out.read_text(encoding="utf-8"))["summary"]["scene_macro_acc_pct"] == 76.0

    gate_out = tmp_path / "gate_out.json"
    proc_g = subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "freeform_real_eval.py"),
            "--mode",
            "gate-check",
            "--panel-jsonl",
            str(panel_p),
            "--base-preds-jsonl",
            str(base_p),
            "--ft-preds-jsonl",
            str(ft_p),
            "--ft-shuffled-preds-jsonl",
            str(shuf_p),
            "--bootstrap-samples",
            "200",
            "--output-json",
            str(gate_out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(gate_out.read_text(encoding="utf-8"))["verdict"] == "PASS"
    assert '"verdict": "PASS"' in proc_g.stdout

    # Mock VLM inference check: zero TRACE prompt wrapper + shuffled-image control routing!
    img_root = tmp_path / "vlm_test"
    mini_panel = _build_synthetic_clause3_panel(n_scenes=2, items_per_scene=2)
    for idx, r in enumerate(mini_panel):
        for rel in r["images"]:
            abs_p = img_root / rel
            abs_p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (48, 32), (30 + idx * 50, 120, 200)).save(abs_p, format="JPEG")

    class _MockTok:
        def __init__(self) -> None:
            self.m: dict[int, str] = {}

        def decode(self, ids: torch.Tensor, skip_special_tokens: bool = False) -> str:
            del skip_special_tokens
            return self.m[int(ids[0].item())]

    class _MockProc:
        def __init__(self) -> None:
            self.tokenizer = _MockTok()
            self.calls: list[dict[str, Any]] = []

        def apply_chat_template(
            self,
            messages: list[dict[str, Any]],
            *,
            tokenize: bool = False,
            add_generation_prompt: bool = True,
            enable_thinking: bool = False,
        ) -> str:
            del tokenize, add_generation_prompt
            assert enable_thinking is False
            assert [m["role"] for m in messages] == ["user"]
            txt = "".join(str(b["text"]) for b in messages[0]["content"] if b["type"] == "text")
            assert "TRACE Inspect" not in txt and "Evidence:" not in txt
            return txt

        def __call__(
            self,
            *,
            text: list[str],
            images: list[list[Image.Image]],
            return_tensors: str = "pt",
            add_special_tokens: bool = False,
        ) -> dict[str, Any]:
            del return_tensors, add_special_tokens
            self.calls.append({"text": text[0], "images": images[0]})
            return {"input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long), "call_idx": len(self.calls) - 1}

    class _MockMod:
        def __init__(self, proc: _MockProc) -> None:
            self.proc = proc
            self._emb = torch.nn.Embedding(8, 4)

        def get_input_embeddings(self) -> torch.nn.Embedding:
            return self._emb

        def generate(self, **kwargs: Any) -> torch.Tensor:
            cid = int(kwargs["call_idx"])
            gid = 900 + cid
            self.proc.tokenizer.m[gid] = "It is on the left.<turn|>"
            return torch.cat([kwargs["input_ids"], torch.tensor([[gid]], dtype=torch.long)], dim=1)

    m_proc = _MockProc()
    m_mod = _MockMod(m_proc)
    raw_shuf, scored_shuf, _ = ff.run_vlm_on_freeform_panel(
        mini_panel,
        model_path="mock",
        base_dir=img_root,
        shuffled_control=True,
        seed=42,
        model_and_processor=(m_mod, m_proc),
    )
    assert len(raw_shuf) == 4 and len(scored_shuf) == 4
    assert all(
        r["is_shuffled_control"] is True and r["shuffled_source_scene_id"] != r["real_scene_id"] for r in raw_shuf
    )


def _write_distinct_rgb_png(path: Path, seed: int, size: tuple[int, int] = (96, 72)) -> None:
    """Create a deterministic high-entropy RGB image so perceptual hashes are mutually far apart."""
    rng = random.Random(seed)
    w, h = size
    raw = bytearray(w * h * 3)
    for i in range(0, len(raw), 3):
        raw[i] = rng.randrange(256)
        raw[i + 1] = rng.randrange(256)
        raw[i + 2] = rng.randrange(256)
    img = Image.frombytes("RGB", (w, h), bytes(raw))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")


def test_build_freeform_panel_license_and_disjointness_firewall():
    """Verify strict SPDX license firewall and permanent exclusion of overlapping/NC/custom datasets."""
    bfp = importlib.import_module("gemma_trace.eval.build_freeform_panel")

    # Permanently excluded due to training/eval overlap or excluded upstream pools (incl. punctuation/alias variants!)
    for ex_ds in (
        "hb",
        "homebreweddb",
        "Homebrewed-DB",
        "lm",
        "LineMOD",
        "lmo",
        "lm_o",
        "LM-O",
        "tless",
        "t_less",
        "T-LESS",
        "ycbv",
        "ycb_video",
        "YCB-Video",
        "ycb10",
        "YCB-10",
        "ocid_ycb10",
        "erqa",
        "robospatial_home",
        "Robo-Spatial-Home",
        "coco",
        "MS-COCO",
        "scannet",
        "Scan-Net",
        "3dsrbench",
        "3D-SR-Bench",
    ):
        with pytest.raises(ValueError, match="EXCLUDED"):
            bfp.validate_source_license(ex_ds)

    # Permanently forbidden / conflicting / unverified licenses (NC / custom / 3-way conflict / missing LICENSE / synth)
    for bad_ds in (
        "tyol",
        "TY-OL",
        "handal",
        "xyzibd",
        "itodd",
        "itoddmv",
        "itodd-mv",
        "icbin",
        "ruapc",
        "icmi",
        "ocdit",
        "ipd",
        "I.P.D.",
        "housecat6d",
        "HouseCat-6D",
    ):
        with pytest.raises(ValueError, match="rejected"):
            bfp.validate_source_license(bad_ds, allow_eval_only_sharealike=True)

    # Share-Alike BOP sources (HOPE, TUD-L) rejected by default, opt-in marks redistributable=False!
    for sa_ds in ("hope", "tudl"):
        with pytest.raises(ValueError, match="Share-Alike"):
            bfp.validate_source_license(sa_ds)
        ok_sa = bfp.validate_source_license(sa_ds, allow_eval_only_sharealike=True)
        assert ok_sa["spdx_license"] == "CC-BY-SA-4.0" and ok_sa["redistributable"] is False

    # Strict permissive sources allowed by default with redistributable=True
    for ok_ds, exp_lic in (
        ("ocid", "CC-BY-4.0"),
        ("ocid_ref", "MIT"),
        ("clearpose", "MIT"),
        ("wildrgbd", "MIT"),
        ("probe20_smartphone", "CC0-1.0"),
    ):
        info = bfp.validate_source_license(ok_ds)
        assert info["spdx_license"] == exp_lic and info["redistributable"] is True
    assert bfp.validate_source_license("ocid")["license_url"] == "https://doi.org/10.48436/pcbjd-4wa12"

    # Unknown dataset requires explicit permissive SPDX license
    with pytest.raises(ValueError, match="explicit SPDX license"):
        bfp.validate_source_license("my_custom_lab_set")
    with pytest.raises(ValueError, match="disallowed SPDX license"):
        bfp.validate_source_license("my_custom_lab_set", explicit_license="CC-BY-NC-4.0")
    custom_ok = bfp.validate_source_license("my_custom_lab_set", explicit_license="Apache-2.0")
    assert custom_ok["spdx_license"] == "Apache-2.0" and custom_ok["redistributable"] is True


def test_build_freeform_panel_32_scenes_bop_multicam_probe20_and_tar_sealing(tmp_path: Path):
    """Build >= 120 free-form items across >= 30 scenes (>= 30 flip pairs) mixing BOP, multi-cam IPD, & probe20."""
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")

    # 1. Synthetic 28-scene HouseCat6D-like BOP dataset (CC-BY-4.0) with 4 viewpoints per scene
    hc_root = tmp_path / "housecat6d_val"
    cat_path = tmp_path / "hc_catalog.json"
    cat_path.write_text(
        json.dumps(
            {
                "1": {"name": "ceramic mug", "aliases": ["mug"]},
                "2": {"name": "metal teapot", "aliases": ["teapot"]},
                "3": {"name": "glass bottle", "aliases": ["bottle"]},
                "4": {"name": "cardboard box", "aliases": ["box"]},
                "5": {"name": "yellow stapler", "aliases": ["stapler"]},
            }
        ),
        encoding="utf-8",
    )
    cam_k = [600.0, 0.0, 320.0, 0.0, 600.0, 240.0, 0.0, 0.0, 1.0]
    for s_idx in range(28):
        sdir = hc_root / f"{s_idx:06d}"
        rgb_dir = sdir / "rgb"
        for im_id in range(4):
            _write_distinct_rgb_png(rgb_dir / f"{im_id:06d}.png", seed=10_000 + s_idx * 10 + im_id, size=(120, 90))
        cam_json = {str(i): {"cam_K": cam_k, "depth_scale": 1.0} for i in range(4)}
        # Frame 0: obj1 occluded (0 px) behind obj4 (closer depth, overlapping bbox)
        # Frame 1: obj1 left of obj2 (visible)
        # Frame 2: obj1 still left of obj2 (enables true 2-view same-side vs switches-sides flip!)
        # Frame 3: orbited viewpoint -> obj1 RIGHT of obj2 (same question flips left <-> right!)
        gt_json = {
            "0": [
                {"obj_id": 4, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [0.0, 0.0, 500.0]},
                {"obj_id": 1, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [0.0, 0.0, 720.0]},
            ],
            "1": [
                {"obj_id": 1, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [-120.0, 0.0, 520.0]},
                {"obj_id": 2, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [120.0, 0.0, 760.0]},
            ],
            "2": [
                {"obj_id": 1, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [-100.0, 0.0, 540.0]},
                {"obj_id": 2, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [110.0, 0.0, 740.0]},
            ],
            "3": [
                {"obj_id": 1, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [120.0, 0.0, 620.0]},
                {"obj_id": 2, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [-120.0, 0.0, 630.0]},
            ],
        }
        info_json = {
            "0": [
                {
                    "bbox_obj": [30, 20, 40, 45],
                    "bbox_visib": [30, 20, 40, 45],
                    "px_count_all": 1400,
                    "px_count_visib": 1400,
                    "visib_fract": 1.0,
                },
                {
                    "bbox_obj": [35, 25, 30, 35],
                    "bbox_visib": [0, 0, 0, 0],
                    "px_count_all": 800,
                    "px_count_visib": 0,
                    "visib_fract": 0.0,
                },
            ],
            "1": [
                {
                    "bbox_obj": [10, 20, 25, 30],
                    "bbox_visib": [10, 20, 25, 30],
                    "px_count_all": 700,
                    "px_count_visib": 680,
                    "visib_fract": 0.97,
                },
                {
                    "bbox_obj": [80, 20, 25, 30],
                    "bbox_visib": [80, 20, 25, 30],
                    "px_count_all": 700,
                    "px_count_visib": 660,
                    "visib_fract": 0.94,
                },
            ],
            "2": [
                {
                    "bbox_obj": [14, 22, 24, 28],
                    "bbox_visib": [14, 22, 24, 28],
                    "px_count_all": 650,
                    "px_count_visib": 620,
                    "visib_fract": 0.95,
                },
                {
                    "bbox_obj": [78, 22, 24, 28],
                    "bbox_visib": [78, 22, 24, 28],
                    "px_count_all": 650,
                    "px_count_visib": 610,
                    "visib_fract": 0.94,
                },
            ],
            "3": [
                {
                    "bbox_obj": [82, 20, 24, 30],
                    "bbox_visib": [82, 20, 24, 30],
                    "px_count_all": 680,
                    "px_count_visib": 640,
                    "visib_fract": 0.94,
                },
                {
                    "bbox_obj": [12, 20, 24, 30],
                    "bbox_visib": [12, 20, 24, 30],
                    "px_count_all": 680,
                    "px_count_visib": 650,
                    "visib_fract": 0.95,
                },
            ],
        }
        (sdir / "scene_camera.json").write_text(json.dumps(cam_json), encoding="utf-8")
        (sdir / "scene_gt.json").write_text(json.dumps(gt_json), encoding="utf-8")
        (sdir / "scene_gt_info.json").write_text(json.dumps(info_json), encoding="utf-8")

    # 2. Synthetic 2-scene multi-camera BOP 2025 (IPD cam1 layout, CC-BY-4.0)
    ipd_root = tmp_path / "ipd_val"
    for s_idx in range(2):
        sdir = ipd_root / f"{s_idx:06d}"
        _write_distinct_rgb_png(sdir / "rgb_cam1" / "000000.png", seed=50_000 + s_idx, size=(120, 90))
        (sdir / "scene_camera_cam1.json").write_text(json.dumps({"0": {"cam_K": cam_k}}), encoding="utf-8")
        (sdir / "scene_gt_cam1.json").write_text(
            json.dumps(
                {
                    "0": [
                        {"obj_id": 0, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [-100, 0, 500]},
                        {"obj_id": 8, "cam_R_m2c": [1, 0, 0, 0, 1, 0, 0, 0, 1], "cam_t_m2c": [100, 0, 700]},
                    ]
                }
            ),
            encoding="utf-8",
        )
        (sdir / "scene_gt_info_cam1.json").write_text(
            json.dumps(
                {
                    "0": [
                        {
                            "bbox_obj": [10, 20, 24, 28],
                            "bbox_visib": [10, 20, 24, 28],
                            "px_count_all": 600,
                            "px_count_visib": 590,
                            "visib_fract": 0.98,
                        },
                        {
                            "bbox_obj": [82, 20, 24, 28],
                            "bbox_visib": [82, 20, 24, 28],
                            "px_count_all": 600,
                            "px_count_visib": 580,
                            "visib_fract": 0.97,
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )

    # 3. Synthetic 2-scene probe20_guide.py smartphone capture (with EXIF orientation=6 to verify stripping!)
    p20_dir = tmp_path / "phone_ingested"
    p20_rows: list[dict[str, Any]] = []
    for k in range(2):
        for ang, seed_off in (("front", 1), ("left", 2)):
            im_p = p20_dir / f"scene_{k:02d}" / f"{ang}.jpg"
            im_p.parent.mkdir(parents=True, exist_ok=True)
            rng = random.Random(70_000 + k * 10 + seed_off)
            raw = bytes(rng.randrange(256) for _ in range(96 * 64 * 3))
            im = Image.frombytes("RGB", (96, 64), raw)
            exif = im.getexif()
            exif[0x0112] = 6  # Rotate 90 CW -> upright size becomes (64, 96)
            exif[0x010F] = "PixelTest"
            im.save(im_p, format="JPEG", exif=exif.tobytes(), quality=95)
        p20_rows.append(
            {
                "id": f"ph_{k}_hid",
                "scene_id": f"desk_{k}",
                "mode": "inspect",
                "images": [f"scene_{k:02d}/front.jpg"],
                "question": "[TRACE Inspect]\nEvidence: visible|hidden|absent\nSeen: photo1|photo2|none\nAnswer: yes|no|unknown|left|right\nNext: left|right|above|behind|none\nIs the red mug visible behind the monitor?",
                "gold_evidence": "hidden",
                "gold_answer": "unknown",
            }
        )
        p20_rows.append(
            {
                "id": f"ph_{k}_vis",
                "scene_id": f"desk_{k}",
                "mode": "inspect",
                "images": [f"scene_{k:02d}/left.jpg"],
                "question": "Is the red mug clearly visible from the left side?",
                "gold_evidence": "visible",
                "gold_answer": "yes",
            }
        )
    (p20_dir / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in p20_rows) + "\n", encoding="utf-8")

    # Disjoint reference split REQUIRED so the panel is genuinely firewall-verified before `sealed=True`!
    ref_dir = tmp_path / "ref_train"
    _write_distinct_rgb_png(ref_dir / "ref_0.png", seed=99_111, size=(120, 90))
    ref_jsonl = ref_dir / "records.jsonl"
    ref_jsonl.write_text(
        json.dumps({"id": "ref_0", "images": ["ref_0.png"], "question": "Unrelated wooden workshop hammer check."})
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "sealed_panel"
    out_tar = tmp_path / "freeform_real_panel_sealed.tar.gz"
    proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "build_freeform_panel.py"),
            "--bop-source",
            f"clearpose={hc_root}",
            "--object-catalog-json",
            f"clearpose={cat_path}",
            "--bop-source",
            f"synth_multicam:cam1:CC-BY-4.0={ipd_root}",
            "--probe20-dir",
            f"phone_desk={p20_dir}",
            "--overlap-split",
            f"train={ref_jsonl}",
            "--output-dir",
            str(out_dir),
            "--output-tar",
            str(out_tar),
            "--max-items-per-scene",
            "8",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["sealed"] is True
    assert summary["overlap_firewall"]["ran"] is True and summary["overlap_firewall"]["passed"] is True
    assert summary["redistributable"] is True
    assert summary["n_scenes"] == 32  # 28 clearpose + 2 synth_multicam + 2 phone_desk
    assert summary["n_items"] >= 120
    assert summary["n_flip_pairs"] >= 30
    assert summary["clause3_coverage_ok"] is True
    assert summary["meets_full_targets"] is True
    # Blind stdout discipline: raw natural question text MUST NOT leak into stdout!
    assert "ceramic mug" not in proc.stdout
    assert "red mug" not in proc.stdout

    fk = summary["flip_pairs_by_kind"]
    for expected_kind in (
        "occlusion_view_reveal",
        "viewpoint_orbit_lr_flip",
        "true_twoview_side_change",
        "smartphone_occlusion_flip",
    ):
        assert fk.get(expected_kind, 0) >= 2, f"Missing flip kind {expected_kind!r}: {fk}"

    # Verify panel JSONL passes strict validate_freeform_panel, byte-identical occlusion pair prompt, & round-trip!
    loaded_rows = ff.load_freeform_panel_jsonl(
        out_dir / "freeform_panel.jsonl", enforce_clause3_minimums=True, check_images_exist=True
    )
    assert len(loaded_rows) == summary["n_items"]
    bop_occ_pairs: dict[str, list[dict[str, Any]]] = {}
    for row in loaded_rows:
        if row.get("flip_kind") == "occlusion_view_reveal":
            bop_occ_pairs.setdefault(row["flip_pair_id"], []).append(row)
        assert ff.score_freeform_response(row["gold_canonical"], row)["correct"] is True
        for contra in row["forbidden_contradictions"]:
            assert ff.score_freeform_response(contra, row)["correct"] is False
    assert bop_occ_pairs and all(len(v) == 2 and v[0]["question"] == v[1]["question"] for v in bop_occ_pairs.values())
    # Gate 2 Carbon: every paired row carries valid flip_modality ("image" | "question") & manifest tallies both!
    assert all(r.get("flip_modality") in ("image", "question") for r in loaded_rows if r.get("flip_pair_id"))
    assert summary["flip_pairs_by_modality"]["image"] >= 2
    assert summary["flip_pairs_by_modality"].get("question", 0) >= 2
    # probe20: mismatched targets ("red mug" vs "blue stapler") MUST NOT be auto-paired!
    bfp = importlib.import_module("gemma_trace.eval.build_freeform_panel")
    mm_dir = tmp_path / "phone_mismatch"
    _write_distinct_rgb_png(mm_dir / "s0" / "front.jpg", seed=77_001, size=(64, 48))
    _write_distinct_rgb_png(mm_dir / "s0" / "left.jpg", seed=77_002, size=(64, 48))
    (mm_dir / "eval.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "mm_h",
                        "scene_id": "s0",
                        "mode": "inspect",
                        "images": ["s0/front.jpg"],
                        "question": "Is the red mug visible behind the monitor?",
                        "gold_evidence": "hidden",
                        "gold_answer": "unknown",
                    }
                ),
                json.dumps(
                    {
                        "id": "mm_v",
                        "scene_id": "s0",
                        "mode": "inspect",
                        "images": ["s0/left.jpg"],
                        "question": "Is the blue stapler clearly visible from the left side?",
                        "gold_evidence": "visible",
                        "gold_answer": "yes",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    mm_items, mm_stats, _ = bfp.build_items_from_probe20_dir(mm_dir, output_images_root=tmp_path / "mm_out")
    assert len(mm_items) == 2 and mm_stats["n_flip_pairs"] == 0

    # Without --overlap-split, sealing MUST fail closed (never stamp sealed=True without firewall!)
    proc_nofw = subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "build_freeform_panel.py"),
            "--bop-source",
            f"clearpose={hc_root}",
            "--object-catalog-json",
            f"clearpose={cat_path}",
            "--bop-source",
            f"synth_multicam:cam1:CC-BY-4.0={ipd_root}",
            "--probe20-dir",
            f"phone_desk={p20_dir}",
            "--output-dir",
            str(tmp_path / "unsealed_fail"),
            "--max-items-per-scene",
            "8",
        ],
        capture_output=True,
        text=True,
    )
    assert proc_nofw.returncode != 0 and "overlap firewall" in proc_nofw.stderr

    # Verify smartphone photo was EXIF-transposed (96x64 rot-90-CW -> 64x96) and EXIF stripped!
    phone_img_rel = next(r["images"][0] for r in loaded_rows if r["source"] == "phone_desk")
    with Image.open(out_dir / phone_img_rel) as pim:
        assert pim.size == (64, 96)
        assert len(pim.getexif()) == 0

    # Verify deterministic stripped tar metadata (uid=0, gid=0, uname="", gname="")
    assert out_tar.is_file()
    with tarfile.open(out_tar, "r:gz") as tf:
        members = tf.getmembers()
        names = {m.name for m in members}
        assert "freeform_panel.jsonl" in names and "panel_manifest.json" in names
        assert all(m.uid == 0 and m.gid == 0 and m.uname == "" and m.gname == "" for m in members)


def test_build_freeform_panel_overlap_firewall_phash8_and_private_hf_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Verify verify_splits (phash<=8) fails closed on leaked images and HF upload blocks public repos."""
    bfp = importlib.import_module("gemma_trace.eval.build_freeform_panel")

    # Build a tiny generic permissive source (2 scenes)
    src_dir = tmp_path / "src"
    _write_distinct_rgb_png(src_dir / "a.png", seed=81_001)
    _write_distinct_rgb_png(src_dir / "b.png", seed=81_002)
    gen_j = src_dir / "items.jsonl"
    gen_j.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "g_a",
                        "real_scene_id": "sc_a",
                        "source": "clearpose",
                        "license": "MIT",
                        "images": ["a.png"],
                        "question": "Is the transparent pitcher clearly visible on the kitchen counter?",
                        "expected_type": "visible_fact",
                        "gold_canonical": "yes",
                        "gold_aliases": ["visible"],
                        "forbidden_contradictions": ["no", "absent"],
                    }
                ),
                json.dumps(
                    {
                        "id": "g_b",
                        "real_scene_id": "sc_b",
                        "source": "clearpose",
                        "license": "MIT",
                        "images": ["b.png"],
                        "question": "Is the frosted wineglass clearly visible near the edge?",
                        "expected_type": "visible_fact",
                        "gold_canonical": "no",
                        "gold_aliases": ["absent"],
                        "forbidden_contradictions": ["yes", "visible"],
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Disjoint train split -> PASSES firewall!
    train_ok_dir = tmp_path / "train_ok"
    _write_distinct_rgb_png(train_ok_dir / "tr.png", seed=99_999)
    tr_ok_j = train_ok_dir / "records.jsonl"
    tr_ok_j.write_text(
        json.dumps({"id": "tr_0", "images": ["tr.png"], "question": "Completely separate wooden desk kettle probe."})
        + "\n",
        encoding="utf-8",
    )
    out_ok = tmp_path / "out_ok"
    res_ok = bfp.build_and_seal_freeform_panel(
        output_dir=out_ok,
        generic_jsonls=[gen_j],
        overlap_splits={"train": [tr_ok_j]},
        enforce_minimums=False,
        phash_max_hamming=8,
    )
    assert res_ok["overlap_firewall"]["ran"] is True
    assert res_ok["overlap_firewall"]["passed"] is True
    assert res_ok["overlap_firewall"]["phash_max_hamming"] == 8
    # Below Clause 3 minimum (2 items < 100) MUST NOT stamp sealed=True!
    assert res_ok["sealed"] is False

    # Empty overlap_splits returns ran=False, passed=False (NEVER passed=True!)
    empty_fw = bfp.run_panel_overlap_firewall(out_ok / "freeform_panel.jsonl", {})
    assert empty_fw["ran"] is False and empty_fw["passed"] is False

    # Leaked image copied into train split -> FAILS CLOSED (pixel SHA-256 / pHash<=8)!
    train_bad_dir = tmp_path / "train_bad"
    leaked_panel_img = next((out_ok / "images").rglob("*.jpg"))
    train_bad_dir.mkdir(parents=True, exist_ok=True)
    (train_bad_dir / "leaked.jpg").write_bytes(leaked_panel_img.read_bytes())
    tr_bad_j = train_bad_dir / "records.jsonl"
    tr_bad_j.write_text(
        json.dumps({"id": "tr_leak", "images": ["leaked.jpg"], "question": "Unrelated question text alpha beta."})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="verify_splits firewall FAILED"):
        bfp.build_and_seal_freeform_panel(
            output_dir=tmp_path / "out_bad",
            generic_jsonls=[gen_j],
            overlap_splits={"train": [tr_bad_j]},
            enforce_minimums=False,
            phash_max_hamming=8,
        )

    # Private-only HF upload guard blocks public repo (`private=False`) and allows `private=True`
    dummy_tar = tmp_path / "dummy.tar.gz"
    dummy_tar.write_bytes(b"sealed-bytes")
    uploaded_calls: list[dict[str, Any]] = []

    class _FakeApi:
        def __init__(self, *, is_private: bool) -> None:
            self._priv = is_private

        def repo_info(self, repo_id: str, repo_type: str = "dataset") -> Any:
            return types.SimpleNamespace(id=repo_id, repo_type=repo_type, private=self._priv)

        def upload_file(self, **kwargs: Any) -> None:
            uploaded_calls.append(kwargs)

    fake_hf_pub = types.SimpleNamespace(HfApi=lambda **_kw: _FakeApi(is_private=False))
    monkeypatch.setattr(
        bfp.importlib,
        "import_module",
        lambda name: fake_hf_pub if name == "huggingface_hub" else importlib.import_module(name),
    )
    with pytest.raises(PermissionError, match="non-private"):
        bfp.upload_tar_to_private_hf(dummy_tar, repo_id="org/public-repo", path_in_repo="x.tar.gz")
    assert uploaded_calls == []

    seen_tokens: list[Any] = []

    def _mk_priv_api(**kw: Any) -> _FakeApi:
        seen_tokens.append(kw.get("token"))
        return _FakeApi(is_private=True)

    fake_hf_home = tmp_path / "hf_home_test"
    fake_hf_home.mkdir()
    (fake_hf_home / "token").write_text("oauth_stored_token_test\n", encoding="utf-8")
    monkeypatch.setenv("HF_HOME", str(fake_hf_home))
    monkeypatch.setenv("HF_TOKEN", "stale_readonly_env_token")
    fake_hf_priv = types.SimpleNamespace(HfApi=_mk_priv_api)
    monkeypatch.setattr(
        bfp.importlib,
        "import_module",
        lambda name: fake_hf_priv if name == "huggingface_hub" else importlib.import_module(name),
    )
    up_res = bfp.upload_tar_to_private_hf(dummy_tar, repo_id="org/private-repo", path_in_repo="inputs/eval/x.tar.gz")
    assert up_res["private_verified"] is True and len(uploaded_calls) == 1
    assert seen_tokens == ["oauth_stored_token_test"]


def test_build_freeform_panel_lightweight_imports_and_cli_licenses():
    """Verify build_freeform_panel.py uses ONLY stdlib + PIL at top level and --list-source-licenses works."""
    tree = ast.parse((EVAL_DIR / "build_freeform_panel.py").read_text(encoding="utf-8"))
    stdlib = set(sys.stdlib_module_names)
    allowed = {"PIL", "gemma_trace"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                assert top in stdlib or top in allowed, f"Unexpected import {top!r} in build_freeform_panel.py"
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".")[0]
            assert top in stdlib or top in allowed, f"Unexpected import {top!r} in build_freeform_panel.py"

    proc = subprocess.run(
        [sys.executable, str(EVAL_DIR / "build_freeform_panel.py"), "--list-source-licenses"],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["known_sources"]["tyol"]["spdx_license"] == "CC-BY-NC-4.0"
    assert payload["known_sources"]["hope"]["spdx_license"] == "CC-BY-SA-4.0"
    assert payload["known_sources"]["ipd"]["spdx_license"] == "conflict"
    assert payload["known_sources"]["ipd"]["status"] == "forbidden_license"
    assert payload["known_sources"]["housecat6d"]["spdx_license"] == "unknown"
    assert payload["known_sources"]["housecat6d"]["status"] == "unverified_license"
    assert payload["known_sources"]["ocid"]["spdx_license"] == "CC-BY-4.0"
    assert payload["known_sources"]["ocid"]["license_url"] == "https://doi.org/10.48436/pcbjd-4wa12"
    assert "hb" in payload["excluded_overlap_datasets"] and "ycbv" in payload["excluded_overlap_datasets"]
    assert "ycb10" in payload["excluded_overlap_datasets"]


def _write_uint16_png(path: Path, w: int, h: int, fill: int, rects: list[tuple[int, int, int, int, int]]) -> None:
    """Write a deterministic 16-bit single-channel PNG (`I;16`) populated with labeled rectangles."""
    buf = array.array("H", [fill]) * (w * h)
    for x1, y1, x2, y2, val in rects:
        for y in range(y1, y2):
            off = y * w
            for x in range(x1, x2):
                buf[off + x] = val
    if sys.byteorder == "big":
        buf.byteswap()
    im = Image.frombytes("I;16", (w, h), buf.tobytes())
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, format="PNG")


def test_build_freeform_panel_ocid_arid_rgbd_cert_ycb10_exclusion_and_cli(tmp_path: Path):
    """Verify OCID ARID10/20 RGB-D occlusion cert, YCB10 exclusion, dual-view clustering, & fixed-Photo-2 flip pairs."""
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")
    ocid_root = tmp_path / "ocid_raw"
    w, h = 160, 120
    anns: dict[str, dict[str, Any]] = {}
    sent_id = 0

    def _add_ann(
        sub: str,
        seq_p: str,
        take_id: int,
        fname: str,
        sid: int,
        cls_name: str,
        xyxy: tuple[int, int, int, int],
    ) -> None:
        nonlocal sent_id
        sent_id += 1
        anns[str(sent_id)] = {
            "sub_dataset": sub,
            "sequence_path": seq_p,
            "scene_path": f"{seq_p}/rgb/{fname}",
            "take_id": take_id,
            "scene_instance_id": sid,
            "instance_id": 1000 + sent_id,
            "class": cls_name,
            "new_class": cls_name,
            "bbox": f"[{xyxy[0]}, {xyxy[1]}, {xyxy[2]}, {xyxy[3]}]",
            "sentence": "ignored raw caption",
        }

    # Trap: YCB10 sequence MUST be permanently excluded (zero rows, counted in excluded_ycb10_records)!
    _add_ann("YCB10", "YCB10/table/bottom/seq99", 0, "result_00.png", 2, "coffee_mug", (10, 10, 40, 40))
    _add_ann("YCB10", "YCB10/table/top/seq99", 0, "result_00.png", 2, "coffee_mug", (10, 10, 40, 40))

    # 4 physical scenes x 2 dual views (bottom + top) = 8 sequences -> MUST cluster into 4 real_scene_ids!
    scene_specs = [
        ("ARID10", "ARID10/table/{view}/box/seq01", True),
        ("ARID10", "ARID10/table/{view}/box/seq02", True),
        ("ARID20", "ARID20/floor/{view}/seq01", False),
        ("ARID20", "ARID20/floor/{view}/seq02", False),
    ]
    for s_idx, (sub, seq_tpl, top_reveals_mug) in enumerate(scene_specs):
        for v_idx, vw in enumerate(("bottom", "top")):
            seq_p = seq_tpl.format(view=vw)
            seq_dir = ocid_root / seq_p
            for tid in range(4):
                fname = f"result_{tid:02d}.png"
                _write_distinct_rgb_png(
                    seq_dir / "rgb" / fname, seed=30_000 + s_idx * 100 + v_idx * 10 + tid, size=(w, h)
                )
                lbl_rects: list[tuple[int, int, int, int, int]] = []
                dep_rects: list[tuple[int, int, int, int, int]] = []

                # obj 2 = coffee_mug (left, 26x24=624 px, depth 900 mm)
                mug_hidden = tid == 3 and (vw == "bottom" or not top_reveals_mug)
                if not mug_hidden:
                    lbl_rects.append((12, 16, 38, 40, 2))
                    dep_rects.append((12, 16, 38, 40, 900))
                    _add_ann(sub, seq_p, tid, fname, 2, "coffee_mug", (12, 16, 38, 40))

                # obj 3 = keyboard (right, 28x24=672 px, depth 650 mm -> 250 mm closer than mug/banana!)
                lbl_rects.append((118, 16, 146, 40, 3))
                dep_rects.append((118, 16, 146, 40, 650))
                _add_ann(sub, seq_p, tid, fname, 3, "keyboard", (118, 16, 146, 40))

                # obj 4 = banana (added at take 1, visible at takes 1, 2, 3 -> presence flip + fixed-Photo-2 2-view!)
                if tid >= 1:
                    lbl_rects.append((54, 16, 80, 40, 4))
                    dep_rects.append((54, 16, 80, 40, 920))
                    _add_ann(sub, seq_p, tid, fname, 4, "banana", (54, 16, 80, 40))

                # obj 5 = stapler (visible takes 0..2, replaced at take 3 by FARTHER obj 7 -> FALSE occlusion trap!)
                if tid < 3:
                    lbl_rects.append((54, 68, 80, 92, 5))
                    dep_rects.append((54, 68, 80, 92, 850))
                    _add_ann(sub, seq_p, tid, fname, 5, "stapler", (54, 68, 80, 92))
                else:
                    lbl_rects.append((52, 66, 82, 94, 7))
                    dep_rects.append((52, 66, 82, 94, 1200))  # FARTHER than 850 mm -> MUST reject!
                    _add_ann(sub, seq_p, tid, fname, 7, "sponge", (52, 66, 82, 94))

                # obj 6 = cereal_box (placed at take 3 at depth 500 mm, completely covering coffee_mug on occluded views!)
                if mug_hidden:
                    lbl_rects.append((10, 14, 40, 42, 6))
                    dep_rects.append((10, 14, 40, 42, 500))  # 400 mm CLOSER than mug -> certified real occlusion!
                    _add_ann(sub, seq_p, tid, fname, 6, "cereal_box", (10, 14, 40, 42))

                _write_uint16_png(seq_dir / "label" / fname, w, h, fill=1, rects=lbl_rects)
                _write_uint16_png(seq_dir / "depth" / fname, w, h, fill=1500, rects=dep_rects)

    ann_json = tmp_path / "ocid_ref_test.json"
    ann_json.write_text(json.dumps(anns), encoding="utf-8")

    out_dir = tmp_path / "ocid_sealed"
    proc = subprocess.run(
        [
            sys.executable,
            str(EVAL_DIR / "build_freeform_panel.py"),
            "--ocid-root",
            str(ocid_root),
            "--ocid-ref-json",
            str(ann_json),
            "--output-dir",
            str(out_dir),
            "--max-items-per-scene",
            "10",
            "--no-enforce-minimums",
            "--seed",
            "42",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    # 40 items without overlap firewall MUST emit sealed=False (never stamp sealed=True unverified!)
    assert summary["sealed"] is False and summary["redistributable"] is True
    assert summary["overlap_firewall"]["ran"] is False and summary["overlap_firewall"]["passed"] is False
    # 8 sequences (4 bottom + 4 top, verified high class overlap) MUST collapse into 4 physical scenes!
    assert summary["n_scenes"] == 4
    assert summary["sources"][0]["dual_view_collapse_verified"] == 4
    assert summary["sources"][0]["dual_view_split_mismatch"] == 0
    assert summary["sources"][0]["depth_scale_mm"] == 1.0
    assert summary["n_items"] == 40  # 5 flip pairs x 2 sides x 4 scenes
    assert summary["n_flip_pairs"] == 20
    # Blind stdout discipline: zero raw object names or sentences leaked!
    for secret_tok in ("coffee mug", "cereal box", "banana", "ignored raw caption"):
        assert secret_tok not in proc.stdout

    src_rec = summary["sources"][0]
    assert src_rec["dataset"] == "ocid"
    published = json.loads((out_dir / "panel_manifest.json").read_text(encoding="utf-8"))
    assert published["sources"][0]["ocid_root"] == "."
    assert published["sources"][0]["record_url"] == src_rec["record_url"]
    assert src_rec["spdx_license"] == "CC-BY-4.0"
    assert src_rec["license_url"] == "https://doi.org/10.48436/pcbjd-4wa12"
    assert src_rec["annotation_spdx_license"] == "MIT"
    assert src_rec["excluded_ycb10_records"] == 2
    assert src_rec["ycb10_included"] == 0
    assert src_rec["depth_certified_occlusion_pairs"] == 4
    assert src_rec["multiview_top_bottom_occlusion_pairs"] == 2

    fk = summary["flip_pairs_by_kind"]
    assert fk == {
        "depth_closer_farther_flip": 4,
        "incremental_occlusion_reveal": 2,
        "incremental_presence_flip": 4,
        "multiview_top_bottom_occlusion_reveal": 2,
        "referent_swap_lr_flip": 4,
        "true_twoview_added_object": 4,
    }

    rows = ff.load_freeform_panel_jsonl(
        out_dir / "freeform_panel.jsonl", enforce_clause3_minimums=False, check_images_exist=True
    )
    assert all("ycb" not in r["real_scene_id"].lower() for r in rows)
    # False occlusion trap (`stapler` occluded by farther `sponge`) MUST NOT appear as hidden_abstain!
    hid_rows = [r for r in rows if r["expected_type"] == "hidden_abstain"]
    assert len(hid_rows) == 4
    assert all("stapler" not in r["question"].lower() and "coffee mug" in r["question"].lower() for r in hid_rows)

    # Gate 2 HIGH #5: ALL occlusion, presence, & 2-view-added pairs MUST share BYTE-IDENTICAL question strings
    # AND shared template_id across sides A and B (zero text-only shortcut!), plus balanced A/B polarity!
    occ_by_fp: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        fk_r = r.get("flip_kind")
        if fk_r in (
            "multiview_top_bottom_occlusion_reveal",
            "incremental_occlusion_reveal",
            "incremental_presence_flip",
        ):
            occ_by_fp.setdefault(r["flip_pair_id"], {})[r["flip_side"]] = r
    assert len(occ_by_fp) == 8
    for sides in occ_by_fp.values():
        assert sides["A"]["question"] == sides["B"]["question"]
        assert sides["A"]["template_id"] == sides["B"]["template_id"]

    # Verify FIXED Photo 2 invariant on every true_twoview_added_object flip pair!
    by_fp: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        if r.get("flip_kind") == "true_twoview_added_object":
            by_fp.setdefault(r["flip_pair_id"], {})[r["flip_side"]] = r
    assert len(by_fp) == 4
    for sides in by_fp.values():
        assert sides["A"]["question"] == sides["B"]["question"]
        assert sides["A"]["template_id"] == sides["B"]["template_id"]
        assert len(sides["A"]["images"]) == 2 and len(sides["B"]["images"]) == 2
        assert sides["A"]["images"][1] == sides["B"]["images"][1]  # Identical Photo 2!
        assert sides["A"]["images"][0] != sides["B"]["images"][0]  # Swapped Photo 1!
    assert {sides["A"]["gold_canonical"] for sides in by_fp.values()} == {"yes", "no"}
    assert all(
        r["flip_modality"] == "image"
        for r in rows
        if r["flip_kind"]
        in (
            "multiview_top_bottom_occlusion_reveal",
            "incremental_occlusion_reveal",
            "incremental_presence_flip",
            "true_twoview_added_object",
        )
    )
    assert all(
        r["flip_modality"] == "question"
        for r in rows
        if r["flip_kind"] in ("referent_swap_lr_flip", "depth_closer_farther_flip")
    )
    assert summary["flip_pairs_by_modality"] == {"image": 12, "question": 8}

    # Round-trip score check across all 40 emitted rows
    for r in rows:
        assert ff.score_freeform_response(r["gold_canonical"], r)["correct"] is True
        for al in r["gold_aliases"]:
            assert ff.score_freeform_response(al, r)["correct"] is True
        for ct in r["forbidden_contradictions"]:
            assert ff.score_freeform_response(ct, r)["correct"] is False

    # Direct unit test of `_ocid_opaque_box_depth_cliff_mm`: upright box (>=120 mm cliff) passes; flat box (<120 mm) fails!
    bfp = importlib.import_module("gemma_trace.eval.build_freeform_panel")
    bw, bh = 200, 180
    lbl_buf = array.array("H", [1]) * (bw * bh)
    dep_upright = array.array("H", [1100]) * (bw * bh)
    dep_flat = array.array("H", [950]) * (bw * bh)
    for y in range(40, 120):
        off = y * bw
        for x in range(60, 140):
            lbl_buf[off + x] = 6
            dep_upright[off + x] = 900  # 200 mm cliff behind top edge -> certified!
            dep_flat[off + x] = 900  # 50 mm cliff -> rejected!
    ost_box = {"x1": 60, "y1": 40, "x2": 139, "y2": 119, "px_count": 6400}
    assert bfp._ocid_opaque_box_depth_cliff_mm(lbl_buf, dep_upright, bw, bh, 6, ost_box) == 200.0
    assert bfp._ocid_opaque_box_depth_cliff_mm(lbl_buf, dep_flat, bw, bh, 6, ost_box) is None

    # Gate 2 Codex: OCID pinned 1.0 mm/unit depth validator has NO 10x cliff at 4500 vs 4501!
    assert bfp._validate_ocid_depth_mm(array.array("H", [4500] * 128)) is True
    assert bfp._validate_ocid_depth_mm(array.array("H", [4501] * 128)) is True
    assert bfp._validate_ocid_depth_mm(array.array("H", [15000] * 128)) is False

    # Gate 2 Opus: OCID path traversal (`..` / absolute) MUST raise ValueError!
    bad_ann = tmp_path / "bad_traversal.json"
    bad_ann.write_text(
        json.dumps(
            {
                "1": {
                    "sub_dataset": "ARID10",
                    "sequence_path": "ARID10/table/bottom/box/seq01",
                    "scene_path": "../escape/secret.png",
                    "take_id": 0,
                    "scene_instance_id": 2,
                    "class": "coffee_mug",
                    "bbox": "[10, 10, 40, 40]",
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe/non-relative OCID path"):
        bfp.build_items_from_ocid_source(
            ocid_root=ocid_root, annotation_jsons=[bad_ann], output_images_root=tmp_path / "bad_out"
        )

    # Gate 2 Opus: Mismatched bottom vs top classes MUST NOT collapse into one real_scene_id!
    same_ok, j_ok, n_ok = bfp._ocid_verify_dual_view_overlap(
        {0: {"objs": {2: {"cls": "coffee_mug"}, 3: {"cls": "keyboard"}}}},
        {0: {"objs": {2: {"cls": "coffee_mug"}, 3: {"cls": "keyboard"}}}},
    )
    assert same_ok is True and j_ok == 1.0 and n_ok == 1
    same_bad, j_bad, _ = bfp._ocid_verify_dual_view_overlap(
        {0: {"objs": {2: {"cls": "coffee_mug"}, 3: {"cls": "keyboard"}}}},
        {0: {"objs": {2: {"cls": "banana"}, 3: {"cls": "stapler"}}}},
    )
    assert same_bad is False and j_bad == 0.0

    # Gate 2 Codex: BOP missing visibility fields MUST NOT default to 0.0 -> is_strict_hidden=True,
    # AND duplicated visible obj_ids MUST still block sampling that obj_id as "absent"!
    parsed_miss = bfp._parse_frame_objects(
        [{"obj_id": 1, "cam_t_m2c": [0.0, 0.0, 500.0]}],
        [{"bbox_obj": [10, 10, 40, 40], "px_count_all": 900}],  # missing visib_fract & px_count_visib!
        160,
        120,
        None,
    )
    assert parsed_miss == []
    dup_root = tmp_path / "dup_bop"
    _write_distinct_rgb_png(dup_root / "000000" / "rgb" / "000000.png", seed=44_444, size=(120, 90))
    (dup_root / "000000" / "scene_camera.json").write_text(
        json.dumps({"0": {"cam_K": [600, 0, 60, 0, 600, 45, 0, 0, 1]}}), encoding="utf-8"
    )
    (dup_root / "000000" / "scene_gt.json").write_text(
        json.dumps(
            {
                "0": [
                    {"obj_id": 1, "cam_t_m2c": [-50, 0, 500]},
                    {"obj_id": 2, "cam_t_m2c": [20, 0, 500]},
                    {"obj_id": 2, "cam_t_m2c": [50, 0, 500]},  # duplicate visible obj 2!
                ]
            }
        ),
        encoding="utf-8",
    )
    (dup_root / "000000" / "scene_gt_info.json").write_text(
        json.dumps(
            {
                "0": [
                    {
                        "bbox_obj": [10, 20, 30, 30],
                        "bbox_visib": [10, 20, 30, 30],
                        "px_count_all": 700,
                        "px_count_visib": 700,
                        "visib_fract": 1.0,
                    },
                    {
                        "bbox_obj": [50, 20, 25, 25],
                        "bbox_visib": [50, 20, 25, 25],
                        "px_count_all": 600,
                        "px_count_visib": 600,
                        "visib_fract": 1.0,
                    },
                    {
                        "bbox_obj": [80, 20, 25, 25],
                        "bbox_visib": [80, 20, 25, 25],
                        "px_count_all": 600,
                        "px_count_visib": 600,
                        "visib_fract": 1.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    dup_cat = tmp_path / "dup_cat.json"
    dup_cat.write_text(json.dumps({"1": "ceramic mug", "2": "glass bowl"}), encoding="utf-8")
    dup_rows, _, _ = bfp.build_items_from_bop_source(
        dataset_name="clearpose",
        split_dir=dup_root,
        output_images_root=tmp_path / "dup_out",
        object_catalog_path=dup_cat,
    )
    # Catalog only has {1, 2} and obj 2 IS present (duplicated!), so zero "absent" glass bowl rows may be emitted!
    assert all("glass bowl" not in r["question"].lower() for r in dup_rows)


@pytest.mark.parametrize("failure", ["canonical", "alias", "contradiction"])
def test_roundtrip_errors_are_redacted(failure, monkeypatch, capsys):
    builder = importlib.import_module("gemma_trace.eval.build_freeform_panel")
    row = {
        "id": "fixture",
        "question": "CANARY_QUESTION",
        "gold_canonical": "CANARY_GOLD_SECRET_XYZ",
        "gold_aliases": ["CANARY_ALIAS_SECRET"],
        "forbidden_contradictions": ["CANARY_CONTRA_SECRET"],
    }

    def score(text, item):
        if text == item["gold_canonical"]:
            correct = failure != "canonical"
        elif text in item["gold_aliases"]:
            correct = failure != "alias"
        else:
            correct = failure == "contradiction"
        return {"correct": correct, "raw_reply": "CANARY_RAW_REPLY"}

    monkeypatch.setattr(builder._ff, "score_freeform_response", score)
    with pytest.raises(AssertionError, match=failure) as exc:
        builder._assert_row_scorer_roundtrip(row)
    captured = capsys.readouterr()
    assert "fixture" in str(exc.value)
    assert "CANARY" not in str(exc.value) + captured.out + captured.err


def test_blind_key_error_is_redacted(tmp_path, capsys):
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")
    grader = tmp_path / "grader.jsonl"
    key = tmp_path / "key.json"
    grader.write_text('{"id":"fixture","Candidate_1_correct":true,"Candidate_2_correct":false}', encoding="utf-8")
    mapping = {"Candidate_1": "base", "Candidate_2": "CANARY_BLIND_ROLE"}
    key.write_text(json.dumps({"items": {"fixture": mapping}}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid_blind_mapping") as exc:
        ff.aggregate_blinded_judgments(grader, grader, key)
    captured = capsys.readouterr()
    assert "fixture" in str(exc.value)
    assert "CANARY" not in str(exc.value) + captured.out + captured.err


@pytest.mark.parametrize("score", [2, -1, float("nan"), float("inf"), -float("inf"), "0.5", True, None])
def test_invalid_scores_are_never_counted(score):
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")
    with pytest.raises(ValueError, match="finite number"):
        ff._rec_score({"correct": True, "score": score})


def test_string_false_is_not_a_judgment(tmp_path):
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")
    grader = tmp_path / "grader.jsonl"
    grader.write_text('{"id":"x","Candidate_1_correct":"false","Candidate_2_correct":true}', encoding="utf-8")
    with pytest.raises(ValueError, match="boolean"):
        ff._read_grader_jsonl(grader, label="A")
    with pytest.raises(ValueError, match="boolean"):
        ff._rec_score({"correct": "false"})
    with pytest.raises(ValueError, match="boolean"):
        ff._rec_score({"correct": "false", "score": 1})
    with pytest.raises(ValueError, match="boolean"):
        ff.compute_cohens_kappa([False], ["false"])


def test_legacy_gate_requires_matched_blinded_shuffled_consensus(tmp_path, monkeypatch, capsys):
    ff = importlib.import_module("gemma_trace.eval.freeform_real_eval")
    panel = _build_synthetic_clause3_panel()
    panel_path = tmp_path / "panel.jsonl"
    panel_path.write_text("".join(json.dumps(row) + "\n" for row in panel), encoding="utf-8")
    main = tmp_path / "main.json"
    shuffled = tmp_path / "shuffled.json"
    output = tmp_path / "gate.json"
    base = [{**r, "correct": False} for r in panel]
    ft = [{**r, "correct": True} for r in panel]
    main.write_text(json.dumps({"base_consensus_records": base, "ft_consensus_records": ft}), encoding="utf-8")
    shuffled.write_text(json.dumps({"shuffled_consensus_records": base}), encoding="utf-8")
    args = [
        "gate", "--mode", "gate-check", "--panel-jsonl", str(panel_path), "--bootstrap-samples", "20",
        "--blinded-consensus-json", str(main), "--output-json", str(output),
    ]
    monkeypatch.setattr(sys, "argv", [*args, "--ft-shuffled-preds-jsonl", str(tmp_path / "auto.jsonl")])
    with pytest.raises(ValueError, match="matched main and shuffled"):
        ff.main()
    assert not output.exists()
    assert "PASS" not in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", [*args, "--blinded-shuffled-consensus-json", str(shuffled)])
    ff.main()
    assert json.loads(output.read_text(encoding="utf-8"))["verdict"] == "PASS"
