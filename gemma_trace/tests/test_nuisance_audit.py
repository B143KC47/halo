"""CPU unit tests for `gemma_trace/scripts/nuisance_audit.py` (pure synthetic fixtures)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from gemma_trace.scripts import nuisance_audit as na


def _make_clean_stratum_records(
    rng: np.random.Generator,
    *,
    n_scenes: int,
    rows_per_scene: int = 1,
    task: str = "T1",
    mode: str = "inspect",
    num_images: int = 1,
    ref_frame: str = "camera",
    class_probs: tuple[float, float] = (0.5, 0.5),
    labels: tuple[str, str] = ("yes", "unknown"),
) -> list[dict[str, Any]]:
    hdris = ["hdri_01", "hdri_02", "hdri_03", "hdri_04"]
    templates = ["tpl_a", "tpl_b", "tpl_c"]
    referents = ["mug", "teapot", "lamp", "clock"]
    out: list[dict[str, Any]] = []
    for s in range(n_scenes):
        scene_id = f"{task}_{mode}_sc_{s:04d}"
        hdri = hdris[int(rng.integers(0, len(hdris)))]
        clutter_n = int(rng.integers(1, 6))
        tri_count = int(rng.integers(6000, 18000))
        roll = float(rng.normal(0.0, 2.5))
        # Per-scene random continuous nuisances (shared across rows of the same scene to test grouped CV).
        scene_nuis_a = float(rng.normal(0.0, 1.0))
        scene_nuis_b = float(rng.normal(0.0, 1.0))
        scene_cls = int(rng.choice([0, 1], p=list(class_probs)))
        for r in range(rows_per_scene):
            ans = labels[scene_cls]
            is_abs = ans == "unknown"
            tpl = templates[int(rng.integers(0, len(templates)))]
            ref = referents[int(rng.integers(0, len(referents)))]
            q = (
                f"Can you determine whether the {ref} is visible on the desk?\n"
                "[TRACE Inspect]\nEvidence: visible|hidden|absent\nAnswer: yes|no|unknown"
                if task == "T1"
                else f"Relative to the chair, is the {ref} on the left or right?"
            )
            out.append(
                {
                    "id": f"{scene_id}_r{r}",
                    "scene_id": scene_id,
                    "family_id": f"fam_{s:04d}",
                    "task_family": task,
                    "mode": mode,
                    "reference_frame": ref_frame,
                    "images": [f"img_{s}_{r}_{k}.png" for k in range(num_images)],
                    "hdri_id": hdri,
                    "environment": "indoor",
                    "template_id": tpl,
                    "question": q,
                    "semantic_answer": ans,
                    "is_unanswerable": is_abs,
                    "certificate": {
                        "clutter_count": clutter_n,
                        "tri_count": tri_count,
                        "extra": {
                            "camera_rolls_deg": [roll],
                            "target_referent": ref,
                            "exposure_ev": -1.25,
                        },
                    },
                    "nuisance": {
                        "scene_a": scene_nuis_a,
                        "scene_b": scene_nuis_b,
                        "noise_c": float(rng.normal(0.0, 1.0)),
                        # Forbidden label keys placed inside nuisance MUST be ignored.
                        "semantic_answer": ans,
                        "is_unanswerable": is_abs,
                        "gold_answer": ans,
                        "observability_tier": "O-Approx" if is_abs else "visible_clear",
                    },
                }
            )
    return out


def test_clean_balanced_and_imbalanced_multistrata_pass_with_determinism() -> None:
    """Clean leak-free records across distinct `(task, intent, format, num_images)` strata pass `ub95_pp <= +5.0`."""
    rng = np.random.default_rng(2025)
    # Well-powered clean strata (~1000 balanced scenes => SE ~1.58%, 1.96*SE ~3.1 pp <= 5.0 pp)
    # plus 450 imbalanced 85/15 scenes in T3 mcq_bare (1 img); forbidden keys inside `nuisance` are stripped.
    rows = []
    rows.extend(_make_clean_stratum_records(rng, n_scenes=1000, task="T1", mode="inspect", num_images=1))
    rows.extend(
        _make_clean_stratum_records(
            rng,
            n_scenes=450,
            task="T3",
            mode="mcq_bare",
            num_images=1,
            ref_frame="subject",
            class_probs=(0.85, 0.15),
            labels=("left", "right"),
        )
    )
    rows.extend(
        _make_clean_stratum_records(
            rng,
            n_scenes=950,
            task="T2",
            mode="inspect",
            num_images=2,
            class_probs=(0.5, 0.5),
            labels=("left", "unknown"),
        )
    )

    rep1 = na.run_nuisance_audit(
        rows,
        n_folds=5,
        n_permutations=20,
        n_boot=250,
        n_trees=7,
        max_ub95_pp=5.0,
        seed=42,
    )
    assert rep1["passed"] is True, f"Expected clean data to pass, got failures: {rep1['failed_cells']}"
    assert rep1["summary"]["total_strata"] == 3
    # T1 has 2 targets (semantic_answer, abstention), T2 has 2 targets, T3 has 1 target (abstention is single-class).
    assert rep1["summary"]["evaluable_model_cells"] == 10
    assert rep1["summary"]["failed_model_cells"] == 0
    assert rep1["summary"]["worst_ub95_pp"] is not None
    assert rep1["summary"]["worst_ub95_pp"] <= 5.0

    by_key = {s["stratum_key"]: s for s in rep1["strata"]}
    assert "T1|presence|inspect|img=1" in by_key
    assert "T2|twoview_left_right|inspect|img=2" in by_key
    assert "T3|frame_subject|mcq_bare|img=1" in by_key
    assert by_key["T3|frame_subject|mcq_bare|img=1"]["targets"]["abstention"]["status"] == "skipped_single_class"

    # Verify exact fixed-seed determinism on a fast subset.
    det_a = na.run_nuisance_audit(rows[:120], n_folds=5, n_permutations=10, n_boot=100, n_trees=5, seed=77)
    det_b = na.run_nuisance_audit(rows[:120], n_folds=5, n_permutations=10, n_boot=100, n_trees=5, seed=77)
    assert det_a == det_b, "Audit report must be 100% deterministic for fixed seed."


def test_detects_linear_nuisance_leak_on_abstention_and_answer() -> None:
    """Linear & tree models fail closed when a nuisance metadata column correlates with abstention."""
    rng = np.random.default_rng(7)
    rows = _make_clean_stratum_records(rng, n_scenes=160, task="T1", mode="inspect", num_images=1)
    for rec in rows:
        is_abs = bool(rec["is_unanswerable"])
        # Inject strong nuisance leak via `clutter_count` and `hdri_id`.
        rec["certificate"]["clutter_count"] = 8 if (is_abs and rng.random() < 0.9) else 2
        rec["hdri_id"] = "hdri_dark_leak" if (is_abs and rng.random() < 0.85) else "hdri_bright_leak"

    report = na.run_nuisance_audit(
        rows,
        n_folds=5,
        n_permutations=20,
        n_boot=200,
        n_trees=9,
        max_ub95_pp=5.0,
        seed=42,
    )
    assert report["passed"] is False
    failed_models = {(f["target"], f["model"]) for f in report["failed_cells"]}
    assert ("abstention", "linear") in failed_models
    assert ("abstention", "tree") in failed_models
    assert ("semantic_answer", "linear") in failed_models
    assert ("semantic_answer", "tree") in failed_models
    assert all(f["ub95_pp"] > 20.0 for f in report["failed_cells"])


def test_tree_model_catches_nonlinear_xor_nuisance_leak() -> None:
    """Bagged CART Gini tree detects a pure XOR interaction between continuous nuisances missed by linear models."""
    rng = np.random.default_rng(99)
    rows: list[dict[str, Any]] = []
    for s in range(240):
        x1 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.5))
        x2 = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.7, 1.5))
        y = 1 if (x1 > 0.0) != (x2 > 0.0) else 0
        if rng.random() < 0.05:
            y = 1 - y
        ans = "left" if y == 0 else "right"
        rows.append(
            {
                "id": f"xor_{s}",
                "scene_id": f"xor_sc_{s}",
                "task_family": "T3",
                "mode": "mcq_bare",
                "reference_frame": "subject",
                "images": ["v1.png"],
                "question": "Is the mug left or right of the chair?",
                "semantic_answer": ans,
                "is_unanswerable": False,
                "nuisance": {"x1": x1, "x2": x2},
            }
        )

    report = na.run_nuisance_audit(
        rows,
        feature_mode="nuisance_only",
        n_folds=5,
        n_permutations=20,
        n_boot=200,
        n_trees=15,
        tree_max_depth=4,
        max_ub95_pp=5.0,
        seed=42,
    )
    assert report["passed"] is False
    sem_models = report["strata"][0]["targets"]["semantic_answer"]["models"]
    assert sem_models["tree"]["passed"] is False
    assert sem_models["tree"]["obs_acc_pct"] >= 80.0
    assert sem_models["tree"]["ub95_pp"] > 25.0
    # Linear model stays near chance (~50%) on pure XOR.
    assert sem_models["linear"]["obs_acc_pct"] < 62.0


def test_detects_question_only_text_shortcut_and_strips_boilerplate() -> None:
    """Fold-scoped TF-IDF catches subtle phrasing leakage in `question` text and surfaces the leaking token."""
    rng = np.random.default_rng(2026)
    rows = _make_clean_stratum_records(rng, n_scenes=180, task="T1", mode="inspect", num_images=1)
    for rec in rows:
        is_abs = bool(rec["is_unanswerable"])
        cue = "obscured closely" if (is_abs and rng.random() < 0.92) else "displayed openly"
        rec["question"] = (
            f"Looking at the table, is the ceramic mug {cue} on the surface?\n"
            "[TRACE Inspect]\nEvidence: visible|hidden|absent\nAnswer: yes|no|unknown"
        )

    report = na.run_nuisance_audit(
        rows,
        feature_mode="text_only",
        n_folds=5,
        n_permutations=20,
        n_boot=200,
        n_trees=9,
        max_ub95_pp=5.0,
        seed=42,
    )
    assert report["passed"] is False
    lin = report["strata"][0]["targets"]["abstention"]["models"]["linear"]
    assert lin["passed"] is False
    assert lin["obs_acc_pct"] >= 80.0
    top_names = {f["feature"] for f in lin["top_features"]}
    assert any(tok in top_names for tok in ("txt:obscured", "txt:closely", "txt:displayed", "txt:openly"))
    # Boilerplate tokens from `[TRACE Inspect]` block were stripped.
    assert "txt:evidence" not in top_names


def test_scene_id_grouped_cv_prevents_intra_scene_memorization() -> None:
    """Repeated rows per `scene_id` sharing an identical random scene signature never cross train/val folds."""
    rng = np.random.default_rng(314)
    # 4 rows per scene * 140 scenes = 560 rows, each scene has a unique random signature & label.
    rows = _make_clean_stratum_records(rng, n_scenes=140, rows_per_scene=4, task="T1", mode="inspect", num_images=1)
    prepared = [na.prepare_record(r, i) for i, r in enumerate(rows)]
    groups = [p.group_id for p in prepared]
    y = np.asarray([1 if p.abstention == 1 else 0 for p in prepared], dtype=np.int64)
    folds = na.make_stratified_group_folds(groups, y, n_folds=5, rng=np.random.default_rng(42))

    # Strict zero scene_id overlap between every fold pair.
    assert sum(len(f) for f in folds) == len(rows)
    seen_groups: set[str] = set()
    for f in folds:
        fg = {groups[i] for i in f}
        assert seen_groups.isdisjoint(fg)
        seen_groups |= fg

    # Even with identical per-scene nuisance vectors repeated 4x, grouped CV stays near chance (~50%, p > 0.05).
    report = na.run_nuisance_audit(
        rows,
        feature_mode="nuisance_only",
        n_folds=5,
        n_permutations=20,
        n_boot=200,
        n_trees=9,
        max_ub95_pp=5.0,
        seed=42,
    )
    lin = report["strata"][0]["targets"]["abstention"]["models"]["linear"]
    tree = report["strata"][0]["targets"]["abstention"]["models"]["tree"]
    assert abs(lin["delta_pp"]) < 10.0
    assert abs(tree["delta_pp"]) < 10.0


def test_image_stats_leak_detection_underpowered_fail_closed_and_cli(tmp_path: Path) -> None:
    """`--include-image-stats` catches brightness shortcut; empty/underpowered audits fail closed; CLI exits 0/1."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    dark = Image.new("RGB", (32, 32), color=(20, 20, 20))
    bright = Image.new("RGB", (32, 32), color=(230, 230, 230))
    dark_path = img_dir / "dark.png"
    bright_path = img_dir / "bright.png"
    dark.save(dark_path)
    bright.save(bright_path)

    rows: list[dict[str, Any]] = []
    for s in range(100):
        is_abs = s % 2 == 0
        rows.append(
            {
                "id": f"im_{s}",
                "scene_id": f"im_sc_{s}",
                "task_family": "T1",
                "mode": "inspect",
                "images": ["imgs/dark.png" if is_abs else "imgs/bright.png"],
                "question": "Is the mug visible on the desk?",
                "semantic_answer": "unknown" if is_abs else "yes",
                "is_unanswerable": is_abs,
            }
        )
    jsonl_path = tmp_path / "leaky_imgs.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_json = tmp_path / "report.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gemma_trace.scripts.nuisance_audit",
            "--inputs",
            str(jsonl_path),
            "--image-root",
            str(tmp_path),
            "--include-image-stats",
            "--n-permutations",
            "15",
            "--n-boot",
            "150",
            "--n-trees",
            "7",
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["passed"] is False
    assert payload["strata"][0]["targets"]["abstention"]["models"]["linear"]["obs_acc_pct"] >= 95.0

    # Underpowered dataset (only 6 rows) fails closed by default (`0` evaluable cells), passes only with allow_empty_eval.
    tiny_fail = na.run_nuisance_audit(rows[:6], min_samples=20, min_groups=5)
    assert tiny_fail["passed"] is False
    assert tiny_fail["summary"]["evaluable_model_cells"] == 0
    assert tiny_fail["summary"]["underpowered_cells"] == 2

    tiny_ok = na.run_nuisance_audit(rows[:6], min_samples=20, min_groups=5, allow_empty_eval=True)
    assert tiny_ok["passed"] is True

    # Verify CLI --help works cleanly.
    help_proc = subprocess.run(
        [sys.executable, "-m", "gemma_trace.scripts.nuisance_audit", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--max-ub95-pp" in help_proc.stdout


def test_t2_disjoint_intents_and_camera_baseline_separated() -> None:
    """`photo1_anchor_swap_flip` (left/right) and `cross_view_side_consistency` (same/flipped) stratify separately."""
    swap_rec = na.prepare_record(
        {
            "id": "s1",
            "scene_id": "sc1",
            "task_family": "T2",
            "sub_bucket": "photo1_anchor_swap_flip",
            "mode": "mcq_bare",
            "include_abstention_option": False,
            "images": ["a.png", "b.png"],
            "question": "Is the chosen item left or right in Photo 2?",
            "semantic_answer": "left",
            "camera_baseline_deg": 78.3,
        },
        0,
    )
    cons_rec = na.prepare_record(
        {
            "id": "c1",
            "scene_id": "sc1",
            "task_family": "T2",
            "sub_bucket": "cross_view_side_consistency",
            "mode": "mcq_bare",
            "include_abstention_option": False,
            "images": ["a.png", "b.png"],
            "question": "Did the relation stay the same or flipped?",
            "semantic_answer": "same",
            "camera_baseline_deg": 78.26,
        },
        1,
    )
    assert swap_rec.stratum != cons_rec.stratum
    assert swap_rec.stratum == ("T2", "twoview_anchor_swap_lr_fc", "mcq_bare", 2)
    assert cons_rec.stratum == ("T2", "twoview_side_consistency_fc", "mcq_bare", 2)
    assert swap_rec.numeric["camera_baseline_deg"] == 78.3
    # Answer-revealing sub_buckets MUST still share the same stratum.
    hid_rec = na.prepare_record(
        {
            "id": "h1",
            "scene_id": "sc1",
            "task_family": "T1",
            "sub_bucket": "hidden",
            "mode": "inspect",
            "images": ["a.png"],
            "question": "q",
        },
        2,
    )
    vis_rec = na.prepare_record(
        {
            "id": "v1",
            "scene_id": "sc2",
            "task_family": "T1",
            "sub_bucket": "clear_visible",
            "mode": "inspect",
            "images": ["b.png"],
            "question": "q",
        },
        3,
    )
    assert hid_rec.stratum == vis_rec.stratum


def test_freeform_gold_canonical_stratification_and_forbidden_keys() -> None:
    """Free-form panel rows extract `gold_canonical`, stratify by symmetric `flip_kind`, and block label keys."""
    clean_rows: list[dict[str, Any]] = []
    for s in range(24):
        fpid = f"ocid_fp_{s:03d}"
        sid = f"ocid_scene_{s:03d}"
        shared_q = "From this photo alone, is the small bottle clearly visible on the table?"
        clean_rows.append(
            {
                "id": f"{fpid}_A",
                "real_scene_id": sid,
                "source": "ocid",
                "images": [f"img_{s}_a.png"],
                "question": shared_q,
                "expected_type": "hidden_abstain",
                "gold_canonical": "cannot tell",
                "gold_aliases": ["unknown", "not visible"],
                "forbidden_contradictions": ["yes", "no"],
                "flip_pair_id": fpid,
                "flip_side": "A",
                "flip_kind": "occlusion_view_reveal",
                "nuisance": {
                    "gold_canonical": "cannot tell",
                    "expected_type": "hidden_abstain",
                    "flip_side": "A",
                    "pair_role": "flip_a",
                    "obj_a_is_left_in_f2": True,
                },
            }
        )
        clean_rows.append(
            {
                "id": f"{fpid}_B",
                "real_scene_id": sid,
                "source": "ocid",
                "images": [f"img_{s}_b.png"],
                "question": shared_q,
                "expected_type": "visible_fact",
                "gold_canonical": "yes",
                "gold_aliases": ["visible", "present"],
                "forbidden_contradictions": ["no"],
                "flip_pair_id": fpid,
                "flip_side": "B",
                "flip_kind": "occlusion_view_reveal",
                "nuisance": {
                    "gold_canonical": "yes",
                    "expected_type": "visible_fact",
                    "flip_side": "B",
                    "pair_role": "flip_b",
                    "obj_a_is_left_in_f2": False,
                },
            }
        )

    pr_a = na.prepare_record(clean_rows[0], 0, group_key="real_scene_id")
    pr_b = na.prepare_record(clean_rows[1], 1, group_key="real_scene_id")
    assert pr_a.stratum == ("freeform", "occlusion_view_reveal", "freeform_nl", 1)
    assert pr_a.stratum == pr_b.stratum
    assert pr_a.semantic_answer == "cannot tell"
    assert pr_a.abstention == 1
    assert pr_b.semantic_answer == "yes"
    assert pr_b.abstention == 0
    assert pr_a.pair_id == "ocid_fp_000"
    for forbidden in ("gold_canonical", "expected_type", "flip_side", "pair_role", "obj_a_is_left_in_f2"):
        assert f"nuis_{forbidden}" not in pr_a.numeric
        assert f"nuis_{forbidden}" not in pr_a.categorical

    rep_clean = na.run_nuisance_audit(
        clean_rows,
        group_key="real_scene_id",
        feature_mode="combined",
        n_folds=4,
        n_permutations=20,
        n_boot=150,
        n_trees=5,
        seed=42,
    )
    assert rep_clean["passed"] is True
    for target in ("semantic_answer", "abstention"):
        for mk in ("linear", "tree"):
            mres = rep_clean["strata"][0]["targets"][target]["models"][mk]
            assert mres["permutation_strategy"] == "paired_within_group"
            assert mres["delta_pp"] == 0.0
            assert mres["ub95_pp"] == 0.0

    # Divergent hidden vs visible wording inside flip pairs must fail closed.
    leaky_rows = [dict(r) for r in clean_rows]
    for r in leaky_rows:
        if r["flip_side"] == "A":
            r["question"] = "Behind the tall cardboard box, can you tell whether the bottle is there?"
        else:
            r["question"] = "Is the bottle sitting openly in front on the table?"
    rep_leaky = na.run_nuisance_audit(
        leaky_rows,
        group_key="real_scene_id",
        feature_mode="text_only",
        n_folds=4,
        n_permutations=20,
        n_boot=150,
        n_trees=5,
        seed=42,
    )
    assert rep_leaky["passed"] is False
    assert rep_leaky["strata"][0]["targets"]["abstention"]["models"]["linear"]["obs_acc_pct"] == 100.0


def test_blind_mode_redacts_all_tokens_features_labels_and_levels(tmp_path: Path) -> None:
    """`--blind` emits aggregate metrics/counts only with zero raw tokens, features, IDs, or class/level strings."""
    rows: list[dict[str, Any]] = []
    for s in range(30):
        fpid = f"secret_pair_55_{s:02d}"
        sid = f"secret_scene_66_{s:02d}"
        rows.append(
            {
                "id": f"secret_row_id_77_{s}_a",
                "real_scene_id": sid,
                "source": "secret_src_11",
                "template_id": "secret_tpl_999",
                "prompt_profile": "secret_prof_p9",
                "hdri_id": "secret_hdri_33",
                "target_referent": "secret_obj_22",
                "images": [f"secret_dir/secret_img_44_{s}_a.png"],
                "question": "Can you see XYZSECRET_TOKEN_ALPHA clearly right now?",
                "expected_type": "visible_fact",
                "gold_canonical": "secret_ans_zebra",
                "flip_pair_id": fpid,
                "flip_side": "A",
                "flip_kind": "referent_swap_lr_flip",
                "mean_luma": 0.25,
            }
        )
        rows.append(
            {
                "id": f"secret_row_id_77_{s}_b",
                "real_scene_id": sid,
                "source": "secret_src_11",
                "template_id": "secret_tpl_888",
                "prompt_profile": "secret_prof_p8",
                "hdri_id": "secret_hdri_34",
                "target_referent": "secret_obj_23",
                "images": [f"secret_dir/secret_img_44_{s}_b.png"],
                "question": "Can you see XYZSECRET_TOKEN_BETA clearly right now?",
                "expected_type": "visible_fact",
                "gold_canonical": "secret_ans_koala",
                "flip_pair_id": fpid,
                "flip_side": "B",
                "flip_kind": "referent_swap_lr_flip",
                "mean_luma": 0.78,
            }
        )
    in_jsonl = tmp_path / "sealed_synth.jsonl"
    in_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_json = tmp_path / "blind_report.json"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gemma_trace.scripts.nuisance_audit",
            "--inputs",
            str(in_jsonl),
            "--group-key",
            "real_scene_id",
            "--blind",
            "--check-crosstabs",
            "--n-folds",
            "4",
            "--n-permutations",
            "15",
            "--n-boot",
            "100",
            "--n-trees",
            "5",
            "--output-json",
            str(out_json),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    raw_file = out_json.read_text(encoding="utf-8")
    combined_out = proc.stdout + "\n" + proc.stderr + "\n" + raw_file

    sentinels = (
        "xyzsecret",
        "token_alpha",
        "token_beta",
        "secret_ans_zebra",
        "secret_ans_koala",
        "secret_tpl_999",
        "secret_tpl_888",
        "secret_prof_p9",
        "secret_prof_p8",
        "secret_row_id_77",
        "secret_scene_66",
        "secret_pair_55",
        "secret_dir",
        "secret_img_44",
        "secret_hdri_33",
        "secret_obj_22",
        "secret_src_11",
        "txt:",
        "cat:",
    )
    low_out = combined_out.lower()
    for token in sentinels:
        assert token not in low_out, f"Blind mode leaked sentinel substring {token!r}"

    rep = json.loads(raw_file)
    assert rep["blind_mode"] is True
    assert rep["config"]["blind"] is True
    assert rep["passed"] is False
    assert len(rep["failed_cells"]) >= 2
    assert all(fc["top_features"] == [] for fc in rep["failed_cells"])
    sem = rep["strata"][0]["targets"]["semantic_answer"]
    assert set(sem["class_counts"].keys()) == {"class_0", "class_1"}
    for mk in ("linear", "tree"):
        mres = sem["models"][mk]
        assert mres["top_features"] == []
        for metric in ("obs_acc_pct", "perm_mean_acc_pct", "delta_pp", "perm_p_value", "ub95_pp"):
            assert isinstance(mres[metric], (int, float))
    tpl_ct = next(ct for ct in rep["crosstabs"] if ct["target"] == "semantic_answer" and ct["factor"] == "template_id")
    assert tpl_ct["flagged"] is True
    assert set(tpl_ct["contingency"].keys()) == {"level_0", "level_1"}
    assert all(set(row.keys()) == {"class_0", "class_1"} for row in tpl_ct["contingency"].values())
    luma_ct = next(ct for ct in rep["crosstabs"] if ct["target"] == "semantic_answer" and ct["factor"] == "mean_luma")
    assert set(luma_ct["per_class_stats"].keys()) == {"class_0", "class_1"}


def test_explicit_single_class_and_underpowered_reporting() -> None:
    """Single-class, zero-label, and underpowered strata are explicitly reported (never silently skipped)."""
    rows: list[dict[str, Any]] = []
    # Stratum 1: single-class semantic_answer & single-class abstention.
    for s in range(25):
        rows.append(
            {
                "id": f"sc_{s}",
                "scene_id": f"sc_g_{s}",
                "task_family": "T3",
                "mode": "mcq_bare",
                "images": ["a.png"],
                "question": "Left or right?",
                "semantic_answer": "left",
                "is_unanswerable": False,
            }
        )
    # Stratum 2: missing answer keys entirely (0 classes).
    for s in range(10):
        rows.append(
            {
                "id": f"na_{s}",
                "scene_id": f"na_g_{s}",
                "task_family": "T1",
                "mode": "short_answer",
                "images": ["a.png"],
                "question": "Visible?",
            }
        )
    # Stratum 3: underpowered binary stratum (6 rows < min_samples=20).
    for s in range(6):
        is_abs = s % 2 == 0
        rows.append(
            {
                "id": f"up_{s}",
                "scene_id": f"up_g_{s}",
                "task_family": "T1",
                "mode": "inspect",
                "images": ["a.png"],
                "question": "Visible?",
                "semantic_answer": "unknown" if is_abs else "yes",
                "is_unanswerable": is_abs,
            }
        )

    rep = na.run_nuisance_audit(rows, min_samples=20, min_groups=5, allow_empty_eval=True)
    assert rep["passed"] is True
    assert rep["summary"]["single_class_cells"] == 4
    assert len(rep["single_class_cells"]) == 4
    assert rep["summary"]["underpowered_cells"] == 2
    assert len(rep["underpowered_cells"]) == 2
    assert len(rep["underpowered_cell_details"]) == 2
    by_sc_id = {c["cell_id"]: c for c in rep["single_class_cells"]}
    assert by_sc_id["T3|spatial|mcq_bare|img=1::semantic_answer"]["n_classes"] == 1
    assert by_sc_id["T1|presence|short_answer|img=1::semantic_answer"]["n_classes"] == 0

    rep_fail_sc = na.run_nuisance_audit(
        rows,
        min_samples=20,
        min_groups=5,
        allow_empty_eval=True,
        fail_on_single_class=True,
    )
    assert rep_fail_sc["passed"] is False
    assert any("single-class" in reason for reason in rep_fail_sc["failure_reasons"])


def _make_orthogonal_swap_pairs(n_pairs: int = 32, *, alias_obj_a_to_tpl: bool = False) -> list[dict[str, Any]]:
    """Build paired BOP-v2-style `photo1_anchor_swap_flip` records (32 pairs = 2 exact 2x4x2x2 blocks)."""
    rows: list[dict[str, Any]] = []
    modes = ("mcq_bare", "short_answer")
    profiles = ("P0", "P1")
    schedule = [
        (m, t_i, prof, obj_a_left)
        for m in modes
        for t_i in range(4)
        for prof in profiles
        for obj_a_left in (False, True)
    ]
    for p_idx in range(n_pairs):
        mode, t_i, prof, obj_a_left = schedule[p_idx % len(schedule)]
        if alias_obj_a_to_tpl:
            # Exact regression of Gate-2 [CRITICAL #1] `(p_idx // 2) % 2` aliasing `obj_a_is_left_in_f2` with `t_i`.
            obj_a_left = (t_i % 2) == 0
        pgrp = f"pgrp_{p_idx:03d}"
        sid = f"bop_sc_{p_idx:03d}"
        luma = 0.25 + 0.015 * float(p_idx % 16)
        q = f"In Photo 2, template {t_i}: is the chosen item left or right of the anchor?"
        for role, ans in (("flip_a", "left"), ("flip_b", "right")):
            rows.append(
                {
                    "id": f"{pgrp}_{role}",
                    "scene_id": sid,
                    "pair_group_id": pgrp,
                    "pair_role": role,
                    "task_family": "T2",
                    "sub_bucket": "photo1_anchor_swap_flip",
                    "mode": mode,
                    "include_abstention_option": False,
                    "prompt_profile": prof,
                    "template_id": f"bop_v2_t2_swap_flip_{mode}_{t_i}",
                    "images": [f"f1_{p_idx}_{role}.png", f"f2_{p_idx}.png"],
                    "question": q,
                    "semantic_answer": ans,
                    "is_unanswerable": False,
                    "mean_luma": luma,
                    "certificate": {"obj_a_is_left_in_f2": obj_a_left},
                }
            )
    return rows


def test_check_crosstabs_balanced_pass_and_catches_all_five_imbalances() -> None:
    """`--check-crosstabs` passes orthogonal pairs and flags imbalances/aliasing across all 5 factors."""
    balanced = _make_orthogonal_swap_pairs(n_pairs=64, alias_obj_a_to_tpl=False)
    rep_ok = na.run_nuisance_audit(
        balanced,
        n_folds=4,
        n_permutations=15,
        n_boot=100,
        n_trees=5,
        check_crosstabs=True,
        seed=42,
    )
    assert rep_ok["summary"]["crosstab_passed"] is True, f"Unexpected alerts: {rep_ok['crosstab_alerts']}"
    assert rep_ok["summary"]["crosstab_checks_evaluated"] >= 6
    assert rep_ok["crosstab_alerts"] == []
    assert rep_ok["passed"] is True

    # [CRITICAL #1] Exact alias: semantic_answer is 50/50 per template, yet obj_a_is_left_in_f2 == (t_i % 2 == 0).
    aliased = _make_orthogonal_swap_pairs(n_pairs=64, alias_obj_a_to_tpl=True)
    rep_alias = na.run_nuisance_audit(
        aliased,
        n_folds=4,
        n_permutations=15,
        n_boot=100,
        n_trees=5,
        check_crosstabs=True,
        seed=42,
    )
    assert rep_alias["passed"] is False
    assert rep_alias["summary"]["crosstab_passed"] is False
    alias_hits = [
        a
        for a in rep_alias["crosstab_alerts"]
        if a["target"] == "obj_a_eq_left_in_f2" and a["factor"] == "template_id"
    ]
    assert alias_hits, f"Expected obj_a_eq_left_in_f2 vs template_id alias alert, got {rep_alias['crosstab_alerts']}"
    assert alias_hits[0]["cramers_v"] == 1.0
    assert alias_hits[0]["exact_alias"] is True
    assert alias_hits[0]["pair_deduplicated"] is True

    # Inject label imbalance for each remaining factor: template_id, prompt_profile, mode (cross-mode pool),
    # mean_luma, and obj_a_eq_left_in_f2 vs semantic_answer.
    base_single: list[dict[str, Any]] = []
    for s in range(60):
        is_abs = s % 2 == 0
        base_single.append(
            {
                "id": f"ct_{s}",
                "scene_id": f"ct_sc_{s}",
                "task_family": "T1",
                "mode": "inspect" if (s // 2) % 2 == 0 else "short_answer",
                "template_id": f"tpl_{(s // 4) % 2}",
                "prompt_profile": "P0" if (s // 2) % 2 == 0 else "P1",
                "images": [f"img_{s}.png"],
                "question": "Is the mug visible?",
                "semantic_answer": "unknown" if is_abs else "yes",
                "is_unanswerable": is_abs,
                "mean_luma": 0.30 + 0.01 * float((s // 2) % 15),
                "certificate": {"obj_a_is_left_in_f2": (s // 2) % 2 == 0},
            }
        )

    for factor_case in ("template_id", "prompt_profile", "mode", "mean_luma", "obj_a_eq_left_in_f2"):
        skewed = [dict(r, certificate=dict(r["certificate"])) for r in base_single]
        for s, r in enumerate(skewed):
            is_abs = bool(r["is_unanswerable"])
            flip_noise = s % 10 == 0
            sig = (not is_abs) if flip_noise else is_abs
            if factor_case == "template_id":
                r["template_id"] = "tpl_hid" if sig else "tpl_vis"
            elif factor_case == "prompt_profile":
                r["prompt_profile"] = "P1" if sig else "P0"
            elif factor_case == "mode":
                r["mode"] = "inspect" if sig else "short_answer"
            elif factor_case == "mean_luma":
                r["mean_luma"] = 0.20 if sig else 0.85
            elif factor_case == "obj_a_eq_left_in_f2":
                r["certificate"]["obj_a_is_left_in_f2"] = sig
        rep_sk = na.run_nuisance_audit(
            skewed,
            n_folds=4,
            n_permutations=10,
            n_boot=50,
            n_trees=3,
            max_ub95_pp=100.0,  # isolate crosstab gate failure specifically
            check_crosstabs=True,
            seed=42,
        )
        assert rep_sk["passed"] is False, f"Expected crosstab gate failure for skewed {factor_case}"
        assert any(a["factor"] == factor_case for a in rep_sk["crosstab_alerts"]), (
            f"Missing alert for factor={factor_case}: {rep_sk['crosstab_alerts']}"
        )
        if factor_case == "mode":
            assert any(
                a["scope"] == "pool:T1|presence|*|img=1" and a["factor"] == "mode" for a in rep_sk["crosstab_alerts"]
            )
        if factor_case == "mean_luma":
            l_alert = next(a for a in rep_sk["crosstab_alerts"] if a["factor"] == "mean_luma")
            assert abs(float(l_alert["point_biserial_r"])) > 0.7


def test_paired_within_scene_permutation_and_ci_statistic_parity() -> None:
    """Codex #290 regression: mixed scenes keep homogeneous scenes intact; pairs flip in-pair; CI matches null."""
    # (a) 10 homogeneous 3-row scenes + 1 mixed 4-row scene -> homogeneous scenes MUST stay homogeneous!
    y_list: list[int] = []
    g_list: list[str] = []
    for s in range(10):
        lbl = s % 2
        y_list.extend([lbl, lbl, lbl])
        g_list.extend([f"hom_{s}"] * 3)
    y_list.extend([0, 0, 1, 1])
    g_list.extend(["mixed_0"] * 4)
    y_arr = np.asarray(y_list, dtype=np.int64)

    _, _, _, strategy = na._build_permutation_plan(y_arr, g_list)
    assert strategy == "within_group+homogeneous_group"
    rng = np.random.default_rng(123)
    saw_change_hom = False
    saw_change_mix = False
    for _ in range(40):
        yp = na._permute_labels_respecting_groups(y_arr, g_list, rng)
        for s in range(10):
            sl = yp[3 * s : 3 * s + 3]
            assert len(set(sl.tolist())) == 1, f"Homogeneous scene hom_{s} split into {sl.tolist()}"
        assert sorted(yp[30:].tolist()) == [0, 0, 1, 1]
        assert int(np.sum(yp[:30] == 1)) == 15
        if not np.array_equal(yp[:30], y_arr[:30]):
            saw_change_hom = True
        if not np.array_equal(yp[30:], y_arr[30:]):
            saw_change_mix = True
    assert saw_change_hom and saw_change_mix

    # (b) Within-group pairs flip strictly inside each pair; cross-group pair does NOT couple scenes.
    y_pair = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64)
    g_pair = ["sc_0", "sc_0", "sc_0", "sc_0", "sc_1", "sc_1", "sc_2", "sc_3"]
    p_pair = ["p0", "p0", "p1", "p1", "p2", "p2", "cross_p", "cross_p"]
    _, _, _, p_strat = na._build_permutation_plan(y_pair, g_pair, pair_ids=p_pair)
    assert p_strat == "paired_within_group+homogeneous_group"
    for _ in range(40):
        yp = na._permute_labels_respecting_groups(y_pair, g_pair, rng, pair_ids=p_pair)
        assert set(yp[0:2].tolist()) == {0, 1}
        assert set(yp[2:4].tolist()) == {0, 1}
        assert set(yp[4:6].tolist()) == {0, 1}
        assert set(yp[6:8].tolist()) == {0, 1}

    # (c) `_scene_clustered_excess_ci` uses `perm_item_true_hit` as a zero-mean-shifted control variate
    # (Carbon #292 reconciliation): cancels spurious class-prior composition variance on imbalanced strata
    # while keeping `delta_pp == (obs_acc - perm_null_mean) * 100` exact even when shift != 0.
    imb_obs = np.asarray([1.0] * 17 + [0.0] * 3, dtype=np.float64)
    imb_true_hit = imb_obs.copy()
    imb_groups = [f"g_{i}" for i in range(20)]
    d_pp, lo, u1, hi = na._scene_clustered_excess_ci(imb_obs, imb_true_hit, 0.85, imb_groups, 100, rng)
    assert abs(d_pp) < 1e-9 and abs(lo) < 1e-9 and abs(u1) < 1e-9 and abs(hi) < 1e-9

    d_shift, lo_s, _, hi_s = na._scene_clustered_excess_ci(imb_obs, imb_true_hit, 0.80, imb_groups, 100, rng)
    assert abs(d_shift - 5.0) < 1e-9 and abs(lo_s - 5.0) < 1e-9 and abs(hi_s - 5.0) < 1e-9


def test_next_action_gold_next_audited_and_detects_leak() -> None:
    """`next_action` (`gold_next` / `Next:` line) is audited alongside `semantic_answer` & `abstention`."""
    # Fallback extraction from Inspect `answer` string when `gold_next` is omitted.
    pr_fallback = na.prepare_record(
        {
            "id": "fb_1",
            "scene_id": "fb_sc_1",
            "task_family": "T1",
            "mode": "inspect",
            "images": ["v1.png"],
            "question": "Is the mug visible?",
            "answer": "Evidence: hidden\nSeen: none\nNext: behind\nAnswer: unknown",
            "nuisance": {"gold_next": "behind", "next_action": "behind"},
        },
        0,
    )
    assert pr_fallback.next_action == "behind"
    assert pr_fallback.semantic_answer == "unknown"
    assert "nuis_gold_next" not in pr_fallback.categorical
    assert "nuis_next_action" not in pr_fallback.categorical

    # Single-class `gold_next == "none"` is explicitly reported in `single_class_cells`, whereas absent is `skipped_absent`.
    vis_only = [
        {
            "id": f"vo_{s}",
            "scene_id": f"vo_sc_{s}",
            "task_family": "T1",
            "mode": "inspect",
            "images": ["v1.png"],
            "question": "Is the mug visible?",
            "semantic_answer": "yes" if s % 2 == 0 else "no",
            "is_unanswerable": False,
            "gold_next": "none",
        }
        for s in range(24)
    ]
    rep_vo = na.run_nuisance_audit(vis_only, n_folds=4, n_permutations=10, n_boot=50, n_trees=3, max_ub95_pp=100.0)
    assert rep_vo["strata"][0]["targets"]["next_action"]["status"] == "skipped_single_class"
    assert any(c["cell_id"].endswith("::next_action") for c in rep_vo["single_class_cells"])

    # Leaky `gold_next` correlated with `template_id` & `camera_rolls_deg` fails closed (+ crosstabs + blind redaction).
    actions = ("left", "right", "above", "none")
    leaky_next: list[dict[str, Any]] = []
    for s in range(80):
        act = actions[s % 4]
        is_abs = act != "none"
        leaky_next.append(
            {
                "id": f"ln_{s}",
                "scene_id": f"ln_sc_{s}",
                "task_family": "T1",
                "mode": "inspect",
                "template_id": f"tpl_next_{act}",
                "images": ["v1.png"],
                "question": "Can you see the small lamp behind the shelf?",
                "semantic_answer": "unknown" if is_abs else "yes",
                "is_unanswerable": is_abs,
                "gold_next": act,
                "certificate": {"extra": {"camera_rolls_deg": [float((s % 4) * 5.0 - 7.5)]}},
            }
        )
    rep_ln = na.run_nuisance_audit(
        leaky_next,
        n_folds=4,
        n_permutations=15,
        n_boot=100,
        n_trees=5,
        check_crosstabs=True,
        blind=True,
        seed=42,
    )
    assert rep_ln["passed"] is False
    na_tgt = rep_ln["strata"][0]["targets"]["next_action"]
    assert na_tgt["status"] == "failed"
    assert na_tgt["n_classes"] == 4
    assert set(na_tgt["class_counts"].keys()) == {"class_0", "class_1", "class_2", "class_3"}
    assert na_tgt["models"]["linear"]["obs_acc_pct"] >= 95.0
    assert na_tgt["models"]["linear"]["top_features"] == []
    assert any(a["target"] == "next_action" and a["factor"] == "template_id" for a in rep_ln["crosstab_alerts"])
    assert "tpl_next_" not in json.dumps(rep_ln)


def test_image_stat_cache_opens_each_unique_image_once(tmp_path: Path, monkeypatch: Any) -> None:
    """`run_nuisance_audit(..., include_image_stats=True)` caches per-image PIL stats across repeated rows."""
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (24, 24), color=(40, 40, 40)).save(img_dir / "a.png")
    Image.new("RGB", (24, 24), color=(200, 200, 200)).save(img_dir / "b.png")

    rows = [
        {
            "id": f"c_{i}",
            "scene_id": f"c_sc_{i}",
            "task_family": "T1",
            "mode": "inspect",
            "images": ["imgs/a.png" if i % 2 == 0 else "imgs/b.png"],
            "question": "Is the cup visible?",
            "semantic_answer": "yes" if (i // 2) % 2 == 0 else "unknown",
            "is_unanswerable": (i // 2) % 2 == 1,
        }
        for i in range(24)
    ]

    orig_open = na.Image.open
    open_calls = 0

    def _counting_open(*args: Any, **kwargs: Any) -> Any:
        nonlocal open_calls
        open_calls += 1
        return orig_open(*args, **kwargs)

    monkeypatch.setattr(na.Image, "open", _counting_open)
    rep = na.run_nuisance_audit(
        rows,
        image_root=tmp_path,
        include_image_stats=True,
        n_folds=4,
        n_permutations=8,
        n_boot=40,
        n_trees=3,
        seed=42,
    )
    assert open_calls == 2, f"Expected 2 cached PIL opens across 24 rows, got {open_calls}"
    assert rep["summary"]["total_records"] == 24

    # Cached features match uncached single-record extraction identically.
    cache: dict[Path, dict[str, float] | None] = {}
    p_cached = na.prepare_record(rows[0], 0, image_root=tmp_path, include_image_stats=True, image_stat_cache=cache)
    p_cached_2 = na.prepare_record(rows[2], 2, image_root=tmp_path, include_image_stats=True, image_stat_cache=cache)
    p_uncached = na.prepare_record(rows[0], 0, image_root=tmp_path, include_image_stats=True)
    assert p_cached.numeric == p_uncached.numeric == p_cached_2.numeric
