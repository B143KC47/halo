"""Make sure the documented evaluation commands exercise the pinned public protocol."""

import importlib
import json
import re
import shlex
from pathlib import Path, PurePosixPath

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPETITION = ROOT / "competition"
MANIFEST = yaml.safe_load((COMPETITION / "submission.yaml").read_text(encoding="utf-8"))
GUIDE = (COMPETITION / "SUBMISSION.md").read_text(encoding="utf-8")
BENCHMARKS = "tless,ycbv,cf_synth,erqa,robospatial_home,freeform"


@pytest.mark.parametrize("mode", ["both", "eval"])
def test_public_commands_match_guide_and_expected_inputs(mode):
    command = MANIFEST["run"]["command"] if mode == "both" else MANIFEST["finetune"]["eval_command"]
    assert "--protocol public_6bench" in command
    assert GUIDE.splitlines().count(command) == 1
    step_d = importlib.import_module("gemma_trace.eval.run_step_d_suite")

    argv = shlex.split(command)
    assert argv[:3] == ["python", "-m", "gemma_trace.eval.run_step_d_suite"]
    options = step_d.build_arg_parser().parse_args(argv[3:])
    assert options.mode == mode
    assert options.protocol == "public_6bench"
    assert not {"--allow-hf-token", "--measurement-only"}.intersection(argv)
    assert argv[argv.index("--benchmarks") + 1] == BENCHMARKS
    assert argv[argv.index("--seeds") + 1] == "42,43,44"
    assert options.require_checksums
    assert ROOT / options.checksums_file == step_d.PUBLIC_EVAL_CHECKSUMS
    assert options.eval_repo == step_d.PUBLIC_EVAL_REPO
    assert options.eval_repo_revision == MANIFEST["extra"]["eval_dataset_revision"]
    assert options.eval_repo_revision == "ee789e082a46623f68fba98a250b2ec1cb9d9ae5"
    checkpoint = options.final_model if mode == "both" else options.model
    revision = options.final_revision if mode == "both" else options.model_revision
    assert MANIFEST["finetune"]["checkpoint"] == f"https://huggingface.co/{checkpoint}"
    assert revision == MANIFEST["extra"]["final_model_revision"]
    assert re.fullmatch("[a-f0-9]{40}", revision)
    if mode == "both":
        assert options.base_model == MANIFEST["extra"]["model"]
        assert re.fullmatch("[a-f0-9]{40}", options.base_revision)
    output = PurePosixPath(argv[argv.index("--output-dir") + 1])
    assert output.is_absolute() and ".." not in output.parts
    assert output.is_relative_to("/tmp/halo_out")


def test_published_pins_and_commands_share_one_release():
    recipe = MANIFEST["finetune"]["command"]
    assert GUIDE.splitlines().count(recipe) == 1
    for name, value in MANIFEST["extra"].items():
        if name.endswith("_revision"):
            assert re.fullmatch("[a-f0-9]{40}", value)
            assert f"`{value}`" in GUIDE
    assert MANIFEST["extra"]["train_dataset_revision"] in recipe
    assert MANIFEST["extra"]["eval_dataset_revision"] in recipe
    assert MANIFEST["extra"]["trajectories_revision"] in MANIFEST["trajectories"][0]


def test_historical_receipt_keeps_the_original_gate_results():
    filename = "competition/artifacts/step_d_aggregate_receipt.json"
    assert filename in MANIFEST["artifacts"]
    history = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    assert history["track"] == MANIFEST["track"]
    assert len(history["benchmarks"]) == 7
    assert set(history["benchmarks"]) == {*BENCHMARKS.split(","), "general_check"}
    assert history["overall_passed"] is (not history["failed_clauses"])
    assert history["overall_verdict"] == ("PASS" if history["overall_passed"] else "FAIL")
    assert history["clause_5_reproducibility"]["passed"] is True
    assert history["base_arm_summary"] and history["final_arm_summary"] and history["timing_sec"]
    assert all(set(bench["per_seed_summaries"]) == {"42", "43", "44"} for bench in history["benchmarks"].values())


def test_six_benchmark_evidence_distinguishes_access_from_execution():
    files = [p for p in MANIFEST["artifacts"] if p.startswith("competition/artifacts/public_6bench_")]
    assert len(files) == 1
    filename = files[0]
    assert f"(artifacts/{Path(filename).name})" in GUIDE
    report = json.loads((ROOT / filename).read_text(encoding="utf-8"))
    assert report["track"] == MANIFEST["track"]
    assert report["requested_revision"] == MANIFEST["extra"]["final_model_revision"]
    assert report["protocol"] == "public_6bench"
    assert report["historical_7bench_protocol"] == "not_run_on_6bench_subset"
    if report["measurement_status"] == "NOT_RUN":
        assert filename.endswith("_preflight.json")
        assert report["execution"] == "not_run"
        assert "benchmarks" not in report and "n_predictions" not in report
    else:
        assert filename.endswith("_receipt.json")
        assert report["measurement_status"] == "PASS"
        assert report["eval_repo_revision"] == MANIFEST["extra"]["eval_dataset_revision"]
        assert report["checksums_verified"] is True
        assert report["n_predictions"] == 7920
        assert report["missing_predictions"] == 0
        assert set(report["benchmarks"]) == set(BENCHMARKS.split(","))
        assert report["seeds"] == [42, 43, 44]
        if report["public_6bench_repro"] == "PASS":
            assert report["anonymous_access_verified"] and report["revision_pins_verified"]
            assert not report["measurement_only"]
            return
        assert report["measurement_only"] and report["public_6bench_repro"] == "WITHHELD"
        assert report["gpu_stop_rc"] == 0
    access = report.get("access_evidence", report)
    assert access["model"] == MANIFEST["finetune"]["checkpoint"].removeprefix("https://huggingface.co/")
    for mode in ("anonymous_preflight", "finetune_eval_preflight"):
        probe = access[mode]
        assert probe["eval_repo_revision"] == MANIFEST["extra"]["eval_dataset_revision"]
        assert probe["seeds"] == [42, 43, 44]
        assert probe["returncode"] != 0
        assert probe["failure"] == "anonymous_access_blocked"
        assert probe["public_6bench_repro"] == "FAIL"
        assert probe["anonymous_access_verified"] is False
        assert probe["measurement_status"] == "NOT_RUN"


def test_release_artifacts_are_local_files_and_all_claims_are_registered():
    artifacts = MANIFEST["artifacts"]
    assert len(set(artifacts)) == len(artifacts)
    for name in artifacts:
        path = ROOT / name
        assert path.is_file() and path.resolve().is_relative_to(ROOT)
    assert {"competition/artifacts/step_d_aggregate_receipt.json", "competition/openrouter_blind.py"} <= set(artifacts)
    assert "competition/artifacts/openrouter_disagreement_summary.json" in artifacts
    assert "6,372 candidate ratings across 2,124 completed judge-item records" in MANIFEST["partner"]["used"]
    if MANIFEST["track"] == "ft-gemma":
        assert "competition/artifacts/modal_usage_summary.json" in artifacts
    if MANIFEST["track"] == "ft-hf":
        filename = "competition/artifacts/public_train_rehearsal.json"
        assert filename in artifacts
        record = json.loads((ROOT / filename).read_text(encoding="utf-8"))
        assert record["train"] == MANIFEST["extra"]["train_dataset_revision"]
        assert record["eval"] == MANIFEST["extra"]["eval_dataset_revision"]
        rows = record["dataset"]
        assert rows["unique_rows"] == rows["visual_rows"] + rows["text_rows_unique"] == 5456
        assert rows["effective_rows"] == rows["visual_rows"] + rows["text_rows_unique"] * 2 == 5776
        assert record["split"]["raw_total_violations"] == record["ngram_overlap"]["4"]["synth_val"]["visual"]
        assert record["split"]["hard_violations"] == record["ngram_overlap"]["8"]["synth_val"]["total"] == 0
        assert sum(p["rows"] for p in record["evaluation_checks"]["evaluation"].values()) == 1320
