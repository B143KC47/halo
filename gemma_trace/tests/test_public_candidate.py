"""Verify the measured public-training study independently of the locked model's evidence."""

import json
import re
import shlex
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC = yaml.safe_load((ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))
PATH = "competition/artifacts/public_qwen_candidate.json"
ARCHIVE = ROOT / PATH
VISION = "67a46fe469185f41cc313544233992dc2c18fb5bd3c6a8abbab08d70f8cb2770"
MODEL = "d0b6059f9c6eed3768916658e256a3693d231c6f"


def read():
    assert SPEC["track"] == "ft-hf"
    assert SPEC["artifacts"].count(PATH) == 1
    guide = (ROOT / "competition/SUBMISSION.md").read_text(encoding="utf-8")
    assert f"(artifacts/{ARCHIVE.name})" in guide
    text = ARCHIVE.read_text(encoding="utf-8")
    assert text.isascii()
    assert not re.search(r"(?i)(/(?:home|users|tmp|content)/|@|[.](?:serena|codex)|hf_[a-z0-9]{20,}|sk-or-|raw_reply)", text)
    receipt = json.loads(text)
    assert receipt["schema_version"] == "qwen-public-training-study-v1"
    assert receipt["recipe"] == "q35_pub5776_r32_lr2e5_s43"
    assert receipt["original_checkpoint_revision"] == SPEC["extra"]["final_model_revision"] == MODEL
    assert receipt["train_revision"] == SPEC["extra"]["train_dataset_revision"]
    assert receipt["eval_revision"] == SPEC["extra"]["eval_dataset_revision"]
    assert receipt["decision"]["promoted"] is False
    return receipt


def test_public_candidate_training_and_recovery():
    study = read()
    train = study["training"]
    assert train["status"] == "completed"
    args = shlex.split(SPEC["finetune"]["command"])

    def arg(k):
        assert args.count(k) == 1
        return args[args.index(k) + 1]

    assert study["base_revision"] == arg("--base-revision")
    assert study["train_revision"] == arg("--train-repo-revision")
    assert study["eval_revision"] == arg("--eval-repo-revision")
    assert float(arg("--num-train-epochs")) == train["epochs"] == 1
    assert int(arg("--lora-r")) == train["rank"] == 32
    assert int(arg("--lora-alpha")) == train["alpha"] == 64
    assert int(arg("--seed")) == train["seed"] == 43
    assert float(arg("--learning-rate")) == train["learning_rate"] == 2e-5
    assert int(arg("--max-image-pixels")) == train["max_image_pixels"] == 589824
    assert train["dataset"]["effective_rows"] == train["global_step"] * train["gradient_accumulation"] == 5776
    assert train["global_step"] == 361 and train["gpu_stop_rc"] == 0
    assert train["target_families"] == ["self_attn", "linear_attn"]
    assert train["adapter"]["tensors"] == 208
    assert train["adapter"]["modules"] == 104
    assert train["adapter"]["sha256"] == "2d4fbce0d54919b447e97677d01174b024a7c72c946e9d82dc6a722f6aa1c5bb"
    assert study["first_export"]["status"] == "failed"
    assert study["first_export"]["training_repeated"] is False
    export = study["independent_export"]
    scope = study["all_tensor_comparison"]
    assert scope["adapter_sha256"] == train["adapter"]["sha256"]
    assert scope["export_manifest_sha256"] == export["weights_manifest_sha256"]
    assert scope["tensor_count"] == 775
    assert scope["changed_count"] == scope["target_count"] == 104
    assert scope["changed_self_attention"] == 32 and scope["changed_linear_attention"] == 72
    assert scope["shape_or_dtype_changes"] == scope["unexpected_changes"] == 0
    assert scope["nontarget_unchanged"] == 671
    assert export["vision_frozen_verified"] and export["vision_tensor_count"] == 333
    assert export["vision_sha256"] == VISION
    assert export["precision"] == "bf16" and export["merge_lambda"] == float(arg("--wise-ft-lambda")) == 1.0
    assert export["merged_bf16_projections"] == 104 and export["symlink_count"] == 0
    assert re.fullmatch("[0-9a-f]{64}", export["weights_manifest_sha256"])


def test_candidate_evidence_requires_independent_decision():
    study = read()
    result = study["evaluation"]
    panel = study["openrouter"]
    decision = study["decision"]
    if result["status"] == "not_verified":
        assert decision["status"] == "incomplete" and panel["status"] == "not_verified"
        assert "benchmarks" not in result and "checks" not in decision
        return

    assert result["status"] == "measured" and result["measurement_status"] == "PASS"
    assert result["protocol"] == "public_6bench" and result["public_6bench_repro"] == "WITHHELD"
    assert result["historical_7bench_protocol"] == "not_run_on_6bench_subset"
    assert result["checksums_verified"] and result["same_export_as_independent_cpu"]
    assert result["measurement_only"] and not result["anonymous_access_verified"]
    assert result["gpu_stop_rc"] == 0 and result["missing_predictions"] == 0
    assert result["n_predictions"] == 7920 and result["seeds"] == [42, 43, 44]
    scores = result["benchmarks"]
    assert set(scores) == {"tless", "ycbv", "cf_synth", "erqa", "robospatial_home", "freeform"}
    assert result["arms"]["final"]["model_is_local"]
    assert result["arms"]["base"]["model_revision"] == study["base_revision"]
    if panel["status"] == "not_verified":
        assert decision["status"] == "incomplete" and "checks" not in decision
        return

    assert panel["status"] == "measured" and panel["seed"] == 42 and panel["include_images"] is False
    assert panel["n_scenes"] == 60 and panel["n_items"] == 236
    assert panel["judge_item_records"] == 708 and panel["candidate_ratings"] == 2124
    assert panel["judge_models"] == ["deepseek/deepseek-v3.2", "meta-llama/llama-4-maverick", "cohere/command-a"]
    final = result["arms"]["final"]["benchmarks"]
    base = result["arms"]["base"]["benchmarks"]
    lo = scores["ycbv"]["paired_bootstrap_95ci_pp"]
    assert set(lo) == {"42", "43", "44"}
    assert all(v["ci_admissible"] and v["n_scenes"] == 12 for v in lo.values())
    checks = {
        "ycbv_at_least_8pp": scores["ycbv"]["delta_mean_pp"] >= 8,
        "ycbv_all_ci95_lower_positive": min(v["ci_low"] for v in lo.values()) > 0,
        "home_at_least_8pp": scores["robospatial_home"]["delta_mean_pp"] >= 8,
        "openrouter_scene_macro_at_least_10pp": panel["summary"]["delta_scene_macro_pp"] >= 10,
        "openrouter_ci95_lower_positive": panel["summary"]["ci95_low_pp"] > 0,
        "u_plus_at_most_77_42pct": final["tless"]["U_plus_pct"] <= 77.42,
        "f_plus_at_most_2pct": final["tless"]["F_plus_pct"] <= 2,
        "erqa_nonnegative_all_seeds": all(
            final["erqa"]["per_seed_pct"][s] >= base["erqa"]["per_seed_pct"][s] for s in lo
        ),
    }
    assert decision["checks"] == checks
    assert decision["status"] == "retain_incumbent" and decision["eligible"] is False
    assert sorted(decision["failed_checks"]) == sorted(k for k, passed in checks.items() if not passed)
    assert not all(checks.values())
