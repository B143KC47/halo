"""Exercise the public driver offline, including the real per-arm writer and the paired YCB-V bootstrap."""

from __future__ import annotations

import io
import json
import sys
from email.message import Message
from pathlib import Path
from types import SimpleNamespace

import pytest

from gemma_trace.eval import eval_trace as et
from gemma_trace.eval import external_robot_eval as ext
from gemma_trace.eval import freeform_real_eval as ff
from gemma_trace.eval import public_repro as public
from gemma_trace.eval import run_step_d_suite as driver
from gemma_trace.tests.test_run_step_d_suite import _build_full_passing_suite, _build_real_spatial_records

_BASE = "a" * 40
_FINAL = "b" * 40
_COMMON = [
    "--protocol",
    "public_6bench",
    "--eval-repo",
    driver.PUBLIC_EVAL_REPO,
    "--eval-repo-revision",
    public.EVAL_REVISION,
    "--bootstrap-samples",
    "10",
]
_BOTH = [
    *_COMMON,
    "--mode",
    "both",
    "--base-model",
    "org/base",
    "--base-revision",
    _BASE,
    "--final-model",
    "org/final",
    "--final-revision",
    _FINAL,
]
_EVAL = [*_COMMON, "--mode", "eval", "--model", "org/final", "--model-revision", _FINAL]


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _compare(root):
    return [
        "--mode",
        "compare",
        "--compare-base-dir",
        str(root / "base"),
        "--compare-final-dir",
        str(root / "final"),
        "--bootstrap-samples",
        "10",
        "--output-dir",
        str(root),
    ]


def _fails(argv, path):
    with pytest.raises(SystemExit) as stopped:
        driver.main(argv)
    assert stopped.value.code != 0
    receipt = _read(path)
    assert receipt["public_6bench_repro"] == "FAIL"
    return receipt["failure"]


def test_explicit_and_default_history_fail_when_only_six_are_present(tmp_path, capsys):
    base, final, _, _ = _build_full_passing_suite(tmp_path)
    for directory in (base, final):
        path = directory / "run_manifest.json"
        manifest = _read(path)
        for key in ("general_check", "freeform_shuffled"):
            manifest["outputs_by_benchmark"].pop(key, None)
        path.write_text(json.dumps(manifest), encoding="utf-8")
    reports = []
    for protocol in ([], ["--protocol", "historical_7bench"]):
        driver.main([*_compare(tmp_path), *protocol])
        stdout = capsys.readouterr().out
        assert "OVERALL_PASS" in stdout and "PUBLIC_6BENCH_REPRO" not in stdout
        reports.append(_read(tmp_path / public.PAIRED_RECEIPT))
    assert reports[0] == reports[1]
    assert reports[0]["overall_pass"] is False
    assert {"clause_2_general_zero_drop", "clause_3_freeform_panel", "clause_5_reproducibility"} <= set(
        reports[0]["failed_clauses"]
    )
    assert reports[0]["clause_verdicts"]["clause_5_reproducibility"]["all_7_core_benchmarks_present"] is False


@pytest.fixture
def hub(monkeypatch):
    state = SimpleNamespace(gated=False, requests=[], fail_shard=False, incomplete=False, wrong_pin=False)
    archives = [
        driver.BENCHMARK_SPECS[b]["repo_paths"][0] for b in public.BENCHMARKS if b not in driver.EXTERNAL_BENCHMARKS
    ]
    externals = {
        driver.BENCHMARK_SPECS[b]["short_revision"]: driver.BENCHMARK_SPECS[b]["revision"]
        for b in driver.EXTERNAL_BENCHMARKS
    }

    def get(request, **kwargs):
        assert not request.has_header("Authorization")
        url = request.full_url
        state.requests.append(url)
        if "/api/" in url:
            pin = url.split("/")[-1]
            if "/models/" in url:
                files = ["config.json", "model-00001-of-00002.safetensors"]
                if not state.incomplete:
                    files.append("model-00002-of-00002.safetensors")
            else:
                files = archives if pin == public.EVAL_REVISION else ["data/test.parquet"]
            return io.BytesIO(
                json.dumps(
                    {
                        "sha": _BASE if state.wrong_pin and pin in externals else externals.get(pin, pin),
                        "gated": "manual" if state.gated and "org/final" in url else False,
                        "private": False,
                        "siblings": [{"rfilename": f} for f in files],
                    }
                ).encode()
            )
        assert request.get_header("Range") == "bytes=0-0"
        if state.fail_shard and "00002-of-00002" in url:
            raise OSError("https://example.invalid/redirect?signature=secret-marker")
        response = io.BytesIO(b"x")
        response.status = 206
        response.headers = Message()
        response.headers["Content-Type"] = "application/octet-stream"
        return response

    monkeypatch.setattr(public, "urlopen", get)
    return state


@pytest.fixture
def offline(monkeypatch, hub):
    """Replace only the Hub, model calls and sealed data. Keep the actual manifest/output writers."""
    hub.loads = []
    checksums = driver.parse_checksums_file(driver.PUBLIC_EVAL_CHECKSUMS)

    def inputs(benchmarks, **kwargs):
        assert kwargs["require_checksums"] and kwargs["checksums"] == checksums
        paths = {b: None if b in driver.EXTERNAL_BENCHMARKS else Path(b) for b in benchmarks}
        hashes = {Path(key).name: digest for key, digest in checksums.items() if "vqa_ocr" not in key}
        return {
            "resolved_jsonls": paths,
            "skipped_optional": [],
            "omitted_benchmarks": {},
            "input_sha256": hashes,
            "local_checksums_applicable": True,
            "all_local_inputs_verified": True,
            "verified_local_inputs": list(hashes),
            "unverified_local_inputs": [],
            "checksums_status": "verified",
            "explicit_jsonl_overrides": {},
        }

    def load(model, adapter, **kwargs):
        hub.loads.append((model, kwargs["token"]))
        return model, object()

    def records(bench):
        n = driver.BENCHMARK_SPECS[bench]["expected_n_items"]
        return [{"id": f"sealed-id-{i}", "raw_reply": "sealed-reply"} for i in range(n)]

    def score(model, processor, rows, **kwargs):
        name = rows[0]
        score = 20.0 if model == "org/base" else 40.0
        if name == "cf_synth":
            return {"cf_bundle_acc_pct": score}, records(name), []
        rows = _build_real_spatial_records(
            name, driver.BENCHMARK_SPECS[name]["expected_n_items"], t2_ok_ratio=score / 100, t3_ok_ratio=score / 100
        )
        return et.compute_v45_metrics(rows, bootstrap_samples=0), rows, []

    def external(**kw):
        name = kw["suite"]
        result = {
            "model": kw["model_path"],
            "model_revision": kw["revision"],
            "seeds": kw["seeds"],
            "is_official_pinned_eval": True,
            "data_source": "official_pinned_hf",
            "pinned_benchmarks": {name: ext.EXTERNAL_ROBOT_BENCHMARKS[name]},
            "suites": {
                name: {
                    "per_seed_records": {str(s): records(name) for s in kw["seeds"]},
                    "per_seed_metrics": {str(s): {"native_acc_pct": 30} for s in kw["seeds"]},
                }
            },
        }
        kw["output_json"].write_text(json.dumps(result), encoding="utf-8")
        return result

    monkeypatch.setenv("HALO_FLEX_SLIDING", "0")
    monkeypatch.setattr(driver, "resolve_benchmark_inputs", inputs)
    monkeypatch.setattr(driver, "_set_global_seed", lambda seed: None)
    monkeypatch.setattr(driver, "_release_gpu_memory", lambda: None)
    monkeypatch.setattr(driver, "_collect_environment_metadata", lambda: {"gpu_name": "test only"})
    monkeypatch.setattr(et, "load_model_and_processor", load)
    monkeypatch.setattr(et, "load_custom_jsonl", lambda path: [path.name])
    monkeypatch.setattr(et, "evaluate_dataset_rows", score)
    monkeypatch.setattr(ext, "run_external_suite_cli_flow", external)
    monkeypatch.setattr(ff, "load_freeform_panel_jsonl", lambda *args, **kwargs: records("freeform"))
    monkeypatch.setattr(ff, "run_vlm_on_freeform_panel", lambda rows, **kwargs: (rows, rows, 0.1))
    monkeypatch.setattr(ff, "summarize_scored_freeform_records", lambda rows, **kwargs: {"scene_macro_acc_pct": 50})
    return hub


def test_public_both_and_compare_preserve_scores_without_claiming_historical_success(tmp_path, offline, capsys):
    driver.main([*_BOTH, "--output-dir", str(tmp_path)])
    assert offline.loads == [("org/base", False), ("org/final", False)]
    assert sum(url.endswith(".safetensors") for url in offline.requests) == 4
    assert sum(url.endswith(".tar.gz") for url in offline.requests) == 4
    assert sum(url.endswith(".parquet") for url in offline.requests) == 2
    stdout = capsys.readouterr().out
    assert "PUBLIC_6BENCH_REPRO: PASS" in stdout
    assert "historical_7bench_protocol: not_run_on_6bench_subset" in stdout and "OVERALL_PASS" not in stdout
    receipt = _read(tmp_path / public.PAIRED_RECEIPT)
    assert not {"overall_pass", "clause_verdicts", "failed_clauses"}.intersection(receipt)
    assert receipt["n_predictions"] == 7920 and receipt["missing_predictions"] == 0
    assert receipt["anonymous_access_verified"] and receipt["checksums_verified"] and receipt["revision_pins_verified"]
    assert receipt["benchmarks"]["cf_synth"]["delta_mean_pp"] == 20
    assert receipt["benchmarks"]["ycbv"]["paired_bootstrap_95ci_pp"]["42"]["ci_low"] is not None
    assert "sealed-id-" not in json.dumps(receipt) and "sealed-reply" not in json.dumps(receipt)
    assert str(tmp_path) not in json.dumps(receipt)
    for arm in ("base", "final"):
        assert _read(tmp_path / arm / public.ARM_RECEIPT) == receipt["arms"][arm]
    driver.main([*_compare(tmp_path), "--protocol", public.PROTOCOL])
    assert _read(tmp_path / public.PAIRED_RECEIPT) == receipt
    offline.gated = True
    assert _fails([*_compare(tmp_path), "--protocol", public.PROTOCOL], tmp_path / public.PAIRED_RECEIPT) == (
        "anonymous_access_blocked"
    )


def test_public_eval_checks_exact_single_arm(tmp_path, offline, capsys):
    driver.main(
        [*_EVAL, "--benchmarks", ",".join(public.BENCHMARKS), "--seeds", "42,43,44", "--output-dir", str(tmp_path)]
    )
    assert offline.loads == [("org/final", False)]
    receipt = _read(tmp_path / public.ARM_RECEIPT)
    assert "PUBLIC_6BENCH_REPRO: PASS" in capsys.readouterr().out
    assert receipt["n_predictions"] == 3960 and receipt["missing_predictions"] == 0
    assert receipt["anonymous_model_files_checked"] == 3
    assert receipt["model_revision"] == _FINAL
    assert set(receipt["benchmarks"]) == set(driver.CORE_SEVEN_BENCHMARKS) - {"general_check"}


@pytest.mark.parametrize(
    ("flag", "reason"),
    [
        ("gated", "anonymous_access_blocked"),
        ("incomplete", "incomplete_weight_shards"),
        ("fail_shard", "anonymous_access_unverified"),
        ("wrong_pin", "revision_pin_mismatch"),
    ],
)
def test_cached_weights_cannot_mask_gates_or_broken_shards(tmp_path, offline, capsys, flag, reason):
    setattr(offline, flag, True)
    assert _fails([*_BOTH, "--output-dir", str(tmp_path)], tmp_path / public.PAIRED_RECEIPT) == reason
    assert offline.loads == []
    assert _read(tmp_path / public.PAIRED_RECEIPT)["measurement_status"] == "NOT_RUN"
    streams = capsys.readouterr()
    assert "secret-marker" not in streams.out + streams.err and "PASS" not in streams.out


@pytest.mark.parametrize("option", ["--measurement-only", "--allow-hf-token"])
def test_owner_measurements_cannot_be_promoted_to_public_receipts(tmp_path, offline, capsys, option):
    driver.main([*_BOTH, option, "--output-dir", str(tmp_path)])
    assert not offline.requests and len(offline.loads) == 2
    assert offline.loads[-1][1] is (None if option == "--allow-hf-token" else False)
    assert "PUBLIC_6BENCH_REPRO: WITHHELD" in capsys.readouterr().out
    receipt = _read(tmp_path / public.PAIRED_RECEIPT)
    assert not receipt["anonymous_access_verified"] and receipt["measurement_status"] == "PASS"
    assert receipt["arms"]["base"]["public_6bench_repro"] == "WITHHELD"
    assert _fails([*_compare(tmp_path), "--protocol", public.PROTOCOL], tmp_path / public.PAIRED_RECEIPT) == (
        "anonymous_execution_unverified"
    )


@pytest.mark.parametrize(
    "invalid",
    [
        ["--seeds", "42,43"],
        ["--seeds", "42,42,44"],
        ["--benchmarks", "tless,ycbv,cf_synth,erqa,freeform"],
        ["--model-revision", "main"],
        ["--eval-repo-revision", "0" * 40],
        ["--synthetic-external-fixtures"],
        ["--freeform-jsonl", "fixture.jsonl"],
        ["--adapter", "org/adapter"],
        ["--processor", "org/processor"],
    ],
)
def test_invalid_public_inputs_stop_before_load(tmp_path, offline, invalid):
    assert _fails([*_EVAL, *invalid, "--output-dir", str(tmp_path)], tmp_path / public.ARM_RECEIPT)
    assert not offline.loads


def test_owner_staged_local_model_is_redacted_and_cannot_sign_off(tmp_path, offline):
    local = tmp_path / "private-directory-marker"
    local.mkdir()
    argv = [*_COMMON, "--model", str(local), "--output-dir", str(tmp_path)]
    assert _fails(argv, tmp_path / public.ARM_RECEIPT) == "remote_id_required"
    driver.main([*argv, "--measurement-only"])
    receipt = _read(tmp_path / public.ARM_RECEIPT)
    assert receipt["public_6bench_repro"] == "WITHHELD" and receipt["measurement_status"] == "PASS"
    assert receipt["anonymous_model_files_checked"] == 0 and receipt["model_revision"] is None
    assert "private-directory-marker" not in json.dumps(receipt) and not offline.requests


def test_freeform_sidecar_must_match_the_scored_replies(tmp_path, offline):
    driver.main([*_BOTH, "--output-dir", str(tmp_path)])
    directory = tmp_path / "final"
    output = directory / "freeform_s43.preds.jsonl"
    lines = output.read_text(encoding="utf-8").splitlines()
    output.write_text("\n".join(lines[:-1]), encoding="utf-8")
    path = directory / "run_manifest.json"
    manifest = _read(path)
    manifest["output_sha256"][output.name] = driver.compute_file_sha256(output)
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert _fails([*_compare(tmp_path), "--protocol", public.PROTOCOL], tmp_path / public.PAIRED_RECEIPT) == (
        "freeform_prediction_mismatch"
    )


def test_projected_closed_loop_needs_replies_for_every_step_taken():
    row = {"id": "sample", "closed_loop_projected": True}
    episode = {"step1_raw_reply": "abstain"}
    assert public._has_reply(row, {"sample": episode})
    episode["step2_action_taken"] = "left"
    assert not public._has_reply(row, {"sample": episode})
    episode["step2_raw_reply"] = "visible"
    assert public._has_reply(row, {"sample": episode})


def test_private_runtime_exceptions_never_print_signed_redirects(tmp_path, offline, monkeypatch, capsys):
    def fail(**kwargs):
        sys.stderr.write("https://example.invalid/redirect?signature=secret-marker")
        raise ValueError("sensitive-detail")

    monkeypatch.setattr(driver, "run_single_arm", fail)
    assert _fails([*_EVAL, "--allow-hf-token", "--output-dir", str(tmp_path)], tmp_path / public.ARM_RECEIPT)
    captured = capsys.readouterr()
    output = captured.out + captured.err + (tmp_path / public.ARM_RECEIPT).read_text(encoding="utf-8")
    assert "secret-marker" not in output and "sensitive-detail" not in output


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        ("blank", "missing_predictions"),
        ("flagged", "missing_predictions"),
        ("over_budget", "missing_predictions"),
        ("duplicate_id", "missing_or_duplicate_items"),
        ("absent_row", "missing_or_duplicate_items"),
        ("seed", "incomplete_seed_coverage"),
        ("external_pin", "external_revision_mismatch"),
        ("artifact", "output_artifact_mismatch"),
        ("stale_hash", "output_checksum_mismatch"),
        ("measurement", "anonymous_execution_unverified"),
        ("injected", "invalid_execution_provenance"),
        ("unchecked", "unverified_input_checksums"),
        ("input_digest", "paired_protocol_mismatch"),
        ("mismatch", "paired_protocol_mismatch"),
    ],
)
def test_compare_rechecks_predictions_hashes_inputs_and_provenance(tmp_path, offline, damage, reason):
    driver.main([*_BOTH, "--output-dir", str(tmp_path)])
    root = tmp_path / "final"
    path = root / "erqa.json"
    data = _read(path)
    manifest = _read(root / "run_manifest.json")
    records = data["suites"]["erqa"]["per_seed_records"]
    rows = records["44"]
    if damage == "blank":
        rows[0]["raw_reply"] = " "
    elif damage == "flagged":
        rows[0]["missing_prediction"] = True
    elif damage == "over_budget":
        rows[0]["over_envelope_skipped"] = True
    elif damage == "duplicate_id":
        rows[1]["id"] = rows[0]["id"]
    elif damage == "absent_row":
        rows.pop()
    elif damage == "seed":
        records.pop("43")
    elif damage == "external_pin":
        data["pinned_benchmarks"]["erqa"]["revision"] = "main"
    elif damage == "artifact":
        data["model_revision"] = _BASE
    elif damage == "stale_hash":
        rows[0]["raw_reply"] = "modified"
    elif damage == "measurement":
        manifest["reproducibility"]["public_measurement_only"] = True
    elif damage == "injected":
        manifest["reproducibility"]["injected_model_used"] = True
    elif damage == "unchecked":
        manifest["reproducibility"]["checksums_verified"] = False
    elif damage == "input_digest":
        manifest["input_sha256"]["tless_real_val.tar.gz"] = "0" * 64
    elif damage == "mismatch":
        manifest["protocol"]["prompt_mode"] = "train_aligned"
    path.write_text(json.dumps(data), encoding="utf-8")
    if damage != "stale_hash":
        manifest["output_sha256"][path.name] = driver.compute_file_sha256(path)
    (root / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert (
        _fails(
            [*_compare(tmp_path), "--protocol", public.PROTOCOL, "--allow-protocol-mismatch"],
            tmp_path / public.PAIRED_RECEIPT,
        )
        == reason
    )


def test_qwen_checkpoint_probes_every_real_shard_and_index(monkeypatch):
    files = {
        "config.json",
        "model.safetensors.index.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "chat_template.jinja",
        "vocab.json",
        "merges.txt",
        *(f"model.safetensors-{i:05d}-of-00004.safetensors" for i in range(1, 5)),
    }
    seen = set()

    def get(request, **kwargs):
        assert not request.has_header("Authorization")
        if "/api/models/" in request.full_url:
            data = {"sha": _BASE, "private": False, "gated": False, "siblings": [{"rfilename": f} for f in files]}
            return io.BytesIO(json.dumps(data).encode())
        assert request.get_header("Range") == "bytes=0-0"
        seen.add(request.full_url.split("/")[-1])
        response = io.BytesIO(b"x")
        response.status = 206
        response.headers = Message()
        response.headers["Content-Type"] = "application/octet-stream"
        return response

    monkeypatch.setattr(public, "urlopen", get)
    assert public._probe_anonymous("model", "Qwen/Qwen3.5-9B", _BASE, _BASE, ()) == len(files)
    assert seen == files


@pytest.mark.parametrize("missing", range(1, 5))
def test_qwen_missing_shard_cannot_be_hidden_by_another_layout(missing):
    files = {"config.json", "model.safetensors.index.json", "model.safetensors"}
    files.update(f"model.safetensors-{i:05d}-of-00004.safetensors" for i in range(1, 5) if i != missing)
    with pytest.raises(public.VerificationError, match="incomplete_weight_shards"):
        public._required_files("model", files, ())


def test_qwen_sharded_checkpoint_requires_its_index():
    files = {"config.json", *(f"model.safetensors-{i:05d}-of-00004.safetensors" for i in range(1, 5))}
    with pytest.raises(public.VerificationError, match="missing_remote_artifact"):
        public._required_files("model", files, ())
