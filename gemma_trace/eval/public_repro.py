"""Public six-benchmark verification and aggregate receipts. No historical quality gates live here."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from statistics import mean
from typing import Any
from urllib.parse import quote
from urllib.request import Request, urlopen

PROTOCOL = "public_6bench"
HISTORICAL = "historical_7bench"
EVAL_REVISION = "ee789e082a46623f68fba98a250b2ec1cb9d9ae5"
BENCHMARKS = ("tless", "ycbv", "cf_synth", "erqa", "robospatial_home", "freeform")
SEEDS = (42, 43, 44)
ARM_RECEIPT = "public_repro_verdict.json"
PAIRED_RECEIPT = "comparison_verdict.json"
_EXTERNAL = ("erqa", "robospatial_home")
_REPO_ID = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*(?:/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?")
_SHA = re.compile(r"[a-f0-9]{40}")
_WEIGHT = re.compile(r"(?:model|pytorch_model)(?:-(\d+)-of-(\d+))?\.(?:safetensors|bin)")
# Some Hub publishers, including Qwen3.5, number shards after the first extension.
_NUMBERED_SAFE = re.compile(r"model\.safetensors-(\d+)-of-(\d+)\.safetensors")
_PROCESSOR = frozenset(
    {
        "processor_config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "tokenizer.model",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "chat_template.jinja",
    }
)


class VerificationError(ValueError):
    """Only fixed, publication-safe failure labels may be written into the receipt."""


def require(condition: Any, reason: str) -> None:
    if not condition:
        raise VerificationError(reason)


def _required_files(kind: str, files: set[str], archives: tuple[str, ...]) -> set[str]:
    if kind == "eval":
        required = set(archives)
    elif kind in _EXTERNAL:
        # External datasets are loaded at the verified revision by the native evaluator.
        required = {f for f in files if f.endswith((".parquet", ".jsonl", ".csv", ".zip"))}
        if not required:
            required = {f for f in files if f.endswith(".json") and not f.endswith("dataset_infos.json")}
    elif kind == "adapter":
        required = files & {"adapter_model.safetensors", "adapter_model.bin"}
        require(required, "adapter_weights_missing")
        required.add("adapter_config.json")
    elif kind == "processor":
        required = files & _PROCESSOR
    else:
        numbered = {f for f in files if _NUMBERED_SAFE.fullmatch(f)}
        weights = {f for f in files if _WEIGHT.fullmatch(f)} | numbered
        require(weights, "model_weights_missing")
        for filename in weights:
            match = _WEIGHT.fullmatch(filename) or _NUMBERED_SAFE.fullmatch(filename)
            if match and match[1]:
                shard, count = match.groups()
                # Do not accept an incomplete shard list, even when a previous snapshot is cached.
                require(0 < int(shard) <= int(count) <= len(weights), "incomplete_weight_shards")
                require(
                    all(
                        filename.replace(f"-{shard}-of-", f"-{i:0{len(shard)}}-of-") in files
                        for i in range(1, int(count) + 1)
                    ),
                    "incomplete_weight_shards",
                )
        required = weights | {"config.json"} | (files & _PROCESSOR)
        if numbered:
            required.add("model.safetensors.index.json")
        required.update(f for f in files if f.endswith((".safetensors.index.json", ".bin.index.json")))
    require(required and required <= files, "missing_remote_artifact")
    return required


def _probe_anonymous(kind: str, repo: str, revision: str, expected: str, archives: tuple[str, ...]) -> int:
    """Bypass local Hub caches. Resolve the revision and read a byte of every required weight shard."""
    dataset = kind in (*_EXTERNAL, "eval")
    api_path = "datasets" if dataset else "models"
    path = "datasets/" if dataset else ""
    headers = {"Cache-Control": "no-cache"}
    # Plain stdlib requests have no implicit Hub login, .netrc credentials or cookie jar.
    try:
        url = f"https://huggingface.co/api/{api_path}/{repo}/revision/{revision}"
        with urlopen(Request(url, headers=headers), timeout=30) as response:
            metadata = json.load(response)
        require(metadata.get("sha") == expected, "revision_pin_mismatch")
        require(metadata.get("private") is False and not metadata.get("gated"), "anonymous_access_blocked")
        files = {entry["rfilename"] for entry in metadata["siblings"]}
        required = _required_files(kind, files, archives)
        for filename in sorted(required):
            url = f"https://huggingface.co/{path}{repo}/resolve/{expected}/{quote(filename)}"
            request = Request(url, headers={**headers, "Range": "bytes=0-0"})
            with urlopen(request, timeout=30) as response:
                mime = response.headers.get_content_type()
                require(
                    response.status in (200, 206)
                    and mime != "text/html"
                    and (not _WEIGHT.fullmatch(filename) or not mime.startswith(("text/", "application/json")))
                    and len(response.read(1)) == 1,
                    "anonymous_file_unreadable",
                )
        return len(required)
    except VerificationError:
        raise
    except Exception:
        # HTTP errors and redirects may contain signed URLs. Never serialize the exception or response.
        raise VerificationError("anonymous_access_unverified") from None


def _has_reply(record: dict[str, Any], episodes: dict[str, dict[str, Any]]) -> bool:
    if record.get("missing_prediction") or record.get("over_envelope_skipped"):
        return False
    replies = [record.get("raw_reply")]
    if record.get("closed_loop_projected"):
        episode = episodes.get(record["id"], {})
        replies = [episode.get("step1_raw_reply")]
        if episode.get("step2_action_taken") is not None:
            replies.append(episode.get("step2_raw_reply"))
    return all(isinstance(reply, str) and reply.strip() for reply in replies)


def _verified_payload(directory: Path, manifest: dict[str, Any], bench: str, spec: dict[str, Any]) -> dict[str, Any]:
    filename = f"{bench}.json"
    require(manifest["outputs_by_benchmark"].get(bench) == filename, "missing_benchmark_output")
    content = (directory / filename).read_bytes()
    require(sha256(content).hexdigest() == manifest["output_sha256"].get(filename), "output_checksum_mismatch")
    payload = json.loads(content)
    require(
        all(
            payload.get(key) == manifest.get(key)
            for key in ("model", "model_revision", "adapter", "adapter_revision", "processor", "processor_revision")
        ),
        "output_artifact_mismatch",
    )
    require(payload.get("seeds") == list(SEEDS), "output_seed_mismatch")
    if bench in _EXTERNAL:
        pin = payload["pinned_benchmarks"][bench]
        require(
            payload.get("is_official_pinned_eval") is True
            and payload.get("data_source") == "official_pinned_hf"
            and pin["hf_repo"] == spec["hf_repo"]
            and pin["revision"] == spec["short_revision"],
            "external_revision_mismatch",
        )
        return payload["suites"][bench]
    if bench == "freeform":
        require(payload.get("shuffled_control") is False, "unexpected_shuffled_panel")
        for seed in SEEDS:
            name = f"freeform_s{seed}.preds.jsonl"
            require(payload["per_seed_preds_jsonl"].get(str(seed)) == name, "missing_freeform_predictions")
            raw = (directory / name).read_bytes()
            require(sha256(raw).hexdigest() == manifest["output_sha256"].get(name), "output_checksum_mismatch")
            predictions = [json.loads(line) for line in raw.splitlines() if line.strip()]
            scored = payload["per_seed_records"][str(seed)]
            require(
                len(predictions) == len(scored)
                and {r["id"]: r["raw_reply"] for r in predictions} == {r["id"]: r["raw_reply"] for r in scored},
                "freeform_prediction_mismatch",
            )
    else:
        require(payload.get("benchmark") == bench, "benchmark_identity_mismatch")
    return payload


def _scores(payload: dict[str, Any], spec: dict[str, Any], bench: str) -> tuple[dict[str, Any], set[str]]:
    records = payload["per_seed_records"]
    metrics = payload["per_seed_metrics"]
    seeds = {str(seed) for seed in SEEDS}
    require(set(records) == set(metrics) == seeds, "incomplete_seed_coverage")
    primary = spec["primary_metric"]
    n = spec["expected_n_items"]
    ids: set[str] = set()
    values = {}
    for seed, rows in records.items():
        current = {str(row["id"]).strip() for row in rows if row.get("id") is not None}
        require(len(rows) == len(current) == n and "" not in current, "missing_or_duplicate_items")
        require(not ids or current == ids, "seed_item_mismatch")
        ids = current
        episodes = {r["id"]: r for r in payload.get("per_seed_closed_loop_records", {}).get(seed, [])}
        require(
            not metrics[seed].get("n_missing_predictions") and all(_has_reply(row, episodes) for row in rows),
            "missing_predictions",
        )
        value = metrics[seed].get(primary)
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 100, "invalid_primary_score")
        values[seed] = value
    result = {
        "n_items": n,
        "primary_metric": primary,
        "per_seed_pct": values,
        "mean_pct": round(mean(values.values()), 3),
    }
    if bench == "tless":
        for key in ("U_plus_pct", "F_plus_pct"):
            result[key] = round(mean(float(row[key]) for row in metrics.values()), 3)
    return result, ids


def write_receipt(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class PublicAudit:
    """Check the public release and distinguish owner-authorized measurements from anonymous runs."""

    def __init__(
        self, specs: dict[str, dict[str, Any]], eval_repo: str, checksums: dict[str, str], measurement_only: bool
    ) -> None:
        self.specs = specs
        self.eval_repo = eval_repo
        self.measurement_only = measurement_only
        self.archives = tuple(specs[b]["repo_paths"][0] for b in BENCHMARKS if b not in _EXTERNAL)
        self.checksums = {Path(name).name: checksums[name] for name in self.archives}
        self.probes: dict[tuple[str, str, str], int] = {}
        self.ids: dict[str, set[str]] = {}
        self.ycbv: dict[str, dict[str, Any]] = {}
        self.arms: dict[str, dict[str, Any]] = {}
        self.started = False

    def preflight(
        self,
        model: str,
        revision: str | None,
        adapter: str | None,
        adapter_revision: str | None,
        processor: str | None,
        processor_revision: str | None,
    ) -> None:
        if self.measurement_only:
            return
        sources = [("model", model, revision), ("eval", self.eval_repo, EVAL_REVISION)]
        if adapter:
            sources.append(("adapter", adapter, adapter_revision))
        if processor and (processor, processor_revision) != (model, revision):
            sources.append(("processor", processor, processor_revision))
        sources.extend((name, self.specs[name]["hf_repo"], self.specs[name]["revision"]) for name in _EXTERNAL)
        for kind, repo, pin in sources:
            require(
                isinstance(repo, str) and _REPO_ID.fullmatch(repo) and not Path(repo).exists(), "remote_id_required"
            )
            require(pin and _SHA.fullmatch(pin), "full_revision_required")
            key = (kind, repo, pin)
            if key not in self.probes:
                requested = self.specs[kind]["short_revision"] if kind in _EXTERNAL else pin
                self.probes[key] = _probe_anonymous(kind, repo, requested, pin, self.archives)

    def receipt(self, failure: str | None = None) -> dict[str, Any]:
        passed = failure is None
        public = passed and not self.measurement_only
        return {
            "schema_version": "v5-public-6bench-repro",
            "protocol": PROTOCOL,
            "public_6bench_repro": "PASS" if public else ("WITHHELD" if passed else "FAIL"),
            "historical_7bench_protocol": "not_run_on_6bench_subset",
            "measurement_only": self.measurement_only,
            "measurement_status": "PASS" if passed else ("FAIL" if self.started else "NOT_RUN"),
            "anonymous_access_verified": public,
            "revision_pins_verified": public,
            "checksums_verified": passed,
            "failure": failure,
            "eval_repo": self.eval_repo,
            "eval_repo_revision": EVAL_REVISION,
            "seeds": list(SEEDS),
        }

    def record_arm(self, name: str, directory: Path, manifest: dict[str, Any], *, write: bool) -> dict[str, Any]:
        self.started = True
        repro = manifest["reproducibility"]
        fixtures = manifest["fixtures_and_overrides"]
        require(
            repro.get("eval_repo") == self.eval_repo and repro.get("eval_repo_revision") == EVAL_REVISION,
            "incorrect_eval_release",
        )
        require(
            repro.get("checksums_verified") is True
            and manifest["input_sha256"] == self.checksums
            and not repro.get("unverified_local_inputs"),
            "unverified_input_checksums",
        )
        require(
            not fixtures.get("explicit_jsonl_overrides")
            and not fixtures.get("use_synthetic_external_fixtures")
            and not fixtures.get("allow_offline_unit_test_vqa")
            and fixtures.get("external_is_official_pinned_eval") == dict.fromkeys(_EXTERNAL, True),
            "unofficial_benchmark_inputs",
        )
        require(
            repro.get("model_load_count") == 1
            and repro.get("injected_model_used") is False
            and repro.get("report_to") == "none",
            "invalid_execution_provenance",
        )
        if not self.measurement_only:
            require(
                repro.get("used_hf_token") is False
                and repro.get("implicit_token_disabled") is True
                and not repro.get("public_measurement_only")
                and not any(manifest.get(f"{k}_is_local") for k in ("model", "adapter", "processor")),
                "anonymous_execution_unverified",
            )
        self.preflight(
            manifest["model"],
            manifest.get("model_revision"),
            manifest.get("adapter"),
            manifest.get("adapter_revision"),
            manifest.get("processor"),
            manifest.get("processor_revision"),
        )
        for key in ("benchmarks_requested", "benchmarks_executed", "outputs_by_benchmark"):
            require(sorted(manifest[key]) == sorted(BENCHMARKS), "incomplete_benchmark_coverage")
        require(manifest["protocol"]["seeds"] == list(SEEDS), "incorrect_seeds")
        scores = {}
        for bench in BENCHMARKS:
            spec = self.specs[bench]
            payload = _verified_payload(directory, manifest, bench, spec)
            scores[bench], ids = _scores(payload, spec, bench)
            require(self.ids.setdefault(bench, ids) == ids, "paired_item_mismatch")
            if bench == "ycbv":
                self.ycbv[name] = payload["per_seed_records"]

        report = self.receipt()
        report.update(
            {
                "model": manifest["model"] if not self.measurement_only else "owner_staged",
                "model_revision": manifest["model_revision"]
                if _SHA.fullmatch(manifest.get("model_revision") or "")
                else None,
                "anonymous_model_files_checked": self.probes.get(
                    ("model", manifest["model"], manifest.get("model_revision")), 0
                ),
                "input_sha256": self.checksums,
                "external_revisions": {bench: self.specs[bench]["revision"] for bench in _EXTERNAL},
                "benchmarks": scores,
                "n_predictions": len(SEEDS) * sum(score["n_items"] for score in scores.values()),
                "missing_predictions": 0,
                "gpu_name": manifest["environment"].get("gpu_name"),
                "model_load_seconds": manifest["model_load_seconds"],
                "total_eval_wall_seconds": manifest["total_eval_wall_seconds"],
            }
        )
        self.arms[name] = report
        if write:
            write_receipt(directory / ARM_RECEIPT, report)
        return report

    def paired_receipt(self, compare: Callable[..., dict[str, Any]], bootstrap_samples: int) -> dict[str, Any]:
        base, final = self.arms["base"], self.arms["final"]
        benchmarks = {}
        for bench in BENCHMARKS:
            b, f = base["benchmarks"][bench], final["benchmarks"][bench]
            benchmarks[bench] = {
                "primary_metric": b["primary_metric"],
                "base_mean_pct": b["mean_pct"],
                "final_mean_pct": f["mean_pct"],
                "delta_mean_pp": round(f["mean_pct"] - b["mean_pct"], 3),
            }
        intervals = {}
        for seed in self.ycbv["base"]:
            paired = compare(
                self.ycbv["base"][seed],
                self.ycbv["final"][seed],
                bootstrap_samples=bootstrap_samples,
                bootstrap_seed=int(seed),
            )
            ci = paired["paired_bootstrap_95ci"]["delta_t2_t3_scene_macro_pp"]
            intervals[seed] = {
                k: ci.get(k) for k in ("point", "ci_low", "ci_high", "ci_admissible", "n_scenes", "n_boot")
            }
        benchmarks["ycbv"]["paired_bootstrap_95ci_pp"] = intervals
        return {
            **self.receipt(),
            "arms": self.arms,
            "benchmarks": benchmarks,
            "n_predictions": base["n_predictions"] + final["n_predictions"],
            "missing_predictions": 0,
        }
