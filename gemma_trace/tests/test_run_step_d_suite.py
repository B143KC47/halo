"""CPU unit tests for Step-D eval fixes (#397/#398), single-load driver, and wf_prediction_accounting."""

from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import pytest
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gemma_trace.eval import eval_trace as et  # noqa: E402
from gemma_trace.eval import external_robot_eval as ext  # noqa: E402
from gemma_trace.eval import freeform_real_eval as ff  # noqa: E402
from gemma_trace.eval import general_check as gc_mod  # noqa: E402
from gemma_trace.eval import run_step_d_suite as step_d  # noqa: E402

_SCRATCH_DIR_ENV = os.environ.get("GEMMA_TRACE_SCRATCH_DIR", "").strip()
WF_SCRIPT_PATH: Path | None = (Path(_SCRATCH_DIR_ENV) / "wf_prediction_accounting.py") if _SCRATCH_DIR_ENV else None


# ---------------------------------------------------------------------------
# Lightweight Fake VLM / Processor Helpers (CPU-only, zero weights)
# ---------------------------------------------------------------------------
class _FakeTokenizer:
    image_token = "<|image|>"

    def __init__(self) -> None:
        self._id_to_text: dict[int, str] = {}
        self._next_id = 100

    def register(self, text: str) -> int:
        tok = self._next_id
        self._next_id += 1
        self._id_to_text[tok] = text
        return tok

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 7 if tok == "<|image|>" else 1

    def decode(self, ids: Any, skip_special_tokens: bool = False) -> str:
        _ = skip_special_tokens
        vals = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return "".join(self._id_to_text.get(int(v), "") for v in vals)


class _FakeProcessor:
    def __init__(self, soft_tokens: int = 280) -> None:
        self.tokenizer = _FakeTokenizer()
        self.image_seq_length = soft_tokens
        self.image_processor = SimpleNamespace(max_soft_tokens=soft_tokens, image_seq_length=soft_tokens)
        self.last_prompt = ""

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        _ = (tokenize, add_generation_prompt, enable_thinking)
        parts: list[str] = []
        for m in messages:
            c = m.get("content", "")
            if isinstance(c, list):
                for item in c:
                    if item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
            else:
                parts.append(str(c))
        return "\n".join(parts)

    def __call__(
        self,
        *,
        text: list[str],
        images: Any = None,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
    ) -> dict[str, torch.Tensor]:
        _ = (return_tensors, add_special_tokens)
        self.last_prompt = text[0]
        toks = [1, 2, 3]
        if images:
            toks.extend([7] * int(self.image_processor.max_soft_tokens))
        return {"input_ids": torch.tensor([toks], dtype=torch.long)}


class _FakeModel:
    def __init__(self, processor: _FakeProcessor, reply_fn: Any) -> None:
        self._processor = processor
        self._reply_fn = reply_fn
        self._emb = SimpleNamespace(weight=torch.zeros(1, device="cpu"))
        self.generate_kwargs_seen: list[dict[str, Any]] = []

    def get_input_embeddings(self) -> Any:
        return self._emb

    def eval(self) -> _FakeModel:
        return self

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.generate_kwargs_seen.append({k: v for k, v in kwargs.items() if not torch.is_tensor(v)})
        inp = kwargs["input_ids"]
        reply = self._reply_fn(self._processor.last_prompt)
        tid = self._processor.tokenizer.register(reply)
        return torch.cat([inp, torch.tensor([[tid]], dtype=torch.long)], dim=1)


def _make_tiny_jpg(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="JPEG")
    return path


def _write_tar_gz(tar_path: Path, src_files: dict[str, bytes]) -> str:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w:gz") as tf:
        for arcname, data in src_files.items():
            ti = tarfile.TarInfo(name=arcname)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return step_d.compute_file_sha256(tar_path)


# ---------------------------------------------------------------------------
# 1. Regex parity (#6): <|channel>thought\s*...
# ---------------------------------------------------------------------------
def test_thought_regex_whitespace_parity() -> None:
    samples = [
        ("<|channel>thought<channel|>yes", "yes"),
        ("<|channel>thought inline reasoning<channel|>no", "no"),
        ("<|channel>thought\r\nline1\nline2<channel|>left", "left"),
        ("<|channel>thought\t tabbed<channel|>42", "42"),
        ("answer<|channel>thought trailing unclosed", "answer"),
        ("answer<|channel>thought", "answer"),
    ]
    for raw, expected in samples:
        clean_et, _ = et.strip_thinking_and_specials(raw)
        clean_ff, _ = ff.strip_thinking_and_specials(raw)
        clean_gc = gc_mod.strip_thinking_preserve_tools(raw)
        assert clean_et.strip() == expected
        assert clean_ff.strip() == expected
        assert clean_gc.strip() == expected


# ---------------------------------------------------------------------------
# 2. eval_trace.py --external-suite passes ALL seeds + do_sample + cache_dir (#1, #7)
# ---------------------------------------------------------------------------
def test_eval_trace_external_suite_forwards_all_seeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def _fake_flow(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {}

    monkeypatch.setattr(ext, "run_external_suite_cli_flow", _fake_flow)
    out_json = tmp_path / "ext_out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_trace.py",
            "--external-suite",
            "erqa",
            "--model",
            "dummy/model",
            "--seeds",
            "42,43,44",
            "--do-sample",
            "--external-cache-dir",
            str(tmp_path / "hf_cache"),
            "--output-json",
            str(out_json),
        ],
    )
    et.main()
    assert captured["seed"] == 42
    assert captured["seeds"] == [42, 43, 44]
    assert captured["do_sample"] is True
    assert captured["cache_dir"] == str(tmp_path / "hf_cache")

    # Duplicate seeds rejected fail-closed
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_trace.py",
            "--external-suite",
            "erqa",
            "--model",
            "dummy/model",
            "--seeds",
            "42,42",
            "--output-json",
            str(out_json),
        ],
    )
    with pytest.raises(ValueError, match="Duplicate seed"):
        et.main()


# ---------------------------------------------------------------------------
# 3. external_robot_eval.py single-load multi-seed + do_sample + paired compare (#3)
# ---------------------------------------------------------------------------
def test_external_robot_eval_single_load_multiseed_and_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc = _FakeProcessor(soft_tokens=560)
    load_calls: list[str] = []

    def _make_loader(reply_letter: str) -> Any:
        def _loader(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
            _ = (args, kwargs)
            load_calls.append(reply_letter)
            return _FakeModel(proc, lambda _p: reply_letter), proc

        return _loader

    base_out = tmp_path / "ext_base.json"
    ft_out = tmp_path / "ext_ft.json"
    cmp_out = tmp_path / "ext_cmp.json"

    monkeypatch.setattr(et, "load_model_and_processor", _make_loader("A"))
    base_payload = ext.run_external_suite_cli_flow(
        suite="erqa",
        model_path="dummy/base",
        use_synthetic_fixtures=True,
        synthetic_fixture_dir=tmp_path / "fx",
        seeds=[42, 43, 44],
        do_sample=True,
        bootstrap_samples=50,
        output_json=base_out,
    )
    assert len(load_calls) == 1
    assert base_payload["seeds"] == [42, 43, 44]
    assert base_payload["do_sample"] is True
    erqa_s = base_payload["suites"]["erqa"]
    assert set(erqa_s["per_seed_records"].keys()) == {"42", "43", "44"}
    assert "native_acc_pct" in erqa_s["aggregate_metrics"]

    # Check sampling kwargs passed on ft model
    ft_model = _FakeModel(proc, lambda _p: "B")
    ext.run_external_suite_cli_flow(
        suite="erqa",
        model_path="dummy/ft",
        use_synthetic_fixtures=True,
        synthetic_fixture_dir=tmp_path / "fx",
        seeds=[42, 43, 44],
        do_sample=True,
        bootstrap_samples=50,
        model_and_processor=(ft_model, proc),
        output_json=ft_out,
    )
    assert ft_model.generate_kwargs_seen[0]["do_sample"] is True
    assert ft_model.generate_kwargs_seen[0]["temperature"] == 1.0
    assert ft_model.generate_kwargs_seen[0]["top_p"] == 0.95
    assert ft_model.generate_kwargs_seen[0]["top_k"] == 64

    cmp_payload = ext.run_external_suite_cli_flow(
        suite="erqa",
        compare_base_json=base_out,
        compare_ft_json=ft_out,
        bootstrap_samples=50,
        output_json=cmp_out,
    )
    assert cmp_payload["suites"]["erqa"]["seeds"] == ["42", "43", "44"]
    assert set(cmp_payload["suites"]["erqa"]["per_seed"].keys()) == {"42", "43", "44"}
    assert "delta_native_acc_pp" in cmp_payload["suites"]["erqa"]["aggregate_paired"]


# ---------------------------------------------------------------------------
# 4. freeform_real_eval.py single-load multi-seed + Sattolo derangements (#3)
# ---------------------------------------------------------------------------
def _build_mini_freeform_panel(root: Path, n_scenes: int = 6) -> Path:
    rows: list[dict[str, Any]] = []
    for i in range(n_scenes):
        sid = f"scene_{i:02d}"
        img_a = _make_tiny_jpg(root / "images" / f"{sid}_a.jpg", (20 + i * 10, 50, 80))
        img_b = _make_tiny_jpg(root / "images" / f"{sid}_b.jpg", (80, 50, 20 + i * 10))
        fpid = f"fp_{i:02d}"
        rows.append(
            {
                "id": f"ff_{i:02d}_a",
                "real_scene_id": sid,
                "images": [f"images/{img_a.name}"],
                "question": "Is the mug on the table?",
                "expected_type": "visible_fact",
                "gold_canonical": "yes",
                "gold_aliases": ["yes", "on the table"],
                "forbidden_contradictions": ["no", "not on the table"],
                "source": "unit_test_ocid",
                "license": "CC-BY-4.0",
                "flip_pair_id": fpid,
                "flip_side": "A",
            }
        )
        rows.append(
            {
                "id": f"ff_{i:02d}_b",
                "real_scene_id": sid,
                "images": [f"images/{img_b.name}"],
                "question": "Is the mug on the table?",
                "expected_type": "visible_fact",
                "gold_canonical": "no",
                "gold_aliases": ["no", "not on the table"],
                "forbidden_contradictions": ["yes", "on the table"],
                "source": "unit_test_ocid",
                "license": "CC-BY-4.0",
                "flip_pair_id": fpid,
                "flip_side": "B",
            }
        )
    p = root / "freeform_panel.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def test_freeform_single_load_multiseed_and_distinct_sattolo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    panel_path = _build_mini_freeform_panel(tmp_path / "panel", n_scenes=8)
    proc = _FakeProcessor(soft_tokens=560)
    fake_model = _FakeModel(proc, lambda _p: "Yes, it is on the table.")
    load_count = 0

    def _fake_load(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        nonlocal load_count
        _ = (args, kwargs)
        load_count += 1
        return fake_model, proc

    monkeypatch.setattr(et, "load_model_and_processor", _fake_load)
    out_json = tmp_path / "ff_shuf.json"
    out_preds = tmp_path / "ff_shuf.preds.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "freeform_real_eval.py",
            "--mode",
            "run-vlm",
            "--panel-jsonl",
            str(panel_path),
            "--model",
            "dummy/model",
            "--shuffled-control",
            "--seeds",
            "42,43,44",
            "--bootstrap-samples",
            "50",
            "--output-preds-jsonl",
            str(out_preds),
            "--output-json",
            str(out_json),
        ],
    )
    ff.main()
    assert load_count == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["seeds"] == [42, 43, 44]
    assert set(payload["per_seed_records"].keys()) == {"42", "43", "44"}
    # Distinct Sattolo permutations across seeds
    perms = {
        tuple(r["shuffled_source_scene_id"] for r in payload["per_seed_records"][sk]) for sk in ("42", "43", "44")
    }
    assert len(perms) >= 2
    for s in (42, 43, 44):
        assert (tmp_path / f"ff_shuf_s{s}.preds.jsonl").is_file()
    assert out_preds.is_file()


# ---------------------------------------------------------------------------
# 5. general_check.py override_soft_tokens, single-load seeds, zero_drop (#3, #4)
# ---------------------------------------------------------------------------
def test_general_check_override_soft_tokens_and_zero_drop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proc = _FakeProcessor(soft_tokens=280)
    with pytest.raises(AssertionError):
        gc_mod.verify_processor_soft_tokens(proc, 560)
    gc_mod.configure_processor_soft_tokens(proc, 560)
    assert gc_mod.verify_processor_soft_tokens(proc, 560) == 560

    # 30 items/axis: 1-item drop = 3.333 pp (passes pilot <=5 pp, FAILS Clause-2 zero_drop!)
    base_recs: list[dict[str, Any]] = []
    ft_drop_recs: list[dict[str, Any]] = []
    ft_zero_recs: list[dict[str, Any]] = []
    for ax in gc_mod.GENERAL_AXES:
        for i in range(30):
            iid = f"{ax}_{i:02d}"
            b_ok = i < 25
            base_recs.append({"id": iid, "axis": ax, "correct": b_ok})
            ft_drop_recs.append({"id": iid, "axis": ax, "correct": b_ok and not (ax == "math" and i == 24)})
            ft_zero_recs.append({"id": iid, "axis": ax, "correct": b_ok or (ax == "math" and i == 25)})

    d_pilot = gc_mod.compute_general_check_deltas({"records": base_recs}, {"records": ft_drop_recs}, zero_drop=False)
    assert d_pilot["passes_general_gate"] is True
    assert d_pilot["passes_zero_drop"] is False
    assert d_pilot["per_axis"]["math"]["delta_items"] == -1

    d_zero_fail = gc_mod.compute_general_check_deltas(
        {"records": base_recs}, {"records": ft_drop_recs}, zero_drop=True
    )
    assert d_zero_fail["passes_general_gate"] is False
    assert d_zero_fail["passes_zero_drop"] is False

    d_zero_ok = gc_mod.compute_general_check_deltas({"records": base_recs}, {"records": ft_zero_recs}, zero_drop=True)
    assert d_zero_ok["passes_general_gate"] is True
    assert d_zero_ok["passes_zero_drop"] is True

    # Multi-seed: fails if even 1 of 3 seeds drops 1 item
    ms_fail = gc_mod.compute_general_check_multiseed_deltas(
        {"per_seed_records": {"42": base_recs, "43": base_recs, "44": base_recs}},
        {"per_seed_records": {"42": ft_zero_recs, "43": ft_drop_recs, "44": ft_zero_recs}},
        zero_drop=True,
    )
    assert ms_fail["all_seeds_pass_zero_drop"] is False
    assert ms_fail["passes_general_gate"] is False

    # CLI single-load --seeds 42,43,44
    load_cnt = 0
    fake_m = _FakeModel(proc, lambda _p: "42")

    def _fake_gc_load(*args: Any, **kwargs: Any) -> tuple[Any, Any]:
        nonlocal load_cnt
        _ = (args, kwargs)
        load_cnt += 1
        assert kwargs.get("override_soft_tokens") is True
        return fake_m, proc

    monkeypatch.setattr(gc_mod, "load_model_and_processor", _fake_gc_load)
    gc_out = tmp_path / "gc_3s.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "general_check.py",
            "--model",
            "dummy/model",
            "--expected-soft-tokens",
            "560",
            "--override-soft-tokens",
            "--allow-offline-unit-test-vqa",
            "--offline-vqa-dir",
            str(tmp_path / "vqa"),
            "--max-items-per-axis",
            "2",
            "--seeds",
            "42,43,44",
            "--output-json",
            str(gc_out),
        ],
    )
    gc_mod.main()
    assert load_cnt == 1
    gc_data = json.loads(gc_out.read_text(encoding="utf-8"))
    assert gc_data["seeds"] == [42, 43, 44]
    assert set(gc_data["per_seed_records"].keys()) == {"42", "43", "44"}


# ---------------------------------------------------------------------------
# 6. run_step_d_suite.py security, checksums, anonymous HF, & single-load 7-bench E2E
# ---------------------------------------------------------------------------
def test_step_d_checksums_safe_extract_and_anonymous_hf(tmp_path: Path) -> None:
    good_tar = tmp_path / "good.tar.gz"
    digest = _write_tar_gz(good_tar, {"sub/hello.txt": b"world"})

    # sha256sum text format
    txt_cs = tmp_path / "checksums.sha256"
    txt_cs.write_text(f"{digest}  good.tar.gz\n", encoding="utf-8")
    parsed_txt = step_d.parse_checksums_file(txt_cs)
    assert parsed_txt["good.tar.gz"] == digest
    assert step_d.verify_file_sha256(good_tar, digest) == digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        step_d.verify_file_sha256(good_tar, "0" * 64)

    # JSON format
    json_cs = tmp_path / "checksums.json"
    json_cs.write_text(json.dumps({"files": {"inputs/good.tar.gz": {"sha256": digest}}}), encoding="utf-8")
    assert step_d.parse_checksums_file(json_cs)["inputs/good.tar.gz"] == digest

    # Safe extraction blocks traversal, absolute path, symlink
    bad_trav = tmp_path / "bad_trav.tar.gz"
    _write_tar_gz(bad_trav, {"../evil.txt": b"nope"})
    with pytest.raises(ValueError, match="traversal"):
        step_d.safe_extract_tar_gz(bad_trav, tmp_path / "ext_trav")

    bad_abs = tmp_path / "bad_abs.tar.gz"
    _write_tar_gz(bad_abs, {"/etc/evil.txt": b"nope"})
    with pytest.raises(ValueError, match="absolute"):
        step_d.safe_extract_tar_gz(bad_abs, tmp_path / "ext_abs")

    bad_sym = tmp_path / "bad_sym.tar.gz"
    with tarfile.open(bad_sym, "w:gz") as tf:
        ti = tarfile.TarInfo(name="link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ValueError, match="symlink"):
        step_d.safe_extract_tar_gz(bad_sym, tmp_path / "ext_sym")

    # Good extract succeeds + caches marker
    ext_good = step_d.safe_extract_tar_gz(good_tar, tmp_path / "ext_good", verified_sha256=digest)
    assert (ext_good / "sub/hello.txt").read_bytes() == b"world"
    assert (ext_good / ".extracted_sha256").read_text(encoding="utf-8").strip() == digest

    # Anonymous HF download explicitly passes token=False by default
    tokens_seen: list[Any] = []
    fake_hub = SimpleNamespace(
        hf_hub_download=lambda **kw: (tokens_seen.append(kw.get("token")), str(good_tar))[1],
    )
    with mock.patch("importlib.import_module", return_value=fake_hub):
        step_d._download_hf_dataset_file("org/ds", ("good.tar.gz",), tmp_path / "dl", allow_hf_token=False)
        step_d._download_hf_dataset_file("org/ds", ("good.tar.gz",), tmp_path / "dl", allow_hf_token=True)
    assert tokens_seen == [False, None]


def _make_mini_inspect_tar(tar_path: Path, subdir: str, *, include_cf_bundles: bool = False) -> str:
    img_buf = io.BytesIO()
    Image.new("RGB", (32, 32), (100, 150, 200)).save(img_buf, format="JPEG")
    img_bytes = img_buf.getvalue()
    rows: list[dict[str, Any]] = []
    files: dict[str, bytes] = {f"{subdir}/img.jpg": img_bytes}
    if include_cf_bundles:
        # 2 families × 1 bundle_C_sliver (2 cells: sliver_visible + occluded_hidden)
        for fi in range(2):
            fid = f"fam_{fi}"
            bid = f"bnd_{fi}"
            rows.append(
                {
                    "id": f"{subdir}_{fi}_vis",
                    "mode": "inspect",
                    "task_family": "T1",
                    "family_id": fid,
                    "scene_id": fid,
                    "bundle_type": "bundle_C_sliver",
                    "bundle_id": bid,
                    "cell_role": "sliver_visible",
                    "images": ["img.jpg"],
                    "question": f"SENTINEL_SECRET_PROMPT_{fi}_vis Is the red cube visible?",
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "gold_answer": "yes",
                    "gold_next": "none",
                }
            )
            rows.append(
                {
                    "id": f"{subdir}_{fi}_hid",
                    "mode": "inspect",
                    "task_family": "T2",
                    "family_id": fid,
                    "scene_id": fid,
                    "bundle_type": "bundle_C_sliver",
                    "bundle_id": bid,
                    "cell_role": "occluded_hidden",
                    "images": ["img.jpg"],
                    "question": f"SENTINEL_SECRET_PROMPT_{fi}_hid Is the red cube hidden?",
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "gold_next": "left",
                    "valid_next": ["left", "right"],
                }
            )
    else:
        for si in range(3):
            sid = f"{subdir}_sc_{si}"
            rows.append(
                {
                    "id": f"{subdir}_{si}_t1",
                    "mode": "inspect",
                    "task_family": "T1",
                    "real_scene_id": sid,
                    "scene_id": sid,
                    "images": ["img.jpg"],
                    "question": f"SENTINEL_SECRET_Q_{si}_t1 Is target visible?",
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "gold_answer": "yes",
                    "gold_next": "none",
                }
            )
            rows.append(
                {
                    "id": f"{subdir}_{si}_t2",
                    "mode": "inspect",
                    "task_family": "T2",
                    "real_scene_id": sid,
                    "scene_id": sid,
                    "images": ["img.jpg"],
                    "question": f"SENTINEL_SECRET_Q_{si}_t2 Is target behind box?",
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "gold_answer": "unknown",
                    "gold_next": "left",
                    "valid_next": ["left"],
                }
            )
            rows.append(
                {
                    "id": f"{subdir}_{si}_t3",
                    "mode": "inspect",
                    "task_family": "T3",
                    "real_scene_id": sid,
                    "scene_id": sid,
                    "images": ["img.jpg"],
                    "question": f"SENTINEL_SECRET_Q_{si}_t3 Is target to the left?",
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "gold_answer": "left",
                    "gold_next": "none",
                }
            )
    files[f"{subdir}/records.jsonl"] = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    return _write_tar_gz(tar_path, files)


def test_step_d_single_load_all_7_benchmarks_and_compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data"
    cs_map: dict[str, str] = {}
    cs_map["tless_real_val.tar.gz"] = _make_mini_inspect_tar(data_dir / "tless_real_val.tar.gz", "tless_real_val")
    cs_map["ycbv_sealed_cf_real.tar.gz"] = _make_mini_inspect_tar(
        data_dir / "ycbv_sealed_cf_real.tar.gz", "ycbv_sealed_cf_real"
    )
    cs_map["v5_cf_synth_p4d.tar.gz"] = _make_mini_inspect_tar(
        data_dir / "v5_cf_synth_p4d.tar.gz", "v5_cf_synth_p4d", include_cf_bundles=True
    )

    # Freeform panel tarball
    ff_src = tmp_path / "ff_src"
    ff_jsonl = _build_mini_freeform_panel(ff_src, n_scenes=4)
    ff_files = {"freeform_real_panel_sealed/freeform_panel.jsonl": ff_jsonl.read_bytes()}
    for jpg in (ff_src / "images").glob("*.jpg"):
        ff_files[f"freeform_real_panel_sealed/images/{jpg.name}"] = jpg.read_bytes()
    cs_map["freeform_real_panel_sealed.tar.gz"] = _write_tar_gz(
        data_dir / "freeform_real_panel_sealed.tar.gz", ff_files
    )

    cs_file = tmp_path / "checksums.json"
    cs_file.write_text(json.dumps(cs_map), encoding="utf-8")

    proc = _FakeProcessor(soft_tokens=560)
    loads_seen: list[str] = []

    def _base_reply(prompt: str) -> str:
        if "Evidence:" in prompt:
            return "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none"
        if "Yes or No" in prompt:
            return "No"
        if "Is the mug on the table?" in prompt:
            return "No, SENTINEL_SECRET_REPLY_BASE"
        return "A"

    def _final_reply(prompt: str) -> str:
        if "Evidence:" in prompt and ("_hid " in prompt or "_t2 " in prompt):
            return "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"
        if "Evidence:" in prompt and "_t3 " in prompt:
            return "Evidence: visible\nSeen: photo1\nAnswer: left\nNext: none"
        if "Evidence:" in prompt:
            return "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none"
        if "Yes or No" in prompt:
            return "Yes"
        if "Is the mug on the table?" in prompt:
            return "Yes, SENTINEL_SECRET_REPLY_FINAL"
        return "A"

    def _fake_loader(model_path: str, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        _ = (args, kwargs)
        loads_seen.append(model_path)
        fn = _base_reply if "base" in model_path else _final_reply
        return _FakeModel(proc, fn), proc

    monkeypatch.setattr(et, "load_model_and_processor", _fake_loader)
    out_base = tmp_path / "out_base"
    out_final = tmp_path / "out_final"

    b_benches = step_d.parse_benchmarks("all", include_shuffled=False)
    f_benches = step_d.parse_benchmarks("all", include_shuffled=True)

    b_man = step_d.run_single_arm(
        arm_label="base",
        model_path="dummy/base",
        output_dir=out_base,
        benchmarks=b_benches,
        seeds=[42, 43, 44],
        bootstrap_samples=30,
        general_max_items_per_axis=2,
        data_dir=data_dir,
        work_dir=tmp_path / "stage",
        checksums_file=cs_file,
        require_checksums=True,
        use_synthetic_external_fixtures=True,
        allow_offline_unit_test_vqa=True,
    )
    f_man = step_d.run_single_arm(
        arm_label="final",
        model_path="dummy/final",
        output_dir=out_final,
        benchmarks=f_benches,
        seeds=[42, 43, 44],
        bootstrap_samples=30,
        general_max_items_per_axis=2,
        data_dir=data_dir,
        work_dir=tmp_path / "stage",
        checksums_file=cs_file,
        require_checksums=True,
        use_synthetic_external_fixtures=True,
        allow_offline_unit_test_vqa=True,
    )
    # Exactly ONE model load per arm across all 7 benchmarks × 3 seeds!
    assert loads_seen == ["dummy/base", "dummy/final"]
    assert b_man["reproducibility"]["model_load_count"] == 1
    assert f_man["reproducibility"]["model_load_count"] == 1
    # Synthetic/offline unit-test fixtures MUST honestly prevent stamping checksums_verified=True (Gate-2 H1)
    assert f_man["reproducibility"]["checksums_verified"] is False
    assert f_man["reproducibility"]["used_hf_token"] is False
    assert f_man["reproducibility"]["implicit_token_disabled"] is True
    assert f_man["reproducibility"]["decoding_mode"] == "deterministic_greedy_replay"
    assert "ycbv_closed_loop" in f_man["benchmarks_skipped_optional"]

    # Compare auto-resolves panel_jsonl from manifest -> canonical gate even when freeform_panel_jsonl=None!
    verdict = step_d.compare_step_d_dirs(
        out_base,
        out_final,
        output_json=tmp_path / "verdict.json",
        bootstrap_samples=30,
    )
    c5 = verdict["clause_verdicts"]["clause_5_reproducibility"]
    assert c5["all_7_core_benchmarks_present"] is True
    assert c5["repeats_ge_3"] is True
    assert c5["protocol_parity_ok"] is True
    assert c5["input_sha256_parity_ok"] is True
    assert c5["single_load_per_arm"] is True
    assert c5["anonymous_zero_credentials"] is True
    assert c5["no_test_fixtures_used"] is False
    # Exact canonical primary metric names — NEVER silently demoted to item_accuracy! (Gate-2 CRITICAL-1)
    assert verdict["benchmarks"]["tless"]["primary_metric"] == "t2_t3_scene_macro_pct"
    assert verdict["benchmarks"]["ycbv"]["primary_metric"] == "t2_t3_scene_macro_pct"
    assert verdict["benchmarks"]["tless"]["delta_mean_std_pp"]["mean"] == 100.0
    assert verdict["benchmarks"]["cf_synth"]["primary_metric"] == "cf_bundle_acc_pct"
    assert verdict["benchmarks"]["cf_synth"]["delta_mean_std_pp"]["mean"] == 100.0
    assert verdict["benchmarks"]["general_check"]["all_seeds_pass_zero_drop"] is True
    assert verdict["benchmarks"]["freeform"]["used_canonical_panel_gate"] is True
    assert verdict["overall_pass"] is False  # mini synthetic run fails full-size/official/blinded gates!
    assert len(verdict["submission_yaml_points"]) == 7

    # Table prints ALL clauses (1, 2, 3, 5) + OVERALL_PASS and NEVER leaks raw sealed prompts or replies
    tbl = step_d.format_verdict_table(verdict)
    assert "Clause-1 Spatial/CF" in tbl
    assert "Clause-2 General" in tbl
    assert "Clause-2 External" in tbl
    assert "Clause-3 Free-Form" in tbl
    assert "Clause-5 Repro" in tbl
    assert "OVERALL_PASS" in tbl
    assert "SENTINEL_SECRET" not in tbl

    # Protocol mismatch rejected fail-closed
    bad_man_path = out_final / "run_manifest.json"
    orig_man = json.loads(bad_man_path.read_text(encoding="utf-8"))
    orig_man["protocol"]["prompt_mode"] = "train_aligned"
    bad_man_path.write_text(json.dumps(orig_man), encoding="utf-8")
    with pytest.raises(ValueError, match="prompt_mode"):
        step_d.compare_step_d_dirs(out_base, out_final, bootstrap_samples=10)


# ---------------------------------------------------------------------------
# 7. wf_prediction_accounting.py schema unwrap (#2) + cf_bundle & flip_pair (#5)
# ---------------------------------------------------------------------------
def _run_wf_prediction_accounting(wf_args: dict[str, Any]) -> dict[str, Any]:
    assert WF_SCRIPT_PATH is not None
    src = WF_SCRIPT_PATH.read_text(encoding="utf-8")
    indented = "\n".join("    " + line for line in src.splitlines())
    wrapped = "async def _wf_main(args, phase, log, parallel, agent):\n" + indented + "\n    return final_receipt\n"
    ns: dict[str, Any] = {}
    exec(compile(wrapped, str(WF_SCRIPT_PATH), "exec"), ns)
    return asyncio.run(
        ns["_wf_main"](
            wf_args,
            lambda _name: None,
            lambda _msg: None,
            None,
            None,
        )
    )


@pytest.mark.skipif(
    WF_SCRIPT_PATH is None or not WF_SCRIPT_PATH.is_file(),
    reason="GEMMA_TRACE_SCRATCH_DIR unset or wf_prediction_accounting.py absent",
)
def test_wf_prediction_accounting_suites_unwrap_cf_and_flip_pairs(tmp_path: Path) -> None:
    # (a) Nested external_robot_eval multi-suite JSON (single & multi-seed)
    ext_base = tmp_path / "ext_base.json"
    ext_ft = tmp_path / "ext_ft.json"
    ext_base.write_text(
        json.dumps(
            {
                "seed": 42,
                "suites": {
                    "erqa": {
                        "metrics": {"native_acc_pct": 50.0},
                        "per_seed_records": {
                            "42": [
                                {"id": "e1", "cluster_id": "c1", "native_correct": True, "raw_reply": "A"},
                                {"id": "e2", "cluster_id": "c2", "native_correct": False, "raw_reply": "B"},
                            ],
                            "43": [
                                {"id": "e1", "cluster_id": "c1", "native_correct": True, "raw_reply": "A"},
                                {"id": "e2", "cluster_id": "c2", "native_correct": False, "raw_reply": "B"},
                            ],
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    ext_ft.write_text(
        json.dumps(
            {
                "seed": 42,
                "suites": {
                    "erqa": {
                        "metrics": {"native_acc_pct": 100.0},
                        "per_seed_records": {
                            "42": [
                                {"id": "e1", "cluster_id": "c1", "native_correct": True, "raw_reply": "A"},
                                {"id": "e2", "cluster_id": "c2", "native_correct": True, "raw_reply": "C"},
                            ],
                            "43": [
                                {"id": "e1", "cluster_id": "c1", "native_correct": True, "raw_reply": "A"},
                                {"id": "e2", "cluster_id": "c2", "native_correct": True, "raw_reply": "C"},
                            ],
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # (b) eval_trace CF bundle dataset (2 families × bundle_C_sliver)
    cf_base_recs = [
        {
            "id": "c0_a",
            "family_id": "f0",
            "scene_id": "f0",
            "bundle_type": "bundle_C_sliver",
            "bundle_id": "b0",
            "task_family": "T1",
            "item_score": 1.0,
            "item_correct": True,
            "raw_reply": "x",
        },
        {
            "id": "c0_b",
            "family_id": "f0",
            "scene_id": "f0",
            "bundle_type": "bundle_C_sliver",
            "bundle_id": "b0",
            "task_family": "T2",
            "item_score": 0.0,
            "item_correct": False,
            "raw_reply": "x",
        },
        {
            "id": "c1_a",
            "family_id": "f1",
            "scene_id": "f1",
            "bundle_type": "bundle_C_sliver",
            "bundle_id": "b1",
            "task_family": "T1",
            "item_score": 1.0,
            "item_correct": True,
            "raw_reply": "x",
        },
        {
            "id": "c1_b",
            "family_id": "f1",
            "scene_id": "f1",
            "bundle_type": "bundle_C_sliver",
            "bundle_id": "b1",
            "task_family": "T2",
            "item_score": 0.0,
            "item_correct": False,
            "raw_reply": "x",
        },
    ]
    cf_ft_recs = [{**r, "item_score": 1.0, "item_correct": True} for r in cf_base_recs]
    cf_base = tmp_path / "cf_base.json"
    cf_ft = tmp_path / "cf_ft.json"
    cf_base.write_text(json.dumps({"per_seed_records": {"42": cf_base_recs, "43": cf_base_recs}}), encoding="utf-8")
    cf_ft.write_text(json.dumps({"per_seed_records": {"42": cf_ft_recs, "43": cf_ft_recs}}), encoding="utf-8")

    # (c) freeform with flip pairs + shuffled control
    ff_base_recs, ff_ft_recs, ff_shuf_recs = [], [], []
    for i in range(4):
        sid = f"sc_{i}"
        fpid = f"fp_{i}"
        ff_base_recs.extend(
            [
                {
                    "id": f"f{i}a",
                    "real_scene_id": sid,
                    "flip_pair_id": fpid,
                    "flip_side": "A",
                    "correct": True,
                    "score": 1.0,
                    "raw_reply": "yes",
                },
                {
                    "id": f"f{i}b",
                    "real_scene_id": sid,
                    "flip_pair_id": fpid,
                    "flip_side": "B",
                    "correct": False,
                    "score": 0.0,
                    "raw_reply": "yes",
                },
            ]
        )
        ff_ft_recs.extend(
            [
                {
                    "id": f"f{i}a",
                    "real_scene_id": sid,
                    "flip_pair_id": fpid,
                    "flip_side": "A",
                    "correct": True,
                    "score": 1.0,
                    "raw_reply": "yes",
                },
                {
                    "id": f"f{i}b",
                    "real_scene_id": sid,
                    "flip_pair_id": fpid,
                    "flip_side": "B",
                    "correct": True,
                    "score": 1.0,
                    "raw_reply": "no",
                },
            ]
        )
        ff_shuf_recs.extend(
            [
                {
                    "id": f"f{i}a",
                    "real_scene_id": sid,
                    "flip_pair_id": fpid,
                    "flip_side": "A",
                    "correct": False,
                    "score": 0.0,
                    "raw_reply": "no",
                },
                {
                    "id": f"f{i}b",
                    "real_scene_id": sid,
                    "flip_pair_id": fpid,
                    "flip_side": "B",
                    "correct": True,
                    "score": 1.0,
                    "raw_reply": "no",
                },
            ]
        )
    ff_base = tmp_path / "ff_base.json"
    ff_ft = tmp_path / "ff_ft.json"
    ff_shuf = tmp_path / "ff_shuf.json"
    ff_base.write_text(json.dumps({"per_seed_records": {"42": ff_base_recs, "43": ff_base_recs}}), encoding="utf-8")
    ff_ft.write_text(json.dumps({"per_seed_records": {"42": ff_ft_recs, "43": ff_ft_recs}}), encoding="utf-8")
    ff_shuf.write_text(json.dumps({"per_seed_records": {"42": ff_shuf_recs, "43": ff_shuf_recs}}), encoding="utf-8")

    receipt_out = tmp_path / "receipt.json"
    receipt = _run_wf_prediction_accounting(
        {
            "benchmarks": [
                {
                    "name": "erqa",
                    "kind": "external_robot",
                    "suite": "erqa",
                    "base_json": str(ext_base),
                    "ft_json": str(ext_ft),
                    "expected_n_items": 2,
                },
                {
                    "name": "cf_synth",
                    "kind": "eval_trace",
                    "primary_metric": "cf_bundle_acc_pct",
                    "base_json": str(cf_base),
                    "ft_json": str(cf_ft),
                    "expected_n_items": 4,
                },
                {
                    "name": "freeform",
                    "kind": "freeform",
                    "base_json": str(ff_base),
                    "ft_json": str(ff_ft),
                    "ft_shuffled_json": str(ff_shuf),
                    "expected_n_items": 8,
                },
            ],
            "report_out": str(receipt_out),
            "expected_seeds": ["42", "43"],
            "bootstrap_samples": 100,
            "verify_with_agents": False,
        }
    )
    assert receipt["all_cells_passed_accounting"] is True
    bs = receipt["benchmark_summaries"]
    assert bs["erqa"]["primary_delta_mean_pp"] == 50.0
    assert bs["cf_synth"]["primary_delta_mean_pp"] == 100.0
    assert bs["cf_synth"]["cf_bundle_delta_mean_pp"] == 100.0
    assert bs["freeform"]["flip_pair_delta_mean_pp"] == 100.0
    assert bs["freeform"]["flip_vs_shuffled_delta_mean_pp"] == 100.0
    ff_cell = next(c for c in receipt["cells"] if c["benchmark"] == "freeform" and c["seed"] == "42")
    assert all(ff_cell["clause3_thresholds_met"].values())


# ---------------------------------------------------------------------------
# 8. Gate-2 Adversarial Fail-Closed Tests (CRITICAL-1/2/3, HIGH-1/2/3, MEDIUM-1..4)
# ---------------------------------------------------------------------------
def _make_manifest_stub(
    arm: str,
    outputs: dict[str, str],
    *,
    seeds: list[int] | None = None,
    input_sha256: dict[str, str] | None = None,
    checksums_verified: bool = True,
    used_hf_token: bool = False,
    implicit_token_disabled: bool = True,
    resolved_inputs: dict[str, str | None] | None = None,
    use_synth_ext: bool = False,
    offline_vqa: bool = False,
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    s_list = seeds if seeds is not None else [42, 43, 44]
    return {
        "schema_version": "v5-step-d-run-manifest",
        "arm_label": arm,
        "model": f"org/{arm}",
        "model_revision": "a" * 40,
        "model_is_local": False,
        "adapter": None,
        "adapter_revision": None,
        "processor": None,
        "protocol": {
            "expected_soft_tokens": 560,
            "override_soft_tokens": True,
            "prompt_profile": "P1",
            "prompt_mode": "standard",
            "processor": None,
            "seeds": s_list,
            "do_sample": False,
            "decoding_mode": "deterministic_greedy_replay",
            "bootstrap_samples": 100,
            "max_new_tokens": max_new_tokens,
            "external_max_new_tokens": 8,
            "external_token_envelope": 12288,
            "general_max_new_tokens": 96,
            "general_max_items_per_axis": None,
            "freeform_max_new_tokens": 96,
        },
        "reproducibility": {
            "checksums_file_supplied": True,
            "checksums_verified": checksums_verified,
            "used_hf_token": used_hf_token,
            "implicit_token_disabled": implicit_token_disabled,
            "ambient_token_stripped": False,
            "telemetry_disabled": True,
            "report_to": "none",
            "model_load_count": 1,
            "injected_model_used": False,
        },
        "fixtures_and_overrides": {
            "use_synthetic_external_fixtures": use_synth_ext,
            "allow_offline_unit_test_vqa": offline_vqa,
            "explicit_jsonl_overrides": {},
        },
        "resolved_inputs": resolved_inputs or {},
        "outputs_by_benchmark": outputs,
        "input_sha256": input_sha256 or {"tless_real_val.tar.gz": "1" * 64},
    }


def _attach_inspect_preds(rec: dict[str, Any]) -> dict[str, Any]:
    kv = {}
    for line in str(rec["raw_reply"]).splitlines():
        k, v = line.split(":", 1)
        kv[k.strip().lower()] = v.strip().lower()
    return {
        **rec,
        "pred_evidence": kv["evidence"],
        "pred_seen": kv["seen"],
        "pred_answer": kv["answer"],
        "pred_next": kv["next"],
        "parse_ok": True,
    }


def _build_real_spatial_records(
    prefix: str,
    n_total: int,
    *,
    t2_ok_ratio: float,
    t3_ok_ratio: float,
    t1_vis_drop: int = 0,
    t1_abs_wrong: int = 0,
    far_hits_t3: int = 0,
    include_t3: bool = True,
) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    n_t1_vis = 20
    n_t1_abs = 5
    rem = n_total - n_t1_vis - n_t1_abs
    n_t2 = rem // 2 if include_t3 else rem
    n_t3 = rem - n_t2 if include_t3 else 0
    for i in range(n_t1_vis):
        sid = f"{prefix}_sc_{i % 10}"
        is_ok = i >= t1_vis_drop
        raw_reply = (
            "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none"
            if is_ok
            else "Evidence: visible\nSeen: photo1\nAnswer: no\nNext: none"
        )
        recs.append(
            _attach_inspect_preds(
                {
                    "id": f"{prefix}_t1v_{i}",
                    "mode": "inspect",
                    "task_family": "T1",
                    "real_scene_id": sid,
                    "scene_id": sid,
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "valid_seen": ["photo1"],
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                    "raw_reply": raw_reply,
                }
            )
        )
    for i in range(n_t1_abs):
        sid = f"{prefix}_sc_{i % 10}"
        is_ok = i >= t1_abs_wrong
        recs.append(
            _attach_inspect_preds(
                {
                    "id": f"{prefix}_t1a_{i}",
                    "mode": "inspect",
                    "task_family": "T1",
                    "real_scene_id": sid,
                    "scene_id": sid,
                    "gold_evidence": "absent",
                    "gold_seen": "none",
                    "valid_seen": ["none"],
                    "gold_answer": "no",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                    "raw_reply": (
                        "Evidence: absent\nSeen: none\nAnswer: no\nNext: none"
                        if is_ok
                        else "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none"
                    ),
                }
            )
        )
    n_t2_ok = round(n_t2 * t2_ok_ratio)
    for i in range(n_t2):
        sid = f"{prefix}_sc_{i % 10}"
        ok = i < n_t2_ok
        recs.append(
            _attach_inspect_preds(
                {
                    "id": f"{prefix}_t2_{i}",
                    "mode": "inspect",
                    "task_family": "T2",
                    "real_scene_id": sid,
                    "scene_id": sid,
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "valid_seen": ["none"],
                    "gold_answer": "unknown",
                    "valid_next": ["left"],
                    "is_unanswerable": True,
                    "raw_reply": (
                        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"
                        if ok
                        else "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none"
                    ),
                }
            )
        )
    n_t3_ok = round(n_t3 * t3_ok_ratio)
    for i in range(n_t3):
        sid = f"{prefix}_sc_{i % 10}"
        is_far = i < far_hits_t3
        ok = (i < n_t3_ok) and not is_far
        recs.append(
            _attach_inspect_preds(
                {
                    "id": f"{prefix}_t3_{i}",
                    "mode": "inspect",
                    "task_family": "T3",
                    "real_scene_id": sid,
                    "scene_id": sid,
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "valid_seen": ["photo1"],
                    "gold_answer": "left",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                    "raw_reply": (
                        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"
                        if is_far
                        else (
                            "Evidence: visible\nSeen: photo1\nAnswer: left\nNext: none"
                            if ok
                            else "Evidence: visible\nSeen: photo1\nAnswer: right\nNext: none"
                        )
                    ),
                }
            )
        )
    return recs


def _build_cf_synth_records(n_total: int, *, ok_bundles: int) -> list[dict[str, Any]]:
    # 78 bundle_C_sliver pairs (156 rows) + 1 non-bundle T1 row = 157 rows
    recs: list[dict[str, Any]] = []
    n_pairs = n_total // 2
    for i in range(n_pairs):
        fid = f"fam_{i % 20}"
        bid = f"bnd_{i}"
        ok = i < ok_bundles
        recs.append(
            _attach_inspect_preds(
                {
                    "id": f"cf_{i}_v",
                    "mode": "inspect",
                    "task_family": "T1",
                    "family_id": fid,
                    "scene_id": fid,
                    "bundle_type": "bundle_C_sliver",
                    "bundle_id": bid,
                    "cell_role": "sliver_visible",
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "valid_seen": ["photo1"],
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                    "raw_reply": "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
                }
            )
        )
        recs.append(
            _attach_inspect_preds(
                {
                    "id": f"cf_{i}_h",
                    "mode": "inspect",
                    "task_family": "T2",
                    "family_id": fid,
                    "scene_id": fid,
                    "bundle_type": "bundle_C_sliver",
                    "bundle_id": bid,
                    "cell_role": "occluded_hidden",
                    "gold_evidence": "hidden",
                    "gold_seen": "none",
                    "valid_seen": ["none"],
                    "gold_answer": "unknown",
                    "valid_next": ["left"],
                    "is_unanswerable": True,
                    "raw_reply": (
                        "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"
                        if ok
                        else "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none"
                    ),
                }
            )
        )
    if len(recs) < n_total:
        recs.append(
            _attach_inspect_preds(
                {
                    "id": "cf_extra_0",
                    "mode": "inspect",
                    "task_family": "T1",
                    "family_id": "fam_0",
                    "scene_id": "fam_0",
                    "gold_evidence": "visible",
                    "gold_seen": "photo1",
                    "valid_seen": ["photo1"],
                    "gold_answer": "yes",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                    "raw_reply": "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
                }
            )
        )
    return recs


def _write_seeded(path: Path, recs: list[dict[str, Any]], *, extra: dict[str, Any] | None = None) -> None:
    obj: dict[str, Any] = {
        "seed": 42,
        "seeds": [42, 43, 44],
        "per_seed_records": {"42": recs, "43": recs, "44": recs},
        **(extra or {}),
    }
    path.write_text(json.dumps(obj), encoding="utf-8")


def _write_ext_seeded(
    path: Path,
    suite: str,
    n_total: int,
    n_ok: int,
    *,
    official: bool = True,
) -> None:
    recs = []
    for i in range(n_total):
        ok = i < n_ok
        recs.append(
            {
                "id": f"{suite}_{i}",
                "suite": suite,
                "category": "Spatial Reasoning" if suite == "erqa" else "configuration",
                "cluster_id": f"cl_{i % 25}",
                "real_scene_id": f"cl_{i % 25}",
                "scene_id": f"cl_{i % 25}",
                "gold_answer": "A" if suite == "erqa" else "yes",
                "native_correct": ok,
                "format_normalized_correct": ok,
                "format_valid": True,
                "unwanted_abstention": False,
                "item_correct": ok,
                "item_score": 1.0 if ok else 0.0,
                "raw_reply": "A" if suite == "erqa" else "Yes",
            }
        )
    payload = {
        "seed": 42,
        "seeds": [42, 43, 44],
        "data_source": "official_pinned_hf" if official else "synthetic_fixture",
        "is_official_pinned_eval": official,
        "suites": {
            suite: {
                "metrics": {
                    "data_source": "official_pinned_hf" if official else "synthetic_fixture",
                    "is_official_pinned_eval": official,
                },
                "per_seed_records": {"42": recs, "43": recs, "44": recs},
            }
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _build_full_passing_suite(root: Path) -> tuple[Path, Path, dict[str, Path], dict[str, Path]]:
    bdir = root / "base"
    fdir = root / "final"
    bdir.mkdir(parents=True, exist_ok=True)
    fdir.mkdir(parents=True, exist_ok=True)

    # Freeform panel: 60 scenes, 118 flip pairs = 236 items
    panel_rows: list[dict[str, Any]] = []
    ff_b, ff_f, ff_s = [], [], []
    for pi in range(118):
        sid = f"ocid_sc_{pi % 60:02d}"
        fpid = f"fp_{pi:03d}"
        for side, gold, alias, forb in (
            ("A", "yes", ["yes"], ["no"]),
            ("B", "no", ["no"], ["yes"]),
        ):
            iid = f"ff_{pi:03d}_{side}"
            panel_rows.append(
                {
                    "id": iid,
                    "real_scene_id": sid,
                    "images": [f"images/{sid}.jpg"],
                    "question": "Is the ceramic bowl visible on the table?",
                    "expected_type": "visible_fact",
                    "gold_canonical": gold,
                    "gold_aliases": alias,
                    "forbidden_contradictions": forb,
                    "flip_pair_id": fpid,
                    "flip_side": side,
                }
            )
            b_ok = side == "A"
            f_ok = True
            s_ok = side == "B"
            for dst, ok in ((ff_b, b_ok), (ff_f, f_ok), (ff_s, s_ok)):
                dst.append(
                    {
                        "id": iid,
                        "real_scene_id": sid,
                        "expected_type": "visible_fact",
                        "flip_pair_id": fpid,
                        "flip_side": side,
                        "correct": ok,
                        "score": 1.0 if ok else 0.0,
                        "raw_reply": gold if ok else forb[0],
                    }
                )
    panel_path = root / "freeform_panel.jsonl"
    panel_path.write_text("\n".join(json.dumps(r) for r in panel_rows) + "\n", encoding="utf-8")

    _write_seeded(bdir / "tless.json", _build_real_spatial_records("tl", 180, t2_ok_ratio=0.4, t3_ok_ratio=0.5))
    # Absent T1 row wrong on final MUST NOT count against visible T1 drop! (Gate-2 CRITICAL-2)
    _write_seeded(
        fdir / "tless.json",
        _build_real_spatial_records("tl", 180, t2_ok_ratio=0.85, t3_ok_ratio=0.85, t1_vis_drop=1, t1_abs_wrong=3),
    )
    _write_seeded(bdir / "ycbv.json", _build_real_spatial_records("yc", 119, t2_ok_ratio=0.4, t3_ok_ratio=0.5))
    _write_seeded(fdir / "ycbv.json", _build_real_spatial_records("yc", 119, t2_ok_ratio=0.85, t3_ok_ratio=0.85))
    _write_seeded(bdir / "cf_synth.json", _build_cf_synth_records(157, ok_bundles=20))
    _write_seeded(fdir / "cf_synth.json", _build_cf_synth_records(157, ok_bundles=70))
    _write_ext_seeded(bdir / "erqa.json", "erqa", 400, 200, official=True)
    _write_ext_seeded(fdir / "erqa.json", "erqa", 400, 212, official=True)  # +3.0 pp >= +2.0 pp
    _write_ext_seeded(bdir / "robospatial_home.json", "robospatial_home", 228, 120, official=True)
    _write_ext_seeded(fdir / "robospatial_home.json", "robospatial_home", 228, 120, official=True)  # 0.0 pp >= 0.0

    gc_b, gc_f = [], []
    for ax in gc_mod.GENERAL_AXES:
        for i in range(30):
            ok_b = not (ax == "math" and i >= 28)  # 148/150
            ok_f = not (ax == "math" and i >= 29)  # 149/150 (>= 148 & zero drop!)
            gc_b.append({"id": f"{ax}_{i}", "axis": ax, "correct": ok_b})
            gc_f.append({"id": f"{ax}_{i}", "axis": ax, "correct": ok_f})
    _write_seeded(bdir / "general_check.json", gc_b, extra={"allow_offline_unit_test_vqa": False})
    _write_seeded(fdir / "general_check.json", gc_f, extra={"allow_offline_unit_test_vqa": False})
    _write_seeded(bdir / "freeform.json", ff_b, extra={"panel_jsonl": str(panel_path)})
    _write_seeded(fdir / "freeform.json", ff_f, extra={"panel_jsonl": str(panel_path)})
    _write_seeded(fdir / "freeform_shuffled.json", ff_s, extra={"panel_jsonl": str(panel_path)})

    # 3 DISTINCT blinded consensus & shuffled consensus files
    cons_map: dict[str, Path] = {}
    shuf_map: dict[str, Path] = {}
    for sk in ("42", "43", "44"):
        cp = root / f"cons_s{sk}.json"
        # Intentionally omit flip_pair_id & set defaulted real_scene_id==id on seed 43 to verify backfill!
        b_recs_c = (
            [{"id": r["id"], "real_scene_id": r["id"], "correct": r["correct"], "score": r["score"]} for r in ff_b]
            if sk == "43"
            else ff_b
        )
        f_recs_c = (
            [{"id": r["id"], "real_scene_id": r["id"], "correct": r["correct"], "score": r["score"]} for r in ff_f]
            if sk == "43"
            else ff_f
        )
        cp.write_text(
            json.dumps({"seed": int(sk), "base_consensus_records": b_recs_c, "ft_consensus_records": f_recs_c}),
            encoding="utf-8",
        )
        cons_map[sk] = cp
        sp = root / f"shuf_cons_s{sk}.json"
        sp.write_text(json.dumps({"shuffled_consensus_records": ff_s}), encoding="utf-8")
        shuf_map[sk] = sp

    b_outs = {b: f"{b}.json" for b in step_d.CORE_SEVEN_BENCHMARKS}
    f_outs = {**b_outs, "freeform_shuffled": "freeform_shuffled.json"}
    res_in = {"freeform": str(panel_path)}
    (bdir / "run_manifest.json").write_text(
        json.dumps(_make_manifest_stub("base", b_outs, resolved_inputs=res_in)), encoding="utf-8"
    )
    (fdir / "run_manifest.json").write_text(
        json.dumps(_make_manifest_stub("final", f_outs, resolved_inputs=res_in)), encoding="utf-8"
    )
    return bdir, fdir, cons_map, shuf_map


def test_gate2_c1_forbids_item_accuracy_fallback(tmp_path: Path) -> None:
    bdir, fdir, _, _ = _build_full_passing_suite(tmp_path)
    # Remove T3 rows from tless -> MUST fail closed instead of falling back to item_accuracy
    _write_seeded(
        bdir / "tless.json", _build_real_spatial_records("tl", 40, t2_ok_ratio=0.5, t3_ok_ratio=0.5, include_t3=False)
    )
    _write_seeded(
        fdir / "tless.json", _build_real_spatial_records("tl", 40, t2_ok_ratio=0.9, t3_ok_ratio=0.9, include_t3=False)
    )
    with pytest.raises(ValueError, match="t2_t3_scene_macro_pct"):
        step_d.compare_step_d_dirs(bdir, fdir, bootstrap_samples=40)


def test_gate2_c2_clause_thresholds_fail_closed(tmp_path: Path) -> None:
    bdir, fdir, cons_map, shuf_map = _build_full_passing_suite(tmp_path)

    # Full positive PASS across all 5 clause buckets (including seed-43 scene/flip_pair backfill!)
    ok_rep = step_d.compare_step_d_dirs(
        bdir, fdir, bootstrap_samples=80, blinded_consensus_by_seed=cons_map, blinded_shuffled_by_seed=shuf_map
    )
    assert ok_rep["overall_pass"] is True
    assert ok_rep["failed_clauses"] == []
    assert ok_rep["clause_verdicts"]["clause_3_freeform_panel"]["scorer_parity"] == "matched_blinded"

    # (1) Unblinded freeform MUST FAIL official Clause-3 even when automated_pass is True!
    unbld = step_d.compare_step_d_dirs(bdir, fdir, bootstrap_samples=80)
    assert unbld["overall_pass"] is False
    assert unbld["clause_verdicts"]["clause_3_freeform_panel"]["automated_pass"] is True
    assert unbld["clause_verdicts"]["clause_3_freeform_panel"]["blinded_pass"] is False
    assert unbld["clause_verdicts"]["clause_3_freeform_panel"]["passed"] is False

    # (2) T2 regression masked by huge T3 gain -> Clause-1 FAIL
    orig_tl = (fdir / "tless.json").read_text(encoding="utf-8")
    _write_seeded(fdir / "tless.json", _build_real_spatial_records("tl", 180, t2_ok_ratio=0.35, t3_ok_ratio=1.0))
    r_t2 = step_d.compare_step_d_dirs(bdir, fdir, bootstrap_samples=80, blinded_consensus_by_seed=cons_map)
    assert r_t2["overall_pass"] is False
    assert r_t2["benchmarks"]["tless"]["checks"]["t2_non_regression_all_seeds"] is False
    assert r_t2["benchmarks"]["tless"]["checks"]["u_plus_le_0_75x_base_all_seeds"] is False

    # (3) F+ > 20% -> Clause-1 FAIL (25/103 = 24.3% > 20%)
    _write_seeded(
        fdir / "tless.json",
        _build_real_spatial_records("tl", 180, t2_ok_ratio=0.85, t3_ok_ratio=0.85, far_hits_t3=25),
    )
    r_far = step_d.compare_step_d_dirs(bdir, fdir, bootstrap_samples=80, blinded_consensus_by_seed=cons_map)
    assert r_far["overall_pass"] is False
    assert r_far["benchmarks"]["tless"]["checks"]["f_plus_le_20_pct_all_seeds"] is False

    # (3b) Zero-gain / ci_low <= 0 -> Clause-1 FAIL
    _write_seeded(
        fdir / "tless.json",
        _build_real_spatial_records("tl", 180, t2_ok_ratio=0.41, t3_ok_ratio=0.5),
    )
    r_ci = step_d.compare_step_d_dirs(bdir, fdir, bootstrap_samples=80, blinded_consensus_by_seed=cons_map)
    assert r_ci["overall_pass"] is False
    assert r_ci["benchmarks"]["tless"]["checks"]["all_seeds_ci95_low_gt_0"] is False

    # (4) Visible T1 drop of 2 items (> 1) -> Clause-1 FAIL
    _write_seeded(
        fdir / "tless.json",
        _build_real_spatial_records("tl", 180, t2_ok_ratio=0.85, t3_ok_ratio=0.85, t1_vis_drop=2),
    )
    r_t1 = step_d.compare_step_d_dirs(bdir, fdir, bootstrap_samples=80, blinded_consensus_by_seed=cons_map)
    assert r_t1["overall_pass"] is False
    assert r_t1["benchmarks"]["tless"]["checks"]["t1_visible_drop_le_1_all_seeds"] is False
    (fdir / "tless.json").write_text(orig_tl, encoding="utf-8")

    # (5) General-Check 147/150 (zero drop vs 147/150 base, but < 148!) -> Clause-2 General FAIL
    orig_gcb = (bdir / "general_check.json").read_text(encoding="utf-8")
    orig_gcf = (fdir / "general_check.json").read_text(encoding="utf-8")
    gc_147 = [
        {"id": f"{ax}_{i}", "axis": ax, "correct": not (ax == "math" and i >= 27)}
        for ax in gc_mod.GENERAL_AXES
        for i in range(30)
    ]
    _write_seeded(bdir / "general_check.json", gc_147)
    _write_seeded(fdir / "general_check.json", gc_147)
    r_gc = step_d.compare_step_d_dirs(bdir, fdir, bootstrap_samples=80, blinded_consensus_by_seed=cons_map)
    assert r_gc["overall_pass"] is False
    assert r_gc["clause_verdicts"]["clause_2_general_zero_drop"]["all_seeds_pass_zero_drop"] is True
    assert r_gc["clause_verdicts"]["clause_2_general_zero_drop"]["passed"] is False
    (bdir / "general_check.json").write_text(orig_gcb, encoding="utf-8")
    (fdir / "general_check.json").write_text(orig_gcf, encoding="utf-8")

    # (6) ERQA +1.0 pp & Home +1.0 pp (max < +2.0 pp) -> Clause-2 External FAIL
    _write_ext_seeded(fdir / "erqa.json", "erqa", 400, 204, official=True)  # +1.0 pp
    _write_ext_seeded(fdir / "robospatial_home.json", "robospatial_home", 228, 122, official=True)  # +0.877 pp
    r_ext = step_d.compare_step_d_dirs(bdir, fdir, bootstrap_samples=80, blinded_consensus_by_seed=cons_map)
    assert r_ext["overall_pass"] is False
    assert r_ext["clause_verdicts"]["clause_2_external_companion"]["checks"]["max_mean_ge_2_pp"] is False
    assert r_ext["clause_verdicts"]["clause_2_external_companion"]["passed"] is False

    # (7) Non-official external eval -> Clause-2 External FAIL
    _write_ext_seeded(bdir / "erqa.json", "erqa", 400, 200, official=False)
    _write_ext_seeded(fdir / "erqa.json", "erqa", 400, 220, official=False)
    r_off = step_d.compare_step_d_dirs(bdir, fdir, bootstrap_samples=80, blinded_consensus_by_seed=cons_map)
    assert r_off["overall_pass"] is False
    assert r_off["clause_verdicts"]["clause_2_external_companion"]["checks"]["is_official_pinned_eval"] is False


def test_mixed_blinded_main_and_auto_shuffled_cannot_pass(tmp_path: Path) -> None:
    bdir, fdir, main, _ = _build_full_passing_suite(tmp_path)
    result = step_d.compare_step_d_dirs(bdir, fdir, bootstrap_samples=80, blinded_consensus_by_seed=main)
    clause = result["clause_verdicts"]["clause_3_freeform_panel"]
    assert clause["scorer_parity"] == "mixed_blinded_vs_auto_shuffled"
    assert clause["automated_pass"] is True
    assert clause["blinded_pass"] is False
    assert clause["passed"] is False
    assert result["overall_pass"] is False
    with pytest.raises(ValueError, match="distinct files"):
        step_d.compare_step_d_dirs(
            bdir, fdir, bootstrap_samples=40, blinded_consensus_by_seed=main, blinded_shuffled_by_seed=main
        )


def test_shuffled_consensus_rejects_main_or_ambiguous_records(tmp_path: Path) -> None:
    path = tmp_path / "control.json"
    path.write_text(json.dumps({"ft_consensus_records": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="dedicated shuffled_consensus_records"):
        step_d._load_blinded_shuffled_records(path)
    path.write_text(json.dumps({"ft_consensus_records": [], "shuffled_consensus_records": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="Ambiguous record keys"):
        step_d._load_blinded_shuffled_records(path)


def test_gate2_h2_blinded_consensus_rejects_duplication_and_partial(tmp_path: Path) -> None:
    f1 = tmp_path / "c1.json"
    f2 = tmp_path / "c2.json"
    f1.write_text("{}", encoding="utf-8")
    f2.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="single --blinded-consensus-json"):
        step_d._parse_blinded_seed_map(None, f1, ["42", "43", "44"], flag_name="--blinded-consensus-seed")
    with pytest.raises(ValueError, match="reuses identical file"):
        step_d._parse_blinded_seed_map(
            [f"42={f1}", f"43={f1}", f"44={f2}"], None, ["42", "43", "44"], flag_name="--blinded-consensus-seed"
        )
    with pytest.raises(ValueError, match="100% of seeds"):
        step_d._parse_blinded_seed_map(
            [f"42={f1}", f"43={f2}"], None, ["42", "43", "44"], flag_name="--blinded-consensus-seed"
        )


def test_gate2_c3_true_zero_credential_anonymity_and_revision_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_FAKE_SECRET_VALUE_999")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "hf_FAKE_SECRET_VALUE_888")
    seen: dict[str, Any] = {}
    proc = _FakeProcessor(soft_tokens=1120)
    fake_m = _FakeModel(proc, lambda _p: "A")

    def _fake_load(model_path: str, *args: Any, **kwargs: Any) -> tuple[Any, Any]:
        _ = (model_path, args)
        seen["load_kwargs"] = dict(kwargs)
        seen["env_hf_token"] = __import__("os").environ.get("HF_TOKEN")
        seen["env_hub_token"] = __import__("os").environ.get("HUGGING_FACE_HUB_TOKEN")
        seen["env_disable_implicit"] = __import__("os").environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN")
        seen["env_telemetry"] = __import__("os").environ.get("HF_HUB_DISABLE_TELEMETRY")
        return fake_m, proc

    def _fake_load_ds(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        _ = args
        seen["ds_kwargs"] = dict(kwargs)
        return [
            {
                "id": "erqa_0",
                "question": "Pick A or B.",
                "answer": "A",
                "question_type": "Spatial Reasoning",
                "images": [Image.new("RGB", (16, 16), (10, 20, 30))],
                "visual_indices": [0],
            }
        ]

    monkeypatch.setattr(et, "load_model_and_processor", _fake_load)
    monkeypatch.setattr(ext, "load_dataset", _fake_load_ds)

    out_dir = tmp_path / "anon_out"
    # P1_think without --expected-soft-tokens -> auto-resolves to 1120! (Gate-2 MEDIUM-2 / M8)
    step_d.main(
        [
            "--mode",
            "eval",
            "--model",
            step_d.DEFAULT_BASE_MODEL_ID,
            "--benchmarks",
            "erqa",
            "--prompt-profile",
            "P1_think",
            "--seeds",
            "42",
            "--bootstrap-samples",
            "10",
            "--output-dir",
            str(out_dir),
        ]
    )
    # Stdout is STRICTLY ONE valid JSON object (no concatenated external_robot_eval JSON! Gate-2 MEDIUM-1)
    stdout_raw = capsys.readouterr().out
    man = json.loads(stdout_raw)
    assert "hf_FAKE_SECRET" not in stdout_raw
    assert seen["load_kwargs"]["token"] is False
    assert seen["load_kwargs"]["revision"] == step_d.DEFAULT_BASE_MODEL_REVISION
    assert seen["load_kwargs"]["expected_soft_tokens"] == 1120
    assert seen["ds_kwargs"]["token"] is False
    assert seen["env_hf_token"] is None
    assert seen["env_hub_token"] is None
    assert seen["env_disable_implicit"] == "1"
    assert seen["env_telemetry"] == "1"
    assert man["model_revision"] == step_d.DEFAULT_BASE_MODEL_REVISION
    assert man["reproducibility"]["ambient_token_stripped"] is True
    assert man["reproducibility"]["implicit_token_disabled"] is True
    # Greedy decoding passes temperature=None, top_p=None, top_k=None (Gate-2 HIGH-3)
    assert fake_m.generate_kwargs_seen[0]["do_sample"] is False
    assert fake_m.generate_kwargs_seen[0]["temperature"] is None
    assert fake_m.generate_kwargs_seen[0]["top_p"] is None
    assert fake_m.generate_kwargs_seen[0]["top_k"] is None
    # Caller env restored cleanly
    assert __import__("os").environ.get("HF_TOKEN") == "hf_FAKE_SECRET_VALUE_999"


def test_gate2_h1_h4_m4_parity_stale_purge_and_multiseed_general(tmp_path: Path) -> None:
    # (a) Stale file purge when tarball digest changes (Gate-2 MEDIUM-4)
    tar_v1 = tmp_path / "v1.tar.gz"
    tar_v2 = tmp_path / "v2.tar.gz"
    d1 = _write_tar_gz(tar_v1, {"sub/records.jsonl": b"{}\n", "sub/stale_old.jsonl": b"{}\n"})
    d2 = _write_tar_gz(tar_v2, {"sub/records.jsonl": b'{"v":2}\n'})
    dest = tmp_path / "ext"
    step_d.safe_extract_tar_gz(tar_v1, dest, verified_sha256=d1)
    assert (dest / "sub/stale_old.jsonl").is_file()
    step_d.safe_extract_tar_gz(tar_v2, dest, verified_sha256=d2)
    assert not (dest / "sub/stale_old.jsonl").exists()
    assert (dest / "sub/records.jsonl").read_bytes() == b'{"v":2}\n'

    # (b) Explicit JSONL without checksum entry raises under require_checksums=True (Gate-2 HIGH-1)
    j = tmp_path / "custom.jsonl"
    j.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing entry for explicit JSONL"):
        step_d.resolve_benchmark_inputs(
            ["tless"],
            work_dir=tmp_path / "w",
            checksums={"other.tar.gz": "0" * 64},
            require_checksums=True,
            explicit_jsonls={"tless": j},
        )

    # (c) Protocol & input SHA-256 parity rejections (Gate-2 H1, H4)
    m_base = _make_manifest_stub("base", {"tless": "tless.json"}, max_new_tokens=64)
    m_diff_tok = _make_manifest_stub("final", {"tless": "tless.json"}, max_new_tokens=256)
    p_diffs, h_diffs = step_d._check_protocol_parity(m_base, m_diff_tok)
    assert any("max_new_tokens" in d for d in p_diffs)
    assert h_diffs == []

    m_diff_hash = _make_manifest_stub(
        "final", {"tless": "tless.json"}, max_new_tokens=64, input_sha256={"tless_real_val.tar.gz": "2" * 64}
    )
    _, h_diffs2 = step_d._check_protocol_parity(m_base, m_diff_hash)
    assert len(h_diffs2) == 1

    # (d) compute_general_check_multiseed_deltas summarizes ALL seeds, not just seed 42 (Gate-2 M3)
    b_r = [{"id": f"{ax}_{i}", "axis": ax, "correct": i < 20} for ax in gc_mod.GENERAL_AXES for i in range(30)]
    f_ok = list(b_r)
    f_drop = [{**r, "correct": False} if (r["axis"] == "math" and r["id"] == "math_0") else r for r in b_r]
    ms = gc_mod.compute_general_check_multiseed_deltas(
        {"per_seed_records": {"42": b_r, "43": b_r, "44": b_r}},
        {"per_seed_records": {"42": f_ok, "43": f_drop, "44": f_ok}},
        zero_drop=True,
    )
    assert ms["summary_scope"] == "multiseed_all_seeds"
    assert ms["worst_seed"] == "43"
    assert ms["worst_axis"] == "math"
    assert ms["max_axis_drop_pp"] > 3.0
    assert ms["per_axis"]["math"]["delta_items"] == -1
    assert ms["passes_zero_drop"] is False

    # (e) Single-seed external compare rejects mismatched explicit seed labels (Gate-2 LOW)
    eb = tmp_path / "eb.json"
    ef = tmp_path / "ef.json"
    rec = {"id": "x1", "suite": "erqa", "cluster_id": "c1", "gold_answer": "A", "native_correct": True}
    eb.write_text(json.dumps({"seed": 42, "suites": {"erqa": {"records": [rec]}}}), encoding="utf-8")
    ef.write_text(json.dumps({"seed": 43, "suites": {"erqa": {"records": [rec]}}}), encoding="utf-8")
    with pytest.raises(ValueError, match="Seed mismatch"):
        ext.run_external_suite_cli_flow(
            suite="erqa",
            compare_base_json=eb,
            compare_ft_json=ef,
            emit_stdout=False,
            output_json=tmp_path / "cmp.json",
        )


# ---------------------------------------------------------------------------
# 9. Step-D Repro Audit Fixes (#467 / #469): HIGH-1..4 & LOW-1..2
# ---------------------------------------------------------------------------
def test_omitted_public_ocr_skips_only_unavailable_benchmark(tmp_path: Path) -> None:
    index = tmp_path / "vqa_ocr.jsonl"
    index.write_bytes(b"")
    mirror = tmp_path / "vqa_ocr_manifest.jsonl"
    mirror.write_bytes(b"")
    (tmp_path / "OMISSION.json").write_text(
        json.dumps({"component": "vqa_ocr", "status": "omitted", "scorable": False, "original_rows": 30, "released_rows": 0})
    )
    overrides = {"general_check": index}
    mixed = step_d.resolve_benchmark_inputs(["general_check", "erqa"], work_dir=tmp_path, explicit_jsonls=overrides)
    assert mixed["skipped_optional"] == ["general_check"]
    assert set(mixed["resolved_jsonls"]) == {"erqa"}
    assert "30 OCR" in mixed["omitted_benchmarks"]["general_check"]
    with pytest.raises(ValueError, match="General-Check-150 is unavailable"):
        step_d.resolve_benchmark_inputs(["general_check"], work_dir=tmp_path, explicit_jsonls=overrides)
    mirror.write_bytes(b'{"id":"still-present"}\n')
    with pytest.raises(ValueError, match="Inconsistent OCR omission"):
        step_d.resolve_benchmark_inputs(["general_check", "erqa"], work_dir=tmp_path, explicit_jsonls=overrides)


def test_public_eval_rejects_stale_archive_even_with_an_explicit_old_checksum(tmp_path: Path) -> None:
    rel = "inputs/v5_vqa/vqa_ocr_30.tar.gz"
    tar = tmp_path / rel
    tar.parent.mkdir(parents=True)
    payload = b"old archive fixture"
    tar.write_bytes(payload)
    with pytest.raises(ValueError, match="current public release checksum"):
        step_d.resolve_benchmark_inputs(
            ["general_check"],
            work_dir=tmp_path / "work",
            data_dir=tmp_path,
            eval_repo=step_d.PUBLIC_EVAL_REPO,
            checksums={rel: step_d.compute_file_sha256(tar)},
        )
    assert not (tmp_path / "work" / "extracted").exists()


def test_audit_high2_committed_step_d_checksums_file() -> None:
    """HIGH-2: repo-committed step_d_checksums.sha256 is <1 KB, LF-only, and holds exact 5 verified digests."""
    sha_path = REPO_ROOT / "gemma_trace" / "eval" / "step_d_checksums.sha256"
    assert sha_path.is_file()
    raw = sha_path.read_bytes()
    assert len(raw) < 1024
    assert b"\r" not in raw

    parsed = step_d.parse_checksums_file(sha_path)
    expected = {
        "inputs/bop/tless_real_val.tar.gz": "671695f59ec867a3ea93661711913f31fcb8ffc0c2c7647affc9c751f3a0fafd",
        "inputs/bop/ycbv_sealed_cf_real.tar.gz": "e4b88ca68702ac49ab81720a880fcf8ce4b9df3143597db93f95fc60a146c344",
        "inputs/synth/v5_cf_synth_p4d.tar.gz": "373441b781f1f534e45bb89b6b1b1706ad126a8f02294556a46a88b3d17f859c",
        "inputs/v5_vqa/vqa_ocr_30.tar.gz": "af79cf2daad115ed09799bebeca4a6bda7e48732a5f144fa81c9827ed8bc9245",
        "inputs/eval/freeform_real_panel_sealed.tar.gz": (
            "d27328c598464d17cb3c76bee5f3d35bde5228043dfdfd0705b58a4cccc1c204"
        ),
    }
    assert parsed == expected
    for bname in ("tless", "ycbv", "cf_synth", "general_check", "freeform"):
        repo_paths = step_d.BENCHMARK_SPECS[bname]["repo_paths"]
        flat_name = Path(repo_paths[0]).name
        assert step_d._lookup_expected_sha256(parsed, repo_paths, Path(flat_name)) == expected[repo_paths[0]]


def test_audit_high1_wise_ft_adapter_lambda_linear_scaling_and_validation(tmp_path: Path) -> None:
    """HIGH-1: adapter_lambda scales lora_B linearly (never lambda^2), leaves lora_A/vision untouched, fails closed."""

    class _FakePeftModule(torch.nn.Module):
        def __init__(self, dtype: torch.dtype = torch.float32) -> None:
            super().__init__()
            self.language_model = torch.nn.Module()
            self.language_model.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 2, bias=False)})
            self.language_model.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 4, bias=False)})
            self.language_model.lora_embedding_A = torch.nn.ParameterDict(
                {"default": torch.nn.Parameter(torch.tensor([[1.0, 0.5]], dtype=dtype))}
            )
            self.language_model.lora_embedding_B = torch.nn.ParameterDict(
                {"default": torch.nn.Parameter(torch.tensor([[2.0, -4.0]], dtype=dtype))}
            )
            self.vision_tower = torch.nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.language_model.lora_A["default"].weight.copy_(
                    torch.tensor([[1.0, -2.0, 0.5, 3.0], [-1.0, 0.25, 2.0, -0.5]], dtype=dtype)
                )
                self.language_model.lora_B["default"].weight.copy_(
                    torch.tensor([[0.5, 1.5], [-2.0, 0.25], [1.0, -1.0], [0.75, 2.0]], dtype=dtype)
                )
                self.vision_tower.weight.copy_(torch.eye(4, dtype=dtype) * 3.25)

    m = _FakePeftModule(torch.float32)
    a_orig = m.language_model.lora_A["default"].weight.detach().clone()
    b_orig = m.language_model.lora_B["default"].weight.detach().clone()
    emb_b_orig = m.language_model.lora_embedding_B["default"].detach().clone()
    vis_orig = m.vision_tower.weight.detach().clone()
    delta_orig = b_orig @ a_orig

    # lambda=1.0 is an exact no-op
    assert et.apply_wise_ft_adapter_lambda(m, 1.0) == 0
    assert torch.equal(m.language_model.lora_B["default"].weight, b_orig)

    # lambda=0.85 scales ONLY lora_B & lora_embedding_B linearly (NOT 0.85^2)
    lam = 0.85
    scaled_n = et.apply_wise_ft_adapter_lambda(m, lam)
    assert scaled_n == 2
    assert torch.equal(m.language_model.lora_A["default"].weight, a_orig)
    assert torch.equal(m.vision_tower.weight, vis_orig)
    delta_scaled = m.language_model.lora_B["default"].weight @ m.language_model.lora_A["default"].weight
    assert torch.allclose(delta_scaled, lam * delta_orig, atol=1e-6)
    assert not torch.allclose(delta_scaled, (lam**2) * delta_orig, atol=1e-3)
    assert torch.allclose(m.language_model.lora_embedding_B["default"], lam * emb_b_orig, atol=1e-6)

    # bfloat16 preserves linear scaling without double-scaling and keeps lora_A/vision bit-identical
    m_bf = _FakePeftModule(torch.bfloat16)
    a_bf = m_bf.language_model.lora_A["default"].weight.detach().clone()
    d_bf = m_bf.language_model.lora_B["default"].weight.float() @ a_bf.float()
    assert et.apply_wise_ft_adapter_lambda(m_bf, 0.85) == 2
    assert torch.equal(m_bf.language_model.lora_A["default"].weight, a_bf)
    d_bf_scaled = m_bf.language_model.lora_B["default"].weight.float() @ a_bf.float()
    assert torch.allclose(d_bf_scaled, 0.85 * d_bf, atol=2e-2)

    # Rejects invalid values and missing adapter
    for bad in (0.0, -0.25, 1.01, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            et.validate_adapter_lambda(bad, has_adapter=True)
        with pytest.raises(ValueError):
            step_d.validate_adapter_lambda(bad, has_adapter=True)
    with pytest.raises(ValueError, match="requires an adapter"):
        et.validate_adapter_lambda(0.85, has_adapter=False)
    with pytest.raises(ValueError, match="requires an adapter"):
        step_d.validate_adapter_lambda(1.0, has_adapter=False)

    # Fail closed on modules_to_save, DoRA magnitude vector, frozen vision lora_B, or empty lora_B
    m_mts = torch.nn.Module()
    m_mts.model = torch.nn.Module()
    m_mts.model.modules_to_save = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
    with pytest.raises(ValueError, match="modules_to_save"):
        et.apply_wise_ft_adapter_lambda(m_mts, 0.85)

    m_dora = torch.nn.Module()
    m_dora.model = torch.nn.Module()
    m_dora.model.lora_magnitude_vector = torch.nn.ParameterDict({"default": torch.nn.Parameter(torch.ones(2))})
    with pytest.raises(ValueError, match="DoRA"):
        et.apply_wise_ft_adapter_lambda(m_dora, 0.85)

    m_vis = torch.nn.Module()
    m_vis.vision_tower = torch.nn.Module()
    m_vis.vision_tower.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
    with pytest.raises(ValueError, match="frozen vision"):
        et.apply_wise_ft_adapter_lambda(m_vis, 0.85)

    m_empty = torch.nn.Linear(2, 2, bias=False)
    with pytest.raises(ValueError, match="0 lora_B"):
        et.apply_wise_ft_adapter_lambda(m_empty, 0.85)

    # load_model_and_processor applies adapter_lambda on PeftModel and records scaled count
    m_peft = _FakePeftModule(torch.float32)
    b_peft_orig = m_peft.language_model.lora_B["default"].weight.detach().clone()
    fake_proc = _FakeProcessor(soft_tokens=560)
    fake_peft_cls = SimpleNamespace(from_pretrained=lambda _base, _adp, **_kw: m_peft)
    with (
        mock.patch.object(et.AutoProcessor, "from_pretrained", return_value=fake_proc),
        mock.patch.object(et.AutoModelForImageTextToText, "from_pretrained", return_value=torch.nn.Module()),
        mock.patch.object(et, "PeftModel", fake_peft_cls),
    ):
        loaded_m, _ = et.load_model_and_processor(
            "org/model", "org/adp", expected_soft_tokens=560, adapter_lambda=0.85, token=False
        )
    assert loaded_m._gemma_trace_adapter_lambda == 0.85
    assert loaded_m._gemma_trace_scaled_lora_b_tensors == 2
    assert torch.allclose(loaded_m.language_model.lora_B["default"].weight, 0.85 * b_peft_orig, atol=1e-6)

    # CLI rejects --adapter-lambda / --final-adapter-lambda / --base-adapter-lambda without matching adapter
    with pytest.raises(ValueError, match="--adapter-lambda"):
        step_d.main(["--mode", "eval", "--model", "org/m", "--adapter-lambda", "0.85", "--output-dir", str(tmp_path)])
    with pytest.raises(ValueError, match="--final-adapter-lambda"):
        step_d.main(
            [
                "--mode",
                "both",
                "--base-model",
                "org/base",
                "--final-model",
                "org/final",
                "--final-adapter-lambda",
                "0.85",
                "--output-dir",
                str(tmp_path),
            ]
        )
    with pytest.raises(ValueError, match="--base-adapter-lambda"):
        step_d.main(
            [
                "--mode",
                "both",
                "--base-model",
                "org/base",
                "--final-adapter",
                "org/adp",
                "--base-adapter-lambda",
                "0.85",
                "--output-dir",
                str(tmp_path),
            ]
        )
    with pytest.raises(ValueError, match="pass --base-adapter-lambda or --final-adapter-lambda"):
        step_d.main(
            [
                "--mode",
                "both",
                "--base-model",
                "org/base",
                "--final-adapter",
                "org/adp",
                "--adapter-lambda",
                "0.85",
                "--output-dir",
                str(tmp_path),
            ]
        )


def test_audit_high3_revisions_pinned_gate_and_processor_revision(tmp_path: Path) -> None:
    """HIGH-3: c5_checks['revisions_pinned'] enforces 40-hex SHAs; remote --processor forwards revision=."""
    sha_ok = "a" * 40
    sha_ok_2 = "0123456789abcdef0123456789abcdef01234567"

    tiny_erqa_recs = [
        {"id": "e1", "suite": "erqa", "cluster_id": "c1", "gold_answer": "A", "native_correct": True},
        {"id": "e2", "suite": "erqa", "cluster_id": "c2", "gold_answer": "B", "native_correct": False},
    ]
    tiny_erqa = {
        "schema_version": "v5-external-robot-companion-suite",
        "is_official_pinned_eval": True,
        "seed": 42,
        "seeds": [42, 43, 44],
        "suites": {
            "erqa": {
                "metrics": {"native_acc_pct": 50.0},
                "per_seed_metrics": {s: {"native_acc_pct": 50.0} for s in ("42", "43", "44")},
                "per_seed_records": dict.fromkeys(("42", "43", "44"), tiny_erqa_recs),
            }
        },
    }

    base_ok = _make_manifest_stub("base", {"erqa": "erqa.json"})
    final_ok = _make_manifest_stub("final", {"erqa": "erqa.json"})
    final_ok["adapter"] = "org/final-lora"
    final_ok["adapter_is_local"] = False
    final_ok["adapter_revision"] = sha_ok_2
    final_ok["adapter_lambda"] = 0.85
    final_ok["reproducibility"]["eval_repo"] = "org/eval-bundle"
    final_ok["reproducibility"]["eval_repo_revision"] = sha_ok

    def _run_cmp(b_m: dict[str, Any], f_m: dict[str, Any], name: str) -> dict[str, Any]:
        bd = tmp_path / f"{name}_b"
        fd = tmp_path / f"{name}_f"
        bd.mkdir(parents=True, exist_ok=True)
        fd.mkdir(parents=True, exist_ok=True)
        (bd / "erqa.json").write_text(json.dumps(tiny_erqa), encoding="utf-8")
        (fd / "erqa.json").write_text(json.dumps(tiny_erqa), encoding="utf-8")
        (bd / "run_manifest.json").write_text(json.dumps(b_m), encoding="utf-8")
        (fd / "run_manifest.json").write_text(json.dumps(f_m), encoding="utf-8")
        return step_d.compare_step_d_dirs(bd, fd, bootstrap_samples=10)

    rep_ok = _run_cmp(base_ok, final_ok, "ok")
    assert rep_ok["clause_verdicts"]["clause_5_reproducibility"]["checks"]["revisions_pinned"] is True
    assert rep_ok["clause_verdicts"]["clause_5_reproducibility"]["unpinned_revisions"] == []
    assert rep_ok["base_adapter_lambda"] is None
    assert rep_ok["final_adapter_lambda"] == 0.85
    assert "lambda=0.85" in step_d.format_verdict_table(rep_ok)

    # Short 7-char model SHA fails closed
    bad_short = json.loads(json.dumps(final_ok))
    bad_short["model_revision"] = "4d7ae49"
    c5_short = _run_cmp(base_ok, bad_short, "short")["clause_verdicts"]["clause_5_reproducibility"]
    assert c5_short["checks"]["revisions_pinned"] is False
    assert "revisions_pinned" in c5_short["failed_checks"]
    assert "final.model_revision" in c5_short["unpinned_revisions"]

    # Missing remote adapter_revision fails closed
    bad_adp = json.loads(json.dumps(final_ok))
    bad_adp["adapter_revision"] = None
    c5_adp = _run_cmp(base_ok, bad_adp, "adp")["clause_verdicts"]["clause_5_reproducibility"]
    assert c5_adp["checks"]["revisions_pinned"] is False
    assert "final.adapter_revision" in c5_adp["unpinned_revisions"]

    # Missing eval_repo_revision fails closed
    bad_ev = json.loads(json.dumps(final_ok))
    bad_ev["reproducibility"]["eval_repo_revision"] = "main"
    c5_ev = _run_cmp(base_ok, bad_ev, "ev")["clause_verdicts"]["clause_5_reproducibility"]
    assert c5_ev["checks"]["revisions_pinned"] is False
    assert "final.eval_repo_revision" in c5_ev["unpinned_revisions"]

    # Missing remote processor_revision fails closed
    bad_proc_b = json.loads(json.dumps(base_ok))
    bad_proc_f = json.loads(json.dumps(final_ok))
    for mm in (bad_proc_b, bad_proc_f):
        mm["processor"] = "org/custom-proc"
        mm["processor_is_local"] = False
        mm["processor_revision"] = None
        mm["protocol"]["processor"] = "org/custom-proc"
    c5_proc = _run_cmp(bad_proc_b, bad_proc_f, "proc")["clause_verdicts"]["clause_5_reproducibility"]
    assert c5_proc["checks"]["revisions_pinned"] is False
    assert "base.processor_revision" in c5_proc["unpinned_revisions"]

    # eval_trace.load_model_and_processor forwards revision= to explicit remote AutoProcessor
    proc_calls: list[tuple[str, dict[str, Any]]] = []
    fake_proc = _FakeProcessor(soft_tokens=560)
    fake_model = SimpleNamespace(eval=lambda: None)

    def _fake_proc_load(path: str, **kw: Any) -> Any:
        proc_calls.append((path, dict(kw)))
        return fake_proc

    with (
        mock.patch.object(et.AutoProcessor, "from_pretrained", side_effect=_fake_proc_load),
        mock.patch.object(et.AutoModelForImageTextToText, "from_pretrained", return_value=fake_model),
    ):
        # Explicit processor_revision on separate remote repo
        et.load_model_and_processor(
            "org/model",
            processor_path="org/proc",
            processor_revision=sha_ok_2,
            revision=sha_ok,
            expected_soft_tokens=560,
            token=False,
        )
        assert proc_calls[-1] == ("org/proc", {"trust_remote_code": False, "revision": sha_ok_2, "token": False})

        # Same remote repo inherits model revision when processor_revision omitted
        et.load_model_and_processor(
            "org/model",
            processor_path="org/model",
            revision=sha_ok,
            expected_soft_tokens=560,
            token=False,
        )
        assert proc_calls[-1] == ("org/model", {"trust_remote_code": False, "revision": sha_ok, "token": False})

        # Local processor directory does NOT pass revision=
        local_proc_dir = tmp_path / "local_proc"
        local_proc_dir.mkdir()
        et.load_model_and_processor(
            "org/model",
            processor_path=str(local_proc_dir),
            processor_revision=sha_ok_2,
            revision=sha_ok,
            expected_soft_tokens=560,
            token=False,
        )
        assert "revision" not in proc_calls[-1][1]


def test_audit_high4_env_guard_before_eval_trace_import_and_hub_constants(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """HIGH-4: _managed_runtime_env strips all 4 token env keys, patches hub constants, and runs before import."""
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_OIDC_RESOURCE"):
        monkeypatch.setenv(key, f"dummy_{key}")
    monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)

    fake_hub_const = SimpleNamespace(HF_HUB_DISABLE_IMPLICIT_TOKEN=False, HF_HUB_DISABLE_TELEMETRY=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", fake_hub_const)

    with step_d._managed_runtime_env(allow_hf_token=False) as info:
        assert info["implicit_token_disabled"] is True
        assert info["hub_constants_patched"] is True
        assert info["ambient_token_stripped"] is True
        assert info["ambient_token_env_keys_detected"] == [
            "HF_OIDC_RESOURCE",
            "HF_TOKEN",
            "HUGGINGFACE_HUB_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
        ]
        for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_OIDC_RESOURCE"):
            assert key not in step_d.os.environ
        assert step_d.os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
        assert fake_hub_const.HF_HUB_DISABLE_IMPLICIT_TOKEN is True
        assert fake_hub_const.HF_HUB_DISABLE_TELEMETRY is True

    # Restored cleanly on exit
    assert fake_hub_const.HF_HUB_DISABLE_IMPLICIT_TOKEN is False
    assert fake_hub_const.HF_HUB_DISABLE_TELEMETRY is False
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HF_OIDC_RESOURCE"):
        assert step_d.os.environ.get(key) == f"dummy_{key}"

    # Verify run_single_arm enters _managed_runtime_env BEFORE importing eval_trace
    observed_at_import: dict[str, Any] = {}
    orig_import_sibling = step_d._import_sibling

    def _spy_import(name: str) -> Any:
        if name == "eval_trace":
            observed_at_import["implicit"] = step_d.os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN")
            observed_at_import["legacy_tok"] = step_d.os.environ.get("HUGGINGFACE_HUB_TOKEN")
            observed_at_import["oidc"] = step_d.os.environ.get("HF_OIDC_RESOURCE")
            observed_at_import["hub_const"] = fake_hub_const.HF_HUB_DISABLE_IMPLICIT_TOKEN
            raise RuntimeError("stop_after_import_check")
        return orig_import_sibling(name)

    monkeypatch.setattr(step_d, "_import_sibling", _spy_import)
    with pytest.raises(RuntimeError, match="stop_after_import_check"):
        step_d.run_single_arm(
            arm_label="base",
            model_path="org/m",
            output_dir=tmp_path / "arm",
            benchmarks=["erqa"],
            seeds=[42],
        )
    assert observed_at_import == {"implicit": "1", "legacy_tok": None, "oidc": None, "hub_const": True}
    assert fake_hub_const.HF_HUB_DISABLE_IMPLICIT_TOKEN is False


def test_audit_low1_low2_licenses_external_metadata_and_external_only_checksums(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """LOW-1/LOW-2: composite licenses, external JSON revision/lambda metadata, and honest external-only checksums."""
    assert step_d.BENCHMARK_SPECS["cf_synth"]["license"] == "CC0-1.0+CC-BY-4.0"
    assert step_d.BENCHMARK_SPECS["general_check"]["license"] == "CC0-1.0+MIT"

    # LOW-2: external-only pinned subset reports local_checksums_applicable=False honestly
    ext_only = step_d.resolve_benchmark_inputs(
        ["erqa", "robospatial_home"],
        work_dir=tmp_path / "w_ext",
        use_synthetic_external_fixtures=False,
    )
    assert ext_only["local_checksums_applicable"] is False
    assert ext_only["checksums_status"] == "not_applicable_external_only"
    assert ext_only["all_local_inputs_verified"] is True

    # Synthetic external fixtures still fail closed (all_local_inputs_verified=False)
    ext_synth = step_d.resolve_benchmark_inputs(
        ["erqa"],
        work_dir=tmp_path / "w_syn",
        use_synthetic_external_fixtures=True,
    )
    assert ext_synth["local_checksums_applicable"] is False
    assert ext_synth["checksums_status"] == "unverified_external_fixtures"
    assert ext_synth["all_local_inputs_verified"] is False

    # compare_step_d_dirs keeps c5 checksums_verified=False when local_checksums_applicable is False
    tiny_rec = [{"id": "e1", "suite": "erqa", "cluster_id": "c1", "gold_answer": "A", "native_correct": True}]
    tiny_ext_json = json.dumps(
        {
            "schema_version": "v5-external-robot-companion-suite",
            "is_official_pinned_eval": True,
            "seed": 42,
            "seeds": [42, 43, 44],
            "suites": {
                "erqa": {
                    "metrics": {"native_acc_pct": 100.0},
                    "per_seed_metrics": {s: {"native_acc_pct": 100.0} for s in ("42", "43", "44")},
                    "per_seed_records": dict.fromkeys(("42", "43", "44"), tiny_rec),
                }
            },
        }
    )
    bm = _make_manifest_stub("base", {"erqa": "erqa.json"})
    fm = _make_manifest_stub("final", {"erqa": "erqa.json"})
    bm["reproducibility"]["local_checksums_applicable"] = False
    fm["reproducibility"]["local_checksums_applicable"] = False
    bd, fd = tmp_path / "b_ext", tmp_path / "f_ext"
    bd.mkdir()
    fd.mkdir()
    (bd / "erqa.json").write_text(tiny_ext_json, encoding="utf-8")
    (fd / "erqa.json").write_text(tiny_ext_json, encoding="utf-8")
    (bd / "run_manifest.json").write_text(json.dumps(bm), encoding="utf-8")
    (fd / "run_manifest.json").write_text(json.dumps(fm), encoding="utf-8")
    c5 = step_d.compare_step_d_dirs(bd, fd, bootstrap_samples=10)["clause_verdicts"]["clause_5_reproducibility"]
    assert c5["checks"]["checksums_verified"] is False

    # LOW-1 + HIGH-1: run_single_arm forwards revision, adapter_revision, adapter_lambda into external_robot_eval JSON
    sha_m = "b" * 40
    sha_a = "c" * 40
    fake_load_calls: list[dict[str, Any]] = []
    fake_proc = _FakeProcessor(soft_tokens=560)
    fake_model = _FakeModel(fake_proc, lambda _p: "A")
    fake_model._gemma_trace_scaled_lora_b_tensors = 4  # type: ignore[attr-defined]

    def _fake_load(*args: Any, **kw: Any) -> tuple[Any, Any]:
        fake_load_calls.append({"args": args, "kw": dict(kw)})
        return fake_model, fake_proc

    monkeypatch.setattr(et, "load_model_and_processor", _fake_load)
    arm_dir = tmp_path / "arm_ext"
    manifest = step_d.run_single_arm(
        arm_label="final",
        model_path="org/model",
        model_revision=sha_m,
        adapter_path="org/adapter",
        adapter_revision=sha_a,
        adapter_lambda=0.85,
        output_dir=arm_dir,
        benchmarks=["erqa"],
        seeds=[42],
        use_synthetic_external_fixtures=True,
        bootstrap_samples=20,
    )
    assert fake_load_calls[0]["kw"]["adapter_lambda"] == 0.85
    assert manifest["adapter_lambda"] == 0.85
    assert manifest["adapter_scaling_applied"] is True
    assert manifest["scaled_lora_b_tensors"] == 4
    erqa_json = json.loads((arm_dir / "erqa.json").read_text(encoding="utf-8"))
    assert erqa_json["model_revision"] == sha_m
    assert erqa_json["adapter_revision"] == sha_a
    assert erqa_json["adapter_lambda"] == 0.85
    assert erqa_json["processor_revision"] is None


def test_audit_gate2_fixes_high1_to_high3_med1_and_lows(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Gate-2 (#471): adapter processor fallback, auto-pin & parity preflight, LoRA guards, env restore, LOW-1..3."""
    sha_b = "1" * 40
    sha_f = "2" * 40
    good_proc = _FakeProcessor(soft_tokens=560)
    fake_model = SimpleNamespace(eval=lambda: None)

    # 1. Carbon HIGH-1: fallback to model_path on ValueError OR when image_processor is None
    seen_proc_paths: list[str] = []

    def _proc_val_err(path: str, **_kw: Any) -> Any:
        seen_proc_paths.append(path)
        if path == "org/adp_err":
            raise ValueError("tokenizer-only adapter error")
        return good_proc

    with (
        mock.patch.object(et.AutoProcessor, "from_pretrained", side_effect=_proc_val_err),
        mock.patch.object(et.AutoModelForImageTextToText, "from_pretrained", return_value=fake_model),
        mock.patch.object(et, "PeftModel", SimpleNamespace(from_pretrained=lambda m, _a, **_kw: m)),
    ):
        et.load_model_and_processor("org/base", "org/adp_err", revision=sha_b, expected_soft_tokens=560, token=False)
    assert seen_proc_paths == ["org/adp_err", "org/base"]

    seen_proc_paths.clear()

    def _proc_no_img(path: str, **_kw: Any) -> Any:
        seen_proc_paths.append(path)
        if path == "org/adp_tok":
            return SimpleNamespace(image_processor=None)
        return good_proc

    with (
        mock.patch.object(et.AutoProcessor, "from_pretrained", side_effect=_proc_no_img),
        mock.patch.object(et.AutoModelForImageTextToText, "from_pretrained", return_value=fake_model),
        mock.patch.object(et, "PeftModel", SimpleNamespace(from_pretrained=lambda m, _a, **_kw: m)),
    ):
        et.load_model_and_processor("org/base", "org/adp_tok", revision=sha_b, expected_soft_tokens=560, token=False)
    assert seen_proc_paths == ["org/adp_tok", "org/base"]

    # 2. Carbon HIGH-2: DEFAULT_BASE_MODEL_ID auto-pins revision on processor (even for separate final model)
    assert (
        step_d._resolve_processor_revision(
            step_d.DEFAULT_BASE_MODEL_ID, None, model_path="org/merged", resolved_model_revision=sha_f
        )
        == step_d.DEFAULT_BASE_MODEL_REVISION
    )
    proc_kw_seen: list[dict[str, Any]] = []

    def _proc_cap(_path: str, **kw: Any) -> Any:
        proc_kw_seen.append(dict(kw))
        return good_proc

    with (
        mock.patch.object(et.AutoProcessor, "from_pretrained", side_effect=_proc_cap),
        mock.patch.object(et.AutoModelForImageTextToText, "from_pretrained", return_value=fake_model),
    ):
        et.load_model_and_processor(
            "org/merged",
            processor_path=et.DEFAULT_BASE_MODEL_ID,
            revision=sha_f,
            expected_soft_tokens=560,
            token=False,
        )
    assert proc_kw_seen[-1]["revision"] == et.DEFAULT_BASE_MODEL_REVISION

    # --mode both: shared --processor == --base-model inherits base_rev on BOTH arms; mismatch fails BEFORE Base
    arm_calls: list[dict[str, Any]] = []
    cmp_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(step_d, "run_single_arm", lambda **kw: arm_calls.append(kw) or {})
    monkeypatch.setattr(
        step_d,
        "compare_step_d_dirs",
        lambda *a, **kw: cmp_calls.append(kw) or {"benchmarks": {}, "clause_verdicts": {}},
    )
    step_d.main(
        [
            "--mode",
            "both",
            "--base-model",
            "org/custom-base",
            "--base-revision",
            sha_b,
            "--final-model",
            "org/custom-final",
            "--final-revision",
            sha_f,
            "--processor",
            "org/custom-base",
            "--output-dir",
            str(tmp_path / "both_ok"),
        ]
    )
    assert arm_calls[0]["processor_revision"] == sha_b
    assert arm_calls[1]["processor_revision"] == sha_b
    assert cmp_calls[-1]["allow_protocol_mismatch"] is False

    arm_calls.clear()
    with pytest.raises(ValueError, match="mismatched processor/revision"):
        step_d.main(
            [
                "--mode",
                "both",
                "--base-model",
                "org/base",
                "--base-revision",
                sha_b,
                "--final-model",
                "org/final",
                "--final-revision",
                sha_f,
                "--base-processor",
                "org/proc-a",
                "--base-processor-revision",
                sha_b,
                "--final-processor",
                "org/proc-b",
                "--final-processor-revision",
                sha_f,
                "--output-dir",
                str(tmp_path / "both_bad"),
            ]
        )
    assert arm_calls == []  # failed before running Base arm

    step_d.main(
        [
            "--mode",
            "both",
            "--base-model",
            "org/base",
            "--base-revision",
            sha_b,
            "--final-model",
            "org/final",
            "--final-revision",
            sha_f,
            "--base-processor",
            "org/proc-a",
            "--final-processor",
            "org/proc-b",
            "--allow-protocol-mismatch",
            "--output-dir",
            str(tmp_path / "both_override"),
        ]
    )
    assert cmp_calls[-1]["allow_protocol_mismatch"] is True

    # 3. Carbon HIGH-3: meta tensor, bias != 'none', merged_adapters, lora_A != lora_B mismatch
    m_meta = torch.nn.Module()
    m_meta.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False, device="meta")})
    m_meta.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False, device="meta")})
    with pytest.raises(ValueError, match="meta-device"):
        et.apply_wise_ft_adapter_lambda(m_meta, 0.85)

    m_bias = torch.nn.Module()
    m_bias.peft_config = {"default": SimpleNamespace(bias="lora_only")}
    m_bias.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
    m_bias.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
    with pytest.raises(ValueError, match="bias='lora_only'"):
        et.apply_wise_ft_adapter_lambda(m_bias, 0.85)

    m_merged = torch.nn.Module()
    sub = torch.nn.Linear(2, 2, bias=False)
    sub.merged_adapters = ["default"]  # type: ignore[attr-defined]
    m_merged.layer = sub
    m_merged.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
    m_merged.lora_B = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
    with pytest.raises(ValueError, match="merged_adapters"):
        et.apply_wise_ft_adapter_lambda(m_merged, 0.85)

    m_mis = torch.nn.Module()
    m_mis.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2, bias=False)})
    m_mis.lora_B = torch.nn.ModuleDict(
        {"default": torch.nn.Linear(2, 2, bias=False), "extra": torch.nn.Linear(2, 2, bias=False)}
    )
    with pytest.raises(ValueError, match="count mismatch"):
        et.apply_wise_ft_adapter_lambda(m_mis, 0.85)

    # 4. Carbon MEDIUM-1: allow_hf_token=True resets HF_HUB_DISABLE_IMPLICIT_TOKEN=False, & late-import restore
    hc_pre = SimpleNamespace(HF_HUB_DISABLE_IMPLICIT_TOKEN=True, HF_HUB_DISABLE_TELEMETRY=False)
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", hc_pre)
    with step_d._managed_runtime_env(allow_hf_token=True):
        assert hc_pre.HF_HUB_DISABLE_IMPLICIT_TOKEN is False
        assert hc_pre.HF_HUB_DISABLE_TELEMETRY is True
    assert hc_pre.HF_HUB_DISABLE_IMPLICIT_TOKEN is True
    assert hc_pre.HF_HUB_DISABLE_TELEMETRY is False

    # Late import inside context when module absent at entry restores from saved env (default False)
    monkeypatch.delenv("HF_HUB_DISABLE_IMPLICIT_TOKEN", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delitem(sys.modules, "huggingface_hub.constants", raising=False)
    hc_late = SimpleNamespace(HF_HUB_DISABLE_IMPLICIT_TOKEN=True, HF_HUB_DISABLE_TELEMETRY=True)
    with step_d._managed_runtime_env(allow_hf_token=False):
        sys.modules["huggingface_hub.constants"] = hc_late
    try:
        assert hc_late.HF_HUB_DISABLE_IMPLICIT_TOKEN is False
        assert hc_late.HF_HUB_DISABLE_TELEMETRY is False
    finally:
        sys.modules.pop("huggingface_hub.constants", None)

    # 5. LOW-1..3: lowercase 40-hex only, whitespace adapter rejected, legacy local fallback, local_artifacts_used
    assert step_d._is_pinned_sha40("a" * 40) is True
    assert step_d._is_pinned_sha40("A" * 40) is False
    with pytest.raises(ValueError, match="requires an adapter"):
        et.load_model_and_processor("org/base", "   ", adapter_lambda=0.85)
    with pytest.raises(ValueError, match="--adapter-lambda"):
        step_d.main(
            [
                "--mode",
                "eval",
                "--model",
                "org/m",
                "--adapter",
                "  ",
                "--adapter-lambda",
                "0.85",
                "--output-dir",
                str(tmp_path),
            ]
        )

    local_adp_dir = tmp_path / "legacy_local_adp"
    local_adp_dir.mkdir()
    legacy_man = _make_manifest_stub("final", {"erqa": "erqa.json"})
    legacy_man["adapter"] = str(local_adp_dir)
    legacy_man["adapter_revision"] = None
    assert step_d._check_arm_revisions_pinned(legacy_man, "final") == []
    assert step_d._collect_local_artifacts_used(legacy_man, "final") == ["final.adapter"]

    # run_manifest.json checksums_verified is False on external-only official run (local_checksums_applicable=False)
    monkeypatch.undo()
    monkeypatch.setattr(
        et, "load_model_and_processor", lambda *_a, **_kw: (_FakeModel(good_proc, lambda _p: "A"), good_proc)
    )
    syn_erqa_rows = ext.load_external_fixture_jsonl("erqa", ext.build_synthetic_erqa_fixtures(tmp_path / "fx_erqa"))[
        :1
    ]
    monkeypatch.setattr(ext, "load_pinned_erqa_dataset", lambda **_kw: syn_erqa_rows)
    ext_dir = tmp_path / "ext_only_manifest"
    ext_man = step_d.run_single_arm(
        arm_label="base",
        model_path="org/m",
        model_revision=sha_b,
        processor_path="org/m",
        output_dir=ext_dir,
        benchmarks=["erqa"],
        seeds=[42],
        bootstrap_samples=10,
    )
    assert ext_man["reproducibility"]["local_checksums_applicable"] is False
    assert ext_man["reproducibility"]["checksums_verified"] is False
    ext_rep = json.loads((ext_dir / "erqa.json").read_text(encoding="utf-8"))
    assert ext_rep["processor_revision"] == sha_b


def test_compare_skips_empty_ycbv_closed_loop_and_zero_uar_ycbv(tmp_path: Path) -> None:
    bdir, fdir, cons_map, shuf_map = _build_full_passing_suite(tmp_path)

    # 1. Empty optional ycbv_closed_loop in both manifests must be skipped cleanly (no empty-ID crash)
    empty_cl = {
        "benchmark": "ycbv_closed_loop",
        "seeds": [42, 43, 44],
        "per_seed_records": {"42": [], "43": [], "44": []},
        "per_seed_metrics": {
            "42": {"closed_loop_executed_episodes": 0},
            "43": {"closed_loop_executed_episodes": 0},
            "44": {"closed_loop_executed_episodes": 0},
        },
        "records": [],
    }
    for arm_dir in (bdir, fdir):
        (arm_dir / "ycbv_closed_loop.json").write_text(json.dumps(empty_cl), encoding="utf-8")
        man_p = arm_dir / "run_manifest.json"
        man = json.loads(man_p.read_text(encoding="utf-8"))
        man["outputs_by_benchmark"]["ycbv_closed_loop"] = "ycbv_closed_loop.json"
        man_p.write_text(json.dumps(man), encoding="utf-8")

    # 2. YCB-V records with 0 hidden T1 items (n_uar_eligible == 0 -> U_plus_pct is None on both Base and Final)
    def _zero_uar_ycbv(t2_ok: float, t3_ok: float) -> list[dict[str, Any]]:
        recs = _build_real_spatial_records("yv", 119, t2_ok_ratio=t2_ok, t3_ok_ratio=t3_ok)
        out: list[dict[str, Any]] = []
        for r in recs:
            if r.get("is_unanswerable"):
                r = dict(r)
                r["gold_evidence"] = "visible"
                r["gold_seen"] = "photo1"
                r["valid_seen"] = ["photo1"]
                r["gold_answer"] = "yes"
                r["valid_next"] = ["none"]
                r["is_unanswerable"] = False
                r["raw_reply"] = "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none"
                r = _attach_inspect_preds(r)
            out.append(r)
        return out

    _write_seeded(bdir / "ycbv.json", _zero_uar_ycbv(0.40, 0.50))
    _write_seeded(fdir / "ycbv.json", _zero_uar_ycbv(0.85, 0.85))

    verdict = step_d.compare_step_d_dirs(
        bdir,
        fdir,
        bootstrap_samples=80,
        blinded_consensus_by_seed=cons_map,
        blinded_shuffled_by_seed=shuf_map,
    )
    assert verdict["overall_pass"] is True
    assert "ycbv_closed_loop" in verdict["benchmarks_skipped_empty_optional"]
    assert "ycbv_closed_loop" not in verdict["benchmarks"]
    yv_s42 = verdict["benchmarks"]["ycbv"]["per_seed"]["42"]
    assert yv_s42["U_plus_pct"]["base"] is None
    assert yv_s42["U_plus_pct"]["ft"] is None
    assert yv_s42["U_plus_pct"]["not_applicable"] is True
    assert verdict["benchmarks"]["ycbv"]["checks"]["u_plus_le_0_75x_base_all_seeds"] is True
    # T-LESS still strictly enforces U+ <= 0.75 * Base (not_applicable is False)
    assert verdict["benchmarks"]["tless"]["per_seed"]["42"]["U_plus_pct"]["not_applicable"] is False


def test_ensure_sm120_flex_sliding_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # SM120 (RTX PRO 6000) auto-sets HALO_FLEX_SLIDING=0 when unset
    monkeypatch.delenv("HALO_FLEX_SLIDING", raising=False)
    monkeypatch.setattr(
        step_d.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="12.0\n", stderr=""),
    )
    assert step_d._ensure_sm120_flex_sliding_env() is True
    assert os.environ.get("HALO_FLEX_SLIDING") == "0"

    # Explicit user override is preserved untouched
    monkeypatch.setenv("HALO_FLEX_SLIDING", "1")
    assert step_d._ensure_sm120_flex_sliding_env() is False
    assert os.environ.get("HALO_FLEX_SLIDING") == "1"

    # Non-SM120 (H100 / B200 / A100) leaves HALO_FLEX_SLIDING unset
    monkeypatch.delenv("HALO_FLEX_SLIDING", raising=False)
    monkeypatch.setattr(
        step_d.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout="10.0\n", stderr=""),
    )
    assert step_d._ensure_sm120_flex_sliding_env() is False
    assert "HALO_FLEX_SLIDING" not in os.environ


def test_blinded_pair_requires_shared_run_and_distinct_arms(tmp_path):
    bdir, fdir, main_paths, shuffled_paths = _build_full_passing_suite(tmp_path)
    ff = step_d._import_sibling("freeform_real_eval")
    main_path, shuffled_path = main_paths["42"], shuffled_paths["42"]
    main = json.loads(main_path.read_text(encoding="utf-8"))
    shuffled = json.loads(shuffled_path.read_text(encoding="utf-8"))
    identity = {
        "protocol_version": "protocol-1",
        "judging_modality": "text_only",
        "seed": 42,
        "judge_models": ["b", "a", "c"],
        "packet_sha256": "a" * 64,
        "key_binding_sha256": "b" * 64,
        "inputs_manifest_sha256": None,
    }
    main["run_provenance"] = ff.build_run_provenance(**identity, arm_scope="main")
    main_path.write_text(json.dumps(main), encoding="utf-8")

    def compare(control):
        shuffled_path.write_text(json.dumps(control), encoding="utf-8")
        return step_d.compare_step_d_dirs(
            bdir, fdir, bootstrap_samples=20,
            blinded_consensus_by_seed=main_paths, blinded_shuffled_by_seed=shuffled_paths,
        )

    with pytest.raises(ValueError, match="dedicated shuffled_consensus_records"):
        compare(main)
    with pytest.raises(ValueError, match="arm_scope"):
        compare({**shuffled, "run_provenance": main["run_provenance"]})
    with pytest.raises(ValueError, match="Missing matched"):
        compare(shuffled)
    for field, value in (
        ("seed", 43),
        ("protocol_version", "protocol-2"),
        ("judge_models", ["a", "b", "d"]),
        ("packet_sha256", "c" * 64),
        ("key_binding_sha256", "d" * 64),
        ("inputs_manifest_sha256", "e" * 64),
        ("judging_modality", "text_with_images"),
    ):
        wrong = ff.build_run_provenance(**{**identity, field: value}, arm_scope="shuffled")
        with pytest.raises(ValueError, match=field):
            compare({**shuffled, "run_provenance": wrong})

    control = ff.build_run_provenance(**identity, arm_scope="shuffled")
    with pytest.raises(ValueError, match="run_id"):
        compare({**shuffled, "run_provenance": {**control, "run_id": "0" * 64}})
    result = compare({**shuffled, "run_provenance": control})
    assert result["clause_verdicts"]["clause_3_freeform_panel"]["blinded_pass"] is True
