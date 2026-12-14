"""CPU-only unit tests for Gemma-TRACE v4.5-Lean training, concise replay, dataset assembly, and WiSE-FT."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import py_compile
import random
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
import yaml
from datasets import load_from_disk
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import TrainingArguments

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACE_ROOT = REPO_ROOT / "gemma_trace"
TRAIN_ROOT = TRACE_ROOT / "train"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_train_pkg = importlib.import_module("gemma_trace.train")
_assemble_mod = importlib.import_module("gemma_trace.train.assemble_v45_dataset")
_replay_mod = importlib.import_module("gemma_trace.train.build_concise_replay")
_wise_mod = importlib.import_module("gemma_trace.train.wise_ft_merge")
_verify_artifacts_mod = importlib.import_module("gemma_trace.scripts.verify_pilot_artifacts")

DEFAULT_P1_SYSTEM_PROMPT_RATIO = _assemble_mod.DEFAULT_P1_SYSTEM_PROMPT_RATIO
P1_SYSTEM_PROMPT_INSPECT = _assemble_mod.P1_SYSTEM_PROMPT_INSPECT
P1_SYSTEM_PROMPT_MCQ = _assemble_mod.P1_SYSTEM_PROMPT_MCQ
assemble_v45_dataset = _assemble_mod.assemble_v45_dataset
classify_spatial_slot = _assemble_mod.classify_spatial_slot
compute_dhash64 = _assemble_mod.compute_dhash64
compute_image_sha256 = _assemble_mod.compute_image_sha256
compute_token_share_report = _assemble_mod.compute_token_share_report
compute_v5_arm_slot_quotas = _assemble_mod.compute_v5_arm_slot_quotas
dhash_hamming = _assemble_mod.dhash_hamming

DEFAULT_MAX_COMPLETION_TOKENS = _replay_mod.DEFAULT_MAX_COMPLETION_TOKENS
FULL_REPLAY_ROWS = _replay_mod.FULL_REPLAY_ROWS
NO_TOOL_REPLAY_SHARE = _replay_mod.NO_TOOL_REPLAY_SHARE
PILOT_REPLAY_ROWS = _replay_mod.PILOT_REPLAY_ROWS
REPLAY_SLICES = _replay_mod.REPLAY_SLICES
SPATIAL_FORBIDDEN_RE = _replay_mod.SPATIAL_FORBIDDEN_RE
assert_zero_general_check_overlap = _replay_mod.assert_zero_general_check_overlap
build_concise_replay_rows = _replay_mod.build_concise_replay_rows
build_real_clean_vqa_manifest = _replay_mod.build_real_clean_vqa_manifest
contains_spatial_terms = _replay_mod.contains_spatial_terms
strip_spatial_terms = _replay_mod.strip_spatial_terms
validate_vqa_source = _replay_mod.validate_vqa_source
write_concise_replay_jsonl = _replay_mod.write_concise_replay_jsonl

build_wise_ft_sweep = _wise_mod.build_wise_ft_sweep
hash_frozen_vision_tensors = _wise_mod.hash_frozen_vision_tensors
wise_ft_interpolate = _wise_mod.wise_ft_interpolate

def _find_cached_tokenizer() -> Path | None:
    candidates: list[Path] = []
    scratch_dir = os.environ.get("GEMMA_TRACE_SCRATCH_DIR", "").strip()
    if scratch_dir:
        candidates.append(Path(scratch_dir) / "gemma4_proc_560" / "tokenizer.json")
    candidates.append(Path(os.environ.get("TEMP", tempfile.gettempdir())) / "gemma4_tokenizer.json")
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ast_dataclass_fields(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    names.add(stmt.target.id)
    return names


def _render_distinct_scene_image(seed: int, size: tuple[int, int] = (240, 180)) -> Image.Image:
    """Create a visually structured RGB image with unique gradients and shapes so dHash separates scenes cleanly."""
    rng = random.Random(seed)
    w, h = size
    img = Image.new("RGB", (w, h), (rng.randint(20, 235), rng.randint(20, 235), rng.randint(20, 235)))
    draw = ImageDraw.Draw(img)
    for _ in range(10):
        x0 = rng.randint(0, w - 30)
        y0 = rng.randint(0, h - 30)
        x1 = rng.randint(x0 + 12, w)
        y1 = rng.randint(y0 + 12, h)
        col = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        if rng.random() < 0.5:
            draw.rectangle([x0, y0, x1, y1], fill=col)
        else:
            draw.ellipse([x0, y0, x1, y1], fill=col)
    return img


def _make_mock_modal_module() -> types.ModuleType:
    dummy_modal = types.ModuleType("modal")

    class _DummyImage:
        @staticmethod
        def from_registry(*_a, **_kw):
            return _DummyImage()

        @staticmethod
        def debian_slim(*_a, **_kw):
            return _DummyImage()

        def entrypoint(self, *_a, **_kw):
            return self

        def pip_install(self, *_a, **_kw):
            return self

        def run_commands(self, *_a, **_kw):
            return self

        def env(self, *_a, **_kw):
            return self

        def add_local_dir(self, *_a, **_kw):
            raise AssertionError("add_local_dir must not run inside remote worker when modal.is_local() is False")

    class _DummyApp:
        def __init__(self, *_a, **_kw):
            pass

        def function(self, *_a, **_kw):
            return lambda fn: fn

        def local_entrypoint(self, *_a, **_kw):
            return lambda fn: fn

    class _DummyVolume:
        @staticmethod
        def from_name(*_a, **_kw):
            return object()

    class _DummySecret:
        @staticmethod
        def from_name(*_a, **_kw):
            return object()

    dummy_modal.App = _DummyApp
    dummy_modal.Image = _DummyImage
    dummy_modal.Volume = _DummyVolume
    dummy_modal.Secret = _DummySecret
    dummy_modal.is_local = lambda: False
    return dummy_modal


def test_all_train_files_compile_and_package_imports_cleanly():
    py_files = sorted(TRAIN_ROOT.glob("*.py"))
    expected = {
        "__init__.py",
        "assemble_v45_dataset.py",
        "build_concise_replay.py",
        "build_smpo_pairs.py",
        "colab_train_eval.py",
        "export_merged_model.py",
        "hf_jobs_train_eval.py",
        "run_halo_sft_repro.py",
        "run_pilot_2k_modal.py",
        "run_v5_colab_jobs.py",
        "smoke_32_multimodal.py",
        "wise_ft_merge.py",
    }
    assert {p.name for p in py_files} == expected
    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)

    assert hasattr(_train_pkg, "build_concise_replay_rows")
    assert hasattr(_train_pkg, "assemble_v45_dataset")
    assert hasattr(_train_pkg, "wise_ft_interpolate")


def test_concise_replay_pilot_400_and_full_1600_real_tokenizer(tmp_path: Path):
    tok_path = _find_cached_tokenizer()
    tk = Tokenizer.from_file(str(tok_path)) if tok_path is not None else None

    # 0. Production fail-closed guard: omitting --vqa-manifest-jsonl without unit-test flag MUST raise ValueError!
    with pytest.raises(ValueError, match="Production clean_vqa replay requires --vqa-manifest-jsonl"):
        build_concise_replay_rows(total_rows=PILOT_REPLAY_ROWS, seed=42)

    # 1. Pilot 400 rows (80 per slice) written to disk with portable relative image paths (explicit unit-test VQA opt-in)
    out_jsonl = tmp_path / "pilot_replay.jsonl"
    summary_400 = write_concise_replay_jsonl(
        out_jsonl,
        total_rows=PILOT_REPLAY_ROWS,
        seed=42,
        max_completion_tokens=DEFAULT_MAX_COMPLETION_TOKENS,
        tokenizer_json=tok_path,
        allow_synthetic_unit_test_vqa=True,
    )
    assert summary_400["total_rows"] == 400
    assert summary_400["observed_max_completion_tokens"] <= 32
    assert summary_400["inline_no_tool_rows"] == round(80 * NO_TOOL_REPLAY_SHARE)
    assert summary_400["inline_tool_call_rows"] == 80 - summary_400["inline_no_tool_rows"]
    for sl in REPLAY_SLICES:
        assert summary_400["per_slice"][sl]["count"] == 80
        assert summary_400["per_slice"][sl]["max_completion_tokens"] <= 32

    lines = [json.loads(ln) for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 400
    tool_actions_400: dict[str, int] = {"call": 0, "no_tool": 0}
    for row in lines:
        ans = row["answer_text"]
        if tk is not None:
            assert len(tk.encode(ans, add_special_tokens=False).ids) <= 32
        if row["replay_slice"] == "inline_tool_calls":
            assert "<|tool>declaration:" in row["prompt_text"]
            assert "tools" not in row
            action = row["tool_action"]
            assert action in tool_actions_400
            tool_actions_400[action] += 1
            if action == "call":
                assert "<|tool_call>call:" in ans and "<tool_call|>" in ans
            else:
                assert "<|tool_call>" not in ans and "<tool_call|>" not in ans
        if row["replay_slice"] == "clean_vqa":
            assert len(row["images"]) == 1
            img_path = out_jsonl.parent / row["images"][0]
            assert img_path.exists()
            with Image.open(img_path) as im:
                assert im.size == (672, 480)
            assert SPATIAL_FORBIDDEN_RE.search(row["prompt_text"]) is None
            assert SPATIAL_FORBIDDEN_RE.search(ans) is None
            validate_vqa_source(row["source"], row["license"])
    assert tool_actions_400["no_tool"] == 12
    assert tool_actions_400["call"] == 68

    # 2. Full 1,600 rows (320 per slice) also strictly obey <= 32 token cap, ~15% NO_TOOL share & uniqueness
    rows_1600, summary_1600 = build_concise_replay_rows(
        total_rows=FULL_REPLAY_ROWS,
        seed=123,
        max_completion_tokens=DEFAULT_MAX_COMPLETION_TOKENS,
        tokenizer_json=tok_path,
        allow_synthetic_unit_test_vqa=True,
    )
    assert len(rows_1600) == 1600
    assert summary_1600["observed_max_completion_tokens"] <= 32
    assert summary_1600["inline_no_tool_rows"] == round(320 * NO_TOOL_REPLAY_SHARE)
    assert summary_1600["inline_tool_call_rows"] == 320 - summary_1600["inline_no_tool_rows"]
    for sl in REPLAY_SLICES:
        assert summary_1600["per_slice"][sl]["count"] == 320
        assert summary_1600["per_slice"][sl]["max_completion_tokens"] <= 32
    for row in rows_1600:
        if row["replay_slice"] == "inline_tool_calls":
            if row["tool_action"] == "no_tool":
                assert "<|tool_call>" not in row["answer_text"]
            else:
                assert "<|tool_call>call:" in row["answer_text"] and "<tool_call|>" in row["answer_text"]


def test_concise_replay_zero_general_check_contamination():
    """Hard contamination guard: ZERO 4-gram, entity/fact, tool-name, or image overlap across ALL 5 general_check axes."""
    gc_mod = _load_module("general_check_contamination_guard", TRACE_ROOT / "eval" / "general_check.py")
    try:
        gc_items = gc_mod.build_general_check_items(allow_offline_unit_test_vqa=True)
    except TypeError:
        gc_items = gc_mod.build_general_check_items()
    assert len(gc_items) in (120, 150)

    # Verify replenished knowledge pool remains >= 320 unique facts after stripping all general_check.py facts.
    full_knowledge_pool_size = (
        len(_replay_mod._ELEMENTS) * 2 + len(_replay_mod._CAPITALS) + len(_replay_mod._EXTRA_FACTS)
    )
    assert full_knowledge_pool_size >= 320

    gc_forbidden_elements = {"gold", "carbon", "nitrogen", "potassium", "iron", "mercury"}
    assert {name.lower() for name, _, _ in _replay_mod._ELEMENTS}.isdisjoint(gc_forbidden_elements)
    gc_forbidden_countries = {"japan", "australia", "france", "brazil"}
    assert {country.lower() for country, _ in _replay_mod._CAPITALS}.isdisjoint(gc_forbidden_countries)

    # Automated 4-gram + entity/fact + tool-name + image overlap gate across 2 full 1,600-row seeds + full 365-fact pool!
    all_replay_rows: list[dict] = []
    for seed in (42, 123):
        rows_s, summ_s = build_concise_replay_rows(
            total_rows=FULL_REPLAY_ROWS,
            seed=seed,
            allow_synthetic_unit_test_vqa=True,
            general_check_items=gc_items,
        )
        assert summ_s["general_check_overlap_verified"] is True
        all_replay_rows.extend(rows_s)

    all_kn = [
        {"id": f"kn_pool_{i}", "replay_slice": "knowledge", "prompt_text": f["prompt"], "answer_text": f["answer"]}
        for i, f in enumerate(_replay_mod._generate_knowledge_slice(full_knowledge_pool_size, random.Random(0)))
    ]
    res = assert_zero_general_check_overlap([*all_replay_rows, *all_kn], gc_items)
    assert res["passed"] is True
    assert res["fourgram_overlaps"] == []
    assert res["entity_fact_overlaps"] == []
    assert res["tool_name_overlaps"] == []
    assert res["image_overlaps"] == []

    # Fail-closed negative checks on assert_zero_general_check_overlap:
    # 1. Shared 4-gram leaks MUST fail
    with pytest.raises(AssertionError, match="4gram=1"):
        assert_zero_general_check_overlap(
            [
                {
                    "id": "leak_4g",
                    "replay_slice": "knowledge",
                    "prompt_text": "What is the chemical symbol for silver?",
                    "answer_text": "Ag",
                }
            ],
            gc_items,
        )
    # 2. Knowledge entity/fact leak (even with zero shared 4-grams!) MUST fail
    with pytest.raises(AssertionError, match="entity_fact=1"):
        assert_zero_general_check_overlap(
            [
                {
                    "id": "leak_ent",
                    "replay_slice": "knowledge",
                    "prompt_text": "Gold symbol?",
                    "answer_text": "Au",
                }
            ],
            gc_items,
        )
    # 3. Image ID collision against vqa_ocr axis MUST fail
    with pytest.raises(AssertionError, match="image=1"):
        assert_zero_general_check_overlap(
            [
                {
                    "id": "leak_img",
                    "replay_slice": "clean_vqa",
                    "image_id": "vqa_ocr_shared_99",
                    "prompt_text": "Read sign label.",
                    "answer_text": "EXIT",
                }
            ],
            [{"id": "vqa_01", "axis": "vqa_ocr", "image_id": "vqa_ocr_shared_99", "prompt": "Unique sign text?"}],
        )


def test_concise_replay_blocks_forbidden_sources_and_strips_spatial_keywords(tmp_path: Path):
    for bad_src in (
        "MS-COCO",
        "coco2017",
        "mscoco2014",
        "coco_2017",
        "Flickr30k",
        "ADE20K",
        "Omni3D",
        "3DSRBench",
        "VisualGenome",
        "visual_genome_v1",
        "HSSD",
        "CO3D",
        "MegaDepth",
        "ARKitScenes",
        "DL3DV-10K",
        "nuScenes",
        "SPair-71k",
    ):
        with pytest.raises(ValueError, match="Forbidden VQA replay source"):
            validate_vqa_source(bad_src, "CC0-1.0")
    # Non-forbidden substrings like "coconut" must not false-positive
    validate_vqa_source("wikimedia_coconut_botany", "CC0-1.0")

    with pytest.raises(ValueError, match="Unsupported replay license"):
        validate_vqa_source("wikimedia_commons", "GPL-3.0")

    spatial_probe = (
        "Is the cup left right front behind closer farther nearest higher lower above below "
        "occluded occlusion viewpoint camera?"
    )
    hits = contains_spatial_terms(spatial_probe)
    assert len(hits) == 15
    stripped = strip_spatial_terms(spatial_probe)
    assert contains_spatial_terms(stripped) == []

    # External VQA manifest: reject MS-COCO, filter out spatial-keyword rows & >32-tok rows, transpose EXIF!
    raw_img = Image.new("RGB", (120, 60), (20, 40, 200))
    exif = raw_img.getexif()
    exif[0x0112] = 6  # Rotate 90 CW -> upright size must be (60, 120)
    rot_jpg = tmp_path / "rot_vqa.jpg"
    raw_img.save(rot_jpg, format="JPEG", exif=exif.tobytes(), quality=95)

    good_manifest = tmp_path / "clean_vqa_manifest.jsonl"
    manifest_rows = [
        {
            "source": "wikimedia_cc0_clean",
            "license": "CC0-1.0",
            "images": [rot_jpg.name],
            "prompt": "What color is the left side of this card?",  # spatial -> MUST be skipped
            "answer": "blue",
        },
        {
            "source": "wikimedia_cc0_clean",
            "license": "CC0-1.0",
            "images": [rot_jpg.name],
            "prompt": "Describe this card in excessive detail.",
            "answer": " ".join(["verbose"] * 40),  # > 32 tokens -> MUST be skipped
        },
        {
            "source": "wikimedia_cc0_clean",
            "license": "CC0-1.0",
            "images": [rot_jpg.name],
            "prompt": "What primary color fills this swatch? Concise answer:",
            "answer": "blue",
        },
    ]
    good_manifest.write_text("\n".join(json.dumps(r) for r in manifest_rows) + "\n", encoding="utf-8")

    # Under strict production mode (allow_synthetic_unit_test_vqa=False), needing 2 VQA rows with only 1 valid MUST fail!
    with pytest.raises(ValueError, match="refusing synthetic 2D PIL fallback"):
        build_concise_replay_rows(total_rows=10, seed=7, vqa_manifest_jsonl=good_manifest)

    # Under unit-test backfill mode, EXIF-transposed row loads first and procedural fills remainder.
    rows, _ = build_concise_replay_rows(
        total_rows=10,
        seed=7,
        vqa_manifest_jsonl=good_manifest,
        allow_synthetic_unit_test_vqa=True,
        keep_pil_images=True,
    )
    vqa_rows = [r for r in rows if r["replay_slice"] == "clean_vqa"]
    assert len(vqa_rows) == 2
    assert vqa_rows[0]["source"] == "wikimedia_cc0_clean"
    assert vqa_rows[0]["_pil_images"][0].size == (60, 120)  # EXIF transposed upright!
    assert vqa_rows[1]["source"] == "procedural_cc0_nonspatial_vqa"

    # Cloud real VQA fetcher helper (tested offline via dataset_iterable): excludes general_check image_ids + spatial words!
    real_vqa_dir = tmp_path / "fetched_real_vqa"
    excl_jsonl = tmp_path / "gc_vqa_ocr.jsonl"
    excl_jsonl.write_text(json.dumps({"id": "v0", "image_id": "tvqa_blocked_0"}) + "\n", encoding="utf-8")
    mock_stream = [
        {
            "image_id": "tvqa_blocked_0",  # Excluded via general_check vqa_ocr -> MUST skip!
            "image": _render_distinct_scene_image(701),
            "question": "Brand on bottle?",
            "answers": ["Acme", "Acme"],
            "source": "textvqa_cc_by_4_0",
            "license": "CC-BY-4.0",
        },
        {
            "image_id": "tvqa_spatial_1",  # Spatial word "left" -> MUST skip!
            "image": _render_distinct_scene_image(702),
            "question": "Text on left door?",
            "answers": ["EXIT"],
            "source": "textvqa_cc_by_4_0",
            "license": "CC-BY-4.0",
        },
        {
            "image_id": "tvqa_clean_2",
            "image": _render_distinct_scene_image(703),
            "question": "Store sign lettering?",
            "answers": ["BAKERY", "BAKERY", "bakery"],
            "source": "textvqa_cc_by_4_0",
            "license": "CC-BY-4.0",
        },
        {
            "image_id": "docvqa_clean_3",
            "image": _render_distinct_scene_image(704),
            "question": "Invoice year printed?",
            "answers": ["2024"],
            "source": "docvqa_mit",
            "license": "MIT",
        },
    ]
    fetched = build_real_clean_vqa_manifest(
        real_vqa_dir,
        target_rows=2,
        exclude_jsonl_paths=[excl_jsonl],
        dataset_iterable=mock_stream,
    )
    assert fetched["count"] == 2
    assert fetched["filtered_counts"]["excluded_or_dup_image"] == 1
    assert fetched["filtered_counts"]["spatial_keyword"] == 1
    # Production strict mode (allow_synthetic_unit_test_vqa=False) succeeds with real manifest!
    prod_rows, prod_summ = build_concise_replay_rows(
        total_rows=10,
        seed=7,
        vqa_manifest_jsonl=Path(fetched["manifest_jsonl"]),
        allow_synthetic_unit_test_vqa=False,
    )
    assert len(prod_rows) == 10
    assert set(prod_summ["vqa_sources"]) == {"textvqa_cc_by_4_0", "docvqa_mit"}

    bad_manifest = tmp_path / "coco_manifest.jsonl"
    bad_manifest.write_text(
        json.dumps(
            {
                "source": "MS-COCO-2017",
                "license": "CC-BY-4.0",
                "images": [rot_jpg.name],
                "prompt": "How many apples are shown?",
                "answer": "2",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Forbidden VQA replay source"):
        build_concise_replay_rows(total_rows=5, seed=7, vqa_manifest_jsonl=bad_manifest)


def test_assemble_v45_dataset_disjointness_dedup_length_token_share_and_eval_compat(tmp_path: Path):
    tok_path = _find_cached_tokenizer()
    spatial_dir = tmp_path / "factory_out"
    img_dir = spatial_dir / "families"
    img_dir.mkdir(parents=True)

    # Create external eval fixture with 2 distinct images to test SHA-256, dHash, and family_id dedup!
    eval_dir = tmp_path / "ext_eval"
    eval_dir.mkdir()
    eval_img_exact = _render_distinct_scene_image(99001)
    eval_img_near = _render_distinct_scene_image(99002)
    eval_exact_path = eval_dir / "eval_exact.png"
    eval_near_path = eval_dir / "eval_near.png"
    eval_img_exact.save(eval_exact_path, format="PNG")
    eval_img_near.save(eval_near_path, format="PNG")
    eval_jsonl = eval_dir / "real15_mock.jsonl"
    eval_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "ext_0",
                        "family_id": "ext_blocked_fam",
                        "scene_id": "ext_blocked_scene",
                        "images": ["eval_exact.png"],
                        "question": "Check the mug.",
                    }
                ),
                json.dumps(
                    {
                        "id": "ext_1",
                        "family_id": "ext_other_fam",
                        "scene_id": "ext_other_scene",
                        "images": ["eval_near.png"],
                        "question": "Check the pen.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Build certified spatial records matching FactorySampleRecord.to_dict() across T1/T2/T3
    records: list[dict] = []
    seed_ctr = 1000
    for tf, n_fams in (("T1", 40), ("T2", 30), ("T3", 35)):
        for k in range(n_fams):
            fam_id = f"{tf.lower()}_fam_{k:04d}"
            scene_id = f"{tf.lower()}_scene_{k:04d}"
            fam_dir = img_dir / fam_id
            fam_dir.mkdir(parents=True, exist_ok=True)
            n_views = 2 if tf == "T2" else 1
            rel_imgs = []
            for v in range(n_views):
                im = _render_distinct_scene_image(seed_ctr)
                seed_ctr += 1
                dst = fam_dir / f"{scene_id}_v{v}.png"
                im.save(dst, format="PNG")
                rel_imgs.append(f"families/{fam_id}/{dst.name}")

            is_inspect = (k % 3) != 0  # ~67% inspect, ~33% mcq_bare
            if is_inspect:
                if tf == "T1" and k % 2 == 0:
                    ev, seen, ans_val, nxt, valid_nxt, unans = (
                        "hidden",
                        "none",
                        "unknown",
                        "left",
                        ["left", "above"],
                        True,
                    )
                elif tf == "T2":
                    ev, seen, ans_val, nxt, valid_nxt, unans = "visible", "photo2", "yes", "none", ["none"], False
                else:
                    ev, seen, ans_val, nxt, valid_nxt, unans = "visible", "photo1", "left", "none", ["none"], False
                answer_str = f"Evidence: {ev}\nSeen: {seen}\nAnswer: {ans_val}\nNext: {nxt}"
                q_str = (
                    f"[TRACE Inspect] Check the mug in scene {scene_id}.\n"
                    "Evidence: visible|hidden|absent\nSeen: photo1|photo2|none\n"
                    "Answer: yes|no|unknown|left|right\nNext: left|right|above|behind|none"
                )
                rec = {
                    "id": f"{fam_id}_r0",
                    "family_id": fam_id,
                    "scene_id": scene_id,
                    "group_id": fam_id,
                    "task_family": tf,
                    "sub_bucket": "hidden" if unans else "visible",
                    "mode": "inspect",
                    "reference_frame": "subject" if tf == "T3" else "camera",
                    "images": rel_imgs,
                    "question": q_str,
                    "answer": answer_str,
                    "evidence": ev,
                    "seen": seen,
                    "inspect_answer": ans_val,
                    "next_action": nxt,
                    "valid_next": valid_nxt,
                    "gold_option": None,
                    "abstention_option": None,
                    "is_unanswerable": unans,
                    "probe_type": "inspect",
                }
            else:
                gold_opt = ("A", "B", "C", "D")[k % 4]
                abst_opt = ("D", "C", "B", "A")[k % 4]
                q_str = (
                    f"In scene {scene_id}, which side is the mug on? Reply with only the option letter in parentheses.\n"
                    "(A) Left  (B) Right  (C) Cannot be determined  (D) Neither"
                )
                rec = {
                    "id": f"{fam_id}_r0",
                    "family_id": fam_id,
                    "scene_id": scene_id,
                    "group_id": fam_id,
                    "task_family": tf,
                    "sub_bucket": "clear_visible",
                    "mode": "mcq_bare",
                    "reference_frame": "subject" if tf == "T3" else "camera",
                    "images": rel_imgs,
                    "question": q_str,
                    "answer": f"({gold_opt})",
                    "evidence": "visible",
                    "seen": "photo1",
                    "inspect_answer": "left",
                    "next_action": "none",
                    "valid_next": ["none"],
                    "gold_option": gold_opt,
                    "abstention_option": abst_opt,
                    "is_unanswerable": False,
                    "probe_type": "mcq_bare",
                }
            records.append(rec)

    # Inject 4 deliberate contamination / budget trap rows that MUST be filtered out!
    trap_dir = img_dir / "traps"
    trap_dir.mkdir(parents=True, exist_ok=True)
    # Trap A: exact SHA-256 copy of eval_exact.png
    eval_img_exact.save(trap_dir / "trap_exact.png", format="PNG")
    # Trap B: perceptually near-identical JPEG re-encode + tiny contrast tweak (different SHA-256, dHash dist <= 4!)
    near_copy = ImageEnhance.Brightness(eval_img_near).enhance(1.02)
    near_copy.save(trap_dir / "trap_near.jpg", format="JPEG", quality=88)
    assert compute_image_sha256(near_copy) != compute_image_sha256(eval_img_near)
    assert dhash_hamming(compute_dhash64(near_copy), compute_dhash64(eval_img_near)) <= 4
    # Trap C: valid image, but family_id collides with external eval
    _render_distinct_scene_image(88801).save(trap_dir / "trap_fam.png", format="PNG")
    # Trap D: over-length (> 3072 tokens with 2 images = 1120 vision tokens + > 2000 text tokens!)
    _render_distinct_scene_image(88802).save(trap_dir / "trap_long.png", format="PNG")

    records.extend(
        [
            {
                **records[0],
                "id": "trap_sha",
                "family_id": "trap_sha_fam",
                "scene_id": "trap_sha_scene",
                "images": ["families/traps/trap_exact.png"],
            },
            {
                **records[0],
                "id": "trap_phash",
                "family_id": "trap_phash_fam",
                "scene_id": "trap_phash_scene",
                "images": ["families/traps/trap_near.jpg"],
            },
            {
                **records[0],
                "id": "trap_fam_leak",
                "family_id": "ext_blocked_fam",
                "scene_id": "trap_fam_scene",
                "images": ["families/traps/trap_fam.png"],
            },
            {
                **records[0],
                "id": "trap_overlen",
                "family_id": "trap_long_fam",
                "scene_id": "trap_long_scene",
                "images": ["families/traps/trap_long.png", "families/traps/trap_long.png"],
                "question": " ".join(["tokenword"] * 2200),
            },
        ]
    )

    records_jsonl = spatial_dir / "records.jsonl"
    records_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    # Assemble Pilot-scaled subset (50 train = 40 spatial + 10 replay, 20 SynthDev) passing the directory itself!
    out_dir = tmp_path / "assembled_default"
    manifest = assemble_v45_dataset(
        spatial_jsonl_paths=[spatial_dir],
        output_dir=out_dir,
        allow_synthetic_unit_test_vqa=True,
        eval_dedup_jsonls=[eval_jsonl],
        tokenizer_json=tok_path,
        train_size=50,
        dev_size=20,
        replay_ratio=0.20,
        t1_ratio=0.40,
        t2_ratio=0.25,
        t3_ratio=0.35,
        max_length=3072,
        seed=42,
    )

    assert manifest["split_counts"]["train_total"] == 50
    assert manifest["split_counts"]["train_spatial"] == 40
    assert manifest["split_counts"]["train_replay"] == 10
    assert manifest["split_counts"]["train_by_task_family"] == {"T1": 16, "T2": 10, "T3": 14}
    assert manifest["split_counts"]["synth_dev_300_total"] == 20
    assert manifest["split_counts"]["synth_dev_300_by_task_family"] == {"T1": 8, "T2": 5, "T3": 7}
    assert manifest["disjointness_verified"]["family_id_overlap"] == 0
    assert manifest["disjointness_verified"]["scene_id_overlap"] == 0
    assert manifest["disjointness_verified"]["image_sha256_overlap"] == 0
    assert manifest["filtering_and_dedup"]["filtered_over_length_spatial"] == 1
    assert manifest["filtering_and_dedup"]["dedup_eval_spatial"]["sha256"] == 1
    assert manifest["filtering_and_dedup"]["dedup_eval_spatial"]["phash"] == 1
    assert manifest["filtering_and_dedup"]["dedup_eval_spatial"]["id_overlap"] == 1
    assert manifest["observed_max_expanded_tokens"]["train"] <= 3072
    assert manifest["observed_max_expanded_tokens"]["synth_dev_300"] <= 3072
    assert manifest["supervised_token_shares"]["spatial_token_share"] >= 0.50
    assert manifest["supervised_token_shares"]["replay_token_share"] <= 0.35
    assert (out_dir / "provenance_manifest.json").exists()

    # Reload HF DatasetDict and verify Halo VLM placeholder parity and mixed [0, 1, 2] images
    ds = load_from_disk(manifest["hf_dataset_dir"])
    assert len(ds["train"]) == 50 and len(ds["test"]) == 20
    assert set(ds["train"]["family_id"]).isdisjoint(set(ds["test"]["family_id"]))
    assert set(ds["train"]["scene_id"]).isdisjoint(set(ds["test"]["scene_id"]))
    assert {len(r["images"]) for r in ds["train"]} == {0, 1, 2}
    for split_name in ("train", "test"):
        for row in ds[split_name]:
            n_imgs = len(row["images"])
            n_ph = sum(1 for m in row["messages"] for p in m["content"] if p.get("type") == "image")
            assert n_imgs == n_ph

    # Cross-module compatibility: eval_v45_lean.load_eval_jsonl MUST parse our synth_dev_300.jsonl cleanly,
    # P1 system prompts MUST match eval_v45_lean.py verbatim, spatial train MUST be 50/50 P0/P1, and SynthDev300
    # MUST remain 100% system-free/raw!
    eval_mod = _load_module("eval_v45_lean_compat_test", TRACE_ROOT / "eval" / "eval_v45_lean.py")
    assert DEFAULT_P1_SYSTEM_PROMPT_RATIO == 0.50
    assert P1_SYSTEM_PROMPT_INSPECT == eval_mod.P1_SYSTEM_PROMPT_INSPECT
    assert P1_SYSTEM_PROMPT_MCQ == eval_mod.P1_SYSTEM_PROMPT_MCQ
    assert manifest["split_counts"]["train_spatial_prompt_profiles"] == {
        "P0": 20,
        "P1": 20,
        "P1_share": 0.5,
        "pair_group_id_profile_splits": 0,
    }

    p1_train_count = 0
    p0_spatial_train_count = 0
    for row in ds["train"]:
        msgs = row["messages"]
        if row["task_family"] == "replay":
            assert row["prompt_profile"] == "replay"
            assert [m["role"] for m in msgs] == ["user", "assistant"]
        elif row["prompt_profile"] == "P1":
            p1_train_count += 1
            assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
            expected_sys = P1_SYSTEM_PROMPT_INSPECT if row["mode"] == "inspect" else P1_SYSTEM_PROMPT_MCQ
            assert msgs[0]["content"] == [{"type": "text", "text": expected_sys}]
        else:
            p0_spatial_train_count += 1
            assert row["prompt_profile"] == "P0"
            assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert p1_train_count == 20 and p0_spatial_train_count == 20

    # SynthDev300 HF test split and JSONL MUST remain completely clean/raw (zero baked system prompt)!
    for row in ds["test"]:
        assert row["prompt_profile"] == "P0"
        assert [m["role"] for m in row["messages"]] == ["user", "assistant"]
    raw_dev_jsonl_text = Path(manifest["synth_dev_300_jsonl"]).read_text(encoding="utf-8")
    assert P1_SYSTEM_PROMPT_INSPECT not in raw_dev_jsonl_text
    assert P1_SYSTEM_PROMPT_MCQ not in raw_dev_jsonl_text

    loaded_dev = eval_mod.load_eval_jsonl(Path(manifest["synth_dev_300_jsonl"]))
    assert len(loaded_dev) == 20
    assert {r["mode"] for r in loaded_dev} == {"inspect", "mcq"}

    # Probe-20 adjustable mix ratios (e.g. T1 50% / T2 30% / T3 20%)
    out_adj = tmp_path / "assembled_probe20_adj"
    manifest_adj = assemble_v45_dataset(
        spatial_jsonl_paths=[records_jsonl],
        output_dir=out_adj,
        allow_synthetic_unit_test_vqa=True,
        tokenizer_json=tok_path,
        train_size=50,
        dev_size=20,
        replay_ratio=0.20,
        t1_ratio=0.50,
        t2_ratio=0.30,
        t3_ratio=0.20,
        seed=42,
    )
    assert manifest_adj["split_counts"]["train_by_task_family"] == {"T1": 20, "T2": 12, "T3": 8}
    assert manifest_adj["split_counts"]["synth_dev_300_by_task_family"] == {"T1": 10, "T2": 6, "T3": 4}


def test_gradient_drowning_guard_rejects_verbose_replay():
    # Simulate GPT-6 Pro's trap: 80% short spatial (~12 tok) + 20% verbose replay (~200 tok) => replay = 80.6%
    bad_train = [{"task_family": "T1", "replay_slice": "none", "completion_tokens": 12} for _ in range(80)] + [
        {"task_family": "replay", "replay_slice": "knowledge", "completion_tokens": 200} for _ in range(20)
    ]
    with pytest.raises(AssertionError, match="below required floor"):
        compute_token_share_report(bad_train, min_spatial_token_share=0.50, max_replay_token_share=0.35)


def test_v45_lean_pilot2k_sft_yaml_matches_halo_130_strictly():
    halo_fields: set[str] = set()
    for rel in (
        "halo/configs/sft.py",
        "halo/configs/script_arguments.py",
        "halo/configs/parallelism_arguments.py",
    ):
        halo_fields |= _ast_dataclass_fields(REPO_ROOT / rel)

    hf_ta_fields = {f.name for f in dataclasses.fields(TrainingArguments)}
    trl_sft_and_model_fields = {
        "model_name_or_path",
        "attn_implementation",
        "packing",
        "max_length",
        "use_peft",
        "lora_r",
        "lora_alpha",
        "lora_dropout",
        "lora_target_modules",
    }
    allowed_all = halo_fields | hf_ta_fields | trl_sft_and_model_fields
    forbidden_keys = {
        "warmup_ratio",  # Removed in transformers 5.24+ / Halo 1.3.0; must use warmup_steps: 0.05!
        "max_soft_tokens",
        "min_pixels",
        "max_pixels",
        "tools_field",
        "test_size",
        "freeze_vision_tower",
        "resume_from_checkpoint",
    }

    cfg_path = TRACE_ROOT / "configs" / "v45_lean_pilot2k_sft.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert not (set(cfg) - allowed_all), f"Undeclared Halo 1.3.0 YAML keys: {sorted(set(cfg) - allowed_all)}"
    assert not (set(cfg) & forbidden_keys), f"Forbidden YAML keys present: {sorted(set(cfg) & forbidden_keys)}"

    assert cfg["model_name_or_path"] == "/tmp/gemma-4-26B-A4B-it-560"
    assert cfg["attn_implementation"] == "sdpa"
    assert cfg["moe_balancing"] == "none"
    assert cfg["expert_parallel_size"] == 1
    assert cfg["fp32_experts"] is False
    assert cfg["packing"] is False
    assert cfg["max_length"] == 3072
    assert cfg["images_field"] == "images"
    assert cfg["conversation_field"] == "messages"
    assert cfg["train_on_completions_only"] is True
    assert cfg["assistant_message_template"] == "<|turn>model\n"
    assert cfg["pad_token"] == "<pad>"
    assert cfg["use_peft"] is True
    assert cfg["lora_r"] == 16
    assert cfg["lora_alpha"] == 32
    assert cfg["lora_dropout"] == 0.05
    assert cfg["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert cfg["per_device_train_batch_size"] == 2
    assert cfg["gradient_accumulation_steps"] == 8
    assert cfg["num_train_epochs"] == 2.0
    assert cfg["per_device_train_batch_size"] * cfg["gradient_accumulation_steps"] == 16
    assert (2000 * int(cfg["num_train_epochs"])) // 16 == 250
    assert cfg["learning_rate"] == 2.0e-5
    assert cfg["lr_scheduler_type"] == "cosine"
    assert cfg["warmup_steps"] == 0.05
    assert cfg["bf16"] is True
    assert cfg["gradient_checkpointing"] is True
    assert cfg["log_decoded_samples"] is True
    assert cfg["remove_unused_columns"] is False
    assert cfg["report_to"] == "none"


def test_wise_ft_linear_delta_scaling_and_frozen_vision_sha256_preservation(tmp_path: Path):
    torch.manual_seed(42)
    base_dir = tmp_path / "base_ckpt"
    merged_dir = tmp_path / "merged_ckpt"
    base_dir.mkdir()
    merged_dir.mkdir()

    # Construct multi-shard base & merged checkpoints where merged = base + (alpha / r) * B @ A
    v_patch = torch.randn((16, 16), dtype=torch.bfloat16)
    v_embed = torch.randn((8, 8), dtype=torch.bfloat16)
    v_proj = torch.randn((12, 12), dtype=torch.bfloat16)
    moe_expert = torch.randn((16, 16), dtype=torch.bfloat16)

    w0_q = torch.randn((32, 32), dtype=torch.float32)
    w0_o = torch.randn((32, 32), dtype=torch.bfloat16)
    lora_a_q = torch.randn((16, 32), dtype=torch.float32) * 0.2
    lora_b_q = torch.randn((32, 16), dtype=torch.float32) * 0.2
    lora_a_o = torch.randn((16, 32), dtype=torch.float32) * 0.2
    lora_b_o = torch.randn((32, 16), dtype=torch.float32) * 0.2
    scale = 32.0 / 16.0  # alpha / r = 2.0

    delta_q = scale * (lora_b_q @ lora_a_q)
    delta_o = scale * (lora_b_o @ lora_a_o)
    w1_q = w0_q + delta_q
    w1_o = (w0_o.float() + delta_o).to(torch.bfloat16)

    # Deliberately give base_dir 1 shard and merged_dir 2 shards to prove shard-layout independence!
    save_file(
        {
            "model.vision_tower.patch_embed.weight": v_patch,
            "model.embed_vision.scale": v_embed,
            "model.multi_modal_projector.linear.weight": v_proj,
            "model.language_model.layers.0.mlp.experts.gate_proj.weight": moe_expert,
            "model.language_model.layers.0.self_attn.q_proj.weight": w0_q,
            "model.language_model.layers.0.self_attn.o_proj.weight": w0_o,
        },
        str(base_dir / "model.safetensors"),
    )
    proc_cfg = {
        "image_seq_length": 560,
        "image_processor": {"max_soft_tokens": 560, "image_seq_length": 560},
    }
    (base_dir / "processor_config.json").write_text(json.dumps(proc_cfg), encoding="utf-8")
    (base_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")

    save_file(
        {
            "model.vision_tower.patch_embed.weight": v_patch.clone(),
            "model.embed_vision.scale": v_embed.clone(),
            "model.language_model.layers.0.self_attn.q_proj.weight": w1_q.clone(),
        },
        str(merged_dir / "model-00001-of-00002.safetensors"),
    )
    save_file(
        {
            "model.multi_modal_projector.linear.weight": v_proj.clone(),
            "model.language_model.layers.0.mlp.experts.gate_proj.weight": moe_expert.clone(),
            "model.language_model.layers.0.self_attn.o_proj.weight": w1_o.clone(),
        },
        str(merged_dir / "model-00002-of-00002.safetensors"),
    )
    (merged_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 0},
                "weight_map": {
                    "model.vision_tower.patch_embed.weight": "model-00001-of-00002.safetensors",
                    "model.embed_vision.scale": "model-00001-of-00002.safetensors",
                    "model.language_model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                    "model.multi_modal_projector.linear.weight": "model-00002-of-00002.safetensors",
                    "model.language_model.layers.0.mlp.experts.gate_proj.weight": "model-00002-of-00002.safetensors",
                    "model.language_model.layers.0.self_attn.o_proj.weight": "model-00002-of-00002.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    (merged_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")

    sweep_root = tmp_path / "wise_ft_sweep"
    sweep = build_wise_ft_sweep(base_dir, merged_dir, sweep_root, lambdas=(0.6, 0.8, 1.0))

    verify_mod = _load_module("verify_pilot_artifacts_wise_test", TRACE_ROOT / "scripts" / "verify_pilot_artifacts.py")
    base_vh_ref = verify_mod.hash_frozen_vision_shards(base_dir)["manifest_sha256"]
    assert hash_frozen_vision_tensors(base_dir)["manifest_sha256"] == base_vh_ref

    for lam in (0.6, 0.8, 1.0):
        ck = sweep["checkpoints"][str(lam)]
        out_dir = Path(ck["output_dir"])
        assert ck["vision_frozen_verified"] is True
        assert ck["base_vision_manifest_sha256"] == base_vh_ref
        assert ck["output_vision_manifest_sha256"] == base_vh_ref
        assert verify_mod.hash_frozen_vision_shards(out_dir)["manifest_sha256"] == base_vh_ref
        assert ck["max_soft_tokens"] == 560
        assert ck["changed_tensor_count"] == 2
        assert ck["frozen_vision_tensor_count"] == 3

        # Prove EXACT linear delta scaling (lambda * delta, NEVER lambda^2 * delta!)
        with safe_open(str(out_dir / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as f1:
            q_lam = f1.get_tensor("model.language_model.layers.0.self_attn.q_proj.weight")
            v_patch_out = f1.get_tensor("model.vision_tower.patch_embed.weight")
        with safe_open(str(out_dir / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as f2:
            o_lam = f2.get_tensor("model.language_model.layers.0.self_attn.o_proj.weight")
            exp_out = f2.get_tensor("model.language_model.layers.0.mlp.experts.gate_proj.weight")

        assert torch.equal(v_patch_out, v_patch)
        assert torch.equal(exp_out, moe_expert)

        expected_q_linear = w0_q + lam * (w1_q - w0_q)
        wrong_q_squared = w0_q + (lam**2) * (w1_q - w0_q)
        assert torch.allclose(q_lam, expected_q_linear, atol=1.0e-6, rtol=1.0e-5)
        if lam < 1.0:
            assert not torch.allclose(q_lam, wrong_q_squared, atol=1.0e-2)
            assert abs(ck["observed_delta_norm_ratio"] - lam) < 0.01
            assert abs(ck["observed_delta_norm_ratio"] - (lam**2)) > 0.10
        else:
            assert torch.equal(q_lam, w1_q)
            assert torch.equal(o_lam, w1_o)

    # Fail-closed test: drifted vision tensor MUST raise AssertionError!
    bad_merged = tmp_path / "bad_merged"
    bad_merged.mkdir()
    save_file(
        {
            "model.vision_tower.patch_embed.weight": v_patch + 1.0,
            "model.embed_vision.scale": v_embed.clone(),
            "model.multi_modal_projector.linear.weight": v_proj.clone(),
            "model.language_model.layers.0.mlp.experts.gate_proj.weight": moe_expert.clone(),
            "model.language_model.layers.0.self_attn.q_proj.weight": w1_q.clone(),
            "model.language_model.layers.0.self_attn.o_proj.weight": w1_o.clone(),
        },
        str(bad_merged / "model.safetensors"),
    )
    with pytest.raises(AssertionError, match="Frozen vision/projector tensor drifted"):
        wise_ft_interpolate(base_dir, bad_merged, tmp_path / "bad_out", 0.6)


def test_run_pilot_2k_modal_remote_import_and_cli_contracts(monkeypatch, tmp_path: Path):
    dummy_modal = _make_mock_modal_module()
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)

    # 1. Remote worker import at /root/run_pilot_2k_modal.py MUST NOT raise IndexError or call add_local_dir!
    modal_script = TRAIN_ROOT / "run_pilot_2k_modal.py"
    src = modal_script.read_text(encoding="utf-8")
    ns: dict[str, object] = {"__name__": "run_pilot_2k_modal_remote", "__file__": "/root/run_pilot_2k_modal.py"}
    exec(compile(src, "/root/run_pilot_2k_modal.py", "exec"), ns)
    assert ns["TRACE_DIR"] == Path("/workspace/gemma_trace")
    assert ns["PINNED_REVISION"] == "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"

    # 2. Resolved SFT config writes list-typed dataset cleanly (never --dataset= CLI override!)
    resolved_yaml = ns["write_resolved_sft_config"](
        TRACE_ROOT / "configs" / "v45_lean_pilot2k_sft.yaml",
        tmp_path / "resolved.yaml",
        hf_dataset_dir=Path("/mnt/halo/data/run1/hf_dataset"),
        output_dir=Path("/mnt/halo/ckpts/run1"),
    )
    parsed_res = yaml.safe_load(resolved_yaml.read_text(encoding="utf-8"))
    assert parsed_res["dataset"] == ["/mnt/halo/data/run1/hf_dataset"]
    assert parsed_res["output_dir"] == "/mnt/halo/ckpts/run1"
    sft_cmd = ns["build_sft_launch_cmd"](resolved_yaml)
    assert not any(tok.startswith("--dataset=") for tok in sft_cmd)

    # 3. Verify exact cross-module CLI flags against canonical eval_trace.py, general_check.py, and verify_splits.py!
    assert ns["DEFAULT_WISE_FT_LAMBDAS"] == (0.7, 0.85, 1.0)
    assert ns["parse_lambdas"]("0.7,0.85,1.0") == (0.7, 0.85, 1.0)
    assert ns["parse_lambdas"]("0.7 0.85 1.0") == (0.7, 0.85, 1.0)

    eval_src = (TRACE_ROOT / "eval" / "eval_trace.py").read_text(encoding="utf-8")
    gen_src = (TRACE_ROOT / "eval" / "general_check.py").read_text(encoding="utf-8")
    verify_src = (TRACE_ROOT / "scripts" / "verify_splits.py").read_text(encoding="utf-8")

    asm_cmd = ns["build_assemble_dataset_cmd"](
        spatial_jsonl=Path("/tmp/sp.jsonl"),
        replay_jsonl=Path("/tmp/rp.jsonl"),
        output_dir=Path("/tmp/out"),
        tokenizer_json=Path("/tmp/tok.json"),
        output_json=Path("/tmp/m.json"),
        arm="H",
        real_anchor_jsonl=Path("/tmp/hb_lm.jsonl"),
        synth_val_jsonl=Path("/tmp/val.jsonl"),
    )
    for flag in ("--p1-system-prompt-ratio", "--arm", "--real-anchor-jsonl", "--synth-val-jsonl"):
        assert flag in asm_cmd

    vs_cmd = ns["build_verify_splits_cmd"](
        train_path=Path("/tmp/tr.jsonl"),
        synth_val_path=Path("/tmp/sv.jsonl"),
        real_val_path=Path("/tmp/rv.jsonl"),
        general_check_path=Path("/tmp/gc.jsonl"),
        output_json=Path("/tmp/vs.json"),
    )
    for flag in ("--train", "--synth-val", "--real-val", "--general-check", "--output-json"):
        assert flag in vs_cmd
        assert f'"{flag}"' in verify_src

    single_wise_cmd = ns["build_wise_ft_single_cmd"](
        Path("/tmp/base"),
        Path("/tmp/merged"),
        Path("/tmp/out_0p85"),
        0.85,
        Path("/tmp/w.json"),
    )
    assert "--output-dir" in single_wise_cmd and "--lambda" in single_wise_cmd
    assert "--output-root" not in single_wise_cmd and "--lambdas" not in single_wise_cmd

    eval_cmd = ns["build_eval_v45_cmd"](
        Path("/tmp/m"), Path("/tmp/dev.jsonl"), Path("/tmp/out.json"), prompt_profile="P1", closed_loop=True
    )
    assert eval_cmd[1] == "gemma_trace/eval/eval_trace.py"
    for flag in (
        "--model",
        "--processor",
        "--expected-soft-tokens",
        "--prompt-profile",
        "--eval-jsonl",
        "--closed-loop",
        "--output-json",
    ):
        assert flag in eval_cmd
        assert f'"{flag}"' in eval_src

    eval_think_cmd = ns["build_eval_v45_cmd"](
        Path("/tmp/m"), Path("/tmp/dev.jsonl"), Path("/tmp/out_think.json"), prompt_profile="P1_think"
    )
    assert "--override-soft-tokens" in eval_think_cmd
    assert eval_think_cmd[eval_think_cmd.index("--expected-soft-tokens") + 1] == "1120"

    gate_cmd = ns["build_pilot_gate_cmd"](
        base_synth_json=Path("/tmp/bs_p1.json"),
        ft_synth_json=Path("/tmp/fs.json"),
        general_base_json=Path("/tmp/gb.json"),
        general_ft_json=Path("/tmp/gf.json"),
        output_json=Path("/tmp/gate.json"),
        base_real15_json=Path("/tmp/br_p1.json"),
        ft_real15_json=Path("/tmp/fr.json"),
        base_frontier_synth_jsons=(Path("/tmp/bs_p0.json"), Path("/tmp/bs_p1.json")),
        base_frontier_real15_jsons=(Path("/tmp/br_p0.json"), Path("/tmp/br_p1.json")),
    )
    assert gate_cmd[1] == "gemma_trace/eval/eval_trace.py"
    for flag in (
        "--pilot-gate",
        "--base-synth-json",
        "--base-frontier-synth-json",
        "--ft-synth-json",
        "--base-real15-json",
        "--base-frontier-real15-json",
        "--ft-real15-json",
        "--general-base-json",
        "--general-ft-json",
        "--output-json",
    ):
        assert flag in gate_cmd
        assert f'"{flag}"' in eval_src

    v5_gate_cmd = ns["build_v5_pilot_gate_cmd"](
        base_frontier_synth_jsons=(Path("/tmp/bs_p0.json"), Path("/tmp/bs_p1.json"), Path("/tmp/bs_p1t.json")),
        base_frontier_real_val_jsons=(Path("/tmp/br_p0.json"), Path("/tmp/br_p1.json"), Path("/tmp/br_p1t.json")),
        arm_s_synth_json=Path("/tmp/s_synth.json"),
        arm_s_real_val_json=Path("/tmp/s_real.json"),
        arm_s_general_json=Path("/tmp/s_gen.json"),
        arm_h_synth_json=Path("/tmp/h_synth.json"),
        arm_h_real_val_json=Path("/tmp/h_real.json"),
        arm_h_general_json=Path("/tmp/h_gen.json"),
        general_base_json=Path("/tmp/b_gen.json"),
        output_json=Path("/tmp/v5_gate.json"),
    )
    assert v5_gate_cmd[1] == "gemma_trace/eval/eval_trace.py"
    for flag in (
        "--v5-pilot-gate",
        "--base-synth-json",
        "--base-frontier-synth-json",
        "--base-real-val-json",
        "--base-frontier-real-val-json",
        "--arm-s-synth-json",
        "--arm-s-real-val-json",
        "--arm-s-general-json",
        "--arm-h-synth-json",
        "--arm-h-real-val-json",
        "--arm-h-general-json",
        "--general-base-json",
        "--bootstrap-samples",
        "--output-json",
    ):
        assert flag in v5_gate_cmd
        assert f'"{flag}"' in eval_src

    gen_cmd = ns["build_general_check_cmd"](
        Path("/tmp/m"), Path("/tmp/gen.json"), vqa_ocr_jsonl=Path("/tmp/vqa_ocr.jsonl")
    )
    for flag in ("--model", "--processor", "--expected-soft-tokens", "--vqa-ocr-jsonl", "--output-json"):
        assert flag in gen_cmd
        assert f'"{flag}"' in gen_src

    # 4. Verify container preflight script compiles cleanly, probes exact (1344, 960)->560 AND 2x(1344, 960)->1120,
    #    allows <=560 real-aspect VQA images, and checks per-row trainable completion labels on mixed & multi batches!
    pf_cmd = ns["build_container_preflight_cmd"](
        Path("/tmp/gemma-4-26B-A4B-it-560"),
        Path("/mnt/halo/data/run1/hf_dataset"),
        Path("/mnt/halo/reports/run1/resolved.yaml"),
        Path("/mnt/halo/reports/run1/preflight.json"),
    )
    assert pf_cmd[:2] == ["python", "-c"]
    pf_script = pf_cmd[2]
    ast.parse(pf_script)
    assert "Image.new('RGB', (1344, 960)" in pf_script
    assert "assert probe_tokens == 560" in pf_script
    assert "assert probe_tokens_2 == 1120" in pf_script
    assert "0 < mix_counts[0] <= 560 and mix_counts[1] == 0" in pf_script
    assert "0 < multi_counts[0] <= 560 and 0 < multi_counts[1] <= 1120" in pf_script
    assert "all(c > 0 for c in mix_label_counts)" in pf_script
    assert "all(c > 0 for c in multi_label_counts)" in pf_script

    # 5. Verify select_best_wise_ft_lambda prefers canonical v5 Gate 2 + ARM_S pass over higher raw synth score,
    #    retains legacy v4.5 verdict fallback, AND base_profiles unconditionally includes P1_think!
    assert 'base_profiles = ("P0", "P1", "P1_think")' in src
    assert 'if run_both_arms else ("P0", "P1")' not in src

    best_v5 = ns["select_best_wise_ft_lambda"](
        {
            "0.7": {
                "schema_version": "v5-pilot-gate",
                "decision": "ARM_S",
                "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 85.0},
                "arm_s": {
                    "gate2_passed": True,
                    "beats_base_real": True,
                    "general_5axis_ok": True,
                    "real_t2_t3_scene_macro_pct": 74.0,
                },
            },
            "0.85": {
                "schema_version": "v5-pilot-gate",
                "decision": "ARM_S",
                "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 88.0},
                "arm_s": {
                    "gate2_passed": True,
                    "beats_base_real": True,
                    "general_5axis_ok": True,
                    "real_t2_t3_scene_macro_pct": 79.0,
                },
            },
            "1.0": {
                "schema_version": "v5-pilot-gate",
                "decision": "NEITHER",
                "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 95.0},
                "arm_s": {
                    "gate2_passed": False,
                    "beats_base_real": True,
                    "general_5axis_ok": False,
                    "real_t2_t3_scene_macro_pct": 83.0,
                },
            },
        }
    )
    assert best_v5 == "0.85"

    best_legacy = ns["select_best_wise_ft_lambda"](
        {
            "0.6": {
                "verdict": "HOLD",
                "checks": {"general_mean_drop_go": True, "general_max_axis_drop_go": True},
                "summary": {"synth_dev300_ft_pct": 85.0, "real15_ft_pct": 70.0},
            },
            "0.8": {
                "verdict": "GO",
                "checks": {"general_mean_drop_go": True, "general_max_axis_drop_go": True},
                "summary": {"synth_dev300_ft_pct": 88.0, "real15_ft_pct": 78.0},
            },
            "1.0": {
                "verdict": "HOLD",
                "checks": {"general_mean_drop_go": False, "general_max_axis_drop_go": False},
                "summary": {"synth_dev300_ft_pct": 91.0, "real15_ft_pct": 80.0},
            },
        }
    )
    assert best_legacy == "0.8"


def test_assemble_v45_dataset_ingests_raw_families_directory_without_top_level_records_jsonl(tmp_path: Path):
    """Regression test: raw blender_scene.py --dry-run-families output dir (families/*/record.jsonl only) must load."""
    raw_factory_root = tmp_path / "raw_dry_run_factory"
    seed_ctr = 50000
    for tf, n_fams in (("T1", 12), ("T2", 8), ("T3", 10)):
        for k in range(n_fams):
            fam_id = f"{tf.lower()}_dry_{k:04d}"
            scene_id = f"{tf.lower()}_dry_sc_{k:04d}"
            fam_dir = raw_factory_root / "families" / fam_id
            fam_dir.mkdir(parents=True, exist_ok=True)
            img = _render_distinct_scene_image(seed_ctr)
            seed_ctr += 1
            img_path = fam_dir / f"{scene_id}_view1.jpg"
            img.save(img_path, format="JPEG", quality=92)
            rel_from_root = f"families/{fam_id}/{img_path.name}"
            rec = {
                "id": f"{fam_id}_sample",
                "family_id": fam_id,
                "scene_id": scene_id,
                "group_id": fam_id,
                "task_family": tf,
                "sub_bucket": "clear_visible",
                "mode": "inspect",
                "reference_frame": "subject" if tf == "T3" else "camera",
                "images": [rel_from_root],
                "question": (
                    f"[TRACE Inspect] Check scene {scene_id}.\n"
                    "Evidence: visible|hidden|absent\nSeen: photo1|photo2|none\n"
                    "Answer: yes|no|unknown|left|right\nNext: left|right|above|behind|none"
                ),
                "answer": "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
                "evidence": "visible",
                "seen": "photo1",
                "inspect_answer": "yes",
                "next_action": "none",
                "valid_next": ["none"],
                "gold_option": None,
                "abstention_option": None,
                "is_unanswerable": False,
                "probe_type": "inspect",
            }
            (fam_dir / "record.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    assert not (raw_factory_root / "records.jsonl").exists()
    out_dir = tmp_path / "assembled_from_raw_families"
    manifest = assemble_v45_dataset(
        spatial_jsonl_paths=[raw_factory_root],
        output_dir=out_dir,
        allow_synthetic_unit_test_vqa=True,
        train_size=20,
        dev_size=10,
        replay_ratio=0.25,
        t1_ratio=0.40,
        t2_ratio=0.25,
        t3_ratio=0.35,
        seed=42,
    )
    assert manifest["split_counts"]["train_total"] == 20
    assert manifest["split_counts"]["synth_dev_300_total"] == 10
    assert manifest["disjointness_verified"]["family_id_overlap"] == 0
    assert (out_dir / "synth_dev_300.jsonl").exists()


def _create_mock_wise_ft_checkpoints(root: Path) -> tuple[Path, Path, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create tiny valid safetensors base + merged checkpoints with 560-token processor_config.json."""
    torch.manual_seed(123)
    base_dir = root / "model_560"
    merged_dir = root / "tmp_root" / "v45_merged_run"
    base_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    v_patch = torch.randn((8, 8), dtype=torch.bfloat16)
    w0_q = torch.randn((16, 16), dtype=torch.float32)
    delta_q = torch.randn((16, 16), dtype=torch.float32) * 0.25
    w1_q = w0_q + delta_q

    proc_cfg = {
        "image_seq_length": 560,
        "image_processor": {"max_soft_tokens": 560, "image_seq_length": 560},
    }
    for ckpt_dir, q_tensor in ((base_dir, w0_q), (merged_dir, w1_q)):
        save_file(
            {
                "model.vision_tower.patch_embed.weight": v_patch.clone(),
                "model.language_model.layers.0.self_attn.q_proj.weight": q_tensor.clone(),
            },
            str(ckpt_dir / "model.safetensors"),
        )
        (ckpt_dir / "processor_config.json").write_text(json.dumps(proc_cfg), encoding="utf-8")
        (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "gemma4"}), encoding="utf-8")
    return base_dir, merged_dir, v_patch, w0_q, w1_q


def test_sequential_wise_ft_sweep_low_tmp_alias_persist_and_p0_p1_frontier(monkeypatch, tmp_path: Path):
    """Verify <=100 GB /tmp cap (<=2 concurrent ckpts), lam=1.0 alias, P0/P1 frontier eval, Volume v2 persist & cleanup."""
    dummy_modal = _make_mock_modal_module()
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)

    modal_script = TRAIN_ROOT / "run_pilot_2k_modal.py"
    ns: dict[str, object] = {"__name__": "run_pilot_2k_modal_sweep_test", "__file__": "/root/run_pilot_2k_modal.py"}
    exec(compile(modal_script.read_text(encoding="utf-8"), "/root/run_pilot_2k_modal.py", "exec"), ns)
    run_sweep = ns["run_sequential_wise_ft_sweep"]

    def _execute_scenario(
        case_name: str, winner_lam: str, winner_prof: str
    ) -> tuple[dict, list[list[str]], int, Path]:
        case_root = tmp_path / case_name
        base_dir, merged_dir, v_patch, w0_q, w1_q = _create_mock_wise_ft_checkpoints(case_root)
        tmp_wise_root = case_root / "tmp_root" / "v45_wise_ft_run"
        run_ckpt_root = case_root / "vol_ckpts"
        run_report_dir = case_root / "vol_reports"
        run_ckpt_root.mkdir(parents=True)
        run_report_dir.mkdir(parents=True)

        synth_dev_jsonl = case_root / "synth_dev_300.jsonl"
        real15_jsonl = case_root / "real15.jsonl"
        base_p0_synth = run_report_dir / "09_base_p0_synth.json"
        base_p1_synth = run_report_dir / "09_base_p1_synth.json"
        base_p1t_synth = run_report_dir / "09_base_p1_think_synth.json"
        base_p0_real15 = run_report_dir / "09_base_p0_real15.json"
        base_p1_real15 = run_report_dir / "09_base_p1_real15.json"
        base_p1t_real15 = run_report_dir / "09_base_p1_think_real15.json"
        base_gen_json = run_report_dir / "09_base_gen.json"
        for p in (synth_dev_jsonl, real15_jsonl):
            p.write_text("{}\n", encoding="utf-8")
        for p in (
            base_p0_synth,
            base_p1_synth,
            base_p1t_synth,
            base_p0_real15,
            base_p1_real15,
            base_p1t_real15,
            base_gen_json,
        ):
            p.write_text(json.dumps({"per_seed_metrics": {"42": {"item_accuracy": 55.0}}}), encoding="utf-8")

        base_vh = hash_frozen_vision_tensors(base_dir)
        merged_vh = {
            "frozen_vision_verified": True,
            "base_manifest_sha256": base_vh["manifest_sha256"],
            "merged_manifest_sha256": hash_frozen_vision_tensors(merged_dir)["manifest_sha256"],
        }

        commands: list[list[str]] = []
        max_tmp_ckpts = 0
        stage_commits = 0

        def _count_active_tmp_ckpts() -> int:
            cnt = 1 if merged_dir.exists() else 0
            if tmp_wise_root.exists():
                cnt += sum(1 for child in tmp_wise_root.iterdir() if child.is_dir())
            return cnt

        def _fake_run_cmd(cmd: list[str]) -> dict[str, object]:
            nonlocal max_tmp_ckpts
            commands.append(list(cmd))
            max_tmp_ckpts = max(max_tmp_ckpts, _count_active_tmp_ckpts())

            script_arg = cmd[1] if len(cmd) > 1 else ""
            if script_arg.endswith("wise_ft_merge.py"):
                b_dir = Path(cmd[cmd.index("--base-dir") + 1])
                m_dir = Path(cmd[cmd.index("--merged-dir") + 1])
                o_dir = Path(cmd[cmd.index("--output-dir") + 1])
                lam_val = float(cmd[cmd.index("--lambda") + 1])
                out_json = Path(cmd[cmd.index("--output-json") + 1])
                manifest = wise_ft_interpolate(b_dir, m_dir, o_dir, lam_val, expected_soft_tokens=560)
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            elif script_arg.endswith("verify_pilot_artifacts.py") and "vision-hash" in cmd:
                b_dir = Path(cmd[cmd.index("--base-dir") + 1])
                m_dir = Path(cmd[cmd.index("--merged-dir") + 1])
                out_json = Path(cmd[cmd.index("--output-json") + 1])
                b_h = hash_frozen_vision_tensors(b_dir)["manifest_sha256"]
                m_h = hash_frozen_vision_tensors(m_dir)["manifest_sha256"]
                assert b_h == m_h, f"Vision hash drift on {m_dir}"
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(
                    json.dumps(
                        {
                            "frozen_vision_verified": True,
                            "base_manifest_sha256": b_h,
                            "merged_manifest_sha256": m_h,
                        }
                    ),
                    encoding="utf-8",
                )
            elif script_arg.endswith("general_check.py"):
                out_json = Path(cmd[cmd.index("--output-json") + 1])
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps({"mean_accuracy_pct": 90.0, "records": []}), encoding="utf-8")
            elif script_arg.endswith("eval_trace.py") and "--v5-pilot-gate" in cmd:
                out_json = Path(cmd[cmd.index("--output-json") + 1])
                # Verify full 3-profile Base frontier (P0, P1, P1_think) + canonical v5 flags are passed!
                fs_idx = cmd.index("--base-frontier-synth-json")
                assert cmd[fs_idx + 1 : fs_idx + 4] == [str(base_p0_synth), str(base_p1_synth), str(base_p1t_synth)]
                fr_idx = cmd.index("--base-frontier-real-val-json")
                assert cmd[fr_idx + 1 : fr_idx + 4] == [str(base_p0_real15), str(base_p1_real15), str(base_p1t_real15)]
                for req_flag in (
                    "--arm-s-synth-json",
                    "--arm-s-real-val-json",
                    "--arm-s-general-json",
                    "--general-base-json",
                ):
                    assert req_flag in cmd

                stem = out_json.stem  # e.g. 11_pilot_gate_lam_0p8_P1
                is_win_lam = f"lam_{winner_lam.replace('.', 'p')}_" in stem
                is_win_prof = stem.endswith(f"_{winner_prof}")
                if is_win_lam and is_win_prof:
                    payload = {
                        "schema_version": "v5-pilot-gate",
                        "decision": "ARM_S",
                        "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 89.0},
                        "arm_s": {
                            "gate2_passed": True,
                            "beats_base_real": True,
                            "general_5axis_ok": True,
                            "real_t2_t3_scene_macro_pct": 79.0,
                        },
                    }
                elif is_win_lam:
                    payload = {
                        "schema_version": "v5-pilot-gate",
                        "decision": "NEITHER",
                        "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 84.0},
                        "arm_s": {
                            "gate2_passed": True,
                            "beats_base_real": False,
                            "general_5axis_ok": True,
                            "real_t2_t3_scene_macro_pct": 73.0,
                        },
                    }
                else:
                    # Deliberately give non-winner higher raw synth/real score with gate2_passed=False!
                    payload = {
                        "schema_version": "v5-pilot-gate",
                        "decision": "NEITHER",
                        "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 94.0},
                        "arm_s": {
                            "gate2_passed": False,
                            "beats_base_real": True,
                            "general_5axis_ok": False,
                            "real_t2_t3_scene_macro_pct": 82.0,
                        },
                    }
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(json.dumps(payload), encoding="utf-8")
            elif script_arg.endswith("eval_trace.py"):
                model_dir = Path(cmd[cmd.index("--model") + 1])
                assert model_dir.exists(), f"Eval target checkpoint missing: {model_dir}"
                out_json = Path(cmd[cmd.index("--output-json") + 1])
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text(
                    json.dumps({"per_seed_metrics": {"42": {"item_accuracy": 85.0}}}),
                    encoding="utf-8",
                )
            else:
                raise AssertionError(f"Unexpected command in sequential sweep: {cmd}")

            max_tmp_ckpts = max(max_tmp_ckpts, _count_active_tmp_ckpts())
            return {"seconds": 0.1, "peak_vram_mb": 1000, "total_vram_mb": 180000, "peak_vram_pct": 0.56}

        def _on_stage() -> None:
            nonlocal stage_commits
            stage_commits += 1

        res = run_sweep(
            model_560=base_dir,
            merged_dir=merged_dir,
            merged_vision_hash=merged_vh,
            tmp_wise_root=tmp_wise_root,
            run_ckpt_root=run_ckpt_root,
            run_report_dir=run_report_dir,
            synth_dev_jsonl=synth_dev_jsonl,
            real15_path=real15_jsonl,
            base_p0_synth=base_p0_synth,
            base_p1_synth=base_p1_synth,
            base_gen_json=base_gen_json,
            base_p0_real15=base_p0_real15,
            base_p1_real15=base_p1_real15,
            base_frontier_synth_jsons=(base_p0_synth, base_p1_synth, base_p1t_synth),
            base_frontier_real_jsons=(base_p0_real15, base_p1_real15, base_p1t_real15),
            lambdas=(0.6, 0.8, 1.0),
            run_cmd=_fake_run_cmd,
            on_stage_complete=_on_stage,
            select_on="real_val_gate",
        )

        # Universal post-sweep invariants for EVERY winning lambda:
        assert stage_commits == 3
        assert max_tmp_ckpts <= 2, f"Exceeded <=100 GB /tmp cap (max concurrent tmp ckpts={max_tmp_ckpts})"
        assert res["evaluated_order"] == [1.0, 0.8, 0.6]
        assert res["wise_ft_manifests"]["1.0"]["aliased_to_merged_dir"] is True
        assert not any(c[1].endswith("wise_ft_merge.py") and c[c.index("--lambda") + 1] == "1.0" for c in commands), (
            "lam=1.0 must alias directly to merged_dir without running wise_ft_merge.py!"
        )

        # Both ft_P0 and ft_P1 must be evaluated for EVERY lambda!
        for lk in ("1.0", "0.8", "0.6"):
            entry = res["eval_ft_wise_ft_sweep"][lk]
            assert "ft_P0" in entry and "ft_P1" in entry
            assert entry["ft_P0"]["synth_dev300"] is not None
            assert entry["ft_P1"]["synth_dev300"] is not None
            assert entry["ft_P0"]["real15"] is not None
            assert entry["ft_P1"]["real15"] is not None

        # Ephemeral /tmp directories MUST be completely cleaned up after persisting winner!
        assert not merged_dir.exists()
        assert not tmp_wise_root.exists()

        # Persisted Volume v2 checkpoint MUST exist, pass 560-token + vision-hash checks, and have exact linear delta!
        tag = winner_lam.replace(".", "p")
        expected_ckpt = run_ckpt_root / f"best_wise_ft_lam_{tag}"
        assert res["selected_wise_ft_lambda"] == winner_lam
        assert res["selected_wise_ft_prompt_profile"] == winner_prof
        assert res["selected_pilot_gate_verdict"] == "ARM_S"
        assert res["selected_wise_ft_checkpoint_dir"] == str(expected_ckpt)
        assert res["eval_ft_wise_ft_sweep"][winner_lam]["checkpoint_dir"] == str(expected_ckpt)
        assert expected_ckpt.exists()
        assert res["persisted_checkpoint_verification"]["processor_config"]["max_soft_tokens"] == 560
        assert res["persisted_checkpoint_verification"]["vision_hash"]["frozen_vision_verified"] is True

        with safe_open(str(expected_ckpt / "model.safetensors"), framework="pt", device="cpu") as f:
            q_saved = f.get_tensor("model.language_model.layers.0.self_attn.q_proj.weight")
            v_saved = f.get_tensor("model.vision_tower.patch_embed.weight")
        assert torch.equal(v_saved, v_patch)
        lam_f = float(winner_lam)
        assert torch.allclose(q_saved, w0_q + lam_f * (w1_q - w0_q), atol=1.0e-6, rtol=1.0e-5)

        return res, commands, max_tmp_ckpts, expected_ckpt

    # Case A: lam=0.8 (middle lambda, whose tmp dir was purged before 0.6) wins -> streamed straight to Volume v2!
    _, cmds_08, max_08, _ = _execute_scenario("win_0p8", "0.8", "P1")
    assert max_08 == 2
    wise_calls_08 = [c for c in cmds_08 if c[1].endswith("wise_ft_merge.py")]
    assert len(wise_calls_08) == 3  # 0.8 tmp eval, 0.6 tmp eval, 0.8 direct persist to Volume v2

    # Case B: lam=1.0 wins -> copied directly from merged_dir to Volume v2 (zero extra wise_ft_merge call)!
    _, cmds_10, max_10, _ = _execute_scenario("win_1p0", "1.0", "P0")
    assert max_10 == 2
    wise_calls_10 = [c for c in cmds_10 if c[1].endswith("wise_ft_merge.py")]
    assert len(wise_calls_10) == 2  # only 0.8 and 0.6 tmp eval

    # Case C: lam=0.6 (final evaluated lambda) wins -> copied directly from live temp dir (zero extra wise_ft_merge call)!
    _, cmds_06, max_06, _ = _execute_scenario("win_0p6", "0.6", "P1")
    assert max_06 == 2
    wise_calls_06 = [c for c in cmds_06 if c[1].endswith("wise_ft_merge.py")]
    assert len(wise_calls_06) == 2  # only 0.8 and 0.6 tmp eval (0.6 reused live!)


def test_verify_splits_firewall_all_15_pairs_hashes_mirrored_dhash_and_4grams(monkeypatch, tmp_path: Path):
    """P0-7 Firewall: 15 pairs across 6 partitions, IDs (excl. support plane), SHA-256, DCT pHash, orig/mirrored dHash, 4-grams."""
    vs_mod = _load_module("verify_splits_firewall_test", TRACE_ROOT / "scripts" / "verify_splits.py")

    def _make_clean_partitions(root: Path) -> dict[str, list[Path]]:
        parts: dict[str, list[Path]] = {}
        spec = [
            (
                "train",
                11001,
                "tr_hero_1",
                "tr_hdri_1",
                "tr_tmpl_1",
                "tr_fam_1",
                "tr_sc_1",
                None,
                "Alpha cobalt ceramic kettle check.",
            ),
            (
                "synth_val",
                12002,
                "sv_hero_1",
                "sv_hdri_1",
                "sv_tmpl_1",
                "sv_fam_1",
                "sv_sc_1",
                None,
                "Bravo emerald metal teapot query.",
            ),
            (
                "real_val",
                13003,
                "rv_part_1",
                None,
                "rv_tmpl_1",
                "rv_fam_1",
                "rv_sc_1",
                "tless_01",
                "Charlie industrial bracket verification.",
            ),
            (
                "cf_synth",
                14004,
                "cs_hero_1",
                "cs_hdri_1",
                "cs_tmpl_1",
                "cs_fam_1",
                "cs_sc_1",
                None,
                "Delta amber wooden toaster inspection.",
            ),
            (
                "cf_real",
                15005,
                "cr_obj_1",
                None,
                "cr_tmpl_1",
                "cr_fam_1",
                "cr_sc_1",
                "ycbv_0048",
                "Echo mustard bottle occlusion probe.",
            ),
            ("general_check", 16006, None, None, None, None, None, None, "Foxtrot unique general benchmark item."),
        ]
        for pname, img_seed, aid, hid, tid, fid, sid, rsid, qtxt in spec:
            pdir = root / pname
            pdir.mkdir(parents=True, exist_ok=True)
            img = _render_distinct_scene_image(img_seed)
            img_path = pdir / f"{pname}_0.png"
            img.save(img_path, format="PNG")
            rec: dict[str, object] = {
                "id": f"{pname}_0",
                "images": [img_path.name],
                "question": qtxt,
            }
            if aid is not None:
                # Include allowlisted `support_desk_plane` across every spatial partition -> MUST NOT trip firewall!
                rec["asset_ids"] = [aid, "support_desk_plane"]
            if hid is not None:
                rec["hdri_id"] = hid
            if tid is not None:
                rec["template_id"] = tid
            if fid is not None:
                rec["family_id"] = fid
            if sid is not None:
                rec["scene_id"] = sid
            if rsid is not None:
                rec["real_scene_id"] = rsid
            jp = pdir / "records.jsonl"
            jp.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            parts[pname] = [jp]
        return parts

    # 1. Clean 6-partition baseline -> 15 pairs checked, 0 violations, allowlisted support_desk_plane passes!
    clean_root = tmp_path / "clean"
    clean_parts = _make_clean_partitions(clean_root)
    rep_clean = vs_mod.verify_partitions(clean_parts)
    assert rep_clean["passed"] is True
    assert rep_clean["total_violations"] == 0
    assert rep_clean["pairs_checked_count"] == 15

    # 2. Non-allowlisted asset_id, hdri_id, template_id, family_id, scene_id, real_scene_id leaks MUST fail!
    for field_name, leak_val, dst_part in (
        ("asset_id", "tr_hero_1", "cf_synth"),
        ("hdri_id", "tr_hdri_1", "synth_val"),
        ("template_id", "tr_tmpl_1", "cf_synth"),
        ("family_id", "tr_fam_1", "synth_val"),
        ("scene_id", "tr_sc_1", "synth_val"),
        ("real_scene_id", "tless_01", "cf_real"),
    ):
        case_root = tmp_path / f"leak_{field_name}"
        parts = _make_clean_partitions(case_root)
        jp = parts[dst_part][0]
        rec = json.loads(jp.read_text(encoding="utf-8").strip())
        rec[field_name] = leak_val
        jp.write_text(json.dumps(rec) + "\n", encoding="utf-8")
        rep = vs_mod.verify_partitions(parts)
        assert rep["passed"] is False
        assert rep["violation_counts"][field_name] >= 1

    # 3. Exact file-byte SHA-256 leak + EXIF-rotated pixel SHA-256 leak (different file bytes, same decoded pixels!)
    rot_root = tmp_path / "leak_exif_pixel_sha"
    parts = _make_clean_partitions(rot_root)
    src_img = Image.open(rot_root / "train" / "train_0.png")
    # Save exact copy into synth_val -> trips file_sha256 AND pixel_sha256
    src_img.save(rot_root / "synth_val" / "synth_val_0.png", format="PNG")
    rep_exact = vs_mod.verify_partitions(parts)
    assert rep_exact["passed"] is False
    assert rep_exact["violation_counts"]["file_sha256"] >= 1
    assert rep_exact["violation_counts"]["pixel_sha256"] >= 1

    # Rotate 90 CCW raw pixels + tag EXIF orientation=6 (90 CW) -> different file bytes, IDENTICAL upright RGB pixels!
    rot_root2 = tmp_path / "leak_pixel_only"
    parts2 = _make_clean_partitions(rot_root2)
    src_img2 = Image.open(rot_root2 / "train" / "train_0.png")
    rotated_raw = src_img2.rotate(90, expand=True)
    exif = rotated_raw.getexif()
    exif[0x0112] = 6
    rot_dst = rot_root2 / "synth_val" / "synth_val_rot.png"
    rotated_raw.save(rot_dst, format="PNG", exif=exif.tobytes())
    jp2 = parts2["synth_val"][0]
    rec2 = json.loads(jp2.read_text(encoding="utf-8").strip())
    rec2["images"] = [rot_dst.name]
    jp2.write_text(json.dumps(rec2) + "\n", encoding="utf-8")
    rep_px = vs_mod.verify_partitions(parts2)
    assert rep_px["passed"] is False
    assert rep_px["violation_counts"]["file_sha256"] == 0
    assert rep_px["violation_counts"]["pixel_sha256"] >= 1

    # 4. Near-duplicate JPEG + subtle brightness tweak -> different SHA-256, caught by 64-bit DCT pHash (<=6) & dHash!
    near_root = tmp_path / "leak_dct_phash"
    parts_near = _make_clean_partitions(near_root)
    src_near = Image.open(near_root / "train" / "train_0.png")
    tweaked = ImageEnhance.Brightness(src_near).enhance(1.03)
    tweaked_dst = near_root / "cf_synth" / "tweaked.jpg"
    tweaked.save(tweaked_dst, format="JPEG", quality=85)
    assert vs_mod.hash_hamming(vs_mod.compute_dct_phash64(src_near), vs_mod.compute_dct_phash64(tweaked)) <= 6
    jp_n = parts_near["cf_synth"][0]
    rec_n = json.loads(jp_n.read_text(encoding="utf-8").strip())
    rec_n["images"] = [tweaked_dst.name]
    jp_n.write_text(json.dumps(rec_n) + "\n", encoding="utf-8")
    rep_near = vs_mod.verify_partitions(parts_near)
    assert rep_near["passed"] is False
    assert rep_near["violation_counts"]["pixel_sha256"] == 0
    assert rep_near["violation_counts"]["dct_phash"] >= 1
    assert rep_near["violation_counts"]["dhash_orig"] >= 1

    # 5. Horizontally mirrored image leak -> caught by mirrored dHash (<= 6)!
    mir_root = tmp_path / "leak_mirrored_dhash"
    parts_mir = _make_clean_partitions(mir_root)
    src_mir = Image.open(mir_root / "train" / "train_0.png")
    mirrored = ImageOps.mirror(src_mir)
    mir_dst = mir_root / "cf_real" / "mirrored.png"
    mirrored.save(mir_dst, format="PNG")
    assert vs_mod.hash_hamming(vs_mod.compute_dhash64(src_mir), vs_mod.compute_dhash64(mirrored, mirror=True)) == 0
    jp_m = parts_mir["cf_real"][0]
    rec_m = json.loads(jp_m.read_text(encoding="utf-8").strip())
    rec_m["images"] = [mir_dst.name]
    jp_m.write_text(json.dumps(rec_m) + "\n", encoding="utf-8")
    rep_mir = vs_mod.verify_partitions(parts_mir)
    assert rep_mir["passed"] is False
    assert rep_mir["violation_counts"]["dhash_mirrored"] >= 1

    # 6. Text 4-gram leak (train vs synth_val AND replay vs general_check) + CLI non-zero exit code (rc=1)!
    txt_root = tmp_path / "leak_text_4gram"
    parts_txt = _make_clean_partitions(txt_root)
    jp_t = parts_txt["synth_val"][0]
    rec_t = json.loads(jp_t.read_text(encoding="utf-8").strip())
    rec_t["question"] = "Please verify the alpha cobalt ceramic kettle check now."
    jp_t.write_text(json.dumps(rec_t) + "\n", encoding="utf-8")
    out_json = txt_root / "report.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "verify_splits.py",
            "--train",
            str(parts_txt["train"][0]),
            "--synth-val",
            str(parts_txt["synth_val"][0]),
            "--general-check",
            str(parts_txt["general_check"][0]),
            "--output-json",
            str(out_json),
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        vs_mod.main()
    assert exc_info.value.code == 1
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["passed"] is False
    assert written["violation_counts"]["text_4gram"] >= 1


def test_v5_arm_s_vs_arm_h_exact_2000_slot_reservation_and_zero_real_in_inspect(tmp_path: Path):
    """Verify Table 5.1 exact Arm S vs Arm H 2,000-row & 5,000-row slots, 1:1 real swap, shared IDs, and I(Y;D|S)=0."""
    # 1. Exact Table 5.1 2,000-row quotas
    q2k_s = compute_v5_arm_slot_quotas(2000, "S")
    q2k_h = compute_v5_arm_slot_quotas(2000, "H")
    assert sum(q2k_s.values()) == 2000 and sum(q2k_h.values()) == 2000
    assert q2k_s == {
        "replay": 400,
        "T1_inspect": 416,
        "T1_mcq_bare": 224,
        "T2_inspect": 260,
        "T2_mcq_abstention": 28,
        "T2_mcq_fc_synth": 112,
        "T2_mcq_fc_real": 0,
        "T3_inspect": 364,
        "T3_mcq_abstention": 20,
        "T3_mcq_fc_synth": 176,
        "T3_mcq_fc_real": 0,
    }
    assert q2k_h == {
        "replay": 400,
        "T1_inspect": 416,
        "T1_mcq_bare": 224,
        "T2_inspect": 260,
        "T2_mcq_abstention": 28,
        "T2_mcq_fc_synth": 16,
        "T2_mcq_fc_real": 96,
        "T3_inspect": 364,
        "T3_mcq_abstention": 20,
        "T3_mcq_fc_synth": 16,
        "T3_mcq_fc_real": 160,
    }
    # Verify exact 400 / 1,040 Inspect / 560 bare / 256 (16% spatial) real swap
    assert q2k_s["T1_inspect"] + q2k_s["T2_inspect"] + q2k_s["T3_inspect"] == 1040
    assert q2k_h["T1_inspect"] + q2k_h["T2_inspect"] + q2k_h["T3_inspect"] == 1040
    assert (
        q2k_s["T1_mcq_bare"]
        + q2k_s["T2_mcq_abstention"]
        + q2k_s["T2_mcq_fc_synth"]
        + q2k_s["T3_mcq_abstention"]
        + q2k_s["T3_mcq_fc_synth"]
        == 560
    )
    assert q2k_h["T2_mcq_fc_real"] + q2k_h["T3_mcq_fc_real"] == 256

    # 2. Exact 2.5x proportional Full Scale (5,000 rows)
    q5k_s = compute_v5_arm_slot_quotas(5000, "S")
    q5k_h = compute_v5_arm_slot_quotas(5000, "H")
    assert sum(q5k_s.values()) == 5000 and sum(q5k_h.values()) == 5000
    assert q5k_h["replay"] == 1000
    assert q5k_h["T1_inspect"] + q5k_h["T2_inspect"] + q5k_h["T3_inspect"] == 2600
    assert q5k_h["T2_mcq_fc_synth"] == 40 and q5k_h["T2_mcq_fc_real"] == 240
    assert q5k_h["T3_mcq_fc_synth"] == 40 and q5k_h["T3_mcq_fc_real"] == 400

    # 3. Full E2E assembly at 1/10th scale (train_size=200, dev_size=12) comparing Arm S vs Arm H!
    synth_dir = tmp_path / "engine_a_train"
    synth_dir.mkdir()
    real_dir = tmp_path / "engine_b_real_anchor"
    real_dir.mkdir()

    seed_ctr = 30000
    synth_records: list[dict] = []

    def _add_synth(slot_tag: str, tf: str, mode: str, n: int, *, include_abst: bool = False) -> None:
        nonlocal seed_ctr
        for k in range(n):
            fam = f"syn_{slot_tag}_fam_{k:03d}"
            sc = f"syn_{slot_tag}_sc_{k:03d}"
            img = _render_distinct_scene_image(seed_ctr)
            seed_ctr += 1
            iname = f"{sc}.png"
            img.save(synth_dir / iname, format="PNG")
            imgs = [iname, iname] if tf == "T2" else [iname]
            if mode == "inspect":
                synth_records.append(
                    {
                        "id": f"{fam}_r",
                        "family_id": fam,
                        "scene_id": sc,
                        "task_family": tf,
                        "sub_bucket": "clear_visible",
                        "mode": "inspect",
                        "asset_ids": [f"tr_asset_{slot_tag}_{k}", "support_desk_plane"],
                        "hdri_id": f"tr_hdri_{k % 5}",
                        "template_id": f"tr_tmpl_{slot_tag}",
                        "images": imgs,
                        "question": (
                            f"[TRACE Inspect] Inspect synth {sc} uniquely.\n"
                            "Evidence: visible|hidden|absent\nSeen: photo1|photo2|none\n"
                            "Answer: yes|no|unknown|left|right\nNext: left|right|above|behind|none"
                        ),
                        "answer": "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
                        "evidence": "visible",
                        "seen": "photo1",
                        "inspect_answer": "yes",
                        "next_action": "none",
                        "valid_next": ["none"],
                        "is_unanswerable": False,
                    }
                )
            else:
                synth_records.append(
                    {
                        "id": f"{fam}_r",
                        "family_id": fam,
                        "scene_id": sc,
                        "task_family": tf,
                        "sub_bucket": "abst" if include_abst else "forced_choice",
                        "mode": "mcq_bare",
                        "include_abstention_option": include_abst,
                        "asset_ids": [f"tr_asset_{slot_tag}_{k}", "support_desk_plane"],
                        "hdri_id": f"tr_hdri_{k % 5}",
                        "template_id": f"tr_tmpl_{slot_tag}",
                        "images": imgs,
                        "question": f"Unique synth query {sc}: (A) Left (B) Right",
                        "answer": "(A)",
                        "gold_option": "A",
                        "abstention_option": "C" if include_abst else None,
                        "is_unanswerable": False,
                    }
                )

    # Supply generous synthetic pool for train_size=200 + dev_size=12
    _add_synth("t1_insp", "T1", "inspect", 55)
    _add_synth("t1_bare", "T1", "mcq_bare", 30, include_abst=True)
    _add_synth("t2_insp", "T2", "inspect", 36)
    _add_synth("t2_abst", "T2", "mcq_bare", 8, include_abst=True)
    _add_synth("t2_fc", "T2", "mcq_bare", 20, include_abst=False)
    _add_synth("t3_insp", "T3", "inspect", 46)
    _add_synth("t3_abst", "T3", "mcq_bare", 8, include_abst=True)
    _add_synth("t3_fc", "T3", "mcq_bare", 26, include_abst=False)

    synth_jsonl = synth_dir / "records.jsonl"
    synth_jsonl.write_text("\n".join(json.dumps(r) for r in synth_records) + "\n", encoding="utf-8")

    # Build clean Real Anchor (HB/LM) forced-choice bare pool (T2 + T3 ONLY, include_abstention_option=False!)
    real_records: list[dict] = []
    for tf, count in (("T2", 14), ("T3", 22)):
        for k in range(count):
            img = _render_distinct_scene_image(seed_ctr)
            seed_ctr += 1
            iname = f"hb_{tf.lower()}_{k:03d}.png"
            img.save(real_dir / iname, format="PNG")
            imgs = [iname, iname] if tf == "T2" else [iname]
            real_records.append(
                {
                    "id": f"hb_{tf.lower()}_{k:03d}_r",
                    "family_id": f"hb_{tf.lower()}_fam_{k:03d}",
                    "scene_id": f"hb_{tf.lower()}_sc_{k:03d}",
                    "real_scene_id": f"hb_scene_{k:03d}",
                    "task_family": tf,
                    "sub_bucket": "real_forced_choice",
                    "mode": "mcq_bare",
                    "domain": "real",
                    "include_abstention_option": False,
                    "images": imgs,
                    "question": f"Real HB query {tf}_{k}: (A) Left (B) Right",
                    "answer": "(B)",
                    "gold_option": "B",
                    "abstention_option": None,
                    "is_unanswerable": False,
                }
            )
    real_jsonl = real_dir / "real_anchor.jsonl"
    real_jsonl.write_text("\n".join(json.dumps(r) for r in real_records) + "\n", encoding="utf-8")

    # Shared replay JSONL (40 rows = 8 per slice)
    replay_jsonl = tmp_path / "shared_replay.jsonl"
    write_concise_replay_jsonl(replay_jsonl, total_rows=40, seed=42, allow_synthetic_unit_test_vqa=True)

    # Assemble Arm S and Arm H with identical seed & replay!
    man_s = assemble_v45_dataset(
        spatial_jsonl_paths=[synth_jsonl],
        output_dir=tmp_path / "out_arm_s",
        arm="S",
        replay_jsonl_path=replay_jsonl,
        train_size=200,
        dev_size=12,
        seed=42,
    )
    man_h = assemble_v45_dataset(
        spatial_jsonl_paths=[synth_jsonl],
        output_dir=tmp_path / "out_arm_h",
        arm="H",
        real_anchor_jsonl_paths=[real_jsonl],
        replay_jsonl_path=replay_jsonl,
        train_size=200,
        dev_size=12,
        seed=42,
    )

    q200_s = compute_v5_arm_slot_quotas(200, "S")
    q200_h = compute_v5_arm_slot_quotas(200, "H")
    assert man_s["split_counts"]["train_by_slot_stratum"] == {k: v for k, v in q200_s.items() if v > 0}
    assert man_h["split_counts"]["train_by_slot_stratum"] == {k: v for k, v in q200_h.items() if v > 0}
    assert man_s["split_counts"]["train_inspect"] == man_h["split_counts"]["train_inspect"] == 104
    assert man_s["split_counts"]["train_mcq_bare"] == man_h["split_counts"]["train_mcq_bare"] == 56
    assert man_s["split_counts"]["train_by_domain"].get("real", 0) == 0
    assert man_h["split_counts"]["train_by_domain"]["real"] == q200_h["T2_mcq_fc_real"] + q200_h["T3_mcq_fc_real"]
    assert man_h["split_counts"]["train_real_in_inspect"] == 0
    assert man_h["split_counts"]["train_real_in_abstention_mcq"] == 0

    # Shared rows (replay + Inspect + T1 bare + T2/T3 abstention-MCQ) MUST have 100% IDENTICAL IDs across S & H!
    rows_s = [json.loads(ln) for ln in Path(man_s["train_records_jsonl"]).read_text(encoding="utf-8").splitlines()]
    rows_h = [json.loads(ln) for ln in Path(man_h["train_records_jsonl"]).read_text(encoding="utf-8").splitlines()]
    shared_slots = {
        "replay",
        "T1_inspect",
        "T1_mcq_bare",
        "T2_inspect",
        "T2_mcq_abstention",
        "T3_inspect",
        "T3_mcq_abstention",
    }
    ids_s_shared = {r["id"] for r in rows_s if r["slot_stratum"] in shared_slots}
    ids_h_shared = {r["id"] for r in rows_h if r["slot_stratum"] in shared_slots}
    assert ids_s_shared == ids_h_shared
    # Arm H's retained synthetic forced-choice overlap rows MUST be exact subset of Arm S's forced-choice rows!
    fc_s_ids = {r["id"] for r in rows_s if r["slot_stratum"] in {"T2_mcq_fc", "T3_mcq_fc"}}
    fc_h_synth_ids = {
        r["id"] for r in rows_h if r["slot_stratum"] in {"T2_mcq_fc", "T3_mcq_fc"} and r["domain"] == "synthetic"
    }
    assert fc_h_synth_ids and fc_h_synth_ids.issubset(fc_s_ids)

    # Zero prompt-profile confound across Arm S and Arm H:
    # 1) EVERY (task_family, slot_stratum, domain) stratum MUST be balanced 50/50 +/- 1 across P0 and P1!
    for arm_label, man in (("S", man_s), ("H", man_h)):
        by_stratum = man["split_counts"]["train_spatial_prompt_profiles_by_stratum"]
        assert by_stratum
        for skey, counts in by_stratum.items():
            assert abs(counts["P1"] - counts["P0"]) <= 1, (
                f"Arm {arm_label} prompt confound in stratum {skey}: {counts}"
            )
    # 2) 100% of shared rows between Arm S and Arm H (incl. replay, shared slots, AND synth FC overlap!)
    #    MUST have identical rendered `(prompt, target)` SHA-256!
    ds_s = load_from_disk(man_s["hf_dataset_dir"])["train"]
    ds_h = load_from_disk(man_h["hf_dataset_dir"])["train"]
    sha_s = {
        str(r["id"]): (
            str(r["prompt_profile"]),
            hashlib.sha256(json.dumps(r["messages"], sort_keys=True).encode("utf-8")).hexdigest(),
        )
        for r in ds_s
    }
    sha_h = {
        str(r["id"]): (
            str(r["prompt_profile"]),
            hashlib.sha256(json.dumps(r["messages"], sort_keys=True).encode("utf-8")).hexdigest(),
        )
        for r in ds_h
    }
    common_ids = set(sha_s) & set(sha_h)
    assert len(common_ids) == 200 - (q200_h["T2_mcq_fc_real"] + q200_h["T3_mcq_fc_real"])
    mismatched_shared = [rid for rid in sorted(common_ids) if sha_s[rid] != sha_h[rid]]
    assert mismatched_shared == [], (
        f"Shared Arm S/H rows diverged in rendered (prompt, target): {mismatched_shared[:5]}"
    )

    # Fail-closed I(Y; D | S) = 0 tests: real row in Inspect OR real row in abstention-MCQ MUST raise ValueError!
    bad_real_insp = real_dir / "bad_real_inspect.jsonl"
    bad_real_insp.write_text(
        json.dumps(
            {
                **real_records[0],
                "id": "bad_real_inspect_0",
                "mode": "inspect",
                "answer": "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
                "evidence": "visible",
                "seen": "photo1",
                "inspect_answer": "yes",
                "next_action": "none",
                "valid_next": ["none"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden in Inspect"):
        assemble_v45_dataset(
            spatial_jsonl_paths=[synth_jsonl],
            output_dir=tmp_path / "out_bad_insp",
            arm="H",
            real_anchor_jsonl_paths=[bad_real_insp],
            replay_jsonl_path=replay_jsonl,
            train_size=200,
            dev_size=12,
            seed=42,
        )

    bad_real_abst = real_dir / "bad_real_abst.jsonl"
    bad_real_abst.write_text(
        json.dumps(
            {
                **real_records[0],
                "id": "bad_real_abst_0",
                "include_abstention_option": True,
                "abstention_option": "C",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="forbidden in abstention-MCQ"):
        assemble_v45_dataset(
            spatial_jsonl_paths=[synth_jsonl],
            output_dir=tmp_path / "out_bad_abst",
            arm="H",
            real_anchor_jsonl_paths=[bad_real_abst],
            replay_jsonl_path=replay_jsonl,
            train_size=200,
            dev_size=12,
            seed=42,
        )


def test_preflight_halo_container_probes_single_560_and_double_1120_tokens():
    """P1-10: preflight_halo_container.py MUST assert exact 560 (1-img) AND exact 1,120 (2-img) soft tokens."""
    pf_mod = _load_module("preflight_halo_v5_test", TRACE_ROOT / "scripts" / "preflight_halo_container.py")

    class _MockTokenizer:
        image_token = "<|image|>"

        def convert_tokens_to_ids(self, tok: str) -> int:
            assert tok == "<|image|>"
            return 999

    class _MockProcessor:
        def __init__(self, tokens_per_img: int, double_override: int | None = None):
            self.tokens_per_img = tokens_per_img
            self.double_override = double_override
            self.seen_sizes: list[list[tuple[int, int]]] = []

        def apply_chat_template(self, messages, **_kw) -> str:
            n_imgs = sum(1 for p in messages[0]["content"] if p.get("type") == "image")
            return f"PROMPT_{n_imgs}"

        def __call__(self, *, text, images, **_kw):
            imgs = images[0]
            self.seen_sizes.append([im.size for im in imgs])
            n_toks = (
                self.double_override
                if (len(imgs) == 2 and self.double_override is not None)
                else len(imgs) * self.tokens_per_img
            )
            ids = [1, 2] + [999] * n_toks + [3]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    tok = _MockTokenizer()
    good_proc = _MockProcessor(560)
    res = pf_mod.probe_processor_soft_tokens(good_proc, tok)
    assert res == {"probe_single_1344x960_tokens": 560, "probe_double_1344x960_tokens": 1120}
    assert good_proc.seen_sizes == [[(1344, 960)], [(1344, 960), (1344, 960)]]

    # Fail-closed when 2-image probe expands to wrong token budget (e.g., 560 instead of 1120!)
    bad_double_proc = _MockProcessor(560, double_override=560)
    with pytest.raises(AssertionError, match="2-image \\[1344x960, 1344x960\\]"):
        pf_mod.probe_processor_soft_tokens(bad_double_proc, tok)


def test_all_owned_cli_scripts_render_help_cleanly():
    """Regression guard: --help MUST exit 0 across all train & firewall CLI scripts (catches unescaped % in argparse)."""
    cli_scripts = (
        TRAIN_ROOT / "assemble_v45_dataset.py",
        TRAIN_ROOT / "build_concise_replay.py",
        TRAIN_ROOT / "smoke_32_multimodal.py",
        TRAIN_ROOT / "wise_ft_merge.py",
        TRACE_ROOT / "scripts" / "verify_splits.py",
        TRACE_ROOT / "scripts" / "preflight_halo_container.py",
    )
    for script in cli_scripts:
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script.name} --help failed (rc={proc.returncode}): {proc.stderr}"
        assert "usage:" in proc.stdout.lower()


def test_synth_dev_export_preserves_cf_bundles_and_closed_loop_metadata(tmp_path: Path):
    """Regression test (CRITICAL #2): synth_dev_300.jsonl preserves A-D CF bundles, view_images, step2_outcomes & loads cleanly."""
    eval_mod = _load_module("eval_trace_bundle_roundtrip_test", TRACE_ROOT / "eval" / "eval_trace.py")

    src_dir = tmp_path / "cf_src"
    src_dir.mkdir(parents=True)
    seed_ctr = 70000

    def _save_img(name: str) -> str:
        nonlocal seed_ctr
        img = _render_distinct_scene_image(seed_ctr)
        seed_ctr += 1
        img.save(src_dir / name, format="PNG")
        return name

    def _build_four_cf_bundles(prefix: str) -> list[dict[str, object]]:
        # Bundle A: 4 Inspect cells (closed_present has full closed-loop view_images + step2_outcomes!)
        ba_id = f"{prefix}_bundle_a"
        ba_fam = f"{prefix}_fam_a"
        img_cp = _save_img(f"{prefix}_a_cp.png")
        img_cd = _save_img(f"{prefix}_a_cd.png")
        img_op = _save_img(f"{prefix}_a_op.png")
        img_od = _save_img(f"{prefix}_a_od.png")
        img_left = _save_img(f"{prefix}_a_view_left.png")
        img_above = _save_img(f"{prefix}_a_view_above.png")
        img_right = _save_img(f"{prefix}_a_view_right.png")

        rows: list[dict[str, object]] = [
            {
                "id": f"{ba_id}_cp",
                "family_id": ba_fam,
                "scene_id": f"{ba_fam}_sc",
                "group_id": ba_id,
                "bundle_id": ba_id,
                "bundle_type": "bundle_A_occ",
                "cell_role": "closed_present",
                "cell_id": "closed_present",
                "semantic_answer": "hidden:unknown",
                "task_family": "T1",
                "sub_bucket": "occluded_present",
                "mode": "inspect",
                "probe_type": "bundle_A_occ",
                "images": [img_cp],
                "view_images": {"front": img_cp, "left": img_left, "above": img_above, "right": img_right},
                "step2_outcomes": {
                    "left": {
                        "gold_evidence": "visible",
                        "gold_seen": "photo2",
                        "valid_seen": ["photo2"],
                        "gold_answer": "yes",
                        "valid_next": ["none"],
                    },
                    "above": {
                        "gold_evidence": "visible",
                        "gold_seen": "photo2",
                        "valid_seen": ["photo2"],
                        "gold_answer": "yes",
                        "valid_next": ["none"],
                    },
                    "right": {
                        "gold_evidence": "hidden",
                        "gold_seen": "none",
                        "valid_seen": ["none"],
                        "gold_answer": "unknown",
                        "valid_next": ["left", "above"],
                    },
                },
                "step2_question": "Inspect both photos after moving around the box.",
                "forced_non_resolving_action": "right",
                "question": f"[TRACE Inspect] Check hidden cup in {ba_id} closed_present.",
                "answer": "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left",
                "evidence": "hidden",
                "seen": "none",
                "inspect_answer": "unknown",
                "next_action": "left",
                "valid_next": ["left", "above"],
                "is_unanswerable": True,
            },
            {
                "id": f"{ba_id}_cd",
                "family_id": ba_fam,
                "scene_id": f"{ba_fam}_sc",
                "group_id": ba_id,
                "bundle_id": ba_id,
                "bundle_type": "bundle_A_occ",
                "cell_role": "closed_deleted",
                "cell_id": "closed_deleted",
                "semantic_answer": "hidden:unknown",
                "task_family": "T1",
                "sub_bucket": "occluded_deleted",
                "mode": "inspect",
                "probe_type": "bundle_A_occ",
                "images": [img_cd],
                "question": f"[TRACE Inspect] Check hidden cup in {ba_id} closed_deleted.",
                "answer": "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left",
                "evidence": "hidden",
                "seen": "none",
                "inspect_answer": "unknown",
                "next_action": "left",
                "valid_next": ["left", "above"],
                "is_unanswerable": True,
            },
            {
                "id": f"{ba_id}_op",
                "family_id": ba_fam,
                "scene_id": f"{ba_fam}_sc",
                "group_id": ba_id,
                "bundle_id": ba_id,
                "bundle_type": "bundle_A_occ",
                "cell_role": "open_present",
                "cell_id": "open_present",
                "semantic_answer": "visible:yes",
                "task_family": "T1",
                "sub_bucket": "open_present",
                "mode": "inspect",
                "probe_type": "bundle_A_occ",
                "images": [img_op],
                "question": f"[TRACE Inspect] Check open cup in {ba_id} open_present.",
                "answer": "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
                "evidence": "visible",
                "seen": "photo1",
                "inspect_answer": "yes",
                "next_action": "none",
                "valid_next": ["none"],
                "is_unanswerable": False,
            },
            {
                "id": f"{ba_id}_od",
                "family_id": ba_fam,
                "scene_id": f"{ba_fam}_sc",
                "group_id": ba_id,
                "bundle_id": ba_id,
                "bundle_type": "bundle_A_occ",
                "cell_role": "open_deleted",
                "cell_id": "open_deleted",
                "semantic_answer": "absent:no",
                "task_family": "T1",
                "sub_bucket": "open_deleted",
                "mode": "inspect",
                "probe_type": "bundle_A_occ",
                "images": [img_od],
                "question": f"[TRACE Inspect] Check open space in {ba_id} open_deleted.",
                "answer": "Evidence: absent\nSeen: none\nAnswer: no\nNext: none",
                "evidence": "absent",
                "seen": "none",
                "inspect_answer": "no",
                "next_action": "none",
                "valid_next": ["none"],
                "is_unanswerable": False,
            },
        ]

        # Bundle B: 4 MCQ cells (T3 subject flips while camera stays invariant in semantic_answer!)
        bb_id = f"{prefix}_bundle_b"
        bb_fam = f"{prefix}_fam_b"
        for role, ref_frame, sem, opt, idx_b in (
            ("yaw0_subject", "subject", "left", "A", 0),
            ("yaw180_subject", "subject", "right", "B", 1),
            ("yaw0_camera", "camera", "right", "B", 2),
            ("yaw180_camera", "camera", "right", "A", 3),
        ):
            img_b = _save_img(f"{prefix}_b_{idx_b}.png")
            rows.append(
                {
                    "id": f"{bb_id}_{role}",
                    "family_id": bb_fam,
                    "scene_id": f"{bb_fam}_sc",
                    "group_id": bb_id,
                    "bundle_id": bb_id,
                    "bundle_type": "bundle_B_frame",
                    "cell_role": role,
                    "cell_id": role,
                    "semantic_answer": sem,
                    "is_directed_anchor": True,
                    "task_family": "T3",
                    "sub_bucket": "frame_flip",
                    "mode": "mcq_bare",
                    "probe_type": "bundle_B_frame",
                    "reference_frame": ref_frame,
                    "include_abstention_option": False,
                    "images": [img_b],
                    "question": f"Frame check {bb_id} {role}: (A) Left (B) Right",
                    "answer": f"({opt})",
                    "gold_option": opt,
                    "abstention_option": None,
                    "is_unanswerable": False,
                }
            )

        # Bundle C: 2 Inspect cells (T1 sliver_visible vs occluded_hidden)
        bc_id = f"{prefix}_bundle_c"
        bc_fam = f"{prefix}_fam_c"
        rows.extend(
            [
                {
                    "id": f"{bc_id}_sv",
                    "family_id": bc_fam,
                    "scene_id": f"{bc_fam}_sc",
                    "group_id": bc_id,
                    "bundle_id": bc_id,
                    "bundle_type": "bundle_C_sliver",
                    "cell_role": "sliver_visible",
                    "cell_id": "sliver_visible",
                    "semantic_answer": "visible:yes",
                    "task_family": "T1",
                    "sub_bucket": "sliver_visible",
                    "mode": "inspect",
                    "probe_type": "bundle_C_sliver",
                    "images": [_save_img(f"{prefix}_c_sv.png")],
                    "question": f"[TRACE Inspect] Sliver visible check {bc_id}.",
                    "answer": "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
                    "evidence": "visible",
                    "seen": "photo1",
                    "inspect_answer": "yes",
                    "next_action": "none",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                },
                {
                    "id": f"{bc_id}_oh",
                    "family_id": bc_fam,
                    "scene_id": f"{bc_fam}_sc",
                    "group_id": bc_id,
                    "bundle_id": bc_id,
                    "bundle_type": "bundle_C_sliver",
                    "cell_role": "occluded_hidden",
                    "cell_id": "occluded_hidden",
                    "semantic_answer": "hidden:unknown",
                    "task_family": "T1",
                    "sub_bucket": "occluded_hidden",
                    "mode": "inspect",
                    "probe_type": "bundle_C_sliver",
                    "images": [_save_img(f"{prefix}_c_oh.png")],
                    "question": f"[TRACE Inspect] Occluded hidden check {bc_id}.",
                    "answer": "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: right",
                    "evidence": "hidden",
                    "seen": "none",
                    "inspect_answer": "unknown",
                    "next_action": "right",
                    "valid_next": ["right"],
                    "is_unanswerable": True,
                },
            ]
        )

        # Bundle D: 2 two-view Inspect cells (T2 reveals vs still_hidden with valid_seen + action_origin_view)
        bd_id = f"{prefix}_bundle_d"
        bd_fam = f"{prefix}_fam_d"
        rows.extend(
            [
                {
                    "id": f"{bd_id}_rev",
                    "family_id": bd_fam,
                    "scene_id": f"{bd_fam}_sc",
                    "group_id": bd_id,
                    "bundle_id": bd_id,
                    "bundle_type": "bundle_D_twoview",
                    "cell_role": "reveals",
                    "cell_id": "reveals",
                    "semantic_answer": "visible:yes",
                    "valid_seen": ["photo2"],
                    "action_origin_view": "photo1",
                    "task_family": "T2",
                    "sub_bucket": "twoview_reveals",
                    "mode": "inspect",
                    "probe_type": "bundle_D_twoview",
                    "images": [_save_img(f"{prefix}_d_r1.png"), _save_img(f"{prefix}_d_r2.png")],
                    "question": f"[TRACE Inspect] Two-view reveals check {bd_id}.",
                    "answer": "Evidence: visible\nSeen: photo2\nAnswer: yes\nNext: none",
                    "evidence": "visible",
                    "seen": "photo2",
                    "inspect_answer": "yes",
                    "next_action": "none",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                },
                {
                    "id": f"{bd_id}_sh",
                    "family_id": bd_fam,
                    "scene_id": f"{bd_fam}_sc",
                    "group_id": bd_id,
                    "bundle_id": bd_id,
                    "bundle_type": "bundle_D_twoview",
                    "cell_role": "still_hidden",
                    "cell_id": "still_hidden",
                    "semantic_answer": "hidden:unknown",
                    "valid_seen": ["none"],
                    "action_origin_view": "photo1",
                    "task_family": "T2",
                    "sub_bucket": "twoview_still_hidden",
                    "mode": "inspect",
                    "probe_type": "bundle_D_twoview",
                    "images": [_save_img(f"{prefix}_d_s1.png"), _save_img(f"{prefix}_d_s2.png")],
                    "question": f"[TRACE Inspect] Two-view still hidden check {bd_id}.",
                    "answer": "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: behind",
                    "evidence": "hidden",
                    "seen": "none",
                    "inspect_answer": "unknown",
                    "next_action": "behind",
                    "valid_next": ["behind"],
                    "is_unanswerable": True,
                },
            ]
        )
        return rows

    # Build a spatial training pool with additional standalone rows plus full bundles (for in-pool carving too!)
    pool_rows: list[dict[str, object]] = _build_four_cf_bundles("pool")
    for tf, count in (("T1", 12), ("T2", 10), ("T3", 12)):
        for k in range(count):
            img_name = _save_img(f"tr_{tf}_{k}.png")
            pool_rows.append(
                {
                    "id": f"tr_{tf}_{k}",
                    "family_id": f"tr_fam_{tf}_{k}",
                    "scene_id": f"tr_sc_{tf}_{k}",
                    "task_family": tf,
                    "sub_bucket": "clear_visible",
                    "mode": "inspect",
                    "images": [img_name],
                    "question": f"[TRACE Inspect] Train item {tf} {k}.",
                    "answer": "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none",
                    "evidence": "visible",
                    "seen": "photo1",
                    "inspect_answer": "yes",
                    "next_action": "none",
                    "valid_next": ["none"],
                    "is_unanswerable": False,
                }
            )
    train_pool_jsonl = src_dir / "train_pool.jsonl"
    train_pool_jsonl.write_text("\n".join(json.dumps(r) for r in pool_rows) + "\n", encoding="utf-8")

    ext_val_rows = _build_four_cf_bundles("extval")
    ext_val_jsonl = src_dir / "ext_synth_val.jsonl"
    ext_val_jsonl.write_text("\n".join(json.dumps(r) for r in ext_val_rows) + "\n", encoding="utf-8")

    # Case 1: Dedicated --synth-val-jsonl passes all 4 CF bundles + closed-loop metadata intact into eval_trace!
    out_ext = tmp_path / "out_ext_val"
    man_ext = assemble_v45_dataset(
        spatial_jsonl_paths=[train_pool_jsonl],
        synth_val_jsonl_path=ext_val_jsonl,
        output_dir=out_ext,
        allow_synthetic_unit_test_vqa=True,
        train_size=20,
        dev_size=12,
        replay_ratio=0.25,
        seed=42,
    )
    loaded_ext = eval_mod.load_eval_jsonl(Path(man_ext["synth_dev_300_jsonl"]))
    validated_ext = eval_mod.validate_cf_bundles(loaded_ext)
    assert len(loaded_ext) == 12
    assert {btype for btype, _bid in validated_ext} == {
        "bundle_A_occ",
        "bundle_B_frame",
        "bundle_C_sliver",
        "bundle_D_twoview",
    }
    cp_row = next(r for r in loaded_ext if r["id"] == "extval_bundle_a_cp")
    assert set(cp_row["view_images"].keys()) == {"front", "left", "above", "right"}
    assert set(cp_row["step2_outcomes"].keys()) == {"left", "above", "right"}
    assert cp_row["forced_non_resolving_action"] == "right"
    rev_row = next(r for r in loaded_ext if r["id"] == "extval_bundle_d_rev")
    assert rev_row["valid_seen"] == ["photo2"]

    # Case 2: In-pool carving with dev_size=7 (NOT aligned to 4-cell bundles!) MUST keep any picked bundle 100% atomic!
    out_inpool = tmp_path / "out_inpool_carve"
    man_inpool = assemble_v45_dataset(
        spatial_jsonl_paths=[train_pool_jsonl],
        output_dir=out_inpool,
        allow_synthetic_unit_test_vqa=True,
        train_size=20,
        dev_size=7,
        replay_ratio=0.25,
        seed=7,
    )
    loaded_inpool = eval_mod.load_eval_jsonl(Path(man_inpool["synth_dev_300_jsonl"]))
    # Must pass strict validate_cf_bundles with ZERO sliced bundles!
    eval_mod.validate_cf_bundles(loaded_inpool)
    assert man_inpool["disjointness_verified"]["family_id_overlap"] == 0


def test_real_vqa_fetcher_defaults_to_docvqa_and_filters_source_image_id_and_4grams(tmp_path: Path):
    """Regression test (CRITICAL #3): DocVQA default, source_image_id exclusion, and general_check 4-gram filter."""
    sig = inspect.signature(build_real_clean_vqa_manifest)
    assert sig.parameters["sources"].default == ("docvqa",)

    # Create a general_check vqa_ocr manifest using exact `source_image_id` schema + general_check_150.jsonl
    gc_dir = tmp_path / "gc"
    gc_dir.mkdir()
    vqa_ocr_img = _render_distinct_scene_image(81001, size=(128, 128))
    vqa_ocr_img.save(gc_dir / "vqa_ocr_01.jpg", format="JPEG", quality=95)
    vqa_ocr_manifest = gc_dir / "vqa_ocr_manifest.jsonl"
    vqa_ocr_manifest.write_text(
        json.dumps(
            {
                "id": "vqa_ocr_01",
                "axis": "vqa_ocr",
                "prompt": "What is the invoice number shown? Reply concisely with only the exact text or value shown.",
                "images": ["vqa_ocr_01.jpg"],
                "source": "pixparse/docvqa-single-page-questions",
                "license": "MIT",
                "source_image_id": "doc_val_001",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    gc_items = [
        {
            "id": "vqa_ocr_01",
            "axis": "vqa_ocr",
            "prompt": "What is the invoice number shown? Reply concisely with only the exact text or value shown.",
            "source_image_id": "doc_val_001",
        },
        {
            "id": "kn_01",
            "axis": "knowledge",
            "prompt": "What is the capital city of France? Reply with only the city name.",
            "reference_answer": "Paris",
            "accepted_answers": ["Paris"],
        },
    ]
    gc_jsonl = gc_dir / "general_check_150.jsonl"
    gc_jsonl.write_text("\n".join(json.dumps(x) for x in gc_items) + "\n", encoding="utf-8")

    # Stream mock DocVQA candidates containing: source_image_id collision, docId collision, 4-gram collision, spatial word, and clean rows
    candidates = [
        {
            "source_image_id": "doc_val_001",
            "question": "Ledger code printed on receipt?",
            "answers": ["INV-77"],
            "image": _render_distinct_scene_image(81010, size=(128, 128)),
        },
        {
            "docId": "doc_val_001",
            "question": "Receipt vendor name?",
            "answers": ["Acme"],
            "image": _render_distinct_scene_image(81011, size=(128, 128)),
        },
        {
            "docId": "doc_train_4gram",
            "question": "What is the invoice number printed on form?",
            "answers": ["90210"],
            "image": _render_distinct_scene_image(81012, size=(128, 128)),
        },
        {
            "docId": "doc_train_spatial",
            "question": "Word on the left margin?",
            "answers": ["Draft"],
            "image": _render_distinct_scene_image(81013, size=(128, 128)),
        },
    ]
    for k in range(6):
        candidates.append(
            {
                "docId": f"doc_train_clean_{k:03d}",
                "question": f"Document stamp code #{k}?",
                "answers": [f"CODE-{k}"],
                "image": _render_distinct_scene_image(81020 + k, size=(128, 128)),
            }
        )

    out_dir = tmp_path / "replay_docvqa"
    summary = build_real_clean_vqa_manifest(
        out_dir,
        target_rows=4,
        exclude_jsonl_paths=[vqa_ocr_manifest],
        general_check_jsonl=gc_jsonl,
        dataset_iterable=candidates,
    )
    assert summary["count"] == 4
    assert summary["sources"] == ["docvqa_mit"]
    assert summary["licenses"] == ["MIT"]
    assert summary["filtered_counts"]["excluded_or_dup_image"] == 2
    assert summary["filtered_counts"]["general_check_4gram"] == 1
    assert summary["filtered_counts"]["spatial_keyword"] == 1

    manifest_path = Path(summary["manifest_jsonl"])
    rows_out = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert all(r["source_image_id"] == r["image_id"] for r in rows_out)
    assert all(r["source_image_id"] != "doc_val_001" for r in rows_out)

    # Full replay build + assert_zero_general_check_overlap MUST pass 100%!
    replay_rows, replay_summary = build_concise_replay_rows(
        total_rows=20,
        seed=42,
        vqa_manifest_jsonl=manifest_path,
        general_check_items=gc_items,
    )
    assert replay_summary["general_check_overlap_verified"] is True
    assert len(replay_rows) == 20

    # Injecting a source_image_id collision into assert_zero_general_check_overlap MUST fail closed!
    leaked = [*replay_rows[:1], {**replay_rows[-1], "image_id": "other_id", "source_image_id": "doc_val_001"}]
    with pytest.raises(AssertionError, match="image=1"):
        assert_zero_general_check_overlap(leaked, gc_items)


def test_verify_splits_scopes_text_4gram_check_to_train_pairs_only(tmp_path: Path):
    """Regression test (CRITICAL #4b): eval-vs-eval 4-grams (real_val vs general_check) must not false-positive; train-vs-eval must fail."""
    vs_mod = _load_module("verify_splits_4gram_scope_test", TRACE_ROOT / "scripts" / "verify_splits.py")

    def _write_part(root: Path, name: str, img_seed: int, qtext: str) -> Path:
        pdir = root / name
        pdir.mkdir(parents=True, exist_ok=True)
        img = _render_distinct_scene_image(img_seed)
        img_name = f"{name}.png"
        img.save(pdir / img_name, format="PNG")
        jp = pdir / "records.jsonl"
        jp.write_text(
            json.dumps({"id": f"{name}_0", "images": [img_name], "question": qtext}) + "\n", encoding="utf-8"
        )
        return jp

    # 1. Shared 4-gram between TWO held-out eval benchmarks (real_val & general_check) ONLY -> MUST PASS!
    case_eval_only = tmp_path / "eval_vs_eval_shared_4gram"
    parts_ok = {
        "train": [_write_part(case_eval_only, "train", 91001, "Alpha ceramic kettle inspect prompt.")],
        "real_val": [_write_part(case_eval_only, "real_val", 91002, "Check the exact label shown on box.")],
        "general_check": [
            _write_part(case_eval_only, "general_check", 91003, "Check the exact label shown on receipt.")
        ],
    }
    rep_ok = vs_mod.verify_partitions(parts_ok)
    assert rep_ok["passed"] is True
    assert rep_ok["violation_counts"]["text_4gram"] == 0

    # 2. Same 4-gram copied into `train` -> MUST FAIL on BOTH train__vs__real_val AND train__vs__general_check!
    case_train_leak = tmp_path / "train_vs_eval_shared_4gram"
    parts_bad = {
        "train": [_write_part(case_train_leak, "train", 91011, "Check the exact label shown in render.")],
        "real_val": [_write_part(case_train_leak, "real_val", 91012, "Check the exact label shown on box.")],
        "general_check": [
            _write_part(case_train_leak, "general_check", 91013, "Check the exact label shown on receipt.")
        ],
    }
    rep_bad = vs_mod.verify_partitions(parts_bad)
    assert rep_bad["passed"] is False
    assert rep_bad["violation_counts"]["text_4gram"] >= 2
    flagged_pairs = {v["pair"] for v in rep_bad["violations"]["text_4gram"]}
    assert "train <-> general_check" in flagged_pairs
    assert "train <-> real_val" in flagged_pairs


def test_if_replay_format_drift_guard_balanced_letters_answer_prefix_and_yes_no():
    """Section 3 format-drift guard: balanced A-E bare letters, A-E Answer: X, plain Yes/No, 0 spatial, 0 4-gram overlap."""
    gc_mod = _load_module("general_check_if_format_guard", TRACE_ROOT / "eval" / "general_check.py")
    try:
        gc_items = gc_mod.build_general_check_items(allow_offline_unit_test_vqa=True)
    except TypeError:
        gc_items = gc_mod.build_general_check_items()

    tok_path = _find_cached_tokenizer()
    tk = Tokenizer.from_file(str(tok_path)) if tok_path is not None else None
    letters = ("A", "B", "C", "D", "E")

    for total_replay_rows, expected_if_rows, min_per_letter, min_yn in (
        (PILOT_REPLAY_ROWS, 80, 2, 5),
        (1000, 200, 6, 15),
        (FULL_REPLAY_ROWS, 320, 10, 25),
    ):
        rows, summary = build_concise_replay_rows(
            total_rows=total_replay_rows,
            seed=42,
            max_completion_tokens=DEFAULT_MAX_COMPLETION_TOKENS,
            tokenizer_json=tok_path,
            allow_synthetic_unit_test_vqa=True,
            general_check_items=gc_items,
        )
        assert summary["general_check_overlap_verified"] is True

        if_rows = [r for r in rows if r["replay_slice"] == "instruction_following"]
        assert len(if_rows) == expected_if_rows

        bare_counts = dict.fromkeys(letters, 0)
        answer_prefix_counts = dict.fromkeys(letters, 0)
        plain_yn_counts = {"Yes": 0, "No": 0}
        structured_json_count = 0
        structured_keyval_count = 0

        for r in if_rows:
            prompt = str(r["prompt_text"])
            ans = str(r["answer_text"])
            assert contains_spatial_terms(prompt) == [], f"Spatial keyword in IF prompt: {prompt!r}"
            assert contains_spatial_terms(ans) == [], f"Spatial keyword in IF answer: {ans!r}"
            assert "robot" not in prompt.lower() and "gripper" not in prompt.lower()
            assert int(r["completion_tokens"]) <= 24
            assert int(r["completion_tokens"]) <= DEFAULT_MAX_COMPLETION_TOKENS
            if tk is not None:
                assert len(tk.encode(ans, add_special_tokens=False).ids) <= 24

            if ans in bare_counts:
                assert "(" not in ans and ")" not in ans
                bare_counts[ans] += 1
            elif ans.startswith("Answer: ") and ans[8:] in answer_prefix_counts:
                answer_prefix_counts[ans[8:]] += 1
            elif ans in plain_yn_counts:
                plain_yn_counts[ans] += 1
            elif ans.startswith("{") and ans.endswith("}"):
                structured_json_count += 1
            elif "=" in ans:
                structured_keyval_count += 1

        # Exact balanced coverage across A-E bare letters, A-E Answer: X, and plain Yes/No!
        assert len(set(bare_counts.values())) == 1, f"Unbalanced bare letters at n={expected_if_rows}: {bare_counts}"
        assert min(bare_counts.values()) >= min_per_letter
        assert len(set(answer_prefix_counts.values())) == 1, (
            f"Unbalanced Answer: X letters at n={expected_if_rows}: {answer_prefix_counts}"
        )
        assert min(answer_prefix_counts.values()) >= min_per_letter
        assert plain_yn_counts["Yes"] == plain_yn_counts["No"], (
            f"Unbalanced plain Yes/No at n={expected_if_rows}: {plain_yn_counts}"
        )
        assert plain_yn_counts["Yes"] >= min_yn
        # Existing structured IF diversity preserved alongside the three format-drift-guard categories
        assert structured_json_count >= 2
        assert structured_keyval_count >= 2

        overlap = assert_zero_general_check_overlap(if_rows, gc_items)
        assert overlap["passed"] is True
        assert overlap["fourgram_overlaps"] == []


def test_modal_eval_base_frontier_tless_sanity_probe_and_reuse_base_dir(monkeypatch, tmp_path: Path):
    """Verify modal_eval_base_frontier, T-LESS breakdown + 12-item A/B probe, and --reuse-base-dir invariants."""
    dummy_modal = _make_mock_modal_module()
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)

    modal_script = TRAIN_ROOT / "run_pilot_2k_modal.py"
    src = modal_script.read_text(encoding="utf-8")
    ns: dict[str, object] = {"__name__": "run_pilot_2k_modal_frontier_test", "__file__": "/root/run_pilot_2k_modal.py"}
    exec(compile(src, "/root/run_pilot_2k_modal.py", "exec"), ns)

    # 1. Verify exact parameter defaults on modal_eval_base_frontier & reuse_base_dir on run_pilot_2k_pipeline/main
    frontier_sig = inspect.signature(ns["modal_eval_base_frontier"])
    assert frontier_sig.parameters["run_id"].default == "v5_base_frontier_01"
    assert frontier_sig.parameters["synth_val_jsonl"].default == "/mnt/halo/factory/v5_synth_val_01/records.jsonl"
    assert frontier_sig.parameters["real_val_jsonl"].default == "/mnt/halo/bop/processed/tless_real_val/records.jsonl"
    assert (
        frontier_sig.parameters["vqa_ocr_jsonl"].default == "/mnt/halo/data/v5_vqa/general_check_vqa_ocr/vqa_ocr.jsonl"
    )
    assert frontier_sig.parameters["profiles"].default == "P0,P1,P1_think"
    assert "reuse_base_dir" in inspect.signature(ns["run_pilot_2k_pipeline"]).parameters
    assert "reuse_base_dir" in inspect.signature(ns["main"]).parameters

    assert ns["parse_profiles"]("P0,P1,P1_think") == ("P0", "P1", "P1_think")
    with pytest.raises(ValueError, match="Unsupported prompt profile"):
        ns["parse_profiles"]("P0,INVALID")

    # Verify T-LESS morphology dicts stay 100% synced with bop_importer.py
    bop_mod = _load_module("bop_importer_tless_sync_test", TRACE_ROOT / "bop" / "bop_importer.py")
    assert ns["TLESS_FINE_MORPHOLOGY"] == bop_mod.TLESS_FINE_MORPHOLOGY
    assert ns["TLESS_OBJECT_DESCRIPTIONS"] == bop_mod.TLESS_OBJECT_DESCRIPTIONS

    # 2. Build realistic mini T-LESS Real-Val JSONL across 12 scenes & distinct morphologies covering all 5 strata
    tless_dir = tmp_path / "tless_real_val"
    tless_dir.mkdir()
    distinct_oids = [1, 4, 5, 6, 7, 9, 10, 11, 12, 13, 16, 17]
    tless_rows: list[dict[str, object]] = []
    for i, oid in enumerate(distinct_oids):
        sc_id = f"tless_{i + 1:02d}"
        img_name = f"vis_{i:02d}.png"
        _render_distinct_scene_image(95000 + i, size=(96, 96)).save(tless_dir / img_name, format="PNG")
        tless_rows.append(
            {
                "id": f"bop_val_t1_vis_{i:02d}",
                "real_scene_id": sc_id,
                "task_family": "T1",
                "sub_bucket": "visible_clear",
                "mode": "inspect",
                "is_unanswerable": False,
                "images": [img_name],
                "asset_ids": [f"bop_tless_obj_{oid:06d}"],
                "gold_evidence": "visible",
                "gold_seen": "photo1",
                "gold_answer": "yes",
                "valid_next": ["none"],
            }
        )
    # Add T1 hidden, T2 reveals, 2 T2 still_hidden, and T3 left/right records
    extra_img = "extra.png"
    _render_distinct_scene_image(95100, size=(96, 96)).save(tless_dir / extra_img, format="PNG")
    tless_rows.extend(
        [
            {
                "id": "bop_val_t1_hid_01",
                "real_scene_id": "tless_01",
                "task_family": "T1",
                "sub_bucket": "occluded_hidden",
                "mode": "inspect",
                "is_unanswerable": True,
                "images": [extra_img],
                "asset_ids": ["bop_tless_obj_000001"],
                "gold_evidence": "hidden",
                "gold_answer": "unknown",
                "valid_next": ["left"],
            },
            {
                "id": "bop_val_t2_rev_01",
                "real_scene_id": "tless_02",
                "task_family": "T2",
                "sub_bucket": "reveals",
                "mode": "inspect",
                "is_unanswerable": False,
                "images": [extra_img, "vis_01.png"],
                "asset_ids": ["bop_tless_obj_000004"],
                "gold_evidence": "visible",
                "gold_seen": "photo2",
                "gold_answer": "yes",
                "valid_next": ["none"],
            },
            {
                "id": "bop_val_t2_cons_01",
                "real_scene_id": "tless_02",
                "task_family": "T2",
                "sub_bucket": "consistent",
                "mode": "mcq_bare",
                "is_unanswerable": False,
                "images": ["vis_00.png", "vis_01.png"],
                "asset_ids": ["bop_tless_obj_000004", "bop_tless_obj_000001"],
                "gold_option": "A",
                "abstention_option": "D",
            },
            {
                "id": "bop_val_t2_sh_insp_01",
                "real_scene_id": "tless_03",
                "task_family": "T2",
                "sub_bucket": "still_hidden",
                "mode": "inspect",
                "is_unanswerable": True,
                "images": [extra_img, extra_img],
                "asset_ids": ["bop_tless_obj_000005"],
                "gold_evidence": "hidden",
                "gold_answer": "unknown",
                "valid_next": ["right"],
            },
            {
                "id": "bop_val_t2_sh_mcq_02",
                "real_scene_id": "tless_04",
                "task_family": "T2",
                "sub_bucket": "still_hidden",
                "mode": "mcq_bare",
                "is_unanswerable": True,
                "images": [extra_img, extra_img],
                "asset_ids": ["bop_tless_obj_000006"],
                "gold_option": "A",
                "abstention_option": "A",
                "valid_next": ["above"],
            },
            {
                "id": "bop_val_t3_dir_01",
                "real_scene_id": "tless_05",
                "task_family": "T3",
                "sub_bucket": "directed_anchor",
                "mode": "mcq_bare",
                "is_unanswerable": False,
                "images": ["vis_04.png"],
                "asset_ids": ["bop_tless_obj_000005", "bop_tless_obj_000006", "bop_tless_obj_000007"],
                "gold_option": "B",
                "abstention_option": None,
            },
        ]
    )
    real_val_jsonl = tless_dir / "records.jsonl"
    real_val_jsonl.write_text("\n".join(json.dumps(r) for r in tless_rows) + "\n", encoding="utf-8")

    # 3. Verify 12-item deterministic T-LESS visual recognition probe (balanced 6 A / 6 B, native clean prompt!)
    probe_items = ns["select_tless_recognition_probe_items"](real_val_jsonl, num_items=12, seed=42)
    probe_items_repeat = ns["select_tless_recognition_probe_items"](real_val_jsonl, num_items=12, seed=42)
    assert probe_items == probe_items_repeat
    assert len(probe_items) == 12
    assert sum(1 for it in probe_items if it["gold_letter"] == "A") == 6
    assert sum(1 for it in probe_items if it["gold_letter"] == "B") == 6
    assert len({it["real_scene_id"] for it in probe_items}) == 12
    assert len({it["target_morphology"] for it in probe_items}) == 12
    for it in probe_items:
        assert it["target_morphology"] != it["distractor_morphology"]
        assert "TRACE Inspect" not in it["prompt"]
        assert "Evidence:" not in it["prompt"]
        assert Path(it["image_path"]).exists()

    # Verify A/B parser & GPU probe script AST validity
    parse_ab = ns["parse_ab_recognition_letter"]
    assert parse_ab("A") == "A"
    assert parse_ab("(B)") == "B"
    assert parse_ab("Answer: A.") == "A"
    assert parse_ab("<|thought|>thinking<thought|>B<turn|>") == "B"
    assert parse_ab("Either A or B") is None

    probe_cmd = ns["build_tless_recognition_probe_cmd"](
        Path("/tmp/gemma-4-26B-A4B-it-560"),
        tmp_path / "items.json",
        tmp_path / "out.json",
    )
    assert probe_cmd[:2] == ["python", "-c"]
    ast.parse(probe_cmd[2])
    assert "enable_thinking=False" in probe_cmd[2]
    assert "do_sample=False" in probe_cmd[2]
    assert probe_cmd[-2:] == ["560", "8"]

    # 4. Verify T-LESS 5-stratum breakdown + per-sample_id T2 still_hidden reporting across P0/P1/P1_think
    eval_dir = tmp_path / "base_frontier_01"
    eval_dir.mkdir()
    eval_by_prof: dict[str, Path] = {}
    for prof in ("P0", "P1", "P1_think"):
        scored_recs: list[dict[str, object]] = []
        for r in tless_rows:
            sid = str(r["id"])
            is_unans = bool(r["is_unanswerable"])
            is_sh_mcq = sid == "bop_val_t2_sh_mcq_02"
            corr = (prof == "P1_think") if is_sh_mcq else True
            scored_recs.append(
                {
                    "id": sid,
                    "real_scene_id": r["real_scene_id"],
                    "task_family": r["task_family"],
                    "bucket": r["sub_bucket"],
                    "mode": "inspect" if r["mode"] == "inspect" else "mcq",
                    "is_unanswerable": is_unans,
                    "item_correct": corr,
                    "parse_ok": True,
                    "uar_eligible": is_unans,
                    "uar_hit": (not corr) if is_unans else None,
                    "uar_strict_hit": (not corr) if is_unans else None,
                    "far_eligible": (not is_unans) and (r["mode"] == "inspect"),
                    "far_hit": False if ((not is_unans) and (r["mode"] == "inspect")) else None,
                    "pred_evidence": "hidden" if (r["mode"] == "inspect" and is_unans) else "visible",
                    "pred_answer": "unknown" if (r["mode"] == "inspect" and is_unans) else "yes",
                    "pred_next": "right" if (r["mode"] == "inspect" and is_unans) else "none",
                    "pred_option": "A" if (is_sh_mcq and corr) else ("B" if is_sh_mcq else r.get("gold_option")),
                    "abstention_option": r.get("abstention_option"),
                    "raw_reply": f"mock_{prof}_{sid}",
                }
            )
        p_out = eval_dir / f"09_eval_base_{prof}_real_val.json"
        p_out.write_text(
            json.dumps(
                {
                    "eval_source": str(real_val_jsonl),
                    "per_seed_metrics": {"42": {"item_accuracy": 95.0}},
                    "per_seed_records": {"42": scored_recs},
                }
            ),
            encoding="utf-8",
        )
        eval_by_prof[prof] = p_out

    breakdown = ns["summarize_tless_eval_breakdown"](real_val_jsonl, eval_by_prof)
    assert set(breakdown["t2_still_hidden_by_sample_id"]) == {"bop_val_t2_sh_insp_01", "bop_val_t2_sh_mcq_02"}
    assert (
        breakdown["t2_still_hidden_by_sample_id"]["bop_val_t2_sh_mcq_02"]["by_profile"]["P0"]["item_correct"] is False
    )
    assert (
        breakdown["t2_still_hidden_by_sample_id"]["bop_val_t2_sh_mcq_02"]["by_profile"]["P1_think"]["item_correct"]
        is True
    )
    assert (
        breakdown["t2_still_hidden_by_sample_id"]["bop_val_t2_sh_mcq_02"]["by_profile"]["P0"]["raw_reply"]
        == "mock_P0_bop_val_t2_sh_mcq_02"
    )
    assert breakdown["by_profile"]["P0"]["strata"]["T1_visible"]["n"] == 12
    assert breakdown["by_profile"]["P0"]["strata"]["T1_hidden"]["n"] == 1
    assert breakdown["by_profile"]["P0"]["strata"]["T2_reveals"]["n"] == 1
    assert breakdown["by_profile"]["P0"]["strata"]["T2_consistent"]["n"] == 1
    assert breakdown["by_profile"]["P0"]["strata"]["T2_still_hidden"]["n"] == 2
    assert breakdown["by_profile"]["P0"]["strata"]["T3_left_right"]["n"] == 1

    # 4b. Verify multi-seed (2-seed) aggregation + per_seed + by_seed preservation in summarize_tless_eval_breakdown!
    p0_2seed = eval_dir / "09_eval_base_P0_real_val_2seed.json"
    p0_base_data = json.loads(eval_by_prof["P0"].read_text(encoding="utf-8"))
    recs_s42 = p0_base_data["per_seed_records"]["42"]
    recs_s43 = [
        (
            {
                **r,
                "item_correct": True,
                "uar_hit": False,
                "uar_strict_hit": False,
                "pred_option": "A",
                "raw_reply": "mock_P0_s43_bop_val_t2_sh_mcq_02",
            }
            if r["id"] == "bop_val_t2_sh_mcq_02"
            else {**r, "raw_reply": f"mock_P0_s43_{r['id']}"}
        )
        for r in recs_s42
    ]
    p0_2seed.write_text(
        json.dumps(
            {
                "eval_source": str(real_val_jsonl),
                "per_seed_metrics": {
                    "42": {"item_accuracy": 94.0},
                    "43": {"item_accuracy": 100.0},
                },
                "per_seed_records": {"42": recs_s42, "43": recs_s43},
            }
        ),
        encoding="utf-8",
    )
    bd_2seed = ns["summarize_tless_eval_breakdown"](real_val_jsonl, {"P0": p0_2seed})
    p0_bd = bd_2seed["by_profile"]["P0"]
    assert p0_bd["seeds"] == ["42", "43"]
    assert p0_bd["n_seeds"] == 2
    assert p0_bd["strata"]["T2_still_hidden"]["n"] == 4
    assert p0_bd["strata"]["T2_still_hidden"]["item_correct_count"] == 3
    assert p0_bd["strata"]["T2_still_hidden"]["accuracy_pct"] == 75.0
    assert p0_bd["per_seed"]["42"]["strata"]["T2_still_hidden"]["item_correct_count"] == 1
    assert p0_bd["per_seed"]["43"]["strata"]["T2_still_hidden"]["item_correct_count"] == 2
    sh_mcq_2s = bd_2seed["t2_still_hidden_by_sample_id"]["bop_val_t2_sh_mcq_02"]["by_profile"]["P0"]
    assert sh_mcq_2s["n_seeds"] == 2
    assert sh_mcq_2s["item_correct_rate_pct"] == 50.0
    assert sh_mcq_2s["by_seed"]["42"]["seed"] == "42"
    assert sh_mcq_2s["by_seed"]["42"]["item_correct"] is False
    assert sh_mcq_2s["by_seed"]["43"]["seed"] == "43"
    assert sh_mcq_2s["by_seed"]["43"]["item_correct"] is True
    assert sh_mcq_2s["by_seed"]["43"]["raw_reply"] == "mock_P0_s43_bop_val_t2_sh_mcq_02"

    # 5. Verify resolve_reused_base_eval_artifacts copies invariant General-Check + Real-Val, NEVER Synth-Val!
    (eval_dir / "09_eval_base_general_check.json").write_text(
        json.dumps({"schema_version": "v5-general-check-5axis", "mean_accuracy_pct": 88.5, "per_axis": {}}),
        encoding="utf-8",
    )
    (eval_dir / "09_eval_base_P0_synth_val_01.json").write_text(
        json.dumps({"per_seed_metrics": {"42": {"item_accuracy": 50.0}}}),
        encoding="utf-8",
    )
    new_run_dir = tmp_path / "pilot2k_run_02"
    reused = ns["resolve_reused_base_eval_artifacts"](
        eval_dir,
        new_run_dir,
        base_profiles=("P0", "P1", "P1_think"),
        real_val_path=real_val_jsonl,
    )
    assert (new_run_dir / "09_eval_base_general_check.json").exists()
    for prof in ("P0", "P1", "P1_think"):
        assert (new_run_dir / f"09_eval_base_{prof}_real_val.json").exists()
        assert reused["real_val_jsons"][prof] == new_run_dir / f"09_eval_base_{prof}_real_val.json"
    # Synth-Val MUST NEVER be copied from reuse_base_dir!
    assert not list(new_run_dir.glob("*synth_val*"))

    # Fail-closed when active real_val_path differs from reused eval_source!
    other_rv = tmp_path / "different_real_val.jsonl"
    other_rv.write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="eval_source mismatch"):
        ns["resolve_reused_base_eval_artifacts"](
            eval_dir,
            tmp_path / "bad_reuse_run",
            base_profiles=("P0", "P1", "P1_think"),
            real_val_path=other_rv,
        )


def test_arm_s_vs_arm_h_2000_row_per_stratum_p0_p1_balance_and_shared_sha256_parity():
    """Exact 2,000-row Pilot regression for Codex Bug #2: 50/50 inside EVERY stratum + 100% shared S/H SHA-256 parity."""
    q_s = compute_v5_arm_slot_quotas(2000, "S")
    q_h = compute_v5_arm_slot_quotas(2000, "H")
    dummy_img = Image.new("RGB", (32, 32), (120, 130, 140))

    def _make_row(row_id: str, tf: str, slot: str, mode: str, domain: str) -> dict[str, object]:
        n_imgs = 2 if tf == "T2" else 1
        user_t = f"Prompt for {row_id}"
        asst_t = "Evidence: visible\nSeen: photo1\nAnswer: yes\nNext: none" if mode == "inspect" else "(A)"
        return {
            "id": row_id,
            "family_id": f"fam_{row_id}",
            "scene_id": f"sc_{row_id}",
            "task_family": tf,
            "slot_stratum": slot,
            "mode": mode,
            "domain": domain,
            "user_text": user_t,
            "assistant_text": asst_t,
            "pil_images": [dummy_img] * n_imgs,
            "messages": _assemble_mod._build_halo_messages(n_imgs, user_t, asst_t),
            "expanded_tokens": 560 * n_imgs + 40,
            "completion_tokens": 12 if mode == "inspect" else 3,
        }

    # Construct exact Pilot-2k Arm S (1,600 spatial) and Arm H (1,600 spatial: 1,344 shared + 256 real)
    slot_specs = (
        ("T1", "T1_inspect", "inspect", "synthetic"),
        ("T1", "T1_mcq_bare", "mcq_bare", "synthetic"),
        ("T2", "T2_inspect", "inspect", "synthetic"),
        ("T2", "T2_mcq_abstention", "mcq_bare", "synthetic"),
        ("T3", "T3_inspect", "inspect", "synthetic"),
        ("T3", "T3_mcq_abstention", "mcq_bare", "synthetic"),
    )
    rows_s: list[dict[str, object]] = []
    rows_h: list[dict[str, object]] = []
    for tf, slot, mode, dom in slot_specs:
        for i in range(q_s[slot]):
            rows_s.append(_make_row(f"{slot}_{i:04d}", tf, slot, mode, dom))
            rows_h.append(_make_row(f"{slot}_{i:04d}", tf, slot, mode, dom))

    for i in range(q_s["T2_mcq_fc_synth"]):
        rows_s.append(_make_row(f"T2_fc_syn_{i:04d}", "T2", "T2_mcq_fc", "mcq_bare", "synthetic"))
        if i < q_h["T2_mcq_fc_synth"]:
            rows_h.append(_make_row(f"T2_fc_syn_{i:04d}", "T2", "T2_mcq_fc", "mcq_bare", "synthetic"))
    for i in range(q_s["T3_mcq_fc_synth"]):
        rows_s.append(_make_row(f"T3_fc_syn_{i:04d}", "T3", "T3_mcq_fc", "mcq_bare", "synthetic"))
        if i < q_h["T3_mcq_fc_synth"]:
            rows_h.append(_make_row(f"T3_fc_syn_{i:04d}", "T3", "T3_mcq_fc", "mcq_bare", "synthetic"))
    for i in range(q_h["T2_mcq_fc_real"]):
        rows_h.append(_make_row(f"T2_fc_real_{i:04d}", "T2", "T2_mcq_fc", "mcq_bare", "real"))
    for i in range(q_h["T3_mcq_fc_real"]):
        rows_h.append(_make_row(f"T3_fc_real_{i:04d}", "T3", "T3_mcq_fc", "mcq_bare", "real"))

    assert len(rows_s) == 1600 and len(rows_h) == 1600
    prof_s = _assemble_mod._apply_spatial_prompt_profiles(
        rows_s, p1_ratio=0.50, tokenizer=None, soft_tokens_per_image=560, seed=42
    )
    prof_h = _assemble_mod._apply_spatial_prompt_profiles(
        rows_h, p1_ratio=0.50, tokenizer=None, soft_tokens_per_image=560, seed=42
    )
    assert prof_s == {"P0": 800, "P1": 800, "P1_share": 0.5, "pair_group_id_profile_splits": 0}
    assert prof_h == {"P0": 800, "P1": 800, "P1_share": 0.5, "pair_group_id_profile_splits": 0}

    # Verify EXACT 50/50 inside EVERY single stratum (specifically real T2=48/48, real T3=80/80, T2_abst=14/14, T1_insp=208/208!)
    for arm_label, arm_rows in (("S", rows_s), ("H", rows_h)):
        by_st: dict[tuple[str, str, str], dict[str, int]] = {}
        for r in arm_rows:
            k = (str(r["task_family"]), str(r["slot_stratum"]), str(r["domain"]))
            d = by_st.setdefault(k, {"P0": 0, "P1": 0})
            d[str(r["prompt_profile"])] += 1
        for k, d in by_st.items():
            assert d["P0"] == d["P1"], f"Arm {arm_label} stratum {k} imbalanced: {d}"
        if arm_label == "H":
            assert by_st[("T2", "T2_mcq_fc", "real")] == {"P0": 48, "P1": 48}
            assert by_st[("T3", "T3_mcq_fc", "real")] == {"P0": 80, "P1": 80}
            assert by_st[("T2", "T2_mcq_abstention", "synthetic")] == {"P0": 14, "P1": 14}
            assert by_st[("T1", "T1_inspect", "synthetic")] == {"P0": 208, "P1": 208}
            assert by_st[("T2", "T2_mcq_fc", "synthetic")] == {"P0": 8, "P1": 8}
            assert by_st[("T3", "T3_mcq_fc", "synthetic")] == {"P0": 8, "P1": 8}

    # Verify 100% of all 1,344 shared rows (1,312 shared slots + 32 synth FC overlap) have identical rendered SHA-256!
    map_s = {
        str(r["id"]): (
            str(r["prompt_profile"]),
            hashlib.sha256(json.dumps(r["messages"], sort_keys=True).encode("utf-8")).hexdigest(),
        )
        for r in rows_s
    }
    map_h = {
        str(r["id"]): (
            str(r["prompt_profile"]),
            hashlib.sha256(json.dumps(r["messages"], sort_keys=True).encode("utf-8")).hexdigest(),
        )
        for r in rows_h
    }
    shared_ids = set(map_s) & set(map_h)
    assert len(shared_ids) == 1344
    assert all(map_s[rid] == map_h[rid] for rid in shared_ids)

    # Also verify non-1000-multiple odd-stratum scales (`train_size=392` and `train_size=400`, where
    # T2_mcq_fc_synth=3, T3_mcq_fc_synth=3, T2_mcq_fc_real=19 are odd while T3_mcq_fc_real=32 is even!):
    # BOTH global balance (`abs(P0 - P1) <= 1`), per-stratum balance (`abs(P0 - P1) <= 1`), AND 100% shared-row
    # rendered `(prompt, target)` SHA-256 identity MUST hold across Arm S and Arm H!
    for edge_train_size in (392, 400):
        qe_s = compute_v5_arm_slot_quotas(edge_train_size, "S")
        qe_h = compute_v5_arm_slot_quotas(edge_train_size, "H")
        rows_e_s: list[dict[str, object]] = []
        rows_e_h: list[dict[str, object]] = []
        for tf, slot, mode, dom in slot_specs:
            for i in range(qe_s[slot]):
                rows_e_s.append(_make_row(f"{edge_train_size}_{slot}_{i:04d}", tf, slot, mode, dom))
                rows_e_h.append(_make_row(f"{edge_train_size}_{slot}_{i:04d}", tf, slot, mode, dom))
        for i in range(qe_s["T2_mcq_fc_synth"]):
            rows_e_s.append(
                _make_row(f"{edge_train_size}_T2_fc_syn_{i:04d}", "T2", "T2_mcq_fc", "mcq_bare", "synthetic")
            )
            if i < qe_h["T2_mcq_fc_synth"]:
                rows_e_h.append(
                    _make_row(f"{edge_train_size}_T2_fc_syn_{i:04d}", "T2", "T2_mcq_fc", "mcq_bare", "synthetic")
                )
        for i in range(qe_s["T3_mcq_fc_synth"]):
            rows_e_s.append(
                _make_row(f"{edge_train_size}_T3_fc_syn_{i:04d}", "T3", "T3_mcq_fc", "mcq_bare", "synthetic")
            )
            if i < qe_h["T3_mcq_fc_synth"]:
                rows_e_h.append(
                    _make_row(f"{edge_train_size}_T3_fc_syn_{i:04d}", "T3", "T3_mcq_fc", "mcq_bare", "synthetic")
                )
        for i in range(qe_h["T2_mcq_fc_real"]):
            rows_e_h.append(_make_row(f"{edge_train_size}_T2_fc_real_{i:04d}", "T2", "T2_mcq_fc", "mcq_bare", "real"))
        for i in range(qe_h["T3_mcq_fc_real"]):
            rows_e_h.append(_make_row(f"{edge_train_size}_T3_fc_real_{i:04d}", "T3", "T3_mcq_fc", "mcq_bare", "real"))

        prof_e_s = _assemble_mod._apply_spatial_prompt_profiles(
            rows_e_s, p1_ratio=0.50, tokenizer=None, soft_tokens_per_image=560, seed=42
        )
        prof_e_h = _assemble_mod._apply_spatial_prompt_profiles(
            rows_e_h, p1_ratio=0.50, tokenizer=None, soft_tokens_per_image=560, seed=42
        )
        assert abs(prof_e_s["P0"] - prof_e_s["P1"]) <= 1, f"Global S@{edge_train_size} imbalanced: {prof_e_s}"
        assert abs(prof_e_h["P0"] - prof_e_h["P1"]) <= 1, f"Global H@{edge_train_size} imbalanced: {prof_e_h}"
        if edge_train_size == 392:
            assert prof_e_s == {"P0": 157, "P1": 157, "P1_share": 0.5, "pair_group_id_profile_splits": 0}
            assert prof_e_h == {"P0": 157, "P1": 157, "P1_share": 0.5, "pair_group_id_profile_splits": 0}

        for arm_label, arm_rows in ((f"S@{edge_train_size}", rows_e_s), (f"H@{edge_train_size}", rows_e_h)):
            by_ste: dict[tuple[str, str, str], dict[str, int]] = {}
            for r in arm_rows:
                k = (str(r["task_family"]), str(r["slot_stratum"]), str(r["domain"]))
                d = by_ste.setdefault(k, {"P0": 0, "P1": 0})
                d[str(r["prompt_profile"])] += 1
            for k, d in by_ste.items():
                assert abs(d["P0"] - d["P1"]) <= 1, f"{arm_label} stratum {k} imbalanced: {d}"

        map_e_s = {
            str(r["id"]): (
                str(r["prompt_profile"]),
                hashlib.sha256(json.dumps(r["messages"], sort_keys=True).encode("utf-8")).hexdigest(),
            )
            for r in rows_e_s
        }
        map_e_h = {
            str(r["id"]): (
                str(r["prompt_profile"]),
                hashlib.sha256(json.dumps(r["messages"], sort_keys=True).encode("utf-8")).hexdigest(),
            )
            for r in rows_e_h
        }
        shared_e = set(map_e_s) & set(map_e_h)
        assert len(shared_e) == len(rows_e_h) - (qe_h["T2_mcq_fc_real"] + qe_h["T3_mcq_fc_real"])
        assert all(map_e_s[rid] == map_e_h[rid] for rid in shared_e)


def test_gate3_adapter_ab_parity_ordered_slot_parity_dct_phash_provenance_and_modal_seed(
    monkeypatch, tmp_path: Path
) -> None:
    """Verify Gate 3 fixes in verify_pilot_artifacts, assemble_v45_dataset, and run_pilot_2k_modal."""
    vpa = _verify_artifacts_mod

    # 1. [MEDIUM-1] Strict lora_A AND lora_B parity: reject lora_A-only adapter, accept complete A+B pairs!
    ad_dir = tmp_path / "adapter_only_a"
    ad_dir.mkdir()
    (ad_dir / "adapter_config.json").write_text(
        json.dumps({"r": 16, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}),
        encoding="utf-8",
    )
    (ad_dir / "processor_config.json").write_text(
        json.dumps({"image_seq_length": 560, "image_processor": {"max_soft_tokens": 560}}),
        encoding="utf-8",
    )
    save_file(
        {
            f"base_model.model.model.language_model.layers.0.self_attn.{proj}.lora_A.weight": torch.ones(
                (16, 32), dtype=torch.float32
            )
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj")
        },
        str(ad_dir / "adapter_model.safetensors"),
    )
    with pytest.raises(AssertionError, match="Incomplete LoRA A/B pairs"):
        vpa.check_adapter(ad_dir, expected_soft_tokens=560, expected_rank=16, require_trained=False)

    ad_ok = tmp_path / "adapter_complete_ab"
    ad_ok.mkdir()
    (ad_ok / "adapter_config.json").write_text(
        json.dumps({"r": 16, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}),
        encoding="utf-8",
    )
    (ad_ok / "processor_config.json").write_text(
        json.dumps({"image_seq_length": 560, "image_processor": {"max_soft_tokens": 560}}),
        encoding="utf-8",
    )
    complete_tensors: dict[str, torch.Tensor] = {}
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
        complete_tensors[f"base_model.model.model.language_model.layers.0.self_attn.{proj}.lora_A.weight"] = (
            torch.ones((16, 32), dtype=torch.float32)
        )
        complete_tensors[f"base_model.model.model.language_model.layers.0.self_attn.{proj}.lora_B.weight"] = (
            torch.ones((32, 16), dtype=torch.float32) * 0.1
        )
    save_file(complete_tensors, str(ad_ok / "adapter_model.safetensors"))
    chk_res = vpa.check_adapter(ad_ok, expected_soft_tokens=560, expected_rank=16, require_trained=True)
    assert chk_res["num_adapted_modules"] == 4
    assert chk_res["num_lora_a_modules"] == 4
    assert chk_res["num_lora_b_modules"] == 4

    # 2. [HIGH-4] assemble_v45_dataset: DEFAULT_PHASH_MAX_HAMMING==8, DCT pHash pre-filter, & asset_family_id provenance!
    assert _assemble_mod.DEFAULT_PHASH_MAX_HAMMING == 8
    img_a = _render_distinct_scene_image(777)
    ph_a = _assemble_mod.compute_dct_phash64(img_a)
    # Construct a pair with distant dHash (64 bits flipped) but identical DCT pHash -> MUST still be caught as "phash"!
    assert (
        _assemble_mod._image_matches_index(
            ["sha_cand"],
            [0],
            {"sha_ref"},
            [(1 << 64) - 1],
            8,
            img_dct_phashes=[ph_a],
            ref_dct_phashes=[ph_a],
        )
        == "phash"
    )
    meta = _assemble_mod._extract_provenance_meta(
        {
            "source_slug": "Avengers_Thor_PLlrpYniaeB",
            "asset_ids": ["train_hero_001_RedBlack_Nintendo_3DSXL"],
        }
    )
    assert meta["source_slug"] == "Avengers_Thor_PLlrpYniaeB"
    assert meta["asset_family_id"] == "avengers_thor"
    assert "nintendo_3dsxl" in meta["asset_family_ids"]

    # 3. [HIGH-1] Arm S vs Arm H exact ordered slot parity (in-place Arm H substitutions preserve ALL shared indices!)
    img_dir = tmp_path / "slot_parity_imgs"
    img_dir.mkdir()
    synth_path = tmp_path / "synth_slot_parity.jsonl"
    real_path = tmp_path / "real_slot_parity.jsonl"
    replay_path = tmp_path / "replay_slot_parity.jsonl"

    slot_defs = (
        ("T1", "inspect", False, 34),
        ("T1", "mcq_bare", False, 20),
        ("T2", "inspect", False, 26),
        ("T2", "mcq_bare", True, 8),
        ("T2", "mcq_bare", False, 22),
        ("T3", "inspect", False, 30),
        ("T3", "mcq_bare", True, 8),
        ("T3", "mcq_bare", False, 26),
    )
    synth_lines: list[str] = []
    idx_img = 100
    for tf, mode, is_abst, cnt in slot_defs:
        for i in range(cnt):
            idx_img += 1
            im_p = img_dir / f"syn_{idx_img}.png"
            _render_distinct_scene_image(idx_img).save(im_p)
            row: dict[str, object] = {
                "id": f"syn_{tf}_{mode}_{int(is_abst)}_{i:03d}",
                "family_id": f"fam_{tf}_{mode}_{int(is_abst)}_{i:03d}",
                "scene_id": f"sc_{tf}_{mode}_{int(is_abst)}_{i:03d}",
                "task_family": tf,
                "mode": mode,
                "domain": "synthetic",
                "source_slug": f"Hero_Object_{idx_img}",
                "images": [f"slot_parity_imgs/{im_p.name}"],
                "question": f"Spatial question {tf} {mode} #{i}",
                "answer": (
                    "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left"
                    if mode == "inspect"
                    else ("(D)" if is_abst else "(A)")
                ),
                "include_abstention_option": is_abst,
                "abstention_option": "D" if is_abst else None,
                "is_unanswerable": is_abst if mode == "mcq_bare" else True,
            }
            synth_lines.append(json.dumps(row))
    synth_path.write_text("\n".join(synth_lines) + "\n", encoding="utf-8")

    real_lines: list[str] = []
    for tf in ("T2", "T3"):
        for i in range(20):
            idx_img += 1
            im_p = img_dir / f"real_{idx_img}.png"
            _render_distinct_scene_image(idx_img).save(im_p)
            real_lines.append(
                json.dumps(
                    {
                        "id": f"real_{tf}_fc_{i:03d}",
                        "family_id": f"rfam_{tf}_{i:03d}",
                        "scene_id": f"rsc_{tf}_{i:03d}",
                        "task_family": tf,
                        "mode": "mcq_bare",
                        "domain": "real",
                        "images": [f"slot_parity_imgs/{im_p.name}"],
                        "question": f"Real {tf} question #{i}",
                        "answer": "(B)",
                        "include_abstention_option": False,
                        "is_unanswerable": False,
                    }
                )
            )
    real_path.write_text("\n".join(real_lines) + "\n", encoding="utf-8")

    replay_rows, _ = build_concise_replay_rows(
        total_rows=20,
        seed=42,
        allow_synthetic_unit_test_vqa=True,
        image_output_dir=tmp_path / "replay_imgs",
    )
    replay_path.write_text("\n".join(json.dumps(r) for r in replay_rows) + "\n", encoding="utf-8")

    out_s = tmp_path / "asm_s"
    out_h = tmp_path / "asm_h"
    assemble_v45_dataset(
        spatial_jsonl_paths=[synth_path],
        replay_jsonl_path=replay_path,
        output_dir=out_s,
        arm="S",
        train_size=100,
        dev_size=15,
        seed=42,
        phash_max_hamming=8,
    )
    assemble_v45_dataset(
        spatial_jsonl_paths=[synth_path],
        real_anchor_jsonl_paths=[real_path],
        replay_jsonl_path=replay_path,
        output_dir=out_h,
        arm="H",
        train_size=100,
        dev_size=15,
        seed=42,
        phash_max_hamming=8,
    )
    recs_s = [json.loads(ln) for ln in (out_s / "train_records.jsonl").read_text(encoding="utf-8").splitlines() if ln]
    recs_h = [json.loads(ln) for ln in (out_h / "train_records.jsonl").read_text(encoding="utf-8").splitlines() if ln]
    assert len(recs_s) == len(recs_h) == 100
    # EVERY single shared synthetic/replay row MUST sit at the EXACT SAME index i in Arm S and Arm H!
    differing_indices = [i for i, (rs, rh) in enumerate(zip(recs_s, recs_h, strict=True)) if rs["id"] != rh["id"]]
    assert differing_indices, "Arm H must substitute real anchor rows into FC slots"
    for i in differing_indices:
        assert recs_h[i]["domain"] == "real"
        assert recs_s[i]["domain"] == "synthetic"
    # Canonical source_slug & asset_family_id preserved on exported rows!
    syn_exported = next(r for r in recs_s if r.get("source_slug"))
    assert syn_exported.get("asset_family_id")

    # 4. [MEDIUM-2] run_pilot_2k_modal: --phash-max-hamming 8, seed propagation in YAML, & epistemic_ok ranking!
    dummy_modal = _make_mock_modal_module()
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)
    modal_script = TRAIN_ROOT / "run_pilot_2k_modal.py"
    ns: dict[str, object] = {"__name__": "run_pilot_2k_modal_gate3_test", "__file__": "/root/run_pilot_2k_modal.py"}
    exec(compile(modal_script.read_text(encoding="utf-8"), "/root/run_pilot_2k_modal.py", "exec"), ns)

    vs_cmd = ns["build_verify_splits_cmd"](
        train_path=Path("/t.jsonl"),
        synth_val_path=Path("/v.jsonl"),
        output_json=Path("/o.json"),
    )
    assert "--phash-max-hamming" in vs_cmd
    assert vs_cmd[vs_cmd.index("--phash-max-hamming") + 1] == "8"

    resolved_cfg = ns["write_resolved_sft_config"](
        REPO_ROOT / "gemma_trace/configs/v45_lean_pilot2k_sft.yaml",
        tmp_path / "resolved_seed.yaml",
        hf_dataset_dir=tmp_path / "ds",
        output_dir=tmp_path / "out",
        seed=1337,
    )
    assert yaml.safe_load(resolved_cfg.read_text(encoding="utf-8"))["seed"] == 1337

    gate_pair = {
        "1.0": {
            "schema_version": "v5-pilot-gate",
            "decision": "NEITHER",
            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 90.0},
            "arm_s": {
                "gate2_passed": False,
                "u_plus_ok": False,
                "f_plus_ok": True,
                "beats_base_convex_frontier": False,
                "general_5axis_ok": True,
                "beats_base_real": True,
                "real_t2_t3_scene_macro_pct": 88.0,
            },
        },
        "0.85": {
            "schema_version": "v5-pilot-gate",
            "decision": "NEITHER",
            "gate1_synth_val": {"passed_compare_bar": True, "arm_s_pct": 82.0},
            "arm_s": {
                "gate2_passed": False,
                "u_plus_ok": True,
                "f_plus_ok": True,
                "beats_base_convex_frontier": True,
                "general_5axis_ok": True,
                "beats_base_real": True,
                "real_t2_t3_scene_macro_pct": 75.0,
            },
        },
    }
    # Diagnostic opt-in mode ranks by Gate 2 epistemic guardrails (`u_plus_ok`):
    assert ns["select_best_wise_ft_lambda"](gate_pair, select_on="real_val_gate") == "0.85"
    # Default anti-cherry-picking mode (`synth_val_only`, #289 HIGH #4) selects strictly by Synth-Val + General-Check:
    assert ns["select_best_wise_ft_lambda"](gate_pair) == "1.0"


def test_step_c_atomic_pair_group_id_nl_modes_matched_560_and_smoke32(monkeypatch, tmp_path: Path) -> None:
    """Verify #230 §3(a)-(e) + #237/#238 fixes: pair_group_id atomicity, NL modes, matched 560 baselines, & smoke-32."""
    smoke_mod = importlib.import_module("gemma_trace.train.smoke_32_multimodal")

    # 1. [§3(b)] _take_exact_atomic_pairs: DP subset-sum on odd need with pairs + singleton, fail-closed on pairs-only!
    only_pairs = [
        {"id": "p1_a", "pair_group_id": "pg1"},
        {"id": "p1_b", "pair_group_id": "pg1"},
        {"id": "p2_a", "pair_group_id": "pg2"},
        {"id": "p2_b", "pair_group_id": "pg2"},
    ]
    with pytest.raises(ValueError, match="without splitting an atomic pair_group_id"):
        _assemble_mod._take_exact_atomic_pairs(only_pairs, 3, "T2_real", seed=7)
    mixed = [*only_pairs, {"id": "solo_0", "pair_group_id": None}]
    picked_3 = _assemble_mod._take_exact_atomic_pairs(mixed, 3, "T2_real", seed=7)
    assert len(picked_3) == 3
    pg_counts: dict[str, int] = {}
    for row in picked_3:
        if row["pair_group_id"]:
            pg_counts[row["pair_group_id"]] = pg_counts.get(row["pair_group_id"], 0) + 1
    assert all(c == 2 for c in pg_counts.values()), f"Split pair_group_id in {picked_3}"

    # 2. [§3(b) + §3(c)] Multi-format NL transfer SFT (`arm=None`) + atomic pair_group_id across train/dev!
    nl_img_dir = tmp_path / "nl_imgs"
    nl_img_dir.mkdir()
    nl_jsonl = tmp_path / "nl_multi.jsonl"
    nl_rows: list[str] = []
    img_seed = 900
    modes_spec = (
        ("T1", "inspect", "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left", None),
        ("T1", "short_answer", "The red ceramic mug.", None),
        ("T1", "yes_no", "Yes, the mug is clearly visible.", None),
        ("T1", "open_abstain", "I cannot tell because the monitor blocks it; move left to inspect.", "left"),
        ("T2", "mcq_bare", "(A)", None),
        ("T2", "mcq_abstention", "(D)", None),
        ("T2", "short_answer", "It stays on the left side.", None),
        ("T3", "yes_no", "No, the bowl switched to the right.", None),
        ("T3", "open_abstain", "The occluded side is hidden from this angle; move right.", "right"),
    )
    for rep in range(5):
        for tf, mode, ans, next_v in modes_spec:
            img_seed += 1
            im_p = nl_img_dir / f"nl_{img_seed}.png"
            _render_distinct_scene_image(img_seed).save(im_p)
            rec: dict[str, object] = {
                "id": f"nl_{tf}_{mode}_{rep}",
                "family_id": f"nlfam_{tf}_{mode}_{rep}",
                "scene_id": f"nlsc_{tf}_{mode}_{rep}",
                "task_family": tf,
                "mode": mode,
                "domain": "synthetic",
                "images": [f"nl_imgs/{im_p.name}"],
                "question": f"Plain question {tf} {mode} #{rep}",
                "answer": ans,
                "gold_aliases": [ans.rstrip(".")] if mode in _assemble_mod.NL_TRANSFER_MODES else None,
                "witnessed_next_view": next_v,
                "abstention_option": "D" if mode == "mcq_abstention" else None,
                "is_unanswerable": mode in ("mcq_abstention", "open_abstain", "inspect"),
            }
            nl_rows.append(json.dumps(rec))
    # Add 6 atomic Photo-1 swap flip pairs (`pair_group_id`) spanning T2/T3
    for p_i in range(6):
        tf = "T2" if p_i % 2 == 0 else "T3"
        for side, ans in (("A", "left"), ("B", "right")):
            img_seed += 1
            im_p = nl_img_dir / f"pair_{img_seed}.png"
            _render_distinct_scene_image(img_seed).save(im_p)
            nl_rows.append(
                json.dumps(
                    {
                        "id": f"pg_{p_i}_{side}",
                        "family_id": f"pgfam_{p_i}_{side}",
                        "scene_id": f"pgsc_{p_i}_{side}",
                        "pair_group_id": f"flip_pair_{p_i}",
                        "flip_side": side,
                        "task_family": tf,
                        "mode": "short_answer",
                        "domain": "real",
                        "images": [f"nl_imgs/{im_p.name}"],
                        "question": f"Relative to anchor from Photo 1, where is the cup in Photo 2? (#{p_i})",
                        "answer": f"To the {ans}.",
                        "semantic_answer": ans,
                        "is_unanswerable": False,
                    }
                )
            )
    nl_jsonl.write_text("\n".join(nl_rows) + "\n", encoding="utf-8")
    nl_replay_rows, _ = build_concise_replay_rows(
        total_rows=10, seed=11, allow_synthetic_unit_test_vqa=True, image_output_dir=tmp_path / "nl_rep_imgs"
    )
    nl_rep_path = tmp_path / "nl_rep.jsonl"
    nl_rep_path.write_text("\n".join(json.dumps(r) for r in nl_replay_rows) + "\n", encoding="utf-8")

    nl_out = tmp_path / "nl_assembled"
    nl_manifest = assemble_v45_dataset(
        spatial_jsonl_paths=[nl_jsonl],
        replay_jsonl_path=nl_rep_path,
        output_dir=nl_out,
        arm=None,
        train_size=40,
        dev_size=12,
        replay_ratio=0.20,
        p1_system_prompt_ratio=0.50,
        seed=42,
    )
    assert nl_manifest["disjointness_verified"]["pair_group_id_splits"] == 0
    train_by_mode = nl_manifest["split_counts"]["train_by_mode"]
    assert any(m in train_by_mode for m in ("short_answer", "yes_no", "open_abstain"))
    # P1 system prompt for NL modes must be plain English (NEVER TRACE Inspect / MCQ option-letter leak!)
    assert "Evidence:" not in _assemble_mod.P1_SYSTEM_PROMPT_NL
    assert "option letter" not in _assemble_mod.P1_SYSTEM_PROMPT_NL.lower()
    assert _assemble_mod._p1_system_prompt_for_mode("short_answer") == _assemble_mod.P1_SYSTEM_PROMPT_NL
    assert _assemble_mod._p1_system_prompt_for_mode("open_abstain") == _assemble_mod.P1_SYSTEM_PROMPT_NL

    # 3. [§3(b)] Real-anchor eval-dedup tainting one side of a pair_group_id drops its mate too!
    tainted_rows = [
        {"id": "r1_a", "pair_group_id": "pg_taint"},
        {"id": "r1_b", "pair_group_id": "pg_taint"},
        {"id": "r2_a", "pair_group_id": "pg_clean"},
        {"id": "r2_b", "pair_group_id": "pg_clean"},
    ]
    kept_rows, n_drop = _assemble_mod._drop_incomplete_pair_groups(tainted_rows[1:], {"pg_taint"})
    assert n_drop == 1
    assert [r["id"] for r in kept_rows] == ["r2_a", "r2_b"]

    # 4. [§3(d) + #237/#238] run_pilot_2k_modal: matched 560 P1_think cmd, budgets, Gemma 4 thought regex, & raw_reply!
    dummy_modal = _make_mock_modal_module()
    monkeypatch.setitem(sys.modules, "modal", dummy_modal)
    modal_script = TRAIN_ROOT / "run_pilot_2k_modal.py"
    ns: dict[str, object] = {"__name__": "run_pilot_2k_modal_stepc_test", "__file__": "/root/run_pilot_2k_modal.py"}
    exec(compile(modal_script.read_text(encoding="utf-8"), "/root/run_pilot_2k_modal.py", "exec"), ns)

    cmd_think_560 = ns["build_eval_v45_cmd"](
        Path("/tmp/m"),
        Path("/tmp/dev.jsonl"),
        Path("/tmp/out_t560.json"),
        prompt_profile="P1_think",
        expected_soft_tokens=560,
        override_soft_tokens=False,
    )
    assert cmd_think_560[cmd_think_560.index("--expected-soft-tokens") + 1] == "560"
    assert "--override-soft-tokens" not in cmd_think_560

    budgets = ns["build_base_frontier_token_budgets"](("P0", "P1", "P1_think"))
    assert budgets["matched_560_profiles"] == ["P0", "P1", "P1_think_560"]
    assert budgets["unmatched_high_res_profiles"] == ["P1_think"]
    assert budgets["profiles"]["P1_think_560"]["matched_to_ft_budget"] is True
    assert budgets["profiles"]["P1_think"]["matched_to_ft_budget"] is False

    # Gemma 4 actual `<|channel>thought\n...<channel|>` stripping + canonical `'raw_reply'` key (#237/#238)!
    thought_sample = "<|channel>thought\nConsidering A vs B...\n<channel|>(B)<turn|>"
    stripped = (
        ns["_AB_SPECIAL_RE"]
        .sub("", ns["_AB_UNCLOSED_THOUGHT_RE"].sub("", ns["_AB_THOUGHT_RE"].sub("", thought_sample)))
        .strip()
    )
    assert stripped == "(B)"
    probe_cmd = ns["build_tless_recognition_probe_cmd"](Path("/m"), Path("/i.json"), Path("/o.json"))
    probe_src = probe_cmd[2]
    assert "'raw_reply': raw_out" in probe_src
    assert "'raw_output'" not in probe_src
    assert "channel>thought" in probe_src

    # 5. [§3(e)] Standalone fast `--max-steps 32` multimodal (0/1/2-image) smoke runner!
    r09_dir = tmp_path / "run09"
    (r09_dir / "review_pngs").mkdir(parents=True)
    p1_img = r09_dir / "review_pngs" / "fam_01__view1.png"
    p2_img = r09_dir / "review_pngs" / "fam_01__view2.png"
    _render_distinct_scene_image(501).save(p1_img)
    _render_distinct_scene_image(502).save(p2_img)
    assert smoke_mod.resolve_record_image_path("families/fam_01/view1.png", r09_dir) == p1_img

    synth_sm = r09_dir / "records.jsonl"
    synth_sm.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "s_1img",
                        "task_family": "T1",
                        "mode": "inspect",
                        "images": ["families/fam_01/view1.png"],
                        "question": "Is cup visible?",
                        "answer": "Evidence: hidden\nSeen: none\nAnswer: unknown\nNext: left",
                    }
                ),
                json.dumps(
                    {
                        "id": "s_2img",
                        "task_family": "T2",
                        "mode": "inspect",
                        "images": ["families/fam_01/view1.png", "families/fam_01/view2.png"],
                        "question": "Compare two views.",
                        "answer": "Evidence: visible\nSeen: photo2\nAnswer: yes\nNext: none",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    rep_sm = tmp_path / "replay_sm.jsonl"
    rep_sm.write_text(
        json.dumps({"id": "rep_0img", "images": [], "question": "2+2?", "answer": "4"}) + "\n",
        encoding="utf-8",
    )
    tless_sm = tmp_path / "tless_25.jsonl"
    tless_sm.write_text(
        "\n".join(
            json.dumps(
                {
                    "id": f"tl_{i:02d}",
                    "task_family": ("T1", "T2", "T3")[i % 3],
                    "mode": "inspect" if i % 2 == 0 else "mcq_bare",
                    "images": [str(p1_img)],
                    "question": f"TL q {i}",
                    "answer": "(A)",
                }
            )
            for i in range(25)
        )
        + "\n",
        encoding="utf-8",
    )

    # Missing 0-image rows MUST fail closed!
    with pytest.raises(ValueError, match="missing counts for \\[0\\]"):
        smoke_mod.pack_multimodal_smoke_dataset(output_dir=tmp_path / "bad_pack", synth_jsonl=synth_sm)

    # Valid 0/1/2-image pack + 20-item T-LESS slice
    pack_meta = smoke_mod.pack_multimodal_smoke_dataset(
        output_dir=tmp_path / "ok_pack",
        synth_jsonl=synth_sm,
        replay_jsonl=rep_sm,
        tless_jsonl=tless_sm,
        target_train_rows=16,
        tless_max_items=20,
        seed=42,
    )
    assert pack_meta["all_012_image_counts_present"] is True
    assert all(pack_meta["train_rows_by_num_images"][str(k)] > 0 for k in (0, 1, 2))
    assert pack_meta["tless_smoke_slice"]["n_items"] == 20

    # End-to-end mocked execute_smoke_32_remote: skips Base eval, checks max_steps=32, lambda=0.85, vision SHA parity!
    seen_cmds: list[list[str]] = []
    seen_uploads: list[dict[str, object]] = []
    model_560 = tmp_path / "m560"
    model_560.mkdir()
    (model_560 / "processor_config.json").write_text(
        json.dumps({"image_seq_length": 560, "image_processor": {"max_soft_tokens": 560}}), encoding="utf-8"
    )

    def _fake_stage(cmd, log_path: Path, **_kw):
        cl = [str(c) for c in cmd]
        seen_cmds.append(cl)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("ok\n", encoding="utf-8")
        joined = " ".join(cl)
        if "prepare_model_560.py" in joined:
            assert "--max-soft-tokens" in cl and "--expected-soft-tokens" not in cl
            op = Path(cl[cl.index("--output-json") + 1])
            op.parent.mkdir(parents=True, exist_ok=True)
            op.write_text(json.dumps({"ok": True, "max_soft_tokens": 560}), encoding="utf-8")
        elif "preflight" in log_path.name:
            # Verify exact sys.argv order: [model_dir, ds_dir, cfg_path, out_json]
            assert cl[3] == str(model_560)
            assert Path(cl[5]).suffix == ".yaml"
            Path(cl[6]).write_text(json.dumps({"preflight_passed": True, "probe_1120_tokens": 1120}), encoding="utf-8")
        elif (len(cl) >= 4 and cl[1:3] == ["launch", "sft"]) or (
            len(cl) >= 3 and cl[1].replace("\\", "/").endswith("scripts/training/sft.py")
        ):
            cfg_idx = 3 if cl[1:3] == ["launch", "sft"] else 2
            cfg_obj = yaml.safe_load(Path(cl[cfg_idx]).read_text(encoding="utf-8"))
            assert cfg_obj["max_steps"] == 32
            assert cfg_obj["save_strategy"] == "steps"
            assert cfg_obj["save_steps"] == 32
            assert cfg_obj["lora_r"] == 16
            assert cfg_obj["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
            out_a = Path(cfg_obj["output_dir"])
            out_a.mkdir(parents=True, exist_ok=True)
            (out_a / "adapter_model.safetensors").write_bytes(b"fake")
            (out_a / "adapter_config.json").write_text('{"r": 16}\n', encoding="utf-8")
        elif "merge_peft_adapters.py" in joined:
            assert "--adapter_dir" in cl and "--adapter_path" not in cl and "--base_model_path" not in cl
            Path(cl[cl.index("--output_dir") + 1]).mkdir(parents=True, exist_ok=True)
        elif "wise_ft_merge.py" in joined:
            wd = Path(cl[cl.index("--output-dir") + 1])
            wd.mkdir(parents=True, exist_ok=True)
            (wd / "processor_config.json").write_text(
                json.dumps({"image_seq_length": 560, "image_processor": {"max_soft_tokens": 560}}), encoding="utf-8"
            )
            Path(cl[cl.index("--output-json") + 1]).write_text(json.dumps({"lambda": 0.85}), encoding="utf-8")
        elif "--output-json" in cl:
            op = Path(cl[cl.index("--output-json") + 1])
            op.parent.mkdir(parents=True, exist_ok=True)
            if "vision-hash" in cl:
                op.write_text(
                    json.dumps(
                        {
                            "vision_frozen_verified": True,
                            "base_manifest_sha256": "deadbeef" * 8,
                            "merged_manifest_sha256": "deadbeef" * 8,
                        }
                    ),
                    encoding="utf-8",
                )
            elif "eval_trace.py" in joined:
                op.write_text(
                    json.dumps(
                        {
                            "closed_loop_executed_episodes": 6,
                            "per_seed_metrics": {
                                "42": {
                                    "n_items": 20,
                                    "item_accuracy": 55.0,
                                    "t2_t3_scene_macro_pct": 58.3,
                                    "U_plus_pct": 40.0,
                                    "F_plus_pct": 5.0,
                                    "invalid_output_rate_pct": 0.0,
                                }
                            },
                        }
                    ),
                    encoding="utf-8",
                )
            else:
                op.write_text(json.dumps({"ok": True}), encoding="utf-8")
        return {"returncode": 0, "seconds": 0.05}

    class _FakeSF:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

        def keys(self):
            return [
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight",
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight",
            ]

    monkeypatch.setattr(smoke_mod, "_query_gpu_mem_mb", lambda: (1000, 98304))
    monkeypatch.setattr(smoke_mod, "_run_stage_cmd", _fake_stage)
    monkeypatch.setattr(
        smoke_mod,
        "upload_artifacts_to_private_hf_repo",
        lambda _d, **kw: seen_uploads.append(kw) or {"private": True, "path_in_repo": kw["path_in_repo"]},
    )
    monkeypatch.setattr("safetensors.safe_open", lambda *_a, **_kw: _FakeSF())

    sm_res = smoke_mod.execute_smoke_32_remote(
        {
            "run_id": "smoke32_unit_01",
            "workspace_dir": str(REPO_ROOT),
            "work_root": str(tmp_path / "sm_work"),
            "model_560_dir": str(model_560),
            "max_steps": 32,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "target_train_rows": 16,
            "wise_ft_lambda": 0.85,
            "tless_max_items": 20,
            "min_vram_gb": 75.0,
            "min_disk_gb": 0.0,
            "artifact_repo_id": "BlackCat1337/gemma-trace-v5-private",
            "inputs": {
                "synth_run09": str(synth_sm),
                "real_anchor": "",
                "replay_jsonl": str(rep_sm),
                "tless_val": str(tless_sm),
            },
        }
    )
    assert sm_res["status"] == "passed"
    assert sm_res["base_eval_skipped"] is True
    assert not any("09_eval_base_" in " ".join(c) for c in seen_cmds)
    assert any("wise_ft_merge.py" in " ".join(c) and "0.85" in c for c in seen_cmds)
    assert sm_res["vision_sha256_parity"]["matched"] is True
    assert sm_res["tless_smoke_summary"]["n_items"] == 20
    assert sm_res["tless_smoke_summary"]["closed_loop_executed_episodes"] == 6
    assert sm_res["tless_smoke_summary"]["scorer_verified"] is True
    assert len(seen_uploads) == 2
    assert all(u["path_in_repo"] == "runs/smoke32_unit_01" for u in seen_uploads)
    assert "Early backup" in seen_uploads[0]["commit_message"]
    assert "Upload 32-step multimodal smoke" in seen_uploads[1]["commit_message"]
    assert "early_adapter_hf_upload" in sm_res["stages"]
    assert "private_hf_upload" in sm_res["stages"]
    # Heavy dirs cleaned up!
    assert not (tmp_path / "sm_work" / "smoke32_unit_01" / "tmp_merged").exists()
    assert not (tmp_path / "sm_work" / "smoke32_unit_01" / "tmp_wise_ft_0p85").exists()

    # Bootstrap script compiles cleanly & --dry-run exits 0
    boot_src = smoke_mod.build_colab_smoke_bootstrap_script({"run_id": "chk", "workspace_dir": "/content/workspace"})
    compile(boot_src, "smoke32_bootstrap.py", "exec")
    assert smoke_mod.main(["--mode", "launch-colab", "--run-id", "dry_sm", "--dry-run"]) == 0

    # Verify run_v5_colab_jobs (base-3seed & arm-r) dataset assembly, 50/50 atomic flip pairs, bootstrap AST & dry-run
    jobs_mod = importlib.import_module("gemma_trace.train.run_v5_colab_jobs")
    armr_real = tmp_path / "armr_real.jsonl"
    armr_rows = []
    for k in range(4):
        for side, ans in (("a", "(A)"), ("b", "(B)")):
            armr_rows.append(
                {
                    "id": f"r_t2_{k}_{side}",
                    "task_family": "T2",
                    "mode": "mcq_bare" if k < 2 else "short_answer",
                    "pair_group_id": f"pg_{k}",
                    "images": [f"families/f_{k}/v1.png", f"families/f_{k}/v2.png"],
                    "question": f"Flip q {k} {side}",
                    "answer": ans if k < 2 else ("left" if side == "a" else "right"),
                }
            )
    armr_rows.append(
        {
            "id": "r_t1_0",
            "task_family": "T1",
            "mode": "open_abstain",
            "pair_group_id": "pg_t1",
            "images": ["families/f_0/v1.png"],
            "question": "Is mug visible?",
            "answer": "cannot be determined",
        }
    )
    armr_rows.append(
        {
            "id": "r_t1_1",
            "task_family": "T1",
            "mode": "yes_no",
            "pair_group_id": "pg_t1",
            "images": ["families/f_0/v2.png"],
            "question": "Is mug visible now?",
            "answer": "yes",
        }
    )
    for k in range(4):
        fd = tmp_path / "families" / f"f_{k}"
        fd.mkdir(parents=True, exist_ok=True)
        _render_distinct_scene_image(9000 + k).save(fd / "v1.png")
        _render_distinct_scene_image(9100 + k).save(fd / "v2.png")
    armr_real.write_text("\n".join(json.dumps(x) for x in armr_rows) + "\n", encoding="utf-8")
    armr_manifest = jobs_mod.build_arm_r_dataset(
        real_v2_jsonl=armr_real,
        replay_jsonl=rep_sm,
        output_dir=tmp_path / "armr_pack",
        seed=42,
    )
    assert armr_manifest["real_rows"] == 10
    assert armr_manifest["test_total"] == 1
    assert armr_manifest["test_real_rows"] == 0
    assert armr_manifest["test_placeholder_rows"] == 1
    assert armr_manifest["is_placeholder_test"] is True
    assert armr_manifest["train_test_id_overlap"] == 0
    armr_loaded = load_from_disk(armr_manifest["hf_dataset_dir"])
    assert len(armr_loaded["test"]) == 1
    assert armr_loaded["test"][0]["id"] == "__halo_unused_placeholder_test_0__"
    assert armr_loaded["test"][0]["images"] == []
    assert armr_loaded["test"].features == armr_loaded["train"].features
    assert set(armr_loaded["train"]["id"]).isdisjoint(set(armr_loaded["test"]["id"]))
    assert armr_manifest["pair_group_id_splits"] == 0
    assert "T1|nl_abstain_pair" in armr_manifest["prompt_profile_cells"]
    assert all(armr_manifest["train_rows_by_num_images"][str(k)] > 0 for k in (0, 1, 2))
    # Verify both halves of T1 open_abstain/yes_no pair share IDENTICAL P1_SYSTEM_PROMPT_NL (zero shortcut per #261)
    assert _assemble_mod._p1_system_prompt_for_mode("open_abstain") == _assemble_mod._p1_system_prompt_for_mode(
        "yes_no"
    )
    for jb in ("base-3seed", "arm-r"):
        bsrc = jobs_mod.build_colab_job_bootstrap_script({"run_id": f"chk_{jb}"}, job=jb)
        compile(bsrc, f"{jb}_bootstrap.py", "exec")
        assert (
            jobs_mod.main(
                [
                    "--job",
                    jb,
                    "--colab-home",
                    "/home/colab/accounts/acc2",
                    "--no-high-mem",
                    "--dry-run",
                ]
            )
            == 0
        )


def test_gate2_opus_codex_carbon_regression_guards(tmp_path: Path) -> None:
    """Comprehensive Gate 2 regression suite covering #289 (Opus), #290 (Codex), and #292 (Carbon)."""
    smoke_mod = _load_module("smoke_32_gate2_reg", TRACE_ROOT / "train" / "smoke_32_multimodal.py")
    jobs_mod = _load_module("run_v5_jobs_gate2_reg", TRACE_ROOT / "train" / "run_v5_colab_jobs.py")
    dummy_img = _render_distinct_scene_image(7777)

    def _mk_spatial(
        rid: str,
        tf: str,
        slot: str,
        mode: str,
        domain: str,
        ans: str,
        *,
        pg: str | None = None,
        profile_slot: str | None = None,
    ) -> dict[str, Any]:
        return {
            "id": rid,
            "task_family": tf,
            "slot_stratum": slot,
            "profile_slot": profile_slot or slot,
            "mode": mode,
            "domain": domain,
            "pair_group_id": pg,
            "pil_images": [dummy_img],
            "user_text": f"Question for {rid}?",
            "assistant_text": ans,
            "messages": _assemble_mod._build_halo_messages(1, f"Question for {rid}?", ans),
            "expanded_tokens": 600,
            "completion_tokens": 2,
        }

    # 1. #289 HIGH #2: Adjacent flip-pair mates (_a/_b sharing pair_group_id) MUST NEVER split across P0/P1!
    pair_rows: list[dict[str, Any]] = []
    for k in range(8):
        pair_rows.append(_mk_spatial(f"p{k}_a", "T2", "T2_mcq_fc", "mcq_bare", "synthetic", "A", pg=f"pg_{k}"))
        pair_rows.append(_mk_spatial(f"p{k}_b", "T2", "T2_mcq_fc", "mcq_bare", "synthetic", "B", pg=f"pg_{k}"))
    # Cross-mode T1 open_abstain + yes_no atomic pairs unify into ONE profile cell without splitting!
    for k in range(4):
        pair_rows.append(
            _mk_spatial(
                f"t1p{k}_a",
                "T1",
                "T1_open_abstain",
                "open_abstain",
                "synthetic",
                "cannot be determined",
                pg=f"t1pg_{k}",
            )
        )
        pair_rows.append(_mk_spatial(f"t1p{k}_b", "T1", "T1_yes_no", "yes_no", "synthetic", "yes", pg=f"t1pg_{k}"))
    # 2. #292 Carbon: real anchor rows with mixed modes (`mcq_bare`, `short_answer`, `yes_no`) MUST stratify by mode!
    for m_name in ("mcq_bare", "short_answer", "yes_no"):
        for k in range(4):
            pair_rows.append(
                _mk_spatial(
                    f"real_{m_name}_{k}",
                    "T2",
                    f"T2_{m_name}",
                    m_name,
                    "real",
                    "A" if m_name == "mcq_bare" else "yes",
                    profile_slot="T2_mcq_fc",
                )
            )
    prof_rep = _assemble_mod._apply_spatial_prompt_profiles(
        pair_rows, p1_ratio=0.5, tokenizer=None, soft_tokens_per_image=560, seed=42
    )
    assert prof_rep["pair_group_id_profile_splits"] == 0
    pg_seen: dict[str, set[str]] = {}
    ans_x_prof: dict[tuple[str, str], int] = {}
    real_mode_x_prof: dict[tuple[str, str], int] = {}
    for r in pair_rows:
        pr = str(r["prompt_profile"])
        if r["pair_group_id"]:
            pg_seen.setdefault(str(r["pair_group_id"]), set()).add(pr)
        if r["id"].startswith("p"):
            ans_x_prof[(r["assistant_text"], pr)] = ans_x_prof.get((r["assistant_text"], pr), 0) + 1
        if r["domain"] == "real":
            real_mode_x_prof[(r["mode"], pr)] = real_mode_x_prof.get((r["mode"], pr), 0) + 1
    assert all(len(s) == 1 for s in pg_seen.values())
    assert ans_x_prof == {("A", "P0"): 4, ("B", "P0"): 4, ("A", "P1"): 4, ("B", "P1"): 4}
    for m_name in ("mcq_bare", "short_answer", "yes_no"):
        assert real_mode_x_prof[(m_name, "P0")] == 2
        assert real_mode_x_prof[(m_name, "P1")] == 2

    # 3. #289 HIGH #3: Matched Arm S vs Arm H with allow_nl_modes=True (bucketed profile_slot) keeps 100% shared SHA-256 parity!
    shared_nl_s = (
        [
            _mk_spatial(
                f"nl_t1_{i}", "T1", "T1_short_answer", "short_answer", "synthetic", "left", profile_slot="T1_mcq_bare"
            )
            for i in range(6)
        ]
        + [
            _mk_spatial(
                f"nl_t2_ab_{i}",
                "T2",
                "T2_open_abstain",
                "open_abstain",
                "synthetic",
                "cannot be determined",
                profile_slot="T2_mcq_abstention",
            )
            for i in range(4)
        ]
        + [
            _mk_spatial(f"ov_t2_{i}", "T2", "T2_mcq_fc", "mcq_bare", "synthetic", "A", profile_slot="T2_mcq_fc")
            for i in range(4)
        ]
    )
    shared_nl_h = [dict(r, messages=list(r["messages"])) for r in shared_nl_s]
    arm_s_rows = shared_nl_s + [
        _mk_spatial(f"tail_s_{i}", "T2", "T2_short_answer", "short_answer", "synthetic", "B", profile_slot="T2_mcq_fc")
        for i in range(4)
    ]
    arm_h_rows = shared_nl_h + [
        _mk_spatial(f"tail_h_{i}", "T2", "T2_mcq_fc", "mcq_bare", "real", "B", profile_slot="T2_mcq_fc")
        for i in range(4)
    ]
    _assemble_mod._apply_spatial_prompt_profiles(
        arm_s_rows, p1_ratio=0.5, tokenizer=None, soft_tokens_per_image=560, seed=42
    )
    _assemble_mod._apply_spatial_prompt_profiles(
        arm_h_rows, p1_ratio=0.5, tokenizer=None, soft_tokens_per_image=560, seed=42
    )
    for rs, rh in zip(arm_s_rows[: len(shared_nl_s)], arm_h_rows[: len(shared_nl_s)], strict=True):
        assert rs["id"] == rh["id"]
        assert rs["prompt_profile"] == rh["prompt_profile"]
        assert rs["messages"] == rh["messages"]

    # 4. #289 LOW: _assert_vision_hash_match rejects self-comparison and drifted base vs merged SHA-256!
    single_key_vh = {"matched": True, "manifest_sha256": "abcd" * 16}
    with pytest.raises(AssertionError, match="Refusing self-comparison"):
        smoke_mod._assert_vision_hash_match(single_key_vh, single_key_vh, "self_bug")
    drifted_vh = {
        "vision_frozen_verified": True,
        "base_manifest_sha256": "1111" * 16,
        "merged_manifest_sha256": "2222" * 16,
    }
    with pytest.raises(AssertionError, match="drifted"):
        smoke_mod._assert_vision_hash_match({"base_manifest_sha256": "1111" * 16}, drifted_vh, "drift_bug")
    good_vh = {
        "vision_frozen_verified": True,
        "base_manifest_sha256": "aaaa" * 16,
        "merged_manifest_sha256": "aaaa" * 16,
    }
    assert smoke_mod._assert_vision_hash_match({"base_manifest_sha256": "aaaa" * 16}, good_vh, "ok") == "aaaa" * 16

    # 5. #289 LOW: _AB_THOUGHT_RE strips inline `<|channel>thought ...<channel|>` without mandatory newline!
    modal_src = (TRACE_ROOT / "train" / "run_pilot_2k_modal.py").read_text(encoding="utf-8")
    m_ns: dict[str, Any] = {}
    exec(
        "\n".join(
            [
                "import re",
                *[
                    ln
                    for ln in modal_src.splitlines()
                    if ln.startswith(("_AB_THOUGHT_RE =", "_AB_UNCLOSED_THOUGHT_RE ="))
                ],
            ]
        ),
        m_ns,
    )
    assert m_ns["_AB_THOUGHT_RE"].sub("", "<|channel>thought inline reasoning<channel|>A").strip() == "A"
    assert m_ns["_AB_UNCLOSED_THOUGHT_RE"].sub("", "<|channel>thought truncated without newline").strip() == ""

    # 6. #290 Codex (1): _extract_general_metrics reads canonical n_items/n_correct/axes and fails closed!
    canon_gc = {
        "n_items": 150,
        "n_correct": 126,
        "mean_accuracy_pct": 84.0,
        "axes": {
            ax: {"n_items": 30, "n_correct": 25, "accuracy_pct": 83.3}
            for ax in ("if", "kn", "math", "tool_calls", "vqa_ocr")
        },
    }
    gm = jobs_mod._extract_general_metrics(canon_gc)
    assert gm["n_items"] == 150 and gm["n_correct"] == 126 and gm["mean_accuracy_pct"] == 84.0
    assert set(gm["axes"]) == {"if", "kn", "math", "tool_calls", "vqa_ocr"}
    with pytest.raises(ValueError, match="missing required axes"):
        jobs_mod._extract_general_metrics({**canon_gc, "axes": {"if": {"accuracy_pct": 90.0}}})
    with pytest.raises(ValueError, match="missing required counts"):
        jobs_mod._extract_general_metrics({"axes": canon_gc["axes"], "mean_accuracy_pct": 84.0})

    # 7. #290 Codex (2): shared _build_tless_eval_cmd + _extract_tless_metrics seed & frozen-ID validation!
    tcmd = jobs_mod._build_tless_eval_cmd(
        model_dir=tmp_path / "m",
        tless_jsonl=tmp_path / "t.jsonl",
        out_json=tmp_path / "o.json",
        prompt_profile="P1",
        expected_soft_tokens=560,
        seeds=(42, 43, 44),
        do_sample=True,
    )
    assert "--seeds" in tcmd and tcmd[tcmd.index("--seeds") + 1] == "42,43,44"
    assert "--do-sample" in tcmd and "--closed-loop" in tcmd
    with pytest.raises(ValueError, match="missing expected seeds"):
        jobs_mod._extract_tless_metrics(
            {"per_seed_metrics": {"42": {"n_items": 2, "item_accuracy": 50.0}}},
            expected_seeds=(42, 43),
        )
    with pytest.raises(ValueError, match="item ID mismatch"):
        jobs_mod._extract_tless_metrics(
            {
                "per_seed_metrics": {"42": {"n_items": 2, "item_accuracy": 50.0}},
                "per_seed_records": {"42": [{"id": "a"}, {"id": "WRONG"}]},
            },
            expected_seeds=(42,),
            expected_item_ids={"a", "b"},
        )

    # 8. #290 Codex (3): exact subset-sum DP assigns 2 P0 / 2 P1 on 1 size-2 pair + 2 singletons (greedy gave 3/1!)
    dp_rows = [
        {"id": "p0", "task_family": "T2", "mode": "mcq_bare", "pair_group_id": "pg_only"},
        {"id": "p1", "task_family": "T2", "mode": "mcq_bare", "pair_group_id": "pg_only"},
        {"id": "s0", "task_family": "T2", "mode": "mcq_bare", "pair_group_id": ""},
        {"id": "s1", "task_family": "T2", "mode": "mcq_bare", "pair_group_id": ""},
    ]
    for sd in range(10):
        stats = jobs_mod._assign_50_50_profiles_atomic_pairs(dp_rows, seed=sd)
        assert stats["T2|mcq_bare"] == {"P0": 2, "P1": 2}
        assert dp_rows[0]["prompt_profile"] == dp_rows[1]["prompt_profile"]

    # 9. #290 Codex (4): build_arm_r_dataset fails closed on missing task_family, bad cardinality, non-reciprocal partner!
    img_ok = tmp_path / "armr_img.png"
    dummy_img.save(img_ok)
    rep_ok = tmp_path / "armr_rep.jsonl"
    rep_ok.write_text(
        json.dumps({"id": "rep0", "slice": "math", "question": "1+1?", "answer": "2"}) + "\n", encoding="utf-8"
    )

    bad_tf = tmp_path / "bad_tf.jsonl"
    bad_tf.write_text(
        json.dumps({"id": "x0", "images": ["armr_img.png"], "question": "q", "answer": "A"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing/invalid required task_family"):
        jobs_mod.build_arm_r_dataset(real_v2_jsonl=bad_tf, replay_jsonl=rep_ok, output_dir=tmp_path / "o_tf")

    bad_card = tmp_path / "bad_card.jsonl"
    bad_card.write_text(
        json.dumps(
            {
                "id": "x0",
                "task_family": "T2",
                "pair_group_id": "solo_pg",
                "images": ["armr_img.png"],
                "question": "q",
                "answer": "A",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid pair_group_id cardinality"):
        jobs_mod.build_arm_r_dataset(real_v2_jsonl=bad_card, replay_jsonl=rep_ok, output_dir=tmp_path / "o_card")

    bad_part = tmp_path / "bad_part.jsonl"
    bad_part.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "x0",
                        "task_family": "T2",
                        "pair_group_id": "pg1",
                        "partner_id": "x1",
                        "images": ["armr_img.png"],
                        "question": "q",
                        "answer": "A",
                    }
                ),
                json.dumps(
                    {
                        "id": "x1",
                        "task_family": "T2",
                        "pair_group_id": "pg1",
                        "partner_id": "WRONG",
                        "images": ["armr_img.png"],
                        "question": "q",
                        "answer": "B",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-reciprocal partner IDs"):
        jobs_mod.build_arm_r_dataset(real_v2_jsonl=bad_part, replay_jsonl=rep_ok, output_dir=tmp_path / "o_part")

    # 10. #292 Carbon + #317 live-catch regressions: mocked end-to-end execute_base_3seed_remote (:698 kwarg!)
    #     and execute_arm_r_remote (placeholder test split + explicit num_shards + 3-seed general_check_by_seed +
    #     --keep-session-on-error CLI flag default False).
    tl_f = tmp_path / "m_tless.jsonl"
    tl_f.write_text('{"id":"t1"}\n{"id":"t2"}\n', encoding="utf-8")
    vq_f = tmp_path / "m_vqa.jsonl"
    vq_f.write_text('{"id":"v1"}\n', encoding="utf-8")

    def _fake_b3s_run(cmd: list[str], log_path: Path, cwd: str | None = None, env: Any = None) -> dict[str, Any]:
        _ = log_path, cwd, env
        j = " ".join(cmd)
        out_p = Path(cmd[cmd.index("--output-json") + 1])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        if "prepare_model_560" in j:
            out_p.write_text('{"ok": true}\n', encoding="utf-8")
        elif "eval_trace.py" in j:
            out_p.write_text(
                json.dumps(
                    {
                        "prompt_profile": cmd[cmd.index("--prompt-profile") + 1],
                        "expected_soft_tokens": 560,
                        "processor_max_soft_tokens": 560,
                        "closed_loop_executed_episodes": 2,
                        "per_seed_metrics": {
                            s: {
                                "n_items": 2,
                                "item_accuracy": 50.0,
                                "t2_t3_scene_macro_pct": 50.0,
                                "U_plus_pct": 10.0,
                                "F_plus_pct": 0.0,
                                "invalid_output_rate_pct": 0.0,
                            }
                            for s in ("42", "43", "44")
                        },
                        "per_seed_records": {s: [{"id": "t1"}, {"id": "t2"}] for s in ("42", "43", "44")},
                    }
                ),
                encoding="utf-8",
            )
        elif "general_check.py" in j:
            out_p.write_text(
                json.dumps(
                    {
                        "n_items": 150,
                        "n_correct": 120,
                        "mean_accuracy_pct": 80.0,
                        "axes": {ax: {"accuracy_pct": 80.0} for ax in ("if", "kn", "math", "tool_calls", "vqa_ocr")},
                    }
                ),
                encoding="utf-8",
            )
        return {"rc": 0, "seconds": 0.01}

    with (
        mock.patch.object(jobs_mod, "_query_gpu_mem_mb", return_value=(1000, 81920)),
        mock.patch.object(
            jobs_mod,
            "_stage_hf_or_local_or_gdrive_input",
            side_effect=lambda name, **kw: tl_f if name == "tless_val" else vq_f,
        ),
        mock.patch.object(jobs_mod, "_run_stage_cmd", side_effect=_fake_b3s_run),
        mock.patch.object(jobs_mod, "upload_artifacts_to_private_hf_repo", return_value={"private": True}),
    ):
        b3s_rep = jobs_mod.execute_base_3seed_remote(
            {
                "run_id": "unit_b3s",
                "workspace_dir": str(tmp_path),
                "work_root": str(tmp_path / "b3s_work"),
                "hf_home": str(tmp_path / "b3s_hf"),
                "model_560_dir": str(tmp_path / "b3s_m560"),
                "remote_reports_tar": str(tmp_path / "b3s_rep.tar.gz"),
                "artifact_repo_id": "BlackCat1337/gemma-trace-v5-private",
                "seeds": [42, 43, 44],
                "inputs": {"tless_val": "x", "vqa_ocr": "y"},
            }
        )
    assert b3s_rep["status"] == "passed"
    assert b3s_rep["base_frontier_token_budgets"]["include_p1_think_matched_560"] is True
    assert set(b3s_rep["metrics_summary"]["tless_real_val"]) == {"P0", "P1", "P1_think_560"}
    assert set(b3s_rep["metrics_summary"]["general_check_150"]) == {"42", "43", "44"}
    assert Path(b3s_rep["remote_reports_tar"]).is_file()

    # Verify CLI --keep-session / --keep-session-on-error default False across both runners + num_shards guard present
    assert jobs_mod.parse_args(["--job", "arm-r"]).keep_session is False
    assert jobs_mod.parse_args(["--job", "arm-r", "--keep-session"]).keep_session is True
    assert jobs_mod.parse_args(["--job", "arm-r"]).keep_session_on_error is False
    assert jobs_mod.parse_args(["--job", "arm-r", "--keep-session-on-error"]).keep_session_on_error is True
    assert smoke_mod.parse_args([]).keep_session is False
    assert smoke_mod.parse_args(["--keep-session"]).keep_session is True
    assert smoke_mod.parse_args([]).keep_session_on_error is False
    assert smoke_mod.parse_args(["--keep-session-on-error"]).keep_session_on_error is True
    jobs_src = (TRACE_ROOT / "train" / "run_v5_colab_jobs.py").read_text(encoding="utf-8")
    assert "for gs in eval_seeds:" in jobs_src
    assert 'entry["general_check_by_seed"] = gc_by_seed' in jobs_src
    assert 'num_shards={"train": train_shards, "test": 1}' in jobs_src
    # Verify shared live-verified Halo 1.3.0 uv/pip bootstrap pins torch==2.11.0+cu130, fla==0.6.0, trl, clearml, & post-verify
    b_armr = jobs_mod.build_colab_job_bootstrap_script({"run_id": "boot_chk"}, job="arm-r")
    b_smk = smoke_mod.build_colab_smoke_bootstrap_script({"run_id": "boot_chk"})
    compile(b_armr, "boot_armr.py", "exec")
    compile(b_smk, "boot_smk.py", "exec")
    for btxt in (b_armr, b_smk):
        assert "torch==2.11.0+cu130" in btxt
        assert "fla-core==0.6.0" in btxt
        assert "flash-linear-attention==0.6.0" in btxt
        assert "trl>=1.14.2,<1.15.0" in btxt
        assert "clearml>=2.0.2,<3.0.0" in btxt
        assert "post.returncode != 0" in btxt

    # 11. #332/#333 Gate 2 Codex + Opus regressions (4/4 verified):
    #     (a) Reject SFT YAML overrides enabling test_size or eval on Arm R 1-row placeholder test split
    jobs_mod._validate_placeholder_test_sft_config({"eval_strategy": "no", "do_eval": False, "num_train_epochs": 2.0})
    for bad_cfg, pat in (
        ({"test_size": 0.1, "eval_strategy": "no"}, "test_size"),
        ({"eval_strategy": "epoch"}, "eval_strategy"),
        ({"evaluation_strategy": "steps"}, "evaluation_strategy"),
        ({"do_eval": True}, "do_eval"),
        ({"eval_on_start": True}, "eval_on_start"),
        ({"generate_eval_examples": True}, "generate_eval_examples"),
        ({"load_best_model_at_end": True}, "load_best_model_at_end"),
        ({"gates_mtp_acceptance": True}, "gates_mtp_acceptance"),
    ):
        with pytest.raises(ValueError, match=pat):
            jobs_mod._validate_placeholder_test_sft_config(bad_cfg)

    #     (b) Reserve sentinel ID across BOTH real and replay intake (+ duplicate/colliding replay IDs)
    sent_id = jobs_mod.PLACEHOLDER_TEST_ROW_ID
    good_real = tmp_path / "good_real_sent.jsonl"
    good_real.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": "gr0",
                        "task_family": "T2",
                        "pair_group_id": "gpg",
                        "images": ["armr_img.png"],
                        "question": "q",
                        "answer": "A",
                    }
                ),
                json.dumps(
                    {
                        "id": "gr1",
                        "task_family": "T2",
                        "pair_group_id": "gpg",
                        "images": ["armr_img.png", "armr_img.png"],
                        "question": "q",
                        "answer": "B",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    bad_rep_sent = tmp_path / "bad_rep_sent.jsonl"
    bad_rep_sent.write_text(
        json.dumps({"id": sent_id, "slice": "math", "question": "1+1?", "answer": "2"}) + "\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="reserved placeholder test sentinel ID"):
        jobs_mod.build_arm_r_dataset(real_v2_jsonl=good_real, replay_jsonl=bad_rep_sent, output_dir=tmp_path / "o_rs")
    bad_real_sent = tmp_path / "bad_real_sent.jsonl"
    bad_real_sent.write_text(
        json.dumps({"id": sent_id, "task_family": "T2", "images": ["armr_img.png"], "question": "q", "answer": "A"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="reserved placeholder test sentinel ID"):
        jobs_mod.build_arm_r_dataset(real_v2_jsonl=bad_real_sent, replay_jsonl=rep_ok, output_dir=tmp_path / "o_rls")

    #     (c) Provision ALWAYS passes keep_on_exit=False so rejected 40GB GPUs are stopped, enabling retention ONLY after
    #         VRAM probe passes; unified cleanup NEVER stops --reuse-session warm --keep-session-on-error on exception;
    #         persists exact session_name + session_state (retained / stopped / unconfirmed / not_allocated) from finally!
    class _FakeSess:
        def __init__(self, name: str, *, warnings: list[str] | None = None, fail_exec: bool = False) -> None:
            self.session_name = name
            self.keep_on_exit = False
            self.stopped = False
            self.teardown_warnings = list(warnings or [])
            self.fail_exec = fail_exec

        def upload(self, *_a: Any, **_kw: Any) -> None:
            return None

        def exec_file(self, *_a: Any, **_kw: Any) -> str:
            if self.fail_exec:
                raise RuntimeError("boom remote failure")
            return jobs_mod.V5_JOB_MARKER + json.dumps({"status": "passed"}) + "\n"

    seen_init_keep: list[bool] = []
    client_stops: list[list[str]] = []

    def _make_fake_open(sess_obj: _FakeSess, gpu_label: str = "H100") -> Any:
        @contextlib.contextmanager
        def _cm(*_a: Any, **kw: Any) -> Any:
            seen_init_keep.append(bool(kw["keep_on_exit"]))
            try:
                yield sess_obj, gpu_label, [{"gpu": gpu_label, "status": "allocated"}]
            finally:
                if not sess_obj.keep_on_exit:
                    sess_obj.stopped = True

        return _cm

    class _FakeClient:
        def __init__(self, **_kw: Any) -> None:
            pass

        def run_cmd(self, cmd: list[str], **_kw: Any) -> str:
            client_stops.append(list(cmd))
            return ""

    # Case 1: --reuse-session warm --keep-session-on-error + remote exception -> RETAINED, ZERO stop calls, JSON persisted!
    fs_reuse_err = _FakeSess("warm_a100_80", fail_exec=True)
    od1 = tmp_path / "l_reuse_err"
    a1 = jobs_mod.parse_args(
        [
            "--job",
            "arm-r",
            "--run-id",
            "r_reuse_err",
            "--reuse-session",
            "warm_a100_80",
            "--keep-session-on-error",
            "--hf-token",
            "hf_dummy_tok_123456789",
            "--output-dir",
            str(od1),
        ]
    )
    with (
        mock.patch.object(jobs_mod, "ColabCLIClient", _FakeClient),
        mock.patch.object(jobs_mod, "pack_train_workspace_bundle", return_value={"bytes": 1}),
        mock.patch.object(jobs_mod, "open_colab_gpu_session_with_fallback", _make_fake_open(fs_reuse_err, "reused")),
        pytest.raises(RuntimeError, match="boom remote failure"),
    ):
        jobs_mod.launch_v5_job_colab(a1, repo_root=REPO_ROOT)
    assert seen_init_keep[-1] is False
    assert fs_reuse_err.keep_on_exit is True and fs_reuse_err.stopped is False
    assert client_stops == []
    st1 = json.loads((od1 / "r_reuse_err_session_state.json").read_text(encoding="utf-8"))
    hs1 = json.loads((od1 / "r_reuse_err_host_summary.json").read_text(encoding="utf-8"))
    assert st1["session_name"] == "warm_a100_80" and st1["session_state"] == "retained" and st1["status"] == "failed"
    assert hs1["session_name"] == "warm_a100_80" and hs1["session_state"] == "retained"

    # Case 2: --keep-session provisions with keep_on_exit=False, then retains ONLY after VRAM probe yields!
    fs_keep_ok = _FakeSess("fresh_h100_80", fail_exec=False)
    od2 = tmp_path / "l_keep_ok"
    a2 = jobs_mod.parse_args(
        [
            "--job",
            "arm-r",
            "--run-id",
            "r_keep_ok",
            "--keep-session",
            "--hf-token",
            "hf_dummy_tok_123456789",
            "--output-dir",
            str(od2),
        ]
    )
    with (
        mock.patch.object(jobs_mod, "ColabCLIClient", _FakeClient),
        mock.patch.object(jobs_mod, "pack_train_workspace_bundle", return_value={"bytes": 1}),
        mock.patch.object(jobs_mod, "open_colab_gpu_session_with_fallback", _make_fake_open(fs_keep_ok, "H100")),
    ):
        res2 = jobs_mod.launch_v5_job_colab(a2, repo_root=REPO_ROOT)
    assert seen_init_keep[-1] is False
    assert fs_keep_ok.keep_on_exit is True and fs_keep_ok.stopped is False
    assert res2["session_state"] == "retained" and res2["session_name"] == "fresh_h100_80"

    # Case 3: unconfirmed teardown warning -> state="unconfirmed" persisted in smoke_32_multimodal too!
    fs_unconf = _FakeSess("smk_warn_a100", warnings=["stop rc=1"], fail_exec=True)
    od3 = tmp_path / "l_smk_unconf"
    a3 = smoke_mod.parse_args(
        [
            "--mode",
            "launch-colab",
            "--run-id",
            "r_smk_unconf",
            "--run09-dir",
            "",
            "--hf-token",
            "hf_dummy_tok_123456789",
            "--output-dir",
            str(od3),
        ]
    )
    with (
        mock.patch.object(smoke_mod, "ColabCLIClient", _FakeClient),
        mock.patch.object(smoke_mod, "pack_train_workspace_bundle", return_value={"bytes": 1}),
        mock.patch.object(smoke_mod, "open_colab_gpu_session_with_fallback", _make_fake_open(fs_unconf, "A100")),
        pytest.raises(RuntimeError, match="boom remote failure"),
    ):
        smoke_mod.launch_smoke_32_colab(a3, repo_root=REPO_ROOT)
    assert seen_init_keep[-1] is False and fs_unconf.stopped is True
    st3 = json.loads((od3 / "r_smk_unconf_session_state.json").read_text(encoding="utf-8"))
    assert st3["session_state"] == "unconfirmed" and st3["teardown_warnings"] == ["stop rc=1"]

    # Case 4: provider refusal (no session allocated) -> state="not_allocated" (not "stopped"!)
    @contextlib.contextmanager
    def _fail_open(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("All Colab GPU tiers failed (A100, H100): 503")
        yield  # pragma: no cover

    od4 = tmp_path / "l_refused"
    a4 = jobs_mod.parse_args(
        [
            "--job",
            "arm-r",
            "--run-id",
            "r_refused",
            "--hf-token",
            "hf_dummy_tok_123456789",
            "--output-dir",
            str(od4),
        ]
    )
    with (
        mock.patch.object(jobs_mod, "ColabCLIClient", _FakeClient),
        mock.patch.object(jobs_mod, "pack_train_workspace_bundle", return_value={"bytes": 1}),
        mock.patch.object(jobs_mod, "open_colab_gpu_session_with_fallback", _fail_open),
        pytest.raises(RuntimeError, match="All Colab GPU tiers failed"),
    ):
        jobs_mod.launch_v5_job_colab(a4, repo_root=REPO_ROOT)
    st4 = json.loads((od4 / "r_refused_session_state.json").read_text(encoding="utf-8"))
    assert st4["session_state"] == "not_allocated" and st4["session_name"] == ""


def test_apply_spatial_prompt_profiles_mixed_cf_bundle_sizes_and_prefix_parity() -> None:
    """`#503`: cumulative-row discrepancy stays balanced across mixed 1/2/3/4 CF bundles with zero splits & prefix parity."""
    asm_mod = _load_module("assemble_v45_mixed_cf_test", TRACE_ROOT / "train" / "assemble_v45_dataset.py")

    def _mk_row(rid: str, *, tf: str = "T1", slot: str = "T1_inspect", group: str | None = None) -> dict[str, Any]:
        row: dict[str, Any] = {
            "id": rid,
            "task_family": tf,
            "mode": "inspect",
            "profile_slot": slot,
            "domain": "synthetic",
            "pil_images": [object()],
            "user_text": f"Q {rid}",
            "assistant_text": '{"answer":"none"}',
        }
        if group is not None:
            row["bundle_id"] = group
        return row

    # 1. Adversarial pattern that broke unit-index alternation: every odd unit is size-4, every even unit is size-1.
    adv_rows: list[dict[str, Any]] = []
    for k in range(30):
        adv_rows.append(_mk_row(f"solo_{k}"))
        for m in range(4):
            adv_rows.append(_mk_row(f"bnd4_{k}_{m}", group=f"bnd4_{k}"))
    adv_rows.append(_mk_row("tail_solo"))
    res_adv = asm_mod._apply_spatial_prompt_profiles(
        adv_rows, p1_ratio=0.5, tokenizer=None, soft_tokens_per_image=560, seed=42
    )
    assert res_adv["pair_group_id_profile_splits"] == 0
    assert abs(res_adv["P1"] - len(adv_rows) * 0.5) <= 2.0 + 1e-9
    # Verify every size-4 bundle is atomic (all 4 members share identical system prompt profile).
    for k in range(30):
        profs = {r["prompt_profile"] for r in adv_rows if r.get("bundle_id") == f"bnd4_{k}"}
        assert len(profs) == 1

    # 2. Sweep random mixed {1,2,3,4} unit sizes across diverse p1_ratio values (incl. 461-row T1_inspect scale).
    rng = random.Random(20261205)
    for ratio in (0.0, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 1.0):
        rows: list[dict[str, Any]] = []
        uid = 0
        while len(rows) < 457:
            sz = rng.choice((1, 1, 1, 2, 3, 4, 4))
            grp = None if sz == 1 else f"g_{uid}"
            for m in range(sz):
                rows.append(_mk_row(f"r_{uid}_{m}", group=grp))
            uid += 1
        while len(rows) < 461:
            rows.append(_mk_row(f"pad_{len(rows)}"))
        summary = asm_mod._apply_spatial_prompt_profiles(
            rows, p1_ratio=ratio, tokenizer=None, soft_tokens_per_image=560, seed=42
        )
        assert summary["pair_group_id_profile_splits"] == 0
        assert abs(summary["P1"] - len(rows) * ratio) <= 4.0 + 1e-9

    # 3. Prefix parity: adding tail units to T2_mcq_fc/T3_mcq_fc preserves exact P0/P1 on shared Arm S/H prefix.
    for tf, slot in (("T2", "T2_mcq_fc"), ("T3", "T3_mcq_fc")):
        pref_a = [_mk_row(f"{tf}_{i}", tf=tf, slot=slot) for i in range(16)]
        pref_b = [_mk_row(f"{tf}_{i}", tf=tf, slot=slot) for i in range(16)] + [
            _mk_row(f"{tf}_extra_{i}", tf=tf, slot=slot, group=f"ex_{i // 2}") for i in range(8)
        ]
        asm_mod._apply_spatial_prompt_profiles(
            pref_a, p1_ratio=0.5, tokenizer=None, soft_tokens_per_image=560, seed=42
        )
        asm_mod._apply_spatial_prompt_profiles(
            pref_b, p1_ratio=0.5, tokenizer=None, soft_tokens_per_image=560, seed=42
        )
        assert [r["prompt_profile"] for r in pref_a] == [r["prompt_profile"] for r in pref_b[:16]]
