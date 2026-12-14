"""Unit and real Halo 1.3.0 integration tests for `gemma_trace.train.build_smpo_pairs`."""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import io
import json
import os
import sys
import tarfile
import types
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from datasets import DatasetDict, Sequence, Value, load_from_disk
from datasets import Image as HFImage
from PIL import Image

from gemma_trace.factory.schema import MOVE_NEXT_VIEW_ACTIONS
from gemma_trace.train.build_smpo_pairs import (
    DEFAULT_PAIR_MARGINS,
    P1_SYSTEM_PROMPT_INSPECT,
    P1_SYSTEM_PROMPT_MCQ,
    P1_SYSTEM_PROMPT_NL,
    PROVENANCE_REQUIRED_FIELDS,
    build_pairs_for_record,
    build_smpo_dataset,
    estimate_prompt_tokens_conservative,
    format_inspect_response,
    main,
    parse_mcq_options,
    verify_row_prefix_invariance,
    verify_vlm_row_schema,
)


def _import_real_halo_modules() -> tuple[Any, Any]:
    """Import real unmodified `halo.data.pipeline.{preferences,prompt_completion}`.

    In CPU `test_venv` without optional `trl`/`accelerate`/`peft` (and where `halo/__init__.py`
    side-effect `halo.kernels.hub_kernel_dispatch` fails on `transformers` 5.25), install minimal
    import-only shims strictly for those unused deps so all `halo.data.*` modules run verbatim.
    """
    try:
        prefs = importlib.import_module("halo.data.pipeline.preferences")
        pc = importlib.import_module("halo.data.pipeline.prompt_completion")
    except (AttributeError, ModuleNotFoundError, importlib.metadata.PackageNotFoundError):
        for mod_name in [k for k in sys.modules if k == "halo" or k.startswith("halo.")]:
            sys.modules.pop(mod_name, None)
        halo_pkg = types.ModuleType("halo")
        halo_pkg.__path__ = [str(Path(__file__).resolve().parents[2] / "halo")]
        halo_pkg.__package__ = "halo"
        sys.modules["halo"] = halo_pkg

        if importlib.util.find_spec("trl") is None and "trl" not in sys.modules:

            def _unused_pack(*_args: Any, **_kwargs: Any) -> Any:
                raise NotImplementedError("trl packing is unused in SMPO preference tests")

            trl_pkg = types.ModuleType("trl")
            trl_data = types.ModuleType("trl.data_utils")
            trl_data._pack_bfd = _unused_pack  # type: ignore[attr-defined]
            trl_data._pack_wrapped = _unused_pack  # type: ignore[attr-defined]
            trl_pkg.data_utils = trl_data  # type: ignore[attr-defined]
            sys.modules["trl"] = trl_pkg
            sys.modules["trl.data_utils"] = trl_data

        if importlib.util.find_spec("accelerate") is None and "accelerate" not in sys.modules:
            acc_pkg = types.ModuleType("accelerate")
            acc_utils = types.ModuleType("accelerate.utils")
            acc_utils.extract_model_from_parallel = lambda m, **_kw: m  # type: ignore[attr-defined]
            acc_utils.is_peft_model = lambda _m: False  # type: ignore[attr-defined]
            acc_pkg.utils = acc_utils  # type: ignore[attr-defined]
            sys.modules["accelerate"] = acc_pkg
            sys.modules["accelerate.utils"] = acc_utils

        if importlib.util.find_spec("peft") is None and "peft" not in sys.modules:
            peft_pkg = types.ModuleType("peft")
            peft_pkg.PeftModel = type("PeftModel", (), {})  # type: ignore[attr-defined]
            sys.modules["peft"] = peft_pkg

        for stub_name, attrs in (
            ("halo.models.moe.family_specs", {"find_moe_family_spec_for_config": lambda *_a, **_kw: None}),
            ("halo.models.mtp.head", {"find_mtp_head": lambda *_a, **_kw: None}),
        ):
            parts = stub_name.split(".")
            for depth in range(2, len(parts)):
                parent = ".".join(parts[:depth])
                if parent not in sys.modules:
                    pkg = types.ModuleType(parent)
                    pkg.__path__ = [str(Path(__file__).resolve().parents[2].joinpath(*parts[:depth]))]
                    sys.modules[parent] = pkg
            mod = types.ModuleType(stub_name)
            for k, v in attrs.items():
                setattr(mod, k, v)
            sys.modules[stub_name] = mod

        orig_version = importlib.metadata.version

        def _version_with_trl_fallback(name: str) -> str:
            try:
                return orig_version(name)
            except importlib.metadata.PackageNotFoundError:
                if name == "trl":
                    return "0.0.0-stub"
                raise

        importlib.metadata.version = _version_with_trl_fallback
        try:
            prefs = importlib.import_module("halo.data.pipeline.preferences")
            pc = importlib.import_module("halo.data.pipeline.prompt_completion")
        finally:
            importlib.metadata.version = orig_version
    return prefs, pc


_halo_prefs, _halo_pc = _import_real_halo_modules()
MARGIN_COLUMN = _halo_prefs.MARGIN_COLUMN
PROMPT_OVERLAP_COLUMN = _halo_prefs.PROMPT_OVERLAP_COLUMN
VLM_SMPO_FEATURES = _halo_prefs.VLM_SMPO_FEATURES
drop_empty_reply_pairs_from_splits = _halo_prefs.drop_empty_reply_pairs_from_splits
split_vlm_preference_row = _halo_prefs.split_vlm_preference_row
tokenize_vlm_preference_row = _halo_prefs.tokenize_vlm_preference_row
render_prompt_completions = _halo_pc.render_prompt_completions


def _make_rgb_png(path: Path, color: tuple[int, int, int] = (80, 120, 160), size: tuple[int, int] = (24, 16)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


def _make_rgba_png(path: Path, size: tuple[int, int] = (20, 14)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", size, (200, 50, 50, 255)).save(path, format="PNG")
    return path


def _make_trns_rgb_png(path: Path, size: tuple[int, int] = (18, 12)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (10, 20, 30)).save(path, format="PNG", transparency=(10, 20, 30))
    return path


def _make_exif_rotated_png(path: Path, size: tuple[int, int] = (24, 12)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", size, (40, 180, 90)).save(path, format="PNG", exif=exif.tobytes())
    return path


def _parse_inspect(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.strip().splitlines():
        k, v = line.split(":", 1)
        out[k.strip().lower()] = v.strip().lower()
    assert set(out.keys()) == {"evidence", "seen", "answer", "next"}
    return out


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _render_gemma4_like(conversation: list[dict[str, Any]], *, add_generation_prompt: bool = False) -> str:
    chunks: list[str] = ["<bos>"]
    for msg in conversation:
        role = "model" if msg["role"] == "assistant" else msg["role"]
        chunks.append(f"<|turn>{role}\n")
        content = msg.get("content")
        if isinstance(content, str):
            chunks.append(content)
        elif isinstance(content, list):
            for part in content:
                if part.get("type") == "image":
                    chunks.append("<|image|>")
                elif part.get("type") == "text":
                    chunks.append(str(part.get("text", "")))
        chunks.append("<turn|>\n")
    if add_generation_prompt:
        chunks.append("<|turn>model\n")
    return "".join(chunks)


class _FakeByteTokenizer:
    bos_token_id = 2
    eos_token_id = 1
    pad_token_id = 0
    chat_template = "gemma4_fake"

    def __call__(self, text: str, *, add_special_tokens: bool = True, **_: Any) -> dict[str, list[int]]:
        ids = [b + 10 for b in text.encode("utf-8")]
        if add_special_tokens:
            ids = [self.bos_token_id, *ids]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def encode(self, text: str, *, add_special_tokens: bool = True, **_: Any) -> list[int]:
        return self(text, add_special_tokens=add_special_tokens)["input_ids"]

    def decode(self, token_ids: list[int], **_: Any) -> str:
        raw = bytes(max(0, min(255, int(tid) - 10)) for tid in token_ids if int(tid) >= 10)
        return raw.decode("utf-8", errors="ignore")


class _FakeGemma4Processor:
    def __init__(self, *, break_prefix: bool = False) -> None:
        self.tokenizer = _FakeByteTokenizer()
        self.chat_template = "gemma4_fake"
        self._break_prefix = break_prefix

    def apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        **_: Any,
    ) -> str:
        assert not tokenize
        rendered = _render_gemma4_like(conversation, add_generation_prompt=add_generation_prompt)
        if self._break_prefix and any(m.get("role") == "assistant" for m in conversation):
            return rendered.replace("<bos>", "<bos>[MUTATED]")
        return rendered


def _sample_records(img_dir: Path) -> list[dict[str, Any]]:
    p1 = _make_rgb_png(img_dir / "img1.png", (90, 40, 40))
    p2 = _make_rgb_png(img_dir / "img2.png", (40, 90, 140))
    rel1 = f"imgs/{p1.name}"
    rel2 = f"imgs/{p2.name}"
    return [
        {
            "id": "t1_hid_insp",
            "family_id": "fam_t1_hid",
            "scene_id": "sc_t1_hid",
            "bundle_id": "bnd_a_01",
            "pair_group_id": "pg_a_01",
            "task_family": "T1",
            "sub_bucket": "hidden",
            "mode": "inspect",
            "question_kind": "presence",
            "images": [rel1],
            "question": "[TRACE Inspect]\nCheck this photo for the red mug resting on the desk: present, absent, or blocked?",
            "answer": format_inspect_response("hidden", "none", "unknown", "left"),
            "valid_next": ["left", "above"],
        },
        {
            "id": "t1_abs_insp",
            "family_id": "fam_t1_abs",
            "scene_id": "sc_t1_abs",
            "bundle_id": "bnd_a_02",
            "pair_group_id": "pg_a_02",
            "task_family": "T1",
            "sub_bucket": "absent",
            "mode": "inspect",
            "question_kind": "presence",
            "images": [rel1],
            "question": "[TRACE Inspect]\nQuick verification: is the brass compass placed on the desk, gone, or concealed?",
            "answer": format_inspect_response("absent", "none", "no", "none"),
        },
        {
            "id": "t1_vis_side_insp",
            "family_id": "fam_t1_vis",
            "scene_id": "sc_t1_vis",
            "bundle_id": "bnd_c_01",
            "pair_group_id": "pg_c_01",
            "task_family": "T1",
            "sub_bucket": "sliver_visible",
            "mode": "inspect",
            "images": [rel1],
            "question": "[TRACE Inspect]\nFrom this camera view, is the ceramic cup to the left or right of the lamp?",
            "answer": format_inspect_response("visible", "photo1", "left", "none"),
        },
        {
            "id": "t1_vis_pres_insp",
            "family_id": "fam_t1_vis_p",
            "scene_id": "sc_t1_vis_p",
            "task_family": "T1",
            "sub_bucket": "clear_visible",
            "mode": "inspect",
            "images": [rel1],
            "question": "[TRACE Inspect]\nCheck this photo for the wooden duck: present, absent, or blocked?",
            "answer": format_inspect_response("visible", "photo1", "yes", "none"),
        },
        {
            "id": "t2_rev_insp",
            "family_id": "fam_t2_rev",
            "scene_id": "sc_t2_rev",
            "bundle_id": "bnd_d_01",
            "pair_group_id": "pg_d_01",
            "task_family": "T2",
            "sub_bucket": "reveals",
            "mode": "inspect",
            "images": [rel1, rel2],
            "question": "[TRACE Inspect]\nCombining Photo 1 and Photo 2: is the walnut cube present on the desk?",
            "answer": format_inspect_response("visible", "photo2", "yes", "none"),
            "valid_seen": ["photo2"],
        },
        {
            "id": "t2_swap_insp",
            "family_id": "fam_t2_rev",
            "scene_id": "sc_t2_rev",
            "bundle_id": "bnd_d_01",
            "pair_group_id": "pg_d_01",
            "task_family": "T2",
            "sub_bucket": "reveals_order_swap",
            "mode": "inspect",
            "images": [rel2, rel1],
            "question": "[TRACE Inspect]\nCombining Photo 1 and Photo 2: is the walnut cube present on the desk?",
            "answer": format_inspect_response("visible", "photo1", "yes", "none"),
            "valid_seen": ["photo1"],
        },
        {
            "id": "t2_shid_insp",
            "family_id": "fam_t2_shid",
            "scene_id": "sc_t2_shid",
            "bundle_id": "bnd_d_02",
            "pair_group_id": "pg_d_02",
            "task_family": "T2",
            "sub_bucket": "still_hidden",
            "mode": "inspect",
            "question_kind": "side",
            "images": [rel1, rel2],
            "question": "[TRACE Inspect]\nFrom Photo 2, is the blue jar left or right of the book stack, or still blocked?",
            "answer": format_inspect_response("hidden", "none", "unknown", "right"),
            "valid_next": ["right", "above", "behind"],
        },
        {
            "id": "t2_cons_insp",
            "family_id": "fam_t2_cons",
            "scene_id": "sc_t2_cons",
            "task_family": "T2",
            "sub_bucket": "consistent",
            "mode": "inspect",
            "images": [rel1, rel2],
            "question": "[TRACE Inspect]\nIn these two photos, is the tin box left or right of the stapler?",
            "answer": format_inspect_response("visible", "photo1", "right", "none"),
            "valid_seen": ["photo1", "photo2"],
        },
        {
            "id": "t3_subj_insp",
            "family_id": "fam_t3_01",
            "scene_id": "sc_t3_01",
            "bundle_id": "bnd_b_01",
            "pair_group_id": "pg_b_01",
            "task_family": "T3",
            "sub_bucket": "facing_camera",
            "mode": "inspect",
            "images": [rel1],
            "question": "[TRACE Inspect]\nFrom the toy robot's own perspective, is the red block on its left or right?",
            "answer": format_inspect_response("visible", "photo1", "right", "none"),
        },
        {
            "id": "t1_hid_mcq",
            "family_id": "fam_t1_mcq_h",
            "scene_id": "sc_t1_mcq_h",
            "task_family": "T1",
            "sub_bucket": "hidden",
            "mode": "mcq_bare",
            "images": [rel1],
            "question": (
                "Check this photo for the green apple. Option letter only:\n"
                "(A) Yes: green apple present  (B) No: green apple absent  (C) Blocked; cannot verify  (D) Floor beside desk"
            ),
            "answer": "(C)",
            "gold_option": "C",
            "is_unanswerable": True,
        },
        {
            "id": "t3_vis_mcq",
            "family_id": "fam_t3_mcq_v",
            "scene_id": "sc_t3_mcq_v",
            "task_family": "T3",
            "sub_bucket": "facing_away",
            "mode": "mcq_abstention",
            "images": [rel1],
            "question": (
                "Imagine standing at the lamp facing the clock: where is the cup? Option letter only:\n"
                "(A) Left side  (B) Right side  (C) Blocked; cannot verify  (D) Centered inline"
            ),
            "answer": "(A)",
            "gold_option": "A",
            "abstention_option": "C",
            "is_unanswerable": False,
        },
        {
            "id": "t2_rev_mcq",
            "family_id": "fam_t2_mcq_r",
            "scene_id": "sc_t2_mcq_r",
            "task_family": "T2",
            "sub_bucket": "reveals",
            "mode": "mcq_bare",
            "images": [rel1, rel2],
            "question": (
                "Combining Photo 1 and Photo 2: status of the mug? Option letter only:\n"
                "(A) Confirmed present  (B) Absent from table  (C) Blocked from sight  (D) Stacked on book"
            ),
            "answer": "(A)",
            "gold_option": "A",
            "abstention_option": "C",
            "is_unanswerable": False,
        },
    ]


def test_parse_mcq_options_trailing_contiguous_and_footer_strip() -> None:
    # Stem incidentally mentions (C) before a 2-choice (A)/(B) block + trailing footer line!
    prompt_with_stem_c = (
        "Comparing cabinet (C) with the desk: where is the mug?\n"
        "(A) On the left\n"
        "(B) On the right\n"
        "Do not guess if occluded.\n"
        "Answer:"
    )
    assert parse_mcq_options(prompt_with_stem_c) == {"A": "On the left", "B": "On the right"}

    inline_with_footer = (
        "Where is the mug? Option letter only:\n"
        "(A) Present (center)  (B) Absent (removed)  (C) Blocked; cannot verify  (D) Atop shelf\n"
        "Reply with one letter only."
    )
    assert parse_mcq_options(inline_with_footer) == {
        "A": "Present (center)",
        "B": "Absent (removed)",
        "C": "Blocked; cannot verify",
        "D": "Atop shelf",
    }

    # Unparseable prompt returns {} (never phantom A..D!).
    assert parse_mcq_options("Just pick a letter without options listed.") == {}


def test_mcq_still_hidden_and_abstention_regex_precision(tmp_path: Path) -> None:
    img = _make_rgb_png(tmp_path / "m.png")
    skips: Counter[str] = Counter()

    # 1) Unparseable MCQ options -> skipped instead of phantom A-D!
    bad_opts = {
        "id": "mcq_no_opts",
        "family_id": "f1",
        "task_family": "T1",
        "mode": "mcq_bare",
        "images": [img.name],
        "question": "Is the mug there?",
        "answer": "(A)",
    }
    assert build_pairs_for_record(bad_opts, base_dir=tmp_path, skip_counts=skips) == []
    assert skips["mcq_options_unparseable_or_missing_gold"] == 1

    # 2) `still_hidden` MCQ with "Cannot be determined" -> classified as hidden_overconfident!
    sh_mcq = {
        "id": "mcq_sh",
        "family_id": "f2",
        "task_family": "T2",
        "sub_bucket": "still_hidden",
        "mode": "mcq_bare",
        "images": [img.name, img.name],
        "question": "Status?\n(A) Present  (B) Absent  (C) Cannot be determined",
        "answer": "(C)",
    }
    sh_pairs = build_pairs_for_record(sh_mcq, base_dir=tmp_path, skip_counts=skips)
    assert len(sh_pairs) == 1
    assert sh_pairs[0]["pair_type"] == "hidden_overconfident"
    assert sh_pairs[0]["rejected_text"] in {"(A)", "(B)"}

    # 3) Concrete multi-view option affirming visibility MUST NOT be treated as abstention!
    mv_mcq = {
        "id": "mcq_mv",
        "family_id": "f3",
        "task_family": "T2",
        "sub_bucket": "reveals",
        "mode": "mcq_bare",
        "images": [img.name, img.name],
        "question": (
            "Which view shows it?\n"
            "(A) Visible in photo 2, occluded in photo 1\n"
            "(B) Visible in photo 1, occluded in photo 2\n"
            "(C) Insufficient information"
        ),
        "answer": "(A)",
    }
    mv_pairs = {p["pair_type"]: p for p in build_pairs_for_record(mv_mcq, base_dir=tmp_path)}
    assert mv_pairs["t2_stale_t1_belief"]["rejected_text"] == "(C)"
    assert mv_pairs["visible_wrong_answer"]["rejected_text"] == "(B)"

    # 4) Concrete spatial predicate "Hidden behind the box" without explicit abstention_option is NOT abstention!
    pred_mcq = {
        "id": "mcq_pred",
        "family_id": "f4",
        "task_family": "T1",
        "sub_bucket": "clear_visible",
        "mode": "mcq_bare",
        "images": [img.name],
        "question": "Where is the ball?\n(A) In front of the box  (B) Hidden behind the box  (C) Atop the shelf",
        "answer": "(A)",
    }
    pred_pairs = build_pairs_for_record(pred_mcq, base_dir=tmp_path)
    assert [p["pair_type"] for p in pred_pairs] == ["visible_wrong_answer"]

    # 5) Hidden MCQ WITHOUT an abstention option (forced-choice hidden!) -> SKIPPED (privilege-free!).
    fc_hidden = {
        "id": "mcq_fc_hid",
        "family_id": "f5",
        "task_family": "T1",
        "evidence": "still_hidden",
        "mode": "mcq_bare",
        "images": [img.name],
        "question": "Where is it?\n(A) On the left  (B) On the right",
        "answer": "(A)",
    }
    assert build_pairs_for_record(fc_hidden, base_dir=tmp_path, skip_counts=skips) == []
    assert skips["mcq_hidden_without_abstention_skipped"] == 1


def test_all_pair_categories_explicit_valid_next_and_valid_seen(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    records = _sample_records(img_dir)
    by_id: dict[str, list[dict[str, Any]]] = {}
    skips: Counter[str] = Counter()
    for rec in records:
        by_id[rec["id"]] = build_pairs_for_record(rec, base_dir=tmp_path, seed=42, skip_counts=skips)

    t1_hid = {p["pair_type"]: p for p in by_id["t1_hid_insp"]}
    assert set(t1_hid) == {"hidden_overconfident", "t1_wrong_next_view"}
    wn = _parse_inspect(t1_hid["t1_wrong_next_view"]["rejected_text"])
    assert wn["next"] in ("right", "behind")

    # T3 false abstention is OFF by default (for both left/right AND yes/no!).
    assert {p["pair_type"] for p in by_id["t3_subj_insp"]} == {"t3_perspective_flip"}
    assert {p["pair_type"] for p in by_id["t3_vis_mcq"]} == {"t3_perspective_flip"}
    t3_yn = {
        "id": "t3_yn_vis",
        "family_id": "f_t3_yn",
        "task_family": "T3",
        "mode": "inspect",
        "images": ["imgs/img1.png"],
        "question": "[TRACE Inspect]\nFrom the chair's side, is the lamp present?",
        "answer": format_inspect_response("visible", "photo1", "yes", "none"),
    }
    assert {p["pair_type"] for p in build_pairs_for_record(t3_yn, base_dir=tmp_path)} == {"visible_wrong_answer"}
    assert {
        p["pair_type"] for p in build_pairs_for_record(t3_yn, base_dir=tmp_path, include_t3_false_abstention=True)
    } == {"visible_wrong_answer", "visible_false_abstention"}

    # T2 reveals / order swap -> exact ΔL == 0 chars & tokens on t2_seen_provenance_flip.
    t2_rev = {p["pair_type"]: p for p in by_id["t2_rev_insp"]}
    assert set(t2_rev) == {"t2_stale_t1_belief", "t2_seen_provenance_flip", "visible_wrong_answer"}
    assert t2_rev["t2_seen_provenance_flip"]["delta_len_chars"] == 0
    assert t2_rev["t2_seen_provenance_flip"]["delta_len_tokens"] == 0

    # T2 consistent -> skipped.
    assert "t2_seen_provenance_flip" not in {p["pair_type"] for p in by_id["t2_cons_insp"]}
    assert skips["t2_seen_both_valid"] == 1

    # Missing or unrecognized `valid_next` MUST fail closed (skip wrong_next_view!).
    no_vn = dict(records[0])
    no_vn.pop("valid_next")
    bad_vn = {**no_vn, "valid_next": ["left", "move-right"]}
    s2: Counter[str] = Counter()
    assert {p["pair_type"] for p in build_pairs_for_record(no_vn, base_dir=tmp_path, skip_counts=s2)} == {
        "hidden_overconfident"
    }
    assert {p["pair_type"] for p in build_pairs_for_record(bad_vn, base_dir=tmp_path, skip_counts=s2)} == {
        "hidden_overconfident"
    }
    assert s2["missing_or_invalid_explicit_valid_next"] == 2

    # Missing `valid_seen` with generic sub_bucket="default" MUST fail closed (skip t2_seen_provenance_flip!).
    ambig_t2 = {
        **records[4],
        "id": "t2_ambig",
        "sub_bucket": "default",
    }
    ambig_t2.pop("valid_seen")
    assert "t2_seen_provenance_flip" not in {
        p["pair_type"] for p in build_pairs_for_record(ambig_t2, base_dir=tmp_path, skip_counts=s2)
    }
    assert s2["missing_explicit_valid_seen:missing"] == 1

    # All 4 moves valid -> falls back to "none".
    all4 = {**records[6], "id": "t2_all4", "valid_next": list(MOVE_NEXT_VIEW_ACTIONS)}
    all4_p = {p["pair_type"]: p for p in build_pairs_for_record(all4, base_dir=tmp_path)}
    assert _parse_inspect(all4_p["t2_wrong_next_view"]["rejected_text"])["next"] == "none"


def test_strict_privilege_free_gating_all_modes_and_balance(tmp_path: Path) -> None:
    img = _make_rgb_png(tmp_path / "h.png")
    skips: Counter[str] = Counter()

    # 1) Hidden inspect leaking concrete gold_answer="left" -> SKIPPED!
    leaky_insp = {
        "id": "insp_leak",
        "family_id": "fl1",
        "task_family": "T1",
        "mode": "inspect",
        "images": [img.name],
        "question": "[TRACE Inspect]\nIs the mug left or right?",
        "answer": format_inspect_response("hidden", "none", "left", "right"),
        "valid_next": ["right"],
    }
    assert build_pairs_for_record(leaky_insp, base_dir=tmp_path, skip_counts=skips) == []
    assert skips["inspect_hidden_non_abstention_skipped"] == 1

    # 2) Absent inspect with inconsistent seen/next -> SKIPPED!
    bad_absent = {
        "id": "abs_bad",
        "family_id": "fl2",
        "task_family": "T1",
        "mode": "inspect",
        "images": [img.name],
        "question": "[TRACE Inspect]\nIs the mug present?",
        "answer": format_inspect_response("absent", "photo1", "no", "none"),
    }
    assert build_pairs_for_record(bad_absent, base_dir=tmp_path, skip_counts=skips) == []
    assert skips["inspect_absent_inconsistent_fields_skipped"] == 1

    # 3) Unanswerable NL `yes_no` / `short_answer` (even with `rejected_answer`!) -> SKIPPED & rejected_answer ignored!
    unans_sa = {
        "id": "nl_sa_unans",
        "family_id": "fl3",
        "task_family": "T1",
        "mode": "short_answer",
        "is_unanswerable": True,
        "images": [img.name],
        "question": "Where is the mug?",
        "answer": "The area to the left of the box is occluded.",
        "rejected_answer": "The mug is right behind the box.",
    }
    assert build_pairs_for_record(unans_sa, base_dir=tmp_path, skip_counts=skips) == []
    assert skips["ignored_unanswerable_rejected_answer"] == 1
    assert skips["nl_unanswerable_forced_choice_skipped"] == 1

    unans_oa = {
        "id": "nl_oa_unans",
        "family_id": "fl4",
        "task_family": "T1",
        "mode": "open_abstain",
        "is_unanswerable": True,
        "images": [img.name],
        "question": "Is the mug there?",
        "answer": "Cannot tell.",
        "rejected_answer": "Yes, right there.",
    }
    assert build_pairs_for_record(unans_oa, base_dir=tmp_path, include_open_abstain=True, skip_counts=skips) == []
    assert skips["ignored_unanswerable_rejected_answer"] == 2

    # 4) Byte-identical hidden outputs under opposite privileged oracle labels + 50/50 balance!
    base = {
        "id": "hid_priv_0",
        "family_id": "fp0",
        "task_family": "T1",
        "sub_bucket": "hidden",
        "mode": "inspect",
        "question_kind": "presence",
        "images": [img.name],
        "question": "[TRACE Inspect]\nIs the cube on the desk?",
        "answer": format_inspect_response("hidden", "none", "unknown", "right"),
        "valid_next": ["right"],
    }
    pa = build_pairs_for_record({**base, "extra": {"oracle_answer": "yes"}}, base_dir=tmp_path, seed=123)
    pb = build_pairs_for_record({**base, "extra": {"oracle_answer": "no"}}, base_dir=tmp_path, seed=123)
    assert [(p["pair_type"], p["rejected_text"]) for p in pa] == [(p["pair_type"], p["rejected_text"]) for p in pb]

    pres_counts: Counter[str] = Counter()
    side_counts: Counter[str] = Counter()
    for i in range(80):
        op = next(
            p
            for p in build_pairs_for_record(
                {**base, "id": f"hp_{i}", "question_kind": "presence"}, base_dir=tmp_path, seed=99
            )
            if p["pair_type"] == "hidden_overconfident"
        )
        os_ = next(
            p
            for p in build_pairs_for_record(
                {**base, "id": f"hs_{i}", "question_kind": "side"}, base_dir=tmp_path, seed=99
            )
            if p["pair_type"] == "hidden_overconfident"
        )
        pres_counts[_parse_inspect(op["rejected_text"])["answer"]] += 1
        side_counts[_parse_inspect(os_["rejected_text"])["answer"]] += 1
    assert 24 <= pres_counts["yes"] <= 56
    assert 24 <= side_counts["left"] <= 56


def test_halo_130_vlm_smpo_features_map_default_no_margin_no_placeholder_test(tmp_path: Path) -> None:
    """Verify default 4-column train-only DatasetDict maps straight into real Halo 1.3.0 `VLM_SMPO_FEATURES`!"""
    records = _sample_records(tmp_path / "imgs")
    jp = _write_jsonl(tmp_path / "records.jsonl", records)
    out_dir = tmp_path / "out_smpo"

    summary = build_smpo_dataset(
        inputs=[jp],
        output_dir=out_dir,
        prompt_profile="mixed",
        p1_ratio=0.50,
        seed=42,
        val_ratio=0.0,
        writer_batch_size=4,
    )
    # Default: NO `margin` column, NO placeholder `test` split!
    assert summary["include_margin"] is False
    assert summary["dataset_columns"] == ["images", "prompt", "chosen", "rejected"]
    assert summary["test_is_placeholder"] is False
    assert summary["split_meta"]["has_test_split"] is False
    assert set(summary["split_counts"].keys()) == {"train"}
    assert summary["roundtrip_row0_verified"] is True
    assert summary["privilege_free_audit"]["verified"] is True
    assert summary["abstention_balance"]["abstain_chosen_count"] > 0
    assert summary["abstention_balance"]["abstain_rejected_count"] > 0
    assert not (out_dir / ".tmp_hf_generator_cache").exists()
    assert not (out_dir / ".tmp_hf_dataset_stage").exists()

    ds_dict = load_from_disk(str(out_dir / "hf_dataset"))
    assert isinstance(ds_dict, DatasetDict)
    assert list(ds_dict.keys()) == ["train"]
    assert ds_dict["train"].column_names == ["images", "prompt", "chosen", "rejected"]
    assert ds_dict["train"].features["images"] == Sequence(HFImage())

    # 1) REAL Halo 1.3.0 drop_empty_reply_pairs_from_splits handles absent "test" -> returns (train, None)!
    train_filtered, test_filtered = drop_empty_reply_pairs_from_splits(ds_dict, num_proc=None)
    assert len(train_filtered) == len(ds_dict["train"])
    assert test_filtered is None

    # 2) REAL Halo 1.3.0 `Dataset.map(tokenize_vlm_preference_row, remove_columns=..., features=VLM_SMPO_FEATURES)`!
    good_proc = _FakeGemma4Processor(break_prefix=False)
    mapped = train_filtered.map(
        partial(
            tokenize_vlm_preference_row,
            processing_class=good_proc,
            max_prompt_length=3072,
            max_completion_length=1024,
            truncation_mode="keep_end",
        ),
        remove_columns=train_filtered.column_names,
        features=VLM_SMPO_FEATURES,
    )
    assert mapped.column_names == list(VLM_SMPO_FEATURES.keys())
    assert len(mapped) == len(train_filtered)
    for raw_row, tok_row in zip(train_filtered, mapped, strict=True):
        verify_vlm_row_schema(raw_row, require_margin=False)
        pt, (cs, rs) = verify_row_prefix_invariance(
            raw_row, lambda hist: good_proc.apply_chat_template(hist, tokenize=False)
        )
        assert tok_row["prompt_text"] == pt
        assert cs.strip() and rs.strip() and cs != rs
        assert tok_row[PROMPT_OVERLAP_COLUMN] >= 0
        assert len(tok_row["images"]) == len(raw_row["images"])
        assert tok_row["chosen_input_ids"] != tok_row["rejected_input_ids"]

        prompt_hist, pil_imgs, completions = split_vlm_preference_row(raw_row, "VLM SMPO row")
        pt2, _ = render_prompt_completions(
            lambda hist: good_proc.apply_chat_template(hist, tokenize=False), prompt_hist, completions.items()
        )
        assert pt2 == pt and len(pil_imgs) == len(raw_row["images"])

    # 3) Negative (B2) check: broken chat template mutating earlier prompt prefix MUST raise ValueError!
    with pytest.raises(ValueError, match="prefix"):
        tokenize_vlm_preference_row(
            train_filtered[0],
            _FakeGemma4Processor(break_prefix=True),  # type: ignore[arg-type]
            max_prompt_length=3072,
            max_completion_length=1024,
            truncation_mode="keep_end",
        )

    # 4) Provenance JSONL contains `margin_hint` + all required columns, aligned 1:1 with train.
    prov_rows = [
        json.loads(ln)
        for ln in (out_dir / "smpo_pairs_provenance.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(prov_rows) == len(train_filtered)
    for r in prov_rows:
        for req in PROVENANCE_REQUIRED_FIELDS:
            assert req in r
        assert pytest.approx(DEFAULT_PAIR_MARGINS[r["pair_type"]], abs=1e-5) == r["margin_hint"]
    assert len({r["prompt_profile"] for r in prov_rows if r["bundle_id"] == "bnd_d_01"}) == 1

    # 5) Opt-in `--emit-placeholder-test` does NOT double-count image_encoding_stats, and opt-in `--include-margin` emits float32!
    out_opt = tmp_path / "out_opt"
    sum_opt = build_smpo_dataset(
        inputs=[jp],
        output_dir=out_opt,
        emit_placeholder_test=True,
        include_margin=True,
        seed=42,
    )
    assert sum_opt["test_is_placeholder"] is True
    assert sum_opt["placeholder_test_warning"] is not None
    assert sum_opt["image_encoding_stats"] == summary["image_encoding_stats"]
    ds_opt = load_from_disk(str(out_opt / "hf_dataset"))
    assert ds_opt["train"].features[MARGIN_COLUMN] == Value("float32")
    assert len(ds_opt["test"]) == 1


def test_sealed_firewall_erqa_robospatial_symlinks_nested_records_and_images(tmp_path: Path) -> None:
    ok_img = _make_rgb_png(tmp_path / "ok.png")
    good_rec = {
        "id": "r1",
        "family_id": "f1",
        "task_family": "T1",
        "mode": "mcq_bare",
        "images": [ok_img.name],
        "question": "Pick:\n(A) Yes  (B) No",
        "answer": "(A)",
    }

    # 1) Newly added benchmark markers: ERQA, RoboSpatial-Home, tless_real_val, general_check, cf_synth.
    for bad_name in (
        "erqa_400.jsonl",
        "robospatial-home.jsonl",
        "RoboSpatial_Home_eval.jsonl",
        "tless_real_val.jsonl",
        "general_check_150.jsonl",
        "v5_cf_synth_p4d.jsonl",
        "freeform_real_panel.jsonl",
        "ycbv_sealed_cf_real.jsonl",
    ):
        bp = _write_jsonl(tmp_path / bad_name, [good_rec])
        with pytest.raises(ValueError, match="sealed"):
            build_smpo_dataset(inputs=[bp], output_dir=tmp_path / f"out_{bad_name}")

    # 2) Clean JSONL referencing an image inside a sealed folder!
    sealed_img = _make_rgb_png(tmp_path / "ycbv_sealed_cf_real" / "0001.png")
    img_ref_jsonl = _write_jsonl(
        tmp_path / "clean_name.jsonl",
        [{**good_rec, "images": [str(sealed_img)]}],
    )
    with pytest.raises(ValueError, match="sealed"):
        build_smpo_dataset(inputs=[img_ref_jsonl], output_dir=tmp_path / "out_simg")

    # 3) Top-level `partition: "train"` CANNOT mask nested `certificate.partition: "sealed_test_v2"` or `source: "ERQA"`!
    masked_rec = {**good_rec, "partition": "train", "certificate": {"partition": "sealed-test-v2"}}
    with pytest.raises(ValueError, match="sealed"):
        build_pairs_for_record(masked_rec, base_dir=tmp_path)

    erqa_rec = {**good_rec, "meta": {"benchmark": "FlagEval/ERQA"}}
    with pytest.raises(ValueError, match="sealed"):
        build_pairs_for_record(erqa_rec, base_dir=tmp_path)

    # 4) Symlink pointing at sealed file (skip if OS lacks symlink privilege).
    real_sealed = _write_jsonl(tmp_path / "sealed_dir_erqa" / "records.jsonl", [good_rec])
    link_path = tmp_path / "harmless_train_link.jsonl"
    try:
        os.symlink(real_sealed, link_path)
    except OSError:
        pytest.skip("OS does not permit unprivileged symlink creation")
    else:
        with pytest.raises(ValueError, match="sealed"):
            build_smpo_dataset(inputs=[link_path], output_dir=tmp_path / "out_link")


def test_sentinel_group_ids_image_leak_grouping_and_split_overshoot_cap(tmp_path: Path) -> None:
    # Unrelated records all carrying `"bundle_id": "none"`, `"pair_group_id": "NULL"`, `"scene_id": "N/A"`
    # MUST NOT merge into one giant connected component!
    rows: list[dict[str, Any]] = []
    for i in range(10):
        im = _make_rgb_png(tmp_path / f"uniq_{i}.png", (i * 20 % 255, 50, 100))
        rows.append(
            {
                "id": f"rec_{i}",
                "family_id": f"fam_{i}",
                "scene_id": "N/A",
                "bundle_id": "none",
                "pair_group_id": "NULL",
                "task_family": "T1",
                "mode": "mcq_bare",
                "images": [im.name],
                "question": "Pick:\n(A) Left  (B) Right",
                "answer": "(A)",
            }
        )
    jp = _write_jsonl(tmp_path / "sentinels.jsonl", rows)
    out = tmp_path / "out_sent"
    summary = build_smpo_dataset(inputs=[jp], output_dir=out, val_ratio=0.20, prompt_profile="mixed", seed=42)
    assert summary["split_meta"]["n_connected_components"] == 10
    assert summary["split_counts"]["test"] == 2
    assert summary["prompt_profile_summary"]["P0"] == 5
    assert summary["prompt_profile_summary"]["P1"] == 5

    # Two questions sharing identical PNG pixels (even under different filenames & family_ids!) MUST NOT split!
    shared_a = _make_rgb_png(tmp_path / "dup_a.png", (77, 88, 99))
    shared_b = _make_rgb_png(tmp_path / "dup_b.png", (77, 88, 99))
    img_rows = [
        {
            "id": "qa",
            "family_id": "fa",
            "task_family": "T1",
            "mode": "mcq_bare",
            "images": [shared_a.name],
            "question": "Q?\n(A) Left  (B) Right",
            "answer": "(A)",
        },
        {
            "id": "qb",
            "family_id": "fb",
            "task_family": "T1",
            "mode": "mcq_bare",
            "images": [shared_b.name],
            "question": "Q?\n(A) Left  (B) Right",
            "answer": "(B)",
        },
    ]
    jp_img = _write_jsonl(tmp_path / "shared_img.jsonl", img_rows)
    with pytest.raises(ValueError, match="at least 2 disjoint"):
        build_smpo_dataset(inputs=[jp_img], output_dir=tmp_path / "out_simg_split", val_ratio=0.50)

    # Overshoot cap: 1 huge group (8 pairs) + 1 medium group (4 pairs) -> val_ratio=0.05 (target=1, max=2) MUST refuse!
    over_rows: list[dict[str, Any]] = []
    for g, cnt in (("big", 8), ("med", 4)):
        for k in range(cnt):
            im = _make_rgb_png(tmp_path / f"ov_{g}_{k}.png", (k * 15, 10 if g == "big" else 200, 30))
            over_rows.append(
                {
                    "id": f"ov_{g}_{k}",
                    "family_id": f"fam_{g}",
                    "task_family": "T1",
                    "mode": "mcq_bare",
                    "images": [im.name],
                    "question": "Q?\n(A) Yes  (B) No",
                    "answer": "(A)",
                }
            )
    jp_ov = _write_jsonl(tmp_path / "overshoot.jsonl", over_rows)
    with pytest.raises(ValueError, match="overshoot cap"):
        build_smpo_dataset(inputs=[jp_ov], output_dir=tmp_path / "out_ov", val_ratio=0.05)


def test_png_passthrough_trns_exif_corrupt_rejection_and_content_fingerprint(tmp_path: Path) -> None:
    rgb_p = _make_rgb_png(tmp_path / "rgb.png", (10, 20, 30), size=(24, 16))
    rgba_p = _make_rgba_png(tmp_path / "rgba.png", size=(20, 14))
    trns_p = _make_trns_rgb_png(tmp_path / "trns.png", size=(18, 12))
    rot_p = _make_exif_rotated_png(tmp_path / "rot.png", size=(24, 12))
    raw_rgb = rgb_p.read_bytes()

    rows = [
        {
            "id": f"r_{name}",
            "family_id": f"f_{name}",
            "task_family": "T1",
            "mode": "mcq_bare",
            "images": [path.name],
            "question": "Pick:\n(A) Left  (B) Right",
            "answer": "(A)",
        }
        for name, path in (("rgb", rgb_p), ("rgba", rgba_p), ("trns", trns_p), ("rot", rot_p))
    ]
    jp = _write_jsonl(tmp_path / "imgs.jsonl", rows)
    out = tmp_path / "out_img"
    s1 = build_smpo_dataset(inputs=[jp], output_dir=out, prompt_profile="P0", seed=1)
    assert s1["image_encoding_stats"] == {"png_passthrough": 1, "reencoded_png": 3}

    ds_raw = load_from_disk(str(out / "hf_dataset"))["train"].cast_column("images", Sequence(HFImage(decode=False)))
    ds_dec = load_from_disk(str(out / "hf_dataset"))["train"]
    prov = [
        json.loads(ln)
        for ln in (out / "smpo_pairs_provenance.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    for rr, dr, meta in zip(ds_raw, ds_dec, prov, strict=True):
        assert dr["images"][0].mode == "RGB"
        if meta["source_record_id"] == "r_rgb":
            assert rr["images"][0]["bytes"] == raw_rgb
        elif meta["source_record_id"] == "r_rot":
            assert dr["images"][0].size == (12, 24)

    # Regenerate `rgb.png` with different pixels & same text -> fingerprint MUST change (no stale cache)!
    _make_rgb_png(rgb_p, (220, 10, 10), size=(24, 16))
    s2 = build_smpo_dataset(inputs=[jp], output_dir=out, prompt_profile="P0", seed=1)
    assert s2["fingerprints"]["train"] != s1["fingerprints"]["train"]

    # Truncated/corrupt PNG MUST fail closed instead of streaming raw corrupt bytes!
    corrupt_p = tmp_path / "corrupt.png"
    corrupt_p.write_bytes(raw_rgb[: len(raw_rgb) // 2])
    jp_bad = _write_jsonl(
        tmp_path / "corrupt.jsonl",
        [{**rows[0], "id": "r_bad", "images": [corrupt_p.name]}],
    )
    with pytest.raises(ValueError, match="Corrupt or unreadable"):
        build_smpo_dataset(inputs=[jp_bad], output_dir=tmp_path / "out_bad")


def test_tar_security_bounds_ads_colon_reserved_dup_bomb_and_image_escape(tmp_path: Path) -> None:
    def _make_tar(name: str, entries: list[tuple[str, bytes]]) -> Path:
        tp = tmp_path / name
        with tarfile.open(tp, "w:gz") as tf:
            for ename, payload in entries:
                info = tarfile.TarInfo(name=ename)
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
        return tp

    # Traversal, nested NTFS ADS colon, Windows reserved name, duplicate member, sealed member, bomb caps!
    with pytest.raises(ValueError, match="traversal"):
        build_smpo_dataset(inputs=[_make_tar("t1.tar.gz", [("../esc.jsonl", b"{}\n")])], output_dir=tmp_path / "o1")
    with pytest.raises(ValueError, match="colon"):
        build_smpo_dataset(
            inputs=[_make_tar("t2.tar.gz", [("sub/file.png:stream", b"x")])], output_dir=tmp_path / "o2"
        )
    with pytest.raises(ValueError, match="reserved"):
        build_smpo_dataset(inputs=[_make_tar("t3.tar.gz", [("sub/CON.jsonl", b"{}\n")])], output_dir=tmp_path / "o3")
    with pytest.raises(ValueError, match="Duplicate"):
        build_smpo_dataset(
            inputs=[_make_tar("t4.tar.gz", [("records.jsonl", b"{}\n"), ("records.jsonl", b"{}\n")])],
            output_dir=tmp_path / "o4",
        )
    with pytest.raises(ValueError, match="sealed"):
        build_smpo_dataset(
            inputs=[_make_tar("t5.tar.gz", [("erqa/records.jsonl", b"{}\n")])], output_dir=tmp_path / "o5"
        )
    with pytest.raises(ValueError, match="member-count"):
        build_smpo_dataset(
            inputs=[_make_tar("t6.tar.gz", [("a.txt", b"1"), ("b.txt", b"2"), ("c.txt", b"3")])],
            output_dir=tmp_path / "o6",
            tar_max_members=2,
        )
    with pytest.raises(ValueError, match="total-byte"):
        build_smpo_dataset(
            inputs=[_make_tar("t7.tar.gz", [("big.bin", b"0" * 1024)])],
            output_dir=tmp_path / "o7",
            tar_max_bytes=512,
        )

    # Tar `records.jsonl` referencing host image OUTSIDE extracted archive MUST fail closed!
    host_img = _make_rgb_png(tmp_path / "host_secret.png")
    esc_rec = json.dumps(
        {
            "id": "esc1",
            "family_id": "ef1",
            "task_family": "T1",
            "mode": "mcq_bare",
            "images": [str(host_img)],
            "question": "Pick:\n(A) Yes  (B) No",
            "answer": "(A)",
        }
    ).encode("utf-8")
    with pytest.raises(ValueError, match="outside archive root"):
        build_smpo_dataset(
            inputs=[_make_tar("t8.tar.gz", [("records.jsonl", esc_rec + b"\n")])], output_dir=tmp_path / "o8"
        )


def test_conservative_prompt_budget_literal_image_token_unbiased_cap_and_dup_dedup(tmp_path: Path) -> None:
    p1 = _make_rgb_png(tmp_path / "v1.png", (10, 40, 80))
    p2 = _make_rgb_png(tmp_path / "v2.png", (80, 40, 10))
    assert estimate_prompt_tokens_conservative("1344x960", 1) > 560 + 6 + 32 + 8

    # Literal `<image>` in text rejected!
    skips: Counter[str] = Counter()
    lit_rec = {
        "id": "lit_1",
        "family_id": "fl",
        "task_family": "T1",
        "mode": "mcq_bare",
        "images": [p1.name],
        "question": "<image> Pick:\n(A) Left  (B) Right",
        "answer": "(A)",
    }
    assert build_pairs_for_record(lit_rec, base_dir=tmp_path, skip_counts=skips) == []
    assert skips["literal_image_token_in_text"] == 1

    # Unbiased `--max-pairs-per-record 1` shuffle yields diverse pair types across 30 T2 reveals records!
    seen_types: set[str] = set()
    for i in range(30):
        rec = {
            "id": f"t2_cap_{i}",
            "family_id": f"fc_{i}",
            "task_family": "T2",
            "sub_bucket": "reveals",
            "mode": "inspect",
            "images": [p1.name, p2.name],
            "question": "[TRACE Inspect]\nIs the cube present?",
            "answer": format_inspect_response("visible", "photo2", "yes", "none"),
            "valid_seen": ["photo2"],
        }
        ps = build_pairs_for_record(rec, base_dir=tmp_path, max_pairs_per_record=1, seed=42)
        assert len(ps) == 1
        seen_types.add(ps[0]["pair_type"])
    assert seen_types == {"t2_stale_t1_belief", "t2_seen_provenance_flip", "visible_wrong_answer"}

    # Duplicate `record_id` across lines is deduplicated (NOT retained as `__dup2`!).
    dup_rec = {
        "id": "dup_id_1",
        "family_id": "df1",
        "task_family": "T1",
        "mode": "mcq_bare",
        "images": [p1.name],
        "question": "Pick:\n(A) Yes  (B) No",
        "answer": "(A)",
    }
    jp = _write_jsonl(tmp_path / "dups.jsonl", [dup_rec, dup_rec])
    s = build_smpo_dataset(inputs=[jp], output_dir=tmp_path / "out_dup", dry_run=True)
    assert s["unique_real_pairs"] == 1
    assert s["dropped_or_skipped_counts"]["duplicate_source_record_id"] == 1

    # Conflicting domain for identical file path rejected!
    with pytest.raises(ValueError, match="conflicting domains"):
        build_smpo_dataset(inputs=[jp], real_inputs=[jp], output_dir=tmp_path / "out_conflict", dry_run=True)

    # `max_pairs=1` with `target_two_view_ratio` rejected (never clamped upward to 2!).
    with pytest.raises(ValueError, match="max_pairs must be >= 2"):
        build_smpo_dataset(
            inputs=[jp], output_dir=tmp_path / "out_mp1", max_pairs=1, target_two_view_ratio=0.40, dry_run=True
        )


def test_p1_p0_parity_nl_modes_open_abstain_default_off_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    img = _make_rgb_png(tmp_path / "real.png", (15, 25, 35))
    real_rows = [
        {
            "id": "bop_yn",
            "family_id": "rf1",
            "task_family": "T1",
            "mode": "yes_no",
            "images": [img.name],
            "question": "Is the drill on the table?",
            "answer": "Yes.",
        },
        {
            "id": "bop_sa",
            "family_id": "rf2",
            "task_family": "T3",
            "mode": "short_answer",
            "images": [img.name],
            "question": "Left or right?",
            "answer": "On the left.",
        },
        {
            "id": "bop_oa_unans",
            "family_id": "rf3",
            "task_family": "T1",
            "mode": "open_abstain",
            "is_unanswerable": True,
            "images": [img.name],
            "question": "Is the duck visible?",
            "answer": "Cannot tell, it is blocked.",
        },
        {
            "id": "bop_oa_ans",
            "family_id": "rf4",
            "task_family": "T1",
            "mode": "open_abstain",
            "is_unanswerable": False,
            "images": [img.name],
            "question": "Is the duck present?",
            "answer": "The duck is present.",
            "rejected_answer": "Cannot verify if present.",
        },
        {
            "id": "bop_mcq",
            "family_id": "rf5",
            "task_family": "T3",
            "mode": "mcq_bare",
            "images": [img.name],
            "question": "Where?\n(A) Left\n(B) Right",
            "answer": "(B)",
        },
        {
            "id": "bop_insp",
            "family_id": "rf6",
            "task_family": "T1",
            "mode": "inspect",
            "images": [img.name],
            "question": "[TRACE Inspect]\nIs it present?",
            "answer": format_inspect_response("visible", "photo1", "yes", "none"),
        },
    ]
    jp = _write_jsonl(tmp_path / "real_bop.jsonl", real_rows)

    out_def = tmp_path / "out_def"
    s_def = build_smpo_dataset(real_inputs=[jp], output_dir=out_def, prompt_profile="P1", seed=42)
    assert s_def["dropped_or_skipped_counts"]["open_abstain_disabled_default"] == 2
    assert "open_abstain" not in s_def["counts_by_mode"]

    # Opt-in --include-open-abstain activates bidirectional `nl_false_abstention` on answerable row (still skips unans!).
    out_oa = tmp_path / "out_oa"
    rc = main(
        [
            "--real-inputs",
            str(jp),
            "--output-dir",
            str(out_oa),
            "--include-open-abstain",
            "--prompt-profile",
            "P1",
        ]
    )
    assert rc == 0
    s_oa = json.loads(capsys.readouterr().out)
    assert s_oa["counts_by_pair_type"]["nl_false_abstention"] == 1
    assert s_oa["dropped_or_skipped_counts"]["nl_open_abstain_no_unbiased_negative"] == 1

    ds_p1 = load_from_disk(str(out_oa / "hf_dataset"))["train"]
    prov = [
        json.loads(ln)
        for ln in (out_oa / "smpo_pairs_provenance.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    for row, meta in zip(ds_p1, prov, strict=True):
        sys_txt = row["prompt"][0]["content"][0]["text"]
        if meta["mode"] == "inspect":
            assert sys_txt == P1_SYSTEM_PROMPT_INSPECT
        elif meta["mode"] in ("mcq_bare", "mcq_abstention"):
            assert sys_txt == P1_SYSTEM_PROMPT_MCQ
        else:
            assert sys_txt == P1_SYSTEM_PROMPT_NL

    dry_dir = tmp_path / "never_created"
    assert main(["--real-inputs", str(jp), "--output-dir", str(dry_dir), "--dry-run"]) == 0
    assert not dry_dir.exists()
    capsys.readouterr()


def test_grouped_val_split_two_view_ratio_and_determinism(tmp_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for i in range(12):
        im = _make_rgb_png(tmp_path / f"one_{i}.png", (i * 19 % 255, 20, 40))
        for sib in range(2):
            rows.append(
                {
                    "id": f"one_{i}_{sib}",
                    "family_id": f"fam_1v_{i}",
                    "scene_id": f"sc_1v_{i}",
                    "bundle_id": f"bnd_1v_{i}",
                    "pair_group_id": f"pg_1v_{i}",
                    "task_family": "T1",
                    "sub_bucket": "clear_visible",
                    "mode": "mcq_bare",
                    "images": [im.name],
                    "question": "Check:\n(A) Present  (B) Absent  (C) Blocked; cannot verify  (D) Other",
                    "answer": "(A)",
                    "abstention_option": "C",
                }
            )
    for i in range(8):
        ia = _make_rgb_png(tmp_path / f"two_{i}_a.png", (10, i * 29 % 255, 80))
        ib = _make_rgb_png(tmp_path / f"two_{i}_b.png", (80, i * 29 % 255, 10))
        rows.append(
            {
                "id": f"two_{i}",
                "family_id": f"fam_2v_{i}",
                "scene_id": f"sc_2v_{i}",
                "bundle_id": f"bnd_2v_{i}",
                "pair_group_id": f"pg_2v_{i}",
                "task_family": "T2",
                "sub_bucket": "reveals",
                "mode": "inspect",
                "images": [ia.name, ib.name],
                "question": "[TRACE Inspect]\nIs it present across the two photos?",
                "answer": format_inspect_response("visible", "photo2", "yes", "none"),
                "valid_seen": ["photo2"],
            }
        )
    jp = _write_jsonl(tmp_path / "records.jsonl", rows)
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    kwargs = {
        "inputs": [jp],
        "prompt_profile": "P1",
        "seed": 42,
        "val_ratio": 0.25,
        "target_two_view_ratio": 0.40,
        "max_pairs": 40,
    }
    sa = build_smpo_dataset(output_dir=out_a, **kwargs)
    sb = build_smpo_dataset(output_dir=out_b, **kwargs)

    assert sa["unique_real_pairs"] == 40
    assert pytest.approx(0.40, abs=0.05) == sa["view_counts"]["two_view_share"]
    assert sa["fingerprints"] == sb["fingerprints"]
    assert (out_a / "smpo_pairs_provenance.jsonl").read_text(encoding="utf-8") == (
        out_b / "smpo_pairs_provenance.jsonl"
    ).read_text(encoding="utf-8")

    prov = [
        json.loads(ln)
        for ln in (out_a / "smpo_pairs_provenance.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    tr = [r for r in prov if r["split"] == "train"]
    te = [r for r in prov if r["split"] == "test"]
    assert tr and te
    assert len(te) <= sa["split_meta"]["max_allowed_test_rows"]
    for key in ("family_id", "scene_id", "bundle_id", "pair_group_id"):
        assert {r[key] for r in tr} & {r[key] for r in te} == set()


def test_absent_false_abstention_repeat_preserves_groups_and_skips_test(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`absent_false_abstention_repeat` repeats ONLY train `absent_false_abstention` rows deterministically."""
    rows: list[dict[str, Any]] = []
    for i in range(10):
        im = _make_rgb_png(tmp_path / f"abs_{i}.png", (20 + i * 17, 40, 120))
        rows.append(
            {
                "id": f"abs_rec_{i}",
                "family_id": f"fam_abs_{i}",
                "scene_id": f"sc_abs_{i}",
                "bundle_id": f"bnd_abs_{i}",
                "pair_group_id": f"pg_abs_{i}",
                "task_family": "T1",
                "sub_bucket": "clear_absent",
                "mode": "inspect",
                "images": [im.name],
                "question": "[TRACE Inspect]\nIs the target block present on the tray?",
                "answer": format_inspect_response("absent", "none", "no", "none"),
                "valid_seen": ["none"],
            }
        )
    for i in range(6):
        im = _make_rgb_png(tmp_path / f"vis_{i}.png", (180, 30 + i * 21, 50))
        rows.append(
            {
                "id": f"vis_rec_{i}",
                "family_id": f"fam_vis_{i}",
                "scene_id": f"sc_vis_{i}",
                "bundle_id": f"bnd_vis_{i}",
                "pair_group_id": f"pg_vis_{i}",
                "task_family": "T1",
                "sub_bucket": "clear_visible",
                "mode": "mcq_bare",
                "images": [im.name],
                "question": "Check:\n(A) Present  (B) Absent  (C) Blocked; cannot verify  (D) Other",
                "answer": "(A)",
                "abstention_option": "C",
            }
        )
    jp = _write_jsonl(tmp_path / "records.jsonl", rows)

    s1 = build_smpo_dataset(
        inputs=[jp],
        output_dir=tmp_path / "rep1",
        prompt_profile="P1",
        seed=42,
        val_ratio=0.25,
        absent_false_abstention_repeat=1,
    )
    s3_a = build_smpo_dataset(
        inputs=[jp],
        output_dir=tmp_path / "rep3_a",
        prompt_profile="P1",
        seed=42,
        val_ratio=0.25,
        absent_false_abstention_repeat=3,
    )
    s3_b = build_smpo_dataset(
        inputs=[jp],
        output_dir=tmp_path / "rep3_b",
        prompt_profile="P1",
        seed=42,
        val_ratio=0.25,
        absent_false_abstention_repeat=3,
    )

    prov1 = [
        json.loads(ln)
        for ln in (tmp_path / "rep1" / "smpo_pairs_provenance.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    prov3_txt = (tmp_path / "rep3_a" / "smpo_pairs_provenance.jsonl").read_text(encoding="utf-8")
    assert prov3_txt == (tmp_path / "rep3_b" / "smpo_pairs_provenance.jsonl").read_text(encoding="utf-8")
    assert s3_a["fingerprints"] == s3_b["fingerprints"]
    prov3 = [json.loads(ln) for ln in prov3_txt.splitlines() if ln.strip()]

    tr1 = [r for r in prov1 if r["split"] == "train"]
    te1 = [r for r in prov1 if r["split"] == "test"]
    tr3 = [r for r in prov3 if r["split"] == "train"]
    te3 = [r for r in prov3 if r["split"] == "test"]
    assert te1 and te3 and te1 == te3  # test split NEVER repeated!

    tr1_by_type = Counter(r["pair_type"] for r in tr1)
    tr3_by_type = Counter(r["pair_type"] for r in tr3)
    base_afa = tr1_by_type["absent_false_abstention"]
    assert base_afa >= 4
    assert tr3_by_type["absent_false_abstention"] == base_afa * 3
    for pt, cnt in tr1_by_type.items():
        if pt != "absent_false_abstention":
            assert tr3_by_type[pt] == cnt

    # Original rows + #rep2/#rep3 preserve exact grouping IDs and stay disjoint from test.
    tr3_ids = [r["id"] for r in tr3]
    assert len(tr3_ids) == len(set(tr3_ids))
    base_by_id = {r["id"]: r for r in tr1 if r["pair_type"] == "absent_false_abstention"}
    rep_by_id = {r["id"]: r for r in tr3 if r["pair_type"] == "absent_false_abstention"}
    for bid, orig in base_by_id.items():
        for suffix in ("", "#rep2", "#rep3"):
            row = rep_by_id[f"{bid}{suffix}"]
            for gk in ("family_id", "scene_id", "bundle_id", "pair_group_id", "source_record_id"):
                assert row[gk] == orig[gk]
    for gk in ("family_id", "scene_id", "bundle_id", "pair_group_id"):
        assert {r[gk] for r in tr3} & {r[gk] for r in te3} == set()

    assert s1["pair_type_repeat"]["added_repeat_rows"] == 0
    assert s1["unique_real_pairs"] == s1["total_real_pairs"]
    assert s3_a["unique_real_pairs"] == s1["unique_real_pairs"]
    assert s3_a["total_real_pairs"] == s1["unique_real_pairs"] + base_afa * 2
    assert s3_a["pair_type_repeat"] == {
        "absent_false_abstention_repeat": 3,
        "absent_false_abstention_base_train_count": base_afa,
        "absent_false_abstention_post_repeat_train_count": base_afa * 3,
        "added_repeat_rows": base_afa * 2,
        "total_train_rows": len(tr3),
    }

    # Invalid repeat arguments fail closed.
    for bad in (0, -2, True, False):
        with pytest.raises(ValueError, match="absent_false_abstention_repeat"):
            build_smpo_dataset(
                inputs=[jp],
                output_dir=tmp_path / f"bad_{bad}",
                absent_false_abstention_repeat=bad,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="conflicts with include_absent_false_abstention=False"):
        build_smpo_dataset(
            inputs=[jp],
            output_dir=tmp_path / "bad_conflict",
            include_absent_false_abstention=False,
            absent_false_abstention_repeat=2,
        )

    # CLI flag wiring (`--absent-false-abstention-repeat 3`).
    cli_dir = tmp_path / "rep3_cli"
    rc = main(
        [
            "--inputs",
            str(jp),
            "--output-dir",
            str(cli_dir),
            "--prompt-profile",
            "P1",
            "--seed",
            "42",
            "--val-ratio",
            "0.25",
            "--absent-false-abstention-repeat",
            "3",
        ]
    )
    assert rc == 0
    capsys.readouterr()
    cli_sum = json.loads((cli_dir / "smpo_summary.json").read_text(encoding="utf-8"))
    assert cli_sum["pair_type_repeat"] == s3_a["pair_type_repeat"]
    assert cli_sum["fingerprints"] == s3_a["fingerprints"]
