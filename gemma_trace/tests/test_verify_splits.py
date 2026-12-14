"""CPU unit tests for `gemma_trace/scripts/verify_splits.py` domain tagging & secondary synthetic check."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageOps

from gemma_trace.scripts import verify_splits as vs


def _make_smooth_studio_image(seed: int, *, variant: str = "a", mirror: bool = False) -> Image.Image:
    """Create a 128x128 synthetic smooth-wall studio frame with shared low-freq gradient but distinct fine objects.

    Two frames with different `seed`/`variant` share the exact same low-frequency vertical wall/desk
    gradient + broad centered silhouette (so 8x8 DCT pHash and 9x8 dHash collide strongly), while
    differing sharply at 16x16 AC DCT & 64x64 normalized grayscale L1 (simulating disjoint enclosed-room
    synthetic scenes with distinct GSO assets).
    """
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    # Shared strong smooth low-frequency room wall -> desk gradient + left-to-right daylight ramp
    base = 175.0 - 0.55 * yy + 0.25 * xx
    # Broad smooth centered desk/occluder envelope
    if variant == "sym":
        base = 175.0 - 0.55 * yy + 22.0 * np.cos(np.pi * (xx - w / 2.0) / (w / 2.0))
    rng = np.random.default_rng(seed)
    # Distinct mid/high-frequency object textures (invisible to 8x8 DCT / 9x8 dHash, clear at 16x16 DCT & 64x64 L1)
    freq_x = 10.0 + float(rng.integers(2, 10))
    freq_y = 10.0 + float(rng.integers(2, 10))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    hi = 28.0 * np.sin(2.0 * np.pi * freq_x * xx / w + phase) * np.cos(2.0 * np.pi * freq_y * yy / h)
    # Place distinct compact mid-freq blocks in the foreground desk band
    arr = base.copy()
    mask = (yy >= 48) & (yy < 108) & (xx >= 20) & (xx < 108)
    arr[mask] += hi[mask]
    # Add unique sharp high-contrast geometric object cutouts
    for _ in range(8):
        bx = int(rng.integers(22, 92))
        by = int(rng.integers(48, 96))
        bw = int(rng.integers(6, 14))
        bh = int(rng.integers(6, 14))
        delta = float(rng.choice([-45.0, 45.0]))
        arr[by : by + bh, bx : bx + bw] += delta
    rgb = np.stack([arr, arr * 0.98, arr * 0.95], axis=2)
    img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")
    return ImageOps.mirror(img) if mirror else img


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _synth_row(rid: str, img_name: str, *, idx: int, text: str) -> dict[str, Any]:
    return {
        "id": rid,
        "domain": "synthetic",
        "family_id": f"fam_{rid}_{idx:04d}",
        "scene_id": f"sc_{rid}_{idx:04d}",
        "asset_ids": [f"hero_{idx:03d}_unique_object_{rid}"],
        "hdri_id": f"hdri_{rid}_{idx:04d}",
        "template_id": f"tpl_{rid}_{idx:04d}",
        "question": text,
        "images": [img_name],
    }


def _find_disjoint_8x8_colliding_pair() -> tuple[Image.Image, Image.Image]:
    """Build two exact orthogonal-band 64x64->128x128 frames colliding on 8x8 pHash/dHash/mirror but distinct at 16x16."""
    dct64 = vs._build_dct_matrix(64)
    # Shared strong horizontally symmetric low-freq room/desk envelope (even horizontal DCT modes only -> mirror == orig)
    low = np.zeros((64, 64), dtype=np.float64)
    low[0, 0] = 128.0 * 64.0
    for ky in range(8):
        for kx in range(8):
            if ky == 0 and kx == 0:
                continue
            if kx % 2 == 0:
                low[ky, kx] = 240.0 if ((ky + kx // 2) % 2 == 0) else -240.0
            else:
                # Distinct above/below zero median (0 ties!) while tiny vs strong even mode so mirror dHash matches.
                low[ky, kx] = 35.0 if ky < 4 else -35.0
    low[0, 2] = 1600.0

    def _render_with_high_band(seed: int) -> Image.Image:
        spec = low.copy()
        rng = np.random.default_rng(seed)
        # Put independent mid/high-frequency coefficients strictly OUTSIDE [:11, :11] (zero alias into 9x8 dHash!)
        for ky in range(16):
            for kx in range(16):
                if ky >= 12 or kx >= 12:
                    spec[ky, kx] = float(rng.choice([-1.0, 1.0])) * 110.0
        spatial = dct64.T @ spec @ dct64
        spatial_u8 = np.clip(np.rint(spatial), 0, 255).astype(np.uint8)
        rgb = np.stack([spatial_u8, spatial_u8, spatial_u8], axis=2)
        return Image.fromarray(rgb, mode="RGB")

    img_a = _render_with_high_band(101)
    img_b = _render_with_high_band(202)
    assert vs.hash_hamming(vs.compute_dct_phash64(img_a), vs.compute_dct_phash64(img_b)) <= 8
    assert vs.hash_hamming(vs.compute_dhash64(img_a, mirror=False), vs.compute_dhash64(img_b, mirror=False)) <= 6
    assert vs.hash_hamming(vs.compute_dhash64(img_a, mirror=False), vs.compute_dhash64(img_b, mirror=True)) <= 6
    assert vs.hash_hamming(vs.compute_dct_phash256(img_a), vs.compute_dct_phash256(img_b)) > 30
    assert vs.hash_hamming(vs.compute_dct_phash256(img_a), vs.compute_dct_phash256(img_b, mirror=True)) > 30
    ga = vs.compute_gray64_array(img_a)
    gb = vs.compute_gray64_array(img_b)
    assert vs.compute_gray64_l1_metrics(ga, gb)[0] > 0.20
    assert vs.compute_gray64_l1_metrics(ga, gb[:, ::-1])[0] > 0.20
    return img_a, img_b


def test_infer_record_domain_fail_closed_matrix() -> None:
    """Real/replay/unrecognized markers always override synthetic fields; explicit synthetic provenance required."""
    assert vs.infer_record_domain({"domain": "synthetic", "family_id": "fam_1"}, "real_val") == "real"
    assert vs.infer_record_domain({"domain": "synthetic"}, "cf_real") == "real"
    assert vs.infer_record_domain({"domain": "synthetic"}, "general_check") == "replay"
    assert vs.infer_record_domain({"real_scene_id": "hb_001", "family_id": "fam_1"}, "train") == "real"
    assert vs.infer_record_domain({"domain": "real_world", "hdri_id": "h1"}, "train") == "real"
    assert vs.infer_record_domain({"domain": "real-bop", "hdri_id": "h1"}, "train") == "real"
    assert (
        vs.infer_record_domain({"provenance_meta": {"source": "bop_hb_lm"}, "family_id": "fam_1"}, "train") == "real"
    )
    # Word/delimiter-bounded `hb` / `lm` source tokens & `bop_*` asset_ids -> `real` (even with hdri_id).
    assert vs.infer_record_domain({"source": "hb_01", "hdri_id": "h1"}, "train") == "real"
    assert vs.infer_record_domain({"source": "lm_val", "hdri_id": "h1"}, "train") == "real"
    assert vs.infer_record_domain({"provenance_meta": {"asset_ids": ["bop_tless_obj_01"]}}, "train") == "real"
    # Image path real hints (`bop`, `tless`, `ycbv`, `hb`, `lm`, `ocid`) override synthetic domain!
    assert (
        vs.infer_record_domain(
            {"domain": "synthetic", "hdri_id": "h1"},
            "train",
            image_paths=["data/bop/tless/000001/rgb.png"],
        )
        == "real"
    )
    assert vs.infer_record_domain({"domain": "synthetic"}, "train", image_paths=["images/hb/0001.png"]) == "real"
    assert vs.infer_record_domain({"task_family": "replay", "family_id": "fam_1"}, "train") == "replay"
    assert vs.infer_record_domain({"mode": "replay"}, "train") == "replay"
    # Unrecognized or non-string `domain` MUST fail closed to `unknown` (even if `hdri_id` present!).
    assert vs.infer_record_domain({"domain": "photo", "hdri_id": "h1"}, "train") == "unknown"
    assert vs.infer_record_domain({"domain": "captured", "hdri_id": "h1"}, "train") == "unknown"
    assert vs.infer_record_domain({"domain": "tless"}, "train") == "unknown"
    assert vs.infer_record_domain({"domain": ["real"], "hdri_id": "h1"}, "train") == "unknown"
    assert (
        vs.infer_record_domain({"domain": "synthetic", "provenance_meta": {"domain": "photo"}}, "train") == "unknown"
    )
    # Bare partition name, `fam_`/`bnd_`, `bundle_type`, and `certificate` are NOT synthetic provenance!
    assert vs.infer_record_domain({}, "synth_val") == "unknown"
    assert vs.infer_record_domain({}, "cf_synth") == "unknown"
    assert vs.infer_record_domain({"family_id": "fam_train_0001"}, "train") == "unknown"
    assert vs.infer_record_domain({"family_id": "bnd_0001", "bundle_type": "bundle_B_frame"}, "train") == "unknown"
    assert vs.infer_record_domain({"certificate": {"passed": True}}, "train") == "unknown"
    assert vs.infer_record_domain({"id": "row_0", "question": "hello"}, "train") == "unknown"
    # Explicit synthetic provenance succeeds when no real/replay/unrecognized indicators exist.
    assert vs.infer_record_domain({"provenance_meta": {"domain": "synthetic"}}, "train") == "synthetic"
    assert vs.infer_record_domain({"hdri_id": "polyhaven_room_01"}, "train") == "synthetic"
    assert vs.infer_record_domain({"source": "blender_v5"}, "synth_val") == "synthetic"
    assert vs.infer_record_domain({"source": "trace_factory_p4d"}, "cf_synth") == "synthetic"
    # Benign source string containing `palm_` must NOT falsely trigger `lm` -> `real`.
    assert vs.infer_record_domain({"source": "palm_synth_studio"}, "train") == "synthetic"


def test_synth_secondary_clears_disjoint_smooth_wall_studio_scenes(tmp_path: Path) -> None:
    """Disjoint synth<->synth frames colliding on 8x8 pHash/dHash/mirror go to diagnostic, not violations."""
    img_a, img_b = _find_disjoint_8x8_colliding_pair()
    tr_dir = tmp_path / "train"
    va_dir = tmp_path / "synth_val"
    tr_dir.mkdir()
    va_dir.mkdir()
    img_a.save(tr_dir / "a.png")
    img_b.save(va_dir / "b.png")
    tr_j = _write_jsonl(
        tr_dir / "records.jsonl", [_synth_row("tr0", "a.png", idx=1, text="alpha bravo charlie delta")]
    )
    va_j = _write_jsonl(va_dir / "records.jsonl", [_synth_row("va0", "b.png", idx=2, text="echo foxtrot golf hotel")])

    rep = vs.verify_partitions({"train": [tr_j], "synth_val": [va_j]})
    assert rep["passed"] is True
    assert rep["total_violations"] == 0
    assert rep["violation_counts"]["dct_phash"] == 0
    assert rep["violation_counts"]["dhash_orig"] == 0
    assert rep["violation_counts"]["dhash_mirrored"] == 0
    assert rep["diagnostic_synth_studio_lowfreq_count"] == 3  # dct_phash + dhash_orig + dhash_mirrored
    assert len(rep["diagnostic_synth_studio_lowfreq"]) == 3
    assert all(d["confirmed_duplicate"] is False for d in rep["diagnostic_synth_studio_lowfreq"])
    assert rep["partitions"]["train"]["domain_image_counts"] == {"synthetic": 1}

    # Opt-out flag restores raw 8x8 fail-closed behavior.
    rep_strict = vs.verify_partitions({"train": [tr_j], "synth_val": [va_j]}, synth_secondary_check=False)
    assert rep_strict["passed"] is False
    assert rep_strict["violation_counts"]["dct_phash"] == 1
    assert rep_strict["violation_counts"]["dhash_orig"] == 1
    assert rep_strict["violation_counts"]["dhash_mirrored"] == 1
    assert rep_strict["diagnostic_synth_studio_lowfreq_count"] == 0


def test_synth_secondary_catches_true_renamed_reencoded_and_mirrored_copies(tmp_path: Path) -> None:
    """True JPEG/brightness/contrast/mirrored renamed copies between synthetic splits MUST still fail closed."""
    src = _make_smooth_studio_image(777, variant="a")

    def _to_jpeg(im: Image.Image, q: int) -> Image.Image:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=q)
        return Image.open(io.BytesIO(buf.getvalue())).convert("RGB")

    variants: list[tuple[str, Image.Image, str]] = [
        ("jpeg_q40", _to_jpeg(src, 40), "dct_phash"),
        ("bright_1p15", ImageEnhance.Brightness(src).enhance(1.15), "dct_phash"),
        ("contrast_1p15", ImageEnhance.Contrast(src).enhance(1.15), "dhash_orig"),
        ("mirror_jpeg75", _to_jpeg(ImageOps.mirror(src), 75), "dhash_mirrored"),
    ]
    for label, copy_img, expected_key in variants:
        case = tmp_path / label
        (case / "tr").mkdir(parents=True)
        (case / "va").mkdir(parents=True)
        src.save(case / "tr" / "src.png")
        copy_img.save(case / "va" / "copy.png")
        tr_j = _write_jsonl(case / "tr" / "r.jsonl", [_synth_row("tr", "src.png", idx=10, text="one two three four")])
        va_j = _write_jsonl(
            case / "va" / "r.jsonl", [_synth_row("va", "copy.png", idx=20, text="five six seven eight")]
        )

        rep = vs.verify_partitions({"train": [tr_j], "synth_val": [va_j]})
        assert rep["passed"] is False, f"{label} escaped secondary check!"
        assert rep["violation_counts"]["pixel_sha256"] == 0
        assert rep["violation_counts"][expected_key] >= 1, f"{label} missing {expected_key} violation"
        assert rep["violations"][expected_key][0]["secondary_check"]["confirmed_duplicate"] is True


def test_hybrid_arm_h_never_exempts_real_replay_or_unknown_images(tmp_path: Path) -> None:
    """Any pair touching a `real`, `replay`, or `unknown` image enforces strict 8x8 zero tolerance."""
    img_a, img_b = _find_disjoint_8x8_colliding_pair()
    for bad_domain, row_extra in (
        ("real", {"domain": "real", "real_scene_id": "hb_scene_01"}),
        ("replay", {"task_family": "replay", "mode": "replay"}),
        ("unknown", {}),  # untagged row in train must fail closed!
    ):
        case = tmp_path / f"hybrid_{bad_domain}"
        (case / "tr").mkdir(parents=True)
        (case / "va").mkdir(parents=True)
        img_a.save(case / "tr" / "a.png")
        img_b.save(case / "va" / "b.png")
        tr_row: dict[str, Any] = {
            "id": f"tr_{bad_domain}",
            "question": "unique train prompt alpha beta",
            "images": ["a.png"],
            **row_extra,
        }
        va_row = _synth_row("va0", "b.png", idx=99, text="distinct eval query gamma delta")
        tr_j = _write_jsonl(case / "tr" / "r.jsonl", [tr_row])
        va_j = _write_jsonl(case / "va" / "r.jsonl", [va_row])

        rep = vs.verify_partitions({"train": [tr_j], "synth_val": [va_j]})
        assert rep["passed"] is False, f"Hybrid train row with domain={bad_domain!r} was wrongly exempted!"
        assert rep["violation_counts"]["dct_phash"] == 1
        assert rep["violation_counts"]["dhash_orig"] == 1
        assert rep["violation_counts"]["dhash_mirrored"] == 1
        assert rep["diagnostic_synth_studio_lowfreq_count"] == 0
        assert "secondary_check" not in rep["violations"]["dct_phash"][0]


def test_meta_overlap_disables_secondary_relaxation_and_no_25_pair_truncation(tmp_path: Path) -> None:
    """Metadata overlap forces strict 8x8; true duplicate behind >25 benign studio pairs is still caught."""
    img_a, img_b = _find_disjoint_8x8_colliding_pair()

    # Part A: Shared hdri_id disables secondary relaxation on the partition pair.
    meta_case = tmp_path / "meta_overlap"
    (meta_case / "tr").mkdir(parents=True)
    (meta_case / "va").mkdir(parents=True)
    img_a.save(meta_case / "tr" / "a.png")
    img_b.save(meta_case / "va" / "b.png")
    r_tr = _synth_row("tr", "a.png", idx=1, text="red orange yellow green")
    r_va = _synth_row("va", "b.png", idx=2, text="blue indigo violet cyan")
    r_va["hdri_id"] = r_tr["hdri_id"]
    rep_meta = vs.verify_partitions(
        {
            "train": [_write_jsonl(meta_case / "tr" / "r.jsonl", [r_tr])],
            "synth_val": [_write_jsonl(meta_case / "va" / "r.jsonl", [r_va])],
        }
    )
    assert rep_meta["passed"] is False
    assert rep_meta["violation_counts"]["hdri_id"] == 1
    assert rep_meta["violation_counts"]["dct_phash"] == 1
    assert rep_meta["diagnostic_synth_studio_lowfreq_count"] == 0

    # Part B: 30 benign studio low-freq collisions BEFORE 1 true renamed copy (index 30) -> MUST catch index 30!
    trunc_case = tmp_path / "no_truncation"
    (trunc_case / "tr").mkdir(parents=True)
    (trunc_case / "va").mkdir(parents=True)
    img_b.save(trunc_case / "va" / "val_target.png")
    tr_rows: list[dict[str, Any]] = []
    img_a.save(trunc_case / "tr" / "benign.png")
    for k in range(30):
        tr_rows.append(_synth_row(f"ben_{k:02d}", "benign.png", idx=k + 1, text=f"benign prompt number {k} zeta"))
    # Index 30 is a brightness-tweaked true copy of val_target.png (different SHA-256!)
    leak_copy = ImageEnhance.Brightness(img_b).enhance(1.04)
    leak_copy.save(trunc_case / "tr" / "hidden_leak.png")
    tr_rows.append(_synth_row("leak_30", "hidden_leak.png", idx=999, text="unrelated clean text omega"))

    va_rows = [_synth_row("val_0", "val_target.png", idx=500, text="completely different eval sentence")]
    rep_trunc = vs.verify_partitions(
        {
            "train": [_write_jsonl(trunc_case / "tr" / "r.jsonl", tr_rows)],
            "synth_val": [_write_jsonl(trunc_case / "va" / "r.jsonl", va_rows)],
        }
    )
    assert rep_trunc["passed"] is False
    assert rep_trunc["violation_counts"]["pixel_sha256"] == 0
    assert rep_trunc["violation_counts"]["dct_phash"] >= 1
    assert any("leak_30" in v["left_image"] for v in rep_trunc["violations"]["dct_phash"])
    assert rep_trunc["diagnostic_synth_studio_lowfreq_count"] >= 30
    assert len(rep_trunc["diagnostic_synth_studio_lowfreq"]) == 25  # sample list capped at 25


def test_provenance_meta_seven_id_parity_and_real_scene_indexing(tmp_path: Path) -> None:
    """Nested `provenance_meta` participates in all 7 metadata ID checks & `is_real_row = row_domain == 'real'`."""
    img_a, img_b = _find_disjoint_8x8_colliding_pair()
    tr_dir = tmp_path / "tr"
    va_dir = tmp_path / "va"
    tr_dir.mkdir()
    va_dir.mkdir()
    img_a.save(tr_dir / "a.png")
    img_b.save(va_dir / "b.png")

    shared_prov = {
        "domain": "synthetic",
        "asset_ids": ["hero_001_shared_mug"],
        "hdri_id": "hdri_shared_01",
        "template_id": "tpl_shared_01",
        "family_id": "fam_shared_01",
        "scene_id": "sc_shared_01",
    }
    tr_row = {
        "id": "tr_nested",
        "question": "alpha beta gamma delta",
        "images": ["a.png"],
        "provenance_meta": shared_prov,
    }
    va_row = {
        "id": "va_nested",
        "question": "epsilon zeta eta theta",
        "images": ["b.png"],
        "provenance_meta": shared_prov,
    }
    rep = vs.verify_partitions(
        {
            "train": [_write_jsonl(tr_dir / "r.jsonl", [tr_row])],
            "synth_val": [_write_jsonl(va_dir / "r.jsonl", [va_row])],
        }
    )
    assert rep["passed"] is False
    for key in ("asset_id", "asset_family_id", "hdri_id", "template_id", "family_id", "scene_id"):
        assert rep["violation_counts"][key] == 1, f"Nested provenance_meta missed {key} overlap!"
    # Overlap must also force strict 8x8 (secondary relaxation disabled).
    assert rep["violation_counts"]["dct_phash"] == 1
    assert rep["diagnostic_synth_studio_lowfreq_count"] == 0

    # Real row identified solely via `provenance_meta.source="bop_hb_lm"` indexes `provenance_meta.scene_id` into real_scene_ids.
    real_tr = tmp_path / "rtr"
    real_va = tmp_path / "rva"
    real_tr.mkdir()
    real_va.mkdir()
    img_a.save(real_tr / "a.png")
    img_b.save(real_va / "b.png")
    r1 = {
        "id": "r1",
        "question": "unique train real one two",
        "images": ["a.png"],
        "provenance_meta": {"source": "bop_hb_lm", "scene_id": "bop_scene_042"},
    }
    r2 = {
        "id": "r2",
        "question": "unique eval real three four",
        "images": ["b.png"],
        "real_scene_id": "bop_scene_042",
    }
    rep_real = vs.verify_partitions(
        {
            "train": [_write_jsonl(real_tr / "r.jsonl", [r1])],
            "real_val": [_write_jsonl(real_va / "r.jsonl", [r2])],
        }
    )
    assert rep_real["passed"] is False
    assert rep_real["violation_counts"]["real_scene_id"] == 1
    assert rep_real["partitions"]["train"]["domain_image_counts"] == {"real": 1}


def test_stripped_metadata_and_real_image_path_stay_strict_8x8(tmp_path: Path) -> None:
    """Stripped `hf_dataset`-style rows (missing synth IDs) & real image paths NEVER unlock secondary relaxation."""
    img_a, img_b = _find_disjoint_8x8_colliding_pair()

    # Case A: Both sides tagged `domain="synthetic"` but stripped of `asset_ids`/`hdri_id`/`scene_id`/`family_id`.
    case_a = tmp_path / "stripped_partition"
    (case_a / "tr").mkdir(parents=True)
    (case_a / "va").mkdir(parents=True)
    img_a.save(case_a / "tr" / "a.png")
    img_b.save(case_a / "va" / "b.png")
    tr_stripped = {"id": "tr0", "domain": "synthetic", "question": "one two three four", "images": ["a.png"]}
    va_full = _synth_row("va0", "b.png", idx=2, text="five six seven eight")
    rep_a = vs.verify_partitions(
        {
            "train": [_write_jsonl(case_a / "tr" / "r.jsonl", [tr_stripped])],
            "synth_val": [_write_jsonl(case_a / "va" / "r.jsonl", [va_full])],
        }
    )
    assert rep_a["passed"] is False
    assert rep_a["violation_counts"]["dct_phash"] == 1
    assert rep_a["diagnostic_synth_studio_lowfreq_count"] == 0
    assert "secondary_check" not in rep_a["violations"]["dct_phash"][0]

    # Case B: Mixed partition where 1 row has full synth provenance and 1 row is stripped -> stripped row stays strict!
    case_b = tmp_path / "mixed_stripped_row"
    (case_b / "tr").mkdir(parents=True)
    (case_b / "va").mkdir(parents=True)
    distinct = _make_smooth_studio_image(1234, variant="a")
    distinct.save(case_b / "tr" / "clean.png")
    img_a.save(case_b / "tr" / "a.png")
    img_b.save(case_b / "va" / "b.png")
    rep_b = vs.verify_partitions(
        {
            "train": [
                _write_jsonl(
                    case_b / "tr" / "r.jsonl",
                    [
                        _synth_row("tr_full", "clean.png", idx=1, text="nine ten eleven twelve"),
                        {"id": "tr_bare", "domain": "synthetic", "question": "alpha beta gamma", "images": ["a.png"]},
                    ],
                )
            ],
            "synth_val": [_write_jsonl(case_b / "va" / "r.jsonl", [va_full])],
        }
    )
    assert rep_b["passed"] is False
    assert rep_b["violation_counts"]["dct_phash"] == 1
    assert "secondary_check" not in rep_b["violations"]["dct_phash"][0]

    # Case C: Image path under `bop/tless/` forces domain="real" even when JSON says `domain="synthetic"`.
    case_c = tmp_path / "real_img_path"
    (case_c / "tr" / "bop" / "tless").mkdir(parents=True)
    (case_c / "va").mkdir(parents=True)
    img_a.save(case_c / "tr" / "bop" / "tless" / "frame01.png")
    img_b.save(case_c / "va" / "b.png")
    tr_spoof = _synth_row("tr_spoof", "bop/tless/frame01.png", idx=5, text="uno dos tres cuatro")
    rep_c = vs.verify_partitions(
        {
            "train": [_write_jsonl(case_c / "tr" / "r.jsonl", [tr_spoof])],
            "synth_val": [_write_jsonl(case_c / "va" / "r.jsonl", [va_full])],
        }
    )
    assert rep_c["passed"] is False
    assert rep_c["partitions"]["train"]["domain_image_counts"] == {"real": 1}
    assert rep_c["diagnostic_synth_studio_lowfreq_count"] == 0


def test_synth_secondary_candidate_explosion_cap_and_cli_flags(tmp_path: Path) -> None:
    """Exceeding `synth_secondary_max_candidates` fails closed; CLI exposes `--synth-flat-raw-l1-max` & cap flag."""
    img_a, img_b = _find_disjoint_8x8_colliding_pair()
    tr_dir = tmp_path / "tr"
    va_dir = tmp_path / "va"
    tr_dir.mkdir()
    va_dir.mkdir()
    img_a.save(tr_dir / "a.png")
    img_b.save(va_dir / "b.png")
    tr_rows = [_synth_row(f"tr_{i}", "a.png", idx=i + 1, text=f"alpha row {i} zebra") for i in range(4)]
    va_rows = [_synth_row(f"va_{j}", "b.png", idx=j + 100, text=f"omega item {j} quartz") for j in range(3)]
    tr_j = _write_jsonl(tr_dir / "r.jsonl", tr_rows)
    va_j = _write_jsonl(va_dir / "r.jsonl", va_rows)

    # 4 * 3 = 12 candidate pairs > cap=5 -> MUST fail closed with explicit reason!
    rep = vs.verify_partitions({"train": [tr_j], "synth_val": [va_j]}, synth_secondary_max_candidates=5)
    assert rep["passed"] is False
    assert rep["thresholds"]["synth_secondary_max_candidates"] == 5
    first_viol = rep["violations"]["dct_phash"][0]
    assert first_viol["reason"] == "candidate_explosion_exceeded_cap"
    assert first_viol["candidate_count_min"] == 6
    assert first_viol["max_candidates"] == 5

    with pytest.raises(ValueError, match="synth_secondary_max_candidates"):
        vs.verify_partitions({"train": [tr_j], "synth_val": [va_j]}, synth_secondary_max_candidates=0)

    # CLI exposes both `--synth-flat-raw-l1-max` and `--synth-secondary-max-candidates` cleanly.
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "gemma_trace.scripts.verify_splits",
            "--train",
            str(tr_j),
            "--synth-val",
            str(va_j),
            "--synth-flat-raw-l1-max",
            "3.5",
            "--synth-secondary-max-candidates",
            "50",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["passed"] is True
    assert payload["thresholds"]["synth_flat_raw_l1_max"] == 3.5
    assert payload["thresholds"]["synth_secondary_max_candidates"] == 50


def test_untruncated_text_4gram_and_short_prompt_per_scope_counts(tmp_path: Path) -> None:
    """Reports exact un-truncated per-scope & per-pair text counts even when >25 shared n-grams exist (H1)."""
    tr_rows: list[dict[str, Any]] = []
    gc_rows: list[dict[str, Any]] = []
    sv_rows: list[dict[str, Any]] = []

    # 30 alphabetically early non-replay spatial 4-grams shared between train & general_check
    for i in range(30):
        q = f"aaabbb{i:02d} spatial phrase alpha"
        tr_rows.append({"id": f"tr_sp_gc_{i}", "question": q})
        gc_rows.append({"id": f"gc_sp_{i}", "question": q})
    # 2 alphabetically LATE replay_vs_general_check 4-grams (would be hidden by naive sorted[:25]!)
    for j in range(2):
        q = f"zzzreplay{j:02d} leaked general question"
        tr_rows.append({"id": f"tr_rep_{j}", "task_family": "replay", "question": q})
        gc_rows.append({"id": f"gc_rep_{j}", "question": q})
    # 28 spatial 4-grams shared between train & synth_val
    for k in range(28):
        q = f"mmmval{k:02d} synth template text"
        tr_rows.append({"id": f"tr_sv_{k}", "question": q})
        sv_rows.append({"id": f"sv_{k}", "question": q})
    # 27 short prompts (< 4 tokens) shared between train & general_check (26 non-replay + 1 late replay)
    for i in range(26):
        sp = f"aashort{i:02d} one"
        tr_rows.append({"id": f"tr_short_{i}", "question": sp})
        gc_rows.append({"id": f"gc_short_{i}", "question": sp})
    tr_rows.append({"id": "tr_short_rep", "task_family": "replay", "question": "zzshortrep leak"})
    gc_rows.append({"id": "gc_short_rep", "question": "zzshortrep leak"})

    rep = vs.verify_partitions(
        {
            "train": [_write_jsonl(tmp_path / "tr.jsonl", tr_rows)],
            "synth_val": [_write_jsonl(tmp_path / "sv.jsonl", sv_rows)],
            "general_check": [_write_jsonl(tmp_path / "gc.jsonl", gc_rows)],
        }
    )
    assert rep["passed"] is False
    # Sample preview stays capped at 25 per pair (50 total across 2 pairs), backward-compatible with violation_counts.
    assert rep["violation_counts"]["text_4gram"] == 50
    assert len(rep["violations"]["text_4gram"]) == 50
    # Un-truncated totals & per-scope counts expose ALL 60 shared 4-grams (30 + 2 + 28)!
    assert rep["text_4gram_total_count"] == 60
    assert rep["full_violation_counts"]["text_4gram"] == 60
    assert rep["text_4gram_per_scope_counts"] == {
        "replay_vs_general_check": 2,
        "train_non_replay_vs_general_check": 30,
        "train_vs_general_check": 32,
        "train_vs_synth_val": 28,
        "train_vs_eval": 58,
        "total_shared": 60,
    }
    assert rep["text_4gram_per_pair_counts"]["train <-> general_check"] == {
        "total": 32,
        "replay_vs_general_check": 2,
        "non_replay": 30,
        "sample_count": 25,
        "truncated": 7,
    }
    assert rep["text_4gram_per_pair_counts"]["train <-> synth_val"] == {
        "total": 28,
        "replay_vs_general_check": 0,
        "non_replay": 28,
        "sample_count": 25,
        "truncated": 3,
    }
    # Replay leaks are prioritized FIRST inside the general_check sample preview!
    gc_preview = [v for v in rep["violations"]["text_4gram"] if v["pair"] == "train <-> general_check"]
    assert len(gc_preview) == 25
    assert [v["scope"] for v in gc_preview[:2]] == ["replay_vs_general_check", "replay_vs_general_check"]
    # Short-prompt un-truncated counts & preview prioritization match too.
    assert rep["violation_counts"]["text_short_prompt"] == 25
    assert rep["text_short_prompt_total_count"] == 27
    assert rep["full_violation_counts"]["text_short_prompt"] == 27
    assert rep["text_short_prompt_per_scope_counts"]["replay_vs_general_check"] == 1
    assert rep["text_short_prompt_per_scope_counts"]["train_non_replay_vs_general_check"] == 26
    assert rep["text_short_prompt_per_scope_counts"]["train_vs_general_check"] == 27
    assert rep["violations"]["text_short_prompt"][0]["scope"] == "replay_vs_general_check"
    assert rep["full_total_violations"] == 87
