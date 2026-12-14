#!/usr/bin/env python3
r"""Standalone Zero-Leakage Split & Contamination Firewall for TRACE-Factory v5 & TRACE-CF-Bench.

Checks EVERY partition pair across up to 6 named partitions (15 pairs total):
  --train, --synth-val, --real-val, --cf-synth, --cf-real, --general-check

Enforces fail-closed disjointness across every partition pair:
  1. Disjoint metadata IDs:
       - asset_id (excluding explicit allowlisted support plane IDs such as `support_desk_plane`)
       - canonical asset_family_id (via `asset_catalog_v5.asset_family_id` on `source_slug`/`asset_family_id` and `hero_\d+_<slug>`/`clutter_\d+_<slug>`)
       - hdri_id
       - template_id
       - family_id
       - scene_id
       - real_scene_id
  2. Exact image deduplication:
       - Raw file-byte SHA-256
       - EXIF-decoded upright RGB pixel SHA-256
  3. Perceptual image deduplication (pure NumPy, zero external hash deps):
       - 64-bit DCT pHash (Hamming <= 8): 32x32 grayscale -> 2D DCT-II -> top-left 8x8 excluding DC
       - Original 64-bit dHash (Hamming <= 6)
       - Horizontally mirrored 64-bit dHash (Hamming <= 6)
  4. Text 4-gram & short-prompt (< 4 tokens) deduplication:
       - Replay vs General-Check (strict 0 shared word 4-grams + 0 exact normalized short-prompt matches)
       - Train vs Eval questions (strict 0 shared word 4-grams + 0 short-prompt matches after stripping fixed Inspect 4-line schema block)
  5. Non-empty partition enforcement: fails closed if any supplied split file or partition has 0 rows!

Outputs a structured JSON report and exits non-zero (rc=1) on ANY violation!
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

try:
    from datasets import Dataset, DatasetDict, load_from_disk
except ImportError:
    Dataset = None  # type: ignore[assignment,misc]
    DatasetDict = None  # type: ignore[assignment,misc]
    load_from_disk = None  # type: ignore[assignment]

try:
    from gemma_trace.factory.asset_catalog_v5 import asset_family_id as _catalog_asset_family_id
except ImportError:
    _repo_root_str = str(Path(__file__).resolve().parents[2])
    if _repo_root_str not in sys.path:
        sys.path.insert(0, _repo_root_str)
    _catalog_asset_family_id = importlib.import_module("gemma_trace.factory.asset_catalog_v5").asset_family_id

PARTITION_NAMES: tuple[str, ...] = (
    "train",
    "synth_val",
    "real_val",
    "cf_synth",
    "cf_real",
    "general_check",
)

DEFAULT_ALLOWLISTED_ASSET_IDS: frozenset[str] = frozenset(
    {
        "support_desk_plane",
        "desk_plane",
        "table_plane",
        "studio_floor",
    }
)
DEFAULT_PHASH_MAX_HAMMING = 8
DEFAULT_DHASH_MAX_HAMMING = 6
DEFAULT_NGRAM_SIZE = 4
# Calibrated strictly on non-sealed `v5_synth_val_p4d` vs `v5_synth_val_cf_p4d`:
#   - True copies (bundle_A closed, bundle_C sliver, JPEG q40/75, resize 0.5x, bright/contrast 1.15x,
#     blur r=1.5, noise sig=5, mirror+JPEG): dct255_hamming <= 8, gray64_znorm_l1 <= 0.027.
#   - Disjoint smooth-wall studio scenes (270 8x8 hits): dct255_hamming >= 28 (orig) / >= 48 (mir),
#     gray64_znorm_l1 >= 0.173 (orig) / >= 0.286 (mir).
DEFAULT_SYNTH_SECONDARY_PHASH256_MAX_HAMMING = 20
DEFAULT_SYNTH_SECONDARY_GRAY64_ZNORM_L1_MAX = 0.10
DEFAULT_SYNTH_SECONDARY_FLAT_RAW_L1_MAX = 2.5
DEFAULT_SYNTH_SECONDARY_MAX_CANDIDATES = 500_000
_FLAT_GRAY64_STD_FLOOR = 2.0

_REAL_DOMAIN_TOKENS: frozenset[str] = frozenset({"real", "bop", "ocid", "kinect", "external_real"})
_REAL_SOURCE_HINTS: tuple[str, ...] = (
    "bop",
    "tless",
    "t-less",
    "ycbv",
    "ycb-v",
    "hb_lm",
    "hb_kinect",
    "linemod",
    "homebrewed",
    "kinect",
    "ocid",
    "erqa",
    "robospatial",
)
_REAL_SOURCE_SHORT_RE = re.compile(r"(?:^|[^a-z0-9])(?:hb|lm)(?:$|[^a-z0-9])", re.IGNORECASE)
_REAL_IMAGE_PATH_LONG_RE = re.compile(
    r"(?:^|[/\\._-])(?:bop|tless|t-less|ycbv|ycb-v|linemod|homebrewed|kinect|ocid|erqa|robospatial)(?:$|[/\\._-])",
    re.IGNORECASE,
)
_REAL_IMAGE_PATH_SHORT_RE = re.compile(r"(?:^|[/\\])(?:hb|lm)(?:$|[/\\_-])", re.IGNORECASE)
_REPLAY_SOURCE_HINTS: tuple[str, ...] = ("replay", "docvqa", "vqa_ocr", "ocr_vqa", "general_check")
_SYNTH_DOMAIN_TOKENS: frozenset[str] = frozenset({"synthetic", "synth", "blender", "trace_factory"})

_ASSET_ID_KEYS: tuple[str, ...] = (
    "asset_id",
    "asset_ids",
    "target_asset_id",
    "occluder_asset_id",
    "subject_asset_id",
    "anchor_asset_id",
    "clutter_asset_ids",
    "scene_asset_ids",
    "hero_asset_id",
    "mesh_id",
    "mesh_ids",
    "object_asset_ids",
)
_ASSET_FAMILY_ID_KEYS: tuple[str, ...] = (
    "asset_family_id",
    "asset_family_ids",
    "hero_asset_family_id",
    "target_asset_family_id",
    "occluder_asset_family_id",
    "clutter_asset_family_ids",
)
_SOURCE_SLUG_KEYS: tuple[str, ...] = (
    "source_slug",
    "source_slugs",
    "hero_source_slug",
    "target_source_slug",
    "occluder_source_slug",
    "clutter_source_slugs",
    "asset_source_slugs",
)
_PARTITIONED_ASSET_SLUG_RE = re.compile(
    r"^(?:(?:train|val|synth_val|real_val|cf_synth|cf_real|sealed_test|test)[_-]+)?(?:hero|clutter)_\d+_(.+)$",
    re.IGNORECASE,
)
_HDRI_ID_KEYS: tuple[str, ...] = ("hdri_id", "hdri_ids", "environment_hdri_id")
_TEMPLATE_ID_KEYS: tuple[str, ...] = ("template_id", "template_ids", "prompt_template_id")
_FAMILY_ID_KEYS: tuple[str, ...] = ("family_id",)
_SCENE_ID_KEYS: tuple[str, ...] = ("scene_id",)
_REAL_SCENE_ID_KEYS: tuple[str, ...] = ("real_scene_id", "bop_scene_id", "video_id")

_WORD_ALNUM_RE = re.compile(r"[a-z0-9]+")
_TOOL_DECL_BLOCK_RE = re.compile(r"<\|tool>declaration:.*?<tool\|>", re.DOTALL)
_INSPECT_SCHEMA_BLOCK_RE = re.compile(
    r"(?:TRACE\s+Inspect\s*[\u2014\-:]\s*reply\s+with\s+exact\s+4\s+lines\s*:\s*)?"
    r"Evidence\s*:\s*visible\|hidden\|absent\s*"
    r"Seen\s*:\s*photo1\|photo2\|none\s*"
    r"Answer\s*:\s*yes\|no\|unknown\|left\|right\s*"
    r"Next\s*:\s*left\|right\|above\|behind\|none",
    re.IGNORECASE,
)
_INSPECT_HEADER_RE = re.compile(r"\[TRACE\s+Inspect\]", re.IGNORECASE)


def _build_dct_matrix(n: int = 32) -> np.ndarray:
    """Build exact orthogonal N x N 1D DCT-II transform matrix in float64."""
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    mat = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    mat[0, :] *= np.sqrt(1.0 / n)
    mat[1:, :] *= np.sqrt(2.0 / n)
    return mat


_DCT32: np.ndarray = _build_dct_matrix(32)
_DCT64: np.ndarray = _build_dct_matrix(64)
_POPCOUNT_LUT: np.ndarray = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 of raw file bytes on disk."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_pixel_sha256(img: Image.Image) -> str:
    """Compute canonical SHA-256 over EXIF-decoded upright RGB dimensions + raw pixel bytes."""
    upright = ImageOps.exif_transpose(img).convert("RGB")
    h = hashlib.sha256()
    h.update(f"{upright.width}x{upright.height}:".encode())
    h.update(upright.tobytes())
    return h.hexdigest()


def compute_dct_phash64(img: Image.Image) -> int:
    """Compute 64-bit DCT pHash: 32x32 upright grayscale -> pure NumPy 2D DCT-II -> top-left 8x8 excluding DC."""
    upright = ImageOps.exif_transpose(img).convert("L")
    small = upright.resize((32, 32), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float64)
    dct_2d = _DCT32 @ arr @ _DCT32.T
    low_freq = dct_2d[:8, :8].ravel()
    ac_coeffs = low_freq[1:]  # Exclude DC component (0, 0)
    median_ac = float(np.median(ac_coeffs))
    bits = 0
    for idx, val in enumerate(ac_coeffs):
        if val > median_ac:
            bits |= 1 << idx
    return bits


def compute_dhash64(img: Image.Image, *, mirror: bool = False) -> int:
    """Compute 64-bit horizontal difference hash (dHash) on upright (or horizontally mirrored) 9x8 grayscale."""
    upright = ImageOps.exif_transpose(img).convert("L")
    if mirror:
        upright = ImageOps.mirror(upright)
    small = upright.resize((9, 8), Image.Resampling.LANCZOS)
    pixels = small.tobytes()
    bits = 0
    bit_idx = 0
    for y in range(8):
        row_off = y * 9
        for x in range(8):
            if pixels[row_off + x + 1] > pixels[row_off + x]:
                bits |= 1 << bit_idx
            bit_idx += 1
    return bits


def compute_dct_phash256(img: Image.Image, *, mirror: bool = False) -> int:
    """Compute 255-bit AC DCT pHash: 64x64 upright grayscale -> 2D DCT-II -> top-left 16x16 excluding DC."""
    upright = ImageOps.exif_transpose(img).convert("L")
    if mirror:
        upright = ImageOps.mirror(upright)
    small = upright.resize((64, 64), Image.Resampling.LANCZOS)
    arr = np.asarray(small, dtype=np.float64)
    dct_2d = _DCT64 @ arr @ _DCT64.T
    ac_coeffs = dct_2d[:16, :16].ravel()[1:]  # 255 AC components, excluding DC (0, 0)
    median_ac = float(np.median(ac_coeffs))
    bits = 0
    for idx, val in enumerate(ac_coeffs):
        if val > median_ac:
            bits |= 1 << idx
    return bits


def compute_gray64_array(img: Image.Image, *, mirror: bool = False) -> np.ndarray:
    """Return upright (or horizontally mirrored) 64x64 uint8 grayscale array for secondary L1 checks."""
    upright = ImageOps.exif_transpose(img).convert("L")
    if mirror:
        upright = ImageOps.mirror(upright)
    return np.asarray(upright.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8)


def compute_gray64_l1_metrics(arr_a: np.ndarray, arr_b: np.ndarray) -> tuple[float, float, bool]:
    """Return `(znorm_l1, raw_l1_255, is_flat)` between two 64x64 grayscale arrays."""
    fa = arr_a.astype(np.float32, copy=False)
    fb = arr_b.astype(np.float32, copy=False)
    raw_l1 = float(np.mean(np.abs(fa - fb)))
    sa = float(fa.std())
    sb = float(fb.std())
    if min(sa, sb) < _FLAT_GRAY64_STD_FLOOR:
        return raw_l1 / 255.0, raw_l1, True
    za = (fa - float(fa.mean())) / sa
    zb = (fb - float(fb.mean())) / sb
    return float(np.mean(np.abs(za - zb))), raw_l1, False


def _prepare_gray64_stats(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """Pre-compute `(raw_f32, znorm_f32_or_none, is_flat)` once per unique 64x64 grayscale signature."""
    fa = arr.astype(np.float32, copy=False)
    std = float(fa.std())
    if std < _FLAT_GRAY64_STD_FLOOR:
        return fa, None, True
    return fa, (fa - float(fa.mean())) / std, False


def _has_real_image_path_hint(image_paths: Sequence[str | Path]) -> bool:
    for raw_p in image_paths:
        s = str(raw_p).strip()
        if not s:
            continue
        if _REAL_IMAGE_PATH_LONG_RE.search(s) or _REAL_IMAGE_PATH_SHORT_RE.search(s):
            return True
    return False


def _collect_string_values_with_prov(item: dict[str, Any], keys: tuple[str, ...]) -> list[str]:
    """Collect deduplicated non-empty string values from top-level `item` AND nested `item['provenance_meta']`."""
    prov = item.get("provenance_meta")
    boxes: tuple[dict[str, Any], ...] = (item, prov) if isinstance(prov, dict) else (item,)
    out: list[str] = []
    seen: set[str] = set()
    for box in boxes:
        for val in _collect_string_values(box, keys):
            if val not in seen:
                seen.add(val)
                out.append(val)
    return out


def infer_record_domain(
    item: dict[str, Any],
    partition_name: str,
    *,
    image_paths: Sequence[str | Path] = (),
) -> str:
    """Fail-closed per-record domain classifier (`real`, `replay`, `synthetic`, or `unknown`).

    Only returns `synthetic` when the record carries explicit synthetic provenance (`domain` in
    `_SYNTH_DOMAIN_TOKENS`, non-empty `hdri_id`, or `synth`/`blender`/`trace_factory` in source metadata)
    and NO real, replay, or unrecognized/non-string domain indicators.
    """
    pname = partition_name.strip().lower()
    if pname in {"real_val", "cf_real"}:
        return "real"
    if pname == "general_check":
        return "replay"

    prov = item.get("provenance_meta") if isinstance(item.get("provenance_meta"), dict) else {}
    has_explicit_synth_domain = False
    has_unrecognized_domain = False
    for raw_dom in (item.get("domain"), prov.get("domain")):
        if raw_dom is None:
            continue
        if not isinstance(raw_dom, str):
            has_unrecognized_domain = True
            continue
        d = raw_dom.strip().lower()
        if not d:
            continue
        if d in _REAL_DOMAIN_TOKENS or d.startswith(("real_", "real-")):
            return "real"
        if d == "replay":
            return "replay"
        if d in _SYNTH_DOMAIN_TOKENS:
            has_explicit_synth_domain = True
        else:
            has_unrecognized_domain = True

    tf = str(item.get("task_family") or prov.get("task_family") or "").strip().lower()
    mode = str(item.get("mode") or prov.get("mode") or "").strip().lower()
    if tf == "replay" or mode == "replay":
        return "replay"

    src_blob = " ".join(
        str(box.get(k) or "").strip().lower()
        for box in (item, prov)
        for k in ("source", "dataset", "source_dataset", "split_source", "benchmark", "origin")
    )
    if any(tok in src_blob for tok in _REPLAY_SOURCE_HINTS):
        return "replay"
    if _collect_string_values_with_prov(item, _REAL_SCENE_ID_KEYS):
        return "real"
    if any(a.lower().startswith("bop_") for a in _collect_string_values_with_prov(item, _ASSET_ID_KEYS)):
        return "real"
    if any(tok in src_blob for tok in _REAL_SOURCE_HINTS) or _REAL_SOURCE_SHORT_RE.search(src_blob) is not None:
        return "real"
    if image_paths and _has_real_image_path_hint(image_paths):
        return "real"

    if has_unrecognized_domain:
        return "unknown"

    if has_explicit_synth_domain:
        return "synthetic"

    has_hdri = bool(_collect_string_values_with_prov(item, _HDRI_ID_KEYS))
    if has_hdri or "synth" in src_blob or "blender" in src_blob or "trace_factory" in src_blob:
        return "synthetic"

    return "unknown"


def hash_hamming(h1: int, h2: int) -> int:
    """Return Hamming distance between two integer bitmasks (e.g. 64-bit or 255-bit)."""
    return (h1 ^ h2).bit_count()


def _pairwise_hamming_le(
    hashes_a: np.ndarray,
    hashes_b: np.ndarray,
    max_hamming: int,
    *,
    max_pairs: int | None = 25,
) -> list[tuple[int, int, int]]:
    """Fast vectorized lookup returning (idx_a, idx_b, dist) for pairs with Hamming <= max_hamming."""
    if hashes_a.size == 0 or hashes_b.size == 0 or max_hamming < 0:
        return []
    matches: list[tuple[int, int, int]] = []
    # Process in chunks to bound peak RAM even on large partitions.
    chunk = 256
    for start in range(0, hashes_a.size, chunk):
        end = min(start + chunk, hashes_a.size)
        xor_vals = np.bitwise_xor(hashes_a[start:end, None], hashes_b[None, :])
        byte_view = xor_vals.view(np.uint8).reshape(end - start, hashes_b.size, 8)
        dists = _POPCOUNT_LUT[byte_view].sum(axis=2)
        hit_rows, hit_cols = np.where(dists <= max_hamming)
        for r_i, c_i in zip(hit_rows.tolist(), hit_cols.tolist(), strict=True):
            matches.append((start + r_i, c_i, int(dists[r_i, c_i])))
            if max_pairs is not None and len(matches) >= max_pairs:
                return matches
    return matches


def _clean_prompt_for_dedup(
    text: str,
    *,
    strip_inspect_schema: bool = False,
    allowlisted_phrases: tuple[str, ...] = (),
) -> str:
    cleaned = _TOOL_DECL_BLOCK_RE.sub(" ", text)
    if strip_inspect_schema:
        cleaned = _INSPECT_SCHEMA_BLOCK_RE.sub(" ", cleaned)
        cleaned = _INSPECT_HEADER_RE.sub(" ", cleaned)
    for phrase in allowlisted_phrases:
        if phrase:
            cleaned = re.sub(re.escape(phrase), " ", cleaned, flags=re.IGNORECASE)
    return cleaned


def extract_text_ngrams(
    text: str,
    *,
    n: int = DEFAULT_NGRAM_SIZE,
    strip_inspect_schema: bool = False,
    allowlisted_phrases: tuple[str, ...] = (),
) -> set[tuple[str, ...]]:
    """Extract case-insensitive alphanumeric word n-grams for cross-partition text leakage detection."""
    cleaned = _clean_prompt_for_dedup(
        text, strip_inspect_schema=strip_inspect_schema, allowlisted_phrases=allowlisted_phrases
    )
    tokens = _WORD_ALNUM_RE.findall(cleaned.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def extract_short_prompt_key(
    text: str,
    *,
    n: int = DEFAULT_NGRAM_SIZE,
    strip_inspect_schema: bool = False,
    allowlisted_phrases: tuple[str, ...] = (),
) -> str | None:
    """Return normalized exact prompt key for short prompts (< n tokens) that would escape n-gram hashing."""
    cleaned = _clean_prompt_for_dedup(
        text, strip_inspect_schema=strip_inspect_schema, allowlisted_phrases=allowlisted_phrases
    )
    tokens = _WORD_ALNUM_RE.findall(cleaned.lower())
    if not tokens or len(tokens) >= n:
        return None
    norm = re.sub(r"\s+", " ", cleaned.strip().lower()).strip("?!.:;,\"'()[]{}")
    return norm or " ".join(tokens)


def extract_canonical_asset_family_ids(
    item: dict[str, Any],
    *,
    allowlisted_asset_ids_lower: set[str],
) -> list[str]:
    """Extract canonical physical-object `asset_family_id`s from explicit fields & hero_/clutter_ asset_ids."""
    fams: list[str] = []
    seen: set[str] = set()

    def _add_canonical(raw_slug: str, *, already_family: bool = False) -> None:
        s = raw_slug.strip()
        if not s or s.lower() in allowlisted_asset_ids_lower:
            return
        fam = _catalog_asset_family_id(s, {"family_id": s} if already_family else None)
        if fam and fam not in allowlisted_asset_ids_lower and fam not in seen:
            seen.add(fam)
            fams.append(fam)

    prov = item.get("provenance_meta")
    boxes: tuple[dict[str, Any], ...] = (item, prov) if isinstance(prov, dict) else (item,)
    for box in boxes:
        for afid in _collect_string_values(box, _ASSET_FAMILY_ID_KEYS):
            _add_canonical(afid, already_family=True)
        for slug in _collect_string_values(box, _SOURCE_SLUG_KEYS):
            _add_canonical(slug, already_family=False)
        for aid in _collect_string_values(box, _ASSET_ID_KEYS):
            if aid.lower() in allowlisted_asset_ids_lower:
                continue
            m = _PARTITIONED_ASSET_SLUG_RE.match(aid)
            if m is not None:
                _add_canonical(m.group(1), already_family=False)

        for nested_key in ("assets", "objects", "scene_objects"):
            nested = box.get(nested_key)
            if isinstance(nested, list):
                for obj in nested:
                    if not isinstance(obj, dict):
                        continue
                    for afid in _collect_string_values(obj, _ASSET_FAMILY_ID_KEYS):
                        _add_canonical(afid, already_family=True)
                    for slug in _collect_string_values(obj, _SOURCE_SLUG_KEYS):
                        _add_canonical(slug, already_family=False)
                    for aid in _collect_string_values(obj, _ASSET_ID_KEYS):
                        m = _PARTITIONED_ASSET_SLUG_RE.match(aid)
                        if m is not None:
                            _add_canonical(m.group(1), already_family=False)
    return fams


def _collect_string_values(item: dict[str, Any], keys: tuple[str, ...]) -> list[str]:
    out: list[str] = []
    for k in keys:
        val = item.get(k)
        if val is None:
            continue
        if isinstance(val, (list, tuple, set)):
            for elem in val:
                s = str(elem).strip()
                if s:
                    out.append(s)
        else:
            s = str(val).strip()
            if s:
                out.append(s)
    return out


def _extract_user_prompt(item: dict[str, Any]) -> str:
    for key in ("prompt_text", "prompt", "question"):
        val = item.get(key)
        if val:
            return str(val).strip()
    msgs = item.get("messages")
    if isinstance(msgs, list):
        user_msg = next((m for m in msgs if m.get("role") == "user"), None)
        if user_msg is not None:
            content = user_msg.get("content", "")
            if isinstance(content, list):
                return "\n".join(str(p.get("text", "")) for p in content if p.get("type") == "text").strip()
            return str(content).strip()
    return ""


def _resolve_image_path(ref: Any, base_dir: Path | None) -> Path | None:
    if isinstance(ref, Image.Image):
        return None
    if isinstance(ref, dict) and ref.get("path"):
        ref = ref["path"]
    p = Path(str(ref))
    if not p.is_absolute() and base_dir is not None:
        for cand in (base_dir / p, base_dir.parent / p, base_dir.parent.parent / p):
            if cand.exists():
                return cand
        return base_dir / p
    return p


def _iter_partition_records_with_empties(
    paths: list[Path],
) -> tuple[list[tuple[Path | None, dict[str, Any]]], list[str]]:
    """Load records from JSONL files, directories, or HF save_to_disk and report any 0-row input sources."""
    records: list[tuple[Path | None, dict[str, Any]]] = []
    empty_sources: list[str] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Partition input path does not exist: {p}")
        if p.is_dir():
            if (p / "dataset_dict.json").exists() or (p / "dataset_info.json").exists():
                if load_from_disk is None:
                    raise ImportError(f"datasets package required to inspect HF dataset directory {p}")
                loaded = load_from_disk(str(p))
                before = len(records)
                if DatasetDict is not None and isinstance(loaded, DatasetDict):
                    target_split = loaded["train"] if "train" in loaded else next(iter(loaded.values()))
                    for row in target_split:
                        records.append((p, dict(row)))
                else:
                    for row in loaded:
                        records.append((p, dict(row)))
                if len(records) == before:
                    empty_sources.append(str(p))
                continue

            consolidated = p / "records.jsonl"
            train_rec = p / "train_records.jsonl"
            if consolidated.exists():
                jsonl_files = [consolidated]
            elif train_rec.exists():
                jsonl_files = [train_rec]
            else:
                top_level = sorted(
                    fp
                    for fp in p.glob("*.jsonl")
                    if fp.name not in {"certificates.jsonl", "provenance_manifest.jsonl"}
                )
                if top_level:
                    jsonl_files = top_level
                elif (p / "families").is_dir():
                    jsonl_files = sorted((p / "families").glob("*/record.jsonl"))
                else:
                    raise FileNotFoundError(f"No JSONL or HF dataset found in partition directory {p}")
        else:
            jsonl_files = [p]

        for jp in jsonl_files:
            file_rows = 0
            with jp.open("r", encoding="utf-8") as fh:
                for line_no, raw in enumerate(fh, start=1):
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        records.append((jp.parent, json.loads(line)))
                        file_rows += 1
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Malformed JSON at {jp}:{line_no}: {exc}") from exc
            if file_rows == 0:
                empty_sources.append(str(jp))
    return records, empty_sources


def _iter_partition_records(paths: list[Path]) -> list[tuple[Path | None, dict[str, Any]]]:
    """Load records from JSONL files, directories (records.jsonl / families/*/record.jsonl), or HF save_to_disk."""
    records, _ = _iter_partition_records_with_empties(paths)
    return records


@dataclass
class PartitionIndex:
    """Indexed identifiers, exact & perceptual image hashes, and text 4-grams for one named partition."""

    name: str
    sources: list[str]
    row_count: int = 0
    image_count: int = 0
    empty_sources: list[str] = field(default_factory=list)
    asset_ids: dict[str, list[str]] = field(default_factory=dict)
    asset_family_ids: dict[str, list[str]] = field(default_factory=dict)
    hdri_ids: dict[str, list[str]] = field(default_factory=dict)
    template_ids: dict[str, list[str]] = field(default_factory=dict)
    family_ids: dict[str, list[str]] = field(default_factory=dict)
    scene_ids: dict[str, list[str]] = field(default_factory=dict)
    real_scene_ids: dict[str, list[str]] = field(default_factory=dict)
    file_sha256s: dict[str, list[str]] = field(default_factory=dict)
    pixel_sha256s: dict[str, list[str]] = field(default_factory=dict)
    image_labels: list[str] = field(default_factory=list)
    image_domains: list[str] = field(default_factory=list)
    image_has_synth_provenance: list[bool] = field(default_factory=list)
    dct_phashes: list[int] = field(default_factory=list)
    dhashes_orig: list[int] = field(default_factory=list)
    dhashes_mirror: list[int] = field(default_factory=list)
    image_sig_indices: list[int] = field(default_factory=list)
    unique_dct256_orig: list[int] = field(default_factory=list)
    unique_dct256_mirror: list[int] = field(default_factory=list)
    unique_gray64_orig: list[np.ndarray] = field(default_factory=list)
    unique_gray64_stats: list[tuple[np.ndarray, np.ndarray | None, bool]] = field(default_factory=list)
    domain_image_counts: dict[str, int] = field(default_factory=dict)
    all_4grams: dict[tuple[str, ...], list[str]] = field(default_factory=dict)
    replay_4grams: dict[tuple[str, ...], list[str]] = field(default_factory=dict)
    short_prompts: dict[str, list[str]] = field(default_factory=dict)
    replay_short_prompts: dict[str, list[str]] = field(default_factory=dict)


def index_partition(
    name: str,
    paths: list[Path],
    *,
    allowlisted_asset_ids: frozenset[str] = DEFAULT_ALLOWLISTED_ASSET_IDS,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
    allowlisted_phrases: tuple[str, ...] = (),
) -> PartitionIndex:
    """Load and index all metadata IDs, exact/perceptual image hashes, and text 4-grams for a partition."""
    allow_norm = {a.strip().lower() for a in allowlisted_asset_ids if a.strip()}
    idx = PartitionIndex(name=name, sources=[str(p) for p in paths])
    raw_records, empty_sources = _iter_partition_records_with_empties(paths)
    idx.row_count = len(raw_records)
    idx.empty_sources = empty_sources

    path_cache: dict[Path, tuple[str, str, int, int, int, int]] = {}
    px_sig_cache: dict[str, int] = {}

    for row_i, (base_dir, item) in enumerate(raw_records):
        row_id = str(item.get("id") or f"{name}_{row_i:06d}")
        prov = item.get("provenance_meta") if isinstance(item.get("provenance_meta"), dict) else {}

        # Images: collect refs early so raw & resolved image paths inform real-domain detection.
        img_refs: list[Any] = []
        raw_imgs = item.get("images")
        if isinstance(raw_imgs, list):
            img_refs.extend(raw_imgs)
        elif item.get("image") is not None:
            img_refs.append(item["image"])
        view_imgs = item.get("view_images")
        if isinstance(view_imgs, dict):
            img_refs.extend(view_imgs.values())
        step2 = item.get("step2_outcomes")
        if isinstance(step2, dict):
            for outcome in step2.values():
                if isinstance(outcome, dict) and outcome.get("image"):
                    img_refs.append(outcome["image"])

        path_hints: list[str | Path] = []
        resolved_refs: list[tuple[int, Any, Path | None]] = []
        for img_k, ref in enumerate(img_refs):
            if ref is None or ref == "":
                continue
            if isinstance(ref, Image.Image):
                resolved_refs.append((img_k, ref, None))
                continue
            raw_ref_str = str(ref["path"]) if isinstance(ref, dict) and ref.get("path") else str(ref)
            if raw_ref_str:
                path_hints.append(raw_ref_str)
            resolved = _resolve_image_path(ref, base_dir)
            if resolved is not None:
                path_hints.append(resolved)
                if resolved.exists():
                    path_hints.append(resolved.resolve())
            resolved_refs.append((img_k, ref, resolved))

        row_domain = infer_record_domain(item, name, image_paths=path_hints)

        row_assets_non_allow: list[str] = []
        for aid in _collect_string_values_with_prov(item, _ASSET_ID_KEYS):
            if aid.lower() not in allow_norm:
                row_assets_non_allow.append(aid)
                idx.asset_ids.setdefault(aid, []).append(row_id)
        row_asset_fams = extract_canonical_asset_family_ids(item, allowlisted_asset_ids_lower=allow_norm)
        for afid in row_asset_fams:
            idx.asset_family_ids.setdefault(afid, []).append(row_id)
        row_hdris = _collect_string_values_with_prov(item, _HDRI_ID_KEYS)
        for hid in row_hdris:
            idx.hdri_ids.setdefault(hid, []).append(row_id)
        for tid in _collect_string_values_with_prov(item, _TEMPLATE_ID_KEYS):
            idx.template_ids.setdefault(tid, []).append(row_id)
        row_families = _collect_string_values_with_prov(item, _FAMILY_ID_KEYS)
        for fid in row_families:
            idx.family_ids.setdefault(fid, []).append(row_id)
        row_scenes = _collect_string_values_with_prov(item, _SCENE_ID_KEYS)
        for sid in row_scenes:
            idx.scene_ids.setdefault(sid, []).append(row_id)

        real_sids = _collect_string_values_with_prov(item, _REAL_SCENE_ID_KEYS)
        is_real_row = row_domain == "real"
        if is_real_row:
            for sid in row_scenes:
                if sid not in real_sids:
                    real_sids.append(sid)
        for rsid in real_sids:
            if rsid:
                idx.real_scene_ids.setdefault(rsid, []).append(row_id)

        row_has_synth_prov = bool(
            row_scenes and row_families and row_hdris and (row_assets_non_allow or row_asset_fams)
        )

        # Text 4-grams + exact normalized short-prompt keys (< 4 tokens):
        # track both full partition prompts and strict raw replay prompts (zero stripping on replay vs general_check!).
        prompt = _extract_user_prompt(item)
        if prompt:
            is_replay = (
                str(item.get("task_family") or prov.get("task_family") or "").strip().lower() == "replay"
                or str(item.get("mode") or prov.get("mode") or "").strip().lower() == "replay"
            )
            if is_replay:
                for ng in extract_text_ngrams(prompt, n=ngram_size, strip_inspect_schema=False):
                    idx.replay_4grams.setdefault(ng, []).append(row_id)
                    idx.all_4grams.setdefault(ng, []).append(row_id)
                sp = extract_short_prompt_key(prompt, n=ngram_size, strip_inspect_schema=False)
                if sp is not None:
                    idx.replay_short_prompts.setdefault(sp, []).append(row_id)
                    idx.short_prompts.setdefault(sp, []).append(row_id)
            else:
                strip_schema = name != "general_check"
                for ng in extract_text_ngrams(
                    prompt,
                    n=ngram_size,
                    strip_inspect_schema=strip_schema,
                    allowlisted_phrases=allowlisted_phrases,
                ):
                    idx.all_4grams.setdefault(ng, []).append(row_id)
                sp = extract_short_prompt_key(
                    prompt,
                    n=ngram_size,
                    strip_inspect_schema=strip_schema,
                    allowlisted_phrases=allowlisted_phrases,
                )
                if sp is not None:
                    idx.short_prompts.setdefault(sp, []).append(row_id)

        # Pre-computed pixel SHA-256 fallback if metadata-only manifest lacks image files
        pre_shas = item.get("image_sha256")
        if not img_refs and pre_shas:
            sha_list = [pre_shas] if isinstance(pre_shas, str) else list(pre_shas)
            for s in sha_list:
                if s:
                    idx.pixel_sha256s.setdefault(str(s), []).append(row_id)

        for img_k, ref, resolved in resolved_refs:
            label = f"{row_id}[{img_k}]"
            if isinstance(ref, Image.Image):
                pil_img = ImageOps.exif_transpose(ref).convert("RGB")
                file_sha: str | None = None
                px_sha = compute_pixel_sha256(pil_img)
                ph64 = compute_dct_phash64(pil_img)
                dh_o = compute_dhash64(pil_img, mirror=False)
                dh_m = compute_dhash64(pil_img, mirror=True)
                sig_idx = px_sig_cache.get(px_sha)
                if sig_idx is None:
                    sig_idx = len(idx.unique_gray64_orig)
                    g64 = compute_gray64_array(pil_img, mirror=False)
                    idx.unique_dct256_orig.append(compute_dct_phash256(pil_img, mirror=False))
                    idx.unique_dct256_mirror.append(compute_dct_phash256(pil_img, mirror=True))
                    idx.unique_gray64_orig.append(g64)
                    idx.unique_gray64_stats.append(_prepare_gray64_stats(g64))
                    px_sig_cache[px_sha] = sig_idx
            else:
                if resolved is None or not resolved.exists():
                    raise FileNotFoundError(
                        f"Partition {name!r} row {row_id!r} references missing image {ref!r} (resolved={resolved})"
                    )
                cache_key = resolved.resolve()
                cached = path_cache.get(cache_key)
                if cached is not None:
                    file_sha, px_sha, ph64, dh_o, dh_m, sig_idx = cached
                else:
                    file_sha = compute_file_sha256(resolved)
                    with Image.open(resolved) as opened:
                        pil_img = ImageOps.exif_transpose(opened).convert("RGB")
                    px_sha = compute_pixel_sha256(pil_img)
                    ph64 = compute_dct_phash64(pil_img)
                    dh_o = compute_dhash64(pil_img, mirror=False)
                    dh_m = compute_dhash64(pil_img, mirror=True)
                    sig_idx = px_sig_cache.get(px_sha)
                    if sig_idx is None:
                        sig_idx = len(idx.unique_gray64_orig)
                        g64 = compute_gray64_array(pil_img, mirror=False)
                        idx.unique_dct256_orig.append(compute_dct_phash256(pil_img, mirror=False))
                        idx.unique_dct256_mirror.append(compute_dct_phash256(pil_img, mirror=True))
                        idx.unique_gray64_orig.append(g64)
                        idx.unique_gray64_stats.append(_prepare_gray64_stats(g64))
                        px_sig_cache[px_sha] = sig_idx
                    path_cache[cache_key] = (file_sha, px_sha, ph64, dh_o, dh_m, sig_idx)

            if file_sha is not None:
                idx.file_sha256s.setdefault(file_sha, []).append(label)
            idx.pixel_sha256s.setdefault(px_sha, []).append(label)
            idx.image_labels.append(label)
            idx.image_domains.append(row_domain)
            idx.image_has_synth_provenance.append(row_has_synth_prov)
            idx.domain_image_counts[row_domain] = idx.domain_image_counts.get(row_domain, 0) + 1
            idx.dct_phashes.append(ph64)
            idx.dhashes_orig.append(dh_o)
            idx.dhashes_mirror.append(dh_m)
            idx.image_sig_indices.append(sig_idx)
            idx.image_count += 1

    return idx


def _evaluate_synth_secondary_pair(
    ia: PartitionIndex,
    idx_a: int,
    ib: PartitionIndex,
    idx_b: int,
    *,
    orientation: str,
    max_phash256: int,
    max_znorm_l1: float,
    max_flat_raw_l1: float,
) -> tuple[bool, dict[str, Any]]:
    """Run secondary 255-bit 16x16 AC DCT + 64x64 normalized grayscale L1 check on a synth<->synth candidate."""
    sa = ia.image_sig_indices[idx_a]
    sb = ib.image_sig_indices[idx_b]
    h_a = ia.unique_dct256_orig[sa]
    raw_a, zn_a, flat_a = ia.unique_gray64_stats[sa]
    raw_b_orig, zn_b_orig, flat_b = ib.unique_gray64_stats[sb]
    is_flat = flat_a or flat_b

    def _score_one(mir: bool) -> tuple[bool, int, float, float, bool]:
        h_b = ib.unique_dct256_mirror[sb] if mir else ib.unique_dct256_orig[sb]
        raw_b = raw_b_orig[:, ::-1] if mir else raw_b_orig
        hd = hash_hamming(h_a, h_b)
        rl1 = float(np.mean(np.abs(raw_a - raw_b)))
        if is_flat or zn_a is None or zn_b_orig is None:
            zl1 = rl1 / 255.0
            l1_hit = rl1 <= max_flat_raw_l1
            return (hd <= max_phash256 or l1_hit), hd, zl1, rl1, True
        zn_b = zn_b_orig[:, ::-1] if mir else zn_b_orig
        zl1 = float(np.mean(np.abs(zn_a - zn_b)))
        return (hd <= max_phash256 or zl1 <= max_znorm_l1), hd, zl1, rl1, False

    if orientation == "mirror":
        is_dup, hd, zl1, rl1, is_flat = _score_one(True)
        matched_orient = "mirror"
    elif orientation == "orig":
        is_dup, hd, zl1, rl1, is_flat = _score_one(False)
        matched_orient = "orig"
    else:
        r_o = _score_one(False)
        r_m = _score_one(True)
        if r_m[0] and not r_o[0]:
            is_dup, hd, zl1, rl1, is_flat = r_m
            matched_orient = "mirror"
        elif r_o[0] and not r_m[0]:
            is_dup, hd, zl1, rl1, is_flat = r_o
            matched_orient = "orig"
        elif (r_m[1], r_m[2]) < (r_o[1], r_o[2]):
            is_dup, hd, zl1, rl1, is_flat = r_m
            matched_orient = "mirror"
        else:
            is_dup, hd, zl1, rl1, is_flat = r_o
            matched_orient = "orig"

    return is_dup, {
        "orientation": matched_orient,
        "dct255_hamming": int(hd),
        "gray64_znorm_l1": round(float(zl1), 5),
        "gray64_raw_l1": round(float(rl1), 4),
        "flat_fallback_used": bool(is_flat),
        "confirmed_duplicate": bool(is_dup),
    }


def verify_partitions(
    partition_paths: dict[str, list[Path]],
    *,
    allowlisted_asset_ids: frozenset[str] = DEFAULT_ALLOWLISTED_ASSET_IDS,
    phash_max_hamming: int = DEFAULT_PHASH_MAX_HAMMING,
    dhash_max_hamming: int = DEFAULT_DHASH_MAX_HAMMING,
    ngram_size: int = DEFAULT_NGRAM_SIZE,
    allowlisted_phrases: tuple[str, ...] = (),
    synth_secondary_check: bool = True,
    synth_phash256_max_hamming: int = DEFAULT_SYNTH_SECONDARY_PHASH256_MAX_HAMMING,
    synth_gray64_znorm_l1_max: float = DEFAULT_SYNTH_SECONDARY_GRAY64_ZNORM_L1_MAX,
    synth_flat_raw_l1_max: float = DEFAULT_SYNTH_SECONDARY_FLAT_RAW_L1_MAX,
    synth_secondary_max_candidates: int = DEFAULT_SYNTH_SECONDARY_MAX_CANDIDATES,
) -> dict[str, Any]:
    """Run exhaustive pairwise zero-leakage verification across all supplied partitions."""
    if synth_secondary_max_candidates < 1:
        raise ValueError(f"synth_secondary_max_candidates must be >= 1; got {synth_secondary_max_candidates}")
    active_names = [p for p in PARTITION_NAMES if partition_paths.get(p)]
    for custom in sorted(partition_paths):
        if custom not in active_names and partition_paths[custom]:
            active_names.append(custom)
    if len(active_names) < 2:
        raise ValueError(f"verify_splits requires at least 2 named partitions; got {active_names}")

    indices: dict[str, PartitionIndex] = {
        name: index_partition(
            name,
            partition_paths[name],
            allowlisted_asset_ids=allowlisted_asset_ids,
            ngram_size=ngram_size,
            allowlisted_phrases=allowlisted_phrases,
        )
        for name in active_names
    }

    violations: dict[str, list[dict[str, Any]]] = {
        "empty_partition": [],
        "asset_id": [],
        "asset_family_id": [],
        "hdri_id": [],
        "template_id": [],
        "family_id": [],
        "scene_id": [],
        "real_scene_id": [],
        "file_sha256": [],
        "pixel_sha256": [],
        "dct_phash": [],
        "dhash_orig": [],
        "dhash_mirrored": [],
        "text_4gram": [],
        "text_short_prompt": [],
    }
    pairs_checked: list[str] = []
    diagnostic_synth_studio_lowfreq: list[dict[str, Any]] = []
    diagnostic_synth_studio_lowfreq_count = 0
    perceptual_full_counts: dict[str, int] = {
        "dct_phash": 0,
        "dhash_orig": 0,
        "dhash_mirrored": 0,
    }
    text_4gram_total_count = 0
    text_4gram_per_scope_counts: dict[str, int] = {
        "replay_vs_general_check": 0,
        "train_non_replay_vs_general_check": 0,
        "train_vs_general_check": 0,
        "train_vs_eval": 0,
        "total_shared": 0,
    }
    text_4gram_per_pair_counts: dict[str, dict[str, int]] = {}
    text_short_prompt_total_count = 0
    text_short_prompt_per_scope_counts: dict[str, int] = {
        "replay_vs_general_check": 0,
        "train_non_replay_vs_general_check": 0,
        "train_vs_general_check": 0,
        "train_vs_eval": 0,
        "total_shared": 0,
    }

    # 0. Fail closed if ANY supplied partition or split file has 0 rows!
    for name in active_names:
        ix = indices[name]
        if ix.row_count == 0 or ix.empty_sources:
            violations["empty_partition"].append(
                {
                    "partition": name,
                    "row_count": ix.row_count,
                    "empty_sources": list(ix.empty_sources),
                }
            )

    for name_a, name_b in itertools.combinations(active_names, 2):
        pair_label = f"{name_a} <-> {name_b}"
        pairs_checked.append(pair_label)
        ia = indices[name_a]
        ib = indices[name_b]

        # 1. Disjoint metadata IDs across ALL pairs (including canonical asset_family_id!)
        pair_meta_hits = 0
        for key_name, map_a, map_b in (
            ("asset_id", ia.asset_ids, ib.asset_ids),
            ("asset_family_id", ia.asset_family_ids, ib.asset_family_ids),
            ("hdri_id", ia.hdri_ids, ib.hdri_ids),
            ("template_id", ia.template_ids, ib.template_ids),
            ("family_id", ia.family_ids, ib.family_ids),
            ("scene_id", ia.scene_ids, ib.scene_ids),
            ("real_scene_id", ia.real_scene_ids, ib.real_scene_ids),
        ):
            overlap = sorted(set(map_a) & set(map_b))
            pair_meta_hits += len(overlap)
            for val in overlap:
                violations[key_name].append(
                    {
                        "pair": pair_label,
                        "value": val,
                        "left_rows": map_a[val][:5],
                        "right_rows": map_b[val][:5],
                    }
                )

        # 2. Exact file-byte & EXIF-decoded RGB pixel SHA-256 across ALL pairs
        pair_exact_hits = 0
        for key_name, map_a, map_b in (
            ("file_sha256", ia.file_sha256s, ib.file_sha256s),
            ("pixel_sha256", ia.pixel_sha256s, ib.pixel_sha256s),
        ):
            overlap = sorted(set(map_a) & set(map_b))
            pair_exact_hits += len(overlap)
            for sha in overlap:
                violations[key_name].append(
                    {
                        "pair": pair_label,
                        "sha256": sha,
                        "left_images": map_a[sha][:5],
                        "right_images": map_b[sha][:5],
                    }
                )

        # 3. Perceptual 64-bit DCT pHash (<= 8), original dHash (<= 6), and horizontally mirrored dHash (<= 6).
        # STRICT zero-tolerance on ANY pair touching a real, replay, or unknown-domain image, or whenever
        # exact/metadata overlap > 0. Strictly for synthetic <-> synthetic image pairs with exact=0 & meta=0,
        # verify 8x8 candidates with secondary 255-bit 16x16 AC DCT + 64x64 normalized grayscale L1 MAE.
        if ia.image_count > 0 and ib.image_count > 0:
            ia_has_synth_meta = bool(
                (ia.asset_ids or ia.asset_family_ids) and ia.hdri_ids and ia.family_ids and ia.scene_ids
            )
            ib_has_synth_meta = bool(
                (ib.asset_ids or ib.asset_family_ids) and ib.hdri_ids and ib.family_ids and ib.scene_ids
            )
            pair_can_use_secondary = (
                synth_secondary_check
                and pair_meta_hits == 0
                and pair_exact_hits == 0
                and ia_has_synth_meta
                and ib_has_synth_meta
                and ia.domain_image_counts.get("synthetic", 0) > 0
                and ib.domain_image_counts.get("synthetic", 0) > 0
            )
            ph_a = np.asarray(ia.dct_phashes, dtype=np.uint64)
            ph_b = np.asarray(ib.dct_phashes, dtype=np.uint64)
            do_a = np.asarray(ia.dhashes_orig, dtype=np.uint64)
            do_b = np.asarray(ib.dhashes_orig, dtype=np.uint64)
            dm_b = np.asarray(ib.dhashes_mirror, dtype=np.uint64)

            for check_key, arr_left, arr_right, thresh, orient in (
                ("dct_phash", ph_a, ph_b, phash_max_hamming, "both"),
                ("dhash_orig", do_a, do_b, dhash_max_hamming, "orig"),
                ("dhash_mirrored", do_a, dm_b, dhash_max_hamming, "mirror"),
            ):
                # Do NOT truncate candidates at 25 before secondary check so a true duplicate
                # hidden behind benign smooth-wall studio pairs is NEVER missed; fail closed if
                # degenerate near-blank datasets exceed `synth_secondary_max_candidates`!
                cands = _pairwise_hamming_le(
                    arr_left,
                    arr_right,
                    thresh,
                    max_pairs=(synth_secondary_max_candidates + 1) if pair_can_use_secondary else 25,
                )
                if pair_can_use_secondary and len(cands) > synth_secondary_max_candidates:
                    perceptual_full_counts[check_key] += len(cands)
                    violations[check_key].append(
                        {
                            "pair": pair_label,
                            "reason": "candidate_explosion_exceeded_cap",
                            "candidate_count_min": len(cands),
                            "max_candidates": synth_secondary_max_candidates,
                            "threshold": thresh,
                        }
                    )
                    for idx_a, idx_b, dist in cands[:24]:
                        violations[check_key].append(
                            {
                                "pair": pair_label,
                                "left_image": ia.image_labels[idx_a],
                                "right_image": ib.image_labels[idx_b],
                                "left_domain": ia.image_domains[idx_a],
                                "right_domain": ib.image_domains[idx_b],
                                "hamming": dist,
                                "threshold": thresh,
                            }
                        )
                    continue
                pair_viol_added = 0
                for idx_a, idx_b, dist in cands:
                    dom_a = ia.image_domains[idx_a]
                    dom_b = ib.image_domains[idx_b]
                    if (
                        pair_can_use_secondary
                        and dom_a == "synthetic"
                        and dom_b == "synthetic"
                        and ia.image_has_synth_provenance[idx_a]
                        and ib.image_has_synth_provenance[idx_b]
                    ):
                        is_dup, sec_meta = _evaluate_synth_secondary_pair(
                            ia,
                            idx_a,
                            ib,
                            idx_b,
                            orientation=orient,
                            max_phash256=synth_phash256_max_hamming,
                            max_znorm_l1=synth_gray64_znorm_l1_max,
                            max_flat_raw_l1=synth_flat_raw_l1_max,
                        )
                        if not is_dup:
                            diagnostic_synth_studio_lowfreq_count += 1
                            if len(diagnostic_synth_studio_lowfreq) < 25:
                                diagnostic_synth_studio_lowfreq.append(
                                    {
                                        "check": check_key,
                                        "pair": pair_label,
                                        "left_image": ia.image_labels[idx_a],
                                        "right_image": ib.image_labels[idx_b],
                                        "left_domain": dom_a,
                                        "right_domain": dom_b,
                                        "hamming": dist,
                                        "threshold": thresh,
                                        **sec_meta,
                                    }
                                )
                            continue
                        perceptual_full_counts[check_key] += 1
                        if pair_viol_added < 25:
                            violations[check_key].append(
                                {
                                    "pair": pair_label,
                                    "left_image": ia.image_labels[idx_a],
                                    "right_image": ib.image_labels[idx_b],
                                    "left_domain": dom_a,
                                    "right_domain": dom_b,
                                    "hamming": dist,
                                    "threshold": thresh,
                                    "secondary_check": sec_meta,
                                }
                            )
                            pair_viol_added += 1
                    else:
                        perceptual_full_counts[check_key] += 1
                        if pair_viol_added < 25:
                            violations[check_key].append(
                                {
                                    "pair": pair_label,
                                    "left_image": ia.image_labels[idx_a],
                                    "right_image": ib.image_labels[idx_b],
                                    "left_domain": dom_a,
                                    "right_domain": dom_b,
                                    "hamming": dist,
                                    "threshold": thresh,
                                }
                            )
                            pair_viol_added += 1

        # 4. Text 4-gram & short-prompt (< 4 tokens) dedup strictly on train-vs-eval pairs (incl. replay vs general_check).
        # Compute exact un-truncated per-scope and per-pair counts BEFORE slicing the 25-item sample preview,
        # and prioritize `replay_vs_general_check` entries first inside the preview so leaks are never hidden.
        should_check_text = "train" in (name_a, name_b)
        if should_check_text:
            other_name = name_b if name_a == "train" else name_a
            pair_scope_key = f"train_vs_{other_name}"
            is_gc_pair = other_name == "general_check"

            shared_ngrams = sorted(set(ia.all_4grams) & set(ib.all_4grams))
            replay_ngrams: list[tuple[str, ...]] = []
            non_replay_ngrams: list[tuple[str, ...]] = []
            for ng in shared_ngrams:
                is_replay_gc = (name_a == "general_check" and ng in ib.replay_4grams) or (
                    name_b == "general_check" and ng in ia.replay_4grams
                )
                if is_replay_gc:
                    replay_ngrams.append(ng)
                else:
                    non_replay_ngrams.append(ng)
            n_shared_ng = len(shared_ngrams)
            n_replay_ng = len(replay_ngrams)
            n_non_replay_ng = len(non_replay_ngrams)
            text_4gram_total_count += n_shared_ng
            text_4gram_per_scope_counts["total_shared"] += n_shared_ng
            text_4gram_per_scope_counts["replay_vs_general_check"] += n_replay_ng
            text_4gram_per_scope_counts["train_vs_eval"] += n_non_replay_ng
            text_4gram_per_scope_counts[pair_scope_key] = (
                text_4gram_per_scope_counts.get(pair_scope_key, 0) + n_shared_ng
            )
            if is_gc_pair:
                text_4gram_per_scope_counts["train_non_replay_vs_general_check"] += n_non_replay_ng
            preview_ngrams = (replay_ngrams + non_replay_ngrams)[:25]
            text_4gram_per_pair_counts[pair_label] = {
                "total": n_shared_ng,
                "replay_vs_general_check": n_replay_ng,
                "non_replay": n_non_replay_ng,
                "sample_count": len(preview_ngrams),
                "truncated": max(0, n_shared_ng - len(preview_ngrams)),
            }
            for ng in preview_ngrams:
                is_replay_gc = (name_a == "general_check" and ng in ib.replay_4grams) or (
                    name_b == "general_check" and ng in ia.replay_4grams
                )
                violations["text_4gram"].append(
                    {
                        "pair": pair_label,
                        "scope": "replay_vs_general_check" if is_replay_gc else "train_vs_eval",
                        "ngram": " ".join(ng),
                        "left_rows": ia.all_4grams[ng][:5],
                        "right_rows": ib.all_4grams[ng][:5],
                    }
                )

            shared_short = sorted(set(ia.short_prompts) & set(ib.short_prompts))
            replay_short: list[str] = []
            non_replay_short: list[str] = []
            for sp in shared_short:
                is_replay_gc = (name_a == "general_check" and sp in ib.replay_short_prompts) or (
                    name_b == "general_check" and sp in ia.replay_short_prompts
                )
                if is_replay_gc:
                    replay_short.append(sp)
                else:
                    non_replay_short.append(sp)
            n_shared_sp = len(shared_short)
            n_replay_sp = len(replay_short)
            n_non_replay_sp = len(non_replay_short)
            text_short_prompt_total_count += n_shared_sp
            text_short_prompt_per_scope_counts["total_shared"] += n_shared_sp
            text_short_prompt_per_scope_counts["replay_vs_general_check"] += n_replay_sp
            text_short_prompt_per_scope_counts["train_vs_eval"] += n_non_replay_sp
            text_short_prompt_per_scope_counts[pair_scope_key] = (
                text_short_prompt_per_scope_counts.get(pair_scope_key, 0) + n_shared_sp
            )
            if is_gc_pair:
                text_short_prompt_per_scope_counts["train_non_replay_vs_general_check"] += n_non_replay_sp
            for sp in (replay_short + non_replay_short)[:25]:
                is_replay_gc = (name_a == "general_check" and sp in ib.replay_short_prompts) or (
                    name_b == "general_check" and sp in ia.replay_short_prompts
                )
                violations["text_short_prompt"].append(
                    {
                        "pair": pair_label,
                        "scope": "replay_vs_general_check" if is_replay_gc else "train_vs_eval",
                        "prompt": sp,
                        "left_rows": ia.short_prompts[sp][:5],
                        "right_rows": ib.short_prompts[sp][:5],
                    }
                )

    violation_counts = {k: len(v) for k, v in violations.items()}
    full_violation_counts = {
        **violation_counts,
        **perceptual_full_counts,
        "text_4gram": text_4gram_total_count,
        "text_short_prompt": text_short_prompt_total_count,
    }
    total_violations = sum(violation_counts.values())
    return {
        "schema_version": "trace-factory-v5-split-firewall",
        "passed": total_violations == 0,
        "total_violations": total_violations,
        "full_total_violations": sum(full_violation_counts.values()),
        "pairs_checked_count": len(pairs_checked),
        "pairs_checked": pairs_checked,
        "thresholds": {
            "phash_max_hamming": phash_max_hamming,
            "dhash_max_hamming": dhash_max_hamming,
            "ngram_size": ngram_size,
            "allowlisted_asset_ids": sorted(allowlisted_asset_ids),
            "synth_secondary_check": bool(synth_secondary_check),
            "synth_phash256_max_hamming": synth_phash256_max_hamming,
            "synth_gray64_znorm_l1_max": synth_gray64_znorm_l1_max,
            "synth_flat_raw_l1_max": synth_flat_raw_l1_max,
            "synth_secondary_max_candidates": synth_secondary_max_candidates,
        },
        "partitions": {
            name: {
                "sources": ix.sources,
                "row_count": ix.row_count,
                "image_count": ix.image_count,
                "domain_image_counts": dict(sorted(ix.domain_image_counts.items())),
                "unique_asset_ids": len(ix.asset_ids),
                "unique_asset_family_ids": len(ix.asset_family_ids),
                "unique_hdri_ids": len(ix.hdri_ids),
                "unique_template_ids": len(ix.template_ids),
                "unique_family_ids": len(ix.family_ids),
                "unique_scene_ids": len(ix.scene_ids),
                "unique_real_scene_ids": len(ix.real_scene_ids),
            }
            for name, ix in indices.items()
        },
        "diagnostic_synth_studio_lowfreq_count": diagnostic_synth_studio_lowfreq_count,
        "diagnostic_synth_studio_lowfreq": diagnostic_synth_studio_lowfreq,
        "text_4gram_total_count": text_4gram_total_count,
        "text_4gram_per_scope_counts": text_4gram_per_scope_counts,
        "text_4gram_per_pair_counts": text_4gram_per_pair_counts,
        "text_short_prompt_total_count": text_short_prompt_total_count,
        "text_short_prompt_per_scope_counts": text_short_prompt_per_scope_counts,
        "full_violation_counts": full_violation_counts,
        "violation_counts": violation_counts,
        "violations": violations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Zero-Leakage Split Firewall across Train, Synth-Val, Real-Val, CF-Synth, CF-Real & General-Check."
    )
    parser.add_argument("--train", action="append", type=Path, default=[], help="Train JSONL/dir/HF dataset.")
    parser.add_argument("--synth-val", action="append", type=Path, default=[], help="Synth-Val JSONL/dir.")
    parser.add_argument("--real-val", action="append", type=Path, default=[], help="Real-Val (T-LESS) JSONL/dir.")
    parser.add_argument("--cf-synth", action="append", type=Path, default=[], help="Sealed TRACE-CF-Synth JSONL/dir.")
    parser.add_argument("--cf-real", action="append", type=Path, default=[], help="Sealed TRACE-CF-Real JSONL/dir.")
    parser.add_argument("--general-check", action="append", type=Path, default=[], help="General Check JSONL.")
    parser.add_argument(
        "--allowlisted-asset-ids",
        default=",".join(sorted(DEFAULT_ALLOWLISTED_ASSET_IDS)),
        help="Comma-separated shared support-plane asset_ids exempt from asset_id disjointness.",
    )
    parser.add_argument("--phash-max-hamming", type=int, default=DEFAULT_PHASH_MAX_HAMMING)
    parser.add_argument("--dhash-max-hamming", type=int, default=DEFAULT_DHASH_MAX_HAMMING)
    parser.add_argument("--ngram-size", type=int, default=DEFAULT_NGRAM_SIZE)
    parser.add_argument(
        "--disable-synth-secondary-check",
        action="store_true",
        help="Disable secondary 255-bit DCT + 64x64 normalized L1 check on disjoint synthetic<->synthetic pairs.",
    )
    parser.add_argument(
        "--synth-phash256-max-hamming",
        type=int,
        default=DEFAULT_SYNTH_SECONDARY_PHASH256_MAX_HAMMING,
        help="Secondary 255-bit 16x16 AC DCT Hamming threshold for synthetic<->synthetic duplicate confirmation.",
    )
    parser.add_argument(
        "--synth-gray64-znorm-l1-max",
        type=float,
        default=DEFAULT_SYNTH_SECONDARY_GRAY64_ZNORM_L1_MAX,
        help="Secondary 64x64 z-normalized grayscale L1 MAE threshold for synthetic<->synthetic confirmation.",
    )
    parser.add_argument(
        "--synth-flat-raw-l1-max",
        type=float,
        default=DEFAULT_SYNTH_SECONDARY_FLAT_RAW_L1_MAX,
        help="Secondary 64x64 raw grayscale L1 (0..255) threshold when std < 2.0 on flat synthetic frames.",
    )
    parser.add_argument(
        "--synth-secondary-max-candidates",
        type=int,
        default=DEFAULT_SYNTH_SECONDARY_MAX_CANDIDATES,
        help="Fail-closed cap on raw 8x8 perceptual candidate pairs before running secondary synthetic check.",
    )
    parser.add_argument(
        "--allowlisted-protocol-phrase",
        action="append",
        default=[],
        help="Optional explicit protocol boilerplate phrase exempt from spatial train-vs-eval 4-gram check.",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    partition_paths = {
        "train": args.train,
        "synth_val": args.synth_val,
        "real_val": args.real_val,
        "cf_synth": args.cf_synth,
        "cf_real": args.cf_real,
        "general_check": args.general_check,
    }
    allow_assets = frozenset(x.strip() for x in args.allowlisted_asset_ids.split(",") if x.strip())

    report = verify_partitions(
        partition_paths,
        allowlisted_asset_ids=allow_assets,
        phash_max_hamming=args.phash_max_hamming,
        dhash_max_hamming=args.dhash_max_hamming,
        ngram_size=args.ngram_size,
        allowlisted_phrases=tuple(args.allowlisted_protocol_phrase),
        synth_secondary_check=not args.disable_synth_secondary_check,
        synth_phash256_max_hamming=args.synth_phash256_max_hamming,
        synth_gray64_znorm_l1_max=args.synth_gray64_znorm_l1_max,
        synth_flat_raw_l1_max=args.synth_flat_raw_l1_max,
        synth_secondary_max_candidates=args.synth_secondary_max_candidates,
    )
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    sys.stdout.write(rendered)
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
