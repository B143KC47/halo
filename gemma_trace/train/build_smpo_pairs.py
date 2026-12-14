#!/usr/bin/env python3
"""Standalone deterministic, privilege-free VLM-SMPO preference-pair builder for Halo 1.3.0.

Consumes certified synthetic TRACE-Factory (`p4d` standard + CF bundles) and/or real BOP
JSONL/directory/`.tar.gz` corpora and writes a disk-backed HuggingFace `DatasetDict` matching
Halo 1.3.0's `tokenize_vlm_preference_row` and `VLM_SMPO_FEATURES` (`halo/data/pipeline/preferences.py`):
  - `images`:   `Sequence(Image())` (verified upright RGB PNG byte passthrough, zero CPU re-encode when eligible)
  - `prompt`:   `list[dict]` conversation messages (optional P1 `system` turn + `user` turn with
                ordered `{"type": "image", "text": None}` placeholders matching `len(images)`)
  - `chosen`:   `list[dict]` text-only assistant continuation turn
  - `rejected`: `list[dict]` text-only assistant continuation turn (length-matched hard negative)
  - `margin`:   **omitted by default** (`include_margin=False`) because Halo 1.3.0 `VLM_SMPO_FEATURES`
                omits `margin` and `SMPOConfig(use_margin_schedule=True, chosen_sft_ratio=1.0)` manages
                a scalar margin schedule. Pass `--include-margin` only for DPO/Bradley-Terry pipelines.
                Per-pair `margin_hint` values are always logged in `smpo_pairs_provenance.jsonl`.

Note on `test` split:
  - When `--val-ratio == 0.0` (default), emits `DatasetDict({"train": ...})` with **NO** duplicated
    `train[0]` placeholder `test` split (`halo.data.pipeline.preferences.drop_empty_reply_pairs_from_splits`
    natively returns `(train, None)` when `"test"` is absent, avoiding silent train->eval leakage).
  - When `--val-ratio > 0.0`, carves an overshoot-bounded grouped `test` split using union-find over
    `(family_id, scene_id, bundle_id, pair_group_id, image_identity)` with fail-closed zero leakage.
  - Opt-in `--emit-placeholder-test` emits a 1-row `train[0]` copy ONLY when an upstream loader
    strictly requires `"test"` (use strictly with `eval_strategy: "no"`!).

Plus two atomic audit sidecars in `--output-dir`:
  - `smpo_pairs_provenance.jsonl`: 1:1 aligned provenance & length-delta sidecar
    (`id`, `family_id`, `bundle_id`, `pair_group_id`, `task_family`, `mode`, `domain`,
    `pair_type`, `delta_len_chars`, `delta_len_tokens`, `margin_hint`, firewall metadata)
  - `smpo_summary.json`: deterministic receipt with counts, abstention balance, 1-view/2-view ratio,
    ΔL stats, prompt-profile breakdown, privilege-free audit counters, skips, image passthrough
    stats, and content-bound split fingerprints.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import io
import json
import logging
import math
import os
import random
import re
import shutil
import statistics
import sys
import tarfile
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from collections.abc import Sequence as ABCSequence
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, Features, Sequence, Value, load_from_disk
from datasets import Image as HFImage
from datasets.exceptions import DatasetGenerationError
from PIL import Image, ImageOps
from tokenizers import Tokenizer

try:
    from gemma_trace.factory.schema import (
        ALL_NEXT_VIEW_ACTIONS,
        INSPECT_SEEN_VALUES,
        MCQ_OPTIONS,
        MOVE_NEXT_VIEW_ACTIONS,
    )
    from gemma_trace.train.assemble_v45_dataset import (
        NL_TRANSFER_MODES,
        P1_SYSTEM_PROMPT_INSPECT,
        P1_SYSTEM_PROMPT_MCQ,
        P1_SYSTEM_PROMPT_NL,
        TEMPLATE_OVERHEAD_TOKENS,
        _encode_image_for_hf,
        _extract_inspect_fields,
        _extract_mcq_fields,
        _extract_nl_fields,
        _extract_provenance_meta,
        _extract_user_assistant_texts,
        _normalize_spatial_mode,
        _p1_system_prompt_for_mode,
        _resolve_source_image_paths,
        count_completion_tokens,
        load_upright_rgb,
        normalize_task_family,
    )
except ModuleNotFoundError:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from gemma_trace.factory.schema import (
        ALL_NEXT_VIEW_ACTIONS,
        INSPECT_SEEN_VALUES,
        MCQ_OPTIONS,
        MOVE_NEXT_VIEW_ACTIONS,
    )
    from gemma_trace.train.assemble_v45_dataset import (
        NL_TRANSFER_MODES,
        P1_SYSTEM_PROMPT_INSPECT,
        P1_SYSTEM_PROMPT_MCQ,
        P1_SYSTEM_PROMPT_NL,
        TEMPLATE_OVERHEAD_TOKENS,
        _encode_image_for_hf,
        _extract_inspect_fields,
        _extract_mcq_fields,
        _extract_nl_fields,
        _extract_provenance_meta,
        _extract_user_assistant_texts,
        _normalize_spatial_mode,
        _p1_system_prompt_for_mode,
        _resolve_source_image_paths,
        count_completion_tokens,
        load_upright_rgb,
        normalize_task_family,
    )

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "halo-vlm-smpo-v2"
PROMPT_PROFILES: tuple[str, ...] = ("P1", "P0", "mixed")
DEFAULT_PROMPT_PROFILE = "P1"
DEFAULT_P1_RATIO = 0.50
DEFAULT_SEED = 42
DEFAULT_VAL_RATIO = 0.0
DEFAULT_VAL_OVERSHOOT_FACTOR = 1.5
DEFAULT_MAX_PAIRS_PER_RECORD = 3
DEFAULT_MAX_NL_DELTA_TOKENS = 4
DEFAULT_MAX_PROMPT_LENGTH = 3072
DEFAULT_MAX_COMPLETION_LENGTH = 1024
DEFAULT_SOFT_TOKENS_PER_IMAGE = 560
IMAGE_WRAPPER_TOKENS_PER_IMAGE = 6
PROMPT_FALLBACK_TOKEN_MULTIPLIER = 1.25
DEFAULT_WRITER_BATCH_SIZE = 32
DEFAULT_MAX_SHARD_SIZE = "256MB"
DEFAULT_MARGIN = 0.25
DEFAULT_TAR_MAX_MEMBERS = 50_000
DEFAULT_TAR_MAX_BYTES = 20 * 1024 * 1024 * 1024  # 20 GiB
_TAR_COPY_CHUNK_BYTES = 1024 * 1024

# Diagnostic margin hints aligned with pilot_p2_smpo_vlm.yaml (initial_margin=0.15, target_margin=0.35).
DEFAULT_PAIR_MARGINS: dict[str, float] = {
    "hidden_overconfident": 0.35,
    "absent_hallucination": 0.35,
    "absent_false_abstention": 0.25,
    "visible_false_abstention": 0.30,
    "visible_wrong_answer": 0.30,
    "t3_perspective_flip": 0.35,
    "t2_stale_t1_belief": 0.30,
    "t2_seen_provenance_flip": 0.25,
    "t2_wrong_next_view": 0.25,
    "t1_wrong_next_view": 0.20,
    "nl_overconfident": 0.35,
    "nl_false_abstention": 0.30,
    "nl_wrong_answer": 0.25,
}

# Pinned Arrow schemas matching Halo 1.3.0 VLM preference pipelines.
_MESSAGE_CONTENT_FEATURES = [{"type": Value("string"), "text": Value("string")}]
_MESSAGE_LIST_FEATURES = [{"role": Value("string"), "content": _MESSAGE_CONTENT_FEATURES}]

SMPO_DATASET_FEATURES = Features(
    {
        "images": Sequence(HFImage()),
        "prompt": _MESSAGE_LIST_FEATURES,
        "chosen": _MESSAGE_LIST_FEATURES,
        "rejected": _MESSAGE_LIST_FEATURES,
    }
)

SMPO_DATASET_FEATURES_WITH_MARGIN = Features(
    {
        "images": Sequence(HFImage()),
        "prompt": _MESSAGE_LIST_FEATURES,
        "chosen": _MESSAGE_LIST_FEATURES,
        "rejected": _MESSAGE_LIST_FEATURES,
        "margin": Value("float32"),
    }
)

PROVENANCE_REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "family_id",
    "bundle_id",
    "pair_group_id",
    "task_family",
    "mode",
    "domain",
    "pair_type",
    "delta_len_chars",
    "delta_len_tokens",
    "margin_hint",
)

# Sealed & held-out evaluation benchmark markers refused fail-closed on paths, tars, images, and records.
_SEALED_BENCHMARK_MARKERS: tuple[str, ...] = (
    "ycbv_sealed_cf_real",
    "ycbv_sealed",
    "v5_cf_synth",
    "cf_synth",
    "freeform_real_panel_sealed",
    "freeform_real_panel",
    "sealed_test",
    "tless_real_val",
    "general_check",
    "erqa",
    "robospatial",
    "robospatial-home",
    "robospatial_home",
)
_SEALED_TOKEN_MARKERS: tuple[str, ...] = ("erqa",)
_SEALED_SUBSTR_MARKERS: tuple[str, ...] = tuple(
    m.replace("-", "_") for m in _SEALED_BENCHMARK_MARKERS if m not in _SEALED_TOKEN_MARKERS
)
_SEALED_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])erqa(?:[^a-z0-9]|$)", re.IGNORECASE)
_SEALED_WORD_RE = re.compile(r"sealed", re.IGNORECASE)

_NESTED_AUDIT_CONTAINERS: tuple[str, ...] = ("extra", "certificate", "meta", "metadata", "provenance")
_RECORD_PARTITION_KEYS: tuple[str, ...] = ("partition", "split")
_RECORD_BENCHMARK_KEYS: tuple[str, ...] = ("id", "dataset", "benchmark", "source", "suite", "eval_suite", "corpus")

# Strict public-key allowlist used when reading nested `extra` / `certificate` metadata.
# Hidden target coordinates / oracle ground-truth labels are NEVER read.
_PUBLIC_NESTED_KEYS: frozenset[str] = frozenset(
    {
        "bundle_id",
        "bundle_type",
        "pair_group_id",
        "cell_id",
        "question_kind",
        "valid_next",
        "valid_seen",
        "abstention_option",
        "gold_option",
        "include_abstention_option",
        "partition",
        "split",
    }
)

_GROUP_ID_SENTINELS: frozenset[str] = frozenset(
    {"", "none", "null", "na", "n/a", "nan", "undefined", "nil", "unset", "-"}
)

_WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{i}" for i in range(1, 10)),
        *(f"lpt{i}" for i in range(1, 10)),
    }
)

_IGNORED_JSONL_NAMES: frozenset[str] = frozenset({"certificates.jsonl", "smpo_pairs_provenance.jsonl"})

# Completion token proxy matching single-token Inspect enum semantics (audit_inspect_enum_tokens).
_ENUM_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]|\n")
# Conservative prompt token proxy splitting digits individually (1344x960 -> 8 tokens before 1.25x margin).
_CONSERVATIVE_PROMPT_TOKEN_RE = re.compile(r"[A-Za-z]+|[0-9]|[^\sA-Za-z0-9]|\n")

# Reject stray literal vision placeholder markers in plain text turns (desyncs vision soft tokens vs len(images)).
_LITERAL_IMAGE_TOKEN_RE = re.compile(
    r"<image>|<\|image\|>|<start_of_image>|<end_of_image>|<image_soft_token>",
    re.IGNORECASE,
)

_SIDE_STEM_RE = re.compile(r"\b(left|right|camera-left|camera-right|flank|bearing)\b", re.IGNORECASE)
_PRESENCE_STEM_RE = re.compile(r"\b(present|absent|removed|exists|gone|missing|seated)\b", re.IGNORECASE)

_MCQ_OPT_WIDE_RE = re.compile(r"(?:^|\n|[ \t]{2,})\(([A-D])\)[ \t]+")
_MCQ_OPT_SINGLE_RE = re.compile(r"(?:^|\s)\(([A-D])\)[ \t]+")
_MCQ_FOOTER_LINE_RE = re.compile(
    r"^\s*(?:"
    r"answer|reply|respond|choose|select|pick|output|return|give|provide|"
    r"option\s+letter|single\s+(?:letter|label)|letter\s+only|"
    r"do\s+not\s+guess|note:|hint:|instruction|format:"
    r")\b",
    re.IGNORECASE,
)

_MCQ_STRONG_ABST_RE = re.compile(
    r"\b("
    r"cannot\s+(?:tell|verify|confirm|determine|see|be\s+determined|be\s+verified)|"
    r"can['’]t\s+(?:tell|verify|confirm|determine|see)|"
    r"(?:impossible|unable)\s+to\s+(?:tell|verify|confirm|determine|see)|"
    r"not\s+possible\s+to\s+(?:tell|verify|confirm|determine)|"
    r"(?:insufficient|not\s+enough)\s+(?:information|evidence|visual\s+evidence)|"
    r"blocked\s+from\s+(?:sight|view)|"
    r"out\s+of\s+sight|"
    r"not\s+visible|"
    r"unknown|unanswerable|unclear|indeterminate|undetermined"
    r")\b",
    re.IGNORECASE,
)
_MCQ_STANDALONE_OCC_RE = re.compile(r"^\s*(?:occluded|obstructed|hidden|blocked)\s*[.!]?\s*$", re.IGNORECASE)
_MCQ_CONCRETE_OCC_PRED_RE = re.compile(
    r"\b(?:hidden\s+behind|blocked\s+by|concealed\s+behind|obstructed\s+by)\b",
    re.IGNORECASE,
)
_MCQ_AFFIRMS_VISIBLE_RE = re.compile(
    r"\b(?:(?:visible|shown|seen|appears|revealed)\s+in\s+(?:photo|view|image|frame)\s*[12]|confirmed\s+present)\b",
    re.IGNORECASE,
)
_MCQ_LEFT_RE = re.compile(r"\bleft\b", re.IGNORECASE)
_MCQ_RIGHT_RE = re.compile(r"\bright\b", re.IGNORECASE)
_MCQ_YES_RE = re.compile(r"\b(yes|present|confirmed|placed|resting|seated|visible)\b", re.IGNORECASE)
_MCQ_NO_RE = re.compile(r"\b(no|absent|missing|removed|gone|not\s+present)\b", re.IGNORECASE)

_NL_YES_RE = re.compile(r"^(\s*)(yes)([.!]?\s*)$", re.IGNORECASE)
_NL_NO_RE = re.compile(r"^(\s*)(no)([.!]?\s*)$", re.IGNORECASE)
_NL_LEFT_RIGHT_RE = re.compile(r"^(.*?\b)(left|right)(\b.*)$", re.IGNORECASE | re.DOTALL)

_ABSTAIN_CHOSEN_TYPES: frozenset[str] = frozenset({"hidden_overconfident", "nl_overconfident"})
_ABSTAIN_REJECTED_TYPES: frozenset[str] = frozenset(
    {"visible_false_abstention", "t2_stale_t1_belief", "absent_false_abstention", "nl_false_abstention"}
)
_BOTH_ABSTAIN_TYPES: frozenset[str] = frozenset({"t1_wrong_next_view", "t2_wrong_next_view"})
_ASYMMETRIC_SEEN_SUBBUCKETS: tuple[str, ...] = ("reveal", "occlud", "disambig")
_DUAL_SEEN_SUBBUCKETS: tuple[str, ...] = ("consistent", "both")

__all__ = [
    "DEFAULT_MAX_COMPLETION_LENGTH",
    "DEFAULT_MAX_NL_DELTA_TOKENS",
    "DEFAULT_MAX_PAIRS_PER_RECORD",
    "DEFAULT_MAX_PROMPT_LENGTH",
    "DEFAULT_MAX_SHARD_SIZE",
    "DEFAULT_P1_RATIO",
    "DEFAULT_PAIR_MARGINS",
    "DEFAULT_PROMPT_PROFILE",
    "DEFAULT_SEED",
    "DEFAULT_SOFT_TOKENS_PER_IMAGE",
    "DEFAULT_TAR_MAX_BYTES",
    "DEFAULT_TAR_MAX_MEMBERS",
    "DEFAULT_VAL_OVERSHOOT_FACTOR",
    "DEFAULT_VAL_RATIO",
    "DEFAULT_WRITER_BATCH_SIZE",
    "IMAGE_WRAPPER_TOKENS_PER_IMAGE",
    "P1_SYSTEM_PROMPT_INSPECT",
    "P1_SYSTEM_PROMPT_MCQ",
    "P1_SYSTEM_PROMPT_NL",
    "PROMPT_FALLBACK_TOKEN_MULTIPLIER",
    "PROMPT_PROFILES",
    "PROVENANCE_REQUIRED_FIELDS",
    "SCHEMA_VERSION",
    "SMPO_DATASET_FEATURES",
    "SMPO_DATASET_FEATURES_WITH_MARGIN",
    "build_pairs_for_record",
    "build_smpo_dataset",
    "count_smpo_tokens",
    "estimate_prompt_tokens_conservative",
    "format_bare_mcq",
    "format_inspect_response",
    "main",
    "parse_mcq_options",
    "verify_row_prefix_invariance",
    "verify_vlm_row_schema",
]


def format_inspect_response(evidence: str, seen: str, answer: str, next_action: str) -> str:
    """Render canonical 4-line TRACE Inspect completion text."""
    return f"Evidence: {evidence}\nSeen: {seen}\nAnswer: {answer}\nNext: {next_action}"


def format_bare_mcq(option: str) -> str:
    """Render canonical Bare MCQ completion text `(<X>)`."""
    return f"({str(option).strip().strip('()').upper()})"


def count_smpo_tokens(text: str, tokenizer: Tokenizer | None = None) -> int:
    """Count completion tokens using explicit HF `Tokenizer`, or single-token enum regex fallback."""
    if not text:
        return 0
    if tokenizer is not None:
        return int(count_completion_tokens(text, tokenizer))
    return len(_ENUM_TOKEN_RE.findall(text))


def estimate_prompt_tokens_conservative(
    user_text: str,
    n_images: int,
    *,
    system_prompt: str | None = None,
    tokenizer: Tokenizer | None = None,
    soft_tokens_per_image: int = DEFAULT_SOFT_TOKENS_PER_IMAGE,
) -> int:
    """Conservatively estimate expanded VLM prompt tokens (protects `DataCollatorForVLMSMPO`)."""
    per_image = int(soft_tokens_per_image) + IMAGE_WRAPPER_TOKENS_PER_IMAGE
    if tokenizer is not None:
        sys_toks = (int(count_completion_tokens(system_prompt, tokenizer)) + 6) if system_prompt else 0
        user_toks = int(count_completion_tokens(user_text, tokenizer))
    else:
        raw_user = len(_CONSERVATIVE_PROMPT_TOKEN_RE.findall(user_text))
        user_toks = math.ceil(raw_user * PROMPT_FALLBACK_TOKEN_MULTIPLIER)
        if system_prompt:
            raw_sys = len(_CONSERVATIVE_PROMPT_TOKEN_RE.findall(system_prompt))
            sys_toks = math.ceil(raw_sys * PROMPT_FALLBACK_TOKEN_MULTIPLIER) + 6
        else:
            sys_toks = 0
    return sys_toks + user_toks + TEMPLATE_OVERHEAD_TOKENS + n_images * per_image


def _clean_group_id(val: Any) -> str | None:
    """Strip whitespace and normalize sentinel placeholders (`none`, `null`, `nan`, `n/a`, etc.) to `None`."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    cleaned = str(val).strip()
    if cleaned.lower() in _GROUP_ID_SENTINELS:
        return None
    return cleaned


def _record_rng(seed: int, record_id: str, salt: str = "") -> random.Random:
    """Create a deterministic per-record RNG independent of sibling ordering or hidden fields."""
    digest = hashlib.sha256(f"{seed}|{record_id}|{salt}".encode()).digest()
    return random.Random(int.from_bytes(digest[:16], "big"))


def _matched_sealed_marker(text: str) -> str | None:
    """Return the matched sealed/held-out benchmark marker if `text` references one, else `None`."""
    low = text.strip().lower()
    if not low:
        return None
    norm = re.sub(r"[-\s]+", "_", low)
    for marker in _SEALED_SUBSTR_MARKERS:
        if marker in norm:
            return marker
    if _SEALED_TOKEN_RE.search(low):
        return "erqa"
    return None


def _assert_not_sealed_path(path: Path) -> None:
    """Fail closed if EITHER the raw path OR its resolved symlink/junction target matches a sealed benchmark."""
    candidates: list[Path] = [path]
    with contextlib.suppress(OSError, RuntimeError):
        resolved = path.resolve(strict=False)
        if resolved != path:
            candidates.append(resolved)
    for cand in candidates:
        for segment in (*cand.parts, cand.name):
            hit = _matched_sealed_marker(str(segment))
            if hit is not None:
                raise ValueError(f"Refusing sealed/held-out benchmark path {path!s} (matched marker {hit!r})")


def _iter_record_containers(item: Mapping[str, Any]) -> Iterator[tuple[str, Mapping[str, Any]]]:
    yield "", item
    for key in _NESTED_AUDIT_CONTAINERS:
        sub = item.get(key)
        if isinstance(sub, Mapping):
            yield f"{key}.", sub


def _assert_not_sealed_record(item: Mapping[str, Any], source_label: str) -> None:
    """Fail closed if ANY top-level or nested partition/split/benchmark/id field indicates a sealed benchmark."""
    for prefix, container in _iter_record_containers(item):
        for pkey in _RECORD_PARTITION_KEYS:
            raw = container.get(pkey)
            if raw is None:
                continue
            sval = str(raw).strip()
            if not sval:
                continue
            hit = _matched_sealed_marker(sval)
            if _SEALED_WORD_RE.search(sval) or hit is not None:
                raise ValueError(
                    f"Refusing sealed/held-out record id={item.get('id')!r} from {source_label} "
                    f"({prefix}{pkey}={raw!r})"
                )
        for bkey in _RECORD_BENCHMARK_KEYS:
            raw = container.get(bkey)
            if raw is None:
                continue
            sval = str(raw).strip()
            if not sval:
                continue
            hit = _matched_sealed_marker(sval)
            if hit is not None or _SEALED_WORD_RE.search(sval):
                raise ValueError(
                    f"Refusing sealed/held-out record id={item.get('id')!r} from {source_label} "
                    f"({prefix}{bkey}={raw!r})"
                )


def _get_public_field(item: Mapping[str, Any], key: str) -> Any:
    """Read an allowlisted public field from top-level record, falling back to `extra`/`certificate`."""
    if key in item and item[key] is not None and item[key] != "":
        return item[key]
    if key not in _PUBLIC_NESTED_KEYS:
        return None
    for container_key in ("extra", "certificate"):
        sub = item.get(container_key)
        if isinstance(sub, Mapping) and key in sub and sub[key] is not None and sub[key] != "":
            return sub[key]
    return None


def _get_explicit_list_field(item: Mapping[str, Any], key: str) -> list[Any] | None:
    """Return an explicit list field from top-level or allowlisted nested container, else `None`."""
    raw = item.get(key)
    if isinstance(raw, list):
        return raw
    if key in _PUBLIC_NESTED_KEYS:
        for container_key in ("extra", "certificate"):
            sub = item.get(container_key)
            if isinstance(sub, Mapping) and isinstance(sub.get(key), list):
                return sub[key]
    return None


def _is_tar_archive(path: Path) -> bool:
    return path.name.lower().endswith((".tar.gz", ".tgz", ".tar"))


def _safe_extract_tar(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_members: int = DEFAULT_TAR_MAX_MEMBERS,
    max_total_bytes: int = DEFAULT_TAR_MAX_BYTES,
) -> None:
    """Safely extract tar/tar.gz enforcing traversal, link, ADS colon, reserved-name, dup, sealed & bomb guards."""
    dest_resolved = dest_dir.resolve()
    seen_members: set[str] = set()
    member_count = 0
    total_bytes = 0

    with tarfile.open(archive_path, mode="r:*") as tf:
        for member in tf.getmembers():
            member_count += 1
            if member_count > max_members:
                raise ValueError(f"Tar member-count cap exceeded ({member_count} > {max_members}) in {archive_path}")
            member_name = member.name
            if not member_name or member_name.startswith(("/", "\\")) or "\\" in member_name:
                raise ValueError(f"Unsafe absolute or backslash tar member {member_name!r} in {archive_path}")
            if ":" in member_name:
                raise ValueError(f"Unsafe colon (drive-letter / NTFS ADS) in tar member {member_name!r}")
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing symlink/hardlink tar member {member_name!r} in {archive_path}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Refusing non-regular tar member {member_name!r} in {archive_path}")

            parts = [p for p in member_name.split("/") if p not in ("", ".")]
            if any(p == ".." for p in parts):
                raise ValueError(f"Tar path traversal blocked: {member_name!r} in {archive_path}")
            for part in parts:
                stem = part.split(".", 1)[0].strip().lower()
                if stem in _WINDOWS_RESERVED_NAMES:
                    raise ValueError(f"Unsafe Windows reserved name in tar member {member_name!r}")

            norm_rel = "/".join(parts)
            if member.isfile():
                if not norm_rel:
                    raise ValueError(f"Empty normalized file tar member {member_name!r} in {archive_path}")
                if norm_rel in seen_members:
                    raise ValueError(f"Duplicate tar member {norm_rel!r} in {archive_path}")
                seen_members.add(norm_rel)

            _assert_not_sealed_path(Path(member_name))
            target_path = (dest_resolved / norm_rel).resolve() if norm_rel else dest_resolved
            if target_path != dest_resolved and not target_path.is_relative_to(dest_resolved):
                raise ValueError(f"Tar path traversal blocked: {member_name!r} in {archive_path}")
            if member.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            if member.size > max_total_bytes or total_bytes + max(0, member.size) > max_total_bytes:
                raise ValueError(f"Tar total-byte cap exceeded (> {max_total_bytes} B) in {archive_path}")

            target_path.parent.mkdir(parents=True, exist_ok=True)
            src_fh = tf.extractfile(member)
            if src_fh is None:
                continue
            with src_fh, target_path.open("wb") as dst_fh:
                while True:
                    chunk = src_fh.read(_TAR_COPY_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_total_bytes:
                        raise ValueError(f"Tar total-byte cap exceeded (> {max_total_bytes} B) in {archive_path}")
                    dst_fh.write(chunk)


def _discover_jsonl_files(root: Path) -> list[Path]:
    """Deterministically discover spatial record JSONLs from a file or directory."""
    if root.is_file():
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(f"Input path does not exist: {root}")
    consolidated = root / "records.jsonl"
    if consolidated.is_file():
        return [consolidated]
    top_level = sorted(
        fp
        for fp in root.glob("*.jsonl")
        if fp.is_file() and fp.name not in _IGNORED_JSONL_NAMES and not fp.name.endswith("_provenance.jsonl")
    )
    if top_level:
        return top_level
    if (root / "families").is_dir():
        fam_records = sorted((root / "families").glob("*/record.jsonl"))
        if fam_records:
            return fam_records
    nested_records = sorted(fp for fp in root.rglob("records.jsonl") if fp.is_file())
    if nested_records:
        return nested_records
    return sorted(
        fp
        for fp in root.rglob("*.jsonl")
        if fp.is_file() and fp.name not in _IGNORED_JSONL_NAMES and not fp.name.endswith("_provenance.jsonl")
    )


@contextlib.contextmanager
def _open_input_records(
    inputs: ABCSequence[Path],
    real_inputs: ABCSequence[Path] = (),
    *,
    stage_parent: Path | None = None,
    tar_max_members: int = DEFAULT_TAR_MAX_MEMBERS,
    tar_max_bytes: int = DEFAULT_TAR_MAX_BYTES,
    skip_counts: Counter[str] | None = None,
) -> Iterator[list[tuple[Path, dict[str, Any], str, Path | None]]]:
    """Load `(jsonl_path, record_dict, domain_hint, allowed_image_root)` from JSONLs, dirs, and `.tar.gz`s.

    Archive extraction directories are staged under `stage_parent` (when provided & existing/creatable)
    and unconditionally removed on exit after `save_to_disk` finishes reading PNG bytes.
    """
    counts = skip_counts if skip_counts is not None else Counter()
    temp_dirs: list[Path] = []
    loaded: list[tuple[Path, dict[str, Any], str, Path | None]] = []
    seen_inputs: dict[Path, str] = {}
    seen_jsonls: dict[Path, str] = {}
    try:
        tagged_paths = [(Path(p), "synthetic") for p in inputs] + [(Path(p), "real") for p in real_inputs]
        for raw_path, dom_hint in tagged_paths:
            _assert_not_sealed_path(raw_path)
            if not raw_path.exists():
                raise FileNotFoundError(f"Input path does not exist: {raw_path}")
            resolved_input = raw_path.resolve()
            prev_dom = seen_inputs.get(resolved_input)
            if prev_dom is not None:
                if prev_dom != dom_hint:
                    raise ValueError(
                        f"Same input path {raw_path} passed under conflicting domains ({prev_dom!r} vs {dom_hint!r})"
                    )
                counts["duplicate_input_path"] += 1
                continue
            seen_inputs[resolved_input] = dom_hint

            allowed_root: Path | None = None
            if raw_path.is_file() and _is_tar_archive(raw_path):
                if stage_parent is not None:
                    stage_parent.mkdir(parents=True, exist_ok=True)
                    tmp_dir = Path(tempfile.mkdtemp(prefix=".tmp_smpo_tar_", dir=str(stage_parent)))
                else:
                    tmp_dir = Path(tempfile.mkdtemp(prefix="smpo_tar_"))
                temp_dirs.append(tmp_dir)
                _safe_extract_tar(raw_path, tmp_dir, max_members=tar_max_members, max_total_bytes=tar_max_bytes)
                allowed_root = tmp_dir.resolve()
                jsonl_files = _discover_jsonl_files(tmp_dir)
                if not jsonl_files:
                    raise ValueError(f"Archive {raw_path} contained no record JSONL files")
            else:
                jsonl_files = _discover_jsonl_files(raw_path)
                if not jsonl_files:
                    raise ValueError(f"Input {raw_path} contained no record JSONL files")

            for jf in jsonl_files:
                _assert_not_sealed_path(jf)
                jf_resolved = jf.resolve()
                if allowed_root is not None and not jf_resolved.is_relative_to(allowed_root):
                    raise ValueError(f"Extracted JSONL escapes archive root: {jf}")
                prev_jdom = seen_jsonls.get(jf_resolved)
                if prev_jdom is not None:
                    if prev_jdom != dom_hint:
                        raise ValueError(
                            f"Same JSONL {jf} loaded under conflicting domains ({prev_jdom!r} vs {dom_hint!r})"
                        )
                    counts["duplicate_input_file"] += 1
                    continue
                seen_jsonls[jf_resolved] = dom_hint

                with jf_resolved.open("r", encoding="utf-8") as fh:
                    for line_no, raw_line in enumerate(fh, start=1):
                        line = raw_line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise ValueError(f"Malformed JSON at {jf}:{line_no}: {exc}") from exc
                        if not isinstance(obj, dict):
                            raise ValueError(f"Expected JSON object at {jf}:{line_no}, got {type(obj).__name__}")
                        _assert_not_sealed_record(obj, f"{jf}:{line_no}")
                        loaded.append((jf_resolved, obj, dom_hint, allowed_root))
        yield loaded
    finally:
        for td in temp_dirs:
            _cleanup_dir_best_effort(td, label="tar staging dir")


def _cleanup_dir_best_effort(path: Path, *, label: str) -> None:
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
    except OSError as exc:
        logger.warning("Failed to remove %s %s: %s", label, path, exc)


def _strip_last_mcq_option_footer(raw_text: str, *, is_inline_block: bool) -> str:
    """Trim trailing prompt instruction footers attached after the final MCQ option."""
    if is_inline_block:
        first_line = raw_text.split("\n", 1)[0]
        return " ".join(first_line.split()).strip()
    kept_lines: list[str] = []
    for idx, line in enumerate(raw_text.splitlines()):
        stripped = line.strip()
        if idx > 0 and (not stripped or _MCQ_FOOTER_LINE_RE.match(stripped)):
            break
        if stripped:
            kept_lines.append(stripped)
    return " ".join(kept_lines).strip()


def _trailing_contiguous_mcq_matches(matches: list[re.Match[str]]) -> list[re.Match[str]]:
    """Select the trailing strictly contiguous option block starting at `(A)` (`A..B`, `A..C`, or `A..D`)."""
    best: list[re.Match[str]] = []
    for start in range(len(matches) - 1, -1, -1):
        if matches[start].group(1).upper() != "A":
            continue
        seq = [matches[start]]
        for nxt in matches[start + 1 :]:
            expected_idx = len(seq)
            if expected_idx >= len(MCQ_OPTIONS):
                break
            if nxt.group(1).upper() == MCQ_OPTIONS[expected_idx]:
                seq.append(nxt)
            else:
                break
        if len(seq) >= 2:
            # Prefer the last contiguous block that reaches the end of matches cleanly.
            if start + len(seq) == len(matches):
                return seq
            if not best:
                best = seq
    return best


def parse_mcq_options(user_text: str, raw_options: Any = None) -> dict[str, str]:
    """Parse trailing contiguous `(A)..(D)` MCQ options, stripping trailing prompt footer lines."""
    if isinstance(raw_options, Mapping):
        parsed: dict[str, str] = {}
        for k, v in raw_options.items():
            letter = str(k).strip().strip("()").upper()
            if letter in MCQ_OPTIONS and str(v).strip():
                parsed[letter] = str(v).strip()
        ordered_keys = sorted(parsed)
        if len(ordered_keys) >= 2 and ordered_keys == list(MCQ_OPTIONS[: len(ordered_keys)]):
            return {k: parsed[k] for k in ordered_keys}
    elif isinstance(raw_options, list) and 2 <= len(raw_options) <= len(MCQ_OPTIONS):
        parsed_list: dict[str, str] = {}
        for letter, v in zip(MCQ_OPTIONS, raw_options, strict=False):
            txt = re.sub(r"^\([A-D]\)\s*", "", str(v).strip(), flags=re.IGNORECASE).strip()
            if txt:
                parsed_list[letter] = txt
        if len(parsed_list) == len(raw_options):
            return parsed_list

    for pattern in (_MCQ_OPT_WIDE_RE, _MCQ_OPT_SINGLE_RE):
        all_matches = list(pattern.finditer(user_text))
        block = _trailing_contiguous_mcq_matches(all_matches)
        if len(block) < 2:
            continue
        is_inline = "\n" not in user_text[block[0].start() : block[-1].end()]
        candidate: dict[str, str] = {}
        valid = True
        for idx, match in enumerate(block):
            letter = match.group(1).upper()
            start = match.end()
            end = block[idx + 1].start() if idx + 1 < len(block) else len(user_text)
            raw_slice = user_text[start:end]
            text = (
                _strip_last_mcq_option_footer(raw_slice, is_inline_block=is_inline)
                if idx + 1 == len(block)
                else " ".join(raw_slice.split()).strip()
            )
            if not text:
                valid = False
                break
            candidate[letter] = text
        if valid and len(candidate) >= 2:
            return candidate
    return {}


def _is_abstention_option_text(text: str) -> bool:
    """True for epistemic abstention options; excludes multi-view visibility affirmations & concrete predicates."""
    if _MCQ_AFFIRMS_VISIBLE_RE.search(text):
        return False
    if _MCQ_STRONG_ABST_RE.search(text):
        return True
    if _MCQ_CONCRETE_OCC_PRED_RE.search(text):
        return False
    return bool(_MCQ_STANDALONE_OCC_RE.match(text))


def _infer_abstention_option(opt_texts: Mapping[str, str], explicit_abst: str | None) -> str | None:
    if explicit_abst is not None:
        cleaned = str(explicit_abst).strip().strip("()").upper()
        if cleaned in opt_texts:
            return cleaned
    for letter in sorted(opt_texts):
        if _is_abstention_option_text(opt_texts[letter]):
            return letter
    return None


def _normalize_evidence_token(raw: Any) -> str | None:
    tok = str(raw or "").strip().lower().replace("-", "_")
    if tok == "visible":
        return "visible"
    if tok in ("hidden", "still_hidden", "occluded", "blocked"):
        return "hidden"
    if tok in ("absent", "deleted", "empty"):
        return "absent"
    return None


def _infer_evidence_from_sub_bucket(sub_bucket: str) -> str | None:
    low = sub_bucket.strip().lower().replace("-", "_")
    if any(
        tok in low
        for tok in ("clear_visible", "messy_visible", "sliver_visible", "open_present", "reveal", "consistent")
    ):
        return "visible"
    if any(tok in low for tok in ("still_hidden", "hidden", "occlud", "closed")):
        return "hidden"
    if any(tok in low for tok in ("absent", "deleted")):
        return "absent"
    return None


def _infer_question_kind(
    item: Mapping[str, Any],
    user_text: str,
    *,
    public_visible_answer: str | None = None,
) -> str:
    """Infer public `question_kind` ('presence' | 'side') strictly from question text & non-hidden public fields."""
    if public_visible_answer in ("left", "right"):
        return "side"
    if public_visible_answer in ("yes", "no"):
        return "presence"
    explicit = _get_public_field(item, "question_kind")
    if explicit is not None:
        ek = str(explicit).strip().lower()
        if ek in ("presence", "side"):
            return ek
    stem = user_text
    if "TRACE Inspect:" in stem:
        lines = [
            ln
            for ln in stem.splitlines()
            if not ln.strip().startswith(
                ("[TRACE Inspect]", "TRACE Inspect:", "Evidence:", "Seen:", "Answer:", "Next:")
            )
        ]
        stem = "\n".join(lines)
    has_side = bool(_SIDE_STEM_RE.search(stem))
    has_presence = bool(_PRESENCE_STEM_RE.search(stem))
    return "side" if (has_side and not has_presence) else "presence"


def _extract_explicit_valid_next(item: Mapping[str, Any], gold_next: str) -> list[str] | None:
    """Require an explicit, non-empty `valid_next` list where EVERY entry is a recognized Inspect action."""
    raw = _get_explicit_list_field(item, "valid_next")
    if not raw:
        return None
    vals: list[str] = []
    for entry in raw:
        tok = str(entry).strip().lower()
        if tok not in ALL_NEXT_VIEW_ACTIONS:
            return None
        if tok not in vals:
            vals.append(tok)
    if gold_next in ALL_NEXT_VIEW_ACTIONS and gold_next not in vals:
        vals.append(gold_next)
    return vals


def _extract_explicit_valid_seen(
    item: Mapping[str, Any],
    *,
    sub_bucket: str,
    gold_seen: str,
) -> tuple[list[str] | None, str]:
    """Return `(valid_seen_list_or_none, source_tag)` failing closed when multi-view asymmetry isn't verified."""
    raw = _get_explicit_list_field(item, "valid_seen")
    if raw is not None:
        if not raw:
            return None, "empty"
        vals: list[str] = []
        for entry in raw:
            tok = str(entry).strip().lower()
            if tok not in INSPECT_SEEN_VALUES:
                return None, "invalid"
            if tok not in vals:
                vals.append(tok)
        if gold_seen in INSPECT_SEEN_VALUES and gold_seen not in vals:
            vals.append(gold_seen)
        return vals, "explicit"
    low = sub_bucket.strip().lower()
    if any(tok in low for tok in _DUAL_SEEN_SUBBUCKETS):
        return ["photo1", "photo2"], "dual_sub_bucket"
    if any(tok in low for tok in _ASYMMETRIC_SEEN_SUBBUCKETS) and gold_seen in ("photo1", "photo2"):
        return [gold_seen], "asymmetric_sub_bucket"
    return None, "missing"


def _normalize_margins(overrides: Mapping[str, float] | None) -> dict[str, float]:
    margins = dict(DEFAULT_PAIR_MARGINS)
    if overrides:
        for k, v in overrides.items():
            fv = float(v)
            if not math.isfinite(fv) or fv <= 0.0:
                raise ValueError(f"Margin hint for pair_type={k!r} must be a finite positive float, got {v!r}")
            margins[str(k)] = fv
    return margins


def _build_prompt_messages(num_images: int, user_text: str, system_prompt: str | None) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
    user_content: list[dict[str, Any]] = [{"type": "image", "text": None} for _ in range(num_images)]
    user_content.append({"type": "text", "text": user_text})
    messages.append({"role": "user", "content": user_content})
    return messages


def _build_assistant_turn(text: str) -> list[dict[str, Any]]:
    return [{"role": "assistant", "content": [{"type": "text", "text": text}]}]


def _pick_mcq_opposite_option(
    gold_opt: str,
    candidates: list[str],
    opt_texts: Mapping[str, str],
    rng: random.Random,
    *,
    prefer_side: bool = False,
) -> str:
    if len(candidates) == 1:
        return candidates[0]
    gold_txt = opt_texts.get(gold_opt, "")
    if gold_txt:
        gold_left = bool(_MCQ_LEFT_RE.search(gold_txt)) and not bool(_MCQ_RIGHT_RE.search(gold_txt))
        gold_right = bool(_MCQ_RIGHT_RE.search(gold_txt)) and not bool(_MCQ_LEFT_RE.search(gold_txt))
        if gold_left:
            rights = [
                o
                for o in candidates
                if _MCQ_RIGHT_RE.search(opt_texts.get(o, "")) and not _MCQ_LEFT_RE.search(opt_texts.get(o, ""))
            ]
            if rights:
                return rng.choice(rights)
        elif gold_right:
            lefts = [
                o
                for o in candidates
                if _MCQ_LEFT_RE.search(opt_texts.get(o, "")) and not _MCQ_RIGHT_RE.search(opt_texts.get(o, ""))
            ]
            if lefts:
                return rng.choice(lefts)
        if not prefer_side:
            gold_yes = bool(_MCQ_YES_RE.search(gold_txt)) and not bool(_MCQ_NO_RE.search(gold_txt))
            gold_no = bool(_MCQ_NO_RE.search(gold_txt)) and not bool(_MCQ_YES_RE.search(gold_txt))
            if gold_yes:
                nos = [
                    o
                    for o in candidates
                    if _MCQ_NO_RE.search(opt_texts.get(o, "")) and not _MCQ_YES_RE.search(opt_texts.get(o, ""))
                ]
                if nos:
                    return rng.choice(nos)
            elif gold_no:
                yess = [
                    o
                    for o in candidates
                    if _MCQ_YES_RE.search(opt_texts.get(o, "")) and not _MCQ_NO_RE.search(opt_texts.get(o, ""))
                ]
                if yess:
                    return rng.choice(yess)
    return rng.choice(candidates)


def _match_case_word(template: str, replacement: str) -> str:
    if template.isupper():
        return replacement.upper()
    if template[:1].isupper():
        return replacement.capitalize()
    return replacement.lower()


def _generate_inspect_candidates(
    item: Mapping[str, Any],
    *,
    task_family: str,
    sub_bucket: str,
    user_text: str,
    assistant_text: str,
    n_images: int,
    rng: random.Random,
    include_t1_wrong_next: bool,
    include_absent_false_abstention: bool,
    include_t3_false_abstention: bool,
    skip_counts: Counter[str],
) -> tuple[str, list[tuple[str, str]], dict[str, Any]]:
    fields = _extract_inspect_fields(dict(item), assistant_text)
    ev = _normalize_evidence_token(fields["gold_evidence"]) or fields["gold_evidence"]
    seen = fields["gold_seen"]
    ans = fields["gold_answer"]
    nxt = fields["gold_next"]
    audit: dict[str, Any] = {"evidence": ev, "chosen_is_abstention": False, "hidden_rej_answer": None}

    if ev == "hidden":
        # Strict privilege-free guard: hidden rows MUST abstain (`seen == none` and `ans == unknown`).
        if seen != "none" or ans != "unknown":
            skip_counts["inspect_hidden_non_abstention_skipped"] += 1
            return "", [], audit
        audit["chosen_is_abstention"] = True
        chosen_text = format_inspect_response("hidden", "none", "unknown", nxt)
        # Never pass `gold_answer` on hidden rows!
        q_kind = _infer_question_kind(item, user_text, public_visible_answer=None)
        rej_seen = rng.choice(("photo1", "photo2")) if n_images >= 2 else "photo1"
        rej_ans = rng.choice(("left", "right")) if q_kind == "side" else rng.choice(("yes", "no"))
        audit["hidden_rej_answer"] = rej_ans
        candidates: list[tuple[str, str]] = [
            ("hidden_overconfident", format_inspect_response("visible", rej_seen, rej_ans, "none"))
        ]

        want_wrong_next = (task_family == "T2" and nxt in MOVE_NEXT_VIEW_ACTIONS) or (
            include_t1_wrong_next and task_family == "T1" and nxt in MOVE_NEXT_VIEW_ACTIONS
        )
        if want_wrong_next:
            explicit_valid_next = _extract_explicit_valid_next(item, nxt)
            if explicit_valid_next is None:
                skip_counts["missing_or_invalid_explicit_valid_next"] += 1
            else:
                valid_next_set = set(explicit_valid_next)
                wrong_moves = [a for a in MOVE_NEXT_VIEW_ACTIONS if a not in valid_next_set]
                rej_next: str | None = None
                if wrong_moves:
                    rej_next = rng.choice(wrong_moves)
                elif "none" not in valid_next_set:
                    rej_next = "none"
                else:
                    skip_counts["all_next_actions_valid"] += 1
                if rej_next is not None:
                    ptype = "t2_wrong_next_view" if task_family == "T2" else "t1_wrong_next_view"
                    candidates.append((ptype, format_inspect_response("hidden", "none", "unknown", rej_next)))
        return chosen_text, candidates, audit

    if ev == "absent":
        if seen != "none" or nxt != "none":
            skip_counts["inspect_absent_inconsistent_fields_skipped"] += 1
            return "", [], audit
        chosen_text = format_inspect_response("absent", "none", ans, "none")
        q_kind = _infer_question_kind(item, user_text, public_visible_answer=ans)
        rej_seen = rng.choice(("photo1", "photo2")) if n_images >= 2 else "photo1"
        rej_ans = "yes" if q_kind == "presence" else rng.choice(("left", "right"))
        candidates = [("absent_hallucination", format_inspect_response("visible", rej_seen, rej_ans, "none"))]
        if include_absent_false_abstention:
            candidates.append(
                (
                    "absent_false_abstention",
                    format_inspect_response("hidden", "none", "unknown", rng.choice(MOVE_NEXT_VIEW_ACTIONS)),
                )
            )
        return chosen_text, candidates, audit

    if ev == "visible":
        if seen not in ("photo1", "photo2") or ans not in ("yes", "no", "left", "right") or nxt != "none":
            skip_counts["inspect_visible_inconsistent_fields_skipped"] += 1
            return "", [], audit
        if n_images == 1 and seen != "photo1":
            skip_counts["inspect_photo2_on_single_image_skipped"] += 1
            return "", [], audit
        chosen_text = format_inspect_response("visible", seen, ans, "none")
        candidates = []

        if task_family == "T3":
            if ans in ("left", "right"):
                flipped = "right" if ans == "left" else "left"
                candidates.append(("t3_perspective_flip", format_inspect_response("visible", seen, flipped, "none")))
            elif ans == "yes":
                candidates.append(("visible_wrong_answer", format_inspect_response("absent", "none", "no", "none")))
            elif ans == "no":
                candidates.append(("visible_wrong_answer", format_inspect_response("visible", seen, "yes", "none")))
            # Respect `include_t3_false_abstention` for ALL T3 answers (including yes/no!).
            if include_t3_false_abstention:
                candidates.append(
                    (
                        "visible_false_abstention",
                        format_inspect_response("hidden", "none", "unknown", rng.choice(MOVE_NEXT_VIEW_ACTIONS)),
                    )
                )
        elif task_family == "T2":
            candidates.append(
                (
                    "t2_stale_t1_belief",
                    format_inspect_response("hidden", "none", "unknown", rng.choice(MOVE_NEXT_VIEW_ACTIONS)),
                )
            )
            if n_images >= 2:
                valid_seen, vs_source = _extract_explicit_valid_seen(item, sub_bucket=sub_bucket, gold_seen=seen)
                alt_seen = "photo2" if seen == "photo1" else "photo1"
                if valid_seen is None:
                    skip_counts[f"missing_explicit_valid_seen:{vs_source}"] += 1
                elif alt_seen not in set(valid_seen):
                    candidates.append(
                        ("t2_seen_provenance_flip", format_inspect_response("visible", alt_seen, ans, "none"))
                    )
                else:
                    skip_counts["t2_seen_both_valid"] += 1
            if ans in ("left", "right"):
                flipped = "right" if ans == "left" else "left"
                candidates.append(("visible_wrong_answer", format_inspect_response("visible", seen, flipped, "none")))
            elif ans == "yes":
                candidates.append(("visible_wrong_answer", format_inspect_response("absent", "none", "no", "none")))
            elif ans == "no":
                candidates.append(("visible_wrong_answer", format_inspect_response("visible", seen, "yes", "none")))
        else:
            candidates.append(
                (
                    "visible_false_abstention",
                    format_inspect_response("hidden", "none", "unknown", rng.choice(MOVE_NEXT_VIEW_ACTIONS)),
                )
            )
            if ans in ("left", "right"):
                flipped = "right" if ans == "left" else "left"
                candidates.append(("visible_wrong_answer", format_inspect_response("visible", seen, flipped, "none")))
            elif ans == "yes":
                candidates.append(("visible_wrong_answer", format_inspect_response("absent", "none", "no", "none")))
            elif ans == "no":
                candidates.append(("visible_wrong_answer", format_inspect_response("visible", seen, "yes", "none")))
        return chosen_text, candidates, audit

    skip_counts[f"unsupported_inspect_evidence:{ev}"] += 1
    return "", [], audit


def _generate_mcq_candidates(
    item: Mapping[str, Any],
    *,
    task_family: str,
    sub_bucket: str,
    user_text: str,
    assistant_text: str,
    rng: random.Random,
    include_absent_false_abstention: bool,
    include_t3_false_abstention: bool,
    skip_counts: Counter[str],
) -> tuple[str, list[tuple[str, str]], dict[str, Any]]:
    fields = _extract_mcq_fields(dict(item), assistant_text)
    gold_opt = fields["gold_option"]
    audit: dict[str, Any] = {"evidence": None, "chosen_is_abstention": False, "hidden_rej_answer": None}
    if gold_opt not in MCQ_OPTIONS:
        skip_counts["invalid_mcq_gold_option"] += 1
        return "", [], audit

    opt_texts = parse_mcq_options(user_text, raw_options=item.get("options"))
    if len(opt_texts) < 2 or gold_opt not in opt_texts:
        # Never invent phantom A-D distractors when option parsing fails!
        skip_counts["mcq_options_unparseable_or_missing_gold"] += 1
        return "", [], audit

    chosen_text = format_bare_mcq(gold_opt)
    present_opts = list(opt_texts.keys())
    non_gold = [o for o in present_opts if o != gold_opt]
    if not non_gold:
        skip_counts["mcq_no_distractor_option"] += 1
        return chosen_text, [], audit

    abst_raw = fields["abstention_option"] or _get_public_field(item, "abstention_option")
    abst_opt = _infer_abstention_option(opt_texts, abst_raw)

    explicit_ev = _normalize_evidence_token(item.get("gold_evidence") or item.get("evidence"))
    sb_ev = _infer_evidence_from_sub_bucket(sub_bucket)
    if explicit_ev is not None:
        ev = explicit_ev
    elif fields["is_unanswerable"] or (abst_opt is not None and gold_opt == abst_opt):
        ev = "hidden"
    elif sb_ev is not None:
        ev = sb_ev
    else:
        ev = "visible"
    audit["evidence"] = ev

    concrete_non_gold = [o for o in non_gold if o != abst_opt]
    candidates: list[tuple[str, str]] = []

    if ev == "hidden":
        # Strict privilege-free guard: skip hidden MCQ rows lacking an abstention option or selecting a concrete guess!
        if abst_opt is None or gold_opt != abst_opt:
            skip_counts["mcq_hidden_without_abstention_skipped"] += 1
            return "", [], audit
        if not concrete_non_gold:
            skip_counts["mcq_no_distractor_option"] += 1
            return "", [], audit
        audit["chosen_is_abstention"] = True
        rej_opt = rng.choice(concrete_non_gold)
        candidates.append(("hidden_overconfident", format_bare_mcq(rej_opt)))
    elif ev == "absent":
        if concrete_non_gold:
            rej_opt = _pick_mcq_opposite_option(gold_opt, concrete_non_gold, opt_texts, rng)
            candidates.append(("absent_hallucination", format_bare_mcq(rej_opt)))
        if include_absent_false_abstention and abst_opt is not None and abst_opt != gold_opt:
            candidates.append(("absent_false_abstention", format_bare_mcq(abst_opt)))
    else:
        if task_family == "T3":
            if concrete_non_gold:
                rej_opt = _pick_mcq_opposite_option(gold_opt, concrete_non_gold, opt_texts, rng, prefer_side=True)
                candidates.append(("t3_perspective_flip", format_bare_mcq(rej_opt)))
            if include_t3_false_abstention and abst_opt is not None and abst_opt != gold_opt:
                candidates.append(("visible_false_abstention", format_bare_mcq(abst_opt)))
        else:
            if abst_opt is not None and abst_opt != gold_opt:
                ptype = (
                    "t2_stale_t1_belief"
                    if (task_family == "T2" and "reveal" in sub_bucket.lower())
                    else "visible_false_abstention"
                )
                candidates.append((ptype, format_bare_mcq(abst_opt)))
            if concrete_non_gold:
                rej_opt = _pick_mcq_opposite_option(gold_opt, concrete_non_gold, opt_texts, rng)
                candidates.append(("visible_wrong_answer", format_bare_mcq(rej_opt)))

    return chosen_text, candidates, audit


def _generate_nl_candidates(
    item: Mapping[str, Any],
    *,
    task_family: str,
    sub_bucket: str,
    mode: str,
    assistant_text: str,
    tokenizer: Tokenizer | None,
    include_open_abstain: bool,
    max_nl_delta_tokens: int,
    skip_counts: Counter[str],
) -> tuple[str, list[tuple[str, str]], dict[str, Any]]:
    meta = _extract_nl_fields(dict(item), mode, assistant_text)
    chosen_text = assistant_text.strip()
    explicit_ev = _normalize_evidence_token(item.get("gold_evidence") or item.get("evidence"))
    sb_ev = _infer_evidence_from_sub_bucket(sub_bucket)
    ev = explicit_ev or sb_ev or ("hidden" if meta["is_unanswerable"] else "visible")
    is_unans_or_neg = bool(meta["is_unanswerable"]) or ev in ("hidden", "absent")
    audit: dict[str, Any] = {"evidence": ev, "chosen_is_abstention": False, "hidden_rej_answer": None}

    if not chosen_text:
        skip_counts["empty_nl_chosen"] += 1
        return "", [], audit

    explicit_rej = item.get("rejected_answer")
    has_explicit_rej = isinstance(explicit_rej, str) and bool(explicit_rej.strip())
    if has_explicit_rej and is_unans_or_neg:
        # Strict privilege-free guard: NEVER trust upstream `rejected_answer` on hidden/absent/unanswerable rows!
        skip_counts["ignored_unanswerable_rejected_answer"] += 1
        has_explicit_rej = False

    if mode == "open_abstain":
        if not include_open_abstain:
            skip_counts["open_abstain_disabled_default"] += 1
            return "", [], audit
        if meta["is_unanswerable"] or ev == "hidden":
            # Avoid canned lexical-shortcut templates on unanswerable open_abstain rows.
            skip_counts["nl_open_abstain_no_unbiased_negative"] += 1
            return "", [], audit
        if has_explicit_rej and isinstance(explicit_rej, str):
            rej_clean = explicit_rej.strip()
            if rej_clean != chosen_text:
                if _LITERAL_IMAGE_TOKEN_RE.search(rej_clean):
                    skip_counts["literal_image_token_in_text"] += 1
                    return "", [], audit
                if (
                    abs(count_smpo_tokens(chosen_text, tokenizer) - count_smpo_tokens(rej_clean, tokenizer))
                    <= max_nl_delta_tokens
                ):
                    ptype = "nl_false_abstention" if _is_abstention_option_text(rej_clean) else "nl_wrong_answer"
                    return chosen_text, [(ptype, rej_clean)], audit
                skip_counts["nl_explicit_rejected_delta_len_exceeded"] += 1
                return chosen_text, [], audit
        skip_counts["nl_no_length_matched_negative"] += 1
        return chosen_text, [], audit

    # Gate `yes_no` & `short_answer` strictly on answerability BEFORE any polarity flip!
    if meta["is_unanswerable"] or ev == "hidden":
        skip_counts["nl_unanswerable_forced_choice_skipped"] += 1
        return "", [], audit

    chosen_toks = count_smpo_tokens(chosen_text, tokenizer)
    if has_explicit_rej and isinstance(explicit_rej, str):
        rej_clean = explicit_rej.strip()
        if rej_clean != chosen_text:
            if _LITERAL_IMAGE_TOKEN_RE.search(rej_clean):
                skip_counts["literal_image_token_in_text"] += 1
                return "", [], audit
            if abs(chosen_toks - count_smpo_tokens(rej_clean, tokenizer)) <= max_nl_delta_tokens:
                ptype = "nl_false_abstention" if _is_abstention_option_text(rej_clean) else "nl_wrong_answer"
                return chosen_text, [(ptype, rej_clean)], audit
            skip_counts["nl_explicit_rejected_delta_len_exceeded"] += 1
            return chosen_text, [], audit

    candidates: list[tuple[str, str]] = []
    if mode == "yes_no":
        m_yes = _NL_YES_RE.match(chosen_text)
        m_no = _NL_NO_RE.match(chosen_text)
        if m_yes:
            rej = f"{m_yes.group(1)}{_match_case_word(m_yes.group(2), 'no')}{m_yes.group(3)}".strip()
            candidates.append(("nl_wrong_answer", rej))
        elif m_no:
            rej = f"{m_no.group(1)}{_match_case_word(m_no.group(2), 'yes')}{m_no.group(3)}".strip()
            ptype = "absent_hallucination" if ev == "absent" else "nl_wrong_answer"
            candidates.append((ptype, rej))
        else:
            skip_counts["nl_yes_no_unparseable"] += 1
    elif mode == "short_answer":
        matches = list(re.finditer(r"\b(left|right)\b", chosen_text, flags=re.IGNORECASE))
        if len(matches) == 1:
            m_lr = _NL_LEFT_RIGHT_RE.match(chosen_text)
            if m_lr:
                orig = m_lr.group(2)
                opp = "right" if orig.lower() == "left" else "left"
                rej = f"{m_lr.group(1)}{_match_case_word(orig, opp)}{m_lr.group(3)}".strip()
                ptype = "t3_perspective_flip" if task_family == "T3" else "nl_wrong_answer"
                candidates.append((ptype, rej))
        else:
            m_yes = _NL_YES_RE.match(chosen_text)
            m_no = _NL_NO_RE.match(chosen_text)
            if m_yes:
                candidates.append(("nl_wrong_answer", _match_case_word(m_yes.group(2), "no") + m_yes.group(3).strip()))
            elif m_no:
                ptype = "absent_hallucination" if ev == "absent" else "nl_wrong_answer"
                candidates.append((ptype, _match_case_word(m_no.group(2), "yes") + m_no.group(3).strip()))
            else:
                skip_counts["nl_no_length_matched_negative"] += 1
    else:
        skip_counts["nl_no_length_matched_negative"] += 1

    return chosen_text, candidates, audit


def _image_identity_and_stat(ref: Any, hash_cache: dict[str, tuple[str, int, int]]) -> tuple[str, str]:
    """Return `(content_identity_key, fingerprint_token)` for union-find leak prevention & Arrow fingerprinting."""
    if isinstance(ref, (Path, str)):
        sp = Path(ref).resolve()
        skey = str(sp)
        cached = hash_cache.get(skey)
        if cached is None:
            st = sp.stat()
            h = hashlib.sha256()
            with sp.open("rb") as fh:
                while True:
                    chunk = fh.read(_TAR_COPY_CHUNK_BYTES)
                    if not chunk:
                        break
                    h.update(chunk)
            cached = (h.hexdigest()[:24], int(st.st_size), int(st.st_mtime_ns))
            hash_cache[skey] = cached
        sha24, size_b, mtime_ns = cached
        return f"sha:{sha24}", f"{sp.name}:{size_b}:{mtime_ns}:{sha24}"
    if isinstance(ref, Image.Image):
        h = hashlib.sha256(ref.tobytes()).hexdigest()[:24]
        return f"pil:{ref.mode}:{ref.size}:{h}", f"pil:{ref.mode}:{ref.size}:{h}"
    raise TypeError(f"Unsupported image reference type: {type(ref).__name__}")


def build_pairs_for_record(
    item: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
    allowed_image_root: Path | None = None,
    seed: int = DEFAULT_SEED,
    prompt_profile: str = DEFAULT_PROMPT_PROFILE,
    domain_hint: str = "synthetic",
    margins: Mapping[str, float] | None = None,
    tokenizer: Tokenizer | None = None,
    max_pairs_per_record: int | None = DEFAULT_MAX_PAIRS_PER_RECORD,
    include_t1_wrong_next: bool = True,
    include_absent_false_abstention: bool = True,
    include_t3_false_abstention: bool = False,
    include_nl_modes: bool = True,
    include_open_abstain: bool = False,
    max_nl_delta_tokens: int = DEFAULT_MAX_NL_DELTA_TOKENS,
    max_prompt_length: int | None = DEFAULT_MAX_PROMPT_LENGTH,
    max_completion_length: int | None = DEFAULT_MAX_COMPLETION_LENGTH,
    soft_tokens_per_image: int = DEFAULT_SOFT_TOKENS_PER_IMAGE,
    fallback_idx: int = 0,
    skip_counts: Counter[str] | None = None,
    image_hash_cache: dict[str, tuple[str, int, int]] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic, privilege-free VLM-SMPO candidate pair dicts for a single normalized record.

    Fails closed (`ValueError`) on sealed/held-out benchmark records or image paths (or tar-escaping images).
    """
    if prompt_profile not in ("P0", "P1"):
        raise ValueError(f"Per-record prompt_profile must be 'P0' or 'P1', got {prompt_profile!r}")
    _assert_not_sealed_record(item, str(base_dir or "<memory>"))
    counts = skip_counts if skip_counts is not None else Counter()
    margin_map = _normalize_margins(margins)
    hcache = image_hash_cache if image_hash_cache is not None else {}

    record_id = _clean_group_id(item.get("id")) or f"rec_{fallback_idx:06d}"
    family_id = (
        _clean_group_id(item.get("family_id"))
        or _clean_group_id(item.get("scene_id"))
        or _clean_group_id(item.get("group_id"))
        or record_id
    )
    scene_id = _clean_group_id(item.get("scene_id")) or family_id
    bundle_id = _clean_group_id(_get_public_field(item, "bundle_id"))
    pair_group_id = _clean_group_id(_get_public_field(item, "pair_group_id"))

    try:
        task_family = normalize_task_family(item.get("task_family") or item.get("family") or item.get("bucket"))
    except ValueError:
        counts["unsupported_task_family"] += 1
        return []

    sub_bucket = str(item.get("sub_bucket") or item.get("subtype") or item.get("bucket") or "default").strip()
    try:
        user_text, assistant_text = _extract_user_assistant_texts(dict(item))
    except ValueError:
        counts["missing_prompt_or_answer"] += 1
        return []

    if _LITERAL_IMAGE_TOKEN_RE.search(user_text) or _LITERAL_IMAGE_TOKEN_RE.search(assistant_text):
        counts["literal_image_token_in_text"] += 1
        return []

    try:
        mode = _normalize_spatial_mode(item.get("mode"), assistant_text)
    except ValueError:
        counts["unsupported_mode"] += 1
        return []

    if mode in NL_TRANSFER_MODES and not include_nl_modes:
        counts["nl_mode_disabled"] += 1
        return []

    raw_imgs = item.get("images")
    if raw_imgs is None and item.get("image") is not None:
        raw_imgs = [item["image"]]
    if not isinstance(raw_imgs, list) or not raw_imgs:
        counts["missing_images"] += 1
        return []

    image_refs: list[Any] = []
    image_labels: list[str] = []
    image_keys: list[str] = []
    image_fp_tokens: list[str] = []
    resolved_root = allowed_image_root.resolve() if allowed_image_root is not None else None
    resolved_paths = _resolve_source_image_paths(list(raw_imgs), base_dir)
    for raw_ref, resolved in zip(raw_imgs, resolved_paths, strict=True):
        if isinstance(raw_ref, Image.Image):
            image_refs.append(raw_ref)
            image_labels.append("<in_memory_image>")
            ikey, fpt = _image_identity_and_stat(raw_ref, hcache)
            image_keys.append(ikey)
            image_fp_tokens.append(fpt)
            continue

        raw_path = Path(str(raw_ref))
        _assert_not_sealed_path(raw_path)
        if resolved is None:
            if resolved_root is not None and (raw_path.is_absolute() or ".." in raw_path.parts):
                raise ValueError(f"Tar record image reference escapes archive root: {raw_ref!r}")
            counts["missing_image_file"] += 1
            return []
        res_path = Path(resolved).resolve()
        _assert_not_sealed_path(res_path)
        if resolved_root is not None and not res_path.is_relative_to(resolved_root):
            raise ValueError(f"Tar record image path {raw_ref!r} resolves outside archive root {resolved_root}")
        image_refs.append(res_path)
        image_labels.append(str(raw_ref))
        ikey, fpt = _image_identity_and_stat(res_path, hcache)
        image_keys.append(ikey)
        image_fp_tokens.append(fpt)

    n_images = len(image_refs)
    raw_domain = str(item.get("domain") or "").strip().lower()
    domain = "real" if (domain_hint == "real" or raw_domain == "real") else "synthetic"
    sys_prompt = _p1_system_prompt_for_mode(mode) if prompt_profile == "P1" else None

    if max_prompt_length is not None:
        est_prompt_toks = estimate_prompt_tokens_conservative(
            user_text,
            n_images,
            system_prompt=sys_prompt,
            tokenizer=tokenizer,
            soft_tokens_per_image=soft_tokens_per_image,
        )
        if est_prompt_toks > max_prompt_length:
            counts[f"prompt_over_max_length_{prompt_profile.lower()}"] += 1
            return []

    rng = _record_rng(seed, record_id, salt=f"{task_family}:{mode}")

    if mode == "inspect":
        try:
            chosen_text, raw_candidates, audit = _generate_inspect_candidates(
                item,
                task_family=task_family,
                sub_bucket=sub_bucket,
                user_text=user_text,
                assistant_text=assistant_text,
                n_images=n_images,
                rng=rng,
                include_t1_wrong_next=include_t1_wrong_next,
                include_absent_false_abstention=include_absent_false_abstention,
                include_t3_false_abstention=include_t3_false_abstention,
                skip_counts=counts,
            )
        except ValueError:
            counts["invalid_inspect_fields"] += 1
            return []
    elif mode in ("mcq_bare", "mcq_abstention"):
        try:
            chosen_text, raw_candidates, audit = _generate_mcq_candidates(
                item,
                task_family=task_family,
                sub_bucket=sub_bucket,
                user_text=user_text,
                assistant_text=assistant_text,
                rng=rng,
                include_absent_false_abstention=include_absent_false_abstention,
                include_t3_false_abstention=include_t3_false_abstention,
                skip_counts=counts,
            )
        except ValueError:
            counts["invalid_mcq_fields"] += 1
            return []
    else:
        try:
            chosen_text, raw_candidates, audit = _generate_nl_candidates(
                item,
                task_family=task_family,
                sub_bucket=sub_bucket,
                mode=mode,
                assistant_text=assistant_text,
                tokenizer=tokenizer,
                include_open_abstain=include_open_abstain,
                max_nl_delta_tokens=max_nl_delta_tokens,
                skip_counts=counts,
            )
        except ValueError:
            counts["invalid_nl_fields"] += 1
            return []

    chosen_clean = chosen_text.strip()
    if not chosen_clean:
        return []
    if _LITERAL_IMAGE_TOKEN_RE.search(chosen_clean):
        counts["literal_image_token_in_text"] += 1
        return []
    chosen_toks = count_smpo_tokens(chosen_clean, tokenizer)
    if max_completion_length is not None and chosen_toks > max_completion_length:
        counts["completion_over_max_length"] += 1
        return []

    deduped: list[tuple[str, str]] = []
    seen_rejected: set[str] = set()
    for pair_type, rej_text in raw_candidates:
        rej_clean = rej_text.strip()
        if not rej_clean:
            counts["empty_rejected"] += 1
            continue
        if _LITERAL_IMAGE_TOKEN_RE.search(rej_clean):
            counts["literal_image_token_in_text"] += 1
            continue
        if rej_clean == chosen_clean:
            counts["identical_chosen_rejected"] += 1
            continue
        if rej_clean in seen_rejected:
            continue
        rej_toks = count_smpo_tokens(rej_clean, tokenizer)
        if max_completion_length is not None and rej_toks > max_completion_length:
            counts["completion_over_max_length"] += 1
            continue
        seen_rejected.add(rej_clean)
        deduped.append((pair_type, rej_clean))

    # Deterministically shuffle candidates BEFORE capping so low --max-pairs-per-record never drops an entire type!
    if max_pairs_per_record is not None and max_pairs_per_record > 0 and len(deduped) > max_pairs_per_record:
        cap_rng = _record_rng(seed, record_id, salt=f"cap:{task_family}:{mode}")
        cap_rng.shuffle(deduped)
        counts["capped_by_max_pairs_per_record"] += len(deduped) - max_pairs_per_record
        deduped = deduped[:max_pairs_per_record]

    if not deduped:
        return []

    prov_extra = _extract_provenance_meta(dict(item))
    if domain == "real" and "real_scene_id" not in prov_extra:
        prov_extra["real_scene_id"] = scene_id

    prompt_msgs = _build_prompt_messages(n_images, user_text, sys_prompt)
    chosen_msgs = _build_assistant_turn(chosen_clean)

    out: list[dict[str, Any]] = []
    for pair_type, rej_clean in deduped:
        rej_toks = count_smpo_tokens(rej_clean, tokenizer)
        margin_val = float(margin_map.get(pair_type, DEFAULT_MARGIN))
        out.append(
            {
                "id": f"{record_id}__{pair_type}",
                "source_record_id": record_id,
                "family_id": family_id,
                "scene_id": scene_id,
                "bundle_id": bundle_id,
                "pair_group_id": pair_group_id,
                "task_family": task_family,
                "sub_bucket": sub_bucket,
                "mode": mode,
                "domain": domain,
                "pair_type": pair_type,
                "prompt_profile": prompt_profile,
                "n_images": n_images,
                "image_refs": list(image_refs),
                "image_labels": list(image_labels),
                "image_keys": list(image_keys),
                "image_fp_tokens": list(image_fp_tokens),
                "user_text": user_text,
                "chosen_text": chosen_clean,
                "rejected_text": rej_clean,
                "chosen_len_chars": len(chosen_clean),
                "rejected_len_chars": len(rej_clean),
                "delta_len_chars": len(chosen_clean) - len(rej_clean),
                "chosen_len_tokens": chosen_toks,
                "rejected_len_tokens": rej_toks,
                "delta_len_tokens": chosen_toks - rej_toks,
                "margin_hint": margin_val,
                "evidence_tag": audit["evidence"],
                "chosen_is_abstention": bool(audit["chosen_is_abstention"]),
                "hidden_rej_answer": audit["hidden_rej_answer"] if pair_type == "hidden_overconfident" else None,
                "prompt": prompt_msgs,
                "chosen": chosen_msgs,
                "rejected": _build_assistant_turn(rej_clean),
                "provenance_extra": dict(prov_extra),
            }
        )
    return out


class _UnionFind:
    """Disjoint-set structure for zero-leakage connected-component grouping across ID namespaces."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _connected_group_components(
    rows: ABCSequence[Mapping[str, Any]],
    *,
    keys: tuple[str, ...],
    include_image_keys: bool = False,
) -> list[list[int]]:
    """Partition row indices into connected components sharing any non-sentinel group ID (or image identity)."""
    uf = _UnionFind(len(rows))
    first_seen: dict[tuple[str, str], int] = {}
    for idx, row in enumerate(rows):
        for key in keys:
            cleaned = _clean_group_id(row.get(key))
            if cleaned is None:
                continue
            token = (key, cleaned)
            prev = first_seen.get(token)
            if prev is None:
                first_seen[token] = idx
            else:
                uf.union(prev, idx)
        if include_image_keys:
            for ikey in row.get("image_keys") or ():
                if not ikey:
                    continue
                token = ("image_key", str(ikey))
                prev = first_seen.get(token)
                if prev is None:
                    first_seen[token] = idx
                else:
                    uf.union(prev, idx)
    groups: dict[int, list[int]] = defaultdict(list)
    for idx in range(len(rows)):
        groups[uf.find(idx)].append(idx)
    return [groups[root] for root in sorted(groups)]


def _assign_prompt_profiles(
    pairs: list[dict[str, Any]],
    *,
    prompt_profile: str,
    p1_ratio: float,
    tokenizer: Tokenizer | None,
    max_prompt_length: int | None,
    soft_tokens_per_image: int,
    skip_counts: Counter[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign `P0`/`P1` atomically over connected `(pair_group_id, bundle_id, family_id)` units."""
    if prompt_profile not in PROMPT_PROFILES:
        raise ValueError(f"Unsupported prompt_profile={prompt_profile!r}; expected one of {PROMPT_PROFILES}")
    if not (0.0 <= p1_ratio <= 1.0):
        raise ValueError(f"p1_ratio must be in [0.0, 1.0], got {p1_ratio!r}")
    if not pairs:
        return [], {"mode": prompt_profile, "P0": 0, "P1": 0, "P1_share": 0.0, "group_profile_splits": 0}

    components = _connected_group_components(pairs, keys=("pair_group_id", "bundle_id", "family_id"))
    by_stratum: dict[tuple[str, str, str], list[list[int]]] = defaultdict(list)
    for comp in components:
        tfs = "+".join(sorted({str(pairs[i]["task_family"]) for i in comp}))
        modes = "+".join(sorted({str(pairs[i]["mode"]) for i in comp}))
        doms = "+".join(sorted({str(pairs[i]["domain"]) for i in comp}))
        by_stratum[(tfs, modes, doms)].append(comp)

    p1_indices: set[int] = set()
    for stratum_key in sorted(by_stratum):
        for pos, comp in enumerate(by_stratum[stratum_key]):
            if prompt_profile == "P1":
                use_p1 = True
            elif prompt_profile == "P0":
                use_p1 = False
            elif p1_ratio >= 1.0:
                use_p1 = True
            elif p1_ratio <= 0.0:
                use_p1 = False
            else:
                use_p1 = math.floor((pos + 1) * p1_ratio + 1e-12) > math.floor(pos * p1_ratio + 1e-12)
            if use_p1:
                p1_indices.update(comp)

    kept: list[dict[str, Any]] = []
    for idx, pair in enumerate(pairs):
        prof = "P1" if idx in p1_indices else "P0"
        sys_prompt = _p1_system_prompt_for_mode(pair["mode"]) if prof == "P1" else None
        if max_prompt_length is not None:
            est_prompt_toks = estimate_prompt_tokens_conservative(
                pair["user_text"],
                pair["n_images"],
                system_prompt=sys_prompt,
                tokenizer=tokenizer,
                soft_tokens_per_image=soft_tokens_per_image,
            )
            if est_prompt_toks > max_prompt_length:
                skip_counts[f"prompt_over_max_length_{prof.lower()}"] += 1
                continue
        updated = dict(pair)
        updated["prompt_profile"] = prof
        updated["prompt"] = _build_prompt_messages(pair["n_images"], pair["user_text"], sys_prompt)
        kept.append(updated)

    for key in ("pair_group_id", "bundle_id", "family_id"):
        seen_profs: dict[str, set[str]] = defaultdict(set)
        for p in kept:
            cleaned = _clean_group_id(p.get(key))
            if cleaned is not None:
                seen_profs[cleaned].add(p["prompt_profile"])
        splits = sorted(gid for gid, profs in seen_profs.items() if len(profs) > 1)
        if splits:
            raise AssertionError(f"Atomic {key} split across P0/P1 prompt profiles: {splits[:10]}")

    n_p1 = sum(1 for p in kept if p["prompt_profile"] == "P1")
    return kept, {
        "mode": prompt_profile,
        "requested_p1_ratio": 1.0 if prompt_profile == "P1" else (0.0 if prompt_profile == "P0" else float(p1_ratio)),
        "P0": len(kept) - n_p1,
        "P1": n_p1,
        "P1_share": round(n_p1 / len(kept), 6) if kept else 0.0,
        "group_profile_splits": 0,
    }


def _stratified_subsample(
    rows: list[dict[str, Any]],
    target_count: int,
    *,
    seed: int,
    salt: str,
) -> list[dict[str, Any]]:
    """Deterministically subsample `target_count` rows preserving `(domain, task_family, pair_type, mode)` balance."""
    if target_count >= len(rows):
        return list(rows)
    if target_count <= 0:
        return []
    rng = random.Random(int.from_bytes(hashlib.sha256(f"{seed}|{salt}".encode()).digest()[:16], "big"))
    buckets: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        buckets[(row["domain"], row["task_family"], row["pair_type"], row["mode"])].append(idx)
    for key in sorted(buckets):
        rng.shuffle(buckets[key])

    total = len(rows)
    exact = {k: target_count * (len(v) / total) for k, v in buckets.items()}
    take = {k: math.floor(val) for k, val in exact.items()}
    rem = target_count - sum(take.values())
    order = sorted(buckets, key=lambda k: (exact[k] - take[k], len(buckets[k]), k), reverse=True)
    for k in order[:rem]:
        take[k] += 1

    chosen_indices: set[int] = set()
    for k in sorted(buckets):
        chosen_indices.update(buckets[k][: take[k]])
    return [rows[i] for i in range(len(rows)) if i in chosen_indices]


def _rebalance_view_ratio_and_cap(
    pairs: list[dict[str, Any]],
    *,
    target_two_view_ratio: float | None,
    max_pairs: int | None,
    seed: int,
    skip_counts: Counter[str],
) -> list[dict[str, Any]]:
    """Optionally rebalance 1-view vs 2-view share (e.g. 0.40 -> 60% 1-view + 40% 2-view) and cap total pairs."""
    if target_two_view_ratio is not None and not (0.0 < target_two_view_ratio < 1.0):
        raise ValueError(f"target_two_view_ratio must be strictly in (0.0, 1.0), got {target_two_view_ratio!r}")
    if max_pairs is not None and max_pairs <= 0:
        raise ValueError(f"max_pairs must be positive when provided, got {max_pairs!r}")
    if target_two_view_ratio is not None and max_pairs == 1:
        raise ValueError("max_pairs must be >= 2 when target_two_view_ratio is set (need both 1-view and 2-view)")
    if not pairs:
        return []

    working = list(pairs)
    if target_two_view_ratio is not None:
        one_v = [p for p in working if p["n_images"] == 1]
        two_v = [p for p in working if p["n_images"] >= 2]
        if not one_v or not two_v:
            raise ValueError(
                f"Cannot satisfy target_two_view_ratio={target_two_view_ratio} with "
                f"one_view={len(one_v)}, two_view={len(two_v)} pairs"
            )
        r = target_two_view_ratio
        max_total = min(len(two_v) / r, len(one_v) / (1.0 - r))
        if max_pairs is not None:
            max_total = min(max_total, float(max_pairs))
        total_int = max(2, int(math.floor(max_total + 1e-9)))
        if max_pairs is not None:
            total_int = min(total_int, max_pairs)
        n_two = max(1, min(len(two_v), round(total_int * r)))
        n_one = max(1, min(len(one_v), total_int - n_two))
        if n_one + n_two > total_int and n_two > 1:
            n_two -= 1
        kept_one = _stratified_subsample(one_v, n_one, seed=seed, salt="rebalance_1v")
        kept_two = _stratified_subsample(two_v, n_two, seed=seed, salt="rebalance_2v")
        kept_ids = {p["id"] for p in kept_one} | {p["id"] for p in kept_two}
        dropped = len(working) - len(kept_ids)
        if dropped > 0:
            skip_counts["dropped_by_two_view_rebalance_or_cap"] += dropped
        return [p for p in working if p["id"] in kept_ids]

    if max_pairs is not None and len(working) > max_pairs:
        kept = _stratified_subsample(working, max_pairs, seed=seed, salt="max_pairs_cap")
        skip_counts["dropped_by_max_pairs_cap"] += len(working) - len(kept)
        return kept
    return working


def _split_train_test_grouped(
    pairs: list[dict[str, Any]],
    *,
    val_ratio: float,
    emit_placeholder_test: bool,
    val_overshoot_factor: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None, bool, dict[str, Any]]:
    """Split pairs into `(train, test_or_none, test_is_placeholder, split_meta)` with zero group/image leakage."""
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio!r}")
    if val_overshoot_factor < 1.0:
        raise ValueError(f"val_overshoot_factor must be >= 1.0, got {val_overshoot_factor!r}")
    if not pairs:
        raise ValueError("Cannot build SMPO dataset: zero valid preference pairs were produced")

    if val_ratio == 0.0:
        if emit_placeholder_test:
            return (
                list(pairs),
                [dict(pairs[0])],
                True,
                {"has_test_split": True, "test_is_placeholder": True, "max_allowed_test_rows": 1},
            )
        return (
            list(pairs),
            None,
            False,
            {"has_test_split": False, "test_is_placeholder": False, "max_allowed_test_rows": 0},
        )

    components = _connected_group_components(
        pairs,
        keys=("family_id", "scene_id", "bundle_id", "pair_group_id"),
        include_image_keys=True,
    )
    if len(components) < 2:
        raise ValueError(
            f"val_ratio={val_ratio} requires at least 2 disjoint "
            f"(family_id/scene_id/bundle_id/pair_group_id/image) groups to avoid leakage; found {len(components)}"
        )

    target_test = max(1, round(len(pairs) * val_ratio))
    max_test = min(len(pairs) - 1, max(math.ceil(target_test * val_overshoot_factor), target_test + 1))

    rng = random.Random(int.from_bytes(hashlib.sha256(f"{seed}|grouped_val_split".encode()).digest()[:16], "big"))
    # Group components by primary (domain, task_family) stratum and interleave round-robin for balance.
    by_stratum: dict[tuple[str, str], list[list[int]]] = defaultdict(list)
    for comp in sorted(components, key=lambda c: pairs[c[0]]["id"]):
        dom = pairs[comp[0]]["domain"]
        tf = pairs[comp[0]]["task_family"]
        by_stratum[(dom, tf)].append(comp)
    for sk in sorted(by_stratum):
        rng.shuffle(by_stratum[sk])
    interleaved: list[list[int]] = []
    strata_keys = sorted(by_stratum)
    while any(by_stratum[sk] for sk in strata_keys):
        for sk in strata_keys:
            if by_stratum[sk]:
                interleaved.append(by_stratum[sk].pop(0))

    test_idx: set[int] = set()
    for comp in interleaved:
        if len(test_idx) >= target_test:
            break
        if len(test_idx) + len(comp) <= max_test:
            test_idx.update(comp)

    if not test_idx:
        smallest = min(components, key=len)
        if len(smallest) <= max_test:
            test_idx.update(smallest)
        else:
            raise ValueError(
                f"Cannot satisfy val_ratio={val_ratio} without exceeding overshoot cap "
                f"(target_test={target_test}, max_test={max_test}, smallest_connected_component={len(smallest)}, "
                f"total_pairs={len(pairs)}, n_components={len(components)}). "
                f"Check for oversized shared groups/images or raise val_ratio / --val-overshoot-factor."
            )

    train_pairs = [pairs[i] for i in range(len(pairs)) if i not in test_idx]
    test_pairs = [pairs[i] for i in range(len(pairs)) if i in test_idx]
    if not train_pairs or not test_pairs:
        raise AssertionError("Grouped train/test split produced an empty split")

    for key in ("family_id", "scene_id", "bundle_id", "pair_group_id"):
        tr_vals = {v for p in train_pairs if (v := _clean_group_id(p.get(key))) is not None}
        te_vals = {v for p in test_pairs if (v := _clean_group_id(p.get(key))) is not None}
        overlap = tr_vals & te_vals
        if overlap:
            raise AssertionError(f"Train/test leakage detected on {key}: {sorted(overlap)[:5]}")

    tr_imgs = {ik for p in train_pairs for ik in p.get("image_keys") or ()}
    te_imgs = {ik for p in test_pairs for ik in p.get("image_keys") or ()}
    img_overlap = tr_imgs & te_imgs
    if img_overlap:
        raise AssertionError(f"Train/test image leakage detected: {sorted(img_overlap)[:5]}")

    return (
        train_pairs,
        test_pairs,
        False,
        {
            "has_test_split": True,
            "test_is_placeholder": False,
            "n_connected_components": len(components),
            "target_test_rows": target_test,
            "max_allowed_test_rows": max_test,
            "actual_test_ratio": round(len(test_pairs) / len(pairs), 6),
        },
    )


def _probe_png_passthrough_safe(sp: Path) -> bool:
    """Decode-verify `sp` once; return True iff it is a valid static opaque upright RGB PNG.

    Raises `ValueError` fail-closed if the file is truncated, CRC-corrupt, or unreadable so corrupt
    images NEVER stream silently into Arrow shards.
    """
    if not sp.is_file():
        raise ValueError(f"Missing image file during Arrow export: {sp}")
    try:
        with Image.open(sp) as probe:
            fmt = probe.format
            mode = probe.mode
            is_animated = bool(getattr(probe, "is_animated", False))
            has_trns = "transparency" in probe.info
            # Full IDAT decode catches truncated/CRC-corrupt payloads AND post-IDAT eXIf chunks (0 re-encode cost!).
            probe.load()
            orient = int(probe.getexif().get(274, 1))
    except Exception as exc:
        raise ValueError(f"Corrupt or unreadable image file {sp}: {exc}") from exc
    return fmt == "PNG" and mode == "RGB" and orient == 1 and not is_animated and not has_trns


def _encode_image_ref_for_hf(
    ref: Any,
    png_passthrough_cache: dict[str, bool],
    stats: dict[str, int] | None,
) -> dict[str, Any]:
    """Lazily encode a verified file path or PIL image for HF `Image()`, passing valid RGB PNG bytes straight through."""
    if isinstance(ref, (Path, str)):
        sp = Path(ref)
        key = str(sp)
        can_passthrough = png_passthrough_cache.get(key)
        if can_passthrough is None:
            can_passthrough = _probe_png_passthrough_safe(sp) if sp.suffix.lower() == ".png" else False
            if sp.suffix.lower() != ".png":
                # Still decode-verify non-PNG inputs right before re-encoding.
                _probe_png_passthrough_safe(sp)
            png_passthrough_cache[key] = can_passthrough
        if can_passthrough:
            if stats is not None:
                stats["png_passthrough"] += 1
            return {"bytes": sp.read_bytes(), "path": sp.name}
        upright = load_upright_rgb(sp)
        if stats is not None:
            stats["reencoded_png"] += 1
        return _encode_image_for_hf(upright, str(sp), {str(sp): False})

    if isinstance(ref, Image.Image):
        upright = ImageOps.exif_transpose(ref).convert("RGB")
        buf = io.BytesIO()
        upright.save(buf, format="PNG")
        if stats is not None:
            stats["reencoded_png"] += 1
        return {"bytes": buf.getvalue(), "path": None}

    raise TypeError(f"Unsupported image reference type: {type(ref).__name__}")


def verify_vlm_row_schema(row: Mapping[str, Any], *, require_margin: bool = False) -> None:
    """Validate Halo 1.3.0 VLM-SMPO row invariants before yielding or after loading from disk."""
    expected_cols = {"images", "prompt", "chosen", "rejected"}
    if require_margin:
        expected_cols.add("margin")
    missing = expected_cols - set(row.keys())
    if missing:
        raise ValueError(f"SMPO row missing required columns: {sorted(missing)}")

    images = row["images"]
    if not isinstance(images, list) or not images:
        raise ValueError("SMPO row must include at least one image in `images`")

    prompt = row["prompt"]
    if not isinstance(prompt, list) or not prompt:
        raise ValueError("SMPO row `prompt` must be a non-empty message list")
    n_placeholders = 0
    for msg in prompt:
        content = msg.get("content")
        if isinstance(content, str) and _LITERAL_IMAGE_TOKEN_RE.search(content):
            raise ValueError("SMPO row `prompt` contains stray literal image token in text")
        for part in content or []:
            if not isinstance(part, Mapping):
                continue
            if part.get("type") == "image":
                n_placeholders += 1
            elif (
                part.get("type") == "text"
                and part.get("text") is not None
                and _LITERAL_IMAGE_TOKEN_RE.search(str(part["text"]))
            ):
                raise ValueError("SMPO row `prompt` text part contains stray literal image token")
    if n_placeholders != len(images):
        raise ValueError(f"Image placeholder count mismatch: {n_placeholders} placeholders vs {len(images)} images")

    side_texts: dict[str, str] = {}
    for side in ("chosen", "rejected"):
        msgs = row[side]
        if not isinstance(msgs, list) or not msgs or msgs[-1].get("role") != "assistant":
            raise ValueError(f"SMPO row `{side}` must be a non-empty assistant continuation list")
        texts: list[str] = []
        for msg in msgs:
            content = msg.get("content")
            if isinstance(content, str):
                texts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if part.get("type") == "image":
                        raise ValueError(f"SMPO row `{side}` must be text-only (found image part)")
                    if part.get("type") == "text" and part.get("text") is not None:
                        texts.append(str(part["text"]))
        joined = "\n".join(texts).strip()
        if not joined:
            raise ValueError(f"SMPO row `{side}` contains empty/blank assistant reply")
        if _LITERAL_IMAGE_TOKEN_RE.search(joined):
            raise ValueError(f"SMPO row `{side}` contains stray literal image token in text")
        side_texts[side] = joined

    if side_texts["chosen"] == side_texts["rejected"]:
        raise ValueError(f"SMPO row has identical chosen and rejected replies: {side_texts['chosen']!r}")

    if require_margin or "margin" in row:
        margin_val = float(row["margin"])
        if not math.isfinite(margin_val) or margin_val <= 0.0:
            raise ValueError(f"SMPO row `margin` must be finite and > 0, got {row['margin']!r}")


def _render_prompt_completions_exact(
    render_fn: Callable[[list[dict[str, Any]]], str],
    prompt: list[dict[str, Any]],
    completions: list[tuple[str, list[dict[str, Any]]]],
) -> tuple[str, tuple[str, ...]]:
    """Exact mirror of `halo.data.pipeline.prompt_completion.render_prompt_completions` when `halo` fails to import."""
    prompt_text = render_fn(prompt)
    suffixes: list[str] = []
    for field, completion_msgs in completions:
        full_text = render_fn(prompt + completion_msgs)
        if not full_text.startswith(prompt_text):
            raise ValueError(
                f"Chat template broke prompt prefix invariance on '{field}': "
                f"render(prompt + {field}) does not start with render(prompt)."
            )
        suffixes.append(full_text[len(prompt_text) :])
    return prompt_text, tuple(suffixes)


def verify_row_prefix_invariance(
    row: Mapping[str, Any],
    render_fn: Callable[[list[dict[str, Any]]], str],
) -> tuple[str, tuple[str, str]]:
    """Verify Halo 1.3.0 `(B2)` `render_prompt_completions` exact prefix invariance on one VLM-SMPO row."""
    try:
        from halo.data.pipeline.prompt_completion import render_prompt_completions  # noqa: PLC0415

        rpc_fn: Callable[..., tuple[str, tuple[str, ...]]] = render_prompt_completions
    except (ImportError, AttributeError):
        rpc_fn = _render_prompt_completions_exact

    def _strip_null_parts(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, list):
                parts = [
                    {"type": "image"} if p.get("type") == "image" else {k: v for k, v in p.items() if v is not None}
                    for p in content
                ]
                cleaned.append({"role": msg["role"], "content": parts})
            else:
                cleaned.append({"role": msg["role"], "content": content})
        return cleaned

    prompt_hist = _strip_null_parts(row["prompt"])
    chosen_hist = _strip_null_parts(row["chosen"])
    rejected_hist = _strip_null_parts(row["rejected"])
    prompt_text, (chosen_text, rejected_text) = rpc_fn(
        render_fn,
        prompt_hist,
        [("chosen", chosen_hist), ("rejected", rejected_hist)],
    )
    if not chosen_text.strip() or not rejected_text.strip():
        raise ValueError("Rendered completion suffix is empty after stripping prompt prefix")
    if chosen_text == rejected_text:
        raise ValueError("Rendered chosen and rejected completion suffixes are identical")
    return prompt_text, (chosen_text, rejected_text)


def _compute_split_fingerprint(pairs: ABCSequence[Mapping[str, Any]], split_name: str, include_margin: bool) -> str:
    """Content-bound deterministic fingerprint including image `(name, size, mtime_ns, sha24)` tokens."""
    hasher = hashlib.sha256()
    hasher.update(f"{SCHEMA_VERSION}:{split_name}:{len(pairs)}:margin={int(include_margin)}:".encode())
    for p in pairs:
        img_sig = ",".join(p.get("image_fp_tokens") or ())
        hasher.update(
            f"{p['id']}|{p['prompt_profile']}|{p['n_images']}|{img_sig}|{p['delta_len_chars']}|"
            f"{p['chosen_text']}|{p['rejected_text']}|{p['margin_hint']:.6f}\n".encode()
        )
    return hasher.hexdigest()[:16]


def _to_smpo_hf_dataset(
    pairs: list[dict[str, Any]],
    *,
    cache_dir: Path,
    split_name: str,
    writer_batch_size: int,
    include_margin: bool,
    png_cache: dict[str, bool],
    image_stats: dict[str, int] | None,
) -> tuple[Dataset, str]:
    """Stream preference pairs into a disk-backed Arrow `Dataset` with verified PNG passthrough."""
    fingerprint = _compute_split_fingerprint(pairs, split_name, include_margin)
    for p in pairs:
        n_imgs = len(p["image_refs"])
        n_placeholders = sum(1 for m in p["prompt"] for part in m["content"] if part.get("type") == "image")
        if n_imgs <= 0 or n_imgs != n_placeholders:
            raise AssertionError(f"Image placeholder count mismatch on {p['id']}: {n_imgs} != {n_placeholders}")
        if not p["chosen_text"].strip() or not p["rejected_text"].strip():
            raise AssertionError(f"Empty completion on {p['id']}")
        if p["chosen_text"] == p["rejected_text"]:
            raise AssertionError(f"Identical chosen and rejected completion on {p['id']}")

    def _iter_rows() -> Iterator[dict[str, Any]]:
        for idx, p in enumerate(pairs):
            enc_imgs = [_encode_image_ref_for_hf(ref, png_cache, image_stats) for ref in p["image_refs"]]
            row: dict[str, Any] = {
                "images": enc_imgs,
                "prompt": p["prompt"],
                "chosen": p["chosen"],
                "rejected": p["rejected"],
            }
            if include_margin:
                row["margin"] = float(p["margin_hint"])
            if idx == 0:
                verify_vlm_row_schema(row, require_margin=include_margin)
            yield row

    cache_dir.mkdir(parents=True, exist_ok=True)
    features = SMPO_DATASET_FEATURES_WITH_MARGIN if include_margin else SMPO_DATASET_FEATURES
    try:
        ds = Dataset.from_generator(
            _iter_rows,
            features=features,
            keep_in_memory=False,
            fingerprint=fingerprint,
            writer_batch_size=max(1, int(writer_batch_size)),
            cache_dir=str(cache_dir),
        )
    except DatasetGenerationError as exc:
        root = exc.__cause__ or exc.__context__
        if isinstance(root, ValueError):
            raise root from exc
        raise
    return ds, fingerprint


def _swap_directory_with_backup(stage_dir: Path, target_dir: Path) -> None:
    """Replace `target_dir` with `stage_dir` using backup-rename-delete so failures restore prior dataset."""
    backup_dir = target_dir.parent / f".{target_dir.name}.bak"
    if backup_dir.exists():
        shutil.rmtree(backup_dir)
    moved_old = False
    if target_dir.exists():
        target_dir.rename(backup_dir)
        moved_old = True
    try:
        stage_dir.rename(target_dir)
    except Exception:
        if moved_old and backup_dir.exists() and not target_dir.exists():
            backup_dir.rename(target_dir)
        raise
    if moved_old:
        _cleanup_dir_best_effort(backup_dir, label="previous hf_dataset backup")


def _delta_stats(values: list[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "mean": 0.0,
            "abs_mean": 0.0,
            "median": 0.0,
            "min": 0,
            "max": 0,
            "p95_abs": 0,
            "exact_zero_count": 0,
            "exact_zero_share": 0.0,
        }
    abs_sorted = sorted(abs(v) for v in values)
    p95_idx = min(len(abs_sorted) - 1, math.ceil(0.95 * len(abs_sorted)) - 1)
    zeros = sum(1 for v in values if v == 0)
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 4),
        "abs_mean": round(sum(abs_sorted) / len(values), 4),
        "median": round(float(statistics.median(values)), 4),
        "min": min(values),
        "max": max(values),
        "p95_abs": abs_sorted[p95_idx],
        "exact_zero_count": zeros,
        "exact_zero_share": round(zeros / len(values), 6),
    }


def _abstention_balance_summary(pairs: ABCSequence[Mapping[str, Any]]) -> dict[str, Any]:
    abstain_chosen = sum(1 for p in pairs if p["pair_type"] in _ABSTAIN_CHOSEN_TYPES)
    abstain_rejected = sum(1 for p in pairs if p["pair_type"] in _ABSTAIN_REJECTED_TYPES)
    both_abstain = sum(1 for p in pairs if p["pair_type"] in _BOTH_ABSTAIN_TYPES)
    both_concrete = len(pairs) - abstain_chosen - abstain_rejected - both_abstain
    ratio: float | None = round(abstain_chosen / abstain_rejected, 4) if abstain_rejected > 0 else None
    return {
        "abstain_chosen_count": abstain_chosen,
        "abstain_rejected_count": abstain_rejected,
        "both_abstain_next_view_count": both_abstain,
        "both_concrete_count": both_concrete,
        "net_abstain_delta": abstain_chosen - abstain_rejected,
        "chosen_to_rejected_ratio": ratio,
    }


def _privilege_free_audit(pairs: ABCSequence[Mapping[str, Any]], skip_counts: Counter[str]) -> dict[str, Any]:
    hidden_pairs = [p for p in pairs if p.get("evidence_tag") == "hidden"]
    all_hidden_abstain = all(bool(p.get("chosen_is_abstention")) for p in hidden_pairs)
    rej_balance = Counter(str(p["hidden_rej_answer"]) for p in hidden_pairs if p.get("hidden_rej_answer") is not None)
    if not all_hidden_abstain:
        raise AssertionError("Privilege-free audit failed: found a hidden pair whose chosen side is not an abstention")
    return {
        "verified": all_hidden_abstain,
        "hidden_pairs_emitted": len(hidden_pairs),
        "all_hidden_chosen_are_abstentions": all_hidden_abstain,
        "hidden_inspect_rejected_answer_counts": dict(sorted(rej_balance.items())),
        "ignored_unanswerable_rejected_answers": int(skip_counts.get("ignored_unanswerable_rejected_answer", 0)),
        "skipped_hidden_non_abstention_inspect": int(skip_counts.get("inspect_hidden_non_abstention_skipped", 0)),
        "skipped_hidden_mcq_without_abstention": int(skip_counts.get("mcq_hidden_without_abstention_skipped", 0)),
        "skipped_unanswerable_nl_forced_choice": int(skip_counts.get("nl_unanswerable_forced_choice_skipped", 0)),
    }


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _provenance_row(
    pair: Mapping[str, Any],
    *,
    split: str,
    row_index: int,
    is_placeholder: bool = False,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": str(pair["id"]),
        "family_id": str(pair["family_id"]),
        "bundle_id": pair["bundle_id"],
        "pair_group_id": pair["pair_group_id"],
        "task_family": str(pair["task_family"]),
        "mode": str(pair["mode"]),
        "domain": str(pair["domain"]),
        "pair_type": str(pair["pair_type"]),
        "delta_len_chars": int(pair["delta_len_chars"]),
        "delta_len_tokens": int(pair["delta_len_tokens"]),
        "margin_hint": round(float(pair["margin_hint"]), 6),
        "split": split,
        "row_index": int(row_index),
        "is_placeholder": bool(is_placeholder),
        "source_record_id": str(pair["source_record_id"]),
        "scene_id": str(pair["scene_id"]),
        "sub_bucket": str(pair["sub_bucket"]),
        "prompt_profile": str(pair["prompt_profile"]),
        "n_images": int(pair["n_images"]),
        "chosen_len_chars": int(pair["chosen_len_chars"]),
        "rejected_len_chars": int(pair["rejected_len_chars"]),
        "chosen_len_tokens": int(pair["chosen_len_tokens"]),
        "rejected_len_tokens": int(pair["rejected_len_tokens"]),
        "chosen_text": str(pair["chosen_text"]),
        "rejected_text": str(pair["rejected_text"]),
        "images": list(pair["image_labels"]),
    }
    for k, v in (pair.get("provenance_extra") or {}).items():
        if k not in entry:
            entry[k] = v
    return entry


def _repeat_pair_type_rows(
    pairs: list[dict[str, Any]],
    *,
    pair_type: str,
    repeat: int,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Deterministically repeat matching `pair_type` rows while preserving all grouping IDs."""
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError(f"repeat for {pair_type!r} must be an integer >= 1, got {repeat!r}")
    base_count = sum(1 for p in pairs if p.get("pair_type") == pair_type)
    if repeat == 1:
        return pairs, base_count, base_count, 0
    expanded: list[dict[str, Any]] = []
    for p in pairs:
        expanded.append(p)
        if p.get("pair_type") == pair_type:
            base_id = str(p["id"])
            for rep_idx in range(2, repeat + 1):
                dup = dict(p)
                dup["id"] = f"{base_id}#rep{rep_idx}"
                expanded.append(dup)
    post_count = base_count * repeat
    added = post_count - base_count
    return expanded, base_count, post_count, added


def build_smpo_dataset(
    *,
    inputs: ABCSequence[Path] = (),
    real_inputs: ABCSequence[Path] = (),
    output_dir: Path,
    prompt_profile: str = DEFAULT_PROMPT_PROFILE,
    p1_ratio: float = DEFAULT_P1_RATIO,
    seed: int = DEFAULT_SEED,
    val_ratio: float = DEFAULT_VAL_RATIO,
    val_overshoot_factor: float = DEFAULT_VAL_OVERSHOOT_FACTOR,
    emit_placeholder_test: bool = False,
    max_pairs: int | None = None,
    max_pairs_per_record: int | None = DEFAULT_MAX_PAIRS_PER_RECORD,
    target_two_view_ratio: float | None = None,
    include_t1_wrong_next: bool = True,
    include_absent_false_abstention: bool = True,
    absent_false_abstention_repeat: int = 1,
    include_t3_false_abstention: bool = False,
    include_nl_modes: bool = True,
    include_open_abstain: bool = False,
    max_nl_delta_tokens: int = DEFAULT_MAX_NL_DELTA_TOKENS,
    max_prompt_length: int | None = DEFAULT_MAX_PROMPT_LENGTH,
    max_completion_length: int | None = DEFAULT_MAX_COMPLETION_LENGTH,
    soft_tokens_per_image: int = DEFAULT_SOFT_TOKENS_PER_IMAGE,
    tokenizer_json: Path | None = None,
    margins: Mapping[str, float] | None = None,
    include_margin: bool = False,
    tar_max_members: int = DEFAULT_TAR_MAX_MEMBERS,
    tar_max_bytes: int = DEFAULT_TAR_MAX_BYTES,
    writer_batch_size: int = DEFAULT_WRITER_BATCH_SIZE,
    max_shard_size: str = DEFAULT_MAX_SHARD_SIZE,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build Halo 1.3.0 VLM-SMPO HF `DatasetDict` + provenance JSONL + summary JSON receipt."""
    if not inputs and not real_inputs:
        raise ValueError("Provide at least one path via `inputs` or `real_inputs`")
    if prompt_profile not in PROMPT_PROFILES:
        raise ValueError(f"Unsupported prompt_profile={prompt_profile!r}; expected one of {PROMPT_PROFILES}")
    if (
        isinstance(absent_false_abstention_repeat, bool)
        or not isinstance(absent_false_abstention_repeat, int)
        or absent_false_abstention_repeat < 1
    ):
        raise ValueError(
            f"absent_false_abstention_repeat must be an integer >= 1, got {absent_false_abstention_repeat!r}"
        )
    if absent_false_abstention_repeat > 1 and not include_absent_false_abstention:
        raise ValueError("absent_false_abstention_repeat > 1 conflicts with include_absent_false_abstention=False")
    margin_map = _normalize_margins(margins)
    tokenizer = Tokenizer.from_file(str(tokenizer_json)) if tokenizer_json is not None else None
    skip_counts: Counter[str] = Counter()
    image_stats: dict[str, int] = {"png_passthrough": 0, "reencoded_png": 0}
    image_hash_cache: dict[str, tuple[str, int, int]] = {}
    out_dir = Path(output_dir)
    stage_parent = None if dry_run else out_dir.parent

    with _open_input_records(
        inputs,
        real_inputs,
        stage_parent=stage_parent,
        tar_max_members=tar_max_members,
        tar_max_bytes=tar_max_bytes,
        skip_counts=skip_counts,
    ) as raw_records:
        all_pairs: list[dict[str, Any]] = []
        seen_record_ids: set[str] = set()
        base_profile = "P1" if prompt_profile == "P1" else "P0"

        for idx, (jsonl_path, item, dom_hint, allowed_root) in enumerate(raw_records):
            rec_id = _clean_group_id(item.get("id")) or f"rec_{idx:06d}"
            if rec_id in seen_record_ids:
                skip_counts["duplicate_source_record_id"] += 1
                continue
            seen_record_ids.add(rec_id)

            all_pairs.extend(
                build_pairs_for_record(
                    item,
                    base_dir=jsonl_path.parent,
                    allowed_image_root=allowed_root,
                    seed=seed,
                    prompt_profile=base_profile,
                    domain_hint=dom_hint,
                    margins=margin_map,
                    tokenizer=tokenizer,
                    max_pairs_per_record=max_pairs_per_record,
                    include_t1_wrong_next=include_t1_wrong_next,
                    include_absent_false_abstention=include_absent_false_abstention,
                    include_t3_false_abstention=include_t3_false_abstention,
                    include_nl_modes=include_nl_modes,
                    include_open_abstain=include_open_abstain,
                    max_nl_delta_tokens=max_nl_delta_tokens,
                    max_prompt_length=max_prompt_length if prompt_profile != "mixed" else None,
                    max_completion_length=max_completion_length,
                    soft_tokens_per_image=soft_tokens_per_image,
                    fallback_idx=idx,
                    skip_counts=skip_counts,
                    image_hash_cache=image_hash_cache,
                )
            )

        raw_pair_count = len(all_pairs)
        all_pairs.sort(key=lambda p: p["id"])

        # Assign group-atomic P0/P1 profiles & enforce conservative prompt budget BEFORE view rebalancing.
        profiled, profile_summary = _assign_prompt_profiles(
            all_pairs,
            prompt_profile=prompt_profile,
            p1_ratio=p1_ratio,
            tokenizer=tokenizer,
            max_prompt_length=max_prompt_length,
            soft_tokens_per_image=soft_tokens_per_image,
            skip_counts=skip_counts,
        )

        rebalanced = _rebalance_view_ratio_and_cap(
            profiled,
            target_two_view_ratio=target_two_view_ratio,
            max_pairs=max_pairs,
            seed=seed,
            skip_counts=skip_counts,
        )
        n_p1_final = sum(1 for p in rebalanced if p["prompt_profile"] == "P1")
        profile_summary = {
            **profile_summary,
            "P0": len(rebalanced) - n_p1_final,
            "P1": n_p1_final,
            "P1_share": round(n_p1_final / len(rebalanced), 6) if rebalanced else 0.0,
        }

        train_pairs, test_pairs, test_is_placeholder, split_meta = _split_train_test_grouped(
            rebalanced,
            val_ratio=val_ratio,
            emit_placeholder_test=emit_placeholder_test,
            val_overshoot_factor=val_overshoot_factor,
            seed=seed,
        )
        if test_is_placeholder:
            logger.warning(
                "Emitting 1-row placeholder 'test' split duplicating train[0]; "
                "set eval_strategy='no' in Halo SMPO config to avoid train->eval leakage."
            )

        train_pairs, afa_base_cnt, afa_post_cnt, added_repeat_rows = _repeat_pair_type_rows(
            train_pairs,
            pair_type="absent_false_abstention",
            repeat=absent_false_abstention_repeat,
        )

        order_rng = random.Random(
            int.from_bytes(hashlib.sha256(f"{seed}|shuffle_train".encode()).digest()[:16], "big")
        )
        order_rng.shuffle(train_pairs)

        real_pairs = train_pairs if (test_pairs is None or test_is_placeholder) else (train_pairs + test_pairs)
        if added_repeat_rows > 0:
            n_p1_post = sum(1 for p in real_pairs if p["prompt_profile"] == "P1")
            profile_summary = {
                **profile_summary,
                "P0": len(real_pairs) - n_p1_post,
                "P1": n_p1_post,
                "P1_share": round(n_p1_post / len(real_pairs), 6) if real_pairs else 0.0,
            }
        priv_audit = _privilege_free_audit(real_pairs, skip_counts)
        one_v_cnt = sum(1 for p in real_pairs if p["n_images"] == 1)
        two_v_cnt = sum(1 for p in real_pairs if p["n_images"] >= 2)
        unique_src_recs = len({p["source_record_id"] for p in real_pairs})

        by_mode_chars: dict[str, list[int]] = defaultdict(list)
        by_mode_toks: dict[str, list[int]] = defaultdict(list)
        by_ptype_toks: dict[str, list[int]] = defaultdict(list)
        for p in real_pairs:
            by_mode_chars[p["mode"]].append(p["delta_len_chars"])
            by_mode_toks[p["mode"]].append(p["delta_len_tokens"])
            by_ptype_toks[p["pair_type"]].append(p["delta_len_tokens"])

        train_fp = _compute_split_fingerprint(train_pairs, "train", include_margin)
        test_fp = _compute_split_fingerprint(test_pairs, "test", include_margin) if test_pairs is not None else None

        hf_dir = out_dir / "hf_dataset"
        prov_path = out_dir / "smpo_pairs_provenance.jsonl"
        summary_path = out_dir / "smpo_summary.json"
        roundtrip_verified = False

        if not dry_run:
            out_dir.mkdir(parents=True, exist_ok=True)
            tmp_hf_cache = out_dir / ".tmp_hf_generator_cache"
            tmp_hf_stage = out_dir / ".tmp_hf_dataset_stage"
            # Always clear stale cache/stage directories BEFORE generating to prevent stale image reuse!
            _cleanup_dir_best_effort(tmp_hf_cache, label="stale Arrow generator cache")
            _cleanup_dir_best_effort(tmp_hf_stage, label="stale Arrow stage dir")

            png_cache: dict[str, bool] = {}
            train_ds: Dataset | None = None
            test_ds: Dataset | None = None
            ds_dict: DatasetDict | None = None
            try:
                train_ds, train_fp = _to_smpo_hf_dataset(
                    train_pairs,
                    cache_dir=tmp_hf_cache,
                    split_name="train",
                    writer_batch_size=writer_batch_size,
                    include_margin=include_margin,
                    png_cache=png_cache,
                    image_stats=image_stats,
                )
                splits_map: dict[str, Dataset] = {"train": train_ds}
                if test_pairs is not None:
                    # Do NOT double-count placeholder test row inside image_encoding_stats!
                    test_ds, test_fp = _to_smpo_hf_dataset(
                        test_pairs,
                        cache_dir=tmp_hf_cache,
                        split_name="test",
                        writer_batch_size=writer_batch_size,
                        include_margin=include_margin,
                        png_cache=png_cache,
                        image_stats=None if test_is_placeholder else image_stats,
                    )
                    splits_map["test"] = test_ds
                ds_dict = DatasetDict(splits_map)
                ds_dict.save_to_disk(str(tmp_hf_stage), max_shard_size=max_shard_size)
            except Exception:
                train_ds = None
                test_ds = None
                ds_dict = None
                gc.collect()
                _cleanup_dir_best_effort(tmp_hf_stage, label="failed Arrow stage dir")
                raise
            finally:
                train_ds = None
                test_ds = None
                ds_dict = None
                gc.collect()
                _cleanup_dir_best_effort(tmp_hf_cache, label="Arrow generator cache")

            _swap_directory_with_backup(tmp_hf_stage, hf_dir)

            # Inline post-save round-trip smoke verification of row 0 in every emitted split.
            reloaded: DatasetDict | None = None
            try:
                reloaded = load_from_disk(str(hf_dir))
                assert isinstance(reloaded, DatasetDict)
                for sname, sds in reloaded.items():
                    if len(sds) == 0:
                        raise AssertionError(f"Saved split {sname!r} is empty")
                    verify_vlm_row_schema(sds[0], require_margin=include_margin)
                roundtrip_verified = True
            finally:
                reloaded = None
                gc.collect()

            prov_lines: list[str] = [
                json.dumps(_provenance_row(p, split="train", row_index=i, is_placeholder=False), ensure_ascii=False)
                for i, p in enumerate(train_pairs)
            ]
            if test_pairs is not None:
                test_split_tag = "test_placeholder" if test_is_placeholder else "test"
                prov_lines.extend(
                    json.dumps(
                        _provenance_row(p, split=test_split_tag, row_index=i, is_placeholder=test_is_placeholder),
                        ensure_ascii=False,
                    )
                    for i, p in enumerate(test_pairs)
                )
            _atomic_write_text(prov_path, "\n".join(prov_lines) + "\n")

        split_counts: dict[str, int] = {"train": len(train_pairs)}
        if test_pairs is not None:
            split_counts["test"] = len(test_pairs)
        fingerprints: dict[str, str] = {"train": train_fp}
        if test_fp is not None:
            fingerprints["test"] = test_fp

        summary: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "dry_run": bool(dry_run),
            "roundtrip_row0_verified": bool(roundtrip_verified),
            "smpo_contract_note": (
                "Halo 1.3.0 VLM_SMPO_FEATURES omits 'margin'; use scalar SMPOConfig(use_margin_schedule=True) "
                "and mandatory chosen_sft_ratio=1.0. Pass --include-margin only for DPO/Bradley-Terry."
            ),
            "seed": int(seed),
            "inputs": [str(p) for p in inputs],
            "real_inputs": [str(p) for p in real_inputs],
            "output_dir": str(out_dir),
            "hf_dataset_dir": str(hf_dir),
            "provenance_jsonl": str(prov_path),
            "summary_json": str(summary_path),
            "dataset_columns": list(
                SMPO_DATASET_FEATURES_WITH_MARGIN.keys() if include_margin else SMPO_DATASET_FEATURES.keys()
            ),
            "include_margin": bool(include_margin),
            "margin_hints": {k: margin_map[k] for k in sorted(margin_map)},
            "token_counter": str(tokenizer_json) if tokenizer_json is not None else "enum_regex_fallback",
            "prompt_token_estimator": (
                str(tokenizer_json)
                if tokenizer_json is not None
                else f"digit_split_x{PROMPT_FALLBACK_TOKEN_MULTIPLIER}+wrapper{IMAGE_WRAPPER_TOKENS_PER_IMAGE}"
            ),
            "source_records_read": len(raw_records),
            "unique_source_records_processed": len(seen_record_ids),
            "records_contributing_pairs": unique_src_recs,
            "mean_pairs_per_contributing_record": round(len(real_pairs) / unique_src_recs, 4)
            if unique_src_recs
            else 0.0,
            "candidate_pairs_before_rebalance": raw_pair_count,
            "unique_real_pairs": len(real_pairs) - added_repeat_rows,
            "total_real_pairs": len(real_pairs),
            "pair_type_repeat": {
                "absent_false_abstention_repeat": int(absent_false_abstention_repeat),
                "absent_false_abstention_base_train_count": afa_base_cnt,
                "absent_false_abstention_post_repeat_train_count": afa_post_cnt,
                "added_repeat_rows": added_repeat_rows,
                "total_train_rows": len(train_pairs),
            },
            "split_counts": split_counts,
            "split_meta": split_meta,
            "test_is_placeholder": bool(test_is_placeholder),
            "placeholder_test_warning": (
                "Placeholder test duplicates train[0]; eval_strategy='no' is mandatory."
                if test_is_placeholder
                else None
            ),
            "val_ratio": float(val_ratio),
            "val_overshoot_factor": float(val_overshoot_factor),
            "fingerprints": fingerprints,
            "privilege_free_audit": priv_audit,
            "abstention_balance": _abstention_balance_summary(real_pairs),
            "view_counts": {
                "one_view": one_v_cnt,
                "two_view": two_v_cnt,
                "one_view_share": round(one_v_cnt / len(real_pairs), 6) if real_pairs else 0.0,
                "two_view_share": round(two_v_cnt / len(real_pairs), 6) if real_pairs else 0.0,
                "requested_target_two_view_ratio": target_two_view_ratio,
            },
            "counts_by_task_family": dict(sorted(Counter(p["task_family"] for p in real_pairs).items())),
            "counts_by_mode": dict(sorted(Counter(p["mode"] for p in real_pairs).items())),
            "counts_by_domain": dict(sorted(Counter(p["domain"] for p in real_pairs).items())),
            "counts_by_pair_type": dict(sorted(Counter(p["pair_type"] for p in real_pairs).items())),
            "prompt_profile_summary": profile_summary,
            "delta_len_chars": _delta_stats([p["delta_len_chars"] for p in real_pairs]),
            "delta_len_tokens": _delta_stats([p["delta_len_tokens"] for p in real_pairs]),
            "delta_len_chars_by_mode": {m: _delta_stats(by_mode_chars[m]) for m in sorted(by_mode_chars)},
            "delta_len_tokens_by_mode": {m: _delta_stats(by_mode_toks[m]) for m in sorted(by_mode_toks)},
            "delta_len_tokens_by_pair_type": {pt: _delta_stats(by_ptype_toks[pt]) for pt in sorted(by_ptype_toks)},
            "dropped_or_skipped_counts": dict(sorted(skip_counts.items())),
            "image_encoding_stats": dict(image_stats),
            "sequence_limits": {
                "max_prompt_length": max_prompt_length,
                "max_completion_length": max_completion_length,
                "soft_tokens_per_image": int(soft_tokens_per_image),
                "image_wrapper_tokens_per_image": IMAGE_WRAPPER_TOKENS_PER_IMAGE,
            },
            "storage_options": {
                "writer_batch_size": max(1, int(writer_batch_size)),
                "max_shard_size": str(max_shard_size),
                "tar_max_members": int(tar_max_members),
                "tar_max_bytes": int(tar_max_bytes),
            },
        }

        if not dry_run:
            _atomic_write_text(summary_path, json.dumps(summary, indent=2, sort_keys=False) + "\n")

        return summary


def _parse_margins_arg(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    maybe_path = Path(raw)
    data = json.loads(maybe_path.read_text(encoding="utf-8")) if maybe_path.is_file() else json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("--margins-json must decode to a JSON object mapping pair_type -> float")
    return {str(k): float(v) for k, v in data.items()}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build deterministic, privilege-free Halo 1.3.0 VLM-SMPO preference pairs.",
    )
    parser.add_argument("--inputs", nargs="+", type=Path, default=[], help="Synthetic JSONL/dir/.tar.gz inputs.")
    parser.add_argument("--real-inputs", nargs="+", type=Path, default=[], help="Real BOP JSONL/dir/.tar.gz inputs.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for hf_dataset and sidecars.")
    parser.add_argument("--prompt-profile", choices=PROMPT_PROFILES, default=DEFAULT_PROMPT_PROFILE)
    parser.add_argument(
        "--p1-ratio", type=float, default=DEFAULT_P1_RATIO, help="P1 share when --prompt-profile mixed."
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help="Grouped test-split fraction in [0, 1). Default 0.0 emits train-only DatasetDict (no duplicate test leak).",
    )
    parser.add_argument(
        "--val-overshoot-factor",
        type=float,
        default=DEFAULT_VAL_OVERSHOOT_FACTOR,
        help="Max allowed grouped test-size multiplier above target_test (default: 1.5).",
    )
    parser.add_argument(
        "--emit-placeholder-test",
        action="store_true",
        help="Opt-in: when --val-ratio 0, emit a 1-row train[0] placeholder 'test' split (requires eval_strategy='no').",
    )
    parser.add_argument("--max-pairs", type=int, default=None, help="Optional global cap on emitted real pairs.")
    parser.add_argument(
        "--max-pairs-per-record",
        type=int,
        default=DEFAULT_MAX_PAIRS_PER_RECORD,
        help="Max pairs per record (deterministically shuffled before cap; <=0 unlimited; default: 3).",
    )
    parser.add_argument(
        "--target-two-view-ratio",
        type=float,
        default=None,
        help="Optional target 2-view share in (0, 1), e.g. 0.40 for 60%% 1-view + 40%% 2-view.",
    )
    parser.add_argument("--no-t1-wrong-next", action="store_true", help="Disable t1_wrong_next_view pairs.")
    parser.add_argument(
        "--no-absent-false-abstention",
        action="store_true",
        help="Disable absent_false_abstention pairs on verified-absent rows.",
    )
    parser.add_argument(
        "--absent-false-abstention-repeat",
        type=int,
        default=1,
        help=(
            "Deterministic train-split repeat factor (>= 1) for absent_false_abstention pairs "
            "(preserves family_id/scene_id/bundle_id/pair_group_id; appends #rep2/#rep3/... to provenance id)."
        ),
    )
    parser.add_argument(
        "--include-t3-false-abstention",
        action="store_true",
        help="Opt-in: emit visible_false_abstention pairs on T3 rows (default off to prevent anti-abstention skew).",
    )
    parser.add_argument("--no-nl-modes", action="store_true", help="Skip yes_no, short_answer, open_abstain modes.")
    parser.add_argument(
        "--include-open-abstain",
        action="store_true",
        help="Opt-in: allow answerable open_abstain rows with explicit length-matched rejected_answer.",
    )
    parser.add_argument("--max-nl-delta-tokens", type=int, default=DEFAULT_MAX_NL_DELTA_TOKENS)
    parser.add_argument("--max-prompt-length", type=int, default=DEFAULT_MAX_PROMPT_LENGTH, help="<=0 disables.")
    parser.add_argument(
        "--max-completion-length", type=int, default=DEFAULT_MAX_COMPLETION_LENGTH, help="<=0 disables."
    )
    parser.add_argument("--soft-tokens-per-image", type=int, default=DEFAULT_SOFT_TOKENS_PER_IMAGE)
    parser.add_argument(
        "--tokenizer-json", type=Path, default=None, help="Optional HF tokenizer.json for exact counts."
    )
    parser.add_argument(
        "--margins-json", type=str, default=None, help="JSON string/path overriding margin_hint floats."
    )
    parser.add_argument(
        "--include-margin",
        action="store_true",
        help="Opt-in: emit float32 'margin' column in hf_dataset (default off for Halo VLM_SMPO_FEATURES parity).",
    )
    parser.add_argument("--tar-max-members", type=int, default=DEFAULT_TAR_MAX_MEMBERS)
    parser.add_argument("--tar-max-bytes", type=int, default=DEFAULT_TAR_MAX_BYTES)
    parser.add_argument("--writer-batch-size", type=int, default=DEFAULT_WRITER_BATCH_SIZE)
    parser.add_argument("--max-shard-size", type=str, default=DEFAULT_MAX_SHARD_SIZE)
    parser.add_argument("--dry-run", action="store_true", help="Compute & print JSON summary without writing files.")
    return parser


def main(argv: ABCSequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.inputs and not args.real_inputs:
        parser.error("Provide at least one input via --inputs or --real-inputs")

    summary = build_smpo_dataset(
        inputs=args.inputs,
        real_inputs=args.real_inputs,
        output_dir=args.output_dir,
        prompt_profile=args.prompt_profile,
        p1_ratio=args.p1_ratio,
        seed=args.seed,
        val_ratio=args.val_ratio,
        val_overshoot_factor=args.val_overshoot_factor,
        emit_placeholder_test=args.emit_placeholder_test,
        max_pairs=args.max_pairs,
        max_pairs_per_record=None if args.max_pairs_per_record <= 0 else args.max_pairs_per_record,
        target_two_view_ratio=args.target_two_view_ratio,
        include_t1_wrong_next=not args.no_t1_wrong_next,
        include_absent_false_abstention=not args.no_absent_false_abstention,
        absent_false_abstention_repeat=args.absent_false_abstention_repeat,
        include_t3_false_abstention=args.include_t3_false_abstention,
        include_nl_modes=not args.no_nl_modes,
        include_open_abstain=args.include_open_abstain,
        max_nl_delta_tokens=args.max_nl_delta_tokens,
        max_prompt_length=None if args.max_prompt_length <= 0 else args.max_prompt_length,
        max_completion_length=None if args.max_completion_length <= 0 else args.max_completion_length,
        soft_tokens_per_image=args.soft_tokens_per_image,
        tokenizer_json=args.tokenizer_json,
        margins=_parse_margins_arg(args.margins_json),
        include_margin=args.include_margin,
        tar_max_members=args.tar_max_members,
        tar_max_bytes=args.tar_max_bytes,
        writer_batch_size=args.writer_batch_size,
        max_shard_size=args.max_shard_size,
        dry_run=args.dry_run,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
