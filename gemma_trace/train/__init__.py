"""Gemma-TRACE v4.5-Lean / v5 training, concise replay, dataset assembly, and WiSE-FT pipeline.

Uses PEP 562 lazy `__getattr__` so lightweight CLI drivers (`hf_jobs_train_eval.py`,
`colab_train_eval.py`, `smoke_32_multimodal.py`) run cleanly on minimal host Python environments
without eagerly importing heavy ML/data dependencies (`datasets`, `pandas`, `torch`).
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    "DEFAULT_DEV_SIZE": "gemma_trace.train.assemble_v45_dataset",
    "DEFAULT_MAX_LENGTH": "gemma_trace.train.assemble_v45_dataset",
    "DEFAULT_P1_SYSTEM_PROMPT_RATIO": "gemma_trace.train.assemble_v45_dataset",
    "DEFAULT_REPLAY_RATIO": "gemma_trace.train.assemble_v45_dataset",
    "DEFAULT_T1_RATIO": "gemma_trace.train.assemble_v45_dataset",
    "DEFAULT_T2_RATIO": "gemma_trace.train.assemble_v45_dataset",
    "DEFAULT_T3_RATIO": "gemma_trace.train.assemble_v45_dataset",
    "DEFAULT_TRAIN_SIZE": "gemma_trace.train.assemble_v45_dataset",
    "NL_TRANSFER_MODES": "gemma_trace.train.assemble_v45_dataset",
    "P1_SYSTEM_PROMPT_INSPECT": "gemma_trace.train.assemble_v45_dataset",
    "P1_SYSTEM_PROMPT_MCQ": "gemma_trace.train.assemble_v45_dataset",
    "P1_SYSTEM_PROMPT_NL": "gemma_trace.train.assemble_v45_dataset",
    "SPATIAL_MODES": "gemma_trace.train.assemble_v45_dataset",
    "V5_PILOT_2K_BASE_SLOTS": "gemma_trace.train.assemble_v45_dataset",
    "VALID_V5_ARMS": "gemma_trace.train.assemble_v45_dataset",
    "assemble_v45_dataset": "gemma_trace.train.assemble_v45_dataset",
    "classify_spatial_slot": "gemma_trace.train.assemble_v45_dataset",
    "compute_dhash64": "gemma_trace.train.assemble_v45_dataset",
    "compute_image_sha256": "gemma_trace.train.assemble_v45_dataset",
    "compute_token_share_report": "gemma_trace.train.assemble_v45_dataset",
    "compute_v5_arm_slot_quotas": "gemma_trace.train.assemble_v45_dataset",
    "dhash_hamming": "gemma_trace.train.assemble_v45_dataset",
    "DEFAULT_MAX_COMPLETION_TOKENS": "gemma_trace.train.build_concise_replay",
    "FORBIDDEN_VQA_SOURCES": "gemma_trace.train.build_concise_replay",
    "FULL_REPLAY_ROWS": "gemma_trace.train.build_concise_replay",
    "NO_TOOL_REPLAY_SHARE": "gemma_trace.train.build_concise_replay",
    "PILOT_REPLAY_ROWS": "gemma_trace.train.build_concise_replay",
    "REPLAY_SLICES": "gemma_trace.train.build_concise_replay",
    "SPATIAL_FORBIDDEN_RE": "gemma_trace.train.build_concise_replay",
    "assert_zero_general_check_overlap": "gemma_trace.train.build_concise_replay",
    "build_concise_replay_rows": "gemma_trace.train.build_concise_replay",
    "build_real_clean_vqa_manifest": "gemma_trace.train.build_concise_replay",
    "contains_spatial_terms": "gemma_trace.train.build_concise_replay",
    "extract_word_ngrams": "gemma_trace.train.build_concise_replay",
    "strip_spatial_terms": "gemma_trace.train.build_concise_replay",
    "validate_vqa_source": "gemma_trace.train.build_concise_replay",
    "write_concise_replay_jsonl": "gemma_trace.train.build_concise_replay",
    "DEFAULT_LAMBDAS": "gemma_trace.train.wise_ft_merge",
    "FROZEN_VISION_SUBSTRINGS": "gemma_trace.train.wise_ft_merge",
    "build_wise_ft_sweep": "gemma_trace.train.wise_ft_merge",
    "hash_frozen_vision_tensors": "gemma_trace.train.wise_ft_merge",
    "wise_ft_interpolate": "gemma_trace.train.wise_ft_merge",
    "execute_smoke_32_remote": "gemma_trace.train.smoke_32_multimodal",
    "pack_multimodal_smoke_dataset": "gemma_trace.train.smoke_32_multimodal",
    "build_arm_r_dataset": "gemma_trace.train.run_v5_colab_jobs",
    "execute_arm_r_remote": "gemma_trace.train.run_v5_colab_jobs",
    "execute_base_3seed_remote": "gemma_trace.train.run_v5_colab_jobs",
    "launch_v5_job_colab": "gemma_trace.train.run_v5_colab_jobs",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily resolve public symbols from `gemma_trace.train` submodules."""
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name)
    val = getattr(mod, name)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
