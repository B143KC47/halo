#!/usr/bin/env python3
"""Modal Cloud BOP Real-3D Ingestion onto Modal Volume v2 `halo-runs` (`/mnt/halo/bop/...`).

CRITICAL STORAGE RULE:
  Multi-GB BOP archives MUST NEVER be downloaded onto local Windows disk. All HuggingFace
  `bop-benchmark/{hb,lm,tless,ycbv}` downloads, zip extractions, 3D CAD occlusion certifications,
  and processed JSONL/image exports execute strictly inside Modal onto Volume v2 `halo-runs`:
    - Raw archives / extracted scenes: `/mnt/halo/bop/raw/{hb,lm,tless,ycbv}/`
    - Processed outputs:
        * `/mnt/halo/bop/processed/hb_lm_train_anchor/`   (Arm H Train Real Anchor, CC0-1.0 + CC-BY-4.0)
        * `/mnt/halo/bop/processed/tless_real_val/`       (Real-Val + HTML/PNG contact sheet + Hour-6 JSON)
        * `/mnt/halo/bop/processed/ycbv_sealed_cf_real/`  (Sealed TRACE-CF-Real, MIT, real test ONLY!)

Key safety invariants:
  - Strictly `modal.is_local()` guarded so Modal's `/root/modal_bop_ingest.py` remote worker import
    NEVER resolves local repo `parents[...]` or calls `add_local_dir(...)`.
  - Explicitly refuses synthetic YCB-V archives (`ycbv_train_synt.zip`, `ycbv_train_pbr.zip`) and
    disallowed ShareAlike/NC datasets (`lmo`, `tudl`, `hope`, `tyol`, etc.).
  - Supports `--full-archive` (8.33 GB `tless_test_primesense_all.zip`) and optional automatic fallback
    if the 825 MB `tless_test_primesense_bop19.zip` falls short of the Hour-6 Real-Val qualification bar.

Usage (from halo-private root):
  modal run gemma_trace/bop/modal_bop_ingest.py --datasets hb_lm,tless,ycbv
  modal run gemma_trace/bop/modal_bop_ingest.py --datasets tless --full-archive
"""

from __future__ import annotations

import json
import sys
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal

try:
    from huggingface_hub import hf_hub_download
except ImportError:
    hf_hub_download = None

from gemma_trace.bop.bop_importer import (
    BOP_DATASET_LICENSES,
    BOP_HF_REPOS,
    MAX_YCBV_CF_REAL_BUNDLES,
    build_hb_lm_train_anchor,
    build_hb_lm_train_v2_true2view,
    build_tless_real_val,
    build_ycbv_sealed_cf_real,
    validate_bop_dataset_name,
)

VOLUME_NAME = "halo-runs"
MOUNT_ROOT = "/mnt/halo"
BOP_RAW_ROOT = "/mnt/halo/bop/raw"
BOP_PROCESSED_ROOT = "/mnt/halo/bop/processed"

PROCESSED_SUBDIRS: dict[str, str] = {
    "hb_lm": "hb_lm_train_anchor",
    "hb_lm_v2": "hb_lm_train_v2_true2view",
    "tless": "tless_real_val",
    "ycbv": "ycbv_sealed_cf_real",
}

# Verified upstream HuggingFace `bop-benchmark/*` archive names (100% permissive non-SA).
BOP_ARCHIVE_CATALOG: dict[str, dict[str, tuple[str, ...]]] = {
    "hb": {
        "default": ("hb_base.zip", "hb_models.zip", "hb_val_primesense.zip"),
        "full": ("hb_base.zip", "hb_models.zip", "hb_val_primesense.zip", "hb_val_kinect.zip"),
    },
    "lm": {
        "default": ("lm_base.zip", "lm_models.zip", "lm_test_bop19.zip"),
        "full": ("lm_base.zip", "lm_models.zip", "lm_test_all.zip"),
    },
    "tless": {
        "default": ("tless_base.zip", "tless_models.zip", "tless_test_primesense_bop19.zip"),
        "full": ("tless_base.zip", "tless_models.zip", "tless_test_primesense_all.zip"),
    },
    "ycbv": {
        # Real 12-video test split ONLY; synthetic YCB-V train archives are strictly banned!
        "default": ("ycbv_base.zip", "ycbv_models.zip", "ycbv_test_bop19.zip"),
        "full": ("ycbv_base.zip", "ycbv_models.zip", "ycbv_test_bop19.zip"),
    },
}

FORBIDDEN_ARCHIVE_SUBSTRINGS: tuple[str, ...] = (
    "ycbv_train_synt",
    "ycbv_train_pbr",
    "train_pbr",
    "lmo_",
    "tudl_",
    "hope_",
    "tyol_",
)

SMALL_AUDIT_FILENAMES: tuple[str, ...] = (
    "manifest.json",
    "real_val_qualification.json",
    "contact_sheet.html",
    "contact_sheet.png",
)

app = modal.App("gemma-trace-v5-bop-ingest")

_base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy>=1.26",
        "pillow>=10.4",
        "huggingface_hub>=0.25",
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/tmp/hf",
            "TMPDIR": "/tmp",
        }
    )
)

# Modal mounts the entry script to /root/modal_bop_ingest.py in remote workers; resolve repo path ONLY locally!
if modal.is_local():
    TRACE_DIR = Path(__file__).resolve().parents[1]
    image = _base_image.add_local_dir(str(TRACE_DIR), remote_path="/workspace/gemma_trace")
else:
    TRACE_DIR = Path("/workspace/gemma_trace")
    image = _base_image

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)


def plan_bop_archives(dataset: str, *, full_archive: bool = False) -> dict[str, Any]:
    """Return the validated HuggingFace download plan for a permissive non-SA BOP dataset."""
    ds = validate_bop_dataset_name(dataset)
    variant = "full" if full_archive else "default"
    archives = BOP_ARCHIVE_CATALOG[ds][variant]
    for fname in archives:
        lower = fname.lower()
        for bad in FORBIDDEN_ARCHIVE_SUBSTRINGS:
            if bad in lower:
                raise ValueError(f"Archive {fname!r} violates synthetic/license exclusion rule ({bad!r})")
    return {
        "dataset": ds,
        "repo_id": BOP_HF_REPOS[ds],
        "license": BOP_DATASET_LICENSES[ds],
        "variant": variant,
        "archives": list(archives),
    }


def extract_zip_safely(zip_path: Path, dest_dir: Path) -> list[str]:
    """Extract a zip archive into `dest_dir`, blocking zip-slip path traversal."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target_path = (dest_resolved / member.filename).resolve()
            if not str(target_path).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe zip member path detected in {zip_path}: {member.filename!r}")
            zf.extract(member, dest_resolved)
            extracted.append(member.filename)
    return extracted


def _hf_download_archive(repo_id: str, filename: str, local_dir: Path) -> Path:
    """Download a single BOP archive from HuggingFace Hub directly into `local_dir` (on Modal Volume)."""
    if hf_hub_download is None:
        raise ImportError("huggingface_hub is required to download BOP archives inside Modal")
    local_dir.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(local_dir),
        cache_dir="/tmp/hf/hub",
    )
    return Path(downloaded)


def ensure_bop_dataset_extracted(
    dataset: str,
    raw_root: Path,
    *,
    full_archive: bool = False,
    force: bool = False,
    delete_zips: bool = True,
    download_fn: Callable[[str, str, Path], Path] | None = None,
) -> dict[str, Any]:
    """Download (if missing) and extract all required HuggingFace BOP archives onto `raw_root/<dataset>/`."""
    plan = plan_bop_archives(dataset, full_archive=full_archive)
    ds = plan["dataset"]
    ds_root = raw_root / ds
    zips_dir = ds_root / "_zips"
    marker_path = ds_root / f".extracted_{plan['variant']}.json"

    if marker_path.exists() and not force:
        existing = json.loads(marker_path.read_text(encoding="utf-8"))
        return {**existing, "cached": True, "dataset_root": str(ds_root)}

    downloader = download_fn or _hf_download_archive
    ds_root.mkdir(parents=True, exist_ok=True)
    zips_dir.mkdir(parents=True, exist_ok=True)

    archive_reports: list[dict[str, Any]] = []
    for fname in plan["archives"]:
        t0 = time.perf_counter()
        zip_path = downloader(plan["repo_id"], fname, zips_dir)
        members = extract_zip_safely(zip_path, ds_root)
        elapsed = round(time.perf_counter() - t0, 2)
        archive_reports.append({"archive": fname, "n_members": len(members), "elapsed_sec": elapsed})
        if delete_zips and zip_path.exists():
            zip_path.unlink()

    report = {
        "dataset": ds,
        "repo_id": plan["repo_id"],
        "license": plan["license"],
        "variant": plan["variant"],
        "dataset_root": str(ds_root),
        "archives": archive_reports,
        "cached": False,
    }
    marker_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def run_bop_ingest_pipeline(
    target: str,
    *,
    raw_root: Path,
    processed_root: Path,
    full_archive: bool = False,
    auto_fallback_full_archive: bool = False,
    seed: int = 42,
    force: bool = False,
    delete_zips: bool = True,
    hb_upstream_root: Path | None = None,
    require_min_scenes: bool = True,
    download_fn: Callable[[str, str, Path], Path] | None = None,
) -> dict[str, Any]:
    """Execute download + extraction + Engine B BOP importer for one target (`hb_lm`, `tless`, or `ycbv`)."""
    t0 = time.perf_counter()
    if target not in PROCESSED_SUBDIRS:
        raise ValueError(f"Unsupported ingest target {target!r}; expected one of {sorted(PROCESSED_SUBDIRS)}")

    out_dir = processed_root / PROCESSED_SUBDIRS[target]
    out_dir.mkdir(parents=True, exist_ok=True)

    if target in {"hb_lm", "hb_lm_v2"}:
        hb_info = ensure_bop_dataset_extracted(
            "hb",
            raw_root,
            full_archive=full_archive,
            force=force,
            delete_zips=delete_zips,
            download_fn=download_fn,
        )
        lm_info = ensure_bop_dataset_extracted(
            "lm",
            raw_root,
            full_archive=full_archive,
            force=force,
            delete_zips=delete_zips,
            download_fn=download_fn,
        )
        hb_dir = (
            hb_upstream_root
            if (hb_upstream_root is not None and hb_upstream_root.exists())
            else Path(hb_info["dataset_root"])
        )
        builder = build_hb_lm_train_v2_true2view if target == "hb_lm_v2" else build_hb_lm_train_anchor
        manifest = builder(
            hb_dir,
            Path(lm_info["dataset_root"]),
            out_dir,
            seed=seed,
            require_min_scenes=require_min_scenes,
        )
        return {
            "target": target,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "raw": {"hb": hb_info, "lm": lm_info},
            "manifest": manifest,
        }

    if target == "tless":
        tless_info = ensure_bop_dataset_extracted(
            "tless",
            raw_root,
            full_archive=full_archive,
            force=force,
            delete_zips=delete_zips,
            download_fn=download_fn,
        )
        variant_tag = "full_archive" if full_archive else "bop19"
        manifest = build_tless_real_val(
            Path(tless_info["dataset_root"]),
            out_dir,
            seed=seed,
            archive_variant=variant_tag,
        )
        if auto_fallback_full_archive and (not manifest.get("qualified", False)) and (not full_archive):
            tless_info = ensure_bop_dataset_extracted(
                "tless",
                raw_root,
                full_archive=True,
                force=force,
                delete_zips=delete_zips,
                download_fn=download_fn,
            )
            manifest = build_tless_real_val(
                Path(tless_info["dataset_root"]),
                out_dir,
                seed=seed,
                archive_variant="full_archive",
            )
        return {
            "target": target,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "raw": {"tless": tless_info},
            "manifest": manifest,
        }

    # Final supported target: YCB-V sealed TRACE-CF-Real.
    ycbv_info = ensure_bop_dataset_extracted(
        "ycbv",
        raw_root,
        full_archive=False,
        force=force,
        delete_zips=delete_zips,
        download_fn=download_fn,
    )
    manifest = build_ycbv_sealed_cf_real(
        Path(ycbv_info["dataset_root"]),
        out_dir,
        seed=seed,
        max_bundles=MAX_YCBV_CF_REAL_BUNDLES,
    )
    return {
        "target": target,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "raw": {"ycbv": ycbv_info},
        "manifest": manifest,
    }


@app.function(
    image=image,
    volumes={MOUNT_ROOT: volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    cpu=8,
    memory=16384,
    timeout=7200,
)
def ingest_bop_target_remote(
    target: str,
    *,
    full_archive: bool = False,
    auto_fallback_full_archive: bool = False,
    seed: int = 42,
    force: bool = False,
    delete_zips: bool = True,
    hb_upstream_path: str = "",
) -> dict[str, Any]:
    """Download, extract, and process one BOP target directly on Modal Volume v2 `halo-runs`."""
    volume.reload()
    hb_up = Path(hb_upstream_path) if hb_upstream_path.strip() else None
    result = run_bop_ingest_pipeline(
        target,
        raw_root=Path(BOP_RAW_ROOT),
        processed_root=Path(BOP_PROCESSED_ROOT),
        full_archive=full_archive,
        auto_fallback_full_archive=auto_fallback_full_archive,
        seed=seed,
        force=force,
        delete_zips=delete_zips,
        hb_upstream_root=hb_up,
    )
    volume.commit()
    return result


@app.function(
    image=image,
    volumes={MOUNT_ROOT: volume},
    cpu=2,
    memory=2048,
    timeout=300,
)
def read_small_audit_artifacts_remote(target: str) -> dict[str, bytes]:
    """Read ONLY tiny audit manifests & HTML/PNG contact sheets from `/mnt/halo/bop/processed/...`."""
    volume.reload()
    if target not in PROCESSED_SUBDIRS:
        raise ValueError(f"Unknown target {target!r}")
    out_dir = Path(BOP_PROCESSED_ROOT) / PROCESSED_SUBDIRS[target]
    payload: dict[str, bytes] = {}
    for fname in SMALL_AUDIT_FILENAMES:
        fp = out_dir / fname
        if fp.exists() and fp.stat().st_size <= 25 * 1024 * 1024:
            payload[fname] = fp.read_bytes()
    return payload


@app.local_entrypoint()
def main(
    datasets: str = "hb_lm,tless,ycbv",
    full_archive: bool = False,
    auto_fallback_full_archive: bool = False,
    seed: int = 42,
    force: bool = False,
    keep_zips: bool = False,
    hb_upstream_path: str = "",
    export_contact_sheets_dir: str = "",
) -> None:
    """Launch cloud BOP ingestion onto Modal Volume v2 `halo-runs` (`/mnt/halo/bop/...`)."""
    targets = [t.strip().lower() for t in datasets.split(",") if t.strip()]
    for t in targets:
        if t not in PROCESSED_SUBDIRS:
            raise ValueError(f"Unsupported dataset target {t!r}; expected subset of {sorted(PROCESSED_SUBDIRS)}")

    results: dict[str, Any] = {}
    for target in targets:
        res = ingest_bop_target_remote.remote(
            target,
            full_archive=full_archive,
            auto_fallback_full_archive=auto_fallback_full_archive,
            seed=seed,
            force=force,
            delete_zips=not keep_zips,
            hb_upstream_path=hb_upstream_path,
        )
        results[target] = res

        if export_contact_sheets_dir.strip():
            local_audit_dir = Path(export_contact_sheets_dir) / PROCESSED_SUBDIRS[target]
            local_audit_dir.mkdir(parents=True, exist_ok=True)
            artifacts = read_small_audit_artifacts_remote.remote(target)
            for fname, raw_bytes in artifacts.items():
                (local_audit_dir / fname).write_bytes(raw_bytes)

    sys.stdout.write(json.dumps(results, indent=2) + "\n")
