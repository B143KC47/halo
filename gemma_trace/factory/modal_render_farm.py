#!/usr/bin/env python3
"""Modal L4 persistent headless Blender 4.2 Cycles CUDA render farm for TRACE-Factory v5.

Key invariants:
  - Uses Cycles `CUDA` (NEVER OptiX!) with fixed SPP=64, locked Sobol seed, < 25k tris.
  - Persistent headless Blender 4.2 subprocess launched ONCE per Modal L4 container (`@modal.enter()`)
    so scenes stream over stdin/stdout without paying Blender + CUDA init overhead per scene.
  - Strictly `modal.is_local()` guarded so Modal's `/root/modal_render_farm.py` remote worker import
    NEVER resolves local repo `parents[...]` or calls `add_local_dir(...)`.
  - Supports partition-scoped (`train | val | sealed_test`) PBR glTF + Poly Haven 2K HDRI manifests
    (`/mnt/halo/assets/v5/asset_manifest_v5.json`), both standard and complete A–D counterfactual bundle
    rendering, and persists `cuda_info.enabled_cuda_devices` + per-family `drop_reason` in `shard_*.json`.
  - Exports certified scene records + G-V-O-L certificates grouped strictly by `family_id` onto
    Modal Volume v2 `halo-runs` under `/mnt/halo/factory/<run_id>/`.

Usage (from halo-private root):
  modal run gemma_trace/factory/modal_render_farm.py --num-families 640 --num-workers 8 --partition train
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import modal

BLENDER_VERSION = "4.2.3"
BLENDER_TARBALL_URL = f"https://download.blender.org/release/Blender4.2/blender-{BLENDER_VERSION}-linux-x64.tar.xz"
BLENDER_BIN = f"/opt/blender-{BLENDER_VERSION}-linux-x64/blender"
FACTORY_VOLUME_NAME = "halo-runs"
FACTORY_MOUNT_ROOT = "/mnt/halo"
FACTORY_SUBDIR = "/mnt/halo/factory"
DEFAULT_ASSET_MANIFEST = "/mnt/halo/assets/v5/asset_manifest_v5.json"
CYCLES_BACKEND = "CUDA"
WORKER_JSON_PREFIX = "TRACE_WORKER_JSON:"
VALID_PARTITIONS: tuple[str, ...] = ("train", "val", "sealed_test")
CF_BUNDLE_TYPES: tuple[str, ...] = ("bundle_A_occ", "bundle_B_frame", "bundle_C_sliver", "bundle_D_twoview")
# Heaviest-first order (D -> C -> A -> B) eliminates `% 4` worker straggler aliasing for ANY worker count!
CF_BUNDLE_BALANCE_ORDER: tuple[int, ...] = (3, 2, 0, 1)

app = modal.App("gemma-trace-v45-lean-factory")

# Preserve exact cached Blender 4.2.3 CUDA image layers (`im-A06rffOvJ4334HhOnZJvTl`)!
_base_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-runtime-ubuntu22.04", add_python="3.12")
    .apt_install(
        "curl",
        "xz-utils",
        "libxi6",
        "libxxf86vm1",
        "libxfixes3",
        "libxrender1",
        "libgl1",
        "libgomp1",
        "libsm6",
        "libxkbcommon0",
    )
    .run_commands(
        f"curl -fsSL {BLENDER_TARBALL_URL} -o /tmp/blender.tar.xz",
        "tar -xf /tmp/blender.tar.xz -C /opt",
        "rm -f /tmp/blender.tar.xz",
        f"ln -sf {BLENDER_BIN} /usr/local/bin/blender",
        "pip install --no-cache-dir 'numpy>=1.26' 'pillow>=10.4' 'tokenizers>=0.20'",
        f"/opt/blender-{BLENDER_VERSION}-linux-x64/4.2/python/bin/python3.11 -m pip install --no-cache-dir 'pillow>=10.4'",
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CYCLES_COMPUTE_DEVICE_TYPE": CYCLES_BACKEND,
            "HALO_FACTORY_ROOT": FACTORY_SUBDIR,
            "OMP_NUM_THREADS": "4",
        }
    )
)

# Modal mounts the entry script to /root/modal_render_farm.py in remote workers; resolve repo path ONLY locally!
if modal.is_local():
    TRACE_DIR = Path(__file__).resolve().parents[1]
    image = _base_image.add_local_dir(str(TRACE_DIR), remote_path="/workspace/gemma_trace")
else:
    TRACE_DIR = Path("/workspace/gemma_trace")
    image = _base_image

volume = modal.Volume.from_name(FACTORY_VOLUME_NAME, create_if_missing=True, version=2)


def build_blender_worker_command(
    *,
    blender_bin: str = BLENDER_BIN,
    worker_script: str = "/workspace/gemma_trace/factory/blender_scene.py",
) -> list[str]:
    """Build the persistent headless Blender 4.2 Cycles CUDA worker command."""
    posix_script = PurePosixPath(worker_script.replace("\\", "/"))
    repo_root = str(posix_script.parents[2]) if len(posix_script.parents) > 2 else "/workspace"
    return [
        blender_bin,
        "--background",
        "--factory-startup",
        "--python-use-system-env",
        "--python-exit-code",
        "1",
        "--python-expr",
        f"import sys; sys.path.insert(0, {repo_root!r})",
        "--python",
        worker_script,
        "--",
        "--worker-stdio",
    ]


def schedule_cf_bundle_type(family_index: int) -> tuple[str, int]:
    """Return `(bundle_type, within_type_ordinal)` for `family_index` so 8 consecutive indices cover every A/C variant."""
    n_types = len(CF_BUNDLE_TYPES)
    return CF_BUNDLE_TYPES[int(family_index) % n_types], int(family_index) // n_types


def plan_family_shards(
    num_families: int,
    num_workers: int,
    run_id: str,
    *,
    seed: int = 42,
    start_family_index: int = 0,
    max_families_per_shard: int | None = None,
    attempt_id: str = "",
    cpu_proxy: bool = False,
    output_base: str = FACTORY_SUBDIR,
    partition: str = "train",
    asset_manifest: str = DEFAULT_ASSET_MANIFEST,
    bundle_mode: str = "standard",
    output_mode: str | None = None,
    allow_procedural_fallback: bool = False,
) -> list[dict[str, Any]]:
    """Partition `num_families` into strictly family-disjoint, load-balanced worker shard descriptors.

    Preserves exact global `family_index` values while preventing `% 4` (or periodic modulo) straggler
    aliasing when `num_workers` shares a factor with `len(CF_BUNDLE_TYPES) == 4`:
      - `cf_bundles`: groups indices by `schedule_cf_bundle_type(idx)` in heaviest-first order
        (`bundle_D_twoview`, `bundle_C_sliver`, `bundle_A_occ`, `bundle_B_frame`) and deals with a
        continuous round-robin cursor across all shards so every shard receives a balanced bundle mix
        (`max - min <= 1` per bundle type AND `<= 1` total heavy `C+D` bundles!).
      - `standard`: deals with a phase-rotated stride `(slot + round) % num_shards` so periodic
        modulo task schedules spread evenly across all shards.
    """
    if num_families <= 0:
        raise ValueError(f"num_families must be positive, got {num_families}")
    if num_workers <= 0:
        raise ValueError(f"num_workers must be positive, got {num_workers}")
    if start_family_index < 0:
        raise ValueError(f"start_family_index must be non-negative, got {start_family_index}")
    if max_families_per_shard is not None and max_families_per_shard <= 0:
        raise ValueError(f"max_families_per_shard must be positive, got {max_families_per_shard}")
    if not run_id.strip():
        raise ValueError("run_id must be non-empty")
    if partition not in VALID_PARTITIONS:
        raise ValueError(f"Invalid partition {partition!r}; expected one of {VALID_PARTITIONS}")
    if bundle_mode not in ("standard", "cf_bundles"):
        raise ValueError(f"Invalid bundle_mode {bundle_mode!r}; expected 'standard' or 'cf_bundles'")

    requested_shards = num_workers
    if max_families_per_shard is not None:
        requested_shards = max(requested_shards, math.ceil(num_families / max_families_per_shard))
    effective_workers = min(requested_shards, num_families)
    output_root = f"{output_base.rstrip('/')}/{run_id}"
    buckets: list[list[int]] = [[] for _ in range(effective_workers)]
    all_indices = list(range(start_family_index, start_family_index + num_families))

    if bundle_mode == "cf_bundles":
        n_types = len(CF_BUNDLE_TYPES)
        cursor = 0
        for btype_idx in CF_BUNDLE_BALANCE_ORDER:
            for fam_idx in all_indices:
                if fam_idx % n_types == btype_idx:
                    buckets[cursor % effective_workers].append(fam_idx)
                    cursor += 1
    else:
        for offset, fam_idx in enumerate(all_indices):
            round_idx, slot_idx = divmod(offset, effective_workers)
            buckets[(slot_idx + round_idx) % effective_workers].append(fam_idx)

    clean_attempt = attempt_id.strip()
    shards: list[dict[str, Any]] = []
    for shard_idx, fam_indices in enumerate(buckets):
        sorted_fams = sorted(fam_indices)
        spec: dict[str, Any] = {
            "run_id": run_id,
            "shard_index": shard_idx,
            "num_shards": effective_workers,
            "seed": seed,
            "start_family_index": start_family_index,
            "attempt_id": clean_attempt,
            "cpu_proxy": cpu_proxy,
            "allow_procedural_fallback": allow_procedural_fallback,
            "compute_device": CYCLES_BACKEND,
            "output_root": output_root,
            "partition": partition,
            "asset_manifest": asset_manifest,
            "bundle_mode": bundle_mode,
            "output_mode": output_mode,
            "family_indices": sorted_fams,
        }
        if bundle_mode == "cf_bundles":
            b_counts = Counter(schedule_cf_bundle_type(idx)[0] for idx in sorted_fams)
            spec["planned_bundle_counts"] = dict(sorted(b_counts.items()))
        shards.append(spec)
    return shards


def make_shard_attempt_dir(output_root: Path, shard_index: int, attempt_id: str | None = None) -> tuple[str, Path]:
    """Return `(attempt_id, attempt_root)` for strictly isolated shard rendering before atomic publish."""
    resolved_id = (attempt_id or "").strip() or uuid.uuid4().hex[:10]
    attempt_root = output_root / "attempts" / f"shard_{int(shard_index):03d}_{resolved_id}"
    (attempt_root / "families").mkdir(parents=True, exist_ok=True)
    return resolved_id, attempt_root


def _write_text_atomic(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via sibling `.tmp` + `os.replace` so readers never see truncated files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{uuid.uuid4().hex[:6]}.tmp")
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via sibling `.tmp` + `os.replace` so readers never see truncated files."""
    _write_text_atomic(path, json.dumps(payload, indent=2) + "\n")


def _has_nonempty_text(path: Path) -> bool:
    return path.is_file() and bool(path.read_text(encoding="utf-8").strip())


def publish_attempt_families(
    attempt_root: Path,
    output_root: Path,
    *,
    certified_family_ids: Sequence[str] | set[str] | None = None,
    stale_family_ids: Sequence[str] | set[str] | None = None,
) -> list[str]:
    """Atomically promote certified family dirs from an isolated attempt root into `output_root/families`.

    When `certified_family_ids` is supplied, ONLY those family IDs are promoted.
    When `stale_family_ids` is supplied, any listed family directory in `output_root/families` that was
    NOT published in the current attempt (e.g. a family dropped on shard retry) is purged cleanly.
    """
    src_families = attempt_root / "families"
    dst_families = output_root / "families"
    dst_families.mkdir(parents=True, exist_ok=True)
    dst_resolved = dst_families.resolve()
    allowed_set = (
        {str(fid).strip() for fid in certified_family_ids if str(fid).strip()}
        if certified_family_ids is not None
        else None
    )
    published: list[str] = []
    if src_families.is_dir():
        for fam_dir in sorted(p for p in src_families.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if allowed_set is not None and fam_dir.name not in allowed_set:
                continue
            rec_path = fam_dir / "record.jsonl"
            has_cert = _has_nonempty_text(fam_dir / "certificates.jsonl") or _has_nonempty_text(
                fam_dir / "certificate.json"
            )
            if not _has_nonempty_text(rec_path) or not has_cert:
                continue
            dst_dir = dst_families / fam_dir.name
            backup_dir: Path | None = None
            if dst_dir.exists():
                backup_dir = dst_families / f".replacing_{fam_dir.name}_{uuid.uuid4().hex[:6]}"
                os.replace(dst_dir, backup_dir)
            try:
                shutil.move(str(fam_dir), str(dst_dir))
            except BaseException:
                if backup_dir is not None and backup_dir.exists() and not dst_dir.exists():
                    os.replace(backup_dir, dst_dir)
                raise
            if backup_dir is not None and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            published.append(fam_dir.name)

    published_set = set(published)
    for raw_fid in stale_family_ids or ():
        clean_fid = str(raw_fid or "").strip()
        if not clean_fid or clean_fid in (".", "..") or "/" in clean_fid or "\\" in clean_fid:
            continue
        if clean_fid in published_set:
            continue
        stale_dir = dst_families / clean_fid
        if stale_dir.is_dir() and stale_dir.resolve().parent == dst_resolved:
            shutil.rmtree(stale_dir)
    return published


REQUIRED_BUNDLE_A_ARCHETYPES: frozenset[str] = frozenset({"open_top_enclosure", "open_back_enclosure"})
REQUIRED_BUNDLE_C_ARCHETYPES: frozenset[str] = frozenset({"side_blocker_right", "side_blocker_left"})


def evaluate_launch_check_gates(
    *,
    gate2_res: dict[str, Any],
    controls_res: dict[str, Any],
    sealed_ok: bool,
    open_desk_accepted: int,
    sliver_ok: bool,
    accepted_bundle_types: list[str] | set[str],
    bundle_a_archetypes: set[str],
    bundle_c_archetypes: set[str],
    open_desk_attempted: int = 4,
    n_attempted_cases: int | None = None,
    n_accepted_cases: int | None = None,
    sealed_tiers: set[str] | list[str] | None = None,
    wide_low_divider_next_view: str | None = None,
    bundle_accepted_counts: dict[str, int] | None = None,
    expected_bundle_counts: dict[str, int] | None = None,
) -> list[str]:
    """Evaluate all Section 2 Gate 2 + Gate 4 launch-check pass/fail conditions (strict 14/14, tier & archetype parity)."""
    gate_failures: list[str] = []
    if not bool(gate2_res.get("passed", False)):
        failed_g2 = [k for k, v in (gate2_res.get("checks") or {}).items() if not v.get("passed")]
        gate_failures.append(f"gate2_geometry_failed:{failed_g2}")
    if not bool(controls_res.get("passed", False)):
        failed_g4 = [k for k, v in (controls_res.get("controls") or {}).items() if not v.get("passed")]
        gate_failures.append(f"gate4_controls_failed:{failed_g4}")
    if not sealed_ok:
        gate_failures.append("sealed_opaque_enclosure_failed")
    if sealed_tiers is not None:
        st_set = {str(t) for t in sealed_tiers if str(t)}
        if not st_set or not st_set.issubset({"O-Exact", "O-Approx"}):
            gate_failures.append(f"sealed_enclosure_invalid_tiers:{sorted(st_set)}")
    if open_desk_accepted < max(1, int(open_desk_attempted)):
        gate_failures.append(f"open_desk_incomplete:{open_desk_accepted}/{open_desk_attempted}")
    if not sliver_ok:
        gate_failures.append("near_threshold_sliver_failed")
    missing_btypes = sorted(set(CF_BUNDLE_TYPES) - set(accepted_bundle_types))
    if missing_btypes:
        gate_failures.append(f"missing_accepted_bundle_types:{missing_btypes}")
    if bundle_a_archetypes != set(REQUIRED_BUNDLE_A_ARCHETYPES):
        missing_a = sorted(set(REQUIRED_BUNDLE_A_ARCHETYPES) - bundle_a_archetypes)
        gate_failures.append(f"missing_bundle_a_archetypes:{missing_a}")
    if bundle_c_archetypes != set(REQUIRED_BUNDLE_C_ARCHETYPES):
        missing_c = sorted(set(REQUIRED_BUNDLE_C_ARCHETYPES) - bundle_c_archetypes)
        gate_failures.append(f"missing_bundle_c_archetypes:{missing_c}")
    if bundle_accepted_counts is not None and expected_bundle_counts is not None:
        for btype, exp_n in sorted(expected_bundle_counts.items()):
            got_n = int(bundle_accepted_counts.get(btype, 0))
            if got_n < int(exp_n):
                gate_failures.append(f"incomplete_bundle_count:{btype}={got_n}/{exp_n}")
    if wide_low_divider_next_view is not None and wide_low_divider_next_view != "above":
        gate_failures.append(f"wide_low_divider_next_view_mismatch:{wide_low_divider_next_view!r}!=above")
    if (
        n_attempted_cases is not None
        and n_accepted_cases is not None
        and int(n_accepted_cases) < int(n_attempted_cases)
    ):
        gate_failures.append(f"incomplete_launch_check_cases:{n_accepted_cases}/{n_attempted_cases}")
    return gate_failures


def build_launch_check_plan(
    run_id: str,
    *,
    seed: int = 42,
    partition: str = "val",
    asset_manifest: str = DEFAULT_ASSET_MANIFEST,
    output_base: str = FACTORY_SUBDIR,
    cpu_proxy: bool = False,
    allow_procedural_fallback: bool = False,
) -> dict[str, Any]:
    """Build the mandatory Section 2 Gate 2 + Gate 4 small 64-SPP Modal L4 launch-check batch specification."""
    if not run_id.strip():
        raise ValueError("run_id must be non-empty")
    if partition not in VALID_PARTITIONS:
        raise ValueError(f"Invalid partition {partition!r}; expected one of {VALID_PARTITIONS}")

    output_root = f"{output_base.rstrip('/')}/{run_id}"
    standard_cases: list[dict[str, Any]] = [
        {
            "case_name": "sealed_opaque_enclosure",
            "family_index": 1000,
            "task_family": "T1",
            "sub_bucket": "hidden",
            "environment": "indoor",
            "force_opaque_enclosure": True,
        },
        {
            "case_name": "open_desk_glossy_monitor_right",
            "family_index": 1001,
            "task_family": "T1",
            "sub_bucket": "hidden",
            "environment": "indoor",
            "force_opaque_enclosure": False,
            "force_hidden_archetype": "side_blocker_right",
        },
        {
            "case_name": "open_desk_glossy_monitor_left",
            "family_index": 1002,
            "task_family": "T1",
            "sub_bucket": "hidden",
            "environment": "indoor",
            "force_opaque_enclosure": False,
            "force_hidden_archetype": "side_blocker_left",
        },
        {
            "case_name": "open_desk_wide_low_divider",
            "family_index": 1003,
            "task_family": "T1",
            "sub_bucket": "hidden",
            "environment": "indoor",
            "force_opaque_enclosure": False,
            "force_hidden_archetype": "wide_low_divider",
        },
        {
            "case_name": "open_desk_open_top_enclosure",
            "family_index": 1004,
            "task_family": "T1",
            "sub_bucket": "hidden",
            "environment": "indoor",
            "force_opaque_enclosure": False,
            "force_hidden_archetype": "open_top_enclosure",
        },
        {
            "case_name": "near_threshold_sliver",
            "family_index": 1005,
            "task_family": "T1",
            "sub_bucket": "messy_visible",
            "environment": "indoor",
            "force_opaque_enclosure": False,
        },
    ]
    bundle_cases: list[dict[str, Any]] = []
    for fam_idx in range(8):
        btype, ord_idx = schedule_cf_bundle_type(fam_idx)
        bundle_cases.append(
            {
                "case_name": f"{btype}_ord{ord_idx}_idx{fam_idx}",
                "family_index": fam_idx,
                "bundle_type": btype,
                "within_type_ordinal": ord_idx,
                "environment": "indoor",
                "output_mode": "inspect",
            }
        )

    return {
        "run_id": run_id,
        "seed": seed,
        "partition": partition,
        "asset_manifest": asset_manifest,
        "output_root": output_root,
        "cpu_proxy": cpu_proxy,
        "allow_procedural_fallback": allow_procedural_fallback,
        "compute_device": CYCLES_BACKEND,
        "standard_cases": standard_cases,
        "bundle_cases": bundle_cases,
    }


def aggregate_family_outputs(
    output_root: Path,
    *,
    expected_shards: int | Sequence[int] | None = None,
    require_all_shards_ok: bool = False,
    verify_images: bool = False,
) -> dict[str, Any]:
    """Consolidate per-family `record.jsonl`, certificates, and shard CUDA/drop telemetry into manifests.

    Fail-closed invariants:
      - Raises `ValueError` on duplicate `family_id` or sample `id`.
      - Raises `ValueError` if any shard receipt reports `status == "failed"` or an `error` string.
      - When `expected_shards` is supplied, raises `ValueError` if any expected `shard_XXX.json` is missing.
      - When active shard receipts declare `published_families`, aggregates STRICTLY those current-attempt
        certified family IDs (ignoring any stale dropped family dirs left over from earlier attempts) and
        (when `require_all_shards_ok=True`) verifies exact `published_families` presence & count parity.
      - When `require_all_shards_ok=True`, also requires `status == "ok"`, complete `expected_family_indices`
        accounting per shard, exact `n_records == n_certificates` parity, and non-zero records/certificates.
      - When `verify_images=True`, verifies every referenced record image exists and is non-empty.
    """
    # Collect & validate per-shard receipts FIRST so aggregation can scope strictly to current-attempt families.
    drop_reasons: Counter[str] = Counter()
    cuda_devices: set[str] = set()
    shards_dir = output_root / "shards"
    reported_shards: dict[int, dict[str, Any]] = {}
    failed_shards: list[str] = []
    n_shards_reported = 0
    if shards_dir.exists():
        for sp in sorted(shards_dir.glob("shard_*.json")):
            if sp.name.endswith("_done.json"):
                continue
            sdata = json.loads(sp.read_text(encoding="utf-8"))
            n_shards_reported += 1
            st = str(sdata.get("status", "")).strip().lower()
            err = str(sdata.get("error", "") or "").strip()
            if st == "failed" or err or "_failed_" in sp.name:
                failed_shards.append(f"{sp.name}:{err or st or 'failed'}")
                continue
            if "shard_index" in sdata:
                reported_shards[int(sdata["shard_index"])] = sdata
            for dev in sdata.get("enabled_cuda_devices", []):
                cuda_devices.add(str(dev))
            for reason, cnt in sdata.get("drop_reason_counts", {}).items():
                drop_reasons[str(reason)] += int(cnt)

    if failed_shards:
        raise ValueError(f"Fail-closed aggregation blocked by failed shard(s): {failed_shards}")

    shard_idx_iter: list[int]
    if expected_shards is not None:
        exp_indices = (
            list(range(int(expected_shards)))
            if isinstance(expected_shards, int)
            else sorted({int(i) for i in expected_shards})
        )
        missing_shard_idxs = [i for i in exp_indices if i not in reported_shards]
        if missing_shard_idxs:
            raise ValueError(f"Fail-closed aggregation missing expected shard receipt(s): {missing_shard_idxs}")
        if require_all_shards_ok:
            bad_status: list[str] = []
            for i in exp_indices:
                sd = reported_shards[i]
                if str(sd.get("status", "")).strip().lower() != "ok":
                    bad_status.append(f"shard_{i:03d}:status={sd.get('status')!r}")
                exp_fams = sd.get("expected_family_indices")
                if exp_fams is not None and int(sd.get("n_families", -1)) != len(exp_fams):
                    bad_status.append(f"shard_{i:03d}:n_families={sd.get('n_families')}!={len(exp_fams)}")
            if bad_status:
                raise ValueError(f"Fail-closed aggregation detected incomplete shard(s): {bad_status}")
        shard_idx_iter = exp_indices
    else:
        shard_idx_iter = sorted(reported_shards.keys())
        if require_all_shards_ok and reported_shards:
            bad_status = [
                f"shard_{i:03d}:status={sd.get('status')!r}"
                for i, sd in sorted(reported_shards.items())
                if str(sd.get("status", "")).strip().lower() != "ok"
            ]
            if bad_status:
                raise ValueError(f"Fail-closed aggregation detected non-ok shard(s): {bad_status}")

    allowed_family_ids: set[str] | None = None
    if shard_idx_iter:
        has_pub = [i for i in shard_idx_iter if "published_families" in reported_shards[i]]
        if has_pub and len(has_pub) != len(shard_idx_iter) and require_all_shards_ok:
            missing_pub_meta = [i for i in shard_idx_iter if i not in has_pub]
            raise ValueError(
                f"Fail-closed aggregation mixed shard metadata: missing `published_families` on {missing_pub_meta}"
            )
        if len(has_pub) == len(shard_idx_iter):
            allowed_family_ids = set()
            for i in shard_idx_iter:
                sd = reported_shards[i]
                raw_pub = sd.get("published_families")
                if not isinstance(raw_pub, list):
                    raise ValueError(
                        f"Fail-closed aggregation invalid `published_families` on shard_{i:03d}: {raw_pub!r}"
                    )
                pub_list = [str(fid).strip() for fid in raw_pub if str(fid).strip()]
                if len(pub_list) != len(set(pub_list)):
                    raise ValueError(
                        f"Fail-closed aggregation duplicate family_id in shard_{i:03d} published_families"
                    )
                if (
                    require_all_shards_ok
                    and "n_certified_families" in sd
                    and len(pub_list) != int(sd["n_certified_families"])
                ):
                    raise ValueError(
                        f"Fail-closed aggregation shard_{i:03d}: "
                        f"len(published_families)={len(pub_list)} != n_certified_families={sd['n_certified_families']}"
                    )
                overlap = sorted(allowed_family_ids & set(pub_list))
                if overlap:
                    raise ValueError(
                        f"Fail-closed aggregation duplicate published family_id(s) across shards: {overlap}"
                    )
                allowed_family_ids.update(pub_list)

    families_root = output_root / "families"
    record_lines: list[str] = []
    cert_lines: list[str] = []
    seen_families: set[str] = set()
    ignored_stale_families: list[str] = []
    seen_ids: set[str] = set()
    missing_images: list[str] = []

    task_counts: Counter[str] = Counter()
    sub_bucket_counts: Counter[str] = Counter()
    env_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    evidence_counts: Counter[str] = Counter()
    next_action_counts: Counter[str] = Counter()
    bundle_type_counts: Counter[str] = Counter()
    partition_counts: Counter[str] = Counter()
    directed_anchor_counts: Counter[str] = Counter()
    stratum_counts: Counter[str] = Counter()
    seen_hdris: set[str] = set()

    if families_root.exists():
        for fam_dir in sorted(p for p in families_root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if allowed_family_ids is not None and fam_dir.name not in allowed_family_ids:
                ignored_stale_families.append(fam_dir.name)
                continue
            rec_path = fam_dir / "record.jsonl"
            certs_jsonl_path = fam_dir / "certificates.jsonl"
            cert_path = fam_dir / "certificate.json"
            if not rec_path.exists() or (not certs_jsonl_path.exists() and not cert_path.exists()):
                continue
            fam_id = fam_dir.name
            if fam_id in seen_families:
                raise ValueError(f"Duplicate family_id directory encountered: {fam_id}")
            seen_families.add(fam_id)

            for raw in rec_path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec_id = str(rec["id"])
                if rec_id in seen_ids:
                    raise ValueError(f"Duplicate sample id encountered: {rec_id}")
                seen_ids.add(rec_id)
                task_counts[str(rec["task_family"])] += 1
                sub_bucket_counts[str(rec.get("sub_bucket", ""))] += 1
                env_counts[str(rec["environment"])] += 1
                mode_counts[str(rec["mode"])] += 1
                tf_s = str(rec["task_family"])
                md_s = str(rec["mode"])
                if md_s == "mcq_bare":
                    abst_flag = rec.get("include_abstention_option")
                    stratum_counts[f"{tf_s}_mcq_bare_abst_{abst_flag}"] += 1
                else:
                    stratum_counts[f"{tf_s}_inspect"] += 1
                tier_counts[str(rec["observability_tier"])] += 1
                evidence_counts[str(rec["evidence"])] += 1
                next_action_counts[str(rec.get("next_action", "none"))] += 1
                if rec.get("bundle_type"):
                    bundle_type_counts[str(rec["bundle_type"])] += 1
                partition_counts[str(rec.get("partition", "train"))] += 1
                if rec.get("is_directed_anchor"):
                    directed_anchor_counts["directed_anchor"] += 1
                elif rec["task_family"] == "T3":
                    directed_anchor_counts["intrinsic_front"] += 1
                if rec.get("hdri_id"):
                    seen_hdris.add(str(rec["hdri_id"]))
                if verify_images:
                    for img_ref in rec.get("images") or []:
                        img_p = Path(str(img_ref))
                        resolved_img = img_p if img_p.is_absolute() else (output_root / img_p)
                        if not resolved_img.is_file() or resolved_img.stat().st_size <= 0:
                            missing_images.append(f"{rec_id}:{img_ref}")
                record_lines.append(line)

            if certs_jsonl_path.exists():
                for raw_c in certs_jsonl_path.read_text(encoding="utf-8").splitlines():
                    c_line = raw_c.strip()
                    if c_line:
                        cert_lines.append(c_line)
            else:
                cert_obj = json.loads(cert_path.read_text(encoding="utf-8"))
                cert_lines.append(json.dumps(cert_obj, ensure_ascii=False))

    if require_all_shards_ok and allowed_family_ids is not None:
        missing_pub_dirs = sorted(allowed_family_ids - seen_families)
        if missing_pub_dirs:
            raise ValueError(f"Fail-closed aggregation missing published certified family dir(s): {missing_pub_dirs}")

    if require_all_shards_ok and len(record_lines) != len(cert_lines):
        raise ValueError(
            f"Fail-closed aggregation record/certificate count mismatch: "
            f"n_records={len(record_lines)} != n_certificates={len(cert_lines)}"
        )
    if require_all_shards_ok and len(record_lines) == 0 and len(cert_lines) == 0:
        raise ValueError(
            "Fail-closed aggregation produced zero records and zero certificates "
            "(all families dropped or empty shard outputs)"
        )
    if missing_images:
        raise ValueError(
            f"Fail-closed aggregation found {len(missing_images)} missing/empty image(s): {missing_images[:10]}"
        )

    output_root.mkdir(parents=True, exist_ok=True)
    records_path = output_root / "records.jsonl"
    certs_path = output_root / "certificates.jsonl"
    _write_text_atomic(records_path, "\n".join(record_lines) + ("\n" if record_lines else ""))
    _write_text_atomic(certs_path, "\n".join(cert_lines) + ("\n" if cert_lines else ""))

    manifest: dict[str, Any] = {
        "schema_version": "v5.0",
        "compute_device": CYCLES_BACKEND,
        "enabled_cuda_devices": sorted(cuda_devices),
        "output_root": str(output_root),
        "n_shards_reported": n_shards_reported,
        "failed_shards": [],
        "ignored_stale_family_dirs": sorted(ignored_stale_families),
        "n_families": len(seen_families),
        "n_records": len(record_lines),
        "n_certificates": len(cert_lines),
        "unique_hdri_count": len(seen_hdris),
        "partition_counts": dict(sorted(partition_counts.items())),
        "bundle_type_counts": dict(sorted(bundle_type_counts.items())),
        "task_family_counts": dict(sorted(task_counts.items())),
        "sub_bucket_counts": dict(sorted(sub_bucket_counts.items())),
        "environment_counts": dict(sorted(env_counts.items())),
        "mode_counts": dict(sorted(mode_counts.items())),
        "stratum_counts": dict(sorted(stratum_counts.items())),
        "observability_tier_counts": dict(sorted(tier_counts.items())),
        "evidence_counts": dict(sorted(evidence_counts.items())),
        "next_action_counts": dict(sorted(next_action_counts.items())),
        "t3_anchor_mode_counts": dict(sorted(directed_anchor_counts.items())),
        "drop_reason_counts": dict(sorted(drop_reasons.items())),
        "records_jsonl": str(records_path),
        "certificates_jsonl": str(certs_path),
    }
    write_json_atomic(output_root / "manifest.json", manifest)
    return manifest


def read_prefixed_json_line(
    stream: Any,
    *,
    prefix: str = WORKER_JSON_PREFIX,
    context: str = "Blender worker",
) -> dict[str, Any]:
    """Read lines from headless Blender stdout, skipping banner/Cycles logs until a `prefix` JSON line arrives."""
    while True:
        raw_line = stream.readline()
        if raw_line == "":
            raise RuntimeError(f"{context} reached EOF before emitting {prefix!r} JSON response")
        stripped = raw_line.strip()
        if stripped.startswith(prefix):
            return json.loads(stripped[len(prefix) :])


@app.cls(
    image=image,
    gpu="L4",
    volumes={FACTORY_MOUNT_ROOT: volume},
    timeout=7200,
    scaledown_window=180,
)
class PersistentBlenderWorker:
    """Persistent Headless Blender 4.2 Cycles CUDA worker pinned to one Modal L4 GPU."""

    proc: subprocess.Popen[str] | None = None

    def _start_worker(self) -> None:
        cmd = build_blender_worker_command(
            blender_bin=BLENDER_BIN,
            worker_script=str(TRACE_DIR / "factory" / "blender_scene.py"),
        )
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            cwd="/workspace",
        )
        assert self.proc.stdout is not None
        ready = read_prefixed_json_line(self.proc.stdout, context="Persistent Blender worker startup")
        if ready.get("event") != "worker_ready":
            raise RuntimeError(f"Unexpected Blender worker handshake: {ready}")

    @modal.enter()
    def startup(self) -> None:
        self._start_worker()

    @modal.exit()
    def shutdown(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc = None

    @modal.method()
    def render_shard(self, shard_spec: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        volume.reload()
        output_root = Path(shard_spec["output_root"])
        shard_idx = int(shard_spec["shard_index"])
        (output_root / "families").mkdir(parents=True, exist_ok=True)
        (output_root / "shards").mkdir(parents=True, exist_ok=True)
        attempt_id, attempt_root = make_shard_attempt_dir(
            output_root,
            shard_idx,
            str(shard_spec.get("attempt_id") or "").strip() or None,
        )

        bundle_mode = str(shard_spec.get("bundle_mode", "standard"))
        partition = str(shard_spec.get("partition", "train"))
        asset_manifest = shard_spec.get("asset_manifest")
        output_mode = shard_spec.get("output_mode")
        allow_procedural_fallback = bool(shard_spec.get("allow_procedural_fallback", False))
        expected_family_indices = [int(x) for x in shard_spec["family_indices"]]

        results: list[dict[str, Any]] = []
        enabled_cuda_devices: set[str] = set()
        drop_reason_counts: Counter[str] = Counter()
        family_telemetry: list[dict[str, Any]] = []
        total_mask_passes = 0
        total_beauty_passes = 0
        total_mask_sec = 0.0
        total_beauty_sec = 0.0

        try:
            for fam_idx in expected_family_indices:
                if self.proc is None or self.proc.poll() is not None:
                    self._start_worker()
                assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
                payload: dict[str, Any] = {
                    "family_index": int(fam_idx),
                    "seed": int(shard_spec["seed"]),
                    "output_root": str(attempt_root),
                    "cpu_proxy": bool(shard_spec.get("cpu_proxy", False)),
                    "allow_procedural_fallback": allow_procedural_fallback,
                    "partition": partition,
                    "asset_manifest": asset_manifest,
                    "output_mode": output_mode,
                }
                if bundle_mode == "cf_bundles":
                    btype, _ord_idx = schedule_cf_bundle_type(int(fam_idx))
                    payload["bundle_type"] = btype

                self.proc.stdin.write(json.dumps(payload) + "\n")
                self.proc.stdin.flush()
                resp = read_prefixed_json_line(
                    self.proc.stdout,
                    context=f"Blender worker rendering family_index={fam_idx}",
                )
                results.append(resp)

                cinfo = resp.get("cuda_info") or {}
                for dev in cinfo.get("enabled_cuda_devices", []):
                    enabled_cuda_devices.add(str(dev))
                mask_info = cinfo.get("mask_pass") or {}
                for dev in mask_info.get("enabled_cuda_devices", []):
                    enabled_cuda_devices.add(str(dev))
                ptim = cinfo.get("pass_timings") or {}
                total_mask_passes += int(ptim.get("mask_passes", 0))
                total_beauty_passes += int(ptim.get("beauty_passes", 0))
                total_mask_sec += float(ptim.get("mask_sec", 0.0))
                total_beauty_sec += float(ptim.get("beauty_sec", 0.0))

                d_reason = resp.get("drop_reason")
                if d_reason:
                    drop_reason_counts[str(d_reason)] += 1

                family_telemetry.append(
                    {
                        "family_index": int(fam_idx),
                        "family_id": resp.get("family_id"),
                        "scene_id": resp.get("scene_id"),
                        "bundle_type": resp.get("bundle_type"),
                        "hdri_id": resp.get("hdri_id"),
                        "n_records": int(resp.get("n_records", 0)),
                        "drop_reason": d_reason,
                        "pass_timings": ptim,
                    }
                )
        except Exception as exc:
            err_report = {
                "status": "failed",
                "run_id": shard_spec["run_id"],
                "shard_index": shard_idx,
                "attempt_id": attempt_id,
                "attempt_root": str(attempt_root),
                "expected_family_indices": expected_family_indices,
                "completed_families": len(results),
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            write_json_atomic(output_root / "shards" / f"shard_{shard_idx:03d}_failed_{attempt_id}.json", err_report)
            volume.commit()
            raise

        shard_path = output_root / "shards" / f"shard_{shard_idx:03d}.json"
        certified_family_ids = {
            str(r["family_id"]).strip()
            for r in results
            if int(r.get("n_records", 0)) > 0 and r.get("family_id") and str(r["family_id"]).strip()
        }
        stale_family_ids = {
            str(r["family_id"]).strip() for r in results if r.get("family_id") and str(r["family_id"]).strip()
        }
        if shard_path.is_file():
            with contextlib.suppress(Exception):
                prior_report = json.loads(shard_path.read_text(encoding="utf-8"))
                for key in ("published_families", "families"):
                    for fid in prior_report.get(key) or []:
                        if fid and str(fid).strip():
                            stale_family_ids.add(str(fid).strip())

        published_families = publish_attempt_families(
            attempt_root,
            output_root,
            certified_family_ids=certified_family_ids,
            stale_family_ids=stale_family_ids,
        )
        if set(published_families) != certified_family_ids:
            missing_pub = sorted(certified_family_ids - set(published_families))
            err_msg = f"Published family mismatch on shard_{shard_idx:03d}: missing={missing_pub}"
            err_report = {
                "status": "failed",
                "run_id": shard_spec["run_id"],
                "shard_index": shard_idx,
                "attempt_id": attempt_id,
                "attempt_root": str(attempt_root),
                "expected_family_indices": expected_family_indices,
                "completed_families": len(results),
                "error": f"RuntimeError: {err_msg}",
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            }
            write_json_atomic(output_root / "shards" / f"shard_{shard_idx:03d}_failed_{attempt_id}.json", err_report)
            volume.commit()
            raise RuntimeError(err_msg)
        shutil.rmtree(attempt_root, ignore_errors=True)
        for stale_fail in (output_root / "shards").glob(f"shard_{shard_idx:03d}_failed_*.json"):
            stale_fail.unlink(missing_ok=True)

        elapsed_sec = round(time.perf_counter() - t0, 2)
        n_certified = len(certified_family_ids)
        shard_report = {
            "status": "ok",
            "run_id": shard_spec["run_id"],
            "shard_index": shard_idx,
            "attempt_id": attempt_id,
            "expected_family_indices": expected_family_indices,
            "published_families": published_families,
            "partition": partition,
            "bundle_mode": bundle_mode,
            "asset_manifest": asset_manifest,
            "compute_device": CYCLES_BACKEND,
            "enabled_cuda_devices": sorted(enabled_cuda_devices),
            "n_families": len(results),
            "n_certified_families": n_certified,
            "n_dropped_families": len(results) - n_certified,
            "drop_reason_counts": dict(sorted(drop_reason_counts.items())),
            "elapsed_sec": elapsed_sec,
            "l4_sec_per_accepted_family": round(elapsed_sec / float(n_certified), 2) if n_certified > 0 else None,
            "pass_timings": {
                "mask_passes": total_mask_passes,
                "beauty_passes": total_beauty_passes,
                "mask_sec": round(total_mask_sec, 3),
                "beauty_sec": round(total_beauty_sec, 3),
            },
            "families": [r.get("family_id") for r in results],
            "family_telemetry": family_telemetry,
        }
        write_json_atomic(shard_path, shard_report)
        volume.commit()
        return shard_report

    def _send_worker_request(self, payload: dict[str, Any], *, context: str) -> dict[str, Any]:
        if self.proc is None or self.proc.poll() is not None:
            self._start_worker()
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        return read_prefixed_json_line(self.proc.stdout, context=context)

    @modal.method()
    def run_launch_check(self, launch_spec: dict[str, Any]) -> dict[str, Any]:
        """Run Section 2 Gate 2 (real Blender 4.2.3 geometry) + Gate 4 (64-SPP Modal L4 launch batch & controls)."""
        t_all = time.perf_counter()
        volume.reload()
        output_root = Path(launch_spec["output_root"])
        (output_root / "families").mkdir(parents=True, exist_ok=True)
        asset_manifest = launch_spec.get("asset_manifest")
        partition = str(launch_spec.get("partition", "val"))
        seed = int(launch_spec.get("seed", 42))
        cpu_proxy = bool(launch_spec.get("cpu_proxy", False))
        allow_procedural_fallback = bool(launch_spec.get("allow_procedural_fallback", False))

        # 1. Gate 2: Real Blender 4.2.3 geometry regressions
        t_g2 = time.perf_counter()
        gate2_res = self._send_worker_request(
            {"cmd": "gate2_geometry_check", "asset_manifest": asset_manifest},
            context="Gate 2 geometry regression check",
        )
        gate2_elapsed = round(time.perf_counter() - t_g2, 2)

        # 2. Gate 4A: Small 64-SPP Modal L4 launch batch (sealed pair, open desk + glossy monitor, sliver, 8 CF bundles)
        t_batch = time.perf_counter()
        case_reports: list[dict[str, Any]] = []
        enabled_cuda_devices: set[str] = set()
        drop_reason_counts: Counter[str] = Counter()
        total_mask_passes = 0
        total_beauty_passes = 0
        total_mask_sec = 0.0
        total_beauty_sec = 0.0
        color_mgmt_sample: dict[str, Any] = {}

        all_cases = [
            *launch_spec.get("standard_cases", []),
            *launch_spec.get("bundle_cases", []),
        ]
        for case in all_cases:
            t_case = time.perf_counter()
            payload: dict[str, Any] = {
                "family_index": int(case["family_index"]),
                "seed": seed,
                "output_root": str(output_root),
                "cpu_proxy": cpu_proxy,
                "allow_procedural_fallback": allow_procedural_fallback,
                "partition": partition,
                "asset_manifest": asset_manifest,
                "output_mode": case.get("output_mode", "inspect"),
                "diagnose_t1_rejections": True,
            }
            for opt_key in (
                "task_family",
                "sub_bucket",
                "environment",
                "force_opaque_enclosure",
                "force_hidden_archetype",
                "bundle_type",
            ):
                if opt_key in case and case[opt_key] is not None:
                    payload[opt_key] = case[opt_key]

            resp = self._send_worker_request(payload, context=f"Launch-check case {case['case_name']}")
            case_elapsed = round(time.perf_counter() - t_case, 2)
            cinfo = resp.get("cuda_info") or {}
            for dev in cinfo.get("enabled_cuda_devices", []):
                enabled_cuda_devices.add(str(dev))
            ptim = cinfo.get("pass_timings") or {}
            total_mask_passes += int(ptim.get("mask_passes", 0))
            total_beauty_passes += int(ptim.get("beauty_passes", 0))
            total_mask_sec += float(ptim.get("mask_sec", 0.0))
            total_beauty_sec += float(ptim.get("beauty_sec", 0.0))
            if not color_mgmt_sample and cinfo.get("view_transform"):
                color_mgmt_sample = {
                    "display_device": cinfo.get("display_device"),
                    "view_transform": cinfo.get("view_transform"),
                    "look": cinfo.get("look"),
                    "gamma": cinfo.get("gamma"),
                    "sample_clamp_indirect": cinfo.get("sample_clamp_indirect"),
                    "dof_use_dof": cinfo.get("dof_use_dof"),
                }

            d_reason = resp.get("drop_reason")
            if d_reason:
                drop_reason_counts[str(d_reason)] += 1
            case_reports.append(
                {
                    "case_name": case["case_name"],
                    "family_id": resp.get("family_id"),
                    "bundle_type": resp.get("bundle_type"),
                    "n_records": int(resp.get("n_records", 0)),
                    "accepted": int(resp.get("n_records", 0)) > 0,
                    "drop_reason": d_reason,
                    "diagnostics_dir": resp.get("diagnostics_dir"),
                    "rejected_t1_pairs": resp.get("rejected_t1_pairs", []),
                    "elapsed_sec": case_elapsed,
                    "pass_timings": ptim,
                    "physics": cinfo.get("physics"),
                }
            )
        batch_elapsed = round(time.perf_counter() - t_batch, 2)

        # 3. Gate 4B: Same-seed repeatability + known shadow/reflection leak negative controls
        t_ctrl = time.perf_counter()
        controls_res = self._send_worker_request(
            {
                "cmd": "gate4_launch_controls",
                "output_root": str(output_root),
                "asset_manifest": asset_manifest,
                "seed": seed,
            },
            context="Gate 4 repeatability and leak negative controls",
        )
        controls_elapsed = round(time.perf_counter() - t_ctrl, 2)

        # 4. Aggregate generated records & compute launch-check metrics (including failed attempts in L4-sec/accepted!)
        manifest = aggregate_family_outputs(output_root)
        if enabled_cuda_devices:
            manifest["enabled_cuda_devices"] = sorted(
                set(manifest.get("enabled_cuda_devices", [])) | enabled_cuda_devices
            )
            (output_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        bundle_a_archetypes: set[str] = set()
        bundle_c_archetypes: set[str] = set()
        sealed_tiers: set[str] = set()
        wide_low_divider_next_view = ""
        certs_file = output_root / "certificates.jsonl"
        if certs_file.exists():
            for raw_c in certs_file.read_text(encoding="utf-8").splitlines():
                if not raw_c.strip():
                    continue
                cobj = json.loads(raw_c)
                rel_t = str(cobj.get("relation_type", ""))
                obs_s = cobj.get("observability_stats") or {}
                if rel_t.startswith("bundle_A_") and obs_s.get("archetype"):
                    bundle_a_archetypes.add(str(obs_s["archetype"]))
                elif rel_t.startswith("bundle_C_") and obs_s.get("archetype"):
                    bundle_c_archetypes.add(str(obs_s["archetype"]))
                if str(cobj.get("family_id", "")).endswith("_01000"):
                    sealed_tiers.add(str(cobj.get("observability_tier", "")))
                if str(cobj.get("family_id", "")).endswith("_01003") and (
                    cobj.get("next_action") or cobj.get("next_view")
                ):
                    wide_low_divider_next_view = str(cobj.get("next_action") or cobj.get("next_view"))

        open_desk_cases = [c for c in case_reports if c["case_name"].startswith("open_desk_")]
        open_desk_accepted = sum(1 for c in open_desk_cases if c["accepted"])
        open_desk_yield = round(open_desk_accepted / float(len(open_desk_cases)), 4) if open_desk_cases else 0.0

        sealed_cases = [c for c in case_reports if c["case_name"] == "sealed_opaque_enclosure"]
        sealed_ok = bool(sealed_cases and sealed_cases[0]["accepted"])
        sliver_cases = [c for c in case_reports if c["case_name"] == "near_threshold_sliver"]
        sliver_ok = bool(sliver_cases and sliver_cases[0]["accepted"])

        bundle_cases_rep = [c for c in case_reports if c.get("bundle_type")]
        accepted_bundle_types = sorted({str(c["bundle_type"]) for c in bundle_cases_rep if c["accepted"]})
        expected_bundle_counts: dict[str, int] = {}
        bundle_accepted_counts: dict[str, int] = {}
        for _bc in bundle_cases_rep:
            _bt = str(_bc["bundle_type"])
            expected_bundle_counts[_bt] = expected_bundle_counts.get(_bt, 0) + 1
            if _bc["accepted"]:
                bundle_accepted_counts[_bt] = bundle_accepted_counts.get(_bt, 0) + 1
        n_accepted_families = sum(1 for c in case_reports if c["accepted"])
        l4_sec_per_accepted = round(batch_elapsed / float(n_accepted_families), 2) if n_accepted_families > 0 else None

        gate_failures = evaluate_launch_check_gates(
            gate2_res=gate2_res,
            controls_res=controls_res,
            sealed_ok=sealed_ok,
            open_desk_accepted=open_desk_accepted,
            open_desk_attempted=len(open_desk_cases),
            sliver_ok=sliver_ok,
            accepted_bundle_types=accepted_bundle_types,
            bundle_a_archetypes=bundle_a_archetypes,
            bundle_c_archetypes=bundle_c_archetypes,
            n_attempted_cases=len(case_reports),
            n_accepted_cases=n_accepted_families,
            sealed_tiers=sealed_tiers,
            wide_low_divider_next_view=wide_low_divider_next_view,
            bundle_accepted_counts=bundle_accepted_counts,
            expected_bundle_counts=expected_bundle_counts,
        )

        report = {
            "run_id": launch_spec["run_id"],
            "passed": len(gate_failures) == 0,
            "gate_failures": gate_failures,
            "compute_device": CYCLES_BACKEND,
            "enabled_cuda_devices": sorted(enabled_cuda_devices),
            "color_management": color_mgmt_sample,
            "gate2_geometry": {"elapsed_sec": gate2_elapsed, **gate2_res},
            "gate4_controls": {"elapsed_sec": controls_elapsed, **controls_res},
            "gate4_batch": {
                "n_attempted_families": len(case_reports),
                "n_accepted_families": n_accepted_families,
                "open_desk_o_approx_yield": open_desk_yield,
                "open_desk_accepted": open_desk_accepted,
                "open_desk_attempted": len(open_desk_cases),
                "sealed_enclosure_accepted": sealed_ok,
                "sealed_enclosure_tiers": sorted(sealed_tiers),
                "near_threshold_sliver_accepted": sliver_ok,
                "accepted_bundle_types": accepted_bundle_types,
                "bundle_a_archetypes": sorted(bundle_a_archetypes),
                "bundle_c_archetypes": sorted(bundle_c_archetypes),
                "batch_elapsed_sec": batch_elapsed,
                "l4_sec_per_accepted_family": l4_sec_per_accepted,
                "pass_timings": {
                    "mask_passes": total_mask_passes,
                    "beauty_passes": total_beauty_passes,
                    "mask_sec": round(total_mask_sec, 3),
                    "beauty_sec": round(total_beauty_sec, 3),
                },
                "drop_reason_counts": dict(sorted(drop_reason_counts.items())),
                "cases": case_reports,
            },
            "manifest": manifest,
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        }
        report_path = output_root / "launch_check_report.json"
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        volume.commit()
        return report


@app.function(
    image=image,
    volumes={FACTORY_MOUNT_ROOT: volume},
    timeout=600,
)
def finalize_factory_run(
    output_root_str: str,
    *,
    expected_shards: int | list[int] | None = None,
    require_all_shards_ok: bool = False,
    verify_images: bool = False,
) -> dict[str, Any]:
    """Merge all family-grouped outputs on Volume v2 `halo-runs` into consolidated JSONL & manifest (fail-closed)."""
    volume.reload()
    manifest = aggregate_family_outputs(
        Path(output_root_str),
        expected_shards=expected_shards,
        require_all_shards_ok=require_all_shards_ok,
        verify_images=verify_images,
    )
    volume.commit()
    return manifest


@app.local_entrypoint()
def main(
    num_families: int = 640,
    num_workers: int = 8,
    seed: int = 42,
    start_family_index: int = 0,
    max_families_per_shard: int = 0,
    run_id: str = "",
    cpu_proxy: bool = False,
    partition: str = "train",
    asset_manifest: str = DEFAULT_ASSET_MANIFEST,
    bundle_mode: str = "standard",
    output_mode: str = "",
    launch_check: bool = False,
    allow_procedural_fallback: bool = False,
    verify_images: bool = True,
) -> None:
    worker = PersistentBlenderWorker()
    if launch_check:
        resolved_run_id = run_id.strip() or time.strftime(f"v5_launch_check_{partition}_%Y%m%d_%H%M%S")
        plan = build_launch_check_plan(
            run_id=resolved_run_id,
            seed=seed,
            partition=partition,
            asset_manifest=asset_manifest,
            cpu_proxy=cpu_proxy,
            allow_procedural_fallback=allow_procedural_fallback,
        )
        report = worker.run_launch_check.remote(plan)
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        if not bool(report.get("passed", False)):
            raise SystemExit(1)
        return

    resolved_run_id = run_id.strip() or time.strftime(f"v5_{partition}_%Y%m%d_%H%M%S")
    shards = plan_family_shards(
        num_families=num_families,
        num_workers=num_workers,
        run_id=resolved_run_id,
        seed=seed,
        start_family_index=start_family_index,
        max_families_per_shard=max_families_per_shard if max_families_per_shard > 0 else None,
        cpu_proxy=cpu_proxy,
        partition=partition,
        asset_manifest=asset_manifest,
        bundle_mode=bundle_mode,
        output_mode=output_mode.strip() or None,
        allow_procedural_fallback=allow_procedural_fallback,
    )
    raw_results = list(worker.render_shard.map(shards, return_exceptions=True))
    shard_reports: list[dict[str, Any]] = []
    failed_shards: list[dict[str, Any]] = []
    for sh, res in zip(shards, raw_results, strict=True):
        if isinstance(res, BaseException):
            failed_shards.append({"shard_index": sh["shard_index"], "error": f"{type(res).__name__}: {res}"})
        elif not isinstance(res, dict) or str(res.get("status", "")).lower() != "ok":
            failed_shards.append({"shard_index": sh["shard_index"], "error": f"non_ok_shard_report:{res!r}"})
        else:
            shard_reports.append(res)

    if failed_shards:
        summary = {
            "run_id": resolved_run_id,
            "passed": False,
            "failed_shards": failed_shards,
            "shards": shard_reports,
            "manifest": None,
        }
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        raise SystemExit(1)

    manifest = finalize_factory_run.remote(
        shards[0]["output_root"],
        expected_shards=[int(sh["shard_index"]) for sh in shards],
        require_all_shards_ok=True,
        verify_images=verify_images,
    )
    n_rec = int(manifest.get("n_records", 0))
    n_cert = int(manifest.get("n_certificates", 0))
    passed = n_rec > 0 and n_cert == n_rec and not manifest.get("failed_shards")
    summary = {
        "run_id": resolved_run_id,
        "passed": passed,
        "failed_shards": [],
        "shards": shard_reports,
        "manifest": manifest,
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    if not passed:
        raise SystemExit(1)
