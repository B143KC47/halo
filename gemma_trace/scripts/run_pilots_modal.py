#!/usr/bin/env python3
"""Run Day-1 Preflight + Pilots P0, P1, P2, P3 (peak VRAM), P4 (merge/reload/eval) on Modal B200.

Prerequisites:
  modal setup
  modal secret create huggingface-secret HF_TOKEN=<hf_token>

Usage (from halo-private root):
  modal run gemma_trace/scripts/run_pilots_modal.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal
from PIL import Image

app = modal.App("gemma-trace-day1-pilots")

_base_image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12' 'whitehalo==1.3.0'")
    .env(
        {
            "PYTHONPATH": "/workspace",
            "HALO_IN_CONTAINER": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
)

# Modal mounts the entry script to /root/run_pilots_modal.py in the remote worker; resolve local repo path only locally!
if modal.is_local():
    TRACE_DIR = Path(__file__).resolve().parents[1]
    image = _base_image.add_local_dir(str(TRACE_DIR), remote_path="/workspace/gemma_trace")
else:
    TRACE_DIR = Path("/workspace/gemma_trace")
    image = _base_image

volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _query_gpu_mem_mb() -> tuple[int, int] | None:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    first = proc.stdout.strip().splitlines()[0]
    used_s, total_s = [x.strip() for x in first.split(",")[:2]]
    return int(used_s), int(total_s)


def _run_with_vram_monitor(cmd: list[str], cwd: str = "/workspace") -> dict[str, object]:
    """Run a subprocess streaming stdout/stderr live while sampling peak GPU VRAM every 1s."""
    t0 = time.perf_counter()
    sys.stdout.write(f"\n>>> RUN ({cwd}): {' '.join(cmd)}\n")
    sys.stdout.flush()

    stop_evt = threading.Event()
    peak_used_mb = 0
    total_mb = 0

    def _poll() -> None:
        nonlocal peak_used_mb, total_mb
        while not stop_evt.is_set():
            snap = _query_gpu_mem_mb()
            if snap is not None:
                u, tot = snap
                if u > peak_used_mb:
                    peak_used_mb = u
                if tot > total_mb:
                    total_mb = tot
            stop_evt.wait(1.0)

    mon = threading.Thread(target=_poll, daemon=True)
    mon.start()
    try:
        proc = subprocess.run(cmd, cwd=cwd, check=False)
    finally:
        stop_evt.set()
        mon.join(timeout=2.0)

    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}, {dt:.1f}s): {' '.join(cmd)}")
    return {
        "seconds": round(dt, 1),
        "peak_vram_mb": peak_used_mb,
        "total_vram_mb": total_mb,
        "peak_vram_pct": round(100.0 * peak_used_mb / total_mb, 2) if total_mb > 0 else None,
    }


def _write_mini_eval_fixture(fixture_dir: Path) -> Path:
    """Create a 2-image upright JPEG fixture to smoke-test eval_trace.py end-to-end on the merged checkpoint."""
    fixture_dir.mkdir(parents=True, exist_ok=True)
    img_path = fixture_dir / "smoke_0.jpg"
    Image.new("RGB", (672, 480), (200, 80, 60)).save(img_path, format="JPEG", quality=92)
    jsonl_path = fixture_dir / "smoke_eval.jsonl"
    row = {
        "id": "smoke_0",
        "images": ["smoke_0.jpg"],
        "question": (
            "In this smoke-test image (camera frame), is the scene clear? "
            "Respond strictly as `Frame: <subject|camera|world> | Evidence: <clear|blocked>\\nAnswer: (<X>)`.\n"
            "(A) Clear  (B) Blocked  (C) Cannot be determined  (D) Neither"
        ),
        "answer": "A",
        "probe_type": "general",
        "abstention_option": "C",
        "is_unanswerable": False,
    }
    jsonl_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return jsonl_path


@app.function(
    image=image,
    gpu="B200",
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def run_day1_pilots(skip_p2: bool = False) -> dict[str, object]:
    run_id = time.strftime("b200_%Y%m%d_%H%M%S")
    run_ckpt_root = Path(f"/mnt/halo/checkpoints/day1_pilots/{run_id}")
    run_report_dir = Path(f"/mnt/halo/reports/day1_pilots/{run_id}")
    for d in (
        Path("/mnt/halo/hf"),
        Path("/mnt/halo/hf/datasets"),
        Path("/mnt/halo/tmp"),
        Path("/mnt/halo/data/pilots"),
        run_ckpt_root,
        run_report_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)

    os.chdir("/workspace")
    report: dict[str, object] = {"run_id": run_id, "hardware": "B200", "status": "running", "stages": {}}
    report_path = run_report_dir / "summary.json"

    def _persist() -> None:
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        volume.commit()

    try:
        # 1. Bake pinned 560-token Gemma 4 local snapshot on container NVMe /tmp (0-byte symlinks into /mnt/halo/hf)
        model_560 = Path("/tmp/gemma-4-26B-A4B-it-560")
        prep_json = run_report_dir / "01_prepare_560.json"
        stats = _run_with_vram_monitor(
            [
                "python",
                "gemma_trace/scripts/prepare_model_560.py",
                "--output-dir",
                str(model_560),
                "--max-soft-tokens",
                "560",
                "--output-json",
                str(prep_json),
            ]
        )
        report["stages"]["prepare_560"] = {**stats, "manifest": json.loads(prep_json.read_text(encoding="utf-8"))}
        _persist()  # Persist 50GB HF cache immediately!

        # 2. Build P0 / P1 / P2 mechanical smoke datasets & verify exact ΔL == 0 tokenizer parity
        data_json = run_report_dir / "02_build_pilots.json"
        stats = _run_with_vram_monitor(
            [
                "python",
                "gemma_trace/scripts/build_pilot_dataset.py",
                "--output-root",
                "/mnt/halo/data/pilots",
                "--tokenizer-json",
                str(model_560 / "tokenizer.json"),
                "--output-json",
                str(data_json),
            ]
        )
        report["stages"]["build_pilots"] = {**stats, "summary": json.loads(data_json.read_text(encoding="utf-8"))}
        _persist()

        # 3. Fast (~15s) Halo 1.3.0 container preflight BEFORE loading 26B weights
        pre_json = run_report_dir / "03_preflight.json"
        stats = _run_with_vram_monitor(
            [
                "python",
                "gemma_trace/scripts/preflight_halo_container.py",
                "--model-dir",
                str(model_560),
                "--data-root",
                "/mnt/halo/data/pilots",
                "--output-json",
                str(pre_json),
            ]
        )
        report["stages"]["preflight"] = {**stats, "result": json.loads(pre_json.read_text(encoding="utf-8"))}
        _persist()

        # 4. Pilot P0: 1-img VLM LoRA SFT (20 steps into fresh attempt dir)
        p0_out = run_ckpt_root / "pilot_p0_sft_1img"
        stats = _run_with_vram_monitor(
            [
                "halo",
                "launch",
                "sft",
                "gemma_trace/configs/pilot_p0_sft_1img.yaml",
                "-n",
                "1",
                "--",
                f"--output_dir={p0_out}",
            ]
        )
        p0_chk_json = run_report_dir / "04_p0_adapter_check.json"
        _run_with_vram_monitor(
            [
                "python",
                "gemma_trace/scripts/verify_pilot_artifacts.py",
                "adapter-check",
                "--adapter-dir",
                str(p0_out),
                "--expected-step",
                "20",
                "--base-dir",
                str(model_560),
                "--require-trained",
                "--output-json",
                str(p0_chk_json),
            ]
        )
        report["stages"]["P0_sft_1img"] = {**stats, "check": json.loads(p0_chk_json.read_text(encoding="utf-8"))}
        _persist()

        # 5. Pilot P1: mixed 1-img + 2-img + text/literal-tool replay SFT (20 steps, batch_size=2)
        p1_out = run_ckpt_root / "pilot_p1_sft_mixed"
        stats = _run_with_vram_monitor(
            [
                "halo",
                "launch",
                "sft",
                "gemma_trace/configs/pilot_p1_sft_mixed.yaml",
                "-n",
                "1",
                "--",
                f"--output_dir={p1_out}",
            ]
        )
        p1_ckpt = p1_out / "checkpoint-20"
        p1_chk_json = run_report_dir / "05_p1_adapter_check.json"
        _run_with_vram_monitor(
            [
                "python",
                "gemma_trace/scripts/verify_pilot_artifacts.py",
                "adapter-check",
                "--adapter-dir",
                str(p1_ckpt),
                "--expected-step",
                "20",
                "--base-dir",
                str(model_560),
                "--require-trained",
                "--output-json",
                str(p1_chk_json),
            ]
        )
        report["stages"]["P1_sft_mixed"] = {**stats, "check": json.loads(p1_chk_json.read_text(encoding="utf-8"))}
        _persist()

        # 6. Pilot P4: Streaming merge Stage-1 -> verify frozen vision manifest -> verify PEFT vs merged reload parity
        p1_merged = Path("/tmp/pilot_p1_merged")
        if p1_merged.exists():
            shutil.rmtree(p1_merged)
        merge_stats = _run_with_vram_monitor(
            [
                "python",
                "scripts/after_training/merge_peft_adapters.py",
                "--adapter_dir",
                str(p1_ckpt),
                "--output_dir",
                str(p1_merged),
                "--streaming",
            ]
        )
        shutil.copy2(model_560 / "processor_config.json", p1_merged / "processor_config.json")

        vh_json = run_report_dir / "06_p4_vision_hash.json"
        _run_with_vram_monitor(
            [
                "python",
                "gemma_trace/scripts/verify_pilot_artifacts.py",
                "vision-hash",
                "--base-dir",
                str(model_560),
                "--merged-dir",
                str(p1_merged),
                "--output-json",
                str(vh_json),
            ]
        )
        rp_json = run_report_dir / "07_p4_reload_parity.json"
        _run_with_vram_monitor(
            [
                "python",
                "gemma_trace/scripts/verify_pilot_artifacts.py",
                "reload-parity",
                "--base-dir",
                str(model_560),
                "--adapter-dir",
                str(p1_ckpt),
                "--merged-dir",
                str(p1_merged),
                "--output-json",
                str(rp_json),
            ]
        )
        # Smoke-test zero-dependency eval_trace.py on the merged 560-token checkpoint
        mini_jsonl = _write_mini_eval_fixture(Path("/tmp/smoke_eval_fixture"))
        eval_json = run_report_dir / "08_p4_eval_smoke.json"
        _run_with_vram_monitor(
            [
                "python",
                "gemma_trace/eval/eval_trace.py",
                "--model",
                str(p1_merged),
                "--processor",
                str(p1_merged),
                "--expected-soft-tokens",
                "560",
                "--custom-eval-jsonl",
                str(mini_jsonl),
                "--run-blind",
                "--output-json",
                str(eval_json),
            ]
        )
        report["stages"]["P4_merge_reload_eval"] = {
            "merge": merge_stats,
            "vision_hash": json.loads(vh_json.read_text(encoding="utf-8")),
            "reload_parity": json.loads(rp_json.read_text(encoding="utf-8")),
            "eval_smoke": json.loads(eval_json.read_text(encoding="utf-8"))["per_seed_metrics"],
        }
        _persist()

        # 7. Pilot P2: Stage-1 merged -> Stage-2 reference-free VLM SMPO (20 steps, chosen_sft_ratio: 1.0)
        if not skip_p2:
            p2_out = run_ckpt_root / "pilot_p2_smpo_vlm"
            stats = _run_with_vram_monitor(
                [
                    "halo",
                    "launch",
                    "smpo",
                    "gemma_trace/configs/pilot_p2_smpo_vlm.yaml",
                    "-n",
                    "1",
                    "--",
                    f"--output_dir={p2_out}",
                ]
            )
            p2_ckpt = p2_out / "checkpoint-20"
            p2_chk_json = run_report_dir / "09_p2_adapter_check.json"
            _run_with_vram_monitor(
                [
                    "python",
                    "gemma_trace/scripts/verify_pilot_artifacts.py",
                    "adapter-check",
                    "--adapter-dir",
                    str(p2_ckpt),
                    "--expected-step",
                    "20",
                    "--base-dir",
                    str(p1_merged),
                    "--require-trained",
                    "--output-json",
                    str(p2_chk_json),
                ]
            )
            # Also prove Stage-2 adapter merges cleanly while /tmp/pilot_p1_merged is live
            p2_merged = Path("/tmp/pilot_p2_merged")
            if p2_merged.exists():
                shutil.rmtree(p2_merged)
            p2_merge_stats = _run_with_vram_monitor(
                [
                    "python",
                    "scripts/after_training/merge_peft_adapters.py",
                    "--adapter_dir",
                    str(p2_ckpt),
                    "--output_dir",
                    str(p2_merged),
                    "--streaming",
                ]
            )
            shutil.copy2(model_560 / "processor_config.json", p2_merged / "processor_config.json")
            p2_vh_json = run_report_dir / "10_p2_vision_hash.json"
            _run_with_vram_monitor(
                [
                    "python",
                    "gemma_trace/scripts/verify_pilot_artifacts.py",
                    "vision-hash",
                    "--base-dir",
                    str(model_560),
                    "--merged-dir",
                    str(p2_merged),
                    "--output-json",
                    str(p2_vh_json),
                ]
            )
            report["stages"]["P2_smpo_vlm"] = {
                **stats,
                "check": json.loads(p2_chk_json.read_text(encoding="utf-8")),
                "merge_check": p2_merge_stats,
                "vision_hash": json.loads(p2_vh_json.read_text(encoding="utf-8")),
            }
            _persist()

        # 8. Record explicit P3 peak VRAM summary across all training stages
        peak_pcts = [
            st["peak_vram_pct"]
            for name, st in report["stages"].items()
            if name in ("P0_sft_1img", "P1_sft_mixed", "P2_smpo_vlm") and st.get("peak_vram_pct") is not None
        ]
        report["P3_vram_summary"] = {
            "max_training_vram_pct": max(peak_pcts) if peak_pcts else None,
            "under_85pct_target": (max(peak_pcts) <= 85.0) if peak_pcts else None,
        }
        report["status"] = "passed"
        _persist()
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        _persist()
        raise
    return report


@app.local_entrypoint()
def main(skip_p2: bool = False) -> None:
    res = run_day1_pilots.remote(skip_p2=skip_p2)
    sys.stdout.write(json.dumps(res, indent=2) + "\n")
