#!/usr/bin/env python3
"""Submit Day-1 Preflight + Pilots P0/P1/P2/P3(VRAM)/P4 on Hugging Face Jobs (1x H200 or RTX PRO 6000).

Prerequisites:
  - Logged-in HF token with job.write + repo.write permissions (`hf auth login`)
  - Private bucket created: `hf buckets create halo-runs --private`

Usage:
  python gemma_trace/scripts/run_pilots_hf.py --user BlackCat1337 [--flavor h200] [--namespace ORG] [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

FLAVOR_TO_IMAGE: dict[str, str] = {
    "h200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "rtx-pro-6000": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}


def build_remote_shell(output_root: str, *, run_id: str, flavor: str) -> str:
    ckpt_root = f"{output_root}/checkpoints/day1_pilots/{run_id}"
    rep_dir = f"{output_root}/reports/day1_pilots/{run_id}"
    return (
        "set -euo pipefail\n"
        f"mkdir -p {output_root}/hf {output_root}/data/pilots {ckpt_root} {rep_dir}\n"
        "rm -rf /workspace/gemma_trace && cp -r /trace_mount /workspace/gemma_trace\n"
        "MODEL_560=/tmp/gemma-4-26B-A4B-it-560\n"
        "P1_MERGED=/tmp/pilot_p1_merged\n"
        "P2_MERGED=/tmp/pilot_p2_merged\n"
        "VRAM_LOG=/tmp/vram_samples.csv\n"
        '(while true; do nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv,noheader,nounits >> "$VRAM_LOG" 2>/dev/null || true; sleep 2; done) &\n'
        "VRAM_PID=$!\n"
        "trap 'kill $VRAM_PID 2>/dev/null || true' EXIT\n"
        f'python gemma_trace/scripts/prepare_model_560.py --output-dir "$MODEL_560" --max-soft-tokens 560 --output-json {rep_dir}/01_prepare_560.json\n'
        f'python gemma_trace/scripts/build_pilot_dataset.py --output-root {output_root}/data/pilots --tokenizer-json "$MODEL_560/tokenizer.json" --output-json {rep_dir}/02_build_pilots.json\n'
        f"sed -i 's|/mnt/halo|{output_root}|g' gemma_trace/configs/pilot_p0_sft_1img.yaml gemma_trace/configs/pilot_p1_sft_mixed.yaml gemma_trace/configs/pilot_p2_smpo_vlm.yaml\n"
        f'python gemma_trace/scripts/preflight_halo_container.py --model-dir "$MODEL_560" --data-root {output_root}/data/pilots --output-json {rep_dir}/03_preflight.json\n'
        f"halo launch sft gemma_trace/configs/pilot_p0_sft_1img.yaml -n 1 -- --output_dir={ckpt_root}/pilot_p0_sft_1img\n"
        f'python gemma_trace/scripts/verify_pilot_artifacts.py adapter-check --adapter-dir {ckpt_root}/pilot_p0_sft_1img --expected-step 20 --base-dir "$MODEL_560" --require-trained --output-json {rep_dir}/04_p0_adapter_check.json\n'
        f"halo launch sft gemma_trace/configs/pilot_p1_sft_mixed.yaml -n 1 -- --output_dir={ckpt_root}/pilot_p1_sft_mixed\n"
        f"P1_CKPT={ckpt_root}/pilot_p1_sft_mixed/checkpoint-20\n"
        f'python gemma_trace/scripts/verify_pilot_artifacts.py adapter-check --adapter-dir "$P1_CKPT" --expected-step 20 --base-dir "$MODEL_560" --require-trained --output-json {rep_dir}/05_p1_adapter_check.json\n'
        'rm -rf "$P1_MERGED" && python scripts/after_training/merge_peft_adapters.py --adapter_dir "$P1_CKPT" --output_dir "$P1_MERGED" --streaming\n'
        'cp "$MODEL_560/processor_config.json" "$P1_MERGED/processor_config.json"\n'
        f'python gemma_trace/scripts/verify_pilot_artifacts.py vision-hash --base-dir "$MODEL_560" --merged-dir "$P1_MERGED" --output-json {rep_dir}/06_p4_vision_hash.json\n'
        f'python gemma_trace/scripts/verify_pilot_artifacts.py reload-parity --base-dir "$MODEL_560" --adapter-dir "$P1_CKPT" --merged-dir "$P1_MERGED" --output-json {rep_dir}/07_p4_reload_parity.json\n'
        f"halo launch smpo gemma_trace/configs/pilot_p2_smpo_vlm.yaml -n 1 -- --output_dir={ckpt_root}/pilot_p2_smpo_vlm\n"
        f"P2_CKPT={ckpt_root}/pilot_p2_smpo_vlm/checkpoint-20\n"
        f'python gemma_trace/scripts/verify_pilot_artifacts.py adapter-check --adapter-dir "$P2_CKPT" --expected-step 20 --base-dir "$P1_MERGED" --require-trained --output-json {rep_dir}/08_p2_adapter_check.json\n'
        'rm -rf "$P2_MERGED" && python scripts/after_training/merge_peft_adapters.py --adapter_dir "$P2_CKPT" --output_dir "$P2_MERGED" --streaming\n'
        'cp "$MODEL_560/processor_config.json" "$P2_MERGED/processor_config.json"\n'
        f'python gemma_trace/scripts/verify_pilot_artifacts.py vision-hash --base-dir "$MODEL_560" --merged-dir "$P2_MERGED" --output-json {rep_dir}/09_p2_vision_hash.json\n'
        f'cp "$VRAM_LOG" {rep_dir}/vram_samples.csv\n'
        f'python -c \'import csv,json; rows=list(csv.reader(open("/tmp/vram_samples.csv"))); used=[int(r[1]) for r in rows if len(r)>=3]; tot=max(int(r[2]) for r in rows if len(r)>=3); peak=max(used); pct=round(100*peak/tot,2); out={{"flavor":"{flavor}","peak_vram_mb":peak,"total_vram_mb":tot,"peak_vram_pct":pct,"under_85pct_target":pct<=85.0}}; open("{rep_dir}/10_p3_vram_summary.json","w").write(json.dumps(out,indent=2)+"\\n"); print(json.dumps(out))\'\n'
        f"echo 'DAY1_HF_PILOTS_COMPLETED flavor={flavor} run_id={run_id}'\n"
    )


def _resolve_hf_env(use_cached_token: bool) -> dict[str, str]:
    env = dict(os.environ)
    if use_cached_token or not env.get("HF_TOKEN"):
        cached = Path.home() / ".cache" / "huggingface" / "token"
        if cached.exists():
            tok = cached.read_text(encoding="utf-8").strip()
            if tok:
                env["HF_TOKEN"] = tok
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="Submit Day-1 P0-P4 pilots to Hugging Face Jobs.")
    parser.add_argument("--user", required=True, help="HF username owning the halo-runs bucket.")
    parser.add_argument("--bucket", default="halo-runs")
    parser.add_argument("--flavor", default="h200", choices=sorted(FLAVOR_TO_IMAGE))
    parser.add_argument("--namespace", default=None, help="Optional HF org namespace for billing credits.")
    parser.add_argument("--timeout", default="2h")
    parser.add_argument(
        "--use-cached-token",
        action="store_true",
        help="Prefer ~/.cache/huggingface/token (e.g. from `hf auth login`) over an older HF_TOKEN env var.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    env = _resolve_hf_env(args.use_cached_token)
    if not env.get("HF_TOKEN") and not args.dry_run:
        raise RuntimeError("No HF_TOKEN available. Run `hf auth login` or export a write+job.write HF_TOKEN.")

    run_id = time.strftime(f"{args.flavor}_%Y%m%d_%H%M%S")
    image = FLAVOR_TO_IMAGE[args.flavor]
    remote_cmd = build_remote_shell("/outputs", run_id=run_id, flavor=args.flavor)
    cmd = [
        "hf",
        "jobs",
        "run",
        "--dry-run" if args.dry_run else "--detach",
        "--name",
        f"gemma-trace-day1-pilots-{args.flavor}",
        "--flavor",
        args.flavor,
        "--timeout",
        args.timeout,
        "--secrets",
        "HF_TOKEN",
        "-e",
        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
        "-e",
        "HF_HOME=/outputs/hf",
        "-e",
        "HF_DATASETS_CACHE=/outputs/hf/datasets",
        "-v",
        "./gemma_trace:/trace_mount:ro",
        "-v",
        f"hf://buckets/{args.user}/{args.bucket}:/outputs",
    ]
    if args.namespace:
        cmd.extend(["--namespace", args.namespace])
    cmd.extend([image, "--", "bash", "-lc", remote_cmd])

    sys.stdout.write("Running: " + " ".join(cmd[:18]) + f" ... [image={image}, run_id={run_id}]\n")
    sys.stdout.flush()
    subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
