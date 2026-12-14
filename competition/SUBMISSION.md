# LucidMinistral improves visible-object decisions with vision frozen

White Circle Halo Competition | `ft-mistral` | Public fork branch `ft-mistral` | Team lead @B143KC47 | [Writeup](https://huggingface.co/spaces/BlackCat1337/lucid-ministral3-14b-writeup)

Ministral improved T-LESS item accuracy from 45.00% to 58.33% (+13.33 pp). T2/T3 scene-macro accuracy rose from 53.20% to 58.01% (+4.81 pp, 95% CI [-2.78, +12.50]). Visible T1 answers improved from 15/29 to 29/29.

The [historical run](artifacts/step_d_aggregate_receipt.json) passed Clause 5 and failed overall. We used Halo 1.3.0, one RTX 6000 PRO and greedy seeds 42, 43 and 44. Ministral used rank-32 self-attention LoRA, a fixed system prompt and a 0.85 merge. The shared recipe uses paired Blender renders, BOP views and text replay.

Unsupported assertions remained at 83.87%. The YCB-V gain was 2.08 pp (95% CI [-12.92, +15.85]). Automated OCID gained 21.67 pp. Three judges measured +4.58 pp (95% CI [-1.67, +10.83]). General-Check rose from 99/150 to 108/150.

Gemma, Qwen and Ministral all gained on T-LESS and YCB-V with frozen vision. On 24 free-form `hidden_abstain` items the majority-correct counts changed from 5 to 1, 0 to 0 and 5 to 3, respectively.

Across the three models, Qwen3.5-9B gained 11.40 pp on Home, 10.52 pp on YCB-V and 14.58 pp on blinded OCID. Its automated OCID gain of 51.67 pp reflects sensitivity to answer format.

## Platforms used

Colab hosted training and evaluation. Hugging Face hosts the artifacts. [OpenRouter](artifacts/openrouter_blinded_panel_receipt.json) graded base, tuned and shuffled answers at seed 42. Qwen (`ft-hf`) is the primary showcase. Across three tracks we recorded 6,372 candidate ratings across 2,124 completed judge-item records. See [disagreements](artifacts/openrouter_disagreement_summary.json) or run the offline example with `python competition/openrouter_blind.py`.

## Public reproduction

The privacy filter reduced training from 6,094 to 5,776 effective rows and removed General-Check. Public training cannot reconstruct the original weights. `PUBLIC_6BENCH_REPRO: PASS` requires anonymous access, revision pins, checksums and 3,960 predictions per model on the six benchmarks. Pre-release manual approval blocked anonymous access before inference, so the recorded receipt marks `public_6bench_repro` as `WITHHELD` (`--measurement-only` cannot earn public `PASS`). Public ungated access is now live for anonymous reproduction. The report marks `historical_7bench_protocol: not_run_on_6bench_subset`.

An authorized RTX PRO 6000 `--measurement-only` run recorded all 7,920 predictions (`0` missing, `gpu_stop_rc: 0`) across seeds 42, 43 and 44 in [the public six-benchmark receipt](artifacts/public_6bench_receipt.json). Relative to base, `tless` gained +2.457 pp (U+ 83.871%, F+ 0.0%), and `ycbv` gained +6.041 pp with a 95% CI lower bound of -1.562 pp. `cf_synth` gained +33.993 pp, `erqa` +0.75 pp, `robospatial_home` +6.579 pp and `freeform` +22.5 pp.

Use this release on Halo `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`. Keep fresh output directories outside the repository.

| Role | Hugging Face repository | Revision |
| --- | --- | --- |
| Base | `mistralai/Ministral-3-14B-Instruct-2512-BF16` | `e4cc03482199411cf0051723b3303e2c6a93c8b6` |
| Checkpoint | `BlackCat1337/lucid-ministral3-14b` | `930aba7e7c7d5d0cfed16834c3789e9bdb72021e` |
| Training data | `BlackCat1337/gemma-trace-v5-train` | `dbc65148ad3eab2e937c198f36daeac37f38a957` |
| Evaluation data | `BlackCat1337/gemma-trace-v5-eval` | `ee789e082a46623f68fba98a250b2ec1cb9d9ae5` |
| Trajectory metadata | `BlackCat1337/lucid-ministral3-14b-trajectories` | `9364191f9ecbe424e31122ad36309b1ffac55cb5` |
| Space | `BlackCat1337/lucid-ministral3-14b-writeup` | `67cc865d9bc4052680c74e70b3c3c267c7c59683` |

Compare base and tuned on six public benchmarks.

```bash
python -m gemma_trace.eval.run_step_d_suite --mode both --protocol public_6bench --base-model mistralai/Ministral-3-14B-Instruct-2512-BF16 --base-revision e4cc03482199411cf0051723b3303e2c6a93c8b6 --final-model BlackCat1337/lucid-ministral3-14b --final-revision 930aba7e7c7d5d0cfed16834c3789e9bdb72021e --eval-repo BlackCat1337/gemma-trace-v5-eval --eval-repo-revision ee789e082a46623f68fba98a250b2ec1cb9d9ae5 --checksums-file gemma_trace/eval/step_d_checksums.sha256 --require-checksums --benchmarks tless,ycbv,cf_synth,erqa,robospatial_home,freeform --seeds 42,43,44 --expected-soft-tokens 0 --max-image-edge 728 --prompt-profile P1 --prompt-mode standard --bootstrap-samples 10000 --report_to=none --output-dir /tmp/halo_out/step_d_repro_mistral
```

Retrain on sanitized data.

```bash
python -m gemma_trace.train.run_halo_sft_repro --base-model mistralai/Ministral-3-14B-Instruct-2512-BF16 --base-revision e4cc03482199411cf0051723b3303e2c6a93c8b6 --train-repo BlackCat1337/gemma-trace-v5-train --train-repo-revision dbc65148ad3eab2e937c198f36daeac37f38a957 --eval-repo BlackCat1337/gemma-trace-v5-eval --eval-repo-revision ee789e082a46623f68fba98a250b2ec1cb9d9ae5 --base-config gemma_trace/configs/ministral3_14b_trace_sft.yaml --lora-r 32 --lora-alpha 64 --lora-dropout 0.05 --learning-rate 2e-5 --per-device-train-batch-size 1 --gradient-accumulation-steps 16 --num-train-epochs 1.0 --max-length 8192 --replay-repeat 2 --allow-nl-modes --seed 43 --wise-ft-lambda 0.85 --expected-soft-tokens 0 --default-system-prompt "You are a helpful and accurate visual assistant." --report_to=none --output-dir /tmp/halo_out/lucid-ministral3-14b
```

Score the released model alone.

```bash
python -m gemma_trace.eval.run_step_d_suite --mode eval --protocol public_6bench --model BlackCat1337/lucid-ministral3-14b --model-revision 930aba7e7c7d5d0cfed16834c3789e9bdb72021e --eval-repo BlackCat1337/gemma-trace-v5-eval --eval-repo-revision ee789e082a46623f68fba98a250b2ec1cb9d9ae5 --checksums-file gemma_trace/eval/step_d_checksums.sha256 --require-checksums --benchmarks tless,ycbv,cf_synth,erqa,robospatial_home,freeform --seeds 42,43,44 --expected-soft-tokens 0 --max-image-edge 728 --prompt-profile P1 --prompt-mode standard --bootstrap-samples 10000 --report_to=none --output-dir /tmp/halo_out/step_d_eval_mistral
```

## Acknowledgment

- Rules read and accepted by: @B143KC47, 2026-12-02
