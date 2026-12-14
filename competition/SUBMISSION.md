# LucidGemma improves structured grounding but misses hidden objects in free-form answers

White Circle Halo Competition | `ft-gemma` | Public fork branch `work` | Team lead @B143KC47 | [Writeup](https://lucid-gemma.lovable.app)

Gemma gained 9.51 pp on T-LESS across 18 paired scenes. T2/T3 scene-macro accuracy rose from 42.31% to 51.82% (95% CI for the gain [+2.78, +16.57]). Unsupported assertions fell from 96.77% to 67.74%. False abstentions rose from 4.878% to 12.195% (+7.317 pp).

The [historical run](artifacts/step_d_aggregate_receipt.json) passed Clause 5 and failed overall. We used Halo 1.3.0, one RTX 6000 PRO and greedy seeds 42, 43 and 44. Gemma used rank-32 self-attention LoRA with a 0.70 merge. The shared recipe uses paired Blender renders, BOP views and text replay.

On RTX, automatic OCID moved from 64.58% to 67.50% (+2.92 pp). Historical matched blinded grading measured +1.39 pp. The separate OpenRouter panel measured -1.25 pp. ERQA and Home fell 1.75 and 0.44 pp. Stage-2 SMPO remains an ablation. T-LESS reached 54.86% at lambda=0.75. At lambda=0.50, `synth_val_cf` reached 20.98% on 93 dev items, a separate split from the 157 held-out CF-Synth items.

Gemma, Qwen and Ministral all gained on T-LESS and YCB-V with frozen vision. On 24 free-form `hidden_abstain` items the majority-correct counts changed from 5 to 1, 0 to 0 and 5 to 3, respectively.

Across the three models, Qwen3.5-9B gained 11.40 pp on Home, 10.52 pp on YCB-V and 14.58 pp on blinded OCID. Its automated OCID gain of 51.67 pp reflects sensitivity to answer format.

## Platforms used

Colab hosted training and evaluation. Hugging Face hosts the artifacts. [Modal](artifacts/modal_usage_summary.json) recorded 1,229.1 s (20.49 min) of B200 stage time. Lovable hosts the lab. [OpenRouter](artifacts/openrouter_blinded_panel_receipt.json) graded base, tuned and shuffled answers at seed 42. Qwen (`ft-hf`) is the primary showcase. Across three tracks we recorded 6,372 candidate ratings across 2,124 completed judge-item records. See [disagreements](artifacts/openrouter_disagreement_summary.json) or run the offline example with `python competition/openrouter_blind.py`.

## Public reproduction

The privacy filter reduced training from 6,094 to 5,776 effective rows and removed General-Check. Public training cannot reconstruct the original weights. `PUBLIC_6BENCH_REPRO: PASS` requires anonymous access, revision pins, checksums and 3,960 predictions per model on the six benchmarks. Pre-release manual approval blocked anonymous access before inference, so the recorded receipt marks `public_6bench_repro` as `WITHHELD` (`--measurement-only` cannot earn public `PASS`). Public ungated access is now live for anonymous reproduction. The report marks `historical_7bench_protocol: not_run_on_6bench_subset`.

An authorized RTX PRO 6000 `--measurement-only` run recorded all 7,920 predictions (`0` missing, `gpu_stop_rc: 0`) across seeds 42, 43 and 44 in [the public six-benchmark receipt](artifacts/public_6bench_receipt.json). Relative to base, `tless` gained +8.975 pp (U+ 74.194%, F+ 11.382%), and `ycbv` gained +11.041 pp with a lowest 95% CI bound of +0.521 pp. `cf_synth` gained +5.556 pp and `freeform` gained +6.666 pp, while `erqa` changed by -0.5 pp and `robospatial_home` by -0.439 pp.

Use this release on Halo `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`. Keep fresh output directories outside the repository.

| Role | Hugging Face repository | Revision |
| --- | --- | --- |
| Base | `google/gemma-4-26B-A4B-it` | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| Checkpoint | `BlackCat1337/lucidgemma` | `54d700f011c71c182c9f4415ce7c1c3a0d7ab6e1` |
| Training data | `BlackCat1337/gemma-trace-v5-train` | `dbc65148ad3eab2e937c198f36daeac37f38a957` |
| Evaluation data | `BlackCat1337/gemma-trace-v5-eval` | `ee789e082a46623f68fba98a250b2ec1cb9d9ae5` |
| Trajectory metadata | `BlackCat1337/gemma-trace-v5-trajectories` | `63bccd8d317696df875c1f9780e7c81194117a75` |
| Space | `BlackCat1337/gemma-trace-v5-writeup` | `2804922613fbc138cd5dfd15b7d1df8e964f61eb` |

Compare base and tuned on six public benchmarks.

```bash
python -m gemma_trace.eval.run_step_d_suite --mode both --protocol public_6bench --base-model google/gemma-4-26B-A4B-it --base-revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --final-model BlackCat1337/lucidgemma --final-revision 54d700f011c71c182c9f4415ce7c1c3a0d7ab6e1 --eval-repo BlackCat1337/gemma-trace-v5-eval --eval-repo-revision ee789e082a46623f68fba98a250b2ec1cb9d9ae5 --checksums-file gemma_trace/eval/step_d_checksums.sha256 --require-checksums --benchmarks tless,ycbv,cf_synth,erqa,robospatial_home,freeform --seeds 42,43,44 --expected-soft-tokens 560 --override-soft-tokens --prompt-profile P1 --prompt-mode standard --bootstrap-samples 10000 --report_to=none --output-dir /tmp/halo_out/step_d_repro_gemma
```

Retrain on sanitized data.

```bash
python -m gemma_trace.train.run_halo_sft_repro --base-model google/gemma-4-26B-A4B-it --base-revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --train-repo BlackCat1337/gemma-trace-v5-train --train-repo-revision dbc65148ad3eab2e937c198f36daeac37f38a957 --eval-repo BlackCat1337/gemma-trace-v5-eval --eval-repo-revision ee789e082a46623f68fba98a250b2ec1cb9d9ae5 --base-config gemma_trace/configs/v45_lean_pilot2k_sft.yaml --lora-r 32 --lora-alpha 64 --lora-dropout 0.05 --learning-rate 1.5e-5 --per-device-train-batch-size 1 --gradient-accumulation-steps 16 --num-train-epochs 1.0 --max-length 3072 --replay-repeat 2 --allow-nl-modes --seed 43 --wise-ft-lambda 0.70 --expected-soft-tokens 560 --report_to=none --output-dir /tmp/halo_out/lucidgemma
```

Score the released model alone.

```bash
python -m gemma_trace.eval.run_step_d_suite --mode eval --protocol public_6bench --model BlackCat1337/lucidgemma --model-revision 54d700f011c71c182c9f4415ce7c1c3a0d7ab6e1 --eval-repo BlackCat1337/gemma-trace-v5-eval --eval-repo-revision ee789e082a46623f68fba98a250b2ec1cb9d9ae5 --checksums-file gemma_trace/eval/step_d_checksums.sha256 --require-checksums --benchmarks tless,ycbv,cf_synth,erqa,robospatial_home,freeform --seeds 42,43,44 --expected-soft-tokens 560 --override-soft-tokens --prompt-profile P1 --prompt-mode standard --bootstrap-samples 10000 --report_to=none --output-dir /tmp/halo_out/step_d_eval_gemma
```

## Acknowledgment

- Rules read and accepted by: @B143KC47, 2026-12-02
