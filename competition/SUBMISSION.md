# LucidQwen transfers spatial grounding across YCB-V and RoboSpatial-Home with vision frozen

White Circle Halo Competition | `ft-hf` | Public fork branch `ft-hf-qwen` | Team lead @B143KC47 | [Writeup](https://huggingface.co/spaces/BlackCat1337/lucid-qwen35-9b-writeup)

Qwen3.5-9B gained 10.52 pp on held-out YCB-V across 12 scenes. T2/T3 scene-macro accuracy rose from 62.29% to 72.81% (95% CI for the gain [+0.52, +22.74]). RoboSpatial-Home gained 11.40 pp. A blinded OpenRouter panel measured a 14.58 pp OCID gain (95% CI [+8.75, +20.83]).

The [historical run](artifacts/step_d_aggregate_receipt.json) passed Clause 5 and failed overall. We used Halo 1.3.0, one RTX 6000 PRO and greedy seeds 42, 43 and 44. Qwen adapted self-attention and GatedDeltaNet linear attention with rank-32 LoRA at full merge. The shared recipe uses paired Blender renders, BOP views and text replay.

Automated OCID gained 51.67 pp. The majority accepted 90 base answers that matching rejected. The float32 PEFT sweep reached 61.49% on T-LESS. The merged bf16 model scored 58.87%, with 77.42% unsupported assertions on eligible items. General-Check rose from 111/150 to 116/150.

Qwen is our primary OpenRouter example. Its structured gains left free-form `hidden_abstain` unchanged at 0/24. Gemma fell from 5 to 1 and Ministral from 5 to 3. All three models improved T-LESS and YCB-V point estimates.

## Platforms used

Colab hosted training and evaluation. Hugging Face hosts the artifacts. [OpenRouter](artifacts/openrouter_blinded_panel_receipt.json) graded base, tuned and shuffled answers at seed 42. Qwen (`ft-hf`) is the primary showcase. Across three tracks we recorded 6,372 candidate ratings across 2,124 completed judge-item records. See [disagreements](artifacts/openrouter_disagreement_summary.json) or run the offline example with `python competition/openrouter_blind.py`.

## Public reproduction

The privacy filter reduced training from 6,094 to 5,776 effective rows and removed General-Check. Public training cannot reconstruct the original weights. `PUBLIC_6BENCH_REPRO: PASS` requires anonymous access, revision pins, checksums and 3,960 predictions per model on the six benchmarks. A [CPU rehearsal](artifacts/public_train_rehearsal.json) assembled 5,776 rows. The split checker flagged 22 shared four-word phrases on synthetic development data. We found no exact question or pixel matches across the six evaluation sets. Pre-release manual approval blocked anonymous access before inference, so the recorded receipt marks `public_6bench_repro` as `WITHHELD` (`--measurement-only` cannot earn public `PASS`). Public ungated access is now live for anonymous reproduction. The report marks `historical_7bench_protocol: not_run_on_6bench_subset`.

An authorized RTX PRO 6000 `--measurement-only` run recorded all 7,920 predictions (`0` missing, `gpu_stop_rc: 0`) across seeds 42, 43 and 44 in [the public six-benchmark receipt](artifacts/public_6bench_receipt.json). Relative to base, `tless` gained +3.419 pp (U+ 77.419%, F+ 0.0%), and `ycbv` gained +12.083 pp with a 95% CI of +1.562 to +25.521 pp. `cf_synth` gained +52.5 pp, `erqa` +2.25 pp, `robospatial_home` +9.649 pp and `freeform` +54.583 pp.

Use this release on Halo `e4048dd7cbbfbc71dacf58281fa0f9063675af9f`. Keep fresh output directories outside the repository.

| Role | Hugging Face repository | Revision |
| --- | --- | --- |
| Base | `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| Checkpoint | `BlackCat1337/lucid-qwen35-9b` | `d0b6059f9c6eed3768916658e256a3693d231c6f` |
| Training data | `BlackCat1337/gemma-trace-v5-train` | `dbc65148ad3eab2e937c198f36daeac37f38a957` |
| Evaluation data | `BlackCat1337/gemma-trace-v5-eval` | `ee789e082a46623f68fba98a250b2ec1cb9d9ae5` |
| Trajectory metadata | `BlackCat1337/lucid-qwen35-9b-trajectories` | `7da97a514b5b14055689e1f4b52d18d95f98b07c` |
| Space | `BlackCat1337/lucid-qwen35-9b-writeup` | `270d50149a2dbfdc7317212897d14793c9454403` |

Compare base and tuned on six public benchmarks.

```bash
python -m gemma_trace.eval.run_step_d_suite --mode both --protocol public_6bench --base-model Qwen/Qwen3.5-9B --base-revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --final-model BlackCat1337/lucid-qwen35-9b --final-revision d0b6059f9c6eed3768916658e256a3693d231c6f --eval-repo BlackCat1337/gemma-trace-v5-eval --eval-repo-revision ee789e082a46623f68fba98a250b2ec1cb9d9ae5 --checksums-file gemma_trace/eval/step_d_checksums.sha256 --require-checksums --benchmarks tless,ycbv,cf_synth,erqa,robospatial_home,freeform --seeds 42,43,44 --expected-soft-tokens 0 --max-image-pixels 589824 --prompt-profile P1 --prompt-mode standard --bootstrap-samples 10000 --report_to=none --output-dir /tmp/halo_out/step_d_repro_qwen
```

### Public training ablation

The [public training study](artifacts/public_qwen_candidate.json) used the 5,776-row recipe below for one epoch on an RTX PRO 6000. Training reached step 361. The initial export stopped when a model card example failed a privacy check. We sanitized that example and merged the saved adapter without retraining. All 333 frozen vision tensors matched the base. Only the 104 targeted attention projections changed among 775 tensors.

| Candidate vs. base | Observed | Required |
| --- | ---: | ---: |
| YCB-V | +12.083 pp | at least +8 pp |
| Lowest YCB-V 95% CI lower bound | +0.521 pp | above 0 |
| RoboSpatial-Home | +7.895 pp | at least +8 pp |
| Blinded OCID | +14.167 pp | at least +10 pp |
| Blinded OCID 95% CI lower bound | +7.083 pp | above 0 |
| T-LESS U+ | 77.419% | at most 77.42% |
| T-LESS F+ | 0.000% | at most 2% |
| Lowest ERQA delta across seeds | -0.250 pp | at least 0 |

The six benchmarks yielded all 7,920 predictions. Each seed gained a net 18 correct answers on 228 Home questions, just below the 8 pp threshold. ERQA lost one correct answer out of 400 per seed. This failed our additional check for regressions. We kept the historical checkpoint. This separate OCID panel contributed 2,124 candidate ratings in 708 judge-item records. We excluded it from the historical three-family totals.

Retrain on sanitized data.

```bash
python -m gemma_trace.train.run_halo_sft_repro --base-model Qwen/Qwen3.5-9B --base-revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --train-repo BlackCat1337/gemma-trace-v5-train --train-repo-revision dbc65148ad3eab2e937c198f36daeac37f38a957 --eval-repo BlackCat1337/gemma-trace-v5-eval --eval-repo-revision ee789e082a46623f68fba98a250b2ec1cb9d9ae5 --base-config gemma_trace/configs/qwen35_9b_trace_sft.yaml --lora-r 32 --lora-alpha 64 --lora-dropout 0.05 --learning-rate 2e-5 --per-device-train-batch-size 1 --gradient-accumulation-steps 16 --num-train-epochs 1.0 --max-length 4096 --replay-repeat 2 --allow-nl-modes --seed 43 --wise-ft-lambda 1.00 --expected-soft-tokens 0 --max-image-pixels 589824 --report_to=none --output-dir /tmp/halo_out/lucid-qwen35-9b
```

Score the released model alone.

```bash
python -m gemma_trace.eval.run_step_d_suite --mode eval --protocol public_6bench --model BlackCat1337/lucid-qwen35-9b --model-revision d0b6059f9c6eed3768916658e256a3693d231c6f --eval-repo BlackCat1337/gemma-trace-v5-eval --eval-repo-revision ee789e082a46623f68fba98a250b2ec1cb9d9ae5 --checksums-file gemma_trace/eval/step_d_checksums.sha256 --require-checksums --benchmarks tless,ycbv,cf_synth,erqa,robospatial_home,freeform --seeds 42,43,44 --expected-soft-tokens 0 --max-image-pixels 589824 --prompt-profile P1 --prompt-mode standard --bootstrap-samples 10000 --report_to=none --output-dir /tmp/halo_out/step_d_eval_qwen
```

## Acknowledgment

- Rules read and accepted by: @B143KC47, 2026-12-02
