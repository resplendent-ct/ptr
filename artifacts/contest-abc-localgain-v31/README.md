# v31: verified local A/B gains with v30 C acceleration

This submission integrates v29's A continuation routes (commit `ba83e71f9965f1c797251c323768bd5c0c1f6189`), v27 streaming inference, v30 C batch acceleration and feedback policy, and two locally verified A/B optimization routes. Historical snapshots are unchanged. No datasets, research checkpoints, credentials, or label tables are embedded. Official SDK 1.0.4 is unchanged.

## Local results and selection

All numbers below use the same, previously reused public development splits and identical v26 selected starting checkpoints. They are not platform hidden results.

| Task | Before | Selected v31 local result | Guard |
| --- | --- | --- | --- |
| A | Accuracy 97.5884%, Macro-F1 0.955562 | Accuracy 97.7492%, Macro-F1 0.958149 | Accuracy/F1 nonregression |
| B | MAE 123.9559, RMSE 172.7352 minutes | MAE 119.2647, RMSE 164.6135 minutes | Pooled and short-life safeguards |
| C | MAE 32.3266, RMSE 46.3503, NASA 6.7337e9 | Exactly unchanged checkpoint | Every proposed refinement failing any of the three was rejected |

A achieves accuracy 97.7492% with all three training seeds 42/43/44. The usual six-epoch patience stopped two seeds before their later improvement; the new anchored recovery probe runs a bounded 18-epoch window. Its unchanged source teacher anchor is 20 and network learning rate .001. Historical, already disclosed Batch10 accuracy is 91.58% before and 91.72%-91.75% after; this is diagnostic reuse, not independent evaluation.

B's 28-coefficient energy polynomial learns only from the current source data, using six fixed numeric channel statistics, their log-scale quadratic interactions, and a ridge target fit on source lifetimes >=500 minutes. Zero-effect migration preserves all inherited parameters/scalers/Adam state. Each real epoch updates the inherited backbone and residual branch, then performs a damped supervised update of the small correction. Its mixture ramps to at most 25% and retains the established prediction-only short-life gate. Three seeds yield MAE 119.26463-119.26465. If a new projection lacks enough long-life source rows, the inherited correction is kept while the backbone continues.

New C research candidates were not included: several reduce MAE but increase RMSE or NASA. In particular, the 32.11-MAE ramp-extension candidate was explicitly rejected after the user required strict nonregression in all three metrics relative to the existing C reference. Only the already verified v30 acceleration and policy changes are retained for C. The pre-existing, explicitly marked initial reference-reproduction stage remains the same as v27; new C refinements retain its strict three-metric guard.

Targets A accuracy 90%, B MAE 100 minutes and C MAE about 32 cycles remain platform goals. B has not reached 100 locally. No v31 hidden scores are claimed.

## Autonomous experiment loop

`adaptive_policy.py` measures public train/validation feature shift, exposes diagnosis and parent diagnostics to the bound Qwen sampler, and ranks eligible routes using failure rate and measured gain per second. Completed trials on identical parent/data/plan are not repeated. Two unsuccessful partial probes are deferred until the parent, data, or plan changes. A partial timeout is never represented as a completed search. Mature C probes allocate at most 120 seconds, or 90 seconds after failure evidence. Preparation and migration count against the soft budget; single preparation operations and epochs cannot be preempted. Candidate selection remains independent of the planning model's proposal.

Compact requests omit nested host receipts, raw samples and unrelated histories. This is strategy-memory and allocation improvement; v31 does not retrain Qwen weights. The configured sampler is unchanged.

## Runtime and verification

Large C forest batches use pinned scikit-learn numeric traversal with the original addition order and live leaf values. Fixed geometry cache: 32 MiB; frozen compensation batch cache: two batches, 8 MiB, keyed by complete input and branch/scaler/target/metadata content. Backbone output and correction strength remain live. Single-row prediction bypasses batch memoization, with no dependence on query sequence or population. Checkpoints contain no caches.

The v30 full C two-epoch comparison measured 33.73 -> 7.53 seconds on the local host, with all resulting arrays and metadata identical. This is not a platform total-runtime estimate. v31 verification records separately cover the final selected A/B models, C's unchanged checkpoint, Linux/amd64 single-core SDK streaming, independent candidate packages, and continuation/resume behavior.

Research scripts: `training/localgain_v31_20261124`. Measurements and rejected experiments: `output/localgain_v31_20261124`. Build: `./build-image.sh`; tag `ptr-harness:localgain-v31-sdk104`. Local research weights are for evaluation only and are not inserted into the platform's initial model. Every platform round starts from its supplied parent checkpoint.
