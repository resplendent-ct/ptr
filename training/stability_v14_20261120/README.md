# v14: matched-objective continuation and fixed-parent regularization

This experiment continues real A/B/C checkpoints with their inherited parameters, normalizers, Adam moments and counters. It does not access the external FEMTO/PHM08 validation or audit splits, make paid model calls, or submit to the competition platform.

The previous v13 clean-polish ablation disabled B/C pair objectives and B's auxiliary objective. This round keeps the original source-parent objectives in both arms and changes only the addition of L2-SP. The common learning-rate schedule is a preregistered cosine decay to 10% of its initial value (A 0.00002, B 0.0001, C 0.0002).

## Frozen design

- Two arms: matched continuation; matched continuation plus `0.01 / 2 * ||backbone - starting_backbone||^2`.
- Source diagnostics: three fixed partitions per task; A 32, B 64, C 32 epochs per arm/fold, seed 42.
- Full-source training: A 64, B 128, C 64 epochs per arm, seeds 42/43/44.
- Total: 36 complete runs and 2,304 epochs. No epoch selection or early stopping. Only source-fold endpoints are evaluated during the first phase; all full-source checkpoints are frozen before a single development evaluation gate.
- Selection requires the source stability gate and the original primary/secondary metric guard, multi-seed improvement, and fixed seed 42 improvement. A better single seed is insufficient.

The explicit source partition limitation is essential: every parent already saw all official source training rows. The partitions test *incremental stability and forgetting*, not independent unseen-device generalization. B/C partitions keep complete physical devices together, stratified by bearing condition or source subset. A has no device metadata and uses class-stratified acquisition-index blocks, not fabricated physical groups. No external or audit split is reused for selection.

## Method and implementation

[Li, Grandvalet & Davoine, ICML 2018: Explicit Inductive Bias for Transfer Learning with Convolutional Networks](https://proceedings.mlr.press/v80/li18a.html) motivates regularizing toward the pretrained starting point. Our adaptation adds the fixed-parent penalty on `w1/b1/w2/b2` while keeping existing source regularizers and heads unchanged. It is not a claim of full paper replication or guaranteed generalization.

`stability_training.py` serializes the fixed reference with a digest, refuses silent reference replacement, checks shapes and finite values, and adds the penalty gradient before clipping/Adam. Every actual epoch must update inherited backbone parameters and increment the inherited optimizer state. The auxiliary/expert training objectives remain identical across the paired arms.

C's within-engine replacement sampling is vectorized without changing its result or RNG state. Tests include singleton/unequal groups, multiple seeds, and a complete C epoch with bit-identical parameters and optimizer state. This reduces sampling overhead; it does not change the learning algorithm.

## Reproduce without contaminating evidence

Use a separate workspace with the official public A/B/C packages and the exact parent checkpoints declared in `output/continuation_stability_v14_20261120/preregistration.json`. The v13 research repository contains those parent checkpoints outside the harness package. Python requires NumPy; synchronization additionally requires the user's existing SwanLab setup.

The recorded preregistration checks source, driver and runtime hashes. Do not overwrite it or existing results. `train.py source` and `train.py full` run disjoint fixed jobs, skipping completed results. To reproduce from scratch, archive or move the completed `jobs/` results in that separate workspace while retaining the preregistration. `train.py finalize` first freezes all endpoint hashes, then reads the old development validation exactly once; it refuses to overwrite the report. It does not open external data.

Run the unit tests from `artifacts/contest-abc-stability-v14`; `verify_isolated.py` tests the six seed-42 endpoints via actual Linux SDK prediction using only source training inputs. It compares individual outputs, repeated/ordered inputs, candidate dependencies and checkpoint immutability, without scoring development/external labels.

`sync_swanlab.py <source|full> prepare`, `upload`, `verify` form immutable phase uploads. Each step is one actual epoch; `trial/index` separates independent continuations. Endpoint metrics appear only at a trial's final step. B/C source loss is the primary scaled squared error; the objective includes the other implemented terms (and L2-SP); A's reported fit loss also contains expert losses. Do not compare these losses across task profiles.
