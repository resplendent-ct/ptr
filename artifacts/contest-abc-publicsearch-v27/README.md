# v27 public-search research runtime

This research copy starts from GitHub v26 (`637184b7466552d4dc95fbc86730de4297d22f1e`). Windows v23 research evidence was merged locally before this work. Neither historical version is edited.

Run `training/publicsearch_v27_20261123/run.py` with `--workspace` pointing to separately supplied official development packs and `--task A`, `B`, or `C`. The controller rebuilds eligible v26 stages from official initial checkpoints, then runs bounded FLAML CFO mechanism comparisons. `confirm.py` repeats declared routes with seeds43/44; A additionally verifies seed42 with an earlier checkpoint-selection boundary. `complete_a_curriculum.py` finishes v26's source pair-bank stage once its margin prerequisite passes.

Changes:

- Forward the real A training seed through the non-fusion entry point.
- Separate upstream reference reconstruction from stricter experimental promotion gates.
- Add an optional validation selector, minimum selectable epoch and observation callback, preserving default v26 selection.
- Stop experiments on the guarded validation objective and retain the parent if no feasible checkpoint improves.
- Cap additional C probes at12 epochs with patience6 after two core reconstruction stages. Research-only exact memoization avoids recalculating frozen compensation heads; parameter/input changes invalidate the cache and nothing is serialized into prediction artifacts.
- Reject incompatible tree/residual and pair/MixUp combinations before scheduling.
- Classify routes by inherited structure and source metadata. FLAML covers a small cost-ordered categorical space and records measured feedback. This bounded pilot does not establish superiority over other search methods.

Only public training rows fit parameters and transforms. A's UCI224 batches3–9 use v26's fixed feature-hash split. Batch10 is excluded from this run's selection but has been used by previous research; it is not an independent hidden holdout. B search protects pooled MAE/RMSE and Bearing1_4/Bearing2_4 MAE/RMSE. C retains v26's MAE and NASA guard after reference reconstruction.

SwanLab uses A-Harness/B-Harness/C-Harness and existing 60/62/52-key directories. Diagnostics are configuration or evidence, not new series. A's historical train_loo names mean exclusion of exact gas-pair retrieval references, not full leave-one-out refits of all fitted experts. Absent legacy convex adapter mix is zero. Configuration documents the final-checkpoint indicator convention used for selection series.

The official SDK1.0.4 is unchanged. No checkpoints, raw datasets, credentials or Docker archive are included. The contest entry remains host-driven; local FLAML search does not substitute for official model-call receipts. This work makes zero paid model calls, submits no platform trial, and does not update the production registry or establish hidden-set gains.

Reference: [FLAML user-defined-function tuning](https://microsoft.github.io/FLAML/docs/Use-Cases/Tune-User-Defined-Function/).
