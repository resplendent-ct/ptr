## Platform launch receipt

2026-11-21 21:41:11 +08:00: platform submission **v6** (source v21, image 6) passed basic validation and one trial entered preparation, step 1/4. Quota is now 5/10 used, 5 remaining. Hidden scores and compliance review are pending. No formal evaluation or second trial was started. See `submission-receipt.json`.

# v21: source-only margin continuation and one real Qwen round

A Batch 3-6 pooled development accuracy is **90.57%**, Macro-F1 **0.876448** from the official checkpoint replay. The one real Qwen-directed 16-epoch continuation endpoint scored **90.48%** and was rejected by the parent guard; the 90.57% parent was retained. Local v20 best is 90.95%, a different training chain. These are not platform hidden scores.

Batch 1 alone fits gradients, source statistics and SVM coefficients. Batch 2 and Batch 3-6 were reused for selection; Batch 7-10 remain sealed. Individual Batch 3/4/5/6 accuracies are 94.14/86.34/77.66/89.52%, so the target is pooled, not per-batch. External-batch use is user-authorized local research; event permission for model selection is not independently confirmed and is disclosed in the report.

The staged runtime expands the official parent with zero function delta, inherits optimizer state, trains the backbone and margin branches, and retains the parent when public metrics do not improve. B only enables group-dependent routes when explicit physical groups are available. No raw data, external validation rows, local trained checkpoints or API keys are embedded in the image.

## Evidence

- `live-qwen-round/result.json`: one real PyTRIO request through actual SDK Round.model; call ID is a local response correlation, not an official run ID.
- `replay-{A,B,C}.json`: 10 rounds per dataset, actual CPU updates, simulated host/model responses.
- `linux-verification.json`: frozen Linux/amd64 image, 2 CPU/4 GiB, no network, read-only, actual CLI continuation and independent streaming prediction.
- `A-by-batch.json`: full per-batch metrics, including poorer batches.
- `swanlab/*/verification.json`: remote series checked point by point.
- `demo.mp4`: 90-second offline workflow walkthrough; no invented platform recording.
- [5-page technical report](../pdf/ptr-v21-harness-report.pdf)

B replay RMSE/MAE: 190.891288/148.953379. C: 46.356801/32.494656. Historical local B/C checkpoints remain intact and are stronger than these replay endpoints. The old A Batch 2 score also regresses relative to v17; see the report.

## Reproduction

Use Python with NumPy; package imports its vendored official SDK 1.0.4. Build `artifacts/contest-abc-platform-v21` using its build-image.sh. Training receives the platform parent and public projection; prediction consumes only task/inputs and the selected artifact. Actual Qwen reproduction is deliberately one-shot and will not resample after its request-started sentinel.

Source code: `artifacts/contest-abc-platform-v21`; experiment drivers: `training/platform_margin_v21_20261121`. Source data and trained checkpoints are retained locally and excluded from GitHub evidence uploads.
