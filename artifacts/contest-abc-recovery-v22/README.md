# v22 controlled recovery experiments

This package implements the B0-B4 controls and selected B4_20 continuation, accuracy-first A selection, and C reference-relative NASA protection. A hidden accuracy >=90% remains unverified; no new platform trial has been run in this round.

## Results and boundaries

- B: fixed seed42 control uses RMSE 224.393738 (B0), 198.786168 approx (B1), and 198.706565 (B4_20). Three-seed B0/B4_20 RMSE means are 227.516296 / 199.797075. Selection also considers complete-bearing macro error and short-life protection; B2 has lower pooled error but poorer bearing balance.
- A: source-only research candidate reaches 91.022620% on reused Batch3-6 development (prior 90.574929%). The 10-round runtime selects a different, publicly promotable chain: 90.763431%. Neither score is a hidden result.
- C: eight continuation experiments fail joint RMSE/MAE/NASA acceptance. Preserve the v21 reference (local RMSE 46.356801, MAE 32.494656). Rebuilding that reference from an official parent follows its original RMSE/MAE rule; NASA protection applies to subsequent improvement attempts. This distinction is explicit in the training receipt.

## Training rules

Only host-provided training data fits gradients, scalers, feature choices and reference dictionaries. Validation selects candidates. Group objectives require explicit physical metadata. Prediction consumes current inputs only. The first four B route choices are restricted to the controlled sequence. The residual branch has 20 selected source features, 231 basis terms, a smooth 120-minute cap, and explicit inherited optimizer settings.

A's primary metric is accuracy. Macro-F1 must not regress, and it breaks accuracy ties. Current-source margin references may be appended with zero initial coefficients while preserving old parameters and optimizer state. C optimization uses a bounded-gradient asymmetric Huber implementation for research; the original exponential NASA metric remains unchanged for evaluation.

## Reproduction

From the repository root, use `training/recovery_v22_20261122/b_experiment.py`, `ac_experiment.py`, `followup_experiment.py`, and `a_damped.py`. All protocol and raw result files remain under `output/recovery_v22_20261122`. Existing result files are reused, not overwritten. Official public data and referenced parent checkpoints are required locally.

`build-image.sh` builds `ptr-harness:recovery-v22-sdk104` for Linux/amd64 and saves a Docker archive. Runtime CPU training uses the platform-supplied parent; no local trained weights, raw datasets or credentials are included. SDK/model responses in local replay tests are simulated and clearly labeled. No additional paid Qwen call is included in this experiment round.
