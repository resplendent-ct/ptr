# v75: C baseline-relative worst-scenario protection

Only C changes. Source geometry estimates per-query sensor shift; unsupported corrections are contracted toward the immutable original C predictor at weak shifts. Strong-shift recovery and learned calibration remain available. The fixed mixture hyperparameters were selected on public development perturbations, then frozen before fresh-seed checks. No identifiers or batch statistics enter prediction.

The guard is added to an actually trained first-round checkpoint, leaves clean predictions unchanged, and persists in reference snapshots. B remains v74. Qualification is recorded in output/c_baseline_floor_v75_20261130; no platform submission is performed by these scripts. This is a local baseline-relative target, not a guarantee for hidden evaluation.

Completed checks: ten real SDK training rounds, 342 regression checks, and 175 final-model scenarios (49 development, 126 fresh-seed confirmation). All 175 have lower RMSE than the original predictor under the same perturbation; the smallest advantage is 0.310736. The recorded mild-gain failure changes from v74's 61.895524 (v73: 62.024662) to 58.422974, against original RMSE 58.733710.

Tradeoff: the 49-scenario mean increases from v74's 59.047708 to 60.128985, and absolute worst RMSE increases from 81.750926 to 82.277828. The target is the worst improvement relative to the original baseline, not lower absolute error in every case. Public validation was reused, and new perturbations do not constitute an independent engine test set. No trial quota was consumed during research. A new image is prepared only after the user requests one trial.
