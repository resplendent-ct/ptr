# v26 source prototype trial candidate

The user authorized one trial using the current confirmed results on 2026-11-22. Browser control was subsequently stopped at the user's request. This package is prepared locally; no v26 trial has been launched.

## Confirmed local results

All selected models passed seeds42/43/44. These are repeatedly used development sets, not new hidden scores.

| Task | Selected local result | Model parameters |
| --- | --- | --- |
| A | Batch10 accuracy91.5833%; cumulative validation accuracy98.21896%, Macro-F1 0.978322 | 66,402 |
| B | MAE123.955875, RMSE172.735171 minutes | 60,253 |
| C | MAE32.326585, RMSE46.350287 cycles; NASA sum6.733716e9 | 67,470 |

A adds a five-pair classifier bank. Conditional source residual features are cross-fitted across four numerical PCA domains; a three-fold source-only fallback is used when necessary. Numeric trees are exported and loaded without pickle. The bank starts at zero effect and ramps over8 inherited-network epochs. Old scalers, parameters and Adam state remain, and the original backbone receives real supervised updates.

B adds a source kernel regression and high-frequency-energy linear expert. The new differentiable mixture ramps over8 inherited epochs. The prior quantile-tree strength is frozen at its inherited value. Promotion requires pooled MAE improvement, pooled RMSE nonregression and protection of both short-life MAE and RMSE.

C retains the confirmed v25 bounded residual/quantile compensation. The new grouped prototype experiment is ineligible for the platform because training membership is unavailable. Anonymous prototype variants failed at least one repeated confirmation and are not offered by the runtime planner. No new C prototype gain is claimed.

## Ten-round routing

A preserves expansion, pair and margin stages. Conditional drift becomes eligible with adequate source rows. At2800 source rows and at least24 observations per class, the confirmed source pair bank becomes the only next structural route. B retains the controlled first4 probes, then the gated quantile-tree stage, then the new spectral mixture. C retains its confirmed condition-capacity and compensation routes. Every candidate is compared with its parent on the same current public projection; failure retains the original parent.

The image contains code, pinned dependencies and the unchanged official SDK1.0.4. Runtime fitting uses only the current host source projection. Historical raw datasets, research checkpoints, credentials and answer lookups are not embedded. Prediction uses current numerical input only, without IDs, physical membership, history, ordering, or query-population statistics.

## Limits

A Batch10 has been repeatedly used for development comparison and is not an independent holdout. B validation has only3 physical bearings. C's confirmed gain over its immediate predecessor is small. More favorable B spline/support screens are excluded because they lack inherited-training and three-seed confirmation. The local threshold target for B remains unmet, and hidden targets are unverified.

Latest verified platform scores remain v22: A accuracy80.2702%; B MAE135.869334 / RMSE176.7292 minutes; C MAE37.756109 / RMSE54.037804 cycles. The authorized new trial will determine the next hidden scores.

Reproduction and selected-checkpoint hashes: output/prototypes_v26_20261122/submission-selection.json. The local source-and-results archive is separate from the data-free Docker image.
