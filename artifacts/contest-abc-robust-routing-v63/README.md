# v63: B low-output calibration and C sensor repair

Incremental candidate toward 28.5/35. No platform improvement or target achievement is claimed. A remains at v57.

B retains v62 source denoising and physically supported recovery. On active calibrated queries only, outputs <=30 become clip(.8*p+5,0,30), once after existing guards. Calibration candidate ranking now measures this complete serving path. Ten-round matched Linux replay improves mean stage RMSE from 205.044613 to 204.998414; short-life RMSE and MAE do not regress against v58 in these ten rounds.

C fits quadratic conditional sensor relationships from current clean source training inputs only (ridge 100, residual threshold quantile .995). A weak anomalous sensor is corrected with blend .5, while strong anomalies retain the existing route. Mean stage RMSE improves 47.431761 to 47.423539. In a separate frozen 49-case corruption check, mean RMSE improves 64.901436 to 64.885253; worst RMSE stays 84.721131. C clean short-life RMSE increases about .58%; the worst offset problem remains unsolved.

These tests reuse the public validation cohort with synthetic corruptions. They are not hidden-cohort tests or official score predictions. Local planner calls are deterministic surrogates. The release contains source only, no training rows, pretrained checkpoints, hidden labels, query identifiers, or batch-derived prediction state. Learned coefficients, thresholds, and inherited models count toward parameter limits.

Evidence: ../../output/robust_routing_v63_20261129/qualification.json
