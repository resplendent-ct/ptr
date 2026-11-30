# v79: Equivalent B/C prediction runtime

A remains v57, B remains v77, and C remains v75. This package excludes the rejected v78 C trust model. B routing avoids geometry computations whose results are overwritten by the established physical route. Both tasks reuse the existing pinned native forest evaluator for ordered small batches. C shares anomaly analysis and avoids inactive correction work. C's quick validation now applies the saved baseline floor consistently with serving.

350 tests passed. Full ten-round B and C replays produced byte-identical checkpoints and identical metrics to their respective baselines in all 20 rounds. Parameter, size, save/reload and query-order checks passed. Current local pointwise CPU measurement (128 queries x 6 cases x 5 alternating repetitions): B 2.211640 to 2.053439 ms/query; C 1.514157 to 1.241651 ms/query, with exact prediction equality. These are prediction timings, not whole-run speedups. Training CPU time did not improve in this measurement.

Actual image/portable-interface verification is recorded externally in output/efficient_runtime_v79_20261130/image-verification.json. This is a local artifact. The user authorized one formal run after local validation and cancelled trials. Publication/submission status is recorded in the external submission receipt. No new online model request was used for local testing.
