# v49 C: smaller source head and faster execution

Local validation is complete. This release changes C only; A/B model source files and output behavior match v47. No new platform trial, formal submission, or paid model call was made.

The C head uses 192 trees and 23 inherited-backbone training epochs. A two-pass leaf refinement fits only source-training residuals; validation gates acceptance without fitting on validation targets. Training resumes from the parent weights, scalers and optimizer state, with genuine backbone updates. Computation and storage optimizations include shared feature histograms, exact source-row permutation, compiled Adam and forest operations, bounded temporary arrays, and numeric-only packed checkpoints. Checkpoints contain all fitted state; no fitted weights or evaluation samples are embedded in the image.

## Measured results

Same-host native ten-round actual SDK replay, with a deterministic local planner surrogate:

| Measure | v38 reference | v49 |
|---|---:|---:|
| First-round CPU | 25.979 s | 25.179 s |
| First-round elapsed | 26.468 s | 25.079 s |
| Total CPU | 103.814 s | 70.175 s |
| Total elapsed | 105.688 s | 68.359 s |

Total CPU falls 32.4% and elapsed time falls 35.3%. Final observed peak memory is 1.973 GB versus the v47 reference's 1.995 GB. Candidate transfer, state transfer, context size, checkpoint size and parameter counts are all no greater than the v47 reference. Memory is an observed run result, not a universal upper bound.

Native sequential JSONL prediction tests show lower warm mean, median and p95 latency in both first and final rounds. Eight paired cold-start repetitions give first-round medians of 83.629 ms for v38 and 85.434 ms for v49; this small startup difference was explicitly accepted. Final-round cold-start median improves from 123.268 ms to 97.029 ms.

## Quality and portability

- All ten native and ten Linux replay rounds preserve or improve v47's checked clean, shifted, historical and short-life metrics.
- All 739 previously inspected public perturbation cases meet the original C baseline RMSE guard. Aggregate RMSE, MAE and NASA scores improve; worst values equal v47.
- In 144 new cases fixed before evaluation, all three metric means and worst values are no worse than v47, in both native and Linux runs.
- Individual-case dominance is not claimed: 12 of the 144 new cases have higher RMSE than v47. Four sparse-offset cases miss the original baseline; v47 misses the same four, and some individual errors are larger in v49.
- Native and Linux suites each pass 239 tests. A/B/C isolated JSONL prediction, reordered and repeated requests, and an externally selected checkpoint all pass. Conservative weight-plus-geometry count is 58,742, below 100,000.

These are local public-data results; hidden-platform performance has not been measured for this release.

## Use and evidence

Build the Linux/amd64 image with `./build-image.sh`; it uses tag `ptr-harness:c-speed-v49-sdk104` and exports `../ptr-harness-c-speed-v49-sdk104.tar`. Training and description retain the standard `harness.py` entry point. The C candidate descriptor selects `python3 -S /app/c_serve.py predict`, which uses the unchanged official SDK prediction validation and streaming implementation. A/B descriptors remain unchanged. SDK version is 1.0.4 and the host model binding remains Qwen/Qwen3.8-27B.

Full evidence: [qualification.json](../../output/c_speed_v49_20261127/qualification.json). Reproduction and verification scripts: `../../training/c_speed_v49_20261127/`. Linux actual replay: `../../output/robust_native_v47_20261127/sdk-c-speed-v49-C-linux/report.json`. Native final replay: `../../output/robust_native_v47_20261127/sdk-c-speed-v49-C-final12/report.json`.
