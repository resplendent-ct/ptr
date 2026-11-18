# ptr Latest Results · 2026-11-18

This submission snapshot includes the SDK 1.0.4 platform harness source, latest Qwen sampler identity, local A/B/C reproducibility models, research training source, and the reviewed PDF report.

Local development results: A Macro-F1 0.962547906; B RMSE 170.661396918 minutes; C RMSE 45.515730003 cycles. C has **not** met the fixed 10% target of 41.395564315. These are reused public-validation results, not competition scores.

The platform image uses the latest persistent Qwen sampler but retains the verified bounded v3 industrial continuation executor. The separate local model bundle is research evidence and is not substituted for the host-provided parent. The PDF describes the exact porting boundary.

- `platform-harness/`: image source and offline verification.
- `ABC-Qwen-Budget50-Phase3-20261118.zip`: independent local models, prediction code and verification. Optional TabPFN state contains 1,000 source-derived feature/label context rows and the public v2 checkpoint.
- `research-training-source/`: authored research and policy training scripts. Reproduction requires the official CPU packages and matching dependencies. Historical scripts retain their documented workspace layout; no raw datasets or credentials are included.
- `model_identity.json`: exact sampler and continuation checkpoint paths, with measured policy limitations.
- `latest-submission.pdf`: submission report.

Do not confuse offline simulated-host tests with actual platform execution. Trial state is tracked separately; only one new trial is authorized, and no formal evaluation is requested. Profiles remain A-Tuning, B-Tuning and C-Tuning, separate from historical A/B/C.
