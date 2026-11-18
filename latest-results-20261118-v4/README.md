# ptr Latest Results · 2026-11-18

This snapshot packages the current SDK 1.0.4 platform source, latest persistent Qwen Sampler, reviewed report, research training source and independently verified A/B/C model artifacts.

Local public-development results: A Macro-F1 0.962547906; B RMSE 170.661396918 minutes; C RMSE 45.515730003 cycles. C has not met its fixed 10% target of 41.395564315. These are reused validation results, not platform or hidden-test scores.

Sampler: `trio://run_dlx3qfyp236g/sampler_weights/ptr-budget50-policy-e3-20261118`. Base model: Qwen/Qwen3.8-27B. The policy completed 36 additional optimizer updates and selected epoch 3. Route accuracy increased from 7/12 to 8/12, but normalized regret worsened.

The platform harness retains the verified v3 bounded industrial continuation executor and binds the new Sampler. The local research adapters are supplied separately; local final weights do not replace the platform-provided parent. The report describes the precise implementation boundary.

The source archive contains the complete runnable platform package and authored research training scripts. Unzip it to inspect or rebuild. The local model artifact and image are distributed with the matching release. All archives carry SHA-256 checksums. No credentials or raw datasets are included; optional TabPFN model state explicitly contains 1,000 source-derived feature/label context rows.

Only one new platform trial is requested. No formal evaluation is requested. Offline simulated-host tests are not platform results.

Experiment records: https://swanlab.cn/@ptr/industrial-cpu-continuation

Tuning profiles: A-Tuning, B-Tuning and C-Tuning, distinct from historical A/B/C.
