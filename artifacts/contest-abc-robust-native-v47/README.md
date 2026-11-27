# v47 C baseline protection and efficient recovery

This candidate passes 437 development cases and 181 new-direction confirmation cases against the original C baseline RMSE, while improving drift aggregate/worst error over v45. All evaluation files identify the exact checkpoint SHA-256. These are public-data results, not hidden-platform guarantees.

Source-only residual forests replace the two previous C compensation forests. Introduction preserves the parent function and optimizer state. The inherited neural backbone continues to train. A source-derived output bound controls extreme forecasts. Prediction uses numeric inputs only, without row/device IDs, time order or batch statistics.

A bounded, content-keyed cache reuses only fixed source-head outputs on large training views. It is neither serialized nor used for single-row serving. Cached and uncached real training remain equivalent. Newly fitted C models round derived forest features to nine decimal places during both training and prediction, preventing platform-dependent floating-point tie decisions. Legacy checkpoint schemas retain their original feature semantics. Compared with v45, total C training CPU falls 9.69%, recovery CPU 21.20%, state transfer 4.00%, and harness peak memory 6.30%. Initial training is slightly slower; the aggregate improvement does not apply to every round. A/B algorithms and v45 execution optimizations remain unchanged.

Native and Linux unit suites each pass 211 tests. Build the single Linux/amd64 image with `./build-image.sh`; it exports `../ptr-harness-robust-native-v47-sdk104.tar`. No weights, datasets or API keys are built into the image. The entry point remains `harness.py`; the official SDK is 1.0.4 and the host model binding is Qwen/Qwen3.8-27B.

Evidence: `../../output/robust_native_v47_20261127/summary.json`. Replay scripts: `../../training/robust_native_v47_20261127/`. The SDK planner used in local comparisons is explicitly deterministic; this release has no new paid Qwen experiment. Only one platform trial is authorized. Formal submission remains unchanged.
