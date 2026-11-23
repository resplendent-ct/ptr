# A domain generalization v29 — completed study

The selected path advances only the inherited same-class source pair-bank schedule. All three seeds select epoch 2 and retain early stopping. It improves measured sensor-perturbation robustness while preserving clean accuracy and improving clean macro F1. Nine trials / 61 epochs were completed; every trial, including rejected ones, is in SwanLab as A-Harness.

| Measurement | v28 parent | selected v29 seed 42 |
|---|---:|---:|
| Expanded public validation accuracy | 0.982713463 | 0.982713463 |
| Expanded public validation macro F1 | 0.978602618 | 0.978934587 |
| Original Batch2 accuracy | 0.976688103 | 0.976688103 |
| Original Batch2 macro F1 | 0.934925832 | 0.944869157 |
| -10% sensor amplitude macro F1 | 0.979818715 | 0.980159953 |
| +10% sensor amplitude macro F1 | 0.977935810 | 0.978986155 |
| Sensor 0 replaced by source median: macro F1 | 0.969167988 | 0.972324778 |
| Historical Batch10 accuracy, post-freeze diagnostic | 0.823888889 | 0.850277778 |
| Historical Batch10 macro F1, post-freeze diagnostic | 0.811179613 | 0.839086407 |

Batch10 was historically reused and is not an independent holdout. Its 2.64 percentage-point accuracy increase supports further investigation, but does not establish improved contest hidden performance. No hidden samples or labels were accessed, no platform run was submitted, and no production registry was promoted.

## Why these paths

The previous parent mixes several inherited correction branches whose schedules were incomplete. Advancing all of them together confounds source learning with correction strength and previously degraded the old domain. The new paths separate these effects: hold the mixture schedules while updating actual inherited network/Adam/SVM parameters; compare train-only style mixing and missing-sensor augmentation; then advance only one existing family of schedules.

The train-only style view uses anonymous source-feature quartiles, same-class partners and bounded amplitude changes while preserving relative-response features. Sensor dropout replaces one complete sensor block using source medians. These are original tabular mechanisms inspired by the official [MixStyle implementation](https://github.com/KaiyangZhou/mixstyle-release), not a reproduction of its convolutional method. [FLAML CFO](https://microsoft.github.io/FLAML/docs/Use-Cases/Tune-User-Defined-Function/) measures every predeclared categorical route; this small comparison does not demonstrate superiority over another search method.

| Route / seeds | Executed epochs | Selected epoch | Outcome |
|---|---:|---:|---|
| source_style_mix / 42, 43, 44 | 6 each | 0 each | Retained parent: stress-case regressions |
| hold_clean / 42 | 6 | 0 | Retained parent: gains did not pass every stress guard |
| sensor_dropout / 42 | 6 | 0 | Retained parent: lower-amplitude stress regression |
| mature_pair_bank / 42, 43, 44 | 8 each | 2 each | All pass; seed 42 is the predeclared selection |
| mature_drift / 42 | 7 | 1 | Eligible improvement, lower composite score |

The first screen and its confirmations failed before the separate second-stage protocol was frozen. Gates were not relaxed. Minimum six epochs and patience six allow the epoch-2 result to survive instead of forcing full branch ramps. Each stress-case accuracy and F1 must not regress, clean accuracy/F1 must not regress, and Batch2 has current-parent plus original cumulative floors. Domain protection uses a composite: half mean plus half worst domain F1, not separate hard constraints on every domain. Ranking adds equal weight to mean synthetic-stress F1. The exact measured implementation, plans and boundaries are in [protocol.json](evidence/protocol.json), [phase2-protocol.json](evidence/phase2-protocol.json) and the runner source.

Confirmations change optimizer order and produce distinct checkpoint hashes. Inherited deterministic trees/SVMs are shared rather than independently refitted, so identical hard scores are not three independent dataset validations. The selected checkpoint SHA256 is `21cc1575ecbc265b6f1e34249f40dfd3d34f62b3e3349867ac7570a8bc72d918`; weights remain local.

## Qwen and cost control

The local provider now uses HTTPX with verified TLS, no redirects, zero transport retries, a bounded response and credential-free diagnostic fields. One live Qwen3.5-4B advisory succeeded: **288 input + 51 output = 339 tokens**, with a 256-token output cap. It recommended ordering the style-mixing screen first; all three mechanisms were still measured and training metrics controlled selection. The official [PyTRIO OpenAI-compatible interface](https://docs.pytrio.com/en/guide/advanced/openai) is used by the local host. This is not a contest-host model receipt.

A 225-character explanation was shortened to 220 only for display; the route and raw response were preserved without a second request. The old transport recorded only a generic failure, so the exact historical failure cause remains unknown. Both read-only preflight transports could fetch model metadata; that does not prove the former POST path was healthy.

The original shared 50 CNY budget and durable ledger were retained. The ledger now has five total reservations, three verified calls, 3,188 known tokens, and two historical calls with unknown usage. Those reservations were not refunded, and monetary cost/remaining balance are not asserted. User authorization permitted one exception to the unknown-usage stop for this diagnostic; the default stop was restored before the request. Replaying the saved advisory does not call Qwen again. See [budget-final-audit.json](evidence/budget-final-audit.json) and [qwen-status.json](evidence/qwen-status.json).

## Delivery and verification

All nine cloud runs have the exact historical **60 A scalar keys**, A-Harness profile, FINISHED status and **3,215 verified points**. Additional stress and quota evidence is config metadata, so it adds no metric folders. One uploaded clean-control config had null canonicalized by SwanLab to an empty object; its existing run ID and metric values were preserved, and the representation repair is recorded in its receipt.

Selected run: [A-Harness-v29-schedule-mature_pair_bank-42](https://swanlab.cn/@ptr/industrial-cpu-continuation/runs/72dba8a06fc541ab). All nine links are in [summary.json](summary.json).

Forty distinct tests passed across transport/budget boundaries, source transformations, held/selective schedules, early stopping, inheritance and existing runtime regressions. [final-audit.json](evidence/final-audit.json) checks real inherited updates, zero migration delta, immutable parent, serialization/order invariance, distinct selected hashes, cloud profile/directory/points and budget totals. Source changes affect four runtime files; B/C and official SDK bytes match v28. Evidence includes the phase-1 source snapshot and final snapshot because selective-ramp support was added for the second stage.

The research runner supplies domain/stress selection. The contest entry retains its strict clean-improvement promotion gate and this version has not been platform-tested. Reproduction instructions are in [the runner README](../../training/publicsearch_v29_20261123/README.md). GitHub contains source and sanitized metrics only; local paths are replaced with WORKSPACE in exported evidence.
