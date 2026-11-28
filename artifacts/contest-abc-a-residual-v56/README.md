# v56: bounded late source residual for A; B/C locked to v55

**Experimental candidate; not promoted. Keep v55 as the recommended version.** A supplementary 96-case chronological perturbation test slightly reduces mean F1 (0.817818 to 0.817755), although worst F1 improves (0.281862 to 0.290236). This fails the strict mean-nonregression check and is not hidden by the positive clean results.

This local candidate continues the current A model with a small residual classifier. It is eligible only after the existing frozen-reference guard has been established. The original predictor and optimizer are retained. The 2,271 new parameters start with zero predictive effect; source prototypes and logistic coefficients advance after real inherited-network training epochs.

The residual uses source-only PCA, class prototypes, and inherited probabilities. Sparse classes retain the inherited prediction. A source correction must have at least eight observed wins/losses and a win margin of two square roots of the event count. Corrections are further limited to the source's 90th-percentile prototype-distance region. These are empirical training heuristics, not statistical or out-of-distribution guarantees. Validation selects checkpoints but does not fit these source components. Each query depends only on its own numeric input and saved model; no row IDs, stage labels, query order, or query-batch statistics are used.

The initial broad-activation variant improved clean metrics but degraded the worst perturbation score and was rejected. The delivered candidate activates only late and bounds source support. Dictionary growth reserves the new head's space within the 100,000-parameter limit, including frozen learned references. The checkpoint limit remains 16 MiB.

B and C retain qualified v55 source, numerical dependencies, and the compiled C predictor. The image derives from the exact locally qualified v55 image; only A-specific code paths change. Prediction and route parity are checked on the existing B/C models, without B/C retraining.

The actual two-round native SDK continuation from the mature A parent improves final batch-10 public holdout F1 from 0.953433 (v55 continuation) to 0.975365. The fresh 256-case source perturbation test improves mean F1 from 0.781042 to 0.784694, retaining worst F1 0.114372; 13 individual F1 cases regress. Full chronological, historical, Linux, portable-interface and resource results are in the qualification report. Tests use published labels and a deterministic local planner surrogate, not paid model calls or hidden-platform data.

No platform upload or submission has been made. The requested platform-relative +25% target for A (0.61480125) and hidden-stage worst-performance constraint remain unverified. Local F1 changes must not be interpreted as those platform metrics.

Build with `sh build-image.sh` (`DOCKER_BIN` may specify Docker's full path). The script verifies the exact v55 base ID, loading `../ptr-harness-conditional-recovery-v55-sdk104.tar` if needed, builds Linux amd64, and saves `../ptr-harness-a-residual-v56-sdk104.tar`. The final image tar is standalone and does not require the previous tar for loading. Neither runtime image nor source archive embeds training checkpoints or raw validation rows.

Evidence: `../../output/a_prototypes_v56_20261128/qualification.json`. Report: `../../docs/v56-A继续优化与BC锁定.md`. Archive identities and checksums are recorded in `release.json`.
