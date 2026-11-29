# v71 C conditional calibration memory trial

This candidate adds at most two source-fitted affine calibration memories to v67. Current training inputs fit the map using saved source quantiles; current public validation chooses correction strength. Each query is routed independently using existing condition geometry. Historical labels never choose updates. No trained local memory or checkpoint is embedded in the image.

A stays on v57, B stays on v66. C retains the v67 noise prior. Backbone weights and Adam state are preserved by memory fitting, which reports search candidates separately from gradient steps. Local evidence and limitations are in `output/memory_tradeoff_v71_20261129/qualification.json` and `docs/v71-C校准记忆接入与试运行.md`.

Trial only. No formal score or 28.5/35 achievement is claimed. Mild unseen-case regressions are accepted for larger measured mean gains; resource ranking and hidden drift frequencies remain unknown.
