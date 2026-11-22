# v20 local source-only A accuracy study

Three 16-epoch seed runs reached Batch3-6 pooled accuracy 90.9519%, Macro-F1 0.885941. Batch2 accuracy 98.2315%, F1 0.947583; old scores regressed relative to v17. All fits use Batch1 only; Batch3-6 repeatedly used for development selection, Batch7-10 sealed. No platform or Qwen calls in this study. The platform integration is v21, whose different official-parent training chain scores 90.57%.

See evaluation.json, training-protocol.json, jobs/*/result.json, contract-verification.json and swanlab/*/verification.json. 348 diagnostics and 48 training epochs were uploaded. v20's three numerical/training tests and 64 isolated streaming predictions passed.
