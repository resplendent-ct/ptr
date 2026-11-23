# v27 streaming prediction performance repair

This version fixes repeated metadata conversion and per-tree Python overhead in v26 when the host sends one prediction at a time. It retains the v26 model definitions, training plans, checkpoint format, numerical weights and official SDK 1.0.4.

- A caches fixed kernel references, metrics and covariance factors. Pair classifiers and conditional corrections run only on rows whose current class can be changed by that branch.
- B and C use a shared prepared tree representation. Small requests traverse all trees together. Large regression batches retain per-tree traversal and the original order of floating-point additions.
- The process-local metadata cache is bounded to 32 MiB and 128 entries. It contains no predictions or learned weights, is never serialized, and is cleared before model validation. Replacing geometry lists creates a fresh cache entry. In-place geometry edits must be followed by model validation, as with other checkpoint mutations.
- The declared candidate files include numeric_runtime.py, so isolated prediction does not depend on undeclared source files.

The model and optimizer state remain live: changing leaf weights affects the next prediction. All original validations remain in place. Prediction uses numerical input only; it does not use sample IDs, ordering, or evaluation-population statistics.

Reproduction and verification: training/fastpredict_v27_20261123 and output/fastpredict_v27_20261123 in the source workspace. Performance comparisons use the same selected v26 checkpoints and local public validation data. They do not claim a new hidden score or establish why platform run 4dac4f24 failed at C round 9.

Build with ./build-image.sh. The image tag is ptr-harness:fastpredict-v27-sdk104 and the export is ../ptr-harness-fastpredict-v27-sdk104.tar. No new platform trial is launched by this repair.
