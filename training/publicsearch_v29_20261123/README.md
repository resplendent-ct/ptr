# Reproduce the bounded v29 A study

This runner continues the verified v28 checkpoint from GitHub main `00b1c46`; it does not initialize a replacement baseline. Dependencies are in `requirements-local.txt`. Data, checkpoint files and credentials are supplied separately in the existing workspace layout. The workspace data provenance and exact split hashes are recorded in `research/windows-domain-v29/evidence/protocol.json`.

The completed study has already used its single Qwen advisory. Re-running `qwen_advisory.py` against the same workspace returns the saved receipt without another API request. An unresolved prior attempt stops instead of retrying. The paid call uses the local `PYTRIO_API_KEY`, fixed Qwen3.5-4B, a 256-output-token cap and the original durable quota ledger; never delete that ledger to obtain more capacity. Historical unknown usage remains charged/reserved and the default stop policy is restored before sending the one explicitly authorized request. No money balance or precise monetary cost is inferred from token counts.

From the repository root, using the configured Python environment:

```powershell
python training/publicsearch_v29_20261123/provider_preflight.py --workspace D:/Desktop/ptr
python training/publicsearch_v29_20261123/qwen_advisory.py --workspace D:/Desktop/ptr
python training/publicsearch_v29_20261123/optimize_a.py --workspace D:/Desktop/ptr
python training/publicsearch_v29_20261123/schedule_a.py --workspace D:/Desktop/ptr
```

The first three mechanisms are all compared, then the Qwen-preferred style mechanism is confirmed even when rejected. The second stage requires the frozen first-stage failure trigger. It isolates pair-bank ramp advancement from conditional-drift ramp advancement, confirms the best eligible route with seeds 43/44, and selects seed 42 only when all three pass. Existing result identities must match exactly for cached replay. Best epoch 2 is eligible; patience 6 and minimum 6 epochs remain active.

The research gate combines half the domain score with half mean synthetic-stress F1. Domain score is half mean plus half worst public-domain F1; this composite must not decrease. Clean accuracy/F1 and each stress-case accuracy/F1 must not decrease. Batch2 has both current-parent and original v27 cumulative floors. Synthetic views use +/-10% amplitude and replacement of sensor 0 by a source median, all fixed before screen execution. They are diagnostics on reused public validation, not hidden data. The contest entry does not automatically have this domain-aware callback; it retains strict clean improvement, and this version has not been tested by the contest platform.

Only after final-summary.json is frozen, `audit_a.py --workspace ...` produces an idempotent Batch10 development diagnostic. It cannot feed back into selection. For each completed trial, run `upload.py --workspace ... --folder ABSOLUTE_TRIAL_FOLDER --online`. The cloud payload must be A-Harness with exactly the original A 60-key directory; all extra diagnostics live in config. Finish with `finalize_audit.py --workspace ...` and `export_evidence.py --workspace ...`.

Forty distinct tests passed: six original v29 tests, one additional selective-ramp test, eleven runner regressions, and 22 existing runtime tests. The four-test schedule log repeats three of the original tests. For tests on Windows set TEMP and TMP to a writable workspace directory, set PTR_WORKSPACE to the workspace root, and run from this script directory. The existing runtime tests run from the artifact directory. The audit additionally verifies zero migration delta, inherited parameter updates, immutable parent hash, three distinct selected checkpoint hashes, serialization/order invariance, and all cloud receipts.
