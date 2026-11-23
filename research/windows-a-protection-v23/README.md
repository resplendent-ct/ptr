# Windows A-Harness v23: conditional routing and clean-gradient protection

This immutable research delivery follows local v22, distinct from the main repository's contest recovery-v22. It changes A training routes, not B/C recommendations or the official SDK/input contract.

- 193 experimental epochs across 12 preregistered trials; early stopping retained.
- Frozen audit passed: True; preferred family: `mask_gated`.
- All 12 SwanLab runs use **A-Harness**, exactly the original A 60 scalar keys, no extra media/histograms. 9176 points were read back and checked.
- Eight implementation tests plus isolated exported-source tests pass. 268704 portable prediction rows and 12 source-fit/first-epoch replays passed, max parameter/moment error 0.0.
- **Synthetic perturbations of repeatedly used public validation data are not independent domains or hidden-test improvement. No platform submission and no production registry promotion.** Qwen calls: 0; shared budget not reset.

Read [report-v23.md](report-v23.md), [v22 background](report-v22.md), [reviewable runtime diff](runtime-changes.patch), and [SwanLab records](swanlab-records.json). `source-v22-v23.zip` contains the actual directory-preserving runtime, scripts, tests and their local import dependencies; `source-manifest.json` records every file hash. Data, fitted checkpoints, credentials and Docker archives are excluded.

## Reproduce

Extract the source ZIP to a fresh workspace, use Python 3.11.4, NumPy 2.3.2, and SwanLab 0.10.5. Supply the authorized training/validation JSONL and original parent checkpoint under these paths (all hashes recorded in `preregistered.json` and `all-trials.json`):

```
runs/harness/a-feedback-v13/inputs/train.jsonl
runs/harness/a-feedback-v13/inputs/validation.jsonl
runs/harness/a-feedback-v13/artifacts/baseline/checkpoint.npz
```

Then run `python -m unittest tests.test_a_protection_v23 -v`, `python scripts/run_a_protection_v23.py`, `python scripts/a_v23_audit.py`, and `python scripts/deliver_a_v23.py verify`. SwanLab upload requires your own local credentials and authorization: `python scripts/deliver_a_v23.py upload`. Full workspace recommendation/preflight utilities additionally require historical A/B/C registry and checkpoints; they are not prerequisites for this isolated A study.

The projected route independently implements a **one-sided, clean-reference variant** inspired by [PCGrad (Yu et al.)](https://arxiv.org/abs/2001.06782), not its full symmetric/random-order algorithm. Projection occurs before L2, clipping and Adam, so it is not a guarantee of validation improvement. Missing-only routing exactly preserves complete-input parent predictions but cannot repair drift without a fully zero sensor block.

Reviewed against main `76de24e9db7e69f25c63b5943693e77c177e3f80`. Publication follows CONTRIBUTING: new `codex/` branch and pull request; accepted main snapshots remain unchanged.
