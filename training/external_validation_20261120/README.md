# External validation and fixed paper-method study

This is a diagnostic research workflow, not a competition submission. External rows never train, calibrate, stop, or select a model. The already-scored validation splits are now known diagnostic data; do not repeatedly optimize against them. The whole-device audit splits remain unscored and are operationally reserved, not cryptographically sealed.

## Data and labels

- B: 720 fixed, equally spaced raw snapshots from six complete FEMTO Learning_set bearing trajectories, 120 each. Three `*_1` devices form validation (360 rows); three `*_2` devices form audit (360). Compute the same 34 features from horizontal/vertical channels. Labels are minutes to the last observed complete-trajectory snapshot: `(N - snapshot_index) * 10 / 60`. The observed endpoint convention is explicit; no unknown failure timestamp is invented.
- C: PHM08 complete training failure trajectories, 218 engines / 45,918 rows, same 3 settings + 21 sensor schema. Labels are `last_cycle - cycle`; no RUL cap. Frozen device hash partitions: validation 62 engines / 13,361 rows, audit 156 engines / 32,557 rows. No exact numeric inputs overlap the eight local C-MAPSS train/test files.
- A: no independent compatible six-class 128-feature dataset found. UCI 270 repeats existing observations; different sensor counts or label spaces were rejected, not padded into this schema.

Official provenance: [NASA data repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/), [NASA PHM08](https://data.nasa.gov/dataset/phm-2008-challenge), [PRONOSTIA original description](https://publiweb.femto-st.fr/tntnet/entries/1528/documents/author/data). Downloads used explicitly recorded research mirrors after the official transport was unavailable or impractically slow. Each FEMTO file matches its Git blob in pinned commit `577c77f1d8d284e2eadc8e17fe49d58907d7ad01`. PHM08 raw SHA-256 is `14792b7ec05e3b1e23e2943f4709bb326242b3c9d11dda0b8b686c7a3b7ed27f`, Git blob `d3c7c8e9db96873f76096d5da76091f96b516061`.

Raw external datasets and audit labels are not distributed in the source repository. Use the stored download manifests and `download_femto.py`; place the documented PHM08 raw file at `data/external-validation-20261120/raw/PHM08-train.txt` and verify its digest. Prepare with `prepare.py B`, `prepare.py C`, then `verify.py`. `prepare.py B-formula` additionally needs four original XJTU raw snapshots. The preparation requires the original official development packages at the repository root and the C-MAPSS raw archive for overlap checks.

## Reproduction

The Python environment needs NumPy and requests; SwanLab is needed only for explicit synchronization. Report generation additionally uses reportlab and an available CJK TrueType font. No paid model calls are needed for the local research.

1. Start in a separate working copy. Restore `output/continuation_abc_v13_20261120/paper-study/frozen-runtime.zip` at the repository root if needed. The preregistered runtime hashes are enforced. Current runtime code remains identical; documentation and tests were subsequently corrected.
2. Provide official A/B/C public development packages. Research-only source parents are stored at the exact paths declared in `paper-study/preregistration.json`; their SHA-256 values are checked. These are not placed in the harness image or used to replace a host-supplied platform parent.
3. Preserve the published results separately, then run `paper_study.py run` in a clean output copy. Existing endpoint results are skipped to prevent accidental overwrite. Do not call `freeze` over the original preregistration. It fixes 24 jobs before scores: A ERM/SAM and B/C ERM/equal-group/mixed GroupDRO, seeds 42/43/44, fixed 32/32/16 epochs.
4. `paper_study.py summarize` applies the preregistered promotion rule. No methods passed. The runtime requires real inherited backbone changes each epoch and preserves Adam state.
5. `evaluate_frozen.py` is the one-pass external diagnostic, with an explicit frozen roster. It refuses to overwrite completed scores, never reads audit rows, and contains no fitting step. Do not turn re-execution into a tuning loop.

Longer B/C development exploration is archived under `output/continuation_abc_v13_20261120/probe*.py` and candidate result/trace files. These experiments predate the paper-method preregistration and used the old development set for epoch selection. The source-parent B recipe also sets batch size 512; C uses the documented source-replay recipe. They are not the default production ten-round routes, and no historical best or external generalization guarantee is made.

## Method references and limits

[SAM](https://arxiv.org/abs/2010.01412): applied only to the inherited A classifier backbone, rho 0.05, same augmented minibatch for both gradients; exact restoration before one Adam update. Expert branches continue identically in both arms. Equal updates do not imply equal FLOPs.

[Group DRO](https://arxiv.org/abs/1911.08731): source physical device groups only; an epoch-level exponentiated dual update with eta 0.01, 25% group risk plus 75% ERM, with existing regularization and a fixed short horizon. The eta 0 arm isolates uniform group reweighting. This is an adaptation, not a full paper replication.

[DomainBed](https://arxiv.org/abs/2007.01434) motivates explicit model selection and matched ERM controls. [SWAD](https://proceedings.neurips.cc/paper/2021/hash/bcb41ccdc4363c6848a1d760f26c28a0-Abstract.html), [STA-HPINN](https://arxiv.org/abs/2405.12377), and [CPI-GAN](https://arxiv.org/abs/2304.11702) were screened but not implemented. Temporal inputs, physical assumptions, optimizer-compatible averaging, and the CPU budget need separate design before applying them.

Results are in the PDF and machine-readable summaries. Both B/C source-best candidates regress on the external domains. FEMTO's 0.1 s windows differ from XJTU's 1.28 s windows; PHM08 includes third-setting values outside the original [60,100] range. These shifts cannot be attributed exclusively to overfitting.
