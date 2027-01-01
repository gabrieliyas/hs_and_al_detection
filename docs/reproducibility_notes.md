# Reproducibility notes: run `left_truncation_v2`

These notes were written **after** the training stages were completed. They are
not part of the pre-declared protocol and do not replace
`experiment_protocol.md` or `pipeline.md`. No manifest records a hash of this
file.

## 1. Hash conventions

- Hashes are SHA-256 digests of raw file bytes. A change from CRLF to LF
  changes the hash even when the visible content is identical.
- Run manifests record hashes of the stage script, `experiment_utils.py`,
  `experiment_protocol.md`, `pipeline.md` and the input files. Do not edit a
  hashed file while its results are meant to remain current.
- Source files (`*.py`, `*.md`) and text files outside `results/` use LF.
- Files under `results/` are stored by Git exactly as written (`-text`).
- Manifests written on Windows contain backslash path separators.
- Verification: `python analysis/data_checks/check_hash_integrity.py`
  (read-only).

### Conventions for a future `run_id`

These are not applied to the current run.

- Write all text outputs with LF (`newline="\n"` for text files,
  `lineterminator="\n"` for CSV).
- Store relative paths in manifests with `Path.as_posix()`.

### Verification on 2 January 2027

All mismatches reported by the checker come from the three Stage 6 files listed
in Section 4, apart from the expected pre-Stage 8 configuration records. No
single version of `metrics.json` satisfies every record:

| Stage 6 JSON files | Changed records |
|---|---|
| Original (kept) | 14: 12 recorded by Stage 12 and 2 for the script |
| Amended | 57: 55 for the original report and 2 for the script |

## 2. Running Stage 17 on Linux (Kaggle)

1. Create links whose names contain backslashes, pointing to the real files,
   for the inputs listed in the Stage 15 manifest. The links are not committed.
2. If `results/training_strategy_decision.json` differs from the Stage 15
   bundled copy only in line endings, copy the bundled file over it.

Neither step changes a recorded hash or a decision.

## 3. Why 5-fold cross-validation with 2 seeds

The contextual comparison uses 900 matched posts.

| Design | Training posts per run | Test posts per run | Posts tested per seed |
|---|---|---|---|
| Fixed 70/15/15 split | 630 | 135 | 135 |
| 5-fold CV | 720 | 180 | 900 |
| 10-fold CV | 810 | 90 | 900 |

- Compared with a fixed split, cross-validation tests every post once per seed,
  so the paired bootstrap uses 900 out-of-fold predictions instead of 135.
- The same stratified folds are shared by all context conditions, backbones and
  Experiments II and III, so comparisons are paired.
- With 2 seeds, 5 folds need 10 runs per condition (50 for C0-C4 per backbone);
  10 folds would need 20 (100). The choice of 5 folds and 2 seeds is a
  compute-budget decision. It was not shown to be optimal.
- Two seeds give only a limited view of initialization variance.
- Training uses a fixed 8 epochs without early stopping, so the test fold is
  not used to select a checkpoint.

### Limitation: selection optimism

Context size and backbone are selected from the same out-of-fold predictions
used to compare them. The resulting scores may be optimistic, as stated in the
threats to validity in `experiment_protocol.md`. Nested cross-validation or an
untouched test set would address this; neither was used.

### Literature still to be checked

Vabalas et al. (2019), *PLOS ONE, 14*(11), e0224365,
<https://doi.org/10.1371/journal.pone.0224365>, must be cited with care. Their
abstract reports that K-fold CV can give strongly biased estimates on small
samples, whereas nested CV and train/test splitting were robust. It therefore
does not support plain K-fold CV over a fixed split without qualification.
Steinert et al. (2024) and Teodorescu and Brașoveanu (2025) have not been
checked for these notes.

## 4. Deviations and post-run amendments

| Item | What happened |
|---|---|
| Benchmark duplicates | A duplicate-sample fix reduced the data from 12,746 to 12,733 rows, and Experiments I-III were rerun. |
| Stage 1 manifest | Written after the stage had run. |
| Stage 8 configuration | Stage 8 added contextual fields to `sequence_length.json` and `learning_rates.json`. Stages 3-8 record the earlier hashes. |
| Stage 6 report | `metrics.json` was amended after training to add `manifest_fingerprint`. Two versions were therefore used: Stage 9 recorded the original and Stage 12 the amended file. No metric value changed. |
| Stage 6 local copy | The original `metrics.json` and `artifacts_sha256.json` are kept. The amended versions, whose Kaggle copies were lost, can be rebuilt by adding the field from the Stage 6 manifest and updating the index hash; the rebuilt bytes match the hashes recorded by Stage 12. |
| Stage 6 script | `6_train_itft.py` was revised after the run. The run version is in commit `6f6de82`; the revision is kept. |
| Stage 15 script | Revised to accept the documented amendments above, to drop the Stage 1b manifest requirement and to check for export-folder collisions. |
| Stage 17 script | Revised for newer `transformers` releases: unsupported arguments are omitted only when equal to the defaults, and the pinned revision is also read from the download cache. |
| Linux execution | The two workarounds in Section 2. |
