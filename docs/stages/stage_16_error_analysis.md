# Stage 16 — Exhaustive qualitative review of observed OOF errors

## Scope

The authoritative script is `scripts/16_error_analysis.py`. Compare the selected
backbone's Experiment II-A / ITFT C0 and C_best predictions on the same matched
posts, folds and seed ensemble. The full ledger is still used for all quantitative
metrics, paired bootstrap, context cross-tabs, and figures. No training occurs.

The manual-review policy is now `all_observed_error_cases_v1`: include every
unique case where either condition is incorrect relative to the fixed gold label.
There is no target size, review RNG, or quota. Correct-only cases remain in the
ledger; they are not in the error-mechanism worksheet. When C_best=0, only
same_condition_wrong is eligible, and no context improvement/harm is implied.
An empty error population produces an empty, valid worksheet.

## Prerequisites

Keep the current Stage 9/10 OOF artifacts, Stage 11 decision bundle, Stage 15
strategy bundle, processed matched subset and shared configurations accessible.
Keep `experiment_utils.py`, `pipeline.md` and `experiment_protocol.md` unchanged
for this rerun, unless you deliberately plan a provenance migration.

## Clean regeneration in VS Code (PowerShell)

First close the editable CSV. Back up/archive the old Stage 16 bundle, editable
worksheet and Stage 16 table/figure exports without deleting other stages. The
script refuses to overwrite existing results. If older exports used extensionless
names, archive the corresponding verified Stage 16 exports too.

Example from the repository root (only move paths belonging to Stage 16; examine
the proposed locations and existing backup before running):

```powershell
$archive = Join-Path "results/archive" ("stage16_before_error_census_" + (Get-Date -Format "yyyyMMdd_HHmmss"))
New-Item -ItemType Directory -Path $archive -ErrorAction Stop | Out-Null
$dirs = @{
    bundle = "results/runs/left_truncation_v2/stage_16"
    tables = "results/tables/left_truncation_v2"
    figures = "results/figures/left_truncation_v2"
    manual_review = "results/manual_review"
}
foreach ($key in $dirs.Keys) {
    $dest = Join-Path $archive $key
    New-Item -ItemType Directory -Path $dest -ErrorAction Stop | Out-Null
    if (!(Test-Path -LiteralPath $dirs[$key])) { continue }
    if ($key -eq "bundle") {
        Move-Item -LiteralPath $dirs[$key] -Destination (Join-Path $dest "stage_16") -ErrorAction Stop
    } else {
        Get-ChildItem -LiteralPath $dirs[$key] -Filter "stage16_*" -File |
            Move-Item -Destination $dest -ErrorAction Stop
    }
}
# Historical script builds some exports using bare logical names.
# Move only those with a byte-identical counterpart in the archived Stage 16 bundle.
$legacy = @("evaluation_summary","per_class_metrics","confusion_matrix",
    "probability_diagnostics","paired_bootstrap","outcome_summary","outcome_by_gold_label",
    "error_profile_by_gold_label","prediction_transitions","context_type_crosstab","context_type_by_gold")
foreach ($name in $legacy) {
    $src = Join-Path $dirs.tables $name
    $original = Join-Path (Join-Path $archive "bundle/stage_16") $name
    if ((Test-Path -LiteralPath $src -PathType Leaf) -and (Test-Path -LiteralPath $original -PathType Leaf)) {
        if ((Get-FileHash -LiteralPath $src).Hash -eq (Get-FileHash -LiteralPath $original).Hash) {
            Move-Item -LiteralPath $src -Destination (Join-Path $archive "tables") -ErrorAction Stop
        }
    }
}
$oldReview = Join-Path $archive "manual_review/stage16_manual_review_sample.csv"
```

If the archived editable file is not the annotated copy, set `$oldReview` to the
actual annotated backup. Do not use the blank immutable template as if it contained
completed annotations. If the script reports stale Stage 16 outputs or a leftover
`.stage16_figures_staging` directory, inspect and archive these before proceeding.

```powershell
python -m unittest discover -s tests -p "test_16_error_analysis.py"
python scripts/16_error_analysis.py --validate-only --reuse-review "$oldReview"
python scripts/16_error_analysis.py --reuse-review "$oldReview"
```

Omit `--reuse-review` from both commands for a completely blank worksheet. This
option only copies annotation fields from corresponding error posts, after
checking current ledger content, old post IDs, gold labels, predictions and all
other immutable source fields. Imported rows are marked
`needs_human_verification`. Old controls are excluded. The archival source hash
and imported counts are recorded in the run summary/manifest. The new immutable
review template remains unannotated.

## Review and finalization

Edit only the generated `results/manual_review/stage16_manual_review_sample.csv`;
the name is retained for compatibility even though selection is exhaustive.

- Primary error mechanism: one existing candidate code, OTHER, or UNCERTAIN_NEEDS_ADJUDICATION.
- Secondary mechanism: optional, distinct supported mechanism; leave blank for unresolved cases.
- Confidence: high, medium or low. Record specific evidence in review_notes.
- Use reviewed or adjudicated after actual human verification (adjudicated only
  where adjudication occurred). For a reviewed case that is genuinely unresolved,
  use status unresolved, primary UNCERTAIN_NEEDS_ADJUDICATION, low confidence, and
  an explanatory note. Do not change gold labels, predictions, IDs or texts.
- Review all selected cases before finalization, including imported AI-assisted
  proposals. Status is a reviewer attestation, not automated proof of who reviewed.
- Do not force a mechanism for uncertain cases. Their frequency is reported
  separately. Representative examples omit unresolved and low-confidence cases.

```powershell
python scripts/16_error_analysis.py --finalize-review
```

The command refuses partial reviews, altered case data, invalid codes and old
sample-policy bundles. It also refuses to overwrite previously finalized outputs.
It does not retrain or rebuild the base analysis.

## Outputs and Chapter IV

Base tables/figures: `results/tables/left_truncation_v2/` and
`results/figures/left_truncation_v2/`. The authoritative bundle and its blank
template remain in `results/runs/left_truncation_v2/stage_16/`.

1. `stage16_outcome_summary.csv`: comparison of predictions on all matched posts.
2. `stage16_context_type_crosstab.csv`: outcomes by existing context category.
3. `stage16_codebook.csv`: existing context categories and candidate mechanisms;
   retain the supplementary literature-supported documentation.
4. After finalization, `stage16_error_mechanism_summary.csv`: the row count
   `reviewed_error_cases_n` and `pct_of_all_reviewed_error_cases` include the
   explicit unresolved category. The legacy-named mechanism-coded count and
   percentage fields exclude unresolved cases and use the resolved denominator.
5. `stage16_representative_reviewed_cases.csv`: candidate illustrations based on
   human-reviewed, supported mechanisms; manually select concise anonymized examples.

Other useful outputs: `stage16_review_population_coverage.csv` (before review),
`stage16_review_coverage_summary.csv`, `stage16_review_coverage_by_context.csv`,
`stage16_error_mechanisms_by_outcome_context_gold.csv`,
`stage16_unresolved_review_cases.csv`, `stage16_review_manifest.json`. Finalization
exports the summary CSVs into both manual_review and the versioned tables directory.

The all-error selection describes this 900-post matched cohort. It does not support
claiming prevalence in unseen X posts or causal attribution to internal model
mechanisms. A prediction transition is computed relative to the fixed gold label;
a linguistically ambiguous gold label should be documented rather than changed
within Stage 16. Only parents included in the selected model's actual input may be
used as evidence for a hypothesized context effect.

The former --target-review-sample-size and --review-seed options no longer apply.
