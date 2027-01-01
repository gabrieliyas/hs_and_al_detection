"""Unit tests for Stage 16's deterministic case/outcome/sample helpers."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
from unittest.mock import patch
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "16_error_analysis.py"
SPEC = importlib.util.spec_from_file_location("stage16_error_analysis", SCRIPT)
stage16 = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(stage16)


def _soft_probs(preds: list[int], correct_mass: float = 0.80) -> np.ndarray:
    rows = []
    for pred in preds:
        row = np.full(3, (1.0 - correct_mass) / 2)
        row[pred] = correct_mass
        rows.append(row)
    return np.asarray(rows, dtype=float)


def _fake_upstream(*, c_best: int = 2) -> dict:
    labels = [0, 1, 2] * 4
    # Outcome patterns include both correct, context fixes, context-introduced,
    # and both-wrong cases, with each gold class represented.
    pred0 = [0, 1, 2, 1, 1, 0, 0, 2, 2, 0, 0, 1]
    pred_best = [0, 2, 2, 1, 1, 1, 2, 2, 0, 0, 1, 1]
    fold = [i % 5 for i in range(len(labels))]
    matched = pd.DataFrame({
        "post_id": [f"p{i:03d}" for i in range(len(labels))],
        "label": [{0: "N", 1: "AL", 2: "HS"}[v] for v in labels],
        "fold": fold,
        "parent_4": [f"parent4-{i}" for i in range(len(labels))],
        "parent_3": [f"parent3-{i}" for i in range(len(labels))],
        "parent_2": [f"parent2-{i}" for i in range(len(labels))],
        "parent_1": [f"parent1-{i}" for i in range(len(labels))],
        "target_text": [f"target-{i}" for i in range(len(labels))],
        "context_type": ["reply", "quotation", "sarcasm"] * 4,
        "context_needed": [1, 0, 1] * 4,
        "context_size_available": [4] * len(labels),
        "target_group": ["group-a"] * len(labels),
        "target_group_attribute": ["attribute-x"] * len(labels),
        "collection_method": ["method"] * len(labels),
        "keyword_used": ["keyword"] * len(labels),
        "post_date": ["2025-01-01"] * len(labels),
    })
    probs0 = _soft_probs(pred0)
    probs_best = _soft_probs(pred_best)
    if c_best == 0:
        probs_best = probs0.copy()
    return {
        "matched": matched,
        "gold": np.asarray(labels, dtype=np.int64),
        "gold_ids": matched["post_id"].tolist(),
        "folds": np.asarray(fold, dtype=np.int64),
        "backbone": "indobertweet",
        "c_best": c_best,
        "same_condition": c_best == 0,
        "probabilities": {0: probs0, c_best: probs_best},
    }


def _check_outcome_labels_use_gold_labels_and_distinguish_error_directions():
    gold = np.array([0, 1, 2, 1, 0])
    c0 = np.array([0, 0, 2, 1, 1])
    cb = np.array([0, 1, 2, 2, 2])
    outcomes = stage16._outcome_labels(gold, c0, cb, same_condition=False)
    assert outcomes == ["both_correct", "context_fixed_error", "both_correct", "context_introduced_error", "both_wrong"]


def _check_same_context_outcome_does_not_claim_context_gain_or_loss():
    gold = np.array([0, 1, 2])
    pred = np.array([0, 2, 2])
    assert stage16._outcome_labels(gold, pred, pred, same_condition=True) == [
        "same_condition_correct", "same_condition_wrong", "same_condition_correct"
    ]


def _check_ledger_includes_gold_predictions_probabilities_and_original_text():
    upstream = _fake_upstream()
    ledger = stage16._build_case_ledger(upstream)
    assert len(ledger) == len(upstream["matched"])
    assert set(ledger["gold_label"]) == {"N", "AL", "HS"}
    assert set(ledger["comparison_outcome"]) == {"both_correct", "context_fixed_error", "context_introduced_error", "both_wrong"}
    assert {"c0_prob_N", "c0_prob_AL", "c0_prob_HS", "c_best_prob_N", "c_best_prob_AL", "c_best_prob_HS"}.issubset(ledger.columns)
    assert ledger.loc[0, "target_text"] == "target-0"
    assert ledger.loc[0, "parent_1"] == "parent1-0"
    assert np.allclose(ledger["c0_confidence"], 0.8)
    assert np.array_equal(ledger["c0_correct"].to_numpy(dtype=bool), (upstream["probabilities"][0].argmax(axis=1) == upstream["gold"]))


def _check_review_census_is_deterministic_and_excludes_controls():
    ledger = stage16._build_case_ledger(_fake_upstream())
    a, details_a = stage16._select_review_sample(ledger)
    b, details_b = stage16._select_review_sample(ledger.sample(frac=1, random_state=17))
    assert a["post_id"].tolist() == b["post_id"].tolist()
    assert details_a == details_b
    expected = ledger.loc[ledger["c0_error"] | ledger["c_best_error"], "post_id"]
    assert set(a["post_id"]) == set(expected)
    assert a["post_id"].is_unique
    assert set(a["comparison_outcome"]) == {"context_fixed_error", "context_introduced_error", "both_wrong"}
    assert a["adjudication_status"].eq("not_reviewed").all()
    assert a["primary_error_mechanism"].eq("").all()
    assert a["stratum_population_n"].equals(a["stratum_selected_n"])
    assert details_a["eligible_error_cases_n"] == len(expected)
    assert details_a["excluded_correct_cases_n"] == len(ledger) - len(expected)
    coverage = stage16._review_population_coverage(ledger, a)
    assert coverage["selected_for_review_n"].sum() == len(expected)


def _check_metric_tables_and_context_cross_tabs_include_gold_label_denominators():
    upstream = _fake_upstream()
    ledger = stage16._build_case_ledger(upstream)
    with patch.object(stage16, "N_BOOTSTRAP", 75):
        metrics = stage16._metrics_tables(ledger, upstream)
    assert set(metrics["evaluation_summary"]["evaluation_model"]) == {"C0", "C_best"}
    assert set(metrics["per_class_metrics"]["class_code"]) == {"N", "AL", "HS"}
    assert len(metrics["confusion_matrix"]) == 18
    assert set(metrics["paired_bootstrap"]["metric"]) == {"macro_f1", "f1_N", "f1_AL", "f1_HS"}
    outcomes = stage16._outcome_tables(ledger, upstream)
    assert outcomes["outcome_summary"]["count"].sum() == len(ledger)
    assert set(outcomes["outcome_by_gold_label"]["gold_label"]) == {"N", "AL", "HS"}
    context = stage16._context_type_tables(ledger, upstream)
    assert context["context_type_crosstab"]["n_examples"].sum() == len(ledger)
    assert {"gold_N_n", "gold_AL_n", "gold_HS_n", "context_fixed_error_n", "context_introduced_error_n"}.issubset(context["context_type_crosstab"].columns)
    assert context["context_type_by_gold"]["n_examples"].sum() == len(ledger)


def _check_codebook_preserves_dataset_context_types_and_candidate_mechanisms():
    ledger = stage16._build_case_ledger(_fake_upstream())
    codebook = stage16._make_codebook(ledger)
    families = set(codebook["code_family"])
    assert "dataset_context_type" in families
    assert "candidate_error_mechanism" in families
    assert "review_status" in families
    assert set(codebook.loc[codebook["code_family"] == "dataset_context_type", "code"]) == {"reply", "quotation", "sarcasm"}
    assert len(codebook[codebook["code_family"] == "candidate_error_mechanism"]) == 7


def _check_c0_best_edge_case_marks_context_comparison_unavailable():
    upstream = _fake_upstream(c_best=0)
    ledger = stage16._build_case_ledger(upstream)
    assert ledger["comparison_available"].eq(False).all()
    assert set(ledger["comparison_outcome"]) == {"same_condition_correct", "same_condition_wrong"}
    context_tables = stage16._context_type_tables(ledger, upstream)
    assert context_tables["context_type_crosstab"]["comparison_available"].eq(False).all()


def _complete_review(template):
    rows = template.copy()
    rows["primary_error_mechanism"] = "REFERENT_OR_TARGET_RESOLUTION"
    rows["reviewer_confidence"] = "high"
    rows["review_notes"] = "Synthetic fixture: explicit evidence."
    rows["adjudication_status"] = "reviewed"
    return rows


class Stage16Tests(unittest.TestCase):
    def test_outcomes(self):
        _check_outcome_labels_use_gold_labels_and_distinguish_error_directions()

    def test_same_context(self):
        _check_same_context_outcome_does_not_claim_context_gain_or_loss()

    def test_ledger(self):
        _check_ledger_includes_gold_predictions_probabilities_and_original_text()

    def test_review_census(self):
        _check_review_census_is_deterministic_and_excludes_controls()

    def test_metrics(self):
        _check_metric_tables_and_context_cross_tabs_include_gold_label_denominators()

    def test_codebook(self):
        _check_codebook_preserves_dataset_context_types_and_candidate_mechanisms()

    def test_same_context_ledger(self):
        _check_c0_best_edge_case_marks_context_comparison_unavailable()
        ledger = stage16._build_case_ledger(_fake_upstream(c_best=0))
        sample, _ = stage16._select_review_sample(ledger)
        self.assertTrue(sample["comparison_outcome"].eq("same_condition_wrong").all())

    def test_coverage_zero_errors(self):
        upstream = _fake_upstream()
        perfect = _soft_probs(upstream["gold"].tolist())
        upstream["probabilities"] = {0: perfect, upstream["c_best"]: perfect}
        ledger = stage16._build_case_ledger(upstream)
        template, details = stage16._select_review_sample(ledger)
        self.assertEqual(len(template), 0)
        self.assertEqual(details["excluded_correct_cases_n"], len(ledger))
        self.assertTrue(stage16._review_population_coverage(ledger, template)["pct_of_eligible_selected"].isna().all())

    def test_invalid_outcome_rejected(self):
        ledger = stage16._build_case_ledger(_fake_upstream())
        ledger.loc[0, "comparison_outcome"] = "both_wrong"
        with self.assertRaisesRegex(ValueError, "does not agree"):
            stage16._select_review_sample(ledger)

    def test_reuse_review_preserves_only_annotations_and_requires_verification(self):
        ledger = stage16._build_case_ledger(_fake_upstream())
        template, _ = stage16._select_review_sample(ledger)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "previous.csv"
            old = _complete_review(template.iloc[:2])
            controls = ledger.loc[ledger["comparison_outcome"] == "both_correct"].head(1).copy()
            for field in stage16.REVIEW_FIELDS:
                controls[field] = ""
            controls["primary_error_mechanism"] = stage16.LEGACY_CONTROL_CODE
            old = pd.concat([old, controls], ignore_index=True)
            stage16._write_csv(path, old)
            editable, info = stage16._reuse_review_annotations(ledger, template, path)
            self.assertEqual(info["imported_error_annotations_n"], 2)
            self.assertEqual(info["excluded_archived_correct_cases_n"], 1)
            self.assertEqual(int(editable["adjudication_status"].eq("needs_human_verification").sum()), 2)
            pd.testing.assert_frame_equal(editable[list(ledger.columns)], template[list(ledger.columns)])
            self.assertTrue(template["primary_error_mechanism"].eq("").all())
            old.loc[0, "target_text"] = "changed text"
            stage16._write_csv(path, old)
            with self.assertRaisesRegex(ValueError, "target_text"):
                stage16._reuse_review_annotations(ledger, template, path)

    def test_filename_contract(self):
        names = stage16._canonical_table_names({name: pd.DataFrame() for name in stage16.LEGACY_TABLE_NAMES})
        self.assertIn("stage16_context_type_by_gold_label.csv", names)
        self.assertIn("stage16_outcome_summary.csv", names)
        self.assertIn("stage16_evaluation_summary.csv", names)
        self.assertTrue(set(names).issubset(stage16._expected_output_names()))

    def _finalization_fixture(self, root, stack):
        ledger = stage16._build_case_ledger(_fake_upstream())
        sample, _ = stage16._select_review_sample(ledger)
        bundle = root / "run"
        stage16._write_csv(bundle / "stage16_all_oof_cases.csv", ledger)
        stage16._write_csv(bundle / "stage16_manual_review_sample_template.csv", sample)
        stack.enter_context(patch.object(stage16, "STAGE_ROOT", bundle))
        stack.enter_context(patch.object(stage16, "REVIEW_DIR", root / "manual_review"))
        stack.enter_context(patch.object(stage16, "TABLES_DIR", root / "tables"))
        # Fixture deliberately stubs upstream manifest checks; the finalizer's
        # case integrity, completeness and publication logic are exercised.
        stack.enter_context(patch.object(stage16, "_verify_stage_bundle", return_value={
            "fingerprint": "fixture", "manifest": {"config": {"review_sample": {"policy": stage16.REVIEW_POLICY}}}}))
        return sample, root / "edited.csv"

    def test_finalize_full_coverage_separates_unresolved(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            sample, path = self._finalization_fixture(Path(temp), stack)
            completed = _complete_review(sample)
            completed.loc[0, ["primary_error_mechanism", "reviewer_confidence", "adjudication_status"]] = [stage16.UNCERTAIN_CODE, "low", "unresolved"]
            stage16._write_csv(path, completed)
            doc = stage16._summarize_review_annotations(path)
            self.assertEqual(doc["completed_reviewed_cases_n"], len(sample))
            self.assertEqual(doc["mechanism_coded_error_cases_n"], len(sample)-1)
            self.assertEqual(doc["unresolved_error_cases_n"], 1)
            summary = pd.read_csv(stage16.REVIEW_DIR / "stage16_error_mechanism_summary.csv")
            self.assertEqual(summary["reviewed_error_cases_n"].sum(), len(sample))
            self.assertEqual(summary["mechanism_coded_error_cases_n"].sum(), len(sample)-1)
            rep = pd.read_csv(stage16.REVIEW_DIR / "stage16_representative_reviewed_cases.csv")
            self.assertNotIn(stage16.UNCERTAIN_CODE, rep["primary_error_mechanism"].tolist())
            with self.assertRaises(FileExistsError):
                stage16._summarize_review_annotations(path)

    def test_finalize_refuses_pending_or_modified_rows(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            sample, path = self._finalization_fixture(Path(temp), stack)
            completed = _complete_review(sample)
            completed.loc[0, "adjudication_status"] = "needs_human_verification"
            stage16._write_csv(path, completed)
            with self.assertRaisesRegex(ValueError, "still need human verification"):
                stage16._summarize_review_annotations(path)
            completed.loc[0, "adjudication_status"] = "reviewed"
            completed.loc[0, "gold_label"] = "HS" if completed.loc[0, "gold_label"] != "HS" else "N"
            stage16._write_csv(path, completed)
            with self.assertRaisesRegex(ValueError, "gold_label"):
                stage16._summarize_review_annotations(path)

    def test_finalize_rejects_wrong_uncertain_status_and_missing_case(self):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            sample, path = self._finalization_fixture(Path(temp), stack)
            completed = _complete_review(sample)
            completed.loc[0, "primary_error_mechanism"] = stage16.UNCERTAIN_CODE
            stage16._write_csv(path, completed)
            with self.assertRaisesRegex(ValueError, "unresolved"):
                stage16._summarize_review_annotations(path)
            stage16._write_csv(path, completed.iloc[1:])
            with self.assertRaisesRegex(ValueError, "post_id set"):
                stage16._summarize_review_annotations(path)


if __name__ == "__main__":
    unittest.main()
