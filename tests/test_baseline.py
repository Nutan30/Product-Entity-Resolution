import unittest

import pandas as pd

from src.baseline import (
    evaluate_predictions,
    evaluate_rule_split,
    exact_name_pairs,
    missed_true_pairs,
    rule_scores,
    tune_rule_threshold,
)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.assignments = pd.DataFrame({
            "source": ["amazon"] * 6 + ["google"] * 6,
            "record_id": ["a1", "a2", "a3", "a4", "a5", "a6",
                          "g1", "g2", "g3", "g4", "g5", "g6"],
            "split": (
                ["train"] * 4 + ["validation"] * 2
                + ["train"] * 4 + ["validation"] * 2
            ),
        })
        self.truth = pd.DataFrame({
            "idAmazon": ["a1", "a2", "a3", "a5", "a6"],
            "idGoogleBase": ["g1", "g2", "g3", "g5", "g6"],
        })

    def test_exact_name_baseline_returns_all_equal_name_combinations(self):
        amazon = pd.DataFrame({
            "id": ["a1", "a2", "a3", "a4", "a5"],
            "name_norm": ["same name", "same name", "single", "", "same name"],
        })
        google = pd.DataFrame({
            "id": ["g1", "g2", "g3", "g4", "g5"],
            "name_norm": ["same name", "same name", "single", "", "same name"],
        })

        pairs = exact_name_pairs(amazon, google, self.assignments, "train")

        pair_set = set(zip(pairs["idAmazon"], pairs["idGoogleBase"]))
        self.assertEqual(len(pair_set), 7)
        self.assertIn(("a1", "g1"), pair_set)
        self.assertIn(("a1", "g2"), pair_set)
        self.assertIn(("a1", "g5"), pair_set)
        self.assertIn(("a2", "g1"), pair_set)
        self.assertIn(("a2", "g2"), pair_set)
        self.assertIn(("a2", "g5"), pair_set)
        self.assertIn(("a3", "g3"), pair_set)
        self.assertNotIn(("a4", "g4"), pair_set)
        self.assertNotIn(("a5", "g5"), pair_set)

    def test_metrics_include_blocking_misses_as_false_negatives(self):
        candidates = pd.DataFrame({
            "idAmazon": ["a1"],
            "idGoogleBase": ["g1"],
        })
        predictions = candidates.copy()

        metrics = evaluate_predictions(
            predictions,
            self.truth,
            self.assignments,
            "train",
            candidate_pairs=candidates,
        )

        self.assertEqual(metrics["true_pairs"], 3)
        self.assertEqual(metrics["true_positives"], 1)
        self.assertEqual(metrics["false_negatives"], 2)
        self.assertEqual(metrics["blocking_misses"], 2)
        self.assertEqual(metrics["classifier_misses"], 0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertAlmostEqual(metrics["recall"], 1 / 3)

    def test_predictions_and_candidates_may_use_google_from_another_split(self):
        pairs = pd.DataFrame({
            "idAmazon": ["a5"],
            "idGoogleBase": ["g1"],
        })

        metrics = evaluate_predictions(
            pairs,
            self.truth,
            self.assignments,
            "validation",
            candidate_pairs=pairs,
        )

        self.assertEqual(metrics["true_positives"], 0)
        self.assertEqual(metrics["false_positives"], 1)

    def test_threshold_is_selected_on_validation_using_f0_5(self):
        validation_features = pd.DataFrame({
            "idAmazon": ["a5", "a5"],
            "idGoogleBase": ["g5", "g6"],
            "split": ["validation", "validation"],
            "name_jaro_winkler": [1.0, 0.5],
            "name_token_set": [1.0, 0.5],
            "name_tfidf_cosine": [1.0, 0.5],
            "manufacturer_match": [1, 0],
        })
        validation_truth = pd.DataFrame({
            "idAmazon": ["a5", "a6"],
            "idGoogleBase": ["g5", "g6"],
        })

        chosen = tune_rule_threshold(
            validation_features,
            validation_truth,
            self.assignments,
        )

        self.assertEqual(chosen["threshold"], 1.0)
        self.assertAlmostEqual(chosen["f0_5"], 0.8333333333333334)
        with self.assertRaises(ValueError):
            tune_rule_threshold(
                validation_features.assign(split="train"),
                validation_truth,
                self.assignments,
            )

    def test_rule_metrics_count_candidates_lost_to_blocking(self):
        features = pd.DataFrame({
            "idAmazon": ["a5"],
            "idGoogleBase": ["g5"],
            "split": ["validation"],
            "name_jaro_winkler": [1.0],
            "name_token_set": [1.0],
            "name_tfidf_cosine": [1.0],
            "manufacturer_match": [1],
        })

        metrics = evaluate_rule_split(
            features,
            self.truth,
            self.assignments,
            "validation",
            threshold=0.8,
        )

        self.assertEqual(metrics["true_pairs"], 2)
        self.assertEqual(metrics["true_positives"], 1)
        self.assertEqual(metrics["blocking_misses"], 1)
        self.assertEqual(metrics["false_negatives"], 1)

    def test_missed_true_pairs_are_split_specific(self):
        candidates = pd.DataFrame({
            "idAmazon": ["a1", "a5"],
            "idGoogleBase": ["g1", "g5"],
        })

        misses = missed_true_pairs(
            self.truth,
            candidates,
            self.assignments,
            "train",
        )

        self.assertEqual(set(zip(misses["idAmazon"], misses["idGoogleBase"])), {
            ("a2", "g2"),
            ("a3", "g3"),
        })

    def test_rule_score_is_an_interpretable_weighted_average(self):
        features = pd.DataFrame({
            "name_jaro_winkler": [1.0],
            "name_token_set": [0.8],
            "name_tfidf_cosine": [0.5],
            "manufacturer_match": [1],
        })

        self.assertAlmostEqual(rule_scores(features).iloc[0], 0.84)


if __name__ == "__main__":
    unittest.main()
