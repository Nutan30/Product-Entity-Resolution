import unittest

import pandas as pd

from src.splitting import (
    assign_splits,
    filter_candidates_by_split,
    measure_split_completeness,
    select_smallest_k,
)


class SplittingTests(unittest.TestCase):
    def setUp(self):
        self.amazon = pd.DataFrame({"id": [f"a{i}" for i in range(12)]})
        self.google = pd.DataFrame({"id": [f"g{i}" for i in range(12)]})
        self.truth = pd.DataFrame({
            "idAmazon": ["a0", "a0", "a1", "a2", "a3", "a4"],
            "idGoogleBase": ["g0", "g1", "g2", "g3", "g4", "g5"],
        })

    def test_true_match_components_stay_together_and_assignment_repeats(self):
        first = assign_splits(self.amazon, self.google, self.truth)
        second = assign_splits(self.amazon, self.google, self.truth)

        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), len(self.amazon) + len(self.google))
        for amazon_id, google_id in zip(
            self.truth["idAmazon"],
            self.truth["idGoogleBase"],
        ):
            amazon_split = first.loc[
                (first["source"] == "amazon") & (first["record_id"] == amazon_id),
                "split",
            ].iloc[0]
            google_split = first.loc[
                (first["source"] == "google") & (first["record_id"] == google_id),
                "split",
            ].iloc[0]
            self.assertEqual(amazon_split, google_split)

        component_ids = first.set_index(["source", "record_id"])["component_id"]
        self.assertEqual(component_ids[("amazon", "a0")], component_ids[("google", "g1")])

    def test_filter_keeps_all_candidates_for_split_amazon_records(self):
        assignments = pd.DataFrame({
            "source": ["amazon", "amazon", "google", "google"],
            "record_id": ["a1", "a2", "g1", "g2"],
            "split": ["train", "validation", "train", "test"],
        })
        candidates = {
            5: pd.DataFrame({
                "idAmazon": ["a1", "a1", "a2"],
                "idGoogleBase": ["g1", "g2", "g2"],
                "similarity": [1.0, 0.2, 0.8],
            })
        }

        result = filter_candidates_by_split(candidates, assignments)[5]

        self.assertEqual(list(zip(
            result["train"]["idAmazon"],
            result["train"]["idGoogleBase"],
        )), [("a1", "g1"), ("a1", "g2")])
        self.assertEqual(list(zip(
            result["validation"]["idAmazon"],
            result["validation"]["idGoogleBase"],
        )), [("a2", "g2")])
        self.assertTrue(result["test"].empty)

    def test_k_selection_uses_only_train_and_validation_metrics(self):
        metrics = [
            {"k": 5, "split": "train", "pair_completeness": 0.97},
            {"k": 5, "split": "validation", "pair_completeness": 0.94},
            {"k": 10, "split": "train", "pair_completeness": 0.98},
            {"k": 10, "split": "validation", "pair_completeness": 0.96},
            {"k": 20, "split": "test", "pair_completeness": 0.01},
        ]

        self.assertEqual(select_smallest_k(metrics), 10)
        self.assertIsNone(select_smallest_k(metrics[:2] + [
            {"k": 20, "split": "train", "pair_completeness": 0.99},
            {"k": 20, "split": "validation", "pair_completeness": 0.94},
        ]))

    def test_split_completeness_includes_true_matches_missed_by_blocking(self):
        assignments = pd.DataFrame({
            "source": ["amazon"] * 3 + ["google"] * 3,
            "record_id": ["a1", "a2", "a3", "g1", "g2", "g3"],
            "split": ["train", "validation", "test"] * 2,
        })
        truth = pd.DataFrame({
            "idAmazon": ["a1", "a2", "a3"],
            "idGoogleBase": ["g1", "g2", "g3"],
        })
        split_candidates = {
            5: {
                "train": pd.DataFrame({
                    "idAmazon": ["a1"],
                    "idGoogleBase": ["g1"],
                }),
                "validation": pd.DataFrame(columns=["idAmazon", "idGoogleBase"]),
                "test": pd.DataFrame({
                    "idAmazon": ["a3"],
                    "idGoogleBase": ["g3"],
                }),
            }
        }

        results = measure_split_completeness(split_candidates, truth, assignments)

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["split"], "train")
        self.assertEqual(results[0]["pair_completeness"], 1.0)
        self.assertEqual(results[1]["split"], "validation")
        self.assertEqual(results[1]["true_pairs_total"], 1)
        self.assertEqual(results[1]["pair_completeness"], 0.0)


if __name__ == "__main__":
    unittest.main()
