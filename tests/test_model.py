import unittest

import numpy as np
import pandas as pd

from src.features import FEATURE_COLUMNS
from src.model import train_and_select_models, tune_model_threshold


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.assignments = pd.DataFrame({
            "source": ["amazon"] * 8 + ["google"] * 8,
            "record_id": [f"a{i}" for i in range(8)] + [f"g{i}" for i in range(8)],
            "split": ["train"] * 6 + ["validation"] * 2
            + ["train"] * 6 + ["validation"] * 2,
        })
        self.truth = pd.DataFrame({
            "idAmazon": ["a0", "a2", "a5", "a6"],
            "idGoogleBase": ["g0", "g2", "g4", "g6"],
        })
        self.train = self._features(
            ["train"] * 6,
            [1, 0, 1, 0, 0, 0],
            [f"a{index}" for index in range(6)],
            [f"g{index}" for index in range(6)],
        )
        self.validation = self._features(
            ["validation"] * 4,
            [1, 0, 1, 0],
            ["a6", "a6", "a7", "a7"],
            ["g6", "g7", "g6", "g7"],
        )

    @staticmethod
    def _features(splits, labels, amazon_ids, google_ids):
        count = len(labels)
        if isinstance(amazon_ids, str):
            amazon_ids = [f"{amazon_ids}{index // 2}" for index in range(count)]
        if isinstance(google_ids, str):
            google_ids = [f"{google_ids}{index // 2}" for index in range(count)]
        frame = pd.DataFrame({
            "idAmazon": amazon_ids,
            "idGoogleBase": google_ids,
            "split": splits,
            "is_match": labels,
        })
        for column in FEATURE_COLUMNS:
            frame[column] = 0.0
        frame.loc[np.asarray(labels) == 1, "name_jaro_winkler"] = 1.0
        return frame

    def test_selects_settings_and_threshold_with_validation_and_counts_blocking_misses(self):
        result = train_and_select_models(
            self.train,
            self.validation,
            self.truth,
            self.assignments,
        )

        self.assertIn(result["selected_model"], {"logistic_regression", "random_forest", "lightgbm"})
        for model in result["models"].values():
            self.assertEqual(model["train_metrics"]["true_pairs"], 3)
            self.assertEqual(model["train_metrics"]["blocking_misses"], 1)
            self.assertEqual(model["validation_metrics"]["true_pairs"], 1)
            self.assertEqual(model["validation_metrics"]["blocking_misses"], 0)
        self.assertEqual(
            set(result["models"]["logistic_regression"]["explanations"]["feature"]),
            set(FEATURE_COLUMNS),
        )
        self.assertEqual(
            set(result["models"]["random_forest"]["explanations"]["feature"]),
            set(FEATURE_COLUMNS),
        )

    def test_threshold_tuning_rejects_non_validation_rows(self):
        with self.assertRaises(ValueError):
            tune_model_threshold(
                [0.9, 0.1, 0.8, 0.2],
                self.validation.assign(split="train"),
                self.truth,
                self.assignments,
            )

    def test_rejects_non_finite_model_features(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            train_and_select_models(
                self.train.assign(name_jaro_winkler=np.nan),
                self.validation,
                self.truth,
                self.assignments,
            )


if __name__ == "__main__":
    unittest.main()
