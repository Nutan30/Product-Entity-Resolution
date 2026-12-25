import unittest

import numpy as np
import pandas as pd

from src.features import (
    FEATURE_COLUMNS,
    add_match_labels,
    create_pair_features,
    fit_name_vectorizer,
)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.amazon = pd.DataFrame({
            "id": ["a1", "a2", "a3"],
            "name_norm": ["alpha camera", "zzzz item", "test product"],
            "manu_clean": ["acme", None, "other"],
            "price_clean": [100.0, np.nan, 70.0],
        })
        self.google = pd.DataFrame({
            "id": ["g1", "g2", "g3"],
            "name_norm": ["alpha camera", "zzzz item", "test product"],
            "manu_clean": ["ACME", "", "other"],
            "price_clean": [100.0, 80.0, 70.0],
            "price_currency": ["", "", "GBP"],
        })
        self.assignments = pd.DataFrame({
            "source": ["amazon"] * 3 + ["google"] * 3,
            "record_id": ["a1", "a2", "a3", "g1", "g2", "g3"],
            "split": ["train", "validation", "test"] * 2,
        })
        self.candidates = pd.DataFrame({
            "idAmazon": ["a1", "a2", "a3"],
            "idGoogleBase": ["g1", "g2", "g3"],
        })

    def test_vectorizer_uses_training_names_only(self):
        vectorizer = fit_name_vectorizer(
            self.amazon,
            self.google,
            self.assignments,
        )

        self.assertNotIn("zz", vectorizer.vocabulary_)

    def test_features_handle_missing_values_and_non_usd_prices(self):
        vectorizer = fit_name_vectorizer(
            self.amazon,
            self.google,
            self.assignments,
        )
        features = create_pair_features(
            self.candidates,
            self.amazon,
            self.google,
            self.assignments,
            vectorizer,
        )

        self.assertEqual(features.loc[0, "name_jaro_winkler"], 1.0)
        self.assertEqual(features.loc[0, "name_token_set"], 1.0)
        self.assertEqual(features.loc[0, "manufacturer_match"], 1)
        self.assertEqual(features.loc[0, "price_missing"], 0)
        self.assertEqual(features.loc[1, "manufacturer_missing"], 1)
        self.assertEqual(features.loc[1, "price_missing"], 1)
        self.assertEqual(features.loc[2, "price_currency_mismatch"], 1)
        self.assertEqual(features.loc[2, "price_difference"], 0.0)
        self.assertEqual(features.loc[0, "brand_match"], 1)
        self.assertEqual(features.loc[1, "brand_missing"], 1)
        self.assertEqual(features.loc[0, "number_jaccard"], 0.0)
        self.assertEqual(features.loc[0, "number_conflict"], 0)
        self.assertEqual(features.loc[0, "model_code_match"], 0)
        self.assertTrue(np.isfinite(features[FEATURE_COLUMNS].to_numpy()).all())

    def test_match_labels_stay_aligned_with_candidate_order(self):
        vectorizer = fit_name_vectorizer(
            self.amazon,
            self.google,
            self.assignments,
        )
        features = create_pair_features(
            self.candidates,
            self.amazon,
            self.google,
            self.assignments,
            vectorizer,
        )
        truth = pd.DataFrame({
            "idAmazon": ["a1", "a3"],
            "idGoogleBase": ["g1", "g3"],
        })

        labeled = add_match_labels(features, truth)

        self.assertEqual(labeled["is_match"].tolist(), [1, 0, 1])
        self.assertEqual(labeled["idAmazon"].tolist(), self.candidates["idAmazon"].tolist())

    def test_features_use_amazon_split_when_google_is_in_another_split(self):
        vectorizer = fit_name_vectorizer(
            self.amazon,
            self.google,
            self.assignments,
        )
        candidates = pd.DataFrame({
            "idAmazon": ["a1"],
            "idGoogleBase": ["g2"],
        })

        features = create_pair_features(
            candidates,
            self.amazon,
            self.google,
            self.assignments,
            vectorizer,
        )

        self.assertEqual(features.loc[0, "split"], "train")


if __name__ == "__main__":
    unittest.main()
