import unittest

import pandas as pd

from src.blocking import generate_candidates, inspect_google_prices, measure_candidates


class BlockingTests(unittest.TestCase):
    def setUp(self):
        self.amazon = pd.DataFrame({
            "id": ["a1", "a2", "a3"],
            "name_norm": ["alpha camera", "beta speaker", ""],
        })
        self.google = pd.DataFrame({
            "id": ["g2", "g1", "g3"],
            "name_norm": ["alpha camera", "alpha camera", "gamma player"],
        })

    def test_candidates_are_unique_deterministic_and_respect_k(self):
        first = generate_candidates(self.amazon, self.google, (1, 2))
        second = generate_candidates(self.amazon, self.google, (1, 2))

        for k in (1, 2):
            frame = first[k]
            self.assertFalse(frame.duplicated(["idAmazon", "idGoogleBase"]).any())
            self.assertLessEqual(len(frame), 2 * k)
            self.assertEqual(
                list(zip(frame["idAmazon"], frame["idGoogleBase"])),
                list(zip(second[k]["idAmazon"], second[k]["idGoogleBase"])),
            )
        self.assertEqual(
            first[1].loc[first[1]["idAmazon"] == "a1", "idGoogleBase"].tolist(),
            ["g1"],
        )
        self.assertNotIn("a3", first[2]["idAmazon"].tolist())

    def test_metrics_use_full_gold_and_comparison_universe(self):
        candidates = {
            1: pd.DataFrame({
                "idAmazon": ["a1"],
                "idGoogleBase": ["g1"],
                "similarity": [1.0],
            })
        }
        truth = pd.DataFrame({
            "idAmazon": ["a1", "a2"],
            "idGoogleBase": ["g1", "g3"],
        })

        result = measure_candidates(candidates, truth, 3, 3)[0]

        self.assertEqual(result["true_pairs_retained"], 1)
        self.assertEqual(result["true_pairs_total"], 2)
        self.assertEqual(result["pair_completeness"], 0.5)
        self.assertAlmostEqual(result["reduction_ratio"], 8 / 9)

    def test_price_audit_identifies_currency_and_cleaner_misinterpretation(self):
        audit = inspect_google_prices(pd.DataFrame({
            "price": ["12,50 €", "9.99", "USD 14.50", None],
        }))

        self.assertEqual(audit["currency_marked_prices"], 2)
        self.assertEqual(audit["currency_codes"], {"USD": 1})
        self.assertEqual(
            audit["currency_examples"],
            [("12,50 €", 1250.0), ("USD 14.50", 14.5)],
        )


if __name__ == "__main__":
    unittest.main()
