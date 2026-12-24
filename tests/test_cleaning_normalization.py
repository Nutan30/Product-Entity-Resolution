import unittest

import numpy as np

from src.cleaning import clean_price, clean_text
from src.normalization import normalize_text


class CleaningNormalizationTests(unittest.TestCase):
    def test_clean_text_removes_markup_and_normalizes_punctuation(self):
        self.assertEqual(
            clean_text("<b>Mac's</b> Pro &amp; More! 12.50"),
            "macs pro more 12.50",
        )
        self.assertEqual(clean_text(None), "")

    def test_clean_price_returns_numeric_values_or_nan(self):
        self.assertEqual(clean_price("$1,299.99"), 1299.99)
        self.assertTrue(np.isnan(clean_price(None)))
        self.assertTrue(np.isnan(clean_price("0")))

    def test_normalize_text_expands_known_abbreviations_and_removes_stop_words(self):
        self.assertEqual(
            normalize_text("win pro v 3.0 software edition"),
            "windows professional 3",
        )


if __name__ == "__main__":
    unittest.main()
