import unittest

import numpy as np
import polars as pl

from avito_ranker.features.expanded import extra_text, history, phonetic
from avito_ranker.features.neighbors import PAIR_FEATURES, compare_items
from avito_ranker.models.neural import normalize
from avito_ranker.pipelines.v2 import blend


class ExpandedTests(unittest.TestCase):
    def test_only_earlier_impressions(self):
        rows = pl.DataFrame({
            "search_id": ["c", "a", "b", "d", "e"],
            "item_id": ["i"] * 5,
            "item_age_days": [2.0, 1.0, 2.0, 3.0, 4.0],
            "pctr": [0.25, 0.125, 0.5, 0.75, 0.25],
            "day": [0, 0, 0, 0, 1],
            "query": ["q"] * 5,
            "user_views_7d": [1] * 5,
        })
        result = history(rows)
        self.assertEqual(result["prev_count"].to_list(), [1, 0, 1, 2, 0])
        self.assertEqual(result["prev_pctr"].to_list(), [0.125, None, 0.125, 0.375, None])
        cropped = rows.filter(pl.col("item_age_days") <= 2)
        self.assertTrue(history(cropped).equals(result.head(3)))

    def test_transliteration_and_text_order(self):
        self.assertEqual(phonetic("хоккей"), phonetic("hokkei"))
        rows = pl.DataFrame({
            "search_id": ["a", "a", "b"], "query": ["сони", "сони", None],
            "title": ["Sony", "Другое", None],
        })
        result = extra_text(rows, 1)
        self.assertEqual(result["transidf"].to_list(), [1, 0, 0])

    def test_one_candidate(self):
        pair = compare_items(([None], [0.0], [0.0], [5.0], [0.0], [None]))
        self.assertEqual(pair.shape, (1, len(PAIR_FEATURES)))
        self.assertTrue(np.isfinite(pair).all())

    def test_scale_from_train_only(self):
        x = np.array([[1., 1.], [3., 1.]])
        valid = np.array([[6., np.nan]])
        normalize(x, valid)
        np.testing.assert_allclose(x, [[-1., 0.], [1., 0.]])
        np.testing.assert_allclose(valid, [[4., -5.]])

    def test_ensemble_weights(self):
        self.assertAlmostEqual(blend(1, 1, 1, 0), 0.5)
        self.assertAlmostEqual(blend(0, 0, 0, 1), 0.5)


if __name__ == "__main__":
    unittest.main()
