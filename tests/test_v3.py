import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker.features.price import FEATURES, INPUTS, price_features, softmax
from avito_ranker.pipelines.v3 import blend, read_base
from avito_ranker.features.titles import NAMES, embed, fit_titles


class PriceContextTests(unittest.TestCase):
    def test_constant_listings_and_no_history(self):
        rows = np.zeros((3, len(INPUTS)))
        rows[:, INPUTS.index("price_vs_user_logcat_median_7d")] = np.nan
        result = price_features(rows)
        self.assertEqual(result.shape, (3, len(FEATURES)))
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result, 0, atol=1e-6)
        np.testing.assert_allclose(softmax(np.array([901., 901.])), [0.5, 0.5])

    def test_order_does_not_change_features(self):
        rows = np.random.default_rng(42).random((7, len(INPUTS)))
        order = [5, 1, 0, 3, 6, 4, 2]
        np.testing.assert_allclose(price_features(rows)[order], price_features(rows[order]), atol=1e-6)

    def test_title_model_uses_only_first_day(self):
        rows = pl.DataFrame({
            "day": [0] * 10 + [1] * 10,
            "item_id": [str(i) for i in range(20)],
            "category": [10] * 20,
            "title": ["Руль синий"] * 10 + ["Красный велосипед"] * 10,
            "query": ["Руль"] * 20,
            "price": [1200.] * 10 + [100000.] * 10,
            "item_age_days": [5.] * 20, "pctr": [0.1] * 20,
        })
        model = fit_titles(rows)
        vocab, _, _, _, means = model
        self.assertIn("руль", vocab)
        self.assertNotIn("велос", vocab)
        self.assertAlmostEqual(means[10, 0], np.log1p(1200))
        values = embed(rows, model)
        self.assertEqual(values.shape, (20, len(NAMES)))
        self.assertTrue(np.isfinite(values).all())

    def test_blending_and_csv_alignment(self):
        self.assertAlmostEqual(blend(1, 0, 0, 0), 0.5)
        self.assertAlmostEqual(blend(1, 1, 1, 1), 1.0)
        rows = pl.DataFrame({"search_id": ["s", "s"], "item_id": ["a", "b"], "score": [0.6, 0.1]})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "base.csv"
            rows.reverse().write_csv(path)
            np.testing.assert_allclose(read_base(path, rows), [0.6, 0.1])
            rows.head(1).write_csv(path)
            with self.assertRaises(ValueError):
                read_base(path, rows)


if __name__ == "__main__":
    unittest.main()
