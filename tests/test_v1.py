import unittest

import numpy as np
import polars as pl

from avito_ranker.models.boosting import listwise_loss
from avito_ranker.submission import submission_frame
from avito_ranker.features.text import COLUMNS, text_features


class SolutionTests(unittest.TestCase):
    def test_group_loss(self):
        objective = listwise_loss(np.array([1, 3, 0, 1, 0]), np.array([3, 2]))
        grad, hess = objective(np.array([800., 800., 800., -800., -800.]), None)
        ideal = 3 + 1 / np.log2(3)
        expected = [(4 / 3 - y) / ideal for y in [1, 3, 0]]
        np.testing.assert_allclose(grad, expected + [-0.5, 0.5])
        self.assertTrue((hess > 0).all())

    def test_submission_order(self):
        sample = pl.DataFrame({"search_id": ["a", "b"], "item_id": ["i", "i"], "score": [0, 0]})
        result = submission_frame(sample, sample.reverse(), [0.1, 0.2])
        self.assertEqual(result["score"].to_list(), [0.2, 0.1])
        with self.assertRaises(ValueError):
            submission_frame(sample, sample.head(1), [0.3])

    def test_text_order_and_missing_titles(self):
        frame = pl.DataFrame({
            "search_id": ["a", "a", "b"],
            "query": ["ёж42", "ёж42", None],
            "title": [None, "Еж 42", "пример"],
        })
        values = text_features(frame, workers=1)
        np.testing.assert_allclose(values[:, COLUMNS.index("word_recall")], [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
