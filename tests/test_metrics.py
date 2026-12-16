import math
import unittest

import polars as pl

from avito_ranker.metrics import ndcg_at_10


class MetricTests(unittest.TestCase):
    def test_ties_gain_and_inactive_search(self):
        frame = pl.DataFrame({
            "search_id": ["a", "a", "b", "c"],
            "item_id": ["z", "a", "x", "y"],
            "target": [3, 1, 0, 3],
            "score": [0.5, 0.5, 1.0, -1.0],
        })
        d = 1 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_10(frame), ((1 + 3*d) / (3 + d) + 1) / 2)

    def test_cutoff(self):
        frame = pl.DataFrame({
            "search_id": ["a"] * 11,
            "item_id": list("abcdefghijk"),
            "target": [0] * 10 + [3],
            "score": [0] * 11,
        })
        self.assertEqual(ndcg_at_10(frame), 0)
        self.assertEqual(ndcg_at_10(frame.with_columns(score=pl.col("target"))), 1)

    def test_invalid_score(self):
        frame = pl.DataFrame({"search_id": ["a"], "item_id": ["b"], "target": [1], "score": [float("inf")]})
        with self.assertRaises(ValueError):
            ndcg_at_10(frame)


if __name__ == "__main__":
    unittest.main()
