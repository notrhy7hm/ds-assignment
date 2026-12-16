import unittest

import numpy as np
import polars as pl

from avito_ranker.metrics import KEYS
from avito_ranker.models.rerank import adjustments, keep_first, rerank
from avito_ranker.evaluation import compare
from tests.fixtures import example


class RerankTests(unittest.TestCase):
    def test_winner_is_first_lexicographically_in_tie(self):
        old = np.array([0., 1., 1., 4., 1., 2.])
        new = np.array([2., 1., 3., 4., 5., 2.])
        result = keep_first(old, new, np.array([3, 1, 2]))
        self.assertGreater(result[1], max(result[0], result[2]))
        self.assertGreater(result[5], result[4])
        np.testing.assert_array_equal(result[[0, 2, 4]], [2, 3, 5])

    def test_competitors_and_low_pctr(self):
        frame = example()
        scores = np.array([2., 0., 0., 0., 0., 0.])
        near, correction = adjustments(frame, scores)
        self.assertGreater(near[1], near[2])
        np.testing.assert_allclose(near[3:], 0, atol=1e-7)
        np.testing.assert_array_equal(correction[3:], 0)
        self.assertGreater(correction[0], correction[1])
        self.assertTrue(np.isfinite(rerank(frame, scores)).all())

    def test_group_independence_and_no_target_use(self):
        frame = example()
        scores = np.array([2., 0., 0., 0., 1., 1.])
        full = rerank(frame, scores)
        no_y = frame.drop("target")
        np.testing.assert_allclose(full, rerank(no_y, scores))
        np.testing.assert_allclose(full[:3], rerank(no_y.head(3), scores[:3]))
        np.testing.assert_allclose(full[3:], rerank(no_y.tail(3), scores[3:]))

    def test_wrong_score_shape_and_non_finite_scores(self):
        for scores in (np.zeros(5), np.zeros((6, 1)), [0.] * 5 + [np.nan], [np.inf] * 6):
            with self.assertRaises(ValueError):
                rerank(example(), scores)

    def test_paired_metric_and_alignment(self):
        frame = example()
        pred = frame.select(KEYS).with_columns(
            pl.lit(0.).alias("v3"), pl.Series("v4", [0., 1., 0., 0., 1., 1.])
        )
        with self.assertRaises(ValueError):
            compare(frame, pred.reverse())
        result = compare(frame, pred)
        self.assertEqual(result["contact"].to_list(), [False, False, True])
        self.assertEqual(result["query"].to_list(), ["стол", "", "стул"])
        np.testing.assert_allclose(result["V3"].to_numpy(), [1 / np.log2(3), 1., 1.])
        np.testing.assert_allclose(result["V5"].to_numpy(), 1.)


if __name__ == "__main__":
    unittest.main()
