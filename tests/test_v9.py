import unittest

import numpy as np
import polars as pl

from avito_ranker.features.context import HOURS
from avito_ranker.evaluation import refinements
from avito_ranker.pipelines.v9 import phrases, prior_phrases, phrase_matches, rerank


def sample():
    return pl.DataFrame({
        "search_id": ["a"] * 3 + ["b"] * 3 + ["c"],
        "item_id": ["1", "10", "2"] * 2 + ["3"],
        "v4": [2., 1., 0.9] * 2 + [1.],
        "v6": [2., 1., 0.9] * 2 + [1.],
        "v7": [2., 1., 0.9] * 2 + [1.],
        "history_hours": [10.] * 3 + [48.] * 3 + [None],
        "previous_phrase": [False, False, True] * 2 + [False],
        "exp_p_diff": [0.] * 7,
    })


class ReorderTests(unittest.TestCase):
    def test_age_threshold_and_phrase(self):
        ranks = [3., 2., 1.] * 2 + [1.]
        frame = sample()
        np.testing.assert_array_equal(rerank(frame, ranks), [3, 1, 2, 3, 2, 1, 1])
        no_history = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("history_hours"))
        np.testing.assert_array_equal(rerank(no_history, ranks), ranks)

    def test_single_short_and_long_groups(self):
        rng = np.random.default_rng(278)
        sizes = np.array([1, 2, 4, 9, 10, 11, 40])
        n = sizes.sum()
        frame = pl.DataFrame({
            "search_id": np.repeat(np.arange(len(sizes)), sizes),
            "history_hours": np.full(n, 100.), "previous_phrase": np.zeros(n),
            "exp_p_diff": np.zeros(n), "v4": rng.normal(size=n),
            "v6": rng.normal(size=n), "v7": rng.normal(size=n),
        })
        ranks = np.concatenate([rng.permutation(n) + 1 for n in sizes])
        result = rerank(frame, ranks)
        for start, n in zip(np.cumsum(sizes) - sizes, sizes):
            block = slice(start, start + n)
            np.testing.assert_array_equal(np.sort(result[block]), np.arange(n) + 1)
            fixed = (ranks[block] == n) | (ranks[block] <= n - 10)
            np.testing.assert_array_equal(result[block][fixed], ranks[block][fixed])

    def test_ties_lexicographic_and_invalid_input(self):
        frame = sample().with_columns(pl.lit(0.).alias(k) for k in ("v4", "v6", "v7"))
        frame = frame.with_columns(pl.lit(False).alias("previous_phrase"))
        ranks = np.array([3, 1, 2] * 2 + [1], float)
        np.testing.assert_array_equal(rerank(frame, ranks), [3, 2, 1] * 2 + [1])
        for bad in [ranks[:-1], ranks[:, None], ranks * np.nan, np.ones(7)]:
            with self.assertRaises(ValueError):
                rerank(frame, bad)
        with self.assertRaises(ValueError):
            rerank(frame.with_columns(pl.lit(np.inf).alias("v7")), ranks)

    def test_history_is_past_only(self):
        frame = pl.DataFrame({
            "search_id": list("abcdefg"), "day": [1] * 6 + [2], "location_id": [3] * 7,
            "user_views_7d": [10] * 7, "user_logcat_views_7d": [2] * 7,
            "user_logcat_median_view_price_7d": [500.] * 7,
            "query": ["стол 200", "стол 20", "стол", "стол 40", "стол 10", "стол 9", "стол 0"],
            HOURS: [1., 4., 5., 5., 6., None, 4.], "target": [3] * 7,
        })
        found = prior_phrases(frame)
        self.assertEqual(found["c"], phrases("стол 20"))
        self.assertNotIn("g", found)
        self.assertNotIn("f", found)
        self.assertEqual(found, prior_phrases(frame.drop("target")))

    def test_phrases_unique_to_candidates(self):
        history = {"a": set(phrases("iphone13 pro"))}
        frame = sample().head(3).with_columns(pl.Series("title", [
            "iPhone 13", "iPhone 13 pro", "iphone13 белый",
        ]))
        np.testing.assert_array_equal(phrase_matches(frame, history), [False, True, False])

    def test_previous_scores_available_to_later_steps(self):
        def later(frame, scores):
            return frame["v5"].to_numpy() + frame["v6"].to_numpy() + scores
        initial = np.arange(7, dtype=float)
        results = list(refinements(sample(), initial, (lambda f, x: x + 1, later)))
        self.assertEqual([v for v, _ in results], [6, 7])
        np.testing.assert_array_equal(results[-1][1], 3 * initial + 2)


if __name__ == "__main__":
    unittest.main()
