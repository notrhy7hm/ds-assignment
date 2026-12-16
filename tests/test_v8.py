import unittest

import numpy as np
import polars as pl

from avito_ranker.pipelines.v7 import weighted_gain
from avito_ranker.pipelines.v8 import NEIGHBOR, history_table, market_signal, rerank


def fixture():
    return pl.DataFrame({
        "search_id": ["a"] * 6 + ["b"],
        "item_id": ["1", "10", "2", "3", "4", "5", "1"],
        "v4": [6., 5., 4., 3., 2., 1., 0.],
        "history_hours": [48.] * 6 + [None],
        "market": [0., 0.1, 0., 0., 0., 0., 0.],
        NEIGHBOR: [0., 0., 0., -10., 0., 3., 0.],
        "repetitions": [0] * 7,
    })


class FinalRankingTests(unittest.TestCase):
    def setUp(self):
        self.frame = fixture()
        self.s = np.array([0.6, 0.55, 0.5, 0.4, 0.3, 0.2, 0.])

    def test_choice_of_leader_and_protected_prefix(self):
        result = rerank(self.frame, self.s)
        np.testing.assert_array_equal(result, [5, 6, 4, 3, 1, 2, 1])
        first = rerank(self.frame.head(6), self.s[:6])
        np.testing.assert_array_equal(result[:6], first)

    def test_no_recent_history_or_missing_time(self):
        for hours, winner in [(47.99, 0), (48., 1), (96., 1), (None, 1)]:
            frame = self.frame.with_columns(pl.lit(hours, dtype=pl.Float64).alias("history_hours"))
            self.assertEqual(np.argmax(rerank(frame, self.s)), winner)

    def test_disagreeing_models_preserve_v7_leader(self):
        frame = self.frame.with_columns(pl.Series("v4", [0., 1., 2., 0., 0., 0., 0.]))
        self.assertEqual(np.argmax(rerank(frame, self.s)), 0)

    def test_challenger_outside_first_four(self):
        frame = self.frame.with_columns(pl.Series("market", [0., 0., 0., 0., 0., 1., 0.]))
        np.testing.assert_array_equal(rerank(frame, self.s), [5, 4, 3, 2, 1, 6, 1])

    def test_lexicographic_ties_and_repetitions(self):
        frame = self.frame.with_columns(
            pl.lit(0.).alias("market"), pl.lit(0.).alias(NEIGHBOR),
            pl.Series("repetitions", [0, 0, 0, 0, 0, 1, 0]),
        )
        np.testing.assert_array_equal(rerank(frame, np.zeros(7)), [6, 5, 4, 3, 1, 2, 1])

    def test_invalid_scores(self):
        for bad in [self.s[:-1], self.s[:, None], self.s * np.nan]:
            with self.assertRaises(ValueError):
                rerank(self.frame, bad)
        with self.assertRaises(ValueError):
            rerank(self.frame.with_columns(pl.lit(np.inf).alias("market")), self.s)

    def test_history_cutoff_no_label_use_and_unknown_prefix(self):
        raw = pl.DataFrame({
            "search_id": ["a", "a", "b", "b"],
            "day": [0, 0, 1, 1], "category": [1] * 4,
            "price": [120., 60., 120., 220.],
            "title": ["Стол обеденный", "Шкаф", "Стол обеденный", "Тумба"],
            "pctr": [0.3, 0.1, 0.1, 0.3], "target": [0, 1, 3, 0],
        })
        valid = pl.DataFrame({
            "day": [2, 2], "category": [1, 1], "price": [120., 60.],
            "title": ["СТОЛ  обеденный!", "Кресло"],
        })
        ref = history_table(raw)
        old = market_signal(valid, ref, 1)
        self.assertGreater(old[0], 0)
        self.assertEqual(old[1], 0)
        subset = history_table(raw.head(2).drop("target"))
        np.testing.assert_allclose(old, market_signal(valid, subset, 1))
        self.assertLess(market_signal(valid, ref, 2)[0], old[0])
        with self.assertRaises(ValueError):
            market_signal(valid, ref, 3)

    def test_weighted_gain_compares_v8_with_v7(self):
        train = pl.DataFrame({"search_id": ["a", "b"], "days_ago": [0, 1]})
        rows = pl.DataFrame({
            "search_id": ["a", "b"], "V6": [0., 0.], "V7": [0.3, 0.4], "V8": [0.4, 0.5],
        })
        gain, n = weighted_gain(rows, train, train, ["days_ago"])
        self.assertAlmostEqual(gain, 0.1)
        self.assertAlmostEqual(n, 2)


if __name__ == "__main__":
    unittest.main()
