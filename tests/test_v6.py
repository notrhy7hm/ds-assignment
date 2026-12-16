import unittest

import numpy as np
import polars as pl

from avito_ranker.features.buyer import SIGNALS, earlier_pages, page_signals, personalize, signals
from avito_ranker.features.context import HOURS, PROFILE
from avito_ranker.metrics import KEYS
from avito_ranker.evaluation import compare
from tests.fixtures import example


def sample():
    times = [1., 2., 2., 2.2, 2.5, 2.6, 3., 3.1, None]
    n = len(times)
    return pl.DataFrame({
        **{k: [1] * (2 * n) for k in PROFILE},
        "search_id": [k for k in "abcdefghi" for _ in range(2)],
        "item_id": ["1", "2"] * n,
        HOURS: [t for t in times for _ in range(2)],
        "title": ["Стол", "Тумба"] * n,
        "price": [120., 1200.] * n,
        "pctr": [0.35, 0.1] * n,
        "user_item_views_7d": [1, 0] + [0] * (n * 2 - 2),
        "target": [3, 0] * n,
    })


class BuyerContextTests(unittest.TestCase):
    def test_limit_one_hour_and_same_timestamp(self):
        raw = sample()
        starts = np.arange(0, len(raw), 2)
        p = earlier_pages(raw, starts)
        self.assertEqual(p[0], [])
        self.assertEqual(p[1], [0])
        self.assertEqual(p[2], [0])
        self.assertEqual(p[3], [2, 1])
        self.assertEqual(p[6], [5, 4, 3, 2])
        self.assertEqual(p[7], [6, 5, 4, 3])
        self.assertEqual(p[8], [])

    def test_no_match_across_profiles(self):
        for key in PROFILE:
            raw = sample().with_columns(
                pl.when(pl.col("search_id") == "b").then(2).otherwise(1).alias(key)
            )
            p = earlier_pages(raw, np.arange(0, len(raw), 2))
            self.assertEqual(p[1], [])
            self.assertNotIn(1, p[3])

    def test_no_future_or_label_influence(self):
        raw = sample()
        keys = raw.filter(pl.col("search_id") == "b").select(KEYS)
        expected = signals(raw, keys)
        earlier = raw.filter(pl.col("search_id").is_in(["a", "b"])).drop("target")
        self.assertTrue(expected.equals(signals(earlier.reverse(), keys)))
        changed = raw.with_columns(pl.lit(0).alias("target"))
        self.assertTrue(expected.equals(signals(changed, keys)))
        for k in SIGNALS[:3]:
            self.assertGreater(expected[k][0], expected[k][1])
        self.assertEqual(expected["already_seen"].sum(), 0)
        with self.assertRaises(ValueError):
            signals(raw, keys.head(1))

    def test_weighted_seen_prices_and_no_earlier_pages(self):
        prices = np.log1p(np.array([100., 1000., 100., 1000.]))
        out = page_signals(prices, ["", None, "", ""], np.zeros(4),
                           np.array([4, 1, 0, 0]), np.arange(4), np.array([], dtype=int))
        np.testing.assert_array_equal(out[:, :2], 0.)
        np.testing.assert_array_equal(out[:, 3], [1., 1., 0., 0.])
        self.assertGreater(out[2, 2], out[3, 2])
        self.assertTrue(np.isfinite(out).all())

    def test_no_history_leaves_order_unchanged(self):
        raw = sample().drop("target").with_columns(
            pl.lit(0).alias("user_item_views_7d"), pl.lit(None, dtype=pl.Float64).alias(HOURS)
        )
        result = signals(raw, raw.select(KEYS))
        np.testing.assert_array_equal(result.to_numpy(), 0)

    def test_personalized_rank_preserves_winner_and_skips_empty_search(self):
        frame = example().with_columns(
            *[pl.lit(0.).alias(k) for k in SIGNALS],
            pl.Series("target", [0, 1, 0, 0, 3, 0]),
        ).with_columns(pl.Series("old_price", [0., 1., 2., 0., 0., 0.]))
        values = np.array([0.11, 0., -0.1, 0., 0.1, 0.])
        final = personalize(frame, values)
        self.assertEqual(np.argsort(-final[:3]).tolist(), [0, 2, 1])
        base = frame.select(KEYS).with_columns(pl.Series("v3", values), pl.Series("v4", values))
        m = compare(frame, base, personalize)
        self.assertEqual(len(m), 2)
        self.assertEqual(m["contact"].to_list(), [False, True])
        self.assertIn("V6", m.columns)


if __name__ == "__main__":
    unittest.main()
