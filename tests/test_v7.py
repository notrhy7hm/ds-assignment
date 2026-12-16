import unittest

import numpy as np
import polars as pl

from avito_ranker.features.buyer import SIGNALS, personalize
from avito_ranker.metrics import KEYS, NDCG10, group_sizes
from avito_ranker.models.rerank import rerank
from avito_ranker.evaluation import compare
from avito_ranker.pipelines.v7 import BUDGET, HOURS, VIEWS, budget_distance, publication_density, revisit, weighted_gain
from tests.fixtures import example


def fixture():
    return example().with_columns(
        *[pl.lit(0.).alias(k) for k in SIGNALS],
        pl.lit(0).alias(VIEWS),
        pl.lit(None, dtype=pl.Float32).alias(HOURS),
        pl.lit(None, dtype=pl.Float32).alias(BUDGET),
    )


class RevisitTests(unittest.TestCase):
    def test_publication_density_is_local_and_exponential(self):
        sizes = np.array([3, 1, 2])
        ages = np.array([1., 1., 1. + 1/48, 1., 1., 16.])
        density = publication_density(ages, sizes)
        expected = [np.log(2 + np.exp(-1))] * 2 + [np.log1p(2 * np.exp(-1)), 0., 0., 0.]
        np.testing.assert_allclose(density, expected, atol=1e-12)
        np.testing.assert_allclose(publication_density(ages + 100, sizes), density)

    def test_nearly_simultaneous_posts_can_lose_first_place(self):
        frame = fixture().head(3).with_columns(pl.Series("item_age_days", [1., 1., 8.]))
        scores = revisit(frame, [0.10, 0.05, 0.0])
        self.assertEqual(np.argsort(-scores).tolist(), [2, 0, 1])

    def test_budget_changes_order_below_first_only(self):
        frame = fixture().head(3).with_columns(pl.Series(BUDGET, [0., 0., -1.]))
        scores = revisit(frame, [0.02, 0.01, 0.])
        self.assertEqual(np.argsort(-scores).tolist(), [0, 2, 1])
        np.testing.assert_array_equal(budget_distance(fixture()), 0.)
        np.testing.assert_allclose(budget_distance(frame), budget_distance(frame.with_columns(-pl.col(BUDGET))))

    def test_more_recent_view_can_take_lead_and_disables_budget(self):
        frame = fixture().head(3).with_columns(
            pl.Series(VIEWS, [0, 1, 1]), pl.Series(HOURS, [None, 48., 2.]),
        )
        base = np.array([0.19, 0., 0.])
        scores = revisit(frame, base)
        self.assertEqual(np.argsort(-scores).tolist(), [2, 0, 1])
        changed = frame.with_columns(pl.Series(BUDGET, [-2., 1., 0.]))
        np.testing.assert_array_equal(revisit(changed, base), scores)

    def test_missing_time_gives_no_recency_bonus(self):
        frame = fixture().head(3).with_columns(pl.Series(VIEWS, [0, 1, None]))
        scores = revisit(frame, [0.2, 0., 0.])
        self.assertEqual(np.argmax(scores), 0)
        self.assertAlmostEqual(scores[1], 0.75 * 0.25 * np.log(2))
        self.assertTrue(np.isfinite(scores).all())

    def test_independent_searches_and_no_target_use(self):
        frame = fixture().with_columns(
            pl.Series(VIEWS, [0, 0, 1, 0, 0, 0]),
            pl.Series(BUDGET, [None, 1., -2., 0., 1., -1.]),
        )
        base = np.arange(len(frame)) * 0.03
        scores = revisit(frame, base)
        unlabeled = frame.drop("target")
        for i, n in [(0, 3), (3, 1), (4, 2)]:
            local = revisit(unlabeled.slice(i, n), base[i:i+n])
            np.testing.assert_array_equal(local, scores[i:i+n])

    def test_compare_matches_full_pipeline_and_checks_keys(self):
        frame = fixture().with_columns(pl.Series(VIEWS, [0, 0, 1, 0, 0, 0]))
        values = np.array([0., 0., 0., 0., 0.3, 0.])
        pred = frame.select(KEYS).with_columns(pl.lit(0.).alias("v3"), pl.Series("v4", values))
        with self.assertRaises(ValueError):
            compare(frame, pred.reverse(), (personalize, revisit))
        results = compare(frame, pred, (personalize, revisit))
        previous = personalize(frame, rerank(frame, values))
        metric = NDCG10(frame["target"].to_numpy(), group_sizes(frame))
        np.testing.assert_array_equal(results["V6"], metric.per_search(previous))
        np.testing.assert_array_equal(results["V7"], metric.per_search(revisit(frame, previous)))
        self.assertEqual(results["seen"].to_list(), [True, False, False])

    def test_bad_scores_are_rejected(self):
        for scores in [np.ones(5), np.ones((6, 1)), [np.inf] * 6, [0.] * 5 + [np.nan]]:
            with self.assertRaises(ValueError):
                revisit(fixture(), scores)

    def test_shift_weights_use_all_queries_but_score_only_active_ones(self):
        train = pl.DataFrame({"search_id": ["a", "b", "c"], "days_ago": [-1, 0, 0]})
        test = pl.DataFrame({"days_ago": [0, -1, -1]})
        rows = pl.DataFrame({"search_id": ["c", "a"], "V6": [0.6, 0.1], "V7": [0.4, 0.2]})
        gain, n = weighted_gain(rows, train, test, ["days_ago"])
        self.assertAlmostEqual(gain, (2 * 0.1 - 0.5 * 0.2) / 2.5)
        self.assertAlmostEqual(n, 1 / (0.8**2 + 0.2**2))
        with self.assertRaises(ValueError):
            weighted_gain(rows, train.head(2), test, ["days_ago"])


if __name__ == "__main__":
    unittest.main()
