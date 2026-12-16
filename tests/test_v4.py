import unittest

import numpy as np
import polars as pl

from avito_ranker.features.context import (
    HOURS, INPUTS, NEIGHBORS, PAST, PROFILE,
    earlier_queries, neighborhood, past_features, style_features,
)
from avito_ranker.pipelines.v4 import blend, check_fold, proxy_features


class ContextTests(unittest.TestCase):
    def test_only_earlier_queries_with_matching_profile_and_known_time(self):
        raw = pl.DataFrame({
            **{k: [1] * 8 for k in PROFILE},
            "search_id": list("abcdefgh"),
            "query": ["старый", "синий", "белый", "другой", "самокат", "красный", "будущий", None],
            "price": [50., 200., 300., 400., 500., 600., 700., 800.],
            HOURS: [1., 2., 2.5, 2.75, 3., 3., 4., None],
            "location_id": [1, 1, 1, 2, 1, 1, 1, 1],
            "target": [0, 0, 0, 0, 0, 0, 0, 0],
        })
        self.assertEqual(earlier_queries(raw)["e"], (["белый", "синий"], False, 300.))
        self.assertNotIn("h", earlier_queries(raw))
        selected = pl.DataFrame({
            "search_id": ["e"] * 2, "query": ["самокат"] * 2,
            "title": ["Синий самокат", "Красный самокат"], "price": [100., 300.],
        })
        f = past_features(raw, selected)
        self.assertEqual(f.columns, PAST)
        self.assertEqual(f["prev_n"].to_list(), [2., 2.])
        self.assertGreater(f["prev_recall_diff"][0], 0.)
        self.assertGreater(f["prev_dist_diff"][0], 0.)
        self.assertTrue(f.equals(past_features(raw.with_columns(pl.lit(3).alias("target")), selected)))

    def test_neighbors_invariant_to_order_and_exclude_self(self):
        x = np.random.default_rng(42).random((4, len(INPUTS)))
        titles = ["зонт", "красный зонт", "красный", "чехол"]
        a = neighborhood((x, titles))
        order = [3, 0, 2, 1]
        b = neighborhood((x[order], [titles[i] for i in order]))
        np.testing.assert_allclose(a[order], b, atol=1e-6)
        lone = neighborhood((x[:1], titles[:1]))
        self.assertEqual(lone.shape, (1, len(NEIGHBORS)))
        np.testing.assert_allclose(lone, 0, atol=1e-7)

    def test_style_handles_empty_titles(self):
        data = pl.DataFrame({
            "search_id": ["s", "s", "t"], "title": [None, "Продам новый iPhone", ""],
            "price": [0., 199., 1.],
        })
        f = style_features(data)
        self.assertTrue(np.isfinite(f.to_numpy()).all())
        self.assertEqual(f["nines"].to_list(), [0., 1., 0.])
        self.assertGreater(f["st_new"][1], 0)
        self.assertAlmostEqual(f["latin_shr_diff"].sum(), 0., places=6)


class RankingTests(unittest.TestCase):
    def test_proxy_drops_label_and_current_pctr(self):
        frame = pl.DataFrame({name: [1] for name in [
            "day", "target", "search_id", "item_id", "price", "pctr", "p_z", "pctr_mad",
            "prev_pctr", "price_dists_delta", "sim_top", "ctr_density_change", "title_len",
        ]})
        self.assertEqual(proxy_features(frame), ["price", "title_len"])

    def test_blending(self):
        valid = pl.DataFrame({"p_z": [0., 1.], "price_rank": [0.5, 1.]})
        one = np.ones(2)
        np.testing.assert_allclose(blend(valid, one, one, one, one), [1.11, 1.115])

    def test_check_fold_rejects_misaligned_keys_and_bad_scores(self):
        valid = pl.DataFrame({
            "search_id": ["a", "a", "b"], "item_id": ["a", "b", "c"], "target": [0, 3, 0],
        })
        predictions = valid.drop("target").with_columns(
            pl.Series("v3", [0., 0., 1.]), pl.Series("v4", [0., 1., 1.])
        )
        np.testing.assert_allclose(check_fold(valid, predictions), [[1 / np.log2(3), 1.]])
        with self.assertRaises(ValueError):
            check_fold(valid, predictions.reverse())
        with self.assertRaises(ValueError):
            check_fold(valid, predictions.with_columns(pl.lit(float("inf")).alias("v3")))


if __name__ == "__main__":
    unittest.main()
