import gzip
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import polars as pl

from avito_ranker.cli import check_args, parser
from avito_ranker.profile import baselines, by_day


def synthetic_train():
    rows = []
    for day, count in [(0, 120), (1, 5)]:
        for i in range(count):
            for j in range(12):
                price = 100 + j * 10 + i % 7
                seen = int(i % 3 == 0 and j == 2)
                rows.append({
                    "search_id": f"search-{day}-{i:03}", "item_id": f"item-{i % 15}-{j:02}",
                    "day": day, "pctr": 0.02 + (i + 3 * j) % 17 / 100,
                    "price": price, "item_age_days": i * 0.01 + j + 1.5,
                    "category": 10, "location_id": 41, "query": "стол" if i % 2 else "стол дуб",
                    "title": f"Стол дуб модель {j}", "user_known": 1, "user_history_present": 1,
                    "user_views_7d": 3, "user_item_views_7d": seen, "user_logcat_views_7d": 2,
                    "user_item_hours_since_view": 50.0 if seen else None,
                    "user_logcat_view_share_7d": 2 / 3, "user_logcat_hours_since_view": 1 + i * 0.1,
                    "user_logcat_median_view_price_7d": 145.0,
                    "price_vs_user_logcat_median_7d": math.log(price / 145),
                    "target": (3 if i % 5 == 0 else 1) if j == i % 12 else 0,
                })
    return pl.DataFrame(rows)


class CommandTests(unittest.TestCase):
    def test_invalid_folds(self):
        for args in (["--day", "1", "1"], ["--day", "3", "--gap", "3"], ["--workers", "0"]):
            with self.assertRaises(ValueError):
                check_args(parser().parse_args(["validate", *args]))

    def test_profile_counts_searches(self):
        frame = synthetic_train()
        self.assertEqual(by_day(frame, "train")["contacts"].to_list(), [24, 1])
        self.assertEqual(by_day(frame.drop("target"), "test")["active"].null_count(), 2)

    def test_baselines_use_only_active_validation_searches(self):
        frame = pl.DataFrame({
            "day": [0, 1, 1, 1, 2, 2],
            "search_id": ["train", "none", "a", "a", "b", "b"],
            "item_id": ["x", "x", "2", "10", "y", "x"],
            "target": [1, 0, 3, 0, 1, 0],
            "pctr": [0.2, 0.1, 0.5, 0.5, 0.6, 0.1],
        })
        scores = baselines(frame)
        self.assertEqual(scores["day"].to_list(), [1, 2])
        self.assertEqual(scores["contact"].to_list(), [True, False])
        self.assertAlmostEqual(scores["item_id"].mean(), 1 / math.log2(3))
        self.assertAlmostEqual(scores["pctr"].mean(), (1 / math.log2(3) + 1) / 2)

    def test_validate_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "data" / "raw"
            raw.mkdir(parents=True)
            with gzip.open(raw / "train.csv.gz", "wt", encoding="utf-8") as file:
                file.write(synthetic_train().write_csv())
            source = Path(__file__).resolve().parents[1] / "src"
            env = dict(
                os.environ, AVITO_ROOT=tmp, PYTHONPATH=str(source),
                POLARS_MAX_THREADS="2", OMP_NUM_THREADS="1",
            )

            def launch(*args):
                run = subprocess.run(
                    [sys.executable, "-m", "avito_ranker", *args, "--day", "1"],
                    env=env, text=True, capture_output=True,
                )
                self.assertEqual(run.returncode, 0, run.stderr)
                return run.stdout.splitlines()[-1]

            score = launch("validate", "--workers", "1", "--threads", "1")
            self.assertIn("V9 ", score)
            self.assertIn("выдач 5", score)
            self.assertEqual(launch("check"), score)

            context = Path(tmp) / "data/cache/train_context_v4.parquet"
            context.rename(context.with_suffix(".bak"))
            self.assertEqual(launch("check", "--workers", "1"), score)
            self.assertTrue(context.is_file())
