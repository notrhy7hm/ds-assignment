import base64
import hashlib
import unittest
import zlib

import numpy as np
import polars as pl

from avito_ranker.verification import top_indices, verify


class PackedAnswerTests(unittest.TestCase):
    def setUp(self):
        self.test = pl.DataFrame({"search_id": ["B", "A", "A"], "item_id": ["z", "2", "10"]})
        self.csv = self.test.with_columns(pl.Series("score", [1., 0., 0.]))
        self.digest = hashlib.sha256(b"1:A2:101:A1:21:B1:z").hexdigest()
        self.payload = base64.b64encode(zlib.compress(bytes([0, 1, 0]))).decode("ascii")
        self.answer = f"BOOTCAMP-TOP10-1\n{self.digest}\n{self.payload}\n"

    def test_tied_scores_and_unsorted_keys(self):
        self.assertEqual(verify(self.test, self.test, self.csv, self.answer), (3, 2, 3))

    def test_larger_search_and_cutoff(self):
        indices = top_indices(np.arange(260, dtype=float), [257, 3])
        self.assertEqual(indices.dtype, np.dtype("<u2"))
        self.assertEqual(indices.tolist(), list(range(256, 246, -1)) + [2, 1, 0])

    def test_wrong_score_order_or_missing_pairs(self):
        for csv in (
            self.csv.reverse(), self.csv.head(2),
            self.csv.with_columns(pl.Series("score", [1., 3., 0.])),
            self.csv.with_columns(pl.lit(float("inf")).alias("score")),
        ):
            with self.assertRaises(ValueError):
                verify(self.test, self.test, csv, self.answer)

    def test_detects_corrupt_packed_text(self):
        for content in (
            self.answer.replace(self.digest, "0000"), self.answer.split("\n", 1)[1],
            self.answer.replace(self.payload, "wrong"),
            self.answer.replace(self.payload, base64.b64encode(zlib.compress(b"abc")).decode()),
        ):
            with self.assertRaises(ValueError):
                verify(self.test, self.test, self.csv, content)


if __name__ == "__main__":
    unittest.main()
