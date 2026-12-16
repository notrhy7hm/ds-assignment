import numpy as np
import polars as pl

KEYS = ["search_id", "item_id"]


def group_sizes(frame: pl.DataFrame) -> np.ndarray:
    """Число объявлений в каждой выдаче. Все строки одной выдачи должны идти подряд."""
    return frame["search_id"].rle().struct.field("len").to_numpy().astype(np.int32)


def ideal_dcg(target: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    actions = np.add.reduceat((target > 0).astype(np.int32), starts)
    contacts = np.add.reduceat((target == 3).astype(np.int32), starts)
    cumulative = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(2, 12)))]
    return cumulative[actions.clip(max=10)] + 2 * cumulative[contacts.clip(max=10)]


class NDCG10:
    """Входные строки должны быть отсортированы по search_id и item_id."""

    def __init__(self, target, sizes):
        self.target = np.asarray(target)
        self.ideal = ideal_dcg(self.target, sizes)
        self.active = self.ideal > 0
        if not self.active.any():
            raise ValueError("Нет выдач с положительным target")
        self.groups = np.repeat(np.arange(len(sizes)), sizes)
        positions = np.arange(len(self.target)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
        self.discount = np.where(positions < 10, 1.0 / np.log2(positions + 2), 0.0)
        self.starts = np.cumsum(sizes) - sizes

    def per_search(self, scores):
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != self.target.shape or not np.isfinite(scores).all():
            raise ValueError("Для каждой строки нужен ровно один конечный score")
        order = np.lexsort((-scores, self.groups))
        dcg = np.add.reduceat(self.target[order] * self.discount, self.starts)
        return dcg[self.active] / self.ideal[self.active]

    def __call__(self, scores):
        return float(self.per_search(scores).mean())


def ndcg_at_10(frame: pl.DataFrame) -> float:
    ordered = frame.sort(KEYS)
    return NDCG10(ordered["target"].to_numpy(), group_sizes(ordered))(ordered["score"].to_numpy())
