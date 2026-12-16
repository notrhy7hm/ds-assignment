from functools import lru_cache

import numpy as np
import polars as pl

from avito_ranker.features.context import add_context, cached_context
from avito_ranker.features.price import add_price_context
from avito_ranker.features.titles import add_titles
from avito_ranker.pipelines import v2, v7
from avito_ranker.paths import RAW
from avito_ranker.metrics import KEYS, group_sizes

C = pl.col
NEIGHBOR = "cost_title_txt"


def neighbor_scores(frame, part, workers=5):
    keys = frame.select(KEYS)
    stored = cached_context(keys, part, columns=KEYS + [NEIGHBOR])
    if stored is not None:
        return stored[NEIGHBOR]
    data = add_price_context(v2.load(part, workers), workers)
    data = add_context(add_titles({part: data})[part], part, workers)
    if not data.select(KEYS).equals(keys):
        raise ValueError("Различаются ключи в признаках V4 и V7")
    return data[NEIGHBOR]


def normalized_title():
    return C("title").fill_null("").str.to_lowercase().str.replace_all(
        "[^а-яa-z0-9]+", " "
    ).str.strip_chars()


def market_keys():
    return (
        normalized_title().str.slice(0, 12).alias("prefix"),
        (3 * C("price").cast(pl.Float64).clip(10, 1e8).log1p()).round().cast(pl.Int32).alias("band"),
    )


def prepare(part, workers=5):
    frame = v7.prepare(part)
    words = normalized_title().str.split(" ")
    return frame.with_columns(
        neighbor_scores(frame, part, workers),
        (words.list.len() - words.list.n_unique()).alias("repetitions"),
    )


def history_table(raw):
    x = C("price").cast(pl.Float64).clip(10, 1e8).log1p()
    p = C("pctr")
    group = "search_id"
    z = (p - p.mean().over(group)) / (p.std(ddof=0).over(group) + 1e-5)
    return raw.select(
        "day", "category", *market_keys(),
        (x - x.mean().over(group)).alias("relative_price"),
        z.clip(-3, 3).alias("relative_pctr"),
    )


@lru_cache(maxsize=1)
def early_history():
    raw = pl.read_csv(
        RAW / "train.csv.gz", columns=["search_id", "day", "category", "title", "price", "pctr"],
        schema_overrides={"title": pl.String, "price": pl.Float64},
    )
    return history_table(raw.filter(C("day") < 3))


def market_signal(frame, history, stop):
    if stop < 1 or stop > frame["day"].min():
        raise ValueError("Проверочные дни не должны попадать в историю")
    history = history.filter(C("day") < stop)
    keys = frame.select("category", *market_keys())

    def estimate(column, by):
        mean = C(column).mean()
        if column == "relative_price":
            mean = mean.clip(-1.5, 1.5)
        score = mean * (pl.len() / (pl.len() + 3))
        reference = history.group_by(by).agg(score.alias("estimate"))
        matched = keys.join(reference, on=by, how="left", validate="m:1", maintain_order="left")
        return matched["estimate"].fill_null(0).to_numpy()

    price = estimate("relative_price", ["category", "prefix"])
    ctr = estimate("relative_pctr", ["prefix", "band"])
    return 0.09 * price + 0.135 * ctr


def fold_features(frame, base, stop):
    signal = market_signal(frame, early_history(), stop)
    return frame.with_columns(pl.Series("market", signal), pl.Series("v4", base))


def rerank(frame, scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(frame),) or not np.isfinite(scores).all():
        raise ValueError("Для каждой пары нужен конечный скор V7")
    sizes = group_sizes(frame)
    starts = np.cumsum(sizes) - sizes
    group = np.repeat(np.arange(len(sizes)), sizes)

    def order(values):
        if not np.isfinite(values).all():
            raise ValueError("В признаках ранжирования есть некорректные значения")
        return np.lexsort((-values, group))

    rank = np.empty(len(frame), dtype=np.int32)
    original = order(scores)
    rank[original] = np.arange(len(frame)) - starts[group]
    first = original[starts]
    baseline = order(frame["v4"].to_numpy())[starts]
    hours = frame["history_hours"].cast(pl.Float64).fill_null(float("inf")).to_numpy()
    can_change = (first == baseline) & (np.minimum.reduceat(hours, starts) >= 48)
    alternative = order(scores + frame["market"].to_numpy())[starts]
    winners = np.where(can_change, alternative, first)

    other = scores + 0.06 * frame[NEIGHBOR].to_numpy() + 0.05 * frame["repetitions"].to_numpy()
    if not np.isfinite(other).all():
        raise ValueError("Некорректные признаки соседей или заголовка")
    priority = np.minimum(rank, 4)
    priority[winners] = -1
    final = np.lexsort((-other, priority, group))
    result = np.empty(len(frame), dtype=np.float64)
    result[final] = (starts + sizes)[group] - np.arange(len(frame))
    return result
