from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

from avito_ranker.features.context import HOURS, PROFILE
from avito_ranker.paths import CACHE, RAW
from avito_ranker.metrics import KEYS, group_sizes
from avito_ranker.models.rerank import keep_first
from avito_ranker.features.text import tokens

C = pl.col
SIGNALS = ["old_price", "old_pair", "seen_price", "already_seen"]


def earlier_pages(raw, starts, limit=4):
    heads = raw[starts].select(*PROFILE, HOURS).with_row_index("page")
    timed = heads.filter(C(HOURS).is_not_null()).sort([*PROFILE, HOURS, "page"])
    pages = [[] for _ in starts]
    for ids, times in timed.group_by(PROFILE, maintain_order=True).agg(
        "page", HOURS
    ).select("page", HOURS).iter_rows():
        for i, current in enumerate(ids):
            for j in range(i - 1, -1, -1):
                delta = times[i] - times[j]
                if delta > 1:
                    break
                if delta > 0:
                    pages[current].append(ids[j])
                    if len(pages[current]) == limit:
                        break
    return pages


@lru_cache(maxsize=100000)
def normalize_title(title):
    return " ".join(sorted(tokens(title or "")))


def page_signals(cost, titles, z, views, current, previous):
    x = cost[current]
    result = np.zeros((len(current), len(SIGNALS)), dtype=np.float32)
    if len(previous):
        distance = np.abs(x[:, None] - cost[previous][None, :])
        similarity = process.cdist(
            [normalize_title(titles[j]) for j in current],
            [normalize_title(titles[j]) for j in previous],
            scorer=fuzz.ratio, dtype=np.float32,
        ) * 0.01
        for col, kernel in enumerate((
            np.exp(-2 * distance),
            np.exp(-1.8 * distance - 4 * (1 - similarity)),
        )):
            result[:, col] = (kernel @ z[previous]) / (0.5 + kernel.sum(axis=1))

    candidates = np.concatenate([current, previous])
    viewed = candidates[views[candidates] > 0]
    if len(viewed):
        weights = views[viewed].astype(np.float64)
        weights /= weights.sum()
        kernel = np.exp(-2 * np.abs(x[:, None] - cost[viewed][None, :]))
        result[:, 2] = np.log(0.04 + kernel @ weights)
        result[:, 3] = views[current] > 0
    return result


def signals(raw, keys):
    raw = raw.sort(KEYS)
    sizes = group_sizes(raw)
    starts = np.cumsum(sizes) - sizes
    previous = earlier_pages(raw, starts)
    wanted = raw["search_id"].gather(starts).is_in(keys["search_id"].unique().implode()).to_numpy()
    if not raw.select(KEYS).filter(pl.Series(np.repeat(wanted, sizes))).equals(keys):
        raise ValueError("Для расчёта истории нужны целые выдачи в порядке search_id, item_id")

    cost = np.log1p(raw["price"].to_numpy().clip(20, 1e8)).astype(np.float32)
    views = raw["user_item_views_7d"].fill_null(0).to_numpy()
    titles = raw["title"].to_list()
    p = C("pctr")
    z = raw.with_columns(C("search_id").rle_id().alias("_group")).select(
        ((p - p.mean().over("_group")) / (p.std(ddof=0).over("_group") + 1e-6))
        .clip(-2.8, 2.8).cast(pl.Float32)
    ).to_series().to_numpy()

    rows = np.arange(len(raw))

    def indices(i):
        return rows[starts[i]:starts[i]+sizes[i]]

    out = np.zeros((len(keys), len(SIGNALS)), np.float32)
    offset = 0
    for i in np.flatnonzero(wanted):
        current = indices(i)
        if previous[i] or np.any(views[current] > 0):
            prior = np.concatenate([indices(j) for j in previous[i]]) if previous[i] else rows[:0]
            out[offset:offset+sizes[i]] = page_signals(cost, titles, z, views, current, prior)
        offset += sizes[i]
    return pl.DataFrame(out, schema=SIGNALS, orient="row")


def add_buyer_context(frame, part):
    keys = frame.select(KEYS)
    file = RAW / f"{part}.csv.gz"
    cache = CACHE / f"{part}_buyer_v6.parquet"
    sources = [file, Path(__file__), Path(__file__).with_name("context.py"), Path(__file__).with_name("text.py")]
    if cache.exists() and cache.stat().st_mtime >= max(p.stat().st_mtime for p in sources):
        cached = pl.read_parquet(cache)
        if cached.select(KEYS).equals(keys):
            return frame.hstack(cached.select(SIGNALS))

    raw = pl.read_csv(
        file, columns=KEYS + PROFILE + [HOURS, "title", "price", "pctr", "user_item_views_7d"],
        schema_overrides={"price": pl.Float64, "user_logcat_median_view_price_7d": pl.Float64},
        infer_schema_length=20000,
    )
    extra = signals(raw, keys)
    CACHE.mkdir(parents=True, exist_ok=True)
    keys.hstack(extra).write_parquet(cache)
    return frame.hstack(extra)


def personalize(frame, scores):
    scores = np.asarray(scores, dtype=np.float64)
    old_price, old_pair, seen_price, seen = (frame[k].to_numpy() for k in SIGNALS)
    old = 0.65 * old_price + 0.35 * old_pair
    revised = scores + 0.30 * old + 0.15 * (seen_price - seen)
    return keep_first(scores, revised, group_sizes(frame))
