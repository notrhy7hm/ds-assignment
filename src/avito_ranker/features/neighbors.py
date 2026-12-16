from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

from avito_ranker.paths import CACHE, RAW
from avito_ranker.metrics import KEYS
from avito_ranker.features.text import tokens

PAIR_FEATURES = [
    "sim_max", "sim_mean", "sim_top", "similar", "similar_price", "sim_dp",
    "sim_absdp", "sim_cheaper", "sim_younger", "sim_norm", "sim_rel",
    "price_norm", "price_rel", "price_relev", "price_top", "price_density",
    "price_diff_w", "price_dists_w", "price_dists_delta", "budget_top", "price_close",
]
RELATIVE = ["sim_mean", "sim_top", "sim_max", "price_top", "price_density", "price_dists_w", "price_relev"]
C = pl.col


def scale(matrix):
    return matrix / (matrix.sum(axis=1, keepdims=True) + 1e-8)


def compare_items(group):
    titles, prices, pctr, ages, relevance, budget = group
    titles = [" ".join(sorted(tokens(t or ""))) for t in titles]
    sim = process.cdist(titles, titles, scorer=fuzz.ratio, dtype=np.float32) / 100
    np.fill_diagonal(sim, 0)
    price = np.log1p(np.asarray(prices))
    age = np.log1p(np.asarray(ages))
    pctr = np.asarray(pctr)
    norm = (pctr - pctr.mean()) / (pctr.std() + 1e-5)
    relevance = np.asarray(relevance)
    budget = np.nan_to_num(np.asarray(budget, dtype=np.float32), nan=0.0)

    dp = price[:, None] - price
    dist = np.abs(dp)
    da = age[:, None] - age
    by_title = np.exp((sim - 1) * 8)
    by_price = np.exp(-dist * 2)
    np.fill_diagonal(by_title, 0)
    np.fill_diagonal(by_price, 0)
    w, wp = scale(by_title), scale(by_price)

    top = np.exp(norm * 0.8 + (relevance - relevance.mean()) * 2)
    best = top / top.sum()
    return np.column_stack([
        sim.max(axis=1), sim.mean(axis=1), sim @ best, (sim > 0.85).sum(axis=1),
        (by_title * by_price).sum(axis=1),
        (w * dp).sum(axis=1), (w * dist).sum(axis=1), (w * (dp < 0)).sum(axis=1),
        (w * (da < 0)).sum(axis=1), norm - w @ norm, relevance - w @ relevance,
        norm - wp @ norm, relevance - wp @ relevance, wp @ relevance,
        by_price @ best, by_price.mean(axis=1), dp @ best, dist @ best,
        dist @ scale(top[None, :]).ravel() - dist.mean(axis=1),
        np.abs(budget) - np.dot(np.abs(budget), best), (dist < 0.12).sum(axis=1),
    ]).astype(np.float32)


def add_neighbors(frame, part, workers):
    path = CACHE / f"{part}_neighbors.parquet"
    source = RAW / f"{part}.csv.gz"
    modified = max(p.stat().st_mtime for p in (source, Path(__file__), CACHE / f"{part}_extra.parquet"))
    keys = frame.select(KEYS)
    if path.exists() and path.stat().st_mtime >= modified:
        cached = pl.read_parquet(path)
        if cached.select(KEYS).equals(keys):
            return frame.hstack(cached.drop(KEYS))

    print(f"Попарное сравнение объявлений для {part}", flush=True)
    raw = pl.read_csv(source, infer_schema_length=20000, columns=KEYS + [
        "title", "price", "pctr", "item_age_days", "price_vs_user_logcat_median_7d"
    ], schema_overrides={"price": pl.Float64})
    rows = keys.join(raw, on=KEYS, how="left", maintain_order="left").with_columns(frame["transidf"])
    groups = rows.group_by("search_id", maintain_order=True).agg(
        C("title", "price", "pctr", "item_age_days", "transidf", "price_vs_user_logcat_median_7d")
    ).drop("search_id")
    if workers == 1:
        arrays = list(map(compare_items, groups.iter_rows()))
    else:
        with get_context("spawn").Pool(workers) as pool:
            arrays = list(pool.imap(compare_items, groups.iter_rows(), chunksize=100))
    result = pl.DataFrame(np.vstack(arrays), schema=PAIR_FEATURES, orient="row")
    result = result.with_columns(frame["search_id"].rle_id().alias("id")).with_columns(
        *[(C(k) - C(k).mean().over("id")).alias(k + "_diff") for k in RELATIVE]
    ).drop("id")
    keys.hstack(result).write_parquet(path)
    return frame.hstack(result)
