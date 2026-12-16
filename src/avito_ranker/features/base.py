from pathlib import Path

import polars as pl

from avito_ranker.paths import CACHE, RAW
from avito_ranker.metrics import KEYS
from avito_ranker.features.text import COLUMNS, TRIGRAMS, text_features

C = pl.col


def load_data(part):
    frame = pl.read_csv(
        RAW / f"{part}.csv.gz", infer_schema_length=20000,
        schema_overrides={
            "price": pl.Float64, "query": pl.String, "title": pl.String,
            "user_logcat_median_view_price_7d": pl.Float64,
        },
    )
    if part == "train":
        frame = frame.filter(C("target").max().over("search_id") > 0)
    return frame.sort(KEYS)


def with_text(frame, part, workers):
    path = CACHE / f"{part}_text.parquet"
    if path.exists() and path.stat().st_mtime >= max(
        (RAW / f"{part}.csv.gz").stat().st_mtime, Path(__file__).with_name("text.py").stat().st_mtime
    ):
        cached = pl.read_parquet(path)
        if cached.select(KEYS).equals(frame.select(KEYS)):
            return frame.hstack(cached.drop(KEYS))
    print(f"Вычисляю текстовые признаки для {len(frame):,} строк {part}", flush=True)
    values = text_features(frame, workers)
    text = pl.DataFrame(values, schema=COLUMNS, orient="row", nan_to_null=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    frame.select(KEYS).hstack(text).write_parquet(path)
    return frame.hstack(text)


def make_features(frame):
    group = "_search"
    frame = frame.with_columns(C("search_id").rle_id().alias(group))
    p = C("pctr")
    age = C("item_age_days")
    price = C("price")
    logprice = price.log1p()
    hist = C("price_vs_user_logcat_median_7d")
    n = pl.len().over(group)
    frame = frame.with_columns(
        n.alias("size"),
        p.mean().over(group).alias("p_mean"),
        p.std(ddof=0).over(group).alias("p_std"),
        (p - p.max().over(group)).alias("p_vs_best"),
        (p - p.mean().over(group)).alias("p_diff"),
        (p - p.median().over(group)).alias("p_vs_median"),
        (logprice - logprice.median().over(group)).alias("price_diff"),
        logprice.std(ddof=0).over(group).alias("price_std"),
        price.median().over(group).alias("median_price"),
        (age.log1p() - age.log1p().median().over(group)).alias("age_diff"),
        age.median().over(group).alias("median_age"),
        hist.abs().alias("budget_diff"),
        pl.len().over(group, "title").alias("same_title"),
        pl.len().over(group, "price").alias("same_price"),
        pl.len().over(group, "user_logcat_views_7d").alias("same_history"),
        (C("user_logcat_views_7d") - C("user_logcat_views_7d").max().over(group)).alias("views_diff"),
        (price % 10 == 0).alias("round_tens"),
        (price % 100 == 0).alias("round_hundreds"),
        (price % 1000 == 0).alias("round_thousands"),
    )
    frame = frame.with_columns(
        (C("p_diff") / (C("p_std") + 1e-6)).alias("p_z"),
        (C("p_diff") / (C("p_mean") + 1e-6)).alias("p_relative"),
        C("price_diff").abs().alias("abs_price_diff"),
        (C("price_diff") / (C("price_std") + 1e-6)).alias("price_z"),
        (C("price_diff") - hist).alias("budget_vs_group"),
        *[
            (C(name).rank("average", descending=desc).over(group) / n).alias(name + "_rank")
            for name, desc in [
                ("pctr", True), ("price", False), ("item_age_days", False),
                ("budget_diff", False), ("title_len", False), ("word_recall", True),
                ("soft_recall", True), ("similarity", True), ("token_sort", True),
            ]
        ],
        *[
            (C(name) - C(name).mean().over(group)).alias(name + "_diff")
            for name in ["title_len", "word_recall", "soft_recall", "similarity", "token_sort"]
        ],
    )
    def top_price(by):
        return logprice.sort_by(by, descending=True, maintain_order=True).head(5).median().over(group)

    def nearest(value):
        return pl.min_horizontal(
            value.diff().over(group, order_by=value),
            -value.diff(-1).over(group, order_by=value),
        )

    frame = frame.with_columns(
        *[(C(name) - C(name).mean().over(group)).alias(name + "_diff") for name in TRIGRAMS],
        *[(C(name).rank().over(group) / n).alias(name + "_rank") for name in TRIGRAMS],
        nearest(age).alias("nearest_age"),
        nearest(logprice).alias("nearest_price"),
        (logprice - top_price("pctr")).alias("diff_top"),
        (logprice - top_price("tri_idf")).alias("diff_match"),
        (hist.abs() - hist.abs().min().over(group)).alias("budget_min_diff"),
        (hist.abs() - hist.abs().median().over(group)).alias("budget_med_diff"),
        (hist.abs() / (C("price_std") + 0.01)).alias("budget_z"),
        C("abs_price_diff").rank().over(group).alias("central_rank"),
    ).with_columns(
        C("diff_match").abs().alias("abs_diff_match"),
        C("diff_top").abs().alias("abs_diff_top"),
    )
    return frame.drop("query", "title", group).with_columns(
        pl.exclude(KEYS + ["day", "target"]).cast(pl.Float32)
    )


def prepare(part, workers=6):
    return make_features(with_text(load_data(part), part, workers))
