import polars as pl

from avito_ranker.features.base import load_data
from avito_ranker.metrics import KEYS
from avito_ranker.features.titles import add_titles

C = pl.col


def prepare(part, extra=()):
    data = load_data(part)
    p = C("pctr")
    group = C("search_id").rle_id().alias("_group")
    frame = data.with_columns(group).select(
        *KEYS, "day", "category", *(["target"] if part == "train" else []), "query", "title",
        C("user_logcat_hours_since_view").min().over("_group").alias("history_hours"),
        C("title").fill_null("").str.len_chars().cast(pl.Float32).alias("title_len"),
        C("price", "item_age_days", "pctr").cast(pl.Float32),
        *[C(k).cast(pl.Float32) for k in extra],
        p.mean().over("_group").cast(pl.Float32).alias("p_mean"),
        ((p - p.mean().over("_group")) / (p.std(ddof=0).over("_group") + 1e-6))
        .cast(pl.Float32).alias("p_z"),
    )
    extra = add_titles({part: frame.select(KEYS)})[part]
    return frame.hstack(extra.select("exp_price", "exp_age", "exp_p_diff"))
