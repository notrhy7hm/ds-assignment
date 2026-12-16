import numpy as np
import polars as pl

from avito_ranker.metrics import group_sizes
from avito_ranker.models.rerank import keep_first
from avito_ranker.paths import RAW
from avito_ranker.pipelines import v6

VIEWS = "user_item_views_7d"
HOURS = "user_item_hours_since_view"
BUDGET = "price_vs_user_logcat_median_7d"


def prepare(part):
    return v6.prepare(part, (VIEWS, HOURS, BUDGET))


def budget_distance(frame):
    x = pl.col(BUDGET).abs()
    z = (x - x.mean().over("group")) / (x.std(ddof=0).over("group") + 1e-4)
    return (
        frame.select(BUDGET, pl.col("search_id").rle_id().alias("group"))
        .select(z.clip(-3, 3).fill_null(0).fill_nan(0))
        .to_series().to_numpy().astype(np.float64)
    )


def publication_density(ages, sizes):
    starts = np.cumsum(sizes) - sizes
    seconds = np.asarray(ages, dtype=np.float64) * 86400
    density = np.zeros_like(seconds)
    for n in np.unique(sizes):
        if n == 1:
            continue
        groups = starts[sizes == n]
        batch = max(1, min(512, 1_000_000 // int(n)**2))
        for offset in range(0, len(groups), batch):
            idx = groups[offset:offset+batch, None] + np.arange(n)
            age = seconds[idx]
            gap = np.abs(age[:, :, None] - age[:, None, :])
            density[idx] = np.log(np.exp(-gap / 1800).sum(axis=2))
    return density


def revisit(frame, scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(frame),) or not np.isfinite(scores).all():
        raise ValueError("Нужен один конечный скор V6 на строку")
    sizes = group_sizes(frame)
    starts = np.cumsum(sizes) - sizes
    views = frame[VIEWS].fill_null(0).to_numpy().astype(np.float64)
    hours = frame[HOURS].cast(pl.Float64).fill_null(float("inf")).to_numpy()
    seen_price = frame["seen_price"].to_numpy().astype(np.float64)

    recent = 0.25 * np.log1p(views) + 0.20 * np.exp(-hours / 24) * (views > 0)
    adjusted = scores + 0.75 * (0.15 * seen_price + recent)

    unseen_group = np.repeat(np.maximum.reduceat(views, starts) == 0, sizes)
    revised = adjusted + 0.04 * budget_distance(frame) * unseen_group
    personalized = keep_first(adjusted, revised, sizes)
    return personalized - 0.25 * publication_density(frame["item_age_days"], sizes)


def profiles(part, days):
    history = "user_logcat_hours_since_view"
    frame = pl.read_csv(
        RAW / f"{part}.csv.gz", columns=["search_id", "day", history, VIEWS, "pctr"],
        infer_schema_length=20000,
    )
    if part == "train":
        frame = frame.filter(pl.col("day").is_in(days))
    return frame.group_by("search_id").agg(
        (pl.col(history).min() / 24).floor().clip(0, 4).fill_null(-1).cast(pl.Int8).alias("days_ago"),
        (pl.col(VIEWS).max().fill_null(0) > 0).alias("repeat"),
        (pl.col("pctr").mean() > 0.17).alias("high"),
    )


def weighted_gain(rows, train, test, columns):
    counts = train.group_by(columns).len("train_n").join(
        test.group_by(columns).len("test_n"), on=columns, how="left",
    )
    ratio = (pl.col("test_n").fill_null(0) / len(test)) / (pl.col("train_n") / len(train))
    weights = counts.select(*columns, ratio.clip(0.15, 8).alias("weight"))
    active = rows.join(train, on="search_id", how="left", validate="1:1").join(
        weights, on=columns, how="left", validate="m:1",
    )
    if active["weight"].null_count():
        raise ValueError("Для части проверочных выдач не нашлись веса")
    w = active["weight"].to_numpy()
    w = w / w.sum()
    previous, current = [k for k in rows.columns if k.startswith("V")][-2:]
    delta = (active[current] - active[previous]).to_numpy()
    return float(w @ delta), float(1 / (w @ w))


def shift_report(rows, days):
    train, test = profiles("train", days), profiles("test", days)
    previous = [k for k in rows.columns if k.startswith("V")][-2]
    for columns, label in [
        (["days_ago"], "Давность просмотров"),
        (["days_ago", "repeat", "high"], "Давность, наличие просмотренных товаров и средний pctr"),
    ]:
        gain, n = weighted_gain(rows, train, test, columns)
        print(f"{label}, взвешенное изменение к {previous} {gain:+.6f}, эффективный размер выборки {n:.0f}")
