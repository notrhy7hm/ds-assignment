from multiprocessing import get_context

import numpy as np
import polars as pl

from avito_ranker.metrics import group_sizes

INPUTS = [
    "pctr", "p_z", "item_age_days", "price", "price_vs_user_logcat_median_7d",
    "transidf", "transprec", "prenorm", "transmean", "word_precision", "user_item_views_7d",
]
FEATURES = [
    "text_affinity", "search_affinity", "buyer_affinity",
    *[f"{weight}_{measure}" for weight in ("ctr", "lexical", "combined", "personal")
      for measure in ("dist_change", "dist_center", "dist_avg", "density_change", "budget_change")],
    *[f"by_{neighbor}_{measure}" for neighbor in ("price", "relevance", "age")
      for measure in ("pctr_gap", "text_gap", "personal_gap")],
    "pctr_mad", "pctr_sqrt", "pctr_ratio_log", "pctr_wins", "budget_centered",
    "budget_log", "budget_tanh", "budget_close", "price_signed_log", "price_z_clipped",
]


def centered(x):
    return x - x.mean()


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def price_features(rows):
    p, z, age, price, budget, idf, precision, prefix, fuzzy, exact, seen = rows.T
    x = centered(np.log1p(price))
    age = np.log1p(age)
    budget = np.abs(np.nan_to_num(budget))
    diff = x[:, None] - x
    dist = np.abs(diff)
    by_price = np.exp(-2 * dist)

    text = (0.9 * centered(idf) + 0.38 * centered(prefix) + 0.1 * centered(fuzzy)
            + 0.48 * centered(precision) + 0.7 * centered(exact))
    combined = z * 0.55 + text
    personal = combined - 0.3 * budget.clip(0, 2) + 0.55 * (seen > 0)
    values = [text, combined, personal]
    for scores in [z, text * 2, combined * 2, personal * 2]:
        weights = softmax(scores)
        delta = weights - 1 / len(x)
        values.extend([
            dist @ delta, np.abs(diff @ weights), dist @ weights,
            by_price @ delta, budget - weights @ budget,
        ])

    for feature in (x, text, age):
        w = np.exp(-2 * np.abs(feature[:, None] - feature))
        w /= w.sum(axis=1, keepdims=True)
        values.extend([w @ z - z, w @ text - text, w @ personal - personal])

    p_deviation = p - np.median(p)
    values.extend([
        p_deviation / (np.median(np.abs(p_deviation)) + 0.001),
        centered(p) / np.sqrt(p.mean() + 0.003),
        np.log((0.01 + p) / (0.01 + p.mean())),
        (p[:, None] > p).mean(axis=1),
        centered(budget), centered(np.log(1 + budget)), centered(np.tanh(budget)),
        centered(np.exp(-2 * budget)), np.sign(x) * np.log1p(np.abs(x)),
        (x / (x.std() + 0.2)).clip(-2, 2),
    ])
    return np.column_stack(values).astype(np.float32)


def _chunk(groups):
    return np.vstack([price_features(group) for group in groups])


def add_price_context(frame, workers):
    x = frame.select(INPUTS).to_numpy(order="c").astype(np.float64)
    groups = np.split(x, np.cumsum(group_sizes(frame))[:-1])
    chunks = (groups[i:i + 200] for i in range(0, len(groups), 200))
    if workers == 1:
        result = list(map(_chunk, chunks))
    else:
        with get_context("spawn").Pool(workers) as pool:
            result = list(pool.imap(_chunk, chunks))
    extra = pl.DataFrame(np.vstack(result), schema=FEATURES, orient="row")
    return frame.hstack(extra)
