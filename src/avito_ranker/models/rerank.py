import numpy as np
from rapidfuzz import fuzz, process

from avito_ranker.metrics import group_sizes
from avito_ranker.features.text import tokens


def distances(values):
    return np.abs(values[:, :, None] - values[:, None, :])


def comparisons(scores, prices, ages, titles, expected_price, expected_age, expected_p, length):
    batch, n = scores.shape
    if n == 1:
        return np.zeros_like(scores)
    sim = np.stack([
        process.cdist(t, t, scorer=fuzz.ratio, dtype=np.float32) for t in titles
    ]) * 0.01
    title_distance = 1 - sim
    cost = np.log1p(np.clip(prices, 10, 1e8))
    price_distance = distances(cost)
    age_distance = distances(np.log1p(ages))
    style = distances(expected_p) + 0.012 * distances(length) + 0.5 * distances(expected_age)

    weights = np.exp(1.7 * (scores - scores.mean(axis=1, keepdims=True)).clip(-3, 3))
    weights /= weights.sum(axis=1, keepdims=True)
    views = [
        price_distance + 0.75 * age_distance + 3 * title_distance,
        1.8 * price_distance + 3.5 * title_distance,
        2.2 * price_distance + 6 * title_distance,
        style + price_distance + 0.35 * age_distance + 2 * title_distance,
        1.5 * distances(expected_price),
    ]
    closeness = []
    diag = np.arange(n)
    for distance in views:
        kernel = np.exp(-distance)
        kernel[:, diag, diag] = 0
        total = kernel.sum(axis=2)
        weighted = (kernel @ weights[:, :, None]).reshape(batch, n)
        relative = np.log((weighted + 0.04) / (0.04 + total / n))
        closeness.append(relative.astype(np.float32))
    return np.mean(closeness, axis=0)


def adjustments(frame, scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.shape != (len(frame),) or not np.isfinite(scores).all():
        raise ValueError("Нужен один конечный скор V4 на строку")
    sizes = group_sizes(frame)
    starts = np.cumsum(sizes) - sizes
    names = ["price", "item_age_days", "exp_price", "exp_age", "exp_p_diff", "title_len"]
    inputs = [frame[k].to_numpy().astype(np.float64) for k in names]
    titles = [" ".join(sorted(tokens(t or ""))) for t in frame["title"]]
    near = np.zeros(len(frame), dtype=np.float32)
    for n in np.unique(sizes):
        groups = starts[sizes == n]
        batch = max(1, min(512, 1_000_000 // int(n)**2))
        for i in range(0, len(groups), batch):
            offsets = groups[i:i+batch]
            idx = offsets[:, None] + np.arange(n)
            strings = [titles[j:j+n] for j in offsets]
            price, age, *other = [a[idx] for a in inputs]
            near[idx] = comparisons(scores[idx], price, age, strings, *other)

    p, avg, z = [frame[k].to_numpy() for k in ("pctr", "p_mean", "p_z")]
    correction = (avg > 0.17) * (0.32 * z - np.tanh((p - 0.27) / 0.021))
    return near, correction


def keep_first(scores, revised, sizes):
    starts = np.cumsum(sizes) - sizes
    best = np.maximum.reduceat(scores, starts)
    tied = scores == np.repeat(best, sizes)
    winners = np.minimum.reduceat(np.where(tied, np.arange(len(scores)), len(scores)), starts)
    result = revised.copy()
    top = np.maximum.reduceat(revised, starts)
    result[winners] = top + np.maximum(1, np.abs(top)) * 1e-8
    return result


def rerank(frame, scores):
    scores = np.asarray(scores, dtype=np.float64)
    near, correction = adjustments(frame, scores)
    revised = scores + 0.15 * (near + correction)
    return keep_first(scores, revised, group_sizes(frame))
