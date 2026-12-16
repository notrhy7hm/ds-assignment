import numpy as np
import polars as pl

from avito_ranker.metrics import KEYS, group_sizes, ideal_dcg

C = pl.col
LOG_FEATURES = {
    "price", "item_age_days", "user_views_7d", "user_logcat_views_7d",
    "user_logcat_median_view_price_7d", "median_age", "median_price", "same_history",
    "same_price", "same_title", "user_logcat_hours_since_view", "nearest_age",
    "seconds_since", "repeat_time",
}
CATEGORIES = [27, 10, 20, 19, 29, 97, 101, 39, 30, 21, 5, 88, 84, 82, 32, 36, 87, 83, 90, 2]


def matrix(frame):
    excluded = KEYS + [
        "day", "target", "category", "location_id", "user_item_hours_since_view", "user_item_views_7d"
    ]
    return frame.select(
        *[C(k).log1p() if k in LOG_FEATURES else C(k) for k in frame.columns if k not in excluded],
        (C("user_item_views_7d").fill_null(0) > 0).alias("seen"),
        C("user_item_views_7d").fill_null(0).clip(0, 5).alias("seen_times"),
        (1 / (C("user_item_hours_since_view") / 24 + 1)).fill_null(0).alias("seen_fresh"),
        C("user_logcat_hours_since_view").is_null().alias("missing"),
        *[(C("category") == k).alias(f"cat{k}") for k in CATEGORIES],
    ).to_numpy(order="c", writable=True)


def normalize(train, candidates):
    np.nan_to_num(train, copy=False)
    np.nan_to_num(candidates, copy=False)
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = train.std(axis=0, dtype=np.float64).clip(min=0.0001).astype(np.float32)
    for data in (train, candidates):
        data -= mean
        data /= scale
        data.clip(-5, 5, out=data)


def train_network(x, y, sizes, seed, width=48, batch_size=192):
    rng = np.random.default_rng(seed)
    starts = np.cumsum(sizes) - sizes
    gain = (y / np.repeat(ideal_dcg(y, sizes), sizes)).astype(np.float32)
    mass = np.repeat(np.add.reduceat(gain, starts), sizes)

    def weight(i, j):
        return (rng.normal(size=(i, j)) * np.sqrt(1 / i)).astype(np.float32)

    w = weight(x.shape[1], width)
    bias = np.zeros((1, width), dtype=np.float32)
    out = weight(width, 1) * 0.25
    params = [w, bias, out]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(8):
        lr = 0.003 if epoch < 5 else 0.001
        for i in rng.permutation(np.arange(0, len(sizes), batch_size)):
            end = min(i + batch_size, len(sizes))
            rows = slice(starts[i], starts[end] if end < len(sizes) else len(y))
            batch = x[rows]
            hidden = np.maximum(batch @ w + bias, 0)
            hidden[rng.random(hidden.shape, dtype=np.float32) < 0.15] = 0
            pred = (hidden @ out).ravel()

            offsets = starts[i:end] - starts[i]
            exp = np.exp(pred.clip(-30, 30))
            prob = exp / np.repeat(np.add.reduceat(exp, offsets), sizes[i:end])
            grad = ((mass[rows] * prob - gain[rows]) / batch_size).reshape(-1, 1)
            back = (grad @ out.T) * (hidden > 0)
            grads = [batch.T @ back, back.sum(axis=0, keepdims=True), hidden.T @ grad]

            step += 1
            for p, m, v, g in zip(params, first, second, grads):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g**2
                update = (m / (1 - 0.9**step)) / ((v / (1 - 0.999**step))**0.5 + 1e-8)
                p -= lr * (update + 0.02 * p)
        if epoch >= 4:
            yield w, bias, out


def predict(train, candidates, seeds=(0, 1)):
    x, valid = matrix(train), matrix(candidates)
    normalize(x, valid)
    sizes = group_sizes(train)
    scores = []
    for seed in seeds:
        print(f"Обучаю нейросеть, seed={seed}", flush=True)
        for w, bias, out in train_network(x, train["target"].to_numpy(), sizes, seed):
            scores.append((np.maximum(valid @ w + bias, 0) @ out).ravel() * 0.85)
    return np.mean(scores, axis=0)
