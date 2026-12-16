from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from avito_ranker.paths import CACHE, RAW
from avito_ranker.metrics import KEYS
from avito_ranker.features.text import tokens

C = pl.col
NAMES = [
    "vec_sim", "vec_idf", "vec_extra", "vec_miss", "vec_rest",
    "idf_pre", "idf_rec", "idf_avg", "unknown_or_repeated", "idf_sum", "in_words",
    "exp_price", "price_resid", "abs_resid", "exp_age", "age_resid", "exp_p", "p_resid",
]
RANKED = NAMES[:4] + NAMES[11:]
FEATURES = NAMES + [k + "_diff" for k in NAMES] + [k + "_rank" for k in RANKED]


@lru_cache(maxsize=40000)
def tokenize(title):
    return tuple(word[:5] for word in tokens(title or ""))


def pairs(words):
    return set(zip(words, words[1:]))


def matrix(titles, vocab, bigrams=False):
    indices, pointers = [], [0]
    for title in titles:
        words = tokenize(title)
        indices.extend(vocab[w] for w in set(words) if w in vocab)
        if bigrams:
            indices.extend(vocab[p] for p in pairs(words) if p in vocab)
        pointers.append(len(indices))
    result = csr_matrix(
        (np.ones(len(indices), np.float32), np.asarray(indices, np.int32), np.asarray(pointers, np.int32)),
        shape=(len(titles), len(vocab)),
    )
    result.sort_indices()
    return result


def unit(x):
    return x / np.sqrt((x * x).sum(axis=1, keepdims=True) + 1e-8)


def fit_attributes(x, corpus):
    categories = corpus["category"].to_numpy()
    y = np.column_stack([
        np.log1p(corpus["price"].to_numpy().clip(50, 5e6)),
        np.log1p(corpus["item_age_days"].to_numpy()),
        corpus["pctr"].to_numpy() * 16,
    ])
    counts = np.bincount(categories, minlength=200)
    sums = np.stack([np.bincount(categories, a, minlength=len(counts)) for a in y.T], axis=1)
    means = sums / np.maximum(counts[:, None], 1)
    y -= means[categories]
    l2 = 12
    scale = np.sqrt(np.asarray(x.sum(axis=0)).ravel() + l2)[:, None]

    def loss(params):
        coef = params.reshape(-1, 3) / scale
        residual = x @ coef - y
        value = ((residual**2).sum() + l2 * (coef**2).sum()) / 2
        grad = (x.T @ residual + l2 * coef) / scale
        return value, grad.ravel()

    fit = minimize(loss, np.zeros(3 * x.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 24})
    return (fit.x.reshape(-1, 3) / scale).astype(np.float32), means


def fit_titles(raw):
    corpus = raw.filter(C("day") == 0).unique("item_id", keep="first", maintain_order=True)
    titles = corpus["title"].to_list()
    freq = Counter(w for t in titles for w in set(tokenize(t)))
    words = sorted(w for w, count in freq.items() if count >= 4)
    vocab = {w: i for i, w in enumerate(words)}
    x = matrix(titles, vocab)

    cooc = (x.T @ x).tocsr()
    df = cooc.diagonal()
    cooc.setdiag(0)
    cooc.eliminate_zeros()
    cooc.sort_indices()
    values = cooc.data
    cooc.data = np.log1p(values) * np.sqrt(values / (values + 3)) / (df[cooc.indices]**0.35)
    rng = np.random.default_rng(42)
    vectors = unit(cooc @ rng.standard_normal((len(words), 128), dtype=np.float32))
    idf = np.log(len(titles) / df).astype(np.float32)

    freq_pairs = Counter(p for t in titles for p in pairs(tokenize(t)))
    common = sorted(p for p, count in freq_pairs.items() if count >= 8)
    vocab.update({p: i + len(words) for i, p in enumerate(common)})
    coef, means = fit_attributes(matrix(titles, vocab, bigrams=True), corpus)
    return vocab, vectors, idf, coef, means


def embed(rows, model):
    vocab, vectors, idf, coef, means = model
    titles = rows["title"].to_list()
    x = matrix(titles, vocab, bigrams=True)
    expected = x @ coef + means[rows["category"].to_numpy()]
    price_diff = np.log1p(rows["price"].to_numpy()) - expected[:, 0]
    age_diff = np.log1p(rows["item_age_days"].to_numpy()) - expected[:, 1]
    p_diff = rows["pctr"].to_numpy() * 16 - expected[:, 2]

    title = x[:, :len(idf)]
    query = matrix(rows["query"].to_list(), vocab)[:, :len(idf)]
    shared = title.multiply(query)
    tv, qv = unit(title @ vectors), unit(query @ vectors)
    extra, missing = unit((title - shared) @ vectors), unit((query - shared) @ vectors)
    count = title @ np.ones(len(idf), np.float32)
    other = np.asarray([len(tokenize(a)) for a in titles]) - count
    tw, qw, overlap = title @ idf, query @ idf, shared @ idf
    weighted = idf[:, None] * vectors

    def cos(a, b):
        return np.sum(a * b, axis=1)

    return np.column_stack([
        cos(tv, qv), cos(unit(title @ weighted), unit(query @ weighted)),
        cos(extra, qv), cos(missing, tv), cos(extra, missing),
        overlap / np.maximum(tw, 1), overlap / np.maximum(qw, 1), tw / np.maximum(count, 1),
        other, tw, count, expected[:, 0], price_diff, np.abs(price_diff),
        expected[:, 1], age_diff, expected[:, 2], p_diff,
    ]).astype(np.float32)


def raw_text(part):
    return pl.read_csv(
        RAW / f"{part}.csv.gz", infer_schema_length=20000,
        columns=KEYS + ["day", "category", "query", "title", "pctr", "price", "item_age_days"],
        schema_overrides={"price": pl.Float64},
    )


def add_titles(frames):
    model = None
    result = {}
    for part, frame in frames.items():
        path = CACHE / f"{part}_titles_v3.parquet"
        sources = [Path(__file__), Path(__file__).with_name("text.py"), RAW / "train.csv.gz", RAW / f"{part}.csv.gz"]
        keys = frame.select(KEYS)
        if path.exists() and path.stat().st_mtime >= max(p.stat().st_mtime for p in sources):
            cached = pl.read_parquet(path)
            if cached.select(KEYS).equals(keys):
                result[part] = frame.hstack(cached.drop(KEYS))
                continue

        print(f"Признаки заголовков для {part}", flush=True)
        raw = raw_text(part)
        if model is None:
            model = fit_titles(raw if part == "train" else raw_text("train"))
        ordered = keys.join(raw, on=KEYS, how="left", maintain_order="left", validate="1:1")
        values = np.vstack([embed(chunk, model) for chunk in ordered.iter_slices(35000)])
        extra = pl.DataFrame(values, schema=NAMES, orient="row")
        extra = extra.with_columns(keys["search_id"].rle_id().alias("id")).with_columns(
            *[(C(k) - C(k).mean().over("id")).alias(k + "_diff") for k in NAMES],
            *[(C(k).rank().over("id") / pl.len().over("id")).alias(k + "_rank") for k in RANKED],
        ).drop("id").cast(pl.Float32)
        CACHE.mkdir(parents=True, exist_ok=True)
        keys.hstack(extra).write_parquet(path)
        result[part] = frame.hstack(extra)
    return result
