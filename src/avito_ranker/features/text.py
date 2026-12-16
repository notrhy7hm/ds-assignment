import math
import re
from collections import Counter
from multiprocessing import get_context

import numpy as np
import polars as pl
from rapidfuzz import fuzz

TOKEN = re.compile(r"[а-яa-z]+|[0-9]+")
TRIGRAMS = [
    "tri_recall", "tri_precision", "tri_cosine", "tri_idf",
    "common", "extra_common", "min_common",
]
COLUMNS = [
    "query_len", "title_len", "query_words", "title_words", "title_digits",
    "word_recall", "word_precision", "prefix_recall", "number_recall",
    "number_extra", "substring", "similarity", "partial", "token_sort",
    "soft_recall", "last_word_sim", "upper_share", "punctuation",
] + TRIGRAMS


def tokens(text):
    return TOKEN.findall(text.lower().replace("ё", "е"))


def parse_query(query):
    words = tokens(query)
    return (
        " ".join(words), words, set(words), {w[:4] for w in words},
        {w for w in words if w.isdigit()},
    )


def compare(parsed_query, title, title_words):
    q, words, qset, prefixes, numbers = parsed_query
    t = " ".join(title_words)
    tset = set(title_words)
    digits = {w for w in tset if w.isdigit()}
    matched = len(qset & tset)
    matches = [
        100 if w in tset else max((fuzz.ratio(w, v) for v in tset), default=0)
        for w in words
    ]
    return (
        len(q), len(title), len(words), len(title_words), len(digits),
        matched / max(len(qset), 1), matched / max(len(tset), 1),
        len(prefixes & {w[:4] for w in tset}) / max(len(prefixes), 1),
        len(numbers & digits) / len(numbers) if numbers else np.nan,
        len(digits - numbers), bool(q) and q in t,
        fuzz.ratio(q, t), fuzz.partial_ratio(q, t), fuzz.token_sort_ratio(q, t),
        sum(matches) / max(len(matches), 1), matches[-1] if matches else 0,
        sum(map(str.isupper, title)) / max(len(title), 1),
        len(title) - sum(map(len, title_words)) - title.count(" "),
    )


def trigrams(words):
    return {
        word[i:i + 3] for word in words for i in range(max(1, len(word) - 2))
    }


def search_features(query, titles):
    parsed = parse_query(query or "")
    q = trigrams(parsed[1])
    words = [tokens(t) for t in titles]
    grams = [trigrams(w) for w in words]
    counts = Counter(g for title_grams in grams for g in title_grams)
    n = len(titles)
    weights = {g: math.log((n + 1) / (counts[g] + 1)) + 0.15 for g in q}
    total = sum(weights.values()) or 1
    nq = max(1, len(q))
    for title, title_words, t in zip(titles, words, grams):
        common = q & t
        extra = t - q
        nt = max(1, len(t))
        yield compare(parsed, title, title_words) + (
            len(common) / nq, len(common) / nt, len(common) / math.sqrt(nq * nt),
            sum(weights[g] for g in common) / total,
            sum(counts[g] - 1 for g in t) / nt / n,
            sum(counts[g] - 1 for g in extra) / max(len(extra), 1) / n,
            min((counts[g] for g in common), default=n + 1) / n,
        )


def _chunk(rows):
    return np.asarray(
        [row for q, titles in rows for row in search_features(q, titles)], dtype=np.float32
    )


def text_features(frame, workers):
    grouped = frame.group_by("search_id", maintain_order=True).agg(
        pl.col("query").first(), pl.col("title").fill_null("")
    ).drop("search_id")
    chunks = (part.rows() for part in grouped.iter_slices(400))
    if workers == 1:
        return np.vstack(list(map(_chunk, chunks)))
    with get_context("spawn").Pool(workers) as pool:
        return np.vstack(list(pool.imap(_chunk, chunks)))
