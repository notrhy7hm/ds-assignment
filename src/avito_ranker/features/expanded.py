import math
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz import fuzz

from avito_ranker.paths import CACHE, RAW
from avito_ranker.metrics import KEYS
from avito_ranker.features.text import tokens, trigrams

C = pl.col
HISTORY = [
    "seconds_since", "prev_count", "prev_pctr", "prev_pd", "same_query", "same_views",
    "dp", "dpd", "repeat_share", "repeat_time", "dp_vs_other", "dp_rank",
]


def history(raw):
    age = "item_age_days"
    item_day = ["day", "item_id"]
    keys = [*item_day, age]
    rows = raw.select(*KEYS, "day", age, "query", "user_views_7d", "pctr").with_columns(
        (C("pctr") - C("pctr").mean().over("search_id")).alias("pd")
    )
    events = (
        rows.filter(pl.struct(item_day).is_duplicated())
        .group_by(keys).agg(
            C("pctr").mean(), C("pd").mean(), C("query").first(), C("user_views_7d").first()
        )
        .sort(keys)
        .with_columns(pl.struct(item_day).rle_id().alias("group"))
    )
    previous = events.select(
        *keys,
        *[C(k).shift().over("group").alias("prev_" + k)
          for k in [age, "pctr", "pd", "query", "user_views_7d"]],
        pl.int_range(pl.len()).over("group").alias("prev_count"),
    )
    rows = rows.join(previous, on=keys, how="left", maintain_order="left")
    rows = rows.select(
        *KEYS,
        ((C(age) - C("prev_" + age)) * 86400).alias("seconds_since"),
        C("prev_count").fill_null(0), C("prev_pctr"), C("prev_pd"),
        (C("prev_query") == C("query")).alias("same_query"),
        (C("prev_user_views_7d") == C("user_views_7d")).alias("same_views"),
        (C("pctr") - C("prev_pctr")).alias("dp"),
        (C("pd") - C("prev_pd")).alias("dpd"),
    ).with_columns(
        (C("prev_count") > 0).mean().over("search_id").alias("repeat_share"),
        C("seconds_since").median().over("search_id").alias("repeat_time"),
        (C("dp") - C("dp").median().over("search_id")).alias("dp_vs_other"),
        C("dp").rank().over("search_id").alias("dp_rank"),
    )
    return rows.select(*KEYS, C(HISTORY).cast(pl.Float32))


TRANSLIT = str.maketrans(dict(zip(
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "a b v g d e e zh z i i k l m n o p r s t u f h c ch sh sh _ i _ e yu ya".split(),
)))
SIMILARITY = [
    "transidf", "transrec", "transprec", "transmean", "transmin", "transfuzzy",
    "transpartial", "preidf", "prenorm", "exactidf", "centralw", "extraw", "rarew",
]
TEXT = SIMILARITY + [
    "extra_count", "word_alpha", "word_preprec", "start_match", "end_match",
    "first_match", "unique_word",
]


@lru_cache(maxsize=100000)
def phonetic(word):
    value = word.translate(TRANSLIT).replace("_", "")
    for src, dst in [("ck", "k"), ("x", "ks"), ("w", "v"), ("ph", "f"),
                     ("y", "i"), ("c", "k"), ("j", "zh")]:
        value = value.replace(src, dst)
    return value


def word_features(query, titles):
    query = tokens(query or "")
    titles = [tokens(t or "") for t in titles]
    words = set(query)
    alpha = {w for w in words if not w.isdigit()}
    qnorm = [phonetic(w) for w in query]
    tnorm = [[phonetic(w) for w in t] for t in titles]
    qtri = trigrams(qnorm)
    ttri = [trigrams(t) for t in tnorm]
    n = len(titles)
    prefixes = {w[:4] for w in query}
    title_prefixes = [{w[:4] for w in t} for t in titles]
    counts = Counter(w for t in title_prefixes for w in t)
    tri_count = Counter(w for t in ttri for w in t)

    def idf(count, offset=0.2):
        return math.log((n + 1) / (count + 1)) + offset

    tri_weights = {w: idf(tri_count[w], 0.1) for w in qtri}
    pre_weights = {w: idf(counts[w]) for w in prefixes}
    word_weights = {w: idf(sum(w in t for t in titles)) for w in words}
    for title, normalized, grams, stems in zip(titles, tnorm, ttri, title_prefixes):
        matched = stems & prefixes
        exact = set(title)
        matches = [max((fuzz.ratio(w, v) for v in normalized), default=0) for w in qnorm]
        pre_score = sum(pre_weights[w] for w in matched)
        yield (
            sum(tri_weights[w] for w in grams & qtri) / (sum(tri_weights.values()) or 1),
            len(grams & qtri) / max(1, len(qtri)), len(grams & qtri) / max(1, len(grams)),
            sum(matches) / max(1, len(matches)), min(matches, default=0),
            sum(v > 75 for v in matches) / max(1, len(matches)),
            fuzz.partial_ratio("".join(qnorm), "".join(normalized)),
            pre_score / (sum(pre_weights.values()) or 1), pre_score / math.sqrt(max(1, len(stems))),
            sum(word_weights[w] for w in exact & words) / (sum(word_weights.values()) or 1),
            sum(counts[w] - 1 for w in stems) / n / max(len(stems), 1),
            sum(counts[w] - 1 for w in stems - prefixes) / n / max(len(stems - prefixes), 1),
            min((counts[w] / n for w in matched), default=1.1),
            len(stems - prefixes), len(exact & alpha) / max(1, len(alpha)),
            len(matched) / max(1, len(stems)),
            bool(title) and title[0] in words, bool(title) and title[-1] in words,
            bool(title) and bool(query) and title[0] == query[0],
            sum(counts[w] == 1 for w in stems) / max(len(stems), 1),
        )


def _chunk(rows):
    return np.asarray([a for q, ts in rows for a in word_features(q, ts)], dtype=np.float32)


def extra_text(frame, workers):
    groups = frame.group_by("search_id", maintain_order=True).agg(
        C("query").first(), C("title")
    ).drop("search_id")
    chunks = (part.rows() for part in groups.iter_slices(300))
    if workers == 1:
        values = np.vstack(list(map(_chunk, chunks)))
    else:
        with get_context("spawn").Pool(workers) as pool:
            values = np.vstack(list(pool.imap(_chunk, chunks)))
    result = pl.DataFrame(values, schema=TEXT, orient="row")
    result = result.with_columns(frame["search_id"].rle_id().alias("id"))
    return result.with_columns(
        *[(C(k) - C(k).mean().over("id")).alias(k + "_diff") for k in SIMILARITY],
        *[(C(k).rank().over("id") / pl.len().over("id")).alias(k + "_rank") for k in SIMILARITY],
    ).drop("id").cast(pl.Float32)


def expand(frame, part, workers):
    path = CACHE / f"{part}_extra.parquet"
    source = RAW / f"{part}.csv.gz"
    modified = max(p.stat().st_mtime for p in (source, Path(__file__), Path(__file__).with_name("text.py")))
    keys = frame.select(KEYS)
    if path.exists() and path.stat().st_mtime >= modified:
        cached = pl.read_parquet(path)
        if cached.select(KEYS).equals(keys):
            return frame.hstack(cached.drop(KEYS))

    print(f"Дополнительные признаки для {part}", flush=True)
    raw = pl.read_csv(source, columns=KEYS + [
        "day", "query", "title", "pctr", "item_age_days", "user_views_7d"
    ], infer_schema_length=20000)
    hist = keys.join(history(raw), on=KEYS, how="left", maintain_order="left", validate="1:1")
    text = keys.join(raw.select(*KEYS, "title", "query"), on=KEYS, how="left", maintain_order="left")
    added = hist.hstack(extra_text(text, workers))
    CACHE.mkdir(parents=True, exist_ok=True)
    added.write_parquet(path)
    return frame.hstack(added.drop(KEYS))
