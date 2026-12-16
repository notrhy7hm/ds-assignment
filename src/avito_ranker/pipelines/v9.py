from functools import lru_cache

import numpy as np
import polars as pl

from avito_ranker.features.context import HOURS, PROFILE
from avito_ranker.features.expanded import phonetic
from avito_ranker.features.text import tokens
from avito_ranker.metrics import KEYS, group_sizes
from avito_ranker.paths import RAW
from avito_ranker.pipelines import v8

C = pl.col
MATCH_FIELDS = [k for k in PROFILE if k != "category"]


@lru_cache(maxsize=90000)
def phrases(text):
    words = [phonetic(t) for t in tokens(text or "")]
    words = [t if t.isdigit() else t[:5] for t in words]
    return frozenset(zip(words, words[1:]))


def prior_phrases(raw):
    heads = raw.group_by("search_id", maintain_order=True).agg(
        C(*MATCH_FIELDS, HOURS, "query").first()
    )
    timed = heads.filter(C(HOURS).is_not_null()).sort([*MATCH_FIELDS, HOURS, "search_id"])
    columns = ["search_id", HOURS, "query"]
    grouped = timed.group_by(MATCH_FIELDS).agg(*columns).select(columns)
    result = {}
    for ids, times, terms in grouped.iter_rows():
        for i, current in enumerate(ids):
            previous = set()
            for j in range(i - 1, -1, -1):
                interval = times[i] - times[j]
                if interval >= 4:
                    break
                if interval > 0 and terms[j] and terms[j] != terms[i]:
                    previous.add(terms[j])
                    if len(previous) == 12:
                        break
            if previous:
                extra = set().union(*(phrases(t) for t in previous)) - phrases(terms[i])
                if extra:
                    result[current] = extra
    return result


def phrase_matches(frame, history):
    sizes = group_sizes(frame)
    starts = np.cumsum(sizes) - sizes
    ids = frame["search_id"].gather(starts).to_list()
    titles = frame["title"].to_list()
    recent = (frame["history_hours"].gather(starts) < 48).fill_null(False).to_numpy()
    matched = np.zeros(len(frame), dtype=bool)
    for i in np.flatnonzero(recent):
        words = history.get(ids[i])
        if not words:
            continue
        block = slice(starts[i], starts[i] + sizes[i])
        shared = [words.intersection(phrases(t)) for t in titles[block]]
        common = set.intersection(*shared)
        matched[block] = [bool(s - common) for s in shared]
    return matched


def prepare(part, workers=5):
    frame = v8.prepare(part, workers)
    raw = pl.read_csv(
        RAW / f"{part}.csv.gz", columns=KEYS + MATCH_FIELDS + [HOURS, "query"],
        schema_overrides={"query": pl.String, "user_logcat_median_view_price_7d": pl.Float64},
        infer_schema_length=20000,
    ).sort(KEYS)
    hits = phrase_matches(frame, prior_phrases(raw))
    return frame.with_columns(pl.Series("previous_phrase", hits))


def rerank(frame, ranks):
    ranks = np.asarray(ranks, dtype=np.float64)
    if ranks.shape != (len(frame),) or not np.isfinite(ranks).all():
        raise ValueError("Нужен один конечный ранг V8 для каждой пары")
    sizes = group_sizes(frame)
    starts = np.cumsum(sizes) - sizes
    group = np.repeat(np.arange(len(sizes)), sizes)
    position = sizes[group] - ranks
    places = np.arange(len(frame)) - starts[group]
    order = np.lexsort((position, group))
    if not np.array_equal(position[order], places):
        raise ValueError("Входные ранги V8 должны быть перестановкой от 1 до размера выдачи")

    recent = (frame["history_hours"] < 48).fill_null(False).to_numpy()
    v4, v6, v7_score = (frame[k].to_numpy().astype(np.float64) for k in ("v4", "v6", "v7"))
    boost = frame["previous_phrase"].to_numpy().astype(np.float64)
    expected = frame["exp_p_diff"].to_numpy().astype(np.float64)
    if not all(np.isfinite(a).all() for a in (v4, v6, v7_score, boost, expected)):
        raise ValueError("Для ранжирования V9 нужны конечные значения")
    adjusted = v7_score + np.where(
        recent, 0.35 * (v6 - v7_score) + 0.20 * boost,
        0.15 * (v4 - v7_score) - 0.065 * expected,
    )
    if not np.isfinite(adjusted).all():
        raise ValueError("Получены некорректные скоры V9")
    selected = np.flatnonzero((position > 0) & (position < 10))
    sorted_rows = selected[np.lexsort((-adjusted[selected], group[selected]))]
    result = ranks.copy()
    result[sorted_rows] = ranks[order[(places > 0) & (places < 10)]]
    return result
