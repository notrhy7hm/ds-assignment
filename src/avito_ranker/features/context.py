from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

from avito_ranker.features.expanded import phonetic
from avito_ranker.paths import CACHE, RAW
from avito_ranker.metrics import KEYS, group_sizes
from avito_ranker.features.text import tokens, trigrams

C = pl.col
PROFILE = [
    "day", "category", "location_id", "user_views_7d", "user_logcat_views_7d",
    "user_logcat_median_view_price_7d",
]
HOURS = "user_logcat_hours_since_view"
PAST = [
    "prev_n", "prev_same", "prev_recall_diff", "prev_frac_diff",
    "prev_exact_diff", "prev_num_diff", "prev_old_diff", "prev_dist_diff",
]


@lru_cache(maxsize=20000)
def parts(text):
    words = [phonetic(w) for w in tokens(text or "")]
    return {w[:4] for w in words}, trigrams(words), {w for w in words if w.isdigit()}


def earlier_queries(raw):
    queries = (
        raw.group_by("search_id", maintain_order=True)
        .agg(C(*PROFILE, HOURS, "query").first(), C("price").median())
        .filter(C(HOURS).is_not_null())
        .sort(PROFILE + [HOURS, "search_id"])
    )
    fields = ["search_id", HOURS, "query", "price"]
    profiles = queries.group_by(PROFILE, maintain_order=True).agg(C(fields)).select(fields)
    info = {}
    for ids, times, terms, prices in profiles.iter_rows():
        for i, t in enumerate(times):
            earlier = []
            for j in range(i - 1, -1, -1):
                if t - times[j] > 1:
                    break
                if times[j] < t:
                    earlier.append(j)
            if earlier:
                last = earlier[0]
                prev = list(dict.fromkeys(terms[j] for j in earlier if terms[j] != terms[i]))[:5]
                info[ids[i]] = (prev, terms[last] == terms[i], prices[last])
    return info


def past_features(raw, selected):
    info = earlier_queries(raw)
    groups = selected.group_by("search_id", maintain_order=True).agg(C("query").first(), C("title"))
    values = np.zeros((len(selected), len(PAST)), np.float32)
    offset = 0
    for sid, query, titles in groups.iter_rows():
        block = values[offset:offset + len(titles)]
        offset += len(block)
        if sid not in info:
            continue
        prev, same, price = info[sid]
        block[:, 0], block[:, 1], block[:, -1] = len(prev), same, price
        if not prev:
            continue
        qw, qg, qn = parts(query)
        history = [parts(s) for s in prev]
        words = [w - qw for w, _, _ in history]
        grams = [g - qg for _, g, _ in history]
        nums = set.union(*(n for _, _, n in history)) - qn
        for row, title in zip(block, titles):
            w, g, n = parts(title)
            hits = [len(z & g) / max(1, len(z)) for z in grams]
            row[2:-1] = (
                max(len(z & w) / max(1, len(z)) for z in words),
                max(hits),
                max(len(z & w) / max(1, len(z)) for z, _, _ in history),
                len(n & nums), sum(hits) / len(hits),
            )
    frame = pl.DataFrame(values, schema=PAST, orient="row").with_columns(
        selected["search_id"].rle_id().alias("_group"), selected["price"].log1p().alias("_price")
    )
    frame = frame.with_columns((C("_price") - C(PAST[-1]).log1p()).abs().alias(PAST[-1]))
    return frame.select(
        *PAST[:2], *[(C(k) - C(k).mean().over("_group")).alias(k) for k in PAST[2:]]
    ).cast(pl.Float32)


INPUTS = """
p_z price item_age_days text_affinity user_logcat_views_7d exp_price exp_age exp_p
price_resid budget_diff sim_mean title_len user_item_views_7d
""".split()
NEIGHBORS = """
cost_ld cost_title_ld cost_title_mean cost_title_score cost_title_txt cost_title_winner
cost_title_pv cost_title_lower cost_title_cnt title_ld title_txt age_ld age_cnt cost_age_ld
cost_age_cnt disc_ld disc_cnt theory_ld theory_cnt rel_ld cond_ld cond_cnt pub_mean history_ld
theme_ld resid_ld lex_ld
""".split()


def neighborhood(group):
    a, titles = group
    z, price, age, rel, hist, ep, ea, ec, disc, budget, common, length, seen = a.T
    x = np.log1p(price.clip(5, None))
    y = np.log1p(age)
    z = z.clip(-2.8, 2.8)
    sim = process.cdist(titles, titles, scorer=fuzz.ratio, dtype=np.float32) * 0.01

    def center(v):
        return v - v.mean()

    def distance(v):
        return np.abs(v[:, None] - v)

    alt = z - 0.18 * rel + 0.25 * center(x).clip(-1, 1) - 0.4 * center(ec).clip(-1, 1)
    affinity = (
        z * 0.48 + 0.4 * rel - 0.16 * center(x).clip(-1, 1) - 0.11 * center(y).clip(-1, 1)
        - 0.18 * budget.clip(0, 2) + 0.55 * (seen > 0)
    )
    best = np.exp(1.7 * affinity)
    best /= best.sum()
    dx, dy = distance(x), distance(y)
    phase = distance(age) % 1
    distances = {
        "cost": dx * 2, "cost_title": dx * 1.5 + 3 * (1 - sim),
        "title": 4 * (1 - sim), "age": dy, "cost_age": dx + dy * 0.6,
        "disc": distance(disc), "theory": distance(ep) * 1.5, "rel": distance(rel),
        "cond": (0.5 * distance(ea) + 0.6 * distance(ep) + 0.6 * distance(ec)
                 + 0.8 * distance(common) + 0.018 * distance(length)),
        "pub": np.minimum(phase, 1 - phase) * 100, "history": (distance(hist) > 0) * 10,
        "theme": distance(ec), "resid": distance(y - ea), "lex": distance(length) * 0.1,
    }
    signals = {
        "ld": z, "score": alt, "txt": rel, "pv": center(x), "lower": center(y), "cnt": affinity
    }
    result = {}
    for name, d in distances.items():
        kernel = np.exp(-d)
        np.fill_diagonal(kernel, 0)
        weights = kernel / (0.8 + kernel.sum(axis=1)[:, None])
        result[name + "_mean"] = kernel.mean(axis=1)
        for key, signal in signals.items():
            if name + "_" + key in NEIGHBORS:
                result[name + "_" + key] = weights @ signal
        if name == "cost_title":
            result[name + "_winner"] = kernel @ best - result[name + "_mean"]
    return np.column_stack([result[k] for k in NEIGHBORS]).astype(np.float32)


def _batch(groups):
    return np.vstack([neighborhood(group) for group in groups])


def neighbor_features(frame, selected, workers):
    x = np.nan_to_num(frame.select(INPUTS).to_numpy(order="c")).astype(np.float64)
    titles = [" ".join(sorted(tokens(s or ""))) for s in selected["title"]]
    sizes = group_sizes(frame)
    groups = [(x[i:i+n], titles[i:i+n]) for i, n in zip(np.cumsum(sizes) - sizes, sizes)]
    batches = (groups[i:i+100] for i in range(0, len(groups), 100))
    if workers == 1:
        result = list(map(_batch, batches))
    else:
        with get_context("spawn").Pool(workers) as pool:
            result = list(pool.imap(_batch, batches))
    return pl.DataFrame(np.vstack(result), schema=NEIGHBORS, orient="row")


def style_features(selected):
    title = C("title").fill_null("")
    lower = title.str.to_lowercase().str.replace_all("ё", "е")
    price = C("price").fill_null(0)
    patterns = {
        "dash": "[-–]", "sales": "прод[аю]|отда[юм]|срочн|торг|обмен|сво[йеяю]",
        "used": r"\bб[. /]?у\b|подерж|состояни|носил|носили|пользо|идеал|с рук|как нов",
        "art": r"артикул|\bарт\b|\bкод\b|\bсклад|[№#]",
        "genuine": "оригин|original|фирмен|подлин",
        "new": r"\bнов[ыаое]|\bnew\b|запечат|не нос|не расп",
        "contract": r"достав|гарант|налич|заказ|склад|опт|скидк|акци|распрод|\bцена|бесплат|\bпод ключ",
        "size": r"размер|рост|\bсм\b|\bмм\b|\bм\b|литр|[0-9]\s?[xх*][0-9]",
        "code": r"\d{5,}", "for": r"\bдля\b|\bот\b",
        "broken": (r"\bне раб|на зап|на раз|дефект|проблем|прочт|разбор|слом|ремонт|"
                   r"восстан|запчаст|битый|разбит|чита[йт]|описан"),
        "set": r"комплект|набор|штук|\bшт\b|пара|\bлот\b|вместе", "emark": "[!+]",
    }
    latin = (lower.str.count_matches("[a-z]") / (title.str.len_chars() + 1)).cast(pl.Float32)
    return selected.select(
        *[lower.str.count_matches(v).alias("st_" + k) for k, v in patterns.items()],
        (latin - latin.mean().over("search_id")).alias("latin_shr_diff"),
        (price % 100 == 99).alias("nines"), (price % 100 == 90).alias("ninety"),
        (price % 5 == 0).alias("round5"), (price % 500 == 0).alias("fivehund"),
    ).cast(pl.Float32)


def cached_context(keys, part, columns=None):
    cache = CACHE / f"{part}_context_v4.parquet"
    sources = [RAW / f"{part}.csv.gz", RAW / "train.csv.gz", Path(__file__)]
    sources += [Path(__file__).with_name(filename) for filename in (
        "expanded.py", "text.py", "base.py", "price.py", "neighbors.py", "titles.py",
    )]
    if cache.exists() and cache.stat().st_mtime >= max(p.stat().st_mtime for p in sources):
        cached = pl.read_parquet(cache, columns=columns)
        if cached.select(KEYS).equals(keys):
            return cached
    return None


def add_context(frame, part, workers):
    keys = frame.select(KEYS)
    source = RAW / f"{part}.csv.gz"
    cache = CACHE / f"{part}_context_v4.parquet"
    cached = cached_context(keys, part)
    if cached is not None:
        return frame.hstack(cached.drop(KEYS))

    print(f"Готовлю окружение объявлений для {part}", flush=True)
    raw = pl.read_csv(
        source, columns=KEYS + PROFILE + [HOURS, "query", "title", "price"],
        schema_overrides={"price": pl.Float64, "user_logcat_median_view_price_7d": pl.Float64},
        infer_schema_length=20000,
    )
    selected = keys.join(
        raw.select(*KEYS, "query", "title", "price"), on=KEYS, how="left",
        validate="1:1", maintain_order="left",
    )
    extra = past_features(raw, selected).hstack(neighbor_features(frame, selected, workers))
    extra = extra.hstack(style_features(selected))
    CACHE.mkdir(parents=True, exist_ok=True)
    keys.hstack(extra).write_parquet(cache)
    return frame.hstack(extra)


def enrich(frame):
    names = """
    sim_cheaper sim_mean title_len item_age_days exp_p vec_idf user_logcat_views_7d exp_age
    price_resid exp_price sim_top cost_title_ld cost_ld title_ld disc_ld cost_title_cnt
    cost_title_mean text_affinity tri_precision transpartial tri_recall transidf price_relev
    budget_diff price price_density ctr_density_change pctr sim_dp extra_count sim_younger
    """.split()

    def scale(k):
        x = C(k)
        if k in ["price", "item_age_days", "user_logcat_views_7d"]:
            x = x.log1p()
        z = (x - x.mean().over("id")) / (x.std(ddof=0).over("id") + 1e-4)
        return z.clip(-3, 3).alias(k + "_normgroup")

    correlations = {
        "cost": "price", "age": "item_age_days", "text": "text_affinity", "exp": "exp_p",
        "resid": "price_resid", "length": "title_len", "value": "exp_price", "exp_age": "exp_age",
    }
    frame = frame.with_columns(C("search_id").rle_id().alias("id"))
    frame = frame.with_columns(*[scale(k) for k in names])
    frame = frame.with_columns(
        (C("price").log1p() - C("price").log1p().mean().over("id")).clip(-3, 3).alias("cheap"),
        (C("item_age_days").log1p() - C("item_age_days").log1p().mean().over("id"))
        .clip(-4, 4).alias("fresh"),
        *[(C("p_z") * C("price_z_clipped" if k == "cost" else v + "_normgroup"))
          .mean().over("id").alias("by_" + k) for k, v in correlations.items()],
    )
    return frame.with_columns(
        *[(C("by_" + k) * C(v + "_normgroup")).alias("matches_" + k)
          for k, v in correlations.items()]
    ).drop("id")
