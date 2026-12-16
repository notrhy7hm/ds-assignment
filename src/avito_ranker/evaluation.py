import numpy as np
import polars as pl

from avito_ranker.pipelines import v4
from avito_ranker.pipelines.v5 import prepare
from avito_ranker.metrics import KEYS, NDCG10, group_sizes
from avito_ranker.models.rerank import rerank
from avito_ranker.submission import write_submission
from avito_ranker.pipelines.v3 import read_base

C = pl.col


def stages(refine):
    if refine is None:
        return ()
    return (refine,) if callable(refine) else refine


def refinements(frame, scores, refine):
    for version, step in enumerate(stages(refine), 6):
        frame = frame.with_columns(pl.Series(f"v{version - 1}", scores))
        scores = step(frame, scores)
        yield version, scores


def compare(valid, scores, refine=None):
    if not valid.select(KEYS).equals(scores.select(KEYS)):
        raise ValueError("Пары проверки отличаются от пар в прогнозах. Обновите их через validate")
    y = valid["target"].to_numpy()
    sizes = group_sizes(valid)
    metric = NDCG10(y, sizes)
    v3, base = [scores[k].to_numpy() for k in ("v3", "v4")]
    final = rerank(valid, base)
    starts = metric.starts[metric.active]
    rows = pl.DataFrame({
        "search_id": valid["search_id"].gather(starts),
        "query": valid["query"].gather(starts).fill_null("").str.to_lowercase(),
        "contact": (np.maximum.reduceat(y, metric.starts) == 3)[metric.active],
        "V3": metric.per_search(v3), "V4": metric.per_search(base),
        "V5": metric.per_search(final),
    })
    for version, final in refinements(valid, final, refine):
        rows = rows.with_columns(pl.Series(f"V{version}", metric.per_search(final)))
    if "user_item_views_7d" in valid:
        views = valid["user_item_views_7d"].fill_null(0).to_numpy()
        seen = np.maximum.reduceat(views, metric.starts) > 0
        rows = rows.with_columns(pl.Series("seen", seen[metric.active]))
    if "category" in valid and "history_hours" in valid:
        rows = rows.hstack(valid.select("category", "history_hours")[starts])
    return rows


def robustness(rows, current, reference="V3"):
    for version in (reference, current):
        hits = (rows[version] > 0).mean()
        print(f"{version}, доля выдач с действием в первой десятке {hits:.2%}")
    if "category" in rows:
        delta = rows[current] - rows[reference]
        totals = rows.group_by("category").agg(
            pl.len().alias("count"), (C(current) - C(reference)).sum().alias("gain")
        )
        if len(totals) > 1:
            omit = (delta.sum() - totals["gain"]) / (len(rows) - totals["count"])
            print(f"Изменение к {reference} при исключении одной категории "
                  f"от {omit.min():+.6f} до {omit.max():+.6f}")
    if "history_hours" in rows:
        hours = C("history_hours")
        for condition, label in [
            (hours.is_null(), "Нет данных о последнем просмотре в категории"),
            (hours < 48, "Последний просмотр менее 48 часов назад"),
            (hours >= 48, "Последний просмотр не менее 48 часов назад"),
        ]:
            subset = rows.filter(condition)
            if len(subset):
                gain = (subset[current] - subset[reference]).mean()
                print(f"{label}, выдач {len(subset)}, изменение к {reference} {gain:+.6f}")


def report(name, rows, details=False):
    versions = [k for k in rows.columns if k.startswith("V")]
    current, previous = versions[-1], versions[-2]
    means = rows.select(C(versions).mean()).to_dicts()[0]
    scores = ", ".join(f"{k} {means[k]:.6f}" for k in versions)
    print(
        f"{name}, выдач {len(rows)}, {scores}, "
        f"изменение к V3 {means[current] - means['V3']:+.6f}, "
        f"к {previous} {means[current] - means[previous]:+.6f}", flush=True,
    )
    if details:
        for version in ("V3", previous):
            delta = rows[current] - rows[version]
            by_query = rows.select("query").with_columns(
                (delta - delta.mean()).alias("centered")
            ).group_by("query").agg(C("centered").sum())
            se = np.linalg.norm(by_query["centered"].to_numpy()) / len(delta)
            print(f"Стандартная ошибка изменения к {version} с группировкой по запросу {se:.6f}")
        robustness(rows, current, previous if len(versions) >= 5 else "V3")
        if "seen" in rows:
            for flag, text in [(True, "Есть просмотренный товар"), (False, "Нет просмотренных товаров")]:
                subset = rows.filter(C("seen") == flag)
                if len(subset):
                    report(text, subset)
        for flag, text in [(True, "С контактом"), (False, "Только открытия")]:
            subset = rows.filter(C("contact") == flag)
            if len(subset):
                report(text, subset)


def check(days, gap, details, make_frame=prepare, refine=None, fold_features=None):
    paths = [v4.fold_file(d, gap) for d in days]
    for day, path in zip(days, paths):
        if not path.exists():
            raise FileNotFoundError(f"Нет {path}. Запустите validate --day {day} --gap {gap}")
    frame = make_frame("train")
    results = []
    for day, path in zip(days, paths):
        valid = frame.filter(C("day") == day)
        scores = pl.read_parquet(path)
        if fold_features is not None:
            if not valid.select(KEYS).equals(scores.select(KEYS)):
                raise ValueError("Пары прогноза не совпадают с проверочной выборкой")
            valid = fold_features(valid, scores["v4"].to_numpy(), day - gap)
        rows = compare(valid, scores, refine)
        report(f"День {day}, пропуск {gap}", rows, details and len(days) == 1)
        results.append(rows)
    combined = pl.concat(results)
    if len(days) > 1:
        report("Все дни", combined, details)
    return combined


def submit(base_csv, make_frame=prepare, refine=None, fold_features=None):
    test = make_frame("test")
    base = read_base(base_csv, test)
    if fold_features is not None:
        test = fold_features(test, base, test["day"].min())
    scores = rerank(test, base)
    steps = stages(refine)
    for _, result in refinements(test, scores, steps):
        scores = result
    write_submission(test, scores, prefix=f"submission-v{5 + len(steps)}")
