import numpy as np
import polars as pl

from avito_ranker.metrics import KEYS, NDCG10, group_sizes
from avito_ranker.paths import RAW

C = pl.col
HOURS = "user_logcat_hours_since_view"


def by_day(frame: pl.DataFrame, part: str) -> pl.DataFrame:
    train = part == "train"
    searches = frame.group_by("search_id").agg(
        C("day").first(),
        pl.len().alias("impressions"),
        C("pctr").std(ddof=0).alias("pctr_std"),
        C(HOURS).min().alias("hours"),
        C("target").max().alias("best") if train else pl.lit(None).alias("best"),
    )
    return searches.group_by("day").agg(
        pl.lit(part).alias("split"),
        C("impressions").sum(),
        pl.len().alias("searches"),
        (C("best") > 0).sum().alias("active") if train else pl.lit(None).alias("active"),
        (C("best") == 3).sum().alias("contacts") if train else pl.lit(None).alias("contacts"),
        C("pctr_std").mean().round(6),
        C("hours").is_null().mean().round(6).alias("missing_history_share"),
        (C("hours") >= 48).fill_null(False).mean().round(6).alias("stale_history_share"),
    ).sort("day")


def read_split(part, extra=()):
    columns = ["search_id", "day", "pctr", HOURS, *extra]
    if part == "train":
        columns.append("target")
    return pl.read_csv(RAW / f"{part}.csv.gz", columns=columns, infer_schema_length=20000)


def profile():
    return pl.concat(
        [by_day(read_split(part), part) for part in ("train", "test")],
        how="vertical_relaxed",
    )


def baselines(train: pl.DataFrame) -> pl.DataFrame:
    data = train.filter(C("day") > 0).select(*KEYS, "target", "pctr", "day").sort(KEYS)
    metric = NDCG10(data["target"].to_numpy(), group_sizes(data))
    starts = metric.starts[metric.active]
    return pl.DataFrame({
        "day": data["day"].gather(starts),
        "contact": (np.maximum.reduceat(metric.target, metric.starts) == 3)[metric.active],
        "item_id": metric.per_search(np.zeros(len(data))),
        "pctr": metric.per_search(data["pctr"].to_numpy()),
    })


def explore():
    for part in ("train", "test"):
        raw = read_split(part, ("item_id", "query", "title"))
        groups = raw.group_by("search_id").agg(
            pl.len().alias("size"), C("day").n_unique().alias("days"),
            C("item_id").n_unique().alias("items"),
        )
        duplicates = (groups["size"] - groups["items"]).sum()
        if duplicates or groups["days"].max() != 1:
            raise ValueError(f"{part}: повтор пары или выдача, попавшая в несколько дней")
        sizes = groups["size"]
        print(f"\n{part}: {len(raw)} показов, {len(groups)} выдач, повторов пар {duplicates}")
        print(f"Размер выдачи: медиана {sizes.median():g}, максимум {sizes.max()}, "
              f"короче 10 позиций {(sizes < 10).sum()}")
        for field in ("query", "title"):
            missing = (raw[field].fill_null("").str.strip_chars() == "").sum()
            print(f"Показов без {field}: {missing}")
        print("День   Выдач   Разброс pctr   Нет просмотра за 48 ч")
        for day in by_day(raw, part).iter_rows(named=True):
            stale = day["missing_history_share"] + day["stale_history_share"]
            print(f"{day['day']:>4} {day['searches']:>7} {day['pctr_std']:>14.6f} {stale:>22.2%}")
        if part == "train":
            train_items = raw["item_id"].unique()
            for label, count in raw.group_by("target").len().sort("target").iter_rows():
                print(f"Показов с target = {label}: {count} ({count / len(raw):.3%})")
            active = raw.group_by("search_id").agg(pl.len(), C("target").max()).filter(C("target") > 0)
            print(f"В выдачах с действиями {active['len'].sum()} показов, выдач {len(active)}")
            scores = baselines(raw)
        else:
            seen = raw["item_id"].is_in(train_items.implode())
            print(f"Доля тестовых показов с известным из train товаром: {seen.mean():.2%}")
        del raw

    show_baselines(scores)


def show_baselines(scores):
    print("\nNDCG@10 по выдачам с действиями. При одинаковых скорах сортируем по item_id.")
    print("Срез                Выдач    item_id       pctr    Действие в топ-10 по pctr")

    def report(label, rows):
        hits = (rows["pctr"] > 0).mean()
        print(f"{label:<19}{len(rows):>6} {rows['item_id'].mean():>10.6f} "
              f"{rows['pctr'].mean():>10.6f} {hits:>12.2%}")

    for day in sorted(scores["day"].unique()):
        report(f"День {day}", scores.filter(C("day") == day))
    report("Все дни проверки", scores)
    for flag, label in [(True, "С контактом"), (False, "Только открытия")]:
        rows = scores.filter(C("contact") == flag)
        if len(rows):
            report(label, rows)
