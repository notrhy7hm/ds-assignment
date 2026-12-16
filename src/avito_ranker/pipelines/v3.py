import numpy as np
import polars as pl

from avito_ranker.pipelines import v2
from avito_ranker.metrics import KEYS, NDCG10, group_sizes
from avito_ranker.features.price import FEATURES as PRICE, add_price_context
from avito_ranker.submission import write_submission
from avito_ranker.features.titles import FEATURES as TITLE, add_titles


def read_base(path, candidates):
    scores = pl.read_csv(path)
    aligned = candidates.select(KEYS).join(
        scores.select(*KEYS, "score"), on=KEYS, how="left", validate="1:1", maintain_order="left"
    )
    values = aligned["score"].to_numpy().astype(np.float64)
    if len(scores) != len(candidates) or not np.isfinite(values).all():
        raise ValueError("В базовом CSV пропущены пары или некорректны скоры")
    return values


def blend(v2, price_net, title_net, tree):
    return 0.5 * v2 + (price_net + title_net + tree) / 6


def predict(train, candidates, threads, base_csv=None):
    from avito_ranker.models import boosting
    from avito_ranker.models import neural

    if base_csv is None:
        _, base_scores = v2.predict(train.drop(PRICE + TITLE), candidates.drop(PRICE + TITLE), threads)
    else:
        base_scores = read_base(base_csv, candidates)
    price_net = neural.predict(train.drop(TITLE), candidates.drop(TITLE), seeds=(4, 9))
    title_net = neural.predict(train, candidates, seeds=(17, 27))
    tree = boosting.predict(train, candidates, threads, seeds=(154,), rounds=115, feature_fraction=0.65)
    return base_scores, blend(base_scores, price_net, title_net, tree)


def compare(valid, v2, v3):
    metric = NDCG10(valid["target"].to_numpy(), group_sizes(valid))
    return np.column_stack([metric.per_search(v2), metric.per_search(v3)])


def report(label, results):
    v2, v3 = results.mean(axis=0)
    print(f"{label}, выдач {len(results)}, V2 {v2:.6f}, V3 {v3:.6f}, "
          f"изменение {v3 - v2:+.6f}", flush=True)


def validate(frame, day, gap, threads):
    train = frame.filter(pl.col("day") < day - gap)
    valid = frame.filter(pl.col("day") == day)
    if train.is_empty() or valid.is_empty():
        raise ValueError("Недостаточно данных. Проверьте --day и --gap")
    overlap = train.select("search_id").join(valid.select("search_id"), on="search_id", how="semi")
    if not overlap.is_empty():
        raise ValueError("Одна выдача попала и в обучение, и в валидацию")
    results = compare(valid, *predict(train, valid, threads))
    report(f"День {day}, пропуск {gap}", results)
    return results


def run(args):
    parts = ["train", "test"] if args.command == "submit" else ["train"]
    frames = add_titles({
        part: add_price_context(v2.load(part, args.workers), args.workers) for part in parts
    })
    if args.command == "submit":
        _, scores = predict(frames["train"], frames["test"], args.threads, args.base_csv)
        write_submission(frames["test"], scores, prefix="submission-v3")
    else:
        folds = [validate(frames["train"], day, args.gap, args.threads) for day in args.day]
        if len(folds) > 1:
            report("Все дни", np.vstack(folds))
