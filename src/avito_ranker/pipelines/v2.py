import numpy as np
import polars as pl

from avito_ranker.features.expanded import HISTORY, TEXT, SIMILARITY, expand
from avito_ranker.features.base import prepare
from avito_ranker.metrics import NDCG10, group_sizes
from avito_ranker.features.neighbors import PAIR_FEATURES, RELATIVE, add_neighbors
from avito_ranker.submission import write_submission

PAIRS = PAIR_FEATURES + [k + "_diff" for k in RELATIVE]
EXTRA = HISTORY + TEXT + [k + suffix for suffix in ["_diff", "_rank"] for k in SIMILARITY]


def load(part, workers):
    data = prepare(part, workers)
    return add_neighbors(expand(data, part, workers), part, workers)


def blend(original, expanded, neighbors, network):
    return (original + expanded + neighbors) / 6 + network / 2


def predict(train, candidates, threads):
    from avito_ranker.models import boosting
    from avito_ranker.models import neural

    small = train.drop(PAIRS)
    valid = candidates.drop(PAIRS)
    original = boosting.predict(small.drop(EXTRA), valid.drop(EXTRA), threads)
    expanded = boosting.predict(small, valid, threads, seeds=(42,))
    neighbors = boosting.predict(train, candidates, threads, seeds=(42,))
    network = neural.predict(small, valid)
    return original, blend(original, expanded, neighbors, network)


def validate(frame, day, gap, threads):
    train = frame.filter(pl.col("day") < day - gap)
    valid = frame.filter(pl.col("day") == day)
    if train.is_empty() or valid.is_empty():
        raise ValueError("Недостаточно данных. Проверьте --day и --gap")
    if not train.select("search_id").join(valid.select("search_id"), on="search_id", how="semi").is_empty():
        raise ValueError("Одна выдача попала и в обучение, и в валидацию")
    sizes = group_sizes(valid)
    metric = NDCG10(valid["target"].to_numpy(), sizes)
    original, improved = predict(train, valid, threads)
    before, after = metric.per_search(original), metric.per_search(improved)
    print(f"День {day}, выдач {len(sizes)}, V1 {before.mean():.6f}, V2 {after.mean():.6f}, "
          f"изменение {after.mean() - before.mean():+.6f}", flush=True)
    return np.column_stack([before, after])


def run(args):
    train = load("train", args.workers)
    if args.command == "submit":
        test = load("test", args.workers)
        _, scores = predict(train, test, args.threads)
        write_submission(test, scores, prefix="submission-v2")
    else:
        results = np.vstack([validate(train, day, args.gap, args.threads) for day in args.day])
        if len(args.day) > 1:
            before, after = results.mean(axis=0)
            print(f"Всего {len(results)} выдач, V1 {before:.6f}, V2 {after:.6f}, "
                  f"изменение {after - before:+.6f}")
