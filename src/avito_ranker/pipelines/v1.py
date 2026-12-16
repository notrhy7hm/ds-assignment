import numpy as np
import polars as pl

from avito_ranker.features.base import prepare
from avito_ranker.submission import write_submission
from avito_ranker.metrics import NDCG10, group_sizes


def validate(frame, day, gap, threads):
    from avito_ranker.models.boosting import predict

    train = frame.filter(pl.col("day") < day - gap)
    valid = frame.filter(pl.col("day") == day)
    if train.is_empty() or valid.is_empty():
        raise ValueError("Для выбранных дня и пропуска недостаточно обучающих данных")
    if not train.select("search_id").join(valid.select("search_id"), on="search_id", how="semi").is_empty():
        raise ValueError("Одна выдача попала и в обучение, и в валидацию")
    sizes = group_sizes(valid)
    metric = NDCG10(valid["target"].to_numpy(), sizes)
    baseline = metric.per_search(valid["pctr"].to_numpy())
    print(f"Дни обучения {sorted(train['day'].unique().to_list())}, проверка на дне {day}")
    print(f"Выдач с действиями на проверке {len(sizes)}, NDCG@10 по pctr = {baseline.mean():.6f}")
    scores = predict(train, valid, threads)
    result = metric.per_search(scores)
    delta = result - baseline
    print(f"NDCG@10 модели = {result.mean():.6f}, разница = {delta.mean():+.6f}", flush=True)
    return np.column_stack([baseline, result])


def submit(train, workers, threads):
    from avito_ranker.models.boosting import predict

    test = prepare("test", workers)
    scores = predict(train, test, threads)
    write_submission(test, scores)


def run(args):
    train = prepare("train", args.workers)
    if args.command == "submit":
        submit(train, args.workers, args.threads)
        return
    results = np.vstack([validate(train, day, args.gap, args.threads) for day in args.day])
    if len(args.day) > 1:
        before, after = results.mean(axis=0)
        print(f"Всего {len(results)} выдач, pctr {before:.6f}, V1 {after:.6f}")
