"""Вклад компонентов V9 при фиксированных прогнозах и составе десятки V8."""

import argparse
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import polars as pl

from avito_ranker.metrics import KEYS, NDCG10, group_sizes
from avito_ranker.models.rerank import rerank
from avito_ranker.pipelines import v4, v6, v7, v8, v9


def variants(frame, ranks):
    yield "v8", ranks
    yield "v9", v9.rerank(frame, ranks)
    for name, changes in [
        ("no_phrase", [pl.lit(False).alias("previous_phrase")]),
        ("no_expected_ctr", [pl.lit(0.0).alias("exp_p_diff")]),
        ("no_blend", [pl.col("v7").alias(k) for k in ("v4", "v6")]),
    ]:
        yield name, v9.rerank(frame.with_columns(changes), ranks)


def evaluate(frame, day, gap):
    valid = frame.filter(pl.col("day") == day)
    base = pl.read_parquet(v4.fold_file(day, gap))
    if not valid.select(KEYS).equals(base.select(KEYS)):
        raise ValueError(f"День {day}. Ключи не совпадают с прогнозом V4")
    metric = NDCG10(valid["target"].to_numpy(), group_sizes(valid))
    initial = base["v4"].to_numpy()
    valid = v8.fold_features(valid, initial, day - gap)
    six = v6.personalize(valid, rerank(valid, initial))
    seven = v7.revisit(valid, six)
    eight = v8.rerank(valid, seven)
    valid = valid.with_columns(pl.Series("v6", six), pl.Series("v7", seven))
    return {key: metric.per_search(scores) for key, scores in variants(valid, eight)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--gap", type=int, default=0)
    args = parser.parse_args()
    if args.gap < 0 or min(args.day) <= args.gap or len(set(args.day)) != len(args.day):
        parser.error("Нужны уникальные дни и неотрицательный gap меньше каждого дня")
    if any(not v4.fold_file(d, args.gap).exists() for d in args.day):
        parser.error("Сначала запустите validate для тех же дней и пропуска")
    frame = v9.prepare("train")
    results = [evaluate(frame, day, args.gap) for day in args.day]
    full = np.concatenate([r["v9"] for r in results])
    print(f"Выдач с действиями {len(full)}")
    print(f"{'Вариант':<22} {'NDCG@10':>11} {'К полной V9':>14}")
    for name in results[0]:
        x = np.concatenate([r[name] for r in results])
        print(f"{name:<22} {x.mean():>11.7f} {(x - full).mean():>+14.7f}")


if __name__ == "__main__":
    main()
