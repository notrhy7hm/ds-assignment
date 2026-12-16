import lightgbm as lgb
import numpy as np

from avito_ranker.metrics import KEYS, group_sizes, ideal_dcg


def listwise_loss(target, sizes):
    starts = np.cumsum(sizes) - sizes
    gain = target / np.repeat(ideal_dcg(target, sizes), sizes)
    mass = np.repeat(np.add.reduceat(gain, starts), sizes)

    def objective(predictions, dataset):
        exp = np.exp(predictions - np.repeat(np.maximum.reduceat(predictions, starts), sizes))
        prob = exp / np.repeat(np.add.reduceat(exp, starts), sizes)
        return mass * prob - gain, mass * prob * (1 - prob)

    return objective


def predict(train, candidates, threads=8, seeds=(42, 217), *, rounds=120, feature_fraction=0.8):
    features = [c for c in train.columns if c not in KEYS + ["target", "day"]]
    sizes = group_sizes(train)
    target = train["target"].to_numpy()
    data = lgb.Dataset(
        train.select(features).to_numpy(), label=target, group=sizes,
        feature_name=features, categorical_feature=["category"],
    )
    params = dict(
        objective=listwise_loss(target, sizes), metric="None", learning_rate=0.08,
        num_leaves=15, min_data_in_leaf=600, lambda_l2=8.0, max_bin=127,
        feature_fraction=feature_fraction, data_random_seed=42, deterministic=True, force_col_wise=True,
        num_threads=threads, verbosity=-1,
    )
    scores = []
    x = candidates.select(features).to_numpy()
    for seed in seeds:
        print(f"Обучаю LightGBM, seed={seed}, признаков {len(features)}", flush=True)
        model = lgb.train({**params, "seed": seed}, data, num_boost_round=rounds)
        scores.append(model.predict(x, raw_score=True, num_threads=threads))
    return np.mean(scores, axis=0)
