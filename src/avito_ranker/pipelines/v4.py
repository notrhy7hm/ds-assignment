import lightgbm as lgb
import numpy as np
import polars as pl

from avito_ranker.models import neural
from avito_ranker.pipelines import v2
from avito_ranker.pipelines import v3
from avito_ranker.features.context import PAST, NEIGHBORS, add_context, enrich
from avito_ranker.paths import CACHE, RAW
from avito_ranker.metrics import KEYS, NDCG10, group_sizes
from avito_ranker.features.price import add_price_context
from avito_ranker.submission import write_submission
from avito_ranker.features.titles import add_titles

C = pl.col
COMPACT = """
p_z pctr pctr_rank p_diff p_relative p_std p_mean pctr_mad price item_age_days price_rank
item_age_days_rank price_std median_price age_diff price_diff abs_price_diff price_signed_log
price_z_clipped nearest_age nearest_price same_price same_title round_tens round_hundreds
round_thousands user_views_7d user_item_views_7d user_item_hours_since_view
user_logcat_hours_since_view user_logcat_views_7d user_logcat_view_share_7d
price_vs_user_logcat_median_7d budget_log budget_close budget_diff_rank budget_tanh
same_history views_diff query_words title_len title_words title_digits upper_share punctuation
title_len_rank word_precision word_recall_rank soft_recall number_recall number_extra
soft_recall_rank token_sort_rank tri_cosine_diff tri_recall_diff tri_precision_rank
tri_idf_rank transidf transmean_diff transpartial_rank transmin transprec_rank prenorm_diff
exactidf_diff centralw_diff extraw rarew extra_count word_alpha word_preprec start_match
first_match unique_word sim_mean sim_top sim_max sim_dp sim_cheaper sim_younger price_density
price_relev price_dists_delta price_close text_affinity ctr_dist_change ctr_density_change
lexical_dist_change personal_dist_change personal_density_change vec_sim vec_idf_diff vec_rest
vec_miss vec_extra idf_pre idf_rec idf_avg exp_price price_resid exp_age age_resid exp_p
exp_p_diff price_resid_rank exp_age_rank exp_price_rank prev_count prev_pctr same_query
same_views dp dpd repeat_share seconds_since dp_vs_other dp_rank
""".split() + PAST + NEIGHBORS


def compact(frame):
    common = KEYS + ["day", "category", "location_id", "size"]
    return frame.select(*common, *(["target"] if "target" in frame else []), *COMPACT)


def proxy_features(frame):
    exclude = KEYS + [
        "day", "target", "location_id", "p_mean", "pctr", "pctr_rank", "p_std", "dp", "dpd",
        "repeat_time", "price_dists_delta", "diff_top", "abs_diff_top", "price_diff_w",
        "price_dists_w", "price_relev", "price_top", "price_norm", "budget_top", "sim_norm",
        "search_affinity", "buyer_affinity",
    ]
    prefixes = (
        "prev_", "p_", "dp_", "price_top", "price_relev", "price_dists_w", "sim_top",
        "pctr_", "ctr_", "combined_", "personal_", "by_",
    )
    return [k for k in frame.columns if k not in exclude and not k.startswith(prefixes)]


def predict_proxy(train, valid, threads):
    early = train.filter(C("day") < 3)
    cols = proxy_features(early)
    data = lgb.Dataset(
        early.select(cols).to_numpy(), label=early["p_z"].to_numpy(), feature_name=cols
    )
    params = dict(
        objective="regression", num_leaves=24, num_threads=threads, max_bin=80,
        min_data_in_leaf=300, learning_rate=0.1, force_col_wise=True, verbosity=-1,
    )
    regressor = lgb.train(params, data, num_boost_round=110)
    return regressor.predict(valid.select(cols).to_numpy(), num_threads=threads)


def blend(valid, v3, small, full, proxy):
    price_rank = valid["price_rank"].to_numpy()
    p_z = valid["p_z"].to_numpy()
    ensemble = 0.5 * v3 + full / 3 + small / 6
    return ensemble + 0.15 * (proxy + 0.3 * p_z) - 0.08 * price_rank


def predict(train, valid, original, threads, base_csv=None):
    tr, va = train.select(original), valid.select([k for k in original if k in valid])
    if base_csv is None:
        _, base_scores = v3.predict(tr, va, threads)
    else:
        base_scores = v3.read_base(base_csv, va)
    print("Восстанавливаю относительный pctr ранних дней", flush=True)
    proxy = predict_proxy(tr, va, threads)
    small = neural.predict(compact(train), compact(valid), seeds=(16, 18))
    full = neural.predict(train, valid, seeds=(25, 32, 89))
    return base_scores, blend(valid, base_scores, small, full, proxy)


def report(label, rows):
    before, after = rows.mean(axis=0)
    delta = rows[:, 1] - rows[:, 0]
    se = delta.std(ddof=1) / np.sqrt(len(delta)) if len(delta) > 1 else 0
    print(
        f"{label}, выдач {len(rows)}, V3 {before:.6f}, V4 {after:.6f}, "
        f"изменение {after - before:+.6f}, стандартная ошибка {se:.6f}", flush=True,
    )


def fold_file(day, gap):
    return CACHE / f"v4_day{day}_gap{gap}.parquet"


def save_fold(valid, day, gap, v3, v4):
    CACHE.mkdir(parents=True, exist_ok=True)
    valid.select(KEYS).with_columns(
        pl.Series("v3", v3), pl.Series("v4", v4)
    ).write_parquet(fold_file(day, gap))


def check_fold(valid, predictions):
    if not valid.select(KEYS).equals(predictions.select(KEYS)):
        raise ValueError("Сохранённые прогнозы не соответствуют парам проверки")
    metric = NDCG10(valid["target"].to_numpy(), group_sizes(valid))
    return np.column_stack([metric.per_search(predictions[k].to_numpy()) for k in ("v3", "v4")])


def check(days, gap):
    data = pl.read_csv(RAW / "train.csv.gz", columns=KEYS + ["day", "target"])
    data = data.filter(C("day").is_in(days)).filter(C("target").max().over("search_id") > 0)
    results = []
    for day in days:
        path = fold_file(day, gap)
        if not path.exists():
            raise FileNotFoundError(f"Нет {path}. Запустите validate --day {day} --gap {gap}")
        rows = check_fold(data.filter(C("day") == day).sort(KEYS), pl.read_parquet(path))
        report(f"День {day}, пропуск {gap}", rows)
        results.append(rows)
    if len(results) > 1:
        report("Все дни", np.vstack(results))


def validate(frame, original, day, gap, threads):
    train = frame.filter(C("day") < day - gap)
    valid = frame.filter(C("day") == day)
    if train.is_empty() or valid.is_empty():
        raise ValueError("Недостаточно данных. Проверьте --day и --gap")
    if not train.select("search_id").join(valid, on="search_id", how="semi").is_empty():
        raise ValueError("Общая выдача в обучении и проверке")
    save_fold(valid, day, gap, *predict(train, valid, original, threads))
    rows = check_fold(valid, pl.read_parquet(fold_file(day, gap)))
    report(f"День {day}, пропуск {gap}", rows)
    return rows


def run(args):
    if args.command == "check":
        check(args.day, args.gap)
        return
    parts = ["train", "test"] if args.command == "submit" else ["train"]
    frames = add_titles({
        k: add_price_context(v2.load(k, args.workers), args.workers) for k in parts
    })
    original = frames["train"].columns
    for part in parts:
        frames[part] = enrich(add_context(frames[part], part, args.workers))
    if args.command == "submit":
        _, scores = predict(frames["train"], frames["test"], original, args.threads, args.base_csv)
        write_submission(frames["test"], scores, prefix="submission-v4")
    else:
        folds = [validate(frames["train"], original, d, args.gap, args.threads) for d in args.day]
        if len(folds) > 1:
            report("Все дни", np.vstack(folds))
