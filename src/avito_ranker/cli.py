"""Команды для обучения, временной проверки и формирования прогноза."""

import argparse
import os
from functools import partial
from pathlib import Path

from avito_ranker.paths import RAW, SUBMISSIONS


def parser():
    cli = argparse.ArgumentParser(prog="avito-rank", description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("eda", help="Исследовать данные и оценить сортировку по pctr без обучения")
    commands.add_parser("profile", help="Вывести сводные показатели train и test по дням в CSV")
    for name, description in [
        ("validate", "Обучить модель на прошлом и оценить по дням"),
        ("check", "Пересчитать метрики по сохранённым прогнозам V4"),
        ("submit", "Создать CSV и TXT локально"),
        ("verify", "Сверить TXT с CSV, шаблоном и тестом"),
    ]:
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.add_argument("--version", type=int, default=9, choices=range(4 if name == "check" else 1, 10),
                         help="Версия решения, по умолчанию 9")
        if name in {"validate", "check"}:
            cmd.add_argument("--day", type=int, nargs="+", default=[4], help="Проверочные дни")
            cmd.add_argument("--gap", type=int, default=0, help="Сколько дней пропустить до проверки")
            cmd.add_argument("--details", action="store_true", help="Срезы и стандартная ошибка для V5–V9")
            cmd.add_argument("--shift", action="store_true", help="Анализ сдвига истории для V7–V9")
        if name in {"validate", "check", "submit"}:
            cmd.add_argument("--workers", type=int, default=5, help="Процессы для расчёта признаков")
        if name in {"validate", "submit"}:
            cmd.add_argument("--threads", type=int, default=5, help="Потоки LightGBM")
        if name == "submit":
            cmd.add_argument("--base-csv", type=Path, help="Готовые скоры V2 для V3, V3 для V4 или V4 для V5–V9")
        if name == "verify":
            cmd.add_argument("--csv", type=Path, help="Путь к CSV, если отличается от стандартного")
            cmd.add_argument("--packed", type=Path, help="Путь к TXT, если отличается от стандартного")
    return cli


def check_args(args):
    if args.command in {"validate", "check"}:
        if len(set(args.day)) != len(args.day) or args.gap < 0 or min(args.day) <= args.gap:
            raise ValueError("Укажите уникальные дни и неотрицательный gap меньше каждого дня")
        if args.details and args.version < 5:
            raise ValueError("--details доступен с V5")
        if args.shift and args.version < 7:
            raise ValueError("--shift доступен с V7")
    if min(getattr(args, "workers", 1), getattr(args, "threads", 1)) < 1:
        raise ValueError("--workers и --threads должны быть положительными")
    if args.command == "submit" and args.base_csv is not None:
        if args.version < 3:
            raise ValueError("--base-csv доступен с V3")
        if not args.base_csv.is_file():
            raise FileNotFoundError(f"Файл базового прогноза не найден: {args.base_csv}")


def check_inputs(args):
    files = [] if args.command == "verify" else ["train.csv.gz"]
    if args.command in {"verify", "submit"}:
        files += ["test.csv.gz", "sample_submission.csv"]
    if args.command == "submit":
        files.append("pack_submission.py")
    if args.command in {"profile", "eda"} or getattr(args, "shift", False):
        files.append("test.csv.gz")
    missing = [name for name in files if not (RAW / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Поместите в {RAW} файлы из задания: {', '.join(missing)}")


def run_late_version(args):
    from avito_ranker import evaluation
    from avito_ranker.pipelines import v4, v5, v6, v7, v8, v9

    version = args.version
    pipeline = {5: v5, 6: v6, 7: v7, 8: v8, 9: v9}[version]
    prepare = partial(pipeline.prepare, workers=args.workers) if version >= 8 else pipeline.prepare
    steps = (v6.personalize, v7.revisit, v8.rerank, v9.rerank)[:version - 5]
    extra = v8.fold_features if version >= 8 else None
    if args.command == "submit":
        if args.base_csv is None:
            v4.run(args)
        base = args.base_csv or SUBMISSIONS / "submission-v4.csv"
        evaluation.submit(base, prepare, steps, extra)
        return
    if args.command == "validate":
        v4.run(args)
    rows = evaluation.check(args.day, args.gap, args.details, prepare, steps, extra)
    if args.shift:
        v7.shift_report(rows, args.day)


def run(args):
    if args.command == "eda":
        from avito_ranker.profile import explore

        explore()
    elif args.command == "profile":
        from avito_ranker.profile import profile

        print(profile().write_csv(), end="")
    elif args.command == "verify":
        from avito_ranker.verification import verify_files

        prefix = SUBMISSIONS / f"submission-v{args.version}"
        csv = args.csv or prefix.with_suffix(".csv")
        packed = args.packed or prefix.with_name(prefix.name + "-top10.txt")
        n, groups, top = verify_files(csv, packed)
        print(f"Проверка пройдена. Пар {n}, выдач {groups}, совпавших позиций {top}")
    elif args.version >= 5:
        run_late_version(args)
    else:
        from avito_ranker.pipelines import v1, v2, v3, v4

        {1: v1, 2: v2, 3: v3, 4: v4}[args.version].run(args)


def main(argv=None):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    cli = parser()
    args = cli.parse_args(argv)
    try:
        check_args(args)
        check_inputs(args)
        run(args)
    except (ValueError, FileNotFoundError) as error:
        cli.error(str(error))
