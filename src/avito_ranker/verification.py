import base64
import hashlib
from pathlib import Path
import zlib

import numpy as np
import polars as pl

from avito_ranker.paths import RAW
from avito_ranker.metrics import KEYS, group_sizes


def fingerprint(keys):
    digest = hashlib.sha256()
    for search, item in keys.iter_rows():
        digest.update(f"{len(search)}:{search}{len(item)}:{item}".encode("utf-8"))
    return digest.hexdigest()


def top_indices(scores, sizes):
    sizes = np.asarray(sizes, dtype=np.int64)
    group = np.repeat(np.arange(len(sizes)), sizes)
    position = np.arange(len(scores)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    order = np.lexsort((position, -scores, group))
    largest = sizes.max()
    dtype = "u1" if largest <= 256 else "<u2" if largest <= 65536 else "<u4"
    return position[order][position < 10].astype(dtype)


def verify(test, sample, csv, packed):
    if csv.columns != KEYS + ["score"]:
        raise ValueError("Нужны столбцы search_id, item_id, score именно в таком порядке")
    if not csv.select(KEYS).equals(sample.select(KEYS)):
        raise ValueError("Пары или порядок строк отличаются от шаблона")
    keys = test.select(KEYS).sort(KEYS)
    if keys.is_empty() or keys.n_unique() != len(keys):
        raise ValueError("В тесте нет строк или есть повторяющиеся пары")
    if any(keys[k].null_count() or (keys[k] == "").any() for k in KEYS):
        raise ValueError("В тесте есть пустые идентификаторы")
    ordered = csv.sort(KEYS)
    if not ordered.select(KEYS).equals(keys):
        raise ValueError("Пары в CSV отличаются от пар в тесте")
    scores = ordered["score"].cast(pl.Float64, strict=False).to_numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Все скоры должны быть конечными числами")
    lines = packed.splitlines()
    if len(lines) != 3 or lines[0] != "BOOTCAMP-TOP10-1":
        raise ValueError("Ожидаются три строки с заголовком BOOTCAMP-TOP10-1")
    if lines[1] != fingerprint(keys):
        raise ValueError("Хеш набора пар в тексте отличается от теста")
    sizes = group_sizes(keys)
    expected = top_indices(scores, sizes)
    try:
        payload = base64.b64decode(lines[2], validate=True)
        decoder = zlib.decompressobj()
        actual = decoder.decompress(payload, expected.nbytes + 1)
    except (ValueError, zlib.error) as error:
        raise ValueError("Повреждены данные в третьей строке") from error
    if not decoder.eof or decoder.unused_data or actual != expected.tobytes():
        raise ValueError("Позиции в упакованном тексте не совпадают с сортировкой CSV")
    return len(keys), len(sizes), len(expected)


def verify_files(csv_path: Path, packed_path: Path):
    types = dict.fromkeys(KEYS, pl.String)
    test = pl.read_csv(RAW / "test.csv.gz", columns=KEYS, schema_overrides=types)
    sample = pl.read_csv(RAW / "sample_submission.csv", columns=KEYS, schema_overrides=types)
    csv = pl.read_csv(csv_path, schema_overrides=types)
    return verify(test, sample, csv, packed_path.read_text(encoding="ascii"))
