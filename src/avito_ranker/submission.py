import subprocess
import sys
import tempfile
from pathlib import Path

import polars as pl

from avito_ranker.metrics import KEYS
from avito_ranker.paths import RAW, SUBMISSIONS


def submission_frame(sample, test, scores):
    predictions = test.select(KEYS).with_columns(pl.Series("score", scores))
    output = sample.select(KEYS).join(
        predictions, on=KEYS, how="left", validate="1:1", maintain_order="left",
    )
    if len(output) != len(test) or output["score"].null_count() or not output["score"].is_finite().all():
        raise ValueError("Проверьте соответствие пар в test и шаблоне и конечность score")
    return output


def write_submission(test, scores, prefix="submission-v1"):
    sample = pl.read_csv(RAW / "sample_submission.csv")
    output = submission_frame(sample, test, scores)
    SUBMISSIONS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=SUBMISSIONS) as tmp:
        csv = Path(tmp) / f"{prefix}.csv"
        packed = Path(tmp) / f"{prefix}-top10.txt"
        output.write_csv(csv)
        subprocess.run([
            sys.executable, str(RAW / "pack_submission.py"), str(csv),
            "--candidates", str(RAW / "test.csv.gz"), "--output", str(packed),
        ], check=True)
        csv.replace(SUBMISSIONS / csv.name)
        packed.replace(SUBMISSIONS / packed.name)
    print(f"В {SUBMISSIONS} записаны {prefix}.csv и {prefix}-top10.txt. Строк {len(output):,}, "
          f"выдач {output['search_id'].n_unique():,}")
