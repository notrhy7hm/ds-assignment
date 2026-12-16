import os
from pathlib import Path

ROOT = Path(os.environ.get("AVITO_ROOT", Path.cwd())).resolve()
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "cache"
SUBMISSIONS = ROOT / "artifacts" / "submissions"
