#!/usr/bin/env python3
"""Download the UCI Adult / Census Income dataset into a gitignored data/ directory.

The dataset is fetched, never committed (see .gitignore). It is a public benchmark
with no real private data; the privacy machinery is demonstrated *as if* the records
were sensitive. Re-running is safe: existing, non-empty files are skipped.
"""

from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

# Canonical UCI mirror. The dataset ships as three files: the training rows,
# the held-out test rows, and the column/value documentation.
BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/"
FILES = ("adult.data", "adult.test", "adult.names")

# Repo root is the parent of scripts/; data/ lives directly under it.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# The 15 columns of adult.data, in order, per adult.names. Recorded here so the
# engine/compiler can rely on a stable, documented schema without re-parsing
# adult.names. The target label "income" (<=50K / >50K) is the 15th column.
COLUMNS = (
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income",
)


def _download(name: str, dest: Path) -> None:
    """Fetch a single file, writing only on a successful, non-empty response."""
    url = BASE_URL + name
    print(f"  fetching {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as resp:
            payload = resp.read()
    except (urllib.error.URLError, TimeoutError) as exc:
        raise SystemExit(f"ERROR: failed to download {url}: {exc}") from exc

    if not payload:
        raise SystemExit(f"ERROR: {url} returned an empty body")

    dest.write_bytes(payload)
    print(f"  wrote {dest} ({len(payload):,} bytes)")


def main() -> int:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Dataset directory: {DATA_DIR}")

    for name in FILES:
        dest = DATA_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  skip: {dest} already present")
            continue
        _download(name, dest)

    print("Done. Columns (adult.data order):")
    print("  " + ", ".join(COLUMNS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
