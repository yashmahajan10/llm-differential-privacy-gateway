"""Load the UCI Adult dataset into an in-memory DuckDB table for the service.

Mirrors the loading in tests/conftest.py: numeric columns parse as integers, and the
raw file's string values carry a leading space, so categorical columns are trimmed on
load. The dataset is fetched by scripts/fetch_data.py and never committed.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = REPO_ROOT / "data" / "adult.data"

_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]

_STRING_COLS = [
    "workclass", "education", "marital_status", "occupation", "relationship",
    "race", "sex", "native_country", "income",
]


def load_census(path: Path = DATA_FILE) -> duckdb.DuckDBPyConnection:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `python scripts/fetch_data.py` first"
        )
    conn = duckdb.connect(":memory:")
    replace = ", ".join(f"TRIM({c}) AS {c}" for c in _STRING_COLS)
    conn.execute(
        f"""
        CREATE TABLE data AS SELECT * REPLACE ({replace}) FROM read_csv(
            '{path}', delim=',', header=false, names={_COLUMNS!r},
            auto_detect=true, ignore_errors=true
        )
        """
    )
    return conn
