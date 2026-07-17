"""A small, self-contained synthetic dataset materialized into every native ingestion
format, for reuse across test sessions and future PRs.

Why generate instead of commit: a DuckDB database file is tied to the engine's storage
version and would rot across upgrades, and any committed binary is opaque in review. One
canonical table defined here (`SAMPLE_ROWS`) is written out on demand as CSV, Parquet,
DuckDB, and SQLite with the *same* running DuckDB, so the fixtures are always version-
compatible and always available (no dependence on the fetched census data). Any test can
import `write_sample`/`sample_policy` or use the `sample_dataset_files` fixture in conftest.

The dataset is row-per-person (privacy unit `row`): `person_id` is unique and left
unpublished, so it also exercises allowlist-by-default. `age`/`salary` are numeric with
declared ranges; `salary` is summable; `department` is a low-cardinality categorical.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import duckdb

from datasets.dataset_policy import DatasetPolicy
from datasets.loader import load_policy

# Destination table name (also the table read from a DuckDB/SQLite source), kept as the
# canonical "data" so every format loads into the same table the service expects.
SAMPLE_TABLE = "data"

SAMPLE_COLUMNS = ("person_id", "age", "department", "salary")

# 10 rows, deterministic. Integer numerics keep dtypes unambiguous across formats.
SAMPLE_ROWS: tuple[tuple[int, int, str, int], ...] = (
    (1, 23, "eng", 95000),
    (2, 34, "eng", 120000),
    (3, 45, "sales", 80000),
    (4, 52, "sales", 90000),
    (5, 29, "hr", 65000),
    (6, 41, "ops", 72000),
    (7, 38, "eng", 110000),
    (8, 27, "sales", 70000),
    (9, 60, "ops", 88000),
    (10, 33, "hr", 68000),
)

# The native formats the ingestion allowlist accepts, and the file extension used for each.
SAMPLE_FORMATS: tuple[str, ...] = ("csv", "parquet", "duckdb", "sqlite")
_EXTENSIONS = {"csv": "csv", "parquet": "parquet", "duckdb": "duckdb", "sqlite": "sqlite"}


def _fill(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        f"CREATE TABLE {SAMPLE_TABLE} "
        "(person_id INTEGER, age INTEGER, department VARCHAR, salary INTEGER)"
    )
    con.executemany(f"INSERT INTO {SAMPLE_TABLE} VALUES (?, ?, ?, ?)", list(SAMPLE_ROWS))


def _write_csv(path: Path) -> None:
    con = duckdb.connect()
    _fill(con)
    con.execute(f"COPY {SAMPLE_TABLE} TO '{path}' (FORMAT csv, HEADER true)")
    con.close()


def _write_parquet(path: Path) -> None:
    con = duckdb.connect()
    _fill(con)
    con.execute(f"COPY {SAMPLE_TABLE} TO '{path}' (FORMAT parquet)")
    con.close()


def _write_duckdb(path: Path) -> None:
    con = duckdb.connect(str(path))
    _fill(con)
    con.close()


def _write_sqlite(path: Path) -> None:
    con = sqlite3.connect(str(path))
    con.execute(
        f"CREATE TABLE {SAMPLE_TABLE} "
        "(person_id INTEGER, age INTEGER, department TEXT, salary INTEGER)"
    )
    con.executemany(f"INSERT INTO {SAMPLE_TABLE} VALUES (?, ?, ?, ?)", list(SAMPLE_ROWS))
    con.commit()
    con.close()


_WRITERS = {
    "csv": _write_csv,
    "parquet": _write_parquet,
    "duckdb": _write_duckdb,
    "sqlite": _write_sqlite,
}


def write_sample(directory: Path, fmt: str) -> Path:
    """Write the canonical dataset in `fmt` into `directory`; return the file path."""
    if fmt not in _WRITERS:
        raise ValueError(f"unknown sample format {fmt!r}; expected one of {SAMPLE_FORMATS}")
    path = Path(directory) / f"sample.{_EXTENSIONS[fmt]}"
    _WRITERS[fmt](path)
    return path


def write_all(directory: Path) -> dict[str, Path]:
    """Write the canonical dataset in every native format; return {format: path}."""
    return {fmt: write_sample(directory, fmt) for fmt in SAMPLE_FORMATS}


def sample_policy(path: Path, fmt: str) -> DatasetPolicy:
    """A lint-clean row-unit policy over the sample dataset at `path` in format `fmt`.
    `person_id` is unpublished; `age`/`department`/`salary` are published."""
    source: dict = {"path": str(path), "format": fmt, "table": SAMPLE_TABLE}
    return load_policy(
        {
            "dataset_id": f"sample-{fmt}",
            "source": source,
            "privacy_unit": {"kind": "row"},
            "columns": {
                "person_id": {"publish": False},
                "age": {"publish": True, "kind": "numeric", "range": [0, 120]},
                "department": {
                    "publish": True,
                    "kind": "categorical",
                    "categories": ["eng", "sales", "hr", "ops"],
                },
                "salary": {
                    "publish": True,
                    "kind": "numeric",
                    "range": [0, 500000],
                    "ops": ["count", "sum", "avg", "filter"],
                },
            },
            "budget": {"total_epsilon": 3.0, "per_query_epsilon": 0.05},
        }
    )
