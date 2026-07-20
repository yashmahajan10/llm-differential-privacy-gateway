"""Shared fixtures. The census fixture loads the UCI Adult data into DuckDB so the
end-to-end engine tests run over the real dataset; it skips cleanly if the data has not
been fetched (the file is gitignored).

In CI the skip would be a hole: the privacy-guarantee tests (clamping, refusal,
anti-reset, unseeded running path) silently not running looks identical to them
passing. Setting REQUIRE_CENSUS=1 turns the skip into a hard failure, and the CI
workflow sets it after fetching the dataset."""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import pytest

_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]

_DATA = Path(__file__).resolve().parent.parent / "data" / "adult.data"


@pytest.fixture(scope="session")
def census_conn() -> duckdb.DuckDBPyConnection:
    if not _DATA.exists():
        if os.environ.get("REQUIRE_CENSUS"):
            pytest.fail(
                "REQUIRE_CENSUS is set but data/adult.data is missing — the "
                "census-backed privacy tests must run, not skip"
            )
        pytest.skip("census data not fetched; run scripts/fetch_data.py")
    conn = duckdb.connect(":memory:")
    # Numeric columns parse as integers; string columns carry a leading space in the
    # raw file, so trim them on load to keep categorical filters and histograms clean.
    string_cols = [
        "workclass", "education", "marital_status", "occupation", "relationship",
        "race", "sex", "native_country", "income",
    ]
    replace = ", ".join(f"TRIM({c}) AS {c}" for c in string_cols)
    conn.execute(
        f"""
        CREATE TABLE data AS SELECT * REPLACE ({replace}) FROM read_csv(
            '{_DATA}', delim=',', header=false, names={_COLUMNS!r},
            auto_detect=true, ignore_errors=true
        )
        """
    )
    yield conn
    conn.close()


@pytest.fixture(scope="session")
def patients_conn() -> duckdb.DuckDBPyConnection:
    """Patients synthetic dataset loaded into DuckDB. Always available — the CSV is
    committed, so no env gate or skip needed."""
    from attacks.patients_alice import load_patients
    conn = load_patients()
    yield conn
    conn.close()


@pytest.fixture(scope="session")
def sample_dataset_files(tmp_path_factory) -> dict[str, Path]:
    """The canonical synthetic dataset (tests/sample_datasets.py) written once per session
    into every native ingestion format: {format: path}. Self-contained — no fetched data —
    so ingestion tests over CSV/Parquet/DuckDB/SQLite always run on every PR."""
    from tests.sample_datasets import write_all

    return write_all(tmp_path_factory.mktemp("sample_datasets"))
