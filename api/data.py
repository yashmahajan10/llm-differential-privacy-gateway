"""Load the UCI Adult dataset for the service.

This is now a thin wrapper over the generic ingestion path: it builds the Adult
`DatasetPolicy` and calls `load_dataset`. The Adult raw file is a headerless CSV whose
string values carry a leading space, so the policy's CSV read options supply the positional
column names and ask for whitespace trimming — the same read the service and tests used
before, now expressed as policy rather than hand-rolled SQL. The dataset is fetched by
scripts/fetch_data.py and never committed.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from api import policy as adult_policy
from datasets.dataset_policy import (
    BudgetPolicy,
    ColumnPolicy,
    CsvReadOptions,
    DatasetPolicy,
    DatasetSource,
    PrivacyUnit,
)
from datasets.ingest import load_dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = REPO_ROOT / "data" / "adult.data"

# Positional column names for the headerless raw file, in file order. `fnlwgt` and
# `native_country` are read but left unpublished (they are not in ADULT_SCHEMA), so the
# validator rejects any query touching them.
_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]


def build_adult_policy(path: Path = DATA_FILE) -> DatasetPolicy:
    """The Adult `DatasetPolicy`: the published columns come straight from `ADULT_SCHEMA`
    (single source of truth for the deployment's published schema), the budget from the
    deployment config, and the source declares the headerless/trimmed CSV read."""
    columns = tuple(
        ColumnPolicy(
            name=spec.name,
            publish=True,
            kind=spec.kind,
            value_range=spec.value_range,
            categories=spec.categories,
        )
        for spec in adult_policy.ADULT_SCHEMA.columns.values()
    )
    return DatasetPolicy(
        dataset_id="uci-adult",
        source=DatasetSource(
            path=str(path),
            format="csv",
            table="data",
            csv=CsvReadOptions(header=False, names=tuple(_COLUMNS), trim_strings=True),
        ),
        privacy_unit=PrivacyUnit(kind="row"),
        columns=columns,
        budget=BudgetPolicy(
            total_epsilon=adult_policy.TOTAL_EPSILON,
            per_query_epsilon=adult_policy.PER_QUERY_EPSILON,
            epoch=adult_policy.EPOCH,
            composition=adult_policy.COMPOSITION,
        ),
    )


def load_census(path: Path = DATA_FILE) -> duckdb.DuckDBPyConnection:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run `python scripts/fetch_data.py` first"
        )
    return load_dataset(build_adult_policy(path)).conn
