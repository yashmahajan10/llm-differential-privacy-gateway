"""RED-FIRST SCAFFOLD — deliberately incomplete.

This placeholder exists only so the format-allowlist test in tests/test_ingest.py can
run and fail for the right reason. `load_dataset` here embodies exactly the failure mode
section 3.C forbids: it sniffs *any* source as CSV instead of refusing an unlisted format.
The real allowlisted loader replaces this in the implementation commit.
"""

from __future__ import annotations

import duckdb

from datasets.dataset_policy import DatasetPolicy


class UnsupportedFormatError(Exception):
    """A dataset source declares a format outside the ingestion allowlist."""


def load_dataset(policy: DatasetPolicy) -> duckdb.DuckDBPyConnection:
    # BUG (red-first): no format allowlist. Naively sniffs everything as CSV — the exact
    # behavior the guarantee forbids. The test below must catch this.
    conn = duckdb.connect(":memory:")
    src = policy.source
    conn.execute(f"CREATE TABLE {src.table} AS SELECT * FROM read_csv('{src.path}')")
    return conn
