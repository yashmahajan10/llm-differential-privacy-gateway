"""section 8 sensitivity / clamping test — the test that catches the most dangerous silent
bug in the system: a miscalibrated noise scale from an unbounded contribution.

Two claims are asserted here, both from DESIGN.md section 5.1:

1. A SUM clamps every contributing value into its declared [min, max] range *before*
   summation. Out-of-range values must not reach the aggregate un-clamped, because the
   clamp is what bounds one individual's worst-case contribution.
2. A SUM / AVG over a column with *no declared range* is rejected and never executed.
   Without a declared range there is no bound on an individual's contribution, so the
   sensitivity is unbounded and no finite noise provides the guarantee.
"""

from __future__ import annotations

import duckdb
import pytest

from engine.ast import AvgQuery, CountQuery, SumQuery
from engine.executor import execute_true_answer
from engine.schema import ColumnSpec, Schema
from engine.sensitivity import MissingRangeError, sensitivity


# A column "earnings" declared to [0, 100]; a column "balance" with NO declared range.
SCHEMA = Schema(
    columns={
        "earnings": ColumnSpec(name="earnings", kind="numeric", value_range=(0.0, 100.0)),
        "balance": ColumnSpec(name="balance", kind="numeric", value_range=None),
    }
)


@pytest.fixture()
def conn() -> duckdb.DuckDBPyConnection:
    """In-memory table with two values inside [0,100] and two outside it."""
    c = duckdb.connect(":memory:")
    c.execute("CREATE TABLE data (earnings DOUBLE, balance DOUBLE)")
    # earnings:  5, 5 are in range;  200 is above U=100;  -50 is below L=0.
    c.executemany(
        "INSERT INTO data VALUES (?, ?)",
        [(5.0, 1.0), (5.0, 1.0), (200.0, 1.0), (-50.0, 1.0)],
    )
    return c


def test_sum_clamps_before_aggregation(conn: duckdb.DuckDBPyConnection) -> None:
    # Raw sum would be 5 + 5 + 200 + (-50) = 160.
    # Clamped to [0,100]: 5 + 5 + 100 + 0 = 110.
    raw_sum = conn.execute("SELECT SUM(earnings) FROM data").fetchone()[0]
    assert raw_sum == 160.0  # sanity: the data really is out of range

    answer = execute_true_answer(SumQuery(column="earnings"), SCHEMA, conn)
    assert answer == 110.0, "values must be clamped into [0,100] BEFORE summation"


def test_sum_sensitivity_is_max_abs_of_declared_range() -> None:
    # Δf for SUM over [L,U] is max(|L|, |U|). For [0,100] that is 100.
    assert sensitivity(SumQuery(column="earnings"), SCHEMA) == 100.0


def test_count_sensitivity_is_one() -> None:
    assert sensitivity(CountQuery(), SCHEMA) == 1.0


def test_sum_without_declared_range_is_rejected(conn: duckdb.DuckDBPyConnection) -> None:
    # "balance" has no declared range: sensitivity is unbounded -> must be rejected,
    # both when computing sensitivity and when attempting to execute it.
    with pytest.raises(MissingRangeError):
        sensitivity(SumQuery(column="balance"), SCHEMA)
    with pytest.raises(MissingRangeError):
        execute_true_answer(SumQuery(column="balance"), SCHEMA, conn)


def test_avg_without_declared_range_is_rejected() -> None:
    with pytest.raises(MissingRangeError):
        sensitivity(AvgQuery(column="balance"), SCHEMA)
