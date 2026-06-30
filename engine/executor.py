"""Execution of a validated AST against the data, producing the *true* answer — with
the value-clamping that creates bounded sensitivity (§5.1). No noise is added here;
that is the mechanism's job. This module only reaches the data via validated ASTs and
schema-declared ranges.

The clamp is the load-bearing step. For SUM/AVG every contributing value is forced
into the column's declared [min, max] *before* it reaches the aggregate, using
SQL `GREATEST(LEAST(col, U), L)`. That bound on each individual's contribution is
exactly what the sensitivity in engine.sensitivity assumes; without it the math is
calibrated to a bound the data does not respect.
"""

from __future__ import annotations

import duckdb

from engine.ast import CountQuery, Query, SumQuery
from engine.schema import Schema
from engine.sensitivity import require_declared_range

# Default table name the engine queries within the connection it is given.
TABLE = "data"


def _clamped(column: str, low: float, high: float) -> str:
    """SQL that clamps `column` into [low, high] before it is aggregated."""
    return f"GREATEST(LEAST({column}, {high!r}), {low!r})"


def execute_true_answer(
    query: Query,
    schema: Schema,
    conn: duckdb.DuckDBPyConnection,
    table: str = TABLE,
) -> float:
    """Run the aggregate and return the un-noised true answer.

    Refuses (via require_declared_range) to execute a SUM whose column has no declared
    range — clamping is impossible and the contribution would be unbounded.
    """
    match query:
        case CountQuery():
            (value,) = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
            return float(value)
        case SumQuery(column=col):
            low, high = require_declared_range(col, schema)
            sql = f"SELECT COALESCE(SUM({_clamped(col, low, high)}), 0.0) FROM {table}"
            (value,) = conn.execute(sql).fetchone()
            return float(value)
    raise TypeError(f"executor does not handle query type: {type(query).__name__}")
