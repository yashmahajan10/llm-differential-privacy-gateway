"""Execution of a validated AST against the data, producing the *true* answer — with
the value-clamping that creates bounded sensitivity. No noise is added here; that is the
mechanism's job. This module reaches the data only via validated ASTs and schema.

Two safety properties live here:
  - SUM clamps every value into the declared [min, max] via SQL GREATEST(LEAST(...))
    BEFORE aggregation, the step that bounds an individual's contribution.
  - Filters become a parameterized WHERE: columns are checked against the schema and
    operators against a fixed set, and values are bound as SQL parameters, never
    interpolated, so a filter cannot inject SQL.
"""

from __future__ import annotations

import duckdb

from engine.ast import CountQuery, Filter, Query, SumQuery
from engine.errors import UnknownColumnError, UnsupportedFilterError
from engine.schema import Schema
from engine.sensitivity import require_declared_range

# Default table name the engine queries within the connection it is given.
TABLE = "data"

# The only comparison operators a filter may use, mapped to their SQL spelling.
_OPS = {"==": "=", "!=": "<>", "<": "<", "<=": "<=", ">": ">", ">=": ">="}


def validate_filters(filters: tuple[Filter, ...], schema: Schema) -> None:
    """Reject any filter whose column is not on the schema or whose operator is not
    permitted. Pure check; raises on the first problem."""
    for f in filters:
        if schema.get(f.column) is None:
            raise UnknownColumnError(f"filter column {f.column!r} is not in the schema")
        if f.op not in _OPS:
            raise UnsupportedFilterError(f"filter operator {f.op!r} is not permitted")


def _where(filters: tuple[Filter, ...], schema: Schema) -> tuple[str, list]:
    """Build a parameterized WHERE clause and its bound parameters."""
    validate_filters(filters, schema)
    if not filters:
        return "", []
    clauses = [f"{f.column} {_OPS[f.op]} ?" for f in filters]
    params = [f.value for f in filters]
    return " WHERE " + " AND ".join(clauses), params


def _clamped(column: str, low: float, high: float) -> str:
    """SQL that clamps `column` into [low, high] before it is aggregated."""
    return f"GREATEST(LEAST({column}, {high!r}), {low!r})"


def true_count(
    conn: duckdb.DuckDBPyConnection,
    filters: tuple[Filter, ...],
    schema: Schema,
    table: str = TABLE,
) -> float:
    where, params = _where(filters, schema)
    (value,) = conn.execute(f"SELECT COUNT(*) FROM {table}{where}", params).fetchone()
    return float(value)


def true_sum(
    conn: duckdb.DuckDBPyConnection,
    column: str,
    low: float,
    high: float,
    filters: tuple[Filter, ...],
    schema: Schema,
    table: str = TABLE,
) -> float:
    where, params = _where(filters, schema)
    sql = f"SELECT COALESCE(SUM({_clamped(column, low, high)}), 0.0) FROM {table}{where}"
    (value,) = conn.execute(sql, params).fetchone()
    return float(value)


def true_histogram(
    conn: duckdb.DuckDBPyConnection,
    group_by: str,
    categories: tuple[str, ...],
    filters: tuple[Filter, ...],
    schema: Schema,
    table: str = TABLE,
) -> dict[str, float]:
    """Counts per declared category, zero-filled and in declared order. Categories not
    in the declared domain are not reported, so the bin set is fixed in advance."""
    where, params = _where(filters, schema)
    rows = conn.execute(
        f"SELECT {group_by}, COUNT(*) FROM {table}{where} GROUP BY {group_by}", params
    ).fetchall()
    counts = {key: float(n) for key, n in rows}
    return {cat: counts.get(cat, 0.0) for cat in categories}


def execute_true_answer(
    query: Query,
    schema: Schema,
    conn: duckdb.DuckDBPyConnection,
    table: str = TABLE,
) -> float:
    """Scalar true answer for COUNT/SUM (AVG and histogram are composed in the engine).

    Refuses (via require_declared_range) to execute a SUM whose column has no declared
    range — clamping is impossible and the contribution would be unbounded.
    """
    match query:
        case CountQuery(filters=filters):
            return true_count(conn, filters, schema, table)
        case SumQuery(column=col, filters=filters):
            low, high = require_declared_range(col, schema)
            return true_sum(conn, col, low, high, filters, schema, table)
    raise TypeError(f"executor does not handle query type: {type(query).__name__}")
