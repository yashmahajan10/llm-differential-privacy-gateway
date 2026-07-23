"""Generate the querying tools' argument types from a DatasetPolicy.

Everything here derives from `policy.published()` and `ColumnPolicy.effective_ops()`,
so an unpublished column is structurally absent from every generated enum - there is no
list it could leak into. The generated schemas are a usability feature that steers the
untrusted agent toward valid queries; the trusted Validator below the surface remains
the real gate (MCP_DESIGN.md section 3.F).

The column enums are runtime-built `typing.Literal` types (pydantic renders them as
JSON-schema enums), and the filter argument is a runtime-built pydantic model whose
`column` field is likewise enum-constrained. Filter ops mirror `engine/executor._OPS`.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, create_model

from datasets.dataset_policy import DatasetPolicy

# The comparison operators the executor supports (its _OPS keys). The validator's
# filter-narrowing guard further restricts equality to categoricals and ranges to
# numerics; the schema stays permissive and lets the guard report the precise reason.
FILTER_OPS: tuple[str, ...] = ("==", "!=", "<", "<=", ">", ">=")


def sum_columns(policy: DatasetPolicy) -> tuple[str, ...]:
    """Published numeric columns whose effective ops allow SUM."""
    return tuple(
        c.name
        for c in policy.published()
        if c.kind == "numeric" and "sum" in c.effective_ops()
    )


def avg_columns(policy: DatasetPolicy) -> tuple[str, ...]:
    """Published numeric columns whose effective ops allow AVG."""
    return tuple(
        c.name
        for c in policy.published()
        if c.kind == "numeric" and "avg" in c.effective_ops()
    )


def histogram_columns(policy: DatasetPolicy) -> tuple[str, ...]:
    """Published categorical columns whose effective ops allow HISTOGRAM."""
    return tuple(
        c.name
        for c in policy.published()
        if c.kind == "categorical" and "histogram" in c.effective_ops()
    )


def filter_columns(policy: DatasetPolicy) -> tuple[str, ...]:
    """Published columns that may appear in a WHERE predicate."""
    return tuple(c.name for c in policy.published() if "filter" in c.effective_ops())


def column_literal(names: tuple[str, ...]):
    """A Literal type over `names`, rendered by pydantic as a JSON-schema enum.
    Callers guard against empty tuples by not registering the tool at all."""
    if not names:
        raise ValueError("cannot build an enum over zero columns")
    return Literal[names]  # subscripting Literal with a tuple = Literal[n1, n2, ...]


def _value_description(policy: DatasetPolicy) -> str:
    """Guidance for the filter `value` field: list each filterable categorical column's
    declared values so the agent reads a valid label here instead of spending a live query
    to discover it (the chatty-agent budget waste MCP_DESIGN_REVIEW finding 4 anticipated).
    This only steers - the value type stays permissive and the validator remains the gate."""
    cats_by_col = {
        c.name: c.categories
        for c in policy.published()
        if "filter" in c.effective_ops() and c.kind == "categorical" and c.categories
    }
    if cats_by_col:
        allowed = "; ".join(
            f"{col}: {', '.join(vals)}" for col, vals in cats_by_col.items()
        )
        return (
            "The value to compare against. Numeric columns take a number; categorical "
            f"columns take one of their declared values ({allowed}). These values are also "
            "in the dp://schema resource - read them there. Do not spend a query to "
            "discover a valid value."
        )
    return (
        "The value to compare against: a number for a numeric column, a declared category "
        "string for a categorical column (see the dp://schema resource). Do not spend a "
        "query to discover a valid value."
    )


def build_filter_model(policy: DatasetPolicy) -> type[BaseModel]:
    """A pydantic model for one filter predicate, with `column` constrained to the
    policy's filterable published columns. The `value` type stays permissive (the validator
    is the gate); its description surfaces each categorical column's declared values so the
    agent need not spend a query to learn a label."""
    return create_model(
        "QueryFilter",
        column=(column_literal(filter_columns(policy)), ...),
        op=(Literal[FILTER_OPS], ...),
        value=(float | int | str, Field(..., description=_value_description(policy))),
    )
