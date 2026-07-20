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

from pydantic import BaseModel, create_model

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


def build_filter_model(policy: DatasetPolicy) -> type[BaseModel]:
    """A pydantic model for one filter predicate, with `column` constrained to the
    policy's filterable published columns."""
    return create_model(
        "QueryFilter",
        column=(column_literal(filter_columns(policy)), ...),
        op=(Literal[FILTER_OPS], ...),
        value=(float | int | str, ...),
    )
