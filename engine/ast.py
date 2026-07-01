"""The validated query AST that the privacy engine consumes.

These are the *only* shapes the engine knows how to answer. The nodes deliberately name
columns and nothing else: they carry no value ranges and no privacy parameters, because
those are trusted policy keyed to the column (see engine.schema), not something the
proposer of the query may choose. Making that impossible to express in the AST is what
denies the LLM authority over sensitivity and noise.

The nodes are frozen dataclasses: immutable, so the engine cannot mutate a query it was
handed, and typed, so sensitivity is a total `match` over a closed set of shapes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Filter:
    """A row predicate `column op value`. Filters select which rows contribute; they do
    not change sensitivity, since each individual's worst-case contribution is unchanged
    by which rows are included. `op` is restricted to a fixed comparison set and `value`
    is bound as a SQL parameter, never interpolated."""

    column: str
    op: str
    value: float | int | str


@dataclass(frozen=True)
class CountQuery:
    """COUNT of contributing rows. One person changes a count by at most 1."""

    filters: tuple[Filter, ...] = ()


@dataclass(frozen=True)
class SumQuery:
    """SUM over a single numeric column. Bounded only because the column has a
    declared [min, max] range (looked up from the schema) used to clamp each
    contribution before summation."""

    column: str
    filters: tuple[Filter, ...] = ()


@dataclass(frozen=True)
class AvgQuery:
    """AVG over a single numeric column, answered as a noisy SUM / noisy COUNT.
    Like SUM it requires a declared range on the column."""

    column: str
    filters: tuple[Filter, ...] = ()


@dataclass(frozen=True)
class HistogramQuery:
    """Counts per group over a low-cardinality declared-categorical column. Adding
    or removing one person changes exactly one bin by 1."""

    group_by: str
    filters: tuple[Filter, ...] = ()


# The closed set of query shapes the engine can answer.
Query = CountQuery | SumQuery | AvgQuery | HistogramQuery
