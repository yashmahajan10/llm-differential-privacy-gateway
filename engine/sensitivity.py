"""Global sensitivity Δf — the number the Laplace noise is calibrated to (§5.1).

Δf is the maximum amount one individual's record can change a query's true answer.
Getting it right is the whole game: noise scale is Δf/ε, so an under-estimated Δf
silently under-noises and voids the guarantee.

This module is pure: it computes Δf from the AST and the trusted schema, with no data
access. It also owns the guard that makes the most dangerous mistake impossible — a
SUM/AVG with no declared range is rejected here, never assigned a finite Δf.
"""

from __future__ import annotations

from engine.ast import AvgQuery, CountQuery, HistogramQuery, Query, SumQuery
from engine.schema import Schema


class MissingRangeError(Exception):
    """Raised when a SUM/AVG targets a column with no declared [min, max] range.

    No range means an individual's contribution is unbounded, Δf is unbounded, and no
    finite noise provides the guarantee. The only correct response is to refuse.
    """


def require_declared_range(column: str, schema: Schema) -> tuple[float, float]:
    """Return the declared (min, max) for a numeric column, or refuse.

    Shared by sensitivity computation and execution so that a SUM/AVG can never be
    *executed* on a column whose contribution is unbounded — the clamp depends on the
    very range this function insists on.
    """
    spec = schema.get(column)
    if spec is None:
        raise MissingRangeError(f"column {column!r} is not in the published schema")
    if spec.kind != "numeric" or spec.value_range is None:
        raise MissingRangeError(
            f"SUM/AVG over {column!r} requires a declared [min, max] range; none is set"
        )
    return spec.value_range


def sensitivity(query: Query, schema: Schema) -> float:
    """Δf for a validated query.

    - COUNT:      1 (one person changes a count by at most 1).
    - SUM[L,U]:   max(|L|, |U|), because each contribution is clamped into [L,U] first.
    - AVG[L,U]:   reported as the SUM-component sensitivity max(|L|, |U|); AVG is
                  answered as a noisy SUM / noisy COUNT, and the SUM is the dominant,
                  range-bounded term. (The COUNT component has Δf = 1.) The point that
                  matters here: AVG with no declared range is rejected, same as SUM.
    - HISTOGRAM:  1 per bin; adding/removing one person changes exactly one bin by 1.
    """
    match query:
        case CountQuery():
            return 1.0
        case SumQuery(column=col):
            low, high = require_declared_range(col, schema)
            return max(abs(low), abs(high))
        case AvgQuery(column=col):
            low, high = require_declared_range(col, schema)
            return max(abs(low), abs(high))
        case HistogramQuery():
            return 1.0
    raise TypeError(f"unknown query type: {type(query).__name__}")
