"""Global sensitivity Δf — the number the Laplace noise is calibrated to.

Δf is the maximum amount one individual's record can change a query's true answer.
Getting it right is the whole game: noise scale is Δf/ε, so an under-estimated Δf
silently under-noises and voids the guarantee.

"One individual" is set by the declared privacy unit. Under the **row** unit (the
default) one individual owns one row, and Δf is the per-row change below. Under the
**entity** unit one individual owns up to k rows (`max_contributions`), capped at
ingestion so that adding or removing an entity changes at most k rows. Its k rows can be
adversarially aligned — all matching a filter, all carrying the extreme clamped value,
all falling in one histogram bin — so an entity's worst-case change is exactly k times a
row's. Δf therefore scales linearly by the `contribution_bound` k: there is no
independence between one person's rows for a Laplace mechanism to exploit, so k, not
something smaller like √k, is the tight bound. k = 1 recovers the row unit exactly.

This module is pure: it computes Δf from the AST and the trusted schema, with no data
access. It also owns the guards that make the most dangerous mistakes impossible — a
SUM/AVG with no declared range, or a histogram with no declared categorical domain, is
rejected here, never assigned a finite Δf.
"""

from __future__ import annotations

from engine.ast import AvgQuery, CountQuery, HistogramQuery, Query, SumQuery
from engine.errors import (
    MissingCategoriesError,
    MissingRangeError,
    UnknownColumnError,
)
from engine.schema import Schema

# Re-exported so callers importing from engine.sensitivity keep working.
__all__ = [
    "MissingRangeError",
    "MissingCategoriesError",
    "UnknownColumnError",
    "require_declared_range",
    "require_declared_categories",
    "sensitivity",
]


def require_declared_range(column: str, schema: Schema) -> tuple[float, float]:
    """Return the declared (min, max) for a numeric column, or refuse.

    Shared by sensitivity computation and execution so that a SUM/AVG can never be
    *executed* on a column whose contribution is unbounded — the clamp depends on the
    very range this function insists on.
    """
    spec = schema.get(column)
    if spec is None:
        raise UnknownColumnError(f"column {column!r} is not in the published schema")
    if spec.kind != "numeric" or spec.value_range is None:
        raise MissingRangeError(
            f"SUM/AVG over {column!r} requires a declared [min, max] range; none is set"
        )
    return spec.value_range


def require_declared_categories(column: str, schema: Schema) -> tuple[str, ...]:
    """Return the declared categorical domain for a group-by column, or refuse.

    The histogram's bins are exactly this declared domain, so the set of bins is fixed
    in advance rather than read off the data (a data-dependent bin set would itself leak).
    """
    spec = schema.get(column)
    if spec is None:
        raise UnknownColumnError(f"column {column!r} is not in the published schema")
    if spec.kind != "categorical" or not spec.categories:
        raise MissingCategoriesError(
            f"histogram over {column!r} requires a declared categorical domain; none is set"
        )
    return spec.categories


def _check_contribution_bound(k: int) -> None:
    """A contribution bound must be an integer ≥ 1. A wrong k silently mis-calibrates
    every release, so this fails loud rather than coercing. `bool` is rejected explicitly:
    `True == 1` numerically, but a policy that yielded a bool for `max_contributions` is
    malformed, not k = 1."""
    if isinstance(k, bool) or not isinstance(k, int):
        raise ValueError(f"contribution_bound must be an int, got {k!r}")
    if k < 1:
        raise ValueError(f"contribution_bound must be >= 1, got {k}")


def sensitivity(query: Query, schema: Schema, contribution_bound: int = 1) -> float:
    """Δf for a validated query, scaled by the privacy unit's `contribution_bound` k.

    Per-row Δf, then multiplied by k (the max rows one entity contributes; k = 1 for the
    row unit, unchanged):

    - COUNT:      k · 1  = k (one entity's k rows can all match the filter).
    - SUM[L,U]:   k · max(|L|, |U|), each contribution clamped into [L,U] first, and up
                  to k of them from one entity all at the extreme.
    - AVG[L,U]:   reported as the SUM-component sensitivity k · max(|L|, |U|); AVG is
                  answered as a noisy SUM / noisy COUNT, and the SUM is the dominant,
                  range-bounded term. (The COUNT component has Δf = k.) The point that
                  matters here: AVG with no declared range is rejected, same as SUM.
    - HISTOGRAM:  k per bin. Adding/removing one entity changes the bin-count vector by
                  L1 ≤ k — its k rows may pile into one bin or spread across k, and the
                  per-bin Laplace release is ε-DP against the L1 change either way.

    Filters do not affect Δf: they change which rows contribute, not how much any one
    individual can contribute.
    """
    _check_contribution_bound(contribution_bound)
    k = float(contribution_bound)
    match query:
        case CountQuery():
            return k
        case SumQuery(column=col):
            low, high = require_declared_range(col, schema)
            return k * max(abs(low), abs(high))
        case AvgQuery(column=col):
            low, high = require_declared_range(col, schema)
            return k * max(abs(low), abs(high))
        case HistogramQuery(group_by=col):
            require_declared_categories(col, schema)
            return k
    raise TypeError(f"unknown query type: {type(query).__name__}")
