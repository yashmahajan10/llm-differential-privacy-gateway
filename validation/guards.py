"""The filter-narrowing guard, behind a small interface so its implementation can be
swapped without touching the validator.

v1 is structural: it uses only schema declarations and never reads the data, so it adds
no dataset-specific state and no side channel. The rules:

- Equality is allowed only on categorical columns, and the value must be a string in
  the declared domain.
- Numeric columns take range operators only, with real, finite numeric values, and only
  on columns with a declared range — because the final rule needs the span.
- The combined range filters on a column must leave a window of at least
  `min_window_fraction` of the declared span. Without this, `>= x AND <= x` is an
  equality lookup wearing range operators.
- The number of ANDed predicates is capped.

This is a data-free heuristic layered on top of the DP guarantee, not part of it. A
count-based guard that spends a little privacy budget to test the group size directly
can drop in behind this same interface later.
"""

from __future__ import annotations

import math
from typing import Protocol

from engine.ast import Filter
from engine.schema import ColumnSpec, Schema
from validation.policy import ValidationConfig
from validation.result import Rejected, Rule

_EQ_OPS = {"==", "!="}
_LOWER_OPS = {">", ">="}
_UPPER_OPS = {"<", "<="}
_RANGE_OPS = _LOWER_OPS | _UPPER_OPS
_ALL_OPS = _EQ_OPS | _RANGE_OPS


class FilterGuard(Protocol):
    def check(self, filters: tuple[Filter, ...], schema: Schema) -> Rejected | None: ...


class StructuralFilterGuard:
    def __init__(self, config: ValidationConfig) -> None:
        self._config = config

    def check(self, filters: tuple[Filter, ...], schema: Schema) -> Rejected | None:
        if len(filters) > self._config.max_filters:
            return Rejected(
                Rule.FILTER_NARROWING,
                f"at most {self._config.max_filters} filters allowed; got {len(filters)}",
            )
        for f in filters:
            spec = schema.get(f.column)  # allowlist already enforced upstream; be defensive
            if f.op not in _ALL_OPS:
                return Rejected(Rule.FILTER_NARROWING, f"operator {f.op!r} is not permitted")
            if f.op in _EQ_OPS:
                rejected = self._check_equality(f, spec)
            else:
                rejected = self._check_range_value(f, spec)
            if rejected is not None:
                return rejected
        return self._check_windows(filters, schema)

    def _check_equality(self, f: Filter, spec: ColumnSpec | None) -> Rejected | None:
        if spec is None or spec.kind != "categorical":
            return Rejected(
                Rule.FILTER_NARROWING,
                f"equality filter allowed only on categorical columns; "
                f"{f.column!r} is not one",
            )
        if not isinstance(f.value, str) or not spec.categories or f.value not in spec.categories:
            return Rejected(
                Rule.FILTER_NARROWING,
                f"equality value {f.value!r} is not in the declared domain of {f.column!r}",
            )
        return None

    def _check_range_value(self, f: Filter, spec: ColumnSpec | None) -> Rejected | None:
        if spec is None or spec.kind != "numeric":
            return Rejected(
                Rule.FILTER_NARROWING,
                f"range filter allowed only on numeric columns; {f.column!r} is not one",
            )
        if (
            isinstance(f.value, bool)
            or not isinstance(f.value, (int, float))
            or not math.isfinite(f.value)
        ):
            return Rejected(
                Rule.FILTER_NARROWING,
                f"range filter on {f.column!r} requires a finite numeric value; "
                f"got {f.value!r}",
            )
        return None

    def _check_windows(self, filters: tuple[Filter, ...], schema: Schema) -> Rejected | None:
        """Reject range filters whose combined window on a column is too narrow.

        The window is the gap between the greatest lower bound and the least upper
        bound among a column's range filters, clipped to the declared range. Operator
        strictness (> vs >=) is ignored for width — this is a heuristic, and the DP
        noise remains the actual guarantee for whatever group the window selects.
        """
        columns = {f.column for f in filters if f.op in _RANGE_OPS}
        for column in columns:
            spec = schema.get(column)
            if spec is None or spec.value_range is None:
                # Without a declared span, narrowness is unassessable — a tight window
                # here would be an unclosable bypass, so a declared range is required
                # to range-filter a column at all.
                return Rejected(
                    Rule.FILTER_NARROWING,
                    f"range filter on {column!r} requires a declared [min, max] range",
                )
            declared_low, declared_high = spec.value_range
            low, high = declared_low, declared_high
            for f in filters:
                if f.column != column or f.op not in _RANGE_OPS:
                    continue
                if f.op in _LOWER_OPS:
                    low = max(low, float(f.value))
                else:
                    high = min(high, float(f.value))
            span = declared_high - declared_low
            if span <= 0 or (high - low) < self._config.min_window_fraction * span:
                return Rejected(
                    Rule.FILTER_NARROWING,
                    f"filters on {column!r} leave a window of {max(high - low, 0.0):g} "
                    f"but at least {self._config.min_window_fraction:.0%} of its "
                    f"declared span ({span:g}) is required",
                )
        return None
