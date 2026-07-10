"""The filter-narrowing guard, behind a small interface so its implementation can be
swapped without touching the validator.

v1 is structural: it uses only schema declarations and never reads the data, so it adds
no dataset-specific state and no side channel. Equality is allowed only on bounded
(categorical) columns, numeric columns take range operators only, and the number of
ANDed predicates is capped. A count-based guard that spends a little privacy budget to
test the group size directly can drop in behind this same interface later.
"""

from __future__ import annotations

from typing import Protocol

from engine.ast import Filter
from engine.schema import Schema
from validation.policy import ValidationConfig
from validation.result import Rejected, Rule

_EQ_OPS = {"==", "!="}
_RANGE_OPS = {"<", "<=", ">", ">="}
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
                if spec is None or spec.kind != "categorical":
                    return Rejected(
                        Rule.FILTER_NARROWING,
                        f"equality filter allowed only on categorical columns; "
                        f"{f.column!r} is not one",
                    )
            else:  # range operator
                if spec is None or spec.kind != "numeric":
                    return Rejected(
                        Rule.FILTER_NARROWING,
                        f"range filter allowed only on numeric columns; "
                        f"{f.column!r} is not one",
                    )
        return None
