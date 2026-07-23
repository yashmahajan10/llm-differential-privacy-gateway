"""The validation layer — the trust boundary. It accepts a candidate AST only if it
satisfies every policy rule, and otherwise returns a structured rejection.

It is deterministic and reads no data: the outcome depends only on the query, the
schema, and the config. It is intentionally small and boring. The rules run in order and
the first failure wins, so the reported rule is the earliest thing wrong with the query.
"""

from __future__ import annotations

from engine.ast import AvgQuery, CountQuery, HistogramQuery, Query, SumQuery
from engine.errors import MissingCategoriesError, MissingRangeError
from engine.schema import Schema
from engine.sensitivity import require_declared_categories, require_declared_range
from validation.guards import FilterGuard, StructuralFilterGuard
from validation.policy import ValidationConfig
from validation.result import Accepted, Rejected, Rule, ValidationResult

_KNOWN = (CountQuery, SumQuery, AvgQuery, HistogramQuery)


class Validator:
    def __init__(
        self,
        schema: Schema,
        config: ValidationConfig | None = None,
        filter_guard: FilterGuard | None = None,
    ) -> None:
        self._schema = schema
        self._config = config if config is not None else ValidationConfig()
        self._guard = filter_guard if filter_guard is not None else StructuralFilterGuard(self._config)

    def validate(self, query: Query) -> ValidationResult:
        for rule in (
            self._aggregate_only,
            self._column_allowlist,
            self._operation_allowed,
            self._declared_range,
            self._group_cardinality,
            self._filter_narrowing,
        ):
            rejected = rule(query)
            if rejected is not None:
                return rejected
        return Accepted(query)

    # --- rules ---------------------------------------------------------------------

    def _aggregate_only(self, query: Query) -> Rejected | None:
        # Enforced largely by the closed grammar: there is no row-projection node to
        # express, so this is a type check against the known aggregate shapes.
        if not isinstance(query, _KNOWN):
            return Rejected(
                Rule.AGGREGATE_ONLY, f"{type(query).__name__} is not an allowed aggregate"
            )
        return None

    def _column_allowlist(self, query: Query) -> Rejected | None:
        for col in _referenced_columns(query):
            if self._schema.get(col) is None:
                return Rejected(Rule.COLUMN_ALLOWLIST, f"column {col!r} is not published")
        return None

    def _operation_allowed(self, query: Query) -> Rejected | None:
        # The owner's per-column op allowlist is authority, not a hint: an operation the
        # owner withheld is refused here even when the column otherwise qualifies (has a
        # range, is categorical), so schema generation only *steers* the LLM while the
        # guarantee holds against an AST that ignores the steering. ops=None means
        # unrestricted; COUNT targets no single column and is governed by the allowlist.
        match query:
            case SumQuery(column=col):
                op = "sum"
            case AvgQuery(column=col):
                op = "avg"
            case HistogramQuery(group_by=col):
                op = "histogram"
            case _:  # CountQuery
                return None
        spec = self._schema.get(col)
        if spec is not None and spec.ops is not None and op not in spec.ops:
            return Rejected(
                Rule.OPERATION_NOT_ALLOWED,
                f"operation {op!r} is not permitted on column {col!r} by the dataset policy",
            )
        return None

    def _declared_range(self, query: Query) -> Rejected | None:
        if isinstance(query, (SumQuery, AvgQuery)):
            try:
                require_declared_range(query.column, self._schema)
            except MissingRangeError as exc:
                return Rejected(Rule.DECLARED_RANGE, str(exc))
        return None

    def _group_cardinality(self, query: Query) -> Rejected | None:
        if isinstance(query, HistogramQuery):
            try:
                categories = require_declared_categories(query.group_by, self._schema)
            except MissingCategoriesError as exc:
                return Rejected(Rule.GROUP_CARDINALITY, str(exc))
            if len(categories) > self._config.max_groups:
                return Rejected(
                    Rule.GROUP_CARDINALITY,
                    f"{len(categories)} groups exceeds the cap of {self._config.max_groups}",
                )
        return None

    def _filter_narrowing(self, query: Query) -> Rejected | None:
        return self._guard.check(query.filters, self._schema)


def _referenced_columns(query: Query) -> list[str]:
    cols = [f.column for f in query.filters]
    match query:
        case SumQuery(column=col) | AvgQuery(column=col):
            cols.append(col)
        case HistogramQuery(group_by=col):
            cols.append(col)
        case CountQuery():
            pass
    return cols
