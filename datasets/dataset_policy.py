"""The dataset policy: an owner's declaration of what is queryable and how.

Named `dataset_policy` (not `policy`) on purpose, to stay distinct from the two existing
`policy` modules: `api/policy.py` (the Adult deployment config) and `validation/policy.py`
(the ValidationConfig knobs this module reuses).

These are frozen dataclasses. A policy is *declaration*, never anything derived from the
data: the value ranges here are the plausible public domain used to clamp a contribution,
and the categories here are the fixed histogram bins. A data-fitted range would release one
person's extreme value with no noise, and a data-derived category list would reveal that a
singleton category exists — so those are always the owner's stated policy, never a data scan.

Allowlist-by-default: a column is unqueryable unless it is `publish: True` with a declared
kind. `to_schema()` therefore yields the engine `Schema` from published columns only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from engine.schema import ColumnSpec, Schema
from validation.policy import ValidationConfig

# Default operations by column kind, used when a column does not declare `ops`. Kept
# range-aware for numeric so defaulting never manufactures a summable column that lacks a
# range: only an owner explicitly declaring `sum`/`avg` without a range is the contradiction
# the linter refuses. `filter` means the column may appear in a WHERE predicate.
_DEFAULT_NUMERIC_OPS_WITH_RANGE = ("count", "sum", "avg", "filter")
_DEFAULT_NUMERIC_OPS_NO_RANGE = ("count", "filter")
# Symmetric to numeric: histogram is only defaulted in when the column declares its bins
# (categories), so a filter/count-only categorical with no declared domain is not forced to
# refuse. An owner who explicitly asks for histogram without categories still fails closed.
_DEFAULT_CATEGORICAL_OPS_WITH_CATS = ("count", "histogram", "filter")
_DEFAULT_CATEGORICAL_OPS_NO_CATS = ("count", "filter")

# Operations that are only meaningful for one kind. Used by the linter to reject an illegal
# op for a column's kind, and by defaulting above.
NUMERIC_ONLY_OPS = frozenset({"sum", "avg"})
CATEGORICAL_ONLY_OPS = frozenset({"histogram"})
ALL_OPS = frozenset({"count", "sum", "avg", "histogram", "filter"})


@dataclass(frozen=True)
class CsvReadOptions:
    """CSV-specific read mechanics, honored only when `format == "csv"`. The defaults
    describe a standard headered, comma-delimited file with no post-read normalization.

    These are *structural* read details, never policy. `names` supplies column identifiers
    for a headerless file — still an owner declaration, never derived from data — and
    `trim_strings` strips surrounding whitespace so a source's padded values match declared
    categories. Neither touches what is published or how sensitivity is bounded."""

    header: bool = True
    names: tuple[str, ...] | None = None
    delim: str = ","
    trim_strings: bool = False


@dataclass(frozen=True)
class DatasetSource:
    """Where the data lives and how to read it. `format` is checked against an allowlist of
    structured readers at ingestion time; the policy just records it. `csv` carries the
    optional CSV read mechanics above and is meaningful only when `format == "csv"`."""

    path: str
    format: str
    table: str = "data"
    csv: CsvReadOptions | None = None


@dataclass(frozen=True)
class ColumnPolicy:
    """Policy for one column. Unpublished columns (the default) are unqueryable and excluded
    from the engine schema entirely."""

    name: str
    publish: bool = False
    kind: str | None = None                       # "numeric" | "categorical"
    value_range: tuple[float, float] | None = None
    categories: tuple[str, ...] | None = None
    ops: tuple[str, ...] | None = None            # None -> defaulted by kind (see below)

    def effective_ops(self) -> tuple[str, ...]:
        """The operations this column allows, applying the kind-based default when `ops` is
        unset. Range-aware for numeric so a defaulted column is never summable without a
        declared range."""
        if self.ops is not None:
            return self.ops
        if self.kind == "numeric":
            return (
                _DEFAULT_NUMERIC_OPS_WITH_RANGE
                if self.value_range is not None
                else _DEFAULT_NUMERIC_OPS_NO_RANGE
            )
        if self.kind == "categorical":
            return (
                _DEFAULT_CATEGORICAL_OPS_WITH_CATS
                if self.categories is not None
                else _DEFAULT_CATEGORICAL_OPS_NO_CATS
            )
        return ()

    def is_summable(self) -> bool:
        """True if this column's effective ops include a bounded-contribution aggregate,
        which is exactly what makes a declared value range mandatory."""
        return bool(NUMERIC_ONLY_OPS.intersection(self.effective_ops()))


@dataclass(frozen=True)
class PrivacyUnit:
    """The individual DP protects. `row` treats one row as one person. `entity` treats one
    distinct `entity_column` value as one person, contributing at most `max_contributions`
    rows: ingestion caps each entity to that many rows, and every op's sensitivity scales
    by it. An entity unit requires both `entity_column` and `max_contributions`."""

    kind: str                                     # "row" | "entity"
    entity_column: str | None = None
    max_contributions: int | None = None

    def contribution_bound(self) -> int:
        """Max rows one individual contributes: 1 for the row unit, `max_contributions`
        for an entity unit. This is the k every op's Δf scales by. The linter guarantees a
        loaded entity policy has an integer `max_contributions` >= 1, so this is total for
        any policy that passed load."""
        if self.kind == "entity":
            return int(self.max_contributions)
        return 1


@dataclass(frozen=True)
class BudgetPolicy:
    """Total and per-query epsilon, the epoch the budget is keyed under, and the composition
    rule. epsilon is always policy; the querying agent never chooses it."""

    total_epsilon: float
    per_query_epsilon: float
    epoch: str = "v1"
    composition: str = "hybrid"
    delta_override: float | None = None


@dataclass(frozen=True)
class DatasetPolicy:
    """A complete owner-authored policy for one dataset, keyed by a stable `dataset_id`
    (also the budget key so datasets never share a ledger)."""

    dataset_id: str
    source: DatasetSource
    privacy_unit: PrivacyUnit
    columns: tuple[ColumnPolicy, ...]
    budget: BudgetPolicy
    limits: ValidationConfig = field(default_factory=ValidationConfig)

    def published(self) -> tuple[ColumnPolicy, ...]:
        return tuple(c for c in self.columns if c.publish)

    def to_schema(self) -> Schema:
        """Build the engine `Schema` from published columns only. Unpublished columns have
        no ColumnSpec, so the validator rejects any query that touches them — allowlist by
        default, enforced structurally rather than by a check."""
        specs = {
            c.name: ColumnSpec(
                name=c.name,
                kind=c.kind,
                value_range=c.value_range,
                categories=c.categories,
                # Carry the owner's operation allowlist into the trust boundary so the
                # validator enforces it; effective_ops() resolves the kind-based default
                # when the column declared none, so this is never None on a real policy.
                ops=c.effective_ops(),
            )
            for c in self.published()
        }
        return Schema(columns=specs)
