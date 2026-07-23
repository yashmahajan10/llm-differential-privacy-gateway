"""Outcomes of validation and repair.

The validator returns a result rather than raising, so the repair loop can branch on the
structured reason and feed it back to the compiler. Refusal is a first-class outcome.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from engine.ast import Query


class Rule(Enum):
    """The policy rule a query violated. Tests assert on identity, not on message text."""

    AGGREGATE_ONLY = "aggregate_only"
    COLUMN_ALLOWLIST = "column_allowlist"
    OPERATION_NOT_ALLOWED = "operation_not_allowed"
    DECLARED_RANGE = "declared_range"
    GROUP_CARDINALITY = "group_cardinality"
    FILTER_NARROWING = "filter_narrowing"
    # Emitted only by the repair loop, never by the validator: the compiler failed to
    # produce a parseable candidate at all, which burns an attempt like any rejection.
    MALFORMED_CANDIDATE = "malformed_candidate"


@dataclass(frozen=True)
class Accepted:
    """A query that satisfies every policy rule and may be handed to the engine."""

    query: Query


@dataclass(frozen=True)
class Rejected:
    """A query that failed a rule. `reason` is plain-English feedback for repair/refusal."""

    rule: Rule
    reason: str


@dataclass(frozen=True)
class Refused:
    """The final outcome when no valid query could be produced within the attempt budget.

    `reason` is the plain-English explanation shown to the user; `rule` is the policy
    the last candidate violated, exposed structurally so the API/UI can branch on it.
    """

    reason: str
    attempts: int
    rule: Rule | None = None


ValidationResult = Accepted | Rejected
