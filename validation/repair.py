"""The bounded repair loop.

When a candidate fails validation, the failure is fed back to the compiler as structured
feedback for another attempt, up to a fixed budget. Crucially the loop never relaxes a
rule to force a pass: it only gives the compiler another chance to produce something
already compliant. If none of the attempts validate, it refuses. Refusal is a normal,
expected outcome, not an error.

The compiler here is an interface; a real LLM-backed one is wired in elsewhere. This
module owns only the loop mechanics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from engine.ast import Query
from validation.result import Accepted, Refused, Rejected, Rule
from validation.validator import Validator


@dataclass(frozen=True)
class NoCompliantQuery:
    """The compiler's declaration that the question's *intent* falls outside policy —
    e.g. it asks about a named individual or an unpublished column — so no faithful
    compliant query exists. Emitting this instead of substituting a different query is
    the one authority always safe to grant the untrusted model: a refusal runs nothing
    and spends no budget. `reason` is untrusted model text, used for display only."""

    reason: str




class Compiler(Protocol):
    def compile(self, question: str, feedback: Rejected | None) -> Query | NoCompliantQuery: ...


class CompilerUnavailableError(Exception):
    """The compiler could not be consulted at all — API/billing/network failure, not a
    bad candidate. Distinct from a malformed candidate so the loop does not burn
    attempts retrying an outage, and so the caller can report "compiler unavailable"
    instead of a misleading policy refusal. Propagating it is still fail-closed: no
    candidate exists, so nothing reaches validation or the engine."""


# Plain-English explanations of each policy rule, used to phrase a refusal for the
# user. These describe the policy, not the internals; the specific rejection reason is
# appended alongside.
_RULE_EXPLANATIONS = {
    Rule.AGGREGATE_ONLY: (
        "it asks for something other than an aggregate; only counts, sums, averages, "
        "and histograms can be answered, never individual records"
    ),
    Rule.COLUMN_ALLOWLIST: "it refers to a column that is not published for querying",
    Rule.DECLARED_RANGE: (
        "it needs a sum or average over a column with no declared value range, "
        "which is required to bound any one person's contribution"
    ),
    Rule.GROUP_CARDINALITY: (
        "it groups results by something that is not a declared low-cardinality category"
    ),
    Rule.FILTER_NARROWING: (
        "its filters narrow the data down to too specific a group of people"
    ),
    Rule.MALFORMED_CANDIDATE: "no well-formed query could be produced for it",
}


def repair_loop(
    compiler: Compiler,
    validator: Validator,
    question: str,
    max_attempts: int = 2,
) -> Accepted | Refused:
    feedback: Rejected | None = None
    attempts = 0
    for attempts in range(1, max_attempts + 1):
        try:
            candidate = compiler.compile(question, feedback)
        except CompilerUnavailableError:
            # Infrastructure failure, not a bad candidate — retrying won't help and
            # counting it as a policy refusal would misreport the cause. Propagate.
            raise
        except Exception as exc:
            # A malformed candidate is simply an invalid candidate, never an error
            # that bypasses validation: it burns an attempt like any rejection.
            feedback = Rejected(
                Rule.MALFORMED_CANDIDATE, f"candidate did not parse as a query: {exc}"
            )
            continue
        if isinstance(candidate, NoCompliantQuery):
            # The compiler declared the question's intent non-compliant. Honoring that
            # is always safe (nothing runs, no budget is spent) and more honest than
            # retrying for a substitute query the user did not ask.
            return Refused(
                reason=(
                    "This question can't be answered within policy: "
                    f"{candidate.reason}"
                ),
                attempts=attempts,
            )
        result = validator.validate(candidate)
        if isinstance(result, Accepted):
            return result
        feedback = result  # feed the structured failure back for the next attempt
    if feedback is None:
        return Refused(
            reason=f"no valid query could be produced within {max_attempts} attempts",
            attempts=attempts,
        )
    return Refused(
        reason=(
            f"This question can't be answered within policy: "
            f"{_RULE_EXPLANATIONS[feedback.rule]} ({feedback.reason}). "
            f"No compliant query was found in {max_attempts} attempts."
        ),
        attempts=attempts,
        rule=feedback.rule,
    )
