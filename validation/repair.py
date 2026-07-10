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

from typing import Protocol

from engine.ast import Query
from validation.result import Accepted, Refused, Rejected, Rule
from validation.validator import Validator


class Compiler(Protocol):
    def compile(self, question: str, feedback: Rejected | None) -> Query: ...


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
        except Exception as exc:
            # A malformed candidate is simply an invalid candidate, never an error
            # that bypasses validation: it burns an attempt like any rejection.
            feedback = Rejected(
                Rule.MALFORMED_CANDIDATE, f"candidate did not parse as a query: {exc}"
            )
            continue
        result = validator.validate(candidate)
        if isinstance(result, Accepted):
            return result
        feedback = result  # feed the structured failure back for the next attempt
    last = f"; last issue: {feedback.reason}" if feedback is not None else ""
    return Refused(
        reason=f"could not produce a valid query within {max_attempts} attempts{last}",
        attempts=attempts,
    )
