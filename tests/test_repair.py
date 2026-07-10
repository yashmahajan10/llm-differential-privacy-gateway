"""Repair-loop mechanics, tested against a stub compiler: it is bounded, it feeds the
rejection back to the compiler, it accepts the first valid candidate, and it refuses
rather than ever relaxing a rule."""

from __future__ import annotations

from engine.ast import CountQuery, Query, SumQuery
from engine.schema import ColumnSpec, Schema
from validation.repair import repair_loop
from validation.result import Accepted, Refused, Rejected
from validation.validator import Validator

SCHEMA = Schema(
    columns={
        "age": ColumnSpec("age", "numeric", value_range=(17.0, 90.0)),
        "balance": ColumnSpec("balance", "numeric", value_range=None),  # no range
    }
)


class StubCompiler:
    """Yields a preset sequence of candidates and records the feedback it was given."""

    def __init__(self, candidates: list[Query]) -> None:
        self._candidates = list(candidates)
        self.feedback_seen: list[Rejected | None] = []

    def compile(self, question: str, feedback: Rejected | None) -> Query:
        self.feedback_seen.append(feedback)
        return self._candidates.pop(0)


def test_accepts_first_valid_candidate() -> None:
    compiler = StubCompiler([CountQuery()])
    result = repair_loop(compiler, Validator(SCHEMA), "q", max_attempts=2)
    assert isinstance(result, Accepted)
    assert len(compiler.feedback_seen) == 1
    assert compiler.feedback_seen[0] is None


def test_retries_then_accepts_and_feeds_feedback_back() -> None:
    # First candidate is invalid (unpublished column), second is valid.
    compiler = StubCompiler([SumQuery(column="ssn"), CountQuery()])
    result = repair_loop(compiler, Validator(SCHEMA), "q", max_attempts=2)
    assert isinstance(result, Accepted)
    assert len(compiler.feedback_seen) == 2
    # The second attempt received the first attempt's rejection as feedback.
    assert compiler.feedback_seen[0] is None
    assert isinstance(compiler.feedback_seen[1], Rejected)


def test_refuses_after_max_attempts_without_relaxing() -> None:
    # Every candidate is invalid; the loop must refuse, never accept one.
    compiler = StubCompiler([SumQuery(column="ssn"), SumQuery(column="balance")])
    result = repair_loop(compiler, Validator(SCHEMA), "q", max_attempts=2)
    assert isinstance(result, Refused)
    assert result.attempts == 2
    assert len(compiler.feedback_seen) == 2  # bounded, did not loop forever
