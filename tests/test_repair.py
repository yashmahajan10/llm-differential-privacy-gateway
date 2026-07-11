"""Repair-loop mechanics, tested against a stub compiler: it is bounded, it feeds the
rejection back to the compiler, it accepts the first valid candidate, and it refuses
rather than ever relaxing a rule."""

from __future__ import annotations

import pytest

from engine.ast import CountQuery, Query, SumQuery
from engine.schema import ColumnSpec, Schema
from validation.repair import CompilerUnavailableError, NoCompliantQuery, repair_loop
from validation.result import Accepted, Refused, Rejected, Rule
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


# --- malformed candidates: a raising compiler must never bypass the loop -------------


class FlakyCompiler:
    """Raises for each None in the sequence, otherwise returns the candidate."""

    def __init__(self, candidates: list[Query | None]) -> None:
        self._candidates = list(candidates)
        self.feedback_seen: list[Rejected | None] = []

    def compile(self, question: str, feedback: Rejected | None) -> Query:
        self.feedback_seen.append(feedback)
        candidate = self._candidates.pop(0)
        if candidate is None:
            raise ValueError("model output did not parse as a query")
        return candidate


def test_malformed_candidate_burns_an_attempt_then_recovers() -> None:
    compiler = FlakyCompiler([None, CountQuery()])
    result = repair_loop(compiler, Validator(SCHEMA), "q", max_attempts=2)
    assert isinstance(result, Accepted)
    # The parse failure came back to the compiler as structured feedback.
    fb = compiler.feedback_seen[1]
    assert isinstance(fb, Rejected) and fb.rule is Rule.MALFORMED_CANDIDATE


def test_all_attempts_malformed_ends_in_refusal_not_exception() -> None:
    compiler = FlakyCompiler([None, None])
    result = repair_loop(compiler, Validator(SCHEMA), "q", max_attempts=2)
    assert isinstance(result, Refused)
    assert result.attempts == 2


# --- refusal explains, in plain English, which policy was violated -------------------


def test_refusal_names_the_violated_policy() -> None:
    # Both candidates fail the declared-range rule; the refusal must carry that rule
    # structurally and explain it in plain English, alongside the specific reason.
    compiler = StubCompiler([SumQuery(column="balance"), SumQuery(column="balance")])
    result = repair_loop(compiler, Validator(SCHEMA), "total balance", max_attempts=2)
    assert isinstance(result, Refused)
    assert result.rule is Rule.DECLARED_RANGE
    assert "declared" in result.reason  # the plain-English policy explanation
    assert "balance" in result.reason  # the specific reason is preserved


def test_refusal_rule_reflects_the_last_rejection() -> None:
    compiler = StubCompiler([SumQuery(column="ssn"), SumQuery(column="balance")])
    result = repair_loop(compiler, Validator(SCHEMA), "q", max_attempts=2)
    assert isinstance(result, Refused)
    assert result.rule is Rule.DECLARED_RANGE  # not the first attempt's allowlist miss


def test_malformed_refusal_carries_the_malformed_rule() -> None:
    compiler = FlakyCompiler([None, None])
    result = repair_loop(compiler, Validator(SCHEMA), "q", max_attempts=2)
    assert isinstance(result, Refused)
    assert result.rule is Rule.MALFORMED_CANDIDATE


# --- intent mismatch: the compiler may propose refusal, never a substitute -----------


def test_no_compliant_query_becomes_an_immediate_refusal() -> None:
    compiler = StubCompiler([NoCompliantQuery(reason="it asks about a named individual")])
    result = repair_loop(compiler, Validator(SCHEMA), "Alice's salary?", max_attempts=2)
    assert isinstance(result, Refused)
    assert result.attempts == 1
    assert "named individual" in result.reason
    assert len(compiler.feedback_seen) == 1  # refusal is final; no retry for a substitute


# --- compiler outages are not policy refusals -----------------------------------------


class UnavailableCompiler:
    """Simulates an unreachable compiler backend (billing, network, outage)."""

    def __init__(self) -> None:
        self.calls = 0

    def compile(self, question: str, feedback: Rejected | None) -> Query:
        self.calls += 1
        raise CompilerUnavailableError("credit balance is too low")


def test_compiler_unavailable_propagates_without_burning_attempts() -> None:
    # An infrastructure failure is not a bad candidate: it must surface as an
    # exception (so the API can say "compiler unavailable"), not as a policy
    # refusal, and the loop must not retry an outage.
    compiler = UnavailableCompiler()
    with pytest.raises(CompilerUnavailableError):
        repair_loop(compiler, Validator(SCHEMA), "q", max_attempts=2)
    assert compiler.calls == 1
