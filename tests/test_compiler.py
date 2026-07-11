"""Compiler tests, all offline.

The decoder is tested adversarially: any payload outside the exact candidate shape must
raise, because a malformed candidate must become a rejected attempt, never an error that
bypasses validation. The ClaudeCompiler is tested against a stub client — prompt
contents, feedback threading, and failure modes — and wired through the real repair
loop and validator to show the whole front half holds together without an API call.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from compiler.claude_compiler import ClaudeCompiler
from compiler.decode import CompileError, decode_candidate
from engine.ast import AvgQuery, CountQuery, Filter, HistogramQuery, SumQuery
from engine.schema import ColumnSpec, Schema
from validation.repair import NoCompliantQuery, repair_loop
from validation.result import Accepted, Refused, Rejected, Rule
from validation.validator import Validator

SCHEMA = Schema(
    columns={
        "age": ColumnSpec("age", "numeric", value_range=(17.0, 90.0)),
        "sex": ColumnSpec("sex", "categorical", categories=("Male", "Female")),
    }
)


def _payload(op: str, column=None, group_by=None, filters=(), reason=None) -> dict:
    return {
        "op": op,
        "column": column,
        "group_by": group_by,
        "filters": list(filters),
        "reason": reason,
    }


# --- decoder: accept the exact shape ------------------------------------------------


def test_decodes_each_operation() -> None:
    assert decode_candidate(_payload("count")) == CountQuery()
    assert decode_candidate(_payload("sum", column="age")) == SumQuery(column="age")
    assert decode_candidate(_payload("avg", column="age")) == AvgQuery(column="age")
    assert decode_candidate(_payload("histogram", group_by="sex")) == HistogramQuery(
        group_by="sex"
    )


def test_decodes_filters() -> None:
    q = decode_candidate(
        _payload("count", filters=[{"column": "sex", "op": "==", "value": "Male"}])
    )
    assert q == CountQuery(filters=(Filter("sex", "==", "Male"),))


# --- decoder: the refuse op — intent mismatch, not a query ---------------------------


def test_decodes_refuse_into_no_compliant_query() -> None:
    got = decode_candidate(_payload("refuse", reason="asks for one person's record"))
    assert got == NoCompliantQuery(reason="asks for one person's record")


@pytest.mark.parametrize(
    "payload",
    [
        _payload("refuse"),  # refuse without a reason
        _payload("refuse", reason=""),  # empty reason
        _payload("refuse", reason="x", column="age"),  # refuse must carry no query parts
        _payload("refuse", reason="x", group_by="sex"),
        _payload("refuse", reason="x", filters=[{"column": "sex", "op": "==", "value": "Male"}]),
        _payload("count", reason="x"),  # reason is refuse-only
        _payload("sum", column="age", reason="x"),
    ],
)
def test_rejects_misshapen_refuse_payload(payload) -> None:
    with pytest.raises(CompileError):
        decode_candidate(payload)


# --- decoder: reject everything else -------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        "not an object",
        ["count"],
        {},
        {"op": "count"},  # missing keys
        {**_payload("count"), "extra": 1},  # extra key
        _payload("median", column="age"),  # unknown op
        _payload("sum"),  # sum without a column
        _payload("sum", column="age", group_by="sex"),  # sum with a group key
        _payload("count", column="age"),  # count with a column
        _payload("histogram"),  # histogram without a group key
        _payload("histogram", group_by="sex", column="age"),
        _payload("sum", column=""),  # empty column name
        {**_payload("count"), "filters": "age > 5"},  # filters not a list
        _payload("count", filters=[{"column": "age", "op": ">"}]),  # missing value
        _payload("count", filters=[{"column": "age", "op": ">", "value": 5, "x": 1}]),
        _payload("count", filters=[{"column": "age", "op": "LIKE", "value": "3%"}]),
        _payload("count", filters=[{"column": "age", "op": ">", "value": True}]),
        _payload("count", filters=[{"column": "age", "op": ">", "value": [5]}]),
        _payload("count", filters=[{"column": "", "op": ">", "value": 5}]),
    ],
)
def test_rejects_misshapen_payload(payload) -> None:
    with pytest.raises(CompileError):
        decode_candidate(payload)


# --- ClaudeCompiler against a stub client --------------------------------------------


class StubClient:
    """Mimics anthropic.Anthropic().messages.create, yielding preset responses."""

    def __init__(self, responses: list[object]) -> None:
        self.requests: list[dict] = []
        self._responses = list(responses)
        outer = self

        class _Messages:
            def create(self, **kwargs):
                outer.requests.append(kwargs)
                return outer._responses.pop(0)

        self.messages = _Messages()


def _response(text: str, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=text)],
    )


def _json_response(payload: dict) -> SimpleNamespace:
    return _response(json.dumps(payload))


def test_compiles_question_to_query() -> None:
    client = StubClient([_json_response(_payload("sum", column="age"))])
    compiler = ClaudeCompiler(SCHEMA, client=client)
    assert compiler.compile("total age", feedback=None) == SumQuery(column="age")


def test_prompt_publishes_schema_and_forces_output_shape() -> None:
    client = StubClient([_json_response(_payload("count"))])
    ClaudeCompiler(SCHEMA, client=client).compile("how many people", feedback=None)
    request = client.requests[0]
    assert "age" in request["system"] and "sex" in request["system"]
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert request["messages"] == [{"role": "user", "content": "how many people"}]


def test_feedback_is_threaded_into_the_next_attempt() -> None:
    client = StubClient([_json_response(_payload("count"))])
    rejection = Rejected(Rule.DECLARED_RANGE, "no declared range for 'balance'")
    ClaudeCompiler(SCHEMA, client=client).compile("total balance", feedback=rejection)
    user_content = client.requests[0]["messages"][0]["content"]
    assert "declared_range" in user_content
    assert "no declared range for 'balance'" in user_content


def test_unparseable_output_raises() -> None:
    client = StubClient([_response("SELECT * FROM people")])
    with pytest.raises(CompileError):
        ClaudeCompiler(SCHEMA, client=client).compile("q", feedback=None)


def test_refusal_stop_reason_raises() -> None:
    client = StubClient([_response("", stop_reason="refusal")])
    with pytest.raises(CompileError):
        ClaudeCompiler(SCHEMA, client=client).compile("q", feedback=None)


# --- end to end through the real repair loop and validator ---------------------------


def test_repair_loop_recovers_from_bad_candidate() -> None:
    # Attempt 1 proposes an unpublished column; attempt 2 complies.
    client = StubClient(
        [
            _json_response(_payload("sum", column="ssn")),
            _json_response(_payload("sum", column="age")),
        ]
    )
    compiler = ClaudeCompiler(SCHEMA, client=client)
    result = repair_loop(compiler, Validator(SCHEMA), "total age", max_attempts=2)
    assert isinstance(result, Accepted)
    assert result.query == SumQuery(column="age")
    # The second request carried the first rejection back to the model.
    assert "column_allowlist" in client.requests[1]["messages"][0]["content"]


def test_individual_intent_produces_a_refusal_not_a_substituted_query() -> None:
    # The model declares the intent non-compliant; the loop must refuse — with the
    # stated reason — rather than answer some other question, and must not retry.
    client = StubClient(
        [_json_response(_payload("refuse", reason="it asks for one person's record"))]
    )
    compiler = ClaudeCompiler(SCHEMA, client=client)
    result = repair_loop(compiler, Validator(SCHEMA), "What is Alice's exact salary?")
    assert isinstance(result, Refused)
    assert result.attempts == 1
    assert "one person's record" in result.reason
    assert len(client.requests) == 1  # no second attempt at a substitute query


def test_prompt_forbids_substituting_a_different_question() -> None:
    client = StubClient([_json_response(_payload("count"))])
    ClaudeCompiler(SCHEMA, client=client).compile("how many people", feedback=None)
    system = client.requests[0]["system"]
    assert "refuse" in system
    assert "closest aggregate" not in system  # the old substitution instruction is gone


def test_repair_loop_refuses_when_model_keeps_emitting_garbage() -> None:
    client = StubClient([_response("nonsense"), _response("more nonsense")])
    compiler = ClaudeCompiler(SCHEMA, client=client)
    result = repair_loop(compiler, Validator(SCHEMA), "q", max_attempts=2)
    assert isinstance(result, Refused)
    assert result.attempts == 2
