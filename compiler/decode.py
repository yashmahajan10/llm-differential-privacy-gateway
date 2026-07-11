"""Strict decoding of a model-produced candidate payload into the closed query AST.

Schema-forced decoding constrains what the model emits, but nothing here trusts that:
the payload is re-checked field by field, and any deviation raises CompileError. A
malformed candidate is simply an invalid candidate — the repair loop treats the raised
error as a rejected attempt, so there is no path on which bad output bypasses
validation. The decoder is pure and has no API or database access.
"""

from __future__ import annotations

from engine.ast import AvgQuery, CountQuery, Filter, HistogramQuery, Query, SumQuery
from validation.repair import NoCompliantQuery

_FILTER_OPS = ("==", "!=", "<", "<=", ">", ">=")

# The JSON schema the API is asked to force. One flat shape with an op discriminator;
# the per-op field requirements (sum needs column, histogram needs group_by, refuse
# needs reason, ...) are enforced by decode_candidate below, which is what actually
# matters. "refuse" is the compiler's declaration that the question's intent cannot be
# expressed within policy — the alternative to substituting a different question.
CANDIDATE_SCHEMA = {
    "type": "object",
    "properties": {
        "op": {"type": "string", "enum": ["count", "sum", "avg", "histogram", "refuse"]},
        "column": {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "description": "Aggregated column for sum/avg; null otherwise.",
        },
        "group_by": {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "description": "Group key for histogram; null otherwise.",
        },
        "filters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "column": {"type": "string"},
                    "op": {"type": "string", "enum": list(_FILTER_OPS)},
                    "value": {"anyOf": [{"type": "string"}, {"type": "number"}]},
                },
                "required": ["column", "op", "value"],
                "additionalProperties": False,
            },
        },
        "reason": {
            "anyOf": [{"type": "string"}, {"type": "null"}],
            "description": "For op refuse only: one sentence on why no compliant "
            "query expresses the question's intent. Null for every other op.",
        },
    },
    "required": ["op", "column", "group_by", "filters", "reason"],
    "additionalProperties": False,
}


class CompileError(ValueError):
    """The model's output could not be decoded into a candidate query."""


def decode_candidate(payload: object) -> Query | NoCompliantQuery:
    if not isinstance(payload, dict):
        raise CompileError(f"candidate must be a JSON object, got {type(payload).__name__}")
    expected_keys = {"op", "column", "group_by", "filters", "reason"}
    if set(payload) != expected_keys:
        raise CompileError(f"candidate keys must be exactly {sorted(expected_keys)}")

    raw_filters = payload["filters"]
    if not isinstance(raw_filters, list):
        raise CompileError("filters must be a list")
    filters = tuple(_decode_filter(f) for f in raw_filters)

    op, column, group_by = payload["op"], payload["column"], payload["group_by"]
    reason = payload["reason"]
    if op == "refuse":
        # A refusal carries a reason and nothing else — a payload mixing refusal with
        # query parts is malformed, not partially usable.
        if not isinstance(reason, str) or not reason.strip():
            raise CompileError("refuse requires a non-empty reason")
        _require_null(column, "column", op)
        _require_null(group_by, "group_by", op)
        if filters:
            raise CompileError("filters must be empty for op 'refuse'")
        return NoCompliantQuery(reason=reason)
    if reason is not None:
        raise CompileError(f"reason must be null for op {op!r}")
    match op:
        case "count":
            _require_null(column, "column", "count")
            _require_null(group_by, "group_by", "count")
            return CountQuery(filters=filters)
        case "sum" | "avg":
            _require_column(column, "column", op)
            _require_null(group_by, "group_by", op)
            node = SumQuery if op == "sum" else AvgQuery
            return node(column=column, filters=filters)
        case "histogram":
            _require_column(group_by, "group_by", op)
            _require_null(column, "column", op)
            return HistogramQuery(group_by=group_by, filters=filters)
        case _:
            raise CompileError(f"unknown op {op!r}")


def _decode_filter(raw: object) -> Filter:
    if not isinstance(raw, dict) or set(raw) != {"column", "op", "value"}:
        raise CompileError("each filter must be an object with exactly column, op, value")
    column, op, value = raw["column"], raw["op"], raw["value"]
    if not isinstance(column, str) or not column:
        raise CompileError("filter column must be a non-empty string")
    if op not in _FILTER_OPS:
        raise CompileError(f"filter op {op!r} is not one of {_FILTER_OPS}")
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise CompileError(f"filter value must be a string or number, got {value!r}")
    return Filter(column=column, op=op, value=value)


def _require_null(value: object, field: str, op: str) -> None:
    if value is not None:
        raise CompileError(f"{field} must be null for op {op!r}")


def _require_column(value: object, field: str, op: str) -> None:
    if not isinstance(value, str) or not value:
        raise CompileError(f"{field} must be a non-empty string for op {op!r}")
