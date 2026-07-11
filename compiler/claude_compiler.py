"""The LLM compiler: English question + published schema -> candidate query AST.

UNTRUSTED by design. This module has no database access and never sees raw rows; its
only inputs are the question, the published schema, and structured rejection feedback,
and its only output is a candidate AST that must still pass the validation layer. It is
given the policy rules in its prompt purely as a usability aid — knowing the rules helps
it produce compliant candidates on the first try, but nothing downstream assumes it
followed them.

Every failure mode (API error, refusal, truncated output, unparseable or misshapen
JSON) raises, and the repair loop counts a raised compile as a failed attempt. There is
no error path that skips validation.
"""

from __future__ import annotations

import json

import anthropic

from compiler.decode import CANDIDATE_SCHEMA, CompileError, decode_candidate
from engine.ast import Query
from engine.schema import ColumnSpec, Schema
from validation.policy import ValidationConfig
from validation.repair import CompilerUnavailableError, NoCompliantQuery
from validation.result import Rejected

_DEFAULT_MODEL = "claude-opus-4-8"


class ClaudeCompiler:
    """Implements the validation.repair.Compiler protocol via the Anthropic API.

    The client is injectable so tests run offline against a stub; the default reads
    ANTHROPIC_API_KEY from the environment.
    """

    def __init__(
        self,
        schema: Schema,
        config: ValidationConfig | None = None,
        model: str = _DEFAULT_MODEL,
        client: anthropic.Anthropic | None = None,
        max_tokens: int = 1024,
        effort: str | None = "low",
    ) -> None:
        self._model = model
        self._max_tokens = max_tokens
        self._client = client if client is not None else anthropic.Anthropic()
        self._system = _system_prompt(schema, config or ValidationConfig())
        # This is a small, tightly-constrained translation task; low effort cuts the
        # dominant latency (model deliberation) without touching any privacy property —
        # a worse candidate just fails validation. None omits the parameter, which is
        # required for models that reject `effort` (e.g. Haiku).
        self._output_config: dict = {"format": {"type": "json_schema", "schema": CANDIDATE_SCHEMA}}
        if effort is not None:
            self._output_config["effort"] = effort

    def compile(self, question: str, feedback: Rejected | None) -> Query | NoCompliantQuery:
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=self._system,
                output_config=self._output_config,
                messages=[{"role": "user", "content": _user_prompt(question, feedback)}],
            )
        except anthropic.APIError as exc:
            # The call itself failed (billing, auth, network, rate limit, 5xx) — the
            # model produced nothing to judge. Everything after this try is about the
            # model's *output* and stays on the malformed-candidate path.
            raise CompilerUnavailableError(str(exc)) from exc
        if response.stop_reason != "end_turn":
            raise CompileError(f"model stopped with {response.stop_reason!r}")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise CompileError("response contained no text block")
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise CompileError(f"output is not valid JSON: {exc}") from None
        return decode_candidate(payload)


def _system_prompt(schema: Schema, config: ValidationConfig) -> str:
    columns = "\n".join(_describe_column(spec) for spec in schema.columns.values())
    return f"""\
You translate an analyst's English question about a dataset into exactly one
differentially-private aggregate query, expressed as JSON matching the enforced schema.
Compile the question faithfully: the query must answer the question that was asked.

Published columns (the only columns that exist):
{columns}

Rules the query must satisfy (a non-compliant query will be rejected):
- The only operations are count, sum, avg, and histogram. Individual rows can never be
  returned.
- sum and avg take a numeric column with a declared range; histogram groups by a
  categorical column.
- Filters: equality (==, !=) only on categorical columns, with a value from the
  declared category list. Range operators (<, <=, >, >=) only on numeric columns with
  finite numeric values, and the filtered window must not be a narrow slice of the
  column's declared range. At most {config.max_filters} filters, combined with AND.
- Set column and group_by to null whenever the operation does not use them, and set
  reason to null for every operation except refuse.

If the question's intent cannot be expressed within these rules — it asks about a
specific, identifiable person; it needs a column that is not published; or it can only
be answered by disclosing individual records — emit op "refuse" with a one-sentence
reason (and null column, null group_by, empty filters). Never substitute a query that
answers a different question than the one asked: a wrong-but-valid query is worse than
a refusal.

If the previous attempt was rejected, the user message includes the rejection; fix that
specific problem without violating any other rule, or refuse if no compliant fix
exists."""


def _describe_column(spec: ColumnSpec) -> str:
    if spec.kind == "numeric" and spec.value_range is not None:
        low, high = spec.value_range
        return f"- {spec.name}: numeric, declared range [{low:g}, {high:g}]"
    if spec.kind == "categorical" and spec.categories:
        return f"- {spec.name}: categorical, values: {', '.join(spec.categories)}"
    return f"- {spec.name}: {spec.kind} (no declared range; cannot be summed or averaged)"


def _user_prompt(question: str, feedback: Rejected | None) -> str:
    if feedback is None:
        return question
    return (
        f"{question}\n\n"
        f"Your previous candidate was rejected by policy rule "
        f"{feedback.rule.value!r}: {feedback.reason}\n"
        f"Emit a corrected query."
    )
