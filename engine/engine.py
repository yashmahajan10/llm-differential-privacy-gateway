"""The privacy engine entry point — the §2 trusted core, wired together.

Given a *validated* AST and a per-query epsilon (allocated by policy, never chosen by
the LLM), the engine: computes the query's sensitivity, charges the budget, executes
the clamped aggregate on the data, adds calibrated Laplace noise, and returns the noisy
answer with its confidence interval and the remaining budget. If the budget denies the
charge, it refuses — it never returns a noisier answer.

Ordering note: sensitivity is computed *before* charging, so a malformed query (e.g. a
SUM with no declared range) is rejected without spending budget. The budget is charged
*before* the answer is produced, so an answer that is returned has always been paid for.
"""

from __future__ import annotations

import duckdb

from engine.accountant import BudgetAccountant, ChargeResult
from engine.ast import Query
from engine.executor import execute_true_answer
from engine.mechanism import LaplaceMechanism, confidence_margin, scale
from engine.result import DPResult, Refusal
from engine.schema import Schema
from engine.sensitivity import sensitivity

CONFIDENCE = 0.95


class Engine:
    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
        schema: Schema,
        accountant: BudgetAccountant,
        mechanism: LaplaceMechanism | None = None,
        table: str = "data",
    ) -> None:
        self._conn = conn
        self._schema = schema
        self._accountant = accountant
        # No mechanism argument => the unseeded production mechanism. The argument is
        # the §5.5 test seam; the running path constructs the engine without it.
        self._mechanism = mechanism if mechanism is not None else LaplaceMechanism()
        self._table = table

    def answer(self, query: Query, epsilon: float) -> DPResult | Refusal:
        # 1. Sensitivity first — rejects unbounded queries before any budget is spent.
        delta_f = sensitivity(query, self._schema)

        # 2. Charge before answering — a released answer is always paid for; an
        #    exhausted budget refuses rather than degrading the answer.
        if self._accountant.charge(epsilon) is ChargeResult.DENIED:
            return Refusal(
                reason="privacy budget exhausted for this identity/epoch",
                remaining_budget=self._accountant.remaining(),
            )

        # 3. Execute (clamped), 4. add calibrated noise, 5. build the interval.
        true_answer = execute_true_answer(query, self._schema, self._conn, self._table)
        noisy = self._mechanism.add_noise(true_answer, delta_f, epsilon)
        margin = confidence_margin(scale(delta_f, epsilon), CONFIDENCE)

        return DPResult(
            value=noisy,
            margin=margin,
            confidence=CONFIDENCE,
            epsilon_spent=epsilon,
            remaining_budget=self._accountant.remaining(),
        )
