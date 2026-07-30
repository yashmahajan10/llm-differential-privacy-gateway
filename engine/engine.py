"""The privacy engine entry point — the trusted core, wired together.

Given a *validated* AST and a per-query epsilon (allocated by policy, never chosen by
the LLM), the engine: validates the query, charges the budget, executes the clamped
aggregate on the data, adds calibrated Laplace noise, and returns the noisy answer with
its confidence interval and the remaining budget. If the budget denies the charge, it
refuses — it never returns a noisier answer.

Ordering: validation happens *before* charging, so a malformed query spends no budget;
the budget is charged *before* the answer is produced, so a returned answer is always
paid for.
"""

from __future__ import annotations

import duckdb

from engine.accountant import BudgetAccountant, ChargeResult
from engine.ast import AvgQuery, CountQuery, HistogramQuery, Query, SumQuery
from engine.executor import (
    execute_true_answer,
    true_count,
    true_histogram,
    true_sum,
    validate_filters,
)
from engine.mechanism import LaplaceMechanism, confidence_margin, scale, two_laplace_margin
from engine.result import DPResult, HistogramBin, HistogramResult, Refusal
from engine.schema import Schema
from engine.sensitivity import (
    _check_contribution_bound,
    require_declared_categories,
    require_declared_range,
    sensitivity,
)

CONFIDENCE = 0.95


class Engine:
    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
        schema: Schema,
        accountant: BudgetAccountant,
        mechanism: LaplaceMechanism | None = None,
        table: str = "data",
        avg_split: float = 0.5,
        contribution_bound: int = 1,
    ) -> None:
        self._conn = conn
        self._schema = schema
        self._accountant = accountant
        # No mechanism argument => the unseeded production mechanism. The argument is
        # the test seam; the running path constructs the engine without it.
        self._mechanism = mechanism if mechanism is not None else LaplaceMechanism()
        self._table = table
        # Fraction of an AVG query's epsilon spent on its SUM component; the rest goes
        # to the COUNT component. Both together consume exactly the query's epsilon.
        if not 0.0 < avg_split < 1.0:
            raise ValueError(f"avg_split must be in (0, 1), got {avg_split}")
        self._avg_split = avg_split
        # Max rows one individual (the privacy unit) contributes: 1 for the row unit,
        # k = max_contributions for an entity unit (rows capped to k at ingestion). Every
        # op's Δf scales by it, so it is validated once here, at construction.
        _check_contribution_bound(contribution_bound)
        self._contribution_bound = contribution_bound

    def answer(self, query: Query, epsilon: float) -> DPResult | HistogramResult | Refusal:
        # 1. Validate (raises on malformed; no budget spent).
        self._validate(query)

        # 2. Charge before answering — a released answer is always paid for; an
        #    exhausted budget refuses rather than degrading the answer.
        if self._accountant.charge(epsilon) is ChargeResult.DENIED:
            return Refusal(
                reason="privacy budget exhausted for this identity/epoch",
                remaining_budget=self._accountant.remaining(),
            )

        # 3. Dispatch to the appropriate noisy-answer path.
        match query:
            case HistogramQuery():
                return self._histogram(query, epsilon)
            case AvgQuery():
                return self._avg(query, epsilon)
            case _:  # COUNT, SUM
                return self._scalar(query, epsilon)

    # --- validation ----------------------------------------------------------------

    def _validate(self, query: Query) -> None:
        validate_filters(query.filters, self._schema)
        match query:
            case SumQuery(column=col) | AvgQuery(column=col):
                require_declared_range(col, self._schema)
            case HistogramQuery(group_by=col):
                require_declared_categories(col, self._schema)
            case CountQuery():
                pass

    # --- answer paths --------------------------------------------------------------

    def _scalar(self, query: Query, epsilon: float) -> DPResult:
        delta_f = sensitivity(query, self._schema, self._contribution_bound)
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

    def _avg(self, query: AvgQuery, epsilon: float) -> DPResult:
        # AVG = noisy SUM / noisy COUNT, splitting the query's epsilon between the two.
        # Both components scale by the contribution bound k: the SUM's clamped worst case
        # is k·max(|L|,|U|) and the COUNT changes by at most k, one entity's k rows.
        low, high = require_declared_range(query.column, self._schema)
        k = float(self._contribution_bound)
        eps_sum = epsilon * self._avg_split
        eps_count = epsilon - eps_sum
        delta_sum = k * max(abs(low), abs(high))

        s = true_sum(self._conn, query.column, low, high, query.filters, self._schema, self._table)
        c = true_count(self._conn, query.filters, self._schema, self._table)
        noisy_s = self._mechanism.add_noise(s, delta_sum, eps_sum)
        noisy_c = self._mechanism.add_noise(c, k, eps_count)
        # Floor the denominator at 1.0 — the smallest meaningful count. On a tiny group the
        # count noise can drive noisy_c to zero (a ZeroDivisionError) or negative (silently
        # flipping the mean's sign into a plausible-looking value). Flooring makes that
        # failure loud instead: the ratio degrades to a large, out-of-range number with a
        # wide margin that the reliability check flags, rather than crashing or lying. This
        # is post-processing of the already-noised, already-charged sum and count, so by
        # DP's post-processing immunity it changes nothing about the privacy guarantee.
        safe_c = max(noisy_c, 1.0)
        avg = noisy_s / safe_c

        # Interval: the error is (noisy_s - avg*noisy_c)/C, so both noise terms enter --
        # the sum's, and the count's scaled by the mean. The half-width is therefore the
        # quantile of a *difference* of two Laplaces, not of the sum's alone; the count
        # term matters whenever the mean is an appreciable fraction of the declared range.
        # Scaling by the noisy avg is post-processing of values already released and
        # already charged, exactly as the safe_c floor above is, so it costs no extra
        # epsilon. Not meant for tiny groups, where the ratio itself is unstable.
        margin = two_laplace_margin(
            scale(delta_sum, eps_sum), abs(avg) * scale(k, eps_count), CONFIDENCE
        ) / safe_c

        return DPResult(
            value=avg,
            margin=margin,
            confidence=CONFIDENCE,
            epsilon_spent=epsilon,
            remaining_budget=self._accountant.remaining(),
        )

    def _histogram(self, query: HistogramQuery, epsilon: float) -> HistogramResult:
        # One entity changes the bin-count vector by L1 <= k (its k rows may pile into one
        # bin or spread across several); a per-bin Laplace(k/epsilon) release is epsilon-DP
        # against that L1 change, and the whole histogram is charged epsilon once. k = 1 is
        # the row unit's one-bin-by-one change.
        k = float(self._contribution_bound)
        categories = require_declared_categories(query.group_by, self._schema)
        counts = true_histogram(
            self._conn, query.group_by, categories, query.filters, self._schema, self._table
        )
        margin = confidence_margin(scale(k, epsilon), CONFIDENCE)
        bins = tuple(
            HistogramBin(
                key=key,
                value=self._mechanism.add_noise(count, k, epsilon),
                margin=margin,
            )
            for key, count in counts.items()
        )
        return HistogramResult(
            bins=bins,
            confidence=CONFIDENCE,
            epsilon_spent=epsilon,
            remaining_budget=self._accountant.remaining(),
        )
