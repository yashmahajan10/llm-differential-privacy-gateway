"""End-to-end engine tests over the UCI Adult / Census data.

These exercise the full path: validated AST -> sensitivity -> charge -> clamp+execute
-> Laplace noise -> (value, CI, remaining budget). They assert the confidence interval
is calibrated to the Laplace scale, that budget is spent, that an exhausted budget
refuses, and that the running path is unseeded.
"""

from __future__ import annotations

import math

import pytest

from engine.accountant import BudgetAccountant
from engine.ast import CountQuery, SumQuery
from engine.budget_store import SQLiteBudgetStore
from engine.engine import CONFIDENCE, Engine
from engine.mechanism import LaplaceMechanism
from engine.result import DPResult, Refusal
from engine.rng import SecretsSource, SeededSource
from engine.schema import ColumnSpec, Schema

# Ages in the Adult set run 17..90, hours-per-week 1..99.
SCHEMA = Schema(
    columns={
        "age": ColumnSpec("age", "numeric", value_range=(17.0, 90.0)),
        "hours_per_week": ColumnSpec("hours_per_week", "numeric", value_range=(0.0, 80.0)),
    }
)

# ln(1/(1-0.95)) = ln(20) ~ 2.9957: the 95% Laplace interval is this many scales wide.
LN20 = math.log(20.0)


def _engine(tmp_path, conn, total_epsilon=10.0, seed=2024):
    store = SQLiteBudgetStore(tmp_path / "budget.db")
    acct = BudgetAccountant(store=store, identity="alice", epoch="e1", total_epsilon=total_epsilon)
    return Engine(conn, SCHEMA, acct, mechanism=LaplaceMechanism(source=SeededSource(seed)))


def test_count_answer_has_calibrated_ci_and_spends_budget(tmp_path, census_conn) -> None:
    true_count = census_conn.execute("SELECT COUNT(*) FROM data").fetchone()[0]
    eng = _engine(tmp_path, census_conn)

    res = eng.answer(CountQuery(), epsilon=1.0)
    assert isinstance(res, DPResult)

    # COUNT sensitivity is 1, so b = 1/eps; the 95% margin is ln(20)/eps.
    assert res.confidence == CONFIDENCE
    assert res.margin == pytest.approx(LN20 / 1.0)
    assert res.low == res.value - res.margin
    assert res.high == res.value + res.margin

    # The answer is noisy but close, and the true value lands inside the interval.
    assert res.value != true_count
    assert res.low <= true_count <= res.high

    # Budget was charged.
    assert res.epsilon_spent == 1.0
    assert res.remaining_budget == pytest.approx(9.0)


def test_sum_answer_clamps_and_scales_to_range(tmp_path, census_conn) -> None:
    # True clamped SUM of age into [17, 90] (no value is out of range here).
    true_sum = census_conn.execute(
        "SELECT SUM(GREATEST(LEAST(age, 90), 17)) FROM data"
    ).fetchone()[0]
    eng = _engine(tmp_path, census_conn)

    res = eng.answer(SumQuery(column="age"), epsilon=0.5)
    assert isinstance(res, DPResult)

    # SUM sensitivity is max(|17|, |90|) = 90, so b = 90/eps and margin = 90*ln(20)/eps.
    assert res.margin == pytest.approx(90.0 * LN20 / 0.5)
    assert res.low <= true_sum <= res.high
    assert res.remaining_budget == pytest.approx(9.5)


def test_exhausted_budget_refuses_end_to_end(tmp_path, census_conn) -> None:
    eng = _engine(tmp_path, census_conn, total_epsilon=1.0)

    first = eng.answer(CountQuery(), epsilon=1.0)
    assert isinstance(first, DPResult)

    # Budget is now spent: the next query is refused, not answered with more noise.
    second = eng.answer(CountQuery(), epsilon=1.0)
    assert isinstance(second, Refusal)
    assert second.remaining_budget == pytest.approx(0.0)
    assert "budget" in second.reason.lower()


def test_running_path_is_unseeded(tmp_path, census_conn) -> None:
    # A default-constructed engine (no mechanism arg) is the running path: it must use
    # the unseeded cryptographic source, so repeated answers are non-reproducible.
    def fresh_engine():
        store = SQLiteBudgetStore(tmp_path / f"b{id(object())}.db")
        acct = BudgetAccountant(store=store, identity="x", epoch="e", total_epsilon=10.0)
        return Engine(census_conn, SCHEMA, acct)  # no mechanism -> unseeded

    eng = fresh_engine()
    assert isinstance(eng._mechanism.source, SecretsSource)

    a = fresh_engine().answer(CountQuery(), epsilon=1.0).value
    b = fresh_engine().answer(CountQuery(), epsilon=1.0).value
    assert a != b


def test_ci_coverage_is_about_95_percent(tmp_path, census_conn) -> None:
    # The headline calibration check: across many independent noisy answers, the 95%
    # interval should contain the true value ~95% of the time.
    true_count = census_conn.execute("SELECT COUNT(*) FROM data").fetchone()[0]
    trials = 2000
    eng = _engine(tmp_path, census_conn, total_epsilon=float(trials) + 1.0, seed=7)

    hits = 0
    for _ in range(trials):
        res = eng.answer(CountQuery(), epsilon=1.0)
        assert isinstance(res, DPResult)
        if res.low <= true_count <= res.high:
            hits += 1

    coverage = hits / trials
    assert 0.93 <= coverage <= 0.97, f"coverage {coverage} off 0.95"
