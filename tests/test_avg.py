"""AVG tests: a noisy SUM over a noisy COUNT, charged epsilon once, with an interval
that stays calibrated for large groups."""

from __future__ import annotations

import pytest

from engine.accountant import BudgetAccountant
from engine.ast import AvgQuery
from engine.budget_store import SQLiteBudgetStore
from engine.engine import Engine
from engine.mechanism import LaplaceMechanism
from engine.result import DPResult
from engine.rng import SeededSource
from engine.schema import ColumnSpec, Schema

SCHEMA = Schema(columns={"age": ColumnSpec("age", "numeric", value_range=(17.0, 90.0))})


def _engine(tmp_path, conn, total_epsilon=10.0, seed=3, avg_split=0.5):
    store = SQLiteBudgetStore(tmp_path / "b.db")
    acct = BudgetAccountant(store=store, identity="a", epoch="e", total_epsilon=total_epsilon)
    return Engine(
        conn, SCHEMA, acct,
        mechanism=LaplaceMechanism(source=SeededSource(seed)), avg_split=avg_split,
    )


def test_avg_estimates_true_mean_and_charges_once(tmp_path, census_conn) -> None:
    s, c = census_conn.execute(
        "SELECT SUM(GREATEST(LEAST(age,90),17)), COUNT(*) FROM data"
    ).fetchone()
    true_mean = s / c

    eng = _engine(tmp_path, census_conn, total_epsilon=10.0)
    res = eng.answer(AvgQuery(column="age"), epsilon=1.0)
    assert isinstance(res, DPResult)

    # The estimate is close to the true mean and the interval contains it.
    assert res.value == pytest.approx(true_mean, abs=1.0)
    assert res.low <= true_mean <= res.high

    # AVG runs two mechanisms but is charged epsilon ONCE in total (their split sums
    # to epsilon under sequential composition).
    assert res.epsilon_spent == 1.0
    assert res.remaining_budget == pytest.approx(9.0)


def test_avg_without_range_is_rejected_without_charge(tmp_path, census_conn) -> None:
    schema = Schema(columns={"age": ColumnSpec("age", "numeric", value_range=None)})
    store = SQLiteBudgetStore(tmp_path / "b.db")
    acct = BudgetAccountant(store=store, identity="a", epoch="e", total_epsilon=1.0)
    eng = Engine(census_conn, schema, acct)

    from engine.errors import MissingRangeError

    with pytest.raises(MissingRangeError):
        eng.answer(AvgQuery(column="age"), epsilon=0.5)
    assert acct.remaining() == pytest.approx(1.0)  # nothing charged


def test_avg_ci_coverage_is_about_95_percent(tmp_path, census_conn) -> None:
    s, c = census_conn.execute(
        "SELECT SUM(GREATEST(LEAST(age,90),17)), COUNT(*) FROM data"
    ).fetchone()
    true_mean = s / c

    trials = 1500
    eng = _engine(tmp_path, census_conn, total_epsilon=float(trials) + 1.0, seed=11)
    hits = 0
    for _ in range(trials):
        res = eng.answer(AvgQuery(column="age"), epsilon=1.0)
        assert isinstance(res, DPResult)
        if res.low <= true_mean <= res.high:
            hits += 1

    coverage = hits / trials
    assert 0.93 <= coverage <= 0.97, f"coverage {coverage} off 0.95"
