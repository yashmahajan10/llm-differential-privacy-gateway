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


class _FixedNoise:
    """Test double forcing the noisy sum and noisy count to chosen values, so the
    small-group denominator guard is exercised deterministically. _avg draws the sum
    first, then the count."""

    def __init__(self, noisy_sum: float, noisy_count: float) -> None:
        self._values = [noisy_sum, noisy_count]
        self._i = 0

    def add_noise(self, value: float, sensitivity: float, epsilon: float) -> float:
        v = self._values[self._i]
        self._i += 1
        return v


def _tiny_conn():
    import duckdb

    conn = duckdb.connect()
    conn.execute("CREATE TABLE data AS SELECT * FROM (VALUES (20),(40)) AS t(age)")
    return conn


def test_avg_zero_noisy_count_does_not_crash(tmp_path) -> None:
    # Noise drives the count to exactly 0.0: the raw ratio would raise ZeroDivisionError.
    # The denominator floor (1.0) must yield a finite result instead.
    import math

    store = SQLiteBudgetStore(tmp_path / "b.db")
    acct = BudgetAccountant(store=store, identity="a", epoch="e", total_epsilon=10.0)
    eng = Engine(_tiny_conn(), SCHEMA, acct, mechanism=_FixedNoise(60.0, 0.0))

    res = eng.answer(AvgQuery(column="age"), epsilon=1.0)
    assert isinstance(res, DPResult)
    assert math.isfinite(res.value) and math.isfinite(res.margin)
    assert res.value == pytest.approx(60.0)  # floored denominator = 1.0


def test_avg_negative_noisy_count_does_not_flip_sign(tmp_path) -> None:
    # A negative noisy count would silently flip the mean's sign (60 / -5 = -12) and hand
    # back a plausible-looking wrong number. The floor prevents that.
    store = SQLiteBudgetStore(tmp_path / "b.db")
    acct = BudgetAccountant(store=store, identity="a", epoch="e", total_epsilon=10.0)
    eng = Engine(_tiny_conn(), SCHEMA, acct, mechanism=_FixedNoise(60.0, -5.0))

    res = eng.answer(AvgQuery(column="age"), epsilon=1.0)
    assert isinstance(res, DPResult)
    assert res.value > 0 and res.value == pytest.approx(60.0)
