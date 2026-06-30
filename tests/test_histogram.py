"""Histogram tests: parallel composition (Laplace(1/eps) per bin, charged eps once),
a fixed declared bin set with zero-fill, and per-bin calibrated intervals."""

from __future__ import annotations

import math

import pytest

from engine.accountant import BudgetAccountant
from engine.ast import Filter, HistogramQuery
from engine.budget_store import SQLiteBudgetStore
from engine.engine import Engine
from engine.mechanism import LaplaceMechanism
from engine.result import HistogramResult
from engine.rng import SeededSource
from engine.schema import ColumnSpec, Schema

# Declared domain includes a category absent from the data, to test zero-fill.
SCHEMA = Schema(
    columns={
        "sex": ColumnSpec("sex", "categorical", categories=("Male", "Female", "Unknown")),
        "age": ColumnSpec("age", "numeric", value_range=(17.0, 90.0)),
    }
)
LN20 = math.log(20.0)


def _engine(tmp_path, conn, total_epsilon=10.0, seed=5):
    store = SQLiteBudgetStore(tmp_path / "b.db")
    acct = BudgetAccountant(store=store, identity="a", epoch="e", total_epsilon=total_epsilon)
    return Engine(conn, SCHEMA, acct, mechanism=LaplaceMechanism(source=SeededSource(seed)))


def test_histogram_bins_match_truth_and_charge_once(tmp_path, census_conn) -> None:
    truth = dict(
        census_conn.execute("SELECT sex, COUNT(*) FROM data GROUP BY sex").fetchall()
    )
    eng = _engine(tmp_path, census_conn, total_epsilon=10.0)

    res = eng.answer(HistogramQuery(group_by="sex"), epsilon=1.0)
    assert isinstance(res, HistogramResult)

    # Bins are exactly the declared domain, in declared order, including the absent one.
    assert tuple(b.key for b in res.bins) == ("Male", "Female", "Unknown")

    # Each bin has Δf = 1, so margin = ln(20)/eps, and contains its true count.
    for b in res.bins:
        assert b.margin == pytest.approx(LN20)
        assert b.low <= truth.get(b.key, 0) <= b.high

    # Parallel composition: the whole histogram costs eps ONCE, not eps-per-bin.
    assert res.epsilon_spent == 1.0
    assert res.remaining_budget == pytest.approx(9.0)


def test_absent_category_is_noisy_zero(tmp_path, census_conn) -> None:
    eng = _engine(tmp_path, census_conn)
    res = eng.answer(HistogramQuery(group_by="sex"), epsilon=1.0)
    unknown = next(b for b in res.bins if b.key == "Unknown")
    # No rows -> true count 0, so the bin is just noise around 0.
    assert abs(unknown.value) < 50


def test_histogram_respects_filters(tmp_path, census_conn) -> None:
    truth = dict(
        census_conn.execute(
            "SELECT sex, COUNT(*) FROM data WHERE age > 50 GROUP BY sex"
        ).fetchall()
    )
    eng = _engine(tmp_path, census_conn)
    res = eng.answer(
        HistogramQuery(group_by="sex", filters=(Filter("age", ">", 50),)), epsilon=1.0
    )
    assert isinstance(res, HistogramResult)
    for b in res.bins:
        assert b.low <= truth.get(b.key, 0) <= b.high


def test_histogram_requires_declared_categories(tmp_path, census_conn) -> None:
    # 'age' is numeric, not a declared categorical domain -> rejected, no charge.
    store = SQLiteBudgetStore(tmp_path / "b.db")
    acct = BudgetAccountant(store=store, identity="a", epoch="e", total_epsilon=1.0)
    eng = Engine(census_conn, SCHEMA, acct)

    from engine.errors import MissingCategoriesError

    with pytest.raises(MissingCategoriesError):
        eng.answer(HistogramQuery(group_by="age"), epsilon=0.5)
    assert acct.remaining() == pytest.approx(1.0)
