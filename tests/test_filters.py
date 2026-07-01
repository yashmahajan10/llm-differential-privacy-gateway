"""Filter tests: predicates select rows but do not change sensitivity, and a filter
cannot inject SQL or reference a column off the schema."""

from __future__ import annotations

import math

import pytest

from engine.accountant import BudgetAccountant
from engine.ast import CountQuery, Filter, SumQuery
from engine.budget_store import SQLiteBudgetStore
from engine.engine import Engine
from engine.errors import UnknownColumnError, UnsupportedFilterError
from engine.mechanism import LaplaceMechanism
from engine.result import DPResult
from engine.rng import SeededSource
from engine.schema import ColumnSpec, Schema

SCHEMA = Schema(
    columns={
        "age": ColumnSpec("age", "numeric", value_range=(17.0, 90.0)),
        "sex": ColumnSpec("sex", "categorical", categories=("Male", "Female")),
    }
)
LN20 = math.log(20.0)


def _engine(tmp_path, conn, total_epsilon=10.0, seed=1):
    store = SQLiteBudgetStore(tmp_path / "b.db")
    acct = BudgetAccountant(store=store, identity="a", epoch="e", total_epsilon=total_epsilon)
    return Engine(conn, SCHEMA, acct, mechanism=LaplaceMechanism(source=SeededSource(seed)))


def test_filtered_count_matches_truth_within_ci(tmp_path, census_conn) -> None:
    true_males = census_conn.execute(
        "SELECT COUNT(*) FROM data WHERE sex = 'Male'"
    ).fetchone()[0]
    eng = _engine(tmp_path, census_conn)

    res = eng.answer(CountQuery(filters=(Filter("sex", "==", "Male"),)), epsilon=1.0)
    assert isinstance(res, DPResult)
    assert res.low <= true_males <= res.high


def test_filter_does_not_change_sensitivity(tmp_path, census_conn) -> None:
    # A filtered COUNT and an unfiltered COUNT have the same margin: filtering changes
    # which rows contribute, not how much one individual can contribute.
    eng = _engine(tmp_path, census_conn)
    unfiltered = eng.answer(CountQuery(), epsilon=1.0)
    filtered = eng.answer(CountQuery(filters=(Filter("age", ">", 50),)), epsilon=1.0)
    assert isinstance(unfiltered, DPResult) and isinstance(filtered, DPResult)
    assert filtered.margin == unfiltered.margin == pytest.approx(LN20)


def test_filtered_sum_clamps_and_scales(tmp_path, census_conn) -> None:
    true_sum = census_conn.execute(
        "SELECT SUM(GREATEST(LEAST(age, 90), 17)) FROM data WHERE sex = 'Female'"
    ).fetchone()[0]
    eng = _engine(tmp_path, census_conn)

    q = SumQuery(column="age", filters=(Filter("sex", "==", "Female"),))
    res = eng.answer(q, epsilon=0.5)
    assert isinstance(res, DPResult)
    assert res.margin == pytest.approx(90.0 * LN20 / 0.5)
    assert res.low <= true_sum <= res.high


def test_bad_filter_column_is_rejected_without_charge(tmp_path, census_conn) -> None:
    eng = _engine(tmp_path, census_conn, total_epsilon=1.0)
    with pytest.raises(UnknownColumnError):
        eng.answer(CountQuery(filters=(Filter("ssn", "==", "x"),)), epsilon=1.0)
    # No budget was spent on the rejected query.
    assert eng.answer(CountQuery(), epsilon=1.0).remaining_budget == pytest.approx(0.0)


def test_bad_filter_operator_is_rejected(tmp_path, census_conn) -> None:
    eng = _engine(tmp_path, census_conn)
    with pytest.raises(UnsupportedFilterError):
        eng.answer(CountQuery(filters=(Filter("age", "LIKE", "5%"),)), epsilon=1.0)


def test_filter_value_cannot_inject_sql(tmp_path, census_conn) -> None:
    # A malicious value is bound as a parameter, so it matches nothing rather than
    # executing. The table survives and the (noisy) count is ~0.
    eng = _engine(tmp_path, census_conn)
    evil = Filter("sex", "==", "Male'; DROP TABLE data; --")
    res = eng.answer(CountQuery(filters=(evil,)), epsilon=1.0)
    assert isinstance(res, DPResult)
    assert abs(res.value) < 100  # no rows match; only noise
    # The table is intact.
    assert census_conn.execute("SELECT COUNT(*) FROM data").fetchone()[0] > 0
