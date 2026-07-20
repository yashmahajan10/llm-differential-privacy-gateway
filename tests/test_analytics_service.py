"""The trusted validator runs on the direct execute() path.

AnalyticsService.execute() is the path a transport hands an untrusted, already-built
AST to - exactly what the MCP structured tools produce. The full validation layer
(structured allowlist rejection, group-cardinality cap, filter-narrowing guard,
max-filters) must sit below every transport, inside the service, so no surface can
forget it. These tests pin that:

- an invalid AST returns a structured Rejected (rule + plain-English reason), never an
  engine exception and never an answer;
- a guard-violating AST (narrow window, too many filters) is rejected BEFORE any budget
  is charged - the dangerous failure mode is the engine answering it;
- the policy's ValidationConfig is threaded into the service's validator.
"""

from __future__ import annotations

import duckdb
import pytest

from engine.ast import CountQuery, Filter, SumQuery
from engine.result import DPResult
from service.analytics import AnalyticsService
from validation.policy import ValidationConfig
from validation.result import Rejected, Rule
from engine.schema import ColumnSpec, Schema

SCHEMA = Schema(
    columns={
        "age": ColumnSpec(name="age", kind="numeric", value_range=(0, 100)),
        "region": ColumnSpec(name="region", kind="categorical", categories=("N", "S")),
    }
)


@pytest.fixture()
def conn():
    c = duckdb.connect(":memory:")
    c.execute("CREATE TABLE data (age INTEGER, region TEXT)")
    c.execute("INSERT INTO data VALUES (30, 'N'), (40, 'S'), (50, 'N'), (60, 'S')")
    yield c
    c.close()


def _service(conn, tmp_path, **kw) -> AnalyticsService:
    kw.setdefault("total_epsilon", 5.0)
    kw.setdefault("per_query_epsilon", 0.5)
    kw.setdefault("epoch", "test")
    kw.setdefault("composition", "pure")
    kw.setdefault("delta", 1e-6)
    return AnalyticsService(conn, SCHEMA, tmp_path / "budget.db", **kw)


def test_execute_returns_structured_rejection_for_unpublished_column(conn, tmp_path):
    service = _service(conn, tmp_path)
    result = service.execute(SumQuery(column="email"), "alice")
    assert isinstance(result, Rejected)
    assert result.rule is Rule.COLUMN_ALLOWLIST
    assert "email" in result.reason


def test_execute_runs_filter_narrowing_guard_and_charges_nothing(conn, tmp_path):
    service = _service(conn, tmp_path)
    narrow = CountQuery(
        filters=(
            Filter(column="age", op=">=", value=50),
            Filter(column="age", op="<=", value=51),
        )
    )
    result = service.execute(narrow, "alice")
    assert isinstance(result, Rejected)
    assert result.rule is Rule.FILTER_NARROWING
    # A rejection spends nothing: the full budget is still available.
    report = service.budget_report("alice").report
    assert report.remaining_epsilon == pytest.approx(5.0)


def test_execute_enforces_the_policy_validation_config(conn, tmp_path):
    service = _service(conn, tmp_path, validation_config=ValidationConfig(max_filters=1))
    two_filters = CountQuery(
        filters=(
            Filter(column="region", op="==", value="N"),
            Filter(column="region", op="!=", value="S"),
        )
    )
    result = service.execute(two_filters, "alice")
    assert isinstance(result, Rejected)
    assert result.rule is Rule.FILTER_NARROWING
    assert "at most 1" in result.reason


def test_execute_still_answers_a_valid_query(conn, tmp_path):
    service = _service(conn, tmp_path)
    result = service.execute(CountQuery(), "alice")
    assert isinstance(result, DPResult)
    assert result.margin > 0
