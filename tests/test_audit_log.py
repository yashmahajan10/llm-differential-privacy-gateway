"""The audit log records every answered DP release, below the trust boundary.

AnalyticsService writes one append-only record per *answered* query with the identity, the
validated AST, the epsilon actually charged, and the remaining budget - what ran and what
it cost, not what a transport was asked for. These tests pin that:

- one answered query produces exactly one audit row carrying the charged epsilon;
- a rejected query (nothing ran, nothing charged) produces no row;
- answers append (two answers, two rows), never rewrite;
- the record carries no answer value - only the validated AST, its cost, and the remainder.
"""

from __future__ import annotations

import json

import duckdb
import pytest

from engine.ast import CountQuery, SumQuery
from engine.result import DPResult
from engine.schema import ColumnSpec, Schema
from service.analytics import AnalyticsService
from service.audit import JsonlAuditLog
from validation.result import Rejected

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


def _service(conn, tmp_path, audit_path) -> AnalyticsService:
    return AnalyticsService(
        conn,
        SCHEMA,
        tmp_path / "budget.db",
        total_epsilon=5.0,
        per_query_epsilon=0.5,
        epoch="test",
        composition="pure",
        delta=1e-6,
        audit_log=JsonlAuditLog(audit_path),
    )


def _rows(audit_path) -> list[dict]:
    return [json.loads(line) for line in audit_path.read_text().splitlines() if line.strip()]


def test_answered_query_writes_one_audit_row_with_charged_epsilon(conn, tmp_path):
    audit_path = tmp_path / "audit.log"
    service = _service(conn, tmp_path, audit_path)

    result = service.execute(CountQuery(), "alice")
    assert isinstance(result, DPResult)

    rows = _rows(audit_path)
    assert len(rows) == 1
    row = rows[0]
    assert row["identity"] == "alice"
    assert row["epoch"] == "test"
    assert row["query"]["op"] == "count"
    # The charged epsilon is what the accountant actually deducted, echoed from the result.
    assert row["epsilon_charged"] == pytest.approx(0.5)
    assert row["remaining_epsilon"] == pytest.approx(result.remaining_budget)
    assert row["remaining_epsilon"] == pytest.approx(4.5)


def test_rejected_query_writes_no_audit_row(conn, tmp_path):
    audit_path = tmp_path / "audit.log"
    service = _service(conn, tmp_path, audit_path)

    outcome = service.execute(SumQuery(column="email"), "mallory")
    assert isinstance(outcome, Rejected)
    # Nothing ran and nothing was charged, so there is nothing to audit.
    assert not audit_path.exists() or _rows(audit_path) == []


def test_answers_append_never_rewrite(conn, tmp_path):
    audit_path = tmp_path / "audit.log"
    service = _service(conn, tmp_path, audit_path)

    service.execute(CountQuery(), "alice")
    service.execute(CountQuery(), "alice")

    assert len(_rows(audit_path)) == 2


def test_audit_row_carries_no_answer_value(conn, tmp_path):
    audit_path = tmp_path / "audit.log"
    service = _service(conn, tmp_path, audit_path)

    service.execute(CountQuery(), "alice")
    row = _rows(audit_path)[0]

    # The audit trail records that a release happened and what it cost - never the
    # released figure. The only query-derived content is the validated AST.
    assert set(row) == {
        "timestamp",
        "identity",
        "epoch",
        "dataset_id",
        "query",
        "epsilon_charged",
        "remaining_epsilon",
    }
    assert "value" not in row
