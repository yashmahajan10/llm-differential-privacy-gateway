"""API-layer tests, fully offline: a stub compiler stands in for the LLM and a tiny
in-memory table stands in for the census. These check the HTTP glue preserves the
engine's guarantees — refusal on exhaustion, anti-reset across app restarts — not the
guarantees themselves, which have their own tests below the API.
"""

from __future__ import annotations

import duckdb
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from engine.ast import CountQuery, HistogramQuery, Query, SumQuery
from engine.schema import ColumnSpec, Schema
from validation.repair import CompilerUnavailableError, NoCompliantQuery
from validation.result import Rejected

SCHEMA = Schema(
    columns={
        "age": ColumnSpec("age", "numeric", value_range=(0.0, 100.0)),
        "sex": ColumnSpec("sex", "categorical", categories=("Female", "Male")),
    }
)


class StubCompiler:
    """Deterministic NL->AST mapping; no network."""

    def __init__(self, queries: dict[str, Query]) -> None:
        self._queries = queries

    def compile(self, question: str, feedback: Rejected | None) -> Query:
        return self._queries[question]


@pytest.fixture
def conn() -> duckdb.DuckDBPyConnection:
    c = duckdb.connect(":memory:")
    c.execute("CREATE TABLE data (age INTEGER, sex TEXT)")
    c.execute(
        "INSERT INTO data VALUES (30,'Female'),(40,'Male'),(50,'Female'),(60,'Male')"
    )
    yield c


QUERIES = {
    "how many people": CountQuery(),
    "total age": SumQuery(column="age"),
    "people by sex": HistogramQuery(group_by="sex"),
    "sum of salary": SumQuery(column="salary"),  # unpublished column -> refusal
    "Alice's salary": NoCompliantQuery(reason="it asks for one person's record"),
}


def _client(conn, tmp_path, **kw) -> TestClient:
    app = create_app(
        conn=conn,
        store_path=tmp_path / "budget.db",
        compiler=StubCompiler(QUERIES),
        schema=SCHEMA,
        **kw,
    )
    return TestClient(app)


def test_scalar_answer_carries_interval_and_budget(conn, tmp_path) -> None:
    with _client(conn, tmp_path, total_epsilon=5.0, per_query_epsilon=1.0) as client:
        resp = client.post("/query", json={"question": "how many people"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["kind"] == "scalar"
        assert body["margin"] > 0
        assert body["epsilon_spent"] == 1.0
        assert body["remaining_epsilon"] == pytest.approx(4.0)
        assert body["query"] == {"op": "count", "filters": []}


def test_histogram_answer_has_declared_bins(conn, tmp_path) -> None:
    with _client(conn, tmp_path) as client:
        body = client.post("/query", json={"question": "people by sex"}).json()
        assert body["kind"] == "histogram"
        assert {b["key"] for b in body["bins"]} == {"Female", "Male"}


def test_invalid_query_is_refused_without_spending(conn, tmp_path) -> None:
    with _client(conn, tmp_path, total_epsilon=5.0) as client:
        body = client.post("/query", json={"question": "sum of salary"}).json()
        assert body["kind"] == "refusal"
        assert body["rule"] == "column_allowlist"
        remaining = client.get("/budget").json()["remaining_epsilon"]
        assert remaining == pytest.approx(5.0)


def test_individual_intent_is_refused_without_spending(conn, tmp_path) -> None:
    """An intent the policy exists to block is refused with the stated reason — never
    answered as a substituted question — and costs no budget."""
    with _client(conn, tmp_path, total_epsilon=5.0) as client:
        body = client.post("/query", json={"question": "Alice's salary"}).json()
        assert body["kind"] == "refusal"
        assert "one person's record" in body["reason"]
        assert client.get("/budget").json()["remaining_epsilon"] == pytest.approx(5.0)


def test_exhausted_budget_refuses_over_http(conn, tmp_path) -> None:
    with _client(conn, tmp_path, total_epsilon=2.0, per_query_epsilon=1.0) as client:
        for _ in range(2):
            assert client.post("/query", json={"question": "total age"}).json()["kind"] == "scalar"
        body = client.post("/query", json={"question": "total age"}).json()
        assert body["kind"] == "refusal"
        assert "budget" in body["reason"]


def test_budget_survives_app_restart(conn, tmp_path) -> None:
    """Anti-reset at the API level: a brand-new app over the same store still refuses."""
    with _client(conn, tmp_path, total_epsilon=1.0, per_query_epsilon=1.0) as client:
        assert client.post("/query", json={"question": "how many people"}).json()["kind"] == "scalar"

    with _client(conn, tmp_path, total_epsilon=1.0, per_query_epsilon=1.0) as client:
        assert client.get("/budget").json()["remaining_epsilon"] == pytest.approx(0.0)
        body = client.post("/query", json={"question": "how many people"}).json()
        assert body["kind"] == "refusal"


def test_compiler_outage_is_503_not_a_policy_refusal(conn, tmp_path) -> None:
    """A billing/network failure must surface as 'compiler unavailable', not as a
    misleading 'this question violates policy' refusal — and must spend nothing."""

    class OutageCompiler:
        def compile(self, question, feedback):
            raise CompilerUnavailableError("credit balance is too low")

    app = create_app(
        conn=conn,
        store_path=tmp_path / "budget.db",
        compiler=OutageCompiler(),
        schema=SCHEMA,
        total_epsilon=5.0,
    )
    with TestClient(app) as client:
        resp = client.post("/query", json={"question": "how many people"})
        assert resp.status_code == 503
        assert "unavailable" in resp.json()["detail"]
        assert client.get("/budget").json()["remaining_epsilon"] == pytest.approx(5.0)


def test_no_compiler_is_503_not_a_bypass(conn, tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    app = create_app(conn=conn, store_path=tmp_path / "budget.db", schema=SCHEMA)
    with TestClient(app) as client:
        assert client.post("/query", json={"question": "how many people"}).status_code == 503


def test_schema_endpoint_publishes_policy(conn, tmp_path) -> None:
    with _client(conn, tmp_path) as client:
        cols = {c["name"] for c in client.get("/schema").json()["columns"]}
        assert cols == {"age", "sex"}


def test_budget_reports_hybrid_ledgers_and_derived_delta(conn, tmp_path) -> None:
    """The default deployment runs the hybrid rule and /budget surfaces both ledgers, the
    dataset-derived delta, and the rule-native affordability check."""
    with _client(conn, tmp_path, total_epsilon=5.0, per_query_epsilon=0.05) as client:
        b = client.get("/budget").json()
        assert b["rule"] == "hybrid-zcdp"
        # Tiny test dataset: 1/(30n) exceeds the cap, so delta is the 1e-6 floor.
        assert b["delta"] == pytest.approx(1e-6)
        assert {ledger["name"] for ledger in b["ledgers"]} == {"spent_epsilon", "spent_rho"}
        assert b["can_afford"] is True
        assert b["best_remaining_fraction"] == pytest.approx(1.0)


def test_pure_composition_is_selectable(conn, tmp_path) -> None:
    """Setting the composition to pure gives back the v1 single-ledger accounting."""
    with _client(conn, tmp_path, total_epsilon=5.0, composition="pure") as client:
        b = client.get("/budget").json()
        assert b["rule"] == "pure-eps"
        assert b["delta"] is None
        assert {ledger["name"] for ledger in b["ledgers"]} == {"spent_epsilon"}
