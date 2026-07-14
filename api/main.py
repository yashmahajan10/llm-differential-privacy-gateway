"""The FastAPI service: the HTTP front door over the trusted pipeline.

This layer is deliberately thin glue. The privacy properties live below it: the
validator decides what runs, the engine clamps/noises/charges, and the persisted
budget store enforces anti-reset. The API adds nothing but transport — it never
constructs SQL, never touches epsilon beyond passing the policy constant, and treats
the compiler's output as untrusted input to the validation layer like any other.

Identity comes from the X-Identity header (defaulting to the single-tenant demo
identity). That is an honest simplification for a demo: real deployments would bind
identity to authenticated credentials. Budget is keyed to (identity, epoch) in the
persistent store either way, so reconnecting or restarting never refreshes it.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import duckdb
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from api import policy
from api.data import REPO_ROOT, load_census
from engine.accountant import BudgetAccountant
from engine.ast import AvgQuery, CountQuery, HistogramQuery, Query, SumQuery
from engine.budget_store import SQLiteBudgetStore
from engine.engine import Engine
from engine.result import DPResult, HistogramResult, Refusal
from engine.schema import Schema
from validation.repair import Compiler, CompilerUnavailableError, repair_loop
from validation.result import Refused
from validation.validator import Validator

DEFAULT_BUDGET_DB = REPO_ROOT / "data" / "budget.db"


class QueryRequest(BaseModel):
    question: str


def _build_compiler(schema: Schema) -> Compiler | None:
    """The untrusted NL->AST compiler; None when no API key is configured."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    from compiler.claude_compiler import ClaudeCompiler

    return ClaudeCompiler(schema)


def create_app(
    conn: duckdb.DuckDBPyConnection | None = None,
    store_path: str | Path | None = None,
    compiler: Compiler | None = None,
    schema: Schema = policy.ADULT_SCHEMA,
    total_epsilon: float = policy.TOTAL_EPSILON,
    per_query_epsilon: float = policy.PER_QUERY_EPSILON,
    epoch: str = policy.EPOCH,
    composition: str = policy.COMPOSITION,
    delta: float | None = None,
) -> FastAPI:
    """App factory. The keyword seams exist so tests can inject a stub compiler, a
    temp budget file, and a tiny dataset; the production path passes nothing.

    `delta` is normally derived from the served dataset's size at load time; passing it
    explicitly is a test/deployment override."""

    store_path = Path(store_path) if store_path else Path(
        os.environ.get("BUDGET_DB_PATH", DEFAULT_BUDGET_DB)
    )
    validator = Validator(schema)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.conn = conn if conn is not None else load_census()
        app.state.compiler = compiler if compiler is not None else _build_compiler(schema)
        # delta is derived from the served dataset's size (see policy.derive_delta) so it
        # stays far below 1/n; an explicit delta overrides that derivation.
        if delta is not None:
            app.state.delta = delta
        else:
            n = app.state.conn.execute("SELECT COUNT(*) FROM data").fetchone()[0]
            app.state.delta = policy.derive_delta(n)
        store_path.parent.mkdir(parents=True, exist_ok=True)
        yield
        if conn is None:  # close only a connection we opened; injected ones stay owned by the caller
            app.state.conn.close()

    app = FastAPI(title="DP Analytics Gateway", lifespan=lifespan)

    def _accountant(identity: str, store: SQLiteBudgetStore) -> BudgetAccountant:
        return BudgetAccountant(
            store=store,
            identity=identity,
            epoch=epoch,
            total_epsilon=total_epsilon,
            delta=app.state.delta,
            rule=policy.build_rule(composition),
        )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/schema")
    def published_schema() -> dict:
        return {
            "columns": [
                {
                    "name": spec.name,
                    "kind": spec.kind,
                    "value_range": spec.value_range,
                    "categories": spec.categories,
                }
                for spec in schema.columns.values()
            ]
        }

    @app.get("/budget")
    def budget(x_identity: str = Header(default=policy.DEFAULT_IDENTITY)) -> dict:
        # A store per request: SQLite serializes concurrent charges on the file, and
        # sqlite3 connections must stay on the thread that created them.
        store = SQLiteBudgetStore(store_path)
        try:
            acct = _accountant(x_identity, store)
            report = acct.report()
            can_afford = acct.can_afford(per_query_epsilon)
        finally:
            store.close()
        return {
            "identity": x_identity,
            "epoch": epoch,
            "total_epsilon": total_epsilon,
            # remaining_epsilon keeps its meaning: headline epsilon left under the better
            # of the valid bounds. The per-ledger fields and best_remaining_fraction drive
            # the ledger-native meter; can_afford answers "does one more query fit".
            "remaining_epsilon": report.remaining_epsilon,
            "per_query_epsilon": per_query_epsilon,
            "rule": report.rule,
            "delta": report.delta,
            "guarantee": report.guarantee,
            "ledgers": [
                {"name": v.name, "spent": v.spent, "cap": v.cap,
                 "remaining_fraction": v.remaining_fraction}
                for v in report.ledgers
            ],
            "best_remaining_fraction": report.best_remaining_fraction,
            "can_afford": can_afford,
        }

    @app.post("/query")
    def query(
        req: QueryRequest, x_identity: str = Header(default=policy.DEFAULT_IDENTITY)
    ) -> dict:
        if app.state.compiler is None:
            raise HTTPException(
                status_code=503,
                detail="no LLM compiler configured — set ANTHROPIC_API_KEY",
            )
        try:
            outcome = repair_loop(app.state.compiler, validator, req.question)
        except CompilerUnavailableError as exc:
            # Infrastructure failure (billing, network, LLM outage) — not a policy
            # refusal. Same 503 shape as the missing-key case; no budget was spent.
            raise HTTPException(
                status_code=503, detail=f"LLM compiler unavailable: {exc}"
            ) from exc
        if isinstance(outcome, Refused):
            return {
                "kind": "refusal",
                "reason": outcome.reason,
                "rule": outcome.rule.value if outcome.rule else None,
            }

        store = SQLiteBudgetStore(store_path)
        try:
            engine = Engine(
                # A cursor per request: DuckDB connections are not safe for
                # concurrent use across threads; cursors share the loaded table.
                app.state.conn.cursor(),
                schema,
                _accountant(x_identity, store),
            )
            result = engine.answer(outcome.query, per_query_epsilon)
        finally:
            store.close()
        return _serialize(result, outcome.query)

    return app


def _describe_query(query: Query) -> dict:
    """The compiled, validated AST, echoed back so every answer is auditable."""
    filters = [asdict(f) for f in query.filters]
    match query:
        case CountQuery():
            return {"op": "count", "filters": filters}
        case SumQuery(column=col):
            return {"op": "sum", "column": col, "filters": filters}
        case AvgQuery(column=col):
            return {"op": "avg", "column": col, "filters": filters}
        case HistogramQuery(group_by=col):
            return {"op": "histogram", "group_by": col, "filters": filters}


def _serialize(result: DPResult | HistogramResult | Refusal, query: Query) -> dict:
    match result:
        case Refusal():
            return {
                "kind": "refusal",
                "reason": result.reason,
                "remaining_epsilon": result.remaining_budget,
            }
        case DPResult():
            return {
                "kind": "scalar",
                "value": result.value,
                "margin": result.margin,
                "confidence": result.confidence,
                "epsilon_spent": result.epsilon_spent,
                "remaining_epsilon": result.remaining_budget,
                "query": _describe_query(query),
            }
        case HistogramResult():
            return {
                "kind": "histogram",
                "bins": [
                    {"key": b.key, "value": b.value, "margin": b.margin}
                    for b in result.bins
                ],
                "confidence": result.confidence,
                "epsilon_spent": result.epsilon_spent,
                "remaining_epsilon": result.remaining_budget,
                "query": _describe_query(query),
            }


app = create_app()
