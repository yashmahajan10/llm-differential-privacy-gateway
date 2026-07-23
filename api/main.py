"""The FastAPI service: the HTTP front door over the trusted pipeline.

This layer is deliberately thin glue. The privacy properties live below it: the
validator decides what runs, the engine clamps/noises/charges, and the persisted
budget store enforces anti-reset. The pipeline itself lives in AnalyticsService
(transport-agnostic); this module adds nothing but transport - routing, status codes,
and JSON shaping - and never constructs SQL or touches epsilon.

This is a local, single-tenant demo transport. Identity comes from an IdentityResolver
(defaulting to the X-Identity header with the single-tenant demo identity). That header
is trivially spoofable and is an honest placeholder, not an authentication boundary: a
real deployment binds identity to a verified credential (an OAuth subject) — documented
future work. Budget is keyed to (identity, epoch, dataset_id) in the persistent store
either way, so for a fixed identity reconnecting or restarting never refreshes it.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import duckdb
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

from api import policy
from api.data import REPO_ROOT, load_census
from engine.ast import AvgQuery, CountQuery, HistogramQuery, Query, SumQuery
from engine.result import DPResult, HistogramResult, Refusal
from engine.schema import Schema
from identity.resolver import HeaderIdentity, IdentityResolver
from service.analytics import AnalyticsService
from validation.repair import Compiler, CompilerUnavailableError
from validation.result import Refused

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
    dataset_id: str | None = None,
    resolver: IdentityResolver | None = None,
) -> FastAPI:
    """App factory. The keyword seams exist so tests can inject a stub compiler, a
    temp budget file, a tiny dataset, and an identity resolver; the production path
    passes nothing.

    `delta` is normally derived from the served dataset's size at load time; passing it
    explicitly is a test/deployment override. `dataset_id` scopes the budget ledger to a
    dataset (None keeps the single-dataset legacy ledger)."""

    store_path = Path(store_path) if store_path else Path(
        os.environ.get("BUDGET_DB_PATH", DEFAULT_BUDGET_DB)
    )
    resolver = resolver if resolver is not None else HeaderIdentity(policy.DEFAULT_IDENTITY)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        active_conn = conn if conn is not None else load_census()
        active_compiler = compiler if compiler is not None else _build_compiler(schema)
        store_path.parent.mkdir(parents=True, exist_ok=True)
        app.state.service = AnalyticsService(
            active_conn,
            schema,
            store_path,
            compiler=active_compiler,
            total_epsilon=total_epsilon,
            per_query_epsilon=per_query_epsilon,
            epoch=epoch,
            composition=composition,
            dataset_id=dataset_id,
            delta=delta,
        )
        try:
            yield
        finally:
            # Close only a connection we opened; injected ones stay owned by the caller.
            if conn is None:
                active_conn.close()

    app = FastAPI(title="Noisegate (local demo)", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/schema")
    def published_schema() -> dict:
        report = app.state.service.schema_report()
        return {
            "columns": [
                {
                    "name": col.name,
                    "kind": col.kind,
                    "value_range": col.value_range,
                    "categories": col.categories,
                }
                for col in report.columns
            ]
        }

    @app.get("/budget")
    def budget(request: Request) -> dict:
        identity = resolver.resolve(request)
        view = app.state.service.budget_report(identity)
        report = view.report
        return {
            "identity": view.identity,
            "epoch": view.epoch,
            "total_epsilon": report.total_epsilon,
            # remaining_epsilon keeps its meaning: headline epsilon left under the better
            # of the valid bounds. The per-ledger fields and best_remaining_fraction drive
            # the ledger-native meter; can_afford answers "does one more query fit".
            "remaining_epsilon": report.remaining_epsilon,
            "per_query_epsilon": view.per_query_epsilon,
            "rule": report.rule,
            "delta": report.delta,
            "guarantee": report.guarantee,
            "ledgers": [
                {"name": v.name, "spent": v.spent, "cap": v.cap,
                 "remaining_fraction": v.remaining_fraction}
                for v in report.ledgers
            ],
            "best_remaining_fraction": report.best_remaining_fraction,
            "can_afford": view.can_afford,
        }

    @app.post("/query")
    def query(req: QueryRequest, request: Request) -> dict:
        service = app.state.service
        if service.compiler is None:
            raise HTTPException(
                status_code=503,
                detail="no LLM compiler configured — set ANTHROPIC_API_KEY",
            )
        identity = resolver.resolve(request)
        try:
            outcome = service.answer_nl(req.question, identity)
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
        return _serialize(outcome.result, outcome.query)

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
