"""Result and budget serialization for the MCP surface.

The dict shapes mirror `api/main.py` (`_serialize`, `_describe_query`, the `/budget`
handler) byte for byte, so a result means the same thing on every transport. Every
answer echoes the AST that produced it (auditability) and carries `remaining_epsilon`,
so an agent can self-throttle without a separate budget call.
"""

from __future__ import annotations

from dataclasses import asdict

from engine.ast import AvgQuery, CountQuery, HistogramQuery, Query, SumQuery
from engine.result import DPResult, HistogramResult, Refusal
from service.analytics import BudgetReportView, SchemaReport


def describe_query(query: Query) -> dict:
    """The validated AST, echoed back so every answer is auditable."""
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


def serialize_result(result: DPResult | HistogramResult | Refusal, query: Query) -> dict:
    match result:
        case Refusal():
            # A refusal is a first-class result, not an error: the budget refused the
            # charge and nothing was released. Returning it as a normal payload (rather
            # than a tool error) tells the agent this is a policy outcome to respect,
            # not a transient failure to retry.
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
                "query": describe_query(query),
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
                "query": describe_query(query),
            }


def serialize_schema(report: SchemaReport) -> dict:
    """The published columns, same shape as the FastAPI `GET /schema` handler. This is
    the owner's policy, not derived from data: only these columns are queryable at all."""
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


def serialize_budget(view: BudgetReportView) -> dict:
    """The same dict the FastAPI `/budget` handler returns."""
    report = view.report
    return {
        "identity": view.identity,
        "epoch": view.epoch,
        "total_epsilon": report.total_epsilon,
        "remaining_epsilon": report.remaining_epsilon,
        "per_query_epsilon": view.per_query_epsilon,
        "rule": report.rule,
        "delta": report.delta,
        "guarantee": report.guarantee,
        "ledgers": [
            {
                "name": v.name,
                "spent": v.spent,
                "cap": v.cap,
                "remaining_fraction": v.remaining_fraction,
            }
            for v in report.ledgers
        ],
        "best_remaining_fraction": report.best_remaining_fraction,
        "can_afford": view.can_afford,
    }
