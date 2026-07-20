"""Append-only audit log of every answered DP release.

Written by AnalyticsService, below the trust boundary, so it records what actually ran
and was charged - the validated AST and the epsilon the accountant deducted - rather than
what a transport was asked for. A rejected query never reaches the log (nothing ran); a
budget refusal releases nothing and is not recorded as an answered release. The charged
epsilon and remaining budget are read straight off the engine result, so the trail cannot
drift from what the accountant actually did.

What a record deliberately does NOT contain: any raw data value. The only query-derived
content is the validated AST itself - the op, the column or group_by, and the agent's own
filter predicates, which are the querier's input, never a cell read from the dataset. The
answer values (the noisy counts and sums) are omitted too: the trail records that a
release happened and what it cost, not the released figures.

Append-only in practice: each record is one JSON line written in append mode and the file
handle is closed per write. On POSIX, O_APPEND makes the offset update atomic, so
concurrent writes from FastAPI's request threadpool do not interleave, and the file is
never rewritten in place.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from engine.ast import AvgQuery, CountQuery, HistogramQuery, Query, SumQuery


@dataclass(frozen=True)
class AuditRecord:
    """One answered DP release. `query` is the validated AST as a plain dict (op plus the
    querier's own column/filters); `epsilon_charged` and `remaining_epsilon` are echoed
    from the engine result, so they are what the accountant actually deducted and left."""

    timestamp: str
    identity: str
    epoch: str
    dataset_id: str | None
    query: dict
    epsilon_charged: float
    remaining_epsilon: float


class AuditLog(Protocol):
    """A sink for answered-release records. The service holds one and calls record() once
    per answered query; a deployment with no audit requirement passes None instead."""

    def record(self, record: AuditRecord) -> None: ...


def query_to_dict(query: Query) -> dict:
    """The validated AST as a plain dict, with an explicit `op` discriminator. Kept local
    to the service layer (rather than reusing the MCP wire serializer) so the audit trail
    never depends on a transport module - it records the query, not a wire shape."""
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


class JsonlAuditLog:
    """Append-only JSON-lines audit log on the local filesystem. One record per line."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, record: AuditRecord) -> None:
        line = json.dumps(asdict(record), separators=(",", ":"), sort_keys=True)
        # Open-append-close per write: O_APPEND keeps concurrent writes from interleaving,
        # and the file is only ever grown, never rewritten.
        with open(self._path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")


def new_record(
    *,
    identity: str,
    epoch: str,
    dataset_id: str | None,
    query: Query,
    epsilon_charged: float,
    remaining_epsilon: float,
) -> AuditRecord:
    """Build a record, stamping it with the current UTC time. The service calls this after
    the engine answers, passing the result's own epsilon_spent / remaining_budget."""
    return AuditRecord(
        timestamp=datetime.now(timezone.utc).isoformat(),
        identity=identity,
        epoch=epoch,
        dataset_id=dataset_id,
        query=query_to_dict(query),
        epsilon_charged=epsilon_charged,
        remaining_epsilon=remaining_epsilon,
    )
