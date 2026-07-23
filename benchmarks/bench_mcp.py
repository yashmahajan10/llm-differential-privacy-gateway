"""Benchmark the MCP querying path — the surface Claude Desktop actually drives.

Unlike the HTTP `/query` path (bench_pipeline.py / bench_live_api.py), the MCP path has
**no in-gateway LLM call**: the connecting agent is the intelligence, and each tool call
carries a structured, already-built query straight to the trusted pipeline. So an MCP
tool call's latency is the trusted pipeline (validate, budget charge, clamped DuckDB
aggregate, Laplace noise, audit append) plus result serialization — not the ~2 s the
HTTP path spends waiting on the compile call. This script measures that, two ways:

  1. Full FastMCP tool dispatch, in-process: `mcp.call_tool(name, args)` against the real
     server built by `mcp_server.server.create_server` — the same object `python -m
     mcp_server` runs over stdio. This is a real tool call minus only the stdio JSON-RPC
     framing (negligible and OS-dependent).
  2. The handler stages in isolation — `AnalyticsService.execute` and `serialize_result`
     — so the full number can be read as "engine work + serialization + a little dispatch".

Spends nothing real: no API key, the budget store is a temp file with an effectively
unlimited epsilon, the audit log is a temp file, and the identity is a throwaway. Run
from anywhere (needs data/adult.data — run scripts/fetch_data.py first):

    venv/bin/python benchmarks/bench_mcp.py
"""

from __future__ import annotations

import asyncio
import statistics
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.data import build_adult_policy
from datasets.ingest import load_dataset
from engine.ast import AvgQuery, CountQuery, HistogramQuery, SumQuery
from mcp_server.serialize import serialize_budget, serialize_result
from mcp_server.server import create_server
from service.analytics import AnalyticsService
from service.audit import JsonlAuditLog

IDENTITY = "bench-mcp"

# The querying tools as (label, tool name, call_tool arguments), mirroring what an agent
# sends. The filter arg shape (column/op/value) matches mcp_server.server._to_filters.
TOOL_CALLS = [
    ("count", "count", {}),
    ("count [filter]", "count", {"filters": [{"column": "sex", "op": "==", "value": "Female"}]}),
    ("sum", "sum", {"column": "capital_gain"}),
    ("average", "average", {"column": "hours_per_week"}),
    ("histogram", "histogram", {"group_by": "education"}),
    ("get_budget", "get_budget", {}),
]

# The same queries as built ASTs, for the handler-stage breakdown (what server._run runs).
ASTS = {
    "count": CountQuery(filters=()),
    "sum": SumQuery(column="capital_gain", filters=()),
    "avg": AvgQuery(column="hours_per_week", filters=()),
    "histogram": HistogramQuery(group_by="education", filters=()),
}


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def bench(label: str, fn, n: int = 200, warmup: int = 10) -> None:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    print(
        f"{label:<44} p50={statistics.median(times):7.2f}ms  "
        f"p95={_pct(times, 0.95):7.2f}ms  max={max(times):7.2f}ms  (n={n})"
    )


def main() -> None:
    # Real census policy, but with a large throwaway budget so the benchmark never refuses
    # (per_query_epsilon is left at the real 0.05; only the total is raised).
    policy = build_adult_policy()
    policy = replace(policy, budget=replace(policy.budget, total_epsilon=1e9))

    t0 = time.perf_counter()
    loaded = load_dataset(policy)
    conn = loaded.conn
    print(f"startup: load_dataset (CSV -> DuckDB)      {(time.perf_counter() - t0) * 1000:7.2f}ms")
    nrows = conn.execute("SELECT count(*) FROM data").fetchone()[0]
    print(f"rows loaded: {nrows}\n")

    tmp = Path(tempfile.mkdtemp())
    audit = JsonlAuditLog(str(tmp / "audit.log"))

    # The real server object Claude Desktop runs over stdio, built by the production factory.
    mcp = create_server(
        policy, conn, tmp / "server_budget.db",
        identity=IDENTITY, delta=loaded.delta, audit_log=audit,
    )

    # A standalone service with the identical config for the stage breakdown (create_server
    # builds one internally; this mirrors it so we can time execute/serialize directly).
    budget = policy.budget
    service = AnalyticsService(
        conn, policy.to_schema(), tmp / "service_budget.db",
        total_epsilon=budget.total_epsilon,
        per_query_epsilon=budget.per_query_epsilon,
        epoch=budget.epoch,
        composition=budget.composition,
        dataset_id=policy.dataset_id,
        delta=loaded.delta,
        validation_config=policy.limits,
        contribution_bound=policy.privacy_unit.contribution_bound(),
        audit_log=audit,
    )

    loop = asyncio.new_event_loop()

    def call(name: str, args: dict) -> None:
        loop.run_until_complete(mcp.call_tool(name, args))

    print("MCP tool call latency (full FastMCP dispatch, in-process; stdio framing excluded):")
    for label, tool, args in TOOL_CALLS:
        bench(f"  call_tool [{label}]", lambda tool=tool, args=args: call(tool, args))

    print("\nHandler stages in isolation (what each tool call runs below the transport):")
    for q in ["count", "sum", "avg", "histogram"]:
        bench(f"  service.execute [{q}]", lambda q=q: service.execute(ASTS[q], IDENTITY))

    # serialize_result on an already-produced result: the presentational work the MCP path
    # adds over the HTTP _serialize (chart specs + the server-computed honesty flags).
    scalar_res = service.execute(ASTS["count"], IDENTITY)
    hist_res = service.execute(ASTS["histogram"], IDENTITY)
    avg_res = service.execute(ASTS["avg"], IDENTITY)
    bench("  serialize_result [scalar]", lambda: serialize_result(scalar_res, ASTS["count"]))
    bench(
        "  serialize_result [avg + flags]",
        lambda: serialize_result(avg_res, ASTS["avg"], value_range=(0.0, 100.0)),
    )
    bench("  serialize_result [histogram]", lambda: serialize_result(hist_res, ASTS["histogram"]))
    bench(
        "  get_budget (report + serialize)",
        lambda: serialize_budget(service.budget_report(IDENTITY)),
    )

    loop.close()

    print(
        "\nContext: the HTTP /query path adds a single Claude compile call of ~1.9-3.3 s on "
        "top of this same pipeline (see the trusted-pipeline section of RESULTS.md). The MCP "
        "path has no such call, so these are the whole per-query latency an agent sees."
    )


if __name__ == "__main__":
    main()
