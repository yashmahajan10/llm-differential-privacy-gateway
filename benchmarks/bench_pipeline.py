"""Benchmark the trusted pipeline in isolation — everything EXCEPT the LLM call.

Uses the real app factory, the real census data, and the real SQLite budget store,
with a stub compiler standing in for Claude. This isolates the latency of the code
that carries the privacy guarantee (validation, budget charge, clamped aggregation,
noise) from the latency of the untrusted compiler, which is measured separately by
bench_compiler_models.py and bench_live_api.py.

Spends nothing: no API key needed, and the budget store is a temp file with an
effectively unlimited epsilon. Run from anywhere:

    venv/bin/python benchmarks/bench_pipeline.py
"""

from __future__ import annotations

import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from api import policy
from api.data import load_census
from api.main import create_app
from engine.ast import AvgQuery, CountQuery, Filter, HistogramQuery, SumQuery


class StubCompiler:
    """Returns a canned AST per question keyword; no LLM involved."""

    ASTS = {
        "count": CountQuery(filters=(Filter("sex", "==", "Female"),)),
        "sum": SumQuery(column="capital_gain", filters=(Filter("income", "==", ">50K"),)),
        "avg": AvgQuery(column="hours_per_week", filters=(Filter("workclass", "==", "Private"),)),
        "histogram": HistogramQuery(group_by="education", filters=()),
    }

    def compile(self, question, feedback):
        return self.ASTS[question]


def _pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p))]


def bench(label: str, fn, n: int = 100, warmup: int = 5) -> None:
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    print(
        f"{label:<42} p50={statistics.median(times):7.2f}ms  "
        f"p95={_pct(times, 0.95):7.2f}ms  max={max(times):7.2f}ms  (n={n})"
    )


def main() -> None:
    t0 = time.perf_counter()
    conn = load_census()
    print(f"startup: load_census (CSV -> DuckDB)     {(time.perf_counter() - t0) * 1000:7.2f}ms")
    nrows = conn.execute("SELECT count(*) FROM data").fetchone()[0]
    print(f"rows loaded: {nrows}\n")

    tmp = tempfile.mkdtemp()
    store_file = Path(tmp) / "budget.db"
    app = create_app(
        conn=conn,
        store_path=store_file,
        compiler=StubCompiler(),
        total_epsilon=1e9,  # the benchmark must never exhaust its (throwaway) budget
    )

    with TestClient(app) as client:
        print("End-to-end /query latency, LLM excluded (stub compiler):")
        for q in ["count", "sum", "avg", "histogram"]:
            bench(f"  POST /query [{q}]", lambda q=q: client.post("/query", json={"question": q}))
        bench("  GET /budget", lambda: client.get("/budget"))
        bench("  GET /schema", lambda: client.get("/schema"))

        print("\nPipeline stages in isolation:")
        from engine.accountant import BudgetAccountant
        from engine.budget_store import SQLiteBudgetStore
        from engine.engine import Engine
        from engine.mechanism import LaplaceMechanism
        from validation.repair import repair_loop
        from validation.validator import Validator

        validator = Validator(policy.ADULT_SCHEMA)
        stub = StubCompiler()

        bench("  repair_loop + validate (no LLM)", lambda: repair_loop(stub, validator, "avg"))

        def store_roundtrip():
            s = SQLiteBudgetStore(store_file)
            BudgetAccountant(store=s, identity="bench", epoch="v1", total_epsilon=1e9).charge(0.25)
            s.close()

        bench("  SQLite store open+charge+close", store_roundtrip)

        def engine_answer(ast):
            s = SQLiteBudgetStore(store_file)
            acct = BudgetAccountant(store=s, identity="bench", epoch="v1", total_epsilon=1e9)
            Engine(conn.cursor(), policy.ADULT_SCHEMA, acct).answer(ast, 0.25)
            s.close()

        for q in ["count", "sum", "avg", "histogram"]:
            bench(f"  Engine.answer [{q}] (incl. store)", lambda q=q: engine_answer(StubCompiler.ASTS[q]))

        cur = conn.cursor()
        bench(
            "  DuckDB clamped SUM alone",
            lambda: cur.execute(
                "SELECT sum(least(greatest(capital_gain, 0), 100000)) FROM data WHERE income = ?",
                [">50K"],
            ).fetchone(),
        )
        mech = LaplaceMechanism()
        bench("  Laplace noise draw alone", lambda: mech.add_noise(100.0, 1.0, 0.25), n=1000)


if __name__ == "__main__":
    main()
