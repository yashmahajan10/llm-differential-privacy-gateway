> This file has three dated parts: the **HTTP trusted-pipeline latency** (2026-07-10) and
> **composition accounting** (2026-07-13) below, and the **MCP querying path** (2026-07-23)
> at the end. The HTTP numbers characterize the `/query` + LLM surface, where the single
> compile call dominates; the MCP surface — the one Claude Desktop drives, and now the
> primary one — has no in-gateway compile call and is measured separately.

# Benchmark results — 2026-07-10

Setup: docker-compose deployment on localhost (macOS, colima), UCI Adult dataset
(32,561 rows), Python 3.13. These numbers are the **HTTP `/query` + LLM** path.

## Headline

End-to-end `/query` latency is ~1.9–3.3 s, and >99.9% of it is the single Claude
compile call. The trusted pipeline — validation, budget charge, clamped DuckDB
aggregation over all rows, Laplace noise — takes 1–2 ms total. Latency work is
compiler work; nothing below the trust boundary is a bottleneck.

## Trusted pipeline (`bench_pipeline.py`, stub compiler)

Startup `load_census` (CSV → DuckDB): ~113 ms, paid once.

| Path | p50 | p95 |
|---|---:|---:|
| POST /query [count] | 1.04 ms | 1.34 ms |
| POST /query [sum] | 1.18 ms | 1.29 ms |
| POST /query [avg] (two DuckDB queries) | 1.73 ms | 2.00 ms |
| POST /query [histogram] | 1.43 ms | 1.71 ms |
| SQLite store open+charge+close | 0.26 ms | 0.33 ms |
| DuckDB clamped SUM alone | 0.31 ms | 0.34 ms |
| Laplace noise draw alone | ~0.005 ms | — |

## Compiler models (`bench_compiler_models.py`, 10-question battery)

Two full passes per config, four for Haiku. "Compliant" = validated with the
expected op on the first attempt, or refused when a refusal was expected. Every
config compiled every question correctly on the first attempt — the repair loop
never fired.

| Config | Compliance | p50 | Notes |
|---|---|---:|---|
| opus-4.8, default effort (old prod) | 20/20 | ~2.0–2.2 s | baseline |
| opus-4.8, effort=low (current prod) | 20/20 | ~1.9–2.0 s | ~10–15% faster, same model |
| sonnet-4.6, effort=low | 20/20 | ~2.0 s | heavy tail (outliers to 6.5 s), no win |
| haiku-4.5 | 40/40 | ~1.25–1.35 s | ~40% faster, 5× cheaper per token |

## Live end-to-end (`/query` over HTTP, LLM included)

- Before (opus-4.8, default effort): 1.9–3.3 s across 8 questions, mean ~2.4 s.
- After deploying effort=low: ~1.8–1.9 s warm. The first request after a
  container restart pays ~1 s extra for the cold connection to Anthropic.
- Refusals (named individual, unpublished column, row-level ask) resolve in one
  model call, 2.1–3.3 s, and spend no budget.

## Conclusions / open decisions

1. Applied: `effort=low` on the compile call (commit alongside these files).
2. Recommended, not applied: switch the compiler to `claude-haiku-4-5`
   (~1.3–1.5 s end-to-end expected). Flawless on this battery, and the
   architecture makes a weaker compiler safe by construction — worst case is a
   rejection or refusal, never a privacy leak. Held back only because the
   battery is 10 questions; worth a broader battery before switching. Needs
   `effort=None` (Haiku rejects the parameter).
3. Not worth doing: prompt caching (system prompt ~1K tokens, below the model's
   minimum cacheable prefix), streaming (single small JSON object), fast mode
   (output is ~50 tokens; latency is prefill-dominated), and any optimization
   of the trusted pipeline (four orders of magnitude below the LLM call).

---

# Composition accounting — 2026-07-13

Findings from `composition_comparison.py` for the v2 hybrid rule, plus a re-run of
`bench_pipeline.py` to confirm the two-ledger store schema did not regress the charge
path.

## Capacity at ε_total = 5.0, δ = 1e-6 (ρ_cap = 0.3853)

| per-query ε | k_pure (v1) | k_zcdp alone | k_hybrid |
|---:|---:|---:|---:|
| 0.25 | 20 | 12 | 20 |
| 0.10 | 50 | 77 | 77 |
| 0.05 | 100 | 308 | 308 |
| 0.025 | 200 | 1233 | 1233 |

The hybrid takes the max: at the 0.25 default the naive zCDP-only accounting would have
regressed to 12, but the hybrid holds at 20; at the v2 default ε_q = 0.05 it reaches 308
(3.1×). Break-even is ε_q ≈ 0.154. A stricter δ costs bulk capacity but never drops
below the pure floor: at ε_q = 0.05, capacity is 308 at δ = 1e-6 and 216 at δ = 1e-9.

## End-to-end over real data (`--real-engine`)

Charging real COUNT queries over the Adult data (n = 32,561) through the full Engine and
budget store under the hybrid rule: **answered 308, then refused — matching the predicted
capacity.** The enforced behaviour is not just an accountant unit result.

## Pipeline latency after the schema change (`bench_pipeline.py`)

No regression from the extra ledger column and rule tag. SQLite store open+charge+close
p50 0.27 ms; POST /query p50 1.0–1.7 ms; GET /budget 0.42 ms — unchanged from the
single-ledger baseline above.

---

# MCP querying path — 2026-07-23

The sections above measure the **HTTP `/query` + LLM** surface, where ~99.9% of latency is
the single Claude compile call. The MCP stdio server — the surface Claude Desktop drives,
and now the primary one — is different in kind: the connecting agent *is* the intelligence,
so each tool call carries an already-built structured query straight to the trusted
pipeline. **There is no in-gateway compile call.** A tool call's latency is therefore the
trusted pipeline (validate, budget charge, clamped DuckDB aggregate, Laplace noise, audit
append) plus result serialization — milliseconds, not seconds.

Measured with `bench_mcp.py`: the real `create_server` object (what `python -m mcp_server`
runs over stdio), driven in-process through `FastMCP.call_tool` over the full 32,561-row
Adult data, with a temp budget store, a throwaway identity, and no API key. n = 200 per row,
warmup 10; two runs agreed to within ~0.05 ms at p50. Startup `load_dataset` (CSV → DuckDB)
~158 ms, paid once.

## Full tool dispatch (`FastMCP.call_tool`, stdio JSON-RPC framing excluded)

| Tool call | p50 | p95 |
|---|---:|---:|
| count | 0.50 ms | 0.70 ms |
| count (one filter) | 0.73 ms | 1.10 ms |
| sum (capital_gain) | 1.06 ms | 1.36 ms |
| average (hours_per_week) | 1.12 ms | 1.41 ms |
| histogram (education, 16 bins) | 1.10 ms | 1.35 ms |
| get_budget | 0.13 ms | 0.15 ms |

## Where the time goes (handler stages)

| Stage | p50 |
|---|---:|
| `AnalyticsService.execute` [count] | 0.50 ms |
| `AnalyticsService.execute` [sum] | 1.07 ms |
| `AnalyticsService.execute` [avg] | 1.07 ms |
| `AnalyticsService.execute` [histogram] | 1.03 ms |
| `serialize_result` (chart spec + honesty flags) | < 0.01 ms |
| `get_budget` (report + serialize) | 0.09 ms |

The engine work dominates. `serialize_result` — the chart spec and the server-computed
honesty flags the MCP payload adds over the HTTP `_serialize` — is sub-microsecond, and
FastMCP dispatch adds only ~0.05–0.1 ms on top of `execute`. The audit-log append sits on
the `execute` path and is included in these numbers.

## Takeaway

An MCP tool call resolves in **~0.5–1.5 ms** (get_budget ~0.1 ms) against the full census
dataset — roughly **three orders of magnitude** below the HTTP + LLM path's ~1.9–3.3 s,
because the agent, not the gateway, does the language work. The trusted pipeline that
carries the privacy guarantee is identical on both surfaces; only the compile call differs.
