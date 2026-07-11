# Benchmark results — 2026-07-10

Setup: docker-compose deployment on localhost (macOS, colima), UCI Adult dataset
(32,561 rows), Python 3.13.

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
