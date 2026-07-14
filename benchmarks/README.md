# Benchmarks

Manual performance tools for the gateway. They are deliberately **not** part of the
test suite: `pytest` never collects `bench_*.py` files, two of the scripts cost API
money, and one spends real privacy budget. Run them by hand when something touching
latency changes. Dated findings live in [RESULTS.md](RESULTS.md).

Three scripts split end-to-end latency along the trust boundary; a fourth compares
composition-rule capacity and is pure analysis (no latency, no data, no budget):

| Script | Measures | API key | Spends $ | Spends ε |
|---|---|---|---|---|
| `bench_pipeline.py` | Trusted pipeline only (stub compiler): validation, budget charge, clamped DuckDB aggregate, Laplace noise, per stage and per endpoint | no | no | no |
| `bench_compiler_models.py` | The untrusted compiler alone: latency + first-attempt compliance of candidate models/effort configs, judged by the real `Validator` | yes | yes | **no** (no engine, no budget store) |
| `bench_live_api.py` | Full `/query` round-trip against a running server, LLM included — what a user experiences | server's | yes | **yes** — on the identity you pass |
| `composition_comparison.py` | Queries admitted at a fixed (ε, δ) budget under pure, zCDP, and hybrid accounting; prints the capacity table and writes the docs figures. `--real-engine` also charges real COUNT queries end to end over the Adult data | no | no | no (temp store) |

## Running

```sh
# Trusted pipeline (needs data/adult.data — run scripts/fetch_data.py first)
venv/bin/python benchmarks/bench_pipeline.py

# Compiler model comparison (locally with a key, or inside the api container)
ANTHROPIC_API_KEY=... venv/bin/python benchmarks/bench_compiler_models.py
# or:
docker cp benchmarks/bench_compiler_models.py llm-dp-api-1:/app/benchmarks_tmp.py
docker exec llm-dp-api-1 python /app/benchmarks_tmp.py

# Live end-to-end (server must be up; ALWAYS use a throwaway identity)
venv/bin/python benchmarks/bench_live_api.py --identity bench-$(date +%s)

# Composition capacity comparison (no key, no budget; writes figures to out/)
venv/bin/python benchmarks/composition_comparison.py            # figures + table
venv/bin/python benchmarks/composition_comparison.py --real-engine   # also charge real queries
```

## Budget etiquette

Budget is keyed to (identity, epoch) and persisted — a benchmark run against the
`demo` identity permanently drains the demo's budget, which is why
`bench_live_api.py` refuses `--identity demo`. Throwaway identities cost nothing
but rows in the budget store.
