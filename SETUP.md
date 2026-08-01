# Setup

Developer setup for Noisegate (the differential-privacy analytics gateway). Requires **Python 3.13**.

## 1. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

## 2. Install dependencies

```bash
pip install --upgrade pip
pip install -e ".[dev]"
```

This installs the project in editable mode from `pyproject.toml`: the
engine/data and noise-math dependencies (`duckdb`, `numpy`, `scipy`), the LLM
compiler client (`anthropic`), the service/UI stack (`fastapi`, `uvicorn`,
`streamlit`), and the dev extras (`pytest`, `ruff`, `httpx`, and `opendp`, which
is the reference for the DESIGN.md section 6.3 cross-check and never a runtime
dependency). The Docker image
installs from `requirements.txt`, which pins the runtime dependencies.

## 3. Fetch the dataset

```bash
python scripts/fetch_data.py
```

Downloads the public **UCI Adult / Census Income** dataset into `data/`, which is
gitignored; the dataset is never committed. Re-running skips files already present.

## 4. Run the tests

```bash
pytest
```

`pytest` is configured (see `pytest.ini`) to discover tests under `tests/` and to
put the repo root on the import path, so the `engine`, `compiler`, etc. packages
import cleanly when you run it from the repo root.

The census-backed end-to-end tests skip if the dataset has not been fetched. CI
sets `REQUIRE_CENSUS=1` (see `.github/workflows/ci.yml`) to turn that skip into a
failure, so the privacy-guarantee tests can never silently not run. No
`ANTHROPIC_API_KEY` is needed for the tests; the compiler tests run against an
offline stub.

## 5. Run the service locally

```bash
export ANTHROPIC_API_KEY=...          # needed only for the NL→query compiler
uvicorn api.main:app --port 8000      # the API
streamlit run ui/app.py               # the UI, in a second terminal → http://localhost:8501
```

Without the key, the API serves `/health`, `/schema`, and `/budget`, and `/query`
returns 503, since the trusted layers below the compiler need no LLM.

Budget is persisted to `data/budget.db` (override with `BUDGET_DB_PATH`), keyed to
(identity, epoch). Restarting the API does **not** reset spent budget; to grant a
fresh budget deliberately, bump `DP_EPOCH`. Total and per-query ε come from
`DP_TOTAL_EPSILON` / `DP_PER_QUERY_EPSILON` (defaults: 5.0 and 0.05).

Composition is selected by `DP_COMPOSITION` (default `hybrid`, the min-of-pure-ε-and-zCDP
accounting; set `pure` for the sequential-composition v1 accounting). Under the hybrid
rule the guarantee is (ε, δ), where δ is derived from the dataset size at load as
`min(1e-6, 1/(30n))`; an optional `DP_DELTA` may only *lower* it. A pre-existing
`budget.db` from the single-ledger schema is migrated in place on first open, preserving
spent budget.

## 6. Or run everything with Docker

```bash
export ANTHROPIC_API_KEY=...
docker compose up                     # API on :8000, UI on :8501
```

The compose file fetches the dataset on first start and keeps it, together with
the budget store, on a named volume, so budgets survive container restarts too.
