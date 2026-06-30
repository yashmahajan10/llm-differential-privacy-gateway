# Setup

Developer setup for the DP Analytics Gateway. Requires **Python 3.13**.

## 1. Create and activate a virtual environment

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

## 2. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs the engine/data and noise-math dependencies (`duckdb`, `numpy`,
`scipy`) and the test runner (`pytest`). The API (FastAPI) and UI (Streamlit)
dependencies are added when those phases begin.

## 3. Fetch the dataset

```bash
python scripts/fetch_data.py
```

Downloads the public **UCI Adult / Census Income** dataset into `data/`, which is
gitignored — the dataset is never committed. Re-running skips files already present.

## 4. Run the tests

```bash
pytest
```

`pytest` is configured (see `pytest.ini`) to discover tests under `tests/` and to
put the repo root on the import path, so the `engine`, `compiler`, etc. packages
import cleanly when you run it from the repo root.
