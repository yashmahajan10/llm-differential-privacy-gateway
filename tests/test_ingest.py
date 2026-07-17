"""Ingestion guarantees for load_dataset (MCP_DESIGN.md section 3.C).

Allowlist-by-default applied to *ingestion*: a source whose declared format is not on the
native reader allowlist (CSV, Parquet, DuckDB, SQLite) must be refused at load, never
sniffed into a reader as a guess. This is the same fail-closed posture the validator takes
toward unpublished columns, one layer earlier — at the point data enters the system.

Written red-first: this pins the refusal before the allowlisted loader exists. The trap is
a file that is *really* CSV but declares an unlisted format; a loader that sniffs would load
it happily, so a passing test proves the format is honored as policy, not guessed from bytes.
"""

from __future__ import annotations

import pytest

from datasets.ingest import UnsupportedFormatError, load_dataset
from datasets.loader import load_policy


def _policy(path, fmt: str):
    """A minimal, lint-clean row-unit policy over one numeric column, at the given source."""
    return load_policy(
        {
            "dataset_id": "ingest-test",
            "source": {"path": str(path), "format": fmt},
            "privacy_unit": {"kind": "row"},
            "columns": {"age": {"publish": True, "kind": "numeric", "range": [0, 120]}},
            "budget": {"total_epsilon": 1.0, "per_query_epsilon": 0.1},
        }
    )


def test_unlisted_format_refused_at_load(tmp_path):
    # The file is valid CSV, but the policy declares an unlisted format. A loader that
    # sniffed content would read it anyway; the guarantee is that the declared format is
    # checked against the allowlist and an unlisted one is refused, not guessed.
    data = tmp_path / "data.xlsx"
    data.write_text("age\n1\n2\n")
    policy = _policy(data, "xlsx")
    with pytest.raises(UnsupportedFormatError):
        load_dataset(policy)
