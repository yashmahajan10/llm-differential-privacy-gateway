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

import duckdb
import pytest

from api.policy import derive_delta
from datasets.ingest import UnsupportedFormatError, load_dataset
from datasets.loader import PolicyError, load_policy
from tests.sample_datasets import (
    SAMPLE_FORMATS,
    SAMPLE_ROWS,
    sample_policy,
)


def _policy(path, fmt: str, **overrides):
    """A minimal, lint-clean row-unit policy over one numeric and one categorical column at
    the given source. `overrides` splice into the policy dict (e.g. columns, budget, source)."""
    doc = {
        "dataset_id": "ingest-test",
        "source": {"path": str(path), "format": fmt},
        "privacy_unit": {"kind": "row"},
        "columns": {
            "age": {"publish": True, "kind": "numeric", "range": [0, 120]},
            "region": {"publish": True, "kind": "categorical"},
        },
        "budget": {"total_epsilon": 1.0, "per_query_epsilon": 0.1},
    }
    doc.update(overrides)
    return load_policy(doc)


def _write_parquet(path, rows: list[tuple]) -> None:
    con = duckdb.connect()
    con.execute("CREATE TABLE t (age INTEGER, region VARCHAR)")
    con.executemany("INSERT INTO t VALUES (?, ?)", rows)
    con.execute(f"COPY t TO '{path}' (FORMAT parquet)")
    con.close()


# --- the allowlist gate (fail closed, never sniff) -----------------------------------


def test_unlisted_format_refused_at_load(tmp_path):
    # The file is valid CSV, but the policy declares an unlisted format. A loader that
    # sniffed content would read it anyway; the guarantee is that the declared format is
    # checked against the allowlist and an unlisted one is refused, not guessed.
    data = tmp_path / "data.xlsx"
    data.write_text("age\n1\n2\n")
    policy = _policy(data, "xlsx")
    with pytest.raises(UnsupportedFormatError):
        load_dataset(policy)


# --- a self-describing format loads, and delta comes from the row count ---------------


def test_parquet_loads_and_delta_from_row_count(tmp_path):
    src = tmp_path / "d.parquet"
    _write_parquet(src, [(30, "N"), (40, "S"), (50, "E")])
    loaded = load_dataset(_policy(src, "parquet"))
    assert loaded.row_count == 3
    assert loaded.conn.execute("SELECT COUNT(*) FROM data").fetchone()[0] == 3
    # delta is derived from the loaded count via the shared helper, not hardcoded.
    assert loaded.delta == derive_delta(3)


def test_delta_override_only_lowers(tmp_path):
    src = tmp_path / "d.parquet"
    _write_parquet(src, [(30, "N"), (40, "S"), (50, "E")])
    floor = derive_delta(3)
    # An override below the size-derived floor is used; one above it is ignored (min).
    lower = load_dataset(_policy(src, "parquet", budget={
        "total_epsilon": 1.0, "per_query_epsilon": 0.1, "delta_override": floor / 10}))
    higher = load_dataset(_policy(src, "parquet", budget={
        "total_epsilon": 1.0, "per_query_epsilon": 0.1, "delta_override": min(floor * 10, 0.9)}))
    assert lower.delta == floor / 10
    assert higher.delta == floor


# --- CSV read options: headerless names + whitespace trimming -------------------------


def test_headerless_csv_names_and_trims(tmp_path):
    # No header row; string values padded with a leading space (like the Adult raw file).
    src = tmp_path / "d.csv"
    src.write_text("30, N\n40, S\n40, N\n")
    policy = _policy(src, "csv", source={
        "path": str(src), "format": "csv",
        "csv": {"header": False, "names": ["age", "region"], "trim_strings": True}})
    loaded = load_dataset(policy)
    regions = {r[0] for r in loaded.conn.execute("SELECT region FROM data").fetchall()}
    assert regions == {"N", "S"}  # trimmed to match a declared category domain
    assert loaded.row_count == 3


# --- re-lint against the loaded structure: fail closed (section 3.C step 2) ------------


def test_missing_published_column_refused_at_load(tmp_path):
    src = tmp_path / "d.parquet"
    _write_parquet(src, [(30, "N")])
    # Publish a column the source does not have; the linter must refuse at load.
    policy = _policy(src, "parquet", columns={
        "age": {"publish": True, "kind": "numeric", "range": [0, 120]},
        "ghost": {"publish": True, "kind": "numeric", "range": [0, 1]}})
    with pytest.raises(PolicyError, match="ghost"):
        load_dataset(policy)


def test_dtype_kind_mismatch_refused_at_load(tmp_path):
    src = tmp_path / "d.parquet"
    _write_parquet(src, [(30, "N")])
    # `region` is VARCHAR in the source but declared numeric; the kind/dtype check refuses.
    policy = _policy(src, "parquet", columns={
        "age": {"publish": True, "kind": "numeric", "range": [0, 120]},
        "region": {"publish": True, "kind": "numeric", "range": [0, 10]}})
    with pytest.raises(PolicyError, match="region"):
        load_dataset(policy)


# --- every native format loads through the same path (shared sample fixtures) ---------


@pytest.mark.parametrize("fmt", SAMPLE_FORMATS)
def test_load_dataset_over_each_native_format(sample_dataset_files, fmt):
    # Exercises CSV, Parquet, DuckDB, and SQLite readers uniformly, including the two
    # database-file paths that had no fixture data before.
    loaded = load_dataset(sample_policy(sample_dataset_files[fmt], fmt))
    assert loaded.row_count == len(SAMPLE_ROWS)
    assert loaded.delta == derive_delta(loaded.row_count)  # delta from the loaded count
    assert loaded.conn.execute("SELECT COUNT(*) FROM data").fetchone()[0] == len(SAMPLE_ROWS)
    # A summable column still works end to end over the loaded table.
    assert loaded.conn.execute("SELECT SUM(salary) FROM data").fetchone()[0] == sum(
        r[3] for r in SAMPLE_ROWS
    )


def test_all_native_formats_yield_identical_data(sample_dataset_files):
    # The DuckDB/SQLite readers must agree with the trusted CSV/Parquet paths byte for byte
    # on the loaded rows; this is the cross-format regression future PRs run against.
    def rows(fmt):
        loaded = load_dataset(sample_policy(sample_dataset_files[fmt], fmt))
        return loaded.conn.execute(
            "SELECT person_id, age, department, salary FROM data ORDER BY person_id"
        ).fetchall()

    reference = rows("csv")
    assert reference == [tuple(r) for r in SAMPLE_ROWS]
    for fmt in SAMPLE_FORMATS:
        assert rows(fmt) == reference, f"{fmt} reader disagrees with the csv path"


def test_db_source_reads_the_declared_table_name(tmp_path):
    # A DuckDB/SQLite source reads the policy's `table`, not a hardcoded name. Lock that
    # wiring with a non-default source table.
    import duckdb

    src = tmp_path / "named.duckdb"
    con = duckdb.connect(str(src))
    con.execute("CREATE TABLE records AS SELECT 40 AS age, 'eng' AS department")
    con.close()
    policy = load_policy({
        "dataset_id": "named",
        "source": {"path": str(src), "format": "duckdb", "table": "records"},
        "privacy_unit": {"kind": "row"},
        "columns": {
            "age": {"publish": True, "kind": "numeric", "range": [0, 120]},
            "department": {"publish": True, "kind": "categorical"},
        },
        "budget": {"total_epsilon": 1.0, "per_query_epsilon": 0.1},
    })
    loaded = load_dataset(policy)
    assert loaded.conn.execute("SELECT COUNT(*) FROM records").fetchone()[0] == 1


# --- entity contribution bounding (the ingestion cap) --------------------------------
#
# _cap_entity_contributions is the truncation T behind the entity-unit guarantee. Until
# the linter accepts entity policies it is unreachable through load_dataset, so it is
# pinned directly here: it is guarantee-critical and gets its own tests regardless.


def _entity_table(conn, counts: dict[int, int]) -> None:
    """A `data` table where entity `cid` owns `counts[cid]` rows, each row distinguishable
    by a `seq` column so truncation has real ties to break and rows to drop."""
    conn.execute("CREATE TABLE data (customer_id INTEGER, seq INTEGER, plan TEXT)")
    rows = [
        (cid, seq, "premium" if seq % 2 == 0 else "basic")
        for cid, n in counts.items()
        for seq in range(n)
    ]
    conn.executemany("INSERT INTO data VALUES (?, ?, ?)", rows)


def test_cap_truncates_over_limit_entities_and_keeps_the_rest():
    from datasets.ingest import _cap_entity_contributions

    conn = duckdb.connect(":memory:")
    counts = {1: 10, 2: 5, 3: 1}  # over, exactly at, under the k = 5 cap
    _entity_table(conn, counts)
    _cap_entity_contributions(conn, "data", "customer_id", k=5)

    per_entity = dict(
        conn.execute("SELECT customer_id, COUNT(*) FROM data GROUP BY customer_id").fetchall()
    )
    assert per_entity == {1: 5, 2: 5, 3: 1}  # min(count, k) per entity
    total = conn.execute("SELECT COUNT(*) FROM data").fetchone()[0]
    assert total == sum(min(n, 5) for n in counts.values())


def test_cap_is_deterministic_across_reingestion():
    # Re-truncating the same source must yield the identical surviving rows: reloading
    # gives an attacker no fresh sample of which of a person's rows survive.
    from datasets.ingest import _cap_entity_contributions

    def capped_rows():
        conn = duckdb.connect(":memory:")
        _entity_table(conn, {1: 10, 2: 8})
        _cap_entity_contributions(conn, "data", "customer_id", k=3)
        return conn.execute("SELECT * FROM data ORDER BY customer_id, seq").fetchall()

    assert capped_rows() == capped_rows()


def test_cap_preserves_schema_and_column_order():
    # The cap swaps the table via a temp-and-rename; the rebuilt table must keep the same
    # columns in the same order, so downstream schema/queries are unaffected.
    from datasets.ingest import _cap_entity_contributions

    conn = duckdb.connect(":memory:")
    _entity_table(conn, {1: 6})
    before = conn.execute("DESCRIBE data").fetchall()
    _cap_entity_contributions(conn, "data", "customer_id", k=2)
    after = conn.execute("DESCRIBE data").fetchall()
    assert [(r[0], r[1]) for r in after] == [(r[0], r[1]) for r in before]
