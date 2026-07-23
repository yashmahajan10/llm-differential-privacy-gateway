"""Identifier-quoting regression for the executor's string-built SQL.

Once column and table names come from owner-authored policy instead of the trusted
hardcoded schema, they are attacker-shaped input to the string-built SQL in the executor.
These tests pin that no identifier reaches SQL un-quoted: an awkward table/column name
(spaces, an embedded double-quote, a DROP payload as its literal name) cannot break out,
crafted filter values stay bound as parameters, and results on a normal dataset are
byte-identical to hand-written plain-name SQL.
"""

from __future__ import annotations

import duckdb
import pytest

from engine import executor
from engine.ast import Filter
from engine.schema import ColumnSpec, Schema

# Awkward identifiers: a space, an embedded double-quote, and a DROP payload as the
# literal name. Un-quoted, any of these is a syntax error or an injection; quoted, each
# is a single harmless identifier.
TABLE_NAME = 'weird tbl"x'
NUM_COL = 'amt"; DROP TABLE data; --'
CAT_COL = 'grp" x'


def _q(name: str) -> str:
    """Local identifier quoter used only to build the test fixture, independent of the
    code under test."""
    return '"' + name.replace('"', '""') + '"'


@pytest.fixture
def awkward_conn() -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect()
    conn.execute(f"CREATE TABLE {_q(TABLE_NAME)} ({_q(NUM_COL)} INTEGER, {_q(CAT_COL)} VARCHAR)")
    # Values chosen so clamping to [0, 100] is observable: 5 -> 5, 500 -> 100, -3 -> 0.
    rows = [(5, "A"), (500, "A"), (-3, "B"), (50, "B"), (50, "A")]
    conn.executemany(
        f"INSERT INTO {_q(TABLE_NAME)} VALUES (?, ?)", rows
    )
    return conn


AWKWARD_SCHEMA = Schema(
    columns={
        NUM_COL: ColumnSpec(NUM_COL, "numeric", value_range=(0.0, 100.0)),
        CAT_COL: ColumnSpec(CAT_COL, "categorical", categories=("A", "B")),
    }
)


def _table_exists(conn: duckdb.DuckDBPyConnection) -> bool:
    n = conn.execute(
        f"SELECT COUNT(*) FROM {_q(TABLE_NAME)}"
    ).fetchone()[0]
    return n == 5


def test_awkward_column_and_table_names_do_not_break_out(awkward_conn) -> None:
    # COUNT with a filter on the awkward categorical column.
    c = executor.true_count(
        awkward_conn, (Filter(CAT_COL, "==", "A"),), AWKWARD_SCHEMA, table=TABLE_NAME
    )
    assert c == 3.0

    # SUM over the awkward numeric column whose *name* is a DROP payload; clamped to
    # [0, 100]: 5 + 100 + 0 + 50 + 50 = 205.
    s = executor.true_sum(
        awkward_conn, NUM_COL, 0.0, 100.0, (), AWKWARD_SCHEMA, table=TABLE_NAME
    )
    assert s == 205.0

    # HISTOGRAM grouping by the awkward categorical column.
    h = executor.true_histogram(
        awkward_conn, CAT_COL, ("A", "B"), (), AWKWARD_SCHEMA, table=TABLE_NAME
    )
    assert h == {"A": 3.0, "B": 2.0}

    # The DROP embedded in the column name never executed: the table is intact.
    assert _table_exists(awkward_conn)


def test_crafted_filter_value_stays_bound(awkward_conn) -> None:
    evil = Filter(CAT_COL, "==", 'A"; DROP TABLE ' + _q(TABLE_NAME) + "; --")
    c = executor.true_count(awkward_conn, (evil,), AWKWARD_SCHEMA, table=TABLE_NAME)
    assert c == 0.0  # value matched nothing; it was bound, not executed
    assert _table_exists(awkward_conn)


NORMAL_SCHEMA = Schema(
    columns={
        "age": ColumnSpec("age", "numeric", value_range=(17.0, 90.0)),
        "sex": ColumnSpec("sex", "categorical", categories=("Male", "Female")),
    }
)


def test_normal_dataset_matches_plain_name_sql(census_conn) -> None:
    # Quoting a normal identifier is semantically identical to the bare name, so every
    # executor result must equal hand-written plain-name SQL exactly.
    plain_count = census_conn.execute(
        "SELECT COUNT(*) FROM data WHERE sex = 'Female'"
    ).fetchone()[0]
    assert executor.true_count(
        census_conn, (Filter("sex", "==", "Female"),), NORMAL_SCHEMA
    ) == float(plain_count)

    plain_sum = census_conn.execute(
        "SELECT SUM(GREATEST(LEAST(age, 90), 17)) FROM data WHERE sex = 'Male'"
    ).fetchone()[0]
    assert executor.true_sum(
        census_conn, "age", 17.0, 90.0, (Filter("sex", "==", "Male"),), NORMAL_SCHEMA
    ) == float(plain_sum)

    plain_hist = dict(
        census_conn.execute("SELECT sex, COUNT(*) FROM data GROUP BY sex").fetchall()
    )
    got = executor.true_histogram(census_conn, "sex", ("Male", "Female"), (), NORMAL_SCHEMA)
    assert got == {"Male": float(plain_hist["Male"]), "Female": float(plain_hist["Female"])}
