"""Generic ingestion: read an owner's source into DuckDB under its dataset policy.

Allowlist-by-default applied to ingestion. Only the native structured readers named in
`_READERS` are permitted (CSV, Parquet, DuckDB, SQLite); a source whose declared format is
not on the list is refused at load, never sniffed. Reading through DuckDB's vetted readers
rather than guessing a format from bytes is what bounds the parsing attack surface.

This layer reads *structure* only. Value ranges, category domains, and publish decisions
stay owner declarations and are never derived from a data scan; column names for a
headerless CSV are likewise a policy declaration. What is read here is verified against the
policy by the fail-closed linter (published columns exist; declared kinds match source
dtypes), and the only value derived from the data is delta, from the loaded row count.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb

from api.policy import derive_delta
from datasets.dataset_policy import CsvReadOptions, DatasetPolicy, DatasetSource
from datasets.loader import lint_policy

# The ingestion allowlist: declared format -> a callable that prepares the read and returns
# the SQL FROM expression to select from. Membership here is the whole gate — an unlisted
# format never reaches a reader.
_NATIVE_FORMATS = ("csv", "parquet", "duckdb", "sqlite")

# Formats that live in a file on disk (as opposed to, say, a remote URI). Used only for a
# friendlier missing-file error before DuckDB raises its own.
_FILE_FORMATS = frozenset(_NATIVE_FORMATS)

_STRING_DTYPES = ("varchar", "char", "text", "string")


class UnsupportedFormatError(Exception):
    """A dataset source declares a format outside the ingestion allowlist. Fail closed."""


@dataclass(frozen=True)
class LoadedDataset:
    """The result of ingestion: the open DuckDB connection holding the policy's table, plus
    the delta derived from the loaded row count (kept far below 1/n). Callers that only need
    the connection (e.g. the census demo) read `.conn`."""

    conn: duckdb.DuckDBPyConnection
    delta: float
    row_count: int


def _sql_str(value: str) -> str:
    """A single-quoted SQL string literal with embedded quotes escaped."""
    return "'" + str(value).replace("'", "''") + "'"


def _quote_ident(name: str) -> str:
    """A double-quoted SQL identifier with embedded quotes escaped. Table and column names
    reach the SQL as identifiers here; executor-wide identifier quoting is separate work."""
    return '"' + str(name).replace('"', '""') + '"'


def _is_string_dtype(dtype: str) -> bool:
    d = dtype.lower()
    return any(s in d for s in _STRING_DTYPES)


def _csv_from_expr(source: DatasetSource) -> str:
    """A read_csv(...) call built from the source's CSV options. `names` and `header=false`
    handle a headerless file; auto_detect infers types; ignore_errors skips malformed rows."""
    csv = source.csv or CsvReadOptions()
    parts = [
        _sql_str(source.path),
        f"delim={_sql_str(csv.delim)}",
        f"header={'true' if csv.header else 'false'}",
        "auto_detect=true",
        "ignore_errors=true",
    ]
    if csv.names is not None:
        parts.append("names=[" + ", ".join(_sql_str(n) for n in csv.names) + "]")
    return "read_csv(" + ", ".join(parts) + ")"


def _prepare_from_expr(conn: duckdb.DuckDBPyConnection, source: DatasetSource) -> str:
    """Prepare the reader for `source` and return the SQL FROM expression to select from.
    For the database formats this runs the ATTACH/scan setup; for the file formats it just
    builds the table-function call. Assumes the format is already allowlisted."""
    fmt = source.format.lower()
    if fmt == "csv":
        return _csv_from_expr(source)
    if fmt == "parquet":
        return f"read_parquet({_sql_str(source.path)})"
    if fmt == "duckdb":
        conn.execute(f"ATTACH {_sql_str(source.path)} AS _src (READ_ONLY)")
        return f"_src.{_quote_ident(source.table)}"
    if fmt == "sqlite":
        conn.execute("INSTALL sqlite; LOAD sqlite;")
        return f"sqlite_scan({_sql_str(source.path)}, {_sql_str(source.table)})"
    # Unreachable: callers gate on the allowlist first.
    raise UnsupportedFormatError(source.format)


def _select_expr(conn: duckdb.DuckDBPyConnection, from_expr: str, source: DatasetSource) -> str:
    """`*`, or `* REPLACE (...)` trimming whitespace off string columns when a CSV source
    asks for it — so a source whose values are padded still matches declared categories."""
    if source.format.lower() != "csv" or not (source.csv and source.csv.trim_strings):
        return "*"
    described = conn.execute(f"DESCRIBE SELECT * FROM {from_expr}").fetchall()
    string_cols = [row[0] for row in described if _is_string_dtype(row[1])]
    if not string_cols:
        return "*"
    replaced = ", ".join(f"TRIM({_quote_ident(c)}) AS {_quote_ident(c)}" for c in string_cols)
    return f"* REPLACE ({replaced})"


def _structural_schema(conn: duckdb.DuckDBPyConnection, table: str) -> dict[str, str]:
    """Column name -> source dtype token for the loaded table. Names and dtypes only: this
    is what the linter checks the policy against, and it has no channel to carry a value."""
    rows = conn.execute(f"DESCRIBE {_quote_ident(table)}").fetchall()
    return {row[0]: row[1] for row in rows}


def _cap_entity_contributions(
    conn: duckdb.DuckDBPyConnection, table: str, entity_column: str, k: int
) -> None:
    """Keep at most k rows per entity, deterministically. This is what makes the entity
    unit's sensitivity bound real: after it, adding or removing one entity changes at most
    k rows, so every op's Δf is at most k times its per-row value.

    The truncation acts on each entity independently — `row_number()` partitioned by the
    entity column reads only that entity's rows to decide which survive — which is the
    property the sensitivity argument needs. Ordering by every column makes the surviving
    set independent of source read order and reproducible across re-ingestion (an attacker
    gains nothing by reloading); ties are fully identical rows, interchangeable, so the
    surviving multiset is well-defined. k is a linter-validated int, interpolated as an
    integer literal; identifiers go through `_quote_ident`.
    """
    columns = list(_structural_schema(conn, table))
    quoted = _quote_ident(table)
    tmp = _quote_ident(f"_capped_{table}")
    partition = _quote_ident(entity_column)
    order_by = ", ".join(_quote_ident(c) for c in columns)
    conn.execute(
        f"CREATE TABLE {tmp} AS SELECT * FROM {quoted} "
        f"QUALIFY row_number() OVER (PARTITION BY {partition} ORDER BY {order_by}) <= {int(k)}"
    )
    conn.execute(f"DROP TABLE {quoted}")
    conn.execute(f"ALTER TABLE {tmp} RENAME TO {quoted}")


def _resolve_delta(policy: DatasetPolicy, n: int) -> float:
    """delta derived from the row count via the shared helper, then lowered (never raised)
    by an owner `delta_override`. The size-derived value is the policy floor."""
    delta = derive_delta(n)
    override = policy.budget.delta_override
    if override is not None:
        delta = min(delta, override)
    return delta


def load_dataset(policy: DatasetPolicy) -> LoadedDataset:
    """Read the policy's source into an in-memory DuckDB table, fail-closed at every step,
    and return the connection plus the size-derived delta.

    Steps: refuse an unlisted format (never sniff); read via the allowlisted reader into the
    policy's table; re-lint against the loaded structure so a missing published column or a
    kind/dtype mismatch refuses; cap per-entity rows when the privacy unit is entity; derive
    delta from the (post-cap) row count."""
    source = policy.source
    if source.format.lower() not in _NATIVE_FORMATS:
        raise UnsupportedFormatError(
            f"source format '{source.format}' is not on the ingestion allowlist "
            f"{list(_NATIVE_FORMATS)}; unlisted formats are refused, never sniffed"
        )
    if source.format.lower() in _FILE_FORMATS and not Path(source.path).exists():
        raise FileNotFoundError(f"dataset source not found: {source.path}")

    conn = duckdb.connect(":memory:")
    table = _quote_ident(source.table)
    from_expr = _prepare_from_expr(conn, source)
    select = _select_expr(conn, from_expr, source)
    conn.execute(f"CREATE TABLE {table} AS SELECT {select} FROM {from_expr}")

    # Verify the loaded structure against the policy (published columns exist; declared
    # kinds match source dtypes). Reuses the same fail-closed linter as policy load.
    lint_policy(policy, _structural_schema(conn, source.table))

    # Enforce the entity contribution bound before anything is measured, so the delta and
    # row count below reflect the bounded table the engine actually serves. The linter has
    # already guaranteed a valid entity_column and max_contributions by this point.
    pu = policy.privacy_unit
    if pu.kind == "entity":
        _cap_entity_contributions(conn, source.table, pu.entity_column, pu.contribution_bound())

    n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    return LoadedDataset(conn=conn, delta=_resolve_delta(policy, n), row_count=n)
