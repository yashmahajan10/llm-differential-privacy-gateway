"""Persistence for privacy budget — the enforcement point for the anti-reset guarantee.

Budget is keyed to (identity, epoch) and lives in durable storage, NOT in a session or
connection. Reconnecting, reopening the UI, or starting a new process constructs a new
store over the same file and sees the same spent budget; in-memory state is only a cache
of what is persisted here. A limit you can refresh by reconnecting is not a limit.

The state is stored as named ledger columns (spent_epsilon, spent_rho) plus the writing
rule's tag, not as an anonymous float. Named units make it structurally impossible to
silently read one accounting's ledger as another's across a version change, and the tag
lets an incompatible future rule hard fail instead of reinterpreting the state. A v1
store (single `spent REAL`) is migrated in place on open, conservatively.

The store also provides the atomic transaction the accountant needs so that the
read-check-write of a charge cannot interleave with another and overspend.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Mapping, Protocol

if TYPE_CHECKING:
    from engine.accountant import CompositionRule, Ledgers

_SCHEMA = """
CREATE TABLE IF NOT EXISTS budget (
    identity      TEXT NOT NULL,
    epoch         TEXT NOT NULL,
    spent_epsilon REAL NOT NULL DEFAULT 0.0,
    spent_rho     REAL NOT NULL DEFAULT 0.0,
    rule          TEXT NOT NULL DEFAULT 'pure-eps',
    PRIMARY KEY (identity, epoch)
)
"""

# The named ledger columns the current schema persists. A rule's ledgers must be a
# subset of these; the store keeps every column and lets the rule pick what it reads.
_LEDGER_COLUMNS = ("spent_epsilon", "spent_rho")


class BudgetStateError(Exception):
    """Raised when persisted budget state cannot be read under the active rule — e.g. an
    incompatible accounting wrote it. Never silently reinterpreted."""


class BudgetStore(Protocol):
    """Durable budget storage keyed by (identity, epoch), generic over the rule's state."""

    def get_state(self, identity: str, epoch: str, rule: "CompositionRule") -> "Ledgers": ...
    def set_state(
        self, identity: str, epoch: str, state: "Ledgers", rule: "CompositionRule"
    ) -> None: ...
    def transaction(self) -> "Iterator[None]": ...


class SQLiteBudgetStore:
    """SQLite-backed budget store. One row per (identity, epoch)."""

    def __init__(self, path: str | Path) -> None:
        # isolation_level=None puts transaction control in our hands so `transaction()`
        # can use BEGIN IMMEDIATE for a serialized read-modify-write.
        self._conn = sqlite3.connect(str(path), isolation_level=None)
        self._migrate()

    def _migrate(self) -> None:
        """Create the schema, or upgrade a v1 store (single `spent REAL`) in place.

        A v1 row carries only a pure-epsilon sum. It is copied into spent_epsilon and
        the zCDP ledger is seeded conservatively as spent^2/2 — the maximum
        sum(epsilon^2/2) consistent with the recorded sum(epsilon) — so the upgrade
        neither resets anyone's budget nor understates anyone's loss. The tag stays
        'pure-eps': the pure ledger was maintained faithfully, so v1 and v2 can both
        read the migrated row.
        """
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(budget)")}
        if not cols:
            self._conn.execute(_SCHEMA)
            return
        if "spent_epsilon" not in cols:  # a v1 store: migrate columns in place
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "ALTER TABLE budget ADD COLUMN spent_epsilon REAL NOT NULL DEFAULT 0.0"
                )
                self._conn.execute(
                    "ALTER TABLE budget ADD COLUMN spent_rho REAL NOT NULL DEFAULT 0.0"
                )
                self._conn.execute(
                    "ALTER TABLE budget ADD COLUMN rule TEXT NOT NULL DEFAULT 'pure-eps'"
                )
                self._conn.execute(
                    "UPDATE budget SET spent_epsilon = spent, spent_rho = spent * spent / 2.0"
                )
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def get_state(self, identity: str, epoch: str, rule: "CompositionRule") -> "Ledgers":
        row = self._conn.execute(
            f"SELECT {', '.join(_LEDGER_COLUMNS)}, rule FROM budget "
            "WHERE identity = ? AND epoch = ?",
            (identity, epoch),
        ).fetchone()
        # No row yet means nothing has been spent in this (identity, epoch).
        if row is None:
            return rule.initial_state()

        columns: Mapping[str, float] = {
            name: float(row[i]) for i, name in enumerate(_LEDGER_COLUMNS)
        }
        stored_tag = row[-1]
        if not rule.reads_tag(stored_tag):
            raise BudgetStateError(
                f"budget for ({identity!r}, {epoch!r}) was written by rule {stored_tag!r}, "
                f"which the active rule {rule.name!r} will not reinterpret; resolve with an "
                "explicit epoch roll"
            )
        return rule.state_from_columns(columns, stored_tag)

    def set_state(
        self, identity: str, epoch: str, state: "Ledgers", rule: "CompositionRule"
    ) -> None:
        values = {name: float(state.get(name, 0.0)) for name in _LEDGER_COLUMNS}
        self._conn.execute(
            """
            INSERT INTO budget (identity, epoch, spent_epsilon, spent_rho, rule)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(identity, epoch) DO UPDATE SET
                spent_epsilon = excluded.spent_epsilon,
                spent_rho     = excluded.spent_rho,
                rule          = excluded.rule
            """,
            (identity, epoch, values["spent_epsilon"], values["spent_rho"], rule.name),
        )

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Serialized read-modify-write. BEGIN IMMEDIATE takes the write lock up front
        so two concurrent charges cannot both read the old spent and both commit."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    def close(self) -> None:
        self._conn.close()
