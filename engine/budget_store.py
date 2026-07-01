"""Persistence for privacy budget — the enforcement point for the anti-reset guarantee.

Budget is keyed to (identity, epoch) and lives in durable storage, NOT in a session or
connection. Reconnecting, reopening the UI, or starting a new process constructs a new
store over the same file and sees the same spent budget; in-memory state is only a cache
of what is persisted here. A limit you can refresh by reconnecting is not a limit.

The store also provides the atomic transaction the accountant needs so that the
read-check-write of a charge cannot interleave with another and overspend.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Protocol

_SCHEMA = """
CREATE TABLE IF NOT EXISTS budget (
    identity TEXT NOT NULL,
    epoch    TEXT NOT NULL,
    spent    REAL NOT NULL DEFAULT 0.0,
    PRIMARY KEY (identity, epoch)
)
"""


class BudgetStore(Protocol):
    """Durable spent-budget storage keyed by (identity, epoch)."""

    def get_spent(self, identity: str, epoch: str) -> float: ...
    def set_spent(self, identity: str, epoch: str, spent: float) -> None: ...
    def transaction(self) -> "Iterator[None]": ...


class SQLiteBudgetStore:
    """SQLite-backed budget store. One row per (identity, epoch)."""

    def __init__(self, path: str | Path) -> None:
        # isolation_level=None puts transaction control in our hands so `transaction()`
        # can use BEGIN IMMEDIATE for a serialized read-modify-write.
        self._conn = sqlite3.connect(str(path), isolation_level=None)
        self._conn.execute(_SCHEMA)

    def get_spent(self, identity: str, epoch: str) -> float:
        row = self._conn.execute(
            "SELECT spent FROM budget WHERE identity = ? AND epoch = ?",
            (identity, epoch),
        ).fetchone()
        # No row yet means nothing has been spent in this (identity, epoch).
        return float(row[0]) if row is not None else 0.0

    def set_spent(self, identity: str, epoch: str, spent: float) -> None:
        self._conn.execute(
            """
            INSERT INTO budget (identity, epoch, spent) VALUES (?, ?, ?)
            ON CONFLICT(identity, epoch) DO UPDATE SET spent = excluded.spent
            """,
            (identity, epoch, spent),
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
