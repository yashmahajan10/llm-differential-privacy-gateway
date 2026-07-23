"""Trusted policy: the published schema the engine consults for everything the AST
deliberately does not carry — declared value ranges (which bound sensitivity) and,
later, categorical domains and cardinality caps.

This is trusted code. The value range used to clamp a SUM/AVG comes from here, keyed
by column, and never from the AST a (possibly compromised) compiler proposed. That is
the concrete mechanism behind "the LLM cannot widen a value range or disable noise":
it has no way to express either, and the engine reads both only from this schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class ColumnSpec:
    """Policy for one published column.

    kind:        "numeric" or "categorical".
    value_range: declared (min, max) for a numeric column; None if undeclared.
                 SUM/AVG over a column with value_range=None must be rejected.
    categories:  declared domain for a categorical column (stable histogram bins).
    ops:         the operations the owner permits on this column ("count", "sum",
                 "avg", "histogram", "filter"); None means unrestricted. This is an
                 authority declaration, not a hint: the validator rejects any operation
                 not listed here, so a compromised compiler cannot invoke an aggregate
                 the owner withheld even when the column otherwise qualifies for it.
    """

    name: str
    kind: str
    value_range: tuple[float, float] | None = None
    categories: tuple[str, ...] | None = None
    ops: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Schema:
    """The published set of column specs the engine is allowed to touch."""

    columns: Mapping[str, ColumnSpec]

    def get(self, name: str) -> ColumnSpec | None:
        return self.columns.get(name)
