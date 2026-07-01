"""Policy errors raised when a query cannot be answered within policy.

These are deterministic rejections, not runtime failures. The engine raises them as a
defense-in-depth layer (e.g. a SUM with no declared range).
"""

from __future__ import annotations


class PolicyError(Exception):
    """Base class for a query rejected on policy grounds."""


class UnknownColumnError(PolicyError):
    """A referenced column is not on the published schema/allowlist."""


class MissingRangeError(PolicyError):
    """A SUM/AVG targets a column with no declared [min, max] range, so the
    contribution is unbounded and the query must never be executed."""


class MissingCategoriesError(PolicyError):
    """A histogram groups by a column with no declared categorical domain, so the bin
    structure would be data-dependent."""


class UnsupportedFilterError(PolicyError):
    """A filter uses an operator outside the permitted set."""
