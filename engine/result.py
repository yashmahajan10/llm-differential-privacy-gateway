"""What the engine hands back: a differentially private answer, or a refusal.

The answer carries its own confidence interval (section 5.3) and the remaining budget, so the
caller never sees a bare number that looks exact. A refusal is a first-class outcome,
not an error — an exhausted budget produces one of these, never a noisier answer.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DPResult:
    """A noisy answer with its calibrated interval and budget accounting.

    value:            true answer + Laplace noise.
    margin:           half-width of the confidence interval (value ± margin).
    confidence:       e.g. 0.95 for a 95% interval.
    epsilon_spent:    budget charged for this query.
    remaining_budget: budget left for the identity/epoch after this query.
    """

    value: float
    margin: float
    confidence: float
    epsilon_spent: float
    remaining_budget: float

    @property
    def low(self) -> float:
        return self.value - self.margin

    @property
    def high(self) -> float:
        return self.value + self.margin


@dataclass(frozen=True)
class HistogramBin:
    """One bin of a noisy histogram: its key, noisy count, and interval half-width."""

    key: str
    value: float
    margin: float

    @property
    def low(self) -> float:
        return self.value - self.margin

    @property
    def high(self) -> float:
        return self.value + self.margin


@dataclass(frozen=True)
class HistogramResult:
    """A noisy histogram over a fixed set of declared bins.

    Every bin shares the same margin (Δf = 1 per bin), and the whole histogram is
    charged epsilon once under parallel composition.
    """

    bins: tuple[HistogramBin, ...]
    confidence: float
    epsilon_spent: float
    remaining_budget: float


@dataclass(frozen=True)
class Refusal:
    """A query the engine declined to answer (e.g. budget exhausted)."""

    reason: str
    remaining_budget: float
