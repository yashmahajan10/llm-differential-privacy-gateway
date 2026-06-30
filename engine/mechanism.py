"""The Laplace mechanism (§5.2).

For a query with sensitivity Δf answered at privacy parameter ε, the mechanism returns
the true answer plus noise drawn from Laplace(0, b) with scale b = Δf / ε. Larger
sensitivity or smaller ε means more noise — the right direction.

The mechanism does not know how to compute Δf (that is engine.sensitivity) or how to
spend budget (that is engine.accountant). It knows the scale and how to draw the noise,
and it draws from an unseeded source unless a test explicitly injects a seeded one.
"""

from __future__ import annotations

import math

from engine.rng import RandomSource, SecretsSource


def scale(sensitivity: float, epsilon: float) -> float:
    """Laplace scale b = Δf / ε."""
    if epsilon <= 0:
        raise ValueError(f"epsilon must be > 0, got {epsilon}")
    if sensitivity < 0:
        raise ValueError(f"sensitivity must be >= 0, got {sensitivity}")
    return sensitivity / epsilon


def laplace_noise(b: float, source: RandomSource) -> float:
    """One sample of Laplace(0, b) via inverse-CDF from a single uniform draw.

    With U ~ Uniform(0, 1) and V = U - 0.5 ∈ (-0.5, 0.5),
        X = -b · sign(V) · ln(1 - 2|V|)
    is distributed Laplace(0, b).
    """
    v = source.uniform() - 0.5
    return -b * math.copysign(1.0, v) * math.log1p(-2.0 * abs(v))


class LaplaceMechanism:
    """Adds calibrated Laplace noise to a true answer.

    The `source` parameter is the §5.5 test-only seam. The running path constructs the
    mechanism with NO argument, getting the unseeded SecretsSource; only tests pass a
    SeededSource. The seam exists so the distribution can be asserted — it is never
    wired into the running path.
    """

    def __init__(self, source: RandomSource | None = None) -> None:
        self._source: RandomSource = source if source is not None else SecretsSource()

    @property
    def source(self) -> RandomSource:
        return self._source

    def add_noise(self, true_value: float, sensitivity: float, epsilon: float) -> float:
        return true_value + laplace_noise(scale(sensitivity, epsilon), self._source)
