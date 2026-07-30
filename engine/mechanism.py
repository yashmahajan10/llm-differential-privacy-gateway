"""The Laplace mechanism (section 5.2).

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


def confidence_margin(b: float, confidence: float = 0.95) -> float:
    """Half-width of the symmetric interval that covers `confidence` of Laplace(0, b).

    For Laplace(0, b), P(|X| <= m) = 1 - exp(-m / b). Setting that equal to the desired
    confidence and solving gives m = -b · ln(1 - confidence); for 95% this is ~2.996 b.
    The answer ± m is then a calibrated interval that contains the true value with the
    stated probability — the honesty feature of section 5.3.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return -b * math.log(1.0 - confidence)


def two_laplace_margin(b1: float, b2: float, confidence: float = 0.95) -> float:
    """Half-width m with P(|Lap(0, b1) - Lap(0, b2)| <= m) = confidence.

    An AVG is a noisy SUM over a noisy COUNT, and its error is (N_s - avg*N_c)/C: the
    SUM's noise *and* the COUNT's noise scaled by the mean. Calibrating that interval
    needs the quantile of the difference, and the count term carries real weight once the
    mean is an appreciable fraction of max(|L|,|U|) -- about 0.43 of it on the bundled
    census, and higher for a column whose values sit near the top of its declared range.

    For independent X ~ Lap(0, b1), Y ~ Lap(0, b2) with b1 != b2,
        P(|X - Y| > t) = (b1^2 * exp(-t/b1) - b2^2 * exp(-t/b2)) / (b1^2 - b2^2),
    which is monotone in t, so the exact quantile follows by bisection. b1 == b2 is a
    removable singularity (0/0); nudging one scale off it is continuous to well under the
    precision anyone reads a margin at.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if b1 < 0 or b2 < 0:
        raise ValueError(f"scales must be >= 0, got {b1}, {b2}")
    # A zero-scale term contributes no noise: fall back to the single-Laplace half-width.
    if b2 <= 0:
        return confidence_margin(b1, confidence)
    if b1 <= 0:
        return confidence_margin(b2, confidence)
    if abs(b1 - b2) <= 1e-9 * max(b1, b2):
        b2 = b1 * (1.0 + 1e-9)

    def tail(t: float) -> float:
        return (b1 * b1 * math.exp(-t / b1) - b2 * b2 * math.exp(-t / b2)) / (b1 * b1 - b2 * b2)

    target = 1.0 - confidence
    lo, hi = 0.0, 10.0 * max(b1, b2)
    while tail(hi) > target:
        hi *= 2.0
    for _ in range(200):
        mid = (lo + hi) / 2.0
        if tail(mid) > target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


class LaplaceMechanism:
    """Adds calibrated Laplace noise to a true answer.

    The `source` parameter is the section 5.5 test-only seam. The running path constructs the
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
