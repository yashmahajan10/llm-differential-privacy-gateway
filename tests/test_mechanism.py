"""Laplace mechanism tests: the section 5.5 RNG-seam guarantees and the section 8 noise-scale test.

Two distinct things are checked here:

  - The running path draws from an UNSEEDED cryptographic source and is therefore
    non-reproducible. The seeded seam exists only for tests and is not on that path.
  - With the seam seeded in-test, the empirical noise distribution matches the
    expected Laplace scale b = Δf / ε.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from engine.mechanism import (
    LaplaceMechanism,
    confidence_margin,
    laplace_noise,
    scale,
    two_laplace_margin,
)
from engine.rng import SecretsSource, SeededSource


def test_scale_is_sensitivity_over_epsilon() -> None:
    assert scale(100.0, 0.5) == 200.0
    assert scale(1.0, 2.0) == 0.5


# --- section 5.5: the running path must not use the seeded seam ----------------------------


def test_running_path_uses_unseeded_source() -> None:
    # A mechanism constructed the way the running path constructs it (no source arg)
    # must hold the cryptographic SecretsSource, never the test-only SeededSource.
    mech = LaplaceMechanism()
    assert isinstance(mech.source, SecretsSource)
    assert not isinstance(mech.source, SeededSource)


def test_running_path_is_non_reproducible() -> None:
    # Behavioural proof of unpredictability: two default mechanisms adding noise to the
    # same true answer with the same Δf and ε must (overwhelmingly likely) disagree.
    # If the running path were seeded/deterministic, these would be equal.
    a = [LaplaceMechanism().add_noise(0.0, 1.0, 1.0) for _ in range(8)]
    b = [LaplaceMechanism().add_noise(0.0, 1.0, 1.0) for _ in range(8)]
    assert a != b


def test_seeded_seam_is_reproducible_and_seed_dependent() -> None:
    # The seam is only useful to tests if it is deterministic per seed...
    s1 = LaplaceMechanism(source=SeededSource(1234))
    s2 = LaplaceMechanism(source=SeededSource(1234))
    draws1 = [s1.add_noise(0.0, 10.0, 0.5) for _ in range(5)]
    draws2 = [s2.add_noise(0.0, 10.0, 0.5) for _ in range(5)]
    assert draws1 == draws2
    # ...and different seeds give different streams.
    s3 = LaplaceMechanism(source=SeededSource(9999))
    draws3 = [s3.add_noise(0.0, 10.0, 0.5) for _ in range(5)]
    assert draws1 != draws3


# --- section 8: noise-scale test (seeded in-test) -----------------------------------------


def test_empirical_noise_matches_laplace_scale() -> None:
    # Δf = 50, ε = 0.25  ->  b = 200.
    sensitivity, epsilon = 50.0, 0.25
    b = scale(sensitivity, epsilon)
    assert b == 200.0

    source = SeededSource(2024)
    n = 200_000
    noise = np.fromiter((laplace_noise(b, source) for _ in range(n)), dtype=float, count=n)

    # Laplace(0, b): mean 0, E|X| = b (MAD estimator), Var = 2 b^2.
    assert abs(noise.mean()) < 0.03 * b
    assert np.isclose(np.abs(noise).mean(), b, rtol=0.03)
    assert np.isclose(noise.var(), 2.0 * b**2, rtol=0.05)


# --- the two-Laplace margin an AVG interval needs ------------------------------------


def test_two_laplace_margin_degenerates_to_the_single_laplace_margin() -> None:
    # A zero-scale second term contributes no noise, so the half-width is the plain one.
    assert two_laplace_margin(200.0, 0.0) == confidence_margin(200.0)
    assert two_laplace_margin(0.0, 200.0) == confidence_margin(200.0)


def test_two_laplace_margin_is_wider_than_ignoring_the_second_term() -> None:
    # The census AVG case: sum scale 4000, count-noise-scaled-by-the-mean 1617.
    m = two_laplace_margin(4000.0, 1617.0)
    assert m > confidence_margin(4000.0)
    assert m == pytest.approx(confidence_margin(4000.0) * 1.059, rel=0.01)


def test_two_laplace_margin_hits_the_stated_confidence_exactly() -> None:
    # P(|Lap(b1) - Lap(b2)| > m) = (b1^2 e^(-m/b1) - b2^2 e^(-m/b2)) / (b1^2 - b2^2).
    # Solving that for m is the whole job, so check the identity it is solving.
    def tail(t: float, b1: float, b2: float) -> float:
        return (b1 * b1 * math.exp(-t / b1) - b2 * b2 * math.exp(-t / b2)) / (b1 * b1 - b2 * b2)

    for b1, b2, conf in [
        (4000.0, 1617.0, 0.95), (180.0, 77.2, 0.95), (10.0, 9.0, 0.99), (1.0, 0.2, 0.90),
    ]:
        assert tail(two_laplace_margin(b1, b2, conf), b1, b2) == pytest.approx(1.0 - conf, abs=1e-9)


def test_two_laplace_margin_is_continuous_through_the_equal_scale_singularity() -> None:
    # b1 == b2 is a removable singularity in the tail formula (0/0). Approaching it from
    # either side must not blow up or jump.
    # The margin moves with the gap, so the tolerance has to as well: a 0.1% difference in
    # scale is a real 0.1% difference in the answer, not a numerical artefact.
    at = two_laplace_margin(500.0, 500.0)
    for gap in (1e-9, 1e-6, 1e-3):
        tol = max(10.0 * gap, 1e-9)
        assert two_laplace_margin(500.0, 500.0 * (1 + gap)) == pytest.approx(at, rel=tol)
        assert two_laplace_margin(500.0 * (1 + gap), 500.0) == pytest.approx(at, rel=tol)


def test_two_laplace_margin_matches_the_empirical_quantile() -> None:
    # Prove it against samples, not just against its own formula.
    rng = np.random.default_rng(4242)
    b1, b2 = 4000.0, 1617.0
    draws = np.abs(rng.laplace(0.0, b1, 400_000) - rng.laplace(0.0, b2, 400_000))
    assert two_laplace_margin(b1, b2) == pytest.approx(float(np.quantile(draws, 0.95)), rel=0.01)
