"""Laplace mechanism tests: the section 5.5 RNG-seam guarantees and the section 8 noise-scale test.

Two distinct things are checked here:

  - The running path draws from an UNSEEDED cryptographic source and is therefore
    non-reproducible. The seeded seam exists only for tests and is not on that path.
  - With the seam seeded in-test, the empirical noise distribution matches the
    expected Laplace scale b = Δf / ε.
"""

from __future__ import annotations

import numpy as np

from engine.mechanism import LaplaceMechanism, laplace_noise, scale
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
