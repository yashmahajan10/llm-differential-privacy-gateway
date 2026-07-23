"""Regression tests for the membership-inference sweep (attacks/membership.py).

These pin the empirical success-vs-ε curve to theory from *both* sides — it must sit on
the analytic Laplace line (optimal attacker + calibrated noise) and below the worst-case
ceiling (the guarantee holds) — and check that DP actually does something (DP-off recovers
membership perfectly) and that the noise scale is right (utility calibration). Together
they are the executable form of DESIGN.md section 6.2's claim.

DETERMINISM AND THE CI RUNTIME / STATISTICAL POWER TRADEOFF
----------------------------------------------------------
The sweep runs through the section 5.5 seeded seam, so the numbers are fixed, not sampled: the
assertions below are exact given the seed and cannot flake. Trial count still matters,
because it sets how tightly the *seed-independent* expected curve is estimated — the
tolerances are sized to the sampling error, so a representative seed (not a lucky one)
must pass them. At T = 10,000 the binomial SE is ½/√T = 0.005 at the p = 0.5 end, so
τ = 0.015 = 3·SE; larger T would tighten the curve further but the sweep already costs
~30 s in CI (a real ~60k-release Monte-Carlo through the engine), and 10,000 buys a ±0.01
half-width where it is hardest. The running-path-unseeded check is separate and cheap.

The sweep is run once per module (module-scoped fixture); every assertion reads that one
result, so the ~30 s cost is paid a single time.
"""

from __future__ import annotations

import pytest

from engine.rng import SecretsSource, SeededSource

from attacks.membership import (
    EPSILONS,
    TRIALS,
    analytic_relative_error,
    analytic_success,
    build_engine,
    ceiling,
    prepare_worlds,
    run_sweep,
    select_subpopulation,
    select_target,
    _fresh_accountant,
)

# Success tolerance: 3× the 0.005 worst-case Monte-Carlo SE at p = 0.5 (design note section 6).
TAU = 0.015
# Utility tolerance (relative): mean |noise| has SE ≈ b/√T = 1% of b at T = 10,000, so 4%
# is ~4·SE and covers the ≤2.1% deviations observed while staying near the note's 2–3%.
TAU_UTIL = 0.04


@pytest.fixture(scope="module")
def swept(census_conn):
    """Select the target and subpopulation, materialize the two worlds, and run the full
    seeded sweep once. Returns (points_by_epsilon, dp_off_point, subpopulation)."""
    target = select_target(census_conn)
    subpop = select_subpopulation(census_conn)
    prepare_worlds(census_conn, target)
    points = run_sweep(census_conn, target, subpop, trials=TRIALS)
    by_eps = {p.epsilon: p for p in points if p.epsilon is not None}
    dp_off = next(p for p in points if p.epsilon is None)
    return by_eps, dp_off, subpop


def test_target_isolates_a_single_person(census_conn) -> None:
    # The two worlds must differ by exactly one person, or the whole Δ=1 story is wrong.
    target = select_target(census_conn)
    prepare_worlds(census_conn, target)  # raises PreconditionError on any separation != 1
    assert (target.t_present, target.t_absent) == (1, 0)
    assert target.threshold == 0.5


def test_dp_off_is_deterministic(swept) -> None:
    # ASSERTION 1: with DP off the count is exact, so the optimal attacker is *always*
    # right. p̂ == 1.0 exactly — proof that DP actually does something at finite ε.
    _, dp_off, _ = swept
    assert dp_off.success_rate == 1.0


def test_never_above_the_ceiling(swept) -> None:
    # ASSERTION 2 (the guarantee): empirical success never exceeds the worst-case
    # single-release bound e^ε/(1+e^ε). If it did, the mechanism would be leaking more
    # than DP permits.
    by_eps, _, _ = swept
    for eps in EPSILONS:
        assert by_eps[eps].success_rate <= ceiling(eps) + TAU


def test_matches_the_analytic_laplace_curve(swept) -> None:
    # ASSERTION 3 (optimality + noise calibration): empirical success hugs the analytic
    # curve 1 − ½e^{−ε/2}. This fails if the noise scale is not exactly 1/ε — a
    # miscalibrated b would push the whole curve off the line.
    by_eps, _, _ = swept
    for eps in EPSILONS:
        assert by_eps[eps].success_rate == pytest.approx(analytic_success(eps), abs=TAU)


def test_monotone_in_epsilon(swept) -> None:
    # ASSERTION 4: success is non-increasing as ε shrinks (within tolerance) — more privacy
    # is never less protective.
    by_eps, _, _ = swept
    ordered = [by_eps[eps].success_rate for eps in EPSILONS]  # EPSILONS descend 8→0.5
    for higher, lower in zip(ordered, ordered[1:]):
        assert higher >= lower - TAU


def test_endpoints(swept) -> None:
    # ASSERTION 5: the smallest ε has collapsed toward chance; the largest is near-certain.
    by_eps, _, _ = swept
    assert 0.55 <= by_eps[0.5].success_rate <= 0.67
    assert by_eps[8.0].success_rate >= 0.97


def test_utility_noise_is_calibrated(swept) -> None:
    # ASSERTION 6: on the aggregate-scale utility query, mean |noise| matches b = 1/ε and
    # the mean relative error matches 1/(ε·t). This is the noise-scale check on the utility
    # side, complementing the attack-side check in test_matches_the_analytic_laplace_curve.
    by_eps, _, subpop = swept
    for eps in EPSILONS:
        point = by_eps[eps]
        b = 1.0 / eps
        assert point.mean_abs_error == pytest.approx(b, rel=TAU_UTIL)
        assert point.mean_relative_error == pytest.approx(
            analytic_relative_error(eps, subpop.true_count), rel=TAU_UTIL
        )


def test_running_path_is_unseeded(census_conn) -> None:
    # The seeded seam is opt-in and never the default: an engine built without an explicit
    # mechanism (the API/running path) holds the production unseeded source. This is what
    # keeps the experiment's determinism from leaking into the real path. Mirrors
    # tests/test_engine.py and the differencing attack's equivalent guard.
    engine = build_engine(census_conn, _fresh_accountant(1.0), table="data")
    assert isinstance(engine._mechanism.source, SecretsSource)
    assert not isinstance(engine._mechanism.source, SeededSource)
