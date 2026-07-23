"""Regression tests for the differencing attack demo (attacks/differencing.py).

Two assertions are the core of the demo and were written red-first (the demonstration
that they actually catch their bug is in the PR description):

  * with DP off, subtracting the two true aggregates recovers Alice's secret *exactly*;
  * with DP on, the same subtraction's typical error is on the order of the Laplace
    scale — the attacker essentially never recovers her value.

Randomness: the DP-on distribution is driven through the engine's test-only seeded seam
(a SeededSource passed into build_engine) so the distributional assertions are
deterministic. The running/demo path stays unseeded; test_running_path_is_unseeded guards
that the seam never leaks into it.
"""

from __future__ import annotations

import math

import pytest

from api.policy import ADULT_SCHEMA, PER_QUERY_EPSILON, TOTAL_EPSILON
from engine.mechanism import LaplaceMechanism
from engine.result import DPResult
from engine.rng import SecretsSource, SeededSource
from engine.sensitivity import sensitivity

from attacks.differencing import (
    build_engine,
    budget_story,
    dp_on_trials,
    recover_dp_off,
    select_target,
    verify_precondition,
)


@pytest.fixture
def target(census_conn):
    return select_target(census_conn)


def test_selection_resolves_to_the_expected_unique_outlier(census_conn, target) -> None:
    # Selection is a deterministic contract, not a hardcoded row; on Adult the first
    # qualifying candidate is race='Amer-Indian-Eskimo' split on capital_gain.
    assert target.group_predicate.column == "race"
    assert target.group_predicate.value == "Amer-Indian-Eskimo"
    assert target.split_column == "capital_gain"
    assert target.group_size == 311
    assert target.threshold == 15024
    assert target.alice_value == 27828
    # Precondition: query B excludes exactly Alice (raises PreconditionError otherwise).
    verify_precondition(census_conn, target)


def test_dp_off_recovers_the_secret_exactly(census_conn, target) -> None:
    # CORE (red-first): aggregates alone protect nobody. Subtracting the two true clamped
    # sums returns Alice's exact value, by *integer* equality — she is in-range, so her
    # clamped contribution equals her true value.
    off = recover_dp_off(census_conn, target)
    assert off.recovered == target.alice_value == 27828


def test_dp_on_typical_error_is_on_the_order_of_the_laplace_scale(census_conn, target) -> None:
    # CORE (red-first): with DP on, the same subtraction is noise.
    #
    # Derivation of the threshold. D - alice = Lap(b) - Lap(b) with b = Δf/ε, a difference
    # of two independent Laplaces. For that distribution the median of the absolute value
    # solves  e^{-t}(1 + t/2) = 1/2  (with t = m/b), giving t ≈ 1.15 — so the median of
    # |D - alice| is ≈ 1.15·b. We assert it exceeds b itself: a conservative floor below
    # 1.15·b, missed only with negligible probability at N = 20000. Concretely
    # b = Δf/ε = 100000 / 0.25 = 400000, so the typical recovery error is ~$450k against a
    # true value of $27,828 — i.e. no recovery at all, in sharp contrast to DP off.
    b = sensitivity(target.query_a(), ADULT_SCHEMA) / PER_QUERY_EPSILON
    stats = dp_on_trials(
        census_conn, target, mechanism=LaplaceMechanism(source=SeededSource(20260711))
    )
    assert stats.median_abs_error > b

    # Supporting distributional checks (DESIGN.md section 6.1 assertion 3):
    assert stats.empirical_std == pytest.approx(stats.theory_std, rel=0.10)
    assert stats.snr_ratio >= 5.0  # noise std is many times the whole value range
    assert stats.recovery_probability <= 0.05  # DP off recovered with probability 1.0


def test_both_releases_are_charged(census_conn, target) -> None:
    # DESIGN section 6.1 assertion 4: over a real accountant on an in-memory store, answering
    # A then B pays for both and the budget drops by exactly 2·ε.
    engine = build_engine(census_conn)
    ra = engine.answer(target.query_a(), PER_QUERY_EPSILON)
    rb = engine.answer(target.query_b(), PER_QUERY_EPSILON)
    assert isinstance(ra, DPResult) and isinstance(rb, DPResult)
    assert rb.remaining_budget == pytest.approx(TOTAL_EPSILON - 2 * PER_QUERY_EPSILON)


def test_budget_caps_the_averaging_escalation(census_conn, target) -> None:
    # DESIGN section 6.1 assertion 5: repeating the pair to average the noise away exhausts the
    # budget. floor(total/ε) releases are paid, then a Refusal — bounding how far the
    # attacker can drive the noise down. 5.0/0.25 = 20 releases = 10 pairs.
    story = budget_story(census_conn, target)
    assert story.refused
    assert story.paid_pairs == math.floor(TOTAL_EPSILON / PER_QUERY_EPSILON) // 2
    assert story.remaining < PER_QUERY_EPSILON


def test_running_path_is_unseeded(census_conn) -> None:
    # DESIGN section 6.1 assertion 6: the engine the demo builds (no mechanism argument) holds the
    # production unseeded source, never the test seam. Mirrors tests/test_engine.py.
    engine = build_engine(census_conn)
    assert isinstance(engine._mechanism.source, SecretsSource)
    assert not isinstance(engine._mechanism.source, SeededSource)
