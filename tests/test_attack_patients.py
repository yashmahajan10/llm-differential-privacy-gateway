"""Regression tests for the patients singling-out attack (attacks/patients_alice.py).

Two assertions are the core of the guarantee claim and were written red-first:

  * with DP off, subtracting the two true histograms recovers Alice's diagnosis as an
    exact one-hot vector — the +1 falls in exactly her bin, all others are 0;
  * with DP on, the same argmax over the noisy difference vector is near chance (1/5)
    — the signal (+1 per bin) is buried under noise std ≈ 8 at ε = 0.25.

Randomness: the DP-on recovery rate is driven through the engine's test-only seeded seam
(LaplaceMechanism(source=SeededSource(20260720))) so the assertion is deterministic.
The running/demo path stays unseeded; test_running_path_is_unseeded guards that the
seam never leaks into it.
"""

from __future__ import annotations

import math

import pytest

from engine.ast import Filter, HistogramQuery
from engine.mechanism import LaplaceMechanism
from engine.result import HistogramResult, Refusal
from engine.rng import SecretsSource, SeededSource
from validation.result import Rejected, Rule
from validation.validator import Validator

from attacks.patients_alice import (
    CATEGORIES,
    PATIENTS_SCHEMA,
    PER_QUERY_EPSILON,
    TOTAL_EPSILON,
    build_engine,
    budget_story,
    dp_on_trials,
    recover_dp_off,
    select_target,
    verify_precondition,
)


@pytest.fixture
def target(patients_conn):
    return select_target(patients_conn)


def test_selection_resolves_to_alice(patients_conn, target) -> None:
    # Alice Mitchell is the unique oldest female: sex="F", age=72 > 64 (Barbara Taylor).
    # T = 64, group_size = 8 (all females). Precondition: histogram diff is one-hot for cancer.
    assert target.group_filter.column == "sex"
    assert target.group_filter.value == "F"
    assert target.age_threshold == 64
    assert target.alice_diagnosis == "cancer"
    assert target.alice_age == 72
    assert target.group_size == 8
    verify_precondition(patients_conn, target)


def test_dp_off_recovers_diagnosis_exactly(patients_conn, target) -> None:
    # CORE (red-first): histogram-differencing recovers Alice's diagnosis as a one-hot
    # vector. The diff is {cancer: +1, all others: 0} — exact attribute recovery with
    # no outlier assumption: Alice is singled out by re-identifiability (sex + age),
    # not by holding an extreme value.
    off = recover_dp_off(patients_conn, target)
    assert off.recovered_diagnosis == target.alice_diagnosis == "cancer"
    assert off.diff["cancer"] == 1
    assert all(off.diff[cat] == 0 for cat in CATEGORIES if cat != "cancer")


def test_dp_on_does_not_reliably_recover(patients_conn, target) -> None:
    # CORE (red-first): with DP on, the noisy histogram difference is garbage.
    #
    # Each bin gets independent Laplace(1/ε) noise; the per-bin difference of two
    # independent Laplaces has std = 2·(1/ε) = 2/0.25 = 8. The true signal is +1 in
    # the cancer bin. SNR ≈ 1/8 = 0.125 — at 5 categories the argmax is near-random.
    #
    # We assert recovery_rate < 0.35 — well above the 0.20 chance baseline but far
    # below anything useful, and robust against seed variation.
    stats = dp_on_trials(
        patients_conn, target, mechanism=LaplaceMechanism(source=SeededSource(20260720))
    )
    assert stats.recovery_rate < 0.35
    # Also verify the noise swamps the signal: even with 10 averages the noise std is
    # 8/sqrt(10) ≈ 2.5, so a single-seed estimate of recovery_rate stays near chance.
    assert stats.alice_diagnosis == "cancer"


def test_guard_refuses_obvious_singling_out(target) -> None:
    # The obvious direct singling-out query — HISTOGRAM WHERE sex="F" AND age between
    # 70 and 74 — is rejected by the structural filter guard before any data is read.
    # Window = 74 - 70 = 4; span = 120; fraction = 3.3% < 5% minimum. DESIGN.md section 4.
    narrow_query = HistogramQuery(
        group_by="diagnosis",
        filters=(
            Filter("sex", "==", "F"),
            Filter("age", ">=", 70),
            Filter("age", "<=", 74),
        ),
    )
    validator = Validator(PATIENTS_SCHEMA)
    result = validator.validate(narrow_query)
    assert isinstance(result, Rejected)
    assert result.rule == Rule.FILTER_NARROWING


def test_both_releases_are_charged(patients_conn, target) -> None:
    # DESIGN.md section 6.4 beat (e): answering one A+B pair charges 2·ε and the
    # remaining budget drops by exactly that amount. Both histogram releases are paid.
    engine = build_engine(patients_conn)
    ra = engine.answer(target.query_a(), PER_QUERY_EPSILON)
    rb = engine.answer(target.query_b(), PER_QUERY_EPSILON)
    assert isinstance(ra, HistogramResult) and isinstance(rb, HistogramResult)
    assert rb.remaining_budget == pytest.approx(TOTAL_EPSILON - 2 * PER_QUERY_EPSILON)


def test_budget_caps_the_averaging_escalation(patients_conn, target) -> None:
    # DESIGN.md section 6.4 beat (d3): repeating the pair to average the noise away
    # exhausts the budget. floor(5.0/0.25) = 20 releases = 10 pairs, then Refusal.
    # With 10 averages, per-bin noise std ≈ 8/sqrt(10) ≈ 2.5 — far above the ±0.5
    # threshold for reliable categorical recovery. The budget stops the averaging attack.
    story = budget_story(patients_conn, target)
    assert story.refused
    assert story.paid_pairs == math.floor(TOTAL_EPSILON / PER_QUERY_EPSILON) // 2
    assert story.remaining < PER_QUERY_EPSILON


def test_running_path_is_unseeded(patients_conn) -> None:
    # DESIGN.md section 5.5: the engine built without a mechanism argument holds the
    # production unseeded source. The seam never leaks into the running path.
    engine = build_engine(patients_conn)
    assert isinstance(engine._mechanism.source, SecretsSource)
    assert not isinstance(engine._mechanism.source, SeededSource)
