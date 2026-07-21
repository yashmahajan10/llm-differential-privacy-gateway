"""Payload-correctness checks for the chart-review loop (scripts/preview_charts.py).

These pin the honesty-relevant facts a chart must convey - facts the model kept getting
wrong when it was left to infer them from prose. They assert on trusted numbers, not on a
client render: the two pure helpers, and one data-grounded scenario (census education) that
fixes the exact case the model mislabeled ("every bin distinguishable" when Preschool is
not). Deterministic throughout - the margin is a function of sensitivity, epsilon, and
confidence, and the true counts come from raw SQL, so no noised value is asserted on.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from api.data import DATA_FILE, build_adult_policy
from datasets.ingest import load_dataset
from engine.ast import HistogramQuery
from mcp_server.serialize import (
    avg_out_of_range,
    avg_unreliable,
    crosses_zero,
    noise_material,
)


# --- the honesty determinations as pure logic ----------------------------------------


def test_crosses_zero_is_value_at_or_below_margin():
    # Indistinguishable from zero exactly when value <= margin (the 95% interval reaches 0).
    assert crosses_zero(51, 60) is True          # Preschool: 51 - 60 < 0
    assert crosses_zero(60, 60) is True          # boundary counts as crossing
    assert crosses_zero(10496, 60) is False      # HS-grad: clearly positive
    assert crosses_zero(-3, 12) is True          # a noised-negative count trivially crosses


def test_avg_out_of_range_flags_the_tiny_group_blowup():
    # A DP average cannot truly leave the clamp range; a value beyond it is the
    # noisy-sum / noisy-count ratio exploding on a tiny group (the 14,985 hrs/week case).
    assert avg_out_of_range(14985, 0, 100) is True
    assert avg_out_of_range(275, 0, 100) is True
    assert avg_out_of_range(43.9, 0, 100) is False
    assert avg_out_of_range(-2, 0, 100) is True


def test_avg_unreliable_also_catches_a_margin_wider_than_the_range():
    # An in-range value with a 95% margin wider than the whole span is just as unreliable:
    # the interval then covers every possible true value (the 69 +/- 172 over 0-100 case).
    assert avg_unreliable(69.3, 172.5, 0, 100) is True     # value in range, margin too wide
    assert avg_unreliable(456, 5, 0, 100) is True          # value out of range
    assert avg_unreliable(43.3, 0.8, 0, 100) is False      # tight, in range -> reliable
    assert avg_unreliable(50, 100, 0, 100) is False        # margin == span, not yet wider


def test_noise_material_charts_only_when_the_interval_matters():
    # A single scalar is worth charting only when its noise is a material share of the value
    # (>= 10%), it reaches zero, or it is flagged unreliable. A big count or a tight mean is
    # immaterial - state it inline, do not spend a chart on one dot.
    assert noise_material(32563, 60) is False              # 0.2% - immaterial
    assert noise_material(38.3, 0.4) is False              # ~1% - immaterial
    assert noise_material(20, 12) is True                  # 60% - material
    assert noise_material(3, 12) is True                   # reaches zero - material
    assert noise_material(50, 5, reliable=False) is True   # unreliable overrides


# --- data-grounded: census education is a MIXED case ---------------------------------


@pytest.mark.skipif(not DATA_FILE.exists(), reason="census data not fetched")
def test_census_education_is_mixed_only_preschool_crosses_zero():
    policy = build_adult_policy()
    loaded = load_dataset(policy)
    with tempfile.TemporaryDirectory() as tmp:
        from service.analytics import AnalyticsService

        svc = AnalyticsService(
            loaded.conn, policy.to_schema(), Path(tmp) / "b.db",
            total_epsilon=policy.budget.total_epsilon,
            per_query_epsilon=policy.budget.per_query_epsilon,
            epoch=policy.budget.epoch, composition=policy.budget.composition,
            dataset_id=policy.dataset_id, delta=loaded.delta,
            validation_config=policy.limits,
            contribution_bound=policy.privacy_unit.contribution_bound(),
        )
        result = svc.execute(HistogramQuery(group_by="education"), "reviewer")

    # The margin is noise-independent (Δf / epsilon at the confidence level); the true
    # counts are exact. A bin is inherently borderline when its TRUE count <= margin.
    margin = result.bins[0].margin
    true_counts = dict(
        loaded.conn.execute(
            "SELECT education, COUNT(*) FROM data GROUP BY education"
        ).fetchall()
    )
    borderline = {k for k, c in true_counts.items() if c <= margin}

    # Exactly Preschool sits inside the noise: the head bins are distinguishable, the one
    # smallest tail bin is not. "all distinguishable" and "none distinguishable" are both
    # wrong here - which is precisely what the model asserted.
    assert borderline == {"Preschool"}, borderline
    assert 0 < len(borderline) < len(true_counts)  # genuinely mixed, so the fade device fires
