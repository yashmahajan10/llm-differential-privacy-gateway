"""Regression test for the OpenDP cross-check (DESIGN.md section 6.3).

Runs the scale-agreement half of attacks/crosscheck_opendp.py: for every query shape
in the deployed policy at every ε in the sweep, our Δf and noise scale must match
OpenDP's independently-derived stability bound and smallest certified scale. This is
the check that keeps the README's "cross-checked against OpenDP" claim true — a
change to engine.sensitivity or engine.mechanism that drifts from the reference
fails here, in CI, not in a manual script someone forgot to re-run.

The distribution-agreement (KS) half stays in the manual script: it is a statistical
test on half a million unseeded draws, and a stochastic pass/fail has no place in CI.
The scale agreement is deterministic and is the part a code change could break.

OpenDP is a dev-only dependency, so this module skips cleanly when it is not
installed — except in CI, where the skip would silently retire the cross-check:
REQUIRE_OPENDP=1 (set by the workflow, which installs the [dev] extra) turns the
missing import into a hard failure, mirroring conftest's REQUIRE_CENSUS.
"""

from __future__ import annotations

import os

import pytest

try:
    import opendp.prelude  # noqa: F401
except ImportError:
    if os.environ.get("REQUIRE_OPENDP"):
        pytest.fail(
            "REQUIRE_OPENDP is set but opendp is not importable — the section 6.3 "
            "cross-check must run, not skip",
            pytrace=False,
        )
    pytest.skip(
        'opendp not installed; it is a dev extra (pip install -e ".[dev]")',
        allow_module_level=True,
    )

from attacks.crosscheck_opendp import (
    EPSILONS,
    check_scale_agreement,
    scale_agreement_cases,
)

_CASES = scale_agreement_cases()


@pytest.mark.parametrize("case", _CASES, ids=[c.label for c in _CASES])
@pytest.mark.parametrize("epsilon", EPSILONS)
def test_scale_agrees_with_opendp(case, epsilon: float) -> None:
    r = check_scale_agreement(case, epsilon)
    # Δf must match OpenDP's stability map EXACTLY (both are exact on integer
    # domains); the certified scale comes out of OpenDP's binary search, so it is
    # compared at the tight relative tolerance baked into `agrees` (1e-9).
    assert r.ours_sensitivity == r.opendp_sensitivity, (
        f"{case.label}: our Δf {r.ours_sensitivity} != OpenDP's stability bound "
        f"{r.opendp_sensitivity} — one sensitivity derivation is wrong; investigate, "
        "do not widen the tolerance"
    )
    assert r.agrees, (
        f"{case.label} at ε={epsilon}: our scale {r.ours_scale} != OpenDP's smallest "
        f"certified scale {r.opendp_scale}"
    )
