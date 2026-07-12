"""Cross-check of the hand-rolled Laplace mechanism against OpenDP (DESIGN.md section 6.3).

WHAT THIS PROVES
----------------
The in-repo tests (section 8) check the mechanism against *our own* math — an internal
consistency check that cannot catch a self-consistent-but-wrong implementation. This
script checks it against an independent implementation: OpenDP, whose sensitivity
bounds come from a machine-checked stability analysis. Two things must agree:

1. SCALE AGREEMENT. For each query shape at each ε, the noise scale our engine uses
   (b = Δf/ε, with Δf from engine.sensitivity over the real deployed ADULT_SCHEMA)
   must equal the smallest scale OpenDP certifies as ε-DP for one record's
   addition/removal (symmetric distance, d_in = 1). For clamped SUM this compares our
   Δf = max(|L|, |U|) derivation against OpenDP's clamp-then-sum stability map — an
   independent derivation of the same bound. The comparison is made on INTEGER domains,
   deliberately: our engine sums integer columns in DuckDB, and OpenDP's *float*-sum
   analysis adds a rounding-error relaxation that would make the two bounds
   intentionally incomparable. A disagreement here is a finding to investigate, never
   to tolerate away — the assertions are exact (sensitivity) and 1e-9-relative (the
   certified scale, which comes out of a binary search).

2. DISTRIBUTION AGREEMENT. Empirical noise from our PRODUCTION path (unseeded
   SecretsSource — the cross-check must exercise the path that runs, not the test
   seam) and from OpenDP's Laplace measurement at the same scale must pass a
   two-sample Kolmogorov-Smirnov test at significance ALPHA. A KS pass is vacuous if
   the test is underpowered, so the script also runs a POSITIVE CONTROL: our own noise
   rescaled by CONTROL_MISCALE must FAIL the same test at the same n. At n = 500,000
   per sample and ALPHA = 0.001 the detectable scale miscalibration is roughly 2%
   (critical KS distance 1.949·sqrt(2/n) ≈ 0.0039 against a max-CDF-gap of ≈ 0.18·δ
   for a relative scale error δ), so the 5% control rejects with high probability —
   a run where the control unexpectedly *passes* aborts as inconclusive.

AVG has no case of its own: the engine answers AVG as noisy SUM / noisy COUNT with
the same Δf as SUM (engine.sensitivity), so the SUM and COUNT rows cover both of its
components.

WHY THIS LIVES IN attacks/ AND NOT benchmarks/
----------------------------------------------
section 6.3 is part of section 6, the attack gallery — "validation of the guarantee". benchmarks/
is manual *performance* tooling (latency, API cost, budget spend); this script
measures none of those. Like the other gallery entries it runs by hand against the
real mechanism and has a regression test (tests/test_crosscheck_opendp.py) so the
agreement claim in the README cannot silently rot.

OPENDP IS A DEV-ONLY DEPENDENCY
-------------------------------
The running system must not depend on OpenDP — it is the *reference*, not the
implementation. It lives in the [dev] extra (pyproject.toml), never in
requirements.txt (the Docker image's pins). CI installs [dev] and sets
REQUIRE_OPENDP=1 so the regression test hard-fails rather than skips there.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np

try:
    import opendp.prelude as dp
except ImportError as exc:  # pragma: no cover - exercised only without the dev extra
    raise ImportError(
        "opendp is not installed; it is a dev-only dependency of the cross-check "
        '(pip install -e ".[dev]")'
    ) from exc

from api.policy import ADULT_SCHEMA, PER_QUERY_EPSILON
from engine.ast import CountQuery, HistogramQuery, Query, SumQuery
from engine.mechanism import laplace_noise, scale
from engine.rng import SecretsSource
from engine.sensitivity import sensitivity

dp.enable_features("contrib")

# ε sweep for the scale agreement: the deployed per-query charge plus values on both
# sides of it, so agreement is not an accident of one parameter.
EPSILONS = (0.05, 0.1, PER_QUERY_EPSILON, 0.5, 1.0)

# Distribution agreement parameters. See the module docstring for the power analysis
# behind N_SAMPLES/ALPHA/CONTROL_MISCALE.
N_SAMPLES = 500_000
ALPHA = 0.001
CONTROL_MISCALE = 1.05

# The certified scale comes out of OpenDP's binary search over floats; exact equality
# is not meaningful for it (the exact check is on the sensitivity itself).
SCALE_RTOL = 1e-9


@dataclass(frozen=True)
class ScaleCase:
    """One (query, OpenDP pipeline) pair whose noise scales must agree at every ε."""

    label: str
    query: Query
    # OpenDP transformation from a raw dataset to the aggregate: its stability map at
    # d_in=1 is OpenDP's independently-derived Δf.
    transformation: dp.Transformation


def _int_dataset_space():
    return dp.vector_domain(dp.atom_domain(T=dp.i64)), dp.symmetric_distance()


def scale_agreement_cases() -> tuple[ScaleCase, ...]:
    """COUNT, clamped SUM over every published numeric column, and a histogram.

    Built from the real deployed policy (ADULT_SCHEMA), not toy parameters, so the
    cross-check certifies the ranges the gateway actually clamps to.
    """
    int_space = _int_dataset_space()
    cases = [ScaleCase("COUNT", CountQuery(), int_space >> dp.t.then_count())]

    for name, spec in ADULT_SCHEMA.columns.items():
        if spec.kind != "numeric":
            continue
        low, high = spec.value_range
        cases.append(
            ScaleCase(
                f"SUM({name}) clamp [{int(low)}, {int(high)}]",
                SumQuery(column=name),
                int_space >> dp.t.then_clamp((int(low), int(high))) >> dp.t.then_sum(),
            )
        )

    # One histogram is representative: Δf is 1 for every declared-categorical column
    # regardless of its category list, on both sides of the comparison.
    race = ADULT_SCHEMA.get("race")
    str_space = dp.vector_domain(dp.atom_domain(T=dp.String)), dp.symmetric_distance()
    cases.append(
        ScaleCase(
            "HISTOGRAM(race)",
            HistogramQuery(group_by="race"),
            str_space
            >> dp.t.then_count_by_categories(categories=list(race.categories)),
        )
    )
    return tuple(cases)


@dataclass(frozen=True)
class ScaleAgreement:
    """Both sides of one scale comparison at one ε."""

    label: str
    epsilon: float
    ours_sensitivity: float
    opendp_sensitivity: float
    ours_scale: float
    opendp_scale: float

    @property
    def agrees(self) -> bool:
        return self.ours_sensitivity == self.opendp_sensitivity and bool(
            np.isclose(self.ours_scale, self.opendp_scale, rtol=SCALE_RTOL, atol=0.0)
        )


def check_scale_agreement(case: ScaleCase, epsilon: float) -> ScaleAgreement:
    """Our Δf and b=Δf/ε vs OpenDP's stability map and smallest certified scale."""
    ours_sens = sensitivity(case.query, ADULT_SCHEMA)
    opendp_sens = float(case.transformation.map(1))
    certified = dp.binary_search_param(
        lambda s: case.transformation >> dp.m.then_laplace(scale=s),
        d_in=1,
        d_out=epsilon,
    )
    return ScaleAgreement(
        label=case.label,
        epsilon=epsilon,
        ours_sensitivity=ours_sens,
        opendp_sensitivity=opendp_sens,
        ours_scale=scale(ours_sens, epsilon),
        opendp_scale=float(certified),
    )


@dataclass(frozen=True)
class DistributionAgreement:
    """KS comparison of production-path noise vs OpenDP noise, plus the power control."""

    noise_scale: float
    n_per_sample: int
    ks_statistic: float
    ks_pvalue: float
    control_miscale: float
    control_statistic: float
    control_pvalue: float

    @property
    def distributions_agree(self) -> bool:
        return self.ks_pvalue > ALPHA

    @property
    def control_rejected(self) -> bool:
        """The deliberately mis-scaled sample must fail — otherwise the KS pass above
        proves nothing about calibration at this sample size."""
        return self.control_pvalue < ALPHA


def check_distribution_agreement(b: float, n: int = N_SAMPLES) -> DistributionAgreement:
    from scipy.stats import ks_2samp

    source = SecretsSource()  # the production source — never the seeded test seam
    ours = np.fromiter(
        (laplace_noise(b, source) for _ in range(n)), dtype=float, count=n
    )

    dom = dp.vector_domain(dp.atom_domain(T=dp.f64, nan=False))
    meas = dp.m.make_laplace(dom, dp.l1_distance(T=dp.f64), scale=b)
    theirs = np.asarray(meas([0.0] * n))

    ks = ks_2samp(ours, theirs)
    control = ks_2samp(ours * CONTROL_MISCALE, theirs)
    return DistributionAgreement(
        noise_scale=b,
        n_per_sample=n,
        ks_statistic=float(ks.statistic),
        ks_pvalue=float(ks.pvalue),
        control_miscale=CONTROL_MISCALE,
        control_statistic=float(control.statistic),
        control_pvalue=float(control.pvalue),
    )


def main() -> int:
    print("=" * 78)
    print(
        "CROSS-CHECK AGAINST OPENDP  —  independent validation of the noise calibration"
    )
    print("=" * 78)
    print()
    print(f"opendp {dp.__version__}; deployed schema = ADULT_SCHEMA; d_in = 1 record")
    print()

    print("-" * 78)
    print("1. SCALE AGREEMENT  —  our b = Δf/ε vs OpenDP's smallest certified scale")
    print("-" * 78)
    header = f"  {'query':<38} {'ε':>5}  {'Δf ours':>9} {'Δf odp':>9}  {'b ours':>11} {'b odp':>11}"
    print(header)
    all_agree = True
    for case in scale_agreement_cases():
        for eps in EPSILONS:
            r = check_scale_agreement(case, eps)
            mark = "" if r.agrees else "   <-- DISAGREES"
            print(
                f"  {r.label:<38} {r.epsilon:>5.2f}  {r.ours_sensitivity:>9.0f} "
                f"{r.opendp_sensitivity:>9.0f}  {r.ours_scale:>11.1f} {r.opendp_scale:>11.1f}{mark}"
            )
            all_agree = all_agree and r.agrees
    print()
    if not all_agree:
        print("  => DISAGREEMENT. This is a finding: one of the two sensitivity")
        print("     derivations is wrong. Investigate before trusting either number.")
        return 1
    print("  => Every Δf matches exactly and every certified scale matches to 1e-9.")
    print(
        "     (AVG is covered by the SUM and COUNT rows — it is answered as their ratio.)"
    )

    print()
    print("-" * 78)
    print(
        "2. DISTRIBUTION AGREEMENT  —  two-sample KS, production noise vs OpenDP noise"
    )
    print("-" * 78)
    # The headline deployed case: clamped SUM(capital_gain) at the per-query ε.
    b = scale(
        sensitivity(SumQuery(column="capital_gain"), ADULT_SCHEMA), PER_QUERY_EPSILON
    )
    print(
        f"  scale b = {b:,.0f}  (SUM(capital_gain) at ε = {PER_QUERY_EPSILON}), "
        f"n = {N_SAMPLES:,} per sample, α = {ALPHA}"
    )
    r = check_distribution_agreement(b)
    print(
        f"  ours vs OpenDP:            D = {r.ks_statistic:.5f}, p = {r.ks_pvalue:.3f}  "
        f"-> {'PASS (indistinguishable)' if r.distributions_agree else 'FAIL'}"
    )
    print(
        f"  control (ours × {CONTROL_MISCALE}):     D = {r.control_statistic:.5f}, "
        f"p = {r.control_pvalue:.2e}  "
        f"-> {'rejected, as it must be' if r.control_rejected else 'NOT REJECTED'}"
    )
    if not r.control_rejected:
        print("  => INCONCLUSIVE: the power control was not rejected, so the KS pass")
        print("     above is not evidence of calibration at this sample size.")
        return 1
    if not r.distributions_agree:
        print("  => DISAGREEMENT: production noise is distinguishable from OpenDP's at")
        print(
            f"     α = {ALPHA}. Investigate the sampler before trusting the calibration."
        )
        return 1
    print(
        f"  => Production noise is indistinguishable from OpenDP's at α = {ALPHA}, and"
    )
    print(
        f"     the control shows a {(CONTROL_MISCALE - 1) * 100:.0f}% miscalibration "
        "would have been caught."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
