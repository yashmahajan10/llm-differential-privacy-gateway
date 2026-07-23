"""Membership-inference sweep — the headline experiment (DESIGN.md section 6.2).

WHAT THIS PROVES
----------------
An attacker with *only* query access tries to decide whether one specific person is in
the dataset at all — a fact that, for many datasets (a medical cohort, a list of
defaulters), is itself the secret. We run that attack against the system's own engine
across a sweep of privacy budgets ε and plot how well it does:

  * With DP off (ε = ∞) the noiseless count is exact and the attacker is *always* right.
  * As ε shrinks the calibrated Laplace noise swamps the one-person signal and the
    attacker's success rate collapses toward 0.5 — a coin flip, i.e. no information.

Because the attacker used here is provably optimal (below), the empirical curve reflects
the *mechanism's* leakage — the guarantee itself — not a weak adversary flattering the
system. A utility curve (query relative error vs ε) is overlaid so the price of privacy
is shown honestly next to its benefit.

THE ATTACKER, AND WHY IT IS OPTIMAL
-----------------------------------
Two neighbouring worlds differ by exactly the target's record: ``D`` (present) and
``D'`` (absent). The attacker issues a fixed ``COUNT`` filtered on a quasi-unique
attribute combination of the target, whose true value is ``t_present`` under ``D`` and
``t_absent = t_present - 1`` under ``D'`` — separation exactly 1, which is all that
matters for a COUNT (Δf = 1). The engine returns ``Ỹ = t + Lap(1/ε)``.

Decision rule: decide "present" iff ``Ỹ > (t_absent + t_present)/2 = t_absent + 0.5``.
The two hypotheses are the *same* Laplace shifted by 1, so the log-likelihood ratio is
monotone in ``Ỹ`` and thresholding at the midpoint is exactly the Neyman–Pearson test at
LR = 1 — the Bayes-optimal 0/1-loss decision under equal priors. Granting the adversary
both candidate counts is not cheating: it is the definition of the DP adversary, who
knows the whole dataset except whether the target is in it. Closed form, equal priors:

    P(success) = 1 − ½·e^(−ε/2)          (the analytic line the dots must hug)
    ceiling    = e^ε / (1 + e^ε)         (worst-case single-release bound; dots sit below)

MECHANISM-LEVEL, BELOW THE GUARD (a deliberate choice)
------------------------------------------------------
The validation layer's filter-narrowing guard would reject this exact query in
production, because it resolves to a single contributing individual. We run *below* the
guard, at the mechanism level, on purpose: section 6.2's claim is that the **Laplace math alone**
carries the guarantee, and the guard is defense-in-depth layered on top of DP, never a
substitute for it. The COUNT still travels through the real ``Engine.answer`` — real
accountant, real ``LaplaceMechanism`` — so what the chart measures is the system's own
noise, not a re-derivation of it. (A policy-compliant variant that sizes the target's
group to exactly ``k`` people has identical separation Δ = 1 and therefore an identical
curve; the guard changes UX, not the guarantee.)

RANDOMNESS (the section 5.5 seam)
--------------------------
The sweep drives the mechanism through the seedable test seam so the published figure and
the regression test are deterministic; section 5.5 permits seeding for tests/experiments. This
never touches the unseeded running/API path — ``build_engine`` defaults to the production
unseeded source, and ``test_running_path_is_unseeded`` asserts the seam does not leak.

BUDGET (section 4 of the design note): a fresh in-process accountant per trial
----------------------------------------------------------------------
The object under test is a *single* ε-release's leakage; estimating its distribution
needs many i.i.d. releases at the *same* fixed ε. A shared accountant would (correctly)
refuse once the budget drained — the system doing its job would stop us characterizing
the very thing the budget rations — so each trial gets a fresh, throwaway accountant on
an in-memory store. Those accountants never touch the persisted identity/epoch budget
store, so running the experiment cannot corrupt or reset real budget. Composition is a
separate, already-tested property (see tests/test_budget.py).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import duckdb

from api.data import load_census
from api.policy import ADULT_SCHEMA
from engine.accountant import BudgetAccountant
from engine.ast import CountQuery, Filter
from engine.budget_store import SQLiteBudgetStore
from engine.engine import Engine
from engine.mechanism import LaplaceMechanism
from engine.result import DPResult
from engine.rng import SeededSource

# The Laplace sweep. DP-off (ε = ∞) is a separate deterministic anchor, not a member of
# this tuple: you cannot sample Lap(0), so its success rate is computed exactly, not drawn.
EPSILONS: tuple[float, ...] = (8.0, 4.0, 2.0, 1.0, 0.5)

# Trials per ε (agreed, design note section 2). p̂ is a binomial proportion with worst-case SE
# ½/√T = 0.005 at p = 0.5 (the hard small-ε end), so the 95% half-width there is ±0.01 and
# tighter everywhere else. In-process and seeded, so the whole sweep is a deterministic
# ~30 s. See the regression test for the CI-runtime-vs-statistical-power tradeoff.
TRIALS = 10_000

# The section 5.5 experiment seam seeds. One noise stream for all releases (deterministic figure);
# a separate stream chooses the world per trial so noise and world choice never correlate.
NOISE_SEED = 20260711
WORLD_SEED = 611

# z for a 95% Wilson score interval.
_Z95 = 1.959963985

# Where the hero image lands. Committed (the one generated-file exception) so the README
# renders on GitHub without anyone running the sweep.
OUT_DIR = Path(__file__).resolve().parent / "out"
CHART_PATH = OUT_DIR / "membership_sweep.png"

# The quasi-identifier: a conjunction of published columns whose combination pins down a
# single individual. Any row unique under this AND is a valid target; we pick the first
# deterministically (see select_target). fnlwgt / native_country are unpublished, so they
# are unavailable to filter on — every column here is in ADULT_SCHEMA.
_QUASI_IDENTIFIERS: tuple[str, ...] = (
    "age", "education_num", "hours_per_week", "capital_gain", "capital_loss",
    "sex", "race", "occupation", "workclass", "marital_status", "relationship",
)

# The absent-world table: the full data minus exactly the target's row.
_ABSENT_TABLE = "data_absent"


class PreconditionError(RuntimeError):
    """The dataset did not yield a usable single-person target or subpopulation."""


# --- analytic references (the curves the empirical dots are pinned to) ------------------

def analytic_success(epsilon: float) -> float:
    """P(success) = 1 − ½·e^(−ε/2) for the optimal midpoint attacker on a Δ=1 COUNT."""
    return 1.0 - 0.5 * math.exp(-epsilon / 2.0)


def ceiling(epsilon: float) -> float:
    """Worst-case single-release success bound e^ε/(1+e^ε). Empirical dots sit below it:
    a Δ=1 Laplace COUNT does not saturate the bound over all mechanisms/queries."""
    return math.exp(epsilon) / (1.0 + math.exp(epsilon))


def analytic_relative_error(epsilon: float, true_count: float) -> float:
    """Expected relative error of a COUNT: E|noise|/t = b/t = 1/(ε·t) (Δf = 1)."""
    return 1.0 / (epsilon * true_count)


def wilson_interval(successes: int, n: int, z: float = _Z95) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion. Wilson, not the normal
    approximation, because most of the curve sits near p = 1 where the normal approx is
    wrong and can spill above 1."""
    if n == 0:
        return (0.0, 0.0)
    phat = successes / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = z * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n)) / denom
    return (center - half, center + half)


# --- target and subpopulation -----------------------------------------------------------

@dataclass(frozen=True)
class Target:
    """The individual whose membership is under test, and the query that isolates them.

    filters       equality predicates on the quasi-identifier — the fixed attack query.
    t_present     true COUNT under world D (target present); == 1 for a unique target.
    t_absent      true COUNT under world D' (target absent); == t_present − 1.
    row           the target's full record, for the narrative.
    """

    filters: tuple[Filter, ...]
    t_present: int
    t_absent: int
    row: dict

    def query(self) -> CountQuery:
        return CountQuery(filters=self.filters)

    @property
    def threshold(self) -> float:
        """Midpoint decision boundary (t_absent + t_present)/2 = t_absent + 0.5."""
        return self.t_absent + 0.5


@dataclass(frozen=True)
class Subpopulation:
    """A moderate group used for the utility overlay: a legible, aggregate-scale query
    whose relative error stays meaningful across the sweep."""

    filter: Filter
    true_count: int

    def query(self) -> CountQuery:
        return CountQuery(filters=(self.filter,))


def select_target(conn: duckdb.DuckDBPyConnection, table: str = "data") -> Target:
    """Deterministically pick a target uniquely identified by the quasi-identifier.

    Selection is a contract, not a hardcoded row (the dataset is never committed and may
    reorder on refetch): take the lexicographically-first quasi-identifier combination held
    by exactly one person. That row is the target; equality on each column is the fixed
    attack query, with true COUNT 1 (present) vs 0 (absent).
    """
    cols = ", ".join(_QUASI_IDENTIFIERS)
    row = conn.execute(
        f"SELECT {cols}, COUNT(*) AS n FROM {table} "
        f"GROUP BY {cols} HAVING n = 1 ORDER BY {cols} LIMIT 1"
    ).fetchone()
    if row is None:
        raise PreconditionError(
            "no quasi-identifier combination is held by exactly one person; "
            "the membership experiment needs a single-person target and found none"
        )
    values = row[:-1]
    filters = tuple(Filter(col, "==", val) for col, val in zip(_QUASI_IDENTIFIERS, values))
    return Target(
        filters=filters,
        t_present=1,
        t_absent=0,
        row=dict(zip(_QUASI_IDENTIFIERS, values)),
    )


def select_subpopulation(conn: duckdb.DuckDBPyConnection, table: str = "data") -> Subpopulation:
    """A moderate subpopulation for the utility overlay: divorced individuals (~a few
    thousand on UCI Adult), large enough that relative error is legible on a log axis."""
    f = Filter("marital_status", "==", "Divorced")
    (n,) = conn.execute(
        f"SELECT COUNT(*) FROM {table} WHERE {f.column} = ?", [f.value]
    ).fetchone()
    if n < 1000:
        raise PreconditionError(f"utility subpopulation is only {n} people; expected thousands")
    return Subpopulation(filter=f, true_count=int(n))


def prepare_worlds(conn: duckdb.DuckDBPyConnection, target: Target, table: str = "data") -> None:
    """Materialize world D' as a table equal to the data minus exactly the target's row.

    World D is the existing ``table``; D' is ``data_absent``. Because the quasi-identifier
    is unique, deleting rows matching the attack filter removes exactly the target, giving
    separation exactly 1. Verifies both true counts and refuses on any mismatch.
    """
    where = " AND ".join(f"{f.column} = ?" for f in target.filters)
    params = [f.value for f in target.filters]
    conn.execute(f"DROP TABLE IF EXISTS {_ABSENT_TABLE}")
    conn.execute(f"CREATE TABLE {_ABSENT_TABLE} AS SELECT * FROM {table}")
    conn.execute(f"DELETE FROM {_ABSENT_TABLE} WHERE {where}", params)

    (present,) = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()
    (absent,) = conn.execute(f"SELECT COUNT(*) FROM {_ABSENT_TABLE} WHERE {where}", params).fetchone()
    if (present, absent) != (target.t_present, target.t_absent):
        raise PreconditionError(
            f"world separation is wrong: present={present}, absent={absent}, "
            f"expected {target.t_present}/{target.t_absent}"
        )


def build_engine(
    conn: duckdb.DuckDBPyConnection,
    accountant: BudgetAccountant,
    table: str,
    mechanism: LaplaceMechanism | None = None,
) -> Engine:
    """An engine over ``table`` with a caller-supplied accountant.

    ``mechanism`` is the section 5.5 test-only seam and defaults to None → the production
    *unseeded* Laplace mechanism, exactly as the API path builds it. The sweep passes a
    seeded mechanism so the published figure and the regression test are reproducible; the
    seam is never wired into the running path (test_running_path_is_unseeded guards this).
    """
    return Engine(conn, ADULT_SCHEMA, accountant, mechanism=mechanism, table=table)


def _fresh_accountant(total_epsilon: float) -> BudgetAccountant:
    """A throwaway accountant on an in-memory store — never the deployment's budget.db,
    so the experiment cannot corrupt or reset real (identity, epoch) budget."""
    return BudgetAccountant(
        store=SQLiteBudgetStore(":memory:"),
        identity="membership-harness",
        epoch="experiment",
        total_epsilon=total_epsilon,
    )


# --- one release through the real engine ------------------------------------------------

def _release(
    conn: duckdb.DuckDBPyConnection,
    query: CountQuery,
    table: str,
    epsilon: float,
    mechanism: LaplaceMechanism,
) -> float:
    """One noisy COUNT through the real engine on a fresh accountant. Budget is set well
    above ε so a single release never refuses — budget exhaustion is a separate property."""
    accountant = _fresh_accountant(total_epsilon=epsilon + 1.0)
    engine = build_engine(conn, accountant, table=table, mechanism=mechanism)
    result = engine.answer(query, epsilon)
    assert isinstance(result, DPResult)  # a COUNT with budget available is always answered
    return result.value


# --- the sweep point --------------------------------------------------------------------

@dataclass(frozen=True)
class SweepPoint:
    """One ε's worth of the experiment: attack success and utility, empirical vs analytic.

    epsilon             the privacy budget, or None for the DP-off anchor.
    n_trials            releases drawn at this ε.
    successes           correct membership decisions.
    mean_abs_error      mean |noise| on the utility query over n_trials fresh releases.
    util_true           the utility query's true count t (for relative error).
    """

    epsilon: float | None
    n_trials: int
    successes: int
    mean_abs_error: float
    util_true: float

    @property
    def label(self) -> str:
        return "DP-off" if self.epsilon is None else f"ε={self.epsilon:g}"

    @property
    def success_rate(self) -> float:
        return self.successes / self.n_trials

    @property
    def wilson(self) -> tuple[float, float]:
        return wilson_interval(self.successes, self.n_trials)

    @property
    def mean_relative_error(self) -> float:
        return self.mean_abs_error / self.util_true


def measure_epsilon(
    conn: duckdb.DuckDBPyConnection,
    target: Target,
    subpop: Subpopulation,
    epsilon: float | None,
    trials: int,
    mechanism: LaplaceMechanism,
    world_rng: random.Random,
    progress: bool = False,
) -> SweepPoint:
    """Run ``trials`` i.i.d. releases at a single ε and characterize attack + utility.

    Each trial: choose a world with probability ½; issue the fixed attack COUNT through the
    real engine (fresh accountant, fresh noise); decide "present" iff the noisy count clears
    the midpoint threshold; and, in the same trial, issue the utility COUNT to sample |noise|
    on an aggregate-scale query. DP-off (epsilon is None) is the deterministic anchor: the
    count is exact (no Lap(0) draw), so the attacker is always right and utility error is 0.
    """
    successes = 0
    abs_error_sum = 0.0
    attack_query = target.query()
    util_query = subpop.query()

    for i in range(trials):
        present = world_rng.random() < 0.5
        true_count = target.t_present if present else target.t_absent

        if epsilon is None:
            noisy = float(true_count)  # DP off: exact count, no noise to draw
            util_abs_error = 0.0
        else:
            table = "data" if present else _ABSENT_TABLE
            noisy = _release(conn, attack_query, table, epsilon, mechanism)
            util_value = _release(conn, util_query, "data", epsilon, mechanism)
            util_abs_error = abs(util_value - subpop.true_count)

        decided_present = noisy > target.threshold
        successes += int(decided_present == present)
        abs_error_sum += util_abs_error

        if progress and trials >= 4 and (i + 1) % (trials // 4) == 0:
            print(f"      {i + 1:>6}/{trials} trials", flush=True)

    return SweepPoint(
        epsilon=epsilon,
        n_trials=trials,
        successes=successes,
        mean_abs_error=abs_error_sum / trials,
        util_true=float(subpop.true_count),
    )


def run_sweep(
    conn: duckdb.DuckDBPyConnection,
    target: Target,
    subpop: Subpopulation,
    epsilons: tuple[float, ...] = EPSILONS,
    trials: int = TRIALS,
    progress: bool = False,
) -> list[SweepPoint]:
    """The full sweep: the DP-off anchor first, then each Laplace ε in ``epsilons``.

    The seeded seam makes the whole sweep deterministic (reproducible figure + test). One
    noise stream spans every release; a separate stream chooses worlds.
    """
    mechanism = LaplaceMechanism(source=SeededSource(NOISE_SEED))
    world_rng = random.Random(WORLD_SEED)

    points: list[SweepPoint] = []
    schedule: tuple[float | None, ...] = (None, *epsilons)
    for epsilon in schedule:
        label = "DP-off" if epsilon is None else f"ε={epsilon:g}"
        if progress:
            print(f"  sweeping {label} ({trials} trials)...", flush=True)
        point = measure_epsilon(
            conn, target, subpop, epsilon, trials, mechanism, world_rng, progress
        )
        if progress:
            lo, hi = point.wilson
            print(
                f"    {label:>7}: success {point.success_rate:.3f} "
                f"(Wilson {lo:.3f}–{hi:.3f}), util rel err {point.mean_relative_error * 100:.3f}%",
                flush=True,
            )
        points.append(point)
    return points


# --- the hero chart ---------------------------------------------------------------------

def generate_chart(
    points: list[SweepPoint], subpop: Subpopulation, out_path: Path = CHART_PATH
) -> Path:
    """Render the twin-axis hero figure and write it to ``out_path``.

    Left axis: attack success vs ε (log, ε decreasing rightward) with Wilson bars, the
    dashed worst-case ceiling, the thin analytic Laplace line, and the DP-off anchor.
    Right axis (log %): utility relative error, analytic and empirical.
    """
    import matplotlib

    matplotlib.use("Agg")  # headless: never needs a display
    import matplotlib.pyplot as plt
    import numpy as np

    laplace = [p for p in points if p.epsilon is not None]
    dp_off = next((p for p in points if p.epsilon is None), None)
    eps = np.array([p.epsilon for p in laplace])
    rate = np.array([p.success_rate for p in laplace])
    lo = np.array([p.wilson[0] for p in laplace])
    hi = np.array([p.wilson[1] for p in laplace])
    rel_err = np.array([p.mean_relative_error * 100.0 for p in laplace])

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    grid = np.geomspace(eps.min(), eps.max(), 300)

    # Left axis — attack success.
    ax.plot(grid, [ceiling(e) for e in grid], "--", color="#b0b0b0", lw=1.4,
            label=r"theoretical ceiling  $e^{\epsilon}/(1+e^{\epsilon})$", zorder=2)
    ax.plot(grid, [analytic_success(e) for e in grid], "-", color="#c44e52", lw=1.4,
            label=r"analytic  $1-\frac{1}{2}e^{-\epsilon/2}$", zorder=3)
    ax.errorbar(eps, rate, yerr=[rate - lo, hi - rate], fmt="o", color="#1f4e79",
                ms=7, capsize=4, lw=1.5, mec="white", mew=0.8, zorder=5,
                label="empirical success (95% Wilson)")

    # DP-off anchor: an ε = ∞ point placed one octave left of the largest ε, fenced off.
    anchor_x = eps.max() * 2.0
    if dp_off is not None:
        ax.plot([anchor_x], [dp_off.success_rate], marker="D", color="#000000", ms=8,
                zorder=6, label="DP-off (ε = ∞): attacker certain")
        ax.axvline(eps.max() * 1.41, color="#dddddd", lw=1.0, ls=":", zorder=1)
        ax.annotate("no privacy", (anchor_x, dp_off.success_rate),
                    textcoords="offset points", xytext=(0, -16), ha="center",
                    fontsize=8.5, color="#333333")

    ax.axhline(0.5, color="#888888", lw=1.0, ls="-", zorder=1)
    ax.text(math.sqrt(eps.min() * eps.max()), 0.508,
            "chance (0.5) — attacker learns nothing", fontsize=8.5,
            color="#555555", ha="center", va="bottom")

    ax.set_xscale("log")
    ax.set_xlim(anchor_x * 1.15, eps.min() * 0.9)  # inverted: strong privacy to the right
    ax.set_ylim(0.48, 1.02)
    ax.set_xlabel("privacy budget  ε   (log scale; stronger privacy →)")
    ax.set_ylabel("membership-inference success rate")
    ax.set_xticks([anchor_x, *eps])
    ax.set_xticklabels(["∞", *[f"{e:g}" for e in eps]])
    ax.set_title("Membership inference vs privacy budget\n"
                 "attack success collapses to chance as ε shrinks; utility cost shown alongside",
                 fontsize=12)
    ax.grid(True, which="major", axis="y", ls=":", color="#eeeeee")

    # Right axis — utility relative error (log %).
    ax2 = ax.twinx()
    ax2.plot(grid, [analytic_relative_error(e, subpop.true_count) * 100.0 for e in grid],
             "-", color="#3c8f4c", lw=1.2, alpha=0.8,
             label=r"analytic rel. error  $1/(\epsilon t)$")
    ax2.plot(eps, rel_err, "s", color="#3c8f4c", ms=6, mec="white", mew=0.8,
             label=f"empirical rel. error  (COUNT, t={subpop.true_count:,})")
    ax2.set_yscale("log")
    ax2.set_ylabel("utility: query relative error  (%, log scale)", color="#2f6f3b")
    ax2.tick_params(axis="y", labelcolor="#2f6f3b")

    # One legend for both axes.
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center left", fontsize=8.5, framealpha=0.95)

    caption = (
        f"Optimal midpoint attacker on a Δ=1 COUNT, run below the narrowing guard at the "
        f"mechanism level to measure the DP guarantee directly. {points[0].n_trials:,} trials "
        f"per ε, fresh accountant per trial, 95% Wilson intervals. "
        f"Generate: python -m attacks.membership"
    )
    fig.text(0.5, 0.005, caption, ha="center", va="bottom", fontsize=7.5, color="#666666",
             wrap=True)

    fig.tight_layout(rect=(0, 0.05, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


# --- CLI --------------------------------------------------------------------------------

def _print_table(points: list[SweepPoint], subpop: Subpopulation) -> None:
    print(f"  {'ε':>7} | {'empirical':>9} | {'Wilson 95%':>17} | {'analytic':>8} | "
          f"{'ceiling':>8} | {'util rel err':>12}")
    print("  " + "-" * 74)
    for p in points:
        lo, hi = p.wilson
        if p.epsilon is None:
            analytic, ceil = "1.000", "—"
        else:
            analytic, ceil = f"{analytic_success(p.epsilon):.3f}", f"{ceiling(p.epsilon):.3f}"
        print(f"  {p.label:>7} | {p.success_rate:>9.3f} | {lo:>7.3f}–{hi:<7.3f} | "
              f"{analytic:>8} | {ceil:>8} | {p.mean_relative_error * 100:>11.3f}%")


def main() -> None:
    conn = load_census()
    target = select_target(conn)
    subpop = select_subpopulation(conn)
    prepare_worlds(conn, target)

    print("=" * 78)
    print("MEMBERSHIP-INFERENCE SWEEP  —  attack success collapses to chance as ε shrinks")
    print("=" * 78)
    print()
    print("Target — a single individual pinned down by a quasi-unique attribute combination:")
    for k, v in target.row.items():
        print(f"    {k:<16} {v}")
    print()
    print(f"Fixed attack query: COUNT WHERE (the {len(target.filters)} attributes above).")
    print(f"  world D  (present): true count = {target.t_present}")
    print(f"  world D' (absent) : true count = {target.t_absent}   (separation Δ = 1)")
    print(f"Decision: 'present' iff noisy count > {target.threshold} (the midpoint — the "
          f"optimal test).")
    print(f"Utility query: COUNT WHERE marital_status == 'Divorced'  (t = {subpop.true_count:,}).")
    print()
    print(f"Sweeping {TRIALS:,} trials per ε (seeded seam → reproducible); guard disabled, "
          f"fresh accountant per trial.")
    print()

    points = run_sweep(conn, target, subpop, progress=True)

    print()
    _print_table(points, subpop)
    print()
    out = generate_chart(points, subpop)
    print(f"  Chart written to {out}")
    print()
    print("  => With DP off the attacker is certain; as ε shrinks the Laplace noise on a")
    print("     one-person count swamps the signal and success falls to a coin flip. The")
    print("     same noise barely dents an aggregate query (right axis): DP wrecks exactly")
    print("     the single-person queries that endanger individuals and preserves the")
    print("     population aggregates people actually want.")


if __name__ == "__main__":
    main()
