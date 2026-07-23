"""Differencing attack demo (DESIGN.md section 6.1).

WHAT THIS PROVES
----------------
Two aggregate queries that differ by exactly one individual (call her Alice) are enough
to isolate her, even though each query on its own is an innocent-looking group aggregate:

  * With DP off — subtracting the two *true* answers returns Alice's exact private value.
    Aggregation alone protects nobody; "we only release sums" is not a privacy guarantee.
  * With DP on  — the same subtraction over the real engine returns noise-dominated
    garbage, *and* the accountant charges for both releases so that total disclosure is
    bounded no matter how the attacker recombines answers. Noise and budget are both
    necessary: the noise spoils a single differencing, and the budget defeats the
    attacker's natural escalation of averaging many repetitions until the noise cancels.

HOW IT MAPS TO THE THREAT MODEL
-------------------------------
With DP off, the true answers come from raw SQL the trusted script runs against *its own*
private copy of the data, entirely outside the gateway (no engine flag, no un-noised
engine path — that would be a standing trust-boundary violation existing only to power a
demo). It models a section 3 attacker who holds the data and asks whether the *gateway* leaks
Alice.

With DP on, the identical Alice-isolating query pair goes through the real
``Engine.answer`` — real accountant, real *unseeded* ``LaplaceMechanism``. It deliberately
does NOT go through the full ``Validator``: the crude "group minus Alice" pair is exactly
what the narrowing guard (``StructuralFilterGuard``) rejects at the API. That guard is
documented defense-in-depth "not part of" the DP guarantee; routing through it would
showcase the *heuristic* and collapse the "why both noise and budget are necessary" point.
By sending both queries through the engine with the same pair, the only variable is
noise-on vs noise-off, and we show the guarantee holds *even when the heuristic is
bypassed*. The guard independently blocking this pair is a separate story owned by the
trust-boundary tests (section 8); we cross-reference it, we do not re-demo it.

The ASTs here are built by hand — no LLM, no compiler. That is itself part of the point:
the privacy guarantee does not depend on how the query was proposed.

TARGET SELECTION IS A CONTRACT, NOT A HARDCODED ROW
---------------------------------------------------
The dataset is never committed and rows may reorder on refetch, so Alice is defined
deterministically-given-the-data:

    Alice = the row in group G maximizing a split column, where that maximum is attained
    exactly once. The threshold T for query B = the second-largest distinct split value
    in G, so ``split > T`` selects exactly {Alice} and query B excludes exactly her.

The script walks a short ordered candidate list of ``(group_predicate, split_column)``
pairs and picks the first that satisfies the uniqueness precondition. On UCI Adult the
first that holds is ``race == 'Amer-Indian-Eskimo'`` split on ``capital_gain``: a
311-person group with a uniquely-held maximum capital gain of $27,828. If no candidate
qualifies the script aborts with a diagnostic rather than showing a bogus run.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import duckdb

from api.data import load_census
from api.policy import (
    ADULT_SCHEMA,
    DEFAULT_IDENTITY,
    EPOCH,
    PER_QUERY_EPSILON,
    TOTAL_EPSILON,
)
from engine.accountant import BudgetAccountant
from engine.ast import Filter, SumQuery
from engine.budget_store import SQLiteBudgetStore
from engine.engine import Engine
from engine.mechanism import LaplaceMechanism
from engine.result import DPResult, Refusal
from engine.sensitivity import require_declared_range, sensitivity

# How many DP-on trials to characterize the differencing estimator's distribution. One
# draw could accidentally land near Alice's value and look like a break; the distribution
# is the honest artifact.
N_TRIALS = 20_000

# "Recover to within this many dollars" — the tight band for the recovery-probability
# headline. With DP off this probability is 1; with DP on it is near zero.
RECOVERY_BAND = 1_000

# Candidate (group_predicate, split_column) pairs, tried in order. The group must be a
# legitimate aggregate group (a real categorical class), never a single-person lookup;
# isolation comes from a natural unique outlier reachable by broad predicates, not from a
# near-single-person range window (that is the crude attack the narrowing guard names, and
# it leans on a defense we are deliberately holding out of the picture).
_CANDIDATES: tuple[tuple[Filter, str], ...] = (
    (Filter("race", "==", "Amer-Indian-Eskimo"), "capital_gain"),
    (Filter("race", "==", "Other"), "capital_gain"),
    (Filter("race", "==", "Amer-Indian-Eskimo"), "hours_per_week"),
)


@dataclass(frozen=True)
class Target:
    """A selected Alice and the query pair that isolates her.

    group_predicate  the broad aggregate filter defining group G (e.g. one race class).
    split_column     the column whose in-G maximum Alice uniquely holds; also the estimand.
    threshold        T, the second-largest distinct split value in G. ``split > T`` == {Alice}.
    alice_value      Alice's split value (== the in-G maximum), the secret to be recovered.
    group_size       |G|, for the narrative.
    alice_row        Alice's full record, for the narrative and the precondition check.
    """

    group_predicate: Filter
    split_column: str
    threshold: int
    alice_value: int
    group_size: int
    alice_row: dict

    def query_a(self) -> SumQuery:
        """Query A: clamped SUM of the split column over the whole group G."""
        return SumQuery(column=self.split_column, filters=(self.group_predicate,))

    def query_b(self) -> SumQuery:
        """Query B: the same SUM over G with ``split <= T`` — i.e. G minus exactly Alice."""
        return SumQuery(
            column=self.split_column,
            filters=(self.group_predicate, Filter(self.split_column, "<=", self.threshold)),
        )


class PreconditionError(RuntimeError):
    """No candidate satisfied the exactly-one-outlier precondition."""


_OPS = {"==": "=", "<=": "<="}


def _where(f: Filter) -> tuple[str, list]:
    return f"{f.column} {_OPS[f.op]} ?", [f.value]


def _try_candidate(
    conn: duckdb.DuckDBPyConnection, group: Filter, split: str, table: str
) -> Target | None:
    """Return a Target if this candidate isolates a unique in-group outlier, else None."""
    gsql, gparams = _where(group)

    (group_size,) = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {gsql}", gparams).fetchone()
    if group_size < 2:
        return None

    # The two largest *distinct* split values in G, and how many hold the maximum.
    distinct = conn.execute(
        f"SELECT {split} AS v, COUNT(*) AS n FROM {table} WHERE {gsql} "
        f"GROUP BY {split} ORDER BY v DESC LIMIT 2",
        gparams,
    ).fetchall()
    if len(distinct) < 2:
        return None
    (top_value, top_count), (second_value, _) = distinct
    if top_count != 1:
        # Maximum is tied — no unique outlier to isolate. (E.g. capital_gain 99999 is held
        # by many; only a uniquely-held value satisfies the exactly-one precondition.)
        return None

    alice = conn.execute(
        f"SELECT * FROM {table} WHERE {gsql} AND {split} = ?", [*gparams, top_value]
    ).fetchall()
    if len(alice) != 1:
        return None
    columns = [d[0] for d in conn.description]
    alice_row = dict(zip(columns, alice[0]))

    return Target(
        group_predicate=group,
        split_column=split,
        threshold=int(second_value),
        alice_value=int(top_value),
        group_size=int(group_size),
        alice_row=alice_row,
    )


def select_target(conn: duckdb.DuckDBPyConnection, table: str = "data") -> Target:
    """Walk the candidate list and return the first that isolates a unique outlier.

    Raises PreconditionError (never returns a bogus target) if none qualifies.
    """
    for group, split in _CANDIDATES:
        target = _try_candidate(conn, group, split, table)
        if target is not None:
            return target
    raise PreconditionError(
        "no candidate (group, split_column) had a uniquely-held in-group maximum; "
        "the differencing demo needs a natural single-person outlier and found none"
    )


def verify_precondition(
    conn: duckdb.DuckDBPyConnection, target: Target, table: str = "data"
) -> None:
    """Assert, against the private copy and before any query is issued, that query B
    excludes *exactly* Alice: ``COUNT(A) - COUNT(B) == 1`` and the single row in the
    symmetric difference is the selected Alice."""
    a, b = target.query_a(), target.query_b()

    def count(q: SumQuery) -> int:
        clauses, params = [], []
        for f in q.filters:
            clause, ps = _where(f)
            clauses.append(clause)
            params += ps
        where = " AND ".join(clauses)
        (n,) = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()
        return int(n)

    diff = count(a) - count(b)
    if diff != 1:
        raise PreconditionError(f"query B should exclude exactly Alice, but COUNT(A)-COUNT(B)={diff}")

    gsql, gparams = _where(target.group_predicate)
    symdiff = conn.execute(
        f"SELECT * FROM {table} WHERE {gsql} AND {target.split_column} > ?",
        [*gparams, target.threshold],
    ).fetchall()
    if len(symdiff) != 1:
        raise PreconditionError(f"split > T should select exactly Alice, selected {len(symdiff)} rows")
    columns = [d[0] for d in conn.description]
    if dict(zip(columns, symdiff[0])) != target.alice_row:
        raise PreconditionError("the row excluded by query B is not the selected Alice")


def load_private_data() -> duckdb.DuckDBPyConnection:
    """The attacker's own private copy of the data — outside the gateway (see module doc)."""
    return load_census()


def true_clamped_sum(
    conn: duckdb.DuckDBPyConnection, query: SumQuery, table: str = "data"
) -> int:
    """The *true* clamped SUM of query, computed by raw SQL outside the gateway.

    Clamps exactly as engine/executor.py does — GREATEST(LEAST(col, high), low) with the
    range from the same trusted schema — so the only difference between this and the
    engine's answer is the noise, not the estimand. Alice's split value is in range, so her
    clamped contribution equals her true value and the recovered figure is exact.
    """
    low, high = require_declared_range(query.column, ADULT_SCHEMA)
    clamped = f"GREATEST(LEAST({query.column}, {high!r}), {low!r})"
    clauses, params = [], []
    for f in query.filters:
        clause, ps = _where(f)
        clauses.append(clause)
        params += ps
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    (value,) = conn.execute(
        f"SELECT COALESCE(SUM({clamped}), 0) FROM {table}{where}", params
    ).fetchone()
    return int(value)


@dataclass(frozen=True)
class DpOffResult:
    """Recovering Alice with DP off: two true answers and their difference."""

    true_a: int
    true_b: int

    @property
    def recovered(self) -> int:
        return self.true_a - self.true_b


def recover_dp_off(conn: duckdb.DuckDBPyConnection, target: Target) -> DpOffResult:
    """With DP off: subtract the two *true* clamped answers. The difference is Alice's
    exact split value, because A and B differ by exactly her contribution."""
    return DpOffResult(
        true_a=true_clamped_sum(conn, target.query_a()),
        true_b=true_clamped_sum(conn, target.query_b()),
    )


def build_engine(
    conn: duckdb.DuckDBPyConnection,
    total_epsilon: float = TOTAL_EPSILON,
    identity: str = DEFAULT_IDENTITY,
    epoch: str = EPOCH,
    mechanism: LaplaceMechanism | None = None,
) -> Engine:
    """A real engine over the same data: real accountant on an EPHEMERAL in-memory budget
    store (never the deployment's data/budget.db).

    ``mechanism`` is the section 5.5 test-only seam and defaults to None: the demo and every
    running path leave it None, getting the real *unseeded* Laplace mechanism. Only the
    regression test passes a seeded mechanism, to make its distributional assertions
    deterministic. The seam is unreachable from the demo (main() never sets it), exactly
    as on the engine itself. This is the code the attack is up against."""
    accountant = BudgetAccountant(
        store=SQLiteBudgetStore(":memory:"),
        identity=identity,
        epoch=epoch,
        total_epsilon=total_epsilon,
    )
    return Engine(conn, ADULT_SCHEMA, accountant, mechanism=mechanism)


@dataclass(frozen=True)
class DpOnStats:
    """The differencing estimator D = A~ - B~ characterized over many DP-on trials.

    alice_value    the secret the attacker is trying to recover.
    theory_std     2 * Δf / ε = std(D) predicted by theory (see below).
    value_range    high - low of the split column's clamp range.
    diffs          the N sampled D values.
    """

    alice_value: int
    theory_std: float
    value_range: float
    diffs: tuple[float, ...]

    @property
    def empirical_std(self) -> float:
        return statistics.pstdev(self.diffs)

    @property
    def median_abs_error(self) -> float:
        """Median of |D - alice_value| — the typical recovery error."""
        return statistics.median(abs(d - self.alice_value) for d in self.diffs)

    @property
    def snr_ratio(self) -> float:
        """std(D) / value_range. Equals 2/ε regardless of the column, since Δf scales with
        the range: capital_gain is not "more garbage" than hours_per_week; only the
        recovered *number* differs, and a dollar figure is what makes the leak resonate."""
        return self.empirical_std / self.value_range

    @property
    def recovery_probability(self) -> float:
        """Fraction of trials landing within RECOVERY_BAND of Alice's true value."""
        hits = sum(1 for d in self.diffs if abs(d - self.alice_value) <= RECOVERY_BAND)
        return hits / len(self.diffs)


def dp_on_trials(
    conn: duckdb.DuckDBPyConnection,
    target: Target,
    epsilon: float = PER_QUERY_EPSILON,
    n_trials: int = N_TRIALS,
    mechanism: LaplaceMechanism | None = None,
) -> DpOnStats:
    """Run the differencing subtraction through the real engine `n_trials` times, fresh
    real noise each trial, and characterize the estimator.

    D = engine.answer(A).value - engine.answer(B).value = (A_true - B_true) + Lap(b) - Lap(b),
    with b = Δf/ε. So D - alice_value = Lap(b) - Lap(b): a difference of two independent
    Laplaces, mean 0, Var = 2b^2 + 2b^2 = 4b^2, hence std(D) = 2b = 2·Δf/ε.

    Each trial uses a *fresh* accountant with ample budget so that budget exhaustion never
    interferes with the noise statistics — the budget's role is demonstrated separately in
    budget_story().
    """
    delta_f = sensitivity(target.query_a(), ADULT_SCHEMA)
    low, high = require_declared_range(target.split_column, ADULT_SCHEMA)
    a, b = target.query_a(), target.query_b()

    diffs = []
    for _ in range(n_trials):
        # Enough budget for one A+B pair; a fresh accountant each trial so budget never
        # interferes with the noise statistics. mechanism is None on the running path.
        engine = build_engine(conn, total_epsilon=2 * epsilon + 1.0, mechanism=mechanism)
        ra = engine.answer(a, epsilon)
        rb = engine.answer(b, epsilon)
        assert isinstance(ra, DPResult) and isinstance(rb, DPResult)
        diffs.append(ra.value - rb.value)

    return DpOnStats(
        alice_value=target.alice_value,
        theory_std=2 * delta_f / epsilon,
        value_range=high - low,
        diffs=tuple(diffs),
    )


@dataclass(frozen=True)
class BudgetStory:
    """The averaging escalation dying against the budget, not the noise.

    per_query_eps   ε charged per release.
    total_eps       the (identity, epoch) budget.
    paid_pairs      how many full A+B differencing pairs were answered before a refusal.
    remaining       budget left when the escalation was refused.
    refused         whether a Refusal was actually returned (the point of the story).
    """

    per_query_eps: float
    total_eps: float
    paid_pairs: int
    remaining: float
    refused: bool


def budget_story(
    conn: duckdb.DuckDBPyConnection,
    target: Target,
    epsilon: float = PER_QUERY_EPSILON,
    total_epsilon: float = TOTAL_EPSILON,
) -> BudgetStory:
    """The attacker's escalation is "run the pair many times and average the noise away."
    One real accountant over the whole escalation charges ε per release, so after
    floor(total/ε) charges the budget REFUSES — capping how far averaging can drive the
    noise down. Noise alone would not stop a patient attacker; the budget bounds *total*
    disclosure regardless of the attacker's arithmetic.
    """
    engine = build_engine(conn, total_epsilon=total_epsilon)
    a, b = target.query_a(), target.query_b()

    paid_charges = 0
    refused = False
    # Alternate A, B, A, B, ... until the budget refuses one of them.
    for query in _alternating(a, b):
        result = engine.answer(query, epsilon)
        if isinstance(result, Refusal):
            refused = True
            remaining = result.remaining_budget
            break
        paid_charges += 1

    return BudgetStory(
        per_query_eps=epsilon,
        total_eps=total_epsilon,
        paid_pairs=paid_charges // 2,
        remaining=remaining,
        refused=refused,
    )


def _alternating(a: SumQuery, b: SumQuery):
    """A, B, A, B, ... forever — the repeated differencing pair the attacker issues."""
    while True:
        yield a
        yield b


def _describe_queries(target: Target) -> str:
    g = target.group_predicate
    return (
        f"  Query A:  SUM({target.split_column})  WHERE {g.column} {g.op} {g.value!r}\n"
        f"  Query B:  SUM({target.split_column})  WHERE {g.column} {g.op} {g.value!r} "
        f"AND {target.split_column} <= {target.threshold}\n"
        f"            (B is A with exactly one person — Alice — removed.)"
    )


def main() -> None:
    conn = load_private_data()

    target = select_target(conn)
    verify_precondition(conn, target)
    low, high = require_declared_range(target.split_column, ADULT_SCHEMA)

    print("=" * 78)
    print("DIFFERENCING ATTACK  —  aggregates alone do not protect an individual")
    print("=" * 78)
    print()
    print(f"Group G: {target.group_predicate.column} == {target.group_predicate.value!r} "
          f"({target.group_size} people)")
    print(f"Split column / estimand: {target.split_column}  (clamp range [{int(low)}, {int(high)}])")
    print(f"Threshold T (2nd-largest distinct {target.split_column} in G): {target.threshold}")
    print()
    print("Alice — the unique in-group holder of the maximum, isolated by the query pair:")
    for k, v in target.alice_row.items():
        print(f"    {k:<16} {v}")
    print()
    print("The two innocent-looking aggregate queries:")
    print(_describe_queries(target))
    print()
    print(f"Precondition verified on the private copy: query B excludes exactly Alice, "
          f"and her {target.split_column} is {target.alice_value}.")

    print()
    print("-" * 78)
    print("WITH DP OFF  —  subtracting two true aggregates recovers Alice exactly")
    print("-" * 78)
    off = recover_dp_off(conn, target)
    print(f"  true SUM(A)                = {off.true_a}")
    print(f"  true SUM(B)                = {off.true_b}")
    print(f"  A - B  (recovered value)   = {off.recovered}")
    print(f"  Alice's actual {target.split_column} = {target.alice_value}")
    match = "EXACT MATCH" if off.recovered == target.alice_value else "MISMATCH"
    print(f"  => {match}. Aggregates alone leaked Alice's exact private value.")

    print()
    print("-" * 78)
    print(f"WITH DP ON  —  the same subtraction over {N_TRIALS} real-engine trials is garbage")
    print("-" * 78)
    stats = dp_on_trials(conn, target)
    print(f"  Each release: true answer + Laplace(b), b = Δf/ε = {int(low)}..{int(high)} "
          f"range / ε={PER_QUERY_EPSILON}")
    print(f"  Theory:  D - alice = Lap(b) - Lap(b), std(D) = 2b = {stats.theory_std:,.0f}")
    print(f"  Empirical std(D)                 = {stats.empirical_std:,.0f}")
    print(f"  Median |D - alice|  (typical err) = {stats.median_abs_error:,.0f}  "
          f"(vs true value {stats.alice_value:,})")
    print(f"  noise std / value range          = {stats.snr_ratio:.1f}x  "
          f"(= 2/ε, independent of the column)")
    print(f"  P(recover within ${RECOVERY_BAND:,}) = {stats.recovery_probability:.4f}   "
          f"(with DP off this was 1.0)")
    print("  => The recovered number is noise. A single differencing tells the attacker "
          "almost nothing.")

    print()
    print("-" * 78)
    print("WHY THE BUDGET IS ALSO NEEDED  —  averaging the noise away dies against the budget")
    print("-" * 78)
    # First, show that a single differencing pair is charged for both releases.
    paid_engine = build_engine(conn)
    ra = paid_engine.answer(target.query_a(), PER_QUERY_EPSILON)
    rb = paid_engine.answer(target.query_b(), PER_QUERY_EPSILON)
    assert isinstance(ra, DPResult) and isinstance(rb, DPResult)
    print(f"  One A+B pair charged: remaining {TOTAL_EPSILON} -> {rb.remaining_budget:.2f} "
          f"(= total - 2·ε), both releases paid.")
    # Then, the escalation: repeat the pair until the budget refuses.
    story = budget_story(conn, target)
    print("  Escalation: issue the pair repeatedly to average the noise down.")
    print(f"    budget {story.total_eps} at ε={story.per_query_eps} => "
          f"{story.paid_pairs} paid pairs, then REFUSED (remaining {story.remaining:.2f} < ε).")
    print("  => The accountant caps total disclosure regardless of the attacker's "
          "arithmetic. Noise spoils one query; the budget stops the averaging attack.")
    print()
    print("Both the noise and the budget are necessary — neither alone tells the whole "
          "story.\n(The crude 'group minus Alice' filter pair is separately blocked at the "
          "API by the\nnarrowing guard; that is defense-in-depth, demonstrated by the "
          "trust-boundary tests,\nnot part of the DP guarantee shown here.)")


if __name__ == "__main__":
    main()
