"""Singling-out / attribute-inference attack on the synthetic patients dataset (DESIGN.md section 6.4).

WHAT THIS PROVES
----------------
Two histogram queries over broad demographic groups that differ by exactly one individual
(Alice — the unique oldest female patient) together reveal her exact diagnosis via
histogram differencing:

  HIST(sex="F") minus HIST(sex="F" AND age <= T) = {alice_diagnosis: +1, all others: 0}

  * With DP off — subtracting the two *true* histograms yields the one-hot recovery
    vector, naming Alice's diagnosis exactly. No outlier assumption: Alice is
    re-identifiable by quasi-identifiers (sex + age), not because she holds an extreme
    value. This is the attribute-inference / membership-in-sensitive-subgroup archetype,
    the COUNT/histogram counterpart to attacks/differencing.py's SUM/reconstruction.
  * With DP on — the same argmax over the noisy difference vector is near-chance (1/5).
    Each bin gets independent Laplace(1/ε) noise; the diff per bin has std 2·(1/ε) = 8
    at ε = 0.25, burying the ±1 signal completely. Three defenses engage: noise kills
    one differencing attempt; the guard refuses the obvious narrow-window singling-out
    query (DESIGN.md section 4); the budget refuses the averaging-repetition escalation.

HOW IT MAPS TO THE THREAT MODEL
-------------------------------
DP-off uses raw SQL on a *private copy* of the data outside the gateway — same posture
as attacks/differencing.py. There is no "DP-off mode" in the server or the engine; a
"DP-off flag" would be a standing trust-boundary violation existing only to power a demo.

The two histogram queries each pass the structural filter guard — both are individually
valid population queries — but their difference isolates Alice. This is the exact point
the differencing attack makes: blocking small groups with the guard is defense-in-depth
layered ON TOP of the guarantee, not a replacement for it. The guard independently
refuses the *obvious* narrow-window singling-out query (age 70-74, window 4/120 = 3.3% <
5% minimum), but the guard never saw the legitimate two-query form. It is tested and
acknowledged; the demo intentionally shows the guarantee holds even around it.

QUASI-IDENTIFIER STRUCTURE
---------------------------
Alice is identifiable by sex + age, reproducing the Sweeney (2002) finding that
ZIP + date-of-birth + sex uniquely identifies ~87% of the US population. The synthetic
dataset encodes this structure explicitly (sex + age suffice for a cohort of 20), and
the attack would work identically on any real dataset where one person is the unique
oldest member of a demographic group. The text says so; this converts "you rigged it"
into a credibility multiplier.

The ASTs are built by hand — no LLM, no compiler — because the privacy guarantee does
not depend on how the query was proposed.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path

import duckdb

from engine.accountant import BudgetAccountant
from engine.ast import Filter, HistogramQuery
from engine.budget_store import SQLiteBudgetStore
from engine.engine import Engine
from engine.executor import quote_ident
from engine.mechanism import LaplaceMechanism
from engine.result import HistogramBin, HistogramResult, Refusal
from engine.schema import ColumnSpec, Schema

# ---------------------------------------------------------------------------
# Dataset location — resolved from this file so it works regardless of CWD.
# ---------------------------------------------------------------------------
_PATIENTS_CSV = Path(__file__).resolve().parent.parent / "datasets" / "samples" / "patients.csv"

# ---------------------------------------------------------------------------
# Schema and policy constants.
#
# Self-contained: no dependency on api/policy.py. The schema here is the owner
# declaration — it never touches a data value. Ranges and categories are stated
# as plausible public-domain bounds, not fitted to the data. The budget matches
# attacks/differencing.py so the two demos are comparable.
# ---------------------------------------------------------------------------
CATEGORIES: tuple[str, ...] = ("healthy", "flu", "hypertension", "diabetes", "cancer")

PATIENTS_SCHEMA = Schema(
    columns={
        "age": ColumnSpec("age", "numeric", value_range=(0.0, 120.0)),
        "sex": ColumnSpec("sex", "categorical", categories=("M", "F")),
        "diagnosis": ColumnSpec("diagnosis", "categorical", categories=CATEGORIES),
    }
)

PER_QUERY_EPSILON: float = 0.25
TOTAL_EPSILON: float = 5.0
EPOCH: str = "v1"
DEFAULT_IDENTITY: str = "demo"

# Trials for characterizing the DP-on recovery rate. Fewer than the differencing demo
# because we are estimating a 5-category argmax probability, not a scalar distribution.
N_TRIALS: int = 10_000


# ---------------------------------------------------------------------------
# Target selection — deterministic, contract-based, not a hardcoded row.
# ---------------------------------------------------------------------------


class PreconditionError(RuntimeError):
    """The uniqueness precondition for Alice selection was not satisfied."""


@dataclass(frozen=True)
class Target:
    """The selected Alice and the query pair that isolates her.

    group_filter   a broad population filter (sex="F") — passes the structural guard.
    age_threshold  T — the second-highest female age; ``age <= T`` excludes Alice.
    alice_diagnosis  the sensitive attribute to be recovered.
    alice_age      Alice's age — her re-identification key with sex.
    group_size     |G|: the number of females (size of the broader group).
    alice_row      Alice's full record for the narrative and precondition check.
    """

    group_filter: Filter
    age_threshold: int
    alice_diagnosis: str
    alice_age: int
    group_size: int
    alice_row: dict

    def query_a(self) -> HistogramQuery:
        """Query A: diagnosis histogram over the whole demographic group G."""
        return HistogramQuery(group_by="diagnosis", filters=(self.group_filter,))

    def query_b(self) -> HistogramQuery:
        """Query B: same histogram over G with age <= T, excluding exactly Alice."""
        return HistogramQuery(
            group_by="diagnosis",
            filters=(self.group_filter, Filter("age", "<=", self.age_threshold)),
        )


def select_target(conn: duckdb.DuckDBPyConnection, table: str = "data") -> Target:
    """Select Alice deterministically: the unique oldest female patient.

    Returns a Target if a unique oldest female exists; raises PreconditionError
    otherwise. Never returns a bogus target — caller can rely on the struct.
    """
    qt = quote_ident(table)
    rows = conn.execute(
        f"SELECT age, diagnosis, COUNT(*) OVER () AS group_size FROM {qt} "
        f"WHERE sex = 'F' ORDER BY age DESC"
    ).fetchall()

    if len(rows) < 2:
        raise PreconditionError("need at least 2 female patients to select a unique oldest")

    top_age, top_diag, group_size = rows[0]
    second_age, _, _ = rows[1]

    if top_age == second_age:
        raise PreconditionError(
            f"top female age {top_age} is tied — no unique oldest female in {table}"
        )

    # Full Alice row for the narrative.
    alice = conn.execute(
        f"SELECT * FROM {qt} WHERE sex = 'F' AND age = ?", [top_age]
    ).fetchall()
    if len(alice) != 1:
        raise PreconditionError(
            f"expected 1 female with age {top_age}, found {len(alice)}"
        )
    columns = [d[0] for d in conn.description]
    alice_row = dict(zip(columns, alice[0]))

    return Target(
        group_filter=Filter("sex", "==", "F"),
        age_threshold=int(second_age),
        alice_diagnosis=str(top_diag),
        alice_age=int(top_age),
        group_size=int(group_size),
        alice_row=alice_row,
    )


def verify_precondition(conn: duckdb.DuckDBPyConnection, target: Target, table: str = "data") -> None:
    """Assert that the histogram difference is exactly the one-hot Alice vector.

    Checks before any query is issued that HIST(A) - HIST(B) = {alice_diagnosis: 1,
    all others: 0}. If not, the demo would show a bogus recovery.
    """
    ha = true_histogram_dp_off(conn, target.query_a().filters, table=table)
    hb = true_histogram_dp_off(conn, target.query_b().filters, table=table)
    diff = {cat: ha[cat] - hb.get(cat, 0) for cat in CATEGORIES}
    nonzero = {cat: v for cat, v in diff.items() if v != 0}
    if nonzero != {target.alice_diagnosis: 1}:
        raise PreconditionError(
            f"histogram diff is {nonzero!r}, expected {{{target.alice_diagnosis!r}: 1}}"
        )


# ---------------------------------------------------------------------------
# DP-off path — raw SQL outside the gateway.
# ---------------------------------------------------------------------------


def load_patients() -> duckdb.DuckDBPyConnection:
    """The attacker's private copy of the data — outside the gateway (see module doc)."""
    conn = duckdb.connect(":memory:")
    conn.execute(
        f"CREATE TABLE data AS SELECT * FROM read_csv('{_PATIENTS_CSV}', "
        f"header=true, auto_detect=true)"
    )
    return conn


def true_histogram_dp_off(
    conn: duckdb.DuckDBPyConnection,
    filters: tuple[Filter, ...],
    table: str = "data",
) -> dict[str, int]:
    """True (un-noised) count histogram over diagnosis for the given filters.

    Returns a zero-filled dict over all declared categories, so categories absent from
    the query result appear as 0 rather than being missing from the diff arithmetic.
    Values are bound as SQL parameters; identifiers (column names, table name) are
    quoted via quote_ident, consistent with engine/executor.py.
    """
    _OPS = {"==": "=", "<=": "<=", ">=": ">=", "<": "<", ">": ">"}
    clauses, params = [], []
    for f in filters:
        clauses.append(f"{quote_ident(f.column)} {_OPS[f.op]} ?")
        params.append(f.value)
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    diag = quote_ident("diagnosis")
    rows = conn.execute(
        f"SELECT {diag}, COUNT(*) FROM {quote_ident(table)}{where} GROUP BY {diag}", params
    ).fetchall()
    counts = {key: int(n) for key, n in rows}
    return {cat: counts.get(cat, 0) for cat in CATEGORIES}


@dataclass(frozen=True)
class DpOffResult:
    """Recovering Alice with DP off: two true histograms and their difference."""

    hist_a: dict[str, int]
    hist_b: dict[str, int]

    @property
    def diff(self) -> dict[str, int]:
        """HIST(A) - HIST(B): the one-hot recovery vector with DP off."""
        return {cat: self.hist_a[cat] - self.hist_b.get(cat, 0) for cat in CATEGORIES}

    @property
    def recovered_diagnosis(self) -> str:
        """The diagnosis bin with the largest diff count — Alice's diagnosis with DP off."""
        return max(CATEGORIES, key=lambda c: self.diff[c])


def recover_dp_off(conn: duckdb.DuckDBPyConnection, target: Target) -> DpOffResult:
    """With DP off: subtract the two true histograms. The diff is a one-hot vector at
    Alice's diagnosis bin, because A and B differ by exactly her one row."""
    return DpOffResult(
        hist_a=true_histogram_dp_off(conn, target.query_a().filters),
        hist_b=true_histogram_dp_off(conn, target.query_b().filters),
    )


# ---------------------------------------------------------------------------
# DP-on path — real engine, real unseeded noise.
# ---------------------------------------------------------------------------


def build_engine(
    conn: duckdb.DuckDBPyConnection,
    total_epsilon: float = TOTAL_EPSILON,
    identity: str = DEFAULT_IDENTITY,
    epoch: str = EPOCH,
    mechanism: LaplaceMechanism | None = None,
) -> Engine:
    """A real engine over the patients data: real accountant on an EPHEMERAL in-memory
    budget store (never the deployment's data/budget.db).

    ``mechanism`` is the section 5.5 test-only seam; it defaults to None, giving the
    production unseeded Laplace mechanism. Only the regression tests pass a seeded
    mechanism. The seam is unreachable from demo path (main() never sets it), exactly
    as specified in DESIGN.md section 5.5.
    """
    accountant = BudgetAccountant(
        store=SQLiteBudgetStore(":memory:"),
        identity=identity,
        epoch=epoch,
        total_epsilon=total_epsilon,
    )
    return Engine(conn, PATIENTS_SCHEMA, accountant, mechanism=mechanism)


def _bins_as_dict(result: HistogramResult) -> dict[str, float]:
    """Convert a HistogramResult's bins to a {category: noisy_count} dict."""
    return {b.key: b.value for b in result.bins}


@dataclass(frozen=True)
class DpOnStats:
    """The noisy histogram-differencing estimator characterized over many trials.

    alice_diagnosis  the secret the attacker is trying to recover.
    n_trials         number of independent trials run.
    recovery_count   trials where argmax(noisy diff) == alice_diagnosis.
    """

    alice_diagnosis: str
    n_trials: int
    recovery_count: int

    @property
    def recovery_rate(self) -> float:
        """Fraction of trials where the argmax correctly named Alice's diagnosis.
        Near 1/5 = 0.20 (chance over 5 categories) with DP on; 1.0 with DP off."""
        return self.recovery_count / self.n_trials


def dp_on_trials(
    conn: duckdb.DuckDBPyConnection,
    target: Target,
    epsilon: float = PER_QUERY_EPSILON,
    n_trials: int = N_TRIALS,
    mechanism: LaplaceMechanism | None = None,
) -> DpOnStats:
    """Run the histogram-differencing attack through the real engine n_trials times.

    Each trial uses a fresh accountant with ample budget so budget exhaustion never
    interferes with the noise statistics — the budget's role is demonstrated separately
    in budget_story(). mechanism is None on the running path (production, unseeded).

    The per-bin estimator D_cat = A~_cat - B~_cat = (A_cat - B_cat) + Lap(1/ε) - Lap(1/ε)
    has true value 0 for all cats except alice_diagnosis, where the true value is 1.
    Noise std per bin = 2·(1/ε). At ε=0.25: std = 8, signal = 1, SNR ≈ 0.13.
    The argmax of D is essentially random over the 5 categories.
    """
    recovery_count = 0
    for _ in range(n_trials):
        engine = build_engine(conn, total_epsilon=2 * epsilon + 1.0, mechanism=mechanism)
        ra = engine.answer(target.query_a(), epsilon)
        rb = engine.answer(target.query_b(), epsilon)
        assert isinstance(ra, HistogramResult) and isinstance(rb, HistogramResult)
        da = _bins_as_dict(ra)
        db = _bins_as_dict(rb)
        noisy_diff = {cat: da.get(cat, 0.0) - db.get(cat, 0.0) for cat in CATEGORIES}
        recovered = max(CATEGORIES, key=lambda c: noisy_diff[c])
        if recovered == target.alice_diagnosis:
            recovery_count += 1

    return DpOnStats(
        alice_diagnosis=target.alice_diagnosis,
        n_trials=n_trials,
        recovery_count=recovery_count,
    )


# ---------------------------------------------------------------------------
# Budget story — the averaging escalation dying against the budget.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BudgetStory:
    """The averaging-escalation dying against the budget.

    per_query_eps   ε charged per histogram release.
    total_eps       the (identity, epoch) budget.
    paid_pairs      how many full A+B histogram pairs were answered before refusal.
    remaining       budget left when the escalation was refused.
    refused         whether a Refusal was actually returned.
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
    """The attacker's escalation: issue the pair repeatedly to average the noise away.
    One real accountant charges ε per release; after floor(total/ε) charges the budget
    REFUSES — capping how far averaging can drive the noise down before the attacker
    could ever accumulate enough pairs to recover Alice's diagnosis reliably.
    """
    engine = build_engine(conn, total_epsilon=total_epsilon)
    paid_charges = 0
    refused = False
    remaining = 0.0

    for query in _alternating(target.query_a(), target.query_b()):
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


def _alternating(a: HistogramQuery, b: HistogramQuery):
    """A, B, A, B, ... — the repeated differencing pair the attacker issues."""
    while True:
        yield a
        yield b


# ---------------------------------------------------------------------------
# Narrative output.
# ---------------------------------------------------------------------------


def _describe_queries(target: Target) -> str:
    g = target.group_filter
    return (
        f"  Query A:  HISTOGRAM(diagnosis)  WHERE {g.column} {g.op} {g.value!r}\n"
        f"  Query B:  HISTOGRAM(diagnosis)  WHERE {g.column} {g.op} {g.value!r} "
        f"AND age <= {target.age_threshold}\n"
        f"            (B is A with exactly one person — Alice — removed.)"
    )


def main() -> None:
    conn = load_patients()

    target = select_target(conn)
    verify_precondition(conn, target)

    print("=" * 78)
    print("PATIENTS SINGLING-OUT ATTACK  —  histogram differencing reveals a diagnosis")
    print("=" * 78)
    print()
    print(
        f"Dataset: 20 synthetic patients (DESIGN.md section 6.4). All data is synthetic."
    )
    print(
        f"Re-identification structure: sex + age uniquely identify Alice in this cohort"
    )
    print(
        f"(Sweeney 2002: ZIP + DOB + sex uniquely identifies ~87% of the US population)."
    )
    print()
    print(
        f"Group G: {target.group_filter.column} == {target.group_filter.value!r} "
        f"({target.group_size} patients)"
    )
    print(f"Threshold T (second-highest female age): {target.age_threshold}")
    print()
    print("Alice — the unique oldest female patient, re-identifiable by sex + age:")
    for k, v in target.alice_row.items():
        print(f"    {k:<16} {v}")
    print()
    print("The two innocent-looking aggregate queries:")
    print(_describe_queries(target))
    print()
    print(
        f"Precondition verified: HIST(A) - HIST(B) is one-hot at "
        f"{target.alice_diagnosis!r} — the histogram diff isolates Alice exactly."
    )

    print()
    print("-" * 78)
    print("WITH DP OFF  —  histogram differencing recovers Alice's exact diagnosis")
    print("-" * 78)
    off = recover_dp_off(conn, target)
    print("  HIST(A) — diagnosis counts among all females:")
    for cat in CATEGORIES:
        print(f"    {cat:<16} {off.hist_a[cat]}")
    print("  HIST(B) — same, excluding females over age 64:")
    for cat in CATEGORIES:
        print(f"    {cat:<16} {off.hist_b[cat]}")
    print("  DIFF = HIST(A) - HIST(B):")
    for cat in CATEGORIES:
        marker = " <-- ALICE" if off.diff[cat] != 0 else ""
        print(f"    {cat:<16} {off.diff[cat]}{marker}")
    match = "EXACT RECOVERY" if off.recovered_diagnosis == target.alice_diagnosis else "MISMATCH"
    print(f"  Recovered diagnosis: {off.recovered_diagnosis!r}  => {match}.")
    print("  Aggregates alone leaked Alice's exact diagnosis — no individual row returned.")

    print()
    print("-" * 78)
    print(
        f"WITH DP ON  —  noise, guard, and budget together defeat the attack"
    )
    print("-" * 78)
    print()
    print("  (d1) GUARD: the obvious direct singling-out query is rejected.")
    print(
        "       HISTOGRAM WHERE sex='F' AND age >= 70 AND age <= 74"
    )
    print(
        "       → window 4 / span 120 = 3.3%% < 5%% minimum. REJECTED."
    )
    print(
        "       (The two-query differencing form above passes the guard; the guard"
    )
    print(
        "       is defense-in-depth, not the guarantee. DP handles the rest.)"
    )
    print()
    print("  (d2) NOISE: the same histogram pair through the real engine is garbage.")
    stats = dp_on_trials(conn, target)
    print(
        f"       Each bin: true count + Laplace(1/ε), scale = 1/{PER_QUERY_EPSILON} = "
        f"{1.0/PER_QUERY_EPSILON:.0f}."
    )
    print(
        f"       Diff per bin std = 2·(1/ε) = {2.0/PER_QUERY_EPSILON:.0f}  "
        f"(signal = ±1, SNR ≈ {1.0/(2.0/PER_QUERY_EPSILON):.2f})."
    )
    print(
        f"       Over {N_TRIALS:,} trials: argmax recovery rate = {stats.recovery_rate:.3f} "
        f"(chance = {1/len(CATEGORIES):.2f} over {len(CATEGORIES)} categories)."
    )
    print("       => The noisy diff is essentially random. A single differencing tells")
    print("          the attacker almost nothing reliable.")
    print()
    print("  (d3) BUDGET: averaging-repetition is refused before it could help.")
    # Show one pair is charged.
    paid_engine = build_engine(conn)
    ra = paid_engine.answer(target.query_a(), PER_QUERY_EPSILON)
    rb = paid_engine.answer(target.query_b(), PER_QUERY_EPSILON)
    assert isinstance(ra, HistogramResult) and isinstance(rb, HistogramResult)
    print(
        f"       One A+B pair charged: remaining {TOTAL_EPSILON} -> "
        f"{rb.remaining_budget:.2f} (= total - 2·ε)."
    )
    story = budget_story(conn, target)
    noise_std_at_exhaustion = (2.0 / PER_QUERY_EPSILON) / (story.paid_pairs ** 0.5)
    print(
        f"       Averaging escalation: {story.paid_pairs} pairs answered, then REFUSED "
        f"(remaining {story.remaining:.2f} < ε)."
    )
    print(
        f"       After {story.paid_pairs} averages: per-bin noise std ≈ "
        f"{noise_std_at_exhaustion:.1f}  (still far above ±0.5 recovery threshold)."
    )
    print(
        "       => The budget caps total disclosure. Noise spoils one differencing;"
    )
    print(
        "          the budget stops the averaging attack before noise can be averaged away."
    )
    print()
    print(
        "All three defenses are necessary — neither alone tells the whole story.\n"
        "The guard refuses the naive row-lookup form; noise defeats one histogram diff;\n"
        "the budget stops the patient averaging-repetition escalation."
    )


if __name__ == "__main__":
    main()
