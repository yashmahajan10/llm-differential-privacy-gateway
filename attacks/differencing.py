"""Differencing attack demo (DESIGN.md §6.1).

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
demo). It models a §3 attacker who holds the data and asks whether the *gateway* leaks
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
trust-boundary tests (§8); we cross-reference it, we do not re-demo it.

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

from dataclasses import dataclass

import duckdb

from api.data import load_census
from api.policy import ADULT_SCHEMA
from engine.ast import Filter, SumQuery
from engine.sensitivity import require_declared_range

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


if __name__ == "__main__":
    main()
