"""zCDP hybrid-composition tests (DESIGN.md section 5.4, v2).

Red-first, per the repository contract: these are written to fail before the hybrid
rule exists, so the capacity win and the migration safety are demonstrably *caught* by
a test rather than asserted after the fact.

The two guarantees encoded here:

  - Under pure-epsilon sequential composition, k identical queries at per-query epsilon0
    exhaust the budget at k = floor(epsilon_total / epsilon0). Under the hybrid
    min(pure, zCDP) rule at the same (epsilon_total, delta) budget, the same queries are
    admitted up to the analytically predicted zCDP capacity — strictly larger below the
    break-even — while never admitting fewer than the pure rule would (no regression at
    the current default epsilon).

  - Switching the persisted composition rule cannot silently grant budget: a v1 store
    migrates without increasing anyone's remaining pure-epsilon capacity, a version flip
    is lossless for the epsilon ledger, and an incompatible rule reading the store hard
    fails rather than reinterpreting one accounting's ledger as another's.

The expected query counts are derived here from the zCDP -> (epsilon, delta) conversion,
independently of the production accountant, so the test is a real check and not a mirror
of the implementation.
"""

from __future__ import annotations

import math

import pytest

from engine.accountant import (
    BudgetAccountant,
    BudgetPolicy,
    ChargeResult,
    CompositionRule,
    HybridZCDPComposition,
    PureEpsilonSequential,
)
from engine.budget_store import BudgetStateError, SQLiteBudgetStore

# The bundled Adult deployment: total budget 5.0 at delta = 1e-6 (see api/policy.py).
EPSILON_TOTAL = 5.0
DELTA = 1e-6


def _rho_cap(total_epsilon: float, delta: float) -> float:
    """Largest rho whose zCDP->(epsilon, delta) conversion still fits total_epsilon.

    Solve rho + 2*sqrt(rho * ln(1/delta)) = total_epsilon for rho. With L = ln(1/delta)
    and x = sqrt(rho) this is x^2 + 2*sqrt(L)*x - total_epsilon = 0, whose positive root
    gives sqrt(rho) = sqrt(L + total_epsilon) - sqrt(L). Derived independently of the
    production helper so this test cannot rubber-stamp a wrong one.
    """
    L = math.log(1.0 / delta)
    return (math.sqrt(L + total_epsilon) - math.sqrt(L)) ** 2


def _k_pure(total_epsilon: float, eps0: float) -> int:
    return math.floor(total_epsilon / eps0)


def _k_zcdp(total_epsilon: float, delta: float, eps0: float) -> int:
    # k queries at eps0 cost rho = k * eps0^2 / 2; admissible while rho <= rho_cap.
    return math.floor(_rho_cap(total_epsilon, delta) / (eps0 ** 2 / 2.0))


@pytest.fixture()
def store(tmp_path):
    s = SQLiteBudgetStore(tmp_path / "budget.db")
    yield s
    s.close()


def _pure(store, total_epsilon=EPSILON_TOTAL):
    return BudgetAccountant(
        store=store, identity="alice", epoch="e1", total_epsilon=total_epsilon
    )


def _hybrid(store, total_epsilon=EPSILON_TOTAL, delta=DELTA):
    return BudgetAccountant(
        store=store,
        identity="alice",
        epoch="e1",
        total_epsilon=total_epsilon,
        delta=delta,
        rule=HybridZCDPComposition(),
    )


def _charge_until_denied(acct, cost, limit) -> int:
    """Charge `cost` repeatedly; return how many charges were ALLOWED before the first
    DENIED. `limit` guards against an accountant that never refuses."""
    allowed = 0
    for _ in range(limit):
        if acct.charge(cost) is ChargeResult.ALLOWED:
            allowed += 1
        else:
            return allowed
    raise AssertionError(f"budget never exhausted within {limit} charges")


# --- the capacity win ----------------------------------------------------------------


def test_pure_rule_exhausts_at_floor_epsilon_total_over_eps0(store) -> None:
    eps0 = 0.05
    expected = _k_pure(EPSILON_TOTAL, eps0)  # 5.0 / 0.05 = 100
    admitted = _charge_until_denied(_pure(store), eps0, limit=expected + 50)
    assert admitted == expected


def test_zcdp_admits_analytically_predicted_more_queries(store) -> None:
    eps0 = 0.05  # small per-query epsilon: well below the break-even, so zCDP wins
    k_pure = _k_pure(EPSILON_TOTAL, eps0)          # 100
    k_zcdp = _k_zcdp(EPSILON_TOTAL, DELTA, eps0)   # 308

    # The whole point: at this epsilon the tighter accounting admits strictly more.
    assert k_zcdp > k_pure

    admitted = _charge_until_denied(_hybrid(store), eps0, limit=k_zcdp + 50)
    assert admitted == k_zcdp


def test_hybrid_never_worse_than_pure_at_default_epsilon(store) -> None:
    # At the pre-v2 default epsilon (0.25), zCDP *alone* would admit fewer queries than
    # pure summation (12 vs 20). The hybrid takes the max, so it must still admit 20 —
    # this is the regression the min(pure, zCDP) rule exists to prevent.
    eps0 = 0.25
    k_pure = _k_pure(EPSILON_TOTAL, eps0)          # 20
    k_zcdp = _k_zcdp(EPSILON_TOTAL, DELTA, eps0)   # 12
    assert k_zcdp < k_pure

    admitted = _charge_until_denied(_hybrid(store), eps0, limit=k_pure + 50)
    assert admitted == k_pure


# --- mixing rules within one (identity, epoch) ---------------------------------------


class _IncompatibleRule:
    """A stand-in for a future accountant (e.g. RDP) whose ledgers do not coincide with
    the pure/zCDP columns and which therefore refuses to read their state."""

    name = "rdp-grid"

    def ledgers(self):
        return ("spent_rho_grid",)

    def reads_tag(self, tag: str) -> bool:
        return tag == self.name

    def initial_state(self):
        return {"spent_rho_grid": 0.0}


def test_mixing_rules_within_identity_epoch_is_rejected(store) -> None:
    # Spend under the hybrid rule, tagging the row "hybrid-zcdp".
    assert _hybrid(store).charge(0.25) is ChargeResult.ALLOWED

    # A rule that does not accept that tag must hard fail rather than reinterpret the
    # persisted ledgers as its own — you cannot mix accountings in one (identity, epoch).
    with pytest.raises(BudgetStateError):
        store.get_state("alice", "e1", _IncompatibleRule())


# --- migration safety ----------------------------------------------------------------


def test_v1_store_migrates_without_granting_budget(tmp_path) -> None:
    """A v1 store (single `spent REAL`) opened by the v2 code must migrate in place
    without increasing anyone's remaining capacity under the pure ledger."""
    import sqlite3

    db = tmp_path / "v1.db"
    raw = sqlite3.connect(str(db))
    raw.execute(
        "CREATE TABLE budget (identity TEXT NOT NULL, epoch TEXT NOT NULL, "
        "spent REAL NOT NULL DEFAULT 0.0, PRIMARY KEY (identity, epoch))"
    )
    raw.execute("INSERT INTO budget VALUES ('alice', 'e1', 4.5)")
    raw.commit()
    raw.close()

    store = SQLiteBudgetStore(db)  # opens and migrates the v1 schema
    try:
        # Pure ledger is preserved exactly: 4.5 of 5.0 spent, 0.5 remaining, not reset.
        assert _pure(store).remaining() == pytest.approx(0.5)

        # The zCDP ledger is seeded conservatively (all recorded spend in one query:
        # rho = spent^2 / 2), so the migration cannot understate loss either.
        hybrid_state = store.get_state("alice", "e1", HybridZCDPComposition())
        assert hybrid_state["spent_rho"] == pytest.approx(4.5 ** 2 / 2.0)
    finally:
        store.close()


def test_rule_version_flip_is_lossless_for_spent_epsilon(store) -> None:
    """Flipping the active rule back and forth never loses the epsilon ledger, so a
    rollback to v1 is safe by construction."""
    _hybrid(store).charge(0.25)
    _hybrid(store).charge(0.25)

    # A v1 (pure) reader sees the faithfully maintained epsilon sum...
    assert _pure(store).remaining() == pytest.approx(EPSILON_TOTAL - 0.5)

    # ...and flipping back to hybrid still reads the same epsilon ledger.
    state = store.get_state("alice", "e1", HybridZCDPComposition())
    assert state["spent_epsilon"] == pytest.approx(0.5)


def test_pure_and_hybrid_satisfy_the_rule_protocol() -> None:
    for rule in (PureEpsilonSequential(), HybridZCDPComposition()):
        assert isinstance(rule, CompositionRule)


def test_hybrid_report_exposes_both_ledgers(store) -> None:
    acct = _hybrid(store)
    acct.charge(0.05)
    report = acct.report()
    names = {ledger.name for ledger in report.ledgers}
    assert names == {"spent_epsilon", "spent_rho"}
    assert report.delta == pytest.approx(DELTA)
    assert 0.0 <= report.best_remaining_fraction <= 1.0
    # One 0.05 charge is a rounding error against either cap: plenty remaining.
    assert acct.can_afford(0.05)


def test_policy_carries_epsilon_and_delta() -> None:
    policy = BudgetPolicy(total_epsilon=5.0, delta=1e-6)
    assert policy.total_epsilon == 5.0
    assert policy.delta == 1e-6
