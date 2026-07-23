"""section 8 budget-decrement-and-refusal test and anti-reset test.

These encode the two budget guarantees from DESIGN.md section 5.4:

  - epsilon is charged per query and the total spent is the SUM under v1 sequential
    composition; an exhausted budget REFUSES (denies) rather than letting a degraded
    answer out, and a denied charge deducts nothing.
  - budget is persisted keyed to identity/epoch, not to a session/connection, so
    reconnecting or starting a new session does NOT restore it.
"""

from __future__ import annotations

import pytest

from engine.accountant import BudgetAccountant, ChargeResult
from engine.budget_store import SQLiteBudgetStore


@pytest.fixture()
def store(tmp_path):
    s = SQLiteBudgetStore(tmp_path / "budget.db")
    yield s
    s.close()


# --- budget-decrement and refusal ---------------------------------------------------


def test_epsilon_charged_per_query_and_totals_as_sum(store) -> None:
    acct = BudgetAccountant(store=store, identity="alice", epoch="e1", total_epsilon=1.0)
    assert acct.remaining() == 1.0

    assert acct.charge(0.3) is ChargeResult.ALLOWED
    assert acct.remaining() == pytest.approx(0.7)

    assert acct.charge(0.2) is ChargeResult.ALLOWED
    assert acct.remaining() == pytest.approx(0.5)

    # v1 composition: total spent is the plain sum of the per-query costs.
    assert acct.remaining() == pytest.approx(1.0 - (0.3 + 0.2))


def test_exhausted_budget_refuses_and_does_not_deduct(store) -> None:
    acct = BudgetAccountant(store=store, identity="bob", epoch="e1", total_epsilon=0.5)
    assert acct.charge(0.5) is ChargeResult.ALLOWED
    assert acct.remaining() == pytest.approx(0.0)

    # Exhausted: the next query is REFUSED, not answered with extra noise. The
    # accountant's only "no" is a denial; there is no degraded-answer path.
    before = acct.remaining()
    assert acct.charge(0.1) is ChargeResult.DENIED
    assert acct.remaining() == before  # a denied charge deducts nothing
    assert acct.charge(0.1) is ChargeResult.DENIED  # still refused; no recovery


def test_overspending_charge_is_denied_atomically(store) -> None:
    acct = BudgetAccountant(store=store, identity="carol", epoch="e1", total_epsilon=1.0)
    assert acct.charge(0.6) is ChargeResult.ALLOWED

    # 0.6 + 0.6 = 1.2 > 1.0: denied, and the already-spent 0.6 is left untouched.
    assert acct.charge(0.6) is ChargeResult.DENIED
    assert acct.remaining() == pytest.approx(0.4)

    # A charge that fits still succeeds afterwards.
    assert acct.charge(0.4) is ChargeResult.ALLOWED
    assert acct.remaining() == pytest.approx(0.0)


def test_nonpositive_charge_is_a_programming_error(store) -> None:
    acct = BudgetAccountant(store=store, identity="dave", epoch="e1", total_epsilon=1.0)
    with pytest.raises(ValueError):
        acct.charge(0.0)
    with pytest.raises(ValueError):
        acct.charge(-0.1)


# --- anti-reset ---------------------------------------------------------------------


def test_budget_does_not_reset_on_new_session(tmp_path) -> None:
    db = tmp_path / "budget.db"

    # Session 1: exhaust alice's budget, then "disconnect".
    store1 = SQLiteBudgetStore(db)
    acct1 = BudgetAccountant(store=store1, identity="alice", epoch="2026-Q2", total_epsilon=1.0)
    assert acct1.charge(1.0) is ChargeResult.ALLOWED
    assert acct1.remaining() == pytest.approx(0.0)
    store1.close()

    # Session 2: a brand-new store + accountant over the SAME persisted file, the way
    # a reconnect or reopened UI would look. Budget must NOT be restored.
    store2 = SQLiteBudgetStore(db)
    acct2 = BudgetAccountant(store=store2, identity="alice", epoch="2026-Q2", total_epsilon=1.0)
    assert acct2.remaining() == pytest.approx(0.0)
    assert acct2.charge(0.1) is ChargeResult.DENIED
    store2.close()


def test_budget_keyed_to_identity_and_epoch(store) -> None:
    alice = BudgetAccountant(store=store, identity="alice", epoch="e1", total_epsilon=1.0)
    assert alice.charge(1.0) is ChargeResult.ALLOWED

    # A different identity has its own full budget...
    bob = BudgetAccountant(store=store, identity="bob", epoch="e1", total_epsilon=1.0)
    assert bob.remaining() == pytest.approx(1.0)
    assert bob.charge(0.5) is ChargeResult.ALLOWED

    # ...and a different epoch for the same identity is also fresh.
    alice_next = BudgetAccountant(store=store, identity="alice", epoch="e2", total_epsilon=1.0)
    assert alice_next.remaining() == pytest.approx(1.0)
