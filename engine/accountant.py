"""The budget accountant (§5.4) — the most security-relevant component after the
validation layer.

It exposes a deliberately small interface — charge(cost) -> allowed | denied, and
remaining() — scoped to one (identity, epoch). The composition *rule* (how spends
accumulate) lives behind that interface. v1 is pure-epsilon sequential composition:
total spent is the plain sum of per-query costs. The zCDP/RDP upgrade (§7) replaces the
rule alone, touching neither the engine, the validation layer, nor the API.

Two invariants this enforces:
  - an answered query is always paid for, and an exhausted budget is REFUSED (denied),
    never answered with extra noise — continuing to answer is what leaks;
  - the check-and-deduct is atomic (inside the store's transaction), so a charge that
    would overspend deducts nothing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from engine.budget_store import BudgetStore

# Absolute tolerance so floating-point sums (e.g. 0.1 + 0.2 + ... ) that land a hair
# above the budget by rounding are not spuriously denied. Far smaller than any
# meaningful epsilon, so it cannot enable a real overspend.
_TOL = 1e-9


class ChargeResult(Enum):
    ALLOWED = "allowed"
    DENIED = "denied"


class CompositionRule(Protocol):
    """How an existing spend and a new cost combine into the new cumulative spend."""

    def combine(self, spent: float, cost: float) -> float: ...


@dataclass(frozen=True)
class PureEpsilonSequential:
    """v1: total spent is the sum of per-query epsilon (sequential composition)."""

    def combine(self, spent: float, cost: float) -> float:
        return spent + cost


class BudgetAccountant:
    """Tracks and enforces the privacy budget for a single (identity, epoch)."""

    def __init__(
        self,
        store: BudgetStore,
        identity: str,
        epoch: str,
        total_epsilon: float,
        rule: CompositionRule | None = None,
    ) -> None:
        self._store = store
        self._identity = identity
        self._epoch = epoch
        self._total = total_epsilon
        self._rule = rule if rule is not None else PureEpsilonSequential()

    def remaining(self) -> float:
        """Budget left for this (identity, epoch), read from the persistent store."""
        spent = self._store.get_spent(self._identity, self._epoch)
        return self._total - spent

    def charge(self, cost: float) -> ChargeResult:
        """Atomically spend `cost` if the budget allows; otherwise deny without
        deducting. A denial is the system's refusal — there is no noisier-answer path.
        """
        if cost <= 0:
            raise ValueError(f"charge cost must be > 0, got {cost}")

        with self._store.transaction():
            spent = self._store.get_spent(self._identity, self._epoch)
            new_spent = self._rule.combine(spent, cost)
            if new_spent <= self._total + _TOL:
                self._store.set_spent(self._identity, self._epoch, new_spent)
                return ChargeResult.ALLOWED
            return ChargeResult.DENIED
