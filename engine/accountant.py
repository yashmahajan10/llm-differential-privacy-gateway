"""The budget accountant (section 5.4) — the most security-relevant component after the
validation layer.

It exposes a deliberately small interface — charge(cost) -> allowed | denied, and
remaining() — scoped to one (identity, epoch). The composition *rule* (how spends
accumulate and when a further query must be refused) lives entirely behind that
interface. The engine, the validation layer, and the API never learn what the ledgers
mean: they hand the rule a per-query epsilon and a policy (epsilon_total, delta) and read
back a decision. Swapping the rule is what upgrades the accounting; nothing above the
rule changes.

Two rules live here:

  - PureEpsilonSequential (v1): total spent is the plain sum of per-query epsilon.
  - HybridZCDPComposition (v2): keeps two simultaneously valid bounds on the composed
    transcript per (identity, epoch) — the pure sum S = sum(epsilon) and the zCDP sum
    R = sum(epsilon^2 / 2) — and refuses only when *both* would exceed budget. Because
    each bound is a true statement about every transcript, enforcing the minimum yields
    (epsilon_total, delta)-DP for every user, while a user whose pure sum never crossed
    additionally retains v1's pure epsilon_total-DP. The mechanism is unchanged: every
    release is still the pure-epsilon Laplace mechanism; only the accounting differs.

Invariants this enforces, unchanged across rules:
  - an answered query is always paid for, and an exhausted budget is REFUSED (denied),
    never answered with extra noise — continuing to answer is what leaks;
  - the check-and-deduct is atomic (inside the store's transaction), so a charge that
    would overspend deducts nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Protocol, runtime_checkable

from engine.budget_store import BudgetStore

# Absolute tolerance so floating-point sums (e.g. 0.1 + 0.2 + ... ) that land a hair
# above a cap by rounding are not spuriously denied. Far smaller than any meaningful
# charge in play — the smallest is the zCDP cost rho = epsilon^2/2, ~1.25e-3 at
# epsilon = 0.05, six orders above this — so it cannot enable a real overspend.
_TOL = 1e-9

# Ledgers are a mapping from named column to accumulated value. Naming the units in the
# state (rather than passing bare floats) is what makes a silent reinterpretation across
# a version change structurally impossible.
Ledgers = Mapping[str, float]


class ChargeResult(Enum):
    ALLOWED = "allowed"
    DENIED = "denied"


@dataclass(frozen=True)
class BudgetPolicy:
    """The configured budget a rule is enforced against. Carries delta so a rule can
    convert its zCDP ledger to an (epsilon, delta) statement; the pure rule ignores it.
    delta is a policy value (derived from dataset size at load — see api/policy.py), not
    something the rule computes for itself, so the rule stays dataset-agnostic."""

    total_epsilon: float
    delta: float | None = None


@dataclass(frozen=True)
class LedgerView:
    """One accounting ledger's spend, its cap, and the linear fraction of it remaining
    (clamped to [0, 1]). The meter is deliberately linear per ledger — one query is one
    tick — rather than the concave epsilon(R) view, which would misread as a bug."""

    name: str
    spent: float
    cap: float
    remaining_fraction: float


@dataclass(frozen=True)
class BudgetReport:
    """A rule-rendered view of the current state for /budget and the UI meter."""

    rule: str
    total_epsilon: float
    delta: float | None
    guarantee: str
    ledgers: tuple[LedgerView, ...]
    remaining_epsilon: float  # headline epsilon left under the better of the valid bounds
    best_remaining_fraction: float  # the meter: the better ledger's linear fraction


@runtime_checkable
class CompositionRule(Protocol):
    """How spends accumulate and when a further query is refused. A rule owns its ledger
    state shape; the accountant and store stay generic over it."""

    @property
    def name(self) -> str:
        """Rule tag, persisted alongside the state ("pure-eps" | "hybrid-zcdp")."""

    def ledgers(self) -> tuple[str, ...]:
        """Ordered ledger names; the store persists exactly these as named columns."""

    def reads_tag(self, tag: str) -> bool:
        """Whether this rule may read state a rule with tag `tag` wrote. Mixing
        incompatible accountings in one (identity, epoch) is rejected by returning
        False, which makes the store hard fail rather than reinterpret the ledgers."""

    def initial_state(self) -> Ledgers:
        """The zero state (nothing spent)."""

    def state_from_columns(self, columns: Mapping[str, float], stored_tag: str) -> Ledgers:
        """Build this rule's state from the persisted columns, applying any conservative
        reconstruction needed when the state was last written by a different rule."""

    def charge(self, state: Ledgers, per_query_epsilon: float) -> Ledgers:
        """The post-charge state (never mutates the input)."""

    def within_budget(self, state: Ledgers, policy: BudgetPolicy) -> bool:
        """Whether `state` is within the policy budget."""

    def remaining_epsilon(self, state: Ledgers, policy: BudgetPolicy) -> float:
        """Headline epsilon remaining under the better of the rule's valid bounds."""

    def report(self, state: Ledgers, policy: BudgetPolicy) -> BudgetReport:
        """The reporting view consumed by remaining()/report()/the meter."""


# --- v1: pure-epsilon sequential composition -----------------------------------------


@dataclass(frozen=True)
class PureEpsilonSequential:
    """v1: total spent is the sum of per-query epsilon (sequential composition)."""

    _EPS = "spent_epsilon"

    @property
    def name(self) -> str:
        return "pure-eps"

    def ledgers(self) -> tuple[str, ...]:
        return (self._EPS,)

    def reads_tag(self, tag: str) -> bool:
        # The pure ledger the hybrid maintains is faithful, so v1 can read a v2 store
        # (and its own). Anything else is an unknown accounting and is refused.
        return tag in ("pure-eps", "hybrid-zcdp")

    def initial_state(self) -> Ledgers:
        return {self._EPS: 0.0}

    def state_from_columns(self, columns: Mapping[str, float], stored_tag: str) -> Ledgers:
        return {self._EPS: columns[self._EPS]}

    def charge(self, state: Ledgers, per_query_epsilon: float) -> Ledgers:
        return {self._EPS: state[self._EPS] + per_query_epsilon}

    def within_budget(self, state: Ledgers, policy: BudgetPolicy) -> bool:
        return state[self._EPS] <= policy.total_epsilon + _TOL

    def remaining_epsilon(self, state: Ledgers, policy: BudgetPolicy) -> float:
        return policy.total_epsilon - state[self._EPS]

    def report(self, state: Ledgers, policy: BudgetPolicy) -> BudgetReport:
        spent = state[self._EPS]
        total = policy.total_epsilon
        frac = _clamp01((total - spent) / total) if total > 0 else 0.0
        view = LedgerView(name=self._EPS, spent=spent, cap=total, remaining_fraction=frac)
        return BudgetReport(
            rule=self.name,
            total_epsilon=total,
            delta=None,
            guarantee=f"({total:g})-differential privacy (pure epsilon)",
            ledgers=(view,),
            remaining_epsilon=total - spent,
            best_remaining_fraction=frac,
        )


# --- v2: hybrid min(pure-epsilon, zCDP) composition ----------------------------------


def rho_cap(total_epsilon: float, delta: float) -> float:
    """Largest zCDP total rho whose (epsilon, delta) conversion still fits total_epsilon.

    rho-zCDP implies (rho + 2*sqrt(rho * ln(1/delta)), delta)-DP. Solving
    rho + 2*sqrt(rho * L) = total_epsilon for rho (L = ln(1/delta)) has the closed form
    sqrt(rho) = sqrt(L + total_epsilon) - sqrt(L). No numeric solver in the trust path.
    """
    L = math.log(1.0 / delta)
    return (math.sqrt(L + total_epsilon) - math.sqrt(L)) ** 2


def epsilon_at_delta(rho: float, delta: float) -> float:
    """The (epsilon, delta)-DP epsilon implied by a zCDP spend rho at this delta."""
    L = math.log(1.0 / delta)
    return rho + 2.0 * math.sqrt(rho * L)


@dataclass(frozen=True)
class HybridZCDPComposition:
    """v2: charge every query to both the pure ledger (S += epsilon) and the zCDP ledger
    (R += epsilon^2/2), and allow it while *either* bound stays within budget. Refuse
    only when both would be exceeded. Both bounds are simultaneously valid for every
    transcript, so the minimum is a valid bound and the section 3 guarantee holds; light
    users keep v1's pure capacity, bulk users gain zCDP's sqrt(k) scaling."""

    _EPS = "spent_epsilon"
    _RHO = "spent_rho"

    @property
    def name(self) -> str:
        return "hybrid-zcdp"

    def ledgers(self) -> tuple[str, ...]:
        return (self._EPS, self._RHO)

    def reads_tag(self, tag: str) -> bool:
        return tag in ("pure-eps", "hybrid-zcdp")

    def initial_state(self) -> Ledgers:
        return {self._EPS: 0.0, self._RHO: 0.0}

    def state_from_columns(self, columns: Mapping[str, float], stored_tag: str) -> Ledgers:
        s = columns[self._EPS]
        if stored_tag == self.name:
            r = columns[self._RHO]  # the hybrid maintained rho faithfully
        else:
            # A pure-epsilon store never tracked rho. Seed it conservatively as the
            # maximum sum(epsilon^2/2) consistent with the recorded sum(epsilon) — all
            # of it in one query — so the upgrade never understates loss.
            r = s * s / 2.0
        return {self._EPS: s, self._RHO: r}

    def charge(self, state: Ledgers, per_query_epsilon: float) -> Ledgers:
        return {
            self._EPS: state[self._EPS] + per_query_epsilon,
            self._RHO: state[self._RHO] + per_query_epsilon ** 2 / 2.0,
        }

    def _require_delta(self, policy: BudgetPolicy) -> float:
        if policy.delta is None:
            raise ValueError("hybrid zCDP composition requires a policy delta")
        return policy.delta

    def within_budget(self, state: Ledgers, policy: BudgetPolicy) -> bool:
        delta = self._require_delta(policy)
        pure_ok = state[self._EPS] <= policy.total_epsilon + _TOL
        zcdp_ok = state[self._RHO] <= rho_cap(policy.total_epsilon, delta) + _TOL
        return pure_ok or zcdp_ok

    def remaining_epsilon(self, state: Ledgers, policy: BudgetPolicy) -> float:
        delta = self._require_delta(policy)
        # Headline epsilon spent is the better (smaller) of the two valid bounds.
        spent = min(state[self._EPS], epsilon_at_delta(state[self._RHO], delta))
        return policy.total_epsilon - spent

    def report(self, state: Ledgers, policy: BudgetPolicy) -> BudgetReport:
        delta = self._require_delta(policy)
        total = policy.total_epsilon
        cap = rho_cap(total, delta)

        eps_view = LedgerView(
            name=self._EPS,
            spent=state[self._EPS],
            cap=total,
            remaining_fraction=_clamp01((total - state[self._EPS]) / total) if total > 0 else 0.0,
        )
        rho_view = LedgerView(
            name=self._RHO,
            spent=state[self._RHO],
            cap=cap,
            remaining_fraction=_clamp01((cap - state[self._RHO]) / cap) if cap > 0 else 0.0,
        )
        best = max(eps_view.remaining_fraction, rho_view.remaining_fraction)
        return BudgetReport(
            rule=self.name,
            total_epsilon=total,
            delta=delta,
            guarantee=f"({total:g}, {delta:g})-differential privacy",
            ledgers=(eps_view, rho_view),
            remaining_epsilon=self.remaining_epsilon(state, policy),
            best_remaining_fraction=best,
        )


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


# --- the accountant ------------------------------------------------------------------


class BudgetAccountant:
    """Tracks and enforces the privacy budget for a single (identity, epoch)."""

    def __init__(
        self,
        store: BudgetStore,
        identity: str,
        epoch: str,
        total_epsilon: float,
        delta: float | None = None,
        rule: CompositionRule | None = None,
    ) -> None:
        self._store = store
        self._identity = identity
        self._epoch = epoch
        self._policy = BudgetPolicy(total_epsilon=total_epsilon, delta=delta)
        self._rule = rule if rule is not None else PureEpsilonSequential()

    def _state(self) -> Ledgers:
        return self._store.get_state(self._identity, self._epoch, self._rule)

    def remaining(self) -> float:
        """Headline epsilon left for this (identity, epoch), read from the store."""
        return self._rule.remaining_epsilon(self._state(), self._policy)

    def report(self) -> BudgetReport:
        """The full ledger view for reporting surfaces (/budget, the meter)."""
        return self._rule.report(self._state(), self._policy)

    def can_afford(self, cost: float) -> bool:
        """Whether one more charge of `cost` would stay within budget (non-mutating)."""
        if cost <= 0:
            raise ValueError(f"charge cost must be > 0, got {cost}")
        return self._rule.within_budget(self._rule.charge(self._state(), cost), self._policy)

    def charge(self, cost: float) -> ChargeResult:
        """Atomically spend `cost` if the budget allows; otherwise deny without
        deducting. A denial is the system's refusal — there is no noisier-answer path.
        """
        if cost <= 0:
            raise ValueError(f"charge cost must be > 0, got {cost}")

        with self._store.transaction():
            state = self._store.get_state(self._identity, self._epoch, self._rule)
            new_state = self._rule.charge(state, cost)
            if self._rule.within_budget(new_state, self._policy):
                self._store.set_state(self._identity, self._epoch, new_state, self._rule)
                return ChargeResult.ALLOWED
            return ChargeResult.DENIED
