"""Composition comparison: how many queries a fixed (epsilon, delta) budget buys under
pure-epsilon sequential composition versus the v2 hybrid zCDP accounting.

The same pure-epsilon Laplace releases, accounted two ways. Swapping only the
composition rule (the engine and validation layer are untouched) is what turns v1's
conservative sum-of-epsilon into the tighter (epsilon, delta) accounting, and these
figures show what that buys. Three views:

  1. composition_spend_vs_queries.png -- cumulative privacy spend against the number of
     queries at the default per-query epsilon, with the budget-exhausted line and each
     rule's refusal point.
  2. composition_capacity_vs_epsilon.png -- queries admitted against per-query epsilon,
     which exposes the break-even: above it pure summation is tighter, below it zCDP is,
     and the hybrid follows the upper envelope so it is never worse than v1.
  3. composition_capacity_vs_delta.png -- queries admitted against delta at the default
     per-query epsilon, showing the cost of a stricter delta (capacity falls as
     sqrt(ln(1/delta))) and that it never drops below the pure-epsilon floor.

Mostly closed-form math and plotting: no API key, no money. The default run drives the
*production* accountant (engine.accountant) against an in-memory store to find the
enforced refusal points, and with --real-engine it also charges real COUNT queries over
the UCI Adult data through the full Engine and budget store, to confirm the same capacity
holds end to end (needs data/adult.data; spends no real deployment budget -- a temp
store).

Run:  venv/bin/python benchmarks/composition_comparison.py [--real-engine]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.accountant import (
    BudgetAccountant,
    ChargeResult,
    HybridZCDPComposition,
    PureEpsilonSequential,
    rho_cap,
)
from engine.budget_store import SQLiteBudgetStore

OUT_DIR = Path(__file__).resolve().parent / "out"

# The bundled Adult deployment budget (api/policy.py): 5.0 total at delta = 1e-6, and the
# v2 default per-query epsilon of 0.05, which is well below the zCDP break-even so the
# tighter accounting is actually exercised.
EPSILON_TOTAL = 5.0
DELTA = 1e-6
EPS_Q = 0.05

_PURE_COLOR = "#c1443c"
_ZCDP_COLOR = "#3b6fb0"
_HYBRID_COLOR = "#1a7f45"


def _epsilon_at_delta(rho: np.ndarray, delta: float) -> np.ndarray:
    """Vectorised zCDP -> DP conversion: epsilon(rho) = rho + 2*sqrt(rho*ln(1/delta))."""
    return rho + 2.0 * np.sqrt(rho * np.log(1.0 / delta))


def _k_pure(total_epsilon: float, eps_q: float) -> float:
    return total_epsilon / eps_q


def _k_zcdp(total_epsilon: float, delta: float, eps_q: float) -> float:
    return rho_cap(total_epsilon, delta) / (eps_q ** 2 / 2.0)


def _break_even_eps_q(total_epsilon: float, delta: float) -> float:
    """The per-query epsilon where pure and zCDP admit the same number of queries.

    k_pure = k_zcdp  <=>  total_epsilon/eps_q = rho_cap / (eps_q^2/2)  <=>
    eps_q = 2*rho_cap/total_epsilon. Below it zCDP wins; above it pure does.
    """
    return 2.0 * rho_cap(total_epsilon, delta) / total_epsilon


def _enforced_capacity(rule, total_epsilon, delta, eps_q, ceiling) -> int:
    """The number of eps_q charges the *production* accountant admits before refusing."""
    store = SQLiteBudgetStore(":memory:")
    try:
        acct = BudgetAccountant(
            store=store, identity="bench", epoch="composition",
            total_epsilon=total_epsilon, delta=delta, rule=rule,
        )
        admitted = 0
        for _ in range(ceiling):
            if acct.charge(eps_q) is ChargeResult.ALLOWED:
                admitted += 1
            else:
                break
        return admitted
    finally:
        store.close()


# --- numeric cross-check --------------------------------------------------------------


def _print_table() -> None:
    print(f"Capacity at epsilon_total = {EPSILON_TOTAL}, delta = {DELTA:g}")
    print(f"  rho_cap = {rho_cap(EPSILON_TOTAL, DELTA):.6f}")
    print(f"  break-even per-query epsilon = {_break_even_eps_q(EPSILON_TOTAL, DELTA):.4f}\n")
    header = f"{'eps_q':>7} | {'k_pure':>7} | {'k_zcdp':>7} | {'k_hybrid':>9}"
    print(header)
    print("-" * len(header))
    for eps_q in (0.25, 0.10, 0.05, 0.025):
        ceiling = int(EPSILON_TOTAL / eps_q * 20) + 100
        k_pure = _enforced_capacity(PureEpsilonSequential(), EPSILON_TOTAL, DELTA, eps_q, ceiling)
        k_hybrid = _enforced_capacity(HybridZCDPComposition(), EPSILON_TOTAL, DELTA, eps_q, ceiling)
        k_zcdp = int(_k_zcdp(EPSILON_TOTAL, DELTA, eps_q))
        print(f"{eps_q:>7} | {k_pure:>7} | {k_zcdp:>7} | {k_hybrid:>9}")
    print()


# --- figures --------------------------------------------------------------------------


def _plot_spend_vs_queries(plt) -> None:
    k_pure = _enforced_capacity(PureEpsilonSequential(), EPSILON_TOTAL, DELTA, EPS_Q, 5000)
    k_hybrid = _enforced_capacity(HybridZCDPComposition(), EPSILON_TOTAL, DELTA, EPS_Q, 5000)

    k = np.arange(0, k_hybrid + 40)
    spend_pure = k * EPS_Q
    rho = k * EPS_Q ** 2 / 2.0
    spend_zcdp = _epsilon_at_delta(rho, DELTA)
    spend_hybrid = np.minimum(spend_pure, spend_zcdp)

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.plot(k, spend_pure, color=_PURE_COLOR, lw=2.0, label="pure-epsilon sequential (v1)")
    ax.plot(k, spend_zcdp, color=_ZCDP_COLOR, lw=2.0, label="zCDP accounting")
    ax.plot(k, spend_hybrid, color=_HYBRID_COLOR, lw=2.6, ls=(0, (5, 2)),
            label="hybrid min(pure, zCDP) (v2)")

    ax.axhline(EPSILON_TOTAL, color="#444444", lw=1.3, ls=":")
    ax.text(2, EPSILON_TOTAL + 0.08, f"budget exhausted (epsilon_total = {EPSILON_TOTAL:g})",
            color="#444444", fontsize=9, va="bottom")

    for x, color, label in (
        (k_pure, _PURE_COLOR, f"pure refuses\nat {k_pure} queries"),
        (k_hybrid, _HYBRID_COLOR, f"hybrid refuses\nat {k_hybrid} queries"),
    ):
        ax.axvline(x, color=color, lw=1.0, ls="--", alpha=0.7)
        ax.annotate(label, xy=(x, EPSILON_TOTAL), xytext=(x - 6, EPSILON_TOTAL - 1.6),
                    color=color, fontsize=9, ha="right",
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.7))

    ax.set_xlim(0, k_hybrid + 40)
    ax.set_ylim(0, EPSILON_TOTAL * 1.25)
    ax.set_xlabel(f"number of queries (identical Laplace releases at epsilon_q = {EPS_Q:g})")
    ax.set_ylabel("cumulative privacy spend  (epsilon at delta = 1e-6)")
    ax.set_title(f"Stretching one privacy budget at epsilon_q = {EPS_Q:g}: v1 refuses after "
                 f"{k_pure} queries, the v2 hybrid rule after {k_hybrid}")
    ax.legend(loc="lower right", framealpha=0.95)
    ax.grid(True, alpha=0.25)
    _save(fig, plt, "composition_spend_vs_queries.png")
    print(f"[spend vs queries] pure refuses at {k_pure}, hybrid at {k_hybrid} "
          f"({k_hybrid / k_pure:.1f}x)")


def _plot_capacity_vs_epsilon(plt) -> None:
    eps_q = np.linspace(0.02, 0.5, 400)
    k_pure = _k_pure(EPSILON_TOTAL, eps_q)
    k_zcdp = _k_zcdp(EPSILON_TOTAL, DELTA, eps_q)
    k_hybrid = np.maximum(k_pure, k_zcdp)
    be = _break_even_eps_q(EPSILON_TOTAL, DELTA)

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.plot(eps_q, k_pure, color=_PURE_COLOR, lw=2.0, label="pure-epsilon sequential (v1)")
    ax.plot(eps_q, k_zcdp, color=_ZCDP_COLOR, lw=2.0, label="zCDP accounting")
    ax.plot(eps_q, k_hybrid, color=_HYBRID_COLOR, lw=2.6, ls=(0, (5, 2)),
            label="hybrid = max(pure, zCDP) (v2)")

    ax.axvline(be, color="#444444", lw=1.1, ls=":")
    ax.text(be + 0.004, ax.get_ylim()[1] * 0.6,
            f"break-even\nepsilon_q = {be:.3f}", color="#444444", fontsize=9, va="center")
    for x, label in ((0.05, "v2 default\n0.05"), (0.25, "v1 default\n0.25")):
        ax.axvline(x, color="#999999", lw=0.8, ls="--", alpha=0.6)
        ax.annotate(label, xy=(x, _k_pure(EPSILON_TOTAL, x)), fontsize=8, color="#666666",
                    xytext=(x, _k_pure(EPSILON_TOTAL, x) * 2.2), ha="center")

    ax.set_yscale("log")
    ax.set_xlim(0.02, 0.5)
    ax.set_xlabel("per-query epsilon")
    ax.set_ylabel("queries admitted before refusal  (log scale)")
    ax.set_title("Queries allowed vs per-query epsilon: the hybrid rule takes whichever "
                 "of pure and zCDP allows more")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.grid(True, which="both", alpha=0.25)
    _save(fig, plt, "composition_capacity_vs_epsilon.png")
    print(f"[capacity vs epsilon] break-even epsilon_q = {be:.4f}")


def _plot_capacity_vs_delta(plt) -> None:
    delta = np.logspace(-12, -3, 400)
    k_pure = np.full_like(delta, _k_pure(EPSILON_TOTAL, EPS_Q))  # delta-independent
    k_zcdp = np.array([_k_zcdp(EPSILON_TOTAL, d, EPS_Q) for d in delta])
    k_hybrid = np.maximum(k_pure, k_zcdp)

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.plot(delta, k_pure, color=_PURE_COLOR, lw=2.0, label="pure-epsilon (delta-independent)")
    ax.plot(delta, k_zcdp, color=_ZCDP_COLOR, lw=2.0, label="zCDP accounting")
    ax.plot(delta, k_hybrid, color=_HYBRID_COLOR, lw=2.6, ls=(0, (5, 2)),
            label="hybrid = max(pure, zCDP) (v2)")

    ax.axvline(DELTA, color="#444444", lw=1.1, ls=":")
    ax.text(DELTA * 1.3, ax.get_ylim()[1] * 0.5 if ax.get_ylim()[1] > 0 else 1,
            f"Adult default\ndelta = {DELTA:g}", color="#444444", fontsize=9, va="center")

    ax.set_xscale("log")
    ax.set_xlabel(f"delta  (at epsilon_q = {EPS_Q:g})")
    ax.set_ylabel("queries admitted before refusal")
    ax.set_title("Cost of a stricter delta: fewer queries allowed, but never fewer than "
                 "pure-epsilon")
    ax.legend(loc="upper left", framealpha=0.95)
    ax.grid(True, which="both", alpha=0.25)
    _save(fig, plt, "composition_capacity_vs_delta.png")
    k_strict = _k_zcdp(EPSILON_TOTAL, 1e-9, EPS_Q)
    print(f"[capacity vs delta] zCDP capacity at delta=1e-6 is {_k_zcdp(EPSILON_TOTAL, DELTA, EPS_Q):.0f}, "
          f"at delta=1e-9 is {k_strict:.0f} ({(1 - k_strict / _k_zcdp(EPSILON_TOTAL, DELTA, EPS_Q)) * 100:.0f}% less)")


def _save(fig, plt, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / name, dpi=140)
    plt.close(fig)
    print(f"wrote {OUT_DIR / name}")


# --- optional end-to-end check over real data -----------------------------------------


def _real_engine_capacity() -> None:
    """Charge real COUNT queries over the UCI Adult data through the full Engine and a
    temp budget store, to confirm the enforced hybrid capacity holds end to end (not just
    at the accountant unit). Spends no real deployment budget."""
    import tempfile

    from api.data import load_census
    from engine.engine import Engine
    from engine.ast import CountQuery
    from engine.result import Refusal
    from api.policy import ADULT_SCHEMA

    conn = load_census()
    n = conn.execute("SELECT COUNT(*) FROM data").fetchone()[0]
    predicted = int(_k_zcdp(EPSILON_TOTAL, DELTA, EPS_Q))
    print(f"\n[real engine] Adult n = {n}; charging real COUNT queries at epsilon_q = {EPS_Q:g} "
          f"under the hybrid rule (predicted capacity {predicted})...")

    with tempfile.TemporaryDirectory() as d:
        store = SQLiteBudgetStore(Path(d) / "budget.db")
        try:
            acct = BudgetAccountant(
                store=store, identity="bench", epoch="real",
                total_epsilon=EPSILON_TOTAL, delta=DELTA, rule=HybridZCDPComposition(),
            )
            engine = Engine(conn.cursor(), ADULT_SCHEMA, acct)
            answered = 0
            while True:
                result = engine.answer(CountQuery(), EPS_Q)
                if isinstance(result, Refusal):
                    break
                answered += 1
                if answered > predicted + 50:
                    raise AssertionError("engine never refused")
        finally:
            store.close()
    conn.close()
    status = "MATCH" if answered == predicted else "MISMATCH"
    print(f"[real engine] answered {answered} real queries, then refused "
          f"(predicted {predicted}) -- {status}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-engine", action="store_true",
                        help="also charge real COUNT queries over the Adult data end to end")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _print_table()
    _plot_spend_vs_queries(plt)
    _plot_capacity_vs_epsilon(plt)
    _plot_capacity_vs_delta(plt)
    if args.real_engine:
        _real_engine_capacity()


if __name__ == "__main__":
    main()
