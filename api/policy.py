"""Deployment policy for the UCI Adult dataset: the published schema and the budget.

This is trusted configuration, not code the LLM can influence. The declared value
ranges here are what bound each individual's contribution (the clamp range for
SUM/AVG), and the declared category lists are the fixed histogram bins. They are
stated as *policy* for the deployment — deliberately generous, dataset-plausible
bounds, not values computed from the data (a data-derived bound would itself leak).

Two columns are deliberately unpublished (the validator rejects any query touching
them): `fnlwgt`, the census survey weight, which is not a meaningful analyst-facing
quantity; and `native_country`, whose 40+ categories are dominated by single- and
double-digit counts where a noisy histogram is nearly all noise — publishing it
would spend budget on answers with no utility.
"""

from __future__ import annotations

import os

from engine.accountant import CompositionRule, HybridZCDPComposition, PureEpsilonSequential
from engine.schema import ColumnSpec, Schema

# --- budget policy -------------------------------------------------------------------
# Total budget per (identity, epoch), and the flat per-query charge. Both are policy:
# the LLM never chooses epsilon. Under the v2 hybrid accounting, 5.0 total at 0.05/query
# admits ~308 queries (the zCDP ledger wins at this epsilon); the old 0.25 default would
# have admitted 20, so 0.05 is chosen to actually exercise the tighter accounting while
# keeping COUNT noise (scale 1/0.05 = 20) negligible against population aggregates.
TOTAL_EPSILON = float(os.environ.get("DP_TOTAL_EPSILON", "5.0"))
PER_QUERY_EPSILON = float(os.environ.get("DP_PER_QUERY_EPSILON", "0.05"))

# Composition rule: "hybrid" (v2, min of pure-epsilon and zCDP) or "pure" (v1). The
# accountant enforces whichever is configured; the rule is the only thing that changes
# between the two accountings.
COMPOSITION = os.environ.get("DP_COMPOSITION", "hybrid")

# Budget epoch. Budget is keyed to (identity, epoch) and persisted; bumping the epoch
# is the *only* sanctioned way to grant fresh budget. It is deliberately NOT bumped for
# the v1->v2 accounting change: the store migrates in place and preserves spent budget.
EPOCH = os.environ.get("DP_EPOCH", "v1")

# Identity used when the caller supplies none (single-tenant demo deployment).
DEFAULT_IDENTITY = "demo"

# delta failure mass for the (epsilon, delta) guarantee. It is NOT a free constant: a
# delta near 1/n is compatible with fully publishing one person's record, so it is
# derived from the served dataset's size at load time and kept far below 1/n. The cap
# means small datasets never get a sloppier delta just for being small.
DELTA_CAP = 1e-6
DELTA_MARGIN = 30  # keep delta at least 30x below 1/n (the 2020 US Census margin)


def derive_delta(n: int) -> float:
    """delta = min(DELTA_CAP, 1/(DELTA_MARGIN*n)). An optional operator override (DP_DELTA)
    may only *lower* delta below the derived value, never raise it: the formula is the
    policy floor, not a default to be widened."""
    derived = min(DELTA_CAP, 1.0 / (DELTA_MARGIN * max(n, 1)))
    override = os.environ.get("DP_DELTA")
    if override is not None:
        derived = min(derived, float(override))
    return derived


def build_rule(name: str = COMPOSITION) -> CompositionRule:
    """Construct the configured composition rule. Rules are stateless, so a fresh one per
    request is cheap and keeps no cross-request state."""
    if name in ("hybrid", "hybrid-zcdp"):
        return HybridZCDPComposition()
    if name in ("pure", "pure-eps"):
        return PureEpsilonSequential()
    raise ValueError(f"unknown DP_COMPOSITION {name!r}; expected 'hybrid' or 'pure'")

# --- published schema ----------------------------------------------------------------

ADULT_SCHEMA = Schema(
    columns={
        "age": ColumnSpec("age", "numeric", value_range=(0.0, 100.0)),
        "education_num": ColumnSpec("education_num", "numeric", value_range=(1.0, 16.0)),
        "capital_gain": ColumnSpec("capital_gain", "numeric", value_range=(0.0, 100_000.0)),
        "capital_loss": ColumnSpec("capital_loss", "numeric", value_range=(0.0, 5_000.0)),
        "hours_per_week": ColumnSpec("hours_per_week", "numeric", value_range=(0.0, 100.0)),
        "workclass": ColumnSpec(
            "workclass",
            "categorical",
            categories=(
                "Private", "Self-emp-not-inc", "Self-emp-inc", "Federal-gov",
                "Local-gov", "State-gov", "Without-pay", "Never-worked", "?",
            ),
        ),
        "education": ColumnSpec(
            "education",
            "categorical",
            categories=(
                "Bachelors", "Some-college", "11th", "HS-grad", "Prof-school",
                "Assoc-acdm", "Assoc-voc", "9th", "7th-8th", "12th", "Masters",
                "1st-4th", "10th", "Doctorate", "5th-6th", "Preschool",
            ),
        ),
        "marital_status": ColumnSpec(
            "marital_status",
            "categorical",
            categories=(
                "Married-civ-spouse", "Divorced", "Never-married", "Separated",
                "Widowed", "Married-spouse-absent", "Married-AF-spouse",
            ),
        ),
        "occupation": ColumnSpec(
            "occupation",
            "categorical",
            categories=(
                "Tech-support", "Craft-repair", "Other-service", "Sales",
                "Exec-managerial", "Prof-specialty", "Handlers-cleaners",
                "Machine-op-inspct", "Adm-clerical", "Farming-fishing",
                "Transport-moving", "Priv-house-serv", "Protective-serv",
                "Armed-Forces", "?",
            ),
        ),
        "relationship": ColumnSpec(
            "relationship",
            "categorical",
            categories=(
                "Wife", "Own-child", "Husband", "Not-in-family",
                "Other-relative", "Unmarried",
            ),
        ),
        "race": ColumnSpec(
            "race",
            "categorical",
            categories=(
                "White", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other", "Black",
            ),
        ),
        "sex": ColumnSpec("sex", "categorical", categories=("Female", "Male")),
        "income": ColumnSpec("income", "categorical", categories=("<=50K", ">50K")),
    }
)
