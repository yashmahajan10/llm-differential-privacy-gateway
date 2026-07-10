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

from engine.schema import ColumnSpec, Schema

# --- budget policy -------------------------------------------------------------------
# Total pure-epsilon budget per (identity, epoch), and the flat per-query charge.
# Both are policy: the LLM never chooses epsilon. 5.0 total at 0.25/query = 20 queries.
TOTAL_EPSILON = float(os.environ.get("DP_TOTAL_EPSILON", "5.0"))
PER_QUERY_EPSILON = float(os.environ.get("DP_PER_QUERY_EPSILON", "0.25"))

# Budget epoch. Budget is keyed to (identity, epoch) and persisted; bumping the epoch
# is the *only* sanctioned way to grant fresh budget.
EPOCH = os.environ.get("DP_EPOCH", "v1")

# Identity used when the caller supplies none (single-tenant demo deployment).
DEFAULT_IDENTITY = "demo"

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
