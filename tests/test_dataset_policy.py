"""Fail-closed linter cases for the dataset policy (MCP_DESIGN.md section 3.A).

These are written red-first: they pin the linter's contract before the linter exists.
A valid policy must pass; every failure mode must *refuse* (raise PolicyError), and the
loader must never invent a value range or category list from data (the never-data-derived
guarantee, non-negotiable 3). Warnings are UX-only and must not refuse.

The linter's structure-dependent checks (declared column exists, kind matches dtype) take
a *structural schema*: a mapping of column name -> dtype token, names and dtypes ONLY. That
mapping has no channel to carry a value, so a data-derived range cannot enter through it —
the never-data-derived property is structural, not merely a runtime assertion.
"""

from __future__ import annotations

import copy

import pytest

from datasets.dataset_policy import DatasetPolicy
from datasets.loader import PolicyError, lint_policy, load_policy
from engine.schema import Schema

# A minimal, clean, valid policy (row privacy unit). Every failure-mode test mutates a
# copy of this so the deviation under test is the only thing wrong.
VALID_POLICY: dict = {
    "dataset_id": "acme-customers-2026",
    "source": {"path": "customers.parquet", "format": "parquet", "table": "data"},
    "privacy_unit": {"kind": "row"},
    "columns": {
        "age": {"publish": True, "kind": "numeric", "range": [0, 120]},
        "spend": {"publish": True, "kind": "numeric", "range": [0, 10000], "ops": ["sum", "avg"]},
        "region": {"publish": True, "kind": "categorical", "categories": ["N", "S", "E", "W"]},
        "email": {"publish": False},
    },
    "budget": {"total_epsilon": 3.0, "per_query_epsilon": 0.05, "epoch": "v1", "composition": "hybrid"},
    "limits": {"max_groups": 50, "max_filters": 3, "min_window_fraction": 0.05},
}

# Structural schema: column -> dtype token. Names and dtypes only, never values.
STRUCT: dict = {"age": "INTEGER", "spend": "DECIMAL", "region": "VARCHAR", "email": "VARCHAR"}


def _mutate(**col_overrides) -> dict:
    """Deep-copy VALID_POLICY so a test can change one thing in isolation."""
    return copy.deepcopy(VALID_POLICY)


# --- the valid case passes -----------------------------------------------------------


def test_valid_policy_passes():
    policy = load_policy(VALID_POLICY)
    warnings = lint_policy(policy, STRUCT)
    assert warnings == [], f"clean policy should emit no warnings, got {warnings}"


# --- each failure mode refuses (fails closed) ----------------------------------------


def test_missing_declared_column_refuses():
    policy = load_policy(VALID_POLICY)
    struct = {k: v for k, v in STRUCT.items() if k != "age"}  # source lacks 'age'
    with pytest.raises(PolicyError, match="age"):
        lint_policy(policy, struct)


def test_kind_dtype_mismatch_refuses():
    policy = load_policy(VALID_POLICY)
    struct = dict(STRUCT, age="VARCHAR")  # numeric declared over a string column
    with pytest.raises(PolicyError, match="age"):
        lint_policy(policy, struct)


def test_summable_column_without_range_refuses():
    p = _mutate()
    p["columns"]["spend"] = {"publish": True, "kind": "numeric", "ops": ["sum"]}  # no range
    with pytest.raises(PolicyError, match="range"):
        load_policy(p)


def test_inverted_range_refuses():
    p = _mutate()
    p["columns"]["age"] = {"publish": True, "kind": "numeric", "range": [120, 0]}
    with pytest.raises(PolicyError, match="range"):
        load_policy(p)


def test_nonfinite_range_refuses():
    p = _mutate()
    p["columns"]["age"] = {"publish": True, "kind": "numeric", "range": [0, float("inf")]}
    with pytest.raises(PolicyError, match="range"):
        load_policy(p)


def test_entity_without_max_contributions_refuses():
    p = _mutate()
    p["privacy_unit"] = {"kind": "entity", "entity_column": "customer_id"}
    with pytest.raises(PolicyError, match="max_contributions"):
        load_policy(p)


def test_entity_without_entity_column_refuses():
    p = _mutate()
    p["privacy_unit"] = {"kind": "entity", "max_contributions": 5}
    with pytest.raises(PolicyError, match="entity_column"):
        load_policy(p)


@pytest.mark.parametrize("bad", [0, -1, "5", True])
def test_entity_bad_max_contributions_refuses(bad):
    # k scales every op's sensitivity, so a non-integer or < 1 cap must refuse, not coerce.
    # 0/-1 are out of range; "5" is the wrong type; True is a bool masquerading as k = 1.
    p = _mutate()
    p["privacy_unit"] = {
        "kind": "entity",
        "entity_column": "customer_id",
        "max_contributions": bad,
    }
    with pytest.raises(PolicyError, match="max_contributions"):
        load_policy(p)


def test_entity_column_absent_from_source_refuses():
    # When the source structure is known, the entity column must exist in it — otherwise
    # partitioning on it at ingestion would fail late. STRUCT has no 'customer_id'.
    p = _mutate()
    p["privacy_unit"] = {"kind": "entity", "entity_column": "customer_id", "max_contributions": 5}
    policy = load_policy(p)  # no structural schema here, so this passes
    with pytest.raises(PolicyError, match="entity_column|not present"):
        lint_policy(policy, STRUCT)


def test_complete_entity_policy_loads_and_serves():
    # A structurally complete entity policy now loads (contribution bounding is enforced at
    # ingestion and in sensitivity). An unpublished id column draws no warning.
    p = _mutate()
    p["privacy_unit"] = {"kind": "entity", "entity_column": "customer_id", "max_contributions": 5}
    p["columns"]["customer_id"] = {"publish": False}
    policy = load_policy(p)  # must not raise
    assert lint_policy(policy, dict(STRUCT, customer_id="INTEGER")) == []
    assert policy.privacy_unit.contribution_bound() == 5


def test_published_entity_column_warns_not_refuses():
    # Publishing the entity column makes a per-entity identifier filterable — single-person
    # -filter-shaped. It warns (DP still bounds it) but does not refuse.
    p = _mutate()
    p["privacy_unit"] = {"kind": "entity", "entity_column": "region", "max_contributions": 5}
    policy = load_policy(p)  # 'region' is published; must warn, not raise
    warnings = lint_policy(policy, STRUCT)
    assert any("published" in w and "entity_column" in w for w in warnings), warnings


# --- warnings do not refuse ----------------------------------------------------------


def test_high_cardinality_categorical_warns_not_refuses():
    p = _mutate()
    cats = [f"c{i}" for i in range(60)]  # exceeds limits.max_groups (50)
    p["columns"]["region"] = {"publish": True, "kind": "categorical", "categories": cats}
    policy = load_policy(p)  # must not raise
    warnings = lint_policy(policy, dict(STRUCT))
    assert any("categor" in w.lower() for w in warnings), warnings


def test_suspiciously_tight_range_warns_not_refuses():
    p = _mutate()
    p["columns"]["spend"] = {"publish": True, "kind": "numeric", "range": [1_000_000, 1_000_001]}
    policy = load_policy(p)  # must not raise
    warnings = lint_policy(policy, STRUCT)
    assert any("tight" in w.lower() or "range" in w.lower() for w in warnings), warnings


# --- to_schema yields the engine Schema from published columns only ------------------


def test_to_schema_published_only():
    policy = load_policy(VALID_POLICY)
    schema = policy.to_schema()
    assert isinstance(schema, Schema)
    assert set(schema.columns) == {"age", "spend", "region"}  # 'email' excluded
    assert schema.get("email") is None
    assert schema.get("age").value_range == (0.0, 120.0)
    assert schema.get("region").categories == ("N", "S", "E", "W")
    assert schema.get("spend").kind == "numeric"


# --- never data-derived: the loader invents no range or category ---------------------


def test_loader_never_derives_range_or_categories_from_data():
    # A published numeric column with NO declared range and count/filter-only ops is a
    # legal policy. The loader must leave its range unset — never fill it from a data scan.
    p = _mutate()
    p["columns"]["age"] = {"publish": True, "kind": "numeric", "ops": ["count", "filter"]}
    policy = load_policy(p)
    # Even after linting against the source structure, nothing is populated: the structural
    # schema carries dtypes, not values, so there is no channel for a data-derived bound.
    lint_policy(policy, STRUCT)
    age = next(c for c in policy.columns if c.name == "age")
    assert age.value_range is None, "loader must not synthesize a range from data"
    assert age.categories is None, "loader must not synthesize categories from data"


def test_isinstance_dataset_policy():
    assert isinstance(load_policy(VALID_POLICY), DatasetPolicy)


def test_categorical_without_categories_is_filter_only_not_refused():
    # A count/filter-only categorical need not declare a category domain: histogram is only
    # defaulted in when categories are present, so this loads instead of refusing.
    p = _mutate()
    p["columns"]["region"] = {"publish": True, "kind": "categorical"}
    policy = load_policy(p)  # must not raise
    region = next(c for c in policy.columns if c.name == "region")
    assert "histogram" not in region.effective_ops()
    assert set(region.effective_ops()) == {"count", "filter"}


def test_explicit_histogram_without_categories_still_refuses():
    # Asking for histogram explicitly with no declared bins still fails closed.
    p = _mutate()
    p["columns"]["region"] = {"publish": True, "kind": "categorical", "ops": ["histogram"]}
    with pytest.raises(PolicyError, match="categories"):
        load_policy(p)


def test_load_from_yaml_file(tmp_path):
    yaml = pytest.importorskip("yaml")
    path = tmp_path / "policy.yaml"
    path.write_text(yaml.safe_dump(VALID_POLICY))
    policy = load_policy(path)
    assert policy.dataset_id == "acme-customers-2026"
    # The YAML `range:` key maps onto value_range and is parsed to floats.
    age = next(c for c in policy.columns if c.name == "age")
    assert age.value_range == (0.0, 120.0)
