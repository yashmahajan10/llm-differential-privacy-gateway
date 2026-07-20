"""Entity-level contribution bounding, pinned by attack (MCP_DESIGN.md section 3.B).

THE GUARANTEE UNDER TEST
------------------------
When the privacy unit is an entity (a person owning up to k rows), "neighboring datasets"
differ by *all* of one entity's rows at once. The engine's row-level sensitivity is then
wrong by a factor of k: noise calibrated to a one-row change cannot hide a k-row change.
The system's answer is two-part — ingestion caps every entity to at most k rows
(max_contributions), and every op's sensitivity is scaled by k — and this file pins both
with the same optimal membership attacker used in attacks/membership.py.

GEOMETRY
--------
Two worlds differ by exactly one entity ("alice") whose rows all match a fixed COUNT
predicate. Post-cap her contribution is exactly K rows, so the two true counts are
separated by d = K. The attacker knows both counts (the DP adversary) and thresholds the
noisy release at their midpoint — the Neyman-Pearson test, Bayes-optimal at equal priors.
Closed forms, equal priors, Laplace scale b:

    P(success) = 1 - (1/2) e^(-d / (2b))
    ceiling    = e^eps / (1 + e^eps)      (max any eps-DP release can permit)

At eps = 0.5, K = 5:
  * row-calibrated noise (b = 1/eps = 2):   success ~= 0.857  — far ABOVE the 0.622
    ceiling. Row-level calibration on entity data is not entity-level eps-DP; the leak
    is real and this attacker measures it.
  * entity-calibrated noise (b = K/eps = 10): success = 1 - (1/2)e^(-eps/2) ~= 0.611 —
    back under the ceiling. Scaling by exactly k is also tight: the collapse lands just
    below the bound, not comfortably under it.

The entity-calibrated test runs the real path — an entity-unit DatasetPolicy through
load_dataset (which must cap alice's 8 source rows to K = 5) into an engine carrying the
policy's contribution bound — so it fails not only if the k-scaling is missing but also
if ingestion stops enforcing the cap (separation 8 against b = 10 pushes success to
~0.665, over the bound).

DETERMINISM AND TRIALS
----------------------
All noise flows through the section 5.5 seeded seam, so every number here is fixed given
the seeds — the assertions cannot flake. TRIALS = 4000 keeps the seed-independent
expected rates estimated to a binomial SE of ~0.008, so the tolerances below are ~3-4 SE
and a representative seed passes them; the two attack tests cost a few seconds total.
"""

from __future__ import annotations

import math
import random

import duckdb
import pytest

from attacks.membership import ceiling
from datasets.dataset_policy import (
    BudgetPolicy,
    ColumnPolicy,
    DatasetPolicy,
    DatasetSource,
    PrivacyUnit,
)
from datasets.ingest import load_dataset
from engine.accountant import BudgetAccountant
from engine.ast import AvgQuery, CountQuery, Filter, HistogramQuery, SumQuery
from engine.budget_store import SQLiteBudgetStore
from engine.engine import Engine
from engine.mechanism import LaplaceMechanism
from engine.result import DPResult
from engine.rng import SeededSource
from engine.schema import ColumnSpec, Schema
from engine.sensitivity import sensitivity

EPSILON = 0.5
K = 5  # max_contributions: the declared per-entity row cap
TRIALS = 4_000
NOISE_SEED = 20260720
WORLD_SEED = 733

# Tolerances against the seed-independent expected rates (binomial SE ~0.008 at T=4000).
TAU = 0.02
# The row-calibrated leak sits ~0.23 above the ceiling; 0.1 is a decisive, unflaky margin.
LEAK_MARGIN = 0.1

ATTACK_QUERY = CountQuery(filters=(Filter(column="plan", op="==", value="premium"),))


def analytic_success(separation: float, scale_b: float) -> float:
    """Optimal-attacker success distinguishing two Laplace releases `separation` apart."""
    return 1.0 - 0.5 * math.exp(-separation / (2.0 * scale_b))


# --- shared attack harness --------------------------------------------------------------


def _fresh_engine(conn, schema: Schema, mechanism: LaplaceMechanism, **engine_kw) -> Engine:
    """An engine on a throwaway in-memory accountant, exactly like the membership sweep:
    the object measured is a single release's leakage, never budget composition."""
    accountant = BudgetAccountant(
        store=SQLiteBudgetStore(":memory:"),
        identity="entity-attack-harness",
        epoch="experiment",
        total_epsilon=EPSILON + 1.0,
    )
    return Engine(conn, schema, accountant, mechanism=mechanism, **engine_kw)


def _true_premium_count(conn, table: str) -> int:
    return conn.execute(
        f"SELECT COUNT(*) FROM {table} WHERE plan = 'premium'"
    ).fetchone()[0]


def _attack_success_rate(
    world_in,  # (conn, table) with alice present
    world_out,  # (conn, table) with alice absent
    schema: Schema,
    **engine_kw,
) -> float:
    """TRIALS seeded releases through the real engine; midpoint-threshold decisions.

    The attacker is handed both true counts (the DP adversary knows the whole dataset
    except the target's membership); the threshold is their midpoint, so the decision
    rule stays optimal whatever separation the loaded worlds actually have.
    """
    mechanism = LaplaceMechanism(source=SeededSource(NOISE_SEED))
    world_rng = random.Random(WORLD_SEED)

    c_in = _true_premium_count(*world_in)
    c_out = _true_premium_count(*world_out)
    threshold = (c_in + c_out) / 2.0

    successes = 0
    for _ in range(TRIALS):
        present = world_rng.random() < 0.5
        conn, table = world_in if present else world_out
        engine = _fresh_engine(conn, schema, mechanism, table=table, **engine_kw)
        result = engine.answer(ATTACK_QUERY, EPSILON)
        assert isinstance(result, DPResult)
        successes += int((result.value > threshold) == present)
    return successes / TRIALS


# --- world 1: hand-built bounded tables (for the row-calibration leak) ------------------

_ROW_SCHEMA = Schema(
    columns={
        "plan": ColumnSpec(
            name="plan", kind="categorical", categories=("premium", "basic")
        )
    }
)


@pytest.fixture(scope="module")
def bounded_conn() -> duckdb.DuckDBPyConnection:
    """Multi-row-per-person data, already capped at K rows per entity: `data` holds the
    background entities plus alice (K premium rows), `data_absent` the background only.
    Bounding alone is not the guarantee — noise must also be calibrated to K."""
    conn = duckdb.connect(":memory:")
    conn.execute("CREATE TABLE data (customer_id INTEGER, plan TEXT)")
    for entity in range(1, 31):  # background: 4 rows each, half premium
        conn.executemany(
            "INSERT INTO data VALUES (?, ?)",
            [(entity, "premium"), (entity, "premium"), (entity, "basic"), (entity, "basic")],
        )
    conn.executemany("INSERT INTO data VALUES (?, ?)", [(999, "premium")] * K)
    conn.execute("CREATE TABLE data_absent AS SELECT * FROM data WHERE customer_id <> 999")
    return conn


def test_row_calibrated_noise_leaks_entity_membership(bounded_conn) -> None:
    # THE LEAK, DEMONSTRATED: today's engine calibrates COUNT noise to delta_f = 1 (one
    # ROW), but alice's presence moves the count by K. The optimal attacker's success
    # blows past the eps-DP ceiling — empirical proof that row-level calibration on
    # entity data does not deliver the entity-level guarantee, and that this harness
    # detects under-noising when it exists (the teeth behind the test below).
    worlds = ((bounded_conn, "data"), (bounded_conn, "data_absent"))
    rate = _attack_success_rate(*worlds, schema=_ROW_SCHEMA)
    assert rate > ceiling(EPSILON) + LEAK_MARGIN
    # And it leaks by exactly the predicted amount for b = 1/eps — the harness is
    # calibrated, not merely lucky.
    assert rate == pytest.approx(analytic_success(K, 1.0 / EPSILON), abs=TAU)


# --- world 2: the real path (policy -> ingestion cap -> k-calibrated engine) ------------


def _entity_policy(csv_path, dataset_id: str) -> DatasetPolicy:
    return DatasetPolicy(
        dataset_id=dataset_id,
        source=DatasetSource(path=str(csv_path), format="csv"),
        privacy_unit=PrivacyUnit(
            kind="entity", entity_column="customer_id", max_contributions=K
        ),
        columns=(
            ColumnPolicy(name="customer_id", publish=False),
            ColumnPolicy(
                name="plan",
                publish=True,
                kind="categorical",
                categories=("premium", "basic"),
            ),
            ColumnPolicy(
                name="spend", publish=True, kind="numeric", value_range=(0.0, 100.0)
            ),
        ),
        budget=BudgetPolicy(
            total_epsilon=1_000.0,
            per_query_epsilon=EPSILON,
            epoch="test",
            composition="pure",
        ),
    )


def _write_world_csvs(tmp_dir) -> tuple:
    """world_in.csv: background entities (4 rows each) plus alice with EIGHT premium
    rows — over the K = 5 cap, so ingestion must truncate her to K for the separation
    (and the guarantee) to come out right. world_out.csv: background only."""
    rows = []
    for entity in range(1, 31):
        rows += [
            (entity, "premium", 20.0),
            (entity, "premium", 35.0),
            (entity, "basic", 10.0),
            (entity, "basic", 5.0),
        ]
    background = rows[:]
    alice = [(999, "premium", 50.0 + i) for i in range(8)]

    paths = (tmp_dir / "world_in.csv", tmp_dir / "world_out.csv")
    for path, content in zip(paths, (background + alice, background)):
        lines = ["customer_id,plan,spend"]
        lines += [f"{cid},{plan},{spend}" for cid, plan, spend in content]
        path.write_text("\n".join(lines) + "\n")
    return paths


@pytest.fixture(scope="module")
def entity_worlds(tmp_path_factory):
    """Both worlds loaded through the real ingestion path under an entity-unit policy.
    Returns ((conn, table) present, (conn, table) absent, policy)."""
    tmp_dir = tmp_path_factory.mktemp("entity_attack")
    path_in, path_out = _write_world_csvs(tmp_dir)
    policy_in = _entity_policy(path_in, "entity-attack-in")
    policy_out = _entity_policy(path_out, "entity-attack-out")
    loaded_in = load_dataset(policy_in)
    loaded_out = load_dataset(policy_out)
    return (loaded_in.conn, "data"), (loaded_out.conn, "data"), policy_in


def test_entity_calibration_defeats_the_attack(entity_worlds) -> None:
    # THE GUARANTEE (red-first): served through the real path — entity-unit policy,
    # ingestion capping alice from 8 rows to K, an engine carrying the policy's
    # contribution bound — the same optimal attacker collapses back under the eps-DP
    # ceiling. This fails if the linter still refuses entity policies, if sensitivity
    # is not scaled by k, or if ingestion stops capping (separation 8 vs b = 10 lands
    # at ~0.665, over the bound).
    world_in, world_out, policy = entity_worlds

    # The cap is load-bearing for the math: alice contributes exactly K rows.
    c_in = _true_premium_count(*world_in)
    c_out = _true_premium_count(*world_out)
    assert c_in - c_out == K

    rate = _attack_success_rate(
        world_in,
        world_out,
        schema=policy.to_schema(),
        contribution_bound=policy.privacy_unit.contribution_bound(),
    )
    assert rate <= ceiling(EPSILON) + TAU
    # Not vacuously: the attacker still performs at the analytic optimum for b = K/eps,
    # so a broken attacker cannot fake the collapse.
    assert rate == pytest.approx(analytic_success(K, K / EPSILON), abs=TAU)


# --- sensitivity scales by k for every op -----------------------------------------------

_OP_SCHEMA = Schema(
    columns={
        "spend": ColumnSpec(name="spend", kind="numeric", value_range=(-80.0, 60.0)),
        "plan": ColumnSpec(
            name="plan", kind="categorical", categories=("premium", "basic")
        ),
    }
)


def test_sensitivity_scales_by_k_for_every_op() -> None:
    # delta_f under entity neighbors is k times the row-level value for every op: an
    # entity's k rows can all match a COUNT filter, all carry the extreme clamped value
    # for SUM/AVG, and change a histogram's bin vector by L1 = k. max(|L|,|U|) = 80 here,
    # so the abs() semantics are pinned under scaling too.
    k = 7
    assert sensitivity(CountQuery(), _OP_SCHEMA, contribution_bound=k) == k
    assert sensitivity(SumQuery(column="spend"), _OP_SCHEMA, contribution_bound=k) == k * 80.0
    assert sensitivity(AvgQuery(column="spend"), _OP_SCHEMA, contribution_bound=k) == k * 80.0
    assert sensitivity(HistogramQuery(group_by="plan"), _OP_SCHEMA, contribution_bound=k) == k

    # k = 1 is the row-level default: explicit and omitted must agree exactly, so the
    # row-unit path is unchanged by the parameter's existence.
    for query in (
        CountQuery(),
        SumQuery(column="spend"),
        AvgQuery(column="spend"),
        HistogramQuery(group_by="plan"),
    ):
        assert sensitivity(query, _OP_SCHEMA, contribution_bound=1) == sensitivity(
            query, _OP_SCHEMA
        )


def test_sensitivity_rejects_invalid_contribution_bounds() -> None:
    # A wrong k silently mis-calibrates every release, so anything but an integer >= 1
    # fails loud with ValueError. bool is rejected explicitly: True == 1 numerically but
    # a policy that produced a bool for max_contributions is malformed, not k = 1.
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ValueError):
            sensitivity(CountQuery(), _OP_SCHEMA, contribution_bound=bad)
