"""MCP server tests (MCP_DESIGN.md section 3.F, querying plane only).

These pin the section 6 verification item "dynamic tools reflect policy": the generated
tool schemas expose exactly the published columns with their legal ops, an unpublished
column is absent from every enum and is rejected if forced, results carry the interval
and the decremented budget, and an exhausted budget refuses as a first-class result -
never as a tool error inviting a retry, and never as a noisier answer.

The querying agent is untrusted: the generated schemas only steer it toward valid
queries. The trusted Validator below the surface remains the real gate, which is why
the forced-unpublished-column test exists at all.
"""

from __future__ import annotations

import json

import anyio
import duckdb
import pytest
from mcp.shared.memory import (
    create_connected_server_and_client_session as _connect,
)

from datasets.dataset_policy import (
    BudgetPolicy,
    ColumnPolicy,
    DatasetPolicy,
    DatasetSource,
    PrivacyUnit,
)

# --- fixture policy ------------------------------------------------------------------
#
# Published: two summable numerics (age, income), one numeric with NO declared range
# (score - filter/count only, never summable), two categoricals with declared bins
# (region, dept). Unpublished: email - it must be absent from every generated enum and
# rejected by the validator if forced anyway.

PUBLISHED_NUMERIC_SUMMABLE = ("age", "income")
PUBLISHED_CATEGORICAL = ("region", "dept")
PUBLISHED_FILTERABLE = ("age", "income", "score", "region", "dept")
UNPUBLISHED = "email"


def _policy(total_epsilon: float = 5.0, per_query_epsilon: float = 0.5) -> DatasetPolicy:
    return DatasetPolicy(
        dataset_id="mcp-unit-test",
        source=DatasetSource(path="unused.csv", format="csv"),
        privacy_unit=PrivacyUnit(kind="row"),
        columns=(
            ColumnPolicy(name="age", publish=True, kind="numeric", value_range=(0, 100)),
            ColumnPolicy(name="income", publish=True, kind="numeric", value_range=(0, 10_000)),
            ColumnPolicy(name="score", publish=True, kind="numeric"),  # no range: not summable
            ColumnPolicy(name="region", publish=True, kind="categorical", categories=("N", "S")),
            ColumnPolicy(name="dept", publish=True, kind="categorical", categories=("eng", "ops")),
            ColumnPolicy(name="email", publish=False),
        ),
        budget=BudgetPolicy(
            total_epsilon=total_epsilon,
            per_query_epsilon=per_query_epsilon,
            epoch="test",
            composition="pure",
        ),
    )


def _conn() -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(":memory:")
    conn.execute(
        "CREATE TABLE data (age INTEGER, income INTEGER, score INTEGER,"
        " region TEXT, dept TEXT, email TEXT)"
    )
    conn.execute(
        "INSERT INTO data VALUES"
        " (30, 1000, 7, 'N', 'eng', 'a@x.com'),"
        " (40, 2000, 5, 'S', 'ops', 'b@x.com'),"
        " (50, 3000, 9, 'N', 'eng', 'c@x.com'),"
        " (60, 4000, 3, 'S', 'ops', 'd@x.com')"
    )
    return conn


def _server(tmp_path, **budget_kw):
    from mcp_server.server import create_server

    return create_server(
        _policy(**budget_kw),
        _conn(),
        tmp_path / "budget.db",
        identity="tester",
        delta=1e-6,
    )


# --- async plumbing (plain pytest; anyio is already an mcp dependency) ---------------


def _list_tools(server):
    return anyio.run(server.list_tools)


def _call_tool(server, name: str, arguments: dict):
    """Drive the server through a real in-memory client session, so the result has the
    wire shape (isError, content, structuredContent) a real client sees."""

    async def go():
        async with _connect(server) as session:
            return await session.call_tool(name, arguments)

    return anyio.run(go)


def _payload(result) -> dict:
    """The tool result's JSON payload, from structured content or the text fallback."""
    if result.structuredContent:
        return result.structuredContent
    return json.loads(result.content[0].text)


def _tool_schema(server, name: str) -> dict:
    tools = {t.name: t for t in _list_tools(server)}
    assert name in tools, f"tool {name!r} not registered; got {sorted(tools)}"
    return tools[name].inputSchema


def _enum_values(schema: object) -> list:
    """Every enum member and const value anywhere in a JSON schema."""
    found: list = []
    if isinstance(schema, dict):
        if isinstance(schema.get("enum"), list):
            found.extend(schema["enum"])
        if "const" in schema:
            found.append(schema["const"])
        for value in schema.values():
            found.extend(_enum_values(value))
    elif isinstance(schema, list):
        for value in schema:
            found.extend(_enum_values(value))
    return found


def _column_enum(schema: dict, prop: str) -> list:
    """The enum of one top-level property (tolerating a one-value const rendering)."""
    return _enum_values(schema["properties"][prop])


def _filter_column_enum(schema: dict) -> list:
    """The enum of the filter object's `column` field, wherever pydantic put the model."""
    for definition in schema.get("$defs", {}).values():
        props = definition.get("properties", {})
        if "column" in props and "op" in props and "value" in props:
            return _enum_values(props["column"])
    pytest.fail(f"no filter model found in schema $defs: {json.dumps(schema)[:400]}")


# --- the querying surface is exactly the querying plane ------------------------------


def test_tool_surface_is_querying_plane_only(tmp_path):
    names = sorted(t.name for t in _list_tools(_server(tmp_path)))
    assert names == ["average", "count", "get_budget", "histogram", "sum"]


# --- generated schemas expose exactly the published columns --------------------------


def test_sum_and_average_column_enums_are_exactly_the_summable_published_numerics(tmp_path):
    server = _server(tmp_path)
    for tool in ("sum", "average"):
        enum = _column_enum(_tool_schema(server, tool), "column")
        assert sorted(enum) == sorted(PUBLISHED_NUMERIC_SUMMABLE)
        assert "score" not in enum  # no declared range -> never summable
        assert UNPUBLISHED not in enum


def test_histogram_group_by_enum_is_exactly_the_published_categoricals(tmp_path):
    enum = _column_enum(_tool_schema(_server(tmp_path), "histogram"), "group_by")
    assert sorted(enum) == sorted(PUBLISHED_CATEGORICAL)


def test_filter_column_enum_is_exactly_the_published_filterable_columns(tmp_path):
    server = _server(tmp_path)
    for tool in ("count", "sum", "average", "histogram"):
        enum = _filter_column_enum(_tool_schema(server, tool))
        assert sorted(enum) == sorted(PUBLISHED_FILTERABLE)


def test_unpublished_column_is_absent_from_every_enum_of_every_tool(tmp_path):
    server = _server(tmp_path)
    for tool in _list_tools(server):
        values = _enum_values(tool.inputSchema)
        assert UNPUBLISHED not in values, f"unpublished column leaked into {tool.name}"


# --- forced unpublished column is rejected (the validator is the gate) ---------------


def test_forced_unpublished_column_is_rejected_as_tool_error(tmp_path):
    server = _server(tmp_path)
    result = _call_tool(server, "sum", {"column": UNPUBLISHED})
    assert result.isError

    result = _call_tool(
        server,
        "count",
        {"filters": [{"column": UNPUBLISHED, "op": "==", "value": "a@x.com"}]},
    )
    assert result.isError


def test_rejection_tool_error_carries_rule_and_reason(tmp_path):
    # A query the generated schema permits but policy rejects: a filter window
    # narrower than min_window_fraction of the declared span (a disguised row lookup).
    # This must surface the validation rule and reason so the agent can repair.
    server = _server(tmp_path)
    result = _call_tool(
        server,
        "count",
        {
            "filters": [
                {"column": "age", "op": ">=", "value": 50},
                {"column": "age", "op": "<=", "value": 51},
            ]
        },
    )
    assert result.isError
    text = result.content[0].text
    assert "filter_narrowing" in text
    assert "window" in text


# --- answers carry the interval and the decremented budget ---------------------------


def test_count_answers_with_interval_and_decrements_budget(tmp_path):
    server = _server(tmp_path)

    first = _payload(_call_tool(server, "count", {}))
    assert first["kind"] == "scalar"
    assert first["margin"] > 0
    assert first["confidence"] == 0.95
    assert first["epsilon_spent"] == pytest.approx(0.5)
    assert first["remaining_epsilon"] == pytest.approx(4.5)

    budget = _payload(_call_tool(server, "get_budget", {}))
    assert budget["remaining_epsilon"] == pytest.approx(4.5)
    assert budget["can_afford"] is True

    second = _payload(_call_tool(server, "count", {}))
    assert second["remaining_epsilon"] == pytest.approx(4.0)


def test_every_query_tool_result_carries_remaining_budget(tmp_path):
    # The remaining budget rides on EVERY answer, not just get_budget, so a looping agent
    # can self-throttle before the hard refusal and the demo shows the budget ticking down
    # without narration. Pin it on all four query tools so the field cannot silently
    # regress off any one of them.
    server = _server(tmp_path)
    calls = (
        ("count", {}),
        ("sum", {"column": "age"}),
        ("average", {"column": "income"}),
        ("histogram", {"group_by": "region"}),
    )
    remaining = []
    for name, arguments in calls:
        payload = _payload(_call_tool(server, name, arguments))
        assert "remaining_epsilon" in payload, f"{name} answer omits remaining_epsilon"
        remaining.append(payload["remaining_epsilon"])
    # Each query spent per_query_epsilon (0.5) from a 5.0 budget, in order, so the budget
    # rides down monotonically: 4.5, 4.0, 3.5, 3.0.
    assert remaining == [pytest.approx(v) for v in (4.5, 4.0, 3.5, 3.0)]


# --- exhausted budget refuses as a result, never an error, never a noisier answer ----


def test_exhausted_budget_refuses_as_result_not_error(tmp_path):
    server = _server(tmp_path, total_epsilon=0.5, per_query_epsilon=0.5)

    first = _call_tool(server, "count", {})
    assert not first.isError
    assert _payload(first)["kind"] == "scalar"

    second = _call_tool(server, "count", {})
    assert not second.isError, "a refusal is a first-class result, not a tool error"
    payload = _payload(second)
    assert payload["kind"] == "refusal"
    assert "budget" in payload["reason"]


# --- resources and prompt ------------------------------------------------------------


def test_resources_and_prompt_are_registered(tmp_path):
    server = _server(tmp_path)

    async def go():
        resources = await server.list_resources()
        prompts = await server.list_prompts()
        guarantee = await server.read_resource("dp://guarantee")
        return resources, prompts, list(guarantee)

    resources, prompts, guarantee = anyio.run(go)
    uris = sorted(str(r.uri) for r in resources)
    assert uris == ["dp://budget", "dp://guarantee", "dp://schema"]
    assert [p.name for p in prompts] == ["privacy_aware_analyst"]
    text = guarantee[0].content
    assert "differential privacy" in text
    assert "refus" in text  # refusal semantics are stated, not hidden


# --- entity privacy unit loads and serves end to end ---------------------------------


def _entity_server(tmp_path):
    """An entity-unit deployment through the real ingestion path: a CSV where each customer
    owns several rows, loaded under an entity policy (max_contributions = 2) so the cap and
    the k-scaling are both exercised behind the MCP surface."""
    from datasets.ingest import load_dataset
    from mcp_server.server import create_server

    csv = tmp_path / "events.csv"
    lines = ["customer_id,plan"]
    for cid in range(1, 21):  # 20 customers, 4 rows each -> capped to 2
        lines += [f"{cid},premium", f"{cid},premium", f"{cid},basic", f"{cid},basic"]
    csv.write_text("\n".join(lines) + "\n")

    policy = DatasetPolicy(
        dataset_id="mcp-entity-test",
        source=DatasetSource(path=str(csv), format="csv"),
        privacy_unit=PrivacyUnit(
            kind="entity", entity_column="customer_id", max_contributions=2
        ),
        columns=(
            ColumnPolicy(name="customer_id", publish=False),
            ColumnPolicy(
                name="plan", publish=True, kind="categorical", categories=("premium", "basic")
            ),
        ),
        budget=BudgetPolicy(
            total_epsilon=5.0, per_query_epsilon=0.5, epoch="test", composition="pure"
        ),
    )
    loaded = load_dataset(policy)
    return create_server(
        policy, loaded.conn, tmp_path / "budget.db", identity="tester", delta=loaded.delta
    )


def test_entity_policy_loads_and_serves(tmp_path):
    # The whole entity path behind the surface: ingestion capped each customer to 2 rows,
    # the count tool answers, and the budget depletes exactly as for a row-unit deployment.
    server = _entity_server(tmp_path)

    first = _payload(_call_tool(server, "count", {}))
    assert first["kind"] == "scalar"
    assert first["margin"] > 0
    assert first["remaining_epsilon"] == pytest.approx(4.5)

    second = _payload(_call_tool(server, "count", {}))
    assert second["remaining_epsilon"] == pytest.approx(4.0)


def test_entity_guarantee_names_the_unit(tmp_path):
    # The guarantee resource states the entity unit honestly: the individual protected is a
    # customer, contributing at most max_contributions rows.
    server = _entity_server(tmp_path)
    guarantee = anyio.run(lambda: server.read_resource("dp://guarantee"))
    text = list(guarantee)[0].content
    assert "customer_id" in text
    assert "at most 2 rows" in text
