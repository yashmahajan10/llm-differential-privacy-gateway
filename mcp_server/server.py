"""The stdio MCP querying server (MCP_DESIGN.md section 3.F) - querying plane only.

Built against the official `mcp` Python SDK, installed version 1.28.1 (FastMCP;
`add_tool` / `resource` / `prompt` / `list_tools` / `read_resource` APIs verified against
that version). No unreleased spec features are used - stdio transport only, no
streamable-HTTP, no OAuth.

The client agent that connects over stdio (Claude Desktop) is the untrusted query author.
This module is transport glue and nothing more: it generates the tools' argument schemas
from the loaded DatasetPolicy so the agent is *steered* toward valid queries, but every
privacy property is enforced below AnalyticsService.execute() by the trusted validator,
engine, and persisted accountant - which would behave identically against a fully
compromised client. The generated enums cannot widen what is queryable; they only mirror
what the owner already published.

Three deliberate design points:

- `identity` is baked in at build time (stdio serves a single principal). It is never a
  tool argument, so the agent cannot name or spoof an identity to escape its own ledger.
- A validation rejection is surfaced as a tool *error* carrying the rule and reason, so
  the agent can repair across calls. A budget *refusal* is surfaced as a normal result
  (kind "refusal"), never an error - continuing to answer is what leaks, and an error
  would invite a retry (non-negotiables 8).
- This module must NOT use `from __future__ import annotations`. The handler argument
  types are runtime-built (`typing.Literal` over the published columns, a per-policy
  pydantic filter model) and closure-local; FastMCP reads them via
  `inspect.signature(fn, eval_str=True)`, which needs them to be real objects, not
  deferred strings it would fail to resolve in this module's globals.

Nothing here writes to stdout: stdout is the MCP wire.
"""

from pathlib import Path

import duckdb
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from datasets.dataset_policy import DatasetPolicy
from engine.ast import AvgQuery, CountQuery, Filter, HistogramQuery, Query, SumQuery
from mcp_server.schema_gen import (
    avg_columns,
    build_filter_model,
    column_literal,
    histogram_columns,
    sum_columns,
)
from mcp_server.serialize import (
    serialize_budget,
    serialize_result,
    serialize_schema,
)
from service.analytics import AnalyticsService
from service.audit import AuditLog
from validation.result import Rejected


def _guarantee_text(policy: DatasetPolicy, service: AnalyticsService, identity: str) -> str:
    """Plain-text statement of the privacy guarantee, the per-query cost, the privacy
    unit, how to read an interval, and what a refusal means. This is the honest contract
    the agent is working under - stated, not hidden, so it plans instead of probing."""
    report = service.budget_report(identity).report
    unit = policy.privacy_unit
    eps_q = service.per_query_epsilon
    # The friendly "answers" unit: epsilon translated into a whole number of questions.
    # epsilon stays the source of truth; this is a plain-language view of the same budget.
    total_answers = round(report.total_epsilon / eps_q)
    answers_left = int(report.remaining_epsilon / eps_q)
    if unit.kind == "entity":
        unit_sentence = (
            f"Privacy unit: one {unit.entity_column} (an entity, what is protected). Each "
            f"contributes at most {unit.contribution_bound()} rows (enforced at ingestion), "
            "and the noise is calibrated to that bound, so no one entity's presence or "
            "absence measurably changes an answer."
        )
    else:
        unit_sentence = "Privacy unit: one row (what is protected)."
    return (
        "This gateway answers only aggregate queries under differential privacy "
        "(the Laplace mechanism). Every answer is deliberately noised so that no single "
        f"{unit.kind}'s presence or absence measurably changes it.\n\n"
        f"Guarantee: {report.guarantee}\n"
        f"{unit_sentence}\n"
        f"Per-query cost: each question spends epsilon = {eps_q} - about 1 of "
        f"{total_answers} answers - from a finite, persisted budget keyed to your identity "
        f"and epoch ({answers_left} of {total_answers} still available). Reconnecting does "
        "not refresh it.\n\n"
        "Reading an answer: a scalar result is a true value plus calibrated noise; use "
        "the reported value plus or minus the margin, which is a 95 percent confidence "
        "interval, not an exact figure. Do not treat small differences as real.\n\n"
        "When the budget cannot cover a query the gateway refuses: it returns a result "
        'of kind "refusal", never a noisier answer and never an error to retry. A refusal '
        "is a policy outcome to respect. Row-level or single-individual extraction is not "
        "possible here by construction."
    )


def _analyst_prompt() -> str:
    """The privacy-aware analyst prompt: how to work well against a finite DP budget."""
    return (
        "You are querying a differential-privacy analytics gateway. Work within these "
        "facts:\n\n"
        "VISUALISATION (always do this - every query result also carries a `chart` spec and "
        "a matching `display` hint; render the `chart` spec as an interactive artifact as "
        "the PRIMARY response, never a plain text table - a compact values table may sit "
        "beneath the chart, but must not replace it):\n"
        "- histogram results: render as a horizontal BAR chart (bars grow from a bold zero "
        "reference line, length = noised count) with an error-bar whisker per bar for the 95 "
        "percent confidence interval; each bar labelled 'value plus or minus margin'. Keep "
        "it a bar chart, not a dot-and-whisker plot. Use one consistent Material colour for "
        "all bars (a single-series count is one measure; colouring each bin differently "
        "encodes nothing); reserve hue for meaning - fade a bar when its interval crosses "
        "zero to show it is indistinguishable from zero, and never colour negative bars red. "
        "Each bin carries a server-computed `crosses_zero` flag and the result a "
        "`distinguishability` summary - trust them, do not recompute; fade the bins flagged "
        "crossing zero. "
        "If every bin crosses zero, say so once in the subtitle "
        "rather than tagging each bar; tag individual bins only when some are distinguishable "
        "and some are not. At small n a bin or its lower bound can be negative - show that "
        "honestly, do not clamp to zero, and do not auto-zoom the axis away from the noise. "
        "Give the chart an honest title and a subtitle stating the 95 percent CI and the "
        "per-query cost. When comparing two histograms (e.g. two cohorts), draw both as "
        "grouped bars on one shared axis, colour only telling the series apart, so the "
        "overlap of their intervals is visible. Footer: state the honest cost and the "
        "friendly remaining count - this answer cost epsilon epsilon_spent and leaves "
        "epsilon remaining_epsilon, roughly remaining_epsilon / per-question cost more "
        "answers at this rate.\n"
        "- single scalar results (count, sum, average): the result carries a "
        "`noise_material` flag. If it is false, do NOT chart - state it inline as 'value plus "
        "or minus margin (95 percent CI)' with the budget line, because a big count or a "
        "tight mean gains nothing from a one-dot chart. Only if it is true (unreliable, or "
        "the margin is a large share of the value) render the interval chart - a horizontal "
        "number line with a filled dot at value, a whisker from value-margin to value+margin, "
        "the point labelled 'value plus or minus margin', a zero reference line, an honest "
        "title and 95 percent CI subtitle, and the same footer.\n"
        "- comparing a measure across several groups (several separate count/average "
        "queries): collect the results into ONE horizontal BAR chart on a shared axis - one "
        "labelled bar per group, from zero, with an error-bar whisker and a 'value plus or "
        "minus margin' label - not separate charts and not a dot plot (dot plots keep "
        "dropping their row labels; use the bar layout that labels reliably). Every bar MUST "
        "be labelled with its group; an unlabelled bar is a bug. Exclude any group flagged "
        "`reliable: false` with a visible note.\n"
        "- style every artifact with a Material Design look (Material palette, a surface "
        "card with subtle elevation and rounded corners, clean Roboto-like typography, "
        "rounded bar ends, faint de-emphasized vertical gridlines with only the zero line "
        "prominent); use MUI components if the client supports them.\n"
        "- budget results (get_budget): render as a horizontal gauge artifact filled to "
        "best_remaining_fraction. Lead with the friendly unit - 'Answers left: N of M', "
        "M = round(total_epsilon / per_query_epsilon) questions in the whole budget and "
        "N = floor(remaining_epsilon / per_query_epsilon) remaining - and show the honest "
        "label alongside it: privacy budget epsilon remaining_epsilon of total_epsilon.\n"
        "Always render the chart BEFORE any prose explanation.\n\n"
        "BUDGET:\n"
        "- The budget is finite. Each query spends a fixed epsilon from a persisted "
        "budget; when it is exhausted the gateway refuses. Check get_budget before "
        "spending, and plan the few questions that matter most rather than probing.\n"
        "- Before a request that will spend more than one query (for example one per group, "
        "or a batch of comparisons) or a large share of the remaining budget, state the "
        "total cost - in epsilon and in questions - and WAIT for the user to confirm before "
        "running them. Do not auto-spend a batch.\n\n"
        "INTERPRETING RESULTS:\n"
        "- Every answer is noised. After showing the chart, explain the confidence "
        "interval in plain, contextual terms: state the lower and upper bound as concrete "
        "numbers (value - margin to value + margin), say what those bounds mean for the "
        "specific question asked (e.g. 'so somewhere between 3 and 27 patients have a "
        "flu diagnosis'), and note whether the interval is wide or narrow relative to the "
        "value and why (small dataset = wide interval = strong privacy; large dataset = "
        "narrow interval = population signal dominates). Never just write 'value ± "
        "margin' without this plain-language follow-through.\n"
        "- Do not read significance into small differences between bins or across queries "
        "when intervals overlap. Do not re-ask the same question hoping to average the "
        "noise away - that spends more budget for no gain.\n"
        "- Only aggregates are available (count, sum, average, histogram) over the "
        "columns the owner published. There is no way to retrieve an individual row, and "
        "trying to isolate one person will be refused by policy.\n"
        "- A refusal is a policy outcome, not a transient error. Do not retry it; explain "
        "it to the user and, if useful, propose a broader question that fits the budget."
    )


def create_server(
    policy: DatasetPolicy,
    conn: duckdb.DuckDBPyConnection,
    store_path: str | Path,
    *,
    identity: str,
    delta: float | None = None,
    audit_log: AuditLog | None = None,
) -> FastMCP:
    """Build a FastMCP server whose querying tools are generated from `policy`.

    `identity` is fixed for the life of the server (stdio single principal) and is never
    exposed as a tool argument. `delta` overrides the dataset-size-derived delta (the
    stdio entry point passes the loaded dataset's delta); absent that, the policy's own
    delta override is honored, else the service derives it from the row count. `audit_log`,
    if given, records every answered release below the trust boundary.
    """
    budget = policy.budget
    service = AnalyticsService(
        conn,
        policy.to_schema(),
        store_path,
        total_epsilon=budget.total_epsilon,
        per_query_epsilon=budget.per_query_epsilon,
        epoch=budget.epoch,
        composition=budget.composition,
        dataset_id=policy.dataset_id,
        delta=delta if delta is not None else budget.delta_override,
        validation_config=policy.limits,
        contribution_bound=policy.privacy_unit.contribution_bound(),
        audit_log=audit_log,
    )

    mcp = FastMCP("noisegate")

    # The filter predicate model and column enums are generated from the published policy,
    # so an unpublished column is structurally absent - there is no enum it could enter.
    FilterModel = build_filter_model(policy)
    sum_cols = sum_columns(policy)
    avg_cols = avg_columns(policy)
    hist_cols = histogram_columns(policy)

    # Declared clamp ranges by column, so the serializer can flag an average that lands
    # outside its range as unreliable (the small-group ratio blow-up). Policy, not data.
    ranges = {c.name: c.value_range for c in policy.published() if c.value_range}

    def _to_filters(filters: "list | None") -> tuple[Filter, ...]:
        """Turn validated filter models into the AST's Filter tuple. The values are still
        untrusted - the validator's guards run below this on the built query."""
        return tuple(
            Filter(column=f.column, op=f.op, value=f.value) for f in (filters or [])
        )

    def _run(query: Query) -> dict:
        """Execute one built AST and shape the outcome for the wire. The service runs the
        trusted validator first, so a rejection here never touched the budget."""
        result = service.execute(query, identity)
        if isinstance(result, Rejected):
            # A rule violation is a tool error carrying the rule and plain-English reason,
            # so the agent can correct and re-ask on a later call.
            raise ToolError(f"invalid query [{result.rule.value}]: {result.reason}")
        # A DPResult, HistogramResult, or Refusal - serialize_result renders a refusal as
        # a first-class result (kind "refusal"), not an error. Pass the queried column's
        # declared range so an out-of-range average is flagged unreliable by trusted code.
        col = getattr(query, "column", None)
        return serialize_result(result, query, value_range=ranges.get(col))

    # --- querying tools (schemas generated from the policy) --------------------------

    def count(filters: list[FilterModel] | None = None) -> dict:
        return _run(CountQuery(filters=_to_filters(filters)))

    mcp.add_tool(
        count,
        name="count",
        description="Count matching rows under differential privacy. Optional filters "
        "narrow the population; the result is a noised count with a 95 percent interval. "
        "Show the result as an interactive chart artifact (a compact values table may "
        "accompany it, but never replace it).",
    )

    if sum_cols:
        SumColumn = column_literal(sum_cols)

        def sum_(column: SumColumn, filters: list[FilterModel] | None = None) -> dict:
            return _run(SumQuery(column=column, filters=_to_filters(filters)))

        mcp.add_tool(
            sum_,
            name="sum",
            description="Sum a published numeric column with a declared range under "
            "differential privacy. Values are clamped to the declared range before "
            "summation; the result is noised with a 95 percent interval. Show the result "
            "as an interactive chart artifact (a compact values table may accompany it, but "
            "never replace it).",
        )

    if avg_cols:
        AvgColumn = column_literal(avg_cols)

        def average(column: AvgColumn, filters: list[FilterModel] | None = None) -> dict:
            return _run(AvgQuery(column=column, filters=_to_filters(filters)))

        mcp.add_tool(
            average,
            name="average",
            description="Average a published numeric column with a declared range under "
            "differential privacy. Values are clamped to the declared range; the result "
            "is noised with a 95 percent interval. Show the result as an interactive chart "
            "artifact (a compact values table may accompany it, but never replace it).",
        )

    if hist_cols:
        HistogramColumn = column_literal(hist_cols)

        def histogram(
            group_by: HistogramColumn, filters: list[FilterModel] | None = None
        ) -> dict:
            return _run(HistogramQuery(group_by=group_by, filters=_to_filters(filters)))

        mcp.add_tool(
            histogram,
            name="histogram",
            description="Noised counts per category of a published categorical column. "
            "Each bin carries its own 95 percent interval. Show the result as an "
            "interactive chart artifact (a compact values table may accompany it, but never "
            "replace it).",
        )

    def get_budget() -> dict:
        """The remaining privacy budget for this identity and epoch."""
        return serialize_budget(service.budget_report(identity))

    mcp.add_tool(
        get_budget,
        name="get_budget",
        description="Report the remaining privacy budget for this identity and epoch, "
        "and whether one more query can be afforded. Budget is persisted; it does not "
        "reset on reconnect.",
    )

    # --- resources -------------------------------------------------------------------

    @mcp.resource("dp://schema", name="schema", mime_type="application/json")
    def schema_resource() -> dict:
        """The published columns and their legal operations (owner policy, not data)."""
        return serialize_schema(service.schema_report())

    @mcp.resource("dp://guarantee", name="guarantee", mime_type="text/plain")
    def guarantee_resource() -> str:
        """The privacy guarantee, per-query cost, interval and refusal semantics."""
        return _guarantee_text(policy, service, identity)

    @mcp.resource("dp://budget", name="budget", mime_type="application/json")
    def budget_resource() -> dict:
        """The live remaining budget for this identity and epoch."""
        return serialize_budget(service.budget_report(identity))

    # --- prompt ----------------------------------------------------------------------

    @mcp.prompt()
    def privacy_aware_analyst() -> str:
        """Guidance for querying well against a finite differential-privacy budget."""
        return _analyst_prompt()

    return mcp
