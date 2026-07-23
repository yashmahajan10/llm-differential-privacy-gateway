"""Result and budget serialization for the MCP surface.

The numeric dict shapes mirror `api/main.py` (`_serialize`, `_describe_query`, the
`/budget` handler) byte for byte, so a result means the same thing on every transport.
Every answer echoes the AST that produced it (auditability) and carries
`remaining_epsilon`, so an agent can self-throttle without a separate budget call.

The MCP payloads additionally carry a `chart` spec and a `display` hint. The `chart` spec
is declarative, chart-library-agnostic rendering metadata (type, which fields are the
value / category / error, honesty flags); the `display` hint is the plain-language
instruction to render that spec as an interactive artifact. Both are presentational only -
they change nothing about what the answer means and give the untrusted agent no authority
over any privacy property (the numbers are already noised and already budget-charged when
they reach here). They ride the normal query result rather than the opt-in analyst prompt,
so a chart is drawn without the user having to invoke anything, and the declarative spec
keeps the rendering consistent across takes instead of reinvented each time. Both
deliberately mandate the confidence interval be drawn (error bars / whiskers) and shown
honestly - negatives not clamped, the axis not auto-zoomed away from the noise - because
hiding the noise would misrepresent the system.
"""

from __future__ import annotations

from dataclasses import asdict

from engine.ast import AvgQuery, CountQuery, HistogramQuery, Query, SumQuery
from engine.result import DPResult, HistogramResult, Refusal
from service.analytics import BudgetReportView, SchemaReport

# Declarative, library-agnostic chart specs. Field names point at keys already in the
# payload (no data is duplicated); the flags carry the honesty directives.
_HISTOGRAM_CHART = {
    "type": "bar_horizontal",
    "category_field": "key",
    "value_field": "value",
    "error_field": "margin",
    "error_kind": "symmetric_95ci",
    "bars_from_zero": True,
    "ci_whiskers": True,
    "label_bars": True,
    "zero_reference_line": True,
    "color_by": "single_series",
    "flag_ci_crossing_zero": True,
    "flag_placement": "subtitle_if_uniform_else_per_bin",
    "fade_when_ci_crosses_zero": True,
    "clamp_negatives_to_zero": False,
    "auto_zoom": False,
    "gridlines": "subtle",
    "style": "material",
}

_SCALAR_CHART = {
    "type": "interval",
    "value_field": "value",
    "error_field": "margin",
    "error_kind": "symmetric_95ci",
    "ci_whiskers": True,
    "label_point": True,
    "zero_reference_line": True,
    "clamp_negatives_to_zero": False,
    "gridlines": "subtle",
    "style": "material",
}

# The gauge fills from the LINEAR best-ledger fraction (one query = one tick), not from
# remaining_epsilon / total_epsilon. Under the hybrid rule remaining_epsilon is the concave
# epsilon-at-delta view, which would make the first query look like it consumed a large
# share and later ones almost none — a misread the meter must avoid (DESIGN section 5.4).
# The honest epsilon numbers still ride the payload for the label the display renders.
_BUDGET_CHART = {
    "type": "gauge",
    "value_field": "best_remaining_fraction",
    "max_value": 1.0,
    "unit": "fraction_remaining",
    "style": "material",
}

# The footer translates the honest epsilon numbers into the friendly "answers left" unit.
# epsilon stays the source of truth; "answers" is a view of it (remaining_epsilon divided
# by the per-question cost the agent already knows from get_budget / the guarantee).
_FOOTER = (
    "Place a footer INSIDE the chart card (so the running budget is never scrolled off) "
    "stating both the honest cost and the friendly remaining count: this answer cost epsilon "
    "{epsilon_spent} and leaves epsilon {remaining_epsilon} - roughly floor(remaining_epsilon "
    "/ the per-question cost) more answers at this rate."
)

# Shared look-and-feel. Kept separate so every artifact reads as one designed surface.
_STYLE = (
    "Style the artifact with a Material Design look: a Material colour palette, the chart on "
    "a surface card with subtle elevation and rounded corners, clean sans-serif (Roboto-like) "
    "typography with a clear title/subtitle hierarchy, rounded bar ends, and generous "
    "spacing. Keep vertical gridlines faint and de-emphasized - only the zero reference line "
    "is prominent. Use Material UI (MUI) components if the client supports them; otherwise "
    "match the aesthetic with plain styled elements."
)

_HISTOGRAM_DISPLAY = (
    "Render the `chart` spec in this result as an interactive horizontal BAR chart - the "
    "primary response, never a plain text table (a compact values table may sit beneath the "
    "chart, but must not replace it): bars "
    "grow from a bold zero reference line, length = value, each with an error-bar whisker "
    "for the 95 percent confidence interval (value-margin to value+margin) and labelled "
    "'value plus or minus margin'. Keep it a bar chart - do not collapse it into a "
    "dot-and-whisker interval plot. Use ONE consistent Material colour for every bar - a "
    "single-series count is one measure, so colouring each bin differently encodes nothing "
    "and is just visual noise. Reserve hue for meaning: fade a bar (lower opacity) when its "
    "interval crosses zero to show it is indistinguishable from zero, and never colour "
    "negative bars red. Each bin carries a server-computed `crosses_zero` flag and the "
    "result carries a `distinguishability` summary (total, distinguishable, "
    "indistinguishable); trust these - do not recompute or re-judge which bins are real. "
    "Fade every bin whose `crosses_zero` is true. Build the subtitle from `distinguishability`: "
    "if distinguishable is 0, say 'every interval crosses zero - none are distinguishable'; "
    "if it equals total, say 'all N bins distinguishable from zero'; otherwise 'D of N bins "
    "distinguishable - <indistinguishable keys> cross zero'. Do not clamp negatives to zero "
    "and do not "
    "auto-zoom the axis - the size of the noise relative to the bars is the message. Give "
    "the chart an honest title (what is being counted) and a subtitle stating the 95 percent "
    "CI and the per-query cost (epsilon_spent). If the user is comparing two histograms "
    "(e.g. two cohorts), draw both as grouped bars on one shared axis, using colour only to "
    "tell the series apart, so the overlap of their intervals is visible. " + _FOOTER + " "
    + _STYLE + " Render the chart BEFORE any prose, then explain the intervals in plain "
    "language."
)

_SCALAR_DISPLAY = (
    "This result carries a server-computed `noise_material` flag. If it is FALSE, do NOT "
    "render a chart - the noise is negligible relative to the value, so a one-dot chart adds "
    "nothing; simply STATE the answer inline as 'value plus or minus margin (95 percent CI)' "
    "with the budget line below. If it is TRUE (the estimate is flagged unreliable, or its "
    "margin is a large share of the value up to reaching zero), render the `chart` spec as an "
    "interactive interval artifact: a "
    "horizontal number line with a filled dot at value and an error-bar whisker spanning "
    "value-margin to value+margin (the 95 percent interval), the point labelled 'value plus "
    "or minus margin'. Show a zero reference line and do not clamp a negative lower bound to "
    "zero. Give it an honest title and a subtitle stating the 95 percent CI and the "
    "per-query cost (epsilon_spent). When you are comparing this measure across several "
    "groups (several separate queries), ALWAYS chart it regardless of the per-result flag - a "
    "comparison is a distribution - collecting the results into ONE horizontal BAR chart on a "
    "shared axis - one bar per group, from zero, with an error-bar whisker and a 'value plus "
    "or minus margin' label - not separate charts and NOT a dot plot (dot plots keep losing "
    "their row labels; the bar layout labels reliably). Every bar MUST be labelled with its "
    "group; an unlabelled bar is a bug. For a mean whose zero is not a natural baseline the "
    "from-zero bar understates differences, but the whisker and the value-plus-or-minus-"
    "margin label keep the exact numbers visible. "
    "If a result carries `reliable: false`, the server has judged it distorted (its "
    "`reliability_note` says why): state that and EXCLUDE it from the plot with a visible "
    "note, never plot the distorted value as if it were real. " + _FOOTER + " " + _STYLE
    + " When you do render a chart, put it BEFORE any prose. Whether charted or stated "
    "inline, give the lower and upper bound as concrete numbers and what they mean for the "
    "question asked."
)

_BUDGET_DISPLAY = (
    "Render the `chart` spec in this result as an interactive horizontal gauge artifact "
    "filled to best_remaining_fraction. Lead with the friendly unit - 'Answers left: N of "
    "M', where M = round(total_epsilon / per_query_epsilon) is the whole budget expressed "
    "as questions and N = floor(remaining_epsilon / per_query_epsilon) is what remains. Show "
    "the honest label alongside it: 'privacy budget: epsilon {remaining_epsilon} of "
    "{total_epsilon}'. State the per-question cost as a fraction - 'each question spends 1/M "
    "of the budget (epsilon = {per_query_epsilon})'. Budget is persisted and does not reset "
    "on reconnect. " + _STYLE
)


def crosses_zero(value: float, margin: float) -> bool:
    """A count/estimate is indistinguishable from zero when its 95 percent interval reaches
    zero, i.e. `value - margin <= 0`. Trusted code owns this determination so the client
    agent never has to infer it from the numbers - the one it repeatedly got wrong (a bin
    at 40 with a +/-60 margin is NOT "well above" its margin; it crosses zero)."""
    return value <= margin


def avg_out_of_range(value: float, low: float, high: float) -> bool:
    """A differentially private average outside the column's declared clamp range is
    unreliable: the true mean of a bounded column cannot leave its bounds, so a value beyond
    them is the noisy-sum / noisy-count ratio blowing up on a small group (the ~14,985
    hours/week case). Computed server-side rather than left to the model to notice."""
    return value < low or value > high


def avg_unreliable(value: float, margin: float, low: float, high: float) -> bool:
    """An average is unreliable when its value leaves the clamp range OR its 95 percent
    margin is wider than the whole declared span (`margin > high - low`): the interval then
    spans every possible true value, so the estimate carries no information. Both are the
    small-group ratio blow-up - one shows up in the point, the other in the width (e.g. an
    in-range 69 with a +/-172 margin over a 0-100 range)."""
    return avg_out_of_range(value, low, high) or margin > (high - low)


# A single scalar is worth charting only when its noise is material. Below this relative
# margin, "value +/- margin (95% CI)" as text is complete and a one-dot chart is gratuitous
# (a count of 32,563 +/- 60 or an age of 38.3 +/- 0.4 gains nothing from an interval plot).
# Histograms and multi-group comparisons are always charted - they show a distribution a
# bare number cannot.
_SCALAR_MATERIAL_FRACTION = 0.10


def noise_material(value: float, margin: float, reliable: bool = True) -> bool:
    """Whether a single scalar's interval is material enough to chart: it is flagged
    unreliable, or its 95 percent margin is at least a tenth of the value's magnitude (which
    subsumes the interval reaching zero, where margin >= value). A large count or a tight
    mean is immaterial - state it inline instead of drawing a one-dot chart."""
    if not reliable:
        return True
    return margin >= _SCALAR_MATERIAL_FRACTION * abs(value)


def describe_query(query: Query) -> dict:
    """The validated AST, echoed back so every answer is auditable."""
    filters = [asdict(f) for f in query.filters]
    match query:
        case CountQuery():
            return {"op": "count", "filters": filters}
        case SumQuery(column=col):
            return {"op": "sum", "column": col, "filters": filters}
        case AvgQuery(column=col):
            return {"op": "avg", "column": col, "filters": filters}
        case HistogramQuery(group_by=col):
            return {"op": "histogram", "group_by": col, "filters": filters}


def serialize_result(
    result: DPResult | HistogramResult | Refusal,
    query: Query,
    *,
    value_range: tuple[float, float] | None = None,
) -> dict:
    """Shape a result for the MCP wire. `value_range` is the queried column's declared
    clamp range when known (an average query); it lets the server, not the model, decide an
    average is unreliable. The honesty flags (`crosses_zero`, `reliable`) are computed from
    already-released numbers, so they add no privacy cost and take the judgment off the
    untrusted agent."""
    match result:
        case Refusal():
            # A refusal is a first-class result, not an error: the budget refused the
            # charge and nothing was released. Returning it as a normal payload (rather
            # than a tool error) tells the agent this is a policy outcome to respect,
            # not a transient failure to retry.
            return {
                "kind": "refusal",
                "reason": result.reason,
                "remaining_epsilon": result.remaining_budget,
            }
        case DPResult():
            payload = {
                "kind": "scalar",
                "value": result.value,
                "margin": result.margin,
                "confidence": result.confidence,
                "epsilon_spent": result.epsilon_spent,
                "remaining_epsilon": result.remaining_budget,
                "query": describe_query(query),
                "chart": _SCALAR_CHART,
                "display": _SCALAR_DISPLAY,
            }
            # An average of a bounded column that lands outside the clamp range is the
            # small-group ratio blow-up; flag it here so the agent excludes it, rather than
            # relying on the agent to spot an absurd number.
            if isinstance(query, AvgQuery) and value_range is not None:
                low, high = value_range
                reliable = not avg_unreliable(result.value, result.margin, low, high)
                payload["reliable"] = reliable
                if not reliable:
                    payload["reliability_note"] = (
                        f"average is unreliable on this group: its value or its 95 percent "
                        f"margin (+/-{result.margin:g}) leaves or exceeds the declared range "
                        f"[{low:g}, {high:g}] - differential-privacy noise distorts the mean "
                        "on a small group; exclude it from comparisons"
                    )
            # Whether a single scalar is worth charting at all: only when its noise is
            # material. A big count or a tight mean is stated inline; the chart is reserved
            # for when the interval actually changes how the number should be read.
            payload["noise_material"] = noise_material(
                result.value, result.margin, payload.get("reliable", True)
            )
            return payload
        case HistogramResult():
            bins = [
                {
                    "key": b.key,
                    "value": b.value,
                    "margin": b.margin,
                    "crosses_zero": crosses_zero(b.value, b.margin),
                }
                for b in result.bins
            ]
            indistinguishable = [b["key"] for b in bins if b["crosses_zero"]]
            return {
                "kind": "histogram",
                "bins": bins,
                "confidence": result.confidence,
                "epsilon_spent": result.epsilon_spent,
                "remaining_epsilon": result.remaining_budget,
                # The server's verdict on which bins are real, so the agent renders and
                # narrates it instead of re-deriving (and mis-deriving) it.
                "distinguishability": {
                    "total": len(bins),
                    "distinguishable": len(bins) - len(indistinguishable),
                    "indistinguishable": indistinguishable,
                },
                "query": describe_query(query),
                "chart": _HISTOGRAM_CHART,
                "display": _HISTOGRAM_DISPLAY,
            }


def serialize_schema(report: SchemaReport) -> dict:
    """The published columns, same shape as the FastAPI `GET /schema` handler. This is
    the owner's policy, not derived from data: only these columns are queryable at all."""
    return {
        "columns": [
            {
                "name": col.name,
                "kind": col.kind,
                "value_range": col.value_range,
                "categories": col.categories,
            }
            for col in report.columns
        ]
    }


def serialize_budget(view: BudgetReportView) -> dict:
    """The same dict the FastAPI `/budget` handler returns."""
    report = view.report
    return {
        "identity": view.identity,
        "epoch": view.epoch,
        "total_epsilon": report.total_epsilon,
        "remaining_epsilon": report.remaining_epsilon,
        "per_query_epsilon": view.per_query_epsilon,
        "rule": report.rule,
        "delta": report.delta,
        "guarantee": report.guarantee,
        "ledgers": [
            {
                "name": v.name,
                "spent": v.spent,
                "cap": v.cap,
                "remaining_fraction": v.remaining_fraction,
            }
            for v in report.ledgers
        ],
        "best_remaining_fraction": report.best_remaining_fraction,
        "can_afford": view.can_afford,
        "chart": _BUDGET_CHART,
        "display": _BUDGET_DISPLAY,
    }
