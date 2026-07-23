"""Offline preview and reference renderer for the MCP chart payloads.

Drives the real `AnalyticsService` (a fresh scratch budget) over a scripted set of demo
queries against the patients and census datasets, dumps each MCP payload, and renders each
chart to a PNG via matplotlib, applying the chart spec's honesty rules: bars from a zero
line, error-bar whiskers, a bar faded when its interval crosses zero (`value <= margin`),
descending sort, subtle gridlines, a title plus a subtitle carrying the distinguishability
summary, and the budget footer.

This is a REFERENCE renderer. It proves two things without Claude Desktop: that the
payload's numbers are right, and that the spec is renderable into an honest chart. It is
deliberately NOT the client's renderer - the real querying agent is independent and
untrusted (the project's whole thesis), so this complements the manual acceptance pass, it
does not replace it. The honesty determinations here (crosses-zero, average reliability)
are the ones that belong in trusted code rather than in the model's prose; this module is
where that computation is prototyped before it moves into `serialize_result`.

Nothing here changes the server or touches the running noise path beyond drawing one
unseeded release per query, exactly as a real client would.

Run: python -m scripts.preview_charts [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write PNGs, never open a window
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

from api.data import build_adult_policy  # noqa: E402
from datasets.ingest import load_dataset  # noqa: E402
from datasets.loader import load_policy  # noqa: E402
from engine.ast import (  # noqa: E402
    AvgQuery,
    CountQuery,
    Filter,
    HistogramQuery,
    SumQuery,
)
# The honesty determinations live in trusted production code; the renderer and the
# correctness test consume that one source rather than re-implementing it.
from mcp_server.serialize import (  # noqa: E402
    avg_unreliable,
    crosses_zero,
    serialize_result,
)
from service.analytics import AnalyticsService  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
PATIENTS_POLICY = REPO_ROOT / "datasets" / "samples" / "patients.yaml"

_MATERIAL_BLUE = "#1565C0"
_AMBER = "#B45309"


# --- service wiring -------------------------------------------------------------------


def _service(policy, store_dir: Path) -> tuple[AnalyticsService, object]:
    store_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_dataset(policy)
    service = AnalyticsService(
        loaded.conn,
        policy.to_schema(),
        store_dir / "budget.db",
        total_epsilon=policy.budget.total_epsilon,
        per_query_epsilon=policy.budget.per_query_epsilon,
        epoch=policy.budget.epoch,
        composition=policy.budget.composition,
        dataset_id=policy.dataset_id,
        delta=loaded.delta,
        validation_config=policy.limits,
        contribution_bound=policy.privacy_unit.contribution_bound(),
    )
    return service, loaded


def _categories(policy, name: str) -> tuple[str, ...]:
    for col in policy.columns:
        if col.name == name:
            return col.categories or ()
    return ()


def _footer(payload: dict) -> str:
    return (
        f"cost ε {payload['epsilon_spent']:.2f}  ·  "
        f"remaining ε {payload['remaining_epsilon']:.2f}"
    )


# --- renderers (each faithful to the chart spec's honesty rules) ----------------------


def render_histogram(payload: dict, title: str, path: Path) -> dict:
    """Bar-from-zero chart: single hue, a bar faded when it crosses zero, whiskers, a bold
    zero line over subtle gridlines, and a subtitle stating how many bins are
    distinguishable (computed here, not asserted by the model)."""
    bins = sorted(payload["bins"], key=lambda b: b["value"], reverse=True)
    keys = [b["key"] for b in bins]
    vals = [b["value"] for b in bins]
    margins = [b["margin"] for b in bins]
    # Prefer the server-computed flag on the payload (falling back to the helper), so this
    # render verifies the payload actually carries `crosses_zero`.
    crossing = [b.get("crosses_zero", crosses_zero(b["value"], b["margin"])) for b in bins]
    n_ok = sum(not c for c in crossing)

    colors = [to_rgba(_MATERIAL_BLUE, 0.30 if c else 1.0) for c in crossing]
    y = list(range(len(bins)))

    fig, ax = plt.subplots(figsize=(8, 0.5 * len(bins) + 1.6))
    ax.barh(y, vals, color=colors, height=0.62, zorder=3)
    ax.errorbar(vals, y, xerr=margins, fmt="none", ecolor="#607D8B", elinewidth=1,
                capsize=3, zorder=4)
    ax.set_yticks(y, keys, fontsize=9)
    ax.invert_yaxis()
    ax.grid(axis="x", color="#E0E0E0", linewidth=0.6, alpha=0.6, zorder=0)
    ax.axvline(0, color="#212121", linewidth=1.6, zorder=5)  # zero line dominates gridlines
    for yi, v, m in zip(y, vals, margins):
        ax.annotate(f"{v:.0f} ± {m:.0f}", (max(v, 0.0), yi), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color="#444")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    if n_ok == 0:
        sub = f"95% CI ±{margins[0]:.0f} · every bin crosses zero — none distinguishable"
    elif n_ok == len(bins):
        sub = f"95% CI ±{margins[0]:.0f} · all {len(bins)} bins distinguishable from zero"
    else:
        faded = [k for k, c in zip(keys, crossing) if c]
        verb = "crosses" if len(faded) == 1 else "cross"
        sub = (f"95% CI ±{margins[0]:.0f} · {n_ok} of {len(bins)} bins "
               f"distinguishable — {', '.join(faded)} {verb} zero")
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold")
    ax.set_title(sub, loc="left", fontsize=9, color="#666", pad=8)
    fig.text(0.02, 0.01, _footer(payload), fontsize=8, color="#888")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return {"distinguishable": n_ok, "total": len(bins),
            "faded": [k for k, c in zip(keys, crossing) if c]}


def render_scalar(payload: dict, title: str, unit: str, path: Path) -> dict:
    """A single scalar (count / sum / average) as a number line: a dot at the value with a
    whisker for the 95 percent CI, a zero reference line, and the value +/- margin labelled.
    A payload flagged `reliable: false` is marked in the subtitle."""
    value, margin = payload["value"], payload["margin"]
    reliable = payload.get("reliable", True)

    fig, ax = plt.subplots(figsize=(8, 2.0))
    ax.errorbar([value], [0], xerr=[margin], fmt="o", color=_MATERIAL_BLUE, ecolor="#607D8B",
                elinewidth=1.4, capsize=5, markersize=9, zorder=3)
    ax.axvline(0, color="#212121", linewidth=1.4, zorder=2)  # zero reference
    ax.set_yticks([])
    ax.grid(axis="x", color="#E0E0E0", linewidth=0.6, alpha=0.6, zorder=0)
    ax.annotate(f"{value:,.1f} ± {margin:,.1f} {unit}".strip(), (value, 0), xytext=(0, 14),
                textcoords="offset points", ha="center", fontsize=9, color="#333")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    sub = (f"differentially private estimate · 95% CI ±{margin:,.1f} · "
           f"cost ε {payload['epsilon_spent']:.2f}")
    if not reliable:
        sub += " · FLAGGED UNRELIABLE"
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold")
    ax.set_title(sub, loc="left", fontsize=9, color="#666", pad=8)
    fig.text(0.02, 0.02, _footer(payload), fontsize=8, color="#888")
    fig.tight_layout(rect=(0, 0.08, 1, 0.9))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return {"value": round(value, 1), "margin": round(margin, 1), "reliable": reliable,
            "noise_material": payload.get("noise_material")}


def render_comparison(rows: list[dict], title: str, low: float, high: float,
                      subtitle_cost: str, path: Path) -> dict:
    """Labelled horizontal BAR chart across groups - one bar per group, from zero, with a
    whisker for the CI. "One value per category" is the same shape as a histogram, and the
    bar layout labels its rows reliably (the dot plot kept dropping labels). Rows whose
    average falls outside the clamp range are excluded, not silently mixed with the rest."""
    # Prefer the payload's server-computed `reliable` flag (fallback to the helper), so the
    # render verifies the payload carries it.
    def _reliable(r):
        return r.get("reliable", not avg_unreliable(r["value"], r["margin"], low, high))

    reliable = [r for r in rows if _reliable(r)]
    excluded = [r for r in rows if not _reliable(r)]
    reliable.sort(key=lambda r: r["value"], reverse=True)
    labels = [r["label"] for r in reliable]
    vals = [r["value"] for r in reliable]
    margins = [r["margin"] for r in reliable]
    y = list(range(len(reliable)))

    fig, ax = plt.subplots(figsize=(8, 0.5 * max(len(reliable), 1) + 1.8))
    ax.barh(y, vals, color=_MATERIAL_BLUE, height=0.6, zorder=3)
    ax.errorbar(vals, y, xerr=margins, fmt="none", ecolor="#607D8B", elinewidth=1.2,
                capsize=4, zorder=4)
    ax.set_yticks(y, labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(low, high)
    ax.grid(axis="x", color="#E0E0E0", linewidth=0.6, alpha=0.6, zorder=0)
    for yi, v, m in zip(y, vals, margins):
        ax.annotate(f"{v:.1f} ± {m:.1f}", (v, yi), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color="#444")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    sub = f"differentially private means · bars with 95% CI whiskers · {subtitle_cost}"
    if excluded:
        sub += f" · {len(excluded)} tiny group(s) excluded as unreliable"
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold")
    ax.set_title(sub, loc="left", fontsize=9, color="#666", pad=8)
    if excluded:
        note = "Excluded (outside 0–{:.0f}h, DP-distorted on a tiny group): ".format(high)
        note += "; ".join(f"{r['label']} ≈ {r['value']:.0f}" for r in excluded)
        fig.text(0.02, 0.01, note, fontsize=7.5, color=_AMBER, wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return {"reliable": labels, "excluded": [r["label"] for r in excluded]}


# --- scenarios ------------------------------------------------------------------------


def run(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"writing payloads + reference PNGs to {out_dir}\n")

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        # 1. patients: the all-noise histogram (every bin crosses zero)
        svc, _ = _service(load_policy(str(PATIENTS_POLICY)), tmp_path / "patients")
        q = HistogramQuery(group_by="diagnosis")
        payload = serialize_result(svc.execute(q, "demo"), q)
        (out_dir / "patients_diagnosis.json").write_text(json.dumps(payload, indent=2))
        facts = render_histogram(payload, "Patients by diagnosis",
                                 out_dir / "patients_diagnosis.png")
        print(f"patients/diagnosis: {facts['distinguishable']}/{facts['total']} "
              f"distinguishable, faded={facts['faded']}")

        # a MATERIAL scalar: the patients total (~20 +/- 12) - noise is a large share of the
        # value, so noise_material is true and it IS worth charting.
        cq = CountQuery()
        payload = serialize_result(svc.execute(cq, "demo"), cq)
        facts = render_scalar(payload, "Patient count (total)", "patients",
                              out_dir / "patients_count.png")
        print(f"patients/count: value={facts['value']} ± {facts['margin']} "
              f"noise_material={facts['noise_material']} (material -> chart)")

        # 2. census: the mixed histogram (head bins clear, tail bins fade)
        census = build_adult_policy()
        svc, loaded = _service(census, tmp_path / "census")
        q = HistogramQuery(group_by="education")
        payload = serialize_result(svc.execute(q, "demo"), q)
        (out_dir / "census_education.json").write_text(json.dumps(payload, indent=2))
        facts = render_histogram(payload, "Census respondents by education level",
                                 out_dir / "census_education.png")
        print(f"census/education: {facts['distinguishable']}/{facts['total']} "
              f"distinguishable, faded={facts['faded']}")

        # 3. census: the scalar tools (count, sum, average) each render as an interval
        for name, q, unit in (
            ("census_count", CountQuery(), "people"),
            ("census_sum_hours", SumQuery(column="hours_per_week"), "hours"),
            ("census_avg_age", AvgQuery(column="age"), "years"),
        ):
            vr = {"age": (0.0, 100.0), "hours_per_week": (0.0, 100.0)}.get(
                getattr(q, "column", None))
            payload = serialize_result(svc.execute(q, "demo"), q, value_range=vr)
            (out_dir / f"{name}.json").write_text(json.dumps(payload, indent=2))
            title = {"census_count": "Census respondents (count)",
                     "census_sum_hours": "Total weekly hours worked (sum)",
                     "census_avg_age": "Average age (mean)"}[name]
            facts = render_scalar(payload, title, unit, out_dir / f"{name}.png")
            print(f"{name}: value={facts['value']} ± {facts['margin']} "
                  f"noise_material={facts['noise_material']} (immaterial -> state inline)")

        # 4. census: average hours by marital status (tiny groups blow up -> excluded)
        cats = _categories(census, "marital_status")
        rows = []
        for cat in cats:
            aq = AvgQuery(column="hours_per_week",
                          filters=(Filter(column="marital_status", op="==", value=cat),))
            res = svc.execute(aq, "demo")
            if not hasattr(res, "value"):
                continue
            # serialize with the declared range so the payload carries the `reliable` flag
            payload = serialize_result(res, aq, value_range=(0.0, 100.0))
            rows.append({"label": cat, "value": payload["value"],
                         "margin": payload["margin"],
                         "reliable": payload.get("reliable", True)})
        facts = render_comparison(rows, "Average weekly hours by marital status",
                                  0.0, 100.0, f"{len(rows)} queries",
                                  out_dir / "census_hours_by_marital.png")
        print(f"census/hours-by-marital: reliable={facts['reliable']}, "
              f"excluded={facts['excluded']}")

    print(f"\ndone. open the PNGs in {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO_ROOT / "preview_out"),
                    help="directory for the payload JSON and reference PNGs")
    run(Path(ap.parse_args().out))


if __name__ == "__main__":
    main()
