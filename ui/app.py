"""Streamlit front-end: ask in English, see the noisy answer, watch the budget drain.

Pure presentation. Every number shown here came through the API, which came through
the validator and the engine; the UI cannot widen a range, skip noise, or touch the
budget. The budget meter re-reads /budget on every rerun so what is displayed is the
persisted truth, not a client-side counter.
"""

from __future__ import annotations

import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
IDENTITY = os.environ.get("DP_IDENTITY", "demo")

st.set_page_config(page_title="Noisegate", page_icon="🔒")
st.title("🔒 Noisegate")
st.caption(
    "Ask a question about the UCI Adult census dataset. An LLM proposes a query, "
    "a trusted validator checks it, and a differential-privacy engine answers it "
    "with calibrated noise — charged against a persistent privacy budget."
)
st.caption(
    "Local single-tenant demo. Identity comes from a spoofable header here; a real "
    "deployment binds it to a verified credential (see the README)."
)


def _get(path: str) -> dict:
    resp = requests.get(f"{API_URL}{path}", headers={"X-Identity": IDENTITY}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def _budget_meter() -> None:
    try:
        b = _get("/budget")
    except requests.RequestException as exc:
        st.error(f"Cannot reach the API at {API_URL}: {exc}")
        st.stop()
    # The meter is the better ledger's linear fraction — one query is one tick — not the
    # concave epsilon(rho) view, which would misread as a bug. can_afford is the
    # rule-native "does one more query fit" check.
    frac = max(0.0, min(1.0, b["best_remaining_fraction"]))
    st.subheader("Privacy budget")
    st.progress(frac, text=f"budget remaining: {frac:.0%}")
    if not b["can_afford"]:
        st.warning(
            "Budget exhausted for this identity and epoch. Further queries will be "
            "refused — reconnecting or reloading will not reset it."
        )
    delta = b.get("delta")
    guarantee = b.get("guarantee", f"({b['total_epsilon']:g})-DP")
    st.caption(
        f"guarantee: {guarantee} · rule: `{b.get('rule', 'pure-eps')}` · "
        f"identity: `{b['identity']}` · epoch: `{b['epoch']}` · "
        f"each query costs ε = {b['per_query_epsilon']:g}"
    )
    with st.expander("Budget ledgers"):
        for ledger in b.get("ledgers", []):
            st.write(
                f"**{ledger['name']}**: {ledger['spent']:.4g} / {ledger['cap']:.4g} spent "
                f"({ledger['remaining_fraction']:.0%} remaining)"
            )
        st.caption(
            "The budget is admitted while *either* ledger stays within its cap: light "
            "usage keeps the pure-ε capacity, bulk usage gains the tighter zCDP capacity."
            if delta is not None else
            "Pure-ε sequential composition: total spent is the sum of per-query ε."
        )


def _render_answer(payload: dict) -> None:
    kind = payload["kind"]
    if kind == "refusal":
        st.error(f"**Refused.** {payload['reason']}")
        return
    if kind == "scalar":
        v, m = payload["value"], payload["margin"]
        st.metric("Noisy answer", f"{v:,.2f}")
        st.write(
            f"{payload['confidence']:.0%} confidence interval: "
            f"**{v - m:,.2f} — {v + m:,.2f}** (± {m:,.2f})"
        )
    elif kind == "histogram":
        bins = payload["bins"]
        if bins:
            st.bar_chart({b["key"]: b["value"] for b in bins})
            st.caption(
                f"Each bin carries the same ±{bins[0]['margin']:,.1f} margin at "
                f"{payload['confidence']:.0%} confidence."
            )
    st.caption(f"ε spent on this query: {payload['epsilon_spent']:g}")
    with st.expander("Compiled query (the validated AST that actually ran)"):
        st.json(payload["query"])


def _ask(question: str) -> dict | str:
    try:
        resp = requests.post(
            f"{API_URL}/query",
            json={"question": question},
            headers={"X-Identity": IDENTITY},
            timeout=120,
        )
    except requests.RequestException as exc:
        return f"API request failed: {exc}"
    if resp.status_code == 503:
        return str(resp.json().get("detail", "compiler unavailable"))
    if not resp.ok:
        return f"API error {resp.status_code}: {resp.text}"
    return resp.json()


_budget_meter()
st.divider()

question = st.text_input(
    "Your question",
    placeholder="e.g. What is the average age of people who work in tech support?",
)

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Compiling, validating, and answering under DP…"):
        st.session_state["last_answer"] = _ask(question)
    # Rerun so the budget meter above reflects the charge that was just persisted.
    st.rerun()

if "last_answer" in st.session_state:
    answer = st.session_state["last_answer"]
    if isinstance(answer, str):
        st.error(answer)
    else:
        _render_answer(answer)

with st.expander("Published schema (the only columns that exist to the compiler)"):
    try:
        st.json(_get("/schema"))
    except requests.RequestException:
        st.write("schema unavailable")
