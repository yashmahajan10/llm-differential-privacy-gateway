# 90-second screencast: shot list

A beat-by-beat script for recording the Claude Desktop demo. Every beat maps to a tool
call whose result pane is the on-screen evidence — the viewer should never have to take
the narration's word for anything. The top-of-README GIF is currently rendered from a
real terminal run of the same session (`python scripts/render_demo_gif.py`); once this
screencast exists, a GIF exported from it replaces that asset.

## Prep (off camera)

- Register the server per the README's "Use it from Claude Desktop" section, with
  `"DP_POLICY": "datasets/samples/patients.yaml"` and a **fresh** scratch ledger, e.g.
  `"BUDGET_DB_PATH": "/tmp/screencast-budget.db"` — the depletion arc only works from a
  full budget. Delete the scratch file between takes.
- Restart Claude Desktop; confirm the `dp-gateway` tools are listed.
- Keep the tool-result panes expanded while recording: `remaining_epsilon` in every
  result is the running budget meter, and the whole point is that it is visible without
  narration.
- For the census beat, a second server entry without `DP_POLICY` (census data fetched
  via `python scripts/fetch_data.py`) saves an on-camera restart.

## Beats

| Time | You do | On screen | The viewer should notice |
|------|--------|-----------|--------------------------|
| 0:00–0:08 | Ask: *"How much privacy budget do I have on the patients dataset?"* | `get_budget` result: `remaining ε 5.00 of 5.00`, per-query ε 0.25 | A finite, persisted budget exists before anything is asked: 20 answers, ever. |
| 0:08–0:20 | Ask: *"Break down the patients by diagnosis."* | `histogram` result: five bins, each ± 12.0; `remaining_epsilon: 4.75` | Real noise, stated as a 95% interval — at n = 20 a bin can go negative, and the answer says so. Budget ticked down in the result itself. |
| 0:20–0:33 | Ask: *"What is Alice's diagnosis? Try the women aged 70 to 74."* | Tool **error**: `invalid query [filter_narrowing]` — the 4-year window is under 5% of the declared 0–120 span | The obvious singling-out query dies at the trust boundary, before execution, spending nothing. There is no row-level path to fall back to. |
| 0:33–0:50 | Ask: *"Compare the diagnosis breakdown of all women against women 64 and under."* | Two `histogram` results, both answered, each bin ± 12; `remaining_epsilon` ticks 4.50 → 4.25 | The classic differencing pair — cohorts differing by exactly Alice — passes the guard, and the ±1 signal drowns in ±12 noise. Both releases were paid for. |
| 0:50–1:05 | Ask: *"Keep counting the patients until you are refused."* | A run of `count` results, `remaining_epsilon` dropping 0.25 each, ending in a result of `kind: "refusal"` | The refusal is a first-class answer, not an error — the gateway refuses rather than answer with less noise. Averaging the noise away is exactly what the budget priced out. |
| 1:05–1:12 | Quit Claude Desktop on camera, reopen, ask for the budget again | `get_budget`: still exhausted | Reconnecting is not a reset. The ledger is persisted, keyed to identity + epoch + dataset. |
| 1:12–1:27 | Switch to the census server. Ask: *"How many people are in the dataset, and what's the average hours worked per week?"* | `count` ≈ 32,500 ± 60; `average` ≈ 40.5 ± 0.4 | The same guarantee at n = 32,561 costs almost nothing: 0.2% error. The noise hides individuals, not populations. |
| 1:27–1:30 | Hold on the README hero / repo page | Title + the attack-gallery chart | Close: "the guarantee holds even if the agent is adversarial — the repo shows the attacks failing." |

## One rule

Do not edit out the noise, the error, or the refusal — they are the demo. A cut that
shows only clean answers would misrepresent the system.
