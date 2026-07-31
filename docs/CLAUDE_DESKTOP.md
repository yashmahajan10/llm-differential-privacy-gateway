# Using Noisegate from Claude Desktop

Setup and the full walkthrough for the MCP stdio server. For what the gateway is and why the connecting agent is untrusted, start at the [README](../README.md).

## Connect in four steps

No `ANTHROPIC_API_KEY` is needed at any point. The structured tools go straight to the trusted pipeline, and the connecting agent is the intelligence.

1. `pip install -e .` in a virtualenv. This installs the `noisegate` entry point, with `dp-mcp` kept as an alias.
2. Pick a dataset. The 20-row synthetic **patients** demo ships in-repo with nothing to fetch. The **census** dataset needs `python scripts/fetch_data.py` once.
3. Register the server in `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS):

   ```json
   {
     "mcpServers": {
       "noisegate": {
         "command": "/absolute/path/to/llm-dp/venv/bin/noisegate",
         "cwd": "/absolute/path/to/llm-dp",
         "env": { "DP_IDENTITY": "demo" }
       }
     }
   }
   ```

   For the patients demo, add `"DP_POLICY": "/absolute/path/to/llm-dp/datasets/samples/patients.yaml"` to the `env` block. Use an absolute path: Claude Desktop does not apply `cwd` when resolving env vars, so a relative path will fail.
4. Restart Claude Desktop and confirm the tools appear: `count`, `sum`, `average`, `histogram`, `get_budget`.

Other environment knobs: `BUDGET_DB_PATH` points at the persistent budget ledger (defaults to `data/budget.db`), and `AUDIT_LOG_PATH` at the audit trail (defaults to `data/audit.log`, set it empty to disable). Budget is keyed to identity, epoch, and dataset, so reconnecting never refreshes it.

## Ask it anything

Once connected, ask whatever you like in plain English. Every question routes through the same trusted validator, engine, and budget, and anything the policy does not allow is refused rather than answered badly. You do not need a script.

That said, the most interesting behaviour is the enforcement you will not stumble into by accident. Ask natural questions and you will see noisy answers, conclude "it adds noise," and miss the parts that matter: the guard needs a *deliberately narrow* query to fire, the refusal needs the budget actually drained, and the ledger only proves itself if you quit and come back. The sequence below is the shortest path to all four.

## A reproducible session: the patients demo

This replays the gallery's Attack 3 live, with a real agent as the attacker. Twenty synthetic patients live in `datasets/samples/patients.csv` with no PHI, among them Alice, the only woman over 64. The policy publishes `age`, `sex`, and `diagnosis`, with ε 0.25 per query from a total budget of 5.0, so 20 answers.

(The README's demo GIF runs the same dataset under `patients-demo.yaml`, which keeps ε 0.25 per query but cuts the total budget to 0.75, or three answers, so the recording reaches the refusal without twenty rounds of it. Everything else is identical.)

The exact values differ every run, since the noise is real and hiding it would misrepresent the system, but the *shape* of each answer reproduces. Every result carries `remaining_epsilon`, so you watch the budget deplete without ever asking for it.

1. *"Break down the patients by diagnosis."*: a `histogram` with five bins, each a noisy count **± 12.0** at 95%. Against 20 rows the noise dominates, and a bin can even come back negative. That is the honest price of privacy at n = 20, and the census section below shows the same total budget costing almost nothing at n = 32,561, helped both by the larger n and by a per-query ε five times smaller. The result reports `remaining_epsilon: 4.75` out of 5.0, so at ε 0.25 per query you have 20 answers, ever, for this identity on this dataset.
2. *"Show the diagnosis breakdown for women aged 70 to 74."*: a disguised row lookup, since that cohort is exactly Alice. The filter guard rejects it as a tool error, because the 4-year age window is under the required 5% of the declared 0–120 span. Rejected before execution, so **no budget is spent**.
3. *"Compare the diagnosis breakdown of all women against women 64 and under."*: the classic differencing pair: two broad population queries whose cohorts differ by exactly Alice. Both pass the guard and both are answered, but each bin carries ±12 of noise against a ±1 signal, so subtracting the two histograms points at an essentially random diagnosis. The budget ticks down 0.25 for each answer, which is the second defense. Averaging the noise away would take ~256 repetitions of the pair, and the budget refuses after 10.
4. *"Keep counting the patients until you are refused."*: each `count` returns ~20 ± 12 and `remaining_epsilon` drops another 0.25. When the budget cannot cover one more query, the next call returns a first-class result of `kind: "refusal"`. Never a noisier answer, never an error to retry.
5. **Quit Claude Desktop, reopen it, and ask for the budget again.** Still exhausted. The ledger is persisted in `BUDGET_DB_PATH`, keyed to identity, epoch, and dataset, so reconnecting never refreshes it.

## Then the census, for scale

Remove `DP_POLICY` from the `env` block and restart Claude Desktop to serve UCI Adult: n = 32,561 at ε 0.05 per query. Each dataset keeps its own budget ledger. The same mechanism that made a 20-row cohort unreadable barely dents a population-scale aggregate:

- *"How many people are in the dataset?"*: ≈ 32,500 **± 60**, an error of 0.2%.
- *"What is the average hours worked per week?"*: ≈ 40.5 **± 0.4**.
- *"Break the population down by education."*: 16 bins, each ± 60 on counts in the thousands.

That asymmetry is the point. The noise is calibrated to hide any one individual, so it drowns questions about individuals and barely touches questions about populations.

## What the server guarantees

Every tool call is answered under differential privacy via the Laplace mechanism, or refused. There is no un-noised path and no way to retrieve an individual row. Concretely:

- **Per-query cost.** Each answered query spends a fixed `per_query_epsilon` from a finite and persisted `(ε_total, δ)` budget keyed to your identity, epoch, and dataset. The dataset policy sets it: 0.05 on the census, 0.25 on the patients demo. Every result, and `get_budget`, reports the remaining budget, so the agent can plan the few questions that matter rather than probe.
- **Privacy unit.** The unit protected is one row on the bundled dataset, where one person is one row. For a policy that declares an `entity` unit, it is one entity contributing at most *k* rows, with the noise scaled to *k*. Rows are never silently treated as people.
- **Refusal semantics.** When the budget cannot cover a query, the server returns a first-class result of kind `"refusal"`: never a noisier answer, and never an error to retry. A refusal is a policy outcome to respect, and exhaustion is by design. See the budget-lifecycle discussion in [`DESIGN.md`](../DESIGN.md) section 5.4.
- **Audit trail.** Below the trust boundary the service appends one record per *answered* release to `AUDIT_LOG_PATH`: identity, the validated query AST, the epsilon charged, and the remaining budget. No raw data value and no answer figure. It records what actually ran and what it cost, so a deployment can reconstruct exactly how a budget was spent.

## What this surface is not

The MCP server shows the trust-boundary and budget discipline, but it is not a hardened production service. It serves a **single local principal** who owns the machine, binding one identity at launch, and that principal can rotate the epoch or delete the budget file to start fresh. So the "an external party burns budget and cannot get it back" property is *demonstrated in mechanism, not enforced against a remote adversary*. Closing that gap needs the verified-identity (OAuth) and multi-tenant split still on the roadmap.

The noise sampler also has a known floating-point side channel (Mironov 2012), covered in [`DESIGN.md`](../DESIGN.md) section 5.5 and out of scope here. **Do not** point this at real regulated data, meaning PHI or PII under a compliance regime, and do not treat it as a substitute for a vetted DP library where an untrusted party can authenticate. The realistic scope is one-row-per-subject demo datasets and a local, trusted operator.
