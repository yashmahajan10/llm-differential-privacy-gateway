# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
aims to adhere to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-07-23

First public release: a differential-privacy gateway that lets an untrusted LLM
agent query sensitive data under a formal, budgeted limit on what any one
individual's record can reveal, even if the agent is adversarial. Enforcement
lives in trusted code below the model.

### Privacy engine
- Hand-rolled Laplace mechanism with a cryptographically sourced (unseeded)
  production RNG and a test-only seeded seam that the running path never reaches.
- Statically computable global sensitivity over a constrained query grammar
  (COUNT, SUM, AVG, histogram), with SUM/AVG values clamped to their declared
  `[min, max]` range before aggregation, the step that bounds sensitivity.
- Entity privacy unit: sensitivity scales by a per-entity contribution bound `k`,
  with rows capped to `k` at ingestion (`k = 1` recovers the row unit).
- Calibrated 95% confidence intervals returned with every answer.

### Budget accountant
- Hybrid composition maintaining two simultaneously valid bounds per
  `(identity, epoch, dataset)` (the pure sum of ε and a zCDP total), refusing only
  when both would exceed budget; pure-ε sequential composition also selectable.
- `δ` derived from dataset size (`min(1e-6, 1/(30n))`), not hard-coded.
- Persisted, atomic (`BEGIN IMMEDIATE`) check-and-deduct that does not reset on
  reconnect; an exhausted budget produces a first-class refusal, never a noisier
  answer. Legacy single-ledger stores migrate in place, conservatively.

### Trust boundary
- Deterministic, data-free validation layer: column allowlist, per-column
  operation allowlist, aggregates-only, declared-range requirement, group-cardinality
  cap, and a structural filter-narrowing guard. Parameterized SQL with quoted
  identifiers throughout.
- Bounded repair loop that re-prompts the untrusted compiler with structured
  rejection feedback and never relaxes a rule to succeed.

### Attack gallery (validated in CI)
- Differencing, optimal (Neyman–Pearson) membership inference swept over ε, and
  singling-out by re-identification, each shown succeeding with privacy off and
  defeated with privacy on, and regression-tested.
- Independent cross-check of the mechanism against OpenDP (scale + distribution),
  with a positive control that an intentionally mis-scaled sampler is rejected.

### Surfaces
- MCP stdio server (`noisegate`) exposing `count`, `sum`, `average`, `histogram`,
  and `get_budget` tools generated from the dataset policy, for Claude Desktop and
  any MCP-capable agent.
- FastAPI service and Streamlit UI with a live budget meter (local single-tenant
  demo; identity is a documented placeholder).
- Append-only audit log of answered releases.

### Docs & tooling
- `DESIGN.md` (architecture, threat model, sensitivity/noise math, budget design),
  `SETUP.md`, `SECURITY.md`, `CITATION.cff`, benchmarks, and a 250+-test suite run
  in GitHub Actions with the privacy-guarantee tests gated so they can never
  silently skip.

[1.0.0]: https://github.com/yashmahajan10/llm-differential-privacy-gateway/releases/tag/v1.0.0
