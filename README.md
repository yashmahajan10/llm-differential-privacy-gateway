# DP Analytics Gateway

[![CI](https://github.com/yashmahajan10/privql/actions/workflows/ci.yml/badge.svg)](https://github.com/yashmahajan10/privql/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Ask questions about a sensitive dataset in plain English. Get answers that are mathematically guaranteed not to leak any individual's data — even if the language model is wrong, manipulated, or adversarial.**

A natural-language query interface over a sensitive tabular dataset, where a differential privacy engine sits between every query and its answer. You ask a question in English; an LLM compiles it into a constrained, auditable query; a privacy engine executes it under a tracked privacy budget and returns a *noisy* answer with a stated confidence interval. No individual record can be reconstructed from the answers, regardless of what questions are asked or how cleverly they're phrased.

The interesting part of this project is not that an LLM can write queries. It's that **the privacy guarantee does not depend on the LLM being trustworthy.** The model is a convenience that proposes a query. It enforces nothing. Every privacy property is enforced downstream by components that would behave identically if a human typed the query by hand. This is the same trust-boundary discipline you'd apply to any untrusted input in a production system — applied here to an LLM.

---

## The headline: an attack gallery

The fastest way to understand what this project guarantees is to watch it defeat two classic attacks that break naive "query a database" systems.

### Attack 1 — The differencing attack

A differencing attack isolates one person by asking two aggregate questions that differ by exactly that person.

```
Query A: "Total income of all 100 people in department X."        → $7,240,000
Query B: "Total income of all people in department X except Alice." → $7,135,000
Attacker computes: A − B = $105,000  ← Alice's exact salary, leaked.
```

Both queries are "just aggregates." Neither names a single row. Yet together they expose an individual. The gallery shows this attack **succeeding with privacy disabled** — Alice's salary recovered exactly — and then shows the same attack **defeated once DP is on**: the calibrated noise on each answer makes the subtraction useless, and the budget accountant accounts for the information released across *both* queries rather than treating them as independent.

### Attack 2 — Membership inference

A membership-inference attack determines whether a *specific individual* is in the dataset at all — which, for many datasets (a medical study, a list of defaulters), is itself the sensitive fact. An attacker with only query access tries to decide "is this exact person in the data?"

The gallery runs this attack across a sweep of privacy budgets and plots the result:

```
attack success rate
  1.0 |●                                  ← ε → ∞ (no privacy): attacker wins
      |  ●
      |     ●
  0.5 |········●·······●·······●·······●  ← chance: attacker learns nothing
      |
  0.0 +----------------------------------
      ∞    8    4    2    1   0.5    ε
```

As ε shrinks (stronger privacy), the attacker's success collapses toward a coin flip. Paired with it is a **utility curve** — query accuracy degrading as ε shrinks — so the honest story is told in full: privacy is not free, and the gateway lets you see exactly what you trade for it.

These two experiments, run against the system's own engine, are the core evidence that the guarantee is real and understood — not imported from a library and hoped over.

---

## How it works

```
  Natural language question
            │
            ▼
  ┌───────────────────┐
  │   LLM compiler    │   Emits a CONSTRAINED QUERY AST (not free SQL),
  │   (UNTRUSTED)     │   via structured/schema-forced output.
  └───────────────────┘
            │  query AST
            ▼
  ┌───────────────────┐
  │  Validation /     │   Policy check: allowed columns only, aggregates
  │  guardrail layer  │   only, declared value ranges, group-cardinality
  │   (TRUSTED)       │   caps. Invalid → repair loop or refusal.
  └───────────────────┘
            │  validated AST
            ▼
  ┌───────────────────┐
  │  Privacy engine   │   Clamp to declared range (bounds sensitivity),
  │   (TRUSTED)       │   add calibrated Laplace noise, decrement budget.
  └───────────────────┘
            │
            ▼
  Noisy answer + confidence interval + remaining budget
```

The single most important design choice is the box labeled **UNTRUSTED**. Everything above the validation layer is treated as hostile. Everything below it is the trusted computing base that enforces the guarantee. The reason the LLM compiles to a *constrained AST* rather than to arbitrary SQL is that the constraint is what bounds query sensitivity — and bounded sensitivity is what makes the noise calibration sound. Free-form SQL would reopen exactly the attack surface this project closes.

See [`DESIGN.md`](./DESIGN.md) for the full architecture, the threat model, the sensitivity and noise math, and the budget-accounting design.

---

## The privacy model, stated honestly

This is **v1: pure-ε differential privacy via the Laplace mechanism, with sequential composition.** That means the privacy budget across multiple queries is accounted for by simple addition of ε — the most conservative, easiest-to-verify form of composition. It is correct. It is also not the tightest possible accounting.

A documented upgrade path to **zero-concentrated DP (zCDP) / Rényi DP accounting** is described in `DESIGN.md` under future work. That path gives meaningfully tighter budget consumption for the same privacy level and is the natural v2. It is called out rather than implemented because shipping a correct, legible v1 and being explicit about the ceiling is more honest than shipping a half-correct advanced accountant. The composition logic is deliberately isolated behind an interface so the accountant can be swapped without touching the rest of the engine.

---

## Quickstart

```bash
export ANTHROPIC_API_KEY=...   # used only by the untrusted NL→query compiler
docker compose up              # brings up the engine, API, and UI
# open http://localhost:8501
```

For a local (non-Docker) setup, running the tests, and configuration knobs
(budget size, epoch, identities), see [`SETUP.md`](./SETUP.md).

The dataset is the public **UCI Adult / Census Income** dataset — the standard benchmark in the differential privacy literature, which means the attack-vs-ε results here are directly comparable to published work. It contains no private data to begin with, so the repository is safe to publish; the privacy machinery is demonstrated *as if* the records were sensitive.

---

## What this project is, and is not

It **is** a demonstration that an untrusted natural-language layer can sit in front of sensitive data without compromising a formal privacy guarantee, with the guarantee backed by working attacks rather than assertions.

It **is not** a production privacy product, a substitute for a vetted DP library in a real deployment, or a claim that LLM-generated queries are safe to run unguarded. The whole point is that they are not — which is why the trusted layer exists.

---

## Repository layout

```
.
├── README.md            ← you are here
├── DESIGN.md            ← architecture, threat model, the math, the budget design
├── engine/              ← DP engine: mechanism, sensitivity bounding, budget accountant
├── compiler/            ← LLM NL→AST compiler + validation/repair loop
├── attacks/             ← the two-part attack gallery + the ε-sweep experiment
├── api/                 ← FastAPI service
├── ui/                  ← Streamlit front-end with the live budget meter
└── tests/               ← including the privacy-guarantee tests (see DESIGN.md §Testing)
```

## Author's note

I've worked on privacy-preserving data systems and least-privilege data access in production. This project is where I make that reasoning legible in public: the trust boundary, the budget accounting, and the attack demos are the parts I'd defend in a design review.
