# CLAUDE.md — Standing instructions for this repository

This file is the persistent contract for Noisegate (the differential-privacy analytics gateway). Read it at the start of every session. `DESIGN.md` is the detailed specification; this file is the short list of things that must hold no matter what we are working on.

## The one principle everything follows from

**The LLM is untrusted. The differential-privacy guarantee must hold even if the LLM is adversarial, manipulated, or simply wrong.**

The language model is a usability feature that *proposes* a query. It has no authority. It cannot choose readable columns, widen a value range, disable noise, spend more budget than policy allows, or cause a single row to be returned. Every privacy property is enforced by trusted code below the model that would behave identically if the query came from a human, a script, or an attacker who had fully compromised the model. When in doubt, ask: "does this give the LLM authority it shouldn't have?" If yes, it's wrong.

## Two landmines — get these wrong and the project is broken

1. **Clamping is what creates bounded sensitivity.** For `SUM`/`AVG`, every contributing value MUST be clamped to its declared `[min, max]` range *before* aggregation. Without that clamp, one individual's worst-case contribution is unbounded, the noise is miscalibrated, and the privacy guarantee silently fails. A `SUM`/`AVG` query with no declared range must be rejected, never executed. This is not optional and not a performance detail — it is the correctness of the math.

2. **Never seed the RNG in the running path.** The Laplace mechanism's security depends on the noise being unpredictable. A seeded or otherwise deterministic noise draw in production lets an attacker subtract the noise off and voids the entire guarantee. Draw from a cryptographically appropriate source at runtime. A seedable RNG seam may exist *only* for tests; it must be unreachable from the API/execution path, and a test must assert the running path uses an unseeded source.

## Architectural boundaries that must not be violated

- **The validation layer is the trust boundary.** It takes a candidate query AST and accepts it only if it satisfies policy (allowlisted columns, aggregates only, declared ranges for bounded ops, group-cardinality caps, single-person-filter guard). It is deterministic, contains no LLM calls, and is the most security-critical code here. Keep it small and boring.
- **The compiler emits a constrained AST, never raw SQL.** The restricted grammar is what makes query sensitivity statically computable. Do not add a path that lets the LLM emit arbitrary SQL, and do not widen the grammar without a derived, documented sensitivity for the new operation.
- **Composition lives behind the accountant interface.** The budget accountant exposes a small interface (e.g. `charge(cost) -> allowed | denied`, `remaining()`); the composition *rule* sits behind it. v1 is pure-ε sequential composition (sum of ε). Do not leak composition logic into the engine, validation layer, or API — the zCDP/RDP upgrade must be a drop-in replacement of the rule alone.
- **Budget is keyed to identity/epoch and persisted — never to a session or connection.** Reconnecting or reopening the UI must NOT restore budget. The persistence layer is the enforcement point.
- **An exhausted budget produces a refusal, not a noisier answer.** Continuing to answer is what leaks.

## Privacy model (v1, stated honestly)

Pure-ε differential privacy via the Laplace mechanism, sequential composition (total ε = sum of per-query ε). This is correct and conservative, deliberately chosen for v1. zCDP/RDP is documented future work, isolated behind the accountant interface. Do not silently "upgrade" the math; if a change touches the privacy model, flag it explicitly.

## How we work together

- **Design-section-first.** Implement against the relevant `DESIGN.md` section as the contract. I did the architecture; your job is translation, not reinvention. If a section is ambiguous, ask before improvising.
- **Explain before writing load-bearing code.** Before implementing the engine, the accountant, the validation layer, or the attacks, state your approach and what you're choosing against. I am reviewing every diff to understand it, not just to merge it.
- **Tests for the guarantee come red-first.** For the sensitivity/clamping test and the anti-reset test, write the test, show it failing, then implement to green — so I can see the test actually catches the bug it claims to. A passing test I don't understand is worse than no test.
- **Fast on boring, slow on load-bearing.** Move quickly on FastAPI wiring, Streamlit, Docker, glue. Slow down and explain on anything touching sensitivity, noise, the budget, or the trust boundary.
- **Small, logical commits.** Propose commits at logical boundaries with clear messages. Each commit is a checkpoint I can roll back to.

## Stack

Python. DuckDB for the data/engine. FastAPI for the service. Streamlit for the UI with a live budget meter. Dataset is the public UCI Adult / Census Income set (fetched via script, never committed). Hand-rolled Laplace mechanism and budget accountant; optional cross-check against OpenDP/SmartNoise for validation, not as the primary implementation.
