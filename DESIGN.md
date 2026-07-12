# DESIGN.md

This document is the engineering rationale for the DP Analytics Gateway. It covers the architecture, the threat model, the differential-privacy math the engine relies on, the budget-accounting design, and the testing strategy that backs the privacy claims. It is written to be read in a design review.

---

## 1. The central design principle

**The LLM is untrusted. The privacy guarantee holds even if the LLM is adversarial, manipulated, or simply wrong.**

Every other decision in this document follows from that sentence. The language model is a usability feature: it turns an English question into a candidate query. It is given no authority. It cannot choose what columns are readable, cannot widen a value range, cannot disable noise, cannot spend more budget than policy allows, and cannot cause a single row to be returned. Those properties are enforced by a trusted layer below it that would behave identically if the query arrived from a human, a script, or a malicious actor who had completely compromised the model.

This is deliberately the same posture you take toward any untrusted input crossing a trust boundary in a production system. The novelty is only the source of the input. Treating an LLM as privileged because its output "looks reasonable" is the mistake this design exists to avoid.

---

## 2. Architecture and data flow

```
  Natural-language question  (from user — untrusted content)
            │
            ▼
  ┌─────────────────────────┐
  │   LLM compiler          │   UNTRUSTED
  │                         │   Produces a constrained query AST via
  │                         │   schema-forced structured output.
  └─────────────────────────┘
            │  candidate AST
            ▼
  ┌─────────────────────────┐
  │   Validation layer      │   TRUSTED — trust boundary lives HERE
  │                         │   Rejects anything outside policy.
  └─────────────────────────┘
            │  validated AST
            ▼
  ┌─────────────────────────┐
  │   Privacy engine        │   TRUSTED
  │   1. sensitivity bound  │
  │   2. clamp values       │
  │   3. execute on data    │
  │   4. add Laplace noise  │
  │   5. decrement budget   │
  └─────────────────────────┘
            │
            ▼
  Noisy answer + confidence interval + remaining budget
```

### Component responsibilities

**LLM compiler (untrusted).** Takes the English question and the published schema (column names, types, declared ranges) and emits a candidate query AST. It is constrained by schema-forced decoding to emit only well-formed ASTs in the permitted grammar. It has no database access and never sees raw rows. If structured-output enforcement is unavailable for a given model, the output is parsed and rejected on any deviation — a malformed candidate is simply an invalid candidate, never an error that bypasses validation.

**Validation layer (trusted — this is the trust boundary).** Receives a candidate AST and accepts it only if it satisfies every policy rule in §4. This layer is small, deterministic, fully unit-tested, and contains no LLM calls. It is the most security-critical code in the repository, and it is intentionally boring.

**Privacy engine (trusted).** Takes a *validated* AST and produces a differentially private answer: it determines the query's sensitivity, clamps contributing values to their declared range, executes the aggregate, draws calibrated Laplace noise, decrements the budget, and returns the noisy result with its confidence interval. The data is reached only from inside this engine, only via validated ASTs.

### Why a constrained AST instead of SQL

The compiler does not emit SQL. It emits a restricted AST that can express only DP-compatible operations: `COUNT`, `SUM`, `AVG`, and histograms over a `GROUP BY`, each over a single declared column, each with a declared value range for the bounded-contribution operations. This matters for a concrete technical reason, not for taste: **the sensitivity of a query — how much one person's record can change its result — must be known in advance to calibrate noise correctly.** A restricted grammar makes sensitivity statically computable for every expressible query. Arbitrary SQL does not; a single permitted `JOIN` or unbounded subquery can make the worst-case contribution of one individual unbounded, at which point no finite amount of noise restores the guarantee. The constraint is not a limitation that happens to be convenient — the constraint *is* the contribution.

---

## 3. Threat model

### Assets to protect
The presence, absence, and attribute values of any individual record in the dataset. The system may reveal aggregate statistics; it must not allow reconstruction or confident inference of an individual's data.

### Adversaries

1. **The curious or malicious querier.** Interacts only through the natural-language interface. Goal: extract individual-level information via cleverly constructed questions (differencing, repeated near-identical queries, narrow filters that resolve to one person). This is the primary adversary and the one the attack gallery exercises.
2. **The compromised LLM.** Assume the model is fully adversarial — it emits whatever AST most helps an attacker. The design's claim is that this changes *nothing* about the guarantee, because the validation layer and privacy engine constrain the AST regardless of who or what produced it. A compromised compiler can produce a worse user experience (rejected or nonsensical candidates); it cannot produce a privacy violation.
3. **The budget-resetting attacker.** Attempts to refresh exhausted privacy budget by reconnecting, opening a new session, or otherwise pretending to be new. Addressed in §5.

### Explicitly out of scope (stated, not hidden)
Side channels (timing, error-message content, query latency); a malicious *operator* with direct database access who bypasses the gateway entirely; correctness of the platform primitives the hand-rolled mechanism builds on (the OS CSPRNG behind `secrets`, DuckDB's aggregation, floating-point arithmetic); and collusion across multiple distinct authenticated identities, beyond noting in §5 that budget is tracked per-identity. These are named because a threat model that claims to cover everything covers nothing.

### The guarantee, precisely
For a single configured privacy budget ε over an epoch, the sequence of answers returned to a querier satisfies ε-differential privacy with respect to the addition or removal of any one individual's record, under sequential composition. In words: anything the querier can conclude after using the system, they could have concluded almost as easily if any single person's record had been absent — so no individual's participation is meaningfully revealed.

---

## 4. The validation layer (the trust boundary in detail)

A candidate AST is **rejected** unless all of the following hold:

- **Column allowlist.** Every referenced column is on the published allowlist. No access to anything unpublished.
- **Aggregates only.** The query's output is an aggregate (`COUNT`/`SUM`/`AVG`/histogram). Any AST that resolves to returning, or being satisfiable by, individual rows is rejected. There is no `SELECT *`, no row projection, no "show me the records where…".
- **Declared range required for bounded operations.** `SUM` and `AVG` over a column are permitted only if that column has a declared `[min, max]` range, because that range is what bounds sensitivity (§5). No range, no query.
- **Group-cardinality cap.** Histograms / `GROUP BY` queries are capped at a maximum number of groups, and group keys must come from low-cardinality declared-categorical columns. This blocks "group by a near-unique column" as a backdoor to per-row results.
- **Filter-narrowing guard.** A predicate that the policy estimates resolves to fewer than *k* contributing individuals is rejected as a disguised row lookup. (This is a defense-in-depth heuristic layered *on top of* the DP guarantee, not a replacement for it — DP already bounds what a small group reveals, but rejecting obvious single-person filters improves the honesty of the UX and the budget economics.)

On rejection, the system runs a bounded **repair loop**: the validation failure is fed back to the compiler as structured feedback for up to *N* attempts (`max_attempts` in `validation/repair.py`, default 2). If still invalid, the system **refuses** with a plain-English explanation of which policy the question violated. Refusal is a first-class, tested outcome — not an error path.

Crucially, the repair loop never relaxes a rule to achieve success. It only gives the compiler another chance to produce something already compliant. A question that cannot be answered within policy is *meant* to be refused.

---

## 5. The differential privacy engine

### 5.1 Sensitivity — the number everything depends on

The **global sensitivity** Δf of a query f is the maximum amount the query's true answer can change when one individual's record is added or removed. Noise is calibrated to Δf, so getting Δf right is the whole game.

- **COUNT.** One person can change a count by at most 1. Δf = 1.
- **SUM over a column clamped to `[L, U]`.** One person contributes at most one value, and that value is forced into `[L, U]` before summation. The worst-case change from adding/removing one person is therefore `max(|L|, |U|)`. **This is why the declared range is mandatory and why clamping is not optional:** without a bound on an individual's contribution, Δf is unbounded and no finite noise provides the guarantee. Clamping is the step that *creates* the bounded sensitivity the math assumes.
- **AVG.** Handled as a noisy SUM divided by a noisy COUNT (each consuming budget), rather than as a direct mean, because the sensitivity of a raw mean is awkward and data-dependent. Composing two well-understood mechanisms is cleaner and more defensible than hand-deriving mean sensitivity.
- **Histogram / GROUP BY.** Adding or removing one person changes exactly one bin by 1 (under the stable, predeclared bin structure enforced by validation). Δf = 1 per bin, and the parallel structure means the per-bin noise does not all compound against a single budget the way sequential queries do.

### 5.2 The mechanism — Laplace

For a query with sensitivity Δf answered under privacy parameter ε, the **Laplace mechanism** returns the true answer plus noise drawn from a Laplace distribution with scale `b = Δf / ε`. The larger the sensitivity or the smaller the ε, the more noise — exactly the right direction. This is a textbook, well-understood mechanism, chosen for v1 precisely because it is easy to implement correctly and easy for a reviewer to verify.

### 5.3 Confidence intervals — telling the user what the noise means

Because the noise distribution and its scale are known, the engine returns not just a noisy number but a calibrated confidence interval (e.g. a 95% interval derived from the Laplace scale). This is a deliberate honesty feature: the user sees `≈ $87,400 ± $3,200 (95% CI)` and understands the answer is approximate by design. Hiding the noise would be misleading; surfacing its magnitude is part of the product.

### 5.4 The budget accountant

This is the most security-relevant component after the validation layer.

- **Model (v1):** pure-ε sequential composition. Each answered query consumes ε equal to the amount allocated to it; the total ε spent in an epoch is the **sum** of the per-query ε. When the configured total budget is exhausted, further queries are refused — not answered with more noise, *refused* — because continuing to answer is what leaks.
- **Persistence and anti-reset.** Budget state is persisted and keyed to an identity/epoch, *not* to a connection or session. Reconnecting, reopening the UI, or starting a new session does **not** restore budget. This directly answers the budget-resetting adversary in §3 and mirrors the general principle that a security limit you can refresh by reconnecting is not a limit. The persistence layer is the enforcement point; the in-memory state is only a cache of it.
- **Composition is isolated behind an interface.** The accountant exposes a small interface (`charge(query_cost) -> allowed | denied`, `remaining()`), and the *composition rule* lives behind it. v1 implements summation. The zCDP/RDP upgrade (§7) replaces the rule without touching the engine, the validation layer, or the API. This isolation is a deliberate design decision so the honest-but-loose v1 accountant can become a tight v2 accountant cleanly.

### 5.5 Randomness — a correctness landmine, called out explicitly

The security of the Laplace mechanism depends on the noise being unpredictable. Two rules, both enforced and tested:

1. **Never seed the RNG in the running path.** A seeded/deterministic noise draw in production makes the noise predictable and *voids the entire guarantee* — an attacker who can predict the noise can subtract it off. The engine draws from a cryptographically appropriate source at runtime.
2. **Seeding is permitted only inside tests**, where deterministic noise is necessary to assert that the mechanism behaves correctly. The test seam for injecting an RNG exists solely for the test suite and is never reachable from the API path. A test verifies that the production path uses an unseeded source.

This is exactly the kind of subtle, guarantee-voiding mistake that separates a real DP implementation from one that merely calls a noise function, so it is documented loudly rather than buried.

---

## 6. The attack gallery (validation of the guarantee)

The gallery is not a demo bolted on at the end; it is the test of the central claim, and it lives in the repository as runnable code.

### 6.1 Differencing attack
`attacks/differencing.py` (run with `python -m attacks.differencing`) constructs two aggregate queries differing by one individual (the canonical "sum of group" vs "sum of group minus Alice"). **With DP disabled**, subtracting the two true answers recovers Alice's exact value — demonstrating that aggregates alone do not protect individuals. **With DP enabled**, the same subtraction yields noise-dominated garbage, and — critically — the budget accountant has charged for *both* releases, so the information actually disclosed is bounded regardless of the attacker's arithmetic. This pairing is the clearest possible illustration of *why both the noise and the budget are necessary*; neither alone tells the whole story. The outcomes are regression-tested in `tests/test_attack_differencing.py`: exact recovery with DP off, noise-scale error with DP on, both releases charged, and the averaging escalation capped by the budget.

### 6.2 Membership inference, swept over ε
`attacks/membership.py` (run with `python -m attacks.membership`) implements an optimal Neyman–Pearson attacker who, given only query access, decides whether a specific target record is present. It runs the attack across a sweep of ε values and plots **attack success rate vs ε** — sitting near 1.0 with DP off and collapsing toward 0.5 (chance) as ε shrinks — with a **utility curve** (query accuracy vs ε) overlaid so the privacy/utility tradeoff is visible in one figure. The generated chart is committed at `attacks/out/membership_sweep.png` and embedded in the README. This is the headline chart and the single most convincing artifact in the project: it demonstrates the guarantee empirically, on the system's own engine, against a real attack, with the cost of privacy shown honestly alongside its benefit. The curve's shape — the analytic match, the DP worst-case ceiling, monotonicity in ε, and the endpoints — is regression-tested in `tests/test_attack_membership.py`.

### 6.3 Cross-check against a reference
`attacks/crosscheck_opendp.py` (run with `python -m attacks.crosscheck_opendp`) cross-checks the hand-rolled mechanism against OpenDP as an independent reference, guarding against a self-consistent-but-wrong implementation (the in-repo tests check the mechanism against *our own* math; section 6.2's analytic-curve match is likewise internal). "Agrees" means two specific things. **Scale agreement:** for COUNT, clamped SUM over every published numeric column, and a histogram, at five ε values, the engine's sensitivity Δf = max(|L|, |U|) must equal OpenDP's clamp-then-sum stability bound *exactly*, and the noise scale Δf/ε must match the smallest scale OpenDP certifies as ε-DP for one record's addition/removal to within 1e-9. The comparison uses integer domains deliberately: OpenDP's float-sum analysis adds a rounding-error relaxation that would make the two bounds intentionally incomparable, and the engine sums integer columns. A disagreement is a finding to investigate, never to tolerate away. **Distribution agreement:** 500,000 noise samples from the production sampler (unseeded — the cross-check exercises the running path, not the test seam) vs 500,000 from OpenDP's Laplace measurement at the same scale must pass a two-sample KS test at significance 0.001, with a positive power control: the same noise deliberately mis-scaled by 5% must be *rejected* by the same test, otherwise the run aborts as inconclusive rather than reporting a vacuous pass. The scale-agreement half is regression-tested in `tests/test_crosscheck_opendp.py` (CI sets REQUIRE_OPENDP=1 so it can never silently skip there); the KS half stays in the manual script because a stochastic pass/fail has no place in CI. OpenDP is a dev-only extra — the reference, never the implementation — and the running system does not import it. The README's "Cross-checked against OpenDP" note records the observed numbers.

---

## 7. Future work (the visible ceiling)

- **Tighter composition via zCDP / Rényi DP.** The v1 sum-of-ε accounting is conservative. zCDP/RDP accounting tracks privacy loss as a distribution rather than a worst-case sum and yields substantially more queries at the same privacy level. Because composition is isolated behind the accountant interface (§5.4), this is a contained, well-scoped v2 that does not disturb the trust boundary.
- **Gaussian mechanism and (ε, δ)-DP** for the operations where it composes more favorably under zCDP.
- **Per-query budget optimization** — letting the system allocate ε across a known query workload rather than charging a flat amount per query.
- **Richer query surface** (additional aggregates, quantiles via DP-appropriate mechanisms) — each added only with a derived, documented sensitivity, never by relaxing the grammar.

These are named to show the design has a deliberate growth path and that v1's simplicity is a choice, not a ceiling I failed to see.

---

## 8. Testing strategy

The test suite is part of the argument that the guarantee is real. Beyond ordinary unit tests, these privacy-specific tests are first-class:

- **Sensitivity / clamping test** (`tests/test_sensitivity_clamping.py`). Assert that a `SUM` over a column with out-of-range values clamps before summation, and that an attempt to register a `SUM` query with no declared range is rejected. This is the test that catches the most dangerous silent bug in the system — a miscalibrated noise scale from an unbounded contribution.
- **Noise-scale test** (`tests/test_mechanism.py`). With the RNG seeded *in-test only*, assert that the empirical noise distribution matches the expected Laplace scale `Δf / ε` for representative queries. The same file asserts that the running path uses an unseeded source.
- **Budget-decrement and refusal test** (`tests/test_budget.py`). Assert that ε is charged per query, that the total is the sum under v1, and that an exhausted budget produces a refusal rather than a higher-noise answer.
- **Anti-reset test** (`tests/test_budget.py::test_budget_does_not_reset_on_new_session`). Assert that exhausting the budget and then reconnecting / starting a new session does not restore budget.
- **Trust-boundary tests** (`tests/test_validation.py`). Feed the validation layer adversarial ASTs directly (bypassing the LLM) — row lookups disguised as aggregates, unpublished columns, near-unique group keys, single-person filters — and assert each is rejected. These tests encode the §3 adversary as executable checks.
- **Attack-gallery regression** (`tests/test_attack_differencing.py`, `tests/test_attack_membership.py`). The differencing and membership-inference outcomes are themselves checked: DP-off recovers the secret, DP-on does not, and the success-vs-ε curve has the expected shape. These run in CI's named privacy-guarantee step alongside the tests above.

If the validation-layer tests and the sensitivity/clamping test pass, the core of the guarantee is exercised; the attack gallery then demonstrates it end-to-end.
