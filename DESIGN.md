# DESIGN.md

This document is the engineering rationale for Noisegate, a differential-privacy analytics gateway. It covers the architecture, the threat model, the differential-privacy math the engine relies on, the budget-accounting design, and the testing strategy that backs the privacy claims.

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

**LLM compiler (untrusted).** Takes the English question and the published schema (column names, types, declared ranges) and emits a candidate query AST. It is constrained by schema-forced decoding to emit only well-formed ASTs in the permitted grammar. It has no database access and never sees raw rows. If structured-output enforcement is unavailable for a given model, the output is parsed and rejected on any deviation. A malformed candidate is just an invalid candidate, never an error that bypasses validation.

**Validation layer (trusted — this is the trust boundary).** Receives a candidate AST and accepts it only if it satisfies every policy rule in section 4. This layer is small, deterministic, fully unit-tested, and contains no LLM calls. It is the most security-critical code in the repository, and it is intentionally boring.

**Privacy engine (trusted).** Takes a *validated* AST and produces a differentially private answer: it determines the query's sensitivity, clamps contributing values to their declared range, executes the aggregate, draws calibrated Laplace noise, decrements the budget, and returns the noisy result with its confidence interval. The data is reached only from inside this engine, only via validated ASTs.

### Why a constrained AST instead of SQL

The compiler does not emit SQL. It emits a restricted AST that can express only DP-compatible operations: `COUNT`, `SUM`, `AVG`, and histograms over a `GROUP BY`, each over a single declared column, each with a declared value range for the bounded-contribution operations. This matters for a concrete technical reason, not for taste: **the sensitivity of a query (how much one person's record can change its result) must be known in advance to calibrate noise correctly.** A restricted grammar makes sensitivity statically computable for every expressible query. Arbitrary SQL does not: a single permitted `JOIN` or unbounded subquery can make the worst-case contribution of one individual unbounded, at which point no finite amount of noise restores the guarantee. The constraint isn't a limitation we happen to tolerate; it is what makes the whole approach work.

---

## 3. Threat model

### Assets to protect
The presence, absence, and attribute values of any individual record in the dataset. The system may reveal aggregate statistics; it must not allow reconstruction or confident inference of an individual's data.

### Adversaries

1. **The curious or malicious querier.** Interacts only through the natural-language interface. Goal: extract individual-level information via cleverly constructed questions (differencing, repeated near-identical queries, narrow filters that resolve to one person). This is the primary adversary and the one the attack gallery exercises.
2. **The compromised LLM.** Assume the model is fully adversarial: it emits whatever AST most helps an attacker. The design's claim is that this changes *nothing* about the guarantee, because the validation layer and privacy engine constrain the AST regardless of who or what produced it. A compromised compiler can produce a worse user experience (rejected or nonsensical candidates); it cannot produce a privacy violation.
3. **The budget-resetting attacker.** Attempts to refresh exhausted privacy budget by reconnecting, opening a new session, or otherwise pretending to be new. Addressed in section 5.

### Explicitly out of scope (stated, not hidden)
Side channels (timing, error-message content, query latency); a malicious *operator* with direct database access who bypasses the gateway entirely; correctness of the platform primitives the hand-rolled mechanism builds on (the OS CSPRNG behind `secrets`, DuckDB's aggregation, floating-point arithmetic); and collusion across multiple distinct authenticated identities, beyond noting in section 5 that budget is tracked per-identity. This list is unlikely to be exhaustive.

### The guarantee, precisely
For a configured budget (ε_total, δ) over an epoch, the sequence of answers returned to a querier satisfies (ε_total, δ)-differential privacy with respect to the addition or removal of any one individual's record. Each individual answer is still produced by the pure ε_q-DP Laplace mechanism, exactly as before; δ enters only through composition. The accountant maintains two simultaneously valid bounds on the composed transcript: the pure sum Σε_q (sequential composition), and the zCDP total ρ = Σε_q²/2 converted via ρ-zCDP ⇒ (ρ + 2√(ρ·ln(1/δ)), δ)-DP. It refuses further queries only when both would exceed ε_total. Because each bound is a true statement about every transcript, enforcing the minimum of the two preserves (ε_total, δ)-DP for every user; a user whose pure sum never crossed ε_total additionally retains the pure ε_total-DP guarantee. δ is not a free constant: it is derived from the served dataset's size at load time as δ = min(10⁻⁶, 1/(30·n)), which for the bundled Adult dataset (n = 32,561) is 10⁻⁶, because a δ near 1/n is compatible with fully publishing one person's record ("release each record with probability δ" is (0, δ)-DP), so the failure mass must stay far below one individual. (ε, δ)-DP is a strictly weaker statement than pure ε-DP; it is the price of the tighter composition in section 5.4, and it is stated rather than hidden.

---

## 4. The validation layer (the trust boundary in detail)

A candidate AST is **rejected** unless all of the following hold:

- **Column allowlist.** Every referenced column is on the published allowlist. No access to anything unpublished.
- **Per-column operation allowlist.** Every column carries the operations the owner permits (`count`/`sum`/`avg`/`histogram`/`filter`); an aggregate the owner withheld on a column is rejected even when the column otherwise qualifies (a `SUM` on a ranged-but-count-only column, a `histogram` on a categorical the owner does not want broken down). This is authority, not a hint: the MCP tool schemas only *advertise* permitted operations, but the guarantee holds against an AST that ignores the advertising, because the trust boundary enforces the allowlist directly. `ops` unset means unrestricted, so a policy that declares nothing keeps the kind-based defaults.
- **Aggregates only.** The query's output is an aggregate (`COUNT`/`SUM`/`AVG`/histogram). Any AST that resolves to returning, or being satisfiable by, individual rows is rejected. There is no `SELECT *`, no row projection, no "show me the records where…".
- **Declared range required for bounded operations.** `SUM` and `AVG` over a column are permitted only if that column has a declared `[min, max]` range, because that range is what bounds sensitivity (section 5). No range, no query.
- **Group-cardinality cap.** Histograms / `GROUP BY` queries are capped at a maximum number of groups, and group keys must come from low-cardinality declared-categorical columns. This blocks "group by a near-unique column" as a backdoor to per-row results.
- **Filter-narrowing guard.** Structural, and data-free by construction: it reads the schema's declarations and never the data. Equality is permitted only on categorical columns whose value is in the declared domain; range operators only on numeric columns with a declared span; the combined range filters on a column must leave a window of at least `min_window_fraction` of that span (5% by default), which is what stops `>= x AND <= x` from passing as a range; and the number of ANDed predicates is capped.

  So the guard judges the *shape* of a predicate against the declared range, not the size of the group it selects. On the bundled census it rejects `age >= 50 AND age <= 52` — a 2% window, though 1,675 people match it — while on the patients demo it accepts `sex = 'F' AND age <= 64`, a 53% window that matches seven. Counting the group would be the sharper test, and it is left out deliberately: that count is a query against the data, so a guard that ran it would be leaking an unnoised, uncharged answer through its own accept/reject decision. A count-based guard has to spend budget to be safe, and it can drop in behind the same `FilterGuard` interface when it does.

  This is defense-in-depth layered *on top of* the DP guarantee, never a replacement for it. DP already bounds what a small group reveals — section 6.4 turns on exactly the accepted 7-person filter above — and the guard's job is to block the obvious row-lookup shortcut and keep the budget economics sane.

On rejection, the system runs a bounded **repair loop**: the validation failure is fed back to the compiler as structured feedback for up to *N* attempts (`max_attempts` in `validation/repair.py`, default 2). If still invalid, the system **refuses** with a plain-English explanation of which policy the question violated. Refusal is a first-class, tested outcome, not an error path.

Crucially, the repair loop never relaxes a rule to achieve success. It only gives the compiler another chance to produce something already compliant. A question that cannot be answered within policy is *meant* to be refused.

---

## 5. The differential privacy engine

### 5.1 Sensitivity — the number everything depends on

The **global sensitivity** Δf of a query f is the maximum amount the query's true answer can change when one individual's record is added or removed. Noise is calibrated to Δf, so getting Δf right is the whole game.

- **COUNT.** One person can change a count by at most 1. Δf = 1.
- **SUM over a column clamped to `[L, U]`.** One person contributes at most one value, and that value is forced into `[L, U]` before summation. The worst-case change from adding/removing one person is therefore `max(|L|, |U|)`. **This is why the declared range is mandatory and why clamping is not optional:** without a bound on an individual's contribution, Δf is unbounded and no finite noise provides the guarantee. Clamping is the step that *creates* the bounded sensitivity the math assumes.
- **AVG.** Handled as a noisy SUM divided by a noisy COUNT, rather than as a direct mean, because the sensitivity of a raw mean is awkward and data-dependent. The query's ε is *split* between the two components (`avg_split`, half each by default), so an AVG costs one query's budget, the same as a COUNT. Composing two well-understood mechanisms is cleaner and more defensible than hand-deriving mean sensitivity. On a tiny group the count noise can drive the noisy denominator to zero or negative; the engine floors it at 1.0 before dividing, which turns that instability into a loud, out-of-range answer with a wide margin (flagged unreliable) instead of a division error or a silently sign-flipped value. Flooring is post-processing of the already-noised, already-charged sum and count, so by DP's post-processing immunity it changes nothing about the guarantee. The ratio just isn't meant for groups that small, and the reliability flags say so.
- **Histogram / GROUP BY.** Adding or removing one person changes exactly one bin by 1 (under the stable, predeclared bin structure enforced by validation). Δf = 1 per bin, and the parallel structure means the per-bin noise does not all compound against a single budget the way sequential queries do.

### 5.2 The mechanism — Laplace

For a query with sensitivity Δf answered under privacy parameter ε, the **Laplace mechanism** returns the true answer plus noise drawn from a Laplace distribution with scale `b = Δf / ε`. The larger the sensitivity or the smaller the ε, the more noise, which is exactly the right direction. This is a textbook, well-understood mechanism, chosen for v1 because it is easy to implement correctly and easy for a reviewer to verify.

### 5.3 Confidence intervals — telling the user what the noise means

Because the noise distribution and its scale are known, the engine returns not just a noisy number but a calibrated confidence interval (e.g. a 95% interval derived from the Laplace scale). This is an honesty feature: the user sees `≈ $87,400 ± $3,200 (95% CI)` and understands the answer is approximate by design. Hiding the noise would be misleading; surfacing its magnitude is part of the product.

### 5.4 The budget accountant

This is the most security-relevant component after the validation layer.

- **Model (v2): hybrid best-of-both accounting over pure-ε releases.** Every answer is released by the ε_q-DP Laplace mechanism, unchanged from v1. The accountant keeps two ledgers per (identity, epoch) and charges every answered query to both: the pure sum S += ε_q, and the zCDP sum R += ε_q²/2 (the standard zCDP cost of any pure ε-DP release). That conversion is generic, which makes it slightly conservative for Laplace in particular: the Laplace mechanism's exact zCDP parameter is ε_q + e^(−ε_q) − 1, so the charge overstates what it owes by 8.50% at ε_q = 0.25 and 1.67% at the deployment's ε_q = 0.05, shrinking as roughly ε_q/3. Charging the generic bound keeps the rule mechanism-agnostic, and the error runs one way only. `benchmarks/composition_comparison.py` prints both and checks the closed form against the Rényi divergence directly. A query is allowed if at least one bound stays within budget (S ≤ ε_total, or R ≤ ρ_cap where ρ_cap solves ρ + 2√(ρ·ln(1/δ)) = ε_total), and refused only when both would be exceeded. Both bounds are simultaneously valid for every transcript, so the minimum is a valid bound and the guarantee in section 3 holds for every user; exhaustion still produces a refusal, never a noisier answer. The hybrid exists because zCDP alone only beats pure summation past a break-even of about 2·ln(1/δ) queries (≈ 28 at δ = 10⁻⁶): light users keep the full pure-ε capacity, while bulk workloads (small ε_q, many queries) gain zCDP's √k scaling, roughly quadratically more queries than pure composition would allow. The validity of charging fixed costs to both ledgers rests on ε_q being a policy constant, never chosen adaptively from previous answers; see the per-query-optimization note in section 7.
- **Reporting under (ε, δ).** `remaining()` and the budget meter report capacity as the better of the two ledgers (each as a linear fraction of its own cap, one query being one tick), alongside the guarantee statement (ε_total, δ) that both caps were derived from. The ε-at-δ view of a partial zCDP spend, ε(R) = R + 2√(R·ln(1/δ)), is deliberately not the meter: it is concave in R, so the first query would appear to consume a large share of reported ε and later queries almost none, which misreads as a bug and hides how many queries actually remain. The "can one more query be afforded" check is likewise ledger-native, not an ε comparison.
- **Persistence and anti-reset.** Budget state is persisted and keyed to an identity/epoch, *not* to a connection or session. Reconnecting, reopening the UI, or starting a new session does **not** restore budget. This directly answers the budget-resetting adversary in section 3; the persistence layer is the enforcement point and the in-memory state is only a cache of it. The persisted state is the two ledgers as named columns (`spent_epsilon`, `spent_rho`) plus the writing rule's tag: named units make a silent reinterpretation across a version change structurally impossible, and the tag hard-fails any rule/schema mismatch a future accountant might introduce. Migrating an older single-ledger store initializes the missing zCDP ledger conservatively as spent_rho = spent_epsilon²/2 (the worst case consistent with the recorded pure spend, all of it in one query), so the upgrade neither resets anyone's budget nor understates anyone's loss.
- **Composition lives behind a rule interface.** The accountant exposes a small rule. It names its ledger state, charges a per-query ε into it, decides whether a post-charge state is within the policy budget, and renders the state for reporting. Both the pure-ε rule and the hybrid live behind it, selected by configuration. A future RDP or Gaussian-mechanism accountant (section 7) is a new rule behind the same interface.

![Cumulative privacy spend against the number of queries under pure, zCDP, and hybrid accounting](benchmarks/out/composition_spend_vs_queries.png)

![Queries admitted against per-query ε for each accounting, with the break-even](benchmarks/out/composition_capacity_vs_epsilon.png)

At the deployment's ε_q = 0.05 against the same (ε_total = 5, δ = 10⁻⁶) budget, pure summation refuses after 100 queries, advanced composition (Dwork–Rothblum–Vadhan) after 268, and the hybrid after 308. Against advanced composition the hybrid gains ≈ 15%, holding as ε_q shrinks (≈ 14% at 0.025); against pure summation it is ≈ 3× at 0.05 and ≈ 6× at 0.025.

zCDP dominates advanced composition across the range, and wherever advanced beats zCDP it does not beat pure summation either, so `max(pure, zCDP)` is the upper envelope of all three rules and the accountant carries no advanced-composition branch. The benchmark reports the largest amount by which any baseline exceeds the hybrid: 0.00 queries. Above the break-even ε_q ≈ 0.15 the hybrid falls back to the pure capacity rather than regressing below it. `benchmarks/composition_comparison.py` regenerates these and a capacity-vs-δ view.

The budget is finite on purpose, and its end state is a refusal. When neither branch of the hybrid accountant can admit another query within the committed (ε_total, δ) bound, the accountant denies the charge and the gateway returns an explicit refusal: never a noisier answer, never a degraded estimate, because continuing to answer past the bound is exactly what leaks. Budget is keyed to (identity, epoch, dataset_id) and persisted, where the epoch is an owner-controlled label: rotating to a new epoch starts a fresh (ε_total, δ) budget for that identity against that dataset. It is worth being clear about what rotation is: it does not reset a spent guarantee for free, because the underlying data has not changed, and each rotation is an additional, deliberate release of information about the same individuals. Composed across epochs, the losses add: an identity queried across m epochs has been afforded m budgets, up to m·ε_total of total exposure, and this design does not pretend otherwise. Rotation exists because a budget that can never be refreshed is rarely what a deployment wants, but it is an operator decision with a real, stated privacy cost, not a loophole; the accountant enforces the per-epoch bound, and the cross-epoch total is the operator's to govern and to disclose.

### 5.5 Randomness — a correctness landmine, called out explicitly

The security of the Laplace mechanism depends on the noise being unpredictable. Two rules, both enforced and tested:

1. **Never seed the RNG in the running path.** A seeded/deterministic noise draw in production makes the noise predictable and *voids the entire guarantee*: an attacker who can predict the noise can subtract it off. The engine draws from a cryptographically appropriate source at runtime.
2. **Seeding is permitted only inside tests**, where deterministic noise is necessary to assert that the mechanism behaves correctly. The test seam for injecting an RNG exists solely for the test suite and is never reachable from the API path. A test verifies that the production path uses an unseeded source.

A seeded production RNG still passes every distributional check — the output is Laplace noise, correctly scaled — so nothing downstream flags it. The rule is stated explicitly here, and `tests/test_mechanism.py` enforces it.

A known limitation of this sampler must be stated plainly. Mironov ("On Significance of the Least Significant Bits for Differential Privacy", CCS 2012) showed that naive floating-point implementations of the Laplace mechanism carry a side channel, because an inverse-CDF sampler over double-precision floats cannot produce every representable double, and the low-order bits of the emitted noisy value therefore leak information about the true underlying value that the ideal real-valued mechanism would not. Our sampler is exactly this construction (inverse transform sampling of the Laplace distribution in doubles, drawn from the OS CSPRNG at runtime as above), so it inherits the side channel in full. The consequence is that the guarantee proved throughout this document is the guarantee of the ideal mechanism; an adversary who inspects the least-significant bits of returned values can partially defeat it, and the current implementation is not hardened against that adversary. This is intentionally out of scope for the showcase: the demonstrated attacks (differencing, membership) do not exploit the float channel, and its existence does not affect the clamping math of section 5.2 or the accounting of section 5.4 and section 7. The remediation is standard and already designed (replace the float sampler with a discrete mechanism, either Mironov's snapping mechanism or a discrete Laplace / geometric mechanism sampled over integers, which removes the float-bit channel entirely), and is scheduled as a dedicated hardening pass rather than folded in here, so that the change to the noise distribution and its accounting can be reviewed in isolation.

---

## 6. The attack gallery (validation of the guarantee)

The gallery is the test of the central claim, and it lives in the repository as runnable code.

### 6.1 Differencing attack
`attacks/differencing.py` (run with `python -m attacks.differencing`) constructs two aggregate queries differing by one individual (the canonical "sum of group" vs "sum of group minus Alice"). **With DP disabled**, subtracting the two true answers recovers Alice's exact value, showing that aggregates alone do not protect individuals. **With DP enabled**, the same subtraction yields noise-dominated garbage, and, critically, the budget accountant has charged for *both* releases, so the information actually disclosed is bounded regardless of the attacker's arithmetic. The pairing shows *why both the noise and the budget are necessary*; neither alone tells the whole story. The outcomes are regression-tested in `tests/test_attack_differencing.py`: exact recovery with DP off, noise-scale error with DP on, both releases charged, and the averaging escalation capped by the budget.

### 6.2 Membership inference, swept over ε
`attacks/membership.py` (run with `python -m attacks.membership`) implements an optimal Neyman–Pearson attacker who, given only query access, decides whether a specific target record is present. It runs the attack across a sweep of ε values and plots **attack success rate vs ε** (near 1.0 with DP off, collapsing toward 0.5, or chance, as ε shrinks) with a **utility curve** (query accuracy vs ε) overlaid so the privacy/utility tradeoff is visible in one figure. The generated chart is committed at `attacks/out/membership_sweep.png` and embedded in the README. It demonstrates the guarantee empirically, on the system's own engine, against a real attack, with the cost of privacy shown alongside its benefit. The sweep spans ε = 8 down to 0.5 to show the full trade; note that the bundled deployment charges ε = 0.05 per query (section 5.4), off the left edge of the plotted range, where the single-query attack is already at chance. The chart characterizes the mechanism's ε-dependence, not the operating point. The curve's shape (the analytic match, the DP worst-case ceiling, monotonicity in ε, and the endpoints) is regression-tested in `tests/test_attack_membership.py`.

### 6.3 Cross-check against a reference
`attacks/crosscheck_opendp.py` (run with `python -m attacks.crosscheck_opendp`) cross-checks the hand-rolled mechanism against OpenDP as an independent reference, guarding against a self-consistent-but-wrong implementation (the in-repo tests check the mechanism against *our own* math; section 6.2's analytic-curve match is likewise internal). "Agrees" means two specific things. **Scale agreement:** for COUNT, clamped SUM over every published numeric column, and a histogram, at five ε values, the engine's sensitivity Δf = max(|L|, |U|) must equal OpenDP's clamp-then-sum stability bound *exactly*, and the noise scale Δf/ε must match the smallest scale OpenDP certifies as ε-DP for one record's addition/removal to within 1e-9. The comparison uses integer domains deliberately: OpenDP's float-sum analysis adds a rounding-error relaxation that would make the two bounds intentionally incomparable, and the engine sums integer columns. A disagreement is a finding to investigate, never to tolerate away. **Distribution agreement:** 500,000 noise samples from the production sampler (unseeded, since the cross-check exercises the running path, not the test seam) vs 500,000 from OpenDP's Laplace measurement at the same scale must pass a two-sample KS test at significance 0.001, with a positive power control: the same noise intentionally mis-scaled by 5% must be *rejected* by the same test, otherwise the run aborts as inconclusive rather than reporting a vacuous pass. The scale-agreement half is regression-tested in `tests/test_crosscheck_opendp.py` (CI sets REQUIRE_OPENDP=1 so it can never silently skip there); the KS half stays in the manual script because a stochastic pass/fail has no place in CI. OpenDP is a dev-only extra, the reference and never the implementation, and the running system does not import it.

**Observed (opendp 0.15.1).** All 35 scale comparisons agree: for COUNT, clamped SUM over every published numeric column, and a histogram, at five ε values, Δf matches OpenDP's clamp-then-sum stability bound exactly, and Δf/ε matches the smallest scale OpenDP certifies as ε-DP to within 1e-9. The two-sample KS test over 500,000 samples per side gives D = 0.0014 at p = 0.70 (α = 0.001), and the positive control — the same sampler mis-scaled by 5% — is rejected at p ≈ 4×10⁻²², so the agreement is not a test that cannot fail.

### 6.4 Singling-out / attribute-inference attack on the patients dataset
`attacks/patients_alice.py` (run with `python -m attacks.patients_alice`) demonstrates the **attribute-inference / membership-in-sensitive-subgroup twin** of section 6.1's numeric reconstruction. The dataset is 20 deterministically generated synthetic patients with schema `(patient_id, name, age, zip, sex, diagnosis)`, all synthetic, no PHI. It is the COUNT/histogram counterpart to section 6.1's SUM/reconstruction, illustrating the two canonical DP attack archetypes side by side:

- **section 6.1 Adult census:** exact numeric reconstruction via SUM-differencing. Alice is a value outlier: she uniquely holds the group maximum, which is what the subtraction isolates. The claim is slightly bespoke, since it depends on her being extreme.
- **section 6.4 Patients:** exact attribute inference via histogram-differencing. Alice is merely re-identifiable: sex and age narrow to her uniquely in this cohort, but her diagnosis itself need carry no outlier value. The claim is structurally stronger: *any* person who can be re-identified by quasi-identifiers is vulnerable, regardless of whether their sensitive attribute is extreme. This reproduces the Sweeney (2002) observation that a handful of quasi-identifiers — ZIP, date of birth, sex — uniquely identify a majority of the US population; the synthetic dataset reproduces that structure (sex + age suffice here), and the attack would work identically on real data with the same cohort shape.

**The five-beat attack.**

*(a) Innocent aggregate.* `HISTOGRAM(diagnosis) WHERE sex="F"`, a routine demographic breakdown by health status across all female patients.

*(b) Near-duplicate differing by Alice.* `HISTOGRAM(diagnosis) WHERE sex="F" AND age <= 64` — the same query with one age-cohort filter added. Both filters pass the structural guard: `sex="F"` is an equality filter on a declared categorical column with the value in its domain; `age <= 64` is a range filter whose window (64 out of a declared span of 120) covers 53% of the span, well above the 5% minimum required. Neither query looks like a record lookup. Together they differ by exactly Alice, who is the unique female patient over 64.

*(c) DP-OFF — exact recovery.* Subtracting the two **true** histograms yields the all-zero vector except for a +1 in exactly one bin: Alice's diagnosis. No outlier assumption is needed: any person who is the sole member of the symmetric difference of two valid population queries is isolated this way. The subtraction is computed by raw SQL outside the gateway (the attacker holds a private copy of the data); there is no "DP-off mode" in the server.

*(d) DP-ON — three defenses.* Sending the same pair through the real engine with real unseeded noise:
- **Guard (defense-in-depth).** The obvious direct singling-out query — `HISTOGRAM WHERE sex="F" AND age >= 70 AND age <= 74` — is rejected by the structural filter guard: the age window (4 years) is 3.3% of the declared 120-year span, below the 5% minimum. The guard independently blocks the naive approach before the attacker can even try the two-query form.
- **Noise.** Each bin of each histogram result gets independent Laplace(1/ε) noise (Δf = 1 for histogram, contribution bound k = 1). The difference per bin has standard deviation 2·(1/ε) = 8 at ε = 0.25. The true signal is ±1. Signal-to-noise ratio ≈ 0.13: the argmax of the noisy difference vector is essentially a random draw over the five diagnosis categories (recovery probability near the 1/5 chance baseline), not a reliable reconstruction of Alice's diagnosis.
- **Budget.** The noise argument is: "the attacker could repeat the pair many times and average the noise away." To reduce the per-bin noise standard deviation below 0.5 (half a count unit, the threshold for confident categorical recovery) requires approximately (8/0.5)² = 256 independent pairs. At ε = 0.25 per histogram release, each pair costs 0.5 of budget; 256 pairs would cost 128 ε, but the total budget is 5.0, which admits only 10 pairs before refusal. After 10 averaging repetitions the per-bin noise standard deviation is still 8/√10 ≈ 2.5, far above the recovery threshold. The budget caps the averaging escalation before it gets close.

*(e) Budget charged.* Each histogram release charges ε to the accountant. After one A+B pair the remaining budget is `5.0 − 2 × 0.25 = 4.5`. After 10 pairs the budget is exhausted and further queries are refused.

The three defenses play distinct roles and none alone tells the whole story: the noise defeats a single differencing attempt; the guard defeats the obvious row-lookup shortcut; the budget defeats the averaging-repetition escalation. The attack demonstrates all three, and shows the guarantee holds even when the guard is bypassed (the two population queries each pass the guard independently).

The outcomes are regression-tested in `tests/test_attack_patients.py`: DP-off recovers the exact diagnosis (one-hot diff), DP-on does not (near-chance recovery rate), the guard rejects the narrow singling-out filter, both releases are charged, and the averaging escalation is refused.

---

## 7. Future work (the visible ceiling)

- **Gaussian mechanism.** zCDP accounting (shipped in v2, section 5.4) is the natural home of the Gaussian mechanism, which satisfies zCDP directly with better constants than the Laplace-via-ε²/2 route. Adopting it is a mechanism change, not an accounting change (new noise distribution, new confidence intervals, new cross-check), scoped separately so the v2 accounting change stayed small. Heterogeneous mechanisms are also the point at which full RDP accounting (tracking Rényi divergence at a grid of orders) would earn its extra state; the rule interface in section 5.4 is shaped so it drops in.
- **Per-query budget optimization.** Letting the system allocate ε across a known query workload rather than charging a flat amount per query. Standing obligation recorded now: the v2 hybrid accounting is valid because per-query costs are policy constants. If ε_q ever becomes adaptive to previous *answers*, the accountant must adopt privacy-filter composition (Rogers–Roth–Ullman–Vadhan 2016; Feldman–Zrnic 2021 for the zCDP case) rather than plain summation. Filters exist for exactly this ledger shape, but they are not free to skip.
- **Richer query surface** (additional aggregates, quantiles via DP-appropriate mechanisms), each added only with a derived, documented sensitivity, never by relaxing the grammar.

v2's zCDP accounting was the first of these to land, and the rule interface it introduced is what the rest would extend.

---

## 8. Testing strategy

The test suite is part of the argument that the guarantee is real. Beyond ordinary unit tests, these privacy-specific tests are first-class:

- **Sensitivity / clamping test** (`tests/test_sensitivity_clamping.py`). Assert that a `SUM` over a column with out-of-range values clamps before summation, and that an attempt to register a `SUM` query with no declared range is rejected. This is the test that catches the most dangerous silent bug in the system: a miscalibrated noise scale from an unbounded contribution.
- **Noise-scale test** (`tests/test_mechanism.py`). With the RNG seeded *in-test only*, assert that the empirical noise distribution matches the expected Laplace scale `Δf / ε` for representative queries. The same file asserts that the running path uses an unseeded source.
- **Budget-decrement and refusal test** (`tests/test_budget.py`). Assert that ε is charged per query, that the total is the sum under v1, and that an exhausted budget produces a refusal rather than a higher-noise answer.
- **Anti-reset test** (`tests/test_budget.py::test_budget_does_not_reset_on_new_session`). Assert that exhausting the budget and then reconnecting / starting a new session does not restore budget.
- **Composition-accounting test** (`tests/test_zcdp_composition.py`). Assert that at a per-query ε below the break-even the hybrid rule admits the analytically predicted zCDP capacity (derived in the test, not hardcoded) while never admitting fewer queries than pure summation would; that migrating a single-ledger store grants no budget and a rule flip is lossless for the ε ledger; and that an incompatible rule reading persisted state hard-fails rather than reinterpreting it.
- **Trust-boundary tests** (`tests/test_validation.py`). Feed the validation layer adversarial ASTs directly, bypassing the LLM: row lookups disguised as aggregates, unpublished columns, near-unique group keys, single-person filters. Each must be rejected. These tests encode the section 3 adversary as executable checks.
- **Attack-gallery regression** (`tests/test_attack_differencing.py`, `tests/test_attack_membership.py`, `tests/test_attack_patients.py`). The differencing, membership-inference, and patients singling-out outcomes are themselves checked: DP-off recovers the secret exactly, DP-on does not, the guard refuses the obvious singling-out filter, and the averaging escalation is capped by the budget. These run in CI's named privacy-guarantee step alongside the tests above.

If the validation-layer tests and the sensitivity/clamping test pass, the core of the guarantee is exercised; the attack gallery then demonstrates it end-to-end.
