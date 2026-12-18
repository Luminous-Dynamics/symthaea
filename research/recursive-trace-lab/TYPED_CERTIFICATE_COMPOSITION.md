# Typed stochastic certificate composition

**Status:** research prototype, 2026-12-18. Executable reference: `scripts/verify_typed_certificate_composition.py`.

## Why this is the next step

RTL already has a sequential total-variation perturbation argument. The difficult engineering problem is preventing a planner from adding bounds that do not refer to the same state space, controller, clock, event law, or model version.

This prototype makes that precondition explicit. It is a fail-closed contract gate for a chain of stochastic handoffs. It is not a proof assistant or a new theorem.

## Contract checked

For every handoff edge, the true and approximate operators must agree on source/destination schemas, the joint law schema `first_hit_destination_elapsed_raw_ticks_never_v1`, clock identity/unit/origin, elapsed raw-tick semantics, explicit `NEVER`, controller identity, target-set identity, and uniform reachable-source scope.

The output state schema of edge i must match the input schema of edge i+1. Clock identity/unit/origin must be continuous. Controller identity may change between edges (each edge can be a new execution stage), but true and approximate versions of one edge must use the same controller.

### Law-level triangle chain

A per-edge TV ledger is not a bag of radii. Each term supplies `from_law_digest` and `to_law_digest`; the ordered terms must form a continuous path from the edge's true law digest to its approximate law digest. For example:

`true kernel → empirical estimate → transformed/abstract kernel → numerical representation`

Every link must be a uniform row-TV bound over the same declared reachable source-state scope and joint output law. The edge radius is the sum of link radii, capped at one; route radius is the sum of edge radii, capped at one. The terminal-event lower bound is `max(0, predicted_probability - route_TV_radius)`.

This is the ordinary triangle inequality followed by the standard sequential Markov-kernel perturbation bound. No new theorem is claimed.

### Statistical selection control

An estimation term carries a simultaneous confidence-family ID, family-wise alpha, source-scope digest, candidate-set digest, and selected-pair digest. Distinct confidence families are combined by a union bound; repeated terms from one family do not spend alpha twice. Total family-wise alpha must fit the declared confidence budget.

An average held-out error, non-simultaneous row interval, or post-selection interval that excludes the selected candidate is rejected as a uniform TV certificate.

### Terminal event identity

The queried probability must name its final target-state schema, target set, raw-time deadline, timebase, and composed predicted-law digest. This prevents attaching a certificate for one clock/goal/horizon to a probability computed for another law.

## Run and local result

Built-in exact-rational self-test:

```bash
python3 scripts/verify_typed_certificate_composition.py
```

Validate an actual contract JSON:

```bash
python3 scripts/verify_typed_certificate_composition.py \
  --input certificate-sequence.json \
  --output validation-result.json
```

The synthetic three-edge fixture gives TV radius `9/200 = 0.045`, simultaneous confidence alpha `3/100 = 0.03` under a `0.05` budget, predicted event probability `41/50 = 0.82`, and lower bound `31/40 = 0.775`. Nineteen negative controls reject average-only error, KL in place of TV, missing NEVER, right-censor substitution, controller/clock mismatch, broken schema/law chains, nonsimultaneous confidence, post-selection omission, alpha overrun, stale pair receipt, and deadline/law mismatch.

A local one-run Python 3.13.5 timing probe (not a controlled benchmark) measured 10 / 100 / 1,000 / 5,000 edges at approximately 0.75 / 6.26 / 71.2 / 323 ms. Each edge had two terms. Report repeated distributions on target hardware before performance claims.

## Limitations

1. This checks declared metadata and receipt linkage. It does **not** authenticate evidence digests or independently prove numerical radii. A future verifier must resolve receipts to reproducible proofs, model/data bytes and toolchain attestations.
2. Uniformity over every reachable source row is strong. Sampled maxima and average test errors do not satisfy it.
3. The supported law is uncensored eventual first-hit destination + elapsed raw duration + explicit NEVER. Right-censored data needs a different residual-time contract; do not coerce it.
4. A residual/backward-error diagnostic alone is not a TV forward-error certificate. Numerical error enters only after a valid procedure maps it to the same TV metric and output law.
5. KL, Wasserstein, CVaR, value error, average error and competence gaps are not interchangeable with TV.
6. The event probability is bound to a predicted-law digest, but this checker does not recompute the law or probability. An upstream solver/evaluator receipt must do so.
7. Incompatible clocks fail closed. A future clock adapter must itself have a verified mapping/error contract.

## Position against contemporary work

Generic compositional contracts are established. AGC-MAS already uses assume/guarantee contracts for heterogeneous MARL subtasks, including automata, timeout and success-probability requirements, and dispatch behavior (Klukas & Neary, 2026: https://arxiv.org/abs/2611.19078). RTL must not claim generic assume/guarantee reasoning as novel.

Execution-aware abstraction is also active: ExAbs-JEPA trains controller-conditioned achievability from closed-loop outcomes and uses it in waypoint planning (Chen et al., submitted 4 Dec 2026: https://arxiv.org/abs/2612.07358). Te-LAWM learns temporally extended latent actions and a multi-step world model for long-horizon stitching (Haramati et al., submitted 12 Dec 2026: https://arxiv.org/abs/2612.20272). Multi-timescale SMDP world models and subgoal-conditioned budget policies appear in ICML 2026 work (Wang et al.: https://proceedings.mlr.press/v306/wang26if.html). Risk-sensitive PMF dynamic programming with explicit certificates is addressed by ERQDP (Mirzanejad et al., UAI 2026: https://proceedings.mlr.press/v337/mirzanejad26a.html).

The candidate RTL question is narrower: can a typed, provenance-bound chain of joint destination/time/non-arrival law certificates make heterogeneous observer-frame transformations safely composable, and improve success-per-compute or deadline reliability under matched evaluation? The checker is infrastructure, not the contribution claim.

## Decisive next experiments

1. Differential mutation campaign: at least 100,000 valid/invalid contract mutations; target zero false accepts on known-invalid mutations and zero false rejects on generated-valid chains.
2. Independent receipt verifier: resolve digests to artifact bytes and verify the referenced bound derivations; current code checks identity linkage only.
3. Compare point-prediction, generic robust/chance-constrained, and typed-certificate planners on identical logged episodes/candidate operators.
4. Match controller, telemetry, data splits, candidate set, interaction budget and compute. Include ExAbs-JEPA / AM, Te-LAWM, flat controller, event-only competing-risk estimation and ERQDP-style PMF planning where implementations permit.
5. Report success, deadline success, destination/time calibration, NEVER calibration, expected duration, false-safe rate, lower-bound coverage, abstention, compute/energy and p50/p95 latency. Use held-out environments and at least 20 seeds for screening; run a pre-registered, power-aware confirmatory study for superiority.

**Proposed gates, not achieved results:** zero false accepts in 100k adversarial mutations; simultaneous lower-bound coverage at or above nominal 95% on held-out stochastic fixtures; no more than 1 percentage-point success loss vs the best matched baseline; at least 20% lower compute per successful deadline completion to justify the extra gate; p95 validation overhead below 1% of planning latency. Revise after power analysis and deployment constraints.

## Independent receipt verifiers

The typed gate's digest linkage is necessary but does not prove a radius. The companion reference implementations in [RECEIPT_VERIFICATION.md](RECEIPT_VERIFICATION.md) close part of that gap:
- exact `Fraction` row-TV recomputation for known finite transition laws;
- a Weissman/Bonferroni finite-sample radius checker for conditionally i.i.d. row samples.

These verifiers are separately callable CI tests, not yet automatically wired as receipt backends inside `verify_typed_certificate_composition.py`. The exact checker verifies supplied laws and manifest coverage, not environment fidelity or completeness of the reachable-state manifest. The statistical checker verifies the radius under declared assumptions; it does not prove independence or authenticate the candidate-set digest. Both require expected digests from trusted provenance. No stronger assurance claim follows from merely passing their synthetic fixtures.

The exact finite-kernel verifier also recomputes content-addressed law digests from the complete row map and rational outcome masses. This prevents a receipt from changing its finite transition distributions while retaining stale law labels. Expected receipt SHA and pair/scope digests still require external trust anchoring; content addressing is not a signature or reachability proof.

The source scope can now be independently derived for finite transition models using `scripts/verify_reachable_source_manifest.py`. It traverses all positive-probability edges from declared initial states and emits the same canonical source-scope digest. This addresses manifest omission inside the supplied finite kernel, but not whether the kernel or initial-state list faithfully represents deployment; signed build/model provenance remains required.

The integrated `ASSURANCE_BUNDLE.md` verifier now passes the kernel-derived source-scope digest into both deterministic and statistical receipt verifiers and requires a shared operator-pair digest. This is a single fail-closed validation sequence over supplied artifacts; external bundle-hash trust and deployment model attestation remain outstanding.
