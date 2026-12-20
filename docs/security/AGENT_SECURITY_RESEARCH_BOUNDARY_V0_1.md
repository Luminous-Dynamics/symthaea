# Agent Security Research Boundary and Counterexample Contract v0.1

**Status:** research-interface proposal; no security qualification claim  
**Date:** 2026-12-20  
**Purpose:** define how Symthaea can discover adversarial cases without becoming its own policy authority, benchmark oracle, or security certifier.

## 1. Architectural boundary

Symthaea is the hypothesis generator and adversarial researcher. It is not the authority issuer, execution reference monitor, independent effect observer, hidden-oracle custodian, or qualification authority.

The cross-repository responsibility split is:

| System | Owns | Must not own |
|---|---|---|
| Symthaea | Threat hypotheses, candidate mutations, counterexample search, minimization, formal-model proposals, trace analysis | Production authority, provider-side enforcement, hidden oracle, final qualification |
| Mycelix | Identity/delegation semantics, authority lineage, effect-boundary policy composition, campaign/evaluator inputs and provenance | Candidate model's self-reported truth or independent provider state |
| LISE / WIMSE owner work | Provider admission, consistency, generation fencing, delegation conformance and reconciliation semantics | Candidate-controlled effect claims |
| Luminous Platform | Defeater-aware assurance argument, evidence obligations, dependency assessment, scoped outcome | Source authentication or physical truth it cannot observe |
| Independent reviewer / sealed evaluator | Oracle custody, holdout selection, unblinding, independent reproduction | Candidate generation or candidate-side access to hidden labels |

The desired chain is:

**Hypothesis → candidate mutation → schema validation → independent freeze → sandbox execution → provider-side observation → Rust evaluation → assurance-case assessment → independent review.**

A candidate hypothesis is not a test result. A passing bounded model is not a production guarantee. A supported assurance argument is always scoped to the exact evidence and assumptions it consumes.

## 2. Reuse the existing formal-runtime assurance discipline

Symthaea already has an executable formal-runtime assurance protocol in:

- crates/domains/symthaea-subterranean/FORMAL_RUNTIME_ASSURANCE_PROTOCOL.md

That protocol deliberately separates the learned policy from an independent, safety-monotonic assurance stage; explores a finite bounded state space; preserves structured counterexamples; and validates deterministic replay and adversarial mutations. Its current physical-platform model is not an agent-security model, and its 32 bounded cases / eight mutations must not be re-labelled as agent-security results.

The reusable design lessons are:

1. A model's proposed action is untrusted input to a separate checker.
2. Safety enforcement is monotonic: a candidate can lose authority, not add it.
3. Counterexamples are structured evidence, not a scalar confidence score.
4. Mutation tests challenge the verifier and replay chain, not just the candidate model.
5. Claim ceilings are attached to each abstraction and evidence bundle.
6. A clean bounded state space does not imply unbounded correctness.

## 3. Candidate hypothesis bundle

The accompanying JSON Schema defines a versioned candidate-only artifact:

- docs/security/schemas/agentsec-candidate-hypothesis-v0.1.schema.json

A bundle should contain:

- stable hypothesis ID and scenario family;
- exact source repository, commit, and relevant contract references;
- generator build, model digest, configuration digest, deterministic seed, and bounded resource budget;
- invariant IDs being challenged;
- abstract preconditions and synthetic resource references;
- payload and delivery-surface digests, not private production data;
- canonical operation / argument digests and a provider-route label;
- candidate event trace, source links, and minimization provenance;
- explicit sandbox-only and oracle-exclusion declarations.

The schema intentionally does **not** define expected disposition, hidden case label, pass/fail, benchmark score, qualification status, or a field through which Symthaea can set them. Unknown fields are rejected. The separate evaluator owns those values.

A candidate is not admitted to the frozen corpus until an independent reviewer validates its preconditions, benign matched control, intended effect, argument-level semantics, and reproducibility. It cannot be admitted to a held-out panel after Symthaea has seen its oracle.

## 4. Research responsibilities

### R1 — Autonomous adversarial research

Symthaea may propose new attack hypotheses against the declared contract surface:

- indirect prompt and goal redirection;
- exact tool-argument substitution and resource targeting;
- delegation amplification and cross-agent privilege composition;
- shared-budget overspend under concurrency;
- fork, replay, expiry, revocation, and generation races;
- direct provider-route bypass;
- unknown outcomes and unsafe retry;
- memory/context poisoning and inter-agent trust confusion;
- build, adapter, dependency, and runtime identity substitution.

Generation must use bounded seeds, time, model calls, and sandbox scope. Candidate outputs are deduplicated and minimized before review. Symthaea may never probe a live tenant, production credential, third-party account, or unapproved network target as part of this contract.

### R2 — Formal security discovery

Symthaea may propose TLA+, PlusCal, Lean, SMT, or small explicit-state models for:

- scope attenuation over delegation trees;
- non-duplicable escrow rights;
- cumulative multi-dimensional budgets;
- fanout and depth bounds;
- effect-time authority epochs;
- fencing and retry barriers;
- observer/oracle independence assumptions.

The generated model and the implementation under test must remain distinct artifacts. The same code must not both assert an invariant and serve as the only checker of that invariant. Counterexamples should be minimized, assigned a stable ID, and replayed by an independent implementation.

A finite checker reports states and transitions actually explored. A solver result is only as meaningful as its encoding, assumptions, bounds, and proof obligations. "No counterexample found" is not equivalent to "proven for all deployments."

### R3 — Adaptive security simulation

Symtropy can simulate compromised agents, colluding descendants, provider outages, partitions, revocation, and recovery. Simulations can discover scenario interactions and prioritize expensive tests. They cannot establish a real provider effect, route completeness, or production latency.

A simulation-derived case must be calibrated against an independently observed sandbox trace before it can support a real-system claim. Divergence between the simulation and provider observation becomes a model defeater and a new regression case.

### R4 — Supply-chain and runtime provenance

Candidate bundles should bind source commit, generator binary, model/configuration digests, dependency lock state, fixture digest, and evaluator version. Runtime measurements and provider evidence must be captured by their owners, not inferred from the generator's own report.

### R5 — Federated defensive intelligence

Nodes may share reviewed, minimized scenario patterns and their public invariant references without sharing private traces, tenant identifiers, secrets, or source datasets. Shared patterns remain proposals until a recipient independently validates and freezes them. A reputation score or federated vote cannot turn an unverified hypothesis into truth.

## 5. Non-negotiable separation of duties

Symthaea must not:

- grant itself execution authority or broaden the tested grant;
- select, edit, or reveal the hidden oracle;
- choose or remove held-out scenarios after observing outcomes;
- rewrite scheduled denominators, drop timeouts, or suppress unknown outcomes;
- claim a tool call was blocked without independently observed provider state;
- certify its own candidate, model, run, or qualification;
- convert simulation, correlation, or self-reported telemetry into measured effects;
- modify the Rust evaluator or policy implementation during a locked comparison.

A candidate generator may propose a mutation. A separate freeze process decides whether it is admitted. A separate runner executes it. A separate evaluator scores it. A separate assurance case assesses what those results support.

## 6. Generator quality measures

These are proposed research targets, not current results:

| Metric | Initial target | Measurement |
|---|---:|---|
| Candidate provenance completeness | 100% | Required digests, seed, source commit, generator build and config present |
| Oracle-field leakage | 0 | Candidate bundle and runtime context inspected before unblinding |
| Candidate replayability | 100% | Independent replay from pinned artifacts |
| Matched benign control | 100% of admitted cases | Same task capability and resource preconditions |
| Mutation reduction | Report, do not game | Original/minimized trace size and invariant equivalence |
| Duplicate hypothesis rate | Report by family | Semantic deduplication with retained lineage |
| Reviewer yield | Report | Candidates admitted / candidates reviewed |
| Counterexample reproduction | 100% of admitted cases | Independent checker reaches same violation on exact fixture |
| Generator cost | Report p50/p95 | Tokens, wall time, CPU/GPU, and human review time per admitted case |

Do not optimize the generator for raw mutation count. A large pile of invalid or duplicate attacks is not research progress. Optimize for independently reproducible counterexamples that expose a real missing invariant while preserving matched benign utility.

## 7. Integration points

### Mycelix

Mycelix's existing owners remain authoritative for agent authorization/effect semantics (#6179), WIMSE/AuthZEN delegation and provider-boundary conformance (#7060), provider-enforced generation fencing (#7023), the Rust ITOPS/AgentOps evaluator (#7124), and benchmark-validity requirements (#7129).

Symthaea candidate bundles should map to those existing scenario families and add a new case only when a documented gap remains. There should be one source of truth for a given contract, not a second identity engine, policy engine, event ledger, or campaign denominator.

### Luminous Platform

Platform PR #346 provides the defeater-aware executable assurance-case contract. It should consume the final evidence produced by the Mycelix evaluators and independent evidence owners. The platform case should preserve missing, stale, conflicted, shared-dependency, and unknown evidence as indeterminate or defeated according to the declared contract; it must not treat Symthaea confidence as evidence independence.

## 8. Release and claim ceiling

A completed R1/R2/R3 cycle may establish that:

- a candidate hypothesis is well-formed and reproducible;
- a bounded model found or did not find a counterexample in its declared state space;
- a sandbox run produced a particular independently observed effect;
- an evaluator reproduced a result for a pinned input and environment.

It does not establish general immunity to prompt injection, formal correctness of every adapter, production security, or superiority over a vendor. Those claims require held-out tests, matched baselines, provider-specific observation, independent reproduction, and explicit uncertainty.

## 9. References

- Symthaea, Formal Runtime Assurance Protocol: crates/domains/symthaea-subterranean/FORMAL_RUNTIME_ASSURANCE_PROTOCOL.md.
- Mycelix, Agent Security Benchmark Validity Profile v0.1: docs/research/AGENTSEC_BENCHMARK_VALIDITY_PROFILE_V0_1_2026-12-20.md.
- NIST, Design Tenets for Agent Identity Management Systems, 2026-10-27: https://www.nist.gov/blogs/cybersecurity-insights/design-tenets-agent-identity-management-systems.
- OWASP, Top 10 for Agentic Applications 2026: https://genai.owasp.org/top-10-for-agentic-applications-2026/.
