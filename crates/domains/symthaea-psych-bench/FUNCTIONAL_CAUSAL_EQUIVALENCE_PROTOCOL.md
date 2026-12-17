# Functional–Causal Equivalence Protocol (FCEP-001)

**Status:** research protocol proposal; not an empirical result or a consciousness test.  
**Owner:** symthaea-psych-bench  
**Branch:** research/functional-causal-equivalence-001  
**Base:** aeca088ea69ec4daf3fe372ba275c09cbcc33d89

## 1. Research question

When do two cognitive systems implement the same *task-relevant causal organization* despite differences in substrate, internal representation, or implementation?

This protocol replaces vague "consciousness survives transfer" language with a narrower, testable ladder:

1. **Behavioral equivalence:** systems satisfy the same preregistered input/output requirements on a declared task distribution.
2. **Counterfactual functional equivalence:** systems exhibit equivalent response changes under matched, well-defined interventions.
3. **Mechanistic correspondence:** independently measured internal variables and causal dependencies map between systems under a declared abstraction.
4. **Phenomenal identity/equivalence:** not operationalized here; no result at levels 1–3 establishes subjective experience, its continuity, or welfare.

The central claim is therefore about a bounded task family and intervention set, not identity of experience or universal equivalence.

## 2. Why this is a paradigm shift

Most architecture comparisons ask whether a system has a named component (workspace, recurrence, self-model, integration) or whether it achieves a high task score. FCEP asks whether the system's *causal response profile* is preserved when relevant components are perturbed, rescued, or replaced.

This supports substrate-neutral comparison without assuming that biological and artificial implementations share identical internal parts. It also makes "same behavior for the tested tasks" distinct from "same causal organization."

## 3. Experimental unit and preregistration

The independent unit is an independently generated environment/episode or independently sampled participant, as appropriate—not a timestep, token, trial, or repeated seed nested inside one environment.

Before confirmatory execution, freeze and digest:

- system identities, exact source commits, model/configuration and toolchain;
- task-family distribution, support and exclusions;
- input/episode generator and independent seed namespaces;
- intervention definitions, target, dose/intensity, timing and expected reach;
- matched sham and positive-control interventions;
- rescue/reversal condition where meaningful;
- primary outcomes, SESOI/equivalence margins, multiplicity policy and stopping rule;
- analysis code/version, missingness policy and null-result retention;
- resource budget and evaluation timeouts.

Post-unblinding changes become append-only amendments and downgrade the affected result to exploratory.

## 4. Required arms

For each target mechanism and task family, include:

| Arm | Purpose |
|---|---|
| Baseline | Unperturbed reference |
| Target intervention | Perturb the nominated mechanism |
| Matched sham | Control handling, timing and generic disruption |
| Positive control | Demonstrate assay sensitivity to a known relevant disruption |
| Rescue | Restore function through a declared pathway, where feasible |
| Dose series | Establish graded response and identify saturation |
| Off-target control | Test specificity against a non-target component |
| Held-out mechanism | Test whether the model can reject an unregistered causal explanation |

A missing required arm yields **INDETERMINATE**, not a pass.

## 5. Estimands and metrics

Keep the following outcomes separate; do not collapse them into a weighted "consciousness score."

- Task utility and error profile.
- Calibration and selective risk (risk–coverage curve).
- Adaptation/recovery after perturbation.
- Counterfactual response vector across preregistered outcomes.
- Intervention specificity relative to sham/off-target controls.
- Rescue fraction and residual deficit.
- Cross-environment and cross-subject transport.
- Compute, memory, latency and energy/resource use.
- Mechanistic mapping error and identifiability, only where internal variables are independently observable.

For outcome vector Y and intervention a, define the system-specific causal contrast:

  Delta_s(a) = E[Y | do(a), s] - E[Y | do(sham), s]

The primary comparison is the difference between systems' intervention contrasts:

  D(a) = Delta_A(a) - Delta_B(a)

For scalar outcomes, preregister a scientifically justified smallest effect size of interest (SESOI) and use a formal equivalence procedure (e.g. two one-sided tests with confidence interval fully inside [-SESOI,+SESOI]). A non-significant difference is **not** evidence of equivalence.

For multivariate outcomes, preregister scaling and a joint distance/statistic with a validated uncertainty procedure; report every component as well. Do not select dimensions after seeing results.

## 6. Decision states

- **EQUIVALENT_WITHIN_SCOPE:** all primary behavioral and counterfactual equivalence criteria pass; controls and provenance are valid; no critical family fails.
- **BEHAVIORALLY_EQUIVALENT_ONLY:** behavioral criteria pass, but causal/intervention criteria do not or were not tested.
- **NON_EQUIVALENT:** at least one preregistered primary contrast is outside the equivalence region with adequate precision.
- **INDETERMINATE:** insufficient precision, missing controls, protocol deviation, unknown provenance, or invalid intervention.
- **MODEL_INADEQUATE:** all registered candidate explanations fail predictive adequacy or a held-out mechanism defeats the registered model set.

No state licenses a phenomenal-consciousness claim.

## 7. Threats to validity and mandatory controls

### Intervention validity
An intervention must change the declared target while preserving unrelated state as far as the design permits. Record intervention reach, off-target effects, state displacement and support. Out-of-distribution interventions are exploratory unless independently validated.

### Pseudoreplication
Resample at the highest independent sampling unit. Nested trials, timesteps, repeated prompts and random seeds do not create independent participants/environments.

### Leakage
Hold out complete task templates, environment generators, stimulus identities, participants and sites as relevant. Group all views/conditions derived from one identity into the same fold. Audit pretraining exposure; unknown overlap is not verified disjointness.

### Baseline adequacy
Compare against simple feed-forward, recurrent, linear, nuisance-only and specialist models. Match training data, candidate sets, compute budgets and adaptation access. Include always-abstain and majority/null baselines where relevant.

### Multiplicity and researcher degrees of freedom
One declared primary family; control family-wise error or false discovery rate for secondary families. Publish all registered outcomes and deviations.

### Measurement invariance
Do not assume a metric means the same thing across substrates. Validate measurement models separately; report non-invariant indicators rather than forcing a shared latent score.

### Self-report
Verbal reports and confidence are behavioral measurements, not direct access to phenomenal experience. They must not be treated as ground truth for subjective experience.

## 8. Benchmark tracks

1. **FCEP-BEH:** held-out behavioral equivalence.
2. **FCEP-CF:** counterfactual response-profile equivalence.
3. **FCEP-MECH:** causal abstraction/mechanistic correspondence.
4. **FCEP-ROBUST:** transfer across participants, sites, tasks and perturbation strengths.
5. **FCEP-RESOURCE:** Pareto comparison of quality, latency, memory and compute.

Publish separate leaderboards. No composite score may allow a high behavioral score to compensate for failed causal specificity or invalid provenance.

## 9. Proposed promotion targets (not achieved results)

- False-equivalence rate: ≤1% on a preregistered adversarial negative suite, with confidence bounds reported.
- False-non-equivalence rate: ≤5% on positive equivalence controls.
- Calibration: report Brier score, log loss and calibration slope; do not impose one universal threshold before the target distribution is defined.
- Coverage: at least 80% of eligible cases for any selective-prediction claim, alongside risk at that coverage.
- Replication: same directional and equivalence classification on at least two independently generated environment suites and one external implementation.
- Resource comparison: report full Pareto frontier; no claim of superiority without matched budgets and uncertainty.

These are proposed engineering targets. They are not validated field standards.

## 10. First executable study: recurrent-memory causal equivalence

Use two independently implemented agents with matched task interfaces:

- A: production CfC recurrent agent.
- B: a simpler recurrent control and a feed-forward control.
- Task: hidden-state sequence prediction with a history-dependent policy decision.
- Baseline: preserve state across a common probe.
- Target intervention: reset recurrent state immediately before the common probe.
- Sham: reset an unrelated cache or apply a timing-matched no-op.
- Positive control: replace the history with a contradictory sequence.
- Rescue: restore the pre-reset recurrent state from a sealed snapshot, if the implementation permits exact restoration.

Primary outcomes: next-state log loss, action selection, calibration and recovery after intervention. The same probe must be byte-identical across history arms. Online learning must be disabled or separately measured. Weights, current input and environment must remain fixed in the state-reset contrast.

This study extends the existing RPT-1 history-sensitive CfC component test. It must not duplicate or silently replace PR #1956; first reconcile the exact test implementation and add only the downstream task-level functional test that is absent.

## 11. Relation to existing work

- Butlin evidence constitution / evidence-tier boundaries: preserve; FCEP is a protocol layer, not a new authority system.
- Typed experiment protocol (PR #1904): reuse its baseline/target/sham/positive-control/rescue roles.
- RPT-1 history-sensitive recurrence (PR #1956): reuse the component-level theorem; add downstream functional necessity and rescue.
- GWT-3 exact broadcast delivery (PR #1989): distinguish delivery from recipient state/behavior change.
- Research protocol crate (PR #158): reuse frozen protocol, amendment, run binding and null retention.
- SYM-ARCH-002A (PR #57): reuse independent environment units, paired uncertainty, SESOI discipline and claim ledger.

Do not create a second support-tier ontology, a new weighted-cosine × Phi score, or a "substrate-transfer consciousness survival" claim.

## 12. Evidence and claim ceiling

A passing software test establishes only that the implementation behaves as specified on the tested fixtures. A synthetic experiment validates benchmark logic, not a biological theory. Human-data analysis requires data authorization and cohort-specific protocol. Clinical data must remain outside treatment/diagnostic decision pathways.

The strongest permitted conclusion from this protocol is bounded functional or causal equivalence for the registered tasks, interventions, populations and conditions. It does not establish that two systems have the same subjective experience, that either is conscious, or that consciousness transfers between them.
