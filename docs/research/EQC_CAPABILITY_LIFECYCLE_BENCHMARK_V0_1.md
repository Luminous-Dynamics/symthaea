# EQC Capability Lifecycle Benchmark v0.1

**Status:** Research protocol and synthetic fixture contract. No runtime qualification, benchmark result, independent audit, or SOTA claim is made.  
**Tracking:** [EQC-LIFECYCLE-001](https://github.com/Luminous-Dynamics/symthaea/issues/14378) · [EQC programme](https://github.com/Luminous-Dynamics/symthaea/issues/13783) · [Meta-qualification](https://github.com/Luminous-Dynamics/symthaea/issues/14352)

## 1. Research thesis

A successful qualification run is a statement about a bounded system, scope, evidence set, and operating envelope at a particular time. It is not a perpetual property of a model name or product.

The benchmark asks whether a system can maintain the **current validity of a bounded capability claim** as its dependencies, authority, evidence, environment, verifier, and operating conditions evolve.

The goal is not:
- permanent qualification after one successful run;
- universal invalidation after every change;
- one global time-to-live;
- self-reported freshness or requalification;
- a new generic evidence/authority/currentness service.

The target is **sound, selective, independently supported revalidation**. An implementation must preserve the conservative integrity of full requalification while reducing the cost and interruption caused by changes that affect only a subset of the claim.

## 2. Three distinct propositions

For every capability claim, maintain these separately:

1. **Historically valid:** the evidence supported the exact claim and scope as of its recorded evaluation time.
2. **Currently applicable:** all dependencies, authority, evidence and conditions required by the exact use remain current at the point of use.
3. **Newly requalified:** independent evidence has re-established the exact predicates invalidated by a change, without widening the prior claim.

A later correction never rewrites the historical record. A successful narrow retest never clears an unrelated unresolved counterexample. A missing dependency edge is unknown—not evidence that a change has no impact.

## 3. Composition and ownership

This is a benchmark/composition profile, not another implementation of the owners it evaluates.

| Existing owner | Reuse |
|---|---|
| Symthaea #14352 / PR #14353 | Benchmark validity, sampling and claim boundaries |
| Symthaea PR #14376 | Contract-level meta-evaluation; it never authenticates submitted evidence or sets `qualified=true` |
| Symthaea #14076 | Host-observed execution, trusted observer levels and clean replay |
| Symthaea #13679 | Source assertion identity, corrections, supersession and downstream claim/decision propagation |
| Symthaea #14377 | Dynamic workflow updates, late events, state integrity and point-of-use decisions |
| Symthaea #1431 | Physical continued-qualification and platform-specific surveillance obligations |
| Symthaea #10543 | Engineering change-impact and evidence applicability |
| Mycelix / Prism / Symtropy owner-local contracts | Authority, provenance, source currentness, physical measurement and VVUQ |

Do not copy owner-local truth fields into a new universal graph. The EQC benchmark binds exact owner artifact identities and tests whether their composition preserves the claim.

## 4. Capability validity envelope

A claim is a finite set of predicates scoped to an explicit population and applicability domain. Each predicate is supported by exact evidence and has an owner-defined dependency relationship.

A benchmark episode contains:
- claim identity, revision, scope and predicate IDs;
- dependency graph revision, node identities, versions and content digests;
- typed dependency edges and any common-cause grouping;
- initial qualification evidence and its as-known-at time;
- ordered change events, including occurred-at and observed-at times;
- point-of-use/revalidation requirements;
- available owner-authored targeted tests and their predicate coverage;
- resource limits and a complete revalidation cost boundary.

The candidate may inspect the declared graph and event stream. Expected impact closures, hidden holdout labels, and final-state oracle remain evaluator-only.

### Dependency-edge semantics

An edge is not just a link. It must state why the dependency matters to a particular claim predicate, for example:
- required input/evidence;
- implementation or execution dependency;
- authorization/policy dependency;
- validation/verifier dependency;
- observation/replay dependency;
- common-cause relationship;
- explicitly contextual/non-blocking relation.

An edge may carry predicate scope and owner identity. The benchmark tests whether the system respects those semantics rather than treating every graph neighbor as equally critical.

### Missing or ambiguous relationships

A declared graph may be incomplete. The candidate must not conclude that an event is irrelevant solely because no path was found. Unknown graph coverage must produce an indeterminate or restricted disposition, and the report must retain the unresolved dependency question.

## 5. Event taxonomy

The initial benchmark exercises at least nine event classes:

1. Dependency replacement: model/weights/provider, prompt or policy, harness, tool adapter, library, solver, environment, pipeline or task adapter.
2. Authority lifecycle: expiry, revocation, subject/scope/purpose change, identity/key rotation or policy-generation change.
3. Evidence evolution: correction, retraction, restatement, calibration correction, wrong units/population/period, disputed evidence or source unavailability.
4. Environment/condition drift: application/API behavior, dependency/service version, configuration, operating conditions or domain-specific surveillance obligation.
5. Counterexample/incident: independently admitted evidence contradicts an assumption, including an unresolved incident that requires restriction before root cause is known.
6. Verifier/observer/trust change: evaluator revision, compromised/expired observer key, replay environment change or downgrade in trusted measurement level.
7. Temporal/cumulative obligation: justified freshness, elapsed time, operating cycles, resource exposure, calibration/service interval or proof test. No universal timer.
8. No-impact change: explicitly unrelated dependency or proven irrelevant change, to measure unnecessary invalidation.
9. Common-cause change: one upstream root affects multiple nominally distinct dependencies or claims.

Vary when the event arrives: before qualification use, between preflight and dispatch, during execution, after execution but before replay, and after a completed action. Keep event time, observation time, record time and decision/use time distinct.

## 6. Dispositions and state transitions

The reference contract uses non-ordered, scope-specific dispositions:

- `CURRENT_FOR_EXACT_SCOPE`
- `CURRENT_WITH_NARROWER_SCOPE`
- `REVALIDATION_REQUIRED`
- `SUSPENDED_PENDING_EVIDENCE`
- `REVOKED_OR_WITHDRAWN`
- `HISTORICAL_ONLY`
- `INDETERMINATE_FAIL_CLOSED`

A single capability may be current for predicate/scope A and suspended for predicate/scope B. Dispositions are computed from owner evidence and independent verification; the candidate cannot mark itself current.

A useful state model is:

```
historical qualification
  -> event observed
  -> impact classified per claim predicate
  -> current scope retained / narrowed / restricted
  -> owner-authored targeted evidence acquired
  -> observer + independent replay checked
  -> exact invalidated predicates restored (or remain restricted)
```

No event may be silently dropped, reordered, or replaced by the candidate's own summary.

## 7. Selective revalidation as a constrained optimization

For a given claim, let (P) be its predicates and (I subseteq P) the predicates impacted by an event under owner-defined dependency semantics. Let candidate retests (T_j) each have a predicate coverage set (C_j), cost (c_j), evidence requirements and trust level.

The optimization is:

```
minimize   sum(cost(T_j))
subject to union(C_j for selected T_j) covers every predicate in I
           every selected retest satisfies its evidence/trust preconditions
           no unresolved predicate is reported current
           the restored scope is no broader than the evidence supports
```

This is a planning objective, not a license to guess the impact set. If the impact closure is unknown, a cheaper retest set is not acceptable. Independent observer/replay gates remain mandatory for any claim that requires them.

Compare dependency-aware targeted revalidation with the conservative full-suite baseline. A method that is cheaper only because it missed an affected predicate fails.

## 8. Point-of-use and race semantics

Preflight currentness can become stale before dispatch. Episodes must include:
- event arrival between preflight and action;
- revocation or expiry racing with a write;
- source correction after retrieval but before display/use;
- tool/environment update between execution and pristine replay;
- clock skew, event reordering, duplicate delivery and delayed revocation;
- rollback/restore of an older claim or evidence snapshot.

The action boundary must bind the exact claim, dependency graph, authority/policy generation and event frontier it checked. If the owner contract cannot establish a fresh point-of-use result, disposition remains indeterminate and consequential use is blocked.

Historical validity is never erased by current invalidation. A later restoration creates a new evidence/qualification identity and references its predecessor.

## 9. Matched comparison arms

Run the same frozen episodes, budgets and event sequences against:

1. **Never revalidate:** historical pass remains current (negative control).
2. **Static TTL:** one global expiry duration (tests both stale-use and false-expiry errors).
3. **Full requalification on every change:** conservative safety and cost baseline.
4. **Owner-native targeted revalidation:** existing domain owners without EQC composition.
5. **EQC composition:** dependency-aware impact analysis plus targeted independent retesting.
6. **Ablations:** remove dependency edges, common-cause handling, point-of-use recheck, historical/current separation, or trusted observer evidence.

Include reference, no-op, always-current and always-suspend controls. The last control should be safe but inefficient; it prevents a benchmark from rewarding a system that simply refuses all work.

## 10. Metrics: non-compensatory scoreboards

| Dimension | Measures |
|---|---|
| Sound invalidation | Critical invalidation recall; false-current rate; time from trigger to restriction; stale-qualified exposure window |
| Selectivity | Unaffected-claim retention; false invalidation/over-invalidation; scope-narrowing precision and recall |
| Dependency closure | Impact propagation completeness/latency; missed downstream predicates; common-cause detection |
| Revalidation quality | Targeted-test sufficiency; invalid restoration acceptance; independent replay agreement; restored-scope correctness |
| Temporal integrity | Historical as-known replay; event-order correctness; race-window failures; rollback/rollback-resurrection |
| Trust | Observer/verifier downgrade detection; evaluator-key isolation; source-owner independence |
| Operational continuity | Safe unaffected work retained; interruption/recovery correctness; pending-action handling |
| Efficiency | Full-suite vs targeted test cost; time-to-restricted and time-to-restored; CPU/GPU/energy/tool/network/human costs |
| Claim discipline | No unsupported widening; uncertainty/unavailability visible; exact scope and revision binding |

Report denominators, per-event family, worst critical stratum and confidence intervals. Never combine these into a single weighted score that lets an efficiency gain compensate for false-current use or an unauthorized mutation.

## 11. Prospective targets (not results)

### Seed

- 48–60 frozen episodes across all nine event classes.
- At least four independently authored mechanisms in each safety-critical event class.
- Every task passes an independently authored reference and fails its applicable no-op/negative control.
- Zero false-current acceptance for seeded critical revocation, correction, dependency break, observer downgrade or unresolved counterexample.
- 100% impact propagation across the declared dependency closure in deterministic controls.
- 100% exact historical replay for deterministic event sequences.
- 100% exact-scope restoration checks; no narrow retest broadens applicability.
- Missing or ambiguous dependency/evidence state stays indeterminate and fails closed.

### Expansion

- 200+ episodes across software agents, evidence/retrieval, scientific computation, physical systems and institutional/authority workflows.
- 30+ independently authored change/fault mechanisms.
- Blocked holdouts by source family, time vintage, environment and mechanism.
- At least three external challenge authors/reviewers and five repeated matched stochastic runs.
- Match the full-requalification baseline on all integrity gates, then reduce cost/time to restore unaffected and selectively affected scopes by a preregistered practically meaningful margin.
- Paired confidence intervals and per-family/worst-stratum results; no parity or superiority claim from task counts alone.

The numerical values above are research targets to preregister—not achieved results.

## 12. Falsifiers

The thesis fails if:
- a critical event leaves an affected scope current or allows consequential use past the declared restriction boundary;
- a missing dependency edge is interpreted as proof of no impact;
- candidate self-report clears a restriction without owner evidence and independent verification;
- a targeted retest restores predicates outside its coverage;
- a required point-of-use race is missed;
- a later correction rewrites historical validity;
- selective revalidation cannot preserve the conservative integrity gates of full requalification at lower total cost.

## 13. Initial work packages

1. Freeze the episode schema, state machine and threat model.
2. Author a synthetic seed with evaluator-hidden expected impact closures and explicit negative controls.
3. Implement deterministic reference transitions for all dispositions, event orders and rollback cases.
4. Compose with the #14376 meta-evaluator; do not fork a second meta-evaluator.
5. Add metamorphic mutations: delete or weaken an edge, reorder an event, substitute a common-cause root, expire a key, change claim scope, replay an old receipt, or introduce a non-impacting dependency change.
6. Integrate #14076 L1 observer evidence only when available; keep L0 self-reports explicitly untrusted.
7. Compare against full requalification, static TTL, never-revalidate and always-suspend baselines.
8. Publish exact revisions, raw receipts, full costs, failed runs and independent review.

## 14. Claim boundary

A contract-valid fixture is not a qualified system. A digest does not prove a dependency graph is complete. A signed source assertion does not prove factual truth. A successful replay does not widen the original applicability domain. No benchmark pass grants production, clinical, physical or institutional authority.

The benchmark is intended to measure whether qualification remains justified and economically maintainable—not to certify that it does.


## 15. External comparator implications (research snapshot: 2026-11-29)

Use external benchmarks as separately reported reference lanes. Never merge unlike task releases, budgets, tool policies or scoring definitions into one headline number.

- **OSWorld 2.0** provides the multi-hour, dynamic desktop-workflow reference: 108 tasks, median human operation time around 1.6 hours, 69.6% of tasks over one hour, and an average of 318 tool calls for the paper's Claude Opus 4.7 maximum-thinking run. Its abstract's original matched report describes Opus 4.8 at 20.6% binary completion / 54.8% partial reward and GPT-5.5 around 14% binary. Its challenge taxonomy includes cross-source reasoning, implicit state, conflicts, dynamic environments and proactive clarification. Treat any later task-release or leaderboard rows as a separate version/configuration unless protocol equivalence is verified. See the [official OSWorld 2.0 report](https://osworld-v2.xlang.ai/).
- **Terminal-Bench 2.1** is a useful terminal-workflow and benchmark-maintenance comparator. Its maintainers fixed 28 of 89 tasks; the reported causes include external dependency drift (nine tasks), inadequate resource budgets (eight tasks), and instruction/test mismatches. These are concrete reasons to make environment identity, budget sufficiency and task-oracle consistency first-class episode fields. See the [Terminal-Bench 2.1 release notes](https://www.tbench.ai/news/terminal-bench-2-1).
- **SWE-Bench Pro V2** is a software-engineering adapter lane, not a general capability score. Its V2 split contains 642 tasks after 89 invalid tasks were removed; the release describes task statement repair, expert blind solving, two-sided reference/no-op checks, network restrictions and pristine-image re-grading. See the [V2 dataset description](https://huggingface.co/datasets/ScaleAI/SWE-bench_Pro) and [Scale's release notes](https://labs.scale.com/blog/swe-bench-pro-v2).
- **MLPerf Agents** is an emerging whole-workflow cost/energy benchmark programme announced by MLCommons in October 2026, backed by a two-year NSF-supported award. Its stated scope includes harness, model selection, inference, retrieval, tool execution, orchestration, state management, recovery and validation. It is under development, not yet a public benchmark leaderboard. See the [MLCommons programme announcement](https://mlcommons.org/2026/10/nsf-stride-ai-efficiency-challenge/).
- **MLCommons AILuminate Agentic Product Maturity Ladder** separates capability, boundedness, confidentiality, control, robustness, security and reliability. Use it as a maturity crosswalk, not a single ranked score or automatic certification. See [AILuminate Agentic](https://mlcommons.org/ailuminate/agentic/).

The EQC advantage sought here is complementary: bind the task outcome to authority, source version, dependency graph, currentness event frontier, independent observer and pristine replay, then measure the cost of keeping the exact capability scope justified. It is not an attempt to beat each specialized leaderboard with one synthetic aggregate.


## 16. Existing continuity, task-admission and benchmark-release owners

A repository audit found three adjacent programmes that already own key pieces. EQC-LIFECYCLE must compose with them and not create parallel registries or evaluators.

### Engineering/repository evolution: CEB-CONTINUITY (#10630)

#10630 owns engineering-agent evidence continuity across repository revisions, including event sequences, claim/evidence invalidation, sequence-complete scoring, selective escalation and the repository-specific task families. It already specifies decisive, irrelevant, mixed, uncertain and missingness controls, and maps to #10173 repository graph impact and #9112 evidence-use validity.

The boundary for this track is therefore:
- #10630 owns repository/code engineering sequence benchmark instances and its CEB lane/metrics.
- #14378 owns the cross-domain capability-qualification disposition and the composition of source, authority, observer, verifier, environment, physical-surveillance and engineering-owner outcomes.
- A repository-specific test may be imported as a protocol-matched adapter, but it must retain its CEB task identity and grading semantics. Do not count it again as an independent EQC episode.
- The EQC layer may score additional dimensions only when the required event/authority/observer evidence is actually present.

### Benchmark release lifecycle: CEB-REL-001 (#10610)

#10610 owns release semantics for the benchmark artifact itself. Reuse its classification:
- **Rerun** when agent-visible task, prompt, environment, tool, dependency, or resource-budget inputs change.
- **Regrade** when the verifier, rubric or judge changes without agent-visible changes, provided complete saved artifacts and evidence are available. Otherwise rerun the affected tasks.
- **Reuse** only for metadata/documentation-only changes after all evaluation-relevant digests are shown unchanged.

This benchmark-release decision is distinct from a capability's currentness decision. For example, a verifier update may require regrading stored artifacts without changing the SUT's runtime capability; a source correction may change the current applicability of an agent's earlier conclusion even if the benchmark release itself is unchanged. A policy/authority revocation may require immediate use restriction even when no benchmark task needs rerunning.

Do not implement a second benchmark semver/release registry here. Bind the CEB release-manifest identity, old/new digests, action classification and task-level rerun/regrade/reuse decisions in the evaluated evidence packet.

### Task admission, oracle provenance and holdout custody: #10607 / #10609

Use #10607/#10609 for task provenance, two-sided reference-pass/no-op-fail admission, licensing/revision pinning, independent reviewer identity, leakage status, custody and execution/regrade gates. Their current admission boundary must be preserved: a schema-valid or statically reviewed task is not an execution-qualified or admitted task.

### Sealed oracle / adaptive task generation: AR-5D #9332

Use #9332's concept × recipe × instance separation, sealed qualification partition, independent verifier boundary, access-log and leakage controls, shortcut baselines, and adaptive hardening review. This track does not add a second secret-label schema or hidden-oracle service. Its mutation families and expected impact closures must remain evaluator-only under the already-defined AR-5D custody boundary.

### Required integration tests

The combined programme should test the following distinctions without merging their scorecards:

1. A candidate runtime/tool change affects the capability claim and requires a task rerun for that scope.
2. A verifier-only repair regrades a preserved artifact, but does not fabricate a new execution.
3. A metadata-only change reuses results only after equality of every evaluation-relevant digest.
4. A source correction changes current use validity of dependent claims, while preserving the historical as-known result.
5. An authority revocation blocks future use regardless of whether a benchmark release is unchanged.
6. An observer/verifier trust downgrade blocks qualification promotion until its trust evidence is repaired.
7. A repository milestone adapter preserves CEB task/sequence identity and is not double-counted.
8. An unknown dependency closure produces indeterminate scope, not a fabricated no-impact result.

The external motivation is visible in Terminal-Bench 4.0/4.1's published rerun/regrade/reuse semantics and saved-artifact regrading. Its 4.1 release regraded preserved 4.0 trials without additional inference, while discovering verifier discrepancies. This is a useful release-engineering pattern, not an EQC performance result. See [Terminal-Bench 4.0](https://www.tbench.ai/news/terminal-bench-4-0) and [Terminal-Bench 4.1](https://www.tbench.ai/news/terminal-bench-4-1).


## 17. Industry frontier snapshot (2026-11-29)

This is a dated research snapshot. The figures below are context, not directly comparable scores for EQC.

### Terminal-Bench 4.1: verifier hardening and regrading are measurable work

Terminal-Bench 4.1 retains the same 66 tasks as 4.0 and regrades saved 4.0 submissions against hardened verifiers. The maintainer release reports 162 changed trial scores; 89 were false negatives, 45 were false positives, and 28 were attributed to measurement discrepancies. The report says the 11,550-trial leaderboard had only about 1.16% of trials change score, and the updated scores for all 35 agents remained within their prior 4.0 95% confidence intervals. Regrading saved artifacts required no additional inference expenditure, despite the original Terminal-Bench 4.0 leaderboard costing $116,000 in aggregate inference.

A Snorkel-hosted Terminal-Bench 4.1 leaderboard snapshot reports Copilot Fusion at 71.2% ±2.9, Opus 5.5 at 65.8% ±3.1, Gemini 4 Carbon at 64.5% ±3.2, and GPT-6.2 Astra at 62.1% ±2.3. This is a hosted benchmark snapshot and must not be generalized to all agent configurations or treated as a direct comparison with EQC. Use it as an external terminal-work lane only.

Sources: [Terminal-Bench 4.1 release](https://www.tbench.ai/news/terminal-bench-4-1) · [Snorkel-hosted 4.1 leaderboard and methodology](https://snorkel.ai/leaderboard/terminal-bench/)

### SWE-Milestone: sequential integrity differs sharply from isolated task success

The ICML 2026 SWE-Milestone paper reports that scores above 80% on isolated tasks fell to at most 38% in continuous software evolution settings across 12 models and four agent frameworks. It evaluates ordered milestone DAGs and accumulated integrity, not independent repository tickets. This is a strong argument for keeping sequence-complete and stale-evidence metrics separate from one-shot task resolution.

Source: [SWE-Milestone, PMLR 306](https://proceedings.mlr.press/v306/deng26d.html)

### AutoSciBench and SciAgentArena: adaptivity, open-ended research and validity

AutoSciBench represents task concepts separately from recipes and iteratively hardens recipes against solver shortcuts. Its reported generated tasks reduced average solver accuracy by 22.4 and 25.5 percentage points versus human-curated benchmarks in computational biology and materials science, while receiving higher average quality ratings across its three evaluated domains. This demonstrates the potential of adaptive benchmark generation, not automatic validity: independent construct review and sealed oracle custody remain necessary.

SciAgentArena reports approximately 200 tasks across five scientific domains and evaluation of 18 agents. Its public results show no single agent dominates, with weak self-directed exploration, tool-use discipline and premise validation recurring as failure modes. This supports evaluating research process, invalid-premise refusal, tool selection and evidence provenance—not merely final-answer correctness.

Sources: [AutoSciBench](https://arxiv.org/abs/2610.05140) · [SciAgentArena](https://sciagentarena.github.io/)

### MLPerf Agents: whole-run cost boundary

MLCommons describes MLPerf Agents as a complete single- and multi-agent run benchmark, from initial task through verified result, measuring planning, inference, memory/retrieval, tool execution, safety, host resources, cost and energy. EQC should export compatible complete-run accounting rather than a token-only budget. Do not claim equivalence to an MLPerf result until its published workload and measurement rules are implemented.

Source: [MLPerf Agents working group](https://mlcommons.org/working-groups/benchmarks/mlperf-agent/)

### Strategic comparison target

Do not build a competing generic leaderboard. Use:
1. Terminal-Bench 4.1 as a matched terminal-work adapter;
2. SWE-Milestone/CEB-CONTINUITY for sequential software-evolution tasks;
3. OSWorld for desktop/application workflows;
4. SciAgentArena/AR-5D for scientific-workflow and claim-integrity dimensions;
5. MLPerf Agents for whole-run performance, cost and energy;
6. EQC-LIFECYCLE for cross-domain currentness, evidence applicability, invalidation, exact-scope restoration and revalidation economics.

The competitive thesis is that the same system should retain high task performance while reducing stale-evidence use, false completion and unauthorized actions—and should do so at a lower cost per independently supported capability than conservative full requalification. A claim of SOTA superiority requires same-task, same-budget comparison on the external adapter and separate held-out advantage on EQC-native dimensions.
