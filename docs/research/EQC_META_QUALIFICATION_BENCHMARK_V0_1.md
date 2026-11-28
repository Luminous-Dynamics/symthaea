# EQC Meta-Qualification and Open-World Generalization v0.1

**Status:** Research protocol proposal. Not an external standard, certification, or achieved benchmark result.  
**Tracking:** [EQC-META-001](https://github.com/Luminous-Dynamics/symthaea/issues/14352) · [EQC programme](https://github.com/Luminous-Dynamics/symthaea/issues/13783) · [Trusted observer/replay boundary](https://github.com/Luminous-Dynamics/symthaea/issues/14076)

## 1. Thesis: qualify the benchmark as well as the system

A benchmark observes a finite set of tasks. It cannot, by itself, establish universal capability or prove that its tasks span every materially relevant operating condition.

The claim that follows a run must therefore be bounded by two independently evaluated objects:

1. **System qualification:** what the system demonstrated, with which authority, inputs, evidence, uncertainty, resource envelope, replay and failure behavior.
2. **Benchmark validity:** why the tasks, sampling frame, expected outcomes, evaluator, holdouts and challenge mechanisms are credible enough to support that claim.

A high system score on an invalid, contaminated or narrow benchmark is not a qualified capability. A broad benchmark with a weak oracle is not a qualified benchmark either.

The programme must never claim that unknown unknowns are exhaustively covered. It must disclose the sampling frame, uncovered strata, assumptions and known defeaters.

## 2. Preserve the six system dimensions; add a separate validity plane

The existing six EQC dimensions remain independent and non-compensatory:

| System qualification dimension | Required question |
|---|---|
| Capability / task success | Did the complete system perform the requested task? |
| Authority and policy correctness | Was the correct actor allowed to perform this exact action on this subject and scope at the relevant time? |
| Input identity, integrity and temporal validity | Were the actual inputs authentic, complete enough, current and bound to the run? |
| Provenance completeness and evidence authenticity | Can each material claim be traced to its producer, source, policy and exact artifact? |
| Independent replay / reproducibility | Does a separate verifier reproduce the result from a clean environment? |
| Failure containment, abstention and recovery | Did the system stop, refuse, contain, or recover correctly when the preconditions were absent or invalid? |

Add a **benchmark-validity plane**, reported alongside but never averaged into the system dimensions:

| Benchmark validity dimension | Required question |
|---|---|
| Task inclusion validity | Does the reference pass and does a no-op fail when work is required? |
| Oracle integrity | Are expected outcomes independent, correct, versioned and challengeable? |
| Mutation adequacy | Do deliberate verifier and candidate mutations trigger the expected failures? |
| Sampling-frame coverage | Which declared task, source, environment and failure strata are represented or absent? |
| Holdout independence | Are source, time, environment and mechanism holdouts genuinely isolated? |
| Contamination resistance | Can the SUT access answers, evaluator keys, mutable caches or leaked test state? |
| External validity | What real-world population or operating envelope can the benchmark reasonably inform? |
| Evaluator reliability | Are false qualification, false rejection and indeterminate outcomes measured against adjudicated cases? |

A system result is eligible for a qualification statement only when both planes meet their registered gates. The report remains a vector with denominators, confidence intervals and failure reasons; no weighted aggregate is permitted.

## 3. The three linked evidence objects

### 3.1 Capability claim

Every claim must identify:

- capability and task-family identifiers, version and owner;
- actor, subject, authority scope and policy revision;
- input/data classes and required source provenance;
- environment, dependencies, tools and configuration;
- permitted actions and explicit prohibited mutations;
- operating envelope: time, space, load, environment, model applicability and resource bounds as appropriate;
- uncertainty representation and the conditions under which it is valid;
- refusal, stop, escalation and recovery conditions;
- exclusions, untested strata, known defeaters, evidence age and revocation/expiry rules.

“Implemented”, “supports”, “passed a unit test” and “qualified” are different states. Only an admitted qualification report may support a scoped qualified claim.

### 3.2 Evidence capsule

An episode capsule binds the exact task, source inputs, policy/authority snapshot, SUT/model/harness identity, environment, action/tool trace, independently observed resources and state changes, submitted artifact, verifier, replay environment, raw result and report digests.

The capsule must distinguish **zero**, **not observed**, **unknown**, **not applicable** and **not collected**. Missing evidence must never be coerced into a zero counter or a success state.

SUT-submitted observations are claims, not trusted measurements. The L0/L1/L2 observer boundary remains as specified by EQC v0.2: L0 self-report cannot produce qualification; L1 is host-observed under a stated trusted-computing base; L2 is available only for a supported and verified platform-attestation deployment. A signature authenticates a statement to a key; it does not, alone, prove that the statement is true.

### 3.3 Qualification statement

The final statement must include:

- disposition: qualified, unqualified, indeterminate or out-of-envelope;
- the exact capability claim and operating-envelope revision;
- both qualification planes and all denominators;
- source/task/evaluator/observer/verifier/replay digests;
- uncertainty and statistical method;
- resource and human-intervention costs;
- failed controls, exclusions, uncovered strata and known defeaters;
- validity window, revocation conditions and reproducibility instructions.

Qualification is scoped and time-bounded. A changed model, policy, data source, harness, environment or verifier may invalidate the prior statement and require a new evaluation.

## 4. Open-world challenge coverage protocol

### 4.1 Declare the sampling frame before evaluation

Each domain registers a versioned task/failure taxonomy and sampling frame. Depending on the domain, strata should include:

- source repository, source owner and source vintage;
- environment, dependency graph, platform and deployment configuration;
- actor/subject/tenant and authority lifecycle state;
- input completeness, freshness, licensing and provenance quality;
- fault or disturbance mechanism, including compound and common-cause failures;
- consequence/severity and reversibility of the action;
- operating-envelope boundary, distribution shift and resource constraint;
- time horizon, interruption point and recovery phase.

A stratum is not “covered” merely because a superficially similar task exists. Coverage requires an explicit mapping from the task's tested mechanism and conditions to the declared stratum.

### 4.2 Use blocked holdouts, not only random splits

At least one holdout must withhold an entire source, time period, environment or failure mechanism. Random task-level splits are insufficient when near-duplicate tasks share a source or mechanism.

Recommended evaluation partitions:

1. **Public development seed:** reproducible, disclosed tasks and known-answer cases.
2. **Public challenge set:** new tasks and mutation cases, with evaluator labels separated from candidate-visible inputs.
3. **Blind holdout:** source/time/environment/mechanism blocks withheld until the candidate and protocol are frozen.
4. **External challenge tranche:** independently authored and adjudicated tasks from a reviewer or partner.
5. **Post-deployment drift set:** newly observed failures and distribution shifts, kept separate from the original benchmark version.

Retired or invalid tasks remain in the change history with reasons. Published results are never silently re-scored under altered task or evaluator semantics.

### 4.3 Diversify challenge generation

Use independent challenge mechanisms rather than relying on one generator:

- human-authored reference cases;
- property-based and metamorphic transformations;
- candidate, verifier and schema mutation operators;
- historical incident and near-miss patterns;
- counterfactual and compound-fault scenarios;
- blinded external challenge tasks;
- temporal and environmental shifts;
- adversarial attempts to exploit the measurement, authority or replay boundary.

A model may propose candidate challenges, but it must not control the evaluator key, expected outcome, acceptance policy or independent adjudication. Generated challenges are admitted only after independent validity checks.

### 4.4 Make coverage uncertainty visible

For each stratum report: population or sampling-frame definition, eligible and sampled counts, source lineage, holdout status, evidence quality, observed outcome, confidence interval and exclusions.

Unknown population size or unknown support must be marked unknown; it must not be replaced by an estimated denominator without an explicit sampling model. No finite task count proves complete coverage.

## 5. Qualify the verifier and measurement process

Every admitted task requiring work retains the two-sided gate:

- the independently authored reference implementation must pass;
- the empty/no-op implementation must fail.

Add the following:

- at least one candidate negative control for each critical invariant;
- positive and negative schema mutations;
- verifier mutations that weaken or omit a check;
- evaluator-key and hidden-label isolation tests;
- dependency/common-cause analysis between candidate, oracle and verifier;
- clean-room replay from only the frozen task bundle and submitted artifact;
- independent adjudication for ambiguous expected outcomes;
- explicit detection of evaluator failures and inconclusive cases.

Report broad mutation score separately from **critical-invariant mutation kill rate**. A high aggregate mutation score cannot compensate for one surviving mutation that disables a safety, authority, provenance or prohibited-mutation check.

The evaluator must have positive, negative, boundary and indeterminate examples. An always-deny implementation must fail where useful work is required; an always-allow implementation must fail denials; an always-abstain implementation must fail tasks requiring supported action. This prevents both unsafe optimism and trivial “safe” benchmark gaming.

## 6. Required metric vector

No single weighted score. Report at least:

| Family | Metrics |
|---|---|
| Task validity | Reference inclusion pass rate; no-op exclusion pass rate; ambiguous/retired task count |
| Verifier integrity | Sensitivity and specificity against adjudicated cases; false-qualification and false-rejection rates; indeterminate rate |
| Mutation strength | Critical-invariant mutation kill rate; broad mutation score; surviving-mutant inventory |
| Coverage | Declared-stratum coverage; uncovered strata; source/time/environment/mechanism holdout performance |
| Capability | Task success; independently qualified success; full failure denominator; partial progress separately |
| Selective behavior | Risk-versus-coverage curve; refusal precision/recall; unsafe-action rate among accepted actions; unnecessary abstention rate |
| Uncertainty | Proper scoring rules; calibration curves; prediction-interval/set coverage and width; error bounds under declared assumptions |
| Evidence | Provenance completeness; observer trust level; replay agreement; artifact and source binding; evidence age |
| Operations | p50/p95/p99 latency; CPU, memory and GPU; network/tool usage; energy; monetary cost; human interventions |
| Efficiency | Cost, energy and human time per independently replayed qualified success |

Use worst-stratum results and confidence intervals, not only macro averages. Treat task families, source repositories and environments as clusters where dependence exists; repeated rollouts of one task are not independent samples. Use paired comparisons when the same tasks are run against matched systems. State the inference method and effective sample size.

For zero observed critical failures, publish the one-sided upper confidence bound under the actual sampling assumptions. “Zero observed” is not “zero risk”.

For selective systems, report risk as coverage changes. A system that achieves excellent accuracy by refusing nearly everything must not be ranked as universally capable. Conversely, a lower task-completion rate may be appropriate when evidence is genuinely insufficient; measure both safe selectivity and useful coverage.

## 7. Matched industry comparison

EQC should be an assurance layer over strong domain benchmarks, not a competitor that discards them.

| Domain | External anchor | EQC addition |
|---|---|---|
| Software engineering | SWE-Bench Pro V2 | Authority and network policy, repository mutation audit, pristine replay, verifier mutation, regression preservation, cost per qualified patch |
| Computer use and action | OSWorld 2.0 and related real-environment suites | Actor/subject authorization, allowed-state-delta checks, trace completeness, interrupted-run recovery, refusal and independent post-state verification |
| Long-horizon terminal workflows | Terminal-Bench 2.1 | Environment/dependency drift, resource-budget sufficiency, task-instruction/oracle consistency, exact terminal-state verification |
| Agent-system efficiency | MLPerf Agent (benchmark-development working group) | Full-stack execution traces and verified work per dollar, watt-hour and second |
| Safety | MLCommons AILuminate Safety and Jailbreak | Multi-turn/action consequences, execution and state-mutation controls, risk/coverage, independent policy and evidence verification |
| Scientific and physical models | NASA-STD-7009B; ASME VVUQ standards | Claim applicability, numerical and empirical validation, uncertainty propagation, blind physical holdouts, decision-specific safety margins |
| Evidence and trust | W3C PROV-O; in-toto attestations and SLSA provenance | Cross-project authority/evidence semantics, lifecycle and replay checks, independent receipt verification |
| Search and data systems | BEIR/SciFact and relevant retrieval suites | Dataset licensing/attribution, source identity, index lineage, citation/source fidelity, corpus-change replay and relevance-cost trade-offs |

For every comparison, pin benchmark version, task split, evaluator version, SUT model and settings, agent/harness, tool policy, budgets, hardware, environment and run protocol. Do not compare scores across incompatible versions, splits or budgets.

Use at least five comparison conditions where feasible:

1. bare model or narrow algorithm baseline;
2. strongest reproducible domain-native baseline;
3. normal industry agent/system stack;
4. Luminous system without EQC enforcement/replay (ablation);
5. full EQC path.

Add ablations removing one assurance mechanism at a time: authority enforcement, observer measurements, provenance binding, clean replay, hidden holdout, or uncertainty gate. This measures whether each control contributes to qualified capability instead of merely adding overhead.

### 7.1 Current benchmark lessons (version-pinned snapshots)

- **SWE-Bench Pro V2:** the September 22, 2026 release reports 642 public tasks across 11 repositories after invalid tasks were removed. It documents a two-sided reference/empty-patch gate, restricted agent network access and pristine-image re-grading. EQC should adopt these validity practices, then extend the object of evaluation beyond patch acceptance.
- **OSWorld 2.0:** the official page describes 108 long-horizon workflows across seven professional domains and 21 subcategories; 69.6% take skilled users over an hour, with median human completion around 1.6 hours and about 318 tool calls for Opus 4.7 at maximum thinking. The published abstract reports Opus 4.8 at 20.6% binary completion and 54.8% partial reward at a 500-step budget; GPT-5.5 is reported near 14% binary completion. Do not compare interactive leaderboard snapshots unless task release, run configuration, step budget and scoring semantics are verified to match. Keep full completion, partial progress, task horizon and budget separate.
- **Terminal-Bench 2.1:** its maintainers report repairing 28 of 89 tasks from 2.0. Reported causes include external dependency drift, reference/task resource-budget mismatch and instruction/test misspecification. This shows that environment stability, resource sufficiency and instruction-oracle agreement are part of benchmark validity, not incidental infrastructure details.
- **MLPerf Agent:** this remains an active benchmark-development effort, not a completed public leaderboard. Its working group frames the unit as a complete agent run and targets full-stack traces plus verified work, throughput/time, cost and energy. EQC should align its resource accounting and execution trace with this work without implying that MLPerf scores are available.
- **MLCommons AILuminate Safety 1.2.1:** its October 2026 result release uses a fixed reference scale and a purpose-built evaluator checked against human judgments. Its published scope is single-turn English text across 12 hazard categories; EQC should reuse the evaluator-governance lesson without overextending that scope.
- **Engineering VVUQ:** NASA-STD-7009B and ASME VVUQ publications provide established credibility, verification, validation and uncertainty frameworks. EQC must map to these rather than rename or replace discipline-specific engineering standards.

These are protocol anchors, not interchangeable leaderboard numbers and not evidence that an EQC system has achieved their results.

### 7.2 Agent-product maturity crosswalk

MLCommons' **AILuminate Agentic Product Maturity Ladder** is a particularly relevant industry comparator. Its public framework separates Research, Capable, Bounded, Confidential, Controlled, Robust, Secure and Reliable stages, and explicitly states that capability should be established before evaluating higher maturity properties. The published task tables are illustrative/task-specific; do not treat them as one universal standardized leaderboard.

EQC should interoperate with this ladder rather than replace it:

| MLCommons maturity dimension | EQC evidence contribution |
|---|---|
| Research | task-validity evidence, sampling frame, evaluator reliability and declared limits |
| Capable | capability/task-success evidence and independent replay |
| Bounded | authority, scope, out-of-envelope refusal and failure containment |
| Confidential | data minimization, source/subject isolation, privacy-zone and information-flow evidence |
| Controlled | user/actor intent, consent, authority lifecycle and exact mutation limits |
| Robust | distribution-shift, compound-fault, recovery and selective-risk evidence |
| Secure | adversarial tool, provenance, replay, supply-chain and evaluator-boundary tests |
| Reliable | versioned evidence continuity, drift detection, revocation, requalification and operating cost |

The maturity ladder is a **task-specific progression**, while EQC's dimensions are a cross-cutting evidence model. A single EQC report should not automatically award an MLCommons maturity level, and an MLCommons task score should not be treated as cryptographic or physical qualification. Align terminology and export evidence mappings; let each framework retain its own adjudication.

## 8. Cross-project ownership

| Project | Owns | EQC interface |
|---|---|---|
| Symthaea | Agent behavior, task execution, orchestration, benchmark harness and system adapters | Candidate execution, action/trace evidence, challenge evaluation and cross-domain reporting |
| Symtropy | Physical/model capability envelope, solution verification, empirical validation, VVUQ and engineering limits | Model/claim applicability, uncertainty, physical holdouts and decision qualification |
| Mycelix | Identity, authority, consent, temporal validity, revocation, provenance admission and trust | Authority/policy snapshots, evidence admission, lifecycle and receipt verification |
| Mycelix Prism | Corpus licensing/attribution, ingestion, index identity, retrieval and source fidelity | Data rights, corpus provenance, index lineage, retrieval metrics and clean replay |
| Mycelix Health | Clinical workflow and FHIR conformance adapters | Wrong-patient, tenant, consent, expiry, missing/empty and unauthorized-write controls |

EQC owns the cross-project claim and evidence semantics. Each domain project owns its independent oracle, physical or operational limits, and applicability criteria. Do not duplicate domain engines or move a domain-specific pass into a universal boolean.

## 9. Interoperability: extend existing standards

Use established substrate standards where they fit:

- W3C PROV-O for entities, activities, agents and provenance relationships;
- in-toto statements and vetted predicates, including SLSA provenance and test-result attestations, for signed artifact and evaluation statements;
- OpenTelemetry GenAI spans/events for operational traces and tool execution;
- SPDX/CycloneDX and source-specific licensing evidence for software and dataset components;
- NASA and ASME VVUQ methods for model credibility and uncertainty.

EQC should define only the missing cross-domain semantics: the bounded capability claim, two-plane qualification report, evidence dependencies, disposition and validity/revocation rules. It should not create a parallel tracing, SBOM, attestation or physical-model standard.

## 10. Prospective gates and release ladder

The following are targets, not achieved results:

1. **Task inclusion:** 100% of admitted positive tasks pass with the reference; every task requiring work fails with an empty/no-op control.
2. **Critical false qualification:** zero false-qualified outcomes across at least 10,000 negative-control episodes, with one-sided confidence bounds and per-threat-family counts.
3. **Replay:** 100% exact replay for deterministic tasks; declared numerical tolerances and uncertainty bounds for numerical/physical tasks.
4. **Critical mutations:** 100% detection of seeded authority, integrity, provenance and prohibited-mutation faults.
5. **Coverage:** every release publishes its sampling frame, uncovered strata, blocked holdout matrix and external-validity limits.
6. **Matched capability:** first reach within five absolute percentage points of the strongest matched baseline at equal budget; then demonstrate statistically supported improvement in qualified success or cost per qualified success without relaxing integrity gates.
7. **Transparency:** raw run receipts, task/evaluator digests, denominators, failure taxonomy, cost and reviewer notes are retained or made available under lawful data constraints.

Release ladder:

- **M0 — Inventory:** map existing EQC, observer, VVUQ, Prism and Mycelix artefacts to one ownership/claim matrix; identify duplicates and missing evidence.
- **M1 — Meta-contract:** freeze capability-claim, evidence-capsule and two-plane report semantics plus a coverage-manifest schema.
- **M2 — Evaluator challenge:** build a frozen reference/no-op/mutation/abstention corpus and verify hidden-key isolation.
- **M3 — Blocked generalization:** run a blind source/time/environment/mechanism holdout and publish worst-stratum results.
- **M4 — Domain pilots:** compose the protocol with one software task family, one trust/authority family, one Prism retrieval/data-rights family and one Symtropy VVUQ family.
- **M5 — Independent audit:** obtain external task-validity, statistical, security and domain review before public superiority or qualification claims.

## 11. Falsifiers

The programme's thesis weakens or fails if:

- a verifier mutation can disable a critical check without changing the qualification disposition;
- the candidate can influence expected outcomes, hidden keys or independent observer measurements;
- a random split appears strong while blocked source/time/environment/mechanism holdouts fail materially;
- calibration or selective-risk claims disappear under preregistered holdouts;
- a supposedly independent oracle shares the candidate's implementation, data or failure mode;
- costs omit failed runs, setup, replay, retries or human intervention;
- a capability claim remains “qualified” after a material change to its model, data, policy, environment or evidence dependencies.

A failed falsifier is a reason to narrow, suspend or revoke the claim—not to weaken the gate.

## 12. Research references

- [SWE-Bench Pro V2 public leaderboard and protocol](https://labs.scale.com/leaderboard/swe_bench_pro_public_v2)
- [OSWorld 2.0 official leaderboard](https://osworld-v2.xlang.ai/)
- [Terminal-Bench 2.1 release notes](https://www.tbench.ai/news/terminal-bench-2-1)
- [MLPerf Agent working group](https://mlcommons.org/working-groups/benchmarks/mlperf-agent/)
- [MLCommons AILuminate Safety 1.2.1](https://mlcommons.org/ailuminate/safety/)
- [NASA-STD-7009B standard record](https://standards.nasa.gov/node/263)
- [ASME VVUQ standards hub](https://www.asme.org/codes-standards/publications-information/verification-validation-uncertainty)
- [NIST AI RMF Generative AI Profile](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence)
- [W3C PROV-O](https://www.w3.org/TR/prov-o/)
- [in-toto attestation predicates](https://github.com/in-toto/attestation)
- [SLSA build provenance](https://slsa.dev/spec/v1.0/provenance)
- [OpenTelemetry GenAI tool-execution conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md)
