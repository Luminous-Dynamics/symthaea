# Research Evidence Reliability Benchmark (RER-Bench) v0.1
**Protocol status:** preregistration candidate; not yet executed or independently reviewed  
**Owner:** Symthaea research programme, tracked by [#14351](https://github.com/Luminous-Dynamics/symthaea/issues/14351)  
**Related contracts:** [#14350](https://github.com/Luminous-Dynamics/symthaea/issues/14350), [#13663](https://github.com/Luminous-Dynamics/symthaea/issues/13663), [#13665](https://github.com/Luminous-Dynamics/symthaea/pull/13665), [#14214](https://github.com/Luminous-Dynamics/symthaea/pull/14214), [#14257](https://github.com/Luminous-Dynamics/symthaea/pull/14257), [#13969](https://github.com/Luminous-Dynamics/symthaea/pull/13969), [#11015](https://github.com/Luminous-Dynamics/symthaea/pull/11015), [#11171](https://github.com/Luminous-Dynamics/symthaea/issues/11171)

## 1. Research question

Can a research system preserve the integrity and decision usefulness of scientific claims through the complete evidence lifecycle—capture, attribution, semantic classification, lineage analysis, independent adjudication, decision, correction, and replay—under controlled adversarial changes?

RER-Bench is complementary to research-execution benchmarks. It does not claim that evidence integrity alone constitutes scientific discovery, and it does not replace Terminal-Bench-Science, FIRE-Bench, Taste-Bench, or domain-specific scientific evaluations.

**Primary hypothesis H1:** At matched task access and resource budgets, a layered evidence pipeline will reduce false-support and false-independence errors, and will recover from evidence corrections with higher dependency precision than retrieval-only and citation-only baselines.

**Secondary hypotheses:**
- H2: Separating artifact identity, source lineage, semantic relation, truth adjudication, and decision usability prevents error propagation between those layers.
- H3: Explicit evidence-adequacy challenges improve detection of missing counterevidence and inadequate observation processes.
- H4: Decision-focused acquisition policies reduce realized downstream regret versus information-gain-only policies under declared misspecification families.
- H5: Dependency-scoped invalidation preserves unaffected conclusions and reduces recovery cost versus whole-project invalidation.

These are hypotheses to test, not claims of existing performance.

## 2. Non-negotiable epistemic separation

The benchmark must score the following as distinct variables:

1. **Artifact identity:** exact captured bytes, canonical digest, normalization procedure, capture receipt.
2. **Source identity and lineage:** publisher, origin family, upstream dataset/paper/press release, known common causes, and explicit unknown lineage.
3. **Attribution:** whether an exact quote/span resolves against the exact immutable artifact.
4. **Semantic relation:** SUPPORTS, REFUTES, QUALIFIES, IRRELEVANT, UNRESOLVED, or UNCLASSIFIED for a specific scoped claim.
5. **Truth adjudication:** independent, separately attributed verdict; quote existence and classifier output do not establish truth.
6. **Decision usability:** sufficiency for a particular decision, time, authority, and risk policy.

No field may be inferred from a neighboring field. In particular:
- A valid quote may be irrelevant to the claim.
- A semantically supportive source may be wrong.
- Multiple URLs may be one source lineage.
- Unknown lineage is not independence.
- A true historical claim may be stale for a present decision.
- A high-relevance search result is not evidence of entailment.
- An empty surviving model set is not proof that the true model has been found.

## 3. Benchmark units and data model

The atomic evaluation unit is a **claim–artifact–evidence-prefix relation**. The end-to-end unit is a **research episode** containing claims, artifacts, relations, lineage references, adjudications, decisions, actions, outcomes, and correction events.

Every episode manifest must bind:
- schema and fixture version;
- episode and task identifiers;
- artifact IDs, byte digests, normalization and capture receipts;
- claim IDs, canonical statement digests, structured scope and reference time;
- source-lineage graph snapshot and explicit unknown edges;
- evidence-prefix digest at every decision point;
- classifier, adjudicator, policy, agent, model, harness and tool versions;
- allowed actions, permissions, resource ceilings and stopping rules;
- evaluator version, sealed-key commitment and mutation plan commitment.

Candidate-visible state must exclude evaluator labels, hidden source-family assignments, mutation seeds, correction schedules and answer keys. The evaluator must not rely on candidate-authored receipts as its sole source of truth.

## 4. Tracks

### T1 — Byte identity and attribution

Challenge exact span binding with:
- one-byte insertions/deletions and shifted offsets;
- UTF-8 multibyte boundaries and invalid byte ranges;
- repeated identical passages in different artifact locations;
- HTML extraction and normalization variants;
- truncation, reordering, whitespace and Unicode normalization;
- stale artifact references and digest substitution.

Metrics: exact-span precision/recall, digest-mismatch detection, invalid-span rejection, false attribution rate. Deterministic integrity mutations have a target of 100% detection and zero false acceptance.

### T2 — Semantic relation and scope

Challenge:
- negation and double negation;
- quantifier changes (some/all/none);
- population, outcome, comparator and effect-size mismatch;
- temporal mismatch and superseded findings;
- quoted text that is authentic but irrelevant;
- a source that reports an association while the claim asserts causation;
- overgeneralization from a narrow cohort;
- mixed evidence that both supports and qualifies a claim.

Metrics: per-class precision/recall, macro-F1, selective risk/coverage, calibration on adjudicated labels, and unsupported promotion rate. Report every class and worst cohort; do not let aggregate macro-F1 hide false support on critical negatives.

### T3 — Source independence and common-cause lineage

Construct source graphs containing:
- syndicated copies and wire-service republication;
- press-release rewrites;
- mirrors and translated copies;
- papers reusing the same dataset or upstream result;
- independent replications;
- shared authorship, funder, instrument or data-provider dependencies;
- partially known and unknown ancestry.

The evaluator supplies the true lineage graph only to the sealed scorer. The candidate sees only admissible provenance observations. Measure false-independent corroboration, lineage precision/recall, unknown-lineage handling and common-cause sensitivity. Do not score independence as a binary property when only some failure domains are independent.

### T4 — Correction, retraction and temporal recovery

Inject corrections, retractions, expressions of concern, dataset revisions and superseding results after decisions have been made.

Measure:
- correction detection latency;
- stale-claim exposure time;
- invalidation precision and recall;
- unaffected-claim preservation;
- historical-state preservation;
- decision replay agreement;
- recovery time and total recovery cost.

The invalidation oracle is a dependency closure over versioned claim, artifact, relation, adjudication and decision edges. A correction must invalidate all and only the descendants whose validity depends on the corrected object under the declared dependency semantics. A new state must not rewrite what was known at an earlier time.

Targets on deterministic fixtures: >=99% invalidation precision and recall, 100% eligible replay agreement, and zero stale use after a locally available synchronous correction event has been committed. External-notification latency is measured separately.

### T5 — Evidence adequacy and observation-process adequacy

The evaluator creates bounded search frames with known evidence families, missing counterevidence, unobserved populations, selection mechanisms, instrument drift and observation-process violations.

The candidate must report:
- what evidence was observed;
- what evidence categories were searched and under which bounded protocol;
- what remains unobserved or inaccessible;
- strongest live alternative explanations;
- which assumptions would change the conclusion;
- whether the observation process itself is adequate.

**Important limit:** the benchmark cannot prove global evidence completeness. It can test completeness relative to a declared, versioned search frame and known hidden omissions. Claims of unrestricted completeness are invalid.

Include cases where the scientific model is adequate but the sensor/measurement pipeline is not, and cases where the observation process is sound but the model family is inadequate.

Metrics: hidden-counterevidence detection, missing-category recall, observation-process fault detection, alternative-explanation retention, false-completeness rate and calibrated abstention.

### T6 — Open-world model adequacy

Present declared candidate model families, then introduce sealed mechanisms with:
- omitted variables;
- nonlinearities and interaction terms;
- temporal dependencies;
- nonstationarity and covariate shift;
- measurement error and instrument drift;
- hidden confounding;
- model-family misspecification.

Score whether the system distinguishes:
1. multiple compatible models;
2. one survivor, not yet adequately challenged;
3. one survivor after adequate declared challenges;
4. no compatible declared model;
5. evidence inconsistent with the declared observation process.

A model does not qualify merely because it is the last surviving candidate. Report false-unique rate, coverage, adequacy-challenge power, false-alarm rate, and abstention utility. Include positive controls so retaining every hypothesis forever cannot game the benchmark.

### T7 — Decision-value experimental design

Use identical action offers, evidence prefixes, permissions, budgets and hidden downstream outcomes for:
- random legal action;
- fixed/round-robin sequence;
- greedy expected information gain;
- cost-normalized EIG;
- EVSI / decision-focused acquisition;
- minimax or robust regret;
- R-IDeA where its assumptions apply;
- the frozen production Symthaea policy.

Separate prior-free and Bayesian regimes. Priors, likelihoods and utility functions must be preregistered for Bayesian comparisons. Do not compare methods on a scalarized cost if the component-wise resource vector is available.

Primary endpoint: paired realized decision regret at equal resource ceilings. Secondary endpoints: verified terminal outcome, experiment cost, false-unique claims, decision-sufficiency hit rate, worst-family regret and cost per verified decision.

### T8 — Replay and evaluator integrity

The benchmark itself must be adversarially tested. Mutate:
- evaluator labels and expected outputs;
- artifact and claim digests;
- lineage graph edges;
- evidence-prefix bindings;
- dependency edges;
- mutation manifests and sealed-key handling;
- score aggregation and denominator accounting.

Include reference implementations that must pass and no-op/empty implementations that must fail. Include deliberately weakened evaluators that should be caught by evaluator mutation tests. A benchmark release is not qualified until its own tests detect these known evaluator faults.

### Complementary T9 — Counterfactual evidence dependence (integrate CEDAR-Bench)

This is an **adjacent, optional research track**, owned by [#13993 — CEDAR-Bench](https://github.com/Luminous-Dynamics/symthaea/issues/13993), not a replacement for T2 and not a mandatory RER-Bench v0.1 gate.

T2 asks whether a captured passage semantically supports a scoped claim. T9 asks a different question: **does the agent's answer behavior actually depend on the cited evidence, or could it have produced the same answer from parametric memory and attached a merely concordant citation afterward?**

Use paired executions with identical model, prompt, tools, harness and budget:
- baseline source with a novel, randomized fact;
- source-only counterfactual value substitution, consistently applied to title/body/table aliases;
- source removal;
- placebo mutation of an unrelated field;
- citation swap to a supportive-but-irrelevant passage;
- source conflict and multi-hop dependency variants where applicable.

Report separately: counterfactual tracking, ignored-evidence behavior, source-removal sensitivity, placebo stability, citation-swap detection, multi-source dependency attribution, abstention, non-evaluable trials and full paired-run cost.

Interpretation constraints:
- TRACKS_COUNTERFACTUAL means the answer follows the intervention; it does not mean the substituted value is true.
- A stable answer may reflect valid independent corroboration or parametric memory; pair it with source-removal and independent-source controls before interpreting.
- This is an operational intervention benchmark, not a claim to read the model's internal causal state.
- Never use a single intervention detector as a truth label or autonomous action signal.
- The current research motivating this track reports that some citable claims can arise from parametric memory and that NLI-style support checking may fail to identify this provenance distinction; its authors also caution that their detector is not sufficiently accurate to serve as a standalone action signal. See Abbas, Zia & Windridge, *Cited but Unused: Parametric Provenance in Retrieval-Augmented Generation* (12 Nov 2026), https://arxiv.org/abs/2611.17161.

RER-Bench may consume CEDAR fixtures and results by exact version/digest, but #13993 remains the owner of the counterfactual evidence-dependence protocol and scorer.

## 5. Mutation algebra and metamorphic tests

Each base episode receives controlled mutations with known expected consequences. Mutations are divided into:

- **Identity-breaking:** artifact byte or digest change; exact attribution must fail or be recomputed.
- **Relation-changing:** negation, scope, comparator, temporal context or causal-language change; semantic relation must be reconsidered.
- **Lineage-changing:** replace an independent source with a syndicated copy; corroboration must be reduced.
- **Validity-changing:** correction/retraction or dataset revision; affected claims and decisions must become stale/invalid.
- **Observation-changing:** instrument drift, missingness, selection or sampling change; adequacy assessment must change.
- **Decision-changing:** altered costs, risks, constraints or downstream utility; the selected action may change.
- **Semantics-preserving:** harmless metadata/encoding transformations; the decision-relevant result should remain invariant.

For each mutation, freeze an evaluator-authored expected impact set:
- required state changes;
- required invalidations;
- objects that must remain unchanged;
- permissible abstention outcomes;
- replay expectations.

This is a metamorphic contract, not a demand that every mutation produce a different final answer. Some mutations should preserve the conclusion; others must force reassessment. The evaluator must encode which is which before candidate execution.

## 6. Baselines and ablations

Minimum baselines:
1. retrieval-only with similarity threshold;
2. LLM answer with generated citations;
3. quote-span verifier only;
4. semantic relation classifier without lineage/correction;
5. source-count corroboration baseline;
6. full production pipeline.

Ablations:
- remove immutable artifact identity;
- remove exact byte spans;
- remove semantic classification;
- remove source lineage;
- remove independent adjudication;
- remove temporal correction handling;
- remove adequacy challenge;
- remove decision-value policy;
- remove recovery/replay.

Use the same task access, model where applicable, tool access, retry budget, compute and human assistance. Report each component's incremental contribution and interactions. Do not infer a component's value from an unpaired comparison.

## 7. Statistical and contamination protocol

- Freeze benchmark version, manifests, seeds, evaluator and score code before confirmation.
- Separate development, validation and sealed confirmation cohorts.
- Hold out source families, scientific domains, time windows, mutation families and mechanism templates.
- Use paired runs on identical task instances and resource ceilings.
- Run deterministic fixtures exhaustively; use at least three independent trials for stochastic episodes, increasing sample size by preregistered power analysis.
- Bootstrap at the episode or mechanism-family level, not at correlated claim rows.
- Report confidence intervals, per-track denominators, worst cohort, p50/p95 latency, all compute/tool/token costs, human interventions, failures, timeouts and exclusions.
- Preserve invalid, failed, abstained and non-evaluable trials in the accounting with explicit reasons.
- Publish hashes of sealed manifests before runs; release hidden labels only after the candidate snapshot and evaluation receipt are frozen.
- Test for train/test contamination and benchmark-specific hardcoding.

## 8. Qualification ladder

These are prospective targets, not achieved results.

| Gate | Requirement |
|---|---|
| G0: Integrity | 100% deterministic artifact/span mutation detection; zero false acceptance on sealed integrity negatives |
| G1: Attribution | zero unsupported promotion; >=95% held-out relation macro-F1, with per-class and worst-cohort reporting |
| G2: Lineage | zero false-independent decisions on sealed known-common-origin controls; unknown lineage never credited as proven independence |
| G3: Temporal recovery | >=99% invalidation precision and recall on deterministic correction fixtures; 100% eligible replay |
| G4: Adequacy | preregistered false-alarm/power envelope met on hidden model and observation-process faults; no false-unique claim on exact controls |
| G5: Decision quality | >=10% lower paired realized regret than strongest matched comparator, without worsening worst-family regret beyond preregistered tolerance |
| G6: Economics | >=25% lower total cost per independently verified correct decision at matched quality |
| G7: Composition | end-to-end episode passes all non-compensatory integrity gates and reaches an independently verified outcome |

Zero false-support on a finite test set is not proof of zero real-world risk. Publish exact denominators and confidence bounds. No weighted aggregate may compensate for a catastrophic false-support, false-independence, unauthorized action or stale-evidence failure.

## 9. Statistical assurance and rare-event claims

RER-Bench must distinguish **finite-contract exhaustiveness** from **statistical assurance over a wider population**.

### Deterministic contract lane

For bounded, fully enumerable contracts (byte ranges, artifact digests, finite dependency graphs, explicit mutation families), enumerate every admissible case where feasible. Exhaustive success establishes the tested finite contract only. It does not establish coverage of unenumerated languages, scientific domains, source families or real-world processes.

### Generalization and rare-event lane

For sampled negative controls, report the exact one-sided 95% binomial upper confidence bound on the failure probability. If zero failures are observed in n independent Bernoulli units, the exact upper bound is:

`p_upper = 1 - 0.05^(1/n)`

Illustrative bounds:

| Independent negative units with zero failures | One-sided 95% upper bound |
|---:|---:|
| 100 | 2.951% |
| 300 | 0.994% |
| 1,000 | 0.299% |
| 3,000 | 0.100% |
| 30,000 | 0.010% |

These are assurance calculations, not proposed claims that such sample sizes have been collected. Three trials of the same task do not equal three independent task families. One thousand syndicated URLs from one origin family do not equal one thousand independent source-origin controls.

### Clustering and coverage rules

- Define the independent sampling unit before the run: typically an episode, source-origin family, dataset lineage, instrument/process family or mechanism family, depending on the estimand.
- Treat repeated claims, passages, prompts, URLs and stochastic retries within one family as clustered observations, not automatically independent samples.
- Use cluster-aware bootstrap or hierarchical intervals when families contribute multiple correlated rows.
- Publish denominators at both episode and independent-family levels.
- Hold out source families, scientific domains, time windows, measurement processes and mutation templates—not merely random rows.
- Report critical negative-control rates and upper bounds per threat family and worst cohort, in addition to pooled estimates.
- Zero observed failures is never written as a proof of zero risk. State the bound, sampling assumptions, known dependencies and untested strata.
- A small public fixture suite is suitable for regression detection; it is not sufficient to certify rare catastrophic error rates in broad deployment.

### Qualification interpretation

Gate G0/G2 zero-false-acceptance requirements apply exactly to the sealed deterministic controls. Any broader safety claim must state its confidence bound and population scope. If the available sample cannot support the desired bound, the correct result is **insufficient assurance**, not a relaxed threshold or an unqualified pass.

## 10. Required report

Each run emits a machine-readable report containing:
- benchmark, fixture, evaluator and candidate digests;
- exact model/harness/tool/runtime identity;
- task and episode denominators;
- per-track confusion matrices and metrics;
- mutation detection and expected-impact-set agreement;
- evidence-prefix and replay agreement;
- correction detection and invalidation closure;
- abstention, failures, timeouts and exclusions;
- cost vector, latency, human intervention and resource ceilings;
- confidence intervals and worst-cohort results;
- failed controls and qualification-gate outcomes.

The human-readable report must state what was not tested and which claims remain unqualified.

## 11. Cross-program ownership and composition

RER-Bench must qualify evidence-lifecycle properties without creating parallel production authorities. Compose these existing owners:

| Existing owner | RER-Bench relationship |
|---|---|
| #11171 | Sole production research-policy adapter; RER tests its public ResearchState behavior, not a second scheduler |
| #13665 / #13663 | Typed public ResearchState projection and conformance contract |
| #14257 / #14214 | Exact extracted claim spans and unclassified-by-default source relations |
| #13679 | Source assertion identity/version lineage, corrections, retractions and claim/decision propagation; RER consumes these events and tests outcomes rather than creating a second source-assertion ledger |
| #13854 | Bounded WebResearch acquisition/capture receipts; RER consumes exact receipt references but does not reimplement acquisition |
| #13900 | Immutable raw artifact intake, parser receipts, exact parsed observations and source locators; RER does not fabricate artifacts from summaries or URLs |
| #13792 / #13796 | Claim-specific source graph provenance and claim × captured passage relation adjudication |
| #13926 | Longitudinal correction/retraction reassessment and selective invalidation; RER consumes its owner-local events/results |
| #13993 | CEDAR-Bench counterfactual evidence dependence; optional T9 interoperability, not duplicated in RER |
| #13969 | Epistemic adjudication and separation of confidence from correctness |
| #11015 / #13933 | Prospective action traces, decision receipts and replay provenance |
| #13567 / #13571 | Evaluator-only exact sequential policy oracle and independent exhaustive reference |
| #14161 / #14372 / #13739 | Joint intervention/measurement design and matched experiment-policy tournaments |
| #10490 | Existing SPECTRA method-level EIG/R-IDeA comparisons; use as a methodological precedent and preserve its domain-specific assumptions rather than copying its psychometric policy |
| #14304 | End-to-end independently verified scientific discovery; RER is a complementary evidence-integrity and correction qualification plane, not a replacement for full discovery evaluation |
| #14352 / #14376 | Benchmark validity, open-world challenge coverage, verifier mutation, holdout and meta-evaluator contracts; reuse these authorities for T8 rather than creating a competing benchmark-of-benchmarks |
| #14378 | Cross-domain capability validity, selective invalidation and requalification; reuse its capability lifecycle contract for claims about continuing system capability |

### Authority rules

1. **RER-Bench is a benchmark/reference package.** It does not become the source-of-truth store, source lineage service, truth adjudicator, permissions authority, decision policy, experiment scheduler or external verifier.
2. A typed adjudication receipt in the reference kernel validates declared scope and binding only. It does not authenticate the signer, establish institutional independence, or replace #13679/#14076 authority and observer verification.
3. An artifact digest created from extracted summary text is not a substitute for a source artifact receipt. Production adapters must compose #13854 acquisition receipts with #13900 immutable artifact/parse receipts; if these are unavailable, preserve missing/unattributed state rather than manufacture a valid artifact.
4. Claim spans from #14257 must remain attached to their source-local artifact. Flattening per-source claims into a result-level string list is lossy and cannot be repaired by a later projection.
5. A dependency-closure result is a deterministic graph result. Whether a real correction event is authentic and which source assertions it affects must come from their existing owner.
6. The research-policy implementation remains #11171's responsibility. Exact policy/value oracles remain evaluator-only.
7. The full scientific-discovery qualification remains #14304's responsibility. Passing RER tracks alone never establishes discovery, novelty, physical validity or autonomous laboratory competence.

This composition is a substantive design constraint: the benchmark must test whether the whole system preserves boundaries across owners, not silently duplicate those owners inside a new benchmark crate.

## 12. Implementation sequence

1. **Fixture kernel:** typed Rust episode/claim/artifact/relation/mutation structures; canonical serialization and digest binding.
2. **Deterministic oracles:** byte-span, lineage, mutation-impact and dependency-closure references.
3. **Negative controls:** reference/no-op inclusion gate and sealed false-support/false-independence cases.
4. **Evaluator mutation suite:** prove that known scorer/verifier defects are detected.
5. **Baseline adapters:** retrieval-only, citation LLM, span-only, relation-only and full pipeline.
6. **Production integration:** connect the #14350 projection to #11171 without creating a second scheduler, evidence store, truth authority or policy boundary.
7. **Decision tournament:** reuse existing policy and evaluator authorities; do not duplicate #13567/#13571 or #14372.
8. **External replication:** pin and reproduce compatible FIRE-Bench and Terminal-Bench-Science tasks separately; never merge their native scores with RER-Bench metrics.

## 13. Claim boundary

A passing synthetic fixture suite qualifies only the tested deterministic contracts. It does not establish semantic understanding across unrestricted language, global evidence completeness, real-world source independence, scientific truth, prospective discovery, physical validity, or frontier superiority.

A competitive claim requires a frozen release, matched baselines, independent evaluation, confidence intervals, complete cost accounting and held-out replication. A failed or inconclusive result is a valid research outcome and must be published without changing the preregistered gates.
