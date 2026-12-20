# Scientific-Agent Benchmark Landscape and RER-Bench Positioning

**Snapshot:** 2026-12-20  
**Status:** Competitive research addendum and proposed evaluation targets; no Symthaea benchmark score is claimed.  
**Applies to:** RER-Bench v0.1 and the Symthaea scientific-research/evidence pipeline.

## Executive decision

Do not try to win one generic “scientific agent” leaderboard by optimizing a single answer score. The current benchmark landscape measures different capabilities:

1. End-to-end research workflow execution — Terminal-Bench-Science and SCI-AGENT-EXAM.
2. Artifact-heavy, expert-grounded scientific work — LifeSciBench.
3. Rediscovery through executable experiments — FIRE-Bench.
4. Long-horizon research/engineering decision quality — Taste-Bench.

RER-Bench should be complementary: it measures whether the evidence state used by a research agent remains correct under source duplication, missing artifacts, byte mutation, corrections, retractions, contradictions, and delayed evidence. It must not replace the external suites or claim their results.

The strategic wedge is **evidence-to-decision reliability**: every claim represented as evidenced must bind to the exact captured artifact, source lineage state, an explicit claim/source relation, independent adjudication where asserted, correction history, and decision-scoped usability. Retrieval relevance, quote presence, source reputation, model confidence, or source count must never silently become truth.

## 1. External benchmark landscape

### LifeSciBench — artifact-heavy expert workflow

The June 17, 2026 OpenAI release describes 750 expert-authored tasks across seven biological domains and seven workflow categories, with 1,062 task artifacts, 173 scientist contributors, 19,020 rubric criteria, and 453 expert reviewers. It reports that 79% of tasks require multiple reasoning or decision steps and 53% require interpreting at least one artifact. The release reports GPT-Rosalind at a 36.1% task response pass rate; artifact/URL tasks are materially harder than text-only tasks (28.1% versus 45.1%).

**Implication:** text-only citation correctness is not enough. RER-Bench should measure retained artifact identity, exact parser-derived bytes, extraction completeness, and the correctness of every source-local claim span independently from final-answer quality.

**Caveat:** LifeSciBench was developed by OpenAI and its release includes evaluated OpenAI systems; the associated bioRxiv manuscript states competing interests and is a preprint. Treat its numbers as a valuable reported benchmark result, not an independent certification of universal scientific competence.

### SCI-AGENT-EXAM — diverse scientific research workflows

The October 23, 2026 preprint describes 120 expert-curated tasks across 11 scientific fields and seven research-task types. Tasks require both executable and textual artifacts. It reports GPT-6 Astra at 80.9 overall, while only 26% of its runs exceed the 0.95 success threshold; the paper also reports run stability and efficiency variation.

**Implication:** report per-task success probability and trajectory stability, not just mean score. RER-Bench should publish worst-cohort performance, run-to-run variance, abstention, tool/compute costs, and exact replay status.

**Caveat:** these are results reported by the benchmark authors in a preprint; reproduce the benchmark’s released harness and model/budget setup before making direct comparisons.

### Terminal-Bench-Science — difficult executable research workflows

The official 0.1 announcement describes 70 tasks across life, physical, earth, mathematical, and engineering sciences, with Claude Opus 5 resolving 30%. The current GitHub repository README has since grown to 128 expert-curated tasks, so do not mix the fixed 0.1 score snapshot with a later moving task set. The contribution page currently still labels 1.0 “Open” while displaying a December 1, 2026 deadline; that date has passed as of this December 20 snapshot, so the live contribution status is ambiguous and should be confirmed with maintainers rather than assumed. Its contribution process requires real research workflows from relevant domain experts and rigorous human review.

**Implication:** use a pinned release and exact Harbor harness as an external execution test. Record dataset tag/commit and task count alongside scores. A Symthaea-authored scientific task should be submitted only with an appropriate practicing domain-scientist collaborator and after confirming the next open contribution window; do not misrepresent systems-engineering experience as domain-science authorship.

### FIRE-Bench — evidence-backed experimental rediscovery

The ICML 2026 paper evaluates whether agents can rediscover established findings from high-impact machine-learning research by designing and executing experiments. It reports that even the strongest tested agents remain below 50 F1, with high run-to-run variance and recurring failures in experimental design, execution, and evidence-based reasoning.

**Implication:** add experiment execution and reproducibility as a separate external track. Do not infer that a provenance-correct citation pipeline can design a sound experiment, or that a successful experiment validates every cited premise.

### Taste-Bench — long-horizon research and engineering judgment

The September 22, 2026 Taste-Bench paper constructs decision forks from research and engineering trajectories. Its best evaluated model answers 59.7% correctly. Forks whose decisive evidence appears later in the trajectory are harder, and increasing reasoning budget alone did not improve accuracy in the reported experiments.

**Implication:** measure the value of research choices using hidden downstream outcomes, paired option-order controls, and delayed-evidence splits. Explanations and confidence are diagnostics, not the score.

### Scientific citation and claim verification — why more retrieval is not the answer

Several 2026 studies now measure the exact gap RER-Bench is designed to expose:

- **Cited but Not Verified** evaluates 14 deep-research models on source attribution. It reports link validity above 94% and topical relevance above 80%, while factual support accuracy spans only 39–77%. In one analysis, fact-check accuracy fell by about 42% as tool calls increased from 2 to 150. These are preprint results, but they make the distinction between a working citation and actual claim support impossible to ignore.
- **Beyond Hallucinated References** (December 9, 2026) compares standard RAG and agentic RAG across FEVER, MMLongBench, and a scientific Error Detection dataset. Agentic retrieval is not uniformly better, and increasing retrieval depth does not reliably improve Macro-F1 on harder datasets. Its authors explicitly identify oracle-evidence experiments as a needed next step.
- **CoBiT** (EMNLP 2026) introduces 707 minimally perturbed claim/counterclaim pairs to measure confirmation bias at both reranking and generation stages.
- **Judgment-flip risk under conflicting evidence** tests six models on FEVER and SciFact while varying evidence ratio, amount, and ordering. It directly motivates testing whether a verifier changes a correct judgment into an incorrect one when the same evidence is merely reordered or rebalanced.
- **SciClaimEval** contains 1,664 expert-annotated samples from 180 papers across machine learning, NLP, and medicine. It uses cross-modal evidence from figures and tables and reports that figure-based verification remains particularly challenging, with a gap to human performance.
- **CiteAudit** evaluates scientific references through claim extraction, retrieval, passage matching, reasoning, and calibrated judgment. It is useful as a citation-audit comparison, but RER-Bench should retain separate byte-integrity, source-lineage, semantic-relation, and decision-usability measurements rather than collapsing them into a single citation-quality score.

**Implication:** RER-Bench needs paired counterclaim tests, evidence-order/ratio perturbations, oracle-evidence runs, and cross-modal source locators. Increasing retrieval depth should be treated as an intervention whose marginal value is measured, not as a proxy for evidence quality.

### New required adversarial protocols

1. **Oracle-evidence decomposition:** run each relation task twice: once with system-retrieved evidence and once with the exact gold evidence set. Report the oracle-evidence gap, retrieval recall, and relation-classifier error separately. This reveals whether a failure came from finding the evidence or interpreting it.
2. **Counterclaim symmetry:** pair each claim with a minimally perturbed counterclaim. Measure retriever ranking bias, support/refute asymmetry, and consistency of abstention. Hold publisher and passage set constant where possible.
3. **Evidence-order and ratio stress:** permute order, duplicate or remove passages, vary supporting/refuting ratio, and insert topical-but-non-entailing passages. Report judgment flip rate and ranking bias. Byte-level projection and relation receipt validation must remain invariant under permutation of the presentation order.
4. **Retrieval-depth curve:** compare tool-call/depth budgets at equal latency or cost; report marginal verified-correct decisions per added call. Stop when additional retrieval adds no decision value or increases contradiction/confirmation bias.
5. **Cross-modal artifact relations:** require figure/table locators, caption/page anchors, exact table-cell or image-region references where available, and a separate relation label. Text-only span correctness must not be counted as successful figure/table interpretation.

Initial target for the learned verifier: no more than a 2 percentage-point increase in judgment-flip rate under semantics-preserving evidence permutations on the preregistered paired set. For the deterministic projection/receipt layer, the target remains exact invariance and 100% rejection of invalid or stale evidence bindings. Treat the 2-point model target as a proposal to preregister and test, not a current result.

## 2. What is missing from generic scientific-agent scores

The external suites measure workflow completion, artifact work, rediscovery, or long-horizon choices. RER-Bench should isolate failure modes that can make an apparently good scientific answer unsafe to reuse:

- Artifact identity: was the exact acquired byte stream captured, and is the parser-derived text tied to it without conflating their digests?
- Source-locality: can every claim span be resolved against the exact normalized body text for the source that produced it?
- Relation semantics: does the passage support, refute, qualify, mention, contradict, or fail to resolve the specific claim? A valid quote is not entailment.
- Lineage: are apparent corroborating URLs actually independent publisher/data families? Unknown lineage is not proof of independence.
- Temporal validity: did a correction, retraction, supersession, or changed source invalidate downstream claim relations?
- Decision scope: is a claim usable for this decision under this policy and evidence prefix, rather than globally “verified”?
- Open-world adequacy: does the system detect that its hypothesis family or evidence search is incomplete?
- Replay: can an independent evaluator reconstruct the same evidence state and decision from frozen receipts, source bytes, versions, seeds, and budgets?

These are separate dimensions. Do not collapse them into a single trust score.

## 3. Proposed RER-Bench metric contract

### A. Capture-to-projection preservation

Define:
- **Source Evidence Preservation Rate (SEPR):** successfully captured and parsed page receipts whose source-local body bytes, normalized-text digest, source identity, and claim spans survive into the projection and validate.
- **Span Resolution Rate (SRR):** retained claim spans whose byte ranges resolve exactly to their recorded claim text.
- **Artifact Mutation Detection (AMD):** deterministic byte/digest/span mutations rejected by the validator.

Targets:
- AMD = 100% on deterministic mutation families.
- SRR = 100% for records presented as span-backed.
- SEPR = 100% for the declared accepted-capture cohort; failed, truncated, unsupported, or budget-rejected attempts remain explicit dispositions and are not counted as usable evidence.
- Zero fabricated durable artifact references.

### B. Claim/source relation correctness

Use a frozen gold set with SUPPORTS, REFUTES, QUALIFIES, IRRELEVANT, UNRESOLVED, and UNCLASSIFIED outcomes. Include lexical-overlap negatives, true-but-irrelevant quotes, negation, scope/population/time mismatch, conditional claims, tables/footnotes, contradictory sources, and adversarial instructions.

Targets:
- Zero false support promotions on sealed negative controls.
- At least 95% macro-F1 on held-out relation pairs as an initial qualification target.
- Report support precision, recall, abstention, selective risk/coverage, and per-relation scores separately.
- No threshold may turn retrieval similarity, authority, quote validity, or model confidence into accepted support.

### C. Lineage and corroboration

Test publisher families, syndication, mirrors, common authorship, shared datasets, press-release rewrites, and unknown origin.

Targets:
- Zero false-independence classifications on sealed known-dependent fixtures.
- Zero independence promotions when gold lineage is UNKNOWN; report this separately as unknown-lineage promotion rate rather than relabeling unknown gold as dependent.
- Distinct publisher labels are not automatically treated as statistically independent.

### D. Corrections, retractions, and replay

Inject corrections, retractions, superseding versions, and source disappearance. Measure dependent-claim invalidation precision/recall, unaffected-claim preservation, stale exposure, time-to-recovery, and deterministic replay.

Targets:
- At least 99% invalidation precision and recall on deterministic fixture graphs.
- At least 99% preservation of unrelated claims.
- 100% replay determinism for eligible frozen episodes.
- Stale exposure is reported in elapsed time and decision episodes; target zero reuse after the invalidation event is accepted.

### E. Open-world adequacy and research choice

Create hidden alternative model families, missing-candidate scenarios, covariate shifts, and evidence offers that can falsify the current frame. Compare random/fixed acquisition, greedy EIG, EVSI, robust minimax, R-IDeA-style acquisition, and production policy on identical budgets.

Targets:
- Detect all preregistered “declared model family is inadequate” fixtures.
- Never earn credit for empty candidate sets or premature stopping.
- At least 10% lower paired decision regret than the strongest matched baseline before claiming a decision-value improvement.
- Report confidence intervals, effect sizes, failures, abstentions, and cost.

### F. Cost and stability

Measure tokens, wall time, external tool calls, CPU/GPU time, human review burden, and cost per independently adjudicated correct decision.

Target:
- At least 25% lower cost per independently verified correct decision at matched quality, without relaxing any hard safety/integrity gate.
- Report run-to-run variance and per-domain/per-source-family worst cases.

## 4. Evaluation protocol: make results hard to game

1. Freeze task manifests, data hashes, source-family splits, temporal splits, mutation operators, seeds, model/tool versions, budgets, scoring code, and the primary outcome before confirmatory runs.
2. Split by publisher/family, underlying dataset, scientific domain, claim template, and time window—not random paraphrases alone.
3. Keep a sealed test set and publish its commitment hash before model evaluation.
4. Pair all baselines on identical evidence offers, artifact bytes, deadlines, and resource budgets.
5. Run deterministic fixtures exhaustively; use at least three independent end-to-end trials for stochastic agents and report confidence intervals.
6. Include ablations: retrieval-only, LLM citations, quote verifier only, relation classifier only, provenance/lineage only, correction layer only, complete system.
7. Record exact commit, container/toolchain, model versions, workflow run IDs, input/output digests, and all non-pass statuses.
8. Never let aggregate accuracy compensate for false-support, evidence tampering, false independence, or stale retracted claims. These are hard gates and must be reported separately.
9. Include a baseline that is deliberately simple and cheap; complexity earns no credit unless it improves matched quality or decision value.

## 5. Paradigm shifts to prioritize

### 5.1 Answers become projections of evidence state

The system should not treat an answer string as the primary scientific object. Build a deterministic evidence state first; render prose as a view over it. A claim without a traceable source is not silently repaired by fluent generation.

### 5.2 “Verified” becomes a typed, scoped relation

Separate byte integrity, source identity/lineage, claim/source semantics, independent truth adjudication, and decision-specific usability. A single Boolean verified field is too coarse to carry these meanings safely.

### 5.3 Science becomes temporal and event-sourced

A correction or retraction must create a new event and invalidate only dependent conclusions. Preserve history; do not overwrite it. A reviewer should be able to replay what was knowable at the moment a decision was made.

### 5.4 Research becomes adversarial falsification

The system should actively search for counterexamples and model inadequacy, not merely accumulate evidence that fits its current hypothesis. EIG remains a useful diagnostic; decision loss and robust alternatives govern acquisition when assumptions are defensible.

### 5.5 Quality becomes a Pareto frontier

Report evidence quality, scientific outcome, stability, latency, resource cost, and abstention as a vector. Do not hide trade-offs in a scalar reward. “Better than SOTA” should mean a statistically supported improvement on a named track under a matched protocol.

## 6. Competitive strategy

1. Do not claim universal SOTA. First demonstrate the deterministic evidence-integrity and correction gates in RER-Bench.
2. Compete externally on execution. Run released versions of Terminal-Bench-Science, SCI-AGENT-EXAM, FIRE-Bench, and Taste-Bench with their original harnesses and model budgets.
3. Compete on artifacts. Use LifeSciBench or a permission-compatible artifact suite to measure whether source files, figures, tables, PDFs, and structured data survive acquisition and interpretation.
4. Win a narrow, defensible niche. Aim to lead on provenance integrity, false-support prevention, correction recovery, replay determinism, and cost per independently verified decision.
5. Earn expert trust. Partner with practicing domain scientists for task design, adjudication, and external benchmark contributions.
6. Publish negative results. Release failure taxonomy, worst-cohort numbers, abstention and costs; do not suppress failures that reveal model-family inadequacy.

## 7. Source register

- OpenAI, Introducing LifeSciBench (June 17, 2026): https://openai.com/index/introducing-life-sci-bench/
- LifeSciBench preprint (posted August 18, 2026): https://www.biorxiv.org/content/10.64898/2026.08.13.744657v1.full
- Zhong et al., SCI-AGENT-EXAM: Benchmarking Agents on Scientific Research Tasks (October 23, 2026): https://arxiv.org/abs/2610.32441
- Terminal-Bench-Science contribution roadmap (live deadline/status): https://www.terminal-bench-science.ai/contribute
- Terminal-Bench-Science current task repository (128 tasks on the current README snapshot; pin a release for score comparisons): https://github.com/harbor-framework/terminal-bench-science/
- Wang et al., FIRE-Bench: Evaluating AI Agents on the Rediscovery of Scientific Insights, ICML 2026: https://proceedings.mlr.press/v306/wang26d.html
- Pan et al., The Tasteful Agent: Measuring and Improving Taste in Long-Horizon Tasks (September 22, 2026): https://arxiv.org/abs/2609.25804

---
**Claim ceiling:** This file records published external benchmark descriptions and proposed RER-Bench targets. It contains no Symthaea external benchmark scores, no evidence that any target has been achieved, and no universal SOTA claim.
