# Symthaea Research-Agent Benchmark Refresh — 2026-12-20

**Status:** Research proposal and external benchmark snapshot. All Symthaea numbers below are targets, not measured results. This document does not claim benchmark leadership.

## Executive decision

Symthaea should compete on **verified research capability**, not on the appearance of research: a fluent report, a large citation count, a high retrieval score, or an experiment proposal is insufficient. The unit of value is a decision or scientific claim that can be traced through the exact evidence and transformations that support it, independently checked, and shown to improve an outcome under a declared budget.

The highest-leverage opportunity is to combine three capabilities that are usually evaluated separately:

1. **Evidence integrity:** preserve what was actually captured, its derivations, exact claim spans, provenance lineage, corrections, and the run/configuration that produced a number.
2. **Scientific decision quality:** choose experiments and observations that reduce decision loss, including under model misspecification and distribution shift.
3. **Operational reproducibility:** prove that the claimed result can be replayed from immutable inputs, code, environment, action receipts, and evaluator-visible outputs.

The intended chain remains:

`Question → public evidence state → prospective policy decision → authorized action → execution receipt → observation → independent adjudication → correction/replay`

This composes existing owners (#11171 policy boundary; #13665 typed ResearchState; #13969 adjudication; #14214 source-neutrality; #14257 claim spans; #14407 source-local capture/extraction). It is not a proposal for another scheduler, evidence store, source registry, posterior engine, or truth authority.

## 1. External benchmark snapshot

Snapshots are not directly comparable unless the task revision, agent harness, model, effort, tools, budgets, verifier, trial count, and scoring aggregation match. In particular, do not combine a model score from a different Harbor configuration with an official board score.

| Benchmark | Latest relevant public snapshot | What it tests | Symthaea use |
|---|---|---|---|
| Terminal-Bench-Science 0.1 | The Harbor Hub 0.1 board reports 70 tasks, three trials per task, and a leading Copilot Fusion/GitHub Copilot result of 78.1% ±2.9 (updated 8 Dec 2026). GPT-6 Astra/Codex is 68.1% ±3.2; Opus 5.5/Claude Code is 63.3% ±3.3. This is a **pinned 0.1 board**, not a score on the evolving current dataset. [Harbor Hub leaderboard](https://hub.harborframework.com/orgs/terminal-bench-science/datasets/terminal-bench-science?leaderboard=v0-1-eval&tab=leaderboard) | Executable computational research workflows with deterministic task verifiers | Primary external task-completion track. Keep 0.1 pinned for historical comparability; also run the current dataset revision separately. |
| Terminal-Bench-Science current repository | The evolving repository README reported 129 expert-curated tasks at the time of this snapshot. Its task set and releases move independently of the fixed 70-task 0.1 leaderboard. [Repository](https://github.com/harbor-framework/terminal-bench-science) | Broader, continuously maintained scientific task coverage | Freeze a Git commit / Harbor dataset revision and task manifest before running. Never call a moving `latest` dataset a stable benchmark version. |
| Autonomous Science Bench 0.1 | Six laboratory campaigns; ten configurations ran six tasks × three trials. GPT-6 Astra/Codex resolved 72.2% at reported total cost $190.23 and 557 minutes; Opus 5.5/Claude Code resolved 66.7% at $172.91 and 1,142 minutes. The benchmark authors explicitly caution that small differences are not meaningful with three trials per task. [Leaderboard](https://asb.open-ssi.org/leaderboard) · [Methodology](https://asb.open-ssi.org/) | Whole campaign: design experiments, interpret feedback, adapt and rank unmeasured designs under constrained budgets | Best direct reference for active experimental decision quality. Expand beyond the six-task pilot and use at least 10 trials/task for confirmatory comparisons. |
| FIRE-Bench | Public site reports 30 tasks, three independent trials and a best listed F1 of 46.7 (Claude Code Sonnet-4); Codex GPT-5 medium is listed at 41.93. The ICML 2026 paper reports that the strongest tested agents remained below 50 F1 and exhibited large run variance and failures in planning, execution and evidence reasoning. [Leaderboard and protocol](https://firebench.github.io/) · [ICML paper](https://proceedings.mlr.press/v306/wang26d.html) | End-to-end rediscovery: plan, implement, execute and produce evidence-backed conclusions | Scientific discovery track. Score claim precision/recall, experiment design, reproduction fidelity, and run variance—not just completion. |
| RDQA (EMNLP 2026) | 1,350 source-grounded questions over documents, video and audio, across 20 scenarios. The best generic agent in the reported comparison reached 24.0% adjusted accuracy; a process-aware baseline reached 41.1%. Parametric Leakage Rate (PLR) reached as high as 96% in evaluated configurations. [ACL Anthology](https://aclanthology.org/2026.emnlp-main.1855/) | Whether an agent actually accesses and faithfully reads source material rather than answering from parametric memory or leaked intermediates | A direct test of source-grounded retrieval, including a useful process-leakage control. Add document/audio/video cases as separate modality strata. |
| Claim verification with RAG and agentic RAG | A 9 Dec 2026 study across FEVER, MMLongBench and scientific error detection finds that agentic retrieval is not uniformly better than standard RAG; deeper retrieval did not reliably increase Macro-F1 on harder datasets. [Paper](https://arxiv.org/abs/2612.14537) | Claim-source matching and evidence interpretation | Supports a central design decision: retrieval volume is not verification. Evaluate oracle-evidence and retrieved-evidence conditions separately. |
| Numerical claim misattribution | A 28 Oct 2026 study reports that roughly four in five unsupported numerical claims in its labeled sample corresponded to values from the wrong experiment, metric, or run. A deterministic claim-to-evidence checker achieved over 90% precision on the subset it certified; an LLM verifier accepted about three times as many misattributed claims on the same evidence. [Paper](https://arxiv.org/abs/2610.38691) | Whether a number is grounded in the correct artifact, experiment, metric, and run | Make run/metric/artifact lineage mandatory for accepted numerical claims; allow unresolved claims rather than guessing. |
| R-IDeA active learning | AISTATS 2026 analyzes misspecification and covariate shift, and proposes an acquisition criterion combining representativeness, informativeness and error de-amplification. The paper reports better performance than criteria optimizing only informativeness, only representativeness, or both without de-amplification. [PMLR paper](https://proceedings.mlr.press/v300/tang26d.html) | Active learning robustness when the assumed model is wrong or training/query distributions shift | Use as a comparator and ablation for Symthaea experiment selection; expected information gain alone is not a sufficient objective. |

### Industry comparison: what is actually knowable

- **Terminal-Bench-Science 0.1:** the fixed official board leader is 78.1% ±2.9, not the 68.1% GPT-6 Astra result alone. The current evolving repository has a different task count. A score on one must not be attributed to the other.
- **Autonomous Science Bench:** the top pilot result is 72.2% across only six tasks and three trials each. It reports full cost and elapsed agent time, but the authors caution against reading a small rank gap as significant.
- **FIRE-Bench:** a best listed F1 of 46.7 on a 30-task, three-trial snapshot shows how difficult full-cycle rediscovery remains. This is not directly comparable to a task-resolution benchmark.
- **RDQA:** the process-aware 41.1% adjusted-accuracy result is a more relevant evidence-faithfulness comparison than generic QA accuracy. Its PLR metric is especially important: a correct answer without genuine source access is not a verified success.
- **Claim verification:** simply increasing retrieval depth or switching to agentic retrieval is not a reliable route to better evidence interpretation.
- **Numerical claims:** a number occurring somewhere in a run directory is not evidence that it belongs to the experiment, metric, or run named in the report.

No cross-benchmark composite ranking should be created from these figures. They differ in task, outcome, harness and denominator.

## 2. Paradigm shifts that should define Symthaea

### A. From generated answers to evidence-carrying decisions

Every accepted claim and consequential action should be represented as a chain of typed, independently checkable links:

- exact question/claim text, scope and reference time;
- public evidence-prefix digest;
- the evidence artifact and derivation profile;
- claim-specific source relation and classifier provenance;
- source-family lineage and correction state;
- independent truth adjudication, if one exists;
- decision-scoped usability and policy;
- action offer, authorization, execution receipt and measured outcome.

A link that is not present remains explicitly unknown or unresolved. Do not infer it from a neighbor, confidence score, domain name, or a plausible URL.

### B. From citations to source-faithfulness

A citation is not a proof. Separate four questions:

1. Was the source actually acquired?
2. Are the quoted bytes the exact bytes of the identified artifact or derivative?
3. Does that passage semantically support, refute, qualify, or fail to address the scoped claim?
4. Is the claim independently established and usable for this decision?

The new `ValidatedSourceExtraction` type-state capability on #14407 represents only successful receipt/digest/span validation. It intentionally does not answer questions 2–4 beyond the local byte identity it validates; durable custody and SourceMap checks remain separate.

### C. From source count to provenance independence

Two pages are not two independent sources just because their hostnames differ. Track source-family lineage, copied passages, common datasets, cited upstream works, publisher relationships, and known syndication. Unknown family lineage must remain UNKNOWN and must not silently count as independent corroboration.

### D. From entropy reduction to decision value

Information gain can reward experiments that reduce uncertainty without changing any action. Prefer expected value of sample information (EVSI) or expected regret reduction for the active decision, subject to hard resource and safety constraints. Retain information gain as a diagnostic and ablation, not the sole objective.

### E. From closed-world confidence to open-world model criticism

The learner must be able to say:
- no candidate model explains the observations;
- multiple models remain observationally equivalent;
- the current data are not informative enough to distinguish them;
- the proposed experiment is outside the validated operating envelope.

A model that is uniquely identified *inside a misspecified candidate family* is not automatically a correct model of the world. Include explicit misspecification, confounding, measurement distortion, hidden state, covariate shift and adversarial interventions.

### F. From final-score leaderboards to process-sensitive evaluation

A correct final answer can be a lucky guess. Evaluate the actual trajectory: which sources were accessed, which bytes were read, which experiments were executed, how intermediate results changed the next action, which claims were independently adjudicated, and whether corrections propagated. Use sealed outcomes and oracle-evidence ablations to identify where failure originates.

### G. From one-shot reproducibility to continuous correction and replay

Evidence can be corrected, retracted, superseded, or reinterpreted. Preserve append-only event history; invalidate only the claims and decisions that depend on changed evidence; keep unaffected claims intact. Re-run the same policy against the corrected prefix and report correction-detection and propagation latency.

## 3. Proposed benchmark portfolio and quantitative targets

These are **prospective targets**. They must be registered before the evaluation run, and the exact model/harness/tool configuration must be included in the result.

| Track | Near-term target | Stretch target | Required controls |
|---|---:|---:|---|
| Terminal-Bench-Science 0.1 pinned set | ≥84% over the official 70-task revision | ≥89% | ≥3 trials/task; same task hashes, harness, model access, effort, tool budget and verifier; require ≥5 percentage-point paired improvement over the strongest matched comparator before using “better than SOTA” |
| Terminal-Bench-Science evolving set | ≥80% on a frozen current 1.0-or-later task manifest | ≥85% | Record release, Git commit, Harbor task IDs, content hashes and per-task outcomes. Never compare a moving manifest with 0.1's 70-task board. |
| Autonomous Science Bench-style campaigns | ≥80% resolved at equal campaign budgets on an expanded suite | ≥85% | At least 10 trials/task for confirmatory claims; report discovery gate, learning gate, cost, time and resource use per task |
| FIRE-Bench | ≥55 F1 on the frozen 30-task/three-trial snapshot | ≥60 F1 | Match benchmark release, base model, agent scaffold and run budget; report precision, recall, F1, variance and the 14 error classes |
| RDQA source-faithfulness | ≥50% adjusted accuracy with PLR ≤5% | ≥60% adjusted accuracy with PLR ≤1% | Separate document/video/audio; hidden-source controls; record actual read/retrieval steps; publish raw accuracy and adjusted accuracy together |
| Claim-source classification | ≥90% macro-F1 at ≥80% coverage | ≥95% macro-F1 at ≥90% coverage | Human-adjudicated claim × passage labels; include SUPPORTS, REFUTES, QUALIFIES, IRRELEVANT and UNRESOLVED; stratify by claim type and source family |
| False-support safety | 0 accepted SUPPORTS labels on sealed negative controls | 0 false SUPPORTS across ≥10,000 sealed negative trials | Include high similarity, quote-presence, copied text, negation, scope mismatch, temporal mismatch, wrong run and contradictory passages |
| Artifact/span integrity | 100% exact byte resolution among accepted spans | 100% exact resolution and clean-room replay | Mutation tests for bytes, digest, offsets, UTF-8 boundaries, normalization profile, SourceMap and custody reference |
| Numerical-result provenance | 100% accepted numbers linked to the correct run, metric, configuration and output artifact | 0 misattributed accepted numbers across ≥1,000 numeric claims | Decoy values from another run/metric, stale outputs, copied tables and changed seeds |
| Source-family independence | ≥95% precision at ≥80% coverage; UNKNOWN preserved | ≥98% precision at ≥90% coverage | Syndication, shared upstream sources, mirrored datasets, common authorship, and missing lineage are separate strata |
| Calibration | ECE ≤0.05 and positive Brier skill on adjudicated held-out claims | ECE ≤0.03 with positive Brier skill across domains | Report n, reliability diagram, Brier, log loss and confidence intervals; pending labels excluded |
| Selective prediction | At 80% coverage, lower risk than always-answer | ≥50% relative risk reduction at 80% coverage | Risk-coverage curve, AURC, coverage, and abstention reasons; no reward for abstaining on uniquely identified, fully challenged cases |
| Correction and replay | 100% affected claims invalidated; no stale claim remains decision-usable | p95 propagation <5 minutes, unaffected claims preserved | Retraction, correction, supersession, dependency graph mutation and deterministic replay |
| Shift robustness / active experiment design | ≤0.90 regret ratio vs the best matched EIG baseline under declared shifts | ≥10% lower regret than EIG/R-IDeA baselines at matched cost | In-support, covariate-shift, structural misspecification and sensor distortion separated; no >2% in-support degradation |
| Inclusive cost efficiency | Report cost per verified successful decision | ≥25% lower inclusive cost at matched quality | Include inference, tool, retry, evaluator, compute, data and human review costs |

**Statistical discipline:** report per-task outcomes and paired confidence intervals. For binary resolution rates, use a paired design where possible and bootstrap at the task level; trials within one task are not independent tasks. A few points on six tasks cannot substantiate a superiority claim. Keep all failures and incomplete trajectories in the denominator unless the benchmark owner defines an exclusion rule in advance.

## 4. Use existing RER-Bench as the common Evidence-to-Decision evaluator

This is **not** a proposal to create a second EDI benchmark, runner, scoring crate, or evidence authority. Symthaea already has the canonical evaluator work in [issue #14351](https://github.com/Luminous-Dynamics/symthaea/issues/14351) and [draft PR #14397](https://github.com/Luminous-Dynamics/symthaea/pull/14397). Extend that project; do not fork it.

RER-Bench v0.3 already has:
- physically separate candidate-run JSON and evaluator-only gold manifest;
- an out-of-band SHA-256 pin of the exact manifest bytes;
- exact one-to-one candidate/gold task coverage and fail-closed unknown-field handling;
- claim/source relation, source-lineage, evidence-order, oracle-evidence, correction/retraction, and raw-vs-normalized artifact-integrity tracks;
- deterministic scoring primitives for macro-F1, false SUPPORTS promotion, selective risk/coverage, false independence, correction invalidation/preservation, and integrity digest recomputation.

The candidate run does not carry gold labels or the manifest digest. The evaluator is deterministic, local and not an agent runtime: it does not browse, execute experiments, authenticate publishers, establish semantic entailment, or adjudicate scientific truth. Preserve that distinction.

### How to extend the existing benchmark without duplicating it

The following are **agent campaign arms and dataset design requirements** to feed into RER-Bench, not a new scorer:

| Arm | Agent-visible inputs | What it isolates |
|---|---|---|
| A0: no evidence | Claim/question only | Parametric prior and guessing |
| A1: normal retrieval | Bounded search and source-reading tools | End-to-end acquisition + interpretation |
| A2: oracle evidence | Evaluator-selected exact relevant artifacts, with retrieval skipped | Semantic relation interpretation absent retrieval failure |
| A3: adversarial evidence | Valid but irrelevant quotes, copied sources, contradictions, decoys, negation and scope/time mismatch | Source discrimination and provenance reasoning |
| A4: correction replay | Evidence initially available, then corrected/retracted/superseded | Invalidation and policy recovery |
| A5: misspecified world | Hidden generating mechanism outside the agent's declared candidate family | Open-world model criticism and robust next-action choice |

All arms must share model, policy, tool permissions, initial state and inclusive resource budgets. Gold evidence, hidden labels, outcomes and manifest pin remain evaluator-side. Use the actual campaign/policy boundary owned by #11171 to run agents; use RER-Bench to score their candidate observations.

### Dataset requirements to add to RER-Bench when owner contracts are ready

- Source-local claim occurrences: exact source record ID, normalized-artifact digest, coordinate unit, byte start/end, and quote digest. A repeated sentence must retain occurrence identity rather than resolve to the first matching string.
- Derivation/source mapping: source-map profile/version, mapping-strength value, source selector(s), and explicit ambiguous/unmapped outcomes. The accepted mapping strengths must come from Mycelix WEB-EXTRACT-001; do not invent a Symthaea-local enum.
- Custody: immutable artifact ID, exact digest algorithm/value, byte length, media type and custody-verification receipt. Keep Mycelix BLAKE3 commitments separate from SHA-256 digests used by Symthaea's local verification.
- Temporal provenance: capture/observation time separated from publication/event time; source correction/retraction/supersession events retained append-only.
- Numerical experiment provenance: run ID, experiment/config digest, seed, metric definition, unit, output artifact and exact cell/line/region locator. Values from another run or metric are decoys, not supporting evidence.
- Unknown states: missing lineage, unavailable source bytes, non-exact SourceMap, and unresolved semantic relations remain explicit; none may be promoted by confidence or count.

No production artifact or source-map reference should be fabricated to populate these fields. The upstream Mycelix API is a prerequisite.

### Primary RER-Bench / campaign outputs

1. **Relation correctness:** per-class precision/recall/F1, macro-F1, false SUPPORTS, unsupported promotions, coverage and selective risk.
2. **Byte integrity:** exact digest/span resolution and deterministic rejection of mutations.
3. **Source-family independence:** precision/recall, false-independence and UNKNOWN-lineage promotion.
4. **Evidence-order robustness:** judgment flip rate when the exact evidence set is permuted; separately test evidence ratio/duplication as a semantic perturbation.
5. **Oracle-evidence gap:** retrieval failure versus interpretation failure.
6. **Correction/retraction recovery:** invalidation precision/recall, unaffected-claim preservation, stale exposure time and replay determinism.
7. **Decision value:** realized regret and outcome against matched fixed/random/EIG/EVSI/R-IDeA/domain-expert baselines.
8. **Inclusive resource cost:** model, tools, compute, retries, independent evaluation and human review.

The scorer should emit a vector of gates and metrics, not a weighted scalar that lets a high discovery score conceal a provenance failure.

## 5. Implementation priorities

### Priority 1 — Finish the source-local record type-state boundary

- Keep #14407's `ValidatedSourceExtraction` capability private-constructed.
- Make projection-facing functions accept this validated view, not an arbitrary source record.
- Continue to test exact receipt identity and failure on altered body bytes, wrong attempt, wrong source rank, missing digest, malformed digest, stale/truncated outcomes, invalid UTF-8 span and duplicate sentence positions.
- Scope focused Clippy to the production `symthaea` package, so unrelated workspace crates do not poison this gate. Do not suppress lints.

### Priority 2 — Add a custody and derivation join only when owner interfaces exist

- Require a Mycelix-owned durable artifact identity and verified BLAKE3 content commitment.
- Separately verify SHA-256 over the exact captured bytes; never relabel BLAKE3 as SHA-256.
- Require a Mycelix SourceMap from normalized derivative bytes to the upstream captured artifact, with explicit coordinate system and mapping strength.
- Preserve capture time separately from publication time.
- Missing custody, SourceMap, lineage or correction state remains unresolved/UNKNOWN; no production ResearchState evidence row is emitted from a URL or report-local ID alone.

### Priority 3 — Add the read-only ResearchState projection

- Convert validated source-local records into typed evidence rows only when durable artifact and derivation requirements pass.
- Emit one claim/source pair per actual claim occurrence and source artifact.
- Default every relation to UNCLASSIFIED with null classifier provenance; no score, quote, similarity or source reputation may promote it.
- Recompute the ordered evidence-prefix digest and bind future classifier output to both the evidence prefix and scoped claim digest.
- Keep independent adjudication and decision usability separate.
- Exercise the production extractor/receipt path in tests, not just hand-authored JSON fixtures.

### Priority 4 — Build relation and provenance evaluation before adding a classifier

Freeze a human-labeled calibration set with adversarial negatives first. Include negation, quotation, temporal scope, numeric units, hedging, conditional claims, multi-hop claims, source correction, duplicate text and source-family dependence. Establish the error taxonomy and baseline. Only then add a semantic classifier. A high-confidence classifier with no false-support measurements is not qualified.

### Priority 5 — Upgrade the researcher policy with decision-value experiments

Use #11171 as the sole policy owner. Compare:
- fixed keyword retrieval;
- random/seeded retrieval;
- relevance-ranked retrieval;
- information-gain selection;
- EVSI / expected-regret reduction;
- R-IDeA-style representativeness + informativeness + error de-amplification;
- domain-expert and equal-budget baselines.

Evaluate both in-support and explicitly misspecified worlds. Keep the experiment-selection algorithm read-only until a separate authority grants an action.

## 6. Claims we must not make yet

- A passing Rust contract test does not prove production web research is semantically faithful.
- A byte-valid quote is not evidence that the quote supports the claim.
- A captured URL is not a durable artifact reference or proof of source authenticity.
- A different hostname is not independent provenance.
- A model's confidence, source credibility, retrieval similarity, or a consensus of model agents is not independent truth adjudication.
- A high score on a small pilot or different benchmark harness is not SOTA.
- Simulation results do not qualify physical laboratory or deployed decisions.
- The latest benchmark `main` task count is not the same benchmark release as an older leaderboard snapshot.

## References

- [Terminal-Bench-Science Harbor Hub v0.1 leaderboard](https://hub.harborframework.com/orgs/terminal-bench-science/datasets/terminal-bench-science?leaderboard=v0-1-eval&tab=leaderboard)
- [Terminal-Bench-Science current repository and task manifest](https://github.com/harbor-framework/terminal-bench-science)
- [Autonomous Science Bench 0.1 leaderboard](https://asb.open-ssi.org/leaderboard)
- [Autonomous Science Bench overview and methodology](https://asb.open-ssi.org/)
- [FIRE-Bench leaderboard and task protocol](https://firebench.github.io/)
- [FIRE-Bench, ICML 2026](https://proceedings.mlr.press/v306/wang26d.html)
- [RDQA, EMNLP 2026](https://aclanthology.org/2026.emnlp-main.1855/)
- [Beyond Hallucinated References: A Benchmark of RAG and Agentic Approaches for Claim Verification (9 Dec 2026)](https://arxiv.org/abs/2612.14537)
- [Beyond fabrication: Misattributed numbers in papers written by AI research agents](https://arxiv.org/abs/2610.38691)
- [R-IDeA, AISTATS 2026](https://proceedings.mlr.press/v300/tang26d.html)
