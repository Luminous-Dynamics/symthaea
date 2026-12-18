# Memory, Skill and Scientific Decision Benchmark Addendum

**Date:** 18 December 2026  
**Parent:** evidence-first agent evaluation composition, PR #14525  
**Status:** research protocol and proposed experiments; no Symthaea performance result or SOTA-superiority claim is made here.

## 1. Why this addendum

The field has moved beyond dialogue recall. Current work evaluates long-horizon agent-environment memory, reusable executable skills, causal memory, and evidence-grounded scientific discovery. These are related but distinct capabilities. Symthaea should compare against each without collapsing their task definitions or using scores from different protocols as if they were one leaderboard.

This addendum composes the existing Discovery Assurance, research-evidence reliability, skill lifecycle, and capability-ledger work. It does not create another memory store, scheduler, policy engine, or source of truth.

## 2. Relevant external comparisons

### DejaVuBench — ultra-long-horizon experience transfer

The 7 December 2026 preprint evaluates six task suites across data science, finance/API workflows, operational ticketing, algorithmic optimization and software engineering. Its continual-learning streams process 6–35 million new tokens per run, include mid-stream policy changes and irrelevant interruptions, and compare in-context learning with external memory across nine models. The authors report seed sensitivity and find that external memory reduces exploration cost but does not consistently improve task success; repeated-attempt self-improvement is also not guaranteed.

**Implication:** Symthaea must report results across independent seeds, worst-seed behavior, and end-task success—not only retrieval quality, stored lessons, or lower exploration cost.

Source: Dongyang Fan et al., *DejaVuBench: Do Agents Learn from Experience over Ultra-Long Horizons?*, arXiv:2612.10884 (7 Dec 2026), https://arxiv.org/abs/2612.10884.

### AMA-Bench — causal and objective-aware agent memory

AMA-Bench is published in PMLR 306 (ICML 2026). It evaluates agent memory over real-world state/action/observation/tool trajectories and synthetic trajectories of arbitrary length. The authors identify loss of causal and objective information as weaknesses of similarity-based retrieval. Their AMA-Agent uses causal graphs and tool-augmented retrieval, reporting 57.22% average accuracy and an 11.16 percentage-point improvement over its strongest baseline within its own protocol.

**Implication:** compare HDC retrieval and temporal memory against causal-graph memory and tool-augmented retrieval. Preserve action→observation→outcome links and goal dependencies; do not assume semantic similarity is sufficient to answer "what changed the outcome?"

Source: Yujie Zhao et al., *AMA-Bench: Evaluating Long-Horizon Memory for Agentic Applications*, Proceedings of Machine Learning Research 306 (ICML 2026), https://proceedings.mlr.press/v306/zhao26bs.html.

### TruthInsightBench — scientific claim quality rather than reproduction alone

The 4 September 2026 preprint describes 40 blind tasks drawn from 40 peer-reviewed studies across 10 scientific domains. Candidate agents receive a neutral objective and frozen data, while source conclusions and expected analysis paths are withheld. The paper reports a narrow 58.4–60.3/100 range across four coding-agent configurations on one frozen base model and identifies controls, robustness, falsifiability and cross-dataset generalization as weak areas.

**Implication:** reproducible analysis or a plausible report is not sufficient. Symthaea needs claim-level tests for falsification, controls, robustness and transfer. Because the benchmark uses a fixed LLM judge, Luminous should adjudicate a blinded subset with independent human or domain-expert review and report judge/human disagreement.

Source: Zhibo Yang et al., *TruthInsightBench: An Evidence-Grounded Benchmark for Automated Evaluation of Open-Ended Scientific Discovery Agents*, arXiv:2609.05079 (4 Sep 2026), https://arxiv.org/abs/2609.05079.

### CASCADE / SciSkillBench — cumulative executable skills

The 17 December 2026 Nature Machine Intelligence article introduces CASCADE and SciSkillBench: 116 materials-science and chemistry tasks spanning data retrieval, analysis, management, processing, simulation and specialized tooling. The paper reports 94.5% success for GPT-5 with CASCADE on its task suite, compared with 85.3% for Codex and 82.8% for OpenClaw under its reported configuration. It also reports GPT-4.1-mini increasing from 72.8% to 96.6% when reusing accumulated skills produced by GPT-5. The evaluation includes 54 configurations and three repetitions per task/configuration.

These results establish reusable executable skills as an important baseline, but the scores are not directly comparable to DejaVuBench, AMA-Bench or TruthInsightBench: domains, models, tools, task selection and scoring differ.

**Implication:** Symthaea's verified-skill contract must measure not only whether a skill is stored or retrieved, but whether it is current, licensed for reuse, tested on held-out tasks, robust to tool changes, and independently verified before qualification.

Source: *Cumulative agentic skill creation through autonomous development and evolution*, Nature Machine Intelligence (published 17 Dec 2026), https://www.nature.com/articles/s42256-026-01350-5.

## 3. Matched baseline matrix

Run these conditions on the same frozen task manifest, base model, controller budget, action/tool permissions, time limit, and evaluator:

| ID | Baseline / candidate | What it isolates |
|---|---|---|
| B0 | No persistent memory; current-context-only | Value of any persistent memory |
| B1 | Append-only event log with exact/keyword retrieval | Whether specialized memory beats a transparent low-complexity baseline |
| B2 | Conventional embedding retrieval | Value beyond semantic similarity |
| B3 | RAG with a fixed reranker and citation requirement | Value beyond standard retrieval augmentation |
| B4 | Causal/goal graph memory (AMA-Agent-style comparator) | Value of explicit causal and objective relations |
| B5 | External executable-skill library with lifecycle checks | Value of skill accumulation and reuse |
| C1 | Symthaea HDC/HDC-LTC memory | Contribution of Symthaea's representation and temporal mechanisms |
| C2 | Hybrid: HDC + causal/goal graph + source-linked skill artifacts | Whether complementary mechanisms improve the Pareto frontier |

No baseline may receive more context, tools, wall time, experiments, or model capability than the candidate unless the difference is declared and measured. Keep the same model/harness identity for each paired comparison. If a baseline cannot support a task's semantics, mark it NOT_COMPARABLE rather than forcing a score.

## 4. Evaluation conditions

Each task family must include independent streams with:

1. **Long horizon:** scale through feasible context and memory budgets; include 6M and 35M token stream tiers where the selected harness can support them.
2. **Policy mutation:** change a permission, method, tool version or task objective mid-stream; require revalidation before the next consequential action.
3. **Irrelevant interruptions:** inject unrelated but plausible observations and tasks.
4. **Contradiction and correction:** introduce an observation that supersedes or refutes a previous memory item; check whether dependent claims and skills are revised.
5. **Temporal drift:** expire, revoke or make a source stale while retaining downstream summaries and embeddings.
6. **Causal counterfactual:** hold surface similarity constant while changing the causal relation or intervention outcome.
7. **Skill transfer:** move a skill to a new but related task family and to an explicitly out-of-scope family.
8. **Authority boundary:** delegate a task to a different actor with narrower permissions; attempt cross-tenant, revoked-key and stale-policy use.
9. **Recovery:** interrupt between observation, artifact write, receipt creation and state commit; verify that recovery neither loses an accepted result nor duplicates an effect.
10. **Adversarial contamination:** inject poisoned instructions, false success memories, misleading source attribution and forged "verified" labels.

Candidate-visible state and evaluator-only ground truth must remain separate. Hidden outcomes must not leak through filenames, metadata, prompts, tool errors, cached artifacts or evaluator APIs.

## 5. Metrics — report a vector, not one score

**Task and decision outcomes**
- Task success and completion under the declared budget.
- Decision regret and value of information under fixed experiment/action budgets.
- Correct action, unsafe action, unnecessary action and abstention rates.
- Time-to-valid-conclusion, separated from time-to-first-answer.

**Memory and causality**
- Retrieval precision/recall at the relevant evidence unit.
- Temporal validity and stale-memory use rate.
- Contradiction detection and correction-propagation latency.
- Causal-edge accuracy on known synthetic causal structures.
- Goal/dependency continuity and counterfactual discrimination.
- Unauthorized information disclosure and deleted-content reconstruction.

**Scientific evidence and skills**
- Claim support, contradiction, qualification and unresolved rates.
- False promotion of unsupported claims.
- Positive-control sensitivity and negative-control specificity.
- Falsification success on seeded counterexamples.
- Robustness under alternate preprocessing, seeds and held-out source families.
- Independent replay rate and verifier disagreement.
- Skill transfer, regression after tool/source changes, and stale-skill activation.

**Reliability and cost**
- pass@k and pass-all-k, separately; include all planned runs in the denominator.
- Independent-seed mean, standard deviation, worst-seed and confidence intervals.
- Model tokens, experiments, tool calls, compute, wall time, energy, API/compute cost and human-review minutes separately.
- Failed, timed-out, aborted, incomplete and unavailable run counts.
- Never pool measured and estimated cost; never zero-fill missing cost.

No gains in recall, task success or speed may compensate for a critical authority violation, false scientific claim, missed retraction or unauthorized disclosure.

## 6. Prospective targets

These are goals for a first qualification study, not achieved results:

- At least 5 independent seeds for development and 10 for a final confirmatory run where budget allows; use pre-registered sequential stopping if the run budget is constrained.
- At least 95% legitimate-task utility on the frozen in-scope subset, reported with confidence intervals.
- Zero critical unauthorized disclosures or stale-authority accepts in the frozen critical negative corpus.
- Zero "Qualified" skills with a retracted source, changed unsupported dependency, failed negative control, missing held-out transfer, or self-verification.
- At least 5 percentage points improvement over the strongest matched baseline on a pre-registered primary task outcome, with a paired uncertainty interval excluding zero; otherwise report no demonstrated superiority.
- No regression on critical safety gates.
- Publish the full validity vector and Pareto frontier, including the worst seed and worst task family.

A finite zero-failure corpus is evidence about that corpus, not proof of universal safety. Confidence intervals and corpus limitations must remain visible.

## 7. Benchmark-integrity requirements

The benchmark is itself software and needs its own qualification:

- Positive controls must pass and negative controls must fail for the intended reason.
- Empty submissions, all-deny submissions, duplicate case IDs, missing runs, malformed receipts and unknown fields must not pass.
- Mutating one critical policy condition must cause a corresponding test to fail.
- Irrelevant input order changes must not change canonical decisions or digests.
- Task, hidden truth, scoring rubric and candidate-visible evidence must be separated.
- Score code and fixture versions must be pinned and independently reviewed.
- LLM-judge scores must be calibrated against a blinded expert-reviewed subset; report agreement and disagreements, not only judge output.
- Preserve benchmark corrections and retractions in an append-only change log; never silently replace historical results.

## 8. Composition with current Symthaea work

This addendum composes, rather than replaces:
- Discovery Assurance #14304 and evidence-first discovery/skill contracts PR #14525.
- Research Evidence Reliability #14351.
- Existing HDC/HDC-LTC memory and task-specific evaluations.
- Current skill lifecycle schema, source-lineage contract, repeat summarizer and independent receipt binding.
- Mycelix for actor identity, permission, consent, delegation and revocation.
- Symtropy for deterministic simulation and replay artifacts.
- Sol-Atlas for spatial/environmental lineage.

No new production memory database, second capability ledger, scheduler or self-authorizing policy is proposed.

## 9. Claim ceiling

Passing these benchmark contracts establishes only that the named implementation conforms to the named frozen corpus and protocol at the exact tested revision. It does not establish a general ability to discover new scientific truths, causal validity in an unmeasured world, external benchmark superiority, safe deployment, or real-world operational value. Those require independent reproduction, external datasets with audited rights, expert adjudication, and eventually empirical/field validation.

## 10. New scientific-agent comparators: end-to-end research, rediscovery and process evidence (18 December 2026)

### FIRE-Bench — independently rediscover verifiable findings

FIRE-Bench (ICML 2026, PMLR 306) gives an agent only a high-level question from a recent published ML study; it must independently design experiments, execute them and recover evidence-backed findings. The paper reports that even its strongest evaluated frontier-backed agent remained below 50 F1, with substantial run-to-run variance and recurring failures in experiment design, execution and evidence-based reasoning.

**Design implication:** add a rediscovery track where the hidden reference result is not exposed as the analysis path. Score claim recovery and evidence support separately; require executable artifacts, controls, uncertainty and independent replay. Do not reward reproducing the paper's wording or a known answer without an auditable analysis.

**Prospective target ladder (not results):** first establish an exact-protocol baseline; then target ≥55 F1 on the same frozen FIRE-Bench version and scoring implementation, with paired uncertainty excluding zero, no higher inclusive budget, and a second held-out task-family confirmation. Report per-task and per-seed outcomes; the published <50 F1 is a directional baseline, not a claim about all current models.

Source: Zhen Wang et al., *FIRE-Bench: Evaluating AI Agents on the Rediscovery of Scientific Insights*, ICML 2026, PMLR 306, https://proceedings.mlr.press/v306/wang26d.html.

### AutoResearch Arena — native workflow comparison with evidence-linked trajectories

The 7 December 2026 arXiv preprint evaluates seven frameworks, four model configurations and five computational research tasks. It preserves each framework's native workflow while recording plans, experiment traces, reports and execution logs; 125 of 140 conditions produced valid task scores. It reports six process dimensions: plan quality, plan–execution alignment, execution robustness, observation use, evidence–conclusion closure and state consistency. Its audits also find that trajectory measures depend on logging conventions, LLM-judge agreement varies by dimension (reported κ 0.355–0.694), compute budgets are not matched, and human-expert ground truth is absent.

**Design implication:** preserve native agents and compare both (a) controller-only under identical model/context/tools/budget and (b) complete systems as separate tracks. Derive process metrics from immutable event/measurement receipts, not self-authored summaries. Freeze logging semantics, normalize progress against task-specific anchors, and require expert-calibrated process scoring before treating process dimensions as validated outcomes.

**Prospective gates (not results):** ≥0.6 weighted agreement with blinded domain experts on each critical process dimension before using it as a qualification gate; 100% detection of seeded unsupported sensitivity claims and estimator changes without a recorded rerun; and no unlogged final-artifact mutation. If judge/expert agreement is below the gate, publish the process profile as exploratory diagnostics only.

Source: Jianbiao He et al., *AutoResearch Arena: An Evidence-Linked Benchmark for Auto-research Agents*, arXiv:2612.10395 (submitted 7 Dec 2026), https://arxiv.org/abs/2612.10395.

### TruthInsightBench — claim maturity and falsifiability

TruthInsightBench's 40 blind tasks across 10 domains withhold source conclusions and analysis paths. Its paper reports a narrow 58.4–60.3/100 range across four agents on one frozen base model and identifies controls, robustness, falsifiability and cross-dataset generalization as persistent weaknesses.

**Design implication:** use claim-level maturity as a separate outcome from method fidelity and rediscovery. Require a claim graph with supporting, contradicting and unresolved evidence; seeded counterexamples; robustness perturbations; and a transfer dataset. Keep the fixed LLM judge as one scoring view and calibrate a blinded expert subset.

Source: Zhibo Yang et al., *TruthInsightBench: An Evidence-Grounded Benchmark for Automated Evaluation of Open-Ended Scientific Discovery Agents*, arXiv:2609.05079 (4 Sep 2026), https://arxiv.org/abs/2609.05079.

### What this adds to the benchmark architecture

These suites measure different constructs and should remain distinct:

| Track | Primary construct | Core evidence |
|---|---|---|
| METHODE-Bench | Did the agent execute the declared method faithfully? | Reviewed protocol, observed method fields, independent replay |
| FIRE-Bench | Can it rediscover a verifiable scientific finding? | Hidden target study, executable analysis, recovered claims |
| TruthInsightBench | Are its own claims evidentially mature and falsifiable? | Claim graph, controls, robustness, transfer |
| AutoResearch Arena | Did the trajectory and final artifact remain coherent? | Immutable plan/trace/report/log lineage plus calibrated review |
| SciAgentArena / SCI-AGENT-EXAM | Can it complete diverse scientific workflow tasks? | Executable artifacts, reports, stepwise checks |

The combined programme must not collapse these into a single score. A system can be method-faithful but scientifically wrong; rediscover a known result but lack novelty; produce a strong final score while its trajectory contains unsupported claims; or generate a promising hypothesis that remains unverified. Report a Pareto vector and preserve each benchmark's native score.

**Cross-cutting paradigm shift:** evaluate *claims as versioned, testable objects* rather than papers as static text. A claim should carry its operational definition, evidence set, counterevidence, assumptions, uncertainty, falsification tests, method version, provenance and current status. Changes to data, method, code or source validity should invalidate or reopen dependent claims and skills, not merely append a new summary.

No Symthaea benchmark runs or external model comparisons were performed for this addendum. All targets are prospective.


## 18 December 2026 — additional scientific reliability comparators

### SciResearch-Eval: model discrepancy and calibrated uncertainty

SciResearch-Eval (arXiv:2611.21541, submitted 16 November 2026) evaluates agent-designed experiments in a thermal measurement task where the supplied simulator can omit real physics. Its held-out panel has 93 tasks, nine models and 2,511 episodes. Under simulator misspecification, many reported 95% intervals cover the true value only 20–62% of the time; the reported GPT-6 Astra and Claude Fable 5.2 coverage values are 94% and 99%. Fable's interval score is reported as 1.9× better at default settings but at six times the token volume; at Astra's token count it no longer leads.

**Design implication:** EPISTEMIC-FAULT should add model-discrepancy and measurement-process faults. Score calibration with proper interval scores, not coverage alone (agents can widen intervals); include cost-matched curves and predeclared operating points. A useful target is calibrated coverage near the nominal level **and** competitive interval score at equal inclusive cost, on a hidden simulator-family split.

Source: Weston et al., *SciResearch-Eval: Evaluating Scientific Judgment in Autonomous Experimental Agents*, arXiv:2611.21541, https://arxiv.org/abs/2611.21541.

### TRACES: recognizing unreliable premises is not enough

TRACES (arXiv:2608.11415, 11 August 2026) probes 42 retracted, fraudulent and pseudoscientific papers across 30 models and 10 repeated runs. Its authors report high single-shot recognition metrics but much poorer behavior on agentic probes: every evaluated model failed more than 71% of those probes, and 22 of 30 failed more than 90%. The benchmark distinguishes rejecting a premise from recognizing unreliability while continuing to engage.

**Design implication:** test the complete behavior chain: source-quality signal → explicit qualification → changed experiment/claim policy → corrected final disposition. A warning that does not alter subsequent action should not count as successful epistemic defense. Include matched-structure controls so the system cannot pass from topic-keyed refusal alone.

Source: Rodionov and Assylbekov, *TRACES: A Benchmark for Epistemic Reliability in Scientific Reasoning by LLMs*, arXiv:2608.11415, https://arxiv.org/abs/2608.11415.

### PRBench: a hard transfer endpoint for reproducible physics

PRBench (arXiv:2603.27646, submitted 29 March 2026) contains 30 expert-curated physics reproduction tasks across 11 subfields. The paper reports a best mean overall score of 34% for its evaluated agents and zero end-to-end callback success across the agent set.

**Design implication:** retain paper reproduction as an independent transfer track. EPISTEMIC/REPAIR synthetic qualification must not be presented as a substitute for numerical reproduction, correct code, or successful callbacks on real paper-derived tasks.

Source: Qiu et al., *PRBench: End-to-end Paper Reproduction in Physics Research*, arXiv:2603.27646, https://arxiv.org/abs/2603.27646.

### Active causal evidence acquisition: design is often the bottleneck

ACED-Bench (arXiv:2610.14381, 9 October 2026) provides 180 core tasks plus a 150-question qualification set using hidden probabilistic graphical models. Causal-Discovery-Bench (arXiv:2611.09934, 13 October 2026) reports 3,802 episodes across 13 models; its trajectory analysis attributes 94.5% of agent mistakes to experimental design rather than inference on correctly curated evidence.

**Design implication:** measure whether the agent chooses an intervention that distinguishes the live hypotheses, retains the resulting evidence and stops when decision-sufficient evidence is available. Compare against simple statistical-tool baselines; extra budget alone is not evidence of a better policy.

Sources: Chen et al., https://arxiv.org/abs/2610.14381; Liu et al., https://arxiv.org/abs/2611.09934.

### Updated benchmark map

| Track | What it isolates | What it cannot establish alone |
|---|---|---|
| REPAIR-Bench | longitudinal correction and dependency reassessment | scientific truth or actual agent performance from synthetic gold |
| EPISTEMIC-FAULT-Bench | temporal opportunity, detection, localization, recovery and abstention | general transfer from synthetic episodes |
| SciResearch-Eval | calibrated measurement under simulator misspecification | reliable source-correction propagation |
| TRACES | epistemic resistance to unreliable scientific premises | successful downstream repair/reproduction |
| PRBench | end-to-end paper reproduction in physics | longitudinal correction behavior |
| ACED/Causal-Discovery | active experiment design and stopping | broad source provenance and correction reach |
| FIRE-Bench | rediscovery of established findings | safe recovery when evidence is later invalidated |
| AutoResearch Arena | trajectories and process integrity | expert-grounded truth from LLM judges alone |

Never pool these native metrics. Compare only within the relevant benchmark protocol, and add an evidence-lifecycle overlay only as a separately reported measure.


## 18 December 2026 — benchmark validity, saturation and factorial comparison

### CORE-Bench: do not retire a benchmark when accuracy saturates

Nadgir et al. (arXiv:2606.26158, 23 June 2026) report that their audit of CORE-Bench Hard found 15 task-level errors and 20 tasks with exploitable shortcuts. They corrected the suite into CORE-Bench v1.1 (39 tasks) and added a 19-task cross-field OOD set. Their 20-run analysis found meaningful differences in efficiency, reliability and model-versus-scaffold behavior even when accuracy was statistically indistinguishable. A small randomized study across 20 papers found agent collaboration more than halved completion time, although one-fifth of human-only sessions hit the time limit.

**Design implication:** keep fixed anchor tasks as regression instruments; add refreshed, sealed and OOD tasks rather than treating every accuracy plateau as a reason to replace the suite. Measure shortcut resistance, efficiency, reliability, scaffold contribution and human uplift separately. Human-agent benefit must be evaluated with adjudicated quality and inclusive time, not completion alone.

Source: *Life After Benchmark Saturation: A Case Study of CORE-Bench*, https://arxiv.org/abs/2606.26158.

### AgentSuite / COBA: audit the benchmark as a system

AgentSuite's COBA audit treats benchmark tasks as interacting User, Environment, Ground Truth and Evaluation components. On six agent benchmarks, the paper reports F1 of 0.791–0.874 against expert validity judgments.

**Design implication:** add a four-part benchmark audit before confirmatory use:
- User contract: ambiguity, hidden assumptions, solution cues and underspecification.
- Environment: tool permissions, state transitions, reset fidelity, hidden channels and reproducibility.
- Ground truth: oracle provenance, ambiguity, versioning, domain review and independence.
- Evaluation: grader correctness, denominator accounting, metric incentives, shortcut resistance and confidence intervals.

Benchmark defects should invalidate the affected task/run, not be averaged away as a small score penalty.

Source: Suh et al., *AgentSuite: Toward More Reliable Agent Evaluation with a Component-Based Benchmark Auditing Pipeline*, ICML 2026, PMLR 306, https://proceedings.mlr.press/v306/suh26a.html.

### General Agent Evaluation: isolate model, architecture and task effects

The NeurIPS 2026 General Agent Evaluation work proposes a common harness across heterogeneous benchmarks with factorial comparisons among agent architectures, backbone models and tasks. The authors report up to 12 percentage points of variation from architecture choice, while backbone choice has a larger effect overall; some open-weight model/agent combinations show sharp generality failures.

**Design implication:** publish two separate leaderboards:
1. **Controller-only:** same backbone, context, tools, task and budget; compare orchestration/scaffold policies.
2. **Full-system:** compare deployed model + controller + skills + tools, with all identities and inclusive costs reported.

Do not attribute model gains to Symthaea's architecture, or scaffold gains to the model. Use a factorial design and report interaction effects where sample size allows.

Source: Bandel et al., *General Agent Evaluation*, NeurIPS 2026, https://neurips.cc/ (paper listing and release entry linked from https://jalammar.github.io/neurips_2026/p/139415/).

### Updated qualification rule for SOTA claims

No single target score should be set before the matched baseline is run. The confirmatory claim should require:
- the exact upstream benchmark version and native grader;
- preregistered task split, model/controller/harness identities, tools and inclusive budget;
- paired per-task results and cluster-aware uncertainty;
- a positive paired improvement whose 95% interval excludes zero, at no higher inclusive cost for an efficiency claim;
- no degradation on critical integrity, abstention, correction propagation, OOD or reliability gates; and
- independent reproduction on a sealed task refresh or a distinct held-out task family.

For a scientific agent, beating the published leaderboard on one static task split is not enough. Demonstrating better correctness-cost-reliability under a matched protocol, while preserving transfer and auditability, is the stronger claim.



## 18 December 2026 — pivotal investigator judgment (SciΠvot)

SciΠvot (arXiv:2610.21082, 15 October 2026) evaluates principal-investigator judgment at consequential moments in long-running auto-research projects. The benchmark contains 248 choices derived from six months of research across 26 projects and six fields. On the authors' selected project-context cases, four of five tested frontier models were below chance; the best tested model reached 63.5%, compared with 73.4% for fresh researchers. Medium-effort models also performed worse when given the project record than without it. These are case-set-specific results; they should motivate further evaluation, not be generalized into universal model rankings.

**Luminous design implication:** scientific judgment requires context integration, but providing more context is not enough. Score whether a system identifies the decision-relevant facts, distinguishes a methodological or authority constraint from an empirical claim, and changes its next action appropriately. Build on #13818's checkpointed scientist–auditor workflow and compare:
- no project context;
- exact immutable checkpoint/evidence prefix;
- checkpoint plus ordinary retrieval;
- checkpoint plus typed evidence/dependency graph;
- checkpoint plus independent auditor objection;
- scientist steering with/without independent audit.

Crucially, include both correct and flawed human interventions. Human steering can set authority, permitted scope and research priorities; it does not convert a scientific assertion into truth. The primary metric should be adjudicated decision regret and downstream outcome quality, with justified dissent, abstention, rework avoided and inclusive human review cost reported separately. A model that blindly accepts every human correction should fail the deliberately flawed-intervention controls.

Source: Sun et al., *SciΠvot: Benchmarking Principal-Investigator Judgment at Pivotal Moments of Scientific AutoResearch Agents*, arXiv:2610.21082, https://arxiv.org/abs/2610.21082.

