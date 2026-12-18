# Symthaea Scientific-Agent Competitive Landscape and Match Protocol
**Snapshot date:** 2026-11-29  
**Status:** research synthesis and proposed comparison protocol; no Symthaea competitive result is claimed.

## 1. Executive conclusion

The current scientific-agent landscape has no single benchmark that establishes end-to-end scientific reliability. The strongest available suites measure different pieces of the problem:

- Terminal-Bench-Science: research workflows in terminal/container environments with task-level verification.
- FIRE-Bench: rediscovery of established scientific findings through plan, implement, execute and analyze.
- AstaBench: broad coverage from literature understanding through data analysis and end-to-end discovery, including cost reporting.
- PaperArena: multi-paper evidence synthesis using external tools.
- ASI-Bench: project-level method autonomy as methodological guidance is withdrawn.
- LifeSciBench: expert-authored life-sciences work across evidence handling, analysis, design/optimization, validation and translation, with explicit artifact-heavy task subsets.
- Taste-Bench: long-horizon decision quality at real research and engineering trajectory forks.
- R-IDeA: a methodological comparator for active experiment acquisition under model misspecification, not a full research-agent benchmark.

Symthaea should reproduce compatible external protocols and compete on their native metrics. Its differentiated internal contribution should be RER-Bench: evidence integrity, source lineage, temporal correction, model/observation adequacy, decision value and recovery.

Do not collapse these native metrics into a single cross-benchmark score.

## 2. Current external benchmark map

### 2.1 Terminal-Bench-Science

Official pages:
- https://www.terminal-bench-science.ai/contribute
- https://github.com/harbor-framework/terminal-bench-science
- https://github.com/harbor-framework/terminal-bench-science/blob/main/CONTRIBUTING.md

The official contribution page currently advertises Terminal-Bench-Science 1.0 submissions through **2026-12-01**. It describes 0.1 as 70 tasks and reports the strongest 0.1 system at 30% resolution at launch; 1.0 is being calibrated against Claude Opus 5.5 and GPT-6 Astra.

The upstream repository and contribution guide currently advertise Terminal-Bench-Science 2.0 pull requests through **2026-12-15**. These are different release calls; do not assume a 1.0 proposal deadline and a 2.0 implementation deadline are interchangeable. Confirm the intended target release with maintainers before submitting.

#### Result-snapshot discipline

The official 0.1 announcement records 70 tasks and three independent trials per task; it reports Claude Opus 5 at 30.0%, GPT-5.6 Sol at 22.4% and Fable 5 at 21.4%. The official 1.0 contribution page says that release is calibrated against Claude Opus 5.5 and GPT-6 Astra, but does not expose a comparable 1.0 score table in the contribution page itself.

A third-party evaluation aggregator (OpenResearch, synced 2026-11-29 00:25 UTC) displays a GPT-6 Astra + Codex Max result of 68.10 ±3.22, with $4,997 reported cost, and Opus 5.5 + Claude Code Max at 63.33 ±3.33. The same page explicitly marks GPT-6.2 Astra 77.10, Mythos 5.2 75.30 and Fable 5.2 74.60 as maker-reported results not yet on the official leaderboard. Do not collapse these into one official leaderboard or compare them to the original 0.1 scores without confirming the exact release/task set, harness, safeguards, attempts and scorer.

Sources:
- Official 0.1 announcement: https://www.tbench.ai/news/terminal-bench-science-0-1
- Official contribution roadmap: https://www.terminal-bench-science.ai/contribute
- Third-party snapshot with explicit source labels: https://www.openresearch.sh/evals


What it measures well:
- Complete terminal/container research workflows.
- Scientific task quality and deterministic outcome verifiers.
- Difficult workflow execution from real scientific practice.

What it does not establish alone:
- Claim-level source lineage correctness across evolving research.
- Correction/retraction propagation across an existing project.
- Global evidence completeness or safe decision usability.

Symthaea use: participate only through a genuine workflow owned by a consenting practicing domain expert. The existing internal gate in #12556 remains mandatory. No proposal or expert ownership is claimed.

### 2.2 FIRE-Bench

Official benchmark and paper:
- https://firebench.github.io/
- https://proceedings.mlr.press/v306/wang26d.html

FIRE-Bench uses 30 paper-derived research tasks. Agents receive a high-level research question while the target leaf method and conclusion are withheld. The workflow spans planning, implementation, execution and analysis. The published leaderboard reports means over three independent trials:

| Agent configuration | F1 |
|---|---:|
| Claude Code Sonnet-4 | 46.70 |
| Codex CLI GPT-5-medium | 41.93 |
| OpenHands GPT-5 | 37.87 |

The benchmark reports run-to-run variance and recurring failures in experimental design, execution and evidence-based reasoning. The project page attributes 73.6% of errors in its current analysis to flawed planning; this should be treated as the benchmark authors' reported error taxonomy, not a universal estimate for all scientific work.

Symthaea use:
- Reproduce the exact public release and task set.
- Report claim precision, recall and F1 separately.
- Preserve all three trials and task-level outcomes.
- Add ablations for evidence lineage, model adequacy, decision-value selection and recovery.
- Do not compare RER-Bench percentages directly with FIRE-Bench F1.

### 2.3 AstaBench

Official suite:
- https://allenai.org/asta/bench
- https://allenai.org/blog/astabench-update-spring-2026

AstaBench spans thousands of scientific problems in literature understanding, coding/execution, data analysis and end-to-end discovery. Its suite includes PaperFindingBench, LitQA2-FullText-Search, SUPER-Expert, Core-Bench-Hard, DS-1000, DiscoveryBench, E2E-Bench and E2E-Bench-Hard.

The Stanford AI Index 2026 describes a snapshot in which 57 agents across 22 agent classes were evaluated; the best reported overall score was around 0.53 at roughly $3.40 per problem, while many agents clustered between 0.10 and 0.45 at below $1 per problem. The AI Index also notes that the hardest end-to-end category separates isolated scientific subtasks from complete research workflows.

The Spring 2026 AstaBench update notes that scoring-model changes altered some published scores, and that end-to-end tasks are substantially more expensive than many component tasks. Always pin the scoring snapshot as well as the agent.

Symthaea use:
- Use component tasks to localize bottlenecks.
- Use E2E-Bench-Hard for complete workflow capability.
- Report native suite score and cost per task, including harness/tool-call costs.
- Do not use the historical 0.53/$3.40 snapshot as a current, matched head-to-head result.

### 2.4 PaperArena

Official project:
- https://paperarena-ai.github.io/

PaperArena tests tool-augmented reasoning across scientific literature. The AI Index 2026 reports the best evaluated multi-agent configuration at 38.8% accuracy, compared with an 83.5% PhD-expert baseline. This exposes a substantial evidence-synthesis gap even when multi-agent configurations outperform single-agent variants.

Symthaea use:
- Evaluate multi-paper claim synthesis.
- Preserve claim scope, temporal context and conflicting evidence.
- Test whether multiple references are genuinely independent or share an upstream dataset/origin.
- Use expert performance as a reference interval, not an assertion that every legitimate method has one unique answer.

### 2.5 ASI-Bench

Official pages:
- https://asibench.apexin.ai/
- https://asibench.apexin.ai/leaderboard/

The benchmark describes 60 tasks across 11 scientific domains and a B1–B4 guidance ladder. A leaderboard snapshot marked updated **2026-11-10** surfaced in the 2026-11-29 search and listed 26 Agent×Model configurations:

| Configuration | Snapshot overall |
|---|---:|
| GPT-6.1 Sol + Codex, ultra | 63.90 |
| GPT-6 Astra + Codex, ultra | 62.23 |
| Gemini 4 Argon + Claude Code, Max | 56.61 |
| GPT-5.6 Sol + Codex, ultra | 55.84 |

That snapshot reports across-configuration B1/B2/B3/B4 means of 55.60 / 33.84 / 31.40 / 31.48. B1 gives the full procedure, B2 retains the method but removes procedural detail, B3 requires method selection, and B4 adds non-essential context.

**Volatility note:** the live site render fetched on 2026-11-29 showed the task count, round count and leaderboard rows as blank placeholders, while its search-indexed snapshot retained the 2026-11-10 results above. Treat the scores as a dated supplied snapshot, not a verified current live leaderboard, and re-fetch task/result bundles before any comparison.

Critical limitations stated in the benchmark's published methodology:
- The cited evaluation was conducted without external tool access.
- The scored task-set identifier was not supplied, so exact task-set identity remains unverified.
- Twenty-four configurations used three adopted rounds; two configurations used a single round.
- The displayed values are supplied aggregates, not independently recomputed task-level results.

Symthaea use: compare guidance-retention and method operationalization using the same ASI-Bench version, then separately evaluate full external-tool research workflows. Do not treat ASI-Bench as a complete autonomy or laboratory benchmark.

### 2.6 LifeSciBench

Official benchmark description and result report:
- https://openai.com/index/introducing-life-sci-bench/
- https://www.biorxiv.org/content/10.64898/2026.08.13.744657v1.full

LifeSciBench comprises 750 expert-authored tasks across seven workflows and seven biological domains, with 1,062 task artifacts, 173 scientist contributors, 19,020 rubric criteria and 453 expert reviewers. Its workflow categories include evidence handling, analysis, design/optimization, scientific reasoning, validation/operations, translation and scientific communication.

The publisher's June 2026 report gives GPT-Rosalind a mean normalized rubric score of 0.576 and a task pass rate of 36.1%, versus GPT-5.5 at 0.519 and 25.7%. In the reported analysis, GPT-Rosalind's pass rate falls from 45.1% on text-only tasks to 28.1% for tasks with artifacts or URLs. The authors also identify design/optimization/prediction and analysis as difficult areas.

Interpretation limits:
- This is a life-sciences benchmark, not a general scientific-agent leaderboard.
- The reported metrics come from the benchmark publisher and a bioRxiv preprint; cite the version and competing-interest statement when publishing comparisons.
- Pass rate and mean rubric reward are distinct. Partial rubric reward is not complete task success.

Symthaea use:
- Prioritize artifact-heavy subsets, not only text-only tasks.
- Evaluate exact table/figure/sequence/structure extraction and source locator retention separately from answer quality.
- Track completion and rubric reward separately.
- Use domain experts to assess the scientific validity of any new task family.

### 2.7 Taste-Bench

Official project and paper:
- https://github.com/wbopan/tastebench
- https://arxiv.org/abs/2609.25804

Taste-Bench has a public 502-question dataset mined from engineering and machine-learning research trajectories. It measures whether an agent selects the better next step at a real decision fork, without access to the later outcome. The set comprises 390 engineering and 112 research questions and uses two constructions: parallel attempts and detours/recoveries within one trajectory.

Its published leaderboard's top entry is GPT-5.6 Sol at 59.7 average; GPT-5.5 is at 59.5 and Claude Opus 5 at 55.5. A question is counted correct only when the model chooses correctly in both option orders; position-guessing therefore cannot earn credit. The published set is not a pure scientific research benchmark: its larger engineering subset and the source trajectories must be reported.

Symthaea use:
- Reproduce the pinned paired_order_v1 protocol and preserve its native D-Eng, D-Res, P-Eng and P-Res breakdowns.
- Report the 390/112 subset distinction and do not use the 59.7 average as a scientific-only score.
- Add a separately held-out scientific decision-fork cohort derived from domain-expert workflows, with hidden downstream outcomes and option-order reversal.
- Compare EVSI/EIG/minimax research policies at the decision fork, but do not equate taste accuracy with end-to-end research success.

### 2.8 R-IDeA

Peer-reviewed AISTATS 2026 paper:
- https://proceedings.mlr.press/v300/tang26d.html
- https://arxiv.org/abs/2506.07805

R-IDeA motivates experiment acquisition under model misspecification by considering representativeness, informativeness and error de-amplification. It is a method-level comparator for active learning/experimental design, not an end-to-end research agent.

Symthaea use:
- Reproduce only on task families where its assumptions and acquisition problem apply.
- Compare with random, fixed/round-robin, greedy EIG, cost-aware EIG, EVSI/decision-focused design and robust/minimax policies.
- Measure realized downstream decision regret and total experiment cost, not only predicted information gain.
- Preserve prior-free and Bayesian regimes separately.

## 3. What industry systems currently leave unresolved

The evidence above points to several different bottlenecks. They must not be conflated:

1. **Method operationalization:** performance drops sharply when detailed procedures are withdrawn (ASI-Bench).
2. **Research planning and execution:** published rediscovery benchmarks report weak full-cycle performance and planning-related failures (FIRE-Bench).
3. **End-to-end completion and economics:** broad scientific suites show that difficult complete workflows cost more and remain much harder than component tasks (AstaBench).
4. **Multi-paper synthesis:** literature reasoning remains substantially below expert baselines in PaperArena.
5. **Artifact-heavy science:** LifeSciBench reports lower pass rates when tasks require external artifacts or URLs, making artifact intake and exact source locators a key unresolved capability.
6. **Research judgment:** Taste-Bench reports only 59.7% top performance on a mixed engineering/research decision-fork set; long-horizon choices remain difficult even when the immediate options look plausible.
7. **Evidence lifecycle:** none of the listed suites is primarily designed to qualify correction-aware provenance, dependency-scoped invalidation and historical decision replay as one coherent system.
8. **Decision under misspecification:** information gain alone does not guarantee robust decisions; R-IDeA provides an important method-level comparator.

The most defensible Symthaea differentiation is therefore not “we have a better research chatbot.” It is a claim to be tested: **a research system that can maintain the validity of evidence and decisions over time, detect when its measurement/model assumptions are inadequate, and recover without discarding unaffected knowledge.**

## 4. Matched industry-comparison protocol

Every published comparison must pin:
- benchmark release, task manifest and scorer commit;
- model identifier, model release and decoding/effort settings;
- harness and tool versions;
- network, filesystem and external-tool permissions;
- context, token, time, concurrency, retry and compute budgets;
- task seed, episode count and independent trial count;
- human intervention and review time;
- cost, latency, CPU/GPU, memory and energy where measurable.

Use three separate comparison lanes:

### Lane A — Official reproduction

Run the released benchmark without changing prompts, tasks, scoring or tool permissions. Preserve the benchmark's native metric. Do not call an adapted task set an official result.

### Lane B — Matched architecture ablation

Hold model, tasks, tools and budgets fixed while ablating one Symthaea subsystem at a time:
- retrieval-only;
- citation-only answer generation;
- exact-span verification;
- semantic relation classification;
- source lineage;
- temporal correction/recovery;
- model adequacy challenge;
- decision-value acquisition;
- full pipeline.

This identifies which components actually improve outcomes.

### Lane C — RER-Bench

Measure the capabilities the external suites do not jointly target: byte identity, semantic relation, source lineage, correction/retraction recovery, bounded evidence adequacy, open-world model adequacy, experiment decision value, replay and evaluator integrity.

Use the protocol in RER-Bench v0.1 and publish the separate native metrics.

## 5. Competitive target ladder

These are proposed research targets, not achieved results.

| Dimension | Target |
|---|---|
| External reproduction | Exact released-protocol reproduction before any superiority claim |
| Full-cycle research | Statistically supported paired improvement on held-out task families |
| Evidence integrity | Zero false accepts on sealed deterministic critical negatives |
| Source lineage | Zero known-common-origin false-independence decisions on sealed controls |
| Temporal recovery | >=99% invalidation precision and recall on deterministic correction fixtures; 100% eligible deterministic replay |
| Decision quality | >=10% lower paired realized regret than the strongest matched acquisition baseline, without unacceptable worst-family regression |
| Cost | >=25% lower cost per independently verified correct decision at matched quality |
| Scientific validity | Independent domain review and prospective validation where physical claims are made |

Zero errors on a finite sample are not proof of zero risk. The report must give the exact denominator, independent sampling unit and confidence bound. See the RER-Bench rare-event assurance protocol.

## 6. Strategic execution

1. Complete the typed ResearchState production projection without building a second evidence store or scheduler.
2. Qualify the deterministic RER-Bench core, then extend to evaluator mutations and sealed source-lineage/correction fixtures.
3. Reproduce FIRE-Bench, ASI-Bench, Taste-Bench, LifeSciBench, PaperArena and compatible AstaBench sub-suites separately.
4. Extend the existing experimental policy tournament with R-IDeA and strong decision-focused/minimax comparators.
5. Pursue Terminal-Bench-Science only with a consenting domain expert who owns the scientific workflow and interpretation.
6. Publish a Pareto frontier across verified capability, cost, latency, energy and human intervention.

## 7. Claim boundary

No current Symthaea score is asserted in this document. External results are snapshots from their cited benchmark pages/papers, not head-to-head Symthaea measurements. Different datasets, task sets, scoring systems, tools, model effort and trial counts are not numerically interchangeable. A superiority claim requires the exact pinned protocol, matched budgets, paired uncertainty, worst-cohort results and held-out replication.
