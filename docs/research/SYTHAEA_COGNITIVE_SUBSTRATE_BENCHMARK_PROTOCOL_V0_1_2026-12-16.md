# Symthaea Cognitive Substrate: Benchmark Protocol v0.1

**Date:** 2026-12-16  
**Status:** Proposed evaluation protocol; scores and targets below are not measured results.

## 1. Evaluation principle

Do not compress the entire architecture into one score. Report a capability vector and its Pareto trade-offs:

- task quality and generalization;
- memory/update correctness;
- evidence and provenance fidelity;
- calibration and abstention;
- action success and independent verification;
- latency and throughput;
- storage, peak RAM/VRAM, and energy;
- monetary cost per successful task.

A system is not better if a small accuracy gain costs an order of magnitude more latency, energy, or inference expense. Equally, an inexpensive system that confidently returns unsupported claims is not an acceptable winner.

## 2. Evaluation lanes

### Lane A — Long-term memory and interaction

Primary external references:
- **[LongMemEval (ICLR 2025)](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html):** 500 curated questions across information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention. The paper reports a substantial accuracy drop for existing assistants in sustained long-term interactions.
- **[LongMemEval V2](https://github.com/xiaowu0162/LongMemEval-V2):** 451 curated questions over multimodal web-agent trajectories, five memory abilities, up to 500 trajectories per haystack, and up to 115M tokens in the largest haystacks; the official evaluation considers both answer accuracy and query latency.
- **[LoCoMo (ACL 2024)](https://aclanthology.org/2024.acl-long.747/):** very long conversations, up to 600 turns and 32 sessions, testing question answering, event summarization, and multimodal dialogue.

- **[Beyond Recall (arXiv:2612.18117, 2026-12-11)](https://arxiv.org/abs/2612.18117):** 1,269 QA pairs across 11 tasks in retrieval, reasoning, and management, spanning 1,163 trajectories and 23,775 timestamped sessions. It includes 1,865 images, 85 multi-page PDFs, and 314 videos. The paper reports 45.63% micro accuracy for MuRAG (45.15% task-macro), and no method leads every task. This is a recent preprint, so pin its exact dataset and evaluator revision before treating any result as a stable leaderboard baseline.

The official LongMemEval-V2 repository is particularly useful because its current reference set is not just a naive vector-RAG baseline. It includes `no_retrieval`, raw-state-slice RAG, RAG plus trajectory notes, AgentRunbook-R, Codex, AgentRunbook-C, and AgentRunbook-C V2 with online-learning retrieval strategy support. Its published setup uses a Qwen3.5-9B reader and Qwen3-Embedding-8B for embedding baselines; some Codex-based arms also require a separately installed Codex binary. Pin the exact harness release and reproduce the baselines locally instead of copying leaderboard scores.

The AgentRunbook-C V2 retrieval strategy has an important design lesson: learned notes are treated as search leads, not as current-task evidence, and its evidence labels distinguish directly supported, contradicts premise, near match only, and insufficient. Symthaea should test against this level of memory discipline rather than compare only to unqualified summary memory.

Symthaea-specific adversarial additions:
- fact changes over time;
- queries requiring both world-valid time and what-was-known-at-the-time;
- late-arriving evidence and retrospective correction;
- contradictory sources with different quality;
- correction after prior confident misinformation;
- negation and modality preservation;
- entity collision and alias changes;
- source deletion/expiry and privacy policy;
- stale summary retrieval;
- exact evidence attribution;
- unknown answer with insufficient evidence;
- simulated event incorrectly presented as real;
- memory poisoning and malicious instructions embedded in retrieved material.

Report per-skill accuracy, bitemporal query accuracy (valid_at vs. known_at), temporal update accuracy, contradiction handling, abstention quality, provenance precision/recall, retrieval coverage, and p50/p95 query latency. For Beyond Recall, report each of the 11 task groups separately and distinguish evidence retrieval, temporal localization, cross-modal reasoning, conflict detection, refusal, and memory update. Do not collapse multimodal memory into a single average alone.

### Lane B — Evidence-grounded language

Use Broca's canonical suite as an internal regression set, but do not describe its 60 fixed cases or the 12-case BrocaBench fixture as external SOTA benchmarks.

Create a blinded proposition-level test set with:
- polarity, modality, attribution, and numerical units;
- multi-hop compositional claims;
- temporal order and event roles;
- unsupported plausible additions;
- omitted qualifiers;
- contradiction and partial support;
- paraphrases that preserve meaning;
- cases where abstention is correct.

Metrics:
- proposition entailment/contradiction/neutral classification;
- unsupported assertion rate;
- required-content preservation;
- evidence attribution precision and recall;
- semantic drift;
- abstention risk and coverage;
- calibration (Brier score, log loss, ECE where appropriate).

An independent verifier must adjudicate the output. Lexical heuristics remain useful negative-control checks but cannot by themselves establish semantic verification.

### Lane C — Generalization and reasoning

Use a small, carefully chosen external portfolio rather than many poorly controlled scores:

- **ARC-AGI-2** for novel abstract pattern generalization; report exact release and verified scoring setup.
- **GPQA Diamond** for graduate-level science questions, with item-level review where possible. External audits have noted flawed items, so report disputed/excluded cases and do not treat every item as unquestionable ground truth.
- Optionally use **Humanity's Last Exam** as a high-cost secondary reference, not as the first optimization target.

The goal is not to show that a small local model beats frontier reasoning models. The goal is to identify which cognitive mechanisms improve transfer, tool selection, calibration, or explanation fidelity under matched conditions.

### Lane D — Agentic software and tool use

For industry comparison:
- **[SWE-bench Pro V2](https://labs.scale.com/leaderboard/swe_bench_pro_public_v2):** use the official V2 release (642 tasks across 11 repositories), exact task split, locked tool policy, and fresh-container patch grading.
- **[Terminal-Bench 4.1](https://www.tbench.ai/?version=4.1):** pin the release, task set, and verifier revisions; inspect task-level verifiers rather than trusting one aggregate. The 4.1 release specifically hardened verifiers against reward hacking.
- **CRUST-bench:** retain as a focused C-to-Rust translation/repair lane.

The repository's current benchmark guide already warns against treating SWE-bench Verified as the sole frontier coding metric and documents verifier limitations in Terminal-Bench 4.0. Use newer, explicitly pinned versions and retain task-level evidence.

Do not conflate model capability with agent scaffold quality. Report the base model, tools, harness, context budget, retry policy, max turns, timeout, and cost.

### Lane E — Causal and world-model competence

Build controlled environments around existing Symtropy and engineering simulators.

Task families:
- observational prediction;
- temporal state tracking;
- intervention outcome prediction;
- counterfactual comparison;
- multi-step planning under constraints;
- detection of model misspecification;
- transfer to parameter regimes or topologies held out during fitting.

Compare:
1. persistence-only baseline;
2. predictive sequence model;
3. structured causal model;
4. simulator-backed system;
5. hybrid model with online residual correction.

Score predictive calibration, intervention error, counterfactual consistency, constraint violations, recovery after model mismatch, and transfer to unseen regimes. Report simulation truth separately from physical measurement.

### Lane F — Sequence and memory mechanism bakeoff

Candidate mechanisms:
- Transformer baseline;
- existing Candle Mamba path;
- Mamba-RS runtime using a pinned compatible checkpoint;
- Mamba-3 architecture where a reproducible implementation/checkpoint is available;
- Gated DeltaNet-2 (paper results and clean-room implementation only unless product licensing is cleared);
- Kimi Linear / KDA+MLA as a large hybrid-system reference;
- RWKV-7 1.5B as a practical small-model recurrent baseline (pin the August 2026 checkpoint and Apache-2.0 model license);
- **Gated DeltaNet-2**, with separate decay, erase, and write gates;
- Kimi Delta Attention / Kimi Linear hybrid;
- RWKV-7 "Goose" fast-weight recurrence;
- CfC/LTC;
- HDC associative retrieval;
- relational/event memory;
- graph memory;
- neural memory inspired by Titans/MIRAS;
- bounded test-time adaptation inspired by TTT;
- combined architectures.

For fast-weight mechanisms, include controlled **memory editing** tasks rather than only next-token perplexity:
- write a key/value association and retrieve it after unrelated interference;
- overwrite one key without corrupting neighboring associations;
- erase a stale or invalidated association while preserving unrelated keys;
- distinguish global decay from targeted erase and new write;
- test multiple near-collision keys and key/value binding swaps;
- measure retrieval after updates, not only before updates.

Use RULER, especially multi-key needle-in-a-haystack settings, as one external sequence-memory reference, alongside deterministic synthetic edit/interference fixtures. Record state size, sequence length, update FLOPs, decode throughput, and exact retrieval accuracy.

Licensing is part of the benchmark manifest. The official Gated DeltaNet-2 implementation declares NVIDIA Source Code License-NC; use it as a non-commercial research comparator only. Kimi Linear's published Hugging Face checkpoint is listed as MIT; its 48B total parameters make it a remote/hardware reference rather than a local baseline. RWKV-7 1.5B's August 2026 checkpoint is listed as Apache-2.0, but is a base model and its model card explicitly makes no safety or factuality claims.

Important: Mamba-RS is a Rust runtime/backend, not a synonym for Mamba-3. A software port using an older Mamba checkpoint does not test the Mamba-3 architecture. Verify architecture and checkpoint compatibility before comparing.

Titans/MIRAS and TTT are research directions, not mandatory dependencies. Only include them in the empirical matrix when code, model weights, licenses, and compute make a reproducible test possible.

### Lane G — Continual learning and memory-management utility

The core question is whether accumulated experience makes future behaviour better under interference and distribution change, not merely whether stored facts can be retrieved.

Primary research reference:
- **[Memory-Centric Continual Learning for AI Agents (arXiv:2610.29357, 2026-10-21)](https://arxiv.org/abs/2610.29357):** proposes retention under interference, adaptation to change, cross-task transfer, and a two-loop lifecycle for memory state and memory-management policy.

Use paired stateful-versus-reset trials. For the same tasks, model, tools, and budgets, compare the agent that has accumulated experience with an agent whose memory is reset. Track the performance difference at each horizon, then run controlled interference and task-distribution shifts.

Required test families:
- **Retention:** can useful knowledge still be accessed after many unrelated episodes?
- **Interference:** do new or frequent memories suppress older, still-relevant memories?
- **Adaptation:** does the agent update when an entity, API, workflow, or environment changes?
- **Transfer:** does learning from one task improve a related but not identical task?
- **Negative transfer:** does the same memory/policy harm unrelated task families?
- **Management:** does the system retain, consolidate, revise, supersede, or expire the right information?
- **Causal usefulness:** does memory improve action selection and successful outcomes rather than only recall scores?

Use a four-stage diagnostic:
1. **Preservation:** was the useful experience stored?
2. **Access:** could the system retrieve it at decision time?
3. **Utilization:** did the planner actually use it correctly?
4. **Effect:** did using it improve the outcome?

Measure each stage separately. A memory item that exists in storage but is never used has no demonstrated behavioural value. A retrieval hit that causes a worse action is negative utility.

Primary metrics:
- paired stateful-minus-reset task success by experience horizon;
- retention under controlled interference;
- adaptation regret after environment changes;
- positive and negative cross-task transfer;
- memory-write precision and useful-memory recall;
- memory maintenance cost per successful task;
- action success and independently verified outcome;
- time to recover after a bad memory or policy update.

Promote an outer-loop memory-policy update only after shadow evaluation on held-out tasks, interference tests, and rollback verification. A retrieval-accuracy gain alone is not sufficient.

### Lane H — Sovereign distributed cognition and federated memory

This is a proposed Symthaea/Mycelix research benchmark, not an established external leaderboard.

Construct small deterministic multi-agent environments where agents hold partially overlapping evidence, different permissions, and separate belief states. Include:
- correlated sources presented through multiple agents;
- one agent with a stale or poisoned memory;
- a late correction received by only a subset of agents;
- private evidence that another agent is not authorized to receive;
- a task where collaboration improves utility but blind belief merging causes a wrong conclusion.

Compare four approaches:
1. global shared-memory blackboard;
2. majority-vote belief merge;
3. typed evidence-reference exchange with local evaluation;
4. evidence exchange plus versioned, independently qualified procedures.

Metrics:
- local factual accuracy and calibration;
- source-lineage precision and correlated-evidence detection;
- correction propagation latency;
- privacy leakage and unauthorized disclosure (target zero);
- resilience against stale/poisoned peers;
- task completion and cost under partial information;
- ability to preserve legitimate disagreement and abstain.

A message from a peer may trigger investigation, but it is not itself independent proof. Treat two reports as correlated when they share upstream evidence or the same model-generated source.

## 3. Controlled comparison matrix



| Arm | Configuration | Question answered |
|---|---|---|
| B0 | Strong base model, no external memory | What does the language model alone achieve? |
| B1 | Same model + full-context history | Is a memory system better than simply retaining context? |
| B2 | Same model + lexical/BM25 retrieval | Benefit of exact text retrieval |
| B3 | Same model + vector/HDC retrieval | Benefit and limits of approximate semantic recall |
| B4 | Same model + relational/event memory | Benefit of typed temporal evidence |
| B5 | Same model + graph plus episodic retrieval | Benefit of compositional relationships and episode context |
| B6 | Same model + multi-timescale consolidation | Benefit of episodic-to-semantic learning |
| B7 | Same model + adaptive compute router | Benefit of task-aware mechanism selection |
| B8 | Full substrate | Combined system contribution |
| B9 | Ablations of B8 | Which components actually matter? |
| B10 | Same fast-weight model with shared vs. independent decay/erase/write controls | Does decoupled memory editing reduce overwrite interference? |
| B11 | Multi-agent shared memory vs. evidence-reference exchange | Does local belief autonomy preserve truth and privacy under partial and adversarial information? |

For the memory architecture experiments, keep the answer model, prompt, tool permissions, evidence corpus, context budget, and output verifier fixed. A separate system-level comparison may use each model's strongest practical harness, but report that as a different experiment.

Do not compare a small local Broca model to a frontier proprietary model and attribute the difference to memory architecture. Separate component comparison from whole-product comparison.

## 4. Required controls

Every benchmark run must record:

- repository and commit SHA;
- dataset name, exact release, revision, split, license, and task count;
- model architecture, checkpoint digest, tokenizer digest, and quantization;
- prompts, system instructions, tool definitions, and harness revision;
- context, token, retry, time, and monetary budget;
- hardware, power measurement method, runtime, and dependency versions;
- seed and deterministic settings;
- verifier and evaluator versions;
- all skipped, timed-out, excluded, invalid, and retried tasks;
- raw per-task output, evidence trace, score, and error classification.

Use at least five independent seeds for stochastic experiments where feasible. Use paired task-level comparisons and 95% confidence intervals. For small samples, show exact counts and uncertainty rather than presenting percentages with false precision.

Report:
- mean and median;
- p50/p95 latency;
- peak RAM and VRAM;
- energy per task where measurable;
- cost per attempted task and cost per successful task;
- coverage and abstention;
- per-category scores;
- failures and negative controls.

No score is accepted when the evaluator can be satisfied by writing its own success signal, exploiting answer leakage, or bypassing the intended environment.

## 5. Proposed qualification targets

These are **research targets**, not current Symthaea results or claims about what the industry achieves.

| Capability | Initial target | Qualification rule |
|---|---|---|
| Synthetic exact evidence attribution | 100% on deterministic fixtures | Any wrong source ID or unsupported source mapping fails the fixture |
| Negation, modality, numeric, and temporal fidelity | At least 99% on a sufficiently powered held-out suite | Report each dimension and confidence interval separately |
| Unsupported assertions | At least 50% relative reduction vs. same-model baseline | Independent proposition-level adjudication |
| Memory update accuracy | At least 5 absolute percentage points over strongest reproducible baseline | Paired 95% CI excludes zero on the predeclared primary subset |
| Provenance fidelity | At least 99% exact evidence attribution on supported claims | Unsupported claims count as failures, not omitted data |
| Adaptation | Statistically positive held-out task gain | No material regression on retention, unrelated tasks, or safety checks |
| Router efficiency | Better quality/cost Pareto point than fixed routing | Include routing overhead and p95 latency |
| World-model interventions | Lower intervention error than prediction-only baseline | Held-out interventions, no training leakage |
| Memory latency | Publish p50/p95 and scaling curve | Include retrieval, graph joins, verifier, and serialization overhead |
| Fast-weight editing | Reproduce shared-gate and separate erase/write baselines | Reduce cross-key overwrite errors at matched state size and update cost, without harming untouched-key retrieval |

### Explicit stretch targets against reproducible references

The following are ambitious programme targets. They are conditional on reproducing the referenced baseline under the same dataset revision, reader model, judge, prompts, and cost accounting.

| Track | Reproducible reference to establish | Symthaea stretch target |
|---|---|---|
| LongMemEval | Reproduce Redis Remis + Instruct's reported 86.5% task-average under its common GPT-4o setup, or publish why exact replication differs | At least 88% task-average, with paired 95% CI above the reproduced baseline and total cost per session no higher than the reproduced baseline |
| Beyond Recall | Reproduce MuRAG's reported 45.63% micro / 45.15% macro using the pinned 11-task release | At least 50% macro accuracy across three seeds, plus publish per-task scores and evidence-span/frame attribution |
| Continual learning | Establish a reset-agent baseline on a frozen task sequence | Positive stateful-minus-reset outcome after interference and drift, with no material negative transfer on unrelated tasks |
| Adaptive routing | Compare against the strongest fixed model and a simple rule-based cascade | Match the best fixed-route outcome at 20% lower total cost, with p99 routing overhead below 20 ms on the declared hardware |
| World-model control | Predictive-only baseline on held-out interventions | At least 10% relative reduction in intervention error without worse calibration or increased constraint violations |
| Tool execution | Pin Terminal-Bench 4.1 and the full agent harness | Qualify initially on reproducible task subsets and cost/success Pareto; do not claim parity with frontier agents until the same full 66-task evaluation is run |

These objectives are chosen to make the programme falsifiable. A target is not considered met through a vendor-reported score, a single seed, a hidden evaluator, or a result from a different dataset revision.

For rare false-accept claims, report confidence intervals. Zero observed errors in a small set is not proof of zero risk. The existing 3,000-negative target can be retained as a hard-negative qualification objective, but it must be paired with representative positive cases to measure false rejection.

## 6. Industry comparison and SOTA strategy

The industry comparison should be lane-specific.

| Area | External reference | Symthaea's plausible differentiation |
|---|---|---|
| Foundation model reasoning | Strong current Transformer models on ARC-AGI-2 / GPQA and selected language tasks | Avoid a broad parameter-count contest; measure transfer, calibration, and grounding |
| Persistent agent memory | LongMemEval, LongMemEval V2, LoCoMo | Evidence-linked temporal state, contradiction repair, explicit abstention |
| Coding/tool agents | SWE-bench Pro V2, Terminal-Bench 4.1 | Durable repository knowledge, provenance, verified tool/action traces |
| Sequence modeling | Mamba-3 and Transformer-family baselines | Multi-timescale state plus exact external memory and task-specific routing |
| Causal control | Intervention and simulator benchmarks | Explicit model assumptions and independently observed outcomes |
| Efficiency | Quality vs. cost/latency/energy curves | Better quality per joule or dollar on long-lived tasks |

The credible route to outperforming SOTA is to own a clearly scoped task where the whole architecture matters: **long-horizon, evidence-grounded, stateful problem solving with updates and actions**.

A sensible first external target is a measured advantage over strong memory baselines on LongMemEval/LoCoMo-style tasks, with the same language model and context budget. A later target is LongMemEval V2-style agent experience retention, where both answer quality and retrieval latency matter.

## 6.1 Current comparison anchors (snapshot 2026-12-16)

These figures are context for benchmark design, not interchangeable results:

- **LongMemEval:** Redis' September 2026 reproduction reports 86.5% task-averaged accuracy for its Remis + Instruct combination on the 500-question LongMemEval set, using a common GPT-4o answer backbone for reproduced systems. The same report notes substantial gaps between some vendor-published and reproduced numbers. The combination keeps raw conversation excerpts alongside extracted facts; this is an especially relevant baseline for Symthaea's raw-evidence plus semantic-memory design. [Redis reproduction report](https://redis.io/resources/agent-memory-benchmark-report/).
- **Beyond Recall:** the December 11 preprint reports MuRAG at 45.63% micro / 45.15% macro accuracy across its 11 multimodal memory tasks. The paper's main result is not just its top score: different systems lead different task families and no one method dominates. Treat this as an emerging research benchmark, not a mature production leaderboard. [Paper](https://arxiv.org/abs/2612.18117).
- **Switchcraft:** Microsoft's October 2026 agentic tool-calling evaluation reports 78.3% accuracy versus 75.6% for its best single model, 59% lower inference cost, and 16.7 ms p99 routing latency on a T4. These results use its own evaluated tool-calling workloads and model set; they motivate measuring routers, not copying the number as a general target. [Microsoft Research](https://www.microsoft.com/en-us/research/project/switchcraft-model-routing-for-agentic-ai/).
- **SWE-bench Pro V2:** Scale's refreshed public split contains 642 tasks across 11 repositories, with locked evaluation and pristine-image regrading. Its leaderboard is near saturation for leading agent configurations: 99.40% Claude Opus 5 (Claude Code), 99.22% Gemini 4 Argon (mini-swe-agent), and 96.90% GPT-6 Astra (Codex) in the published table. The benchmark's strict controls also caught invalid patch behaviours. [Scale's V2 leaderboard and methodology](https://labs.scale.com/leaderboard/swe_bench_pro_public_v2).
- **Terminal-Bench 4.1:** the official leaderboard reports 71.2% ± 2.9% for Copilot Fusion and 68.2% ± 2.1% for GPT-6.3 Astra with Codex in its current public table. The suite contains 66 tasks, and 4.1 hardened verifiers rather than adding new tasks. These are full model-plus-agent configurations, not base-model scores. [Official leaderboard](https://snorkel.ai/leaderboard/terminal-bench/).
- **World models:** the 2026 world-model benchmark survey catalogues 130 representative benchmarks and argues that claims need four coordinates: capability target, evaluation protocol, metric family, and data source. Use that discipline when reporting Symtropy or simulator results. [Survey and benchmark explorer](https://world-model-benchmarks.github.io/).

The competitive strategy is not to claim a win based on a local memory score against a frontier coding agent. It is to use the same model and tool budget to show that Symthaea's memory, routing, and evidence layers make sustained tasks more accurate, more corrigible, or cheaper. Then conduct a separate whole-agent comparison against industry systems.

## 7. Benchmark governance

- Pre-register the primary metric and split before looking at final results.
- Maintain frozen fixtures and negative controls.
- Do not tune on hidden test data.
- Keep data provenance and licenses in the benchmark manifest.
- Independently audit graders and failure cases.
- Publish raw task-level outputs where licensing and privacy permit.
- Retain failed experiments and retractions.
- Promote a benchmark from design to runnable only when the harness, dataset, scorer, and reproduction path exist.


## Industry and research snapshot — 2026-12-17

This is a dated orientation snapshot, not a normalized leaderboard. Scores below come from different datasets and protocols and must not be collapsed into a single rank.

### Long-term agent memory

- **LongMemEval-S (ICLR 2025):** the original benchmark contains 500 questions and tests information extraction, multi-session reasoning, temporal reasoning, knowledge updates, and abstention. Redis' September 21, 2026 report reproduces production systems through a common GPT-4o answer model and standardized judge: Remis + Instruct scores 86.5%; Oracle scores 86.0% but uses a stronger GPT-5.5 setup and is therefore not directly comparable. Redis lists higher self-reported-only figures such as OMEGA (95.4%, GPT-4.1) and PwC Chronos (92.6%, GPT-4o), which were not reproduced in that common run. MemHouse's November 28, 2026 snapshot reports 88.6% with GPT-4o answer and judge, 95% interval 85.8–91.2, but notes optional background enrichment and a prompt version change. Its own identical-code runs vary by about a point with model serving drift. Treat 88.6% as a recent reproduced reference, not a universal SOTA number. See the [original benchmark](https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html), [Redis common-backbone reproduction](https://redis.io/resources/agent-memory-benchmark-report/), and [MemHouse November 28 results and caveats](https://memhouse.org/benchmarks/).
- **LongMemEval-V2:** this is a different benchmark over multimodal web-agent trajectories. It evaluates a memory system's insert/query interface, then uses a fixed reader; answer accuracy and query latency are both reported. The official project page's displayed result for AgentRunbook-C is 74.9% on Small (108.3 s query latency) and 70.1% on Medium (139.9 s). Do not compare these directly with LongMemEval-S. See the [official V2 benchmark](https://xiaowu0162.github.io/longmemeval-v2/).
- **Beyond Recall (2026-12-11 preprint, accepted AAAI-27):** includes 1,865 images, 85 multi-page PDFs, 314 videos, 1,163 trajectories, 1,269 QA pairs and 23,775 timestamped sessions. Across evaluated systems, complete evidence access averages 70.0%, while answer accuracy on those cases averages 40.7%; no method leads every task family. This exposes the gap between locating evidence and using it correctly. See [the paper and project page](https://arxiv.org/abs/2612.18117).

### Recurrent and fast-weight sequence mechanisms

- **Gated DeltaNet-2:** the authors report matched experiments at 1.3B parameters and 100B training tokens. On the reported recurrent RULER multi-key NIAH setting, Gated DeltaNet-2 scores 37.8 versus 18.0 for Mamba-3 MIMO; in the hybrid setting, 48.0 versus 46.6. These are author-reported, paper-specific results, not an independent reproduction. The official implementation declares a non-commercial license, so keep it as a research comparator unless product licensing is cleared. See the [official results and code](https://github.com/NVlabs/GatedDeltaNet-2).

### Adaptive model and tool routing

- **Switchcraft (Microsoft Research):** its October 2026 paper/project snapshot reports 78.3% tool-call answer accuracy versus 75.6% for the best individual model, 59% lower inference cost, 86.4% routing accuracy when correct abstentions count, and 16.7 ms p99 routing latency on an NVIDIA T4. The reported held-out result matches or exceeds individual model accuracy at one-fifth to one-seventh the cost of the strongest models in that evaluated setup. This does not imply equivalent performance on arbitrary Symthaea tasks. See [Microsoft Research's project summary](https://www.microsoft.com/en-us/research/project/switchcraft-model-routing-for-agentic-ai/).

### World models and interactive utility

- The 2026 world-model benchmark survey catalogs 130 representative benchmarks and separates evaluation target, protocol, metric family, and data source. Its snapshot contains 124 open-loop tracks and 17 closed-loop tracks (categories overlap), while only 16 evaluation tracks use downstream outcome metrics. This indicates a broad evaluation gap: plausible prediction is not the same as useful control or successful planning. Symtropy experiments should include closed-loop task success, intervention outcomes and constraint violations, not only next-state prediction. See the [survey and benchmark explorer](https://world-model-benchmarks.github.io/).

### Continual learning and memory policy

- **Memory-Centric Continual Learning for AI Agents (2026-10-21):** argues that memory should be evaluated by the effect of accumulated experience on future behaviour. It proposes a two-loop design: an inner loop updates memory state while an outer loop improves the memory-management policy based on task feedback; its evaluation emphasizes retention under interference, adaptation to change and transfer. This gives Symthaea a falsifiable target beyond recall. See [the paper](https://arxiv.org/abs/2610.29357).

## Competitive qualification targets for Symthaea

The following are proposed targets, not achieved results. Always run the official pinned harness and a same-reader baseline.

| Evaluation lane | First qualification gate | Stretch target |
|---|---|---|
| Temporal Evidence Memory (STEM v0.1) | 100% deterministic fixture correctness; zero future-knowledge leakage; zero unsupported answers on unknown/contested cases | Expand to 1,000+ held-out generated scenarios with at least 95% exact supported-answer accuracy and at most 0.5% unsupported assertions |
| LongMemEval-S | Reproduce MemHouse's 88.6% result only with its exact model, prompts, optional enrichment policy, split and judge; otherwise publish a separately labelled matched baseline | Exceed 90% with the same pinned GPT-4o reader/judge protocol while preserving abstention, evidence-set precision, calibration and cost |
| LongMemEval-V2 | Reproduce the official AgentRunbook-C/reader configuration and report Small + Medium separately | Exceed 74.9% Small and 70.1% Medium, then target 80% on both while reducing query latency materially below 108/140 s |
| Beyond Recall | Run the official harness with a fixed multimodal reader; report all 11 tasks and separate evidence access from answer accuracy | Improve strict answer accuracy by at least 10 absolute percentage points over the strongest same-backbone baseline without reducing PDF/video task performance |
| RULER / memory editing | Match recurrent model, context, state size and tokenizer; test multi-key recall after overwrite/interference | Exceed the best compatible recurrent baseline on multi-key recall and edit isolation at equal state/compute budgets |
| Adaptive routing | Compare fixed-best-model, fixed-small-model, heuristic router and learned router on identical tool-call tasks | Match or beat 78.3% answer accuracy while reducing inference cost; target p99 router overhead below 20 ms on the same hardware class |
| Symtropy closed-loop world tasks | Establish deterministic simulator oracle, held-out parameter regimes and no-model baseline | Improve task success and intervention accuracy without increasing hard-constraint violations; publish transfer and model-mismatch recovery separately |

Do not interpret stretch targets as directly comparable across unlike harnesses. For every published result, pin dataset hash, harness commit, model/checkpoint hash, prompt hash, context budget, memory-policy version, tool permissions, retry policy, hardware, runtime, cost and per-task results. Separate:
- **model capability** from **agent/harness capability**;
- **retrieval recall** from **answer correctness**;
- **open-loop prediction** from **closed-loop utility**;
- **simulation truth** from **physical measurement**;
- **reported claims** from **independently reproduced results**.

The competitive strategy is not to maximize one aggregate accuracy number. It is to build a Pareto frontier across correctness, evidence fidelity, abstention risk, adaptation, latency, memory footprint, energy and total task cost. Symthaea only claims superiority where a pinned, matched experiment demonstrates it.


## Additional memory-policy and interference comparators (2026-12)

- **MemCon — Memory as a Controlled Process (2026-07-15):** frames memory retrieval, plan reuse, re-retrieval, consolidation and forgetting as policy actions in a Markov decision process. The paper reports a lightweight contextual-bandit controller (UCB) that improves task success by up to 15.2 percentage points while reducing token consumption by 5–20% across its tested six benchmarks, three agent frameworks and three backbones. These are the authors' reported results and require same-task reproduction. Symthaea should compare a fixed policy, hand-auditable rules and a small learned router before introducing an LLM deliberation loop. See [the paper](https://arxiv.org/abs/2607.13591).
- **Controlled Memory Interference (2026-08-07):** proposes controlled diagnostics for interference among accumulated memories. Its task framing separates retrieving the designated record from adopting its value, and studies how update framing, recency, lexical and dense retrieval paths affect interference and poisoning. This supports testing preservation, retrieval, correct use and downstream behaviour as separate gates. See [the paper](https://arxiv.org/abs/2608.07622).
- **Memory-Centric Continual Learning for AI Agents (2026-10-21):** proposes a two-loop lifecycle with an inner loop for memory state and an outer loop for memory-management policy, evaluated through retention under interference, adaptation and transfer. It is a conceptual/evaluation framework rather than a report that Symthaea-like systems have solved continual learning. See [the paper](https://arxiv.org/abs/2610.29357).

### Four-gate memory utility evaluation

Every claimed memory improvement must pass four distinct gates:

1. **Preservation:** the useful information survived ingestion, consolidation and delay.
2. **Access:** the correct record was retrieved within the available budget.
3. **Utilization:** the reader used the record correctly, preserved temporal scope and did not overstate it.
4. **Behavioural effect:** use of the memory changed a later action or decision for the better.

Report loss at each gate. A system that stores more facts or retrieves more candidates has not demonstrated learning unless held-out behaviour improves. Pair stateful-versus-reset comparisons with no-memory, full-history and static-RAG controls, matched model/compute budgets, interference and task-drift splits.
