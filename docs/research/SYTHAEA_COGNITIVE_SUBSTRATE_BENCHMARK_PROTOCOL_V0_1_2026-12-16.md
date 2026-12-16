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

The official LongMemEval-V2 repository is particularly useful because its current reference set is not just a naive vector-RAG baseline. It includes `no_retrieval`, raw-state-slice RAG, RAG plus trajectory notes, AgentRunbook-R, Codex, AgentRunbook-C, and AgentRunbook-C V2 with online-learning retrieval strategy support. Its published setup uses a Qwen3.5-9B reader and Qwen3-Embedding-8B for embedding baselines; some Codex-based arms also require a separately installed Codex binary. Pin the exact harness release and reproduce the baselines locally instead of copying leaderboard scores.

The AgentRunbook-C V2 retrieval strategy has an important design lesson: learned notes are treated as search leads, not as current-task evidence, and its evidence labels distinguish directly supported, contradicts premise, near match only, and insufficient. Symthaea should test against this level of memory discipline rather than compare only to unqualified summary memory.

Symthaea-specific adversarial additions:
- fact changes over time;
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

Report per-skill accuracy, temporal update accuracy, contradiction handling, abstention quality, provenance precision/recall, retrieval coverage, and p50/p95 query latency.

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
- CfC/LTC;
- HDC associative retrieval;
- relational/event memory;
- graph memory;
- neural memory inspired by Titans/MIRAS;
- bounded test-time adaptation inspired by TTT;
- combined architectures.

Important: Mamba-RS is a Rust runtime/backend, not a synonym for Mamba-3. A software port using an older Mamba checkpoint does not test the Mamba-3 architecture. Verify architecture and checkpoint compatibility before comparing.

Titans/MIRAS and TTT are research directions, not mandatory dependencies. Only include them in the empirical matrix when code, model weights, licenses, and compute make a reproducible test possible.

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

## 7. Industry snapshot (retrieved 2026-12-16)

These are contextual frontier references, not direct model-only comparisons:

- Scale's SWE-bench Pro V2 is a 642-task public suite across 11 repositories with locked evaluation and clean-image re-grading. The live leaderboard reports complete model-plus-agent configurations (for example, Claude Code or mini-swe-agent), with different effort and turn/cost limits. Compare Symthaea only after pinning the same benchmark revision and reporting the full harness and budget. [Official V2 leaderboard](https://labs.scale.com/leaderboard/swe_bench_pro_public_v2).
- Terminal-Bench 4.1's live leaderboard currently lists a top reported result of 71.2% ± 2.9% for Copilot Fusion (max); it also lists model, agent, release date, token use, and cost. This is a terminal-agent system result, not a base-model score. [Official 4.1 leaderboard](https://www.tbench.ai/?version=4.1).
- LongMemEval V2 is especially relevant to Symthaea because it measures whether a system can extract useful experience from large agent trajectories, and explicitly includes query latency as an outcome. Its largest haystacks reach 115M tokens. [Official benchmark repository](https://github.com/xiaowu0162/LongMemEval-V2).

The competitive strategy is not to claim a win based on a local memory score against a frontier coding agent. It is to use the same model and tool budget to show that Symthaea's memory, routing, and evidence layers make sustained tasks more accurate, more corrigible, or cheaper. Then conduct a separate whole-agent comparison against industry systems.

## 8. Benchmark governance

- Pre-register the primary metric and split before looking at final results.
- Maintain frozen fixtures and negative controls.
- Do not tune on hidden test data.
- Keep data provenance and licenses in the benchmark manifest.
- Independently audit graders and failure cases.
- Publish raw task-level outputs where licensing and privacy permit.
- Retain failed experiments and retractions.
- Promote a benchmark from design to runnable only when the harness, dataset, scorer, and reproduction path exist.
