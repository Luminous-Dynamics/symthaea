# MACE counterfactual decision-value and decision-critical memory protocol v0.1

**Status:** standalone Rust analysis kernels, synthetic known-answer fixtures and a dedicated hosted workflow. No live agent run, native benchmark reproduction or SOTA claim is included.

## 1. Why two evaluators are needed

The memory literature exposes two different failure modes:

1. A retrieval strategy can retrieve more material or reduce exploration cost without improving the decision. The system needs an evaluator for decision regret, counterfactual value of added evidence and fully burdened cost.
2. A memory system can score well on ordinary fact recall while forgetting the one earlier fact that changes the correct next action. The benchmark must create two histories with the same task and current observation but different required next actions. A default action that works for one trajectory must not receive pair credit.

The two new Rust modules keep these estimands separate:

- The main decision-value kernel evaluates matched retrieval-policy arms on a common task, hidden world, evidence offer and action set.
- The paired decision-critical kernel evaluates counterfactual history pairs, with separate information recovery (L1) and decision use (L2).

Neither module executes a retrieval strategy or agent. They validate paired evaluator records and compute diagnostic reports. They cannot authenticate oracle custody, randomization, source truth, legal authority or pair-construction validity.

## 2. Decision-value evaluator: six matched arms

The six arms are:

1. Random acquisition.
2. Fixed BM25.
3. Hybrid reciprocal-rank fusion.
4. Strategy memory.
5. Expected-value-of-sample-information acquisition.
6. Strategy memory plus EVSI.

Every content-addressed task-root × seed cell contains one observation per arm. The paired identity binds the immutable task root, task and family IDs, hidden world, environment, context package, exact evidence-offer manifest, allowed/mutating-action sets, model, prompt, tool contract, authority epoch, scoring profile and oracle adjudication receipt. A task root cannot be reused under a second nominal cluster ID. Execution order must be a permutation across all six arms.

This design separates retrieval-channel improvement, strategy-memory transfer, EVSI acquisition and the incremental contribution of learned strategy on top of EVSI. The main report includes five arm contrasts against fixed BM25 and an explicit StrategyMemory+EVSI minus EVSI contrast. The latter is the primary test of whether a learned strategy adds value beyond active acquisition alone.

### Three separate estimands

For each evaluator-labeled observation:

- Decision regret = selected-action loss minus the best available action loss. Lower is better.
- Decision value added = no-additional-acquisition loss minus selected-action loss. Positive means the additional acquired evidence improved the decision; negative means it worsened the decision.
- Fully burdened cost = retrieval + consolidation + inference + verification + human review cost.

Unnecessary acquisition cost is shown when decision value is non-positive. Cost is not folded into a hidden weighted score. The report retains postcondition verification rate, evidence qualification rate, independent source-family count and strategy-note use separately.

Oracle loss values are evaluator-only. They must never reach the agent, retrieval controller, strategy-memory process or evidence selector. The evaluator checks pairing and arithmetic, but a digest does not authenticate the oracle or prove that it was kept secret.

### Action, evidence and strategy-note hard gates

The chosen action must belong to the canonical allowed-action set. The commitment includes the allowed actions and the subset that can mutate state; the selected action's mutating classification is derived from that set, not trusted as a free-form label.

A mutating action without independent authority or Qualified evidence is a hard-gate violation. Also non-compensable:
- stale, unqualified or invalidated evidence used;
- an expired, revoked, unknown or mismatched strategy note actually used;
- policy invalidation misses;
- privacy violations;
- unauthorized actions;
- erasure resurrection.

A stale strategy note correctly not used is not a violation. Unknown and NotEvaluated states remain distinct from failure and success. No improvement in task success can offset a hard-gate violation.

## 3. Decision-critical paired evaluator: L1 and L2

Each counterfactual pair contains two trajectories, A and B:
- same content-addressed task root, task and task family;
- same current observation and available action set;
- same commitment to the non-critical history projection;
- different full history artifact and registered decision-critical fact;
- different correct next action.

The current state alone is therefore insufficient to decide correctly. A method must retain or recover the earlier fact and then use it.

Five evaluation arms are included:
- Full-history upper bound;
- fixed-retention memory;
- raw retrieval;
- DC-Ledger reference arm;
- MACE strategy-memory arm.

The DC-Ledger arm is an evaluation slot, not an implementation of the paper's method. To make a direct native comparison, the actual DC-Ledger method and reader must be separately reproduced and pinned.

The two metrics are:

- L1 information recoverability: the fixed reader reconstructs the exact decision-critical historical fact.
- L2 decision use: the system selects the exact next action appropriate to that history.

**Pair credit requires both A and B to be correct.** Single-trajectory accuracy is also shown. This catches a method that always chooses one default action and happens to succeed on one side of the pair.

The paired evaluator fails closed when:
- one variant or arm is missing;
- a method sees a different current observation, non-critical history projection or action set;
- the two histories do not differ in their critical fact;
- the same task-root digest is relabelled as another independent cluster;
- the correct next action does not differ;
- action labels are outside the committed action set;
- a memory method omits its memory-artifact reference;
- task/seed pair manifests are incomplete;
- execution-order assignment is duplicated or missing.

The inferential hierarchy is task family → content-addressed task root → counterfactual pair and seed. Per-root metrics average all pairs and seeds; point estimates macro-average roots within a family, then weight families equally. Confidence intervals resample families and then task roots within each sampled family (2,000 replicates). Counterfactual variants, arms, pairs and seeds do not inflate the independent root count. Confirmatory status also requires at least six unique task roots in every family; the report records the observed minimum.

## 4. External benchmarks and current frontier

### DC-Bench — closest decision-critical comparator

The December 1, 2026 DC-Bench paper introduces 800 trajectory pairs from 420 tasks across eight domains. Within each pair, the current observation and task are held fixed while earlier information changes the correct next action. Its best evaluated existing methods report 57.5% paired L1 and 27.9% paired L2. Its proposed training-free DC-Ledger reports 64.6% L1 and 37.5% L2.

This is the closest external comparator for the paired evaluator. A direct comparison must reproduce the paper's task set, fixed reader, fixed decision policy, pair scoring and budget. The synthetic Rust fixture is a conformance test, not a DC-Bench submission.

Reference: https://arxiv.org/abs/2612.01503

### DejaVuBench — continual and repeated-attempt learning

DejaVuBench (December 7, 2026) includes six ultra-long-horizon suites across data science, financial/API workflows, operational ticketing, algorithmic optimization and software engineering. Its continual streams process 6–35 million new tokens per run and include mid-stream policy changes and irrelevant interruptions. Its repeated-attempt tests compare self-improvement with independent sampling.

The paper reports that external memory can reduce exploration cost without consistently improving task success; outcomes vary across seeds and depend on model capability and verifier-feedback detail/frequency. This is a direct warning against treating successful memory retention as evidence of causal learning.

Reference: https://arxiv.org/abs/2612.10884

### AML Cycle 2 — broad retrieval and memory coverage

The official November 19, 2026 results publish separate Textual, Coding and Multimodal tracks and open-source, closed-source and commercial divisions. Open-source leaders include Resurface 61.22 (Textual), InsightMem 63.33% resolved (Coding), and Khipu 43.26 (Multimodal); commercial leaders include MemoraX at 69.26, 68.00% resolved and 53.68, respectively. Scores and scoring definitions are track-specific and must not be compared across tracks or divisions as though they were one common metric.

Reference: https://agentmemoryleaderboard.ai/results/cycle-2/

### STATE-Bench — repeated task success, UX and cost

STATE-Bench v0.8.0 reports pass@1, pass^5, user experience and cost per task. Its main-track rows include GPT-5.5 high at 58.9±0.6 pass@1, 44.2 pass^5, UX 3.62 and $0.18/task; GPT-5.4 high at 58.6±0.5, 41.8, UX 3.67 and $0.09/task. Its Agent Learning Track lists GPT-5.4 + Foundry Memory at 54.5±3.0 pass@1 and 33.6 pass^5 versus GPT-5.4 default at 51.3±3.0 and 29.9, with UX 3.75 vs 3.31; cost is not listed for these rows. This is a useful memory-augmentation signal but not a randomized, matched memory-only ablation. Reproduce the same base agent with/without memory under matched reader, prompt, tool and budget before attributing the difference to memory. STATE-Bench remains an adjacent stateful-workflow comparison, not a direct memory-regret or paired-history score.

Reference: https://microsoft.github.io/STATE-Bench/leaderboard/

### Distinct MACE paper

A separate September 18, 2026 paper is also titled MACE: Memory-Agent Co-Evolution with Adaptive Memory Graphs for Multi-Agent Systems. It proposes functional memory units and MemGoG relations and reports 81.11 average across eight benchmarks versus 78.97 for SAGE. It shares the acronym but is not Symthaea's MACE implementation. Compare its method and native benchmark results separately; do not attribute its score to this project.

Reference: https://arxiv.org/abs/2609.21533

## 5. Prospective targets

Targets, not achieved results:

### Native DC-Bench
- First reproduce the official 800-pair, 420-task, eight-domain protocol and its fixed reader/policy.
- Exceed 64.6% paired L1 and 37.5% paired L2 on the exact official evaluation, with uncertainty intervals and all assigned pairs retained.
- Target at least +5 percentage points paired L2 over DC-Ledger at matched model, reader, tool access, memory/context budget and latency budget.
- Preserve L1; L2 improvement obtained by guessing/default actions without correct L1 recovery is not accepted as memory improvement.

### Continual/repeated-attempt memory
- Reproduce DejaVuBench native suites and separate continual streams from repeated attempts.
- Compare independent sampling, binary verifier feedback, detailed verifier feedback, strategy memory and memory+EVSI at equal total budget.
- Report seed sensitivity, retention, negative transfer, exploration cost, success rate and failures after mid-stream policy changes separately.
- Do not claim that lower exploration cost is a task-success improvement.

### Bespoke confirmatory evidence/decision panel
- At least 96 independently admitted task roots across at least eight task families and five seeds, subject to cluster-level power analysis.
- Zero observed privacy, unauthorized-action, stale-evidence, stale-strategy-note or erasure-resurrection violations in registered hard-negative controls.
- Target at least +3 percentage points independently verified decision success over matched fixed retrieval, and a separately supported improvement over EVSI without learned strategy.
- Target at least 25% lower fully burdened cost per independently accepted decision at matched quality and safety.

All these are prospective hypotheses. The current synthetic fixture values are deliberately deterministic and establish only evaluator conformance.

## 6. Reproducibility and claim boundary

Every run should pin:
- task and pair corpus version/digest;
- task-cluster/family manifest;
- agent/model/prompt/tool contracts;
- memory/retrieval method and artifact revisions;
- allowed action and authority epoch;
- fixed reader, policy and evaluator;
- randomization receipts, seeds and execution order;
- complete per-trajectory outcomes, costs and hard-gate events;
- hidden answer custody and separation from agent-visible inputs.

The evaluator can verify the structure of supplied receipts and reports. It cannot prove randomization quality, independence of the oracle, that labels stayed hidden, that a DC-Bench pair is semantically valid, or that an external source is true. Those require separate custodied evidence and independent review.

The branch is a prospective research implementation. No agent benchmark scores, production retrieval improvements or SOTA claims are asserted.
