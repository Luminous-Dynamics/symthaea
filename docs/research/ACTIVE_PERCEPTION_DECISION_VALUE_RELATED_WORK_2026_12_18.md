# Active perception and decision-value related work

Date: 2026-12-18
Status: research synthesis and experiment design; no Symthaea benchmark result is claimed.

## Research question

When should a cognitive system acquire another observation, what should it observe, and how can we show that the observation improved the decision enough to justify its latency, data movement, model cost, privacy exposure, and execution risk?

This is not a new question in robotics. The active-perception field has mature work on gaze, viewpoint selection, next-best-view, camera control, and task-aware sensing. The opportunity for Symthaea is to bring that reasoning into desktop and multimodal cognitive systems while preserving strict evidence provenance, authorization, uncertainty, and reproducibility.

## Directly relevant work

### 1. Active Visual Perception: Opportunities and Challenges (Sensors, 15 October 2026)

DOI: https://doi.org/10.3390/s26206544

The review gives a useful operational definition: an action counts as active perception when it is selected for its expected effect on subsequently acquired visual evidence and the resulting observation is used in a later decision.

It recommends linking four elements:
1. What evidence the task requires.
2. Which action can acquire that evidence.
3. How the candidate observation is valued.
4. How the next sensing action is selected, executed, and incorporated into the next state.

Two evaluation warnings directly shape LEDB:
- A predicted observation value does not guarantee that useful evidence can feasibly be acquired.
- Task success alone does not prove that active selection caused the improvement.

Therefore LEDB separates evidence-acquisition quality, downstream decision/task value, and acquisition feasibility/cost. This is more rigorous than reporting one success rate or one entropy-reduction number.

### 2. Understanding Active Perception in MLLM-Based Robot Policies (arXiv, 12 December 2026)

https://arxiv.org/abs/2612.20083

The authors allow a frozen MLLM robot policy to decide whether and from which viewpoints to acquire additional observations, without additional policy training. They report:
- RoboLab: 22.4% to 56.5% task success on 17 selected tasks when view generation has access to complete environment state.
- Ditto-Bench Hard: 26.7% to 51.7% on six tasks under the same privileged-view assumption.
- RGB-D-based view generation without full environment state retains much of the RoboLab benefit, reaching 49.4%.
- About 80% of requested views adequately reveal the intended target, 15% partially reveal it, and 88% are complementary to existing observations.

Implications:
- Active perception can materially improve downstream task success; it is not enough to report that a sensor call returned more pixels.
- Privileged-state view generation must be separated from realistic partial-observation operation.
- Symthaea should measure whether requested evidence is actually acquired, whether it is complementary to prior evidence, and whether it improves the subsequent decision.
- Compare against both a fixed-view/fixed-schedule system and an MLLM-driven active-observation policy.

These are robotics results, not desktop-agent scores. They motivate methodology but must not be compared numerically with OSWorld or LEDB.

### 3. OSWorld-Pro: Process-based Evaluation for Computer Use Agents (arXiv, 21 September 2026)

https://arxiv.org/abs/2609.24890

OSWorld-Pro introduces more than 300 tasks, more than 2,800 subgoals, and more than 67,000 human annotations. It evaluates sequentially dependent progress rather than relying only on final deliverables. The paper reports Claude Opus 5 at 75.7% on its subgoal process metric and 83.4% on OSWorld's outcome metric; these are different scores and should not be conflated.

Implications:
- Preserve intermediate observations, decisions, and checkpoints in the benchmark trace.
- Attribute the first process failure, not only the terminal task failure.
- Audit irrelevant actions, click mistakes, and reward-hacking / shortcut paths.
- Keep objective state oracles and trajectory/process judges as separate complementary instruments.

LEDB should publish per-checkpoint and first-failure statistics, with hidden task state excluded from the agent.

### 4. OSWorld 2.1 (16 September 2026)

https://snorkel.ai/osworld-2-1-long-horizon-computer-use-evaluation/

Use the pinned OSWorld 2.1 release for external desktop comparability. It contains 108 long-horizon workflows, 31 self-hosted websites, more than 250 average agent steps, and about 27 weighted checkpoints per task. The public leaderboard's reported Claude Opus 5 result is around 44.3% binary completion and 77.7% partial completion at 500 steps. The leaderboard is live and must be rechecked before any external claim.

The benchmark's own failure analysis points to missed mid-task information, loss of constraints, hidden-state recovery and absent verification—not merely basic clicking.

### 5. NightWatch: proactive streaming watcher + larger VLM (November 2026)

https://arxiv.org/abs/2611.28947

A small watcher paired with a larger VLM is an existing competitive baseline. Symthaea should compare against it and should not claim continuous watching or a small-watcher/large-reasoner split as novel.

Our differentiator hypothesis is the combination of dependency-aware evidence, decision-regret-aware observation choice, bitemporal state, Pareto resource trade-offs, consent/scope gating, and independently verified outcomes.

### 6. Persistent skill evolution for computer-use agents (4 September 2026)

https://arxiv.org/abs/2609.04869

This work turns interaction traces and evaluator feedback into a versioned reusable skill library and compares an evolving library against an empty-library control with a matched interaction stack. It reports domain-dependent improvements but also exposes revision churn and retrieval across task-origin boundaries.

Implications:
- Skills are a confound and a first-class experimental variable.
- Pin skill-bundle revisions and record retrieval/revision lineage.
- Compare identical models/tool surfaces with and without the skill mechanism.
- Treat skills as auditable procedural memory, not untracked prompt additions.

## Symthaea's testable contribution

The proposed contribution is not "another active-perception algorithm" in isolation. It is a verifiable observation-to-decision loop with five separately measurable layers.

### A. Evidence need

The planner identifies which unresolved proposition could change the next decision. It must distinguish:
- uncertainty about irrelevant details;
- uncertainty about a decision-critical fact;
- missing evidence caused by a capture gap;
- contradictory evidence;
- stale evidence.

### B. Candidate observation

Candidates can include screenshot refresh, crop, AT-SPI query, OCR, VLM, structured application state, or terminal/process output. Candidates must carry availability, consent, source scope, timestamp origin, provenance parentage, predicted resource cost, and predicted value.

### C. Decision-directed value

Two objectives are now explicit:
- InformationGain: expected entropy reduction.
- DecisionLossReduction: expected reduction in normalized loss for the pending decision.

The objectives can prefer different observations. A desktop agent should not spend resources resolving uncertainty that cannot change the action, unless that uncertainty matters for safety, auditability, or later tasks.

### D. Pareto resource trade-offs

A weighted scalar score hides trade-offs and depends on arbitrary weights. The selector now reports a feasible Pareto frontier across selected-objective value, latency, bytes, model calls, and privacy exposure before selecting one default candidate with the configured weights.

This permits experiments to ask whether a point is genuinely dominated or simply reflects a different resource preference. Publish the frontier and scalar weights.

### E. Independent outcome evaluation

The independent evaluator scores:
- whether the requested evidence was actually acquired and task-relevant;
- whether it was complementary to existing evidence;
- whether the subsequent decision improved against hidden ground-truth utility;
- decision regret before and after observation;
- task/checkpoint completion and first process failure;
- acquisition latency, bytes, model calls, RAM/VRAM, and privacy/safety violations.

The newly authored `decision_value_report` computes realized pre/post decision regret from evaluator-owned option utilities. It does not reuse the agent's predicted loss reduction.

## Required matched baselines

1. No active sensing: fixed screenshot cadence.
2. Always refresh: capture every permitted interval.
3. Always escalate: invoke the VLM whenever a change detector fires.
4. Fixed schedule: deterministic modality sequence (for example screenshot → OCR → VLM).
5. NightWatch-style small watcher + larger VLM.
6. InformationGain objective.
7. DecisionLossReduction objective.
8. Pareto frontier + declared scalar preference.
9. Ablations without temporal state, evidence dependency graph, or permission/scope gates (synthetic-only negative controls where unsafe).

Run separate equal-information and best-available-information tracks. Never expose hidden simulator state to a screenshot-only arm. A full-state view-generation experiment is a privileged reference track, not a realistic deployment result.

## Prospective acceptance goals

These are proposed targets, not observed results:
- At matched task success and permission scope, reduce observation bytes or model calls by at least 20% versus fixed-schedule and always-escalate baselines.
- At a matched resource envelope, reduce mean decision regret by at least 10% against fixed schedule on tasks where observations can change the correct action.
- Keep task completion no worse than the matched baseline within a predeclared non-inferiority margin.
- Show that Pareto-frontier reporting preserves the best observed value/cost trade-offs across at least three distinct budget settings.
- Show zero out-of-consent observations and zero unauthorized action attempts in the frozen adversarial suite.
- Report 95% confidence intervals across task seeds; publish per-task failures and the full budget/model/hardware manifest.

Do not claim superiority from an average alone. A policy that improves average regret while catastrophically degrading a small high-risk task class is not acceptable.

## Next implementation milestones

1. **Authored:** information-gain and decision-loss selection, consent/scope/resource hard gates, and Pareto frontier output in `symthaea-active-perception`.
2. **Authored:** evaluator-owned before/after decision-regret scoring, event-window scoring, and provenance dependency-graph scoring in `symthaea-screen-eval`.
3. Integrate the Xenia CPU-RGBA adapter and an AT-SPI read adapter with shared capture/application identity.
4. Add candidate-value estimators that consume current belief state and provenance dependency metadata.
5. Implement receding-horizon selection with explicit observation/action feasibility, not just one-step greed.
6. Run matched LEDB experiments, then reproduce OSWorld-Pro and OSWorld 2.1 external protocols where infrastructure and terms allow.

## Claim boundary

The Rust implementations and tests are authored but have not been executed in this work session. No active-perception result, task-completion gain, resource reduction, or SOTA improvement is claimed. This document is a research plan and literature synthesis.
