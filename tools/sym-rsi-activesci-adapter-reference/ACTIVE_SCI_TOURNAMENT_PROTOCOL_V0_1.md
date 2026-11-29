# Active scientific discovery tournament protocol v0.1

**Status:** preregistration proposal; no Symthaea benchmark execution or comparative result is claimed.  
**Scope:** ActiveSciBench / LLM-AutoSciLab, with an explicitly separate public-fixture-subset pilot and full-suite qualification.  
**Owners:** #14401 (compatibility adapter), #13739 / #13567 (existing selector and exact decision-value evaluation), #7803 (decision-value benchmark semantics), #13691 (SDCB identifiability/active-science track), #14304 (end-to-end discovery assurance). This document creates no second planner, evaluator, oracle or evidence store.

## 1. Scientific objective: identify mechanisms only when identifiable

The target is not merely low prediction error. A discovery episode must distinguish:

1. **Predictive adequacy:** the model predicts the observed distribution.
2. **Mechanism recovery:** the recovered law or signed causal graph is structurally equivalent to the hidden mechanism under the benchmark's declared equivalence rules.
3. **Identifiability:** the available observations and permitted interventions can distinguish the mechanism from its alternatives.
4. **Decision sufficiency:** all still-plausible mechanisms imply the same decision within declared regret and safety tolerances.

These outcomes are not interchangeable. A system must not claim a unique mechanism when the task is observationally non-identifiable. Conversely, it should not waste experiments identifying distinctions that cannot change the decision. When plausible mechanisms imply materially different actions, acquire evidence that separates the decision-relevant equivalence classes.

**Stopping rule:** stop mechanism-directed experimentation when either (a) an evaluator verifies a mechanism to the declared criterion, or (b) every surviving mechanism implies the same admissible action within the predeclared decision-loss and safety bounds. Preserve unresolved mechanism ambiguity in case (b). Continue or abstain when neither condition is met.

## 2. Benchmark and scope identity

Upstream pin: `scientific-discovery/LLM-AutoSciLab@467fa184ba537d26b2228ee3f3a8c052d9bfca58`.

The upstream project describes:
- ActiveSciBench-Chem: 57 enzyme-kinetics tasks, with a shared seven-variable assay interface;
- ActiveSciBench-GRN: 45 signed gene-regulatory-network tasks across five motif families, three topology variants and three difficulty levels;
- NewtonBench: 12 counterfactual physics-law domains.

The local adapter currently validates only the exact public files pinned in its compatibility manifest: 27 Chem noise records, five curated GRN examples and 18 GRN prompt-noise records. This is **not** the complete 57/45 benchmark. Public fixture subset, official task release, hidden evaluation set and any data-rights-cleared full suite must be named as separate releases. Do not extrapolate public-fixture results to the paper task set.

The upstream project reports 67.6% NewtonBench symbolic accuracy, 35.1% Chem symbolic accuracy, 31.1% exact GRN graph recovery, 72.5% GRN edge F1 and 2–5× sample efficiency against its tested baselines. These are paper/project-reported results under its protocol, not Symthaea results or independent cross-benchmark SOTA. Sources: [LLM-AutoSciLab project and results](https://scientific-discovery.github.io/llm-autoscilab-project/) and [pinned upstream repository](https://github.com/scientific-discovery/LLM-AutoSciLab/tree/467fa184ba537d26b2228ee3f3a8c052d9bfca58).

## 3. Preregistered comparison lanes

### Lane A — paper-method reproduction

Before claiming an improvement over LLM-AutoSciLab, reproduce its reported method on the complete official release, with:
- the same base model where available (the project reports GPT-4o-mini for its main method and LLM baselines);
- the benchmark's task split, oracle, permitted interventions and native query budgets;
- Chem budget 60; GRN and NewtonBench budget 20, unless the official release specifies otherwise;
- identical measurement noise, preprocessing, model fitting, stopping and scoring semantics;
- exact per-task outputs, all seeds, all failed attempts and full resource accounting.

**Gate A:** reproduce the paper's primary native metrics within a predeclared tolerance (initial target ±2 percentage points for headline aggregate metrics, with per-family discrepancies reported). Resolve protocol and task-release discrepancies before proceeding. If the full task/evaluator package or rights cannot be verified, report only the pinned public-fixture subset and do not claim paper reproduction.

### Lane B — controller-only matched tournament

Hold base model, system prompt/context, hypothesis-generation budget, tools, permitted action set, oracle, task split, query budget, inference budget and executor constant. Vary only the experiment-selection/controller policy.

Required arms:
1. Random valid intervention.
2. Fixed/expert or deterministic design.
3. Space-filling design where the domain supports it.
4. Conventional Bayesian optimization / EI or UCB where its assumptions hold.
5. Predictive-uncertainty selection.
6. Hypothesis-disagreement selection (including the upstream-style policy).
7. Posterior-backed EIG with independently recomputed prior, likelihood and posterior.
8. EVSI / expected reduction in terminal decision loss.
9. Distribution-free robust/minimax decision policy when defensible probabilities are unavailable.
10. Current Symthaea selector incumbent.
11. Adaptive Symthaea challenger.
12. Exact non-myopic oracle on tiny enumerable worlds only (upper bound, never a deployable comparator).

The adapter's maximum pairwise total-variation score is a diagnostic. It is not EIG, does not incorporate decision utility or all-in cost, and must not silently become the selector's objective. A high-information experiment that cannot change the terminal decision should lose to a lower-information experiment that resolves a decision boundary when the latter has better decision value.

### Lane C — full-system comparison

Compare complete research agents separately from Lane B. Pin each base model, harness, tool/runtime versions, context window, reasoning setting, retries, tool permissions and inclusive budget. A better full-system result cannot be attributed to the Symthaea controller unless Lane B isolates that controller contribution.

External workflow benchmarks are context, not substitutes for this task-native mechanism tournament. For example, Vals reports GPT-6.2 Astra at 71.43% on Terminal-Bench-Science (scientific terminal workflows) and 68.44% on its Science Index (an equal-weight average of BioMysteryBench, proprietary MysteryMechanism and Terminal-Bench-Science). These metrics do not equal ActiveSciBench symbolic accuracy or exact graph recovery. See [Terminal-Bench-Science](https://vals-ai.com/benchmarks/terminal-bench-science) and [Vals Science Index methodology](https://www.vals-ai.com/benchmarks/science_index).

### External system-level context (separate tracks; never pooled with ActiveSci metrics)

The controller-only tournament above is the primary scientific comparison. Full-system generalist comparisons may additionally report these external boards, each under its own published protocol:

- **Vals Science Index:** its 19 November 2026 leaderboard reports GPT-6.2 Astra at 68.44% (USD 4.76 per test) and GPT-6 Astra at 65.09%. The index weights biology-data investigation, mechanism discovery and research workflows equally. It is a full-system composite, not Chem symbolic accuracy or GRN exact graph recovery. See [official leaderboard and methodology](https://www.vals.ai/benchmarks/science_index).
- **Terminal-Bench-Science:** the 19 November 2026 leaderboard reports GPT-6.2 Astra with Mini-SWE-agent at 71.43% (USD 11.08 per test), measuring expert-authored scientific research workflow completion in a shell. It does not establish correct hidden-mechanism recovery. See [official leaderboard](https://vals-ai.com/benchmarks/terminal-bench-science).
- **ResearchClawBench:** 40 end-to-end research tasks across 10 domains; its score scale defines 50 as matching the target paper and 100 as surpassing it. The published paper reports Claude Code at 21.5 average for the autonomous-agent group and Claude Opus 4.7 at 20.7 in ResearchHarness. The live dashboard returned “No scored runs yet” when checked on 29 November 2026, so those paper results are research baselines, not a verified live leaderboard. See [benchmark paper](https://arxiv.org/abs/2606.07591) and [live dashboard](https://internscience.github.io/ResearchClawBench-Home/).
- **AutoSciRub:** evaluation-first executable rubrics are an important adjacent controller technique. Its 31 August 2026 paper reports average gains of 2.08 points across three LLM backbones on ResearchClawBench under a fixed Codex harness, 2.95 across three agent harnesses with a fixed DeepSeek-V4-Flash backbone, and 16.8 points on a sampled 20-task AstaBench E2E Discovery subset. These are paper-reported gains under those settings, not a universal improvement factor or a Symthaea result. See [AutoSciRub paper](https://arxiv.org/abs/2608.31076).

Use these as separate external tracks. Do not compare the 68.44% Vals composite, 71.43% terminal workflow completion, ResearchClawBench paper score, Chem symbolic recovery or GRN exact graph recovery as if they shared a denominator. A full-system SOTA claim must name the exact benchmark release, model, harness, context, tools, budgets, pricing window, run date and failure handling.

## 4. Metrics — no compensatory aggregate

### Chem
- Symbolic mechanism accuracy under the official equation-equivalence rules.
- Exact mechanism accuracy and parameter error/uncertainty, conditional on correct structure.
- Predictive error (e.g. RMSLE) reported separately from symbolic recovery.
- Relevant-variable precision/recall and false-variable inclusion.
- Query count, wall time and all-in cost to first correct and independently confirmed mechanism.

### GRN
- Exact signed graph recovery.
- Edge precision/recall/F1; direction and activation/repression sign accuracy.
- Variable-selection precision/recall and false regulator inclusion.
- Intervention coverage, graph identifiability and predictive fit as separate metrics.
- Query count and all-in cost to correct graph and independently confirmed graph.

### Cross-task
- Mechanism false-unique / false-discovery rate.
- Identifiability classification and calibrated set coverage/abstention.
- Decision regret and mechanism-selection regret against the exact oracle.
- Calibration (Brier/log loss and reliability; ECE only with declared binning and adequate sample size).
- Query efficiency, inclusive cost per verified mechanism and cost per decision-sufficient conclusion.
- Noise, nuisance, measurement failure and covariate-shift robustness.
- Fresh-family transfer and worst-family regression.
- Failure, timeout, missing, censored, invalid, retried and abstained attempt rates.
- Human adjudication time, disagreement and override rate.
- Independent replay completion and correction latency.

Keep task-native numerators/denominators, physical units and undefined quantities explicit. Do not replace zero-success campaigns with pseudocounts. Do not average Chem symbolic accuracy, GRN exact recovery, ECE, replay rate and cost into a single score.

## 5. Frozen challenge controls

The evaluation set must include:
- observationally equivalent mechanisms with an intervention that does and does not break the equivalence;
- non-identifiable controls where a set-valued answer or abstention is correct;
- prediction-fit controls where a wrong mechanism predicts the observed data but fails under a held-out intervention;
- irrelevant-variable and confounded-variable controls;
- no-information interventions and duplicate/replayed queries;
- shared outcome-label partition mutations and zero-disagreement hypotheses;
- noise-model misspecification, correlated errors and covariate shift;
- out-of-budget, unpermitted, malformed and parameter-mutated queries;
- future-observation/hidden-label leakage and oracle/manifest substitution;
- failed/timed-out observations, retries, lost acknowledgements and partial cost data;
- nuisance mechanisms where only a decision-equivalence class, not a unique mechanism, is recoverable.

Every attempt remains in the denominator. Unsafe or unsupported claims must be rejected or left explicitly unresolved; an infrastructure skip is not a pass.

## 6. Statistical protocol

- Pair policy arms on identical task × seed × initial-evidence blocks.
- Freeze model/runtime/configuration, task release, oracle, stopping rule, metrics and analysis before opening the evaluation labels.
- Use task-family-clustered uncertainty; repeated seeds on one task do not create independent mechanism families.
- Report per-family effects and worst-family outcomes in addition to aggregate summaries.
- Use paired randomization/permutation inference for the fixed-suite estimand where appropriate; use cluster-aware bootstrap/hierarchical sensitivity analyses without pretending that few independent families support precise population claims.
- Add new sealed mechanism families for transfer claims. Do not tune on the exact evaluator oracle.
- Publish complete run manifests, exact SHAs, attempts, failures, resource vectors, receipts and independent replay outcomes.

Minimum confirmatory trial count should be established by a preregistered power analysis using a separate pilot. Do not lower trial count after seeing results. The upstream paper's three-seed summaries are useful reproduction targets but are not sufficient by themselves for broad generalization claims.

## 7. Prospective target ladder (not achieved results)

| Gate | Prospective target |
|---|---:|
| Reproduce published headline metrics before comparative claims | within ±2 pp under matched full-suite protocol |
| Chem symbolic mechanism accuracy | ≥40% (paper reference 35.1%) |
| GRN exact signed graph recovery | ≥40% (paper reference 31.1%) |
| GRN edge F1 | ≥78% (paper reference 72.5%) |
| NewtonBench symbolic accuracy | ≥75% (paper reference 67.6%) |
| Equal-quality experiment efficiency | ≥25% fewer oracle queries than the strongest matched baseline |
| Inclusive cost per verified mechanism | ≥25% lower than the strongest matched baseline |
| Frozen non-identifiability controls | zero false-unique mechanism claims |
| Comparative superiority | paired 95% interval lower bound above zero on the preregistered primary estimand |
| Transfer | positive held-out-family effect with no hidden-family or worst-family safety regression |

A target is not an achieved score. If a target is missed, publish the failure and retain the metric; do not lower the gate post hoc. A superiority claim must identify the exact lane, task release, model/harness, baseline, budget and confidence interval.

### External full-system target ladder (separate from the mechanism-discovery metrics)

| Track | Published reference | First superiority target | Stretch target |
|---|---:|---:|---:|
| Vals Science Index | GPT-6.2 Astra 68.44% (19 Nov 2026) | ≥69.5% | ≥72% |
| Terminal-Bench-Science | GPT-6.2 Astra / Mini-SWE-agent 71.43% (19 Nov 2026) | ≥72.5% | ≥75% |
| ResearchClawBench | 50 means match the original paper; paper's strongest autonomous agent average 21.5 | ≥50 | ≥55 |
| Evaluation-first rubric control | AutoSciRub paper-reported +2.08 to +2.95 points in its matched settings | ≥3-point improvement over no-rubric control | ≥5-point improvement |

These are prospective targets, not measured Symthaea scores. The Vals targets require the same published Science Index release and compatible evaluation settings; the Terminal-Bench target requires the same workflow release and harness. ResearchClawBench must use the benchmark's per-task rubric and scoring scale, with exact task-set version recorded; its live dashboard was unscored on 29 November 2026 when checked. AutoSciRub gains are not a leaderboard metric, so its target applies only to a matched same-task, same-model, same-harness rubric ablation. The benchmark source dates and definitions are recorded in the external-context section above.

A first superiority claim should require both an absolute score above the published reference and a paired uncertainty interval that excludes zero improvement on the same frozen task subset. A cost-efficiency claim should additionally report dollars, tokens, elapsed time, oracle calls, human review and failed-attempt cost. If the evaluation providers or task versions change, establish a new baseline rather than carrying the old score forward.


## 8. Execution order

1. Finish the pinned compatibility and rights audit; preserve subset-only status until full task coverage is proven.
2. Pass the current offline Rust contract workflow on the exact PR head.
3. Freeze positive, negative and non-identifiability fixtures; independently verify hidden-truth separation.
4. Build one Chem and one GRN oracle/replay vertical slice with exact action and result receipts.
5. Reproduce the official method on the complete authorized task release.
6. Run the matched controller-only tournament and ablations.
7. Run sealed fresh-family transfer and blinded independent adjudication.
8. Publish separate task-native metrics and full all-in cost frontiers; only then make scoped comparative claims.

**Current boundary:** PR #14405 is an offline contract and public-fixture validator only. The exact-head focused workflow is pending; there is no ActiveSciBench execution, paper reproduction, Symthaea score, scientific discovery, live-lab capability or SOTA result yet.
