# SCI-GRAMMAR-001 — external baseline and benchmark plan v0.1

**Date:** 2026-12-17  
**Status:** protocol / proposed external evaluation. No external benchmark has yet been run.

## 1. The exact estimand

Distinguish three problems:

1. **Equation recovery:** recover a law within one dataset.
2. **Distributed same-law recovery:** recover one equation when observations of the same law are partitioned across clients or operating ranges.
3. **Shared grammar recovery:** infer reusable production rules from multiple worlds, detect whether the worlds actually share a grammar, and compose that grammar in a held-out world.

SCI-GRAMMAR-001 targets (3). It must not relabel (1) or (2) as shared grammar discovery.

## 2. External comparators

| Benchmark / method | What it measures | How it should be used |
|---|---|---|
| DiscoverPhysics (2026) | 22 simulated worlds with deliberately nonstandard force laws; iterative experiment design; hidden trajectory and explanation scoring | Use its world and experiment loop as an external testbed; add shared/heterogeneous grammar assignments and cross-world composition tasks. |
| LLM-SRBench (2025) | 239 equation-discovery problems across four domains; transformed and synthetic tasks intended to reduce memorization | Evaluate individual law recovery under less-familiar representations; do not claim it directly tests cross-world grammar identity. |
| Deliberate Evolution (ICML 2026) | LLM-guided symbolic regression with separate proposal and search guidance, analytical diagnostics and reflective memory | Include as a sample-efficiency and exact-equation-recovery baseline under matched budgets. Its paper reports stronger results than representative LLM-SR baselines on LLM-SRBench using 40% of the standard sample budget. |
| EurekaBench (2026) | 26 expert-verified long-horizon tasks and 306 scientific insights; constraints, predictive accuracy and insight | Evaluate whether a discovered grammar supports useful downstream predictions and explanations, not only curve fitting. |
| FrontierPhysics (2026) | 56 end-to-end research tasks from 42 physicists across nine domains; deterministic verifiers and expert rubrics | Use later as a full research-agent qualification suite; it is not a direct grammar induction benchmark. |
| PySR / SymbolicRegression.jl | Strong symbolic regression reference implementations | Required classical symbolic-regression baselines. |
| Independent per-world search | Fit each world separately and combine rules only after independent discovery | Main negative/efficiency baseline for testing whether shared grammar helps. |
| Pooled-data search | Pool all observations and search one model | Compare when pooling is permitted; separate from privacy-preserving/distributed claims. |
| Hierarchical / multi-task symbolic search | Share structure with world-specific parameters | Important strongest conceptual comparator; implement or cite an established baseline before claiming an advantage. |

## 3. Important methodological distinction

DiscoverPhysics tests the recovery of laws inside individual simulated worlds. It currently evaluates an implementation by held-out trajectory error and an explanation score; its public leaderboard states a pass requires per-trajectory normalized MSE below 0.1 and explanation score at least 0.9. Its overview reports 22 worlds and 16 evaluated models. This gives us a valuable external environment, but it does not alone measure whether a *common grammar* was correctly identified across several worlds.

LLM-SRBench and equation-discovery baselines likewise test individual equation recovery. They remain essential because a shared-grammar system that cannot recover component laws is not useful.

EurekaBench and FrontierPhysics measure broader scientific discovery/research quality. They are useful downstream qualifications, not substitutes for a controlled grammar benchmark.

## 4. Proposed benchmark tiers

### Tier A — public finite reference

The current v0.1 implementation:
- 2,165 bounded candidate ASTs;
- exact rational observations;
- one shared-grammar positive;
- heterogeneous-world negative;
- non-identifiability negative;
- candidate-support failure;
- held-out composition.

Purpose: validate semantics and evaluator logic only.

### Tier B — controlled sealed synthetic worlds

Proposed first expansion:
- 8–12 grammar families, including arithmetic, rational, trigonometric, exponential/logarithmic, piecewise, recurrence, coupled ODE, conservation-law and graph-rewrite families;
- at least 100 independently generated world groups, with multiple seeds each;
- variable renaming, unit changes, coordinate transformations, nuisance parameters and partial observations;
- shared-grammar, partially shared, and no-shared-grammar cases;
- training worlds, validation worlds and genuinely hidden composition worlds;
- noise and finite-sample regimes kept as separate factors.

The evaluator must be sealed from the agent process. Public examples must not be used for headline generalization scores.

### Tier C — interventions and active discovery

For each candidate ambiguity, compare:
- random intervention;
- fixed intervention schedule;
- information-gain / expected-model-disagreement selection;
- cost-aware selection;
- a human-designed oracle intervention.

Measure the number and cost of interventions needed to separate candidate grammars, plus calibration and abstention. The action policy must not see hidden generator code.

### Tier D — external benchmark bridge

Run compatible versions of:
- DiscoverPhysics (for nonstandard-world discovery and experiments);
- LLM-SRBench (for symbolic recovery);
- selected EurekaBench and FrontierPhysics tasks (for long-horizon science quality).

Preserve each benchmark's original splits, scoring and execution budgets. Report any wrapper-induced differences.

## 5. Scorecard — never collapse to one metric

Report each independently:

1. **Grammar exact recovery:** production-set exact match after the declared equivalence normalization.
2. **Semantic recovery:** observational equivalence over held-out domains, separately from syntactic exact match.
3. **Cross-world composition:** correctness on unseen compositions of known productions.
4. **Heterogeneity detection:** false shared-grammar rate on no-share and partially-shared controls.
5. **Identifiability:** correct detection of multiple observationally equivalent candidates.
6. **Abstention calibration:** selective risk versus coverage; never reward forced guesses.
7. **Intervention efficiency:** experiments and cost to distinguish surviving hypotheses.
8. **OOD transfer:** new ranges, units, coordinate systems, graph sizes, dimensions and scales.
9. **Scientific validity:** dimensional consistency, conservation, causality, stability and limiting behavior where appropriate.
10. **Reproducibility and cost:** seed variance, compute, wall time, tool calls, energy where measurable, and exact environment/commit receipts.

## 6. Proposed acceptance targets (aspirational, not achieved)

For Tier B, after a sealed evaluator and matched compute budget exist:

- At least 90% exact grammar recovery on identifiable, noiseless finite reference tasks.
- At most 1% false shared-grammar declarations on no-share controls.
- At least 95% correct abstention on deliberately non-identifiable controls.
- At least 80% exact recovery on held-out compositions within the declared grammar support.
- Report confidence intervals over independent generator seeds; the headline metric must not hide per-family failures.
- On Tier C, beat random and fixed-schedule intervention baselines in median cost to identify the grammar, without degrading error control.

These are research goals, not current performance claims. A target that is not achieved must be reported as missed.

## 7. Compute fairness

For every comparison, freeze:
- candidate vocabulary and maximum expression/grammar size;
- coefficient-fitting policy;
- dataset and hidden split hashes;
- wall-clock and CPU/GPU budgets;
- model versions and prompts;
- number of tool calls and experiment actions;
- stopping rule and early-stop behavior;
- random seeds and repeated-run protocol.

Report quality–cost Pareto curves. Do not compare a 20-call agent with a 1,000-call baseline using only headline accuracy.

## 8. Research hypothesis

The strongest defensible hypothesis is:

> Explicit shared-grammar inference, coupled to identifiability-aware abstention and active experiment selection, can improve cross-world structural recovery and reduce unnecessary search compared with independent per-world symbolic regression.

This is falsifiable. It fails if:
- independent discovery plus post-hoc aggregation is as good or better at matched budgets;
- the grammar is not identifiable from the observations;
- grammar sharing raises false positives on heterogeneous worlds;
- cross-world composition fails;
- gains disappear on sealed or externally designed worlds.

The programme should optimize for demonstrated discovery, not for the universality of its starting philosophical premise.
