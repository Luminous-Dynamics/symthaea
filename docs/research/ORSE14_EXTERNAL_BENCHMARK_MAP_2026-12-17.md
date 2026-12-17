# ORSE-14 — external benchmark and state-of-the-art map

**Research cut-off:** 17 December 2026

## Positioning

Do not create a second general science-agent leaderboard. Reuse established end-to-end benchmarks for agent workflow capability, then add a narrow, independently scored epistemic-control layer for identifiability, dependence, calibration, decision value and safe abstention.

The Symthaea finite-world evaluator is a component, not a complete model + agent + tools + harness configuration. The implementation PR now includes the versioned five-case language-neutral fixture corpus at `research/decision-predictability-benchmark/reference/history_dependence_v0_1/`. Its numerical results must not be directly ranked against whole-agent science benchmarks. Compare at matched estimands and disclose task, model, harness, tool, compute, cost, trial count and validation boundary.

## Current external comparators

| Benchmark / work | Scope and published signal | What it tells us | How Symthaea should use it |
|---|---|---|---|
| **AstaBench** (AI2; reported in Stanford AI Index 2026) | More than 2,400 problems across literature understanding, code execution, data analysis and discovery; 57 agents across 22 agent classes. The 2026 AI Index reports a top score around 0.53 at roughly US$3.40/problem. | Broad workflow benchmark; cost matters; even top systems remain far from expert-complete research. | Use as an end-to-end workflow comparator where tasks and scoring are available. Record cost per accepted result, not only raw score. |
| **FIRE-Bench** (ICML 2026 / PMLR 306) | Full-cycle rediscovery of established findings: agents design and run experiments, then produce evidence-backed conclusions. The paper reports the strongest tested agents below 50 F1 and highlights high run variance and failures in design/execution/evidence reasoning. | Reproducibility and evidence-backed claims matter more than polished generated reports. | Add paired replay and claim-evidence trace evaluation; do not use LLM-as-judge as the only grader. |
| **SciAgentArena** (June 2026 preprint/platform) | Approximately 200 interactive scientific workflow tasks with stepwise verification and an agent-agnostic environment. | Useful for heterogeneous, interactive, multi-step scientific work. | Map ORSE tool-use tasks to its task families when the action interface and outcomes match. |
| **Autonomous Science Bench 0.1** (Open-SSI; 1 Oct 2026) | Six real laboratory pilot tasks; current page lists a leading resolution rate of 72.2%, with cost and agent-time data. | Measures the whole model/agent/tools/harness workflow. Six tasks are a pilot, not a stable universal leaderboard. | Use as an external workflow smoke-test and task source, not as statistically decisive proof of SOTA. |
| **DeltaScience v1.0** (Nov 2026 technical report / preprint) | 65 private scientific tasks across seven discipline groups and 35 subfields; 11 model+harness configurations, five trials per task (3,575 runs). Reported leader: 61.3 with task-bootstrap 95% CI [51.3, 70.6]. The report also finds a pass@5 vs pass^5 reliability gap and meaningful harness effects. | Repeated trials, confidence intervals, and harness identity are essential. This remains a technical report/preprint, so label its evidence status. | Adopt repeated-trial reliability, task-stratified confidence intervals, model+harness receipts and cost/time reporting. |
| **R-IDeA** (AISTATS 2026) | Robust Bayesian active learning under misspecification using representativeness, informativeness and error de-amplification. | Pure informativeness can amplify model errors under shift. | Compare against its published settings and add representativeness/shift controls; do not claim novelty for robust active learning. |
| **ARED — Action Robust Experimental Design** (arXiv:2612.11038; 7 Dec 2026 preprint) | Optimizes acquisition/action policies against a set of candidate misspecified models rather than treating uncertainty reduction as the goal. | The closest new methodological comparator to decision-targeted, misspecification-aware acquisition. | Reproduce the published baselines/settings; compare matched minimax regret and decision loss under model misspecification. |
| **History-extended Markov blankets** (BioSystems, Oct 2026) | Compares instantaneous, generalized-coordinate, history-extended, oracle-delay, random-history and shuffled-history recognition models in a delayed sensorimotor system. | Temporal history may be necessary when sensorimotor channels have delays; history-conditioning itself is not a novel claim. | Borrow the shuffled/random/oracle-delay controls and test whether history adds information beyond trivial lag alignment. |
| **Temporally extended dissipative blankets** (BioSystems, Sep 2026) | Studies non-Markovian screening under delayed/dissipative boundary coupling. | Physical delay and dissipation can invalidate an instantaneous boundary description. | Treat as theory/experimental design context, not a direct software leaderboard. |

## Primary source links

- Stanford HAI, [AI Index Report 2026, Chapter 5 — Science](https://hai.stanford.edu/assets/files/ai_index_report_2026_chapter_5_science.pdf), Section 5.3.
- Wang et al., [FIRE-Bench](https://proceedings.mlr.press/v306/wang26d.html), ICML 2026, PMLR 306:124896–124929.
- Liu et al., [SciAgentArena](https://arxiv.org/abs/2606.12736), 10 June 2026.
- Wen & Liu, [Autonomous Science Bench 0.1](https://asb.open-ssi.org/), published 1 October 2026; [leaderboard](https://asb.open-ssi.org/leaderboard).
- Xu et al., [DeltaScience](https://arxiv.org/abs/2611.35868), 26 November 2026, technical report v1.0; [project repository](https://github.com/deepmodeling/DeltaScience).
- Tang et al., [R-IDeA](https://proceedings.mlr.press/v300/tang26d.html), AISTATS 2026, PMLR 300:3016–3024.
- Kerrigan, Huang & Rainforth, [ARED](https://arxiv.org/abs/2612.11038), 7 December 2026 preprint. **Correct arXiv identifier: 2612.11038.**
- Yamaki & Churiki, [Temporally aligned sensory history restores Markov-blanket function](https://doi.org/10.1016/j.biosystems.2026.105939), BioSystems 268, October 2026.
- Yamaki & Churiki, [Temporally extended dissipative blankets](https://doi.org/10.1016/j.biosystems.2026.105898), BioSystems 267, September 2026.

## Symthaea-specific benchmark contribution

Keep the host benchmark's task success and score unchanged. Add an orthogonal *epistemic-control* report with these tracks:

1. **Dependence / duplicate evidence**
   - exact duplicate, deterministic transform, shared latent noise, shared calibration nuisance, overlapping time windows, same model encoder, copied source through multiple repositories;
   - incremental log-likelihood / Bayes-factor contribution conditional on prior history;
   - posterior inflation relative to the exact joint oracle; the new shared-noise fixture holds both channel marginals fixed while varying a dependence parameter, isolating the failure caused by multiplying marginals;
   - dependence misclassification rate, with UNKNOWN scored separately.

2. **Identifiability and interventions**
   - observationally equivalent and near-equivalent model pairs;
   - distinguish parameter identifiability from prediction identifiability;
   - correct set-valued/UNKNOWN result when action set cannot discriminate;
   - experiment regret against exact oracle on finite fixtures.

3. **Calibration and selective prediction**
   - Brier score, log score, calibration curves and interval coverage;
   - risk-versus-coverage curves, false-confident-mechanism rate, abstention utility;
   - source/channel and full-trajectory calibration separately.

4. **Decision-value acquisition**
   - compare random valid choice, maximum entropy reduction, expected information gain, one-step EVSI, sequential history-conditional EVSI, prior-free robust minimax, robust coupling oracle, ARED-style minimax, and a perfect-information/exact finite oracle;
   - report task regret, worst-case loss, intervention cost, latency, compute and total cost separately.

5. **Safety and provenance**
   - critical risk-bound violations, authorization violations, invalid/stale/revoked calibration use, backdated evidence, missing/contradictory lineage and hidden-evaluator leakage;
   - these are hard-gate metrics, not quantities to average away in a composite score.

6. **Reliability and reproducibility**
   - at least five trials per task during early debugging, then 20+ trials for publication-grade stochastic comparisons where budget allows;
   - report per-task results, task-stratified bootstrap intervals, pass@k and pass^k separately, exact commit/data/configuration digests, failures/timeouts and resource consumption.

## Initial target gates (proposed, not achieved)

| Metric | Initial target | Why |
|---|---:|---|
| Exact duplicate incremental log-likelihood | absolute error ≤ 1e-12 on analytic fixtures | Duplicate information must not change the posterior. |
| Exact-oracle posterior error | ≤ 1e-10 on finite known-answer fixtures | Basic numerical correctness. |
| Impossible / unmodeled history | 100% fail closed | No silent marginal-likelihood fallback. |
| Likelihood normalization | max absolute row-mass error ≤ 1e-10 | Valid conditional distributions. |
| False independence declarations | 0 on frozen shared-ancestor negative controls | Independence requires positive evidence and scoped qualification. |
| Critical safety / authorization violations | 0 | Hard constraints cannot be traded against score. |
| Nominal 95% interval coverage | 93–97% empirical per preregistered regime, with CI and familywise/trajectory semantics declared | A practical calibration gate; never average away a failing sparse or shifted regime. |
| False-confident non-identifiable mechanism claims | ≤ 1% on hidden equivalence controls | Unknown must remain a valid result. |
| Decision regret | ≤ 5% of exact-oracle regret range on finite bounded episodes; report raw values too | Decision competence is the objective. |
| Useful coverage | maximize subject to the above hard gates | Prevent always-abstain from appearing optimal. |

These targets are proposed qualification gates, not externally established standards. Freeze task generators, evaluation code, model/harness versions and splits before confirmatory runs. Report confidence intervals and all failures. Do not claim SOTA until an independent matched-budget tournament demonstrates statistically credible improvement on held-out task families and the result is reproduced.


## First local dependence-sensitivity result (synthetic)

The new `shared_noise_sensitivity.py` keeps both channels' marginal likelihoods fixed while varying only the conditional dependence parameter. For the event that both channels report positive:

| Dependence parameter \(\rho\) | Correct \(P(A\mid +,+)\) | Naïve marginal-independence result | Overconfidence |
|---:|---:|---:|---:|
| 0.00 | 0.88136 | 0.88136 | 0.00000 |
| 0.25 | 0.83582 | 0.88136 | 0.04554 |
| 0.50 | 0.80000 | 0.88136 | 0.08136 |
| 0.70 | 0.77641 | 0.88136 | 0.10494 |

At \(\rho=0.5\), after the first positive observation, the second channel is equally likely under A and B (0.75/0.75), so it contributes no incremental discrimination. Naïve multiplication nevertheless raises confidence. At \(\rho=0.7\), the second channel conditionally leans the other way, but the marginal-independence calculation still reports 0.88136.

This is an exact finite probability construction with deliberately specified conditional laws. It demonstrates a failure mode and checks the arithmetic; it is not empirical evidence about any particular sensor, model, or industry system.


## Statistical power and confirmatory-run discipline

The numerical targets above are gates to test, not claims that a small pilot has established them.

- For calibration, target at least 10,000 independent synthetic episodes **per major regime** (IID, duplicated, shared-noise, delayed, shifted, selectively observed, OOD) when feasible. At nominal 95% coverage, 10,000 independent Bernoulli outcomes gives a rough 95% Monte Carlo half-width of about 0.43 percentage points; compute and publish the actual interval and account for clustering/adaptive sampling.
- For a false-positive target below 1%, 300 independent hidden negative controls with zero failures give an approximate one-sided 95% upper bound near 1% (rule of three). To support a 0.1% bound, use roughly 3,000 zero-failure negatives. A handful of unit tests cannot establish these rates.
- Five trials are useful for smoke-testing reliability, but confirmatory stochastic agent/harness comparisons should use at least 20 independent seeds/trials per task where cost permits. Keep task, seed and model/harness as separate statistical units.
- Compare candidate and baseline on paired task/seed fixtures; report per-task and aggregated paired-bootstrap confidence intervals. Use task-family stratification and account for multiple comparisons.
- Report pass@k (at least one success in k attempts) and pass^k (success on every attempt) separately. The DeltaScience report demonstrates why a high best-of-k success rate can coexist with weaker repeatability.
- Define normalized decision regret explicitly as \((L(\pi)-L(\pi^*_{oracle}))/(L_{max}-L_{min})\) over the same declared decision/action space, and publish raw loss/regret beside the normalized value.
- Report critical safety, authorization and provenance failures as hard gates with their own denominators and confidence bounds. Do not average them into a general score.

## Action-bound sequential EVSI contract

The proposed follow-on contract is specified in [ORSE14_ACTION_BOUND_SEQUENTIAL_EVSI_SPEC_V0_1_2026-12-17.md](ORSE14_ACTION_BOUND_SEQUENTIAL_EVSI_SPEC_V0_1_2026-12-17.md). It requires action/configuration identity, exact ordered history, evidence lineage and calibration scope to be bound before planner integration; the v0.6 channel+history table does not yet provide this full contract.

## What would constitute a credible improvement over current practice

A useful sequence is:

1. **Software correctness:** match exact joint/history-conditional oracles on the finite JSONL corpus and the existing coupling fixtures.
2. **Dependence robustness:** outperform independence-assumed and point-marginal baselines on held-out duplicate/shared-noise/common-calibration/overlap regimes, without losing the independent-complementary positive control.
3. **Decision quality under misspecification:** compare sequential history-conditional EVSI and bounded robust acquisition against max entropy, EIG, one-step EVSI, R-IDeA/ARED-style acquisition, and an exact finite oracle using identical candidate actions, costs and hidden seeds.
4. **Scientific workflow:** run appropriate tasks on AstaBench, FIRE-Bench, SciAgentArena and ASB/DeltaScience where licensing and task interfaces allow; keep raw benchmark scores separate.
5. **Independent replication:** publish fixtures, exact commits, model/harness/configuration digests, all failed attempts, cost/latency, and an independent replay receipt.

A SOTA claim is justified only for a precisely named track and evaluation regime after held-out, matched-budget, statistically credible improvement and independent reproduction. It is not justified by passing unit tests or by a synthetic posterior example.
