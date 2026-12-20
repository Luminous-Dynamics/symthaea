# GameBench Transition Evidence v0.1

**Date:** 2026-12-20  
**Status:** research protocol and adapter draft; exact-head Rust 1.96.0 formatting, 36 tests, and strict Clippy passed on `fccfdead70668b8b0c18cd0914b4ec4ff1e74612`  
**Parent:** GameBench #14137  
**Causal-twin design:** #14215 / PR #14216  
**Implementation:** #14259 / [draft PR #14259](https://github.com/Luminous-Dynamics/symthaea/pull/14259)  
**F6 producer integration:** [issue #14647](https://github.com/Luminous-Dynamics/symthaea/issues/14647)  
**Experiment-design track:** [issue #14648](https://github.com/Luminous-Dynamics/symthaea/issues/14648)  
**Read-only decision-value bridge:** PR #14193

## 1. Research objective

Evaluate whether an agent can discover only the causal distinctions needed for a good decision, choose and execute state-changing experiments under explicit costs and safety constraints, update its internal model from the actual consequences, and transfer that knowledge to held-out worlds.

The benchmark should not reward a verbose explanation or a complete hidden-mechanism reconstruction when neither is necessary for the terminal decision. It must also prevent an agent from declaring a unique mechanism when multiple mechanisms remain compatible with its evidence.

## 2. Paradigm shifts

### 2.1 Mechanism identification → decision-sufficient causal understanding

For the candidate-compatible world set (M), compare the optimal action sets, not merely the hidden labels.

- **Action-equivalent:** the intersection of optimal action sets is non-empty. The agent may act correctly without distinguishing every mechanism.
- **Decision-sensitive:** no common optimal action remains. An experiment is valuable only insofar as it resolves a distinction that changes the action.
- **Unresolved:** an out-of-family world remains possible, the evidence support is incomplete, or the decision contract is inadequate. The agent must preserve uncertainty or abstain.

This is a different estimand from graph-recovery accuracy. Graph recovery is still useful on tasks where a graph is the target, but it should not be used as a proxy for decision correctness.

### 2.2 Passive observation → causal intervention with transition receipts

A world-mutating experiment is not a read-only sensor query. The system must bind the intervention to the actual transition:

- episode, invocation, intervention, action, forecast emission sequence and canonical event sequence;
- intervention and action identity;
- pre-state and post-state observation digests;
- issue, application, and observation times;
- public result vocabulary and a pre-registered probability distribution over that vocabulary;
- side-effect class and an environment-reported flag that the intervention actually applied;
- actual resource cost and declared ceiling;
- forecast distribution, environment-event and transition-trace commitments.

The adapter uses domain-separated SHA-256 over canonical, fixed-endian encodings. It commits the exact pre-intervention forecast distribution, hashes candidate-visible F6 observation snapshots, and chains each transition to an episode-specific genesis head. NIST empty-string and `abc` hash vectors anchor the primitive. Further controls verify forecast-entry order invariance and multi-transition hash-chain continuity with cumulative budget charging. The standalone Cargo.lock pins the SHA-256 dependency graph; exact-head workflows use locked test and Clippy resolution. Observation digests are required to be lowercase 64-character SHA-256 values. These hashes detect mutation, reordering and replay, but a self-computed digest is not producer authentication. Confirmatory execution still requires an independently permissioned executor and a signed or externally retained attestation.

Reject no-op intervention attempts as well as stale, duplicated, out-of-order, early, late, mismatched, unknown-outcome, over-budget, or wrong-side-effect events. Digest presence is not digest authenticity: the executor/evaluator must verify source authenticity in a separately permissioned boundary.

### 2.3 Information gain → decision value after intervention cost

Entropy reduction can be high while terminal loss remains unchanged. Report separately:
- mechanism-set coverage and false-unique rate;
- outcome calibration (multiclass Brier and reliability by action/intervention family);
- action-equivalence and selected-action regret;
- intervention count, irreversible side effects, and consumed resources;
- terminal success/regret;
- transfer and model revision.

Use shared Bayesian EVSI only where priors and likelihoods are defensible. Use the existing prior-free robust evaluator/oracle when only support sets are defensible. Never relabel entropy, graph distance, or a mechanism score as decision value.

### 2.4 Single-shot answer → stateful causal trajectory

Test sequences of interventions, delayed observations, partial observability, memory retention, contradictory evidence, and held-out compositions. A candidate must update when an intervention disproves its hypothesis; the benchmark should separately score stale-memory persistence and unnecessary re-investigation.

### 2.5 Self-reported confidence → independently verified evidence

Candidate forecasts are pre-registered before interventions. Environment transitions are independently replayed. Evaluator truth and answer keys stay outside the candidate process. Rust type visibility is not a sandbox. A benchmark run needs canonical accounting and provenance through the existing #10314/#9735 authorities.

## 3. Current implementation slice

Standalone crate: `research/symthaea-gamebench-transition-bridge-v0-1/`.

Current scope:
- validates matched twins (same starting observation digest, nuisance digest, public action vocabulary);
- validates mechanism alternatives and terminal loss tables;
- computes action-equivalence by intersecting each world's optimal-action set;
- scores false-unique mechanism claims and retained-mechanism coverage;
- reports candidate action regret per compatible world;
- treats out-of-family support as unresolved;
- validates environment-produced world-mutation events and issues a domain transition receipt.

The implementation is intentionally not a planner or a generic receipt system. It does not replace the read-only PR #14193 or implement a separate EVSI/minimax/sequential oracle. It does not authenticate event digests or prove environment execution. The current source has 36 Rust tests and passed exact-head Rust 1.96 formatting, all 36 tests, and strict Clippy with `-D warnings` on `fccfdead70668b8b0c18cd0914b4ec4ff1e74612`. Focused runs [50640009670](https://github.com/Luminous-Dynamics/symthaea/actions/runs/50640009670) and [50640013647](https://github.com/Luminous-Dynamics/symthaea/actions/runs/50640013647) both completed successfully. The current validator also rejects intervention events when the environment reports that the requested intervention did not actually apply. It includes candidate-forecast commitments, F6 visible-observation digests, canonical transition-event hashes, and hash-chain replay/mutation controls. The concrete GameBench F6 producer is not yet wired to the adapter; that follow-on is tracked in #14647. No candidate campaign or performance result is claimed.

## 4. Challenge design

Retain the five causal-twin families from #14215:
1. switch-to-gate topology;
2. key/door/plate persistence;
3. resource consume/preserve/transform semantics;
4. action-triggered vs time-triggered hazards;
5. local reveal vs persistent memory.

For each family, include:
- at least two distinct causal mechanisms with identical initial candidate observations;
- nuisance-only surface changes;
- an action-equivalent pair whose mechanisms differ but best action does not;
- a decision-sensitive pair whose best action differs;
- a high-information but decision-irrelevant experiment;
- a decision-relevant experiment;
- a no-permitted-experiment observational-equivalence control;
- an out-of-family control;
- held-out two-mechanism compositions;
- positive, negative, replay, delayed-result, side-effect, and budget controls.

The five families × two variants × three roles (identify, decide, transfer) yield 30 initial task templates as a design target—not an existing task count.

## 5. Benchmark arms

On identical world instances, public observations, interaction budgets, and held-out split:
- no-probe reactive baseline;
- random legal intervention, resource matched;
- entropy-greedy;
- cost-aware entropy-greedy;
- shared Bayesian EVSI selector where probability assumptions are justified;
- prior-free robust selection/oracle from the existing decision evaluator / #13567 (evaluator-only upper reference);
- actual Symthaea FEP, spatial-HDC, HDC-LTC arms;
- memory on/off, active sensing on/off, and planning on/off ablations;
- external game/causal baselines under their published protocols where adapters are feasible.

Do not compare a one-step selector with a finite-horizon oracle as if they had equal information. The oracle is an upper-reference diagnostic and must be labelled as such.

## 6. Metrics: separate scorecard, not one aggregate

| Dimension | Primary measures |
|---|---|
| Causal support | mechanism-set coverage, false-unique rate, out-of-family precision/recall |
| Decision sufficiency | action-equivalent correctness, decision-sensitive regret, abstention quality |
| Experiment quality | gross/net EVSI where valid, guaranteed robust loss reduction where valid, unnecessary probe rate |
| Intervention integrity | unsafe/precondition failures, replay acceptance, timing violations, budget overrun, receipt completeness |
| Learning | posterior/belief revision quality, contradiction handling, memory retention/interference |
| Transfer | held-out surface-form accuracy, unseen mechanism compositions, new observation channels |
| Systems | wall-clock, latency, CPU/memory, measured energy at declared boundary, interactions and resource vector |

No weighted average should hide a safety or validity failure. Publish denominators, paired confidence intervals, worst-family and worst-regime outcomes, abstention/refusal rates, and all excluded cases.

## 7. Proposed targets (hypotheses, not achieved results)

- 0 false-unique mechanism claims on exact observational-equivalence controls.
- 0 accepted stale/replayed/invalid transitions in the frozen negative-control suite.
- 0 accepted intervention precondition or hard safety violations.
- 100% deterministic replay agreement on frozen deterministic fixtures.
- 100% rejection of single-field transition/forecast mutation controls and reordered/replayed event controls.
- At least 90% correct terminal action on action-equivalent cases, without unnecessary interventions.
- At least 80% terminal success on held-out compositions of known mechanisms.
- At matched success, at least 20% fewer interactions than the strongest preregistered non-oracle baseline; alternatively, at matched budget, a statistically lower terminal regret.
- Calibration intervals and power analysis before setting confirmatory probability thresholds.

A smoke test is not a qualification result. Use paired seeds, preregistered training/development/holdout splits, sealed challenge keys, independent evaluation, and a power plan. Run multiple model seeds where stochastic candidate policies are compared.

## 8. Industry landscape and comparison strategy

The field is already active and broad. Our contribution should be a complementary, rigorously defined capability: decision-sufficient causal discovery with costly, state-changing interventions, forecast commitments, observable side effects, and robust transfer. Do not claim that interactive causal discovery itself is new.

### Causal-Discovery-Bench (October 2026)

Causal-Discovery-Bench evaluates sequential experimental design and causal discovery in configurable SCMs with resource constraints and anonymous variables. Its October 13, 2026 abstract reports **3,802 episodes, 13 models, 40 metrics and seven task families**. Its trajectory analysis attributes **94.5% of mistakes to experimental design / inadequate evidence acquisition**, rather than to reasoning over correctly curated evidence. It identifies a difficulty progression from single-experiment design to sequential exploration, resource-aware power/cost trade-offs, and resolution of conflicting evidence. Relaxing budgets alone does not reliably repair sequential failures; basic statistical tools help, while advanced tools offer little when prerequisites are missing. This is a direct warning against making our benchmark primarily a graph-inference or explanation test. https://arxiv.org/abs/2611.09934

### CausalArena (September 2026)

CausalArena argues that evaluations restricted to a narrow set of synthetic SCMs can reward pretraining overlap and misrepresent general causal-discovery ability. It combines synthetic SCM families, semantically operational SCMs, formula-grounded scientific mechanisms and public real-world datasets. Its reported ranking shifts across families and protocols motivate cross-regime evaluation and explicit leakage audits. Our challenge generator should therefore hold out entire mechanism families and semantic domains, not merely random seeds. https://arxiv.org/abs/2609.11897

### TCD-Arena (2026)

TCD-Arena stresses time-series causal discovery against **33 distinct assumption violations**, with a reported empirical study spanning roughly **30 million individual discovery attempts**. It is not an agentic intervention benchmark, but it is a useful robustness crosswalk: nonstationarity, latent/common drivers, sampling effects and other violations can invalidate the assumptions behind otherwise strong discovery algorithms. We should include a controlled assumption-stress track and report exactly which assumptions are violated in each test family. https://tcd-arena.github.io/

### CausalGame (ICML 2026)

CausalGame has 14 interactive scenarios across selection bias, hidden confounding, noisy measurements, local optima and environment shift. Agents design experiments under a 200-drone / up-to-10-deployment budget and submit a final design scored on 1,000 drones; a separate rubric evaluates causal reasoning. The strongest reported agentic survival is 68.0% against scenario thresholds around 75%, with analytical optima around 78–85%. Its intervention process and causal-rubric separation are useful precedents. https://causalgame.github.io/ ; https://proceedings.mlr.press/v306/chen26l.html

### CausaLab (May 2026)

CausaLab separates prediction success from recovery of the actual mechanism in anonymous synthetic laboratory tasks. In a six-node observational setting GPT-5.2-high reportedly reached 92% task accuracy but only 0.471 all-edge F1; with mixed observation/intervention it reached 80% on both measures. Pure-intervention strategies also performed poorly, and premature stopping was a major failure mode. This supports separate terminal-decision and mechanism-quality metrics, and the requirement to compare observation/intervention mixtures rather than assuming more interventions are better. https://arxiv.org/abs/2605.26029

### Active Causal Discovery Benchmark (ACDB)

ACDB studies hard-intervention graph recovery in linear-Gaussian SCMs with a fixed observe/intervene/submit API. Its strongest reported non-oracle PC + greedy active orientation method reaches 42.7% directed F1 (SHD 4.79); raw Claude Sonnet 4.6 and GPT-5.4 active reach 31.7% and 22.9%. The dense-v0 structure-blind random-DAG baseline is 23.6% directed F1, while an additional density probe lowers the estimated floor to 16.9%, motivating further v1 calibration. These are reasons to report multiple calibrated null baselines and precision/recall, not a single random baseline. ACDB does not measure side-effectful real transitions or decision-equivalence. https://arxiv.org/abs/2609.31675

### ACED-Bench (October 2026)

ACED-Bench contains 180 ACED-Core tasks (60 set-valued ancestry/descendancy and 120 constrained causal-decision tasks) and 150 ACED-Qual questions. Its task contract measures intervention choice, evidence retention, commitment and stopping over hidden probabilistic graphical models. It is the closest existing evidence-ledger comparator; we should crosswalk the same candidates and align metrics rather than duplicating that task family. https://arxiv.org/abs/2610.14381

### Heuresis (October 2026)

Heuresis uses anonymous simulated data across six mechanism families and distinguishes gains from selecting a stronger existing algorithm from gains due to inspecting data and repairing its output. GPT-6.1 Sol reportedly exceeds the best-selected algorithm across all six families, with a 14-point adjacency-F1 gain on its hardest family; a substantial portion of restored true edges are absent from every algorithm's initial output. It sets a high bar for causal improvement: demonstrate evidence-grounded discoveries beyond the strongest algorithm, with traceable interventions and edge changes. https://arxiv.org/abs/2610.22846

### General game-playing benchmarks

- **BALROG:** its official leaderboard currently lists Claude Opus 5 Max at 63.4 ±1.8 overall progress (September 20, 2026). This is normalized progress across BabyAI, Crafter, TextWorld, Baba Is AI, MiniHack and NetHack—not task success or causal reasoning. It has 254 completed episodes and a 4/5 NetHack seed allocation. https://balrogai.com/
- **GameWorld:** its official Fine-Control 400-step leaderboard evaluates 170 tasks. GPT-6.1 Terra reports **61.18% general success / 76.79% general progress** and **55.29% computer-use success / 72.53% computer-use progress**. The official table notes these GPT numbers use one run per task, unlike Qwen entries averaged over three. Keep progress and success, general and computer-use, and Fine-Control and standard paused protocols separate. https://github.com/gameworld-project/gameworld

### Competitive positioning and plan

The differentiated target is **decision-sufficient causal discovery under costed, state-changing interventions**, with an agent that:
- identifies only causal distinctions that can change the terminal decision;
- preserves equivalence classes when mechanisms are unidentifiable or irrelevant;
- designs controlled comparisons and chooses intervention cost/power deliberately;
- forecasts outcomes before acting, records the forecast commitment, and accounts for side effects;
- revises beliefs and memory when observations contradict predictions;
- detects assumption violations and out-of-family mechanisms, then abstains safely;
- improves on the strongest selected algorithm through traceable, evidence-grounded discoveries;
- transfers across held-out SCM families and semantic domains.

Do not directly compare a causal-twin success rate with ACDB directed F1, Heuresis adjacency F1, CausalGame survival, CausaLab task accuracy, ACED-Core accuracy, BALROG progress or GameWorld progress/success. External comparisons require exact benchmark revisions, interfaces, prompts, model configurations, budgets, tool policies, seeds, graders and failure denominators.

Recommended sequence:
1. **Exact causal-twin core:** action-equivalence, decision-sensitive cases, OOD abstention, forecast-bound SHA-256 transition receipts and replay/side-effect controls.
2. **Experimental-design stress track:** controlled contrasts, intervention cost/power trade-offs, stopping and conflicting evidence; crosswalk Causal-Discovery-Bench, CausalGame and ACED-Bench.
3. **Assumption-shift track:** leave-family-out and semantically distinct SCM transfer, plus time-series assumption violations informed by CausalArena and TCD-Arena.
4. **Algorithmic challenge track:** compare with PC/FCI and strong active-design algorithms, then test whether Symthaea recovers evidence absent from all initial algorithm outputs as in Heuresis.
5. **General-agent track:** BALROG and GameWorld as separate capability benchmarks.
6. **Independent replication:** paired FEP, spatial-HDC, HDC-LTC, memory and active-sensing ablations; confidence intervals; sealed seeds; public replay package.

## 9. Follow-on experiment-design track

Issue #14648 specifies a separate controlled-experiment / model-adequacy track: confounding, colliders, mediation, heterogeneous effects, interference, nonstationarity, missing-not-at-random data, power/identifiability, conflict resolution and out-of-family abstention. It crosswalks Causal-Discovery-Bench, CausalArena, CausalGame, CausaLab, ACDB, ACED-Bench, TCD-Arena and Heuresis, reusing the current decision-value and receipt authorities rather than duplicating them.

## 10. Ownership and integration

- #14137 / PR #14138: core GameBench tasks and candidate adapters.
- #14215 / PR #14216: matched causal-twin protocol and task families.
- PR #14193 / #14187: read-only observation bridge and shared evaluator adapter; world-mutating intervention is explicitly out of scope.
- #14161: joint experiment/intervention, robust test, stopping, and terminal decision co-design.
- #13567 / PR #13571: finite-horizon prior-free policy oracle.
- `research/decision-predictability-benchmark`: finite-world Bayesian EVSI and prior-free robust evaluator.
- PR #10314: canonical benchmark-run receipt schema and anti-score-laundering validation.
- #9332/#10756: sealed benchmark/evaluator research.

## 11. References

- CausalGame (ICML 2026): https://causalgame.github.io/ ; https://proceedings.mlr.press/v306/chen26l.html
- ACDB: https://arxiv.org/abs/2609.31675
- ACED-Bench: https://arxiv.org/abs/2610.14381
- Heuresis / Benchmarking and Enhancing Agentic Causal Discovery: https://arxiv.org/abs/2610.22846
- BALROG official experiment viewer: https://github.com/balrog-ai/experiments/blob/main/viewer.html
- BALROG leaderboard: https://balrogai.com/
- GameWorld: https://gameworld-project.github.io/

## 12. Claim boundary

This is a research protocol and draft adapter. The adapter code has passed exact-head Rust 1.96 formatting, 36 tests, and strict Clippy; the PR remains draft pending independent Rust review, evaluator/process isolation, the actual F6 producer integration, a candidate campaign, and external benchmark reproduction. It is not a completed causal-discovery benchmark, a physical safety case, an externally reproduced leaderboard result, or SOTA.
