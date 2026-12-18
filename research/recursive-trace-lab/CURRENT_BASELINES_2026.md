# Contemporary baselines and positioning (2026-12-17)

This note records the strongest directly relevant methods found in the current research scan. It is not a complete survey and does not claim a universal state-of-the-art ranking.

## Direct comparators

| Work | What it contributes | Implication for RTL Lab |
|---|---|---|
| **Adaptive state-action abstractions via rate-distortion** (Rosas, 2026-06-04, arXiv:2606.06123) | Dynamically changes abstraction granularity using a performance certificate that separates learning error (Bellman residual) from abstraction error (bisimulation metric). | This is a close comparator to adaptive observer-frame selection. RTL needs to show what exact first-return traces and recursive policy kernels add beyond error-triggered refinement. |
| **Q-Shaped Options (QSO)** (arXiv:2610.12135, 2026-10-08) | Learns option/action abstractions shaped jointly by high- and low-level Q functions, preserving distinctions needed for low-level control while coarsening irrelevant distinctions at the high level. Reports 54% average success over 11 OGBench environments versus 49% for the next-best DSHARSA method in its reported table; 95% bootstrap intervals over 4 seeds. | This is a mandatory hierarchical state/action abstraction baseline. A simple claim that RTL “changes representation at multiple levels” is not novel enough. We must compare semantic frame transitions, first-return exactness, cross-frame handoff, and recursive selection against QSO. |
| **Stable Temporal Abstraction via Constrained Optimization (STAC)** (2026-10-04 preprint) | Treats premature replanning and stale persistence as constraint costs at the hierarchical boundary. Reports success improvements over a strong hierarchical baseline on ALFWorld and WebShop across two language backbones. | Add dwell-time/hysteresis and switching-stability metrics. Meta-policy switching that thrashes between frames is a failure, even if its one-step objective looks good. |
| **Value Flows** (ICLR 2026) | Models the full future return distribution with flow matching and uses return uncertainty in learning; reports 1.3× average success improvement over prior methods across 37 state-based and 25 image-based tasks. | A useful value/uncertainty baseline and inspiration for distribution-aware frame selection. RTL should not use a single entropy scalar when risk-sensitive return distributions are available. |
| **pymdp 1.0 / JAX backend** | Active inference in discrete-state MDPs with JIT, autodiff, accelerator execution, batched simulation, and model-fitting workflows. | Compare as the active-inference baseline. Do not claim the Rust trace engine is a superior training framework; its proposed edge is exact trace semantics, typed frame switching, visible/hidden cost accounting, and reproducible auditability. |

## Benchmark resources

### OGBench

OGBench is an ICLR 2025 benchmark for offline goal-conditioned RL. It contains 8 environment types, 85 datasets, and reference implementations of 6 representative algorithms. It covers PointMaze, AntMaze, HumanoidMaze, AntSoccer, manipulation (Cube, Scene, Puzzle), and Powderworld; it supports pixel and state observations.

Use OGBench as a controlled application benchmark, not as a direct mathematical trace benchmark. A fair RTL experiment could derive several permitted observation frames from the same base environment (e.g. coarse position-only, local sensor, full proprioceptive state, or pixel/crop resolutions) while keeping train/test data, action space, and compute budgets identical. Evaluate the same tasks with fixed-frame, rate-distortion refinement, QSO, and RTL-style switching. Explicitly document that adding observation restrictions changes the problem; do not compare scores to original OGBench leaderboards unless the observation protocol is identical.

### MiniGrid / partially observed navigation

Use a small partially observed grid suite for the first controlled experiment because the ground-truth process, hidden excursions, frame masks, and regime transitions can all be known exactly. This is a better place to test the first-return mathematics before moving to continuous locomotion or manipulation.

### ALFWorld / WebShop

These are relevant for the separate question of stable hierarchical planning in language agents. STAC's results make subgoal churn, stale persistence, recovery time, and boundary decision costs appropriate metrics. They are not the first benchmark for the mathematical trace engine.

## What may be genuinely differentiated

The research opportunity is a **certified, cost-aware, recursively selected observer-frame system** that combines rather than ignores the best adjacent ideas:

1. **Exact trace semantics:** compute first-return transition kernels under explicit transience conditions.
2. **Adaptive fidelity:** choose coarse/fine observer frames using a task-specific error budget, comparing abstraction error against learning/prediction error (rate-distortion and bisimulation baselines).
3. **Stable switching:** use explicit switching costs, hysteresis, and minimum dwell-time constraints; report churn and stale-frame penalties (STAC baseline).
4. **Cross-frame handoff:** define a mathematically valid transition/belief transport when a new frame does not contain the current visible state. This is not solved by merely selecting a new frame ID.
5. **Distribution-aware decisions:** measure return-time and outcome distributions, not only expected values; compare with distributional value methods such as Value Flows.
6. **Recursive policy selection:** test whether a meta-policy over frame-changing policies adds value beyond a strong two-level state/action abstraction method such as QSO.

The novelty claim must be narrow and evidence-backed. If the system only implements a hierarchy of policies, QSO and classical HRL already cover substantial parts of that territory. The potential contribution is the combination of first-return trace semantics, well-defined frame handoffs, exact/approximate error control, and measured gains from recursively selecting the observer itself.

## Candidate first application benchmark

Build a finite-state **Switching Frame Lab** before using a large continuous-control environment:

- 32–256 latent states with a known Markov transition kernel;
- two to five legal observer frames with deliberately different predictive sufficiency;
- a hidden regime change that makes the initially preferred frame suboptimal;
- explicit frame-switch duration and switching cost;
- a task reward plus a proper predictive scoring rule;
- a controlled choice of whether the policy can continue, switch frame, or request a new candidate frame.

Compare:

- fixed best frame (oracle upper bound);
- fixed frame chosen on training data;
- random frame switching (negative control);
- rate-distortion / bisimulation-error refinement;
- QSO-inspired hierarchy or an equivalent learned state/action abstraction;
- STAC-style stability constraints;
- RTL policy-only and RTL meta-policy ablations;
- an oracle meta-policy upper bound.

Primary outcomes: held-out prediction loss, cumulative regret, recovery delay after regime shift, raw compute, hidden excursion duration, frame-switch churn, and failure rate under non-returning hidden classes. This benchmark isolates the contribution of observer-frame recursion and is reproducible without large training runs.


## Additional required baselines surfaced in the latest review

### Non-stationary bandit frame selection

Garivier and Moulines analyze discounted UCB (D-UCB) and sliding-window UCB (SW-UCB) for piecewise-stationary reward distributions, establishing regret upper/lower bounds that match up to logarithmic factors under their assumptions. These are established baselines, not new RTL contributions. The lab's current pilot includes simplified UCB-style implementations for a small two-frame comparison; it should **not** be presented as a faithful reproduction of their theorem-backed algorithms until the exploration terms, window assumptions, and tuning are matched exactly. [Garivier & Moulines, arXiv:0805.3415](https://arxiv.org/abs/0805.3415).

For contextual settings, non-stationary generalized linear bandits with sliding-window or discounted maximum-likelihood estimators provide another relevant baseline. These should be added when frame utility depends on task context, belief state, or observed environment features rather than a scalar arm mean.

### Markov-chain state reduction with error bounds

The 2025 paper *Formal error bounds for the state space reduction of Markov chains* derives bounds for approximation errors in transient distributions, for discrete- and continuous-time chains, and relates zero error to exact/weak lumpability and other aggregation properties. This is a mandatory baseline for any RTL extension that goes beyond exact subset tracing into approximate feature abstractions or coarse-graining. The exact finite-state first-return engine is not a substitute for approximate state-reduction bounds. [Performance Evaluation (2025)](https://doi.org/10.1016/j.peva.2024.102464).

### Current active-inference tooling

`pymdp` 1.0 is JAX-first: JIT, autodiff, accelerator-friendly CPU/GPU/TPU execution, batched rollouts, model fitting, and sparse dependency structure are part of its public workflow. RTL's Rust engine should not claim to beat it as a general active-inference/training stack. The fair comparison is whether an exact trace/Markov-renewal observer layer can add value to a capable active-inference baseline without degrading its planning, calibration, or throughput. [pymdp 1.0 release notes](https://pymdp-rtd.readthedocs.io/en/main/development/release-notes/).

### Distributional planning and temporal risk

ICLR 2026's *Value Flows* learns full future-return distributions with a flow-matching objective and reports experiments over 37 state-based and 25 image-based tasks. This is a useful comparator for risk-sensitive policy selection. RTL's first-return distribution describes observation-window return times and destination states; Value Flows describes future task returns. These are complementary distributions, not the same mathematical object. [ICLR 2026 Value Flows](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d11731354c5e446df4e050a89df78522-Abstract-Conference.html).

## Stronger differentiation after this review

The potential novelty is narrower but sharper:

1. Exact subset first-return trace with existence conditions.
2. Joint visible-destination / raw-duration kernel, not only an average holding time.
3. Explicit first-hit handoff with non-arrival mass between frames.
4. Recursive selection of observer frames with a declared state/belief transport semantics.
5. Cost-aware, stable, uncertainty-aware frame switching, evaluated against UCB variants, contextual bandits, QSO, STAC, rate-distortion abstraction, and active inference.

The present research branch has only the mathematical reference and small synthetic pilots. It has not yet demonstrated a competitive adaptive agent, and no SOTA claim is warranted.


## Newer direct competitors and late-2026 world-model results (reviewed 2026-12-17)

### Online policy-wise abstraction selected using free energy (IEEE TNNLS, 2026-09-30)

*Online Policy-Wise State Abstraction for Reinforcement Learning Agents Leveraging Free Energy* proposes parallel learners sharing replay: one full-state learner plus learners applying adaptive binary masks to state dimensions; a free-energy metric selects which learner supplies the action. The reported aim is online, task-relevant abstraction and lower regret under limited learning budgets. This is especially close to RTL's "select the representation while acting" premise. Its abstract is available through PubMed; full methods/results should be obtained before designing a fair reproduction. DOI: [10.1109/TNNLS.2026.3735939](https://doi.org/10.1109/TNNLS.2026.3735939).

**Implication:** RTL cannot claim novelty from online state abstraction plus free-energy-based selection. The comparator should include full-state and masked parallel learners, replay sharing, and the same selection budget. RTL's possible distinction is the typed separation of return traces, lumpable quotients, sensor models and cross-frame handoffs, plus temporal-return distributions and explicit non-arrival mass.

### H-JEPA (2026-10-05)

*H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning* learns action-conditioned predictive models at separate latent spaces and temporal strides. Its three-level hierarchy raises reported Visual AntMaze success from 18% to 73% while using less planner compute than the flat JEPA baseline; it also studies DROID real-robot videos. [arXiv:2610.06805](https://arxiv.org/abs/2610.06805).

**Implication:** hierarchical latent state spaces and multi-timescale prediction are already a strong current direction. RTL should be tested as an observer-transform and temporal-kernel layer on top of capable world models, not positioned as the first method to learn multiple abstraction levels.

### LAPA: closed-loop competence / landing gap (2026-12-02)

*Plan Where You Land: Closed-Loop Adaptation for Hierarchical World Models* identifies a mismatch between where an offline high-level model predicts the lower-level controller will land and where that actual controller lands. It reports that practice episodes from the deployed controller can be much more informative than large amounts of demonstrator-only data; the paper reports gains across HWM/H-JEPA variants and held-out maze tasks. [arXiv:2612.04158](https://arxiv.org/abs/2612.04158).

**Implication:** a frame/meta-policy cannot rely only on abstract model predictions. It should learn a calibrated *closed-loop handoff model* conditioned on the actual lower-level controller, and attribute frame-switch failure to (a) wrong world dynamics, (b) abstraction/observation loss, or (c) controller competence/implementation error. This becomes a mandatory benchmark axis.

### FoBA: bidirectional planning in hierarchical world models (2026-12-11)

*Forward Proposals, Backward Anchors: Bidirectional Planning in Hierarchical World Models* adds backward goal-conditioned anchors and a calibrated reachability score to frozen hierarchical JEPA models. It reports improvements over released LeWM, H-JEPA and HWM official planners on seven standard/hard tasks, with large reported gains on difficult layouts at comparable or lower model FLOPs. [arXiv:2612.19224](https://arxiv.org/abs/2612.19224).

**Implication:** recursive observer selection should not be only a forward uncertainty-driven loop. It should support backward constraints from target requirements: which frames would make a goal or invariant observable/reachable, and which handoffs have a calibrated chance of success? A new benchmark should include blocked routes, hard-to-reach target frames, and backward-reachability calibration.

### STAC and Q-Shaped Options remain mandatory

STAC explicitly constrains premature replanning and stale persistence; QSO learns option abstractions that must preserve both high- and low-level control-relevant information. Both are close comparators and must remain in the benchmark matrix. [STAC](https://arxiv.org/abs/2610.05473), [QSO](https://arxiv.org/abs/2610.12135).

## Revised novelty thesis

Do not claim that RTL invents recursive abstractions, multi-timescale latent models, value-guided state abstraction, or temporal stability. Those areas have credible 2026 work.

A defensible RTL contribution would need to demonstrate all of the following:
1. A typed algebra that distinguishes return-window trace, exact/approximate state quotient, observation model, and policy-conditioned view.
2. A joint first-return destination-duration kernel and a probabilistic cross-frame handoff with non-arrival mass.
3. A closed-loop handoff/landing model calibrated to the actual lower-level controller.
4. Forward/backward frame reachability and explicit safety/observability constraints.
5. A controller that improves the Pareto frontier of task performance, calibration, recovery, and raw compute over QSO/STAC/policy-wise abstraction/H-JEPA+FoBA+LAPA baselines.

The current Rust prototype implements parts 1 and 2 for finite Markov kernels, plus exact strong-lumpability validation. Parts 3–5 are research targets, not accomplishments.


## LAPA comparison sharpened from the full paper (2026-12-17)

The December 2 LAPA paper deserves a direct, faithful reproduction target rather
than a passing citation. It formalizes the deployed controller's landing law
P_L(z' | z, c), identifies the non-identifiability of this law from
demonstrations outside their state-action support, and learns a landing
predictor Phi from the agent's own practice. Failure attribution compares the
low-level planner's predicted terminal state with the actual landing and routes
updates to the high or low level. Its reported results include 6–52 point gains
in 17 hierarchy/task combinations, and an improvement from 9% to 61% on a
held-out maze. It also reports that a few hundred controller-practice episodes
can help where 100k demonstrator transitions do not.

The paper's formulation distinguishes the conditional mean landing from
conditional dispersion through a bias-variance decomposition. Its reported
landing predictor is an ensemble of five three-layer MLP members. This means
RTL must not claim that simply learning a full landing distribution, using
ensembles, or consuming own-controller data is novel.

The candidate RTL distinction is more constrained:
- encode a discrete or discretized semi-Markov handoff as a normalized joint
  law over destination frame/state, elapsed raw time, and non-arrival mass;
- attach the controller version, source frame, transform semantics, and
  validation receipt to that law;
- compose handoff laws across a sequence of frame transformations while
  preserving explicit error budgets;
- support backward target reachability over those distributions, rather than
  only forward mean-landing prediction.

This is a research hypothesis. It must be evaluated against a faithful LAPA
baseline with the same controller, practice interactions, task observations,
and compute budget. Primary outputs must include task success, landing
negative log-likelihood/Brier score, calibration, non-arrival detection,
time-to-goal distribution, and success per planner FLOP. If a continuous latent
model can outperform the discretized kernel at equal cost, RTL should adopt
that result rather than insisting on a Markov representation.

## New pilot evidence (screening only)

The closed-loop competence pilot finds that the offline route ranking can
reverse under a changed deployed controller; a first-transition-only score
stays misled, while both flat route-success feedback and stagewise backward
estimation recover the stronger route. The latter does not beat the flat
baseline in the two-route toy environment.

The compositional handoff pilot is a narrower sample-efficiency result:
training on only two route combinations exposes six reusable primitive
landings; a stagewise model composes those into an unpracticed route and
selects it more often than terminal-only route UCB at small practice budgets.
The UCB baseline catches up by 512 attempts. Crucially, the structured method
receives event-level stage feedback and UCB receives terminal-only outcomes,
so the result is not an information-matched SOTA comparison. The held-out
compositions and feedback protocol must be preserved in a larger confirmatory
benchmark.


## ExAbs-JEPA: execution-aware abstraction and censored survival model (2026-12-04)

*ExAbs-JEPA: Learning Execution-Aware Abstractions for Hierarchical World Models*
(arXiv:2612.07358, submitted 2026-12-04) is now the closest direct comparator
to the execution-aware component of the RTL proposal.

Its Achievability Model (AM) estimates

  q(B | z,w) = Pr(T <= B | z,w),

where T is the first time the deployed local controller satisfies a fixed
waypoint's completion predicate. T=∞ represents noncompletion, and attempts
still incomplete at the observation limit are right-censored. AM is trained
as a discrete-time survival model using first-hit and censored records.
Budget-specific calibration and ensemble disagreement are used in its
segmentation and planning scores. AM selects offline trajectory segment
boundaries and scores online candidate waypoints. PETAL separately distills
planner decisions into source-relative transition-effect representations.

This directly overlaps with claims that RTL might otherwise make for
controller-conditioned achievability, survival/time-to-waypoint estimation,
censored attempts, calibration, or executor-aware temporal abstraction.
Those are not novel RTL contributions. ExAbs reports gains over hierarchical
baselines across seven primary simulated tasks, four world-model backbones,
and three physical-robot tasks; e.g. hard Maze success is reported as
77.5% -> 90.0%, and sequential Button-Window as 0% -> 21.7%.

The narrower potential distinction is a **joint, mass-conserving,
multi-destination handoff law** for finite Markov models:
- competing destination states are represented in one normalized law;
- elapsed raw time is retained jointly with destination identity;
- entry into a set of states that cannot reach the next frame is explicit
  non-arrival mass;
- a compact phase-type representation (A,Q,B,C) supports repeated evaluation;
- state/clock/controller semantics and error certificates are attached to
  the frame operator and composed only under compatible mappings.

Even this distinction is not automatically novel: competing-risks survival,
phase-type distributions, absorbing Markov chains, and Markov-kernel
perturbation bounds are established mathematical tools. RTL's claim must be
that this combination solves a concrete multi-frame planning problem more
reliably or efficiently than ExAbs's learned AM/PETAL system—not that it
invented survival analysis or phase-type models.

**Mandatory fair comparison:** reproduce ExAbs's AM with the same controller,
waypoint predicate, first-hit/censoring protocol, practice budget, and
inference budget. Add a cause-specific competing-risks survival baseline,
then compare:
1. independent per-waypoint AMs;
2. normalized competing-risk PMFs/CDFs;
3. RTL phase-type multi-destination kernels;
4. a full learned world-model baseline.

Primary metrics: destination-time negative log-likelihood, integrated Brier
score, calibration by budget, cumulative incidence by destination,
never-arrival detection, deadline success, compositional route success, and
latency/compute. Use identical practice/query support and split by source
state, waypoint, controller version, and layout. Report both one-waypoint
and multi-frame held-out composition.

Sources: [ExAbs-JEPA arXiv:2612.07358](https://arxiv.org/abs/2612.07358).

## Te-LAWM: temporally-extended latent action world models (2026-12-12)

*Hierarchical Reinforcement Learning with Temporally-extended Latent Action
World Models* (arXiv:2612.20272, submitted 2026-12-12) learns multi-step
latent actions, a multi-step transition model conditioned on those actions,
and a state-conditioned prior that can generate subgoals. Its framework is
offline goal-conditioned RL evaluated on OGBench; the paper emphasizes
stitching experience across trajectories and reducing the number of
autoregressive predictions at long horizons.

This is a strong comparator for the claim that preserving temporal
abstractions and composing subgoals improves long-horizon planning. It is
different from a finite-state first-hit phase-type kernel: Te-LAWM learns
continuous latent macro-actions and high-level state predictions, while RTL
currently provides an interpretable Markov-renewal reference representation.
Neither should be presumed better. The right experiment is to compare
goal-reaching success, stitching generalization, deadline calibration,
non-arrival detection, planner calls/FLOPs, and runtime under matched OGBench
tasks and the same low-level executor.

Source: [Te-LAWM arXiv:2612.20272](https://arxiv.org/abs/2612.20272).

## Updated differentiation boundary

After ExAbs-JEPA and Te-LAWM, do not claim novelty for:
- closed-loop controller-specific waypoint achievability;
- discrete-time survival models, first-hit labels, right-censoring, or
  budget-dependent completion probabilities;
- generic temporal abstraction, multi-step macro-actions, or subgoal stitching;
- phase-type distributions or absorbing Markov chains in isolation;
- adding per-stage TV errors under standard Markov-kernel composition.

A defensible research contribution must be established by a controlled result
showing that a typed, destination-and-duration-preserving handoff algebra
supports multi-frame composition, auditability, or risk calibration that
cannot be matched by a fair ExAbs-AM/competing-risks or Te-LAWM baseline at
the same controller, data, interaction and compute budgets.


## Competing-risks survival benchmarking (2026-07-31)

Sierra et al., *A reproducible and extensible framework for benchmarking
competing risks survival models* (arXiv:2608.00271, 2026-07-31), provides an
important evaluation reference. It compares competing-risk methods using
calibration, discrimination, overall prediction error, and clinical utility,
and emphasizes that treating competing events as censoring can bias risk
estimates. It discusses Aalen-Johansen and cause-specific methods among the
standard approaches.

Implication for RTL:
- a multi-destination frame handoff is mathematically a competing-event
  process when the first reached target excludes later targets;
- independent one-vs-rest survival curves are not a joint probability law;
- a valid benchmark must include Aalen-Johansen / cumulative-incidence
  baselines and discrete cause-specific hazards;
- no algorithmic novelty claim can be based on right-censoring or competing
  risk estimation alone.

Source: https://arxiv.org/abs/2608.00271.

## Multi-destination pilot results and updated novelty boundary (2026-12-18)

The new finite two-stage pilot demonstrates the practical cost of a bad
probability contract: independently fit destination-specific one-vs-rest
hazards produced aggregate raw event mass around 2.45 at stage one and 2.32
at stage two. Projecting onto a simplex restored normalization but not
calibration. A discrete competing-risks estimator and a phase-type transition
model were much better.

The phase-type learner had lower mean KL and NLL than the stagewise
competing-risks estimator in this pilot, but the expected multiclass Brier
difference was not distinguishable from zero. More importantly, it was given
full state paths and the known successor-support graph, while event-only
survival methods received only destination/time/censor records. It is a
structure-informed screening result, not a fair information-matched
superiority claim. A direct flat route-level model also had more observed
primitive transitions than the stagewise training set.

The required follow-up is not to claim that phase-type models beat survival
models. It is to equalize telemetry, remove privileged graph support, add
controller/context drift and non-Markov behavior, and compare against
ExAbs-AM/PETAL, cause-specific neural survival, Aalen-Johansen, and
Te-LAWM on compatible held-out OGBench tasks.

The credible novelty boundary remains:
- ExAbs already handles deployed-controller achievability and right-censored
  waypoint attempts;
- competing-risk statistics already provide cumulative incidence and
  calibration methodology;
- phase-type distributions and Markov-chain composition are established;
- Te-LAWM already addresses temporal action abstractions and subgoal stitching.

The candidate research contribution is the typed integration of
destination/time/non-arrival handoff laws across distinct observer-frame
operators, with state/clock/controller provenance and compatible error
contracts. It must demonstrate a decision or safety advantage under a
matched benchmark before being described as a new method.


## Risk-budgeted planning: additional late-2026 comparators (2026-12-18)

### ERQDP: exact risk-sensitive PMF planning with anytime certificates

*Long term sequential decision making under risk* (UAI 2026, PMLR 337,
4543–4560) proposes ERQDP for finite-horizon MDPs with root-based rank-
dependent risk functionals. It uses an enumeration-free, sampling-free
rank-quantile surrogate, exact dynamic programming over discretized return
PMFs with explicit rounding bounds, and an anytime loop reporting an
upper–lower gap for the target risk objective.

This is a mandatory baseline for risk-budgeted frame selection. RTL must not
claim novelty for risk-aware finite-horizon PMF planning, exact DP over
distributions, or an anytime certificate by themselves. The possible
distinction is that RTL spends compatible per-operator TV certificates across
typed representation changes, while preserving destination, raw duration,
non-arrival, controller and clock semantics. Compare both systems on the
same deadline-risk objectives and compute budget, and measure whether the
operator-level certificate ledger improves safe frame selection.

Source: https://proceedings.mlr.press/v337/mirzanejad26a.html.

### Decision-aware robust MDPs with distance-based ambiguity sets

A November 2026 *Computers & Operations Research* paper, *Decision-aware
robust Markov decision processes with distance-based uncertainty sets*
(DOI 10.1016/j.cor.2026.107633), constructs a second ambiguity set around an
alternative reference distribution derived from nominal-policy information,
then intersects it with a conventional empirical ambiguity set. The stated
goal is to reduce the excessive conservatism that can arise from a single
distance-based ambiguity set while retaining robust out-of-sample performance.

This is relevant because a simple TV-radius budget can be conservative.
RTL should compare a uniform sum-of-epsilon budget against decision-aware
ambiguity sets and evaluate whether task/deadline-aware error allocation
gives tighter guarantees without losing coverage. Do not claim novelty for
decision-aware robustness or ambiguity-set intersection.

Source: https://doi.org/10.1016/j.cor.2026.107633.

### Finite-sample robust RL and ambiguity-set geometry

Other current direct references include:
- *Distributionally Robust Average-Reward Reinforcement Learning: Finite-
  Sample Guarantees under Weak Communication* (arXiv:2609.32727), which
  studies TV/Wasserstein and divergence uncertainty sets with finite-sample
  guarantees, including weakly communicating MDPs:
  https://arxiv.org/abs/2609.32727.
- *Distributionally robust optimization with generalized total variation
  ambiguity sets* (European Journal of Operational Research, 1 February
  2026, DOI 10.1016/j.ejor.2025.09.024), which adapts ambiguity-set geometry
  to sample size, support, confidence, empirical distribution, and cost:
  https://doi.org/10.1016/j.ejor.2025.09.024.
- *The Curious Price of Distributional Robustness in Reinforcement Learning
  with a Generative Model* (Operations Research, published online
  12 June 2026), which analyzes sample-complexity effects of TV and chi-square
  ambiguity sets:
  https://doi.org/10.1287/opre.2025.2240.

### Updated novelty boundary

Risk-aware planning, PMF dynamic programming, robust MDPs, TV ambiguity sets,
confidence-calibrated uncertainty radii, and budget allocation are all
established or active research directions. RTL's proposal must not claim
novelty for these generic ideas. Its narrow hypothesis is a typed observer-
operator controller whose optimization ledger simultaneously tracks:
- transformation approximation error;
- statistical estimation uncertainty;
- distribution/controller shift;
- numerical forward-error bounds;
- raw-time deadline outcome laws and absorbing non-arrival;
- compute/latency cost.

The ledger's terms can only be combined when they are valid bounds on the
same typed output-law metric and the same selected state/controller domain.
The contribution must be tested against ERQDP, decision-aware robust MDPs,
distributionally robust RL and the existing ExAbs/Te-LAWM baselines.

## Compositional contracts and multiscale SMDP abstractions (2026-12-18)

### AGC-MAS: assume/guarantee contracts for heterogeneous MARL

Klukas and Neary's *Assume/Guarantee Contracts for the Compositional Multi-Agent Reinforcement Learning of Heterogeneous Teams* (submitted 14 November 2026) models task contracts with a subtask, automaton, timeout and success-probability requirements, and dispatch behavior. It supports agent substitution and reuse of satisfied contracts. The reported pilot covers three benchmarks with five seeds and reports 100% final evaluation success, with CPU timing pilots showing comparable baselines took approximately 7–11x more training-loop time.

This is direct prior art for compositional subtask contracts, synchronization, timeouts, probability requirements and heterogeneous executor substitution. RTL must not claim those ideas generically. A possible distinction is an operator-level typed stochastic law contract that binds schema/clock/controller/version and a chain of TV proof receipts over full destination-duration-NEVER outcomes. AGC-MAS itself should be compared where the task abstraction fits; do not overgeneralize the small reported seed count or CPU pilot.

Source: https://arxiv.org/abs/2611.19078 (14 Nov 2026).

### ExAbs-JEPA: controller-conditioned waypoint achievability

ExAbs-JEPA (submitted 4 December 2026) trains its Achievability Model from deployed-controller closed-loop outcomes and uses it to select segment boundaries and score candidate waypoints. PETAL represents source-relative effects for local planning. It reports seven simulated tasks, four world-model backbones, and three physical-robot tasks; hard Maze success increases from 77.5% to 90.0%, with a separate sequential Button-Window improvement from 0% to 21.7%.

It is a direct baseline for controller-conditioned first-hit success-within-budget, not merely a related paper. RTL must match the controller, waypoint set, timeout, observations and training interactions. A TV lower bound is not useful unless it improves calibration, coverage, decision quality or safe compute allocation over AM/PETAL.

Source: https://arxiv.org/abs/2612.07358 (4 Dec 2026).

### Te-LAWM: temporally extended latent actions and stitching

Haramati, Jonnalagadda, Bagaria and Konidaris submitted Te-LAWM on 12 December 2026. It learns multi-step latent action abstractions, an action-conditioned temporal dynamics model and a prior policy, then generates subgoals through latent model rollouts. Its motivation and experiments target long-horizon navigation/manipulation and stitching across trajectories.

This is direct prior art for temporally extended latent action planning and subgoal stitching. It does not remove the need to measure destination/time calibration or verify behavior on held-out contexts; the proposed RTL benchmark should use the same OGBench tasks and matched telemetry/model interaction budget.

Source: https://arxiv.org/abs/2612.20272 (12 Dec 2026).

### Multi-timescale SMDP-aware world models

Wang, Wang and Pajarinen's ICML 2026 paper *Learning Multi-Timescale Abstractions for Hierarchical Combinatorial Planning* combines a latent-space tree-search planner, an SMDP-aware variable-duration world model, a multi-timescale objective and a subgoal-conditioned budget policy for sequential stochastic combinatorial optimization.

This is a direct baseline for adaptive temporal abstraction and budget-aware hierarchical planning. RTL should test whether a typed certificate controller contributes measurable safety/compute improvement beyond learned multi-timescale duration models and subgoal budget policies.

Source: https://proceedings.mlr.press/v306/wang26if.html (ICML 2026).

### New RTL implementation artifact: executable certificate compatibility

The new `TYPED_CERTIFICATE_COMPOSITION.md` and `scripts/verify_typed_certificate_composition.py` make a narrower research hypothesis executable: each edge's TV terms must form an ordered, receipt-bound law chain; paired models must match state/clock/controller/target/censor semantics; adjacent edges must compose; simultaneous confidence families must cover selection; and the event probability must be tied to the final predicted-law digest and raw-time deadline.

This is not a new theorem, a generic contract framework, or a replacement for learned achievability. It is an assurance/verification layer candidate. The main gate's self-test is 19 negative controls plus a synthetic positive fixture; it does not prove supplied radii. Companion exact finite-kernel and Weissman statistical receipt verifiers now recompute/validate two restricted classes of claims, but do not authenticate roots or establish support completeness. The next contribution requires receipts generated from the real kernel/controller pipeline and matched experiments showing fewer false-safe decisions or better success-per-compute than AM/PETAL, Te-LAWM, AGC-MAS where applicable, ERQDP, and robust-MDP baselines.

### Independent verification of deterministic and statistical TV receipts

The new exact receipt checker recomputes finite-row total variation with rational arithmetic; the Weissman receipt checker verifies a family-wise finite-sample radius under a declared conditionally-i.i.d. sampling design. These close part of the gap between typed receipt linkage and sound evidence, but do not authenticate the digest roots, prove source-manifest completeness, or validate an adaptive rollout sampling assumption. This is assurance infrastructure, not a result that beats contemporary waypoint/world-model baselines. The next decision-grade comparison is whether independently checked receipts reduce false-safe selections or improve success-per-compute versus point prediction, ExAbs-AM/PETAL, Te-LAWM, and robust/risk-sensitive PMF planners.

See `RECEIPT_VERIFICATION.md` for the bound, assumptions and test outcomes. No novelty claim is made for the Weissman inequality, Bonferroni correction or exact TV arithmetic.

### Reachability-derived certificate source scopes

The source manifest is now derived from a finite, content-addressed transition kernel by exact-rational support traversal. This moves source-row coverage beyond a self-consistent state-list hash. It is still conditional on trusted kernel bytes and a complete deployment initial-state set. The verifier is an assurance subcomponent, not a new planning algorithm; its contribution must be evaluated through false-safe reduction or success-per-compute against existing controller-conditioned and robust planning baselines.

### Unified artifact verification path

The new `verify_assurance_bundle.py` wires the finite-kernel reachability checker to both exact and statistical TV receipt verifiers. This is useful assurance plumbing, but should be compared with established provenance/attestation and safety-certificate stacks; it is not a policy-learning or planning improvement by itself. The substantive task-level hypothesis remains fewer false-safe frame choices or better success-per-compute under matched conditions.

### Controller-bound Rust artifact bridge

The Rust crate now exports actual finite-kernel transition rows with controller identity/digest/semantics, state schema, target states and clock metadata. A Python importer verifies the binary64 bit bindings, reconstructs exact binary64 rationals, normalizes them for the rational proof model, and derives kernel/model and target-set digests. The unified assurance bundle checks that provenance. This bridges real Rust kernel bytes into the finite-state verification stack but is not yet a cryptographic attestation that the declared controller generated the matrix; that requires a signed build receipt tying controller bytes, kernel bytes and exporter binary together.

The example and small positive/negative fixtures are scaffolding. A production contribution must consume live Symthaea policy/model serialization, not fixture sentinel controller digests.

### Derived model/operator-pair identity

The integrated assurance bundle derives a domain-separated operator-pair digest from kernel, exact-law endpoints, controller, state schema, target set, source scope, timebase and joint outcome semantics, then requires all receipts to bind to it. This avoids accepting a caller-chosen pair string. It still does not prove the controller digest came from the actual policy or that the claimed kernel was induced by the named controller; signed build provenance is required.

### Decision-value evaluation rather than verifier-only progress

The new decision-value pilot compares post-selection point estimates with
simultaneous Weissman/Bonferroni row coverage and composed deadline-success
lower bounds. It includes a stale-receipt deployment-shift negative control.
This makes the candidate research claim falsifiable: the assurance layer should
reduce false-safe decisions at an explicitly reported compute cost, not merely
accept valid JSON.

The direct task-level comparison remains against ExAbs-JEPA's controller-
conditioned Achievability Model and PETAL effects, Te-LAWM's temporally
extended latent actions, ERQDP's risk-sensitive PMF planning, conventional
robust MDPs, and OGBench's offline goal-conditioned task suite. The synthetic
pilot is not an SOTA result and cannot substitute for matched closed-loop
robot/controller evaluations.

Sources:
- ExAbs-JEPA: https://arxiv.org/abs/2612.07358
- Te-LAWM: https://arxiv.org/abs/2612.20272
- ERQDP: https://proceedings.mlr.press/v337/mirzanejad26a.html
- Decision-aware robust MDPs: https://doi.org/10.1016/j.cor.2026.107633
- OGBench: https://seohong.me/projects/ogbench/

### Context-bound certificate validity and drift

The Rust artifact bridge now binds environment configuration digest, data epoch
and calibration-data digest into the operator-pair identity. This addresses
accidental stale-receipt reuse across declared environment/calibration changes.
It is not a drift detector. Unlike ExAbs-JEPA's empirical controller-achievability
model and robust-MDP uncertainty sets, the current context fields are metadata
until trusted runtime attestation and ongoing shift monitoring are connected.
The shift negative control explicitly demonstrates that stationary iid
confidence bounds do not guarantee safety after unobserved distribution change.

### Sequential statistical validity: confidence-sequence baselines

A further direct comparator is Kueffner, Meggendorfer, Weininger and Wienhöft,
*Confidence Sequences for Online Statistical Model Checking of MDPs*
(arXiv:2606.25797, June 2026). They develop online-MDP confidence sequences
and report around 50x fewer samples on average than prior SOTA methods in
their own evaluation. Ryu and Wornell's ICML 2024 gambling-based confidence
sequences explicitly support bounded probability-vector observations.
Robust Anytime Learning of MDPs (NeurIPS 2022) also combines ongoing
transition learning with robust policy computation and adaptation to changing
dynamics.

Our new \`verify_anytime_epoch_confidence.py\` is only a transparent,
finite-alphabet alpha-spending baseline for repeated calibration epochs. It
does not compete with these methods yet. The next statistical contribution
must use an MDP-appropriate probability-vector CS for adaptive row samples
and compare samples-to-decision and interval width against Kueffner et al.,
Ryu-Wornell and robust anytime MDP learning.

Sources:
- https://arxiv.org/abs/2606.25797
- https://proceedings.mlr.press/v235/ryu24a.html
- https://proceedings.neurips.cc/paper_files/paper/2022/hash/b931c44c35ce09e942edab7003eb3daa-Abstract-Conference.html

### Categorical transition-row confidence sequence baseline

The new Dirichlet-mixture row CS provides optional-stopping validity for a
fixed stationary categorical row and a fixed candidate family, with a
conservative TV ball computed over every outcome subset. This is a transparent
baseline only. Kueffner et al. 2026's MDP-specific confidence sequences and
direct reachability-value CS/ValueTest remain the stronger mandatory
comparison; their paper reports major sample reductions against
union-bound-style online statistical model checking. Ryu-Wornell betting CS
for bounded random vectors and robust anytime MDP learning are also required
baselines.

The useful possible hybrid is: direct MDP-value CS for sample-efficient
deadline decisions, with RTL's typed full destination/time/NEVER law retained
for compositional handoff, diagnosis and audit. Test whether the combined
system has lower samples-to-decision than value CS alone without losing the
joint-law guarantees.

### Decision-level comparison of row confidence sequences

A paired synthetic benchmark now runs point prediction, fixed-time Weissman
and a Dirichlet-mixture row CS on exactly the same candidate transition rows.
The local 300-seed pilot suggests both certificates reduce false-safe choices
relative to point estimates, but the mixture CS did not beat Weissman on
lower-bound width or compute in this setup. This is useful negative/neutral
evidence, not SOTA progress. The stronger next comparator is Kueffner et al.'s
MDP-specific direct reachability-value CS. The hybrid hypothesis is to use
those direct value CS for efficient decisions while retaining RTL's joint
destination/time/NEVER law for compositional audit.

### Statistical runtime drift monitoring

The confidence-ball overlap monitor adds a statistical guard for the case
where the physical transition law changes while the declared environment
digest remains unchanged. It uses a fixed baseline row confidence set and a
time-uniform live row CS, and invalidates receipts when the sets become
disjoint. This is a simple categorical monitor, not a robust anytime MDP
controller or a general nonstationary-RL solution. It should be compared
against robust anytime MDP learning and direct online-MDP value CS, with
detection latency and false alarm included in task-level metrics.

### Non-stationary RL and change-point detection baselines

The overlap monitor is not the strongest non-stationary RL method. Required
comparators now include:

- **DARLING** (Gerogiannis, Huang & Veeravalli, arXiv:2604.16684; NeurIPS
  2026): detection-augmented RL for piecewise-stationary finite-horizon MDPs,
  designed for unknown change times and with dynamic-regret guarantees under
  change-point separation/reachability assumptions. It is a direct baseline
  for adaptation after detection, whereas the RTL monitor currently only
  invalidates and requests revalidation.
- **R-BOCPD-UCRL2** (Alami, Mahfoud & Moulines, COLT 2023): Bayesian online
  change-point detection for multinomial streams integrated with optimistic
  MDP learning; direct baseline for abrupt transition-row changes.
- **N-SCORE** (2026): nonparametric sequential policy comparison that controls
  Type-I error while comparing general performance/robustness measures with
  sample-efficiency targets. Direct baseline for deciding whether a new model
  or policy is actually better after a regime change.
- **Context-aware sim-to-real transfer** (Robotics and Autonomous Systems,
  Nov 2026): conditions policies on estimates of dynamics parameters and
  compares supervision strategies in simulation and a real pushing task.
  This is relevant to the question of whether environment identity should be
  replaced or supplemented by a learned/observed context state.

The right comparison is not only time to alarm. Measure false alarms, missed
change rate, detection delay, dynamic regret, recovery time, adaptation cost,
task success during and after change, and correctness of receipt invalidation.
Do not claim the RTL monitor adapts optimally; current behavior is fail-closed
invalidation and revalidation.

Sources:
- DARLING: https://arxiv.org/abs/2604.16684
- R-BOCPD-UCRL2: https://proceedings.mlr.press/v232/alami23a.html
- N-SCORE: https://openreview.net/pdf/5dcd23ed17473073bf386b93e717ee410a306c09.pdf
- Context-aware sim-to-real: https://doi.org/10.1016/j.robot.2026.105594

### Occupancy-weighted joint-law error bounds

The research branch now verifies the exact staged-path bound
\`TV(P_path,Q_path) <= sum_i reach_i * epsilon_i\`, where reach_i is the
reference probability that handoff i is entered and epsilon_i is its local
joint destination/time/NEVER TV error. It strictly improves on the uniform
sum when some high-error handoffs are rarely reached or unreachable.

This sits within established occupancy-weighted model-error and simulation-
lemma research (e.g. Predictable MDP Abstraction, ICML 2023). The candidate RTL
work is the typed joint-law certificate and confidence-bound reach weights,
not the generic occupancy inequality. Compare against conventional state/action
occupancy uncertainty and robust MDP bounds.

### Rare-branch occupancy decision-value evidence

A new paired 300-seed synthetic benchmark selects the minimum-compute plan
meeting the same certified deadline-success and risk limits under either
uniform or occupancy-weighted TV composition. The occupancy-aware rule uses
conservative upper bounds on reference branch-entry probabilities derived
from simultaneous row confidence radii.

Local results: uniform selector chose balanced/verified at mean compute 6,
95.33% true deadline success and 91.19% mean LCB; occupancy-weighted selector
chose coarse/coarse at mean compute 2, 95.07% true success and 92.67% mean
LCB. Both had zero false-safe decisions in 300 screening seeds. Point
prediction averaged compute 7.98 and 95.41% success. This is promising but
synthetic, specific to a rare branch, and does not establish superiority over
existing occupancy-weighted model-based RL.

### State-conditioned occupancy-weighted path-law certificates

The staged rare-branch result is now extended to general finite-state Markov
graphs. The proposed path-law bound weights each source state's local row TV
error by its reference occupancy at every step. For estimated reference rows,
a conservative componentwise occupancy envelope can be propagated using
\`P_hat(s,y)+rho_s\`. The exact-rational verifier covers cycles, branch merges,
absorbing states and differing P/Q path supports. This remains an established
occupancy-weighted simulation-lemma idea; the RTL work is the typed full
path/destination/time/NEVER law and certificate plumbing, not the inequality
itself. Robust occupancy-measure LPs and direct MDP-value CS are mandatory
comparators for tightness and compute.

### Confidence-bounded occupancy envelopes for branching state graphs

The branching verifier additionally tests the uncertain-occupancy case: an
empirical transition kernel plus simultaneous row-TV radii yields a
componentwise upper envelope for reference occupancy. The local operator
error is then weighted by that upper envelope, preserving a conservative
path-law bound. This is potentially more applicable to real model-based
controllers than an exact reference occupancy, but can be very loose near
recurrent/near-absorbing structures. Compare against robust occupancy-measure
LPs and direct value confidence sequences; report envelope width and compute,
not only correctness.

### Occupancy-aware calibration acquisition

The new calibration allocator distributes a fixed sample budget by the
marginal reduction in occupancy-weighted row-TV radius. It is an integer
separable-convex resource allocation procedure, not a new theorem. The
synthetic four-row graph produced a 30.69% narrower weighted TV certificate
at a fixed 10k-sample budget than equal allocation, with observed 300/300
family coverage for both schemes. This uses oracle occupancy weights; the
real integration needs conservative weights from the state-occupancy
confidence envelope, and comparisons against active system identification,
value-of-information sampling, robust occupancy measures and MDP-value CS.
