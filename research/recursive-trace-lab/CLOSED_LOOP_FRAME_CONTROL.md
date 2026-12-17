# Closed-loop recursive frame control: landing models and backward reachability

**Status: research design proposal, informed by late-2026 hierarchical world-model work. Not implemented as an adaptive agent yet.**

This document extends RTL beyond model-only frame switching. A higher-level policy often predicts a target/subgoal that a lower-level controller cannot actually reach. The observer-frame controller must model the composition of world dynamics **and the actual controller that will execute the handoff**.

## 1. The competence gap is also a frame-handoff gap

Let a high-level policy in frame (f) select a target (g) for a lower-level controller (pi_ell).

A model-only transition predicts:

\[
\hat P_{f\rightarrow g}^{\text{world}}(s'\mid s,a).
\]

But the actual closed-loop transition is:

\[
P_{f\rightarrow g}^{\text{closed}}(s'\mid s,g,\pi_\ell,\theta),
\]

where (	heta) captures controller version, compute budget, planner parameters, and execution context.

These distributions need not match. A planner can be perfectly calibrated on demonstrator transitions and still be poorly calibrated for the deployed controller. A high-level frame selector that ignores this difference can prefer attractive but unreachable frames.

The handoff object should therefore include:
- predicted target-state distribution;
- actual controller-conditioned landing distribution;
- probability of target-frame arrival;
- raw duration and compute;
- confidence / calibration diagnostics;
- controller and model versions.

## 2. Controller-conditioned handoff kernel

Extend the base first-hit handoff from:

\[
H_{f\rightarrow g}(s,s',T)
\]

to:

\[
H_{f\rightarrow g}^{\pi_\ell,c}(s,s',T),
\]

where (c) is execution context (compute budget, observation quality, safety envelope, actuator mode, etc.).

For a latent-state Markov model and a fixed memoryless controller, the induced closed-loop transition kernel is:

\[
P^{\pi_\ell}(s,s')=
\sum_a \pi_\ell(a\mid s) P(s'\mid s,a).
\]

The Rust reference now exposes `MarkovKernel::under_policy`: it validates each action-conditioned kernel and every state's stochastic policy row, then constructs this mixture. First-return trace, return-time distributions, and first-hit handoffs can be computed on that induced closed-loop chain. If controller state is not Markov with respect to the latent state, augment the state with the controller's sufficient internal state or use a history-dependent/semi-Markov model explicitly.

This is a concrete way to combine first-return trace with a deployed policy without assuming that intended goals are achieved.

## 3. Failure attribution

When actual landing differs from the predicted target, do not label every miss “model error.” Separate at least three residuals:

1. **World-model residual:** the predicted state distribution under the executed primitive actions differs from observed dynamics.
2. **Controller-competence residual:** the lower-level controller's achieved landing differs from its own predicted landing / capability distribution.
3. **Frame/abstraction residual:** the selected observation or state abstraction discarded a variable needed to explain the miss.

A fourth category is **handoff semantics error**: the frame transform itself was undefined, non-returning, or incorrectly coupled.

For each episode record:
- requested subgoal / destination frame;
- predicted landing distribution;
- controller's self-predicted distribution;
- observed landing;
- model digest, controller digest and compute budget;
- raw elapsed steps and switch costs;
- attribution decision made before the next learning/update step.

Attribution should be calibrated and evaluated. It should not be a free-form model explanation.

## 4. Forward and backward frame reachability

Forward prediction asks: “From this frame and state, where might I end up?”

Backward reachability asks: “Which states/frames can plausibly reach this target under this controller and budget?”

For a finite controlled Markov model, define a goal set (G) and a horizon (T). A backward dynamic programme can calculate:

\[
R_0(s)=\mathbf{1}[s\in G]
\]

\[
R_{t+1}(s)=\max_{a\in A(s)}
\sum_{s'}P(s'\mid s,a)R_t(s').
\]

For stochastic policies or risk constraints, replace the max with the chosen policy expectation or a constrained robust operator. An observer frame is admissible only if it supplies enough information to estimate the relevant reachability value to a declared tolerance.

The FoBA line of work suggests bidirectional planning can escape forward-search traps. RTL's version should combine this with frame transformations:
- identify which latent distinctions matter for backward feasibility;
- choose or refine a frame that makes those distinctions observable;
- calculate controller-conditioned handoff probability into that frame;
- reject target frames with insufficient calibrated reachability or unacceptable tail duration.

Do not treat backward reachability as an authority grant. It is a prediction / admissibility signal, not permission to execute.

## 5. Proposed recursive control loop

1. **Predict:** each candidate frame/model predicts task outcomes and first-return/landing distributions.
2. **Backward check:** compute target reachability and identify state distinctions required by the goal.
3. **Select representation:** choose between return-window trace, strong/approximate quotient, observation model, and policy-conditioned abstraction.
4. **Handoff:** transport the current belief/state through a declared controller-conditioned kernel.
5. **Execute under existing authority:** the frame/meta-policy cannot grant itself actuation or governance authority.
6. **Observe actual landing:** record predicted and actual state, duration, and compute.
7. **Attribute residual:** separate model, controller, abstraction and transform errors.
8. **Update the responsible layer:** adapt the world model, lower-level controller, frame mapping, or high-level frame policy as evidence warrants.
9. **Audit:** persist input/output digests, controller/model versions, seeds and diagnostics.

## 6. Benchmarks required

### A. Competence-gap calibration
Train the high-level transition model from expert demonstrations, then evaluate with a deliberately weaker/different low-level controller. Measure:
- predicted-vs-actual landing distance;
- multivariate log score / Brier score;
- calibration error and coverage of prediction sets;
- success vs controller compute budget;
- error-attribution accuracy.

Compare:
- demonstration-only high-level model;
- controller-conditioned landing model fit on deployed-controller practice episodes;
- explicit competence model;
- oracle landing model;
- LAPA-style closed-loop adaptation baseline.

### B. Backward-reachability frame selection
Create maps with direct routes blocked by obstacles, hidden doors, or stochastic passages. Compare forward-only planning, bidirectional planning, and frame-aware bidirectional planning. Measure:
- success;
- unreachable-subgoal rate;
- false reachability rate;
- closed-door / obstacle stall frequency;
- planner FLOPs and wall time;
- calibration of predicted reachability.

Compare with FoBA and the official H-JEPA/HWM planners where the released environment and checkpoints permit.

### C. Joint frame / controller ablation
- fixed frame + fixed controller;
- adaptive frame only;
- adaptive controller only;
- adaptive frame + controller-conditioned handoff;
- adaptive frame + backward reachability;
- full attribution-and-update loop;
- oracle frame/landing/reachability upper bounds.

Use paired task seeds and controller seeds. Hold planner/agent compute budget constant. Record raw time separately from decision/visible steps.

## 7. Revised research claim

A plausible RTL contribution would be a **typed, closed-loop algebra of observer transformations and controller-conditioned handoffs**. It must show measurable value beyond:
- learned hierarchical latent spaces (H-JEPA);
- online free-energy-selected policy abstractions;
- Q-shaped option/state abstractions;
- stable temporal boundaries (STAC);
- controller-aware hierarchical adaptation (LAPA);
- bidirectional hierarchical planning (FoBA).

The finite-state trace/quotient/first-hit engine supplies mathematical primitives. It does not yet supply the learning algorithm or establish an advantage. The latter must be demonstrated on the benchmarks above.
