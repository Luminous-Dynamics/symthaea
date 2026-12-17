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
