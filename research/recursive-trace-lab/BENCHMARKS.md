# Benchmark programme

The objective is not to manufacture an impressive score. It is to find the task classes where explicit trace-based representation changes add value over existing methods, and to identify where they do not.

## A. Mathematical correctness gates

| Test | Method | v0.1 gate |
|---|---|---|
| Published rational fixtures | Exact 3-state, all 2-state windows | All entries match within `1e-12` |
| Stochasticity | Check non-negativity and row sums | 100% valid successful outputs |
| Trace-tower composition | Direct trace vs nested trace | Max absolute difference `≤ 1e-10` on well-conditioned fixtures |
| Identity window | Trace to all states | Identity operation within `1e-12` |
| Non-returning hidden class | Reachable closed hidden communicating class | Explicit error; never silently normalize |
| Unreachable hidden component | Closed class with no positive-probability path from any visible start | Pruned; trace result unchanged |
| Near-singular transient block | Sweep spectral radius toward 1 | Residual/conditioning surfaced; no false certainty |
| Monte Carlo agreement | Sample first returns vs exact trace | Exact estimate inside pre-registered confidence interval |
| Joint first-return kernel | Compare destination-duration PMF with exact rational oracle | Exact agreement on rational fixtures |
| Return-time tail | PMF plus tail mass through finite horizon | Total mass exactly 1; tail never silently renormalized |
| Stationary trace invariant | Restrict/renormalize base stationary law to W | It is stationary under the trace kernel on irreducible fixtures |
| First-hit handoff | Exact target-state hitting probabilities and durations | Fraction oracle agreement |
| Non-arrival handling | Closed non-target recurrent class reachable with positive probability | Missing mass reported, never silently renormalized |
| Belief handoff | Mix first-hit rows using a declared base-state belief | Matches direct mixture within numerical tolerance |
| Stationarity | Compare stationary distribution and trace restriction where theorem assumptions hold | Verify theorem-specific mapping; do not assume for reducible/non-unique cases |
| Strong lumpability | Partition states and compare transition mass into every block | Exact quotient only if every within-block row agrees |
| Non-lumpability negative control | Perturb one state's transition mass to a destination block | Explicit rejection; never pick an arbitrary representative row |

## B. Numerical and systems performance

Sweep:

- state counts: 8, 32, 128, 512, 2,048 (then larger if memory permits);
- densities: 1%, 5%, 10%, 25%, 50%, 100%;
- visible fractions: 10%, 25%, 50%, 75%, 90%;
- hidden-block spectral radii: approximately 0.1, 0.5, 0.9, 0.99, and stress cases nearer 1;
- transition structure: random sparse, block-structured, nearly decomposable, heavy-tailed degree, and adversarial transient chains.

Measure wall-clock time, allocations/peak memory, solver iterations, residual, row-sum error, condition estimate, expected-return steps, and tail behavior. Compare dense partial-pivoting reference with optimized dense (`faer`) and sparse (`sprs` or another verified sparse solver) implementations. Use identical hardware, compiler flags, matrix fixtures, and thread counts. Publish raw benchmark data and scripts.

The first release should prioritize correctness and a transparent reference solver, not premature claims of high performance. Target numerical tolerances are provisional and must be adjusted for conditioning and precision.

## C. Agent and application comparisons

### Baselines

1. Fixed state representation / flat Markov or POMDP baseline.
2. Exact or approximate Markov aggregation and lumpability-based state abstraction.
3. Hierarchical RL Options/SMDP; include a learned option baseline where feasible.
4. MAXQ or another hierarchical value decomposition baseline on suitable task structure.
5. Active inference using the current `pymdp` JAX workflow or a validated equivalent.
6. A learned latent-state/representation baseline.
7. Ablations: no meta-policy; fixed policy catalogue; no raw-cost term; random frame switching; oracle frame selection (upper bound).

### Task suites

- **Switching-frame POMDP:** hidden regime changes; each frame exposes different predictive features; reward for accurate control and cost for switching/compute.
- **Cross-frame handoff:** disjoint and overlapping target frames over a shared base process; compare exact first-hit handoffs, shared-belief projection, and explicit couplings. Score target hit probability, conditional duration, tail risk, and failure mass.
- **Multi-sensor navigation:** agents select local/global spatial and sensor windows as visibility and noise change.
- **Long-horizon sparse reward:** MiniGrid or a controlled custom environment with changing observation scope.
- **Multiscale dynamical systems:** compare low-resolution and high-resolution state descriptions under changing system regimes.
- **Symthaea attention task:** select sensory/cognitive windows under controlled distractor load and distribution shifts; report prediction and task outcomes, not consciousness scores.
- **Cyber telemetry triage:** synthetic event graphs first, then public datasets where licensing and label quality are appropriate; compare analyst triage quality, false positives, latency, and evidence traceability. No autonomous disruptive action in the benchmark.

### Metrics

- episodic return and task success;
- cumulative regret and recovery time after regime changes;
- prediction log loss, Brier score, and calibration error;
- adaptation delay and number/cost of frame switches;
- raw compute, visible transition count, wall time, and peak memory;
- robustness under held-out dynamics and observation corruption;
- reproducibility and uncertainty intervals.

### Evaluation protocol

- Minimum 20 seeds for early screening; target 30 or more for confirmatory results.
- Same environments, observations, information budget, and compute budget across methods.
- Pre-register train/validation/test splits and primary metrics.
- Tune each baseline fairly; report parameter and wall-clock budgets.
- Paired seed/task comparisons, effect sizes, bootstrap 95% confidence intervals, and multiplicity correction where testing many variants.
- Report failures and negative controls, not only successful demonstrations.

## D. What would count as beating a baseline?

For an application, require a pre-registered, practically meaningful improvement in at least one primary measure (for example, higher task success, lower regret, or materially faster recovery after a regime shift), confidence intervals excluding no effect, and no unacceptable degradation in compute, safety, or calibration. Set a numerical minimum improvement only after baseline variance and task difficulty are measured.

For the numerical engine, compare speed and memory only after exact agreement and residual gates pass. A fast but biased trace is a failed implementation.

No claim of beating the state of the art is justified until the full paired benchmark has been run and independently reproducible.


## G. Markov-renewal temporal correctness

The engine now exposes a finite-horizon joint first-return kernel K(i,j,t), not only an expected return duration. Validate:

- marginalizing K over destinations reproduces the return-time PMF;
- summing the finite-horizon PMF plus tail probability gives one;
- summing K over time converges to the trace kernel as the horizon increases;
- destination-conditioned duration distributions are preserved;
- for irreducible finite fixtures, the trace stationary distribution equals the base stationary distribution restricted to the observer window and renormalized.

The independent exact-rational property oracle now checks stationary restriction and joint destination-duration mass across the 250 seeded random kernels, plus exact color-chain and geometric-tail fixtures.


## H. Exact state-aggregation baseline

The Rust `quotient` operator is an exact strong-lumpability baseline. Compare observer-frame selection based on first-return trace against this quotient operation and against approximate partitions with formal error bounds. A return window changes the time index; a quotient changes state identity at each original time step. These are distinct tasks and their costs must not be conflated.


## I. Closed-loop handoff and backward-reachability suite

New direct competitors require testing where a high-level frame/controller predicts an intended target but the deployed low-level controller lands elsewhere.

Use the specifications in [`CLOSED_LOOP_FRAME_CONTROL.md`](CLOSED_LOOP_FRAME_CONTROL.md) to add:

1. **Competence-gap calibration:** compare demonstration-trained transition models with landing distributions learned from the deployed controller's own practice. Score predictive log loss/Brier, calibration, target-miss distance, success per unit compute, and attribution accuracy.
2. **Backward reachability:** create obstacles, closed doors, stochastic passages, and hard frame targets. Compare forward-only planning, FoBA-style bidirectional planning, and frame-aware bidirectional selection. Score false reachability, stalls, success, FLOPs and calibration.
3. **Controller-conditioned frame ablation:** fixed frame/fixed controller; adaptive frame; adaptive controller; adaptive frame plus controller-conditioned handoff; backward reachability; full attribution/update loop; oracle upper bounds.

Required baselines now include H-JEPA's learned multiscale latent hierarchy, LAPA's closed-loop landing adaptation, FoBA's backward anchors, STAC, QSO, and online policy-wise free-energy abstraction.


## J. Systems complexity and reachability

Reachability preprocessing must not become the bottleneck before the trace solve. The Rust reference now uses queue-based forward traversal to find hidden states reachable from the selected window, and reverse traversal to find states that can reach a handoff target. On an adjacency-list implementation this is (O(|S|+|E|)); the current dense transition matrix still requires scanning each row, so its traversal is (O(|S|^2)) in the dense representation. The earlier repeated-convergence full-matrix scan could degrade to (O(|S|^3)) on long directed chains and has been removed.

Benchmark both dense and sparse representations separately. Report preprocessing time as its own metric.


## K. Policy-conditioned trace benchmark

Build action-conditioned transition kernels (P_a) and policy tables (pi(a\mid s)). Compare:
- the trace of each fixed action kernel;
- the trace of the induced closed-loop kernel (P^\pi);
- a controller-conditioned first-hit handoff;
- an incorrect action-averaged or controller-agnostic frame model as a negative control.

Validate action-policy row normalization, induced-kernel stochasticity, action-dependent return-time distributions, and calibration against rollouts from the actual controller. For history-dependent policies, augment the state or reject the Markov assumption.
