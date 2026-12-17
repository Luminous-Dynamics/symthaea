# Switching-frame synthetic experiment v0.1

**Status: exploratory, synthetic, reproducible. Not an SOTA benchmark.**

This experiment tests a narrow proposition: when the base finite Markov dynamics switch between regimes, can a history-dependent controller select the observer window that best satisfies a declared objective?

It also demonstrates why predictive loss per visible return and predictive loss per raw transition are different objectives.

## 1. Environment

There are four base states (S=\{0,1,2,3\}), with two disjoint observer windows:

- Frame A: (W_A=\{0,1\})
- Frame B: (W_B=\{2,3\})

Regime 0 uses:

\[
P_0=\begin{bmatrix}
0&0.99&0.01&0\\
0.99&0&0&0.01\\
0.5&0&0&0.5\\
0&0.5&0.5&0
\end{bmatrix}.
\]

Regime 1 swaps the two state pairs (0↔2 and 1↔3). Both kernels are finite, irreducible, and row-stochastic. The environment alternates between regimes every five decision blocks.

The exact first-return trace kernels and expected raw return durations are:

| Regime | Frame | Trace kernel | Expected raw transitions |
|---|---|---|---:|
| 0 | A | `[[1/150,149/150],[149/150,1/150]]` | 1.02 |
| 0 | B | `[[50/199,149/199],[149/199,50/199]]` | 51 |
| 1 | A | `[[50/199,149/199],[149/199,50/199]]` | 51 |
| 1 | B | `[[1/150,149/150],[149/150,1/150]]` | 1.02 |

This creates a deliberate tradeoff. In each regime, one frame is much more predictable per visible return, while the other has a lower entropy rate per raw transition because it waits much longer between observations.

## 2. Policies compared

- Fixed A and fixed B.
- Random frame selection.
- Oracle-visible: selects the frame with lower exact trace entropy per visible return, using regime information.
- Oracle-raw: selects the frame with lower exact entropy per expected raw transition, also using regime information.
- Adaptive-visible: two-frame warm-up, exponentially weighted frame scores, and 25% exploration.
- Adaptive-raw: same controller, with block loss divided by raw duration.
- Adaptive-change-visible / Adaptive-change-raw: same basic controller plus an error-triggered switch when observed block loss exceeds the current frame's recent score by 35% plus a 0.02 threshold.

The predictor is a two-state empirical transition model per frame/source state, initialized uniformly and updated with a fixed 0.2 exponential update. The frame selector has an EWMA score with coefficient 0.35.

These are deliberately simple research heuristics. They are not tuned hierarchical-RL, non-stationary bandit, or active-inference SOTA implementations.

## 3. Evaluation

- 40 deterministic seeds.
- 100 decision blocks per run.
- Five blocks per regime before switching.
- 30 visible returns per block.
- Separate PRNG streams for controller exploration and raw Markov transitions.
- Same environment seed across methods for paired-seed comparisons.
- The raw simulator advances until the next state in the selected observer window; frame switches use a first-hit handoff.

Primary metrics:
- predictive log loss per visible return (bits);
- predictive log loss per raw transition (bits);
- raw transitions per visible return;
- number of frame switches;
- raw handoff steps per switch;
- fraction of blocks selecting the exact objective-specific oracle frame.

## 4. Observed results

| Method | Log loss / visible | Log loss / raw | Raw / visible | Switches | Oracle-frame rate |
|---|---:|---:|---:|---:|---:|
| Fixed A | 0.6423 | 0.0248 | 25.933 | 0.00 | 0.500 |
| Fixed B | 0.6306 | 0.0241 | 26.198 | 1.00 | 0.500 |
| Random | 0.6431 | 0.0238 | 27.084 | 49.75 | 0.502 |
| Oracle-visible | 0.1969 | 0.1907 | 1.032 | 19.00 | 1.000 |
| Oracle-raw | 0.9265 | 0.0180 | 51.484 | 20.00 | 1.000 |
| Adaptive-visible | 0.6117 | 0.0254 | 24.249 | 44.35 | 0.552 |
| Adaptive-raw | 0.6341 | 0.0240 | 26.532 | 42.08 | 0.492 |
| Adaptive-change-visible | **0.5432** | 0.0299 | 18.240 | 55.60 | 0.673 |
| Adaptive-change-raw | 0.6700 | **0.0229** | 29.407 | 53.52 | 0.548 |

Paired-seed bootstrap differences for Adaptive-change-visible in log loss per visible return:

- versus Fixed A: mean difference (-0.0990), 95% bootstrap interval ([-0.1052,-0.0928]);
- versus Fixed B: mean difference (-0.0874), 95% bootstrap interval ([-0.0934,-0.0811]).

The bootstrap intervals describe this specific generated task and implementation; they do not establish generalization to other Markov structures or real applications.

## 5. Interpretation

1. A simple change-triggered frame selector improved predictive log loss per visible event relative to either fixed frame in this deliberately switching environment.
2. The same controller was worse on log loss per raw transition. It optimized the wrong objective for that metric.
3. A raw-time-oriented selector improved log loss per raw transition relative to the fixed baselines, but incurred higher loss per visible return and spent more raw transitions per observation.
4. The oracle policies show the upper-bound gap but rely on privileged knowledge of the current regime.
5. The adaptive controllers switch frequently and still choose the objective-specific oracle frame in only about half to two-thirds of blocks. This is not a solved meta-control problem.

The result supports explicit objective separation and dual-clock accounting. It does **not** establish that RTL outperforms hierarchical RL, Q-Shaped Options, rate-distortion abstraction, STAC, POMDPs, or active inference.

## 6. Next experiments

- Add a formal sliding-window UCB / EXP3.S or change-point detector baseline.
- Sweep regime duration, transition contrast, handoff cost, frame overlap, and number of frames.
- Test whether the selector remains useful when frame-specific trace models must be learned from limited observations.
- Add an oracle with switching/handoff costs, not just an oracle with instantaneous objective ranking.
- Add confidence intervals across multiple independently generated transition topologies.
- Port the simulator and first-hit handoff implementation to Rust after the numerical crate compiles and passes its test suite.
