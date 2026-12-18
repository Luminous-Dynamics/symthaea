# Compositional handoff transfer pilot

**Status: synthetic screening experiment, 2026-12-17. Not a benchmark result or SOTA comparison.**

## Question

Can stage-resolved, controller-conditioned handoff evidence learned on a limited
set of practiced routes be composed to evaluate a new route combination? Does
this improve sample efficiency over a flat route-level learner that explores
the same route family but receives only terminal success/failure?

## Factorized route family

Each route consists of three reusable low-level controller skills:

| Route | Skill 1 | Skill 2 | Skill 3 | Practice support |
|---|---|---|---|---|
| A | approach_north | cross_low | exit_left | Practiced |
| B | approach_north | cross_high | exit_right | Held out |
| C | approach_south | cross_high | exit_right | Practiced |
| D | approach_south | cross_low | exit_left | Held out |

Practice executes only A and C. Together, those two routes expose every
primitive skill at least once, but neither crossed composition B nor D is
practiced. Each skill has a fixed controller-conditioned success probability:

| Primitive skill | Deployment success |
|---|---:|
| approach_north | 0.94 |
| approach_south | 0.82 |
| cross_low | 0.78 |
| cross_high | 0.95 |
| exit_left | 0.50 |
| exit_right | 0.94 |

The route's goal-success probability is the product of its stage probabilities
under this intentionally independent synthetic model.

| Route | Exact deployed goal success |
|---|---:|
| A | 36.66% |
| B | 83.94% |
| C | 73.23% |
| D | 31.98% |

The offline demonstrator's probabilities rank A above B, C, and D, so the
demonstration-only planner selects A. The true deployment-best path is the
unpracticed composition B.

## Methods

- demo_only: use the offline demonstrator model;
- support_limited_flat: estimate complete-route success on practiced routes
  A and C, then choose between those routes;
- compositional: estimate each primitive's conditional landing probability
  from stage-level practice observations using Beta(1,1) smoothing; use
  backward dynamic programming to compose those probabilities and score all
  four routes, including B and D;
- route_ucb: use UCB1 to explore all four routes, observing only terminal
  success/failure.

All methods receive the same maximum number of practice attempts in each
replicate. The compositional method has richer feedback: it sees which
primitive landing succeeded or failed, while route_ucb sees only the terminal
outcome. This is a deliberate comparison of telemetry-rich closed-loop
planning against black-box route reward, not a perfectly information-matched
algorithm comparison. The support-limited model isolates generalization beyond
the practiced route set.

There are 500 independent random seeds and fixed checkpoints. Evaluation uses
exact expected test success under the known synthetic deployment probabilities.

## Results

| Practice attempts | Compositional chooses B | Route UCB chooses B | Compositional expected success | Route UCB expected success |
|---:|---:|---:|---:|---:|
| 8 | 81.4% | 67.8% | 78.13% | 75.36% |
| 16 | 87.8% | 72.4% | 81.83% | 78.69% |
| 32 | 92.6% | 80.0% | 83.08% | 81.34% |
| 64 | 96.2% | 86.6% | 83.53% | 82.51% |
| 128 | 99.0% | 92.2% | 83.83% | 83.11% |
| 256 | 99.8% | 97.6% | 83.92% | 83.68% |
| 512 | 100.0% | 99.6% | 83.94% | 83.90% |

Paired seed-level mean expected-success differences, compositional minus
route-UCB, with normal 95% intervals:

| Practice attempts | Difference |
|---:|---:|
| 8 | +2.77 percentage points [ +0.82, +4.72 ] |
| 16 | +3.14 percentage points [ +1.93, +4.36 ] |
| 32 | +1.74 percentage points [ +1.08, +2.39 ] |
| 64 | +1.03 percentage points [ +0.66, +1.40 ] |
| 128 | +0.73 percentage points [ +0.46, +0.99 ] |
| 256 | +0.24 percentage points [ +0.09, +0.39 ] |
| 512 | +0.04 percentage points [ -0.02, +0.10 ] |

The support-limited route learner cannot select B or D because they are outside
its practice support; it converges to C at 73.23% expected success. The
compositional model can select the unpracticed B combination because it
reuses the observed primitive landing probabilities. The route-level UCB
baseline eventually discovers B through direct exploration and catches up.

## Interpretation

This pilot supports a narrow hypothesis: when actions or skills are reusable,
instrumented landing events can be composed to score unpracticed combinations
more sample-efficiently than a terminal-reward-only route learner. It does
not show that a compositional model dominates a sufficiently explored
route-level learner, and its advantage is expected to vanish as the latter
collects enough direct feedback.

The factorization assumption is strong: primitive skill success probabilities
are stationary and independent of route context. A real environment may have
state-dependent, correlated, history-dependent, or interaction effects.
The next benchmark must deliberately violate independence and test whether
the model detects invalid composition rather than confidently multiplying
incompatible probabilities.

## Confirmatory experiment requirements

1. Equalize practice budgets and publish both event-level and terminal-only
   feedback protocols.
2. Add context-dependent transition kernels and interaction terms; hold out
   combinations and contexts, not just route IDs.
3. Add first-hit non-arrival mass, elapsed-time distributions, and competing
   recurrent traps to every handoff.
4. Compare primitive-factor composition with full route-level UCB/Thompson
   sampling, hierarchical options, Q-Shaped Options, LAPA-style landing
   adaptation, and a full-state model.
5. Report per-seed results, calibration, Brier/log score, expected compute,
   route-selection regret, confidence intervals, and failure attribution.
6. Use the simulator only for screening. Confirm on held-out controlled POMDP
   and OGBench tasks with their official protocols.

The result is a candidate differentiator, not proof of a new general algorithm.
