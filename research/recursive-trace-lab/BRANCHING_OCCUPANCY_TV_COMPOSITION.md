# Branching-state occupancy-weighted TV composition

**Status:** exact-rational finite-horizon research verifier, 2026-12-18.
Script: \`scripts/verify_branching_occupancy_composition.py\`.

## General finite-state bound

For two Markov kernels P and Q with the same initial distribution and
finite horizon H, let \(d_t^P(s)\) be the reference occupancy at state s
before transition t, and let
\(\epsilon(s)=D_{\mathrm{TV}}(P(s,\cdot),Q(s,\cdot))\).
A hybrid path-law telescoping argument and contraction of TV under a common
suffix yield
\[
D_{\mathrm{TV}}(P_{0:H},Q_{0:H})
\leq
\min\left(1,\sum_{t=0}^{H-1}\sum_s d_t^P(s)\epsilon(s)\right).
\]

This is a state-conditioned version of the staged bound. It handles:
- multiple branches and multiple incoming paths to a state;
- cycles and repeated visits;
- absorbing terminal states such as \`NEVER\`;
- source-state-specific approximation defects; and
- distinct supports in P and Q.

The unweighted reference bound is recovered by replacing every occupancy
\(d_t^P(s)\) by one:
\[
D_{\mathrm{TV}}(P_{0:H},Q_{0:H})
\leq \min(1,H\max_s\epsilon(s)).
\]

The verifier enumerates full state trajectories, so the measured output-law
TV is for a richer object than just the final state. Any downstream
destination/time/NEVER event is a deterministic projection of that path law
and is covered by the same bound through data processing.

## Unknown reference occupancy: conservative envelopes

If the reference kernel is estimated by \(\hat P\), and each state row has a
simultaneous TV confidence radius \(\rho_s\), then for every destination y:
\[
P(s,y)\leq \min(1,\hat P(s,y)+\rho_s).
\]
Starting from the known initial distribution, propagate the componentwise
upper envelope
\[
u_{t+1}(y)=\sum_s u_t(s)\min(1,\hat P(s,y)+\rho_s).
\]
If the row confidence event holds simultaneously, induction gives
\(d_t^P(s)\leq u_t(s)\) for every state and time. Therefore
\[
D_{\mathrm{TV}}(P_{0:H},Q_{0:H})
\leq
\min\left(1,\sum_{t,s}u_t(s)\epsilon_s^U\right),
\]
where \(\epsilon_s^U\) is a valid local operator/model-error upper bound.
The envelope need not sum to one; it is componentwise, and can be
conservative. If a state has no data, set its radius to one (or otherwise
abstain); an unsupported state must not receive a narrow occupancy bound.

This keeps two different uncertainties separate:
1. uncertainty about the reference occupancy law (used to derive \(u_t\));
2. local reference-to-approximate operator error \(\epsilon_s^U\).

They can only be composed when the row support/state schema/controller/clock
and full joint destination/time/NEVER law are compatible.

## Exact fixture

The five-state graph has a high-probability direct goal route and a rare branch
through states B and C. The approximation is maximally wrong on B (row TV 1)
and has row TV 0.3 on C; both are reached only with probability 0.015.

At horizon three:
- exact full path-law TV: \(3/200 = 0.015\);
- occupancy-weighted bound: \(39/2000 = 0.0195\);
- uniform bound: 1 (capped).

The verifier also checks that an occupancy envelope propagated from empirical
rows plus row radii covers exact reference occupancies at every horizon step.

## Generated property validation

The CI oracle generates 2,000 random exact-rational finite Markov kernels
with 2–4 states and horizons 1–4. It explicitly enumerates both full path laws
and verifies:
- actual path-law TV never exceeds the occupancy-weighted bound;
- the occupancy-weighted bound never exceeds the uniform bound; and
- all distributions/path laws remain exactly normalized.

This is finite-graph mathematical property testing, not statistical
validation of a learned/deployed transition model.

## Prior-art boundary

Occupancy-weighted model-error bounds are established in model-based RL.
Predictable MDP Abstraction (ICML 2023), distributionally robust MDP work, and
robust Q-learning derive guarantees using state/action occupancy-weighted
transition uncertainty. The general hybrid/telescoping argument above is not
claimed novel.

The candidate RTL-specific direction is to make the row errors, occupancies
and terminal laws typed together: controller and model identity, state schema,
source manifest, clock, environment/data epoch, target set, and joint
destination/time/NEVER semantics all share one certificate contract. A
production implementation must bind this state-conditioned occupancy to
trusted model/controller provenance.

Sources:
- Park et al., *Predictable MDP Abstraction for Unsupervised Model-Based RL*
  (ICML 2023): https://proceedings.mlr.press/v202/park23i/park23i.pdf
- Ramesh et al., *Distributionally Robust Model-based RL with Large State
  Spaces* (2023): https://arxiv.org/abs/2309.02236
- Jiao & Li, *Provably Efficient Q-learning for Robust Reinforcement Learning*
  (2026): https://arxiv.org/abs/2610.35656

## Limits and next step

- Exact path enumeration is exponential in H; use dynamic programming/flow
  formulations for larger graphs.
- The occupancy envelope can be very conservative because it loses
  correlation between state occupancy and transition-row uncertainty.
- The current method assumes a finite-state Markov reference and bounded
  finite horizon. For continuous/POMDP systems, a conservative abstract
  support and state-schema map must be separately justified.
- The row-TV confidence radii need outward-rounded interval arithmetic before
  formal safety use.
- Next compare occupancy envelopes against a robust occupancy-measure LP or
  a state-wise confidence-sequence MDP value bound. Measure tightness, compute,
  sample requirement and false-safe decision rate on branching navigation
  tasks with multiple route merges and cycles.

## Confidence-bounded occupancy envelope property test

The generated oracle now draws three kernels:
- P, the unknown reference transition law;
- Q, an empirical centre with per-row radii set to the exact \(D_{TV}(P_s,Q_s)\)
  for this deterministic property test; and
- R, the approximate operator whose local errors must be weighted.

It propagates a state-wise occupancy upper envelope from Q and the radii,
then verifies at every state/time that the exact P occupancy is below the
envelope. It separately verifies that the actual full P-versus-R path TV is
below the envelope-weighted local error sum. The CI property run exercises
this at every generated case. In deployment, the radii must instead be valid
simultaneous statistical bounds and the state manifest must be complete.
