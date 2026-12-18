# Occupancy-weighted composition of joint handoff-law error

**Status:** exact-rational research verifier, 2026-12-18.
Script: \`scripts/verify_occupancy_weighted_tv_composition.py\`.

## Motivation

The standard compositional TV bound charges every handoff its full local
uniform error:
\[
D_{\mathrm{TV}}(P_{\mathrm{path}},Q_{\mathrm{path}})
\leq \min\left(1,\sum_i\epsilon_i\right).
\]
This is safe but can be wasteful when a stage is reached only with small
probability. An unreachable high-error row should not consume the same risk
budget as the first handoff.

## Occupancy-weighted bound

For a sequence of reference kernels \(P_i\) and approximating kernels \(Q_i\),
define the intermediate hybrid path laws
\[
\nu_i=\mu P_1\cdots P_iQ_{i+1}\cdots Q_T.
\]
They telescope from the fully approximate path law \(\nu_0\) to the reference
path law \(\nu_T\). Each adjacent pair differs only at handoff \(i\), so
contractivity of TV under the common suffix gives
\[
D_{\mathrm{TV}}(\nu_i,\nu_{i-1})
\leq
\mathbb E_{X_{i-1}\sim\mu P_1\cdots P_{i-1}}
\left[
D_{\mathrm{TV}}(P_i(\cdot|X_{i-1}),Q_i(\cdot|X_{i-1}))
\right].
\]
Therefore
\[
D_{\mathrm{TV}}(P_{\mathrm{path}},Q_{\mathrm{path}})
\leq
\min\left(1,\sum_i
\mathbb E_{\mu_i^P}[\epsilon_i(X_{i-1})]\right).
\]

For a staged controller with one active macro-state per handoff and an
absorbing \`NEVER\` outcome, this reduces to
\[
D_{\mathrm{TV}}(P_{\mathrm{path}},Q_{\mathrm{path}})
\leq
\min\left(1,\sum_i r_i\epsilon_i\right),
\qquad
r_i=\Pr_P(\text{stage }i\text{ is reached}).
\]
The uniform sum is recovered when every \(r_i\) is replaced by 1.

For a one-active-state staged chain, the reach probability is the product of
the preceding conditional completion probabilities. If the reference row
completion probability has an upper confidence bound
\(u_i=\min(1,\hat p_i+\rho_i)\), then a conservative reach upper bound is
\(r_i^U=\prod_{j<i}u_j\). A composed certificate can use
\(\sum_i r_i^U\epsilon_i^U\), keeping local model error and occupancy
uncertainty in separate ledgers.

The path law preserves all successful elapsed-duration outcomes and explicit
\`NEVER\`; any event probability, including deadline success, inherits the
same error bound. This is not a reward-only approximation.

## Exact rational validation

The script compares the exact composed path laws against both bounds using
\`Fraction\` arithmetic. It checks:
- exact output-law normalization over total duration plus NEVER;
- exact local row TV and reference reach probabilities;
- actual composed path TV <= occupancy-weighted bound <= uniform sum bound;
- an unreachable, maximally different downstream row contributes zero to
  actual TV and to the weighted bound; and
- empirical completion probability plus a row-TV confidence radius gives a
  conservative upper bound on reach probability.

A hand-built rare-reach fixture gives:
- exact full path-law TV: \(93/2000=0.0465\);
- occupancy-weighted bound: \(53/500=0.106\);
- unweighted sum bound: \(13/20=0.65\).

An unreachable-row fixture gives actual TV 0, weighted bound 0, and uniform
sum bound 1.

The CI property oracle generates 5,000 random exact-rational chains with one
to eight stages. The same seed is used in local and CI validation.

## Prior-art boundary

Occupancy-weighted model error and simulation-lemma bounds are established
ideas in model-based RL. For example, *Predictable MDP Abstraction for
Unsupervised Model-Based RL* (ICML 2023) bounds expected transition TV under
a data-collection occupancy measure, and derives performance bounds from
that occupancy-weighted discrepancy. Distributionally robust MDP theory also
uses state/action occupancy and transition uncertainty.

The candidate RTL contribution is not the general occupancy-weighted
inequality. It is a typed specialization to compositional first-hit
destination / exact-duration / NEVER handoff laws, with independently
derived source scopes and confidence-bound reach weights, so downstream event
queries and risk budgets can use the same joint-law certificate.

Sources:
- Park et al., *Predictable MDP Abstraction for Unsupervised Model-Based RL*
  (ICML 2023): https://proceedings.mlr.press/v202/park23i/park23i.pdf
- Jiao & Li, *Provably Efficient Q-learning for Robust Reinforcement Learning*
  (2026): https://arxiv.org/abs/2610.35656
- Ramesh et al., *Distributionally Robust Model-based RL with Large State
  Spaces* (2023): https://arxiv.org/abs/2309.02236

## Limits and next experiment

The current prototype is a single active macro-state per stage. For branching
hierarchies, compute state-conditioned reference occupancy upper bounds over
the full reachable kernel, not a single scalar product. When the reference
occupancy is unknown, use conservative upper bounds from simultaneous
confidence sets; setting every occupancy upper bound to 1 recovers the old
uniform certificate.

Next compare:
1. uniform row-TV sum;
2. occupancy-weighted joint-law TV;
3. policy occupancy weighted model-error bounds used by model-based RL;
4. robust MDP / occupancy-measure uncertainty sets.

Report certificate width, false-safe decisions, samples needed for the reach
weights, compute, and the gain over the uniform bound on rare-branch tasks.
