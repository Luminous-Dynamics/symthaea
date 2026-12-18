# Decision value of occupancy-weighted joint-law certificates

**Status:** synthetic paired-seed pilot, 2026-12-18.
Script: \`scripts/rare_branch_occupancy_decision_benchmark.py\`.

## Question

Does weighting a local transition-law error by the probability of reaching
that handoff allow cheaper operators on rare branches without weakening the
deadline-success lower bound?

The uniform comparator uses:
\[
\epsilon_{\mathrm{uniform}}
=\rho_0+\rho_1+\rho_2.
\]
The occupancy-aware certificate uses simultaneous upper reach probabilities:
\[
\epsilon_{\mathrm{occ}}
=\rho_0+r_1^U\rho_1+r_2^U\rho_2,
\]
where:
\[
r_1^U=\min(1,\hat p_{\mathrm{branch}}+\rho_0),
\quad
r_2^U=r_1^U\min(1,\hat p_{\mathrm{continue}}+\rho_1).
\]
The empirical completion event is bounded by each row's TV radius, so these
are conservative reference-reach upper bounds under the same simultaneous
family confidence event.

## Setup

The controller first chooses:
- \`GOAL@1\` with probability 0.94;
- a rare \`BRANCH@1\` with probability 0.015; or
- \`NEVER\` with probability 0.045.

Only the branch requires two further handoffs. Child-stage-1 offers coarse,
balanced and verified options over \`GOAL@1 / CONTINUE@1 / NEVER\`; child-stage-2
offers the same options over \`GOAL@1 / GOAL@2 / NEVER\`. All laws are
conditional on reaching that stage.

Sample counts are deliberately heterogeneous:
- root: 20,000 observations;
- coarse: 30;
- balanced: 10,000;
- verified: 40,000.

The confidence family has seven rows: root plus three options at each of the
two child stages. A Dirichlet-mixture categorical confidence sequence with
Bonferroni alpha 0.05 is used for the row-TV radii. Compute costs are 1/2/4
for coarse/balanced/verified, and route compute is capped at 8. Deadline is
three raw transitions. The planner must certify a deadline-success lower
bound of at least 0.90 and a route TV budget no greater than 0.05.

All methods use the same selection objective: choose the least-compute
feasible candidate, tie-breaking by the higher certified lower bound.
The point-estimate negative control instead chooses maximum predicted
deadline success without a certificate.

## Local 300-seed paired result

| Method | Selected sequence | Mean compute | True deadline success | Mean LCB | False-safe |
|---|---|---:|---:|---:|---:|
| Point prediction | Mostly verified/verified | 7.98 | 95.41% | — | 0/300 |
| Uniform TV sum | Balanced/verified | 6.00 | 95.33% | 91.19% | 0/300 |
| Occupancy weighted | Coarse/coarse | 2.00 | 95.07% | 92.67% | 0/300 |

Observed simultaneous family coverage was 300/300 for the seven predeclared
rows in this pilot. This is not a population coverage proof. With zero
false-safe events in 300 trials, confidence intervals remain material.

Additional diagnostics:
- mean uniform route TV bound: 0.04154;
- mean occupancy-weighted route TV bound: 0.02409;
- mean upper probability of reaching stage 1: 0.02458;
- mean upper probability of reaching stage 2: 0.01522;
- success per compute: 0.1197 (point), 0.1589 (uniform), 0.4753
  (occupancy weighted).

The weighted selector pays for the root every time but only charges later
operators according to conservative branch-entry probabilities. It selects
coarse child operators because the expensive branch is unlikely to be entered.
The unweighted certificate pays the full local row error even for the rare
branch and therefore selects more expensive child models.

## What this demonstrates

This supports a decision-level benefit in the constructed rare-branch regime:
a tighter conservative error budget can reduce model/compute fidelity on
rarely reached branches while preserving the specified lower bound.

It does not establish superiority over occupancy-weighted model-based RL,
robust MDPs or a learned hierarchical controller. Occupancy-weighted error
bounds are established prior art. The next comparison must include policy
occupancy-weighted model error, robust occupancy-measure planning and a
state-conditioned reach certificate on an OGBench/robot task.

## Limitations

- The example is a single active branch; a general MDP requires state-
  conditioned reference occupancy upper bounds over the entire reachable
  kernel, not scalar stage products.
- Each row's data is treated as conditional-iid from a stationary categorical
  law. Hidden history dependence and within-epoch drift violate this model.
- The confidence radii currently use floating-point bisection; outward-
  rounded interval arithmetic is required for formal deployment.
- The exact-rational property oracle validates the occupancy TV inequality,
  not the statistical assumptions behind each confidence radius.
- No OGBench, robot, or live Symthaea controller experiment is included.

The next iteration should use state-dependent occupancy upper bounds from the
full reference kernel, and compare them under identical held-out tasks against
uniform TV composition, conventional occupancy-weighted transition error,
robust MDPs and direct MDP-value confidence sequences.
