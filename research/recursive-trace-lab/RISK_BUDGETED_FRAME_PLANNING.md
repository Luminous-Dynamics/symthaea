# Risk-budgeted observer-frame selection

**Status: deterministic proof-of-mechanics pilot, 2026-12-18.** The selector and
finite-state fixture are implemented as a standalone Python reference. This
is not yet integrated into Symthaea's policy loop, and its operator costs and
TV certificates are declared inputs, not learned or measured quantities.

## 1. Paradigm shift: optimize an assured lower bound, not a point prediction

A frame-selection meta-policy often chooses the representation with the
highest predicted utility, then treats model uncertainty and abstraction
error as diagnostics. That is the wrong order when handoffs can fail, arrive
late, or cross lossy abstractions.

For a sequence of typed stochastic handoff kernels K_1,...,K_L and
approximations Khat_1,...,Khat_L, assume a uniform, same-outcome-space
row total-variation certificate

  sup_x TV(K_i(x,.), Khat_i(x,.)) <= epsilon_i.

The standard sequential-kernel perturbation bound gives

  TV(mu K_1 ... K_L, mu Khat_1 ... Khat_L)
    <= min(1, sum_i epsilon_i).

For any measurable terminal event A, including "reach goal G by raw-time
deadline T", this implies

  P_true(A) >= max(0, P_predicted(A) - sum_i epsilon_i).

The meta-policy should therefore solve:

  maximize over frame/operator sequence pi:
      LCB_pi = max(0, p_hat_pi(goal by T) - E_pi)

  subject to:
      E_pi <= E_max
      Cost(pi) <= C_max
      all frame/type/controller/clock preconditions are valid.

Here E_pi is the sum of compatible per-edge uniform TV certificates. This
turns approximation error into a consumable planning resource and makes
compute, deadline risk, and representation fidelity part of one decision.

## 2. Important certification boundary

The lower bound is only as valid as its inputs.

- Each epsilon_i must be a genuine uniform row-TV upper bound for every
  source state the preceding operator can produce, not an average error,
  held-out mean, or a convenient maximum over only sampled states.
- The input/output state schemas, target identity, raw-time semantics,
  controller/model version, and absorbing non-arrival outcomes must align.
- A finite-horizon censored outcome is a different outcome space from an
  exact duration. Do not compose them as if censoring preserves duration.
- A block-path approximation bound is not automatically a first-hit,
  reward, value, or closed-loop competence bound.
- A learned model's statistical uncertainty is separate from the
  transformation's approximation error.

For data-estimated kernels, use a second simultaneous confidence budget.
If the estimated row TV radius is rho_i with joint coverage at least
1-alpha, a conservative bound is

  P_true(A) >= max(0, p_hat(A) - sum_i epsilon_i - sum_i rho_i)

with the confidence statement inherited from the simultaneous event.
A confidence radius must cover all rows/operators that may be selected.
One possible distribution-free starting point for k-outcome i.i.d. rows is
the Weissman L1 inequality:

  P(||p_hat-p||_1 >= r) <= (2^k - 2) exp(-n r^2 / 2),

so the corresponding TV radius is half the chosen L1 radius. Allocate alpha
across every candidate edge and source row (or use an independent validation
set / a sharper simultaneous method). Adaptive selection on the same
unadjusted validation sample invalidates naive per-model intervals.

The current deterministic pilot uses exact declared operator perturbations;
it does not include rho_i or claim statistical confidence coverage.

Reference for the finite-alphabet L1 inequality: T. Weissman, E. Ordentlich,
G. Seroussi, S. Verdú and M. J. Weinberger, "Inequalities for the L1
Deviation of the Empirical Distribution," HP Labs Technical Report
HPL-2003-97R1 (2003):
https://shiftleft.com/mirrors/www.hpl.hp.com/techreports/2003/HPL-2003-97R1.pdf.

## 3. Executable three-handoff pilot

The script scripts/risk_budgeted_frame_selection.py enumerates 27 sequences
from three candidate operators at each of three stages:
- coarse: cost 1, per-edge TV defect 0.080;
- balanced: cost 2, per-edge defect 0.025;
- verified: cost 4, per-edge defect 0.005.

Each stage has two possible successful arrival durations (one or two raw
steps) plus absorbing failure. The true kernel moves exactly epsilon mass
from its slower success outcome to failure. Therefore each edge's true vs
predicted TV is exactly its declared epsilon. The full outcome space is
(success/failure, cumulative raw duration), so the experiment checks more
than just the terminal deadline event.

The planner uses:
- raw-time deadline: 5;
- total certified TV budget: 0.080;
- compute budget: 8 units;
- exhaustive search over all 27 operator sequences.

### Results

| Selector | Operator sequence | Predicted deadline success | True deadline success | TV budget spent | Certified lower bound | Compute |
|---|---|---:|---:|---:|---:|---:|
| Risk-neutral, predicted success minus compute penalty | coarse / coarse / balanced | 81.43% | 67.12% | 0.185 | 62.93% | 4 |
| Risk-budgeted | balanced / balanced / verified | 73.87% | 69.86% | 0.055 | 68.37% | 8 |
| All coarse | coarse / coarse / coarse | 78.58% | 60.70% | 0.240 | 54.58% | 3 |
| All verified (over compute budget) | verified / verified / verified | 69.76% | 68.70% | 0.015 | 68.26% | 12 |

The risk-neutral selector chooses a high predicted success point that violates
the declared error budget. The risk-budgeted selector spends all eight
compute units and allocates fidelity unevenly: verified at the final exit,
balanced earlier. It improves the guaranteed lower bound from 62.93% to
68.37%, while the exact fixture's true deadline success is 69.86%.

All 27 combinations satisfy both checks:
- full composed outcome-law TV <= min(1, sum per-edge epsilon);
- actual deadline success >= predicted deadline success - sum epsilon.

For the risk-budgeted sequence, the observed full outcome-law TV is 0.047365
against a 0.055 summed bound. The deterministic bound is conservative, as
expected.

### Budget sensitivity

The selector's chosen sequence changes with the compute and error budget.
At TV budget 0.08:
- compute 6 selects balanced / balanced / balanced (lower bound 67.45%);
- compute 8 selects balanced / balanced / verified (68.37%);
- compute 10 selects balanced / verified / verified (68.69%);
- compute 12 retains balanced / verified / verified because all-verified
  costs more and has a slightly lower lower bound in this fixture.

This is why the policy should preserve a Pareto frontier over guaranteed
success, certificate budget, and compute rather than hard-code "always use
the most accurate model."

## 4. Reproducibility

Run:

    python3 scripts/risk_budgeted_frame_selection.py

It prints the full result, the 27-case validation flags, the Pareto frontier,
the dynamic-programming layer profile, and a sensitivity grid, and writes
risk-budgeted-frame-selection.json.

The Pareto DP composes the full success-time PMF. It removes a partial label
only when another label has no greater compute cost or TV budget and has a
cumulative success probability at least as high at every raw-time horizon.
This first-order cumulative-incidence dominance is preserved under the same
future stochastic handoff operators, so the selected fixed sequence is
unchanged. On this fixture, label counts are 3 -> 7 -> 14 after stages 1–3;
the exact-rational checker confirms that it selects the same
balanced/balanced/verified plan as exhaustive enumeration. The final
lower-bound/compute/error Pareto frontier contains 7 non-dominated plans.

The local run passed:
- all 27 full-law TV bounds;
- all 27 deadline lower-bound checks;
- 27 candidate enumeration and budget filtering;
- 7 non-dominated Pareto alternatives. The exact-rational oracle confirms the corrected frontier count; the float enumerator uses a 1e-12 tolerance to collapse mathematically equal certificate budgets.

## 5. Research novelty boundary

The sequential TV perturbation inequality is standard; this work does not
claim a new theorem. Chance-constrained planning, robust MDPs, and
distributionally robust control also already optimize against uncertainty
sets. The candidate contribution is an operationally typed observer-frame
meta-policy that consumes compatible transformation certificates as a
resource while also tracking raw-time handoff distributions, controller
versions, non-arrival, and compute receipts.

It must be compared against:
- risk-neutral frame switching;
- a fixed conservative high-fidelity frame;
- robust/chance-constrained MDP planning;
- distributionally robust optimization / CVaR;
- an oracle knapsack or Pareto selector;
- ExAbs-JEPA Achievability Model / PETAL;
- a proper competing-risks estimator;
- Te-LAWM and other compatible temporal world-model baselines.

A result counts only if the lower bound is valid under the declared contracts,
achieved task success is not materially worse, and the method improves
success-per-compute or deadline safety on held-out environments.

## 6. Next decisive experiments

1. Replace hand-declared epsilon with empirically validated uniform bounds
   or formal interval/error certificates for every operator row.
2. Add simultaneous statistical confidence radii for learned transition
   rows; compare naive per-model intervals with family-wise simultaneous
   coverage across all candidate operators.
3. Stress-test state-dependent errors where the highest-error row is rare
   during training but common under the selected policy.
4. Add controller-version drift, context-dependent handoffs, and hidden
   history that breaks the Markov assumption. The type checker must reject
   stale or incomplete state contracts.
5. Scale from three stages to 5–20 stages and compare exhaustive enumeration
   with a Pareto dynamic program / constrained shortest-path algorithm.
6. Evaluate on held-out OGBench layouts with the same executor and budgets
   as ExAbs / Te-LAWM; report actual deadline success, lower-bound coverage,
   calibration, compute, and memory.

The key falsifiable hypothesis is that spending a small, explicit error
budget on high-risk transitions can yield a higher guaranteed deadline-success
floor per unit compute than point-estimate frame selection or uniformly
high-fidelity models.

## 7. Separate the four uncertainty ledgers

A serious implementation must not collapse every uncertainty source into one
unlabelled epsilon. Keep at least four ledgers:

1. **Transformation approximation**: certified operator error from tracing,
   quotienting, observation compression, or approximate handoff construction.
2. **Statistical estimation**: confidence radius for learned transition or
   landing distributions, with simultaneous coverage over every source row
   and candidate operator that may be selected.
3. **Distribution/controller shift**: a separate discrepancy bound for a
   changed controller, layout, regime, or data-generating process.
4. **Numerical forward error**: an enclosure on probabilities caused by
   finite-precision solves and phase-type evaluation. A small backward
   residual alone is not a forward-error certificate.

If all terms are valid TV upper bounds on the same final output-law space,
then a conservative sequence-level bound may add them:

  E_total <= E_transform + E_statistical + E_shift + E_numerical.

But this is only allowed after proving that each term is measured on a
compatible state/outcome map and covers every state/controller encountered.
Otherwise, retain separate diagnostics and fail closed; do not add
incommensurate numbers.

### Statistical-radius example

For a categorical row with k outcomes and n independent samples, use the
distribution-free Weissman inequality as an initial conservative benchmark:

  Pr(||p_hat-p||_1 >= r) <= (2^k - 2) exp(-n r^2 / 2).

Thus a TV radius at per-row failure probability alpha_row is

  rho = min(1, 0.5 * sqrt(2 * log((2^k - 2) / alpha_row) / n)).

For the pilot's k=3 outcomes, 9 candidate stage/operator rows and 95%
family-wise coverage, Bonferroni allocation gives alpha_row=0.05/9.
The resulting per-row TV radii are:
- n=400: 0.09344 (sum of three selected edge radii 0.28032);
- n=4,000: 0.02955 (sum 0.08864);
- n=8,000: 0.02089 (sum 0.06268);
- n=12,500: 0.01671 (sum 0.05014).

This illustrates why "one epsilon" is not enough: a statistically valid
confidence budget can dominate the deterministic approximation budget.
The Weissman radius is intentionally conservative; compare exact multinomial
confidence regions, empirical-Bernstein bounds, Dirichlet-calibrated
credible sets where Bayesian coverage is acceptable, and held-out
simultaneous calibration. Any method must retain family-wise coverage after
the operator-selection process.

## 8. Stronger baselines and novelty boundary

Risk-budgeted frame selection must compare against:
- ERQDP (UAI 2026): exact DP over discretized return PMFs, risk-sensitive
  root objectives, and anytime upper/lower certificates;
- standard chance-constrained and distributionally robust MDP planning;
- decision-aware robust MDPs with intersected distance-based ambiguity sets;
- sample-efficient TV/Wasserstein/divergence-based robust RL;
- CVaR and distributional-return control;
- fixed conservative/high-fidelity frame selection;
- risk-neutral point-estimate frame selection;
- oracle Pareto allocation;
- ExAbs-JEPA Achievability Model/PETAL and Te-LAWM on compatible tasks.

Do not claim novelty for the sum-of-TV composition theorem, robust MDPs,
risk-sensitive PMF planning, or allocating a generic uncertainty budget.
The potential contribution is a typed, versioned frame-operator selector
that keeps transformation, statistical, shift, numerical, time and compute
contracts separate and only composes valid compatible certificates.

Relevant papers:
- ERQDP, UAI 2026: https://proceedings.mlr.press/v337/mirzanejad26a.html
- Decision-aware robust MDPs, November 2026:
  https://doi.org/10.1016/j.cor.2026.107633
- Distributionally robust RL under weak communication, September 2026:
  https://arxiv.org/abs/2609.32727
- Generalized total variation ambiguity sets, February 2026:
  https://doi.org/10.1016/j.ejor.2025.09.024
- ExAbs-JEPA: https://arxiv.org/abs/2612.07358
- Te-LAWM: https://arxiv.org/abs/2612.20272

## 9. What would falsify the risk-budgeted idea?

The proposal fails if any of the following occurs:
- the claimed lower bound misses the true deadline-success probability;
- simultaneous coverage fails after selection among candidate operators;
- its error ledger is materially more conservative than ERQDP or a
  decision-aware robust MDP without a compensating safety/performance gain;
- operator-selection overhead erases the compute savings;
- an unmodelled controller/layout shift invalidates the state map or
  certificate and the type checker still allows execution;
- a uniform high-fidelity policy matches or exceeds its safety-per-compute
  Pareto frontier;
- it improves calibration only by degrading task success outside the
  preregistered equivalence margin.

No practical or SOTA claim should be made until these negative controls are
run on held-out environments and real controller traces.
