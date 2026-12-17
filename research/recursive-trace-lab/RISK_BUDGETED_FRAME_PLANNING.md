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
and a sensitivity grid, and writes risk-budgeted-frame-selection.json.

The local run passed:
- all 27 full-law TV bounds;
- all 27 deadline lower-bound checks;
- 27 candidate enumeration and budget filtering;
- 9 non-dominated Pareto alternatives.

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
