# Decision value of simultaneous stochastic certificates

**Status:** synthetic research pilot, 2026-12-18. Script:
\`scripts/decision_value_assurance_benchmark.py\`.

## Question

Do statistically valid, post-selection simultaneous certificates change which
hierarchical handoff sequence is selected—and do those changed decisions reduce
false-safe choices enough to justify their compute cost?

This tests decision value, not just parser/receipt correctness.

## Setup

A three-stage controller executes one handoff operator at each stage. Each
operator emits one of three mutually exclusive outcomes:

- \`GOAL@1\`: the next subgoal is reached in one raw transition;
- \`GOAL@2\`: the next subgoal is reached in two raw transitions;
- \`NEVER\`: that stage does not complete.

The route succeeds only if all three stages complete and total raw duration is
at most four transitions. Each stage has coarse, balanced and verified
operators. Their per-stage laws differ, and sample counts are deliberately
heterogeneous: 30, 10,000 and 40,000 independent categorical observations.
Compute costs are 1, 2 and 4; route compute budget is 8.

There are nine candidate transition rows and 20 sequences satisfying the
compute budget. The family-wise error level is 0.05. For each candidate row,
the benchmark uses the finite-alphabet Weissman L1 inequality, converts to
total variation, and applies Bonferroni over all nine rows. Thus the confidence
family is defined before sequence selection; choosing among the 20 sequences
after seeing the data does not spend an unaccounted second selection budget.

For a selected three-stage sequence:
\`P_true(success by deadline) >= max(0, P_empirical(success by deadline) - sum_i rho_i)\`,
provided the three typed handoffs are compatible and each row is drawn from
its declared conditionally-i.i.d. categorical law. This follows from the
sequential TV composition bound over the full destination/time/NEVER law.

The point baseline selects the sequence with maximum empirical deadline
success under the compute budget. The certified selector also enforces a
composed TV budget and a minimum success lower bound.

## Local pilot protocol and result fields

Default run: 300 deterministic seeds. The JSON output records for each method:
mean and minimum true deadline success, empirical prediction/lower bound,
false-safe count/rate with Wilson 95% interval, mean compute and successful
completions per compute. It also records simultaneous family coverage and an
exact-oracle choice among the certified-feasible sequences.

The benchmark includes a deliberate assumption-violation negative control:
after calibration, probability mass moves from the two success outcomes into
\`NEVER\`. Old receipts are then stale. The benchmark reports the resulting
false-safe rate if a planner incorrectly reuses them. This is expected to fail:
ordinary i.i.d. finite-sample confidence does not guarantee robustness to
distribution shift. A production deployment needs a separate context/epoch
binding, shift monitor or fresh revalidation.

## What would count as a meaningful result

For a first synthetic pilot, require:
- zero false-safe selections from the certified method across 300 repetitions
  at the declared threshold;
- empirical simultaneous-family coverage no lower than the nominal 95% in a
  larger confirmation campaign;
- no hidden abstentions; report abstention rate explicitly;
- report compute and success-per-compute, not just success;
- the shift negative control must invalidate stale-certificate reuse, rather
  than being misrepresented as protected by the stationary bound.

A zero count in 300 repetitions is not proof of a zero population false-safe
rate. Report its Wilson interval; the 100k adversarial receipt tests are a
separate implementation-hardening target.

## Important limitations

- All transition samples are generated independently from known categorical
  rows. This is not a Markov rollout sample; it isolates the selection and
  composition logic under a valid row-sampling assumption.
- The true laws are synthetic and known to the evaluator.
- It does not run ExAbs, Te-LAWM, OGBench, a robot, or Symthaea's live policy.
- It does not validate dependent/adaptive sampling, partial observability,
  unbounded state support, or transition-law drift.
- The TV radius is conservative; confidence and efficiency trade off.
- This is not an SOTA claim. It is a falsifiable prototype for whether
  certificates add decision value over point prediction.

## Next confirmatory stage

Use the same held-out transition traces and exact same controller/waypoint
candidates for:
1. point-prediction planner;
2. ExAbs-style controller-conditioned Achievability Model and PETAL effect
   representation;
3. Te-LAWM-style temporal abstraction / subgoal stitching;
4. risk-sensitive PMF planning (ERQDP);
5. conventional robust MDP ambiguity sets;
6. RTL typed joint destination/time/NEVER certificate selection.

Report task success, false-safe rate, reliability diagrams, Brier score,
integrated competing-risk Brier score, time-to-goal, NEVER calibration,
abstention, compute, memory, certificate latency and drift-recovery time.
Benchmark on OGBench navigation/stitching plus a held-out controller/layout
suite. Use paired seeds, matched model interactions, equal observation
budgets, and an independently powered confirmatory sample size.

## Relevant direct baselines

- ExAbs-JEPA, submitted 4 Dec 2026: https://arxiv.org/abs/2612.07358
- Te-LAWM, submitted 12 Dec 2026: https://arxiv.org/abs/2612.20272
- ERQDP, UAI 2026: https://proceedings.mlr.press/v337/mirzanejad26a.html
- Decision-aware robust MDPs, Computers & Operations Research 195 (Nov 2026):
  https://doi.org/10.1016/j.cor.2026.107633
- OGBench, ICLR 2025: https://seohong.me/projects/ogbench/

Novelty boundary: this pilot does not claim new confidence inequalities,
hierarchical contracts, temporally extended actions, risk-sensitive dynamic
programming, or generic robust MDP optimization. The research question is
whether typed joint-law receipts and decision-level certificate composition
improve reliability/compute trade-offs over these established methods.

## Context invalidation requirement

The shift negative control transfers mass to \`NEVER\` after calibration. A production certificate must therefore bind an environment configuration digest and calibration data epoch into its operator identity. A changed identity invalidates old receipts; an unchanged identity does not establish stationarity. The runtime must attest the context digest and monitor for within-epoch drift, then force fresh validation or abstention when drift is detected.
