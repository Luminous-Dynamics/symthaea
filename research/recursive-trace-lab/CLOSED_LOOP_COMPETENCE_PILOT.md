# Closed-loop competence-gap pilot

**Status: synthetic screening experiment, 2026-12-17. Not a benchmark result or SOTA comparison.**

## Question

Does a high-level planner that learns only from demonstrations keep selecting a
subgoal whose deployed low-level controller no longer reaches the intended
landing point? Does complete route feedback or stage-conditioned landing
feedback correct the choice? Does a selector that sees only the first landing
remain myopic?

## Environment

A route has three sequential landings. Failure at any stage ends the attempt.
The deployed controller succeeds at each stage with the following probabilities:

| Route | Stage 1 | Stage 2 | Stage 3 | Exact goal success |
|---|---:|---:|---:|---:|
| A | 0.93 | 0.52 | 0.52 | 0.251472 |
| B | 0.88 | 0.80 | 0.82 | 0.577280 |

The offline demonstrator model is:

| Route | Stage 1 | Stage 2 | Stage 3 | Predicted goal success |
|---|---:|---:|---:|---:|
| A | 0.96 | 0.90 | 0.90 | 0.777600 |
| B | 0.85 | 0.83 | 0.83 | 0.585565 |

Thus the offline planner selects A, while the deployed-controller oracle
selects B. Route A deliberately preserves a better first-stage landing
probability while failing at later stages. This makes first-stage success a
misleading proxy for goal reachability.

## Methods

- demonstration_only: choose the route with the highest offline three-stage
  success estimate;
- local_landing: use Beta(1,1)-smoothed practice data for stage 1 only;
- flat_success: use Beta(1,1)-smoothed whole-route success/failure observations;
- backward_landing: estimate each stage's conditional landing probability and
  compose the chain backwards from V(goal)=1 and V(failure)=0.

Practice is balanced between routes A and B. There are 500 independent random
seeds. The same practice count is evaluated at fixed checkpoints. Reported
test success is the exact expected success under the fixed deployment kernel,
not a finite noisy test rollout.

## Results

| Practice episodes | Method | Selects B | Mean true expected goal success |
|---:|---|---:|---:|
| 0 | All methods | 0.0% | 25.15% |
| 20 | local_landing | 22.4% | 32.45% |
| 20 | flat_success | 92.6% | 55.32% |
| 20 | backward_landing | 93.8% | 55.71% |
| 40 | flat_success | 98.2% | 57.15% |
| 40 | backward_landing | 98.4% | 57.21% |
| 500 | local_landing | 1.4% | 25.60% |
| 500 | flat_success | 100.0% | 57.73% |
| 500 | backward_landing | 100.0% | 57.73% |

The offline model stays on A and obtains 25.15% expected success. At 20 practice
episodes, both whole-route feedback and stagewise backward prediction mostly
select B. The first-stage-only selector remains misled, even with more practice,
because A genuinely has the better first landing.

## Interpretation and limitations

1. **The competence gap is decision-relevant.** The offline route ranking
   reverses after the deployed controller changes.
2. **A local landing metric is insufficient.** The first transition does not
   predict completion when downstream transitions differ.
3. **Do not claim a backward-DP win over end-to-end outcome learning here.**
   Flat route feedback is essentially tied with the stagewise model. A simple
   outcome baseline must remain in every confirmatory comparison.
4. The environment has two routes, three independent Bernoulli stages, known
   stationarity, and a fixed deployment kernel. It omits visual world models,
   continuous control, correlated errors, uncertain dynamics, changing
   controllers, and real compute costs.
5. This pilot supports the need for controller-conditioned evaluation, not a
   claim that RTL or Symthaea outperforms LAPA, H-JEPA, HWM, or another SOTA
   planner.

## Next experiment

Test compositional generalization: learn stage-level landing kernels on a
subset of routes, then score unpracticed combinations. Compare with fair
route-level exploration, identical practice budgets, equalized feedback
granularity where possible, and a simulator whose stage outcomes are
context-dependent rather than independent.
