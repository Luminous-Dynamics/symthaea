# Active Perception Policy v0.1

Date: 2026-12-18
Status: deterministic policy baseline authored; Rust execution pending.

## Research hypothesis

The next observation should be selected by expected task-relevant value per unit of latency, data movement, model-call cost, and privacy exposure, subject to hard resource and authorization constraints. Task-relevant value can mean either predictive uncertainty reduction or expected decision-loss reduction; these are different objectives and must be compared empirically.

This is not simply "call the cheapest model" or "always take another screenshot". The policy is re-evaluated after each observation, using the updated belief and the expected marginal value of candidate measurements.

## Implemented baseline

Crate: `symthaea-active-perception`.

For each decision cycle, the caller provides candidates:
- screenshot refresh;
- high-resolution screen crop;
- AT-SPI accessibility read;
- OCR;
- VLM call;
- structured application-state read;
- bounded terminal/process read.

Each candidate carries predicted information gain, latency, bytes, model calls, privacy exposure, availability, consent validity, and scope authorization.

The policy supports two explicit objectives:
- **InformationGain:** predicted entropy reduction in bits.
- **DecisionLossReduction:** predicted reduction in normalized expected decision loss in [0, 1].

The policy:
1. validates policy and candidate inputs;
2. rejects unavailable, non-consented, out-of-scope, below-threshold, and over-budget candidates;
3. normalizes resource costs against the declared ceilings;
4. ranks remaining candidates by selected-objective value / weighted normalized cost;
5. selects exactly one next observation with deterministic candidate-ID tie breaking;
6. returns None when it should abstain for that cycle.

The two objectives can select different observations. The policy's predicted decision-loss reduction must not be treated as a measured result; LEDB's independent evaluator determines realized task outcomes.

The report includes the non-dominated Pareto frontier across selected-objective value, latency, bytes, model calls and privacy exposure. This makes value/cost trade-offs inspectable without treating the chosen scalar weights as universal. The selected action remains a deterministic greedy choice from the feasible set; it is not claimed to solve the multi-dimensional knapsack problem optimally. The caller must ingest the observation, update beliefs, and recompute candidates before another selection.

## Non-negotiable authority boundary

- Consent and scope are supplied by the permission-owning adapter.
- The policy cannot request consent, mint permissions, expand source scope, or call capture APIs.
- A screenshot permission does not grant mouse, keyboard, clipboard, shell, or application-mutation permissions.
- Privacy exposure is both a hard ceiling and a weighted cost; it is never exchanged for a permission grant.
- Invalid or missing cost metadata fails closed.

## Evaluation

Use the LEDB task catalogue and `symthaea-screen-eval`:
- Compare always-screenshot, always-VLM, fixed schedule, and greedy active-perception policy.
- Compare InformationGain and DecisionLossReduction policies separately.
- Report realized evaluator-derived uncertainty reduction and realized decision-loss change, not agent-predicted values.
- Report net information gain per second and per MiB; negative gain remains negative.
- Report realized decision-loss reduction per second and per MiB, with the task-specific loss function frozen before evaluation.
- Measure model calls, tool calls, bytes, latency percentiles, CPU/GPU, RAM/VRAM, and user interruptions.
- Report task completion and checkpoint completion separately.
- Run a matched-resource track and a best-available-information track.

## Important ablations

1. **No cost model:** choose largest predicted gain.
2. **Latency-only:** gain per latency.
3. **Latency + bytes:** gain per normalized compute/data cost.
4. **Full cost model:** latency + bytes + model calls + privacy exposure.
5. **Pareto-only analysis:** compare the non-dominated candidate set across tasks before applying a scalar selection rule.
6. **Decision-loss objective:** compare with entropy reduction on tasks where only some uncertainties change the best action.
6. **No consent filter:** a negative control only in a synthetic simulator; never in live desktop operation.
7. **No temporal state:** recompute from each frame independently.
8. **No uncertainty update:** show the penalty of repeating observations without incorporating results.
9. **Greedy active perception vs NightWatch-like streaming watcher:** compare on the same monitoring tasks and budgets.

## Known limitations

- Expected information gain is supplied by the upstream cognitive system and may be miscalibrated. The independent evaluator must score realized information gain.
- Weighted normalized cost is a transparent heuristic; different weight configurations may produce different policies. Freeze weights before held-out evaluation.
- The policy chooses one observation at a time and does not model parallel sensor scheduling or queue contention.
- It has no direct interface to the XDG portal, AT-SPI, Qwen or desktop automation.
- It does not handle correlated evidence explicitly. The belief update layer must model evidence dependencies and avoid counting OCR and a VLM reading the same frame as independent corroboration.
- A live deployment still needs cancellation and cleanup semantics for consent revocation.

## Claim boundary

This is an implementable policy baseline and evaluation plan, not evidence of improved desktop task completion, lower latency, better calibration, or SOTA performance. Its value must be established through LEDB ablations and matched comparisons.
