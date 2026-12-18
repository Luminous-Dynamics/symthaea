# Active Perception Policy v0.1

Date: 2026-12-18
Status: deterministic policy baseline authored; Rust execution pending.

## Research hypothesis

The next observation should be selected by expected decision-relevant uncertainty reduction per unit of latency, data movement, model-call cost, and privacy exposure, subject to hard resource and authorization constraints.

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

The policy:
1. validates policy and candidate inputs;
2. rejects unavailable, non-consented, out-of-scope, low-gain, and over-budget candidates;
3. normalizes resource costs against the declared ceilings;
4. ranks remaining candidates by predicted information gain / weighted normalized cost;
5. selects exactly one next observation with deterministic candidate-ID tie breaking;
6. returns None when it should abstain for that cycle.

The caller must ingest the observation, update beliefs, and recompute candidates before another selection. The greedy policy is intentionally transparent and is not claimed to solve the multi-dimensional knapsack problem optimally.

## Non-negotiable authority boundary

- Consent and scope are supplied by the permission-owning adapter.
- The policy cannot request consent, mint permissions, expand source scope, or call capture APIs.
- A screenshot permission does not grant mouse, keyboard, clipboard, shell, or application-mutation permissions.
- Privacy exposure is both a hard ceiling and a weighted cost; it is never exchanged for a permission grant.
- Invalid or missing cost metadata fails closed.

## Evaluation

Use the LEDB task catalogue and `symthaea-screen-eval`:
- Compare always-screenshot, always-VLM, fixed schedule, and greedy active-perception policy.
- Report realized evaluator-derived uncertainty reduction, not agent-predicted gain.
- Report net information gain per second and per MiB; negative gain remains negative.
- Measure model calls, tool calls, bytes, latency percentiles, CPU/GPU, RAM/VRAM, and user interruptions.
- Report task completion and checkpoint completion separately.
- Run a matched-resource track and a best-available-information track.

## Important ablations

1. **No cost model:** choose largest predicted gain.
2. **Latency-only:** gain per latency.
3. **Latency + bytes:** gain per normalized compute/data cost.
4. **Full cost model:** latency + bytes + model calls + privacy exposure.
5. **No consent filter:** a negative control only in a synthetic simulator; never in live desktop operation.
6. **No temporal state:** recompute from each frame independently.
7. **No uncertainty update:** show the penalty of repeating observations without incorporating results.
8. **Greedy active perception vs NightWatch-like streaming watcher:** compare on the same monitoring tasks and budgets.

## Known limitations

- Expected information gain is supplied by the upstream cognitive system and may be miscalibrated. The independent evaluator must score realized information gain.
- Weighted normalized cost is a transparent heuristic; different weight configurations may produce different policies. Freeze weights before held-out evaluation.
- The policy chooses one observation at a time and does not model parallel sensor scheduling or queue contention.
- It has no direct interface to the XDG portal, AT-SPI, Qwen or desktop automation.
- It does not handle correlated evidence explicitly. The belief update layer must model evidence dependencies and avoid counting OCR and a VLM reading the same frame as independent corroboration.
- A live deployment still needs cancellation and cleanup semantics for consent revocation.

## Claim boundary

This is an implementable policy baseline and evaluation plan, not evidence of improved desktop task completion, lower latency, better calibration, or SOTA performance. Its value must be established through LEDB ablations and matched comparisons.
