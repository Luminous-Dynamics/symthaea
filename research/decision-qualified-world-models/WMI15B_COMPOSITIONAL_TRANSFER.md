# WMI-15B — Compositional transfer of task-sufficient world models

**Status:** protocol specified; experiment not yet run.

## Question

When an agent learns reusable dynamics for individual factors or skills, does a structured model transfer to held-out combinations better than a monolithic model, recurrent policy or model-free learner under the same information and compute budget?

This tests a central hypothesis: the useful abstraction is neither the full raw state nor an arbitrary compressed latent, but a minimal task-sufficient representation that preserves the causal/action distinctions needed for the held-out decision.

## Environment construction

Create procedurally generated finite and continuous-control tasks from composable factors:

- object properties and interaction affordances;
- action primitives and their preconditions/effects;
- environment rules and constraint interactions;
- sensor/observation transformations;
- reward and task-goal compositions.

Partition by *combinations*, not random episodes. Training contains the component factors and selected pairwise combinations. Test contains unseen pairwise and higher-order compositions. A second OOD split contains a genuinely novel factor, not merely a new combination.

The generator records complete latent state, factor graph, causal dependencies, stochastic transition kernel, observation process, reward, intervention history and exact split provenance.

## Methods

1. Model-free recurrent policy (PPO or fitted-Q baseline appropriate to environment).
2. Monolithic learned world model + matched planner.
3. Factorized structured world model + same planner and compute.
4. Task-sufficient latent model with active probing.
5. Executable symbolic/belief model where task interface permits.
6. Retrieval/episodic-memory model.
7. Oracle dynamics and oracle state upper bounds.
8. Corrupted factor graph / wrong causal edge negative controls.

Keep policy/planner fixed for paired model ablations. Then run a separate best-effort comparison where each method can use its strongest compatible controller. These answer different questions and must not be merged.

## Protocol

- At least 30 independent environment seeds for the initial screening; power analysis determines confirmatory sample size.
- At least 5 independently generated factor families; hold out all test compositions by canonical factor signature.
- Three budgets: zero-shot; fixed small adaptation budget; fixed online interaction budget.
- Paired evaluation on the same generated worlds and action seeds where possible.
- Re-run with factor-order permutations and equivalent state encodings to detect accidental index/template leakage.
- Preserve exact model, policy, planner, environment and evaluator digests.

## Metrics

Primary:
- normalized cumulative return;
- regret against an oracle or exact small-instance optimum;
- success rate and catastrophic constraint violations;
- interaction cost to reach a predeclared performance threshold.

Secondary:
- transition log score / proper scoring rule;
- calibration and coverage of predictive intervals;
- action-conditional transition discrimination;
- compositional generalization gap;
- adaptation regret and negative transfer;
- compute, memory, wall time and energy where measurable.

Report all primary outcomes separately. Do not collapse them into a single weighted score.

## Key controls

- Same planner with no model.
- Same model with no planning.
- Random / passive exploration versus active probing.
- Correct factor graph versus shuffled graph.
- In-distribution composition versus held-out composition versus novel factor.
- Correct model versus controlled corruption.
- Oracle dynamics versus learned dynamics.
- Data-matched and compute-matched comparisons.

## Falsifiable hypotheses

H1: Factorized models improve zero-shot performance on held-out compositions when the factorization matches the generator's true mechanism.

H2: The benefit disappears or reverses under incorrect factorization or genuinely novel factors.

H3: Active probing improves transfer per interaction only when probes distinguish decision-relevant factors.

H4: Better one-step prediction does not necessarily imply lower closed-loop regret.

H5: Few-shot repair can recover from a novel factor without degrading previously qualified compositions, provided the patch is isolated and independently tested.

## Advancement criterion

A result supports the compositional-transfer claim only if the structured model improves held-out composition regret or interaction efficiency over the strongest compatible baseline, with paired uncertainty excluding zero, while the corrupted-factor negative control demonstrates that the evaluator detects incorrect structural assumptions.

No superiority claim is made by this protocol.
