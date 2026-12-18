# WMI-15D — Selective, reversible world-model repair

**Status:** protocol specified; experiment not yet run.

## Question

Can a deployed world model detect consequential mismatch, identify a minimal repair, and safely qualify that repair without self-promoting on the same data that exposed the failure?

## Repair state machine

`QUALIFIED -> SUSPECTED_MISMATCH -> SHADOW_CANDIDATE -> INDEPENDENT_AUDIT -> QUALIFIED_NEW_VERSION`

Failure at any gate yields `REJECTED` or `ABSTAIN`; the previous qualified version remains available. A candidate never mutates the active model in place.

## Candidate repair mechanisms

- Episodic retrieval of realized transitions.
- Semantic rule extraction from repeated mismatches.
- Local symbolic patch / counterexample-guided repair.
- Factor-graph update.
- Parameter update in an isolated candidate.
- Selective foresight: do not expose low-confidence predictions to the planner.

These mechanisms are established research directions, not individually novel contributions. The proposed research question concerns the qualification and rollback protocol around them.

## Experimental arms

1. Frozen model.
2. Naive online update on all observed mismatch data.
3. Episodic retrieval only.
4. Semantic rule memory only.
5. Selective foresight only.
6. Combined memory + selective foresight.
7. Candidate repair with independent holdout audit.
8. Candidate repair with deliberately leaked audit data (negative control).
9. Oracle repair for upper bound.
10. Corrupted repair to test rollback.

## Evaluation

Inject controlled shifts:
- parameter drift;
- structural rule change;
- sensor calibration drift;
- unseen action precondition;
- reward change;
- adversarial but statistically plausible mismatch;
- temporary perturbation that should not trigger permanent repair.

Measure:
- detection delay and false alarms;
- time to recovery;
- post-repair regret;
- retained performance on prior task families;
- false promotion / false rejection;
- rollback latency and correctness;
- audit cost and intervention burden;
- calibration and coverage before/after repair.

## Statistical and governance safeguards

- Freeze the candidate before independent audit.
- Disjoint data for candidate generation, selection, audit and final evaluation.
- Use anytime-valid confidence sequences or predeclared fixed sample sizes if audits are repeatedly inspected.
- Correct for multiple candidates.
- Record exact candidate digest, source model digest, evidence digest, evaluator identity/revision and operating envelope.
- Do not let a model authorize its own promotion or expand its own permissions.
- Require explicit rollback tests and immutable prior model artifacts.

## Advancement criterion

The repair system must reduce recovery cost versus the frozen baseline without increasing false promotion beyond the pre-registered bound, and without materially degrading previously qualified task families. Any audit leakage negative control that passes invalidates the evaluation implementation.
