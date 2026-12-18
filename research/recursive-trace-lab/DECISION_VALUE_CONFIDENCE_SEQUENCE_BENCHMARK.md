# Decision value: fixed-time Weissman vs time-uniform multinomial CS

**Status:** synthetic paired-seed pilot, 2026-12-18.
Script: \`scripts/decision_value_confidence_sequence_benchmark.py\`.

This uses the same three-stage destination/time/NEVER handoff setup as
\`DECISION_VALUE_ASSURANCE_BENCHMARK.md\`, but compares three decision rules
on identical samples:
1. point-estimate selection with no post-selection correction;
2. simultaneous fixed-time Weissman/Bonferroni TV radii;
3. simultaneous Dirichlet-mixture row confidence sequences, valid at
   arbitrary sample-count stopping times for each fixed stationary row.

Each method uses the same compute budget, raw-time deadline, task-success
lower-bound threshold and composed TV risk budget. The candidate row family
contains all nine stage/operator rows, declared before sampling.

## Paired pilot results

A local reference calculation used 300 paired deterministic seeds. The GitHub
Actions job independently reruns the committed script and stores the JSON
artifact. The values below are local pilot results and should be reconciled
against that CI artifact before publication.

| Method | False-safe selections | Mean true deadline success | Mean selected LCB | Mean compute | Abstentions |
|---|---:|---:|---:|---:|---:|
| Point prediction | 12/300 (4.0%) | 83.36% | — | 7.55 | 0 |
| Weissman | 0/300 | 84.61% | 80.11% | 8.00 | 0 |
| Dirichlet-mixture CS | 0/300 | 84.62% | 79.98% | 8.00 | 0 |

Observed simultaneous family coverage was 300/300 for both certificate
methods in this pilot. This is not a 100% population coverage proof. With
zero false-safe events in 300 trials, the one-sided uncertainty is still
material; use Wilson/Clopper-Pearson intervals and a powered larger
confirmation campaign.

Interpretation:
- Both certificate selectors avoid the false-safe choices made by the
  unconstrained point selector in this fixture.
- The mixture CS does not beat fixed-time Weissman on LCB width here; its mean
  LCB is slightly lower.
- Task success and compute are almost identical between the two certified
  methods.
- Its potential advantage is optional-stopping validity and distribution-
  adaptive width, not universal sample-efficiency dominance.
- Neither method protects against an unobserved distribution shift. A changed
  environment/calibration epoch invalidates old receipts and requires fresh
  evidence.

## What this supports—and what it does not

This supports integrating a time-uniform row-level confidence-set option into
the research benchmark. It does not establish better-than-SOTA performance.
A proper comparison must include Kueffner et al.'s 2026 MDP-specific
confidence-sequence methods, especially direct reachability-value bounds,
which may use fewer samples than bounding every transition row separately.

The strongest next hypothesis is a hybrid:
- MDP-specific value CS for the selected deadline event, potentially reducing
  sample requirements;
- typed full destination/time/NEVER law for compositional handoffs, audit and
  queries about events other than the optimized goal;
- one shared model/controller/target/clock/environment/calibration identity
  across both proof objects.

The research question is whether this hybrid retains the compositional
diagnostic value of the joint law while approaching the sample efficiency of
direct value confidence sequences.

## Change-detection and policy-comparison baselines

A deployment experiment that shifts the controller/environment must also
compare DARLING's detection-augmented non-stationary RL,
R-BOCPD-UCRL2's multinomial MDP change-point detection, and N-SCORE's
sequential policy comparison. The current monitor only invalidates a receipt;
it does not select a new regime-specific policy or prove its recovery is
optimal. Compare time to alarm, regret/recovery, Type-I error and sample
efficiency—not merely whether the confidence sets separate.
