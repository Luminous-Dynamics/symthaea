# SMGF target–rival candidate benchmark v0.1

**Status:** synthetic reference oracle and fixture corpus; not production fusion or calibrated inference.

## What this adds

The benchmark moves beyond pairwise observation association. It supplies an explicit candidate set containing competing event hypotheses and exactly one background/none candidate. Each eligible observation contributes candidate support with an acquisition-dependence identifier.

Evidence from multiple derived views within the same dependence group is averaged into one group contribution per candidate. Distinct acquisition groups contribute separately. A negative-control arm that disables lineage treats every record as independent.

The oracle reports:
- full candidate scores and ranking;
- winner, runner-up and decision margin;
- explicit event/background/abstain decision;
- target-versus-rival contrast (tau) for the designated candidate pair;
- eligible observation count and independent acquisition-group count.

Tau is a raw evidence margin, not a probability. It is not calibrated and cannot prove physical causality.

## Required controls

- Explicit background/none candidate.
- Abstention when no eligible observations exist or the winner margin is too small.
- Acquisition-lineage deduplication.
- Independent-root accumulation.
- Target/rival role-swap intervention.
- Candidate-pool expansion with irrelevant decoys.
- Per-background false-foreground reporting.

## Run

~~~bash
python3 research/smgf-rival-hypotheses/rival_oracle.py \
  --cases research/smgf-rival-hypotheses/cases_v0_1.json \
  --out /tmp/smgf-rival-report.json

python3 -m unittest discover \
  -s research/smgf-rival-hypotheses -p 'test_*.py' -v
~~~

## Local synthetic receipt

- Suite: SMGF-RIVAL-SYNTH-001
- 12 controlled candidate-ranking cases
- 13 local unit tests passed
- Exact synthetic decision match: 12/12
- False foreground on background-only cases: 0/2
- Abstention: 3/12
- One case expands to 15 candidates (two target/rival events, background, and 12 decoys); the supported winner and pairwise target-rival contrast remain stable against the compact candidate set.
- Three same-acquisition views contribute one group score (0.6), whereas the no-lineage negative control incorrectly adds them to 1.8.

These outcomes measure only whether the reference oracle satisfies the scenario-authored fixture contract. They are not measured sensor accuracy, real-world generalization, calibration, or SOTA results.

## Research interpretation

This is an SMGF-specific analogue of target–rival evaluation used in recent open-vocabulary audiovisual localization work such as RIVEL (arXiv:2612.24100). The benchmark does not reproduce RIVEL's architecture or OV-AVEBench metric. It adopts the evaluation idea—compare an explicit target to a strong alternative, intervene on role assignment, and measure background rejection—while retaining SMGF's separate evidence-lineage semantics.

## Next qualification

1. Add calibrated likelihoods and uncertainty-aware temporal/spatial compatibility.
2. Move from pairwise candidate scores to multi-event temporal graphs.
3. Add correlated-but-not-identical sensors, echoes, occlusions, delayed effects, and source motion.
4. Reproduce OV-AVEBench or another external dataset before making any external comparison.
5. Measure risk/coverage, false foreground, retrieval error, event duration and candidate-pool sensitivity on the original split.
6. Compare with matched conventional dense, symbolic and Bayesian baselines.
