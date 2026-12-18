# Broca grounded semantic scorer v0.1

**Status:** deterministic reference scorer and synthetic contract fixtures; not a model evaluation result.

## Purpose

This package makes the first layer of PR #14568 executable. It scores a normalized single-proposition frame against an independently authored gold frame. It is deliberately separate from Broca's generation and structured-validity metrics.

## Run

~~~bash
python3 research/broca-semantic-scorer/score_semantics.py
python3 -m unittest discover -s research/broca-semantic-scorer -p 'test_*.py' -v
~~~

## Contract

Required fields are predicate, role-to-entity arguments, polarity, modality, epistemic status, temporal relation/interval, causal relation, and evidence references. Semantic exact match ignores the evidence-reference list; provenance matching is reported separately.

The v0.1 scorer supports one proposition per case. It reports exact semantic-frame rate, micro slot precision/recall/F1, per-field metrics, critical role-direction accuracy, and evidence-reference precision/recall/F1. It does not parse natural language, perform entity resolution, adjudicate evidence entailment, score multi-event graph matching, or calibrate probabilities.

Frame validation rejects two role keys that collide after case/whitespace normalization (for example, \`agent\` and \`AGENT\`) instead of silently overwriting one argument. Tags must be an array of unique, non-empty strings.

## Source-group split hygiene

When every case supplies both \`split\` and \`source_group_id\`, the scorer verifies that each source group appears in exactly one split. It accepts train/dev/validation/val/test labels, rejects partial split metadata, and emits per-split case/group counts.

If split metadata is absent, the report explicitly records \`source_group_split_integrity.status = "not_provided"\`. This is not a leakage-free receipt. The current 12-case synthetic fixture supplies source-group IDs but no train/dev/test labels, so its split integrity remains unchecked. A real benchmark must supply group-disjoint split labels before claiming held-out generalization.

## Synthetic suite receipt

- Suite: BROCA-GSEM-SYNTH-001
- Cases: 12 controlled fixtures; not model outputs
- Committed fixture Git blob SHA: \`62a9e4cb6321f9cc153075cb922d0ef09a07b8a8\` (Git object ID, not a SHA-256 digest)
- Unit tests: 17 passed locally after scorer validation hardening
- Critical role-direction test: 0/1 by design (the fixture is a deliberate role reversal)
- Fixture exact semantic match rate: 2/12 (the positive control and evidence-reference-mismatch case are semantically exact after provenance is scored separately)
- Semantic slot micro-F1: 0.8795 on these deliberately corrupted synthetic predictions
- Evidence-reference F1: 0.9091

These values measure whether the scorer catches the hand-authored mutations. They are not Broca accuracy, real-world semantic performance, calibration, or SOTA results. The regression suite used a locally reconstructed equivalent of the committed 12-case fixture; the exact scorer and test source files were verified against their published Git blobs.

## Next

1. Add source-group-disjoint train/dev/test manifests before model evaluation.
2. Pass split metadata through the Broca adapter so the leakage check applies end to end.
3. Add multi-event assignment and entity/coreference resolution with independent adjudication.
4. Add blind human adjudication for ambiguous natural-language generations.
5. Score confidence calibration and risk/coverage only when Broca emits calibrated probabilities.

This package adds no runtime or Cargo dependency.
