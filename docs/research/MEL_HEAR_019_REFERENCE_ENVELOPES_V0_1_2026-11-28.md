# MEL-HEAR-019 — Annotator reliability and set-valued musical reference envelopes v0.1

**Status:** reference-governance contract and synthetic fixture. This contribution does not contain a qualified Rust validator, human annotation study, calibrated annotator model or real-audio performance result.

## Paradigm

A benchmark's reference is evidence, not an infallible oracle. Music annotation can disagree on event boundaries, source identity and higher-level interpretation. A single majority label can conflate physical ambiguity, missing evidence, an incomplete ontology, annotator expertise and simple annotation failure.

MEL-HEAR-019 defines a versioned reference envelope that preserves:
1. independent annotation observations;
2. the admissible interpretations under a declared task/ontology;
3. adjudication history and any additional evidence;
4. exact synthetic truth or independently verified physical evidence, when available.

These evidence classes remain distinct. Raw vote fractions describe agreement in the specified annotator population; they are not automatically probabilities of physical truth.

## Disposition semantics

- `resolved`: one task-defined interpretation is supported by the reference protocol.
- `ambiguous`: two or more materially distinct interpretations remain admissible.
- `not_estimable`: the property cannot be estimated from the available authorized evidence.
- `out_of_domain`: the case lies outside the declared task or reference contract.
- `missing`: required annotation is absent; this is not a negative label.
- `invalid`: malformed, provenance-deficient or protocol-violating annotation.

Never coerce missing into absent, ambiguous into resolved, or not-estimable into a forced classification.

## Contract boundary

The case binds exact source audio, source-master lineage, sample clock and rights manifest. The annotation protocol binds ontology, instructions, software/toolchain and blinding controls. Every annotation binds its pseudonymous annotator identity, qualification manifest, exact source and protocol, target, disposition, evidence manifest, interpretation digest and sample support.

The reference envelope points to the original annotation observations and contains a set of admissible interpretation digests for each target. It does not discard dissenting annotations. Adjudication is a separate append-only event. It must state whether it added new evidence, applied a predeclared rule, revised the ontology, or merely reconciled labels.

A transition from ambiguous to resolved cannot be justified by a label-only vote. It requires an adjudication receipt and a declared admissible basis. The original annotations and previous envelope revision remain immutable.

## Metric design

Publish reference quality alongside model quality:

- inter-annotator agreement by target property/task (e.g. Krippendorff's alpha where its data assumptions apply);
- pairwise annotator agreement distributions and disagreement by qualification stratum;
- interval-boundary dispersion and overlap distributions;
- source-pair co-membership and event-hyperedge agreement;
- resolved, ambiguous, not-estimable, missing, out-of-domain and invalid proportions;
- adjudication rate, reversals, added evidence and ontology revisions;
- model-ranking sensitivity under the preregistered reference policies.

Do not use a single inter-annotator coefficient as a universal pass/fail threshold. Low agreement may reveal task ambiguity or flawed ontology, not necessarily a bad model.

For real cases with an admissible reference set R_i and loss L, report the best and worst compatible loss:

`best_i = min_{r in R_i} L(prediction_i, r)`
`worst_i = max_{r in R_i} L(prediction_i, r)`

Also report whether the prediction is compatible with any admissible reference. These are bounds over a declared set, not probabilities of truth.

Synthetic known-answer scenes remain a separate exact-truth cohort. They are necessary to qualify evaluator correctness and must not be diluted by human-reference uncertainty.

## Annotation protocol

1. Obtain independent annotations before adjudication.
2. Blind annotators to system identity, model predictions, other annotators and hidden synthetic truth.
3. Use fixed audio/question bytes, randomized presentation and documented annotation-tool versions.
4. Include ambiguous and not-estimable controls, not only easy examples.
5. Separate ontology review from item annotation.
6. Preserve every original annotation when adjudication occurs.
7. Distinguish added acoustic/physical evidence from a label-only reconciliation.
8. Keep annotator identifiers pseudonymous; collect only necessary qualification metadata.

The model under evaluation and its source-separation outputs must never create or revise the locked reference set.

## Benchmark populations

A. Synthetic exact-truth scenes with deterministic source bytes, renderer/mixer, interventions and hidden exact graph.

B. Controlled physical recordings with isolated sources/stems and independent evidence, documenting where ground truth is partial.

C. Rights- and consent-cleared real recordings with independent qualified annotators, reference disagreement and ambiguous/not-estimable strata.

D. Adversarial ambiguity cases: correlated sources, phase-aligned sources, masking, reverberation, overlapping partials and observationally equivalent explanations.

Split by source master, work, performance/session and performer. Keep annotation cohort effects visible; do not count notes or crops as independent recordings.

## Synthetic fixture

The committed fixture contains:
- a resolved event interval with two independent annotations and slightly different temporal supports;
- an ambiguous source association with two distinct admissible interpretations;
- a not-estimable root-identity target;
- a missing target with no annotation.

It is a structural known-answer example only; it contains metadata, not real music.

## Prospective acceptance targets (not results)

- 100% source, protocol, annotator and reference digest binding on fixtures.
- 100% retention of independent annotation observations and original dispositions.
- Zero missing-to-negative coercions.
- Zero ambiguous-to-resolved transitions without a qualifying adjudication receipt.
- Zero model-output leakage into locked reference creation.
- 100% exact recovery of synthetic known-answer references.
- Reference-policy sensitivity reported whenever model rankings change materially.
- Human-reference uncertainty and model performance both published for real-audio cohorts.

## Next implementation slice

A standalone Rust validator should enforce source/protocol/reference binding, unique annotation IDs, target coverage, interpretation membership, admissible disposition transitions, append-only adjudication lineage, support bounds, confidence validity and resource limits. Mutation tests should target majority-vote coercion, missingness, label-only adjudication, annotation leakage, wrong-source substitution and false temporal precision.

## Claim boundary

A reference envelope records what a task definition, annotation process and supplied evidence support. It does not make subjective interpretations physically true. Synthetic exact truth, physical measurements and human-reference consensus remain separate evidence classes.

## Research grounding

Music structural similarity and boundary annotation have known inter-rater agreement limitations. Conformal prediction and noisy-label research also show that uncertainty guarantees depend on the label-generation and calibration processes. These methods are relevant foundations, but no generic statistical method removes the need to document the annotation protocol.

References:
- https://www.tandfonline.com/doi/full/10.1080/09298215.2016.1200631
- https://link.springer.com/article/10.1007/s13735-026-00404-z
- https://www.jmlr.org/papers/v25/23-1549.html
- https://arxiv.org/abs/2606.14909
