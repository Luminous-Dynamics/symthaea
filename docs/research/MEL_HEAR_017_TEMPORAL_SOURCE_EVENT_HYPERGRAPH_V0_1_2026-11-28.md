# MEL-HEAR-017 — Temporal source/event hypergraphs under causal interventions v0.1

**Status:** research contract and schema draft. This PR does not contain a qualified Rust evaluator, real-audio results, trained model, or completed external benchmark reproduction.

## Motivation

MEL-HEAR-016 v0.1 evaluates permutation-invariant grouping over a supplied set of acoustic components. That isolates a useful subproblem, but a flat partition cannot express the full structure of a polyphonic performance:

- one source may contribute to many events over time;
- one event may combine components from several sources;
- source components and musical events may overlap or fragment in time;
- one acoustic observation may support multiple plausible event hypotheses;
- two distinct source explanations may be observationally indistinguishable.

A system can therefore obtain a high clustering score while missing event composition, event timing, source continuity, or the fact that the evidence does not identify a unique explanation.

MEL-HEAR-017 defines a graph-level evaluation contract. It complements, rather than replaces, the MEL-HEAR-016 partition evaluator.

## Generative view

Represent each recording as three node populations:

1. **Source tracks.** Recording-local latent sources. IDs are anonymous and do not make claims about a real performer's identity.
2. **Acoustic components.** Source-agnostic observations supported on one or more half-open sample intervals and, when available, frequency intervals.
3. **Musical events.** Temporally bounded musical occurrences that may contain components from multiple sources.

Typed relations connect the populations. The graph is a hypergraph in the operational sense that a source-to-event relation may cite a set of supporting component nodes. This supports overlapping sources and events without forcing a one-component/one-source/one-event partition.

### Core relation types

| Relation | Semantics |
|---|---|
| `source_contributes_to_component` | A recording-local source explains an acoustic component |
| `component_participates_in_event` | A component contributes to a musical event |
| `source_contributes_to_event` | A source contributes to an event, with supporting components |
| `event_continues_event` | Two event segments are hypothesized to continue the same event |
| `source_same_as_source` | Two source nodes denote the same recording-local source |

A relation is an assertion with its own disposition and confidence. Ambiguous, not-estimable and unsupported relations must remain explicit rather than being silently coerced into a positive or negative label.

## Input and output boundary

The **case** contains only the source identity, sample clock, benchmark split, rights manifest and authorized evidence-manifest identity. It does not expose reference nodes, source labels, annotations or hidden intervention outcomes.

The **prediction** contains model-created node IDs, support intervals, typed relations, identifiability judgments and references to intervention receipts. IDs are local arbitrary labels: evaluation must be invariant to node renaming and input order.

The **reference** is evaluator-only. It binds the same source audio digest to an independent annotation manifest and a separately authored graph.

The v0.1 schema intentionally leaves component and event node IDs independent between prediction and reference. A later evaluator must align nodes through a frozen, deterministic interval / time-frequency matching procedure; it must never match by arbitrary IDs. The first implementation should support exact synthetic fixtures before adding approximate real-audio matching.

## Evaluation decomposition

Do not collapse these tasks into one score:

1. **Candidate discovery:** whether component and event supports are found and localized.
2. **Source association:** whether components are attributed to the correct recording-local source and source continuity is maintained across event fragments.
3. **Event composition:** whether the correct source/component relations are attached to each event.
4. **Causal identifiability:** whether the evidence supports a unique, partial, ambiguous, not-estimable or out-of-domain conclusion.

### Metrics to implement

- Component and event localization precision/recall/F1 and mIoU at 0.3, 0.5 and 0.7.
- All-occurrence recall and exact repeated-event count.
- Source association pairwise and B-cubed metrics on matched components, plus split, merge and fragmentation rates.
- Source-component-event hyperedge precision/recall/F1.
- Event continuation precision/recall/F1.
- Risk/coverage curves, abstention utility, ECE and proper scoring rules.
- Identifiability accuracy, false-unique rate and alternative-hypothesis coverage.
- Counterfactual relation/effect accuracy by intervention family.
- Evidence-lineage rejection counts, latency, peak memory, compute and total analysis cost.

Conditional precision/recall must always be paired with coverage. Ambiguous and not-estimable populations are fixed before evaluation and reported separately. Confidence intervals must cluster by work/recording and performer where that metadata exists; individual notes or events must not be treated as independent recordings.

Stem reconstruction metrics (SDR, SI-SDR, leakage and perceptual artifacts) remain a separate panel. They are not substitutes for source/event graph correctness.

## Causal intervention programme

Use synthetic multitrack sources as the first exact-causal cohort. Construct mixtures with known source bytes, mix gains, panning, sample alignment and deterministic effects. Apply separately receipted interventions such as:

- source mute / solo and bounded gain changes;
- panning and channel perturbations;
- room impulse response and reverberation;
- EQ and dynamic-range changes;
- masking, dropout, clipping and controlled noise.

For every intervention, declare the expected target-property relation: invariant, equivariant, non-invariant, newly ambiguous, not-estimable or out-of-domain. Bind input/output bytes, implementation, parameters, random seed, environment and source support through MEL-HEAR-012. A receipt proves provenance binding, not perceptual correctness; the independent evaluator must still test the observed effect.

Construct deliberately non-identifiable scenes: for example, two perfectly correlated or phase-aligned sources whose mixture is compatible with multiple source decompositions. The correct answer is a calibrated set of alternatives or an explicit non-identifiability judgment—not a fabricated unique source label.

Connect the intervention catalogue to MEL-HEAR-014 EVSI. EVSI likelihoods must be calibrated on disjoint data and validated on held-out intervention families. A digest-valid likelihood table is not, by itself, a calibrated likelihood model.

## Dataset strategy and rights

### Exact synthetic cohort — primary qualification target

Use source assets with explicit reuse rights. The mixture is generated from source bytes and a deterministic manifest. The test oracle knows the source decomposition, timing and intervention effects exactly. Freeze the mixer, resampler, channel mapping, seeds and output digests.

### MUSDB18 / MUSDB18-HQ — broad stem baseline

MUSDB18 contains 100 training and 50 test tracks, with stereo mixture and broad vocal, bass, drums and accompaniment stems at 44.1 kHz. It is useful for source separation and broad grouping, not fine-grained event/source identity. The corpus aggregates recordings with different underlying rights; its documentation restricts use to educational / academic purposes. Do not assume permission for commercial training, hosted processing, redistribution or product demonstrations. Audit each track's rights independently.

### GuitarSet — controlled performer cohort

GuitarSet contains 360 excerpts by six guitarists, with hexaphonic string signals and time-aligned pitch, chord, beat and performance annotations. This is useful for a string-level controlled cohort and leave-one-player-out experiments, but six participants do not support broad population claims. Verify the exact dataset version and license record before use.

### MOSA — performance and gesture alignment

MOSA contains 742 solo piano/violin performances by 23 musicians, more than 30 hours and over 570,000 note annotations with motion capture. It is useful for testing whether physical-performance evidence improves event interpretation. The Zenodo record currently marks full files as restricted and requires an access request. Confirm access, purpose and license terms before ingestion; MOSA is not a substitute for dense multi-instrument mixture ground truth.

### Real multitrack cohort

Only add recordings when source stems, annotation, evaluation, training and intended release permissions are explicit. Retain annotator disagreement and do not infer source ground truth from separator outputs.

Dataset references:
- MUSDB18: https://sigsep.github.io/datasets/musdb.html ; https://zenodo.org/records/1117372
- GuitarSet: https://guitarset.weebly.com/ ; https://zenodo.org/records/1302060
- MOSA: https://zenodo.org/records/11393449

## Baselines and experimental protocol

Pin model weights, code, scorer, preprocessing, prompts, inference budget and hardware. Start with harmonic / spectral clustering, HPSS, NMF, Open-Unmix and a pinned Demucs-family model. Add a current band-split transformer separator only when weights, license and reproducible inference are available. Broad audio-language models are descriptive/query baselines, not source ground truth. Include independent annotators and report inter-annotator agreement.

Use two complementary evaluation modes:

- **Oracle-component mode:** the same frozen candidate atoms are supplied to all grouping systems. This isolates source association and event composition.
- **End-to-end mode:** each system discovers its own components/events from raw audio. This measures discovery plus graph construction.

Never mix these modes in one headline. Keep all systems within matched compute and input budgets, and preserve every failed or abstained prediction in the denominator/coverage report.

## Prospective targets (not measured results)

| Capability | Initial target | Stretch |
|---|---:|---:|
| Synthetic graph and interval fixtures | 100% | 100% under expanded mutation suite |
| False-unique decisions on non-identifiable cases | 0 | 0 |
| Event-composition hyperedge F1, controlled identifiable cohort | ≥0.90 | ≥0.95 |
| Split / merge / fragmentation error, controlled cohort | ≤5% | ≤2% |
| All-occurrence recall at IoU ≥0.7, frozen controlled cohort | ≥0.80 | ≥0.90 |
| Calibration ECE, performer/work-disjoint calibration | ≤0.05 | ≤0.03 |
| Wrong-source / wrong-interval / forged / replayed receipt acceptance | 0 | 0 |

These are qualification goals, not observed performance. Report coverage, uncertainty and cost beside every headline metric.

## Falsification tests

- Arbitrary node renaming or input-order permutation changes the score.
- Reference component boundaries or IDs leak into the model-facing input.
- A system asserts a unique source decomposition for an observationally equivalent scene.
- Source/event quality collapses on held-out works, performers, instruments or recording chains.
- Conditional F1 rises only by abstaining on difficult cases.
- Counterfactual claims fail under independently replayed intervention receipts.
- A result cannot be reproduced from frozen source audio, model identity, evidence manifest and evaluator digest.

## v0.1 scope and qualification ceiling

This PR contributes the schema, a synthetic graph fixture and this research protocol only. It does not yet implement graph matching, interval scoring, calibration, causal effect scoring or a model adapter. It must not be cited as a Rust or benchmark qualification pass.

The next implementation slice is a standalone Rust evaluator with:
1. strict node/relation validation and source-clock bounds;
2. ID-permutation and input-order invariance;
3. deterministic support matching;
4. typed hyperedge scoring and event-continuation scoring;
5. ambiguity / non-identifiability and coverage reports;
6. adversarial tests for split, merge, fragment, duplicate, orphan and forged-lineage cases.

The benchmark measures evidence-grounded source/event interpretation. It does not establish real-world performer identity, intent, emotion or universal musical understanding.