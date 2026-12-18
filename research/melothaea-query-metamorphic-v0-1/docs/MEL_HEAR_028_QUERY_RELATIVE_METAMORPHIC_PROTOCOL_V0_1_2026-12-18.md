# MEL-HEAR-028 — Query-relative musical metamorphic protocol v0.1

**Status:** semantic reference evaluator and deterministic fixtures; not real-audio qualified.

## 1. The unit of evaluation

The benchmark unit is not a recording pair and not a universal same/different label. It is a tuple:

`(audio, transformation, query, relation contract, evidence receipt)`.

For a query property (q) and a materialized transformation (g), the expected relation is one of:

- Invariance: (q(gx)=q(x)).
- Equivariance: (q(gx)=\rho_g(q(x))), where the mapping (\rho_g) is explicit and versioned.
- Non-invariance: (q(gx)\ne q(x)), with no general mapping promised.
- Out of domain: the transformation violates declared signal assumptions, so the system must not assert a relation.
- Not estimable: the available reference evidence cannot determine the query value.

The relation is query-relative. Uniform transposition preserves major/minor quality but changes root pitch class and absolute MIDI pitch. A stereo channel swap preserves mixture-level pitch presence but changes a spatial-side query. A global tempo scale preserves event order but changes BPM and durations. One transformation therefore has multiple valid relations depending on the question.

## 2. Declared finite transformations

The frozen v0.1 fixture includes twelve cases:

| Transform | Query | Original → transformed | Contract |
|---|---|---|---|
| Uniform transposition +5 | Chord quality | major → major | invariant |
| Uniform transposition +5 | Root pitch class | 0 → 5 | modulo-12 equivariant |
| Uniform transposition +5 | Absolute MIDI pitch | 60 → 65 | integer-add equivariant |
| Tempo scale 3/2 | Event order | C4,E4,G4 → same | invariant |
| Tempo scale 3/2 | BPM | 120 → 180 | rational-scale equivariant |
| Stereo channel permutation [1,0] | Mixture pitch presence | true → true | invariant |
| Stereo channel permutation [1,0] | Source side | left → right | explicit label-map equivariant |
| Single-voice shift +1 | Chord quality | C-major → Csus4 | non-invariant |
| Gain +6 dB | Pitch presence | true → true | invariant only at clipped fraction 0 and masking margin ≥12 dB |
| Hard clipping | Fine pitch identity | — | out of domain |
| Masked/noisy reference | Pitch identity | — | not estimable |
| Sham/no-op | Pitch presence | true → true | invariant |

The transform parameters are recorded as data. The evaluator checks the declared relation, not whether the audio transform itself was correctly materialized. **Fixture boundary:** frozen SHA-256 fields hash deterministic scenario-label sentinels; they are not waveform hashes. A real-audio run must replace them with hashes of actual input/output PCM bytes and independently verify the transform receipt, transformation code/configuration, sample-rate and channel behavior, and the actual clipping/noise conditions.

## 3. Why not one accuracy metric?

An always-invariant system can look strong if most benchmark pairs happen to preserve the query. An always-different system can look strong on a set dominated by material edits. The scorer therefore reports:

- query-value exact accuracy before/after the transform;
- relation class accuracy;
- exact mapping accuracy for equivariant cases;
- internal consistency of a predicted equivariant mapping and its output values;
- false invariance, false equivariance and false non-invariance;
- false in-domain claims on out-of-domain/not-estimable cases;
- false abstentions;
- evidence lineage and sample-support failures.

A query-value or relation prediction receives no credit unless its source/transformed audio digests, transformation receipt digest, query-semantics digest, and half-open sample support match the frozen case. Status accuracy is reported separately so a model cannot hide evidence-binding failures in its coverage figure.

Do not collapse these measures into one weighted score. Report them by relation type, query family, transform family, source identity, performer, work, instrument, room and acquisition chain.

## 4. Proposed real-audio acceptance thresholds

These are prospective engineering gates, not current results:

- 100% agreement with exact finite symbolic fixtures, including invalid mappings and mutation controls.
- At least 90% balanced relation accuracy at ≥70% query coverage on a blinded real-recording cohort.
- False invariance ≤3% overall and ≤1% for high-impact identity queries; the system must not silently label a meaningful change as invariant.
- Equivariant mapping exactness ≥95% on transformations with known mappings.
- Calibration ECE ≤0.05 and empirical coverage between 93% and 97% for nominal 95% intervals.
- No accepted evidence-lineage substitution; zero in-domain claims when the declared clipping/noise domain gate fails.
- Report confidence intervals clustered by original source recording; no leakage of stems/crops/edits across partitions.

A stretch target is ≥95% balanced relation accuracy at ≥80% coverage, false invariance ≤1%, and equivariant mapping exactness ≥98%, with unchanged safety and lineage gates.

## 5. Matched comparator set

Compare systems under identical audio bytes, questions, sample support, channel treatment, transform manifests, compute and latency budgets:

1. General audio-language models asked only the original question and then both original/transformed questions.
2. Music perception models evaluated on identical query-value pairs.
3. Separator-first pipelines (including promptable general separators and multi-target music separators), scoring source stems and query-level truth separately.
4. Conventional DSP or symbolic extraction for pitch, intervals, tempo and chord quality.
5. Always-invariant, always-different, fixed-rule and random relation baselines.
6. Query-aware metamorphic evaluator and the exact finite oracle.
7. Blinded expert and non-expert listeners, with disagreement and confidence retained.

A source separator's SDR/cSDR improvement is not evidence that its musical claim relation is correct. Conversely, a direct pitch or tempo probe may answer the query with far less computation than reconstructing every source.

## 6. Holdouts and leakage controls

Split by original recording, source work, performer, instrument/source identity, room, microphone/acquisition chain, and production process. All stems, crops, transformed copies and metadata aliases from a source recording remain in one partition. Keep artist/work identifiers hidden from the model in perception tasks. Include:
- positive transformations with known relation maps;
- negative transformations that genuinely change the query;
- sham/no-op transformations;
- out-of-domain cases (clipping, severe masking, unsupported sample-rate/channel conversion);
- not-estimable cases with incomplete reference evidence.

Use blinded listener ratings and report expert/non-expert agreement separately. A majority vote is not a physical truth certificate; preserve contested or ambiguous items.

## 7. Relation algebra and composition (v0.2 research direction)

The relation map should behave compositionally where the declared musical property and transformation group justify it. If transformations (g) and (h) are composable and the query is equivariant, then:

`\rho_{g\circ h} = \rho_g \circ \rho_h`.

Examples:
- Pitch-class transposition +5 followed by +7 is identity modulo 12; the same sequence is +12 MIDI semitones, not identity for absolute MIDI pitch.
- Tempo scale 3/2 followed by 2/3 returns to the original BPM.
- Stereo channel swap composed with itself restores the original spatial-side mapping.
- Local voice alteration and global transposition need not commute for a chord-label query; this is a useful negative control.

MEL-MR-EVAL-045 already studies composed transformation paths generically. The next musical extension is to test relation-map composition, inverse laws, and non-commuting query transformations—not merely equality of transformed waveforms. The evaluator now has exact scalar mapping-path composition tests for inverse/cancellation and order dependence. V0.1 still evaluates one recorded before/after pair per case; it does not yet ingest a physical multi-stage waveform path, so group/composition properties of real audio remain unqualified.

## 8. Sources and adjacent benchmarks

- MusicListenBench (2026): paired FLIP/STAY evaluation across melody, harmony, timbre and tempo, including nuisance edits that should not change the query. Paper: https://arxiv.org/abs/2611.29375
- PitchBench (2026): controlled pitch-hearing experiments. https://arxiv.org/abs/2605.26176
- MUSE (ICASSP 2026): music perception and relational reasoning with human comparisons. https://doi.org/10.1109/ICASSP55912.2026.11462479
- HMU-Bench (2026): audio/music understanding tasks where symbolic and audio performance differ. https://arxiv.org/abs/2610.15773
- SAM Audio (ICML 2026): promptable general-audio separation. https://proceedings.mlr.press/v306/shi26u.html
- DeFormer (2026 preprint): multi-target music source separation. https://arxiv.org/abs/2612.27220

These are adjacent task families, not interchangeable leaderboards. MEL-HEAR-028's claim is not that its synthetic fixture beats these models; it defines an evaluation question that separation and broad music-QA scores do not answer by themselves.
