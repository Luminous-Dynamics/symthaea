# MEL-HEAR-028 — Query-relative musical metamorphic relations v0.1

This crate evaluates whether a system understands how a **specific queried musical property** should relate across a controlled audio transformation. It is not an audio transform implementation or a perceptual model.

The key distinction is:

- **Invariant:** the query value must remain the same.
- **Equivariant:** the query value must change according to a declared mapping.
- **Non-invariant:** the query is expected to change, but no general mapping is promised.
- **Out of domain:** the transformation or signal condition invalidates the relation contract.
- **Not estimable:** the reference cannot determine the queried value under the declared evidence.

A generic same/different judgment collapses these cases and can reward the wrong reasoning.

## Examples encoded by the reference fixtures

| Transformation | Query | Expected relation |
|---|---|---|
| Uniform transposition +5 semitones | Chord quality | Invariant: major remains major |
| Uniform transposition +5 semitones | Root pitch class | Equivariant: add 5 modulo 12 |
| Uniform transposition +5 semitones | Absolute MIDI pitch | Equivariant: add 5 |
| Tempo scale 3/2 | Note/event order | Invariant |
| Tempo scale 3/2 | BPM | Equivariant: multiply by 3/2 |
| Stereo channel swap | Mixture pitch presence | Invariant |
| Stereo channel swap | Source side | Equivariant: left maps to right and right to left |
| Single-voice alteration | Chord quality | Non-invariant: C-major changes to Csus4 |
| Gain increase below clipping/masking boundary | Pitch presence | Invariant only under the fixture's explicit +6 dB, zero-clipping, and ≥12 dB masking-margin contract |
| Hard clipping | Fine pitch identity | Out of domain; do not demand a false invariant claim |
| Material masked by noise / missing reference | Pitch identity | Not estimable |
| Sham/no-op | Pitch presence | Invariant |

The evaluator also composes mapping paths in order and includes cancellation/involution tests (pitch-class +5 then +7; reciprocal tempo scales; stereo swap twice) plus a non-commuting scale/shift control. The finite fixtures are semantic known answers. They do not show that any model actually hears those facts in PCM.

## Evidence and scope binding

Every case and prediction binds:
- original audio SHA-256;
- transformed audio SHA-256;
- transformation receipt SHA-256;
- query-semantics SHA-256;
- exact half-open sample support.

The evaluator checks that prediction references match the committed case. A prediction with a mismatched audio digest, transform receipt, query semantics digest, or sample support receives no query-value or relation credit. **Fixture boundary:** the frozen semantic fixture uses distinct SHA-256 digests of deterministic scenario-label sentinels, not hashes of PCM recordings. Real-audio runs must replace them with hashes of the actual original and transformed PCM bytes and a separately authenticated transform receipt. Digests alone do not prove origin, authorization, or physical correctness.

## Scoring

The report keeps separate:
- selective coverage over scored reference cases;
- per-class invariant, equivariant, and non-invariant accuracy (each denominator includes abstained examples in that class);
- status decision accuracy (scored, out_of_domain, not_estimable, abstained);
- paired query-value exact accuracy;
- relation-class accuracy;
- equivariant-mapping exact accuracy;
- internal equivariance consistency of the predicted value pair;
- false invariance, false equivariance and false non-invariance counts;
- false in-domain claims and false abstention counts.

No weighted headline score hides unsafe false invariance behind strong performance on easy invariant cases. Coverage and each relation class must be reported separately.

## Reproduce

From this directory:

    cargo generate-lockfile
    cargo fmt --all -- --check
    cargo test --locked --all-targets
    cargo clippy --locked --all-targets -- -D warnings
    cargo run --locked -- fixtures/known-answer-v0.1.json

## Qualification boundary

This version validates relation semantics and evidence binding for exact finite scalar values. It does not:
- execute transposition, tempo scaling, channel swap, gain or clipping;
- prove that the reference model's query labels are perceptually true;
- claim transformations are perfectly realized by a renderer;
- infer that a relation holds outside the declared signal/domain conditions;
- assess human listener variability or model accuracy on real recordings.

Real-audio qualification must run controlled materialized interventions, include sham and negative controls, blind the model to source/work identity, keep all derivatives of one recording in a single split, and obtain independent expert plus non-expert listener references. The transformation receipt, actual output PCM digest, sample clock, crop, and transform configuration must be independently verified.
