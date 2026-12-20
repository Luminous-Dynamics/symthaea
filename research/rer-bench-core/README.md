## Version 0.2 security boundary

Run input v0.1 is deprecated for benchmark claims: its candidate observations could carry their own expected relation labels, lineage status, oracle evidence and correction impact sets. v0.2 moves all gold annotations into the externally pinned dataset manifest. Candidate observations contain predictions or observed behavior only. The runtime rejects missing, extra, duplicate or task-mismatched observations.

The cost-per-verified-correct calculation remains available as a low-level evaluator metric, but it is not accepted as a candidate-submitted run track. A future paired-cost leaderboard requires a separate trusted harness attestation for costs and independently verified-correct task IDs; the candidate cannot self-report its score inputs.

# RER-Bench deterministic reference kernel

This standalone Rust crate is the first executable slice of RER-Bench v0.2, specified in the companion research protocol.

## Included controls

- Exact SHA-256 verification for normalized UTF-8 artifacts and separate raw-capture/normalized-text integrity scoring.
- Byte-span resolution with UTF-8 boundary validation and a location-bound span identity using the versioned, length-prefixed RER span digest.
- Claim/source relations defaulting to UNCLASSIFIED; an unclassified ResearchState relation rejects classifier provenance and quote-span fields, even when a separate extracted span is byte-valid. Classified relations require classifier identity, claim digest, evidence-prefix binding and the exact classifier-bound quote span.
- Explicit separation of quote-byte identity from semantic relation.
- A separate truth-adjudication receipt type bound to claim and evidence-prefix digests, with same-classifier self-certification checks for both adjudicator and authority identity. External authority authenticity and organizational independence remain upstream responsibilities.
- Decision usability scoped to a concrete decision ID, policy ID and evidence-prefix digest; no context-free global usability flag.
- Source-lineage comparison with explicit UNKNOWN, SAME_ORIGIN and SHARED_KNOWN_DEPENDENCY outcomes. Different known families are not asserted to be statistically independent; shared datasets and other common-cause links remain visible.
- Acyclic dependency graph and correction invalidation closure.
- Exact expected-impact scoring, including missed invalidations and over-invalidation.
- Two-sided reference/no-op task inclusion gate.
- Deterministic byte mutation and fixture receipt digest.
- Gold-row/candidate-column relation confusion matrix with per-label precision/recall/F1, macro-F1, false SUPPORTS promotions, UNCLASSIFIED promotion counts, coverage and selective risk.
- Paired evidence-order perturbation flip rate, with separate flips toward SUPPORTS and REFUTES. Each flip pair binds both ordered evidence-ID lists and a SHA-256 commitment to the same unique evidence set; changed evidence or duplicate IDs fail closed.
- Correction/retraction invalidation precision, recall, unexpected invalidations, preservation rate, and exact-impact status; malformed or blank object IDs are rejected.
- Source-independence precision/recall and false-independence rate for gold-known pairs, plus a separate unknown-lineage promotion rate; UNKNOWN is never forced into the dependent gold class.
- Paired cost per independently verified correct decision, with a 25% reduction gate that requires identical explicit task-ID sets, identical SHA-256 budget-profile commitments and task-level non-regression: the candidate must retain every baseline task independently verified correct.
- Paired oracle-evidence decomposition: micro evidence precision/recall, relation accuracy under retrieved evidence, relation accuracy under exact gold evidence, and the resulting oracle-evidence accuracy gain.
- Per-layer artifact integrity scorecards for RAW_CAPTURE and NORMALIZED_TEXT: candidate-presented bytes are hex-decoded and SHA-256 recomputed; false acceptance, mutation detection, clean precision and clean recall are reported separately.
- Gold artifact SHA-256 values live in the externally pinned dataset manifest. Candidate observations can never supply or redefine their own expected digest; every observation must match one frozen gold case/task/layer.

Call each scorecard's `validate()` method after deserialization and before interpreting its metrics.

The current reference suite contains 61 deterministic unit tests (23 kernel, 24 metric, 14 run/scoring), including gold-manifest isolation, unknown-manifest-key rejection, deserialized empty-span, arbitrary non-UTF8 raw-byte and evaluator-scorecard integrity controls.

## Run

```sh
cargo fmt --manifest-path research/rer-bench-core/Cargo.toml -- --check
cargo test --locked --manifest-path research/rer-bench-core/Cargo.toml --all-targets
cargo clippy --locked --manifest-path research/rer-bench-core/Cargo.toml --all-targets -- -D warnings
```

## Versioned run input and local scorer

- Input contract: `schemas/rer-bench-run-v0.2.schema.json` (v0.1 is deprecated because candidates could supply their own gold labels).
- Rust runtime validation additionally recomputes the dataset-manifest and budget-profile SHA-256 commitments, checks that the manifest task IDs match the run task IDs, rejects duplicate/out-of-dataset observations, and rejects unrecognized JSON fields.
- A self-hash inside the run file proves internal consistency only. The CLI requires the dataset-manifest SHA-256 to be supplied separately from a benchmark-owner-controlled lock/release configuration; the output records whether the manifest was only self-consistent or externally pinned. The frozen manifest includes gold artifact digests; integrity observations carry only case/task/layer IDs and hex-encoded submitted bytes.
- Candidate runs identify the agent/model/harness and its resource-budget profile. Paired baseline/cost totals and verified-correct task IDs are not accepted from candidate JSON; they require a separately trusted evaluator-side receipt.
- Every scored observation references a task in the frozen dataset manifest. A run may include any subset of tracks, but at least one track must be present. Evidence-order observations must contain identical unique evidence sets in different presentation orders.
- The CLI reads local JSON only; it does not execute an agent, access the network, or certify cost/performance claims.
- A complete synthetic input covering the scorer tracks is provided at `examples/rer-bench-run-synthetic-v0.2.json`; its data and budget commitments are verified by the Rust test suite.

Example:

```sh
cargo run --locked --manifest-path research/rer-bench-core/Cargo.toml --bin score -- \
  --dataset-manifest-sha256 <trusted-64-char-digest> \
  run-input.json > score-artifact.json
```

The score artifact contains the exact input SHA-256, a report SHA-256 over compact serialized report bytes, the declared candidate/model/harness/budget identity, per-track metrics, and an explicit dataset-manifest trust state. Only the externally pinned path is suitable for a benchmark result; self-consistent-only programmatic evaluation is a local diagnostic. This is a deterministic scoring receipt, not a scientific correctness or external benchmark certification.
The nested Cargo workspace fence is deliberate: this crate must not inherit the monorepo's large root workspace or its package-discovery rules.

## Qualification boundary

The tests are deterministic contract tests, not a benchmark run against Symthaea or an external agent. They do not establish open-world natural-language entailment, authentic source provenance, global evidence completeness, independent scientific truth, prospective discovery, or competitive superiority. The crate is evaluator/reference infrastructure and must itself receive exact-head CI qualification and independent review.
