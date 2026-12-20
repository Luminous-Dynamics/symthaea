# RER-Bench deterministic reference

**Run contract:** `rer-bench-run-v0.2`  
**Score receipt:** `rer-bench-score-v0.2`

This standalone Rust crate is a deterministic kernel and scoring interface for Research Evidence Reliability Benchmark (RER-Bench). It scores submitted observations; it does not run an agent, browse the network, authenticate a publisher, adjudicate scientific truth, or certify benchmark authorship.

## Security boundary

**Run v0.1 is deprecated for benchmark claims.** Its candidate observations could include their own expected labels and impact sets, which allowed a candidate to bring its own answer key.

Run v0.2 separates three things:

1. **Gold dataset manifest.** Expected claim/source relations, source-lineage labels, exact evidence-order pairs, oracle evidence sets, correction impact sets, and artifact-integrity digests live here.
2. **Candidate observations.** Predictions and observed behavior only: predicted relations, independence claims, judgement labels for fixed order pairs, retrieved evidence, observed invalidations, and exact hex-encoded artifact bytes.
3. **External manifest pin.** The CLI requires a 64-character SHA-256 supplied out-of-band by the benchmark owner. A self-hash inside the run proves internal consistency only; it is not a trusted benchmark identity.

The Rust runtime independently validates the manifest's required metadata and key allowlist, recomputes its SHA-256, validates each gold record, and requires candidate observations to match the exact frozen case/task set. Missing, extra, duplicate, or mismatched observations fail closed. Unknown JSON fields fail closed.

The v0.1 JSON Schema is retained for historical reference only and marked deprecated. Use `schemas/rer-bench-run-v0.2.schema.json`.

## Kernel contract

- SHA-256 identity for exact normalized UTF-8 artifacts.
- UTF-8 byte-span resolution; empty, reversed, malformed and deserialized invalid spans fail closed.
- Versioned, length-prefixed, location-bound span identity.
- Claim/source relation begins `UNCLASSIFIED`. Retrieval, quote presence, similarity, reputation and authority do not imply entailment.
- A classified relation binds the exact relation label, classifier identity/version, claim digest, evidence-prefix digest and quote span.
- Independent truth adjudication is a separate receipt; the classifier cannot re-enter as adjudicator or authority.
- Decision usability is scoped to a decision, policy and evidence prefix.
- Source lineage preserves `INDEPENDENT`, `KNOWN_DEPENDENT` and `UNKNOWN` as distinct states.
- Acyclic dependency graph plus correction invalidation closure.

## Executable metric primitives

`src/metrics.rs` exposes separate scorecards rather than one trust scalar:

- Relation confusion matrix, per-class precision/recall/F1, macro-F1, false SUPPORTS promotion, promotion from UNCLASSIFIED, coverage and selective risk.
- Evidence-order judgement flips, using gold-pinned pairs that contain the same unique evidence set in different orders.
- Correction/retraction invalidation precision/recall, excess invalidation, preservation rate and exact-impact status.
- Source-lineage precision/recall and false-independence rate, with UNKNOWN promotion measured separately.
- Oracle-evidence decomposition separating evidence retrieval from relation interpretation.
- Artifact-integrity scorecards for `RAW_CAPTURE` and `NORMALIZED_TEXT`, with separate false acceptance and mutation-detection rates. Candidate bytes are hex-decoded and SHA-256 is recomputed; gold digests are manifest-owned.
- A paired cost-efficiency comparator exists as an evaluator-side primitive. It requires identical task IDs, identical full budget-profile commitments and candidate task-level non-regression. It is **not accepted in candidate run JSON**: costs and independently verified-correct task IDs require separate evaluator-owned harness attestations.

## Versioned run input and local scoring CLI

Schema: `schemas/rer-bench-run-v0.2.schema.json`

Synthetic end-to-end input: `examples/rer-bench-run-synthetic-v0.2.json`

Run:

```sh
cargo run --locked --manifest-path research/rer-bench-core/Cargo.toml --bin score -- \
  --dataset-manifest-sha256 <trusted-64-character-sha256> \
  research/rer-bench-core/examples/rer-bench-run-synthetic-v0.2.json \
  > score-artifact.json
```

The supplied digest must come from a separate, benchmark-owner-controlled lock/release configuration and match `dataset_manifest_sha256` exactly. Output includes the exact input SHA-256, score-report SHA-256, candidate/model/harness identity, budget profile, per-track scores and explicit manifest trust state.

The CLI is local and deterministic. It does not execute a candidate agent or access the network.

## Local qualification

```sh
cargo fmt --manifest-path research/rer-bench-core/Cargo.toml -- --check
cargo test --locked --manifest-path research/rer-bench-core/Cargo.toml --all-targets
cargo clippy --locked --manifest-path research/rer-bench-core/Cargo.toml --all-targets -- -D warnings
```

**Current unit-test inventory:** 61 deterministic tests (23 kernel, 24 metrics, 14 run/scoring API). These are reference/evaluator contract tests, not measured candidate performance or external benchmark results.

## External comparison strategy

RER-Bench complements rather than replaces Terminal-Bench-Science, LifeSciBench, SCI-AGENT-EXAM, FIRE-Bench and Taste-Bench. Those suites measure different estimands: executable workflows, expert artifact reasoning, scientific rediscovery and long-horizon research decisions. Pin their releases and harnesses; never compare moving task sets or incompatible headline percentages.

The defensible initial differentiation is evidence-to-decision reliability: source-byte integrity, relation correctness, source lineage, correction/retraction recovery, temporal replay and decision-scoped usability. A “better than SOTA” claim requires matched baselines, pinned tasks, identical resource budgets, independent adjudication and reproducible external results.

## Claim ceiling

No production ResearchState adapter, Mycelix custody integration, semantic entailment capability, authenticated truth authority, external benchmark score, cost superiority, or universal SOTA result is claimed by this crate.
