# RER-Bench deterministic reference

**Candidate run:** `rer-bench-run-v0.3`  
**Evaluator-only manifest:** `rer-bench-dataset-v0.3`  
**Score receipt:** `rer-bench-score-v0.3`

This standalone Rust crate provides a deterministic evidence-integrity kernel, benchmark metrics and a local scoring CLI. It scores submitted candidate observations. It does not run an agent, browse the network, authenticate publishers, adjudicate scientific truth, or certify benchmark authorship.

## Security boundary

Run v0.1 is deprecated because it allowed candidate observations to carry their own gold labels. Run v0.2 moved gold annotations into the manifest but still embedded that manifest in the candidate run JSON, exposing hidden labels to the candidate. Both formats are deprecated for leaderboard claims.

v0.3 uses two physically separate files:

1. **Candidate run JSON** contains candidate/model/harness identity, dataset identity, task IDs and predictions/observed behavior only.
2. **Evaluator-only dataset manifest** contains the task manifest and all gold labels/expected impact sets/digests. This file is not supplied to the candidate.
3. **Out-of-band manifest pin** is supplied separately by the benchmark owner/operator. The scorer hashes the exact manifest file bytes and refuses a mismatch.

The candidate run does not contain gold labels, gold evidence sets, expected correction impacts, expected artifact hashes, or even the manifest digest. The evaluator reads the separate manifest, verifies its exact-byte SHA-256 against the trusted external pin, and validates the candidate's dataset identity and task set against it.

The runtime independently enforces the manifest key allowlist and required metadata. It requires one-to-one gold/candidate observation coverage. Missing, extra, duplicate, or wrong-task observations fail closed. Unknown JSON fields fail closed.

Use:
- `schemas/rer-bench-run-v0.3.schema.json` for candidate submissions.
- `schemas/rer-bench-dataset-v0.3.schema.json` for evaluator-only gold manifests.
- `examples/rer-bench-run-synthetic-v0.3.json` for a gold-free candidate run.
- `examples/rer-bench-dataset-synthetic-v0.3.json` for its separate synthetic gold manifest.

The v0.1 and v0.2 schemas/fixtures are historical only and not accepted by the v0.3 runtime.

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
- Evidence-order judgment flips, using evaluator-owned gold pairs with the same unique evidence set in different presentation orders.
- Correction/retraction invalidation precision/recall, excess invalidation, preservation rate and exact-impact status.
- Source-lineage precision/recall and false-independence rate, with UNKNOWN promotion measured separately.
- Oracle-evidence decomposition separating evidence retrieval from relation interpretation.
- Separate `RAW_CAPTURE` and `NORMALIZED_TEXT` integrity metrics. Candidate bytes are hex-decoded and SHA-256 is recomputed against evaluator-only gold digests.
- A paired cost-efficiency comparator exists as a lower-level evaluator primitive. It is not a candidate-submitted run track. A cost leaderboard requires independent harness attestations for both systems, exact paired task IDs, complete cost and verified-correct outcomes.

## Local scoring CLI

Pass the candidate run, evaluator-only manifest and an out-of-band digest published/pinned by the benchmark owner:

```sh
cargo run --locked --manifest-path research/rer-bench-core/Cargo.toml --bin score -- \
  --dataset-manifest research/rer-bench-core/examples/rer-bench-dataset-synthetic-v0.3.json \
  --dataset-manifest-sha256 <trusted-64-character-sha256> \
  research/rer-bench-core/examples/rer-bench-run-synthetic-v0.3.json
```

The digest must come from a reviewed benchmark release/lock configuration. Computing a digest for a file supplied by a candidate is not a trust anchor. The scorer verifies the exact manifest bytes, validates the dataset identity/task set, and emits an input/report digest receipt containing the externally pinned manifest SHA-256.

The CLI is local and deterministic. It does not execute candidate agents or access the network.

## Local qualification

```sh
cargo fmt --manifest-path research/rer-bench-core/Cargo.toml -- --check
cargo test --locked --manifest-path research/rer-bench-core/Cargo.toml --all-targets
cargo clippy --locked --manifest-path research/rer-bench-core/Cargo.toml --all-targets -- -D warnings
```

**Current deterministic unit-test inventory:** 63 tests (23 kernel, 24 metrics, 16 run/scoring API). These are evaluator contract tests, not measured candidate performance or an external benchmark result.

## External comparison strategy

RER-Bench complements rather than replaces Terminal-Bench-Science, LifeSciBench, SCI-AGENT-EXAM, FIRE-Bench and Taste-Bench. Those suites measure different estimands: executable workflows, expert artifact reasoning, scientific rediscovery and long-horizon research decisions. Pin their releases and harnesses; never compare moving task sets or incompatible headline percentages.

The initial differentiation is evidence-to-decision reliability: source-byte integrity, relation correctness, source lineage, correction/retraction recovery, temporal replay and decision-scoped usability. A “better than SOTA” claim requires matched baselines, pinned tasks, identical resource budgets, independent adjudication and reproducible external results.

## Claim ceiling

No production ResearchState adapter, Mycelix custody integration, semantic entailment capability, authenticated truth authority, external benchmark score, cost superiority, or universal SOTA result is claimed by this crate.
