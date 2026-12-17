# OIRB v0.5 — Symthaea Evidence-Independence Integration

**Status:** Shared DTO and structural validation added on `research/oirb-v05-shared-epistemic-contract-20261217`.  
**Scope:** `crates/domains/symthaea-epistemic-types/src/evidence_independence.rs`.

## Purpose

Symthaea already has:
- a shared research evidence plane for declared/measured mechanism integrity and seed discipline;
- canonical E/N/M epistemic coordinates and provenance types;
- memory-projection identity and provenance references.

OIRB should extend these facilities rather than create a parallel epistemic type system. This change adds a versioned, serialization-stable DTO for the Mycelix DKG's opt-in evidence-independence assessment.

The new type is a **consumer contract**, not a cryptographic verifier and not a truth oracle.

## Profile semantics

An `EvidenceIndependenceProfile` binds its assessment to an exact `claim_digest` and uses the same serialized field names as Mycelix's schema-v1 `EvidenceIndependenceProfile::from_assessment` exporter. Its contract carries:

- `minimum_supporting_origins` and `verified_independent_origins_lower_bound` (the latter must equal the length of the canonical support-origin list);
- separately listed `canonical_supporting_origin_ids`, `canonical_refuting_origin_ids`, `canonical_mixed_origin_ids`, `canonical_contextual_origin_ids` and `canonical_unclear_origin_ids`;
- lineage coverage (`Complete`, `Partial`, `Unknown`);
- `possible_supporting_origins_upper_bound` and `upper_bound_status`;
- the decision (`Sufficient`, `Insufficient`, `Indeterminate`);
- verifier and policy profile references;
- diagnostic counts for unverified, invalid, unclear and duplicate assertions.
- one metadata-only `evidence_assertions` receipt per unique assertion: assertion ID, asserted origin, opaque evidence reference, optional lineage-proof reference, verification status, canonical origin and polarity.

Only origins classified as `Supports` contribute to the supporting-origin lower bound. Refuting evidence is retained as counterevidence. Mixed, contextual and unclear material is retained without being silently promoted to support.

A `Sufficient` result means only that the configured count of distinct, verifier-approved supporting origins has been met. It does not establish that the proposition is true, that its sources are independent in every causal sense, or that counterevidence has been resolved.

An `Insufficient` result is valid only when the upper bound has been authenticated and is strictly below the policy threshold. Unverified or invalid upper bounds must be represented with no usable numeric cap.

## Separation of concerns

The profile deliberately keeps several axes separate:

1. **Empirical evidence:** what observations or artifacts bear on the proposition, and in what relation?
2. **Source independence:** how many canonical supporting origins are verified under the configured lineage policy?
3. **Normative authority:** who is authorized to publish, access, disclose, revise or act?
4. **Memory materiality:** how durable is the representation?
5. **Cognitive/process state:** what were the processing conditions of the agent that produced an assessment?

E/N/M remains a useful coordinate system, but no scalar combination of empirical verifiability, network consensus and memory durability should be treated as empirical truth. A network's agreement is a social fact, not by itself evidence that a proposition is true. Internal Phi/coherence/attention metrics can describe the assessor's process; they must not increase the evidential support of an external claim.

## Mycelix integration boundary

Mycelix's `dkg::independence` module is the authority for producing this profile. Its `EvidenceIndependenceProfile::from_assessment` converter emits the version-1 field names and rejects threshold, lower-bound and upper-bound inconsistencies. The configured `OriginVerifier` must authenticate:
- the exact claim digest;
- evidence-to-claim binding;
- origin/derivation lineage and canonicalization;
- evidence polarity;
- any upper-bound proof.

Symthaea should not trust a profile merely because it deserializes or passes `validate()`. The receiving adapter must authenticate the profile receipt, verifier identity/version, policy identity/version, revocation state and exact claim binding. The converter is a format adapter, not a signature or authenticity layer. Structural validation checks the receipt-to-origin-set relationship and reconciles unverified/invalid/unclear assertion counts. It still does not authenticate the references or verifier cryptographically.

## Cognitive memory integration

The profile should be stored **beside** the proposition and its memory projections, not collapsed into the proposition text or a generic confidence scalar.

A future versioned memory integration should link:
- claim digest / canonical proposition identity;
- evidence profile reference and profile digest;
- canonical supporting and counterevidence origins;
- source-lineage frontier;
- verifier and policy version;
- state-transition ID;
- derived memories, plans and decisions that depend on the claim.

The existing `MemoryProvenance.provenance_family` can help group related projections, but it is not yet rich enough to express all dependency types (publisher, author, dataset, measurement, lab, model, funding, transformation, translation and synthesis). Do not overload one string field to pretend that it does. A typed dependency graph should be a separately versioned schema migration.

## Selective revalidation

When an origin is corrected, invalidated or revoked:

1. identify claim profiles that cite the affected origin;
2. traverse derivation dependencies to memories, forecasts, plans and decisions;
3. mark affected states as requiring revalidation;
4. re-evaluate them with remaining independent supporting evidence and all retained counterevidence;
5. preserve states supported by independent evidence;
6. append a correction/revalidation event rather than silently rewriting history.

A correction must not cause indiscriminate deletion of every memory that encountered the source.

## Tests in this change

The new module contains 16 Rust unit tests covering:
- JSON serialization round-trip and cross-system schema fields;
- counterevidence preservation alongside sufficient support;
- unverified/invalid bound handling and insufficiency requirements;
- threshold/lower-bound/list consistency and duplicate-origin rejection;
- per-assertion evidence-reference retention;
- verified receipts requiring origin and polarity;
- unverified receipts carrying no canonical origin or polarity;
- relation-set consistency and duplicate assertion IDs;
- empty claim digest rejection.

These are Rust unit tests in source. They must pass in the repository's pinned Nix development environment before merge. This runtime did not execute Cargo.

## Non-goals

This change does not:
- implement Mycelix cryptographic verification;
- wire the profile into the Mycelix Knowledge hApp;
- modify E/N/M weighting or existing memory schemas;
- infer truth from Phi, consensus, reputation or attestation count;
- claim consciousness, moral status or sovereign agency;
- establish SOTA performance.

## Next integration gates

1. Build the Mycelix-to-Symthaea authenticated profile adapter.
2. Add exact claim-digest and verifier/policy signature validation.
3. Add typed source-dependency edges and revocation semantics.
4. Add Symthaea memory transaction tests for selective revalidation and collateral preservation.
5. Add multi-agent sweettests where a common-origin cascade is corrected while independent support remains.
6. Run the shared contract tests on the exact PR head in the pinned Nix environment and publish receipts.

For the versioned Mycelix ORSE-18 typed dependency assessment consumer contract, see [ORSE18_TYPED_DEPENDENCY_CONSUMER.md](ORSE18_TYPED_DEPENDENCY_CONSUMER.md). The consumer DTO is separate from OIRB v1 and does not authenticate signatures or grant authority.
