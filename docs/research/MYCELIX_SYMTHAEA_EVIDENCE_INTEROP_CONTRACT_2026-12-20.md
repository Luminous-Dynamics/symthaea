# Mycelix–Symthaea Evidence Interoperability Contract

**Snapshot:** 2026-12-20  
**Status:** Design constraint for RES-BRIDGE / ResearchState projection; not a production adapter.  
**Owners:** Mycelix EPI/custody owns canonical evidence artifacts, capture and source maps; Symthaea owns investigation and research-state projection; Xenia owns cryptographic attestations where required.

## Purpose

Prevent a Symthaea projection from converting report-local extracted text into a fictitious durable evidence object. The adapter must consume the canonical artifact and derivation references supplied by Mycelix and preserve all coordinate systems and hash domains.

This is a boundary contract, not a new evidence store, claim ontology, source-family registry, scheduler, or truth authority.

## Governing invariants

1. A requested URL is not proof that content was captured.
2. An HTTP response body is not decoded text, DOM text, or normalized analysis text.
3. A normalized-text claim span is not a byte range in the raw HTTP response.
4. A content digest does not authenticate the publisher or establish truth.
5. Captured/custodied does not mean semantically supports a claim.
6. Different URLs, publishers, or domains do not automatically establish independent provenance.
7. Unknown metadata remains explicitly unknown; it is never filled from a nearby timestamp or model guess.
8. A report-local source ID is never a durable artifact reference.

## Canonical chain

The intended chain is:

```text
AcquisitionAttempt
  -> HTTP/protocol observation
  -> exact HTTP message-content artifact (Mycelix custody)
  -> decoded/parsed derivative(s)
  -> normalized extracted-text artifact
       + extraction profile
       + normalization profile
       + SourceMap
  -> Symthaea SourceExtractionRecord
  -> typed ResearchState evidence/claim projection
```

Each arrow is a separately identified derivation. The output artifact has its own digest and profile; it must not overwrite the upstream artifact or reuse its identity.

## Hash domains: do not conflate them

The current components have distinct, concrete commitments:

| Name | Algorithm / bytes | Meaning |
|---|---|---|
| Mycelix `ContentHash` | BLAKE3 over the exact artifact byte slice | Canonical content commitment carried by Mycelix DeSci `EvidenceArtifact` |
| Symthaea `raw_response_sha256` | SHA-256 over the fetched raw response bytes | Acquisition receipt check for the HTTP response body |
| Symthaea `normalized_body_text_sha256` | SHA-256 over UTF-8 bytes of normalized extracted text | Integrity of the exact text used by Symthaea's local claim spans |
| ResearchState `artifact_sha256` | SHA-256 over the bytes of the artifact identified by ResearchState `artifact_ref` | The artifact against which ResearchState quote-span coordinates resolve |

These are not interchangeable. In particular, Mycelix `ContentHash` is BLAKE3, while the Symthaea/ResearchState fields above are SHA-256. An adapter must name the algorithm and byte domain at every boundary and verify each commitment independently. Do not relabel a BLAKE3 digest as SHA-256 or compute a digest over normalized text and call it the raw-response digest.

## Artifact reference and quote-span binding

Mycelix DeSci `EvidenceArtifact` currently carries:
- `id: ArtifactId`;
- `content_hash: ContentHash`;
- `media_type`;
- `locator`;
- optional `license`;
- `availability`.

That canonical record—not a Symthaea report-local ID—is the source of durable artifact identity and custody. The exact external reference syntax for `ResearchState.artifact_ref` must be agreed with the Mycelix bridge owner; this note does not invent a URI scheme.

For a ResearchState evidence object that carries `quote_span`, `artifact_ref` and `artifact_sha256` must identify the exact derived text artifact on which the span's byte offsets are defined. The Mycelix SourceMap/derivation chain must then connect that derived artifact to the upstream captured response artifact. This prevents an offset into NFC-normalized text from being misrepresented as an offset into compressed, encoded, raw HTTP, DOM, or rendered bytes.

If the source map is missing, ambiguous, approximate where exact mapping is required, stale, or fails to resolve, the adapter must not claim an exact raw-source selector. Preserve the claim as unresolved/unmapped and keep the limitation visible.

## Timestamp semantics

- `published_at`: source publication time, only when established from source evidence. Unknown is represented as JSON `null`.
- `captured_at`: acquisition/capture time, required and separately recorded.
- Never substitute capture time for publication time.
- Corrected, updated, syndicated, or re-hosted publication time should not be inferred from crawl time or filesystem metadata.

The typed ResearchState v0.1 validator/schema now permits `published_at: null` and continues to require valid `captured_at`.

## ResearchState mapping contract

The v0.1 evidence item currently requires:
- `evidence_id`;
- `artifact_ref`;
- `artifact_sha256`;
- `canonical_source_ref`;
- `published_at`;
- `captured_at`;
- `source_lineage`;
- `source_role`;
- `integrity_status`;
- `correction_status`;
- `retrieval_state`.

Mapping rules:

| ResearchState field | Source of truth / rule |
|---|---|
| `evidence_id` | Deterministic bridge-level identity bound to the canonical evidence artifact and derivation; not a query/source rank |
| `artifact_ref` | Canonical Mycelix artifact/derived-artifact reference agreed by the bridge; never `source_record_id` |
| `artifact_sha256` | SHA-256 of the exact artifact bytes to which this ResearchState span binds (normally the normalized extracted-text derivative) |
| `canonical_source_ref` | Canonical HTTP(S) source URI from the captured observation; preserve redirects and final URI as separate acquisition facts |
| `published_at` | Established source timestamp or null |
| `captured_at` | Mycelix acquisition/capture event time; never derived from publication metadata |
| `source_lineage` | Mycelix provenance-family result; use `UNKNOWN` absent an authoritative lineage classification |
| `source_role` | Explicit Mycelix source-role classification; default `UNKNOWN` |
| `integrity_status` | Set `CLEAN` only after all relevant artifact/source-map/digest checks pass; otherwise use the appropriate explicit non-clean/unknown state |
| `correction_status` | Mycelix correction/retraction/supersession state; default `UNKNOWN` |
| `retrieval_state` | `CAPTURED` only when an exact durable artifact is available and integrity checks pass; do not equate a successful HTTP fetch with custody |

For each claim/source relation:
- Default `relation = UNCLASSIFIED`.
- Default `classifier_provenance = null`.
- Default `quote_span = null` unless a source-local span is validated against the exact derived-text artifact referenced by the evidence item.
- Do not promote based on similarity, source reputation, quote presence, confidence, or number of sources.
- A semantic relation classifier must provide claim-specific, versioned provenance bound to the exact evidence-prefix digest and claim digest before a classified relation may be emitted.
- Truth adjudication and decision usability remain separate states and must not be inferred from capture or extraction.

## Required adapter sequence

1. Receive a Mycelix canonical capture/HTTP content artifact reference and its content hash.
2. Receive the decoded/extracted derivative reference, extraction and normalization profile IDs, and SourceMap reference from Mycelix.
3. Verify the Mycelix artifact commitment using the Mycelix-defined BLAKE3 profile.
4. Verify Symthaea's `raw_response_sha256` against the exact response-body bytes when those bytes are available to the adapter.
5. Verify normalized-text SHA-256 against the exact normalized UTF-8 derivative.
6. Resolve every claim span against that derivative. Then resolve the span through the qualified SourceMap. Preserve mapping strength and origin selectors; do not pretend every derivative byte has a one-to-one upstream byte offset.
7. Emit ResearchState evidence only with a durable canonical artifact reference. Bind `artifact_sha256` to the derivative artifact used by the quote span.
8. Emit unknown lineage/role/correction/publication metadata as unknown/null, not guessed.
9. Emit claim relations UNCLASSIFIED by default, with no classifier provenance and no quote span unless the span and source map pass.
10. Produce an append-only bridge receipt recording schema/profile versions, artifact IDs, all digest algorithms/domains, source-map identity, evidence-prefix digest, adapter version, and exact output digest.

Any missing required upstream reference blocks a production-usable projection. A synthetic conformance fixture may use explicitly synthetic artifact IDs, but must not be mislabeled as production state.

## Required negative controls

- Same normalized text with different raw HTTP bytes does not collapse raw artifact identity.
- Same raw bytes decoded under different profiles yields distinct derivative identities.
- Invalid UTF-8 and normalization-profile changes invalidate stale span bindings.
- A claim span resolves against the normalized derivative but not against unrelated raw bytes.
- Missing/approximate/ambiguous SourceMap cannot be upgraded to exact source locator.
- Mycelix BLAKE3 and Symthaea SHA-256 are verified independently and cannot be substituted.
- Repeated quote text in one source retains distinct offsets and occurrence identity.
- Syndicated copies or shared-dataset sources are not independent without Mycelix lineage evidence.
- Unknown lineage remains UNKNOWN.
- Unknown publication time remains null while capture time remains populated.
- Retraction/correction invalidates dependent relations only; unrelated artifacts/claims remain intact.
- A source record with valid local digest but no durable artifact ref cannot become ResearchState production evidence.
- Quote validity alone cannot promote UNCLASSIFIED to SUPPORTS.

## Related work and ownership

- Mycelix EPI-OSINT / cross-repo programme: issue #2625.
- Mycelix WEB-CAPTURE-001: issue #2640.
- Mycelix WEB-EXTRACT-001 / SourceMap: issue #2650.
- Mycelix EPI-INTEG-001 closed-world interop fixture: issue #2637.
- Symthaea typed ResearchState v0.1: issue #14350.
- Symthaea benchmark tracks: issue #14351.
- Symthaea source-local extraction retention: PR #14407.

This note records the boundary contract and current code facts; it does not assert that the Mycelix capture, SourceMap, durable artifact custody, or cross-repository production adapter are already implemented or qualified.
