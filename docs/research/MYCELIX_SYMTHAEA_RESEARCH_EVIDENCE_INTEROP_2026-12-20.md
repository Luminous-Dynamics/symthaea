# Mycelix ↔ Symthaea Research Evidence Interoperability Contract v0.1

**Snapshot:** 2026-12-20  
**Status:** Interface analysis and conformance proposal. This is not a production adapter or an assertion that the repositories already complete a round-trip.

## Executive decision

Do not directly serialize a Symthaea SourceExtractionRecord as a ResearchState evidence row. The source record is report-local and contains a SHA-256 digest for the raw HTTP response and a separate SHA-256 digest for parser-derived normalized text. Its claim spans address the normalized text derivative.

Mycelix DeSci's current EvidenceArtifact has an ArtifactId, ContentHash, media type, locator, license and availability. ContentHash::digest() uses BLAKE3. ResearchState v0.1 requires artifact_sha256, which is SHA-256. The BLAKE3 ContentHash must never be copied into artifact_sha256.

The safe integration is a read-only projection over Mycelix-owned custody, event history and source-map evidence. If any required binding is missing, the evidence remains unresolved/unclassified; the adapter must not manufacture a durable artifact reference or a raw-source quote span.

## 1. Existing representations

### Symthaea WebResearch report

src/web_research/types.rs defines a report-local SourceExtractionRecord containing:
- report-local source_record_id;
- joined acquisition_attempt_id, query/source ranks and query;
- requested and final URLs;
- raw_response_sha256 and raw response byte count;
- normalized body text and its separate normalized_body_text_sha256;
- extractor version, parse disposition, source metadata, and claim spans.

ExtractedClaim.byte_start/byte_end resolve against normalized_body_text. They are not offsets into the raw HTTP response. The source record intentionally does not claim durable custody or publisher authentication.

The new validate_against_receipt() function proves that the report-local record still agrees with its acquisition receipt and that the normalized text and spans are internally intact. It does not provide the original response bytes or a durable artifact object.

### Mycelix DeSci artifact

mycelix-desci/src/core/src/scientific_events.rs defines:
- EvidenceArtifact { id, content_hash, media_type, locator, license, availability };
- ContentHash([u8; 32]);
- ContentHash::digest(bytes) using BLAKE3.

The artifact locator and availability are custody-plane fields. The artifact's BLAKE3 commitment and the WebResearch raw-response SHA-256 are different digest namespaces.

### ResearchState v0.1 evidence row

The typed public state requires:
- artifact_ref;
- artifact_sha256 (lowercase SHA-256);
- canonical_source_ref;
- published_at (RFC3339 or explicit null when unknown);
- captured_at (mandatory and distinct from publication time);
- source lineage, source role, integrity, correction and retrieval states.

The validator can verify structure, IDs, references, evidence-prefix identity, classifier binding and quote digests when exact artifact bytes are supplied. It does not authenticate the custodian, derive a SourceMap, or verify a Mycelix event chain by itself.

## 2. Digest bridge: BLAKE3 is not SHA-256

The Mycelix ContentHash is BLAKE3; the ResearchState field is explicitly SHA-256. The same 32-byte/64-hex representation does not make the algorithms interchangeable.

The bridge must establish both commitments over the exact same byte sequence:

1. Resolve the Mycelix EvidenceArtifact locator using the authorized custody resolver.
2. Verify the retrieved bytes against the Mycelix BLAKE3 ContentHash.
3. Compute SHA-256 over those exact bytes.
4. Compare that SHA-256 to Symthaea's raw_response_sha256 when the custodied object is asserted to be the same captured HTTP response.
5. Only then populate ResearchState artifact_sha256 and reference the durable Mycelix artifact ID/locator.

An alternative is for Mycelix to expose a separately verified SHA-256 digest alongside its canonical BLAKE3 commitment. It must be computed over the same exact artifact bytes and bound into the custody event. Merely copying a 64-character hex string is not a bridge.

Hard negatives:
- BLAKE3 digest placed in artifact_sha256 must fail.
- SHA-256 mismatch between the custodied bytes and acquisition receipt must fail.
- A locator that resolves to different bytes must fail even when the URL is unchanged.
- Missing bytes or unavailable custody must not be upgraded to CLEAN or CAPTURED by assertion alone.

## 3. Normalized text and source-map bridge

The Mycelix WEB-EXTRACT-001 issue defines ExtractedTextArtifactV1 and SourceMapV1. It explicitly distinguishes raw bytes, decoded text, DOM text, visible/rendered text, normalized analysis text, translated text and OCR text.

The current Symthaea claim spans point into normalized body text. They cannot be reinterpreted as offsets into the raw HTTP artifact. A source map must connect a derived-text range to the exact upstream artifact selector(s), while preserving:
- derived artifact identity and exact UTF-8 bytes;
- extraction and normalization profile/version;
- source-map identity/version;
- coordinate system and range semantics;
- mapping strength (exact contiguous, exact multi-range, DOM-derived, approximate, ambiguous, unmapped, etc.);
- source artifact and derivation/activity references.

Do not collapse byte offsets, Unicode code-point offsets, DOM offsets and rendered-text offsets into a single untyped start/end.

Until a claim span resolves through a qualified Mycelix SourceMap to the exact retained source artifact, it remains a normalized-text locator only. ResearchState claim/source quote_span must remain null and relation UNCLASSIFIED. A valid normalized-text span is not a raw artifact quote.

## 4. Safe field mapping

| Source | ResearchState destination | Rule |
|---|---|---|
| Mycelix EvidenceArtifact.id + stable locator | artifact_ref | Use the durable custody reference supplied by Mycelix; never use Symthaea source_record_id. |
| SHA-256 recomputed over custodied exact bytes | artifact_sha256 | Must match acquisition raw-response SHA-256 when claiming identical HTTP content. |
| Mycelix/HTTP capture provenance | canonical_source_ref | Preserve the canonical source URI separately from artifact locator. |
| Mycelix capture event time / verified acquisition receipt | captured_at | Must identify the actual capture assertion; never reuse publication time. |
| Source publication metadata, if established | published_at | Explicit null if unknown; do not substitute capture time. |
| Mycelix lineage snapshot | source_lineage | Unknown remains UNKNOWN; no inference of independence from distinct domains or URLs. |
| Custody digest verification + acquisition join | integrity_status | CLEAN only after exact-byte verification under the declared algorithms and profile. |
| Mycelix correction/retraction/supersession events | correction_status | Preserve the event state and temporal cutoff. |
| Mycelix custody resolution state | retrieval_state | UNATTRIBUTED / NOT_FOUND / CAPTURED according to actual outcome, not an optimistic default. |
| Mycelix SourceMap-resolved selector | classified relation quote_span | Only after exact mapping and claim-specific classifier provenance; otherwise null and UNCLASSIFIED. |

The precise Mycelix export/event API must be confirmed against the owning implementation before coding a production converter. This table states semantic responsibilities, not an existing wire schema.

## 5. Proposed bridge interface

The future adapter should receive three independently validated inputs:

1. **Acquisition/extraction record:** WebResearch report record plus its exact PageFetch receipt, validated by validate_against_receipt().
2. **Custody binding:** Mycelix artifact ID, stable locator, BLAKE3 commitment, availability, event-chain/authority reference, and an authorized resolver that can return the exact bytes or an additional verified SHA-256.
3. **Derivation/source-map binding:** Mycelix extracted-text artifact ID, extraction/normalization profile, source-map ID, mapping state and exact selector(s) back to the custodied artifact.

The adapter is a deterministic read-only projection. It may emit an evidence row only after artifact/custody binding passes. It may emit a classified claim/source relation only when the claim-specific classifier receipt and exact source-mapped quote span also pass the existing ResearchState validator. It must not create a truth adjudication or decision-usability result.

## 6. Closed-world conformance matrix

| Fixture | Expected result |
|---|---|
| Correct Mycelix BLAKE3 and recomputed SHA-256 over same bytes | Durable artifact binding accepted |
| BLAKE3 string copied into artifact_sha256 | Reject |
| Custody bytes differ from WebResearch raw-response SHA-256 | Reject |
| Same URL but different body/redirect/request profile | Distinct acquisition/custody observation |
| Missing custody locator or unavailable artifact | No durable artifact reference; unresolved |
| Normalized span maps exactly to one raw source range | Preserve exact source selector and coordinate system |
| Normalized span maps to multiple discontiguous ranges | Preserve all ranges; do not invent a contiguous span |
| Normalization creates ambiguous/many-to-one alignment | Ambiguous; do not classify as exact quote |
| Repeated claim text at multiple offsets | Preserve distinct source-local locations |
| UTF-8 multibyte boundary shifted by one byte | Reject |
| Source map points to another artifact/version | Reject |
| Publication timestamp absent | published_at: null; capture time remains separate |
| Unknown lineage | UNKNOWN; no independence credit |
| Source corrected/retracted after evidence prefix | Invalidate dependent downstream state only |
| High retrieval similarity / valid quote without classifier receipt | Relation remains UNCLASSIFIED |
| Classifier evidence-prefix or claim digest mismatch | Reject classifier receipt |

## 7. Ownership and non-goals

- Mycelix owns artifact custody, canonical artifact IDs, locators, event-chain provenance, lineage snapshot and SourceMap/derivation references.
- Symthaea owns extraction-record validation, research reasoning and candidate claim/source classification requests.
- ResearchState remains a read-only projection; its validator does not create authority.
- The independent truth adjudicator and decision-usability assessor remain separate owners.
- No second artifact store, source-trust service, truth oracle, scheduler or policy engine is introduced by this bridge.

## Acceptance gate

Before a production adapter is accepted:
- Mycelix publishes a versioned custody/source-map export contract with exact digest algorithms and coordinate semantics.
- Same-byte dual-hash tests prove BLAKE3 and SHA-256 refer to the same captured artifact.
- SourceMap mutation/normalization tests prove every classified quote selector resolves to the exact retained upstream source.
- ResearchState prefix and cross-reference validation passes on frozen real-format fixtures.
- Negative controls above fail closed.
- Exact commit, Mycelix event/custody refs, SHA-256/BLAKE3 commitments, source-map profile, toolchain and test receipts are recorded.

**Claim ceiling:** This document records a proposed interoperation contract grounded in the current repository types and issue specifications. No production Mycelix↔Symthaea evidence round-trip or custody validation is claimed.
