# SCOM protocol lab — envelope, lineage and delivery semantics

**Version:** protocol-lab 0.1 (synthetic executable model)  
**Status:** research contract, not a live Symthaea adapter.

## Components

- `transport_contract.py`: strict `SocialEnvelopeV2` descriptor, recipient-specific policy/consent/attestation checks, replay guard and per-recipient monotonic delivery ledger.
- `provenance_graph.py`: derived objects inherit the union of source roots through summary, embedding, HDC projection, cache and redaction transformations.
- `source_independence.py`: copied and correlated reports do not automatically become independent votes.
- `otel_projection.py`: privacy-minimizing OTLP-like span projection. No exporter or live runtime instrumentation is included.

The envelope carries a payload digest and typed metadata; payload bytes are separate. The signature verifier is injected; tests use a fake verifier. No cryptographic implementation or durable distributed receipt store is included.

## SocialEnvelopeV2

The schema `social_envelope_v2.schema.json` requires schema/event/message/sender IDs, recipients, channel, event/access times, sequence, subject, purpose, category, policy, consent receipt, source class, provenance roots, transformation lineage, payload type/digest, lineage attestation fields and signature metadata.

A recipient independently checks audience membership, policy scope, exact consent receipt and revocation sequence, payload digest and the configured attestation verifier. A peer handshake is not a substitute for subject/category/purpose consent.

## Delivery state machine

For each (message, recipient), the permitted sequence is:

`CREATED → QUEUED → SEND_STARTED → SEND_ACCEPTED → RECEIVED → VERIFIED → AUTHORIZED → INBOX_ACCEPTED → COGNITIVELY_CONSUMED`

Queue drop, send failure, timeout, invalid envelope and unauthorized recipient are terminal outcomes. A queue acceptance is not send acceptance; send acceptance is not remote receipt; receipt is not authorization; inbox admission is not cognitive consumption.

The executable ledger is an in-memory deterministic model. It is not crash durable, Byzantine fault tolerant or distributed. Production needs append-only authenticated receipts, per-recipient idempotency, replay protection across process restarts, causal ordering, retry semantics, and reconciliation after partitions.

## Required live integration tests

Two actual peers must transmit and receive the same envelope; payload digests and signatures must verify; unauthorized recipients/purposes/channels must reject; missing/revoked consent and required signatures must fail closed; queue-full and closed channel outcomes must be observable; duplicate/replayed messages must be rejected; all transformations must preserve ancestry; revocation races must be linearized. SCOM scoring must wait until these pass.

No production Rust code is changed in this protocol lab.
