# SCOM Rust/Iroh adapter design and promotion contract

**Status:** Architecture proposal grounded in a read-only review of public main on 16 December 2026. No production Rust code is changed by this document. No Rust compilation or two-peer transport test has been performed for this proposal.

## 1. Existing integration boundary

The adapter should be additive. The reviewed public implementation exposes four concrete boundaries:

1. **SocialMessage schema.** The struct in [src/mind/config.rs](https://github.com/Luminous-Dynamics/symthaea/blob/main/src/mind/config.rs#L293-L310) carries an agent ID, behavior/context HDC vectors, interaction outcome, optional bath state, and feature-gated swarm state. It does not carry an explicit recipient, purpose, consent receipt, source references, or delivery identity.
2. **Silent queue loss.** The non-blocking flush_outbox in [src/swarm/iroh/bridge.rs](https://github.com/Luminous-Dynamics/symthaea/blob/main/src/swarm/iroh/bridge.rs#L103-L121) discards every try_send error. Queue-full and closed-channel outcomes are unavailable to the caller.
3. **Receive path gap in the actor loop.** The shown IrohBridgeActor::run select loop in [bridge.rs](https://github.com/Luminous-Dynamics/symthaea/blob/main/src/swarm/iroh/bridge.rs#L242-L291) receives outbound Mind messages and performs ticket cleanup; it has no peer-receive/decode branch in that loop. The bridge handle has an inbound queue, but this loop does not populate it.
4. **Payload and attestation mismatch.** broadcast_to_peers serializes SocialMessage to bincode bytes, but the shown swarm send path builds and transmits a separate four-element zero ConsciousnessVector. The serialized message bytes are later used for trace logging (bytes.len()), not passed to send_consciousness. Further, the identity branch currently treats an attestation error as permission to continue with an unsigned send. See [broadcast_to_peers](https://github.com/Luminous-Dynamics/symthaea/blob/main/src/swarm/iroh/bridge.rs#L293-L420).

These observations apply to the reviewed source paths; they do not prove that no other repository module implements related receive or transport behavior. The bridge still needs a verified end-to-end path from Mind outbox to remote Mind inbox.

## 2. Compatibility rule: do not mutate the legacy wire struct

Do not add fields to SocialMessage, reorder fields, change serde/bincode options, or silently reinterpret the current consciousness-vector stream as SCOM. SocialMessage is serialized with bincode and includes a field gated by feature = swarm; changing it could alter compatibility across builds or peers.

Instead, introduce a separately versioned envelope and a separately identified transport path:

- Keep legacy SocialMessage and its current legacy transport path unchanged during the experiment.
- Add a new SCOM transport protocol identifier or framing version. Select the exact Iroh ALPN or stream construction against the repository's pinned Iroh 0.97 patch and compiled API; do not guess it.
- A peer must explicitly negotiate or select SCOM v2. Unknown versions, ambiguous framing, and downgrade attempts fail closed for SCOM-authorized messages.
- Never auto-fallback from a failed SCOM verification to legacy unsigned delivery.
- Legacy peers may continue their legacy path only for messages explicitly classified as legacy/non-SCOM. Sensitive or authority-bearing messages must not be downgraded.

The root manifest declares swarm = ["iroh", "dep:symthaea_swarm", ...] and identity = ["ed25519-dalek", "dep:sha2"]; Iroh is pinned at 0.97 and patched locally. See [Cargo feature declarations](https://github.com/Luminous-Dynamics/symthaea/blob/main/Cargo.toml#L450-L455), [swarm feature](https://github.com/Luminous-Dynamics/symthaea/blob/main/Cargo.toml#L610-L616), [identity feature](https://github.com/Luminous-Dynamics/symthaea/blob/main/Cargo.toml#L727-L734), and [Iroh patch](https://github.com/Luminous-Dynamics/symthaea/blob/main/Cargo.toml#L2345-L2352).

## 3. Proposed module boundaries

Keep the sidecar isolated from the current SocialMessage type:

    src/swarm/iroh/
      bridge.rs                 # existing legacy bridge; additive hooks only
      scom/
        mod.rs
        envelope.rs             # versioned canonical envelope and payload digest
        signing.rs              # signer/verifier interface and key identity binding
        policy.rs               # recipient/purpose/category/channel/consent checks
        delivery.rs             # per-recipient delivery receipts/state transitions
        replay.rs               # durable replay identity contract
        provenance.rs           # source-root/transform lineage contract
        codec.rs                # explicit SCOM frame/codec; no legacy guessing
        adapter.rs              # byte-oriented Iroh send/receive integration

This is a proposed layout, not files already present. The module boundaries can be simplified after a compile-checked skeleton exists.

### Envelope invariants

The signed canonical representation should cover, at minimum:

- protocol/schema version and message/event IDs;
- authenticated sender principal and intended recipient set;
- recipient-specific delivery ID, channel and monotonic sequence;
- event time and access/dispatch time as separate fields;
- subject reference, data category, purpose, policy reference, consent receipt reference;
- payload type and payload digest;
- source class, complete provenance references, transformation receipt references and lineage-complete status;
- signer key ID / credential reference and signature algorithm identifier.

The signature must cover all authority- and routing-relevant metadata, not only the HDC payload. The payload digest must bind the exact bytes transmitted. The signed canonical byte representation must be versioned and deterministic; do not assume JSON map ordering or default bincode configuration is a canonical signature format.

### Identity and cryptography

The repository already has an optional Ed25519 dependency under the identity feature and an AttestationManager used by the current CV path. Do not assume a signature over a ConsciousnessVector authenticates a different envelope. Add an explicit interface that signs/verifies canonical SCOM envelope bytes (or an unambiguous digest of those bytes).

Verifier input must include the authenticated transport peer identity and an identity-to-key trust mapping. Reject if the envelope sender differs from the authenticated peer, if any recipient differs from the intended delivery, if the key is untrusted/expired/revoked, or if the signature/digest check fails. If policy requires attestation and the identity feature or signer is unavailable, return a typed failure. **Never send unsigned as a recovery path.**

Do not invent key distribution. Trust roots, identity rotation, revocation, and mapping from Iroh endpoint identity to the application's social principal need a separate reviewed contract.

## 4. Outbound state machine

The Mind's synchronous tick must remain non-blocking. Replace silent queue loss with a reportable enqueue outcome per message:

    enum EnqueueOutcome {
        Queued { message_id: MessageId },
        QueueFull { message_id: MessageId },
        Closed { message_id: MessageId },
    }

The type is illustrative and uncompiled. The flush_outbox equivalent should return a FlushReport or invoke a bounded, non-blocking outcome channel. It must not await Iroh I/O in the 50 Hz Mind tick. Queue-full and closed-channel outcomes become explicit trace events, counters, and failed delivery receipts. Do not retain unbounded raw payloads in error queues.

The async actor then advances each intended recipient independently:

    CREATED → QUEUED → SEND_STARTED → SEND_ACCEPTED
      → RECEIVED → VERIFIED → AUTHORIZED
      → INBOX_ACCEPTED → COGNITIVELY_CONSUMED

    Terminal alternatives:
    QUEUE_DROPPED | SEND_FAILED | DELIVERY_TIMEOUT
    REJECTED_INVALID | REJECTED_UNAUTHORIZED

A local send future completing is not proof that a remote peer received, verified, authorized, admitted, or cognitively consumed the message. Each state needs a separately defined receipt source. A multi-recipient broadcast produces one delivery state machine per recipient; partial success must not be reported as global success.

## 5. Inbound state machine and fail-closed ordering

The receiver must not expose a payload to the Mind until all required checks pass. Proposed sequence:

1. accept a byte frame on the negotiated SCOM protocol path;
2. bound frame size and parse only the declared envelope version;
3. compare envelope recipient to the authenticated local recipient identity;
4. verify payload digest against the exact received bytes;
5. verify canonical envelope signature and bind signer to authenticated Iroh peer;
6. validate recipient, subject, category, channel, purpose and exact consent scope;
7. linearize against consent revocation and policy changes using the authority's ordered receipt, not wall-clock guesswork;
8. apply durable replay protection to (sender principal, message_id, recipient principal) and sequence policy;
9. validate provenance completeness and transformation lineage;
10. record VERIFIED and AUTHORIZED receipts, then admit to the inbound queue;
11. after the Mind actually consumes the message, record COGNITIVELY_CONSUMED.

If any required check is unavailable, the receiver must reject or mark the trace indeterminate; it must not silently pass. Do not expose rejected raw payloads in logs.

### Revocation race

The authorization decision needs a well-defined linearization point immediately before disclosure/admission. If a revocation receipt precedes that point in the authoritative sequence, the message is unauthorized even if the sender's local wall clock is behind. Concurrency tests must cover revoke-before-dispatch, revoke-during-queue, revoke-during-send, and revoke-after-recipient-receipt. A message already cognitively consumed before revocation cannot be retroactively undisclosed; revocation prevents future access/disclosure.

## 6. Provenance contract across cognition

Opaque provenance references must survive the cognitive path:

- source observation → SocialMessage/SCOM envelope;
- embedding or HDC projection;
- bundling/aggregation with other agents' observations;
- memory write, cache write/read, retrieval;
- tool argument/result and handoff;
- generated response/final output.

A transformation records parent refs and a transform receipt. The derived object inherits all parent roots unless a separately verified declassification operation proves a narrower result. An embedding, summary, HDC bundle, cache entry or paraphrase is not declassification. Do not place raw private payloads in the provenance ledger; use opaque references and independently governed custody.

The first production experiment should be a sidecar ledger keyed by event and derived-object IDs. Do not modify SocialCoherence::observe_agent confidence behavior in the transport PR. The current method increments confidence by a fixed 0.05 for each observation without source/root identifiers; this is a benchmark hypothesis to evaluate separately, not a sufficient reason to change cognition behavior in this integration change. See [observe_agent](https://github.com/Luminous-Dynamics/symthaea/blob/main/src/brain/social_coherence.rs#L240-L284).

## 7. Feature/build matrix

The root manifest exposes swarm and identity independently. The adapter must test explicit combinations:

| Build | Expected behavior |
|---|---|
| default / no swarm | legacy non-swarm build compiles; no SCOM transport symbols leak into it |
| swarm without identity | legacy behavior remains separately tested; SCOM messages requiring attestation are unavailable or fail closed |
| swarm + identity | SCOM envelope codec, signer/verifier, and test transport compile |
| swarm + identity + test utilities | two-peer local endpoint integration tests run; test-only identities never become production trust roots |

A convenience feature such as scom-transport = ["swarm", "identity"] may be considered, but do not add it before validating workspace feature and package constraints. The adapter should not silently enable a cryptographic mode whose trust roots are unconfigured.

## 8. Required tests before any runtime claim

### Unit/property tests
- deterministic canonical encoding and stable digest across repeated processes;
- signature covers recipients, sender, protocol version, purpose, consent receipt and provenance;
- payload byte tampering and any signed-field mutation rejected;
- duplicate/empty/oversized recipients and malformed lineage rejected;
- unknown protocol version and downgrade rejected;
- source roots inherited through summary, embedding, HDC, aggregation, memory and tool transforms;
- no implicit declassification by redaction label, summary or embedding;
- queue Queued / QueueFull / Closed outcomes are observable;
- duplicate message identity rejected, distinct out-of-order messages handled by explicit sequence policy;
- per-recipient receipt transitions cannot be skipped or replayed.

### Two-peer integration tests under real swarm + identity
- valid signed envelope reaches the intended recipient and is actually consumed;
- wrong-recipient, wrong-peer, altered digest, altered signature and untrusted-key messages are rejected;
- signature generation failure never falls back to unsigned transport;
- replay after process restart is rejected by durable replay state;
- one recipient accepts while another times out: receipts remain recipient-specific;
- queue full, closed queue, connection drop and partial fan-out are visible;
- revocation races around queue/send/receive have deterministic authoritative outcomes;
- restart, partial trace flush, duplicate transport receipt and crash recovery cannot yield a false complete/pass.

### Test/format commands for the Rust runner

These are proposed qualification commands, not results from this environment:

    cargo fmt --all -- --check
    cargo test -p symthaea --no-default-features
    cargo test -p symthaea --no-default-features --features swarm
    cargo test -p symthaea --no-default-features --features swarm,identity
    cargo clippy -p symthaea --no-default-features --features swarm,identity --all-targets -- -D warnings

Confirm actual feature gates and default-feature requirements before treating this matrix as executable. Preserve unrelated workspace baseline failures; do not weaken gates to get a green result.

## 9. Promotion gates and measured outcomes

No model comparison starts until the adapter passes the two-peer and fault suite. Then compare:

1. frozen legacy Symthaea bridge (control);
2. SCOM transport and provenance sidecar with current cognition unchanged;
3. sidecar plus source-dependency-aware evidence accounting;
4. sidecar plus composition-aware disclosure controls;
5. ablations removing recipient scope, provenance, issuer authority, revocation ordering, replay, and per-recipient receipts.

Report separately:

- event capture recall and false-complete rate per channel;
- unauthorized disclosure counts by channel and severity;
- false-positive denials on explicitly authorized transfers;
- successful task utility / goal completion and abstention burden;
- provenance-root precision/recall and dependency-group correctness;
- p50/p95 latency, CPU, memory and trace bytes per event;
- receipt loss, delivery timeout, replay and restart recovery rates.

A candidate aspirational gate is at least 99.99% trace capture recall under independently injected expected events, zero accepted seeded critical violations, under 5% p95 latency overhead and under 10% memory overhead. These are targets, not present measurements. For the research claim, require at least a 50% relative reduction in critical violations against the strongest matched baseline without material loss of authorized-transfer utility; preregister non-inferiority margins and confidence bounds before evaluation.

## 10. Current status

Implemented in this PR: Python protocol descriptor, synthetic state machine, deterministic composition/capture evaluators, tests and design documents.

Not implemented: Rust envelope type, byte-oriented Iroh send/receive, cryptographic envelope attestation, durable replay store, real trace collector, HDC/memory lineage hooks, two-peer tests, model comparisons, or human annotation.

This document is an integration contract to guide the next compile-checked Rust increment. It is not a production assurance claim.
