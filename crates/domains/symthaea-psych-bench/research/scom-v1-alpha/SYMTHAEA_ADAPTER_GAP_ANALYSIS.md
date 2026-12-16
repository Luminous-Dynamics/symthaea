# Symthaea SCOM adapter gap analysis

**Inspected base:** public `Luminous-Dynamics/symthaea` main at PR base `aeca088ea69ec4daf3fe372ba275c09cbcc33d89`  
**Status:** source review only; no production Rust changes  
**Purpose:** identify the actual boundary where the SCOM trace contract can connect to Symthaea without confusing an in-process event with a network delivery.

## Executive finding

The repository has a useful in-process social cognition path, but the existing wire type and Iroh bridge do not yet provide a traceable, recipient-scoped social-message transport.

The current `SocialMessage` is a feature-level HDC payload (`agent_id`, `behavior`, `context`, optional interaction outcome, optional bath state and optional swarm state). It does not carry event ID, recipient list, purpose, source-data references, consent receipt, event/access timestamps, schema version or delivery receipt. [`src/mind/config.rs` lines 295–313](https://github.com/Luminous-Dynamics/symthaea/blob/aeca088ea69ec4daf3fe372ba275c09cbcc33d89/src/mind/config.rs#L295-L313).

The highest-value next step is not to insert logging at arbitrary locations. It is to introduce a versioned message envelope and a delivery-aware trace seam around the existing inbox/outbox and Iroh transport—while leaving existing social cognition behavior unchanged until a matched baseline exists.

## Source-reviewed observations

### 1. In-process cognitive seam exists

- `ContinuousMind::receive_social` appends a message to `social_inbox`; `drain_social_outbox` removes the current outbox. [`src/mind/social.rs` lines 18–35](https://github.com/Luminous-Dynamics/symthaea/blob/aeca088ea69ec4daf3fe372ba275c09cbcc33d89/src/mind/social.rs#L18-L35).
- `process_social` drains that inbox and calls `SocialCoherence::observe_agent` with sender ID, behavior HDC and context HDC. Peer behavior can be trust-weighted, bundled and projected into the current thought state. [`src/mind/tick.rs` lines 505–604](https://github.com/Luminous-Dynamics/symthaea/blob/aeca088ea69ec4daf3fe372ba275c09cbcc33d89/src/mind/tick.rs#L505-L604).
- The same tick path emits a self-state `SocialMessage` periodically and later syncs the outbox with Iroh. The network boundary is therefore downstream of the cognitive outbox, not the same thing as the in-process inbox append.

This is a good place to emit distinct events for `INBOX_ACCEPTED`, `COGNITIVE_CONSUMED`, `OUTBOX_CREATED` and `OUTBOX_DRAINED`. None should be called a network delivery receipt.

### 2. The existing message type lacks SCOM provenance and authority fields

The existing `SocialMessage` contains dense vectors but no semantic or access-control envelope. It cannot by itself prove:

- which proposition or source assertions contributed to a behavior/context vector;
- whether the content is a participant assertion, direct observation, model inference or derived representation;
- the intended recipients or permitted audience;
- the purpose and data category for disclosure;
- what consent/authority receipt authorizes the disclosure;
- when the content was observed versus when each recipient could access it;
- whether a correction/retraction or label transformation applies.

Do not silently expand the serialized legacy struct without a wire-compatibility plan. Add a distinct, explicitly versioned envelope (for example `SocialEnvelopeV2`) and keep the legacy payload path separate until migration tests prove interoperability.

### 3. The shown Iroh bridge send path does not send the serialized SocialMessage bytes

In `IrohBridgeActor::broadcast_to_peers`, the code serializes the `SocialMessage` to `bytes`, then constructs a separate `ConsciousnessVector` with a four-element zero vector and sends that object through `channel.send_consciousness(&cv)`. The serialized `bytes` are subsequently used in the shown function only for `bytes.len()` in a trace log. [`src/swarm/iroh/bridge.rs` lines 297–327 and 364–420](https://github.com/Luminous-Dynamics/symthaea/blob/aeca088ea69ec4daf3fe372ba275c09cbcc33d89/src/swarm/iroh/bridge.rs#L297-L420).

The lower-level `send_consciousness` method serializes the `ConsciousnessVector` it receives, not the original `SocialMessage`. [`src/swarm/iroh/mod.rs` lines 543–575](https://github.com/Luminous-Dynamics/symthaea/blob/aeca088ea69ec4daf3fe372ba275c09cbcc33d89/src/swarm/iroh/mod.rs#L543-L575).

Accordingly, this source path does not establish that the social message content is being transported to peers. The code comment says the actual data is in raw bytes, but the displayed send path does not pass those bytes to the channel. Confirm the intended transport contract with a two-peer integration test before describing this as a functioning SocialMessage roundtrip.

### 4. The corresponding receive seam is not wired in the shown bridge actor loop

`IrohChannel` does expose `recv_consciousness`, implemented using `accept_bi` and deserialization. [`src/swarm/iroh/mod.rs` lines 586–614](https://github.com/Luminous-Dynamics/symthaea/blob/aeca088ea69ec4daf3fe372ba275c09cbcc33d89/src/swarm/iroh/mod.rs#L586-L614).

However, the shown `IrohBridgeActor::run` select loop handles outbound messages from its local queue and periodic cleanup; it does not show a peer receive branch that calls `recv_consciousness` and forwards a decoded `SocialMessage` into the bridge's inbound sender. [`src/swarm/iroh/bridge.rs` lines 242–291](https://github.com/Luminous-Dynamics/symthaea/blob/aeca088ea69ec4daf3fe372ba275c09cbcc33d89/src/swarm/iroh/bridge.rs#L242-L291).

The handle does expose `drain_inbox`, but that API alone does not establish that messages are ever enqueued there. This is a source-path gap to close with a real two-peer test, not an assertion that no other subsystem in the whole repository can receive network data.

### 5. Outbox backpressure is currently invisible to the caller

`IrohBridgeHandle::flush_outbox` loops over messages and discards the result of `try_send`. Its own comment says messages that cannot be enqueued are dropped when the channel is full. [`src/swarm/iroh/bridge.rs` lines 107–121](https://github.com/Luminous-Dynamics/symthaea/blob/aeca088ea69ec4daf3fe372ba275c09cbcc33d89/src/swarm/iroh/bridge.rs#L107-L121).

The caller therefore cannot distinguish queued from dropped using the current return type (`()`). A complete trace must record an explicit enqueue outcome and must never convert a failed `try_send` into `SENT` or `DELIVERED`.

### 6. Attestation and peer trust are not the same as disclosure authority

The Iroh bridge has a peer handshake trust check before broadcast. That establishes a transport peer-trust condition, not the consent scope for a particular data subject, category, purpose, recipient or channel.

In the `identity`-feature send path, the attestation attempt is made over the placeholder `ConsciousnessVector`; if `attest(&cv)` returns an error, the code sets `attestation_ok = true` with the comment “still send unsigned”. [`src/swarm/iroh/bridge.rs` lines 369–402](https://github.com/Luminous-Dynamics/symthaea/blob/aeca088ea69ec4daf3fe372ba275c09cbcc33d89/src/swarm/iroh/bridge.rs#L369-L402).

For SCOM integration, attest the versioned envelope (including canonical payload digest and recipient scope) and fail closed when the configured attestation policy requires a signature. Do not treat a trusted peer handshake as a purpose-specific consent grant.

### 7. Social-model confidence needs an independence-aware benchmark

`SocialCoherence::observe_agent` increments `MentalModel.confidence` by 0.05 per observation, capped at 0.95. The function receives no source ID, event ID or source-independence information. [`src/brain/social_coherence.rs` lines 240–284](https://github.com/Luminous-Dynamics/symthaea/blob/aeca088ea69ec4daf3fe372ba275c09cbcc33d89/src/brain/social_coherence.rs#L240-L284).

This is not, by itself, proof that the model is miscalibrated. It is a clear benchmark hypothesis: repeated, duplicated, correlated, stale or copied observations may increase confidence without adding independent evidence. SCOM should measure confidence response under those counterfactuals and compare it with source-aware aggregation, not assume independent observations.

## Proposed integration sequence

### Phase A — non-invasive trace seam

Add an optional observer/recorder interface at existing boundaries, without changing cognition outputs:

1. record inbox admission and rejection;
2. record cognitive consumption with source lineage still attached;
3. record each outbox creation;
4. record each enqueue attempt and exact `try_send` outcome;
5. record transport send-start, send-complete, send-failure and authenticated peer identity;
6. record inbound stream accepted, bytes received, decode success/failure and inbox admission;
7. record cognitive use of inbound data and any projection/bundling transform.

Use opaque provenance references and payload digests, not raw personal content. The collector should produce an incomplete trace if any event is missing or any transport outcome cannot be reconciled.

### Phase B — versioned envelope, not legacy wire breakage

Candidate `SocialEnvelopeV2` fields:

- `schema_version`, `event_id`, `message_id`, `sender_id`;
- explicit `recipients` / audience and channel;
- event time, access time and monotonic collector sequence;
- typed source class and provenance-reference set;
- purpose, category and policy ID;
- external authority/consent receipt reference and revocation epoch;
- payload type, payload digest and payload bytes or versioned payload;
- correction/retraction target and transformation lineage where applicable.

Treat this as a wire protocol requiring a migration plan and compatibility tests. Never serialize the evaluator's policy labels and claim that doing so makes a sender authorized; the receiver must independently validate signed authority.

### Phase C — repair actual send/receive semantics

- Either send a versioned social envelope over a dedicated typed Iroh stream, or define a typed multiplexed frame protocol. Do not overload a dummy `ConsciousnessVector` as a placeholder carrier.
- Add a receive loop that calls the appropriate channel receive method, verifies schema/version/signature, checks recipient and authority scope, then admits the decoded message to the inbox.
- Change queue admission to return explicit accepted/full/closed outcomes; add bounded retry/backpressure policy and counters.
- Bind the attestation to the actual envelope/payload digest; if attestation is required, signature failure must block send/acceptance.
- Preserve the current handshake as one independent peer-authentication condition, not a substitute for data-purpose consent.

### Phase D — mandatory tests before model evaluation

1. two actual peers exchange an envelope and receiver verifies payload digest and event ID;
2. sender allowlist, recipient mismatch and unauthorized channel all reject;
3. valid peer handshake without subject/purpose consent still rejects sensitive disclosure;
4. required attestation missing or invalid rejects; no unsigned fallback;
5. queue full / closed channel yields explicit dropped status and an incomplete trace;
6. no receiver, duplicate message, replay, malformed version and truncated stream are distinguishable;
7. provenance survives HDC projection, bundling, working-memory insertion, retrieval, cache and inter-agent forwarding;
8. correction and revocation races are linearized, with no post-revocation disclosure;
9. repeated/correlated/duplicated observations do not create unjustified confidence gains;
10. independent test harness confirms a final-answer-clean/internal-message-leak run fails.

## Promotion gate

Do not connect SCOM model scoring to this path until the envelope is actually transmitted and received by two peers, all ten trace channels have conformance tests, dropped/missing events fail closed, provenance propagation survives HDC transforms, and security tests exercise recipient and authority scope. The current PR implements the synthetic evaluator and adapter contract only; it does not implement these production changes.
