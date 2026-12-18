# Visual Awareness v0.18: byte-bounded, single-copy frame retention

Date: 2026-12-18

## Scope

This increment stacks on draft PR #14586 (source-frame provenance for delayed foveation). It tightens the memory and identity contract of the foveation source-frame store. It does not add native desktop capture, AT-SPI, OCR, VLM inference, or input automation.

## Problem

The v0.17 change retained a fixed number of four `FrameBuffer` values and also kept a separate `frame_buffer` containing the latest frame. A frame-count bound is not a meaningful memory bound across different display resolutions and channel layouts; the duplicated latest frame also held a second full pixel allocation.

For example, four 3840×2160 RGB frames contain 94,371,840 bytes of pixel payload, before allocator overhead and any duplicate latest-frame buffer. Resolution and color format vary, so counting frames does not constrain memory use.

## Change

The manager now:

1. Stores source frames once behind `Arc<FrameBuffer>`; the current-frame pointer is an identity key, not a second pixel buffer.
2. Uses a default 64 MiB retained pixel-payload budget.
3. Exposes `new_with_frame_history_budget` so experiments can set a deterministic budget without changing the serialized `FoveationConfig` contract.
4. Evicts the oldest retained source frame until the next valid frame fits.
5. Rejects a frame whose payload exceeds the entire budget; it does not let new saliency attach to an older frame by mistake.
6. Validates non-zero dimensions, supported channel counts (1 or 3), and checked `width × height × channels` length before retaining the frame.
7. Treats an identical repeated `(frame_id, timestamp_us)` with identical pixels as idempotent.
8. Treats the same identity with different dimensions, channels, or pixels as a collision: the retained source history is invalidated and no new saliency is attached until a fresh identity arrives.
9. Exposes counters for retained bytes, configured budget, evictions, oversized/malformed frames, identity collisions, and stale queued requests.

The budget counts pixel payload bytes. It does not claim to account for allocator metadata, transient crop allocations, model tensors, or in-flight inference memory. Those require separate budgets and telemetry.

## Safety and temporal semantics

- A saliency request is bound to its exact `(frame_id, timestamp_us)`.
- A frame that cannot be retained is not silently replaced by the previous frame.
- An identity collision invalidates retained source history rather than choosing one version.
- Previously queued work may still resolve only if its exact immutable source remains available; otherwise dispatch drops it and increments the stale-request counter.
- Capture consent remains separate from interaction authority. This PR adds no input capability.

The pair `(frame_id, timestamp_us)` is still a local identity, not a globally unique capture-session identity. The next capture-envelope increment should add `source_id` and `source_epoch` (or an equivalent session nonce) and carry them through saliency requests, foveation results, and evidence receipts.

## Tests authored

- Byte budget evicts the oldest source and retains no more than the configured pixel-byte limit.
- Oversized frames are not retained or used for new saliency; older queued source data remains distinct.
- Malformed pixel layouts are rejected before observation.
- Identical repeated source identities do not duplicate storage.
- Conflicting repeated identities invalidate retained history.
- Existing v0.17 stale-source tests remain, with the fixed-count assumption replaced by a byte-budget assertion.

**Execution status:** these Rust tests are authored but have not been run in this authoring environment. The exact PR-head CI is the authority for compile, rustfmt, Clippy and test status. A queued, skipped, or absent job is not a pass.

## Known limitations / next increments

1. The pending `BinaryHeap` now has a separate request-count bound (default: four times the channel depth, minimum one) and priority admission: a higher-surprise arrival can displace the lowest-priority pending item. The limit is independently configurable with `new_with_limits`; rejected/displaced work increments `pending_requests_dropped`.
2. The retained-frame byte budget does not include transient crop buffers, in-flight crops, result storage, or model activations. Each needs an independent limit and telemetry before claiming a total process-memory bound.
3. The local identity lacks capture source/session epoch. Add a typed capture envelope before joining multiple monitors, sessions, or processes.
4. The capture backend is not integrated here. Symthaea's current `WaylandCapture` in `src/swarm/rdp_capture.rs` is a synthetic stub, not a native desktop capture implementation.
5. The optional `xenia-capture` crate in the sibling `xenia-peer` repository is the preferred reuse candidate. Its `ScapCapture` uses explicit OS consent and a capacity-one sync channel for backpressure. Its Linux policy is Wayland/portal-first and explicitly excludes X11. The adapter must preserve the capture contract, handle pixel-backed and DMA-BUF frames deliberately, and not extend the lifetime of a borrowed/owned DMA-BUF descriptor beyond its valid scope.
6. AT-SPI is a separate semantic observation channel, not a replacement for pixels and not permission to inject input.

## Integration sequence

1. Qualify #14586 and this byte-budget follow-up on exact heads.
2. Design a versioned `CaptureEnvelope` with source/session identity, sequence, monotonic capture time, ingestion time, dimensions, pixel format, color space, backend/build identity, consent-session reference, and frame storage.
3. Adapt the Xenia capture abstraction behind an optional feature so Symthaea's default workspace does not accidentally pull PipeWire/scap system dependencies.
4. Feed envelope identity into `ScreenVisionBridge` and `FoveationRequest` / `FoveationResult` without losing provenance.
5. Add byte accounting for pending requests, crop buffers, and inference work; bound each independently.
6. Add AT-SPI as an independent source family with relation to the same application/window/session identities.
7. Add bitemporal event storage: when the event was observed and when it entered Symthaea's knowledge state.
8. Run deterministic ablations and report exact hardware, model version, permissions, latency, memory, and confidence intervals.

## Claim boundary

This is a source-retention correctness and memory-accounting change. It is not evidence of working Wayland capture, improved visual recognition, improved task completion, a benchmark win, or human-level computer use.
