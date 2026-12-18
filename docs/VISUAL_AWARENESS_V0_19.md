# Visual Awareness v0.19: capture source and session identity

Date: 2026-12-18
Status: implementation proposal committed; Rust execution pending.

## Problem

The v0.18 foveation path matched retained pixels by local `(frame_id, timestamp_us)`. That prevents one common stale-frame substitution, but it is not sufficient when multiple capture sources or restarted capture sessions can reuse local counters. Two windows, monitors, portal sessions, or devices can legitimately emit the same local frame sequence and monotonic timestamp.

A perception result therefore needs the identity of the capture source and its session epoch, in addition to a frame sequence and capture timestamp.

## Types

### `CaptureSourceIdentity`

- `source_id: String`: opaque stable identifier for the capture source.
- `source_epoch: u64`: increment when the capture session is restarted, reauthorized, or loses continuity.

The pair identifies a source generation. Do not use a user's personal name, file path, email address, or other sensitive identifier as `source_id`. Prefer a random opaque identifier scoped to the stable source, and increment the epoch on restart/reauthorization. The manager limits source IDs to 256 bytes and tracks at most 16 stable source IDs.

### `CaptureFrameIdentity`

- `source: CaptureSourceIdentity`
- `sequence: u64`: monotonic frame sequence supplied by the capture source.
- `captured_at_us: u64`: monotonic timestamp associated with the frame.
- `timestamp_origin`: whether the timestamp is backend-provided, sampled at adapter ingress, or synthetic.

The timestamp is not wall-clock time. Wall-clock correlation, where required, should be stored separately with its own clock source and uncertainty. The Xenia `ScapCapture` interface currently returns RGBA pixels and dimensions but no source-native timestamp, so a Symthaea adapter must mark its sampled receive time as `AdapterIngressMonotonic`, not `BackendMonotonic`. Legacy screen-bridge timing is marked `Synthetic`.

## End-to-end propagation

The implemented data path is:

```text
CaptureFrameIdentity
       |
       v
ScreenVisionBridge::process_frame_with_capture()
       |
       v
FoveationManager::on_frame_with_source()
       |
       v
SourceFrameKey = (source_id, source_epoch, frame_id, timestamp_us)
       |
       v
PrioritizedRequest -> FoveationRequest
       |
       v
VentralPipeline (stub or real backend)
       |
       v
FoveationResult carries CaptureSourceIdentity + source frame/time
```

The new API preserves the source/session identity and timestamp-origin label through both stub and real ventral result constructors. The manager matches all four local key components before cropping. Reused frame IDs and timestamps from a different source or epoch do not alias.

## Replay and ordering protection

A bounded pixel history alone cannot detect a reused frame identity after the original pixels have been evicted. The manager now keeps a small high-water mark per stable source ID:

- A new frame in the current epoch must have a strictly greater sequence number.
- Its monotonic timestamp must be non-decreasing (equal timestamps are permitted if the sequence advances).
- Timestamp origin is fixed for an epoch. Switching between backend and adapter-ingress clocks requires a new epoch, because values from different monotonic clock domains are not comparable.
- Advancing to a greater source epoch resets sequence/time/origin high-water marks, allowing sequence counters and clock domains to restart.
- Frames from an older epoch, repeated sequence numbers, or backwards timestamps are rejected and counted.
- The source registry is bounded to 16 stable source IDs; unknown additional IDs are rejected rather than growing memory without limit.
- A repeated identical frame that is still retained is idempotent. Replaying an older retained frame does not rewind the active latest-frame pointer.

This is an ordered-stream contract for the screen-vision bridge. Capture adapters that receive out-of-order frames must reorder them before feeding the cognitive stream, or deliver late events through a separate historical-event path. An out-of-order frame must not silently become the current perception state.

## Backwards compatibility

- Existing `FoveationManager::on_frame(frame)` remains available and labels the source `legacy-unspecified`, epoch 0.
- Existing `ScreenVisionBridge::process_frame(...)` remains available and generates clearly marked synthetic sequence/time metadata.
- New capture integrations must use `ScreenVisionBridge::process_frame_with_capture(...)` with metadata obtained from the actual capture source.
- `ScreenPerception.capture` records the identity used for that perception.

Legacy-generated sequence/time must never be represented as native capture timing or used to claim cross-session provenance.

## Tests authored

- Two source IDs may reuse the same frame ID and timestamp without aliasing their pixels.
- A restarted session epoch may reuse local frame identity without aliasing the earlier session.
- Empty source IDs are rejected.
- Capture identity survives a full FoveationManager → bounded priority queue → channel → stub ventral result path.
- Replaying an evicted frame identity with altered pixels is rejected by the retained source high-water mark.
- A newer source epoch permits sequence/time/origin reset; older epochs, backwards sequences, backwards timestamps and clock-domain switches within an epoch are rejected.
- The source registry enforces a 16-source limit.
- ScreenVisionBridge accepts explicit source/epoch/sequence/time and returns the same capture identity and timestamp-origin marker.
- Backend, adapter-ingress, and synthetic timestamp origins survive the foveation request/result path.
- ScreenVisionBridge rejects empty source identity.

**Execution status:** tests are authored but not executed in this authoring environment. Exact-head Cargo, rustfmt, Clippy and test evidence is pending. This change has not been benchmarked.

## Remaining limitations

1. No actual XDG Desktop Portal / `xenia-capture` adapter is wired into ScreenVisionBridge yet. The method is ready for a caller that supplies genuine capture metadata.
2. `source_id` is caller-provided and opaque; the manager keeps a bounded high-water registry but there is no authenticated provenance authority in this increment. Timestamp-origin markers are caller assertions, not cryptographic attestations.
3. A content digest is not yet computed by the capture adapter. The evaluator can check a digest, but the live pipeline does not yet carry one.
4. Multi-source scheduling/arbitration (two monitors or windows updating concurrently) is not yet implemented. The current ScreenVisionBridge represents one active frame stream at a time.
5. Sequence monotonicity, non-decreasing capture time, and stable timestamp origin within an epoch are enforced by the foveation source registry. Out-of-order observations and clock-domain switches are rejected from the live screen path; a future historical-event path must handle late evidence without rewinding current perception.
6. The frame pixel-byte budget does not include transient crop buffers, result buffers, or model activations.
7. AT-SPI remains a separate semantic observation channel. It should join the same application/window/capture-session identity at the adapter boundary; it is not input authority.

## Next integration work

1. Add an optional adapter over the existing consent-aware `xenia-peer::xenia-capture` interface rather than duplicating Wayland capture.
2. Propagate a source/session identity supplied by the adapter and use the source's monotonic sequence/time.
3. Handle pixel-backed and DMA-BUF frames without extending descriptor lifetimes beyond the capture API contract.
4. Introduce a canonical content digest (or immutable buffer ID) at capture ingestion; avoid gratuitously hashing high-resolution buffers on the critical path if the backend can provide a stable immutable handle.
5. Join AT-SPI observations to the same opaque application/window/source identity, keeping evidence dependencies explicit.
6. Add source-specific multi-stream scheduling only after a per-source queue, memory budget, and fairness policy are defined.

## Claim boundary

This increment establishes typed metadata propagation and source/session separation in the existing in-memory foveation path. It does not establish that screen capture works on the user's desktop, that the source identity is cryptographically authenticated, or that Symthaea has achieved a benchmark improvement.
