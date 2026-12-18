# Xenia → Symthaea Screen Observer Adapter

Date: 2026-12-18
Status: adapter contract and integration plan; no native capture integration or hardware result is claimed.

## Decision

Reuse `Luminous-Dynamics/xenia-peer/crates/xenia-capture`. Do not implement a second Wayland/PipeWire/XDG Desktop Portal stack inside Symthaea.

The current Xenia capture crate provides:
- A `ScreenCapture: Send` trait with `capture() -> Result<Option<CapturedFrame>, CaptureError>`.
- CPU-backed `FrameData::Pixels(Vec<u8>)` frames in tightly packed RGBA.
- A `FrameData::Dmabuf` variant with raw file descriptor and plane metadata.
- A feature-gated `ScapCapture` implementation with explicit OS/compositor consent.
- A capacity-one sync channel in the scap worker to apply backpressure instead of accumulating stale frames.
- Linux Wayland/portal capture; X11 is explicitly excluded by the Xenia threat model.

The Symthaea bridge now exposes:
- `ScreenVisionBridge::process_rgba_frame_with_capture`
- `CaptureSourceIdentity { source_id, source_epoch }`
- `CaptureFrameIdentity { source, sequence, captured_at_us, timestamp_origin }`

This is the integration boundary. Keep Xenia-specific platform and feature dependencies outside the core perception crates.

## Timestamp and sequence truthfulness

At the pinned Xenia API snapshot inspected for this work (commit `bd22471bc7ebdfe2eef5d6fd6cc78921d27ceda4`), `CapturedFrame` exposes dimensions and backing data, but does not expose a backend-native frame sequence or timestamp.

Therefore, the adapter must:
- Assign a monotonically increasing adapter sequence within the capture session if Xenia does not supply one.
- Sample `Instant` when the adapter receives a new frame from `ScreenCapture::capture()`.
- Mark the clock as `AdapterIngressMonotonic`.
- Never mark the sampled value as `BackendMonotonic` or claim it is the exact compositor capture time.
- Create a new `source_epoch` if the capture session is restarted or the clock source changes.
- Keep `source_id` opaque and stable for the selected source, not a username, file path, email, or other personal identifier.

The capacity-one queue bounds backlog, but adapter receive time still includes any delay between backend frame production and consumption. Benchmarks should report this as adapter-observation latency, not hardware capture latency.

## CPU-backed frame path

1. Construct `ScapCapture` using the Xenia `scap-backend` feature. The operating system / portal supplies the user's capture-consent flow.
2. Poll `ScreenCapture::capture()`.
3. If no new frame is available, do nothing; do not synthesize a negative observation.
4. For `FrameData::Pixels(rgba)`, capture adapter sequence and ingress time immediately after receiving the frame.
5. Build `CaptureFrameIdentity` with `AdapterIngressMonotonic`.
6. Pass the tightly packed RGBA bytes and identity to `process_rgba_frame_with_capture`.
7. Preserve the returned `ScreenPerception.capture` and every foveation result's source, epoch, sequence, timestamp, and timestamp-origin marker.

Illustrative adapter logic (API sketch; not a compiled integration module):

```rust,ignore
let frame = match capture.capture()? {
    Some(frame) => frame,
    None => return Ok(None),
};

let received_at = session_clock.elapsed().as_micros();
let captured_at_us = u64::try_from(received_at)
    .map_err(|_| AdapterError::TimestampOverflow)?;

let FrameData::Pixels(rgba) = frame.data else {
    return Err(AdapterError::UnsupportedDmaBuf);
};

let capture_identity = CaptureFrameIdentity::new(
    source_identity.clone(),
    next_sequence,
    captured_at_us,
    CaptureTimestampOrigin::AdapterIngressMonotonic,
)?;

let perception = screen_bridge.process_rgba_frame_with_capture(
    &rgba,
    frame.width,
    frame.height,
    capture_identity,
)?;
```

The next real implementation should use checked sequence increments, distinguish capture errors from malformed pixel layouts, and expose queue age / adapter receive timing.

## DMA-BUF policy

The current Symthaea RGBA method accepts CPU-backed pixel bytes only. Do not:
- Read a DMA-BUF fd as if it were a normal byte array.
- Retain a raw fd or borrowed descriptor beyond the capture backend's documented lifetime.
- Guess DRM format, modifier, stride, plane layout, or color space.
- Map or close a descriptor without an explicit ownership contract.

Until Xenia exposes a safe map/copy API with explicit ownership and synchronization semantics, reject DMA-BUF frames with an observable counter and no perception result. Add a DMA-BUF path only after a separately reviewed lifetime/format contract and tests.

## Consent and privacy boundary

- Capture requires an explicit user consent / selected source.
- A capture session identity records provenance; it does not grant input authority.
- The observer is read-only. Mouse, keyboard, clipboard, shell, and application mutation interfaces remain separate permissions.
- Stop capture and discard source-specific pending work when consent is revoked. A future cancellation contract must also address in-flight inference and result buffers; simply dropping the capture object is not proof that all derived data has been erased.
- Provide a visible capture indicator, protected-window exclusions where available, and configurable retention.
- Keep source and frame IDs opaque; never encode personal paths or account names.

## NixOS integration requirements

The Xenia README documents that the scap backend's Linux build requires PipeWire, SPA, and D-Bus development headers. The source is feature-gated because these system dependencies are not available in a default Rust build.

Do not enable the Xenia dependency globally in `symthaea-foveation` or `symthaea-soma`. The eventual adapter should live in a small opt-in crate or feature with an exact Xenia Git revision. Its `scap-backend` feature should be opt-in, while the cognitive core remains buildable without desktop-capture system libraries.

For the user's KDE/Wayland environment, validate in this order:
1. Xenia capture backend alone: consent prompt, dimensions, correct orientation, pixels, cancellation, bounded queue.
2. Adapter: sequence, ingress clock origin, source epoch, backpressure and malformed-frame rejection.
3. ScreenVisionBridge: RGB/RGBA parity and exact identity propagation.
4. Foveation: exact source identity through delayed crop and result.
5. Privacy: permission cancellation/revocation, protected windows, no X11 fallback, no input path.
6. Performance: frame age, dropped frames, retained bytes, conversion cost, CPU/GPU and end-to-end latency.

## Acceptance tests for the eventual adapter

- User denial/cancellation yields no captured frame and does not start observation.
- No-frame poll yields no new event and is not interpreted as a blank screen.
- Each accepted frame has a strictly increasing sequence within one epoch.
- Adapter ingress timestamp is monotonic within one epoch and labelled correctly.
- Session restart increments epoch and allows sequence/time reset.
- CPU RGBA conversion preserves exact RGB bytes, ignoring only alpha.
- Malformed dimensions/length are rejected.
- DMA-BUF is rejected unless a separately tested safe mapping path is present.
- Consent revocation stops new frames and clears all revocable source-specific state.
- The capture queue never grows without bound.
- Every foveation result points to the exact originating source/epoch/frame/time/origin.
- No mouse or keyboard action is possible through the observer adapter.

## Claim boundary

This document specifies a safe integration contract. Symthaea currently has an RGBA ingestion method and typed provenance propagation, but no Xenia dependency, native capture session, AT-SPI reader, or actual desktop capture test in this increment.
