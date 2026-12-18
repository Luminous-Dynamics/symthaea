# Visual Awareness v0.17: source-frame provenance and integration map

Date: 2026-12-18

## Scope

This increment fixes a concrete provenance defect in the existing production foveation path. It does not claim to deliver native Wayland capture, a production Watch Manager, AT-SPI integration, or benchmark wins.

## Confirmed architecture in the public Symthaea checkout

The repository already contains the core visual path:

- `symthaea-vision-manifold`: patch-based HDC scene encoding, temporal prediction, and surprise maps.
- `symthaea-foveation`: dorsal surprise to ventral OCR/embedding/caption dispatch.
- `symthaea-soma::screen_vision::ScreenVisionBridge`: feeds RGB frames to the vision manifold and foveation manager.
- `src/swarm/rdp_capture.rs`: platform capture abstraction, X11 implementation behind a feature, and a Wayland type.

The Wayland implementation in `rdp_capture.rs` is currently a synthetic-gradient stub. Its comments describe the intended XDG Desktop Portal/PipeWire architecture, but `WaylandCapture::capture()` does not receive real desktop frames. Do not treat its backend name as proof of real capture.

A separate public repository, [xenia-peer](https://github.com/Luminous-Dynamics/xenia-peer), already reports a `scap`-backed screen-capture implementation exercised end-to-end on KDE Wayland, with explicit consent and session controls. It is pre-alpha and not production-audited, but it is a substantially better reuse candidate than duplicating a second portal/PipeWire stack inside Symthaea.

## Defect fixed

Before this change, `FoveationManager::on_saliency()` recorded a request's `frame_id` and `timestamp_us`, but `tick()` cropped from the *latest* `frame_buffer`. If inference was backlogged and a newer frame arrived before dispatch, the crop pixels could come from frame N+1 while the request metadata claimed frame N.

That corrupts temporal provenance and can bind semantic recognition to the wrong visual observation.

The fix:

1. Retains a bounded history of four source frames.
2. Resolves each queued request by the exact pair `(frame_id, timestamp_us)`.
3. Crops from that immutable source snapshot.
4. Drops and counts requests whose source frame has aged out, rather than silently rebinding them to newer pixels.
5. Exposes `stale_requests_dropped()` for telemetry and benchmark instrumentation.

The four-frame bound is a conservative initial memory limit, not a tuned optimum. It should become a configurable byte-budget or shared immutable frame store in a later increment.

## Tests added

- A queued request still resolves to its original pixels after a newer frame arrives.
- Source history remains bounded and an evicted request cannot be rebound to a newer frame.

These tests are authored in Rust. They require execution in CI; no pass claim is made until the exact PR head has completed the required jobs.

## Research direction: active perception as a resource-allocation problem

Recent work makes clear that continuous watching and event-driven waiting are established ideas:

- SentinelBench measures long-running monitoring, reaction time, task completion and resource use. Its published GPT-5.4 comparison reports 75% success for `wait_for` versus 68% for `sleep` on its 100-task, 10-minute setting, with median cost $0.23 versus $1.17. These are benchmark-specific results, not universal rates.
- NightWatch (Nov 2026) uses a lightweight streaming watcher alongside a larger computer-use agent; it reports reduced wall-clock overhead on OSWorld and improved DynaCU-Bench success.
- WindowsWorld evaluates cross-application professional workflows and reports that leading agents remain below 21% on its task set.

The defensible Symthaea opportunity is not simply “watch continuously.” It is to jointly optimize:

- event recall, including short-lived events;
- observation age at decision time;
- frame-to-result provenance integrity;
- uncertainty under dropped frames and stream restarts;
- compute and bandwidth per verified event;
- privacy and consent scope;
- safe escalation from cheap signals to expensive semantic recognition.

## Proposed benchmark protocol

Keep official benchmark results separate from Symthaea-specific extensions.

| Track | External baseline | Symthaea-specific measurement |
|---|---|---|
| Long-running monitoring | SentinelBench | ephemeral-event recall, unknown-gap accounting |
| Cross-app workflows | WindowsWorld | process checkpoint lineage and recovery |
| Hybrid GUI/CLI | WeaveBench | source-frame provenance and effect reconciliation |
| Real-time GUI | OSWorld / RACE-Bench when artifacts are available | stale-observation action rate and deadline-aware response |

Primary metrics:

- task completion and checkpoint completion;
- precision/recall for event detection;
- missed-event rate conditioned on capture gaps;
- stale-frame semantic attribution rate (target: zero);
- P50/P95 event-to-alert latency;
- VLM calls, CPU/GPU time, memory and bytes captured per verified event;
- permission/revocation violations (target: zero);
- abstention/indeterminate rate.

Do not compare headline percentages across different benchmark protocols.

## Next integration sequence

1. Merge and execute this provenance fix.
2. Replace or remove the misleading Wayland stub path by adapting the already consent-gated `xenia-peer` capture boundary; keep X11 policy consistent with Xenia's explicit security decision.
3. Add a typed capture envelope: source ID, source epoch, frame sequence, monotonic timestamp, dimensions, pixel format, color space, capture backend/build digest, consent-session ID, and frame bytes.
4. Feed that envelope into `ScreenVisionBridge` without losing source identity.
5. Add bounded, byte-accounted frame retention and backpressure to foveation.
6. Add AT-SPI as a separate semantic observation channel; never treat accessibility metadata as visual truth or as action permission.
7. Connect results to Symthaea temporal memory with bitemporal observation time and ingestion time.
8. Run matched ablations: periodic screenshot polling, event-triggered watcher, foveation-only, and watcher + provenance + active verification.

## Safety and privacy invariants

- Screen capture requires an explicit local consent path.
- Remote capture requires session-bound consent and revocation.
- Capture permission does not imply input permission.
- No hidden capture, persistence beyond declared retention, or silent expansion from a selected window to the whole desktop.
- Unknown capture gaps remain unknown; a later unchanged frame cannot prove that no transient event occurred.
- A semantic result must retain the exact source frame identity and timestamp.
