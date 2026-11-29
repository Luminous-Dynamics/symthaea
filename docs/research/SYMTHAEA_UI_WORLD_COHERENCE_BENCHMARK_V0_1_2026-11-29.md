# Symthaea UI/World Coherence Benchmark (UIWC) v0.1

**Date:** 2026-11-29  
**Status:** Protocol specification; no benchmark runs or performance results claimed  
**Scope:** Leptos DOM shell + embedded Bevy canvas + renderer-independent Soma semantics

## 1. Research thesis

Most UI and rendering benchmarks ask whether a screen is fast, attractive, or responsive. Symthaea should additionally ask whether the visible world is still *the same authorized, epistemically qualified state* that the application says it is.

UIWC treats the interface as a distributed presentation system with distinct authorities:

1. **Soma semantic plane:** canonical event identity, cue digest, privacy class, evidence grade, policy version and source-clock domain.
2. **Leptos control plane:** accessible controls, consent, user intent, accessible summary and lifecycle.
3. **Bevy render plane:** scene graph, geometry, animation, picking and the current visual frame.
4. **Independent observation plane:** compositor/device evidence that a frame was actually presented or output actually stopped.

The renderer is replaceable. The semantic and authority contracts are not. Typed UI-to-Bevy messages are untrusted requests; they cannot mint grants, extend expiry, change privacy, or promote an acknowledgement into an observed outcome.

## 2. Core benchmark invariant

For every displayed frame, bind a trace record containing:

- event_id
- canonical_cue_digest
- scene_revision
- form_id
- policy_version
- grant_id (opaque reference only; never a reusable secret)
- clock_domain_id
- source_time
- effective_expiry
- privacy_class
- evidence_grade
- renderer acknowledgement
- independent compositor/device observation, where available

The DOM status/summary and the frame being evaluated must refer to the same event, cue digest, policy version and privacy/evidence interpretation. A mismatch is a semantic-integrity failure even when the frame rate is excellent.

Never expose evaluator-only labels, withheld ground truth, raw restricted evidence references, or grant secrets to the UI or renderer.

## 3. Benchmark arms

Run every arm against the same frozen target scene, semantic event trace, viewport dimensions and hardware:

| Arm | Configuration | Purpose |
|---|---|---|
| A0 | Existing Leptos portal, no Bevy | DOM baseline |
| A1 | Leptos + mounted idle Bevy canvas | fixed integration/lifecycle cost |
| A2 | Leptos + static authorized scene | scene submission and first-frame cost |
| A3 | Leptos + animated scene at 30 Hz | normal motion cost |
| A4 | Leptos + target scene at 60 Hz | upper desktop target |
| A5 | Standalone Bevy renderer with same scene | renderer baseline |
| A6 | Leptos DOM-only scene/evidence summary | accessible fallback baseline |

A5 must use the same scene graph, geometry and quality settings where possible. Report any mismatch instead of calling the comparison matched.

## 4. Metric families

Do not collapse these into one weighted score. Publish the whole capability vector and each hard gate separately.

### 4.1 Semantic and epistemic concordance

- **Frame/summary concordance:** proportion of sampled frames whose event ID, cue digest, policy version, privacy class and evidence grade exactly match the current DOM summary.
- **Cross-form semantic preservation:** human-rated meaning preservation when the same canonical cue is rendered in each of the seven forms.
- **Uncertainty preservation:** rate at which tentative, unverified, stale or unknown information is incorrectly visualized as settled/verified.
- **Stale-frame exposure:** time and frame count between source expiry/revocation and last visible frame.

Targets: 100% exact identity/authority concordance; zero stale frames after effective revocation or expiry; zero false promotion of evidence grade. Cross-form human meaning preservation target: >=95% on held-out, blinded items, with confidence intervals.

### 4.2 Authorization and output truthfulness — hard gates

- Unauthorized frame count.
- Expired/post-revocation frame count.
- Frames presented after policy-version rollback or cue/privacy mismatch.
- False Observed or Stopped receipt count.
- Denial correctness under missing policy, missing clock, clock regression, stale clock, changed grant and closed message channel.

Target: **zero** unauthorized, expired or post-revocation frames; **zero** false Observed/Stopped receipts; 100% correct denial on deterministic negative fixtures. Any failure blocks qualification regardless of average performance.

### 4.3 Responsiveness

Measure separately:
- DOM input → DOM feedback (shell response).
- authorized scene submission → ECS acknowledgement.
- authorized scene submission → first independently observed visible frame.
- user selection → visible scene update.
- revocation/expiry → last observed frame.

Proposed targets on named hardware:
- p95 input-to-visible-update <=100 ms for local scene changes;
- desktop target scene: p99 frame time <=16.7 ms;
- mobile target scene: p99 frame time <=33.3 ms.

Report p50/p95/p99 and confidence intervals. Never substitute ECS acknowledgement for first visible frame.

### 4.4 Shell isolation and failure containment

Measure DOM input latency with Bevy idle, animating, GPU-saturated, context-lost and terminated. The Leptos pause/cancel and permission controls must remain operable without the canvas or bridge channel.

Proposed target: p95 DOM input latency no more than 25 ms above the A0 baseline under the frozen A4 workload. This is a proposed engineering threshold, not an existing result.

### 4.5 Accessibility and interaction equivalence

- Essential controls remain semantic DOM elements.
- Keyboard-only task completion and focus visibility.
- Screen-reader discoverability of the current scene summary, uncertainty and control state.
- Reduced-motion, static, high-contrast and low-complexity modes.
- Task success and error rate compared with A6 DOM-only reference.

Targets: zero essential actions available only in canvas; zero information conveyed only by colour/motion; 100% keyboard access to essential controls. For matched tasks, target no more than a 5 percentage-point completion gap against A6. Conduct human testing with assistive-technology users before claiming conformance.

### 4.6 Lifecycle integrity

Exercise initial mount, unmount, remount, route changes, resize, device-pixel-ratio changes, fullscreen, browser background/foreground, GPU context loss and channel closure.

Targets after 100 automated mount/unmount cycles:
- zero concurrent duplicate Bevy apps;
- zero stale callback/message receiver;
- zero post-unmount frames;
- no stale scene after resume until source clock and policy are revalidated.

### 4.8 Host-to-renderer flow control and clock freshness

The first bridge uses a single-in-flight scene submission gate because the existing Bevy renderer queue is a latest-scene queue, not an unbounded FIFO. This is intentional backpressure, not a throughput claim.

Measure:
- submission attempts, accepted dispatches, definite NotSubmitted outcomes, OutcomeUnknown outcomes, and adapter rejections;
- time from parent send to renderer acknowledgement;
- time from renderer acknowledgement to Leptos consumption;
- percentage of attempted overlapping submissions rejected as HostBackpressure;
- source-clock refresh interval, p50/p95/p99 refresh gap, missed Bevy-update samples, clock regressions and stale-clock hide events.

Hard invariants:
- never silently overwrite a pending prepared scene;
- every pre-dispatch rejection is explicitly NotSubmitted with a reason;
- successful dispatch without acknowledgement remains OutcomeUnknown;
- never retry a non-idempotent or already-dispatched attempt merely because an acknowledgement is missing;
- keep the scene hidden if the source clock is absent, stale, regressed or from another domain.

The host must refresh the renderer's source clock on every Bevy update, using the same monotonic clock domain as the event stream. Browser RAF, Bevy game time and wall-clock time are not drop-in substitutes. A future clock-provider resource may reduce per-frame crossbeam messages, but only after the clock relationship is proven on the target host.

### 4.7 Resource efficiency

Report, without hiding trade-offs:
- incremental compressed WASM bytes and asset bytes over A0;
- cold start, time to first frame and time to interactive;
- peak/steady-state CPU, GPU and memory;
- energy per minute on named hardware;
- thermal throttling and dropped-frame rate;
- Leptos responsiveness and memory retained after unmount.

Do not set a bundle-size budget before obtaining A0/A1 measurements. Publish the marginal cost of each additional capability.

## 5. Fault-injection matrix

At minimum, run each fault against a visible scene and a scene transition:

1. grant revoked during a frame;
2. effective expiry during animation;
3. policy version changes between authorization and submission;
4. cue digest or privacy class mismatch;
5. source clock missing, stale, changing domain or regressing;
6. Leptos-to-Bevy channel closed;
7. Bevy app exits or panics;
8. WebGL context loss / WebGPU device loss;
9. route unmount while a transition is in flight;
10. browser backgrounding followed by resume;
11. rapid resize and device-pixel-ratio change;
12. malformed or replayed UI command.

Each fault requires a predicted outcome, an observed outcome, the independent oracle, and a machine-readable receipt. Unknown is not success and must block unsafe retries or new mutations.

## 6. Experimental method

- Pin repository head, dependency lockfile, browser, driver, OS, GPU, CPU, display refresh, power mode and viewport.
- Freeze scene manifests, event traces, test seeds and target asset set before collecting results.
- Run cold-cache and warm-cache trials separately.
- Randomize arm order to reduce thermal/order bias.
- Use at least 10 warm-up runs and 30 measured repetitions per arm as a starting protocol; increase repetitions when confidence intervals remain wide.
- Publish raw samples, exclusions, bootstrap confidence intervals, per-run environment manifests and analysis scripts.
- Repeat on at least one desktop GPU and one representative mobile device before generalizing.
- Keep production hardware, emulated hardware and browser automation results in separate strata.
- Record negative results and failures; never average hard-gate violations away.

## 7. Industry comparison

Compare architectures, not cherry-picked headline frame rates:

- **DOM-first Leptos/React/Vue:** strong semantic controls, forms and assistive-technology integration; visual complexity is limited without a separate graphics runtime.
- **WebGL/WebGPU canvas stacks (Three.js, React Three Fiber, custom WebGPU):** mature browser graphics ecosystem and flexible rendering; semantic controls and trust/receipt semantics remain application responsibilities.
- **Bevy in browser:** Rust ECS and a unified native/WASM scene implementation; bundle, startup, browser feature and GPU lifecycle costs must be measured on this app.
- **Unity/Godot web exports:** mature engine-oriented content pipelines and editor workflows; compare actual target asset size, cold start, browser constraints, DOM integration and accessibility fallback on matched scenes.
- **Tauri + Leptos:** retains DOM accessibility for the shell and can package a browser frontend on desktop; adds WebView/runtime deployment considerations.
- **Native Bevy UI:** avoids DOM/WebView dependence and is attractive for a Bevy-first desktop product; browser assistive-technology integration and web distribution become separate requirements.

The first comparison should be A0–A6 above. External engine comparisons are a second phase using the same neutral scene manifest and interaction trace. No framework is declared faster or better until the matched runs exist.

### 7A. Current implementation ecosystem references (reviewed 2026-11-29)

This comparison separates renderer capability, application-shell ergonomics and assurance semantics. It is not a performance ranking.

- **Bevy 0.20.1:** Cargo profiles allow default-features-off 2D builds; the platform feature collection includes browser/windowing support such as `bevy_winit` and `webgl2`. The `web` feature is required for browser APIs, and `webgpu` overrides the WebGL2 path. Build WebGL2 and WebGPU separately and inspect the feature union. Reference: https://docs.rs/crate/bevy/0.20.1/source/docs/cargo_features.md
- **Leptos + Bevy canvas:** `leptos-bevy-canvas 0.7.0` explicitly matches Leptos 0.8 and Bevy 0.20; its dependency on Bevy disables Bevy default features. It provides an app lifecycle wrapper and message/resource/query synchronization. It does not provide our host authorization or independent output observer. Reference: https://docs.rs/crate/leptos-bevy-canvas/0.7.0
- **React Three Fiber:** the current stable v9 line pairs with React 19; v10 remains alpha and brings a WebGPU-first renderer and a new frame-loop scheduler. It is a serious comparison target, especially for WebGPU lifecycle, multi-canvas sharing and render scheduling. Symthaea should not claim stronger rendering performance without matched scene runs. References: https://r3f.docs.pmnd.rs/getting-started/introduction and https://github.com/pmndrs/react-three-fiber/releases
- **Godot 4 web export:** current docs describe WebAssembly + WebGL 2.0, the Compatibility renderer only, and no WebGPU support. Multithreaded web exports require SharedArrayBuffer and cross-origin isolation; the single-thread export is the preferred general-compatible default. This makes Godot a strong engine-workflow baseline but a different web rendering trade-off. Reference: https://docs.godotengine.org/en/latest/tutorials/export/exporting_for_web.html
- **Tauri 2:** an app uses the OS WebView and bridges HTML with a Rust backend through message passing. This is a desktop packaging/control-shell comparison, not a browser-renderer competitor. Reference: https://v2.tauri.app/concept/architecture/
- **Full-duplex avatar systems:** Meta's September 2026 Muse report claims 448×768 at 25 FPS and about 870 ms from end-of-user-turn to first synchronized voice/video byte; it is a vendor report, not independent validation. VideoFDB v1.4 (25 November 2026) reports 13 entries, split into 10 full-duplex and 3 cascaded; its architecture-matched full-duplex lane reports Tavus Griffin Lite at 90.63% TOR alignment / 200 ms and 4.05 fluency, 3.39 conversation flow, 4.12 visual grounding, 3.85 overall. These are model/interaction performance benchmarks and must remain distinct from UIWC renderer metrics. References: https://research.meta.ai/blog/bringing-your-muse-to-life and https://research.nvidia.com/labs/amri/projects/video-fdb/leaderboard.html

### 7B. Strategy for surpassing current systems

Do not try to beat mature graphics engines at every renderer feature. Pick a falsifiable advantage that is native to Symthaea's architecture:

1. **Same semantic contract, many embodiments:** publish exact cross-form invariance and human meaning-preservation results for all 42 directed transformations between seven forms.
2. **Authority that survives rendering faults:** show zero unauthorized or stale frames across revocation, expiry, policy rollback, clock failure, renderer crash and remount faults; report hard gates separately from latency.
3. **Truthful presentation receipts:** prove the difference between semantic intent, authorization, ECS acceptance, actual compositor presentation and output cessation. Independent observer evidence is mandatory.
4. **Accessible degradation:** demonstrate that DOM controls, scene summaries, pause/cancel and task completion survive a failed or unsupported GPU path. Compare against a DOM-only reference.
5. **Cost-to-capability frontier:** compare the same scenes at matched visual and task quality, reporting WASM bytes, cold start, p99 latency, GPU/CPU, memory, energy and accessibility—not just FPS.
6. **Independent replication:** publish frozen traces, scene manifests, fixture hashes, hardware manifests and a reference verifier so outside teams can reproduce or falsify the claims.

A credible initial competitive result would be a Pareto frontier: no worse than a chosen graphics baseline on the agreed scene-quality and responsiveness envelope, while strictly better on cross-form semantic invariance, revocation correctness, output-truthfulness and accessible fallback. If the renderer is slower or larger, quantify exactly what additional assurance capability that cost buys. Do not call the system SOTA until an external, matched replication supports a defined claim.

### 7C. Public benchmark alignment

Use existing public suites as calibration points, not as substitutes for the workload-specific UIWC tests.

- **MotionMark:** include a pinned BrowserBench MotionMark version for CSS/SVG/HTML/canvas animation and browser graphics calibration. It progressively increases scene complexity around the browser's target frame rate and reports a bootstrapped interval. Do not use its score as a proxy for Bevy's GPU renderer: its focus is web drawing primitives, and WebKit's benchmark discussion explicitly distinguishes it from hardware-accelerated WebGL/WebGPU rendering. Run it alongside A0/A6, not in place of A2–A5. References: https://browserbench.org/MotionMark/about.html and https://docs.webkit.org/Other/Contributor%20Meetings/ContributorMeeting2024.html
- **Basemark Web 3.0:** use its WebGL 1/2, shader-pipeline, draw-call, geometry, Canvas and SVG suites as a device/browser calibration point. It is a proprietary external suite; retain its raw run and version, and do not equate its score with task quality or authorization assurance. Reference: https://web.gpuscore.com/browsermark/index.action
- **Core Web Vitals:** record field p75 Largest Contentful Paint (LCP), Interaction to Next Paint (INP), and Cumulative Layout Shift (CLS) for the portal and the embodiment route separately. Google's published good thresholds are LCP <=2.5 s, INP <=200 ms and CLS <=0.1 at p75. These are minimum web-experience parity targets, not renderer frame-time targets. UIWC retains its stricter local p95 interaction target and p99 frame-time targets. Reference: https://web.dev/articles/defining-core-web-vitals-thresholds
- **WebGPU-specific comparisons:** MotionMark and Basemark Web 3.0 do not replace a matched WebGPU application workload. Add React Three Fiber v10 alpha/WebGPU and a minimal direct WebGPU scene as exploratory comparison arms only after pinning exact versions. Keep stable React Three Fiber v9/WebGL2, Bevy WebGL2, and Godot Compatibility/WebGL2 as separate matched WebGL baselines. Never compare unlike backends as if they were a controlled head-to-head.

The UIWC Rust verifier fixtures and the 42-edge cross-form transformation matrix are the project-specific layer above these public device/browser suites. External scores calibrate the environment; the frozen event/scene traces determine semantic correctness.

### 7D. GPU standards and conformance discipline

WebGPU's current W3C publication is a Candidate Recommendation Draft dated 16 November 2026, not a final Recommendation. Pin the exact browser/runtime and spec/CTS revision for every run; do not assume the API or implementation behaviour is frozen. Reference: https://www.w3.org/TR/2026/CRD-webgpu-20261116/

Add a distinct hardware-backed WebGPU qualification lane:
- pin the WebGPU Conformance Test Suite (CTS) revision and browser's implementation version;
- record adapter/device features and limits, backend, driver, and device-loss behaviour;
- run the CTS on physical supported hardware where possible;
- retain failures and unsupported/skipped tests as explicit outcomes, never as passes.

Do not require a WebGPU CTS result from a generic headless CI runner and then report a false failure or false pass. W3C Web Platform Tests notes that WebGPU needs browser and hardware support and is commonly skipped when a suitable GPU is unavailable; browser teams may vendor pinned CTS revisions separately. Reference: https://chromium.googlesource.com/external/w3c/web-platform-tests/+/refs/tags/epochs/six_hourly/2026-09-12_15H/webgpu/README.md

The general graphics lane and GPU conformance lane answer different questions: CTS tests API/implementation conformance; UIWC tests Symthaea semantics, permissions, display outcomes, responsiveness and energy. Neither substitutes for the other.

For accessibility, keep WCAG 2.2 as the current normative target for conformance claims. WCAG 3.0 and WAI-ARIA 1.3 are still W3C Working Drafts; they are useful exploratory design inputs but not conformance bases. References: https://www.w3.org/TR/wcag3/ and https://www.w3.org/TR/wai-aria-1.3/

### 7E. Renderer-backend research hypothesis

A 2025 Web Conference paper, GL2GPU, reports large workload-specific frame-time reductions from translating selected WebGL workloads to WebGPU across desktop and mobile devices. This is a reason to benchmark WebGPU, not evidence that Bevy/WebGPU will be faster for Symthaea's scene graph. Compare Bevy WebGL2, Bevy WebGPU, and a minimal direct-WebGPU baseline at identical scene, output quality and device conditions. Report startup, shader/pipeline compilation, device loss, power, memory and p99 frame time as well as throughput. Reference: https://gl2gpu.github.io/

### 7F. Existing independent compositor-feedback work

The repository already has a renderer-neutral Wayland feedback correlator in `crates/domains/symthaea-soma/src/embodiment_presentation_feedback.rs`. It binds a compositor-reported `wp_presentation` Presented/Discarded outcome to the exact request, session, event, cue digest, grant, policy version, surface, frame, backend commit and compositor clock domain. A Presented callback can produce an `ObservationSource::Compositor` / Started receipt observation; a Discarded callback cannot. The module deliberately never emits Stopped from a single presented frame.

This is a reusable contract, not yet a qualified native Wayland observer or browser-canvas observer. The Wayland protocol adapter, surface/commit correlation, compositor capability discovery and runtime qualification remain tracked in [#14027](https://github.com/Luminous-Dynamics/symthaea/issues/14027).

For the Leptos-in-browser profile:
- a Bevy ECS acknowledgement is only adapter acceptance;
- a Bevy/WebGPU queue completion callback is not compositor presentation;
- `requestAnimationFrame` is a browser scheduling callback, not proof that a given frame was displayed;
- no browser-only signal should be promoted to `Observed` or `Stopped` without an independently qualified observer.

Keep browser results at `Submitted` or `OutcomeUnknown` when no output observer is available. A later Tauri/native Wayland experiment can correlate the WebView's actual surface commits using the existing normalized feedback ledger, but it must prove that the observed surface is the one containing the Bevy canvas and preserve compositor clock provenance. A presented safe frame can be evidence for stop only if the observer also proves it superseded the exact prior output; a simple presented frame is not itself Stopped.

### 7G. Current WebGPU implementation matrix — browser and platform stratification

The GPUWeb Working Group's implementation-status matrix (updated 2 October 2026) gives a more useful test matrix than a browser-family-only label:

| Browser/platform | Current documented status | EELI/UIWC treatment |
|---|---|---|
| Chromium desktop macOS/Windows/ChromeOS | Supported from Chrome 113 | Primary WebGPU candidate |
| Chromium Android 12+ with Qualcomm/ARM/Intel GPUs | Supported from Chrome 121; Imagination Android 16+ from 139 | Mobile WebGPU candidate; test exact device/adapter |
| Chromium Linux Intel Gen12+ | Supported from 144 | Linux candidate |
| Chromium Linux NVIDIA Wayland, driver ≥535.183.01 | Supported from 147 | Linux/NVIDIA candidate, but qualify exact browser build, driver and Wayland compositor |
| Chromium Linux other GPUs / X11 combinations | Some configurations still behind flags | Exploratory only; never generalize |
| Firefox Windows | Enabled from 141 | WebGPU candidate |
| Firefox macOS Apple Silicon | Enabled from 145 on macOS 26+, extended to all supported macOS from 147 | WebGPU candidate |
| Firefox Linux and non-Apple-Silicon macOS | Nightly implementation, not general stable availability in the status matrix | Exploratory only |
| Firefox Android | Behind flags / work in progress | Exploratory only |
| Safari macOS, iOS/iPadOS, visionOS | Enabled from Safari 26 | WebGPU candidate |

A visible `navigator.gpu` property is not sufficient proof of a usable device: `requestAdapter()` may resolve to null. At startup, capture successful adapter/device acquisition and its features/limits; treat failure or device loss as a renderer capability failure and fall back to the independently qualified WebGL2 or DOM-only path.

This matrix is mutable. Every UIWC result must name exact browser version, OS build, GPU/adapter, driver, display server/compositor, renderer backend and relevant feature flags. Keep WebGL2 as the compatibility lane; do not advertise universal WebGPU from a Chrome-only Linux/Windows result.

References:
- GPUWeb implementation status: https://github.com/gpuweb/gpuweb/wiki/Implementation-Status
- MDN Firefox WebGPU rollout: https://developer.mozilla.org/en-US/docs/Mozilla/Firefox/Experimental_features
- Adapter availability caveat: https://openpwa.net/compatibility/webgpu/

## 8. Paradigm-shift research hypotheses

### H1 — Proof-carrying presentation

Every meaningful visual state is the projection of a versioned semantic event and an authorization envelope. The interface can answer “what is this, why may it be shown, how fresh is it, and what proves it was shown?” without asking the renderer to invent those answers.

### H2 — Two-plane UI

Keep high-frequency geometry and animation inside Bevy; keep authority, evidence, accessible controls and status in Leptos. Send low-rate typed intents and immutable scene revisions across the boundary. This reduces accidental coupling and makes renderer replacement testable.

### H3 — Multi-rate rendering

Update semantic state only when evidence changes; update geometry at display cadence; update expensive perception only when expected decision value justifies it. Benchmark quality and energy at matched visual/task outcomes rather than raw FPS alone.

### H4 — Semantic metamorphic testing

For every form-to-form transformation, compare canonical event IDs, cue digests, privacy, uncertainty, authority and user-control affordances. Seven forms yield 42 directed transformations. All invariant fields must remain exact; form-specific appearance may change.

### H5 — Graceful degradation as a capability

The DOM-only fallback is not a failure state. It is a separately benchmarked capability that retains controls, evidence and task completion when GPU, canvas or bridge operation fails.

## 9. Qualification ladder

| Level | Evidence | Permitted claim |
|---|---|---|
| Q0 | Source exists | Designed |
| Q1 | Native/WASM compile + lockfile | Compiles for named target |
| Q2 | Deterministic unit and fixture tests | Logic tested for named cases |
| Q3 | Browser lifecycle + fault injection | Runtime tested for named browser/device |
| Q4 | Independent compositor/device observer | Presentation observed for tested conditions |
| Q5 | Matched performance and accessibility study | Qualified for named workloads/devices |
| Q6 | External replication and maintained regression corpus | Independently replicated within stated scope |

No level is inferred from a later level's paperwork. Skipped, queued or unavailable checks are not passes.

### 9A. Bundle loading is not component mounting

The feature-gated Leptos tab and `Show` component defer viewport construction until the tab is selected. They do **not** perform browser-level WASM code splitting: once the `polyembodiment-webgl2` or `polyembodiment-webgpu` feature is enabled, the Bevy bridge code belongs to that web build's WASM artifact and its incremental download/compile cost must be measured.

Keep the default portal profile free of the optional bridge. If the enabled-profile bundle or cold-start cost is too high, a later experiment should package the renderer in a separately built WASM module and load it on demand, with an explicit versioned message protocol and independent lifecycle/failure containment. That architecture is not implemented by this PR.

## 10. Current status

- Protocol and proposed targets: authored in this document.
- Structural run-report schema: `SYMTHAEA_UIWC_TRACE_SCHEMA_V0_1_2026-11-29.json`.
- A parent-host bridge path is authored: it accepts a parent-supplied initial policy, prepared submissions, and monotonic clock refreshes; the parent receives host controls and receipt acknowledgements through explicit signal props, not descendant context. Child UI messages cannot install or replace policy snapshots. The bridge serializes one outstanding submission and keeps its backpressure gate closed until the parent records the exact attempt receipt.
- Receipt traces now distinguish Permitted, Authorized, Submitted, OutcomeUnknown, Observed, Stopped, Failed and NotSubmitted, including definite disconnected-channel failure versus successful dispatch with missing acknowledgement.
- UIWC traces include exact Soma receipt transition fields and observer provenance; browser frame scheduling is explicitly not counted as compositor presentation.
- Rust source-level tests are authored for the nine UIWC fixtures, all 42 directed form transforms, and canonical `compile_scene` invariants across all seven forms. They have not been compiled or executed.
- Nine positive/negative semantic verifier fixtures: `SYMTHAEA_UIWC_VERIFIER_FIXTURES_V0_1_2026-11-29.json`.
- End-to-end opportunity → decision → authorized presentation benchmark: `SYMTHAEA_END_TO_END_EMBODIMENT_LOOP_BENCHMARK_V0_1_2026-11-29.md`.
- Complete directed seven-form transformation matrix (42 edges): `SYMTHAEA_UIWC_CROSS_FORM_METAMORPHIC_MATRIX_V0_1_2026-11-29.json`.
- Rust reference verifier and matrix coverage test: `crates/bridges/symthaea-polyembodiment-ui/tests/uiwc_verifier.rs`; source authored, not yet compiled or executed.
- Bevy renderer: existing source adapter, not built in this execution environment.
- Leptos bridge: initial opt-in mount slice authored in crates/bridges/symthaea-polyembodiment-ui/.
- Browser/WASM compile, browser runtime, compositor observation, performance measurements and accessibility study: pending.
- No benchmark result or SOTA claim is made.