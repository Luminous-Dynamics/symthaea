# Symthaea Leptos ↔ Bevy Embedding Architecture — ADR v0.1

**Date:** 2026-11-28  
**Status:** Proposed integration decision; source audit and dependency compatibility verified, implementation/build/runtime qualification pending  
**Scope:** Browser-first Symthaea UI, polyembodiment viewport, future desktop packaging

## Decision

Adopt **Leptos as the application shell and Bevy as an embedded interactive viewport** for the first integrated Polyembodiment experience.

Use `leptos-bevy-canvas = 0.7.0` as the initial integration candidate. Its published compatibility table explicitly pairs Leptos 0.8 with Bevy 0.20, matching the repository's Leptos 0.8 applications and the isolated `symthaea-soma-bevy` adapter pinned to Bevy `=0.20.1`.

The first landing point should be the existing Leptos 0.8 CSR portal (`crates/bridges/symthaea-web`), with the Bevy viewport delivered through a small optional bridge component crate and a feature-gated route. Keep the current default portal build lean until the WASM size, compile-time, memory and runtime costs are measured.

Do **not** put Bevy dependencies into `symthaea-soma` or the semantic core. Do not make the entire portal a Bevy app. Do not treat the canvas bridge as an authorization boundary.

## 1. Repository source audit

At the research branch head inspected on 2026-11-28:

- `crates/bridges/symthaea-web/Cargo.toml` uses Leptos `0.8` with the `csr` feature.
- `crates/bridges/symthaea-web/src/app.rs` already provides a Leptos application shell, navigation tabs, global signals/context, and an existing engine worker.
- `crates/bridges/symthaea-ui/Cargo.toml` and `crates/domains/symthaea-muse-ui/Cargo.toml` also use Leptos `0.8`.
- `renderers/symthaea-soma-bevy/Cargo.toml` is an isolated Cargo workspace and pins Bevy `=0.20.1`, with `default-features = false` and the `2d` profile.
- The renderer exports a Bevy plugin and public submission, policy, clock, and acknowledgement types. It expects host-provided live policy and source-clock resources; it fails closed when those are unavailable or stale.
- The renderer's adapter acknowledgement means ECS submission was accepted. It does not prove pixels were presented. A separate compositor observer is still required for Observed/Stopped.

No integration code, Cargo build, WASM output, or browser runtime has been qualified by this ADR.

## 2. Compatibility finding

Published `leptos-bevy-canvas 0.7.0` metadata lists:

- `leptos ^0.8`;
- `bevy ^0.20`;
- two-way typed messages;
- synchronization helpers for Bevy resources, queries, and states.

Version 0.7.0 was published 2026-11-19. This is an exact major-version match for the repository. The published example creates a `BevyCanvas` component in Leptos, returns a normal Bevy `App` from its `init` closure, and configures the Bevy primary window's canvas selector (default `#bevy_canvas`).

References:
- https://docs.rs/crate/leptos-bevy-canvas/0.7.0
- https://docs.rs/leptos-bevy-canvas/latest/leptos_bevy_canvas/
- https://bevy.org/news/bevy-0-20/

This establishes API/version plausibility, **not** successful compilation of our adapter with the bridge crate.

## 3. Responsibility split

| Concern | Owner | Notes |
|---|---|---|
| Navigation, routing, app shell | Leptos | DOM and URL state |
| Chat, forms, settings, consent prompts | Leptos | HTML semantics, keyboard and screen-reader access |
| Research dashboards and evidence tables | Leptos | Data-dense accessible presentation |
| Interactive embodiment viewport | Bevy | One canvas inside the Leptos layout |
| Form geometry, scene graphs, particles, transitions | Bevy | Renderer-specific presentation only |
| Pointer picking and spatial exploration | Bevy | Emits typed intent/selection messages |
| Canonical event and epistemic meaning | Soma | Renderer independent |
| Authorization, revocation and expiry | Host policy / Soma contracts | Rechecked before submission and in renderer |
| External state outcome | Independent state oracle | Never inferred from a UI message |
| Actual presentation/stop evidence | Qualified compositor/device observer | Never inferred from BevyCanvas or ECS acknowledgement |

The Leptos shell should own the layout, controls, settings, status labels, and accessible descriptions. Bevy owns the high-value visual surface: 2D/3D scene composition, animated embodiments, spatial graphs, camera manipulation, and spatial selection.

The HTML UI should overlay or surround the canvas where appropriate. Essential controls must remain ordinary DOM controls. A canvas does not automatically make every Bevy-drawn button, label, or state accessible to browser assistive technology.

## 4. Bridge protocol

Use the published typed message bridge for low-rate semantic commands and interaction events:

- Leptos → Bevy: selected form, authorized scene revision, camera preset, focus target, reduced-motion mode, viewport visibility, and explicit pause/stop presentation commands.
- Bevy → Leptos: user selection, pointer/scene hit result, camera/navigation intent, renderer diagnostics, and viewport lifecycle events.
- Leptos signals: shell-level state such as selected panel, selected form, loading/error status, and current accessible summary.
- Bevy ECS state: frame-rate scene simulation, local animation phase, geometry, and rendering resources.

Use `message_l2b`, `message_b2l`, or `message_duplex` as appropriate. Resource/query signal synchronization should be reserved for small, low-frequency state. Do not mirror large Bevy queries or per-frame transforms into Leptos signals.

### Trust boundary

The bridge is a communication mechanism, not an authority mechanism.

- A Leptos message that requests a form change, selection, or action does not authorize it.
- The host must validate permissions, destination, purpose, expiry, policy version, source clock and payload before creating an authorized scene submission.
- The Bevy renderer must continue to recheck the live permit and host-supplied monotonic source clock.
- Do not send gold labels, evaluator-only state, raw sensitive evidence references, or reusable grant secrets to the canvas.
- A browser-local message channel is not an independent process, observer, trusted clock, or proof of output.
- Do not let a Leptos component or a Bevy system directly advance receipts to Observed/Stopped. Those require the separate observer path.

## 5. Proposed integration shape

Create a small optional bridge package, tentatively `crates/bridges/symthaea-polyembodiment-ui`, that owns:

1. A Leptos `EmbodimentViewport` component wrapping `BevyCanvas`.
2. The typed Leptos↔Bevy message definitions used by the viewport.
3. A Bevy app factory that installs the existing `SymthaeaSceneRendererPlugin` and receives trusted host resources through an explicit initialization boundary.
4. A DOM-side accessible summary/control layer; do not attempt to reproduce accessible forms inside the canvas.
5. Feature and target-specific dependency configuration so the base Symthaea web shell does not always pull the entire Bevy renderer.

Then add an optional `bevy-embodiment` integration feature or route to `symthaea-web`. Keep all Bevy types outside the core Soma library.

Illustrative structure:

```text
crates/bridges/symthaea-web
  Leptos application shell
  ├── accessible controls / route / evidence panel
  └── optional EmbodimentViewport component
        └── leptos-bevy-canvas::BevyCanvas
              └── symthaea-soma-bevy
                    └── SymthaeaSceneRendererPlugin
                          └── authorized scene submission
```

The first spike should use synthetic scene fixtures and an explicit test-only policy fixture. It must not enable camera/microphone capture, remote export, real-world actuators, or production side effects.

## 6. Build and platform configuration

The existing renderer's `2d` feature profile is a good starting point for a first 2D browser viewport. A WASM build needs a deliberate browser feature configuration.

Bevy 0.20.1 documents:
- `web` for browser APIs on `wasm32`;
- `webgl2` for a WebGL2-compatible browser build;
- `webgpu` for a WebGPU-only browser build; enabling `webgpu` overrides `webgl2`.

Do not enable WebGL2 and WebGPU together in the same intended WASM profile. Build and test both as separate target profiles where useful. The exact feature union with `leptos-bevy-canvas` must be inspected with `cargo tree -e features`; do not assume the published bridge uses the minimal Bevy feature set.

The Bevy primary window must target the component's canvas element and fit the parent container. Test resizing, device-pixel ratio, browser zoom, fullscreen, WebGL2/WebGPU availability, and asset paths.

Reference: https://docs.rs/crate/bevy/0.20.1/source/docs/cargo_features.md

## 7. Native desktop and reverse-embedding options

There are three distinct deployment patterns:

### A. Leptos shell + Bevy WASM canvas (recommended first)

The same browser-first Leptos UI hosts the Bevy viewport. It is also a natural candidate for packaging inside Tauri. Tauri's frontend model is a static web host/webview and its current configuration documentation includes Leptos.

Reference: https://v2.tauri.app/start/frontend/

### B. Native Bevy app with web-like UI syntax (good alternative)

If Bevy owns the entire native application, use Bevy's own UI system or evaluate native template compilers rather than embedding a browser for every control. `bevy_markup 0.8.0` is a current Bevy 0.20 library that translates HTML/Markdown-like templates, CSS and Fluent localization into ordinary Bevy UI entities; it explicitly does not run a browser or webview. It is early development and its API is unstable, so it is an evaluation candidate rather than a locked production dependency.

Reference: https://docs.rs/crate/bevy_markup/0.8.0

### C. Live Leptos WebView inside a Bevy window (not recommended yet)

This is the reverse direction: Bevy owns the window and hosts Leptos-rendered HTML inside a webview. `bevy_webview` is explicitly marked WIP/experimental; its published README says Linux only, with broken keyboard/mouse interaction, and no established mobile support. Do not make this the production path.

Reference: https://docs.rs/crate/bevy_webview/0.2.2/source/README.md

## 8. Performance and lifecycle hypotheses

The bridge runs a Bevy application in a browser-managed rendering lifecycle. Do not assume that it is isolated on a worker or that it cannot contend with Leptos DOM work. Measure both.

Required baseline arms:
1. Existing Leptos portal with current visualizations and no Bevy.
2. Leptos portal with an idle Bevy canvas.
3. Leptos with a static Soma scene.
4. Leptos with an animated scene at 30/60 Hz.
5. Equivalent standalone Bevy renderer.

Record:
- incremental compressed WASM bytes and cold-start time;
- first-frame latency and time-to-interactive;
- p50/p95/p99 frame time, dropped-frame rate and input-to-visible-update latency;
- CPU/GPU utilization, memory, energy per minute and thermal behaviour;
- Leptos input responsiveness while Bevy is rendering;
- startup, unmount, remount, route changes, browser background/foreground and resize behaviour;
- WebGL2 and WebGPU results on named browsers/GPUs.

Proposed qualification targets (not achieved results):
- desktop: p99 frame time ≤16.7 ms at the target scene complexity;
- mobile: p99 frame time ≤33.3 ms at the target scene complexity;
- UI actions: p95 input-to-visible-update ≤100 ms on named hardware;
- no stale frame after authorization expiry or revocation;
- no duplicated Bevy app after route remount;
- no leaked animation callback, GPU resource or message receiver after unmount;
- zero accessibility regressions in the surrounding DOM controls;
- 100% correct scene/permission/digest checks on deterministic positive/negative fixtures.

Set a WASM-size budget only after measuring the existing portal baseline and the actual dependency feature union. Publish the incremental size rather than guessing a target.

## 9. Visual and accessibility rules

- Use Leptos for semantic controls, forms, tabs, dialogs, consent, pause/cancel, and screen-reader announcements.
- Provide a DOM-side text summary for the current scene and its evidence level.
- Give the canvas a meaningful accessible label and a nearby static textual equivalent.
- Keep keyboard focus in the DOM shell; do not trap focus in the canvas.
- Provide explicit reduced-motion, static, high-contrast, and low-complexity modes.
- A rendered state cannot signal verification solely through colour, brightness, motion, or anthropomorphic expression.
- Pause nonessential render work when the viewport is hidden or the document is backgrounded; refresh source-clock evidence before resuming.
- Ensure Leptos controls can stop/hide the viewport immediately, while the host policy and renderer independently enforce revocation.

## 10. Integration benchmark: UI/World Coherence

Introduce a small benchmark track for the combined application, separate from VideoFDB/StreamEval model scores:

- **Shell responsiveness:** DOM interaction latency while Bevy is active.
- **Viewport responsiveness:** event-to-first-visible-frame latency.
- **Semantic coherence:** DOM labels, accessible summary and rendered scene all refer to the same event ID/cue digest/evidence level.
- **Lifecycle integrity:** route changes, remount, backgrounding, resize, permission expiry, revocation and stop.
- **Resource efficiency:** additional WASM size, memory, CPU/GPU and energy per minute.
- **Failure containment:** renderer crash or channel closure must not disable DOM pause/cancel or corrupt host policy state.

Hard gates: no unauthorized output; no false Observed/Stopped receipt; no stale scene after revocation; Leptos pause/cancel remains operable when Bevy crashes or the canvas is unavailable.

## 11. Implementation sequence

1. Create the optional `symthaea-polyembodiment-ui` bridge crate with Leptos 0.8, `leptos-bevy-canvas = 0.7.0`, and the isolated Bevy renderer path.
2. Prove the minimal canvas mount/unmount/remount on `wasm32-unknown-unknown` with WebGL2, then WebGPU as a separate build profile.
3. Add a synthetic authorized scene fixture; verify that the existing adapter still hides output without live policy/clock resources and rejects revoked/expired submissions.
4. Add a `symthaea-web` feature-gated route and DOM accessibility summary.
5. Add typed selection/control messages; prove that arbitrary UI messages cannot bypass the host authorization boundary.
6. Measure build, bundle, responsiveness, memory, frame-time, energy and lifecycle baselines.
7. Only after the spike passes, decide whether to enable the component in the default portal or keep it as an opt-in embodiment route.

## Non-claims

This ADR does not establish that `leptos-bevy-canvas` compiles with the local renderer, that the WASM target works with the current feature set, that the output runs on all browsers, or that the canvas is accessible by itself. No runtime, benchmark, browser, mobile or hardware result is claimed.
