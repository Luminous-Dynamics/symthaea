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

## 10. Current status

- Protocol and proposed targets: authored in this document.
- Bevy renderer: existing source adapter, not built in this execution environment.
- Leptos bridge: initial opt-in mount slice authored in crates/bridges/symthaea-polyembodiment-ui/.
- Browser/WASM compile, browser runtime, compositor observation, performance measurements and accessibility study: pending.
- No benchmark result or SOTA claim is made.
