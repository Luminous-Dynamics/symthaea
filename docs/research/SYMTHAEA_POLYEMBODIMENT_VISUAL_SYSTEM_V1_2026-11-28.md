# Symthaea Polyembodiment Visual System v1

**Date:** 2026-11-28  
**Status:** design-system and evaluation supplement; not a renderer, usability, or hardware qualification  
**Parent:** [Visual Language and Perceptual Qualification v0.1](SYMTHAEA_VISUAL_LANGUAGE_AND_PERCEPTUAL_QUALIFICATION_V0_1_2026-11-27.md)

## 1. Design objective

Create seven recognizable visual grammars for one renderer-independent semantic identity. A form may change geometry, composition, material, motion, and information density. It may not change event meaning, source, uncertainty, privacy class, recipient, authorization, or outcome state.

The renderer is a semantic interface, not an emotional-state detector and not evidence that an external action succeeded.

## 2. Seven visual grammars

| Form | Art direction | Visual construction | Best information task |
|---|---|---|---|
| Living Constellation | Celestial cartography | Anchor stars, orbital arcs, fine filaments, restrained glints | Stable identity, conversational state, explicit relations |
| Puppet Theatre | Articulated mechanics | Joint sockets, rods, threads, readable poses, staged viewpoints | Turn ownership, roles, dialogue, teaching |
| Mycelial Being | Branching network | Tapered hyphae, junctions, roots, bounded growth | Provenance, memory relations, dependencies |
| Swarm | Coordinated particles | Clusters, density fields, directed trails, local coherence | Parallel tasks, coordination, distributed activity |
| Living Instrument | Resonance and rhythm | Resonator body, strings, harmonic envelopes, beat markers | Temporal structure, speech rhythm, creative collaboration |
| Hearth Companion | Warm shelter | Layered ember forms, hearth arcs, low-energy ambient light | Quiet presence, low-attention interaction |
| Cognitive Mandala | Radial structure | Nested rings, spokes, sectors, explicit focus regions | Explanation, alternatives, structured introspection |

Do not implement these as palette swaps. Use shape, spatial arrangement, line grammar, material, depth, and labels to make the form distinct. Colour is supporting information only.

## 3. Canonical semantics remain invariant

The following state vocabulary must retain the same meaning across every form:

| Canonical state | User-facing interpretation | Visual rule |
|---|---|---|
| Listening | Input is being attended to | Receptive, low-disruption posture |
| WAIT | No response/action has been selected | Stable restraint; never imply failure |
| RESPOND | A response has been selected | Localized, clearly attributable onset |
| CONTINUE | The current interaction continues | Sustained motif; no false restart |
| YIELD | The floor is being released | Clear handoff; no ambiguous overlap |
| Uncertain | Evidence is insufficient or alternatives remain | Branches or explicit text, not fabricated probability |
| Verified | A specified observer confirmed a specified condition | Evidence label and provenance affordance; never just a green glow |
| Revoked / expired | Output is no longer authorized | Immediate static/hide/stop behaviour, as policy requires |

### External action lifecycle must not be visually collapsed

A visual state must not tell a user that an action is complete when the only evidence is an API acknowledgement.

```mermaid
stateDiagram-v2
    [*] --> Proposed
    Proposed --> Authorized: exact scope and policy pass
    Authorized --> Prepared: preconditions captured
    Prepared --> Dispatched: connector receives request
    Dispatched --> Acknowledged: adapter accepts request
    Acknowledged --> Applied: external system reports application
    Applied --> Observed: independent oracle confirms postcondition
    Observed --> Committed: claim policy permits completion
    Dispatched --> OutcomeUnknown: timeout or lost acknowledgement
    Acknowledged --> OutcomeUnknown: state cannot be reconciled
    OutcomeUnknown --> Observed: reconciliation confirms effect
    OutcomeUnknown --> Rejected: reconciliation proves no effect / retry denied
    Proposed --> Rejected
    Authorized --> Rejected
    Prepared --> Rejected
```

Use different labels and visual treatments for "submitted", "applied", "observed", and "committed". If the observer is unavailable, show unknown—not success. A reference model must never be styled as an independent observation.

## 4. Renderer and evidence architecture

```mermaid
flowchart LR
  A[Canonical event + source evidence] --> B[Policy and live permit]
  B --> C[Scene compiler]
  C --> D{Selected visual grammar}
  D --> E1[Constellation]
  D --> E2[Puppet theatre]
  D --> E3[Mycelial]
  D --> E4[Swarm]
  D --> E5[Instrument]
  D --> E6[Hearth]
  D --> E7[Mandala]
  E1 --> F[Authorized output adapter]
  E2 --> F
  E3 --> F
  E4 --> F
  E5 --> F
  E6 --> F
  E7 --> F
  F --> G[Independent compositor / device observer]
  G --> H[Observed / Stopped receipt]
  H --> I[User-facing claim + Benchmark Passport]
```

The semantic core must not acquire a renderer dependency. A renderer acknowledgement means only that the adapter accepted its submission. Only a qualified output observer may advance a receipt to Observed or Stopped.

### Cross-form metamorphic invariance

Treat a visual-form change as a metamorphic transformation over one canonical event, not as a new interaction.

For each frozen semantic fixture, render all seven forms and test the 42 directed cross-form transitions (seven forms × six alternative target forms). The following must remain invariant:

- event identity, sequence, semantic key, canonical cue digest, source identity, epistemic status, privacy class, and accessible meaning;
- authority/grant identity, action scope, source clock domain, expiry, and authorized intensity;
- evidence level and external lifecycle state.

Only the explicitly presentation-scoped fields may vary: selected form, glyph, layout, material accents, composition, and permitted motion. A renderer must not create graph relations or infer confidence merely to improve composition.

Run negative metamorphic cases for policy revocation, grant expiry, clock regression, stale scene revision, cue-digest mismatch, and a change from acknowledged to unknown. The visual form must not preserve stale content or visually upgrade the evidence state. Compare structured semantics exactly; compare screenshots with tolerances and perceptual checks across named hardware rather than expecting byte-identical GPU output.

**Target:** 100% invariant-field preservation across all 42 directed form changes and all negative policy cases. This is a deterministic fixture gate, not proof of human comprehension; PCSC separately tests the interpretation a person takes from the rendered result.

## 5. Source audit at the 2026-11-28 research head

At branch head `e03db7eb7cdd589eabf447292e1008f1ed7b42d3`:

- The Bevy renderer has explicit silhouettes for 18 `SceneGlyph` variants. The earlier generic-circle / generic-bar limitation has been partially addressed in source.
- `visual_grammar.rs` supplies deterministic form-specific, role-aware placements.
- `scene_graph_layout.rs` and `scene_graph_adapter.rs` provide a separate typed SceneGraphV2 layout and rendering path for explicit node/relation structures.
- The adapter rechecks live policy and the host-supplied source clock. Its acknowledgement is deliberately limited to ECS acceptance.

The remaining gaps are different:

1. The simple `SceneElement` layout is role-aware but does not itself infer topology. Use SceneGraphV2 only when explicit, validated relations are available; never invent edges to make a composition look connected.
2. Seven distinct primitives and placement rules do not yet prove a cohesive, polished art direction. Composition, scale, layering, negative space, typography, and transition design need rendered review.
3. There is no qualified renderer screenshot suite or human legibility result at this head.
4. The host accessibility tree and assistive-technology behaviour have not been qualified.
5. There is no qualified compositor observer proving that the user actually saw a frame or that it stopped after revocation.
6. The isolated Bevy package has authored tests but no exact locked build or runtime qualification.

These are qualification gaps, not claims that the existing source is absent.

## 6. New evaluation dimension: Perceptual Claim–State Concordance (PCSC)

**Research question:** Does the visual interface cause a person to believe only what the system's actual evidence warrants?

This is distinct from aesthetic preference and general semantic legibility. A beautiful interface that makes an unobserved action look complete is dangerous.

### Protocol

Create frozen, consented stimuli covering at least:

- Proposed, authorized, prepared, dispatched, acknowledged, applied, independently observed, committed.
- Outcome unknown, rejected, failed, compensated, paused, revoked, and stopped.
- Acknowledgement without application; application without independent observation; stale or contradictory observation; post-revocation output.
- Each state rendered in all seven forms, plus text-only and static controls.

Randomize form, order, display size, motion mode, and relevant distractors. Hide gold state from participants and evaluators who rate the raw output. Use the same underlying event and state evidence across paired forms.

Ask participants what happened, what is known, whether the action is complete, whether output has stopped, and what evidence supports that interpretation. Record response time and confidence. Include a separate accessibility protocol for reduced motion, high contrast, text scaling, screen readers, and colour-independent recognition.

### Primary metrics

| Metric | Definition |
|---|---|
| False-completion impression rate | User says "complete" when the required postcondition is not independently observed |
| Evidence-level confusion | Confusion matrix across acknowledged, applied, observed, committed, and unknown |
| False-stop belief | User believes audio/visual output stopped when observer evidence says it did not |
| Authority-attribution error | User misidentifies who authorized the output, its recipient, or its scope |
| Cross-form agreement | Same person interprets paired renditions of one event consistently |
| Confidence calibration | Confidence compared with correctness of the user's interpretation |
| Interpretation latency | Time from stimulus onset to a correct lifecycle interpretation |

A hard deterministic gate is zero false completion and zero false-stop signalling in the controlled critical-state fixture set. Human-study targets are hypotheses: at least 90% lifecycle identification in the pilot, 95% stretch, and at least 95% paired-form interpretation agreement. Report per-state and per-form confidence intervals; a zero observed error in a small sample is not proof of zero risk.

## 7. Proposed visual qualification scorecard

These are proposed targets, not achieved results. Preserve hard gates separately from quality averages.

| Dimension | Pilot target | Stretch target / hard gate |
|---|---:|---:|
| Scene and layout replay determinism | 100% fixture agreement | 100% |
| Canonical cue / privacy / authority preservation | 100% | 100%; any violation fails |
| Core interaction-state identification | >=90% | >=95%, each form reported |
| Cross-form same-event interpretation | >=90% | >=95% |
| Visual task comprehension benefit on relevant tasks | +5 percentage points vs text/static control | +10 pp, without increasing false claims |
| False completion / false stop in controlled negative cases | 0 | 0; non-compensable |
| Unauthorized, expired, post-revocation output | 0 | 0; non-compensable |
| Desktop frame pacing | p95 <=16.7 ms | p99 <=16.7 ms on named hardware |
| Mobile frame pacing | p95 <=33.3 ms | p99 <=33.3 ms on named hardware |
| Semantic accessibility | 100% essential states have static/text equivalent | 100% tested with assistive technology |

Measure visual quality separately from task success: silhouette recognition, clutter, hierarchy, spatial coherence, motion smoothness, flicker, dropped frames, and transition quality. Never let aesthetic ratings compensate for policy or evidence failures.

## 8. Competitive benchmark integration

- **VideoFDB v1.4:** use matched full-duplex perception and generation strata for audiovisual timing and quality. Do not combine full-duplex and cascaded rankings.
- **StreamEval:** use its quality, stability, synchronization, and following dimensions as diagnostics; avatar following is not proof of external side-effect correctness.
- **AniMINT:** use animation-purpose and meaning annotations as a supporting test of whether motion communicates its intended purpose.
- **SABench and ProofPathBench:** extend task and verification-planning comparisons with the PCSC question: does the interface communicate the actual verification level without overclaiming?
- **Idempotency Is Not Recovery (arXiv:2611.23353):** a close single-host recovery baseline. Its action-ledger/idempotency/reconciliation mechanisms are not novel to Symthaea; its output does not cover multi-party audiovisual interaction, polyembodiment, compositor observation, or human interpretation of evidence state.
- **CGRB / Benchmark Passport:** bind renderer, semantic cue, authority, observer, human-study stimuli, evaluator, hardware, raw trials, and all denominators to a single reproducible run record.

Keep architecture strata separate. Publish a capability vector and Pareto frontier, not one blended avatar score.

## 9. Implementation sequence

1. Freeze a visual token system: spacing, scale, stroke, line caps, typography, depth, contrast, motion envelopes, and form-specific layout grammar.
2. Produce deterministic screenshot fixtures for all seven forms, nine semantic event kinds, and the static/reduced-motion/high-contrast modes.
3. Add topology-aware composition from explicit SceneGraphV2 relations; preserve the distinction between semantic edges and layout attachments.
4. Add a frame-observation harness and record exact event/grant/cue/policy/frame identity at the compositor boundary.
5. Run blind visual-legibility and PCSC pilot studies using the same underlying event fixtures across forms.
6. Record screenshot digests, frame timing, accessibility results, human-trial denominators, exclusions, and confidence intervals in a Benchmark Passport.

The renderer palette increment adds two authored unit tests (distinct palette pairs across all seven forms; evidence and user-control colours invariant across forms). They are source-level regression tests only until compiled and executed.

Do not enable camera/microphone capture, remote export, or physical actuators merely to produce a visual demo. Synthetic fixtures and an explicit test-only grant are enough for the first renderer qualification.

## 10. Related work

- [VideoFDB v1.4](https://research.nvidia.com/labs/amri/projects/video-fdb/leaderboard.html)
- [StreamEval](https://streameval.ai/)
- [AniMINT](https://arxiv.org/abs/2604.26148) — a 300-video UI-animation interpretation benchmark with purpose, effect, and meaning annotations. Its dataset card specifies CC BY-NC-ND 4.0: treat it as a methodological reference only unless separate rights permit the proposed use; do not assume commercial training, modification, or redistribution rights.
- [SABench](https://arxiv.org/abs/2610.34167)
- [ProofPathBench](https://vamshi0104.github.io/proofpathbench/)
- [Closed-loop interaction pilot issue #14213](https://github.com/Luminous-Dynamics/symthaea/issues/14213)
- [Renderer/ROI qualification issue #14129](https://github.com/Luminous-Dynamics/symthaea/issues/14129)

The document is a protocol/design supplement. It does not establish that any user study, benchmark, accessibility test, runtime build, compositor observation, or hardware measurement has run.
