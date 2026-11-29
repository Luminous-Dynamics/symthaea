# MEL-DJ-013 — Counterfactual Musical Interventions and Transition Editing

**Protocol:** v0.1  
**Date:** 2026-11-29  
**Status:** Research protocol and synthetic fixture seed; implementation/qualification pending  
**Tracking issue:** [#14415](https://github.com/Luminous-Dynamics/symthaea/issues/14415)  
**Parent decision workstream:** [MEL-DJ-012 / #14387](https://github.com/Luminous-Dynamics/symthaea/issues/14387)  
**Programme:** [MEL-DJ-001 / #14239](https://github.com/Luminous-Dynamics/symthaea/issues/14239)

## 1. Thesis

Melothaea's Musical Transition Compiler should not only propose a good-sounding transition. It should understand and measure the consequences of each musical intervention it proposes.

For a baseline transition plan p, an intervention a, and the edited plan p' = a(p), the system must identify exactly what changed, what remained invariant, and what the resulting render did.

The primary benchmark question is:

> Can Melothaea correctly predict the musical consequences of changing exactly one declared control, without silently changing unrelated controls or evidence?

This is **counterfactual musical engineering**: transition edits become controlled, replayable interventions whose predicted and observed effects can be compared independently.

## 2. Ownership and boundaries

| Responsibility | Owner | MEL-DJ-013 role |
|---|---|---|
| Umbrella product architecture | #14239 / MEL-DJ-001 | Integrate programme outputs |
| Transition contracts and hard constraints | #14245 / PR #14267 | Reuse contract and source-local clocks |
| Beat-grid/tempo-map hypotheses | #14269 / PR #14317 | Reuse hypotheses and phase evidence |
| Rendered transition quality and DJ preference | #14272 / MEL-DJ-004 | Own renderer, listening and quality scorecards |
| Whole-set Pareto planning | #14275 / MEL-DJ-008 | Consume qualified edge outcomes |
| Copilot/agency causal evaluation | #14274 / MEL-DJ-006 | Own assistance and performer outcomes |
| Robust transition decisions | #14387 / MEL-DJ-012 | Supply admitted joint scenarios and decision dispositions |
| Audio source/event evidence | #14227 / MEL-HEAR-011 | Supply source-bound scene evidence |
| Set-valued musical references | #14365 / MEL-HEAR-019 | Supply admissible human/reference envelope |
| Likelihood calibration / EVSI | #14373 / MEL-HEAR-020 | Supply qualified measurement and prediction models |
| Sequential evidence acquisition | #14340 / PR #14370 / MEL-HEAR-018 | Supply receipt-bound actions |
| Multi-resource budgets | #14385 / MEL-HEAR-021 | Supply independent hard budgets |
| Transformation path semantics | #14144 / #14151 | Reuse generic transformation lineage |

MEL-DJ-013 adds only DJ-specific intervention isolation, counterfactual fixtures, expected/observed effect comparison, and an adapter to the existing evidence/transition contracts.

Do not create another generic optimizer, transformation graph, evidence ledger, EVSI engine, resource model, renderer, or human-study framework.

## 3. Intervention protocol

Each comparison binds a baseline plan and candidate plan to the same:
- source asset identity and digest;
- source-local support interval and clock mapping;
- intent and transition contract;
- analysis/evidence manifest;
- MEL-DJ-012 joint-scenario admission receipt;
- renderer binary/build and renderer configuration;
- stem, EQ and time-stretch implementation/configuration;
- output channel/sample-rate/loudness normalization policy;
- deterministic seed or explicitly declared nondeterminism protocol.

The only allowed plan differences are the target control and a predeclared dependency closure.

A target may be a fader/gain trajectory, stem role/gain, phrase offset, tempo curve, EQ parameter, transition family, protected-event rule, or another typed control already represented by the transition plan.

### 3.1 Exact isolation

For baseline p and candidate p':

1. Validate that both plans refer to the same source and source support.
2. Validate identical intent, analysis evidence, joint-scenario receipt, renderer and configuration.
3. Canonicalize the control maps.
4. Compute the exact changed-control path set.
5. Require it to equal the declared intervention set.
6. Require one target path for a single-control intervention.
7. Permit additional changed paths only when each belongs to a declared dependency closure with its own non-empty dependency-closure receipt reference.
8. Reject undeclared secondary changes.
9. Emit a deterministic isolation receipt containing changed and preserved control paths.
10. Only after isolation passes may the pair enter counterfactual rendering/effect evaluation.

A multi-control intervention is not a one-factor intervention. It must be declared as a bounded dependency group. A plan that changes no actual value is a NoOp, even when a sham intervention label is supplied. No causal effect may be attributed to a no-op.

### 3.2 Comparison invalidity versus plan rejection

Keep these outcomes distinct:
- **Isolation accepted:** the pair differs exactly as declared.
- **No-op:** no actual control value differs; the intervention did not occur.
- **Rejected pair:** an undeclared, missing or duplicated control change violates the intervention contract.
- **Invalid comparison:** source, source support, intent, analysis evidence, scenario receipt, renderer or renderer configuration differs. Outcomes cannot be attributed to the declared intervention.

A failed comparison is not evidence that the candidate transition is musically bad. It means the counterfactual experiment is invalid or improperly specified.

### 3.3 Receipt boundary

The receipt should carry source, plan, support, evidence, scenario, renderer, configuration and measurement identifiers.

A digest is an integrity commitment, not authentication. This adapter checks identifier presence and equality; canonical source/evidence/authority owners remain responsible for authenticating their receipts.

## 4. Expected and observed musical effects

Predicted effects and measured results must remain separate objects. Record each dimension independently:

- target-property change (bass energy, vocal overlap, phrase alignment, etc.);
- protected-property preservation;
- beat phase, tempo ratio and timing;
- loudness, true peak, clipping and energy trajectory;
- spectral balance and timbral movement;
- stem bleed and target-source fullness;
- transient, stereo and phase coherence;
- structural/phrase/event continuity;
- intent attainment for the declared transition family;
- renderer/analysis cost and latency;
- DJ preference and perceived musical coherence.

For every predicted/observed effect pair report:
- sign correctness;
- magnitude error in a declared unit;
- ranking/regret across candidate interventions;
- scenario-specific best/worst outcome;
- interval coverage/calibration only when the predictive model is independently qualified for the domain;
- missingness, abstention and out-of-domain state.

Prediction correctness and musical preference are separate scorecards. Melothaea may correctly predict a trade-off that the DJ does not like. Conversely, a preferred render does not prove the edit was isolated or the prediction was correct.

Do not create a weighted aggregate that allows a high preference score to hide an intervention-isolation failure or protected-property violation.

## 5. Transition families and musical intent

The intervention objective must be conditioned on declared intent.

Required families:
- smooth intro/outro blend;
- phrase handoff;
- vocal handoff / protected vocal;
- drop swap;
- breakdown swap;
- hard cut;
- ambient/drone bridge;
- tempo ramp / variable-tempo transition;
- deliberate contrast / energy reset.

A universal smoothness objective is invalid as a universal evaluator: hard cuts and intentional contrasts can be correct under their declared intent.

## 6. Synthetic exact-truth oracle

Begin with deterministic two-track generated signals and symbolic/known control plans. No licensed commercial audio or locked MIREX data is needed for the first milestone.

Required fixtures:
1. one-factor incoming bass-gain change;
2. one-factor vocal protection / phrase handoff;
3. exact-beat, sub-beat and phrase-boundary offsets;
4. tempo-ramp-only edit with phase anchors fixed or explicitly dependency-grouped;
5. one-stem realization swap;
6. smooth blend versus hard cut under different intent;
7. identical plan / null intervention;
8. sham target label with unchanged value;
9. unrelated secondary control change;
10. undeclared dependency cascade;
11. declared dependency group with receipt;
12. source digest or source-support mismatch;
13. renderer binary/configuration mismatch;
14. repeated same-plan render with declared nondeterminism;
15. protected-property exploit (improve a proxy while violating a hard invariant);
16. scenario-dependent intervention outcome inherited from MEL-DJ-012;
17. out-of-domain or missing effect reference;
18. canonical control/input-order permutation.

Synthetic fixtures establish isolation and decision-algorithm correctness only. They do not prove real-audio generalization or DJ preference.

## 7. Baselines and matched experiments

Use identical sources, source windows, renderer builds/configurations, transition intents, target perturbations, candidate budgets and output normalization:

1. fixed/manual crossfade;
2. deterministic rule-based edit;
3. single-hypothesis edit prediction;
4. multi-hypothesis planning without counterfactual isolation;
5. counterfactual planner without MEL-DJ-012 scenario admission;
6. MEL-DJ-012-admitted counterfactual planner;
7. exhaustive synthetic oracle;
8. human DJ expected-effect prediction;
9. human DJ observed edit and final preference, measured separately.

MixWeaver and DJtransGAN belong primarily to MEL-DJ-004's rendered transition tournament. Use them here only when their editable inputs and control trajectories permit a matched intervention experiment. If not, disclose the comparison as unavailable rather than fabricating a protocol match.

## 8. Scorecard and proposed initial gates

| Dimension | Initial target |
|---|---|
| One-factor isolation | 100% exact changed-path agreement on known-answer fixtures |
| Dependency closure | 100% declared group agreement; zero undeclared secondary changes |
| Null/sham handling | 100% recognized as no-op; no causal-effect claim |
| Source/renderer binding | 100% rejection of mismatched source/support/renderer/config |
| Protected properties | Zero hidden hard-invariant regressions on exhaustive synthetic cases |
| Effect sign | 100% agreement on analytically known synthetic effects |
| Effect magnitude | Report MAE/normalized error by intervention family; set real-audio target after pilot |
| Scenario robustness | Exact agreement with MEL-DJ-012 disposition per admitted scenario |
| Determinism | 100% canonical receipt equality under control/input-order permutations |
| Evaluator integrity | Mutation tests detect proxy gaming and evaluator leakage |
| Human outcomes | Crossed/blinded held-out DJ study; no SOTA claim before preregistered inference |
| Cost | p50/p95/p99 render+analysis latency, CPU/RAM; energy only when measured |

Keep exact synthetic truth, controlled physical evidence, human reference envelopes, and human preference populations separate.

## 9. Research hypotheses to falsify

H1. Exact intervention isolation reduces untracked side effects and increases replayability compared with unconstrained generated control curves.

H2. Counterfactual effect predictions reduce DJ correction time/manual edits versus suggestion-only assistance under matched tasks.

H3. MEL-DJ-012 joint-scenario admission reduces false-safe effect predictions under tempo, phrase and stem-role ambiguity.

H4. Intent-conditioned transition families improve intent attainment and preference over universal smoothness objectives for hard cuts and deliberate contrast.

H5. Bleedless and Fullness provide complementary stem-intervention evidence beyond SDR alone.

H6. Prediction quality and final DJ preference are distinct outcomes and must not be optimized as if interchangeable.

H7. Portable intervention sidecars reduce migration friction and preserve declared supported metadata without destructive source mutation.

No result is presumed. Each hypothesis requires a positive control, negative control, failure taxonomy and held-out evaluation.

## 10. Research context and competitive implications

MixWeaver (ISMIR 2026) formulates stem-wise gain transitions as structured discrete optimization and reports more than 2,000 transition pairs. Its post-review statement acknowledges that its current objective targets smooth intro/outro blending, that abrupt/hard-cut transitions may be unfairly penalized, that its listening study was not MUSHRA, and that its collection is not public. It is an important comparator, not a universal transition benchmark.

The TISMIR 2026 MVSep Quality Checker introduces complementary Bleedless and Fullness measures for non-target bleed and missing target content. This supports evaluating stem interventions as a trade-off vector rather than relying on SDR alone.

DJtransGAN's differentiable EQ/fader GAN is an older learned-transition comparator. Melothaea's differentiation should be independently qualified control isolation, intent-conditioned effects, uncertainty propagation and replayable provenance—not merely replacing its generator.

Public references:
- MixWeaver, ISMIR 2026: https://ismir2026program.ismir.net/poster_428.html
- MVSep Quality Checker / TISMIR 2026: https://doi.org/10.5334/tismir.366
- DJtransGAN / ICASSP 2022: https://arxiv.org/abs/2110.06525

## 11. Delivery sequence

### P0 — deterministic isolation contract
1. Freeze intervention/pair/receipt schema.
2. Add one-factor, no-op, sham, source/config mismatch, dependency-group, valid/invalid conditional-selection and order-invariance fixtures.
3. Implement a pure Rust isolation validator that consumes source-bound plan snapshots.
4. Emit deterministic receipts with exact changed/preserved control paths and evidence references.
5. Add strict JSON fixture replay and mutation tests.

### P1 — counterfactual effect evaluation
1. Connect accepted intervention pairs to MEL-DJ-004's offline renderer.
2. Freeze effect metrics and typed units by transition family.
3. Compare predicted and observed effects with independent measurement receipts.
4. Add protected-property and evaluator-exploitability mutation tests.
5. Run synthetic exact-truth tournaments and publish per-family results.

### P2 — DJ preparation workflow
1. Expose before/after controls, predicted outcomes, preserved properties and uncertainty.
2. Support branch, compare, audition, reject, undo and replay.
3. Keep preference feedback distinct from model-truth labels.
4. Integrate only after the causal/agency owner defines the human evaluation.

### P3 — real-audio and live integration
1. Use rights-cleared held-out tracks and source-master separation.
2. Preregister crossed DJ/track/intervention/session/rater studies.
3. Keep native playback/device qualification under MEL-DJ-005.
4. Do not infer live performance from offline render evidence.

## 12. Industry and research comparison register

The dated public competitor/research snapshot and the matched benchmark scorecard are maintained at [MEL-DJ Industry and Research Comparator Snapshot — 2026-11-29](MEL_DJ_INDUSTRY_AND_RESEARCH_COMPARATOR_SNAPSHOT_2026-11-29.md). Use exact vendor versions and tested device profiles; do not infer performance parity from documented feature presence.

## 13. Current claim ceiling

The MEL-DJ-013 stacked branch now contains a pure Rust intervention isolation validator at research/mel-dj-robust-transition-v0-1/src/intervention.rs, plus a nineteen-case strict JSON fixture replay. The validator distinguishes single-control isolation, declared dependency groups and no-op; it checks source/support/intent/analysis/scenario/renderer identity, carries plan/decision/evidence identifiers, and requires a changed plan digest with an unchanged non-control payload digest. It checks declared digest references and equality but does not authenticate or recompute external digests. The module contains 20 authored Rust tests, including a positive case proving that a conditionally qualified plan may be edited only when both sides carry explicit selection receipts; no local Rust toolchain is available, so no compile/test/Clippy pass is claimed.

This protocol and validator do not establish an implemented transition renderer, stem separator, predictive effect model, DJ preference result, hardware/runtime qualification or SOTA result. A passing synthetic oracle can establish only structural isolation correctness under its declared input contract. Real-audio, human and live claims need their own qualification evidence.
