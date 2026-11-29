# MEL-DJ-012 — Robust Musical Transition Decisions Under Perceptual Uncertainty

**Protocol:** v0.1  
**Date:** 2026-11-29  
**Status:** Research specification; implementation and qualification pending  
**Programme:** [MEL-DJ-001 / #14239](https://github.com/Luminous-Dynamics/symthaea/issues/14239)  
**Tracking issue:** [#14387](https://github.com/Luminous-Dynamics/symthaea/issues/14387)

## 1. Executive thesis

Melothaea should not qualify a transition because it works under one selected beatgrid, one source-separation result, one phrase boundary, or one annotator's preferred interpretation. It should qualify the decision against the exact set of jointly admissible interpretations supported by the source evidence.

The central shift is:

> From point-estimate mixing to robust, evidence-bounded musical decisions.

A transition proposal should state what it preserves, what it changes, the evidence and interpretations on which that claim depends, the conditions that would invalidate it, and whether an additional measurement is worth its actual resource cost. Where the evidence does not support a defensible claim, Melothaea should expose the uncertainty and return the decision to the DJ.

This is a DJ-specific integration layer. It must reuse the existing auditory evidence, source/event, reference-envelope, likelihood-calibration, sequential-measurement and resource-budget owners. It must not create parallel general-purpose versions of those systems.

## 2. Current architecture and ownership

| Concern | Existing owner | Melothaea DJ responsibility |
|---|---|---|
| Source audio, time support, analysis provenance | #14227 / MEL-HEAR-011 | Consume immutable evidence references |
| Musical property identity and FLIP/STAY | #13908 | Declare properties the transition must preserve or change |
| Perception / audio reasoning / oracle separation | #14147 | Keep audio-only and oracle-assisted evidence distinct |
| Generic transformation paths | #14144 / #14151 | Specialize existing transformation semantics |
| Transition contract and hard constraints | #14245 / PR #14267 | Consume and bind the validated contract |
| Beat-grid hypotheses and phase/tempo binding | #14269 / PR #14317 | Evaluate all admissible grid scenarios |
| Transition rendering and human-quality evaluation | #14272 | Supply intent-conditioned outcome measurements |
| Set trajectory planning | #14275 | Consume only qualified or explicitly conditional edges |
| DJ copilot, preview and agency | #14274 | Expose uncertainty and preserve director authority |
| Native source-media runtime | #14279 | Keep execution qualification separate |
| Annotator observations and reference envelopes | #14365 / PR #14367 | Consume admissible interpretations and dispositions |
| Likelihood calibration / achieved EVSI | #14373 | Use only qualified, in-domain probability models |
| Receipt-bound sequential measurement | #14340 / PR #14370 | Request/reconcile evidence acquisition through its receipts |
| Multi-resource active-listening policy | #14385 | Respect independent resource budgets |
| Global comparison ledger | #10417 | Register benchmark protocol and dated comparators |

**No duplication rule:** do not fork reference-envelope types, likelihood calibration, EVSI, generic action receipts, resource vectors, source evidence, or generic transformation algebra. Any missing adapter should be proposed to its owning workstream before a parallel type is introduced.

## 3. Paradigm shifts

### 3.1 From a single selected interpretation to a joint admissibility envelope

A beatgrid, phrase boundary, stem role, source attribution or musical-property label may have multiple admissible interpretations. The system should preserve those alternatives and their dependencies.

Do not blindly form a Cartesian product of all possible beatgrid, phrase, stem and reference interpretations. That can create impossible combinations. Represent the **jointly admissible scenario set** supplied by the evidence owners:

    Ω = {ω1, ω2, …, ωn}

Each scenario is a coherent, source-bound combination of hypotheses and reference interpretations, with its own provenance and support. Its existence does not imply a calibrated probability.

### 3.2 From compatibility scores to executable transition contracts

Track-level key/BPM similarity is only a coarse prior. A transition is an operation with:
- immutable source identities and source-local clocks;
- selected or alternative grid/phrase hypotheses;
- transition mode and execution window;
- protected events and musical properties;
- authorized changes and prohibited changes;
- gain, routing, time-warp and EQ proposals;
- preconditions, postconditions, evidence dependencies and expiry;
- independent validation and replay evidence.

A candidate that violates a hard precondition must not be rescued by a high soft quality score.

### 3.3 From universal smoothness to intent-conditioned transition families

A smooth blend is only one transition grammar. The objective must be selected by intent and transition family: smooth blend, phrase handoff, vocal handoff, drop swap, breakdown swap, hard cut, ambient bridge, tempo-ramp, or deliberate contrast. Hard cuts and intentional contrast must not be penalized as though every transition should minimize discontinuity.

### 3.4 From one-pass analysis to active musical perception

When uncertainty changes the decision, the system should consider whether another analysis is useful: inspect a longer region, use a different time-frequency view, run another stem model, request a DJ annotation, or compare an alternative grid. This is an information-acquisition decision, not a default request to run every expensive model.

Only use likelihoods that have been independently calibrated for the declared domain. Predicted EVSI must later be checked against achieved decision-risk reduction and measured costs. A normalized probability table is not evidence of calibration.

### 3.5 From a single gold label to reference evidence envelopes

Real musical interpretation can be ambiguous. Independent annotations, adjudications and admissible interpretations must remain inspectable. A vote fraction is an agreement statistic, not automatically a probability of physical truth. Synthetic exact truth, controlled physical evidence and human reference envelopes are distinct benchmark populations.

### 3.6 From one scalar score to a feasible Pareto set

Keep hard constraints separate from soft objectives. Preserve trade-offs among intent attainment, property preservation, energy/timbre trajectory, diversity, novelty, workload and resource costs. Do not let an arbitrary weighted sum compensate for a hard violation or erase a DJ's artistic choice.

### 3.7 From recommendation acceptance to causal DJ benefit

A good copilot is not one whose suggestions are accepted most often. It is one that improves predeclared DJ outcomes while preserving workload, agency, ownership, override and undo. Use matched no-preview, post-hoc, yoked, forecast and steerable-forecast study arms, reusing #14274 and its generic causal-study owners.

### 3.8 From hidden automation to a portable and replayable musical transformation

A plan should be a versioned, portable sidecar over source media—not a destructive rewrite of source files or a proprietary database mutation. Preserve original assets, exact transformations, analysis references, user edits, approvals and execution receipts. A later renderer should be able to replay the same plan or explain why it cannot.

## 4. Decision model

Let:
- p be a candidate transition plan;
- I be the DJ's explicit musical intent;
- Ω be the jointly admissible scenario set;
- C(p, ω) be its hard-constraint predicate under scenario ω;
- L(p, ω, I) be a vector of soft musical losses / outcomes;
- A be the available measurement actions;
- r be the remaining typed resource budget.

For every candidate, evaluate every scenario in the declared envelope. Retain the per-scenario result; do not collapse it into a mean.

The candidate input must also carry an explicit joint-scenario-set admission status and a non-empty admission-receipt reference. Only `AdmittedComplete` supports robust or conditional qualification. `Incomplete` and `Rejected` sets cannot produce either qualification disposition. An incomplete set may trigger further evidence acquisition only when a calibrated, receipt-bound action explicitly declares that it addresses the scenario-coverage gap and all hard resource budgets are feasible. The Rust prototype verifies that the admission receipt reference is present and carries it into the decision receipt; it does **not** authenticate the receipt or independently prove scenario-set completeness. Measurement evidence receipt references are likewise required and carried into the result when an action is recommended, but not authenticated here. Those attestations remain with the canonical evidence/admission owner.

### 4.1 Hard feasibility

    F(p) = {ω ∈ Ω : C(p, ω) = true}

- If F(p) = Ω, the candidate may be **RobustlyQualified**, provided evidence is complete, in-domain and sufficient for each required claim.
- If ∅ ⊂ F(p) ⊂ Ω, the candidate may be **ConditionallyQualified**, with exact supporting and invalidating scenario IDs displayed. It must not be presented as robust.
- If F(p) = ∅, or a required property is not identifiable or supported, the candidate is not qualified; return an explicit abstention/rejection reason rather than a positive recommendation.

This is a conservative evidence rule, not a probability estimate.

### 4.2 Soft outcomes and uncertainty

For each candidate, report:
- per-scenario outcome vectors;
- best and worst admissible outcomes for each dimension;
- the set of scenarios in which a protected property is preserved, changed or not estimable;
- missing evidence and unsupported claims;
- any Pareto-dominance relationships under declared objectives.

Best/worst envelope values are bounds over the declared scenario set. They are not confidence intervals or probabilities of physical truth.

### 4.3 Probability-based objectives

Expected loss, chance constraints or tail-risk metrics such as CVaR are allowed only when:
1. the prior and conditional likelihood model are versioned and bound to the same evidence/action/domain;
2. MEL-HEAR-020 has qualified calibration on relevant held-out domains;
3. the measurement action and cost model are bound to exact implementation, configuration and support;
4. uncertainty and sample counts are reported.

Probability-based optimisation may shape soft preferences, but it may never relax hard transition-contract invariants. Annotator vote fractions must not be used as physical-truth priors without separate calibration.

### 4.4 Value of additional evidence

A measurement action is eligible only when:
- its exact source digest and time/frequency support are bound;
- its analysis implementation, configuration and model/checkpoint are identified;
- its likelihood model is admitted and calibrated for the declared environment;
- its possible outcomes are complete under the action contract;
- its predicted and actual resource profiles use declared units;
- the remaining budget satisfies every independent hard resource bound.

Use the receipt-bound sequential planner (#14340) and vector-budget owner (#14385). Failed, cancelled, retried or contradictory measurements still consume resources and remain in the append-only attempt history. Missing telemetry is unknown, never zero or free.

## 5. Planning dispositions and DJ interaction

Each candidate receives exactly one primary disposition, plus typed reasons and supporting scenario IDs:

| Disposition | Meaning | DJ-facing behaviour |
|---|---|---|
| RobustlyQualified | All jointly admissible scenarios satisfy hard constraints and required claims are supported | Show outcome envelope, assumptions and preserved/changed properties |
| ConditionallyQualified | Feasible only under a proper subset of admissible scenarios | Show exact condition and invalidating alternatives; require explicit DJ choice |
| EvidenceAcquisitionRecommended | A calibrated, receipt-bound measurement has positive decision value and fits every hard resource budget | Explain what uncertainty it could resolve, expected benefit, cost and expiry |
| Abstained | Evidence is incomplete, ambiguous beyond the declared claim, out of domain, contradictory, miscalibrated, or no admissible measurement can resolve it | Do not fabricate a recommendation; ask for evidence or leave the decision to the DJ |

A candidate that is hard-invalid in every admissible scenario must carry the reason **no_feasible_scenario** and must never be displayed as a qualified option. This is distinct from a lack of evidence; keep both reasons visible.

A disposition is not execution authority. Playback, routing, controller actions and live automation require the separate runtime and authority gates. The DJ may accept, steer, veto, branch, defer, replay or undo; Melothaea does not infer persistent authority from a previous choice.

## 6. Musical Transition Compiler integration

The compiler becomes a decision pipeline:

1. **Intent specification:** parse explicit preserve/change goals, transition family, protected events, timing preferences and hard constraints. Keep the DJ's authored intent separate from inferred preference.
2. **Evidence admission:** bind immutable source digests, analysis versions, source-local support, grid/phrase/stem hypotheses, reference envelopes, uncertainty and dispositions.
3. **Candidate generation:** create multiple transition programs using deterministic rules, graph optimisation, stem/role-aware optimisation and learned proposals where licensed and measurable.
4. **Scenario evaluation:** independently evaluate all candidates over the jointly admissible scenario set. Reject hard-invalid candidates; preserve conditional cases.
5. **Evidence acquisition:** when appropriate, compare the value and full resource cost of additional analysis using calibrated likelihoods and receipt-bound observations.
6. **Pareto selection:** return non-dominated candidates by intent, musical outcomes, preservation, diversity and resource dimensions. Do not produce a universal scalar ranking.
7. **Independent qualification:** a separate validator checks source identity, clocks, alignment, protected properties, gain/routing bounds, clipping/loudness, time-stretch constraints, evidence and expiry.
8. **Compilation and rehearsal:** emit a portable, versioned transition program and deterministic offline render/replay receipt. A preview is not live-performance qualification.
9. **DJ-directed execution:** only a separately qualified native runtime may execute the program after fresh bounded authority and device-profile checks.
10. **Post-set learning:** record what was accepted, edited, rejected, undone or changed by the DJ, with explicit consent and scope; do not treat acceptance as ground truth.

The candidate generator and independent qualifier should not share an unchecked single score path. Use oracle separation and mutation tests so the generator cannot trivially exploit the evaluator.

## 7. Deterministic oracle programme

The first implementation should be small and exhaustive, not model-heavy. The reference oracle enumerates finite scenario/candidate/action spaces and returns exact expected dispositions and feasible Pareto sets.

Required synthetic fixture families:

1. **Beat-grid disagreement:** same source, two admissible grid hypotheses with different local phase/tempo; candidate valid only under one.
2. **Tempo-ratio counterexample:** equal phase but incompatible tempo at transition anchors; hard validator must reject.
3. **Phrase-boundary disagreement:** alternate vocal phrase starts create different collision outcomes.
4. **Stem-role ambiguity:** a proposed bass-preserving transformation cannot be certified while role attribution remains unresolved.
5. **Reference-envelope ambiguity:** two admissible human interpretations; no majority-vote coercion.
6. **Not-estimable property:** the source does not support the property claim; abstain rather than treat missing as negative.
7. **Uncalibrated likelihood:** structurally normalized but intentionally biased probabilities; probability-based planning must not treat them as qualified.
8. **Complementary measurement:** neither action alone resolves the task but a two-step receipt-bound sequence does; compare with a redundant probe.
9. **Resource-vector conflict:** fast/high-memory action versus slower/low-memory action under independent hard caps; scalar weighted cost must not hide a breach.
10. **Actual overrun / contradiction:** measured cost exceeds prediction or an observation is impossible under the model; retain the receipt, stop/reconcile, and do not silently renormalize.
11. **Soft-score exploit:** a high preference score cannot compensate for a hard protected-vocal or clipping violation.
12. **Intentional contrast:** a hard cut or energy reset is valid under its declared intent and is not penalized by a universal smoothness term.
13. **Order invariance:** permuting candidate, scenario and reference input order does not change the result or canonical receipt.
14. **Dominance and ties:** exact Pareto frontier matches exhaustive enumeration with deterministic tie-breaking.
15. **Invalid scenario combinations:** mutually incompatible hypothesis combinations are excluded by the joint support model, not invented through a naive Cartesian product.

Fixtures should identify which truths are exact synthetic generator facts and which are scenario-envelope claims. No MIREX test audio, private labels or third-party audio should be added to the repository.

## 8. Synthetic oracle fixture seed

The fixture seed and JSON Schema are checked in, and the Rust test harness now deserializes the same JSON file via `include_str!` and replays each case through the decision kernel. Fixture root, case, scenario and measurement structures use strict unknown-field rejection. The permutation case compares the complete decision receipt, including scenario-set and measurement evidence references.

Files:

- `benchmarks/mel/fixtures/mel-dj-012-robust-transition-v0-1/cases.json`
- `benchmarks/mel/schemas/mel-dj-012-synthetic-oracle-v0.1.schema.json`

The eleven cases cover conditional grid-dependent feasibility, robust qualification, no-feasible-scenario abstention, calibrated complementary measurement, normalized-but-uncalibrated likelihood rejection, not-estimable protected properties, preservation of joint support, input-order invariance, incomplete scenario-set abstention, targeted measurement that addresses missing joint-scenario coverage, and rejection of a generic probe that cannot address that gap. They intentionally contain no likelihood probabilities or real-audio labels. The Rust unit-test harness now deserializes and executes these cases through the decision kernel; no execution pass is claimed until exact-head CI completes.

## 9. Benchmark scorecards

Keep MEL-DJ-012 distinct from beat estimation, rendered transition quality and native runtime.

| Dimension | Metric | Initial acceptance target |
|---|---|---|
| Hard safety | False-safe RobustlyQualified rate | 0 on exhaustive synthetic fixtures |
| Disposition | Exact disposition and reason agreement vs oracle | 100% on finite known-answer fixtures |
| Scenario reasoning | Per-scenario feasibility and property outcome agreement | 100% on exhaustive synthetic fixtures |
| Determinism | Output/receipt equality under input permutations | 100% on frozen fixtures |
| Pareto search | Exact feasible frontier recovery | 100% on bounded exhaustive cases |
| Selective behaviour | Risk vs coverage by disposition and domain | Report full curves; no universal threshold before pilot |
| Calibration | NLL, Brier, reliability, ECE, slope/intercept by action/domain | Inherit #14373; no probability-based claim before qualification |
| Active evidence | Predicted vs achieved EVSI, regret and realized cost | Inherit #14373/#14385; compare with exact small-state oracle |
| Robust quality | Best/worst admissible outcomes per musical dimension | Report all dimensions; no universal aggregate |
| Human outcome | Intent attainment, blinded preference, correction burden, workload and agency | Preregister after pilot and crossed-sampling power simulation |

**The zero false-safe target is the central gate.** A system that abstains frequently may be inconvenient, but a system that confidently labels a hard-invalid transition as robustly safe is untrustworthy. Coverage and usability therefore matter, but only after false-safe behaviour is controlled.

### Benchmark separation

- MEL-DJ-007: audio-to-beat/downbeat and tempo-map estimation.
- MEL-DJ-002: transition contract correctness.
- MEL-DJ-012: whether a candidate decision is justified under uncertainty.
- MEL-DJ-004: how the rendered transition sounds and whether DJs prefer it.
- MEL-DJ-008: quality of a whole-set trajectory over qualified/conditional edges.
- MEL-DJ-006: causal benefit, workload and agency of the DJ copilot.
- MEL-DJ-005: actual native runtime reliability on named device profiles.

No composite score may compensate for failure in another qualification suite.

## 10. Comparative tournament and SOTA claims

### 9.1 Baseline arms

Use identical source evidence, candidate budgets, transition windows, intent declarations and output render settings for:

1. Fixed linear/equal-power crossfade.
2. BPM/key heuristic with phrase alignment.
3. Transparent deterministic rule-based transition.
4. Point-estimate planner using one selected grid/role/phrase.
5. Uncalibrated expected-value planner as a negative control.
6. Robust feasibility across joint admissible scenarios.
7. Robust feasibility plus calibrated soft-risk optimisation.
8. Receipt-bound active evidence acquisition with calibrated likelihoods and independent vector budgets.
9. Exhaustive finite-state oracle on small synthetic cases.
10. Human DJ preparation and decision workflow on rights-cleared material.

For rendered-quality comparisons, include MixWeaver reconstruction/reproduction where source code, data, weights and rights permit; otherwise register a disclosed method reconstruction with a deviation register. Include DJtransGAN only when implementation, weights, license and compute allow protocol-matched evaluation. Do not call a reconstruction an exact reproduction.

### 9.2 What the existing literature does and does not establish

MixWeaver (ISMIR 2026) is a valuable transition-optimisation comparator, not an established all-purpose DJ benchmark. It reports over 2,000 transition pairs and optimizes stem-wise gain trajectories, alignment, overlap, smoothness and energy stability. Its post-review disclosure notes no direct DJtransGAN comparison, smooth intro/outro emphasis, a non-MUSHRA listening study, and a non-public personal-library collection. Those limitations make transition-family and public-reproducibility coverage essential.

The MIREX JSIR beat cohort is an estimator benchmark, not a transition-quality benchmark. The reported Beat This! reference values (beat F1 94.70, CMLt 83.50, downbeat F-measure 87.27) belong to that cohort and scoring protocol. JSIR requires valid regions to be scored independently and duration-weighted. Keep the unresolved five-second trim clock-origin question explicit until it is confirmed against the exact annotation/evaluator representation. Do not claim JSIR equivalence from full-track or pooled-event scoring.

### 9.3 Stem quality: separate bleed from missing content

Do not judge stem separation by SDR/SI-SDR alone. The November 2026 MVSep Quality Checker research introduces two complementary dimensions: **Bleedless** for unwanted non-target source bleed and **Fullness** for missing target-source content. A stem can suppress interference while also deleting wanted material, or retain wanted content while leaking other sources. Report both dimensions alongside SDR/SI-SDR, reconstruction residual, phase/stereo consistency, transient preservation, event/role accuracy, latency and compute. These are separate measurements, not a single quality number. See [Solovyev et al., TISMIR 2026](https://doi.org/10.5334/tismir.366).

### 9.4 Industry parity vs differentiation

| Product | Dated public release / documented capabilities | Melothaea response |
|---|---|---|
| rekordbox 7.2.20 (19 Nov 2026) | Four-stem VOCAL/INST/BASS/DRUMS control, AI vocal-position detection, cue-personalisation workflows, Mix Point Link and cloud library sync | Parity and lawful interoperability; differentiate through evidence-bounded edits, role confidence and portable intent |
| Serato DJ Pro 5.1.0 | Current download lists 5.1.0; 5.0 introduced Lucid Beatgrids (automatic tempo tracking), Open Streaming and Cue Loops | Compare phase tracking and reacquisition under drift; do not claim variable BPM as unique |
| Traktor Pro 4.5.1 | Four-deck professional workflow, flexible beatgrids, stem separation, DVS and broad controller mapping | Match transport/control reliability; differentiate in robust scenario planning and set intelligence |
| Engine DJ 5.3.0 (5 Nov 2026) | Third-party playlist import/reimport from Serato, Apple Music/iTunes, rekordbox and Traktor; export is gated while stems are rendering | Treat round-trip portability and explicit metadata-loss reports as parity; extend with sidecars and replay receipts |

This is a dated public capability snapshot, not proof of equal feature quality or universal hardware compatibility. Exact release evidence is available from the [rekordbox 7.2.20 release notes](https://rekordbox.com/en/2026/11/rekordbox-v7220-release-information/), [Serato DJ Pro downloads](https://serato.com/dj/pro/downloads), [Traktor Pro 4 feature page](https://www.native-instruments.com/products/traktor-pro) and [Engine DJ 5.3.0 downloads/release notes](https://enginedj.com/downloads). Record exact release, OS, hardware, subscription and tested workflow for each comparison.

### 9.5 Defensible leadership claims

A real SOTA claim must be earned independently in at least one narrow scorecard. Good candidate claims:
- lower false-safe rate at equal or better useful coverage;
- more accurate conditionality and abstention under variable-tempo, phrase or stem ambiguity;
- better intent-preserving rendered transitions across transition families;
- lower DJ correction burden without degrading agency;
- better Pareto trade-offs between quality, latency, compute and human review;
- portable, reproducible transitions with zero unexplained loss in declared supported metadata.

Do not claim global superiority from a synthetic oracle, one transition cohort, a single DJ preference study, or a high average that hides a failing slice.

## 11. Experiment design and governance

For the later human and real-audio phases:
- Cross DJs, source tracks/masters, transitions, sessions, transition families and raters. Hold out complete source masters and performers/sessions where possible.
- Separate controlled generator truth, controlled physical evidence and human-reference envelopes.
- Use blinded pairwise preference with a no-preference option, expert intent rubrics and inter-rater reliability diagnostics.
- Preregister hypothesis, exclusions, estimand, analysis model, sample size and stopping rules before opening a locked test.
- Power the design using crossed-effect simulation; treat DJ, track, transition and rater clustering explicitly.
- Freeze model/checkpoint/configuration hashes, candidate/search budgets, sample clocks, stem engine settings, loudness normalisation, renderer and playback chain.
- Publish calibration, coverage, missingness, domain composition, confidence intervals and failure taxonomy.
- Keep GTZAN and SMC MIREX test sets locked under their published restrictions. Never use test labels for training, validation, model selection or parameter tuning.
- Obtain explicit rights/consent for all audio, annotations, recordings and human-study data. Do not copy proprietary library databases or platform APIs.

## 12. Failure taxonomy

At minimum, classify:
- wrong beat/downbeat hypothesis;
- local tempo-map or phase mismatch;
- phrase/section boundary ambiguity;
- meter or half/double-time ambiguity;
- harmonic/melodic conflict;
- vocal overlap or protected-event collision;
- source/stem misattribution, bleed or target-content loss;
- transient/phase/stereo/formant damage;
- unintended loudness/energy discontinuity or clipping;
- wrong transition family / intent mismatch;
- model likelihood miscalibration or domain shift;
- incomplete/invalid evidence or reference;
- invalid resource estimate, telemetry gap or budget overrun;
- stale source/analysis/model/action receipt;
- unauthorized execution, stale controller event or runtime failure;
- metadata/sidecar migration loss;
- evaluator exploitation or selection-pressure overfitting.

Separate an algorithm failure from an unobservable property, invalid reference, unsupported domain and infrastructure failure.

## 13. Delivery sequence

### P0 — specification and deterministic logic
1. Review the mapping to #14365, #14373, #14370 and #14385.
2. Freeze the jointly admissible scenario representation and disposition rules.
3. Author small, exhaustive synthetic fixtures and independent oracle.
4. The candidate input now requires a joint-scenario admission status and non-empty receipt reference. Incomplete/rejected sets cannot be called robust or conditional. Measurement offers also require a non-empty evidence-receipt ID; when recommended, the decision receipt carries the exact scenario-set and measurement evidence references. This prototype checks presence only; canonical receipt authentication/completeness remains with the owning evidence system.
5. A first dependency-free Rust decision-kernel prototype now exists at `research/mel-dj-robust-transition-v0-1/`. It evaluates the explicit joint scenario set, implements the four dispositions, preserves scenario-level outcomes, and contains 21 authored unit tests. Its types are adapter-local research types, not production protocol replacements.
6. Add schema, canonical deterministic receipt, mutation tests and exact-head workflow. A dedicated Rust 1.96 workflow is now checked in at `.github/workflows/mel-dj-012-robust-transition.yml`.
7. Before production integration, map the prototype to canonical source/reference/likelihood/resource contracts and bind the external receipt IDs to verified canonical evidence. The checked-in JSON fixture is now consumed by the Rust test harness.

### P1 — offline integration
1. Consume real versioned beat-grid and auditory-scene evidence references.
2. Add counterfactual transition proposals (one control changed at a time).
3. Add intent-conditioned transition-family objectives and per-scenario Pareto outcomes.
4. Connect to the offline renderer and independent quality evaluation.
5. Run matched baseline tournaments on lawful held-out audio.

### P2 — DJ workflow
1. Show robust/conditional/abstained states in Prepare and Mix Plan.
2. Make alternatives, assumptions, protected properties and evidence gaps inspectable.
3. Add explicit accept/steer/veto/branch/replay controls.
4. Connect to the DJ copilot causal study.

### P3 — runtime and field qualification
1. Compile accepted plans to a native runtime graph.
2. Preserve the separate control/data/evidence planes.
3. Run named-device offline-to-live staged qualification and fault injection.
4. Never infer device or controller qualification from a web UI, offline render or synthetic fixture.

## 14. Current status and explicit claim ceiling

The MEL-DJ-012 branch now contains a research specification, eleven synthetic JSON fixture cases/schema, a standalone Rust decision-kernel prototype, and a dedicated exact-head Rust workflow. The prototype is not integrated into the Muse protocol crate and does not generate transitions or constitute a production evaluator. Its tests now deserialize and replay the checked-in JSON fixture, but it remains adapter-local and the external receipt references are not authenticated in this crate. No transition optimizer, beat tracker, stem separator, native multi-deck playback engine or live copilot is implemented by this workstream.

At the time of authoring:
- #14240 is a draft architecture/research PR.
- #14244 is a draft Perform UI shell; it is not a live multi-deck runtime.
- #14267, #14317, #14322 and #14326 contain contract, beat-grid, benchmark-admission and metric-layer work respectively; authored tests and source read-back do not establish Rust test/build success.
- The #14326 CI workflow run was observed queued, while PR Governance completed successfully. Queued is not a pass.
- The valid-segment adapter branch feat/mel-dj-valid-segment-adapter-v0-1 is discoverable, but the referenced PR #14330 did not resolve through the GitHub PR lookup during this audit. Treat the branch contents and PR status as needing reconciliation. The five-second trim origin remains unresolved.
- The adjacent MEL-HEAR-019 / #14367 and MEL-HEAR-018 / #14370 work is draft and reports exact-head qualification pending.
- MEL-DJ-012's standalone crate contains 21 authored unit tests. The Rust input now requires a scenario-set admission status and non-empty receipt reference; an incomplete or rejected scenario universe cannot produce a robust or conditional qualification. Receipt authenticity and completeness remain the responsibility of the canonical evidence owner. The local authoring environment has no cargo/rustc; no local formatting, compile, test or Clippy pass is claimed. The dedicated workflow has been added to run those checks on the exact branch/PR head.

No claim in this document is a measured Melothaea result. Targets are prospective; skipped, queued or absent runs are not passes. Exact-head Rust format, compile, test, Clippy and native/WASM qualification must be recorded before implementation claims are promoted.

## 15. References

- MEL-DJ-001 programme: https://github.com/Luminous-Dynamics/symthaea/issues/14239
- MEL-DJ-012 tracking issue: https://github.com/Luminous-Dynamics/symthaea/issues/14387
- MEL-DJ-012 synthetic fixture: https://github.com/Luminous-Dynamics/symthaea/blob/research/mel-dj-robust-transition-v0-1-2026-11-29/benchmarks/mel/fixtures/mel-dj-012-robust-transition-v0-1/cases.json
- MEL-DJ-012 fixture schema: https://github.com/Luminous-Dynamics/symthaea/blob/research/mel-dj-robust-transition-v0-1-2026-11-29/benchmarks/mel/schemas/mel-dj-012-synthetic-oracle-v0.1.schema.json
- MEL-HEAR-019 reference envelopes: https://github.com/Luminous-Dynamics/symthaea/issues/14365 and https://github.com/Luminous-Dynamics/symthaea/pull/14367
- MEL-HEAR-020 likelihood / EVSI calibration: https://github.com/Luminous-Dynamics/symthaea/issues/14373
- MEL-HEAR-018 receipt-bound planner: https://github.com/Luminous-Dynamics/symthaea/pull/14370
- MEL-HEAR-021 vector resource constraints: https://github.com/Luminous-Dynamics/symthaea/issues/14385
- MIREX 2026 beat results: https://music-ir.org/mirex/wiki/2026:Audio_Beat_Tracking_Results
- MIREX 2026 downbeat results: https://music-ir.org/mirex/wiki/2026:Audio_Downbeat_Estimation_Results
- MixWeaver, ISMIR 2026: https://ismir2026program.ismir.net/poster_428.html
- TISMIR 2026 music source-separation evaluation / MVSep Quality Checker: https://doi.org/10.5334/tismir.366
- rekordbox 7.2.20 (19 Nov 2026): https://rekordbox.com/en/2026/11/rekordbox-v7220-release-information/
- Serato DJ Pro downloads and 5.1.0: https://serato.com/dj/pro/downloads
- Traktor Pro 4: https://www.native-instruments.com/products/traktor-pro
- Engine DJ 5.3.0 (5 Nov 2026): https://enginedj.com/downloads
