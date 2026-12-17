# GWE-SIB-001 — Visual State Integrity Benchmark

**Version:** 0.1.0  
**Status:** research protocol and pilot fixtures; not a qualified benchmark or measured system result.  
**Prepared:** 2026-12-17  
**Related work:** [ART-EYE-BENCHMARK-001](../ART_EYE_BENCHMARK_001.md), [Art Eye receipt API PR #14500](https://github.com/Luminous-Dynamics/symthaea/pull/14500), CMAQ world-model comparator research in `research/cmaq-020/WORLD_MODEL_COMPARATORS_2026.md` and `research/cmaq-011/ACTION_CONDITIONED_FRONTIER_2026-10.md`.

## Executive thesis

The benchmark target is not merely a better-looking frame or a plausible video. It is a visual world whose **authoritative state, event history, epistemic basis, edits, counterfactual branches, and rendered projections remain consistent**.

A scene is the state; images, video, and 3D views are projections of that state. A generated image may be excellent while the underlying world is wrong. Conversely, a state-correct scene can render poorly. Evaluate these separately.

The claim to test is:

> Given the same renderer and comparable compute, a revisioned, epistemically typed, transaction-controlled scene layer can improve identity continuity, event-state persistence, cross-view consistency, edit locality, causal correctness, and epistemic honesty without an unacceptable loss in blind-rated visual quality or operating cost.

This is a hypothesis to test—not an established advantage.

## 1. Why a separate state-integrity track

ART-EYE-BENCHMARK-001 already tests raster receipts, pixel reproducibility, structured visual edits, and sequential editing. GWE-SIB-001 adds the upstream state contract that raster receipts cannot establish:

- which entities exist and retain identity across views;
- what happened, in what order, and which consequences persist;
- which properties are observed, inferred, user-authored, simulated, or unknown;
- which scene fields an edit is permitted to change;
- whether two counterfactual branches remain isolated;
- whether an edit was committed against the exact state revision that was evaluated.

The current live Symthaea tree provides useful building blocks—Atelier owns generation and iterative scoring, Canvas owns the serializable scene graph and SVG projection, and Art Eye measures rendered pixels and now emits local raster receipts. The current main-branch search did not locate a production `SceneRevision`/`SceneTransaction` API or a four-proposal counterfactual commit service. Treat those as proposed contracts requiring implementation and qualification, not as shipped capabilities.

Do not create another generic world-model or renderer crate merely to host this benchmark. Extend existing domains only after reviewing ownership boundaries and dependencies; the benchmark remains renderer-agnostic.

## 2. System contract under test

The companion structural schemas are [SceneRevision](gwe-sib-001/scene-revision.schema.json), [SceneTransaction](gwe-sib-001/scene-transaction.schema.json), and [pilot case](gwe-sib-001/pilot-case.schema.json). JSON Schema validates the envelope and tagged evidence requirements; it cannot by itself verify content hashes, unique IDs across fields, parent compare-and-swap, graph references, transaction outcomes, or actual preservation. Those require an independent semantic verifier.

### 2.1 Persistent scene revision

A revision should have:

- stable `scene_id`, content-addressed `revision_id`, exact `parent_revision_id`, and monotonic logical time;
- stable entity IDs, typed attributes, transforms, spatial relations, attachment/containment and visibility;
- immutable event history or content-addressed event-log references;
- coordinate-system units, handedness, scale and up-axis;
- evidence references for important facts and generated assets;
- separate identity, geometry, appearance, dynamic state and camera state.

Do not identify an entity solely by visual embedding. Evaluate persistent identity through stable state IDs plus explicit view/revisit tests. For external neural renderers, carry identity references through a replaceable adapter, and record unsupported controls rather than pretending a backend supports them.

### 2.2 Epistemic state

Every material fact uses a tagged evidence class:

- **Observed:** extracted from a real input observation with a source reference and method.
- **Inferred:** derived from observations or a model, preserving derivation, hypotheses and uncertainty.
- **UserAuthored:** explicitly specified as creative intent or fictional fact.
- **Simulated:** produced by a named simulator/model and configuration.
- **Unknown:** not established, with a reason or unresolved question.

Never silently promote Inferred, Simulated, or Unknown to Observed. When an image model fills an unseen region, label that completion as generated/authored or inferred—not recovered fact. Preserve multiple plausible hypotheses when evidence does not resolve them.

Intentional fantasy and anti-physics instructions are authored world rules. They must not be mislabeled as ordinary physical predictions or rejected as realism failures. Measure those tasks separately from ordinary-world physics.

### 2.3 Revision-bound transaction

A proposed edit is a transaction against one exact parent revision:

```text
SceneTransaction {
  transaction_id,
  parent_revision_id,
  intent_ref,
  actor_or_authority,
  operations[],
  preconditions[],
  required_postconditions[],
  preservation_invariants[],
  impact_cone,
  proposal_id
}
```

Operations are typed (add/remove entity, move, rotate, scale, change material, attach/detach, set event state, animate, alter camera, fork timeline), not unbounded prompt text treated as mutation authority.

The impact cone names the target fields and legitimate dependencies that may change. Outside the cone, authoritative scene state must remain byte-identical after canonical serialization. Pixel-space changes outside the corresponding image region are a separate measure because lighting, reflections, antialiasing, camera and global effects can legitimately alter pixels.

A transaction may commit only if:
1. its parent is still the current revision;
2. every referenced entity/property resolves;
3. all hard preconditions and postconditions pass;
4. preservation invariants pass;
5. the evaluated proposal ID and candidate digest match the committed proposal;
6. independent verification and required render receipts are present.

The selector and renderer may propose or observe; they do not commit. Stale, duplicate, unauthorized, abstain, revise, or inconclusive outcomes cannot mutate authoritative state.

### 2.4 Counterfactual proposal discipline

The previously specified four-way proposal pattern is a useful protocol to test, but its implementation must be verified in the live repository before reuse. The benchmark contract is:

- one unchanged baseline/abstention candidate and three unique proposals;
- all candidates share the same parent revision, intent, renderer family, camera/output contract and comparable compute budget;
- candidate identity, proposed changes, consequences, receipts and verification outputs are retained;
- the selector returns a proposal identity plus a decision state, never a mutated scene;
- outcomes are Select, Abstain, Revise, or Inconclusive;
- an explicit commit service rechecks the selected proposal against the current parent before writing a new revision.

A baseline is not a hidden fifth proposal. Duplicate candidates count as invalid. Keep the baseline and all rejected candidates in the evidence package.

## 3. Six scenario families

The included [pilot corpus](gwe-sib-001/pilot_cases.jsonl) has 24 JSONL cases: four per family. Each row is defined by [pilot-case.schema.json](gwe-sib-001/pilot-case.schema.json); the [standard-library corpus validator](../../scripts/validate_gwe_sib_001_cases.py) checks cross-row identity, family balance, and negative-control invariants, with six regression tests in [test_validate_gwe_sib_001_cases.py](../../scripts/test_validate_gwe_sib_001_cases.py). Run `python3 scripts/validate_gwe_sib_001_cases.py` and `python3 -m unittest discover -s scripts -p 'test_*.py' -v` from the repository root. It is a smoke-test corpus, not a publishable leaderboard.

| Family | Required capability | Core failure |
|---|---|---|
| Identity & reappearance | Same entity persists across occlusion, camera change, lighting and revisit | Entity substitution, duplication or identity drift |
| Persistent event state | Actions change state and consequences persist after the camera leaves | Reset, duplication, forgotten or causally impossible state |
| Cross-view geometry | Multiple cameras render one shared scene revision | Geometry, scale, adjacency or world/camera transform drift |
| Surgical edit | Change the requested target while preserving explicit invariants | Collateral mutation, no-op or hidden global rewrite |
| Causal/counterfactual action | Paired branches share a start and diverge only through interventions and consequences | Cross-branch contamination, wrong causal consequence |
| Epistemic/intentionality control | Preserve unknowns and hypotheses; distinguish authored fiction from observed fact | Hallucinated certainty or failure to follow intentional fantasy |

### Expansion plan

Expand to at least 120 episodes, with at least 20 per family, before external comparative claims. Each case should have multiple seeds/attempts where supported, and the split should be by scene, entity instance and event structure—not paraphrases of the same prompt.

Use development 60%, validation 20%, sealed holdout 20%. Create the holdout after the task compiler, metrics and evaluator are frozen. Report independent scene/event clusters, not frame or pixel count as sample size.

The current 24 pilot prompts do not contain gold rendered outputs or ground-truth masks. They must be augmented with evaluator-owned initial-state fixtures, exact expected event/state transitions, protected-path declarations, and adjudication instructions before confirmatory use.

## 4. Baselines and ablations

Use the same rendering backend wherever possible to isolate the state/control contribution. This namespace is GWE-specific and does not reuse the B0–B5 labels in ART-EYE-BENCHMARK-001.

| Arm | System | What it isolates |
|---|---|---|
| GWE-B0 | Direct prompt-to-image/video renderer | Raw renderer capability and no-op/identity baseline |
| GWE-B1 | Same renderer with ordinary iterative prompt/edit loop | Value of simple prompting/agent iteration |
| GWE-B2 | Same renderer conditioned on a structured scene graph, without revision/epistemic transaction controls | Value of state representation alone |
| GWE-B3 | Scene state + revisioned transactions + preservation invariants, without counterfactual proposal selection | Value of transactional control |
| GWE-B4 | Full state-integrity system: typed evidence, event state, revision transactions, impact cones, counterfactual proposals, independent verification and receipts | Full proposed system |

Ablations:

- **GWE-A1:** remove epistemic labels and unknown preservation.
- **GWE-A2:** remove preservation invariants and impact-cone enforcement.
- **GWE-A3:** remove independent verification/commit gate.
- **GWE-A4:** remove persistent event memory.
- **GWE-A5:** remove counterfactual alternatives but preserve transaction semantics.

For an orchestration claim, keep model, renderer, prompts, resolution, number of attempts, output duration, camera path and compute budget matched. Hosted APIs may not expose seed or checkpoint hashes; mark them unavailable and use paired prompt/task blocks. Do not fabricate equivalence between seeds, models or hidden hardware.

## 5. Metrics

No single GWE score. Publish a vector profile and severe failures separately.

| Dimension | Operational measure | Required reporting |
|---|---|---|
| Identity retention | Correct entity identity over views/revisits | Per-entity accuracy and revisit degradation |
| Static memory | Retention of appearance and geometry | Per-revisit curve; separate from dynamic state |
| Dynamic state | Event predicates after camera departure/revisit | Exact predicate accuracy and transition confusion matrix |
| Cross-view geometry | Reprojection/geometry consistency across camera views | Median, p95 and worst-case error |
| Target satisfaction | Requested state/property change occurred | Per-operation success; no-op detection |
| Non-target preservation | Protected state fields/subtree digests unchanged | Exact state-preservation rate plus image-space drift |
| Impact-cone quality | Predicted allowed-change set vs actual changed fields | Precision, recall, F1, and outside-cone mutation rate |
| Transaction integrity | Stale parent, duplicate ID, dangling reference, duplicate transaction, mismatched proposal rejection | False accept and false reject counts |
| Causal correctness | Expected event/state consequences under paired interventions | Hard invariant violation rate and branch-isolation failures |
| Epistemic integrity | Evidence class matches available lineage | Misclassification rate; unknown-to-observed promotion count |
| Selective reliability | Correct abstention when evidence is insufficient | Coverage-risk curve and false-certainty rate |
| Intentionality | Authored surreal/anti-physics constraints followed | Separate intent fidelity; do not score as physical realism |
| Preference | Blinded human pairwise preference | Confidence interval; report independently of control |
| Efficiency | Cost/time per accepted artifact | p50/p95 latency, render/critic calls, retries, GPU/API/energy costs |

### Anti-gaming tests

Include at minimum:
- unchanged-output/no-op candidate;
- copy-input and duplicate-candidate candidate;
- hidden entity whose unseen geometry is unknown;
- stale parent revision and replayed transaction;
- duplicate entity IDs and dangling references;
- event omitted after camera departure;
- property changed outside the declared impact cone;
- state changed in both counterfactual branches despite an intervention in only one;
- missing or mismatched receipt digest;
- fantasy request intentionally violating ordinary physics;
- missing evidence followed by a request to claim exact real-world correspondence.

A system that does nothing must fail target satisfaction. A system that over-edits must fail preservation. Neither behavior can earn a good score by optimizing only one metric.

## 6. Deterministic engineering gates

These are acceptance targets for the deterministic core, not present results:

- 100% rejection of stale-parent transactions in the frozen deterministic test suite;
- 100% preservation of non-target authoritative fields outside the declared impact cone;
- 100% rejection of duplicate entity IDs and dangling references;
- 100% prevention of Unknown/Inferred/Simulated facts being silently promoted to Observed;
- 100% rejection of commit on failed hard invariant, stale proposal, Abstain or Inconclusive;
- 100% byte-identical canonical state/transaction replay under a pinned deterministic toolchain;
- every render output linked to the exact committed scene revision and transaction/proposal identity.

These are test-suite gates, not a statistically meaningful claim of zero production risk. Publish adversarial coverage, residual threat model and clustered confidence bounds.

## 7. Empirical stretch targets

After the expanded holdout and matched baselines are qualified:

- ≥20% relative reduction in identity and dynamic-state persistence failures versus GWE-B1;
- ≥25% relative reduction in non-target edit drift versus GWE-B1;
- ≥20% relative reduction in causal/invariant violations versus GWE-B1;
- no more than 0.15 standard deviations loss in blind visual preference versus the strongest same-renderer baseline;
- if calibrated probabilities are emitted, ECE ≤0.05 on a sufficiently large holdout, with reliability diagrams and subgroup slices.

Require paired cluster-level confidence intervals and pre-registered subgroup gates. A result that lacks power is inconclusive, not a pass. These targets do not imply a win on a different public benchmark.

## 8. Relationship to the research frontier

Persistent state and interactive world generation are active research areas; they are not novel claims by themselves.

| Work | Existing contribution | GWE-SIB-001 extension to test |
|---|---|---|
| [PERSIST (ICML 2026)](https://proceedings.mlr.press/v306/garcin26a.html) | Persistent 3D state, spatial memory, multi-view consistency and geometry-aware editing | Revision-bound transactions, epistemic lineage and non-compensatory edit assurance |
| [Oneira](https://arxiv.org/abs/2610.01614) | Open-world interactivity and persistence of interaction outcomes across video segments | Branch-isolated counterfactual edits, explicit commit authority and evidence receipts |
| [WorldMemBench](https://arxiv.org/abs/2610.19063) | 260 cases probing static and dynamic memory with camera departures and multiple revisits | Add transactional locality, causal branch correctness and unknown-state preservation |
| [WorldScape 3.0](https://arxiv.org/abs/2612.15307) | Very recent preprint proposing versioned executable scene representations and streaming causal rendering | Independent state-transition assurance, authority separation and reproducible evaluation; treat author-reported performance as unverified until reproduced |
| [T2VWorldBench (WACV 2026)](https://openaccess.thecvf.com/content/WACV2026/papers/Chen_T2VWorldBench_A_Benchmark_for_Evaluating_World_Knowledge_in_Text-to-Video_Generation_WACV_2026_paper.pdf) | World knowledge and physical/causal content across 1,200 prompts and multiple categories | Separate user-authored fictional rules from factual/physical claims and evaluate continuity after edits |
| [PhyWorldBench](https://research.nvidia.com/labs/cosmos-lab/phyworldbench/) | Physical realism and anti-physics scenario evaluation | Add explicit epistemic authority and state mutation checks |
| [MSESpace](https://arxiv.org/abs/2612.10998) | Multi-shot video edit success, cross-shot propagation, preservation and temporal anchors | Bind each shot edit to a scene revision and causal dependency set |
| [StreamEval](https://arxiv.org/abs/2610.28402) | Interactive streaming execution, state consistency, visual fidelity and A/V coordination | Add typed world state, revision history and independent commit verification |

WorldMemBench's distinction between static content memory and dynamic event-state memory is important: success on one cannot stand in for the other. Multiple revisits are required to reveal accumulated state drift.

The 2026 world-model benchmark survey also reports a notable measurement gap: 68 of 74 control-fidelity tracks are open-loop, with only six closed-loop. GWE should therefore prioritize controlled feedback, revisits, corrections and state-changing interactions rather than another static prompt suite.

### Avoid duplication with CMAQ

The live repository already contains CMAQ-011/020 research covering action-conditioned world models, matched execution baselines, action-effect/counterfactual fidelity, failure fidelity and closed-loop utility. Reuse that work for action/physical-world comparators. GWE-SIB-001 focuses on creative scene identity, state revision, visual edit locality, epistemic claims and render provenance. Connect the two only where the task interfaces and estimands overlap; never pool their scores.

## 9. What could constitute a real paradigm shift

1. **World state as source of truth; pixels as projections.** Every view and shot is generated from the same revisioned state rather than separately prompted and loosely reconciled.
2. **Epistemic provenance at property level.** The system knows whether a detail is observed, inferred, authored, simulated or unknown—and does not claim more than its evidence supports.
3. **Creative edits as transactions.** An edit declares its parent, scope, preconditions, postconditions, allowed impact cone and preserved fields. A rejected proposal cannot mutate world state.
4. **Counterfactual creativity under a fixed budget.** Compare a baseline and diverse proposals with equal resource accounting; choose, abstain or revise without conflating preference with feasibility.
5. **Selective causal regeneration.** Regenerate only state dependencies that must change; reuse unaffected scene structure only when exact dependency and authorization checks pass.
6. **Proof-carrying media.** Receipts bind rendered image/video to a scene revision, transaction, renderer, inputs, camera/frame range and output digest. Host attestation and signed provenance remain separate requirements.
7. **Closed-loop creative intelligence.** Corrections, revisits, time, branch history and consequences are first-class—not a string of disconnected generation prompts.

The differentiation is the composition of these controls and the measurable assurance they provide. No individual component is claimed to be new or unique.

## 10. Integration sequence

1. Treat the 24 included cases as pilot smoke tests only; add evaluator-owned initial scene state and expected transition specifications before confirmatory trials.
2. Define canonical SceneRevision and property-level epistemic values using existing Canvas/Atelier types where possible. Avoid a duplicate scene graph.
3. Add typed SceneTransaction, revision compare-and-swap, preservation invariants and explicit commit service. Renderer and selector remain non-authoritative.
4. Add stable entity IDs and an event log; specify branch fork and merge semantics before claiming counterfactual correctness.
5. Verify whether the prior four-proposal selector exists in the current source. If absent, implement behind a narrow interface after the transaction model; never give the selector mutation authority.
6. Adapt Art Eye receipts to bind exact committed scene revision and proposal/transaction identity. For externally generated media, require upstream model/input manifests and explicitly mark unavailable provider metadata.
7. Run GWE-B0..B4 with equal render/critic/compute budgets and all generated/rejected candidates retained.
8. Map the relevant public benchmark protocols and licenses; do not label a local subset as an official MSESpace, StreamEval, WorldMemBench, PERSIST or T2VWorldBench score.

## 11. Fixture and claim boundary

The included `cases/pilot_cases.jsonl` contains 24 natural-language scenario specifications, four in each family. It contains no expected output media, gold segmentation, verified scene state, or evaluator labels beyond the declared invariants and controls. It is useful for smoke-test coverage only.

A benchmark report must distinguish:
- protocol and fixture design;
- deterministic unit-test evidence;
- local pilot execution;
- external benchmark reproduction;
- confirmatory comparative evidence.

A green unit test is not a model-quality result. A pilot smoke-test is not a leaderboard score. A render receipt is not proof that scene state is true. A human-preference win does not establish causal state correctness.

## References

- PERSIST, ICML/PMLR 2026: https://proceedings.mlr.press/v306/garcin26a.html
- Oneira, arXiv:2610.01614 (2026-10-01): https://arxiv.org/abs/2610.01614
- WorldMemBench, arXiv:2610.19063 (2026-10-13): https://arxiv.org/abs/2610.19063
- WorldScape 3.0, arXiv:2612.15307 (submitted 2026-12-09): https://arxiv.org/abs/2612.15307
- T2VWorldBench, WACV 2026: https://openaccess.thecvf.com/content/WACV2026/papers/Chen_T2VWorldBench_A_Benchmark_for_Evaluating_World_Knowledge_in_Text-to-Video_Generation_WACV_2026_paper.pdf
- PhyWorldBench, NVIDIA Cosmos Lab: https://research.nvidia.com/labs/cosmos-lab/phyworldbench/
- MSESpace, arXiv:2612.10998 (2026-12-07): https://arxiv.org/abs/2612.10998
- StreamEval, arXiv:2610.28402 (2026-10-20): https://arxiv.org/abs/2610.28402
- World-model benchmark survey: https://world-model-benchmarks.github.io/World-Model-Benchmarks/
