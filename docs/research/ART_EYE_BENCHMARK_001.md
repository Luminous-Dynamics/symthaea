# ART-EYE-BENCHMARK-001 — Proof-Carrying Visual Systems Evaluation Protocol

**Status:** proposed preregistration; no benchmark results are claimed.
**Version:** 0.1.0
**Date frozen for this draft:** 2026-12-17
**Related implementation:** [PR #14500 — Art Eye local raster integrity receipts](https://github.com/Luminous-Dynamics/symthaea/pull/14500)
**Scope:** deterministic SVG raster receipts now; structured scene editing and multi-turn visual control as subsequent tracks.

This document defines what must be measured before claiming that Art Eye, Atelier, or a Symthaea-powered visual system is more reliable, controllable, efficient, or preferred than an industry baseline. It deliberately keeps those claims separate.

The companion [GWE-SIB-001 Visual State Integrity protocol](gwe-sib-001/GWE_SIB_001_VISUAL_STATE_INTEGRITY.md) and its [24-case pilot corpus](gwe-sib-001/pilot_cases.jsonl) extend this suite upstream from pixels to persistent scene state, events, epistemic lineage, transaction scope, counterfactual branches and commit authority. The pilot corpus is for smoke-test coverage only; it contains no gold output media or confirmatory labels. The live repository also has adjacent action-conditioned world-model research in CMAQ-011/020; GWE reuses those external comparators rather than duplicating their robotic/action benchmark scope.

## 1. Thesis and claim boundary

A visual artifact should be treated as the output of a versioned computation, not as an opaque image. The computation has declared inputs, a renderer profile, an output, and an evidence chain. An integrity receipt can make substitutions and replay differences detectable; it does **not** by itself establish that the declared inputs are complete or truthful, that execution was sandboxed, that the output is aesthetically good, or that a generated edit followed the user's intent.

The benchmark therefore has four independent axes:

1. **Integrity:** can the evidence detect altered inputs, outputs, profiles, and context?
2. **Execution:** did the system do the requested edit or generation?
3. **Preservation:** did it avoid changing what the request did not authorize?
4. **Preference and utility:** do people prefer the result, and does the workflow reduce time or cost?

No weighted average may allow a failure on an integrity or safety gate to be compensated for by a high visual-preference score.

### Current implementation boundary

PR #14500 adds a local receipt around the existing Art Eye SVG rasterization boundary. The receipt binds SVG bytes, a rasterization profile, renderer compatibility identity, output dimensions and RGBA digest, plus optional caller-supplied context. It provides verification and same-host replay.

The receipt is not an OS/process attestation, a signed provenance statement, a complete dependency closure, a cache-reuse capability, or proof of cross-host determinism. All benchmark reports must retain this limitation verbatim or state a stricter independently verified boundary.

## 2. Suite structure

| Track | Question | What is tested now | What is deferred |
|---|---|---|---|
| A — Receipt integrity | Does evidence detect substitution and tampering? | Art Eye receipt construction, validation, replay and negative controls | External attestation, signed provenance, cross-host hermeticity |
| B — Render reproducibility | Does a frozen renderer produce the same pixels from the same complete inputs? | Same-host replay and exact RGBA equality | Independent machines, GPUs, OS images and renderer builds |
| C — Scene/edit control | Did the system make the requested structured edit and preserve everything else? | Protocol and fixture design | Full execution until Atelier integration lands |
| D — Sequential control | Do identities, state, style and edit scope persist across turns/shots? | Protocol and external benchmark mapping | Native temporal renderer adapter and long-horizon runner |

Tracks A and B can produce technical measurements without making an artistic-quality claim. Tracks C and D are the route to comparing a complete creative system with image/video products.

## 3. Track A — Receipt integrity

### 3.1 Positive cases

Every valid fixture binds:
- exact source SVG bytes;
- exact rasterization profile and output dimensions;
- pinned rasterizer/package compatibility identity;
- output RGBA byte length, format and digest;
- the receipt's own digest;
- a declared context record, including scene, generator, render-input manifest, renderer binary and environment digests when the test claims those identities are complete.

Each positive case is run at least 10,000 times across the frozen fixture set in the qualified test environment. Repeated trials must be grouped by fixture and environment; they are not independent samples merely because the run count is large.

### 3.2 Negative controls

Inject one fault at a time and retain the original receipt and modified artifact:

- change one SVG byte while preserving the old receipt;
- change one RGBA byte;
- change width, height, format, or byte length;
- change the rasterization profile;
- change the renderer/package identity;
- change each optional context digest independently;
- replace or truncate the receipt digest;
- use an unknown schema version;
- provide malformed or incomplete SHA-256 values;
- substitute a valid receipt from another fixture;
- alter the declared generator revision or seed;
- remove a required context field in the complete-recipe condition.

A test is a **false accept** if a deliberately invalid artifact is accepted. A **false reject** is a valid receipt/output pair rejected under the exact renderer identity and environment for which it was produced. Do not mix malformed input rejection with infrastructure errors.

### 3.3 Metrics and proposed gates

| Metric | Definition | Target |
|---|---|---:|
| Negative-control detection | Rejected injected faults / all injected faults | 100% on deterministic fixtures |
| False accepts | Accepted invalid cases | 0 in 10,000 injected cases |
| False rejects | Rejected valid same-host pairs / valid pairs | ≤0.1% after infrastructure exclusions |
| Same-host exact replay | Bit-identical RGBA replays / valid replay attempts | 100% for pinned fixtures |
| Receipt overhead | Added p50 and p95 time vs direct rasterization | ≤5% p95 at 1024², reported separately from render time |
| Receipt storage | Receipt bytes / output artifact bytes | Report distribution; no hard gate until corpus exists |

These are proposed acceptance targets, not current results. With zero observed false accepts in 10,000 independent negative trials, also publish a one-sided confidence bound; do not report “zero risk.” Repeat-level dependence must be handled by fixture-level bootstrap or an appropriate clustered model.

### 3.4 Trust-boundary controls

A receipt with renderer binary or environment digests supplied by a caller is still only a statement about supplied context. Benchmark the API as local integrity evidence. To claim trusted execution later, a separate verifier must independently measure the executable and environment, enforce a declared input-only filesystem/network policy, record the enforcement policy and result, and bind those results to the render. A self-reported sandbox flag is not evidence.

Cache authorization is a separate policy decision. A matching local receipt is not sufficient to reuse a cached artifact across users, tenants, hosts, security domains or changed authorization contexts.

## 4. Track B — Reproducibility and renderer qualification

### 4.1 Frozen fixture families

The first fixture pack should contain at least 24 small SVG cases, with source bytes committed before evaluation:

- geometry: circles, paths, groups, transforms, clipping and nested coordinates;
- styles: solid fills, strokes, alpha, gradients and filters;
- edge cases: zero/near-zero bounds, extreme aspect ratios, empty groups and malformed XML;
- composition: overlap, z-order, text-free typographic geometry and repeated motifs;
- profiles: longest-side fitting and exact letterboxing at multiple dimensions.

Fixtures should be synthetic and license-clear. Keep separate calibration and holdout fixtures. Never use holdout outputs to tune thresholds, rasterization defaults or critic weights.

For each fixture, freeze source bytes, expected dimensions, profile, renderer identity, and semantic assertions. Pixel golden files are created only in a qualified environment whose source tree, binary, lockfile, OS/container, architecture and relevant environment variables are recorded. A golden file generated by the implementation under test is a regression anchor, not independent proof that the renderer is correct.

### 4.2 Comparisons

Run the same fixture through:
- direct Art Eye rasterization;
- receipt-wrapped rasterization;
- receipt verification of the original output;
- same-host replay;
- independently rebuilt environment, when available;
- controlled renderer/profile/version changes.

Report exact pixel equality, per-channel absolute error, SSIM/LPIPS only as supplementary perceptual diagnostics, and the receipt verification result independently. A perceptually similar output must not pass an exact-integrity check.

### 4.3 Proposed renderer targets

- 100% exact pixel agreement for repeated same-host runs under a pinned deterministic environment.
- Zero receipt acceptance when an input, profile, output or receipt field is changed without recomputing a valid receipt.
- For cross-host testing, publish exact-match rate and environment matrix; do not assume it will be 100%.
- No compatibility claim across versions until every supported version pair is tested and documented.

## 5. Track C — Structured scene and image-edit control

This is where the programme can compete on controllability rather than trying to outspend frontier image models on raw image synthesis.

### 5.1 Task record

Every task must freeze:

- input artifact and its digest;
- source scene graph and its digest, when available;
- natural-language instruction;
- structured target entities/properties and allowed edit scope;
- explicit invariants and non-target entities;
- masks or geometry for target and protected regions;
- reference images, camera/viewport, colour space and output settings;
- deterministic seed and revision index;
- expected state transition and task-specific evaluator;
- split, task-family and difficulty labels.

Keep the original prompt and the evaluator's structured interpretation. Do not silently rewrite an ambiguous prompt after observing outputs. Ambiguous tasks belong in a separately reported ambiguity set.

### 5.2 Initial task families

Build a first public suite of 240 cases: 40 each across six families, with three fixed seeds for systems that support deterministic seeds.

1. **Attribute edit:** change a named object's colour, material, scale or orientation.
2. **Entity edit:** add, remove or replace a named object.
3. **Spatial relation:** move or arrange objects while preserving specified relationships.
4. **Local edit / global preservation:** modify a target region while preserving non-target content.
5. **Constraint composition:** satisfy several simultaneous visual, semantic and layout constraints.
6. **Sequential revision:** apply 3–5 edits in order, including a correction to an earlier instruction.

Use a 60/20/20 split by source scene and semantic template, not by near-identical rendered outputs. The holdout should include compositional combinations not seen in calibration. Public training fixtures and private or delayed holdout cases must be clearly separated.

### 5.3 Baselines and ablations

The baseline matrix must include:

- **B0 — Single-pass procedural:** one deterministic Atelier generation, no search.
- **B1 — Current internal search:** current Atelier explore-then-mutate selection using the internal scene score.
- **B2 — Current external-score path:** current create_iterative_scored behavior, where external scoring participates in the exploit phase and the explore phase still selects on the internal score.
- **B3 — Uniform candidate scoring:** every compared candidate receives the same external evaluation policy; this is a proposed future method, not current behavior.
- **B4 — Constraint/dependency-aware regeneration:** future method that regenerates only the invalidated scene subtree or temporal segment and verifies protected dependencies.
- **B5 — Neural model baseline:** at least one current hosted image-editing model and one reproducible open-weight model, run with frozen prompts, settings and model/version identifiers.

B0–B2 are implementation baselines. B3–B4 are hypotheses to implement and test. B5 is a competitive reference, not a claim that a proprietary model is reproducible.

### 5.4 Equal-budget rules

Search methods must be compared in two regimes:

- **Fixed compute:** same number of generator calls, rasterizations, critic calls and time/memory budget. Report unused budget rather than silently reallocating it.
- **Quality-cost frontier:** compare quality at matched wall-clock/GPU/API-cost budgets and cost at matched quality.

Log every generated candidate, including rejected candidates and failed renders. Record generation, rasterization, critic, verification, cache and human-evaluation costs separately. Do not let one method receive more scoring opportunities while claiming equal iteration counts.

Keep an additional render-call matched analysis because a perceptual scorer can be disproportionately expensive. Report both successful outputs and failure rates.

## 6. Track C — Metrics

There is no single universal visual score. Publish a metric vector and retain hard gates.

| Dimension | Primary measurement | Important anti-gaming control |
|---|---|---|
| Instruction execution | Per-requirement pass rate, exact property/state match | A no-op cannot score well by preserving everything |
| Target fidelity | Target attribute/geometry match and masked perceptual similarity | Report target success separately from global similarity |
| Non-target preservation | Changed protected nodes, protected-region pixel/feature drift | An unchanged output cannot score well by skipping the edit |
| Scene consistency | Entity identity, hierarchy and spatial-relation preservation | Evaluate relations, not just object presence |
| Constraint satisfaction | Fraction of explicit constraints met; hard-constraint violations | Hard failures stay visible; do not average away |
| Human preference | Blind pairwise preference with confidence intervals | Separate aesthetics from task success |
| Efficiency | Wall time, CPU/GPU time, peak memory, render/critic calls, API cost | Same hardware and budget; expose retries |
| Evidence integrity | Receipt validation, manifest closure, provenance completeness | Integrity failures are not aesthetic penalties |

For a protected pixel region P, report both the fraction of pixels changed and a perceptual drift measure inside P. For a target region T, report task completion and target quality independently. Region definitions are frozen before outputs are generated.

For structured scenes, compare canonicalized non-target subtree digests where the edit contract says the subtree is immutable. Where shared transforms or global style intentionally affect other nodes, declare those dependencies in advance; the evaluator must not infer them after seeing the output.

### Composite reporting

A top-line pass rate may be shown only after hard constraints are applied. Report the full metric vector, confidence intervals, task-family breakdown and worst-case slices beside it. Do not introduce a learned judge as the only evaluator. Human preference, deterministic programmatic checks and independent model-based assessment should remain separate evidence channels.

## 7. Track D — Sequential, temporal and multi-shot control

The long-term differentiator is not one excellent frame; it is a coherent artifact that responds correctly over time.

For a future image/video adapter, every task should declare:
- persistent entity identity and state;
- timestamps, shot boundaries and temporal anchors;
- the scope of each incoming edit;
- which shots or frames should change and which should remain unchanged;
- audio/visual requirements where relevant;
- expected state transitions and prohibited regressions.

Measure edit execution, identity drift, cross-shot propagation, non-target preservation, temporal-anchor fidelity, state consistency, audiovisual alignment and end-to-end latency. Include delayed, conflicting and corrective instructions.

Use existing public suites as external reference points rather than rebranding their scores:
- [MSESpace](https://arxiv.org/abs/2612.10998): multi-shot editing, 560 human-verified source-video/instruction pairs, nine task families, and a real-source split of 270 pairs.
- [StreamEval](https://arxiv.org/abs/2610.28402): interactive streaming video generation, 300 scripted 15–300 second cases across avatar, world-generation and editing tasks; scores task execution, state consistency, visual fidelity and audiovisual coordination.

The first adaptation should be a mapping report showing which task families and metrics are covered, which are not, and what cannot be compared. Do not report a StreamEval or MSESpace score unless their exact protocol and assets are used.

## 8. Statistical protocol

- Publish fixture counts, task-family counts, excluded cases and exclusion reasons.
- Use paired comparisons: the same source artifact and instruction must be given to each system.
- For deterministic methods, use frozen seeds; for nondeterministic services, use multiple independent generations per task and report variance.
- Bootstrap by source scene/task, not by frames or pixels treated as independent samples.
- Report 95% confidence intervals and effect sizes. For human pairwise preference, use a Bradley–Terry/Elo-style model only with vote counts, evaluator protocol and uncertainty disclosed.
- Correct for multiple primary comparisons or nominate one primary comparison before execution.
- Keep development, calibration and holdout outputs distinct. Freeze evaluator code and metric definitions before unsealing the holdout.
- Publish missingness, service failures, timeouts, refusals, invalid outputs and retry counts. Never silently drop them.
- Version all prompts, model names, API settings, weights, binaries, data, dependencies and analysis code.

A benchmark run is invalid if the system under test can read hidden labels, expected outputs, holdout targets or another policy's outputs. The orchestration boundary must enforce this, not rely solely on a self-reported flag.

## 9. Proposed success criteria for a genuine advantage

These are research targets, not measurements:

1. **Integrity:** 100% detection of the defined deterministic tamper controls; zero false accepts in the initial 10,000-case attack set; no claim beyond the tested threat model.
2. **Control:** at least +10 percentage points in task execution over the strongest matched-budget baseline, with the paired 95% confidence interval excluding zero.
3. **Preservation:** at least 25% lower non-target drift than the strongest matched-budget baseline, without a task-execution drop greater than two percentage points.
4. **Efficiency:** at least 20% lower measured compute or API cost at non-inferior task quality (pre-registered margin: two percentage points).
5. **Sequential reliability:** improve edit completion and state consistency across each additional turn; publish per-step degradation rather than only final-frame averages.
6. **Preference:** claim preference leadership only after a sufficiently powered blinded human study, not from internal critic scores.

A win on one target does not imply a win on all targets. If no method clears its pre-registered threshold, publish the null result and use the failure analysis to guide the next iteration.

## 10. How to compare with the industry (17 December 2026 snapshot)

The current industry is strong on raw image quality and human preference. This programme should not claim to beat that frontier until it has run the same tasks through the same evaluation protocol.

- [Artificial Analysis Image Editing v2.1](https://artificialanalysis.ai/image/leaderboard/editing/) currently lists MAI-Image-2.7 at 1217±13, GPT Image 2.6 Sunburst (max) at 1212±12, GPT Image 2.6 Flare (max) at 1207±12, GPT Image 2.5 Sunburst (max) at 1206±10, and Nano Banana 3 at 1191±14. These are pairwise human-preference Elo values for that board, not edit-execution or integrity scores.
- [Artificial Analysis Text-to-Video v2.1](https://artificialanalysis.ai/video/leaderboard/text-to-video) lists Muse Video 2 (720p) at 1260±13, PixVerse V7 at 1209±13 and HappyWan at 1197±14. This is a different task and Elo scale; it cannot be compared numerically with the image board.
- [ImageBench](https://imagebench.ai/) publishes model outputs across 192 prompts and reports capability, realism and editing tracks. Its useful design lesson is to expose the actual artifacts alongside aggregate results.
- [Multi-step image-edit human-preference dataset](https://huggingface.co/datasets/datapointai/multi-step-image-edit-human-preferences-475k) reports 475,500 human responses over 47,550 head-to-head matches involving 16 models, separating identity drift from edit quality across five sequential edits. Its paired measures are important because conservative no-op behavior and destructive over-editing should both be penalized.
- [World Model Benchmarks survey](https://world-model-benchmarks.github.io/) catalogs 130 representative benchmarks and highlights the limited use of closed-loop evaluation for control fidelity and interactive dynamics. The opportunity is to measure whether the system actually responds correctly to feedback and maintains state, not only whether a static output looks plausible.

These snapshots are date-sensitive and should be refreshed immediately before any external comparison. Leaderboard scores from different boards, datasets, task definitions, or evaluator populations are not interchangeable.

## 11. Paradigm shifts to test

1. **From pixels to proof-carrying artifacts.** Every image is the terminal output of a declared computation and a verifiable dependency chain. Receipts establish integrity boundaries; independent attestation establishes execution trust.
2. **From prompt-only editing to causal scene operations.** Represent requested changes as edits to entities, attributes and relations. Preserve the causal dependency graph so unrelated objects need not be regenerated.
3. **From whole-frame regeneration to dependency-aware invalidation.** Recompute only affected subtrees, masks, layers or temporal segments. A cache hit is valid only when the complete input closure and authorization context match.
4. **From one aesthetic score to a constrained objective vector.** Optimize instruction execution, preservation, consistency, preference and cost separately. Hard constraints cannot be traded away.
5. **From best-of-N to budgeted active evaluation.** Spend expensive neural rendering and human review only where uncertainty or expected improvement justifies the cost, while keeping candidate exposure and evaluation budgets comparable.
6. **From a monolithic model to replaceable render actuators.** Symthaea owns intent, scene state, memory, dependency tracking and verification; renderers are replaceable backends whose strengths and failure modes are measured.
7. **From open-loop demos to closed-loop creative systems.** A system must accept corrections, recover from mistakes, preserve state and prove what changed over a sequence of interactions.

## 12. Immediate engineering sequence

1. Land and validate the local Art Eye receipt API in [PR #14500](https://github.com/Luminous-Dynamics/symthaea/pull/14500). Rust compilation, formatting, Clippy and tests remain unverified until the qualified workspace is available.
2. Add a narrow Art Eye receipt benchmark executable using the frozen Track A controls. Keep output artifacts under a fresh per-run directory; emit a manifest with source HEAD, tree, lockfile, toolchain, renderer, fixture digests and metrics.
3. Add an Atelier adapter that returns the percept and receipt for each candidate. Prefer `see_scene_with_receipt` when the Canvas renderer creates the SVG from a SceneNode; for external neural-renderer outputs, use `see_with_receipt` only with an upstream manifest that binds the renderer/model, prompt, conditioning, assets, camera and colour pipeline. Preserve current public APIs and make scorer participation explicit in exploration and exploit phases.
4. Instrument candidate accounting and compare B0–B3 under fixed render/critic-call budgets. Record every candidate and failure.
5. Add structured edit operations and immutable scene-node identities before implementing dependency-aware regeneration.
6. Add the MSESpace/StreamEval mapping and a temporal renderer adapter only after the image-edit control track is reproducible.

Do not wait for a green CI runner to write the benchmark fixtures, evaluator, analysis contract or documentation. Do not treat an unavailable runner as a pass. Do not weaken repository gates to make this work appear complete.

## 13. Required run manifest

Every benchmark run must emit a machine-readable manifest with at least the following fields. The companion [JSON Schema](ART_EYE_BENCHMARK_001_RUN_MANIFEST.schema.json) defines the required envelope and field types; cross-field invariants (such as accepted candidates not exceeding generated candidates) remain verifier responsibilities:

- schema and benchmark version;
- campaign (calibration, pilot, confirmatory);
- source repository, exact HEAD and tree SHA, dirty-tree state;
- fixture-set digest and evaluator/analysis-contract digest;
- renderer, package, model, binary, dependency and environment identities;
- hardware, OS, architecture, toolchain and relevant runtime flags;
- task, seed, policy, candidate count, rasterization count and critic-call count;
- timing, memory, compute/API cost and retry/failure counts;
- output artifact and receipt digests;
- metric values, missingness and exclusions;
- claim authorization (false by default) and evidence root.

The manifest is written only after all referenced artifacts are durable and independently verified. Pilot outputs are not confirmatory evidence. Any change to fixtures, evaluators, thresholds, prompts or primary metrics creates a new benchmark version or a documented preregistration amendment made before outcomes are examined.

## References

- Artificial Analysis, [Image Editing v2.1](https://artificialanalysis.ai/image/leaderboard/editing/).
- Artificial Analysis, [Text-to-Video v2.1](https://artificialanalysis.ai/video/leaderboard/text-to-video).
- Xu et al., [MSESpace: Benchmarking Multi-Shot Video Editing](https://arxiv.org/abs/2612.10998), 7 December 2026.
- StreamEval Team, [Evaluating Interactive Streaming Video Generation Models](https://arxiv.org/abs/2610.28402), 20 October 2026.
- [ImageBench](https://imagebench.ai/), benchmark and output gallery.
- [Multi-step image-edit human-preference dataset](https://huggingface.co/datasets/datapointai/multi-step-image-edit-human-preferences-475k).
- Zhang et al., [A Survey of World Model Benchmarks](https://world-model-benchmarks.github.io/), 2026.
